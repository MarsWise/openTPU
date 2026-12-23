"""An exported ONNX CNN resident on the device (opentpu/onnx_graph.py) against the numpy
interpreter (onnx_cnn.run): a small ResNet (stem 7x7 / 2, max pool 3 / 2, a basic block with an
identity and one with a 1x1 / 2 downsample, global average pool, classifier), the whole graph
on the ISA simulator with no host operator between input and logits."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
nn = torch.nn


class Block(nn.Module):
    def __init__(self, ci, co, s):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co)
        self.c2, self.b2 = nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co)
        self.ds = None if s == 1 and ci == co else nn.Sequential(
            nn.Conv2d(ci, co, 1, s, bias=False), nn.BatchNorm2d(co))

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(y + (x if self.ds is None else self.ds(x)))


class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem, self.bn = nn.Conv2d(3, 16, 7, 2, 3, bias=False), nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.l1, self.l2 = Block(16, 16, 1), Block(16, 32, 2)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn(self.stem(x))))
        x = self.l2(self.l1(x))
        return self.fc(torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1))


def _export(tmp_path, size=32):
    torch.manual_seed(0)
    m = TinyResNet().eval()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
    p = tmp_path / "tiny.onnx"
    torch.onnx.export(m, torch.randn(1, 3, size, size), str(p), opset_version=18,
                      input_names=["x"], output_names=["logits"], dynamo=False)
    return p


def test_resnet_whole_graph_on_isa(tmp_path):
    from opentpu import onnx_cnn as O, onnx_graph as OG
    from opentpu.isasim import lean_config
    g = O.load(str(_export(tmp_path)))
    cfg = lean_config(DRAM_BYTES=1 << 26)
    lo = OG.build(g, cfg)
    kinds = [op.kind for op in lo.plan.ops]
    assert kinds.count("conv") == 6 and kinds.count("pool") == 1 and kinds.count("kernel") == 2
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 3, 32, 32)).astype(np.float32)
    want = O.run(g, x)["logits"]
    img = lo.plan.image(lo.plan.size, cfg.D)
    OG.put_input(lo, img, x)
    out = lo.plan.run_isa(cfg, img)
    got = OG.read_output(lo.plan, out, lo.outputs["logits"])
    cos = float((got * want).sum() / np.linalg.norm(got) / np.linalg.norm(want))
    assert got.shape == want.shape
    print("cos", cos)
    assert cos > 0.995, cos
    assert np.argmax(got) == np.argmax(want)


def test_unsupported_operator_is_refused(tmp_path):
    from opentpu import onnx_cnn as O, onnx_graph as OG

    class M(nn.Module):
        def forward(self, x):
            return torch.tanh(x)
    p = tmp_path / "t.onnx"
    torch.onnx.export(M(), torch.randn(1, 3, 8, 8), str(p), opset_version=18,
                      input_names=["x"], output_names=["y"], dynamo=False)
    with pytest.raises(NotImplementedError, match="Tanh"):
        OG.lower(O.load(str(p)), 128)


class PSA(nn.Module):
    """YOLO26's C2PSA block in miniature: cv1, split, position-sensitive attention (2 heads,
    key_dim 32, head_dim 64) + positional depthwise conv, FFN, concat, cv2; SiLU convs."""

    def __init__(self, c=128):
        super().__init__()
        def cbs(ci, co, k=1, g=1, act=True):
            return nn.Sequential(nn.Conv2d(ci, co, k, 1, k // 2, groups=g), nn.SiLU() if act else nn.Identity())
        self.cv1, self.cv2 = cbs(2 * c, 2 * c), cbs(2 * c, 2 * c)
        self.nh, self.kd, self.hd = 2, 32, c // 2
        self.qkv = cbs(c, c + 2 * self.nh * self.kd, act=False)
        self.pe = cbs(c, c, 3, g=c, act=False)
        self.proj = cbs(c, c, act=False)
        self.ffn = nn.Sequential(cbs(c, 2 * c), cbs(2 * c, c, act=False))
        self.scale = self.kd ** -0.5

    def attn(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(x).view(B, self.nh, 2 * self.kd + self.hd, H * W).split(
            [self.kd, self.kd, self.hd], dim=2)
        a = ((q.transpose(-2, -1) @ k) * self.scale).softmax(dim=-1)
        y = (v @ a.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        return self.proj(y)

    def forward(self, x):
        a, b = self.cv1(x).split((128, 128), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


def test_psa_attention_block_on_isa(tmp_path):
    from opentpu import onnx_cnn as O, onnx_graph as OG
    from opentpu.isasim import lean_config
    torch.manual_seed(0)
    m = PSA().eval()
    p = tmp_path / "psa.onnx"
    torch.onnx.export(m, torch.randn(1, 256, 8, 8), str(p), opset_version=18,
                      input_names=["x"], output_names=["y"], dynamo=False)
    g = O.load(str(p))
    cfg = lean_config(DRAM_BYTES=1 << 26)
    lo = OG.build(g, cfg)
    assert "PSA attention (copies + MXU flash attention)" in lo.placed
    attn = [n.outputs[0] for n in g.nodes if n.op == "Reshape" and n.name.endswith("Reshape_1")][0]
    x = np.random.default_rng(2).standard_normal((1, 256, 8, 8)).astype(np.float32)
    tr = {}
    want = O.run(g, x, trace=tr)["y"]
    img = lo.plan.image(lo.plan.size, cfg.D)
    OG.put_input(lo, img, x)
    out = lo.plan.run_isa(cfg, img)
    got = OG.read_output(lo.plan, out, lo.outputs["y"])
    # the attention's own output (2026-12-20: a positional conv's border on v once shifted its rows;
    # the block's output still came out at 0.9995 on random weights, the card's YOLO26n at 0.55)
    a = np.transpose(lo.plan.read(out, lo.plan.env[attn]), (2, 0, 1))[None]
    ca = float((a * tr[attn]).sum() / np.linalg.norm(a) / np.linalg.norm(tr[attn]))
    assert ca > 0.999, ca
    cos = float((got * want).sum() / np.linalg.norm(got) / np.linalg.norm(want))
    print("psa cos", cos, lo.placed)
    assert cos > 0.995, cos


class C2f(nn.Module):
    """YOLO's C2f / C3k2 pattern: cv1, split (y0, y1), m(y1), cat(y0, y1, m(y1)), cv2 -- cv1 then writes straight
    into the concatenation's first channels (onnx_graph: no copies of y0 and y1)."""

    def __init__(self, c=32):
        super().__init__()
        self.cv1 = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.SiLU())
        self.m = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.SiLU())
        self.cv2 = nn.Sequential(nn.Conv2d(3 * c, c, 1), nn.SiLU())

    def forward(self, x):
        y0, y1 = self.cv1(x).split((32, 32), 1)
        return self.cv2(torch.cat((y0, y1, self.m(y1)), 1))


def test_c2f_concat_without_copies_on_isa(tmp_path):
    from opentpu import onnx_cnn as O, onnx_graph as OG
    from opentpu.isasim import lean_config
    torch.manual_seed(0)
    p = tmp_path / "c2f.onnx"
    torch.onnx.export(C2f().eval(), torch.randn(1, 32, 12, 12), str(p), opset_version=18,
                      input_names=["x"], output_names=["y"], dynamo=False)
    g = O.load(str(p))
    cfg = lean_config(DRAM_BYTES=1 << 26)
    lo = OG.build(g, cfg)
    assert lo.placed.get("Concat: a producer written into its channels (no copy)") == 1, lo.placed
    x = np.random.default_rng(4).standard_normal((1, 32, 12, 12)).astype(np.float32)
    want = O.run(g, x)["y"]
    img = lo.plan.image(lo.plan.size, cfg.D)
    OG.put_input(lo, img, x)
    got = OG.read_output(lo.plan, lo.plan.run_isa(cfg, img), lo.outputs["y"])
    cos = float((got * want).sum() / np.linalg.norm(got) / np.linalg.norm(want))
    assert cos > 0.999, cos


class Stem(nn.Module):
    """A YOLO-style stem (3x3 / 2 on 3 channels, SiLU) and a second 3x3 / 2."""

    def __init__(self):
        super().__init__()
        self.c0 = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.SiLU())
        self.c1 = nn.Sequential(nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU())

    def forward(self, x):
        return self.c1(self.c0(x))


@pytest.mark.parametrize("s2d", [True, False])
def test_stem_space_to_depth_on_isa(tmp_path, s2d, monkeypatch):
    """The stem lowered as space-to-depth (a 2x2 / 1 conv over [H/2 + 1, W/2 + 1, 12]) equals the
    model, as the plain 3x3 / 2 lowering does."""
    from opentpu import onnx_cnn as O, onnx_graph as OG
    from opentpu.isasim import lean_config
    monkeypatch.setattr(OG, "S2D_STEM", s2d)
    torch.manual_seed(0)
    p = tmp_path / "stem.onnx"
    torch.onnx.export(Stem().eval(), torch.randn(1, 3, 32, 48), str(p), opset_version=18,
                      input_names=["x"], output_names=["y"], dynamo=False)
    g = O.load(str(p))
    cfg = lean_config(DRAM_BYTES=1 << 26)
    lo = OG.build(g, cfg)
    assert (lo.inp in lo.plan.s2d) == s2d
    stem = lo.plan.ops[0]
    assert (stem.p["K"], stem.p["stride"], stem.p["pad"]) == ((2, 1, 0) if s2d else (3, 2, 1))
    x = np.random.default_rng(2).standard_normal((1, 3, 32, 48)).astype(np.float32)
    want = O.run(g, x)["y"]
    img = lo.plan.image(lo.plan.size, cfg.D)
    OG.put_input(lo, img, x)
    out = lo.plan.run_isa(cfg, img)
    got = OG.read_output(lo.plan, out, lo.outputs["y"])
    cos = float((got * want).sum() / np.linalg.norm(got) / np.linalg.norm(want))
    assert got.shape == want.shape
    assert cos > 0.999, cos


def test_space_to_depth_layout():
    from opentpu import onnx_graph as OG
    x = np.arange(4 * 6 * 2, dtype=np.float32).reshape(4, 6, 2)
    z = OG.space_to_depth(x)
    assert z.shape == (3, 4, 8)
    for j in range(3):
        for k in range(4):
            for di in range(2):
                for dj in range(2):
                    h, w = 2 * j + di - 1, 2 * k + dj - 1
                    v = x[h, w] if 0 <= h < 4 and 0 <= w < 6 else np.zeros(2)
                    assert np.array_equal(z[j, k, (di * 2 + dj) * 2:(di * 2 + dj + 1) * 2], v)
