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
