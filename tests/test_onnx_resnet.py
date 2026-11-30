"""A ResNet-style graph (conv + BN folded + Relu fused, residual Add, MaxPool, GlobalAveragePool, Flatten, Gemm) from
torch's exporter, on the ISA simulator through onnx_device, against the numpy interpreter and torch itself."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
from opentpu import onnx_cnn as O, onnx_device as OD, strict as ST   # noqa: E402
from opentpu.isasim import lean_config                                # noqa: E402


class Block(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = torch.nn.Conv2d(c, c, 3, padding=1)
        self.b1 = torch.nn.BatchNorm2d(c)
        self.c2 = torch.nn.Conv2d(c, c, 3, padding=1)
        self.b2 = torch.nn.BatchNorm2d(c)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(self.b2(self.c2(y)) + x)


def tiny(tmp_path):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, 2, 1), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
                            torch.nn.MaxPool2d(3, 2, 1), Block(8), torch.nn.AdaptiveAvgPool2d(1),
                            torch.nn.Flatten(), torch.nn.Linear(8, 10)).eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
    p = tmp_path / "t.onnx"
    torch.onnx.export(m, torch.randn(1, 3, 32, 32), str(p), opset_version=18, input_names=["x"],
                      output_names=["y"], dynamo=False)
    return m, str(p)


def test_resnet_style_graph_on_the_isa(tmp_path):
    m, p = tiny(tmp_path)
    g = O.load(p)
    x = np.random.default_rng(1).standard_normal((1, 3, 32, 32)).astype(np.float32)
    want = m(torch.from_numpy(x)).detach().numpy()
    assert np.allclose(O.run(g, x)["y"], want, atol=1e-4)           # the numpy interpreter == torch
    dr = OD.DeviceRun(g, OD.Launcher(lean_config()))
    got = O.run(g, x, hooks=dr.hooks())["y"]
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert rel < 0.05, rel
    pl = ST.Placement("t", "")
    dr.placement(pl)
    a = ST.audit(pl, "tiny resnet", ecc=[(0, 0), (0, 0)])
    assert a["HOST COMPUTE OPERATORS"] == 0 and a["RESULT"] == "FPGA-NATIVE", a
    for k in dr.dev_nodes:
        assert k in pl.devs, k
