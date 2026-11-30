"""onnx_device: the convolutions of a synthetic YOLO-like graph (conv + SiLU strided, depthwise,
pointwise) on the ISA simulator, the rest through the numpy interpreter: the outputs against the
all-numpy run (int8 weights and activations: relative error), and the placement report."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
from opentpu import onnx_cnn as O, onnx_device as OD, strict as ST      # noqa: E402
from opentpu.isasim import lean_config                                   # noqa: E402

_spec = importlib.util.spec_from_file_location("t_onnx_cnn", Path(__file__).with_name("test_onnx_cnn.py"))
_t = importlib.util.module_from_spec(_spec)
sys.modules["t_onnx_cnn"] = _t
_spec.loader.exec_module(_t)


def test_convs_on_the_isa_match_numpy_and_the_report_is_honest(tmp_path):
    g = O.load(_t._tiny(tmp_path))
    x = np.random.default_rng(3).standard_normal((1, 3, 16, 16)).astype(np.float32)
    want = O.run(g, x)
    dr = OD.DeviceRun(g, OD.Launcher(lean_config()), ops=False)
    got = O.run(g, x, hooks=dr.hooks())
    # (the graph ends in TopK of softmax rows: compare the values, which the convs perturb a little)
    rel = np.linalg.norm(got["tv"] - want["tv"]) / np.linalg.norm(want["tv"])
    assert rel < 0.05, rel
    assert dr.L.programs == 3
    assert dr.device_macs == dr.total_macs > 0
    assert dr.device_ops["Conv (MXU conv2d)"] == 2 and dr.device_ops["Conv (VPU depthwise2d)"] == 1
    pl = ST.Placement("t", "")
    dr.placement(pl)
    assert pl.devs["Conv (MXU conv2d)"] == 2 and pl.devs["Conv (VPU depthwise2d)"] == 1
    assert "NOT fully FPGA-executed" in pl.report()              # MaxPool, Add, Softmax ... on the host
    strict = ST.Placement("t", "strict")
    with pytest.raises(ST.StrictFpgaError, match=r'[0-9]+ host step'):
        dr.placement(strict)


def test_ops_on_the_device_too(tmp_path):
    """With ops: MaxPool / Add / Softmax ... of the tiny graph run as kernels; only TopK stays on the host."""
    g = O.load(_t._tiny(tmp_path))
    x = np.random.default_rng(3).standard_normal((1, 3, 16, 16)).astype(np.float32)
    want = O.run(g, x)
    dr = OD.DeviceRun(g, OD.Launcher(lean_config()))
    got = O.run(g, x, hooks=dr.hooks())
    rel = np.linalg.norm(got["tv"] - want["tv"]) / np.linalg.norm(want["tv"])
    assert rel < 0.05, rel
    assert dr.L.programs > 3 and dr.dev_nodes
    pl = ST.Placement("t", "")
    dr.placement(pl)
    for k in dr.dev_nodes:                                   # what ran is what the placement says
        assert k in pl.devs, k
    assert not any("MaxPool" in h or "Softmax" in h for h in pl.report().splitlines() if "host" in h)
