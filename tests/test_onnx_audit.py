"""tools/onnx_audit.py: the ONNX operator table covers the installed onnx's default domain, and a model's
nodes are classed under the importer's conv conditions."""
import importlib.util
import pathlib

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import helper, numpy_helper, TensorProto  # noqa: E402

_p = pathlib.Path(__file__).resolve().parents[1] / "tools" / "onnx_audit.py"
_s = importlib.util.spec_from_file_location("onnx_audit", _p)
OA = importlib.util.module_from_spec(_s)
_s.loader.exec_module(OA)


def test_catalog_classifies_every_standard_operator():
    cat = OA.catalog()
    assert len(cat) > 150
    assert [n for n, c in cat if c == "UNCLASSIFIED"] == []
    assert set(OA.TABLE.values()) <= set(OA.CLASSES)


def _model(path, convs, extra=()):
    nodes, inits = [], []
    x = "x"
    for i, (k, grp, cin, cout, dil) in enumerate(convs):
        w = f"w{i}"
        inits.append(numpy_helper.from_array(np.zeros((cout, cin // grp, k, k), np.float32), w))
        nodes.append(helper.make_node("Conv", [x, w], [f"c{i}"], group=grp, dilations=[dil, dil],
                                      pads=[k // 2] * 4, strides=[1, 1]))
        x = f"c{i}"
    for i, op in enumerate(extra):
        nodes.append(helper.make_node(op, [x], [f"e{i}"]))
        x = f"e{i}"
    g = helper.make_graph(nodes, "t", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 16, 16])],
                          [helper.make_tensor_value_info(x, TensorProto.FLOAT, None)], inits)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    return str(path)


def test_audit_all_device(tmp_path):
    p = _model(tmp_path / "a.onnx", [(3, 1, 8, 8, 1), (3, 8, 8, 8, 1)], ["Relu", "Sigmoid"])
    a = OA.audit(p)
    assert a["by"] == {"DEVICE": 4}
    assert OA.main([p]) == 0


def test_audit_conditions_and_classes(tmp_path):
    p = _model(tmp_path / "b.onnx", [(3, 1, 8, 8, 2), (3, 2, 8, 8, 1)], ["Erf", "Floor", "NonZero"])
    a = OA.audit(p)
    rows = {(op, c): why for (op, c, why) in a["rows"]}
    assert rows[("Conv", "KERNEL")] == "dilation"
    assert rows[("Conv", "COMPOSITE")].startswith("grouped conv")
    assert a["by"]["COMPOSITE"] == 2 and a["by"]["INT"] == 1 and a["by"]["DYNAMIC"] == 1
    assert OA.main([p, "--md", str(tmp_path / "r.md")]) == 2
    assert "SOURCE INSPECTION" in (tmp_path / "r.md").read_text()
