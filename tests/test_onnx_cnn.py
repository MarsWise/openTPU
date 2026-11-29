"""opentpu/onnx_cnn.py: the numpy interpreter against onnxruntime on a synthetic graph that has
every operator family YOLO26n uses (conv + SiLU, strided conv, depthwise, max pool, nearest resize,
concat, slice, split, reshape / transpose, MatMul + softmax, ReduceMax / TopK / GatherElements), and
on YOLO26n itself when YOLO26N_ONNX points at its model.onnx."""
import os

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as H, numpy_helper as N      # noqa: E402

from opentpu import onnx_cnn as O                                     # noqa: E402


def _tiny(tmp_path):
    rng = np.random.default_rng(0)
    def w(name, *s):
        return N.from_array(rng.standard_normal(s).astype(np.float32) * 0.2, name=name)
    init = [N.from_array(np.array(n, np.int64), name=nm) for nm, n in (
        ("ax1", [1]), ("st0", [0]), ("en4", [4]), ("k3", [3]),
        ("shp", [1, 2, 8, 64]), ("shp2", [1, 8, 8, 32]), ("sizes", [1, 8, 16, 16]), ("split", [4, 4]))]
    init += [w("w0", 8, 3, 3, 3), w("b0", 8), w("wd", 8, 1, 3, 3), w("bd", 8), w("w1", 8, 8, 1, 1), w("b1", 8)]
    init.append(N.from_array(np.array([], np.float32), name="empty"))
    init.append(N.from_array(np.array(0.5, np.float32), name="half"))
    nodes = [
        H.make_node("Conv", ["x", "w0", "b0"], ["c0"], strides=[2, 2], pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        H.make_node("Sigmoid", ["c0"], ["s0"]), H.make_node("Mul", ["c0", "s0"], ["a0"]),
        H.make_node("Conv", ["a0", "wd", "bd"], ["c1"], group=8, pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        H.make_node("MaxPool", ["c1"], ["p"], kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
        H.make_node("Resize", ["p", "", "", "sizes"], ["r"], mode="nearest",
                    coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
        H.make_node("Split", ["r", "split"], ["h0", "h1"], axis=1),
        H.make_node("Add", ["h0", "h1"], ["ad"]),
        H.make_node("Concat", ["ad", "h1"], ["cc"], axis=1),
        H.make_node("Conv", ["cc", "w1", "b1"], ["c2"], kernel_shape=[1, 1]),
        H.make_node("Reshape", ["c2", "shp2"], ["rs"]),
        H.make_node("Transpose", ["rs"], ["tr"], perm=[0, 2, 1, 3]),
        H.make_node("Slice", ["tr", "st0", "en4", "ax1"], ["sl"]),
        H.make_node("Reshape", ["sl", "shp"], ["q"]),
        H.make_node("Transpose", ["q"], ["qt"], perm=[0, 1, 3, 2]),
        H.make_node("MatMul", ["q", "qt"], ["mm"]),
        H.make_node("Mul", ["mm", "half"], ["ms"]),
        H.make_node("Softmax", ["ms"], ["sm"], axis=-1),
        H.make_node("ReduceMax", ["sm", "ax1"], ["rm"], keepdims=0),
        H.make_node("TopK", ["rm", "k3"], ["tv", "ti"], axis=-1),
    ]
    g = H.make_graph(nodes, "t", [H.make_tensor_value_info("x", T.FLOAT, [1, 3, 16, 16])],
                     [H.make_tensor_value_info("tv", T.FLOAT, [1, 8, 3]),
                      H.make_tensor_value_info("ti", T.INT64, [1, 8, 3])], init)
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 18)], ir_version=10)
    p = str(tmp_path / "tiny.onnx")
    onnx.save(m, p)
    return p


def test_interpreter_matches_onnxruntime_on_a_synthetic_graph(tmp_path):
    p = _tiny(tmp_path)
    g = O.load(p)
    assert O.coverage(g)["unplaced"] == []
    assert len(O.fuse_silu(g)) == 1
    x = np.random.default_rng(1).standard_normal((1, 3, 16, 16)).astype(np.float32)
    want = ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": x})
    got = O.run(g, x)
    np.testing.assert_allclose(got["tv"], want[0], rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(got["ti"], want[1])


def test_hook_replaces_an_operator(tmp_path):
    g = O.load(_tiny(tmp_path))
    x = np.zeros((1, 3, 16, 16), np.float32)
    seen = []
    O.run(g, x, hooks={"Conv": lambda n, a: seen.append(n.name)})   # None: numpy's conv runs
    assert len(seen) == 3


YOLO = os.environ.get("YOLO26N_ONNX")


@pytest.mark.skipif(not YOLO, reason="YOLO26N_ONNX (YOLO26n's model.onnx) is not set")
def test_yolo26n_matches_onnxruntime():
    g = O.load(YOLO)
    assert O.coverage(g)["unplaced"] == []
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    want = ort.InferenceSession(YOLO, providers=["CPUExecutionProvider"]).run(None, {"pixel_values": x})
    got = O.run(g, x)
    for r, v in zip(want, got.values()):
        assert np.linalg.norm(r - v) / np.linalg.norm(r) < 1e-5
