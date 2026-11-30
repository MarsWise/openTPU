"""onnx_device: the operators between the convolutions on the ISA simulator against numpy."""
import numpy as np
import pytest

pytest.importorskip("onnx")
from opentpu import onnx_cnn as O, onnx_device as OD    # noqa: E402
from opentpu.isasim import lean_config                   # noqa: E402


@pytest.fixture(scope="module")
def dr():
    g = O.Graph([], {}, {}, ["x"], [])
    return OD.DeviceRun(g, OD.Launcher(lean_config()))


def node(op, **at):
    return O.Node(op, "n", ["a", "b"], ["o"], at)


def close(got, want, tol=2e-3):
    assert got.shape == want.shape
    assert np.max(np.abs(got - want)) <= tol * max(1.0, float(np.max(np.abs(want)))), np.max(np.abs(got - want))


rng = np.random.default_rng(5)


@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div"])
def test_binary_tensor_and_broadcast(dr, op):
    f = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide}[op]
    a = rng.standard_normal((1, 6, 5, 7)).astype(np.float32)
    b = (rng.random((1, 6, 5, 7)) + 0.5).astype(np.float32)
    close(dr._bin(node(op), [a, b]), f(a, b))
    bb = (rng.random((1, 6, 1, 1)) + 0.5).astype(np.float32)
    close(dr._bin(node(op), [a, bb]), f(a, bb))


@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div"])
def test_binary_with_a_number(dr, op):
    f = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide}[op]
    a = rng.standard_normal((1, 4, 30)).astype(np.float32)
    c = np.float32(2.5)
    close(dr._bin(node(op), [a, np.asarray(c)]), f(a, c))
    if op != "Div":
        close(dr._bin(node(op), [np.asarray(c), a]), f(c, a))


def test_maxpool_matches_numpy(dr):
    x = rng.standard_normal((1, 6, 9, 9)).astype(np.float32)
    at = {"kernel_shape": [5, 5], "strides": [1, 1], "pads": [2, 2, 2, 2]}
    close(dr._maxpool(node("MaxPool", **at), [x]), O._maxpool(x, at), 1e-6)


def test_resize_nearest_x2(dr):
    x = rng.standard_normal((1, 5, 6, 4)).astype(np.float32)
    n = O.Node("Resize", "n", ["x", "", "s"], ["o"], {})
    got = dr._resize(n, [x, None, np.array([1, 1, 2, 2], np.float32)])
    close(got, O._resize_nearest(x, np.array([1, 1, 2, 2]), None), 1e-6)


def test_softmax_and_reducemax(dr):
    x = (rng.standard_normal((1, 2, 11, 40)) * 3).astype(np.float32)
    close(dr._softmax(node("Softmax", axis=-1), [x]), O._softmax(x, -1), 3e-3)
    y = rng.standard_normal((1, 30, 20)).astype(np.float32)
    got = dr._reducemax(node("ReduceMax", keepdims=0), [y, np.array([2])])
    close(got, y.max(axis=2), 1e-6)


def test_attention_chain_matches_numpy():
    """MatMul(q^T, k) -> Mul(scale) -> Softmax -> Transpose -> MatMul(v, .) as one sdpa launch."""
    H, Lq, dk, dv = 2, 24, 8, 16
    r = np.random.default_rng(9)
    qT = r.standard_normal((1, H, Lq, dk)).astype(np.float32)
    k = r.standard_normal((1, H, dk, Lq)).astype(np.float32)
    v = r.standard_normal((1, H, dv, Lq)).astype(np.float32)
    sc = np.float32(dk ** -0.5)
    N = O.Node
    nodes = [N("MatMul", "m1", ["qT", "k"], ["s"], {}), N("Mul", "mu", ["s", "c"], ["s2"], {}),
             N("Softmax", "sm", ["s2"], ["p"], {"axis": -1}),
             N("Transpose", "tr", ["p"], ["pt"], {"perm": [0, 1, 3, 2]}), N("MatMul", "m2", ["v", "pt"], ["o"], {})]
    shapes = {"qT": [1, H, Lq, dk], "k": [1, H, dk, Lq], "v": [1, H, dv, Lq], "s": [1, H, Lq, Lq],
              "s2": [1, H, Lq, Lq], "p": [1, H, Lq, Lq], "pt": [1, H, Lq, Lq], "o": [1, H, dv, Lq], "c": []}
    g = O.Graph(nodes, {"c": np.asarray(sc)}, shapes, ["qT"], ["o"])
    dr = OD.DeviceRun(g, OD.Launcher(lean_config()))
    assert list(dr.attn) == ["o"]
    env = {"qT": qT, "k": k, "v": v, "c": np.asarray(sc)}
    got = None
    for n in nodes:
        a = [env[i] for i in n.inputs]
        h = dr.hooks()[n.op]
        env[n.outputs[0]] = h(n, a)
    got = env["o"]
    p = O._softmax(np.matmul(qT, k) * sc, -1)
    want = np.matmul(v, np.transpose(p, (0, 1, 3, 2)))
    assert got.shape == want.shape == (1, H, dv, Lq)
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert rel < 0.05, rel                      # (int8 keys and values on the device)
    assert dr.device_ops["Attention (sdpa: QK^T, scale, softmax, PV)"] == 1


def test_topk_matches_onnx_with_ties(dr):
    x = rng.standard_normal((1, 500)).astype(np.float32)
    x[0, 7] = x[0, 400] = x.max() + 1.0                       # equal maxima: the lower index first
    n = O.Node("TopK", "t", ["a", "k"], ["v", "i"], {"axis": 1, "largest": 1, "sorted": 1})
    v, i = dr._topk(n, [x, np.array([20])])
    w, j = O._op(n, [x, np.array([20])])
    assert (v == w).all() and (i == j).all()
    assert i.dtype == np.int64


def test_gather_rows_by_tiled_indices(dr):
    x = rng.standard_normal((1, 60, 5)).astype(np.float32)
    rows = np.array([3, 59, 0, 17, 17], np.int64)
    idx = np.tile(rows[None, :, None], (1, 1, 5))
    n = O.Node("GatherElements", "g", ["a", "i"], ["o"], {"axis": 1})
    got = dr._gather(n, [x, idx])
    close(got, np.take_along_axis(x, idx, axis=1), 1e-7)
    assert dr._gather(n, [x, np.random.default_rng(0).integers(0, 60, (1, 5, 5))]) is None   # not a row gather: host
