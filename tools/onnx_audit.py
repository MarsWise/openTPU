"""ONNX auditor: what of an ONNX model the openTPU card runs today, and what every standard ONNX operator
would take. SOURCE INSPECTION: a static table of this tree's importer (opentpu/onnx_device.py), kernels
(opentpu/kernels/) and VPU / MXU instructions (docs/isa.md); nothing is executed, a model file is only
parsed (protobuf, its external weight data not read).

    python tools/onnx_audit.py MODEL.onnx [--md OUT.md]   # the model's operators by class, conditions, dtypes
    python tools/onnx_audit.py --catalog [--md OUT.md]    # every operator of the installed onnx's default domain

Classes (CLASSES): DEVICE the importer runs it on the card now (under its conditions, NOTES); LAYOUT no
arithmetic (shape, copy, constant): the host lays it out in the importer today, the device's DMA
addressing is the target; KERNEL an existing kernel or instruction computes it in another path of this
tree (LLM, resident graphs, torchdev), not wired to the ONNX importer: software work; COMPOSITE
expressible with existing instructions, no kernel yet: software work; INT needs integer or bitwise
arithmetic the fp32 VPU does not have: constant-folded on the host when its inputs are static, else an
integer VPU (RTL) or exact fp32 emulation below 2^24; CONTROL If / Loop / Scan: a static trip count maps
to LOOP / HALT CHAIN, a data-dependent branch does not; DYNAMIC an output shape that depends on the data:
a bounded (padded) form is needed; HOST_IO allowed on the host by the FPGA-only boundary (decoding a
file); UNSUPPORTED strings, sequences, optionals, training losses, rarely used.

Exit status of an audit: 0 when every node is DEVICE or LAYOUT, 2 otherwise (the strict FPGA-only
answer: the importer would not run the whole model on the card today), 1 on an error."""
from __future__ import annotations

import argparse
import collections
import sys

CLASSES = ("DEVICE", "LAYOUT", "KERNEL", "COMPOSITE", "INT", "CONTROL", "DYNAMIC", "HOST_IO",
           "UNSUPPORTED")


def _cls(names: str, c: str) -> dict:
    return {n: c for n in names.split()}


TABLE: dict[str, str] = {}
# the ONNX importer's device hooks (onnx_device.DeviceRun.hooks; YOLO26n 238/238, ResNet-18 48/48 on the card)
TABLE |= _cls("Conv Relu Sigmoid Mul Add Sub Div MaxPool Resize Softmax ReduceMax TopK GatherElements "
              "GlobalAveragePool Gemm MatMul Transpose", "DEVICE")
TABLE |= _cls("Reshape Flatten Squeeze Unsqueeze Concat Slice Split Tile Expand Identity Dropout Constant "
              "ConstantOfShape Shape Size Pad DepthToSpace SpaceToDepth EyeLike Range CenterCropPad "
              "ReverseSequence MelWeightMatrix BlackmanWindow HammingWindow HannWindow Cast CastLike",
              "LAYOUT")
TABLE |= _cls("LayerNormalization RMSNormalization GroupNormalization InstanceNormalization "
              "BatchNormalization Gelu Tanh Exp Log Sqrt Reciprocal Abs Neg Sin Cos Atan Softplus Mish Swish "
              "Max Min Sum Mean Clip LeakyRelu PRelu HardSigmoid HardSwish ReduceSum ReduceMean "
              "ReduceSumSquare ReduceL2 ReduceMin ArgMax ArgMin Where Equal Greater Less GreaterOrEqual "
              "LessOrEqual Not And Or Xor ConvTranspose AveragePool GlobalMaxPool LSTM RandomNormal "
              "RandomNormalLike RandomUniform RandomUniformLike GridSample Gather NonMaxSuppression CumSum "
              "Attention RotaryEmbedding SwiGLU LogSoftmax Hardmax DeformConv CausalConvWithState Upsample "
              "QuantizeLinear DequantizeLinear DynamicQuantizeLinear MatMulInteger ConvInteger QLinearConv "
              "QLinearMatMul", "KERNEL")
TABLE |= _cls("Pow Erf Elu Selu Celu Softsign ThresholdedRelu Shrink Sign Sinh Cosh Tan Asin Acos Asinh "
              "Acosh Atanh LRN LpNormalization GlobalLpPool LpPool ReduceL1 ReduceLogSum ReduceLogSumExp "
              "MeanVarianceNormalization Einsum GRU RNN LinearAttention DFT STFT AffineGrid Col2Im "
              "MaxRoiPool RoiAlign OneHot Trilu Multinomial Bernoulli GatherND", "COMPOSITE")
TABLE |= _cls("BitShift BitwiseAnd BitwiseOr BitwiseXor BitwiseNot BitCast Mod Floor Ceil Round IsNaN IsInf "
              "ReduceProd CumProd MaxUnpool Scatter ScatterElements ScatterND TensorScatter", "INT")
TABLE |= _cls("If Loop Scan SequenceMap", "CONTROL")
TABLE |= _cls("NonZero Unique Compress", "DYNAMIC")
TABLE |= _cls("ImageDecoder", "HOST_IO")
TABLE |= _cls("Optional OptionalGetElement OptionalHasElement SequenceAt SequenceConstruct SequenceEmpty "
              "SequenceErase SequenceInsert SequenceLength SplitToSequence ConcatFromSequence StringConcat "
              "StringNormalizer StringSplit RegexFullMatch TfIdfVectorizer Det NegativeLogLikelihoodLoss "
              "SoftmaxCrossEntropyLoss", "UNSUPPORTED")

NOTES = {
    "Conv": "groups 1 (MXU conv2d) or depthwise (VPU); square kernel, equal strides and pads, dilation 1; "
            "activations int8 on the MXU",
    "Resize": "nearest x2 on the device; bilinear is kernels/resize.py (KERNEL)",
    "MatMul": "activations quantized to int8 on the MXU (not fp32-exact); attention chains as one sdpa",
    "Gemm": "as MatMul", "Transpose": "inside an attention chain; elsewhere host layout",
    "Softmax": "last axis", "TopK": "kernels/sort.py (bitonic CSWP)",
    "Cast": "float16 / bfloat16 -> fp32 at load; a cast to an integer type is INT",
    "BatchNormalization": "the importer expects it folded into the conv (onnxsim / export with fusion); "
                          "a standalone one is an affine (AFF)",
    "RandomNormal": "V_RAND + Box-Muller: the device's generator, not onnxruntime's numbers",
    "NonMaxSuppression": "kernels/nms_fpga.py; the number of boxes kept is bounded",
    "Floor": "exact fp32 rounding trick below 2^23", "Mod": "fmod on floats is COMPOSITE",
    "Scatter": "static indices: layout; data-dependent: no scatter engine",
    "Loop": "static trip count: LOOP / HALT CHAIN; data-dependent condition: not on the device",
    "If": "constant condition: folded; data-dependent: not on the device",
    "QLinearConv": "MXU int8 native; zero points folded into a bias",
    "Einsum": "common contractions -> MatMul + layout",
}


def classify(op: str, domain: str = "") -> str:
    if domain not in ("", "ai.onnx"):
        return "UNSUPPORTED"
    return TABLE.get(op, "UNSUPPORTED")


def catalog() -> list:
    """[(op, class)] of every operator of the installed onnx's default domain."""
    from onnx import defs
    names = sorted({s.name for s in defs.get_all_schemas() if s.domain in ("", "ai.onnx")})
    return [(n, TABLE.get(n, "UNCLASSIFIED")) for n in names]


def _conv_ok(node, init) -> str | None:
    """None when the importer's conv kernels take this Conv, else why not."""
    a = {x.name: x for x in node.attribute}
    get = (lambda k, d: list(a[k].ints) if k in a else d)
    grp = a["group"].i if "group" in a else 1
    if any(d != 1 for d in get("dilations", [1, 1])):
        return "dilation"
    st, pads = get("strides", [1, 1]), get("pads", [0, 0, 0, 0])
    if len(set(st)) > 1 or len(set(pads)) > 1:
        return "unequal strides / pads"
    w = init.get(node.input[1])
    if w is None and grp != 1:
        return f"groups {grp}, weight not an initializer: depthwise not provable"
    if w is not None:
        dims = list(w.dims)
        if len(dims) != 4:
            return f"{len(dims) - 2}-D conv"
        if dims[2] != dims[3]:
            return "non-square kernel"
        if grp != 1 and not (dims[1] == 1 and grp == dims[0]):
            return f"grouped conv (groups {grp})"
    return None


def audit(path: str) -> dict:
    import onnx
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    rows = collections.OrderedDict()
    for n in g.node:
        c = classify(n.op_type, n.domain)
        why = ""
        if n.op_type == "Conv" and c == "DEVICE":
            why = _conv_ok(n, init) or ""
            if why:
                c = "KERNEL" if why in ("dilation", "unequal strides / pads") else "COMPOSITE"
        if n.op_type == "Resize" and c == "DEVICE":
            mode = next((x.s.decode() for x in n.attribute if x.name == "mode"), "nearest")
            if mode != "nearest":
                c, why = "KERNEL", f"mode {mode}"
        key = (n.op_type if not n.domain else f"{n.domain}:{n.op_type}", c, why)
        rows[key] = rows.get(key, 0) + 1
    by = collections.Counter()
    for (op, c, _), k in rows.items():
        by[c] += k
    dt = collections.Counter(onnx.TensorProto.DataType.Name(t.data_type) for t in g.initializer)
    dyn = [i.name for i in g.input if i.name not in init and any(
        d.dim_param or (not d.dim_value) for d in i.type.tensor_type.shape.dim)]
    opset = {o.domain or "ai.onnx": o.version for o in m.opset_import}
    return dict(path=path, nodes=len(g.node), rows=rows, by=by, dtypes=dt, dynamic=dyn, opset=opset,
                params=sum(_numel(t) for t in g.initializer))


def _numel(t) -> int:
    n = 1
    for d in t.dims:
        n *= d
    return n


def report(a: dict) -> str:
    L = [f"# ONNX audit: {a['path']}", "",
         f"opset {a['opset']}; {a['nodes']} nodes; {a['params'] / 1e6:.1f} M parameters in initializers "
         f"(inline ones; external data not read); initializer types {dict(a['dtypes'])}",
         f"dynamic graph inputs (compiled per shape): {a['dynamic'] or 'none'}", "",
         "| class | nodes |", "|---|---|"]
    for c in CLASSES:
        if a["by"].get(c):
            L.append(f"| {c} | {a['by'][c]} |")
    L += ["", "| operator | class | nodes | condition / note |", "|---|---|---|---|"]
    for (op, c, why), k in sorted(a["rows"].items(), key=lambda kv: (CLASSES.index(kv[0][1]), kv[0][0])):
        L.append(f"| {op} | {c} | {k} | {why or NOTES.get(op.split(':')[-1], '')} |")
    on = a["by"].get("DEVICE", 0) + a["by"].get("LAYOUT", 0)
    L += ["", f"Today through tools' ONNX importer (opentpu/onnx_device.py): {a['by'].get('DEVICE', 0)} of "
          f"{a['nodes']} nodes on the device, {a['by'].get('LAYOUT', 0)} layout; "
          + ("the whole graph maps." if on == a["nodes"] else
             f"{a['nodes'] - on} need software (KERNEL / COMPOSITE) or are INT / CONTROL / DYNAMIC / "
             "UNSUPPORTED: the importer stops in strict mode."),
          "", "Evidence class: SOURCE INSPECTION (a static table; nothing executed)."]
    return "\n".join(L)


def catalog_report() -> str:
    cat = catalog()
    by = collections.Counter(c for _, c in cat)
    import onnx
    L = [f"# ONNX operator coverage of openTPU (onnx {onnx.__version__}, default domain: {len(cat)} operators)",
         "", "SOURCE INSPECTION: tools/onnx_audit.py TABLE against this tree; not a conformance run.", "",
         "| class | operators |", "|---|---|"]
    for c in CLASSES + ("UNCLASSIFIED",):
        if by.get(c):
            L.append(f"| {c} | {by[c]} |")
    for c in CLASSES + ("UNCLASSIFIED",):
        ops = [n for n, k in cat if k == c]
        if ops:
            L += ["", f"## {c} ({len(ops)})", "", ", ".join(ops)]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--catalog", action="store_true")
    ap.add_argument("--md", help="write the report there too")
    a = ap.parse_args(argv)
    if a.catalog:
        text, rc = catalog_report(), 0
    elif a.model:
        r = audit(a.model)
        text = report(r)
        rc = 0 if r["by"].get("DEVICE", 0) + r["by"].get("LAYOUT", 0) == r["nodes"] else 2
    else:
        ap.error("a model, or --catalog")
    print(text)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
