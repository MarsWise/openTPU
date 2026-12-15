# ONNX operator coverage of openTPU (onnx 1.23.2, default domain: 203 operators)

SOURCE INSPECTION: tools/onnx_audit.py TABLE against this tree; not a conformance run.

| class | operators |
|---|---|
| DEVICE | 17 |
| LAYOUT | 28 |
| KERNEL | 72 |
| COMPOSITE | 40 |
| INT | 19 |
| CONTROL | 4 |
| DYNAMIC | 3 |
| HOST_IO | 1 |
| UNSUPPORTED | 19 |

## DEVICE (17)

Add, Conv, Div, GatherElements, Gemm, GlobalAveragePool, MatMul, MaxPool, Mul, ReduceMax, Relu, Resize, Sigmoid, Softmax, Sub, TopK, Transpose

## LAYOUT (28)

BlackmanWindow, Cast, CastLike, CenterCropPad, Concat, Constant, ConstantOfShape, DepthToSpace, Dropout, Expand, EyeLike, Flatten, HammingWindow, HannWindow, Identity, MelWeightMatrix, Pad, Range, Reshape, ReverseSequence, Shape, Size, Slice, SpaceToDepth, Split, Squeeze, Tile, Unsqueeze

## KERNEL (72)

Abs, And, ArgMax, ArgMin, Atan, Attention, AveragePool, BatchNormalization, CausalConvWithState, Clip, ConvInteger, ConvTranspose, Cos, CumSum, DeformConv, DequantizeLinear, DynamicQuantizeLinear, Equal, Exp, Gather, Gelu, GlobalMaxPool, Greater, GreaterOrEqual, GridSample, GroupNormalization, HardSigmoid, HardSwish, Hardmax, InstanceNormalization, LSTM, LayerNormalization, LeakyRelu, Less, LessOrEqual, Log, LogSoftmax, MatMulInteger, Max, Mean, Min, Mish, Neg, NonMaxSuppression, Not, Or, PRelu, QLinearConv, QLinearMatMul, QuantizeLinear, RMSNormalization, RandomNormal, RandomNormalLike, RandomUniform, RandomUniformLike, Reciprocal, ReduceL2, ReduceMean, ReduceMin, ReduceSum, ReduceSumSquare, RotaryEmbedding, Sin, Softplus, Sqrt, Sum, SwiGLU, Swish, Tanh, Upsample, Where, Xor

## COMPOSITE (40)

Acos, Acosh, AffineGrid, Asin, Asinh, Atanh, Bernoulli, Celu, Col2Im, Cosh, DFT, Einsum, Elu, Erf, GRU, GatherND, GlobalLpPool, LRN, LinearAttention, LpNormalization, LpPool, MaxRoiPool, MeanVarianceNormalization, Multinomial, OneHot, Pow, RNN, ReduceL1, ReduceLogSum, ReduceLogSumExp, RoiAlign, STFT, Selu, Shrink, Sign, Sinh, Softsign, Tan, ThresholdedRelu, Trilu

## INT (19)

BitCast, BitShift, BitwiseAnd, BitwiseNot, BitwiseOr, BitwiseXor, Ceil, CumProd, Floor, IsInf, IsNaN, MaxUnpool, Mod, ReduceProd, Round, Scatter, ScatterElements, ScatterND, TensorScatter

## CONTROL (4)

If, Loop, Scan, SequenceMap

## DYNAMIC (3)

Compress, NonZero, Unique

## HOST_IO (1)

ImageDecoder

## UNSUPPORTED (19)

ConcatFromSequence, Det, NegativeLogLikelihoodLoss, Optional, OptionalGetElement, OptionalHasElement, RegexFullMatch, SequenceAt, SequenceConstruct, SequenceEmpty, SequenceErase, SequenceInsert, SequenceLength, SoftmaxCrossEntropyLoss, SplitToSequence, StringConcat, StringNormalizer, StringSplit, TfIdfVectorizer

## What this is not (2026-12-15)

- The DEVICE row is the ONNX importer (`opentpu/onnx_device.py`, YOLO26n 238/238 and ResNet-18 48/48
  operators on the card, PHYSICAL FPGA VERIFIED in VERIFIED_RESULTS.csv). KERNEL means the arithmetic exists
  in another path of this tree (LLM engines, resident graphs, `opentpu/torchdev.py`), not that an arbitrary
  ONNX graph using it runs.
- Matmul and conv quantize activations to int8 on the MXU: an fp32 ONNX graph runs within a cosine
  tolerance, not bit-exact.
- The VPU has no integer or bitwise arithmetic (the INT class).
- No ONNX Runtime execution provider, no `torch.compile` backend, no PyTorch PrivateUse1 device: none of
  these exist in this tree. `torchdev.device_ops` hooks selected torch ops (vector ops from 1024 elements,
  `min_elems`) for the model families it was written for.
- Per-model audit: `python tools/onnx_audit.py MODEL.onnx` (exit 2 if any node is outside DEVICE / LAYOUT).
