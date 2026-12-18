"""torchdev.Runner(base=...): a call's data placed from `base` up (an Engine's image below it on a shared card), the
results the same as from 0."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_runner_base_offsets_the_calls_data():
    from opentpu import torchdev as TD
    from opentpu.isasim import lean_config
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 128)
    x = torch.randn(5, 256)
    out = []
    for base in (0, 32 << 20):
        r = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 28), base=base)
        f = TD.DeviceLinear(lin, r, TD.Coverage())
        out.append(f(x).numpy())
        comp, _ = r._progs[next(iter(r._progs))][1], None
        addrs = [a for _, a in comp.layout.params.values() if isinstance(a, int)]
        assert min(addrs) >= base
    assert np.array_equal(out[0], out[1])
    r = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 28), base=(1 << 28) - (40 << 20))
    with pytest.raises(MemoryError):          # resident weights may not come down into the base's image
        TD.DeviceLinear(torch.nn.Linear(4096, 8192), r, TD.Coverage())(torch.randn(1, 4096))


def test_argmax_on_the_device_under_device_ops():
    """torch.argmax over the last dimension inside device_ops: VOP ARGMAX (resident.argmax_rows_k), the first maximum as
    torch's, keepdim honoured; a whole-tensor argmax (no dim) stays torch's."""
    from opentpu import torchdev as TD
    from opentpu.isasim import lean_config
    r, cov = TD.Runner("isa", cfg=lean_config()), TD.Coverage()
    torch.manual_seed(1)
    x = torch.randn(70, 3000)
    x[3, 11] = x[3, 2000] = 99.0
    with TD.device_ops(r, cov, min_elems=1):
        a, b, c = torch.argmax(x, dim=-1), x.argmax(-1, keepdim=True), x.argmax()
    assert torch.equal(a, x.argmax(-1)) and int(a[3]) == 11 and b.shape == (70, 1) and int(c) == int(x.argmax())
    assert cov.delems["argmax"] == 2 * 70 * 3000        # (a and b; c is the host's)


def test_reductions_softmax_log_on_the_device():
    """sum / mean / amax / logsumexp / softmax over any one dim (moved last: a layout copy) and log, under device_ops:
    the VPU's row reductions, against torch's."""
    from opentpu import torchdev as TD
    from opentpu.isasim import lean_config
    r, cov = TD.Runner("isa", cfg=lean_config()), TD.Coverage()
    torch.manual_seed(0)
    x = torch.randn(3, 5, 4) * 3
    fs = [lambda t: t.sum(-1), lambda t: t.mean(dim=-1, keepdim=True), lambda t: torch.amax(t, dim=1),
          lambda t: torch.logsumexp(t, dim=-2, keepdim=True), lambda t: torch.softmax(t, dim=-1),
          lambda t: torch.nn.functional.softmax(t, dim=1), lambda t: torch.log(t.abs() + 1)]
    with TD.device_ops(r, cov, min_elems=1):
        got = [f(x) for f in fs]
    for g, f in zip(got, fs):
        w = f(x)
        assert g.shape == w.shape and float((g - w).abs().max()) < 1e-5
    assert {"sum", "mean", "amax", "logsumexp", "softmax", "log"} <= set(cov.delems)
