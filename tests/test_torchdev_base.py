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
