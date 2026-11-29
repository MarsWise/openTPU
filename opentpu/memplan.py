"""DRAM planner for several models on one card (4 GiB of DDR3 on the YPCB-00338).

A model needs three regions in the card's DRAM: its weights (read-only, big), its activation arena
(`Graph.top` after liveness reuse, rewritten by every run) and its KV / state (per slot). Two
models can share the card in three ways, and this module decides which and what it costs:

  * RESIDENT: both fit side by side -> disjoint address ranges, no traffic between runs.
  * SWAP: they do not; the least recently used evictable model's weights are dropped and the next
    model's are streamed in over PCIe (host -> card) before it runs. Arena and KV of a model that is
    not running are not kept (they are rebuilt), pinned models are never evicted.
  * REFUSED: a single model larger than the budget, or pinned models that do not fit together.

`plan()` lays the regions out (every start 4 KiB aligned; the lowest `reserve` bytes stay free for
the host's scratch and the program slots). `Scheduler` replays a request sequence with an LRU policy
and reports the bytes moved and the estimated time at the link's rate -- an ESTIMATE from the sizes
and an assumed rate (`h2c_gbs`), not a measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ALIGN = 4096
GiB = 1 << 30


def _up(n: int, a: int = ALIGN) -> int:
    return -(-int(n) // a) * a


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Model:
    name: str
    weights: int                 # bytes streamed in when the model is brought in
    arena: int = 0               # activation arena while the model runs
    kv: int = 0                  # KV cache / recurrent state (all slots)
    pinned: bool = False         # never evicted

    @property
    def running(self) -> int:
        return _up(self.weights) + _up(self.arena) + _up(self.kv)


@dataclass
class Placement:
    model: Model
    base: int
    weights_at: int
    arena_at: int
    kv_at: int

    @property
    def end(self) -> int:
        return self.base + self.model.running


def plan(models: list[Model], capacity: int = 4 * GiB, reserve: int = 64 << 20) -> list[Placement]:
    """All `models` side by side (RESIDENT), or PlanError naming what does not fit."""
    out, at = [], _up(reserve)
    for m in sorted(models, key=lambda m: (not m.pinned, -m.running, m.name)):
        w, a, k = at, at + _up(m.weights), at + _up(m.weights) + _up(m.arena)
        p = Placement(m, at, w, a, k)
        at = p.end
        out.append(p)
    if at > capacity:
        raise PlanError(f"{len(models)} models need {at / GiB:.2f} GiB, the card has {capacity / GiB:.2f} GiB: "
                        + ", ".join(f"{p.model.name} {p.model.running / GiB:.2f}" for p in out))
    return out


@dataclass
class Scheduler:
    """LRU swapping of the models' weights; arena + KV are rebuilt on every switch (not moved)."""
    capacity: int = 4 * GiB
    reserve: int = 64 << 20
    h2c_gbs: float = 1.0                 # assumed host->card rate, GB/s (not measured here)
    models: dict = field(default_factory=dict)
    resident: list = field(default_factory=list)       # names, least recently used first
    moved: int = 0
    log: list = field(default_factory=list)

    def add(self, m: Model) -> None:
        if m.running > self.capacity - _up(self.reserve):
            raise PlanError(f"{m.name} alone needs {m.running / GiB:.2f} GiB of {self.capacity / GiB:.2f}")
        self.models[m.name] = m

    def _used(self, names) -> int:
        return _up(self.reserve) + sum(self.models[n].running for n in names)

    def run(self, name: str) -> dict:
        """Bring `name` in (evicting LRU unpinned models until it fits) and mark it running."""
        if name not in self.models:
            raise PlanError(f"unknown model {name!r}")
        m = self.models[name]
        evicted, loaded = [], 0
        if name in self.resident:
            self.resident.remove(name)
        else:
            loaded = _up(m.weights)
        while self._used([n for n in self.resident] + [name]) > self.capacity:
            victim = next((n for n in self.resident if not self.models[n].pinned), None)
            if victim is None:
                raise PlanError(f"cannot bring in {name}: the rest is pinned "
                                f"({[n for n in self.resident]})")
            self.resident.remove(victim)
            evicted.append(victim)
        self.resident.append(name)
        self.moved += loaded
        rec = {"model": name, "loaded_bytes": loaded, "evicted": evicted,
               "est_seconds": loaded / (self.h2c_gbs * 1e9)}
        self.log.append(rec)
        return rec

    def report(self) -> str:
        t = sum(r["est_seconds"] for r in self.log)
        return (f"{len(self.log)} runs, {self.moved / GiB:.2f} GiB of weights moved, "
                f"est. {t:.1f} s at {self.h2c_gbs} GB/s (ESTIMATE from sizes; not a measurement)")
