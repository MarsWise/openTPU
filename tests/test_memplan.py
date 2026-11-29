import pytest
from opentpu import memplan as M

GiB = M.GiB


def test_plan_places_disjoint_aligned_ranges():
    ms = [M.Model("a", 1 * GiB, 100 << 20, 50 << 20, pinned=True), M.Model("b", 1 * GiB, 10 << 20), M.Model("c", 300 << 20)]
    ps = M.plan(ms, capacity=4 * GiB)
    ends = sorted((p.base, p.end) for p in ps)
    for (b0, e0), (b1, _) in zip(ends, ends[1:]):
        assert e0 <= b1
    assert all(p.base % M.ALIGN == 0 and p.weights_at % M.ALIGN == 0 and p.kv_at % M.ALIGN == 0 for p in ps)
    assert ps[0].model.name == "a"                # pinned first


def test_plan_refuses_what_does_not_fit_and_names_sizes():
    with pytest.raises(M.PlanError, match="models need"):
        M.plan([M.Model("x", 3 * GiB), M.Model("y", 2 * GiB)], capacity=4 * GiB)


def test_scheduler_lru_evicts_unpinned_and_counts_traffic():
    s = M.Scheduler(capacity=4 * GiB, h2c_gbs=1.0)
    s.add(M.Model("llm", int(2.3 * GiB), 100 << 20, 100 << 20, pinned=True))
    s.add(M.Model("sd", int(1.0 * GiB), 200 << 20))
    s.add(M.Model("tts", int(0.6 * GiB), 50 << 20))
    assert s.run("llm")["loaded_bytes"] > 0
    assert s.run("sd")["evicted"] == []             # 2.3 + 1.0 + arenas fit in 4 GiB
    r = s.run("tts")                                 # does not fit beside both: sd is the LRU unpinned one
    assert r["evicted"] == ["sd"]
    assert s.run("llm")["loaded_bytes"] == 0         # still resident, only reordered
    assert s.run("sd")["loaded_bytes"] > 0           # was evicted, comes back over PCIe
    assert "ESTIMATE" in s.report()


def test_pinned_models_that_cannot_share_are_refused():
    s = M.Scheduler(capacity=4 * GiB)
    s.add(M.Model("a", 2 * GiB + (500 << 20), pinned=True))
    s.add(M.Model("b", 1 * GiB + (700 << 20), pinned=True))
    s.run("a")
    with pytest.raises(M.PlanError, match="pinned"):
        s.run("b")


def test_single_model_larger_than_the_card_is_refused():
    with pytest.raises(M.PlanError, match="alone needs"):
        M.Scheduler(capacity=4 * GiB).add(M.Model("big", 5 * GiB))
