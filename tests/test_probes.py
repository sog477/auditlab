"""Probe mechanics: each probe must be the decision rule it says it is.

The replay probe already went through two rounds of this: it first used rank
correlation (invariant to any monotone transform, so it detected nothing), then
counted a NaN as a pass.  Both bugs made it *silently* useless -- it returned
"pass" for every case, which looks like a healthy green report.

So the tests here are mostly about **firing**, not about passing: a detector
that never fires is indistinguishable from a broken one.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def env():
    from auditlab.panel import Panel
    from auditlab.zoo.cases import build_zoo

    p = Panel()
    d = np.asarray(p.dates)
    pos = lambda s: int(np.searchsorted(d, np.datetime64(s, "D")))
    start, end = pos("2024-01-02"), pos("2026-10-16")
    cases = {c.key: c for c in build_zoo(p, end)}
    ctx0 = {"panel": p, "start": start, "end": end}
    sigs = {k: c.build(p, end) for k, c in cases.items()}
    return p, start, end, cases, sigs, ctx0


def ctx_for(env, key):
    _, _, _, cases, sigs, ctx0 = env
    return cases[key], dict(ctx0, signal=sigs[key])


# --------------------------------------------------------------------- #
# replay probe: must fire on leaks, must not fire on clean pipelines
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("key", ["ctrl_pure_noise", "ctrl_reversal", "ctrl_size"])
def test_replay_passes_controls(env, key):
    from auditlab import probes as PR
    c, ctx = ctx_for(env, key)
    for probe in (PR.probe_prefix_invariance, PR.probe_future_scramble):
        r = probe(c, ctx)
        assert r.passed, f"{key} x {r.key}: {r.detail}"


@pytest.mark.parametrize("key", ["fault_future_label", "fault_lookahead_1d",
                                 "fault_fullsample_z", "fault_tune_on_test"])
def test_replay_fires_on_leaks(env, key):
    from auditlab import probes as PR
    c, ctx = ctx_for(env, key)
    r = PR.probe_prefix_invariance(c, ctx)
    assert not r.passed, f"{key} not caught: {r.detail}"


def test_replay_detects_a_deleted_observation(env):
    """A pipeline that *drops* names using future information must fail too.

    This is the survivor-bias direction.  The probe originally only checked
    names present in *both* runs, so deleting observations was invisible: the
    truncated run scored names the full run had quietly dropped, and every
    shared name agreed, so the probe reported a clean replay.

    The mask must be derived from the panel the builder is *handed*.  Under
    truncation that is the survival list as of the cut date, which is a strict
    superset of the end-of-sample list -- so the full run is discovered to have
    deleted names it was still able to score at the decision date.
    """
    from auditlab import probes as PR
    from auditlab.zoo.cases import Case
    p, start, end, _, _, ctx0 = env

    def build(panel, e):
        last = min(e, np.asarray(panel.adj_close).shape[0] - 1)
        alive = np.isfinite(np.asarray(panel.adj_close)[last]) & (
            np.asarray(panel.amt)[last] > 0)
        x = np.ones((e + 1, panel.N))
        x[:, ~alive] = np.nan
        return x

    c = Case("t_drop", "faulty", "SURVIVOR", "t", "t", build)
    r = PR.probe_prefix_invariance(c, dict(ctx0, signal=build(p, end)))
    assert not r.passed, "deleting observations with hindsight went undetected"


def test_a_cached_universe_survives_replay_but_not_the_universe_probe(env):
    """Documenting a limit honestly: replay cannot see a mask that is a constant.

    If the survival list was computed once, before any replay, then re-running
    the code on a truncated panel reproduces it byte-for-byte -- the replay is
    *correctly* prefix-invariant, because the code never looks at the panel it
    is given.  No number of cut dates reveals it.

    That is exactly why the toolbox carries a second, independent probe.  The
    leak is in *which* names appear, and ``universe_lookahead`` reads that
    directly: the names that vanish are precisely the ones that stopped
    trading.  A test asserting replay catches this would be asserting something
    false; what matters is that the toolbox as a whole does.
    """
    from auditlab import probes as PR
    from auditlab.zoo.cases import Case
    p, start, end, _, _, ctx0 = env

    alive_full = np.isfinite(p.adj_close[end]) & (p.amt[end] > 0)

    def build(panel, e):
        x = np.ones((e + 1, panel.N))
        x[:, ~alive_full] = np.nan        # constant, computed once
        return x

    c = Case("t_cached", "faulty", "SURVIVOR", "t", "t", build)
    ctx = dict(ctx0, signal=build(p, end))
    assert PR.probe_prefix_invariance(c, ctx).passed, (
        "a constant mask is prefix-invariant by construction")
    assert not PR.probe_universe_lookahead(c, ctx).passed, (
        "the universe probe missed a constant survivor mask")


def test_replay_never_passes_by_accident(env):
    """A probe that passes everything is broken.  Require it to fire somewhere."""
    from auditlab import probes as PR
    _, _, _, cases, sigs, ctx0 = env
    fired = sum(not PR.probe_prefix_invariance(c, dict(ctx0, signal=sigs[c.key])).passed
                for c in cases.values())
    assert fired >= 3, "replay probe fires on almost nothing"


# --------------------------------------------------------------------- #
# free probes
# --------------------------------------------------------------------- #
def test_label_peek_fires_on_label_leak_and_not_on_controls(env):
    from auditlab import probes as PR
    c, ctx = ctx_for(env, "fault_future_label")
    assert not PR.probe_label_peek(c, ctx).passed
    for key in ("ctrl_reversal", "ctrl_size", "ctrl_pure_noise"):
        c, ctx = ctx_for(env, key)
        assert PR.probe_label_peek(c, ctx).passed, key


def test_stats_inflation_reads_the_claim(env):
    """The overlap fault is arithmetic, so the probe must read ``reported``."""
    from auditlab import probes as PR
    c, ctx = ctx_for(env, "fault_overlap")
    assert not PR.probe_stats_inflation(c, ctx).passed
    c, ctx = ctx_for(env, "ctrl_reversal")
    assert PR.probe_stats_inflation(c, ctx).passed


def test_stats_inflation_passes_when_nothing_is_claimed(env):
    """No claim is not the same as a false claim."""
    from auditlab import probes as PR
    from auditlab.zoo.cases import Case
    c, ctx = ctx_for(env, "fault_overlap")
    bare = Case(c.key, c.label, c.fault, c.title, c.description, c.build,
                horizon=c.horizon, reported={})
    assert PR.probe_stats_inflation(bare, ctx).passed


def test_structural_probes_mirror_exec_config(env):
    from auditlab import probes as PR
    for key, probe, attr in [
        ("fault_no_cost", PR.probe_declared_costs, "costs_zero"),
        ("fault_no_capacity", PR.probe_declared_capacity, "ignore_capacity"),
        ("fault_limit_fill", PR.probe_declared_limits, "ignore_limits"),
        ("fault_t0_exec", PR.probe_declared_timing, "t0_exec"),
    ]:
        c, ctx = ctx_for(env, key)
        assert getattr(c.exec_config, attr)
        assert not probe(c, ctx).passed, key


def test_universe_lookahead_fires_only_on_survivor(env):
    from auditlab import probes as PR
    results = {}
    for key in env[3]:
        c, ctx = ctx_for(env, key)
        results[key] = PR.probe_universe_lookahead(c, ctx).passed
    assert not results["fault_survivor"], "survivor bias not caught"
    assert results["ctrl_reversal"], "clean control flagged as survivor bias"


def test_stale_valuation_fires_only_on_stale(env):
    from auditlab import probes as PR
    fired = set()
    for key in env[3]:
        c, ctx = ctx_for(env, key)
        if not PR.probe_stale_valuation(c, ctx).passed:
            fired.add(key)
    assert fired == {"fault_stale_price"}, (
        f"stale-valuation probe fired on {sorted(fired)}")


def test_no_fault_is_left_undetectable(env):
    """Every fault in the zoo must be caught by at least one probe.

    This is the check the evolution cannot do for itself: a fault that no probe
    can see puts a hard ceiling on recall, and the search will happily converge
    to "good enough" without anyone noticing the ceiling is 10/11.
    """
    from auditlab import probes as PR
    p, start, end, cases, sigs, ctx0 = env
    faults = {c.fault for c in cases.values() if c.label == "faulty"}
    seen = set()
    for c in cases.values():
        if c.label != "faulty":
            continue
        ctx = dict(ctx0, signal=sigs[c.key])
        for fn in PR.ALL_PROBES.values():
            r = fn(c, ctx)
            if not r.passed:
                seen.add(c.fault)
    assert faults <= seen, f"no probe can detect: {sorted(faults - seen)}"


def test_cutoff_ties_fires_on_tied_books_and_never_on_controls(env):
    """The probe must fire on a genuinely tied book and on no clean pipeline.

    Three earlier versions of this probe detected nothing at all -- noise on the
    score, then noise on the panel, then a column-permuted rebuild (which a
    rank-based score is invariant to, so it inverted the verdicts).  That is the
    failure mode this module exists to prevent: a detector that never fires is
    indistinguishable from a broken one.

    ``fault_no_capacity`` also trips it, and that is correct rather than a leak:
    its book is 100 names with *zero* turnover, so every score in it is exactly
    equal and the membership really is settled by the tie-break.  The case has
    two defects, and this probe finds the second one.  What must never happen is
    firing on a control, so that is what the test pins.
    """
    from auditlab import probes as PR
    _, _, _, cases, _, _ = env
    fired = {k for k in cases
             if not PR.probe_cutoff_ties(*ctx_for(env, k)[:2]).passed}
    assert "fault_coarse_rank" in fired, "the tied book was not caught"
    clean = {k for k in fired if cases[k].label == "sound"}
    assert not clean, f"fired on clean pipelines: {sorted(clean)}"


# --------------------------------------------------------------------- #
# probe registry integrity
# --------------------------------------------------------------------- #
def test_registry_names_match_functions():
    from auditlab import probes as PR
    for registry in (PR.STRUCTURAL, PR.BEHAVIOURAL):
        for name, fn in registry.items():
            assert fn.__name__ == f"probe_{name}", (
                f"registry key {name!r} does not match {fn.__name__}")
    assert not (set(PR.STRUCTURAL) & set(PR.BEHAVIOURAL))


def test_free_probes_really_cost_nothing(env):
    _, _, _, cases, sigs, ctx0 = env
    from auditlab import probes as PR
    for name in PR.STRUCTURAL:
        for c in list(cases.values()):
            r = PR.ALL_PROBES[name](c, dict(ctx0, signal=sigs[c.key]))
            assert r.cost == 0, f"{name} is registered free but cost {r.cost}"
