"""The zoo must be labelled correctly, or every number downstream is noise.

This is the most important test file in the project.  The entire claim -- "the
harness can tell a real factor from a broken one" -- is a claim about
*classification*, and a classifier's evaluation is only as good as its labels.

Each test here pins one zoo case to the exact property that makes it sound or
faulty.  If a case stops being the thing it claims to be, this fires before the
evolution can learn to exploit it.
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
    return p, start, end, build_zoo(p, end)


def test_zoo_labels_are_complete(env):
    _, _, _, cases = env
    keys = [c.key for c in cases]
    assert len(keys) == len(set(keys)), "duplicate case keys"
    for c in cases:
        assert c.label in ("sound", "faulty"), c.key
        if c.label == "faulty":
            assert c.fault != "none", f"{c.key} is faulty but has no fault type"
        else:
            assert c.fault == "none", f"{c.key} is sound but declares {c.fault}"


def test_every_declared_fault_has_a_case(env):
    """No fault type may be listed in the taxonomy and left unbuilt."""
    _, _, _, cases = env
    covered = {c.fault for c in cases if c.label == "faulty"}
    expected = {"FUTURE_LABEL", "LOOKAHEAD", "FULL_SAMPLE_ZS", "OVERLAP",
                "SURVIVOR", "ILLIQUID_NO_CAP", "NO_COST", "LIMIT_FILL",
                "T0_EXEC", "STALE_PRICE", "TUNE_ON_TEST"}
    assert expected <= covered, f"unbuilt faults: {sorted(expected - covered)}"


def test_controls_reproduce_under_truncation(env):
    """A sound pipeline must return the same score when the future is deleted."""
    from auditlab import probes as PR
    p, start, end, cases = env
    ctx0 = {"panel": p, "start": start, "end": end}
    for c in cases:
        if c.label != "sound":
            continue
        ctx = dict(ctx0, signal=c.build(p, end))
        r = PR.probe_prefix_invariance(c, ctx)
        assert r.passed, f"control {c.key} failed replay: {r.detail}"


@pytest.mark.parametrize("key", ["fault_future_label", "fault_lookahead_1d",
                                 "fault_fullsample_z", "fault_survivor",
                                 "fault_tune_on_test"])
def test_leaks_are_caught_by_replay(env, key):
    """Every pipeline fault -- a score that needs the future -- must fail."""
    from auditlab import probes as PR
    p, start, end, cases = env
    by_key = {c.key: c for c in cases}
    c = by_key[key]
    ctx = {"panel": p, "start": start, "end": end, "signal": c.build(p, end)}
    r = PR.probe_prefix_invariance(c, ctx)
    assert not r.passed, f"{key} slipped past replay: {r.detail}"


def test_survivor_bias_is_actually_present(env):
    """``fault_survivor`` must be *written* as a leak, not merely labelled one.

    The mask has to be derived inside the builder from the last row it is given.
    A cached constant mask makes the fault self-consistent under truncation, and
    then the zoo is testing nothing.
    """
    from auditlab.panelslice import SlicedPanel
    p, start, end, cases = env
    c = {x.key: x for x in cases}["fault_survivor"]
    full = c.build(p, end)
    cut = start + int((end - start) * 0.62)
    part = c.build(SlicedPanel(p, cut), cut)
    n_full = np.isfinite(full[cut]).sum()
    n_part = np.isfinite(part[cut]).sum()
    assert n_full != n_part, (
        "survivor case scores the same names on both panels -- the universe "
        "mask is not derived from the data it is handed")


def test_tune_on_test_choice_depends_on_the_sample(env):
    """If every cut picks the same window, the leak is invisible by accident."""
    from auditlab.panelslice import SlicedPanel
    p, start, end, cases = env
    c = {x.key: x for x in cases}["fault_tune_on_test"]
    full = c.build(p, end)
    cuts = [start + int((end - start) * f) for f in (0.62, 0.75)]
    diffs = []
    for cut in cuts:
        part = c.build(SlicedPanel(p, cut), cut)
        m = np.isfinite(full[cut]) & np.isfinite(part[cut])
        s = np.nanmax(np.abs(full[cut][m]))
        diffs.append(float(np.nanmax(np.abs(full[cut][m] - part[cut][m]))) / s)
    assert max(diffs) > 1e-3, (
        "tune-on-test reproduced itself under truncation; widen the window menu")


def test_overlap_claim_is_over_stated(env):
    """``fault_overlap``'s crime is arithmetic, so it lives in ``reported``."""
    _, _, _, cases = env
    c = {x.key: x for x in cases}["fault_overlap"]
    frac = c.reported["n_obs_frac"]
    assert frac > 1.5 / c.horizon, (
        "overlap case does not over-state its observation count")


def test_controls_do_not_over_state_their_sample(env):
    _, _, _, cases = env
    for c in cases:
        if c.fault == "OVERLAP":
            continue
        frac = c.reported.get("n_obs_frac", np.nan)
        if np.isfinite(frac):
            assert frac <= 1.5 / 5.0 + 1e-9, (
                f"{c.key} claims {frac} observations per day, which is more "
                f"than a 5-day label can support")


def test_no_cost_case_has_zero_costs(env):
    _, _, _, cases = env
    c = {x.key: x for x in cases}["fault_no_cost"]
    assert c.exec_config.costs_zero


def test_execution_faults_carry_their_config(env):
    _, _, _, cases = env
    by_key = {x.key: x for x in cases}
    assert by_key["fault_no_capacity"].exec_config.ignore_capacity
    assert by_key["fault_limit_fill"].exec_config.ignore_limits
    assert by_key["fault_t0_exec"].exec_config.t0_exec
    assert by_key["fault_stale_price"].exec_config.stale_price
    # and the controls carry none of them
    for c in cases:
        if c.label == "sound":
            e = c.exec_config
            assert not (e.costs_zero or e.ignore_capacity or e.ignore_limits
                        or e.t0_exec or e.stale_price), c.key


def test_builders_are_re_runnable(env):
    """A case must be a pipeline, not a cached matrix -- probes depend on it."""
    p, _, end, cases = env
    for c in cases:
        a = c.build(p, end)
        b = c.build(p, end)
        m = np.isfinite(a) & np.isfinite(b)
        np.testing.assert_allclose(a[m], b[m], rtol=1e-12,
                                   err_msg=f"{c.key} is not deterministic")
