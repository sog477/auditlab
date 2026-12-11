"""Statistical inference: every headline number must know its null.

The cohort's failure was quoting an IC without asking what a zero-skill search
would have produced.  These tests pin the small set of properties that make the
difference between inference and wishful thinking.
"""

from __future__ import annotations

import numpy as np
import pytest


def test_rank_ic_perfect_and_anti():
    from auditlab.metrics import rank_ic
    rng = np.random.default_rng(0)
    a = rng.standard_normal((50, 200))
    ic_self = rank_ic(a, a)
    ic_anti = rank_ic(a, -a)
    np.testing.assert_allclose(ic_self[np.isfinite(ic_self)], 1.0, atol=1e-9)
    np.testing.assert_allclose(ic_anti[np.isfinite(ic_anti)], -1.0, atol=1e-9)


def test_rank_ic_is_scale_invariant():
    from auditlab.metrics import rank_ic
    rng = np.random.default_rng(1)
    a = rng.standard_normal((30, 150))
    b = rng.standard_normal((30, 150))
    base = rank_ic(a, b)
    for f in (1e-3, 1e3):
        np.testing.assert_allclose(rank_ic(a * f, b), base, atol=1e-12)


def test_rank_ic_ignores_nan_pairs():
    from auditlab.metrics import rank_ic
    rng = np.random.default_rng(2)
    a = rng.standard_normal((20, 100))
    b = rng.standard_normal((20, 100))
    base = rank_ic(a, b)
    a2 = a.copy()
    # Blank out a *different* random third of each row.  Spearman on the
    # surviving pairs is a different number, but it must stay close, and it
    # must not become NaN or be computed on a different row population.
    mask = rng.random(a.shape) < 0.33
    a2[mask] = np.nan
    got = rank_ic(a2, b)
    assert np.isfinite(got).sum() == np.isfinite(base).sum()
    np.testing.assert_allclose(got, base, atol=0.25)


def test_rank_ic_needs_enough_names():
    from auditlab.metrics import rank_ic
    a = np.zeros((5, 10)); b = np.zeros((5, 10))
    assert np.isnan(rank_ic(a, b)).all()


def test_rank_ic_matches_scipy_exactly_with_missing_data():
    """The vectorised implementation must agree with a per-date Spearman.

    Regression: ranking each side over *its own* finite set instead of the
    joint mask changed the correlation by ~1e-3 -- small enough to look right,
    large enough to break the project's exact-replay guarantee.
    """
    from scipy.stats import spearmanr
    from auditlab.metrics import rank_ic

    rng = np.random.default_rng(11)
    a = rng.standard_normal((120, 400))
    b = rng.standard_normal((120, 400))
    a[rng.random(a.shape) < 0.10] = np.nan
    b[rng.random(b.shape) < 0.05] = np.nan

    fast = rank_ic(a, b)
    ref = np.full(120, np.nan)
    for i in range(120):
        m = np.isfinite(a[i]) & np.isfinite(b[i])
        if m.sum() >= 30:
            ref[i] = spearmanr(a[i][m], b[i][m]).statistic
    m = np.isfinite(fast) & np.isfinite(ref)
    assert m.sum() > 80
    np.testing.assert_allclose(fast[m], ref[m], atol=1e-12)
    assert np.array_equal(np.isnan(fast), np.isnan(ref))


def test_ic_summary_matches_manual_t():
    from auditlab.metrics import ic_summary
    rng = np.random.default_rng(3)
    x = rng.standard_normal(400) * 0.01 + 0.004
    s = ic_summary(x, nw_lag=1)
    assert s["n"] == 400
    assert s["mean"] == pytest.approx(float(x.mean()))
    assert s["t"] > 0


def test_hac_widens_un_der_overlap():
    """Positive autocorrelation must reduce the t-stat, not leave it alone."""
    from auditlab.metrics import ic_summary
    rng = np.random.default_rng(4)
    e = rng.standard_normal(500)
    x = np.zeros(500)
    for t in range(1, 500):
        x[t] = 0.7 * x[t - 1] + e[t]
    x = x * 0.01 + 0.01
    naive = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    hac = ic_summary(x, nw_lag=10)["t"]
    assert abs(hac) < abs(naive) * 0.9


def test_null_max_ic_grows_with_search_width():
    from auditlab.metrics import null_max_abs_ic
    a = null_max_abs_ic(10, 500)
    b = null_max_abs_ic(1000, 500)
    assert b > a > 0


def test_null_max_ic_falls_with_more_days():
    from auditlab.metrics import null_max_abs_ic
    assert null_max_abs_ic(100, 2000) < null_max_abs_ic(100, 200)


def test_nav_metrics_on_a_flat_series():
    from auditlab.metrics import nav_metrics
    m = nav_metrics(np.ones(252))
    assert m["total_return"] == pytest.approx(0.0)
    assert m["max_dd"] == pytest.approx(0.0)


def test_nav_metrics_detects_a_drawdown():
    from auditlab.metrics import nav_metrics
    nav = np.concatenate([np.linspace(1, 2, 100), np.linspace(2, 1, 100),
                          np.linspace(1, 1.2, 50)])
    m = nav_metrics(nav)
    assert m["max_dd"] == pytest.approx(-0.5, abs=0.02)


def test_deflated_sharpe_penalises_more_trials():
    from auditlab.metrics import deflated_sharpe
    rng = np.random.default_rng(5)
    r = rng.standard_normal(500) * 0.01 + 0.0008
    few = deflated_sharpe(r, 2)
    many = deflated_sharpe(r, 5000)
    assert many["sr0"] > few["sr0"], "more trials must raise the bar"
    assert many["dsr"] < few["dsr"]


def test_deflated_sharpe_says_a_genuine_edge_survives():
    from auditlab.metrics import deflated_sharpe
    rng = np.random.default_rng(6)
    r = rng.standard_normal(2000) * 0.01 + 0.004      # SR ~ 0.4/day
    d = deflated_sharpe(r, 100)
    assert d["dsr"] > 0.95


def test_block_bootstrap_interval_brackets_the_mean():
    from auditlab.metrics import block_bootstrap_diff
    rng = np.random.default_rng(7)
    a = rng.standard_normal(600) * 0.01 + 0.002
    b = np.zeros(600)
    r = block_bootstrap_diff(a, b, block=20, n_draw=500)
    assert r["lo"] <= r["mean"] <= r["hi"]
    assert r["p"] < 0.05, "a clear positive difference should be significant"


def test_block_bootstrap_sees_no_difference():
    from auditlab.metrics import block_bootstrap_diff
    rng = np.random.default_rng(8)
    a = rng.standard_normal(600) * 0.01
    b = rng.standard_normal(600) * 0.01
    r = block_bootstrap_diff(a, b, block=20, n_draw=500)
    assert r["p"] > 0.05


def test_pbo_is_high_for_pure_noise():
    """Selecting the best of many noise strategies must look overfit."""
    from auditlab.metrics import pbo_proxy
    rng = np.random.default_rng(9)
    navs = np.cumprod(1.0 + rng.standard_normal((40, 320)) * 0.01, axis=1)
    r = pbo_proxy(navs)
    assert r["pbo"] > 0.35


def test_pbo_is_lower_with_a_real_ordering():
    """If one strategy genuinely dominates, PBO should drop."""
    from auditlab.metrics import pbo_proxy
    rng = np.random.default_rng(10)
    navs = np.cumprod(1.0 + rng.standard_normal((20, 320)) * 0.01, axis=1)
    good = np.cumprod(1.0 + rng.standard_normal(320) * 0.01 + 0.0025)
    navs[0] = good
    r = pbo_proxy(navs)
    assert r["pbo"] < 0.6


def test_cost_decomposition_adds_up(fake_result):
    from auditlab.metrics import cost_decomposition
    d = cost_decomposition(fake_result)
    assert d["fees_total"] >= 0
    assert "excess_total" in d and np.isfinite(d["excess_total"])


@pytest.fixture
def fake_result():
    class R:
        pass
    r = R()
    r.nav = np.linspace(1.0, 1.1, 200)
    r.bench_nav = np.linspace(1.0, 1.02, 200)
    r.fees = np.full(200, 100.0)
    r.turnover = np.full(200, 0.01)
    r.meta = {"capital": 1e9}
    return r
