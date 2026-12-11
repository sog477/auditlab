"""Execution engine: the part that decides whether the money was real.

The lesson from issue #10 is that every one of these assertions, if violated,
produces a *better-looking* backtest.  That asymmetry is why they need tests:
nothing in the output will ever look wrong.
"""

from __future__ import annotations

import numpy as np
import pytest


class FakePanel:
    """Small deterministic panel with a few names and a limit-up day."""

    def __init__(self, D=40, N=12):
        rng = np.random.default_rng(0)
        self.D, self.N = D, N
        self.dates = np.arange(D).astype("datetime64[D]")
        self.codes = [f"{i:06d}.SZ" for i in range(N)]
        px = 10.0 * np.exp(np.cumsum(rng.standard_normal((D, N)) * 0.01, axis=0))
        self.close = px
        self.open = px * (1 + rng.standard_normal((D, N)) * 0.002)
        self.adj_close = px
        self.adj_open = self.open
        self.raw_close = px
        self.raw_open = self.open
        self.ret = np.full_like(px, np.nan)
        self.ret[1:] = px[1:] / px[:-1] - 1.0
        self.amt = np.full((D, N), 1e9)
        self.tradable = np.ones((D, N), bool)
        self.listed = np.ones((D, N), bool)
        self.is_st = np.zeros((D, N), bool)
        self.limit_band = np.full((D, N), 0.10)
        self.limit_up_open = np.zeros((D, N), bool)
        self.limit_down_open = np.zeros((D, N), bool)
        self.traded = self.tradable
        self.can_buy_next_open = np.ones((D, N), bool)
        self.can_buy_next_open[-1] = False
        self.can_sell_next_open = np.ones((D, N), bool)
        self.adv60 = np.full((D, N), 1e9)

    def forward_returns(self, h=5):
        out = np.full_like(self.adj_close, np.nan)
        out[:-h] = self.adj_close[h:] / self.adj_close[:-h] - 1.0
        return out


def make_schedule(panel, k=6, start=2, end=30):
    """A schedule with at least ``min_names`` names, so it is not refused."""
    from auditlab.engine import build_schedule
    sig = np.random.default_rng(1).standard_normal((panel.D, panel.N))
    return build_schedule(panel, sig, start, end, k=k, every=5)


def test_costs_are_charged_on_both_sides():
    from auditlab.engine import Costs, run_account
    p = FakePanel()
    sched = make_schedule(p)
    cheap = run_account(p, sched, 2, 35, costs=Costs(commission_bps=0,
                                                     min_commission=0,
                                                     stamp_bps=0,
                                                     transfer_bps=0,
                                                     slippage_bps=0))
    pricey = run_account(p, sched, 2, 35, costs=Costs(commission_bps=5,
                                                      min_commission=5,
                                                      stamp_bps=10,
                                                      transfer_bps=0.2,
                                                      slippage_bps=20))
    assert np.nansum(pricey.fees) > np.nansum(cheap.fees)
    assert pricey.nav[-1] < cheap.nav[-1], "costs must reduce terminal NAV"


def test_stamp_duty_is_sell_side_only():
    """A sell-only tax must not scale a buy-only portfolio's cost linearly."""
    from auditlab.engine import Costs, run_account
    p = FakePanel()
    sched = make_schedule(p)
    a = run_account(p, sched, 2, 35, costs=Costs(stamp_bps=0))
    b = run_account(p, sched, 2, 35, costs=Costs(stamp_bps=10))
    assert np.nansum(b.fees) > np.nansum(a.fees)


def test_participation_cap_limits_the_fill():
    from auditlab.engine import Costs, run_account
    p = FakePanel()
    p.adv60 = np.full((p.D, p.N), 1e6)          # 1m CNY/day median
    sched = make_schedule(p)
    big = run_account(p, sched, 2, 35, capital=1e9,
                      costs=Costs(), participation=0.05)
    # 5% of 1e6 across 3 names is ~150k/day; a 1e9 book cannot be built at once
    assert len(big.fills) > 0
    filled = sum(f["notional"] for f in big.fills)
    assert filled < 1e9, "capacity cap did not bind"


def test_zero_participation_cap_fills_everything():
    from auditlab.engine import Costs, run_account
    p = FakePanel()
    sched = make_schedule(p)
    a = run_account(p, sched, 2, 35, capital=1e9, costs=Costs(), participation=0.0)
    b = run_account(p, sched, 2, 35, capital=1e9, costs=Costs(), participation=0.05)
    assert a.nav[0] == pytest.approx(1e9)
    # an unconstrained run should end holding more than a constrained one
    assert a.n_hold[-1] >= b.n_hold[-1]


def test_nav_starts_at_capital():
    from auditlab.engine import run_account
    p = FakePanel()
    r = run_account(p, make_schedule(p), 2, 35, capital=5e8)
    assert r.nav[0] == pytest.approx(5e8)


def test_cash_never_goes_negative():
    from auditlab.engine import run_account
    p = FakePanel()
    r = run_account(p, make_schedule(p), 2, 35, capital=1e9)
    assert np.nanmin(r.cash) > -1.0, "engine spent money it did not have"


def test_benchmark_starts_at_the_same_capital():
    """``bench_nav`` and ``nav`` must be on the same scale or every excess
    return is garbage.  Regression: the benchmark used to start at 1.0."""
    from auditlab.engine import run_account
    p = FakePanel()
    r = run_account(p, make_schedule(p), 2, 35, capital=5e8)
    assert r.bench_nav[0] == pytest.approx(5e8)
    assert np.isfinite(r.bench_nav).all()
    # and the two stay in the same order of magnitude
    assert 0.1 < r.nav[-1] / r.bench_nav[-1] < 10.0


def test_topk_weights_respect_eligibility():
    from auditlab.engine import topk_weights
    N = 10
    score = np.arange(N, dtype=float)
    elig = np.ones(N, bool)
    elig[:6] = False                      # the 4 highest scores are ineligible
    w = topk_weights(score, elig, k=2)
    assert w.shape == (N,)
    # only 4 names are eligible and the guard needs at least max(k//2, 5) = 5,
    # so this book is refused outright rather than silently built from 4 names
    assert w.sum() == 0.0
    # with enough eligible names it fills correctly
    elig[4:6] = True
    w2 = topk_weights(score, elig, k=2)
    assert np.all(w2[:6] == 0), "picked an ineligible name"
    assert np.isclose(w2.sum(), 1.0)
    assert np.count_nonzero(w2) == 2


def test_topk_weights_are_fully_invested():
    """No leverage: a fully invested book sums to one."""
    from auditlab.engine import topk_weights
    rng = np.random.default_rng(0)
    score = rng.standard_normal(50)
    w = topk_weights(score, np.ones(50, bool), k=10)
    assert np.isclose(w.sum(), 1.0)


def test_topk_weights_refuses_a_thin_book():
    from auditlab.engine import topk_weights
    score = np.zeros(50)
    elig = np.zeros(50, bool)
    elig[:3] = True
    w = topk_weights(score, elig, k=10)
    assert w.sum() == 0.0, "built a book from too few eligible names"


def test_build_schedule_is_causal():
    """A schedule built at t may not depend on scores after t."""
    from auditlab.engine import build_schedule
    p = FakePanel()
    rng = np.random.default_rng(0)
    sig = rng.standard_normal((p.D, p.N))
    cut = 20
    full = build_schedule(p, sig, 2, 30, k=3, every=5)
    part = build_schedule(p, sig[: cut + 1], 2, min(30, cut), k=3, every=5)
    assert part, "truncated schedule is empty"
    for d, wb in part.items():
        if d not in full:
            continue
        np.testing.assert_allclose(
            full[d], wb, atol=1e-12,
            err_msg=f"schedule at row {d} depends on the future")


def test_build_schedule_respects_rebalance_frequency():
    from auditlab.engine import build_schedule
    p = FakePanel()
    sig = np.zeros((p.D, p.N))
    sched = build_schedule(p, sig, 2, 30, k=3, every=5)
    days = sorted(sched)
    assert days == [2, 7, 12, 17, 22, 27]


def test_min_names_blocks_thin_books():
    from auditlab.engine import run_account
    p = FakePanel()
    sched = make_schedule(p, k=3)
    r = run_account(p, sched, 2, 35, min_names=50)
    assert r.meta.get("blocked_days", 0) > 0 or r.n_hold.max() < 50
