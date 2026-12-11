"""Execution-grade A-share account engine.

The point of this module is to make the *portfolio* the unit of evaluation, not
the factor.  A signal is worthless unless it survives:

* T+1 settlement (buy at ``t+1`` open, cannot sell before ``t+2``)
* lot size (100 shares) and cash constraint including fees
* up-limit / suspension rejection on the buy side and down-limit on the sell side
* ST exclusion at execution time
* capacity: participation capped at ``participation`` x trailing-60d amount
* commission with a per-ticket minimum, stamp duty on sells, slippage in bps
* residual inventory carried to the end and valued, not silently dropped

Every path returns a ``RunResult`` carrying the full daily ledger so that any
downstream statistic can be recomputed and audited.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Costs:
    commission_bps: float = 1.0      # one-way, both sides
    min_commission: float = 5.0      # CNY per ticket
    stamp_bps: float = 5.0           # sell side only (2023-08 onward: 5bp)
    transfer_bps: float = 0.1        # SH only in reality; applied uniformly
    slippage_bps: float = 5.0        # one-way, on top of open price

    def buy_fee(self, notional: float) -> float:
        c = max(notional * self.commission_bps / 1e4, self.min_commission)
        return c + notional * self.transfer_bps / 1e4

    def sell_fee(self, notional: float) -> float:
        c = max(notional * self.commission_bps / 1e4, self.min_commission)
        return c + notional * (self.stamp_bps + self.transfer_bps) / 1e4


@dataclass
class RunResult:
    dates: np.ndarray
    nav: np.ndarray
    gross: np.ndarray
    cash: np.ndarray
    n_hold: np.ndarray
    turnover: np.ndarray
    fees: np.ndarray
    bench_nav: np.ndarray
    holdings_last: np.ndarray
    fills: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def ret(self) -> np.ndarray:
        r = np.full(len(self.nav), np.nan)
        r[1:] = self.nav[1:] / self.nav[:-1] - 1.0
        return r


def _rebalance_targets(w: np.ndarray) -> np.ndarray:
    """Normalise a weight vector to sum 1 over finite positive entries."""
    out = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    s = out.sum()
    if s <= 0:
        return np.zeros_like(out)
    return out / s


def run_account(panel, weights_by_date: dict, start: int, end: int,
                capital: float = 1e9, costs: Costs | None = None,
                participation: float = 0.05, min_names: int = 5,
                benchmark: str = "universe_equal") -> RunResult:
    """Run a daily-rebalanced target-weight strategy.

    ``weights_by_date`` maps a **decision row index** ``t`` to a length-N array
    of target weights.  Execution happens at ``t+1`` open.  A date missing from
    the dict means "hold the previous target" (no trade), which is how weekly
    or decile rebalance schedules are expressed.
    """
    costs = costs or Costs()
    p = panel
    idx = list(range(start, end + 1))
    D = len(idx)
    # ``participation=0`` means "no cap", not "cap at zero".  The literal
    # reading is useless (nothing ever fills) and it silently disables the
    # strategy rather than the constraint, which is the opposite of what a
    # caller asking for zero wants.
    uncapped = participation is None or participation <= 0.0

    cash = float(capital)
    shares = np.zeros(p.N)
    target = np.zeros(p.N)
    pending: np.ndarray | None = None

    nav = np.zeros(D)
    grossv = np.zeros(D)
    cashv = np.zeros(D)
    nhold = np.zeros(D)
    turn = np.zeros(D)
    feesv = np.zeros(D)
    fills: list = []

    adj_open = p.adj_open
    adj_close = p.adj_close
    raw_open_all = p.raw_open
    raw_close_all = p.raw_close
    adv_all = p.adv60
    buy_ok_all = p.can_buy_next_open
    sell_ok_all = p.can_sell_next_open

    prev_nav = capital
    blocked = 0
    for k, i in enumerate(idx):
        # ---- 1. execute the target decided at i-1, at today's open -------
        if pending is not None and i > start - 1:
            tgt = pending
            buy_ok = buy_ok_all[i - 1] if i - 1 >= 0 else np.zeros(p.N, bool)
            sell_ok = sell_ok_all[i - 1] if i - 1 >= 0 else np.zeros(p.N, bool)
            px = raw_open_all[i]
            book = prev_nav
            want_val = np.where(np.isfinite(px), tgt * book, 0.0)
            cur_val = np.where(np.isfinite(px), shares * px, 0.0)
            adv_i = adv_all[i]
            inv_px = np.where(np.isfinite(px) & (px > 1e-12), 1.0 / px, 0.0)

            # sells first (frees cash)
            delta = want_val - cur_val
            sell_mask = (delta < 0) & sell_ok & (shares > 0)
            if sell_mask.any():
                qty = np.floor(np.minimum(shares, (-delta) * inv_px) / 100.0) * 100.0
                if not uncapped:
                    cap_sh = participation * np.nan_to_num(adv_i, nan=np.inf) * inv_px
                    qty = np.minimum(
                        qty, np.floor(np.nan_to_num(cap_sh, nan=0.0) / 100.0) * 100.0)
                qty = np.where(sell_mask, np.maximum(qty, 0.0), 0.0)
                fillpx = px * (1.0 - costs.slippage_bps / 1e4)
                notional = float(np.nansum(qty * fillpx))
                if notional > 0:
                    fee = costs.sell_fee(notional)
                    cash += notional - fee
                    shares -= qty
                    turn[k] += notional / max(book, 1e-9)
                    feesv[k] += fee
                    fills.append({"day": int(i), "side": "sell",
                                  "notional": notional, "fee": float(fee),
                                  "names": int((qty > 0).sum())})

            # then buys, budget-capped
            delta = want_val - cur_val
            buy_mask = (delta > 0) & buy_ok & np.isfinite(px)
            if buy_mask.any():
                want_sh = delta * inv_px
                if not uncapped:
                    cap_sh = participation * np.nan_to_num(adv_i, nan=0.0) * inv_px
                    want_sh = np.minimum(
                        want_sh,
                        np.floor(np.maximum(cap_sh, 0.0) / 100.0) * 100.0)
                want_sh = np.where(buy_mask, np.floor(want_sh / 100.0) * 100.0, 0.0)
                fillpx = px * (1.0 + costs.slippage_bps / 1e4)
                budget = cash
                # greedy scale-down until affordable (fees included)
                scale = 1.0
                for _ in range(24):
                    q = np.floor(want_sh * scale / 100.0) * 100.0
                    notional = float(np.nansum(q * fillpx))
                    if notional <= 1e-9:
                        break
                    fee = costs.buy_fee(notional)
                    if notional + fee <= budget:
                        cash -= notional + fee
                        shares += q
                        turn[k] += notional / max(book, 1e-9)
                        feesv[k] += fee
                        fills.append({"day": int(i), "side": "buy",
                                      "notional": notional, "fee": float(fee),
                                      "names": int((q > 0).sum())})
                        break
                    scale *= min(0.97, budget / max(notional + fee, 1e-9))

            target = tgt.copy()
            pending = None

        # ---- 2. mark to market at today's close -------------------------
        pc = raw_close_all[i]
        pos_val = float(np.nansum(np.where(np.isfinite(pc), shares * pc, 0.0)))
        # suspended / missing price: value at last known close
        miss = ~np.isfinite(pc) & (shares > 0)
        if miss.any():
            last_px = np.zeros(p.N)
            j = i
            while j >= 0 and miss.any():
                cand = raw_close_all[j]
                fill = miss & np.isfinite(cand) & (last_px == 0)
                last_px[fill] = cand[fill]
                miss &= ~fill
                j -= 1
            pos_val += float(np.nansum(shares * last_px))
        navv = cash + pos_val
        nav[k] = navv
        grossv[k] = pos_val
        cashv[k] = cash
        nhold[k] = float((shares > 0).sum())

        # ---- 3. queue the next target -----------------------------------
        if i in weights_by_date:
            new_tgt = weights_by_date[i]
            # A target spread over fewer than ``min_names`` names is a bet on a
            # handful of stocks, not a portfolio.  Refuse it and keep holding
            # what we have -- which is what a real PM would do -- rather than
            # run a 3-name "strategy" and report its Sharpe.
            if int((new_tgt > 0).sum()) >= min_names:
                pending = new_tgt
            else:
                blocked += 1
                pending = target if target.any() else None
        else:
            pending = target if target.any() else None
        prev_nav = navv

    # Benchmark: equal weight over the names the strategy could have held,
    # scaled to the same starting capital as the strategy.  Returning it as a
    # unit series (1.0 -> x) would make every "excess return" and "excess
    # Sharpe" comparison meaningless, since ``nav`` is in CNY.
    bench = _equal_weight_benchmark(p, idx, costs) * float(capital)
    return RunResult(
        dates=p.dates[idx], nav=nav, gross=grossv, cash=cashv, n_hold=nhold,
        turnover=turn, fees=feesv, bench_nav=bench,
        holdings_last=shares.copy(), fills=fills,
        meta={"capital": capital, "participation": participation,
              "n_days": int(D), "residual_value": float(grossv[-1]),
              "blocked_days": int(blocked), "min_names": int(min_names),
              "uncapped": bool(uncapped)},
    )


def _equal_weight_benchmark(p, idx, costs) -> np.ndarray:
    """Daily equal-weight over tradable names, same fee model, no capacity cap.

    This is the honest benchmark: it answers "did stock picking add anything
    over just holding the pool?" rather than "did the market go up?".
    """
    nav = np.ones(len(idx))
    prev = None
    for k, i in enumerate(idx[1:], start=1):
        r = np.full(p.N, np.nan)
        with np.errstate(invalid="ignore"):
            r = p.adj_close[i] / p.adj_close[i - 1] - 1.0
        ok = np.isfinite(r) & p.tradable[i] & ~p.is_st[i]
        if ok.sum() < 10:
            nav[k] = nav[k - 1]
            continue
        g = float(np.nanmean(r[ok]))
        # equal weight rebalanced daily -> pay a full round trip half the time;
        # charge a conservative constant daily drag
        drag = (costs.commission_bps + costs.slippage_bps + 0.5 * costs.stamp_bps) / 1e4 * 0.1
        nav[k] = nav[k - 1] * (1.0 + g - drag)
        prev = g
    return nav


# ---------------------------------------------------------------------- #
# schedule helpers
# ---------------------------------------------------------------------- #
def topk_weights(score: np.ndarray, elig: np.ndarray, k: int,
                 weighting: str = "equal") -> np.ndarray:
    """Long-only top-k weights from a score, restricted to eligible names."""
    n = score.shape[0]
    w = np.zeros(n)
    ok = np.isfinite(score) & elig
    if ok.sum() < max(k // 2, 5):
        return w
    v = np.where(ok, score, -np.inf)
    kk = min(k, int(ok.sum()))
    sel = np.argpartition(-v, kk - 1)[:kk]
    if weighting == "equal":
        w[sel] = 1.0 / kk
    elif weighting == "score":
        s = score[sel]
        r = s - s.min() + 1e-9
        w[sel] = r / r.sum()
    else:
        raise ValueError(weighting)
    return w


def build_schedule(panel, signal: np.ndarray, start: int, end: int,
                   k: int = 100, every: int = 5,
                   eligibility: np.ndarray | None = None,
                   weighting: str = "equal") -> dict:
    """Turn a daily score panel into a rebalance schedule keyed by decision row."""
    p = panel
    sched = {}
    for i in range(start, end + 1):
        if (i - start) % every:
            continue
        elig = p.can_buy_next_open[i].copy()
        if eligibility is not None:
            elig &= eligibility[i]
        sched[i] = topk_weights(signal[i], elig, k, weighting)
    return sched
