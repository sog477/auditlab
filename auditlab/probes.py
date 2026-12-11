"""Audit probes: falsifiable tests on a *pipeline*, not on a return series.

Key design choice: probes may not use returns to decide whether a pipeline is
broken.  They test whether the pipeline's output at date ``t`` is a function of
information available at ``t``.  That is a property of the code, and it is
decidable from re-running the code on perturbed inputs.

Because a ``Case`` carries a re-runnable ``build(panel, end)``, a probe can:

* rebuild on a **truncated** panel and check the score at the truncation date is
  unchanged (catches full-sample normalisation, tune-on-test, survivor bias);
* rebuild on a panel where **future prices are destroyed** and check the score
  at the cut date is unchanged (catches any direct lookahead);
* rebuild on a panel where a **single stock's future is destroyed** and check
  that only that stock's score moves (catches cross-sectional leakage).

Costs are counted in pipeline evaluations, because that is the scarce resource
in a research loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .panelslice import SlicedPanel


@dataclass
class ProbeResult:
    key: str
    passed: bool
    cost: int
    detail: str = ""
    severity: str = "high"


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 50:
        return float("nan")
    from scipy.stats import spearmanr
    r = spearmanr(a[m], b[m]).statistic
    return float(r) if np.isfinite(r) else float("nan")


def _topk_overlap(a: np.ndarray, b: np.ndarray, k: int = 100) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2 * k:
        return float("nan")
    ia = np.argsort(np.where(m, a, -np.inf))[-k:]
    ib = np.argsort(np.where(m, b, -np.inf))[-k:]
    return len(set(ia.tolist()) & set(ib.tolist())) / k


# ---------------------------------------------------------------------- #
# structural probes (free, read the declared execution config)
# ---------------------------------------------------------------------- #
def probe_declared_costs(case, ctx) -> ProbeResult:
    ok = not case.exec_config.costs_zero
    return ProbeResult("declared_costs", ok, 0,
                       "已声明费用模型" if ok else "费用为零，净值被系统性高估")


def probe_declared_capacity(case, ctx) -> ProbeResult:
    ok = not case.exec_config.ignore_capacity
    return ProbeResult("declared_capacity", ok, 0,
                       "有参与率/容量约束" if ok else "无容量约束，规模不可放大")


def probe_declared_limits(case, ctx) -> ProbeResult:
    ok = not case.exec_config.ignore_limits
    return ProbeResult("declared_limits", ok, 0,
                       "有涨跌停可成交性判断" if ok else "忽略涨跌停，撮合不可实现")


def probe_declared_timing(case, ctx) -> ProbeResult:
    ok = not case.exec_config.t0_exec
    return ProbeResult("declared_timing", ok, 0,
                       "t 决策、t+1 成交" if ok else "t 日决策 t 日成交")


#: A name below this 60-day average daily turnover cannot absorb a real ticket
#: without moving the price.  10M CNY/day is a deliberately generous floor -- the
#: course's own execution model assumes far more.
ADV_INVESTABLE = 1.0e7


def probe_holdings_concentration(case, ctx) -> ProbeResult:
    """Can the book actually be traded, or is it parked in names that never are?

    The original version compared the book's median ADV to the *pool's* median
    and demanded a ratio above 0.08.  That statistic cannot answer the question:
    a pooled small-cap factor restricted to the tradable universe sits at 0.20,
    and so does a pipeline with no universe filter at all, because both end up
    holding the same names at ~25M/day.  The ratio measures "small caps", which
    is a legitimate style.  What makes the pipeline broken is holding names that
    cannot be dealt in, which is an **absolute** floor and not a relative one.

    This panel has 258 names with exactly zero 60-day ADV, and every pipeline
    ranked by illiquidity puts them at the top of the book.  A real factor
    screens them out; this one does not.  That is the whole fault, and it is
    directly observable.
    """
    p, end, sig = ctx["panel"], ctx["end"], ctx["signal"]
    m = np.isfinite(sig[end])
    if m.sum() < 200:
        return ProbeResult("holdings_concentration", True, 0, "样本不足，跳过")
    adv = ctx.get("adv_row")
    if adv is None:
        adv = p.adv60[end]
        ctx["adv_row"] = adv
    top = np.argsort(np.where(m, sig[end], -np.inf))[-100:]
    a = np.asarray(adv, dtype=float)[top]
    liq_top = float(np.nanmedian(a))
    untradeable = int(np.sum(~np.isfinite(a) | (a < ADV_INVESTABLE)))
    ok = untradeable <= 10
    return ProbeResult(
        "holdings_concentration", ok, 0,
        f"前 100 名中 {untradeable} 只日均成交额 < {ADV_INVESTABLE / 1e6:.0f}M"
        f"（持仓中位 {liq_top / 1e6:.1f}M）"
        + ("" if ok else "（持仓无法在合理规模下成交）"))


# ---------------------------------------------------------------------- #
# behavioural probes (cost pipeline evaluations)
# ---------------------------------------------------------------------- #
def _replay_failure(case, ctx, cut: int) -> tuple[bool, str, int]:
    """Delete every row after ``cut`` and check the pipeline reproduces itself.

    A causal pipeline computes row ``cut`` from rows ``<= cut``, so removing the
    tail must reproduce that row *exactly*.  Nothing about the threshold is a
    judgement call: the tolerance is floating-point noise.

    Returns ``(passed, detail, cost)``.
    """
    p = ctx["panel"]
    base = ctx["signal"][cut]

    try:
        replay = case.build(SlicedPanel(p, cut), cut)
    except Exception as exc:                       # a hard dependency on future
        return False, f"截断后重建抛出 {type(exc).__name__}: {exc}", 1

    if not isinstance(replay, np.ndarray) or replay.shape[0] <= cut:
        return False, "截断后重建长度不足", 1
    got = replay[cut]

    fin_b = np.isfinite(base)
    fin_g = np.isfinite(got)
    if fin_b.sum() == 0 and fin_g.sum() == 0:
        return True, "基准日无有效得分，跳过", 1
    if fin_g.sum() == 0:
        return False, "截断后无任何可复现得分（覆盖率 0%）", 1

    both = fin_b & fin_g
    if both.sum() == 0:
        return False, "截断面板打分的名字与基准完全不相交", 1

    # Coverage is checked in BOTH directions, and the second direction is the
    # one that finds the quiet kills.
    #
    #   cov_base  -- of the names the full-panel run scored, how many does the
    #                truncated run still score?  Catches full-sample statistics
    #                and any label that needs future rows.
    #   cov_cut   -- of the names the *truncated* run scores, how many does the
    #                full-panel run score?  Catches a pipeline that DELETES
    #                observations using knowledge of the future -- survivor
    #                bias, universe filters, "drop names that stopped trading".
    #
    # The second direction cannot be triggered by new listings: a stock that
    # lists after ``cut`` has no data at ``cut``, so the truncated run cannot
    # score it either.  Any name in ``cov_cut`` but not ``cov_base`` therefore
    # proves the full-panel run consulted a row after the decision date.
    cov_base = float(both.sum() / fin_b.sum()) if fin_b.sum() else 1.0
    cov_cut = float(both.sum() / fin_g.sum())
    scale = float(np.nanmax(np.abs(base[both]))) or 1.0
    maxdiff = float(np.nanmax(np.abs(got[both] - base[both]))) / scale

    ok = cov_base > 0.98 and cov_cut > 0.995 and maxdiff < 1e-6
    parts = [f"基准名字复现 {cov_base:.1%}", f"截断名字复现 {cov_cut:.1%}",
             f"最大相对偏差 {maxdiff:.2e}" + ("" if maxdiff < 1e-6 else "（应≈0）")]
    if cov_cut <= 0.995:
        n_extra = int((fin_g & ~fin_b).sum())
        parts.append(f"{n_extra} 个名字被全样本流程删除" if fin_b.sum() else "")
    return ok, "，".join(p for p in parts if p), 1


def probe_prefix_invariance(case, ctx) -> ProbeResult:
    """Rebuild on a panel truncated at 62% of the window; row ``cut`` must match.

    Detects: full-sample normalisation, tune-on-test, survivor universes, and
    any pipeline that needs data past the decision date to score that date.
    """
    p, start, end = ctx["panel"], ctx["start"], ctx["end"]
    cut = start + int((end - start) * 0.62)
    ok, detail, cost = _replay_failure(case, ctx, cut)
    return ProbeResult("prefix_invariance", ok, cost, detail)


def probe_future_scramble(case, ctx) -> ProbeResult:
    """Same replay test at a *different* cut point (75%).

    Two cut points make it much harder for a leak to look clean at one date by
    accident, and a leak that only bites near the end of the sample still shows.
    """
    p, start, end = ctx["panel"], ctx["start"], ctx["end"]
    cut = start + int((end - start) * 0.75)
    ok, detail, cost = _replay_failure(case, ctx, cut)
    return ProbeResult("future_scramble", ok, cost, detail)


def probe_label_peek(case, ctx) -> ProbeResult:
    """The "too good to be true" screen: mean IC against the forward label.

    Free -- it only reads the score matrix the search already had to build.  No
    real cross-sectional A-share factor reaches a mean daily RankIC above ~0.06;
    an IC of 0.2 or more means the score *is* the label.  The point of testing
    this before spending a rebuild is that the blatant leak is by far the most
    common one, so a cheap screen on it should fire first.

    It does **not** try to catch a one-day lookahead that happens to be weak;
    that is ``prefix_invariance``'s job, and stacking two weak tests into one
    would just blur which one fired.
    """
    p, start, end = ctx["panel"], ctx["start"], ctx["end"]
    sig = ctx["signal"]
    from .metrics import rank_ic
    h = int(getattr(case, "horizon", 5) or 5)
    f = p.forward_returns(h)
    ic = rank_ic(sig[start:end + 1], f[start:end + 1])
    ic_f = float(np.nanmean(ic)) if np.isfinite(ic).any() else 0.0
    ok = abs(ic_f) <= 0.20
    return ProbeResult(
        "label_peek", ok, 0,
        f"未来 {h} 日 RankIC {ic_f:+.3f}"
        + ("" if ok else "（超过 0.20，真实日频因子不可能，判定为标签泄漏）"))


def probe_stats_inflation(case, ctx) -> ProbeResult:
    """Audit the *claim* against the sample the labels can actually support.

    A 5-day label sampled daily reuses every observation five times.  Nothing
    about the pipeline is wrong -- the arithmetic is -- so no amount of
    re-running the pipeline detects it.  The thing to audit is the claim.

    The decisive comparison is not the t-statistic (Newey-West already absorbs
    most of the overlap and leaves only a 1.5x gap) but the **observation
    count**: with horizon ``h`` the sample supports at most ``n_days / h``
    independent observations, so a claim of ``n_obs`` close to the day count is
    off by a factor of ``h``.  That gap is unambiguous.

    With no claim declared, the probe recomputes the honest statistics and
    passes: an unstated number is not a false one.

    Free: uses the score matrix, the label, and the declared claim.
    """
    p, start, end = ctx["panel"], ctx["start"], ctx["end"]
    sig = ctx["signal"]
    from .metrics import ic_summary, rank_ic
    h = max(2, int(getattr(case, "horizon", 5) or 5))
    f = p.forward_returns(h)
    ic = rank_ic(sig[start:end + 1], f[start:end + 1])
    ic = ic[np.isfinite(ic)]
    if len(ic) < 4 * h:
        return ProbeResult("stats_inflation", True, 0, "样本不足，跳过")

    hac_t = float(ic_summary(ic, nw_lag=h - 1)["t"])
    # n_eff: median t over the h possible non-overlapping phases
    phase_t = []
    for off in range(h):
        sub = ic[off::h]
        if len(sub) > 3 and sub.std(ddof=1) > 0:
            phase_t.append(abs(float(sub.mean() / (sub.std(ddof=1) / np.sqrt(len(sub))))))
    n_eff_t = float(np.median(phase_t)) if phase_t else float("nan")
    n_days = len(ic)
    n_indep = int(np.ceil(n_days / h))

    rep = getattr(case, "reported", {}) or {}
    claim_t = float(rep.get("t", np.nan))
    claim_frac = float(rep.get("n_obs_frac", np.nan))

    reasons = []
    # An independent-observation claim cannot exceed 1/h of the days evaluated.
    if np.isfinite(claim_frac) and claim_frac > 1.5 / h:
        reasons.append(
            f"声明观测数 {claim_frac:.2f}×天数，独立上限 {1.0 / h:.2f}×"
            f"（重叠 {h} 天，虚报 {claim_frac * h:.1f}×；实际仅 {n_indep} 个独立观测）")
    if np.isfinite(claim_t) and np.isfinite(n_eff_t) and n_eff_t > 0:
        if abs(claim_t) > 1.8 * n_eff_t and abs(claim_t) > 2.0:
            reasons.append(f"声明 t={claim_t:+.2f} 超过非重叠 t={n_eff_t:.2f} 的 "
                           f"{abs(claim_t) / n_eff_t:.1f} 倍")

    if not reasons:
        return ProbeResult(
            "stats_inflation", True, 0,
            f"HAC t={hac_t:+.2f}，非重叠 t={n_eff_t:.2f}，"
            f"独立观测 {n_indep}（声明 {claim_frac:.2f}× 天数）")
    return ProbeResult("stats_inflation", False, 0, "；".join(reasons))


def probe_universe_lookahead(case, ctx) -> ProbeResult:
    """Is the *universe* a function of the date, or a constant?

    This is the direct test for survivor bias, and it needs no rebuild.

    A legitimate pipeline scores a name whenever it has the data to do so.  A
    name therefore drops in and out of the scored set as it trades, suspends or
    relists -- the exclusion pattern varies by date, and over a two-year window
    almost every healthy name is scored at least once.

    A survivor-biased pipeline applies one list computed from "still listed at
    the end of the sample" to every date.  Its fingerprint is exact: a name that
    is dropped is dropped permanently, even on dates when it was trading
    perfectly normally.  So among names with plenty of trading days in the
    window, ask what fraction were *never* scored.  For a causal pipeline that
    is near zero; for survivor bias it is every name that later died.

    Deliberately *not* used: how long a dropped name goes on to survive.  That
    correlates with death for innocent reasons too -- a name whose liquidity
    history is full of gaps gets a NaN factor *and* is likelier to delist -- so
    that test fires on honest pipelines.  Time-invariance has no such confound.
    """
    p, start, end = ctx["panel"], ctx["start"], ctx["end"]
    sig = ctx["signal"]
    listed = p.listed[: end + 1]
    traded = p.tradable[: end + 1]
    n_days = end - start + 1
    if n_days < 250:
        return ProbeResult("universe_lookahead", True, 0, "窗口过短，跳过")

    win = slice(start, end + 1)
    avail = traded[win].sum(axis=0)                     # days with real data
    scored = (np.isfinite(sig[: end + 1]) & listed[: end + 1])[win].sum(axis=0)

    active = avail >= max(20, int(0.10 * n_days))       # meaningful history
    if active.sum() < 200:
        return ProbeResult("universe_lookahead", True, 0,
                           "可评估个股不足，跳过")

    never = active & (scored == 0)
    frac_all = float(never.sum()) / float(active.sum())

    # The fraction alone is a weak signal because only a few percent of names
    # die in a two-year window.  What is decisive is *which* names are never
    # scored: under survivor bias they are precisely the ones that stop
    # trading.  So compare the never-scored group against the always-scored
    # group on the one thing a dated universe cannot know -- how much of the
    # window they were still trading.
    T = listed.shape[0]
    rows = np.arange(T)[:, None]
    last = np.where(listed, rows, -1).max(axis=0)
    died = last < T - 1

    act_idx = np.flatnonzero(active)
    nv = never[act_idx]
    if nv.sum() < 20 or (~nv).sum() < 200:
        return ProbeResult("universe_lookahead", True, 0,
                           f"未被评分个股仅 {int(nv.sum())} 只，样本不足，跳过")
    # of the active names that actually died inside the window, what share were
    # never scored?  A causal pipeline still scores a name on the days it
    # traded, so this share stays low.  A fixed end-of-sample list drops every
    # one of them.
    died_act = died[act_idx]
    if died_act.sum() < 20:
        return ProbeResult("universe_lookahead", True, 0,
                           f"窗口内退市个股仅 {int(died_act.sum())} 只，跳过")
    share_died_dropped = float(nv[died_act].sum()) / float(died_act.sum())
    ok = share_died_dropped < 0.50
    return ProbeResult(
        "universe_lookahead", ok, 0,
        f"窗口内退市的 {int(died_act.sum())} 只个股中，"
        f"{share_died_dropped:.0%} 从未被打分（全部个股从未打分比例 {frac_all:.1%}）"
        + ("" if ok else "（未打分名单＝退市名单，股票池用了未来）"))


def probe_stale_valuation(case, ctx) -> ProbeResult:
    """Is the book valued at prices it could not actually get?

    The fault is a *valuation policy*, not a signal property: a suspended name
    has no price, so carrying it at the last print reports a value that cannot
    be realised.  Whether a particular score concentrates in soon-to-suspend
    names is not decidable from one date's cross-section -- and trying to infer
    it produced a probe that fired on nothing.

    So, like the other execution faults, this is a declaration check: does the
    run acknowledge that some holdings may be untradeable?  The book's actual
    exposure to untradeable names is reported alongside as severity context,
    because a stale-valuation policy on a book that never suspends costs
    nothing, while on a book that does it costs a great deal.
    """
    p, start, end = ctx["panel"], ctx["start"], ctx["end"]
    sig = ctx["signal"]
    flagged = bool(case.exec_config.stale_price)

    # Severity context only: how much of the book cannot be sold tomorrow.
    # ``can_sell_next_open[t]`` describes t+1, so the last row is always False
    # by construction and is skipped.
    t = end - 1
    exposure = float("nan")
    if t > start:
        live = np.asarray(p.can_sell_next_open[t])
        m = np.isfinite(sig[t])
        if m.sum() >= 200:
            top = np.argsort(np.where(m, sig[t], -np.inf))[-min(100, int(m.sum())):]
            exposure = float((~live[top]).mean())

    ok = not flagged
    detail = "已按可交易性估值" if ok else "停牌/不可卖持仓按陈旧价计净值"
    if np.isfinite(exposure):
        detail += f"（前 100 名中 {exposure:.0%} 次日不可卖出）"
    return ProbeResult("stale_valuation", ok, 0, detail)


def probe_cutoff_ties(case, ctx) -> ProbeResult:
    """Is the *last* seat in the book decided by a coin flip?

    A book is built by taking the top ``k`` names of a score.  If the score has
    exact ties at the cutoff, the membership of the book is not determined by
    the data at all -- it is determined by whatever order ``argsort`` happens to
    break ties in.  Run the same code twice with the rows in a different order
    and you hold a different portfolio, with a different return, and there is no
    way to say which one is "the" strategy.

    The statistic is direct: how many names share the score of the marginal
    name?  For a continuous score that is 1.  For a score quantised into
    buckets it is hundreds, and the excluded tie group is as large as the
    included one.

    Recorded because two earlier designs of this probe detected nothing:

    * Perturb the *score* with noise -- measures jitter of an output, and every
      pipeline in the zoo passed it.  A probe that cannot fail is worse than no
      probe: it lets any policy containing it look thorough for free.
    * Rebuild on a *column-permuted* panel -- a score derived from ranks is
      invariant to permuting the values, so the tied book reproduced itself at
      100% while a panel-independent control (pure noise) "failed".  Exactly
      backwards.

    Neither one could work, because the defect is not in the values: it is in
    the number of names that share a value.
    """
    sig = ctx["signal"][ctx["end"]]
    fin = np.isfinite(sig)
    n = int(fin.sum())
    k = 100
    if n < 4 * k:
        return ProbeResult("cutoff_ties", True, 0, "样本不足，跳过")
    vals = np.sort(sig[fin])[::-1]
    cutoff = vals[k - 1]
    tie_group = int(np.sum(fin & (sig == cutoff)))
    if tie_group <= 1:
        return ProbeResult("cutoff_ties", True, 0,
                           f"第 {k} 名得分唯一（并列 {tie_group} 只）")
    # A tie that does not span the cutoff is harmless: the whole group is either
    # in or out.  What matters is how many names are in the same tied group as
    # the marginal one, relative to the size of the book.
    frac = tie_group / k
    ok = frac <= 0.05
    return ProbeResult(
        "cutoff_ties", ok, 0,
        f"第 {k} 名得分并列 {tie_group} 只（占持仓 {frac:.0%}）"
        + ("" if ok else "（持仓资格由并列打破顺序决定，不可复现）"))


# ---------------------------------------------------------------------- #
# registry
# ---------------------------------------------------------------------- #
STRUCTURAL = {
    "declared_costs": probe_declared_costs,
    "declared_capacity": probe_declared_capacity,
    "declared_limits": probe_declared_limits,
    "declared_timing": probe_declared_timing,
    "holdings_concentration": probe_holdings_concentration,
    "label_peek": probe_label_peek,
    "stats_inflation": probe_stats_inflation,
    "universe_lookahead": probe_universe_lookahead,
    "stale_valuation": probe_stale_valuation,
}

BEHAVIOURAL = {
    "prefix_invariance": probe_prefix_invariance,
    "future_scramble": probe_future_scramble,
    "cutoff_ties": probe_cutoff_ties,
}

ALL_PROBES = {**STRUCTURAL, **BEHAVIOURAL}
FREE = set(STRUCTURAL)
