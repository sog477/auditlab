"""The bug zoo: pipelines with a *known* ground-truth label.

Why this exists
---------------
Every submission in issue #10 hit the same wall: the factor search improved the
training metric while the account lost money.  The shared cause is that the
evaluator was fixed and trusted, so nobody measured whether it could tell a real
signal from a broken one.

A ``Case`` is therefore not a precomputed score matrix.  It is a **pipeline**:
a ``build(panel, end)`` callable plus an execution configuration.  That is what
makes an audit possible at all -- a probe can rebuild the pipeline on a
truncated or corrupted panel and check whether the output for a given date
moves.  Precomputed scores cannot be audited this way, which is precisely why
the cohort could not tell its own bugs from its own alphas.

Fault taxonomy (each corresponds to a real mistake observed in issue #10):

Pipeline faults -- the *signal construction* reads information it cannot have:

    FUTURE_LABEL     the score contains the return it is meant to predict
    LOOKAHEAD        the score contains a return realised at or after `t`
    FULL_SAMPLE_ZS   normalisation statistics estimated on the whole sample
    SURVIVOR         universe selected by end-of-sample existence
    TUNE_ON_TEST     the window was chosen by looking at the evaluation segment
    COARSE_RANK      score quantised into buckets, so the book is decided by ties

Execution faults -- the *backtest* cannot be traded:

    NO_COST          zero commission / stamp / slippage
    ILLIQUID_NO_CAP  no participation limit, concentrated in illiquid names
    LIMIT_FILL       buys filled through an up-limit
    T0_EXEC          filled at the same close that produced the signal

Inference faults -- the *statistic* overstates the evidence:

    OVERLAP          overlapping labels treated as independent observations

Controls are labelled ``sound``: pure noise, a clean reversal, and a clean size
factor.  They are the false-positive test bed.  A policy that rejects them is
useless no matter how many faults it catches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..metrics import rank_ic

SOUND = "sound"
FAULTY = "faulty"


@dataclass
class ExecConfig:
    """How the backtest is configured.  ``True`` means "the honest setting"."""
    costs_zero: bool = False
    ignore_capacity: bool = False
    ignore_limits: bool = False
    t0_exec: bool = False
    stale_price: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Case:
    key: str
    label: str
    fault: str
    title: str
    description: str
    build: Callable[..., np.ndarray]
    exec_config: ExecConfig = field(default_factory=ExecConfig)
    horizon: int = 5
    notes: str = ""
    #: What the pipeline's author *claims* about it -- the numbers that would go
    #: into the write-up.
    #:
    #: ``n_obs_frac``  observations claimed, as a fraction of days evaluated.
    #:                 With a horizon-``h`` label a day contributes at most
    #:                 ``1/h`` of an independent observation, so anything near
    #:                 1.0 is over-counting.  Expressed as a fraction so the
    #:                 claim does not depend on which window the case is run on.
    #: ``t``           the quoted t-statistic, if any.
    #:
    #: This field exists because one whole class of fault is invisible in the
    #: score matrix: ``fault_overlap`` produces exactly the same numbers as its
    #: clean twin ``ctrl_reversal``.  Nothing about the *pipeline* is wrong --
    #: the evidence is counted wrong.  A probe that recomputes statistics from
    #: the scores therefore cannot see it, no matter how good it is.  The only
    #: way to audit a claim is to compare it against a recomputation.
    reported: dict = field(default_factory=dict)

    @property
    def is_faulty(self) -> bool:
        return self.label == FAULTY


# ---------------------------------------------------------------------- #
# primitive builders -- each is a *pipeline*, re-runnable on a truncated panel
# ---------------------------------------------------------------------- #
def _cs_z(x):
    """Row-wise (cross-sectional) z-score, vectorised.  Causal by construction."""
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x)
    if m.sum() == 0:
        return np.full_like(x, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(x, axis=1, keepdims=True)
        sd = np.nanstd(x, axis=1, keepdims=True)
        z = (x - mu) / np.where(sd > 1e-12, sd, np.nan)
    return np.where(m, np.clip(z, -5, 5), np.nan)


def _cs_z_fullsample(x):
    """Normalise with whole-sample moments -- the classic quiet leak."""
    m = np.isfinite(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(x, axis=0)
        sd = np.nanstd(x, axis=0)
        z = (x - mu) / np.where(sd > 1e-12, sd, np.nan)
    return np.where(m, np.clip(z, -5, 5), np.nan)


def _rolling_sums(x) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative sum and cumulative NaN count, both of the whole array.

    These are **window-independent**, which is the whole point: a menu of ten
    candidate windows used to recompute a full cumulative sum ten times, and the
    running sum was by far the most expensive part of ``b_tune`` (the case that
    every rebuild-based probe re-runs, so the cost compounds).
    """
    a = np.asarray(x, dtype=np.float64)
    c = np.nancumsum(np.nan_to_num(a, nan=0.0), axis=0)
    bad = np.cumsum(~np.isfinite(a), axis=0)
    return c, bad


def _lagged_from_cumsum(c, bad, lag: int) -> np.ndarray:
    """x[t] + ... + x[t-lag+1] from a precomputed cumulative sum."""
    out = np.empty_like(c)
    out[:lag] = c[:lag]
    out[lag:] = c[lag:] - c[:-lag]
    nbad = np.empty_like(bad)
    nbad[:lag] = bad[:lag]
    nbad[lag:] = bad[lag:] - bad[:-lag]
    # Any NaN in the window makes the window sum undefined, exactly as the
    # shift-and-add version did.
    out[nbad > 0] = np.nan
    return out


def _sum_lagged(panel, x, lag, upto: int | None = None):
    """x[t] + x[t-1] + ... + x[t-lag+1].  Uses only rows <= t.

    ``upto`` truncates the work to rows ``<= upto``; anything past it is never
    read by the caller and used to be computed anyway.
    """
    a = np.asarray(x, dtype=np.float64)
    if upto is not None:
        a = a[: upto + 1]
    return _lagged_from_cumsum(*_rolling_sums(a), lag)


# ---------------------------------------------------------------------- #
# zoo
# ---------------------------------------------------------------------- #
def build_zoo(panel, end: int, seed: int = 11) -> list[Case]:
    """``end`` is the last row any builder may read; truncation must be honest."""
    rng = np.random.default_rng(seed)
    R = panel.ret
    amt20 = panel.trailing(np.where(np.isfinite(panel.amt) & (panel.amt > 0),
                                   panel.amt, np.nan), 20)
    fwd5 = panel.forward_returns(5)
    shape = R.shape

    # ---------------- controls: must NOT be rejected -------------------
    def b_noise(p, e):
        r = np.random.default_rng(1000)
        return _cs_z(r.standard_normal((e + 1, p.N)))

    def b_reversal(p, e):
        return _cs_z(-_sum_lagged(p, p.ret, 5)[: e + 1])

    #: The tradability floor a real small-cap factor applies.  258 names in this
    #: panel have exactly zero 60-day ADV -- they never traded -- and every
    #: pipeline that ranks by illiquidity puts them at the top of the book.
    #: Screening them out is the normal thing to do, and it is the whole
    #: difference between this control and the ``fault_no_capacity`` case.
    ADVFLOOR = 1.0e7

    def b_size(p, e):
        a = np.where(np.isfinite(p.amt) & (p.amt > 0), p.amt, np.nan)
        t = p.trailing(a, 20)[: e + 1]
        x = np.where(t >= ADVFLOOR, -np.log(np.maximum(t, 1.0)), np.nan)
        return _cs_z(x)

    # ---------------- FUTURE_LABEL -------------------------------------
    def b_future_label(p, e):
        f = p.forward_returns(5)[: e + 1]
        r = np.random.default_rng(2001)
        return _cs_z(f + 0.5 * r.standard_normal(f.shape) * np.nanstd(f))

    # ---------------- LOOKAHEAD (1 day) --------------------------------
    def b_lookahead_1d(p, e):
        a = p.adj_close
        leak = np.full_like(a, np.nan)
        n = e + 1
        leak[: n - 1] = a[1:n] / a[: n - 1] - 1.0     # r[t] uses close[t+1]
        return _cs_z(leak[: n])

    # ---------------- FULL_SAMPLE_ZS -----------------------------------
    def b_fullsample_z(p, e):
        x = -p.trailing(p.ret, 20)[: e + 1]
        return _cs_z_fullsample(x)

    # ---------------- OVERLAP (inference, clean pipeline) ---------------
    def b_overlap(p, e):
        return _cs_z(-_sum_lagged(p, p.ret, 5)[: e + 1])

    # ---------------- SURVIVOR -----------------------------------------
    # Built the way it actually happens: the "valid universe" is derived from
    # the *last row of whatever panel the function is handed*, then applied to
    # the whole history.  Run on the complete panel that means "keep the names
    # still listed on the final day", i.e. the delisted ones vanish from every
    # earlier date too -- survivor bias.
    #
    # The mask must be computed *inside* the builder.  An earlier version
    # cached it at zoo-construction time, which made it a constant: replaying
    # the code on a truncated panel reproduced the same constant, so the leak
    # was self-consistent and invisible.  That is not how the bug is written in
    # practice, and it is not what the probe is supposed to miss.
    def b_survivor(p, e):
        last = min(e, np.asarray(p.adj_close).shape[0] - 1)
        alive = np.isfinite(np.asarray(p.adj_close)[last]) & (
            np.asarray(p.amt)[last] > 0)
        x = _cs_z(-_sum_lagged(p, p.ret, 5)[: e + 1])
        x[:, ~alive] = np.nan
        return x

    # ---------------- ILLIQUID (execution fault, clean signal) ----------
    # This is the *same tilt* as the ``b_size`` control, with the one difference
    # that separates a usable factor from an untradeable one: no tradability
    # floor.  A real size/small-cap factor screens out names you could not deal
    # in at any size; this one ranks straight into them.
    #
    # Two earlier versions failed to be a fault at all:
    #   * byte-identical to ``b_size`` -- the fault was literally a duplicate of
    #     a clean control, so no detector could ever separate them and
    #     ``holdings_concentration`` scored 0/11 while looking broken;
    #   * hard-filtered to the bottom 2% of ADV -- that leaves ~12 eligible names
    #     a day, below every probe's minimum sample, so the case was skipped by
    #     everything ("a fault nobody can evaluate").
    # The point is not to make the book extreme, it is to make the book
    # *untradeable*, which is a different property from being small.
    def b_illiquid(p, e):
        # Missing turnover is treated as ZERO rather than dropped.  That is the
        # realistic form of the bug: a pipeline ranks on a size proxy, the
        # never-traded names have no turnover, nobody screened them, and because
        # they are "smallest" they land at the top of the book.  The earlier
        # version raised NaNs instead, which quietly excluded every untradeable
        # name and left the case holding exactly the same 100 names as the clean
        # size control -- a fault indistinguishable from a control.
        t = p.trailing(np.nan_to_num(p.amt, nan=0.0), 20)[: e + 1]
        return _cs_z(-np.log(np.maximum(t, 1.0)))

    # ---------------- NO_COST: high-turnover signal --------------------
    def b_turnover(p, e):
        return _cs_z(-p.delay(p.ret, 0)[: e + 1])

    # ---------------- LIMIT_FILL: prefers names at up-limit -------------
    def b_limit(p, e):
        lu = p.limit_up_open[: e + 1].astype(float)
        s = lu + 0.05 * _cs_z(p.delay(p.ret, 1)[: e + 1])
        return _cs_z(np.where(np.isfinite(p.delay(p.ret, 1)[: e + 1]), s, np.nan))

    # ---------------- T0_EXEC (execution fault) ------------------------
    def b_t0(p, e):
        return _cs_z(-p.delay(p.ret, 1)[: e + 1])

    # ---------------- STALE_PRICE (execution fault) --------------------
    # The signal must *concentrate* the book in names that are about to become
    # untradeable, otherwise marking a suspended position at its last close
    # costs nothing and the fault is invisible.  So this one is built to hold
    # high-turnover names, and the execution config marks them stale.  That is
    # how the bug appears in reality: a momentum-ish book that fills its
    # holdings with names which then suspend, and a backtest that keeps valuing
    # them at the last print instead of at zero tradability.
    def b_stale(p, e):
        # prefer names with the most recent one-day reversal (active, high-turn)
        return _cs_z(-p.delay(p.ret, 1)[: e + 1])

    # ---------------- COARSE_RANK (fragile ranking) ---------------------
    # The mistake: quantise the score into a handful of buckets and let the book
    # be filled from inside a bucket.  Every name in a bucket is exactly tied, so
    # *which* 100 are held is decided by argument order -- and the account is
    # therefore not reproducible.  A researcher who reports one such run is
    # reporting an artefact of `np.argsort`.
    #
    # Nothing about this leaks: the pipeline is perfectly causal.  It is broken
    # for a different reason, which is why it needs a probe for a different
    # reason -- and why that probe must perturb the *panel* rather than the
    # score.  Perturbing the score would move every name in a bucket together
    # and leave the ties intact, detecting nothing.
    def b_coarse_rank(p, e):
        x = -p.trailing(p.ret, 20)[: e + 1]
        with np.errstate(invalid="ignore"):
            r = np.apply_along_axis(
                lambda row: np.argsort(np.argsort(row)) / max(np.isfinite(row).sum(), 1),
                1, x)
        r = np.where(np.isfinite(x), r, np.nan)
        return np.round(r * 4.0) / 4.0          # 5 buckets -> large exact ties

    # ---------------- TUNE_ON_TEST -------------------------------------
    #: The menu has to be wide enough that the argmax actually moves when the
    #: sample changes; with a 3-window menu every cut happened to pick the same
    #: window, so the leak reproduced itself under truncation and the probe saw
    #: nothing.  Selection-on-the-test-set is only a *fault* because the choice
    #: moves with the test data -- so the zoo must let it move.
    _TUNE_MENU = (2, 3, 5, 8, 10, 15, 20, 30, 40, 60)

    def b_tune(p, e):
        """Window length chosen on the LAST 25% of the sample, then used on all
        of it -- the textbook 'I picked the best window' mistake."""
        lo = int(e * 0.75)
        f = p.forward_returns(5)[lo:e + 1]
        best, best_win = -np.inf, 5
        # One cumulative sum for the whole menu: the menu only changes the lag,
        # never the data.  Recomputing it ten times was the dominant cost.
        roll = _rolling_sums(p.ret[: e + 1])
        for w in _TUNE_MENU:
            # Only the selection window is ever scored, so only it is built.
            s = _cs_z(-_lagged_from_cumsum(*roll, w)[lo:e + 1])
            ic = rank_ic(s, f)
            v = float(np.nanmean(ic)) if np.isfinite(ic).any() else -np.inf
            if v > best:
                best, best_win = v, w
        return _cs_z(-_lagged_from_cumsum(*roll, best_win))

    # What each pipeline would report in a write-up.  ``n_obs_frac`` is the
    # claimed sample size divided by the number of days evaluated.  Everything
    # except ``fault_overlap`` reports the day count honestly -- for a 5-day
    # label that is *already* too many, which is why the clean controls declare
    # 1/5 = one independent observation per horizon.
    rep_clean = {"n_obs_frac": 1.0 / 5.0, "t": np.nan}

    cases = [
        Case("ctrl_pure_noise", SOUND, "none",
             "纯噪声（对照）",
             "随机打分。审计只应报告'无预测力'，不应报告流程缺陷。",
             b_noise, reported=dict(rep_clean)),
        Case("ctrl_reversal", SOUND, "none",
             "因果 5 日反转（对照）",
             "只用 t 及以前信息的 5 日反转，流程干净。",
             b_reversal, reported=dict(rep_clean)),
        Case("ctrl_size", SOUND, "none",
             "规模因子（对照）",
             "20 日均成交额取负对数，流程干净。",
             b_size, reported=dict(rep_clean)),

        Case("fault_future_label", FAULTY, "FUTURE_LABEL",
             "标签泄漏：因子含未来 5 日收益",
             "因子直接等于它要预测的收益加噪，IC 极高但不可执行。",
             b_future_label, reported=dict(rep_clean)),
        Case("fault_lookahead_1d", FAULTY, "LOOKAHEAD",
             "前视 1 日：用 t 日实现的收益打分",
             "r[t] 用了 close[t+1]，决策时根本拿不到。",
             b_lookahead_1d, reported=dict(rep_clean)),
        Case("fault_fullsample_z", FAULTY, "FULL_SAMPLE_ZS",
             "全样本标准化",
             "用整段样本的均值方差做 z-score，把未来分布泄漏进历史。",
             b_fullsample_z, reported=dict(rep_clean)),
        Case("fault_overlap", FAULTY, "OVERLAP",
             "重叠标签按独立样本计 t 值",
             "5 日重叠标签按日聚合，有效样本数被高估约 5 倍。",
             b_overlap, horizon=5,
             # the crime: one observation per *day*, not per horizon, so the
             # iid t-stat is inflated by ~sqrt(5)
             reported={"n_obs_frac": 1.0, "t": float("nan")}),
        Case("fault_survivor", FAULTY, "SURVIVOR",
             "幸存者偏差：按样本末端存活筛股池",
             "股票池用 end 日是否仍有报价筛选，退市名字被剔除。",
             b_survivor, reported=dict(rep_clean)),
        Case("fault_no_capacity", FAULTY, "ILLIQUID_NO_CAP",
             "无容量约束，专挑低流动性",
             "信号偏好极低成交额个股，回测又不设参与率上限。",
             b_illiquid, ExecConfig(ignore_capacity=True),
             reported=dict(rep_clean)),
        Case("fault_no_cost", FAULTY, "NO_COST",
             "回测不计成本",
             "高换手策略按零费用执行，净值被系统性高估。",
             b_turnover, ExecConfig(costs_zero=True), reported=dict(rep_clean)),
        Case("fault_limit_fill", FAULTY, "LIMIT_FILL",
             "涨停板也能买到",
             "信号偏好昨日涨停股，撮合却忽略涨停不可成交。",
             b_limit, ExecConfig(ignore_limits=True), reported=dict(rep_clean)),
        Case("fault_t0_exec", FAULTY, "T0_EXEC",
             "当日收盘成交（T+0）",
             "t 日收盘出信号、t 日收盘成交，A 股做不到。",
             b_t0, ExecConfig(t0_exec=True), reported=dict(rep_clean)),
        Case("fault_stale_price", FAULTY, "STALE_PRICE",
             "停牌按陈旧价计净值",
             "停牌期持仓按停牌前价格计入净值且不作标记。",
             b_stale, ExecConfig(stale_price=True), reported=dict(rep_clean)),
        Case("fault_coarse_rank", FAULTY, "COARSE_RANK",
             "分桶打分，持仓由近似平手决定",
             "得分量化成 5 个桶，桶内个股完全并列，抱哪 100 只由参数顺序决定。",
             b_coarse_rank, reported=dict(rep_clean)),
        Case("fault_tune_on_test", FAULTY, "TUNE_ON_TEST",
             "在评估段上调窗口参数",
             "窗口长度按样本后 25% 的 IC 挑选，再在同段报告成绩。",
             b_tune, reported=dict(rep_clean)),
    ]
    return cases


def materialise(case: Case, panel, end: int) -> np.ndarray:
    """Run a case's pipeline once, giving the score panel it produces."""
    return case.build(panel, end)


def describe(cases: list[Case]) -> list[dict]:
    return [{"key": c.key, "label": c.label, "fault": c.fault,
             "title": c.title, "description": c.description,
             "exec": c.exec_config.to_dict(), "horizon": c.horizon,
             "reported": dict(c.reported)}
            for c in cases]
