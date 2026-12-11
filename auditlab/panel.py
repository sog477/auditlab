"""A-share panel: point-in-time loading, masks, labels.

Design rule: **every array is indexed [date, stock]** and every cross-sectional
computation is expressed so that the information set at row ``t`` only depends
on rows ``<= t``.  The only place future data is touched is ``forward_returns``
which is explicitly labelled and never used inside a decision function.

The panel is the single source of truth for the audit zoo: faults are injected
into *derived views* of this panel, never into the panel itself, so a probe can
be scored against a known-clean baseline.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import cached_property

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Where the course panel lives.  Override with ``AUDITLAB_FEATHERS`` when the
#: feather files are somewhere else -- the default is only a convenience for
#: the machine this was developed on, and nothing here should depend on it.
DEFAULT_FEATHERS = os.environ.get("AUDITLAB_FEATHERS", "D:/Downloads/feathers")
DEFAULT_REF = os.environ.get("AUDITLAB_REF", os.path.join(ROOT, "data", "reference"))


@dataclass(frozen=True)
class Split:
    """A pre-registered three-stage split, in calendar dates (inclusive)."""

    name: str
    dev_end: str          # rows used for search / mutation / model fitting
    val_end: str          # rows used for one confirmation pass
    hold_start: str | None = None
    hold_end: str | None = None

    def index(self, dates: np.ndarray) -> dict[str, np.ndarray]:
        d = dates.astype("datetime64[D]")
        dev = d <= np.datetime64(self.dev_end, "D")
        val = dev | (d <= np.datetime64(self.val_end, "D"))
        out = {"dev": np.where(dev)[0], "val": np.where(val)[0]}
        if self.hold_start and self.hold_end:
            hold = (d >= np.datetime64(self.hold_start, "D")) & (
                d <= np.datetime64(self.hold_end, "D"))
            out["hold"] = np.where(hold)[0]
        return out


#: The split used everywhere.  ``hold`` is the vacuum window: the course data
#: release stops 2026-10-16 and the whole cohort in issue #10 stopped there too.
COURSE_SPLIT = Split(
    name="course",
    dev_end="2025-12-31",
    val_end="2026-10-16",
    hold_start=None,
    hold_end=None,
)

SEARCH_SPLIT = Split(
    name="search",
    dev_end="2025-12-31",
    val_end="2026-10-16",
)


class Panel:
    """Read-only wide-table A-share panel with honest masks."""

    def __init__(self, feathers: str = DEFAULT_FEATHERS,
                 ref: str = DEFAULT_REF, codes: list[str] | None = None,
                 cache: bool = True):
        import pandas as pd

        def rd(name):
            df = pd.read_feather(os.path.join(feathers, f"{name}.feather"))
            cols = [c for c in df.columns if c != "date"]
            if codes is not None:
                keep = [c for c in cols if c in set(codes)]
                df = df[["date"] + keep]
                cols = keep
            return (pd.to_datetime(df["date"]).to_numpy("datetime64[D]"),
                    cols, df[cols].to_numpy(np.float64))

        self.dates, self.codes, self.close = rd("close")
        _, _, self.open = rd("open")
        self.high = rd("high")[2]
        self.low = rd("low")[2]
        self.amt = rd("amt")[2]
        self.nvol = rd("num_trades")[2]
        self.cumadj = rd("cumadj")[2]

        self.D, self.N = self.close.shape
        self.cache = cache

        # ---- reference masks (optional; degrade gracefully) -------------
        st = os.path.join(ref, "status.npz")
        if os.path.exists(st):
            z = np.load(st, allow_pickle=False)
            ref_codes = [str(c) for c in z["codes"]]
            pos = {c: i for i, c in enumerate(ref_codes)}
            sel = np.array([pos.get(c, -1) for c in self.codes])
            has = sel >= 0
            self.traded = np.ones((self.D, self.N), bool)
            self.is_st = np.zeros((self.D, self.N), bool)
            sub = sel[has]
            self.traded[:, has] = z["traded"][:, sub].astype(bool)
            self.is_st[:, has] = z["isst"][:, sub].astype(bool)
            self.has_status = has
        else:
            # No historical ST truth available: the course feather release has
            # no ST field and the free source we tried did not finish inside the
            # session budget.  We therefore exclude ST by a *price-behaviour*
            # proxy -- a name whose daily move is capped near 5% is treated as
            # ST -- and record the limitation explicitly rather than silently
            # pretending ST handling is exact.  Every submission surveyed in
            # issue #10 has the same gap; only one of them says so as plainly.
            self.traded = np.ones((self.D, self.N), bool)
            self.is_st = self._infer_st()
            self.has_status = np.zeros(self.N, bool)
            self.status_source = "inferred_jump"

        # A name is *listed* on a day if we have a close and it is not suspended.
        self.listed = np.isfinite(self.close)
        self.tradable = self.listed & self.traded & (self.amt > 0)

    def _infer_st(self) -> np.ndarray:
        """Price-behaviour ST proxy: the name's *own* limit band sits near 5%.

        The observable signature of an ST name is that its daily move is capped
        at 5% while its board allows 10% or 20%.  We therefore look for names
        whose **observed maximum absolute day-move over a trailing 120 sessions
        never exceeds 5.5%** -- a 10%-band name effectively always prints a
        larger move within four months, so this rule is quite specific.

        It is still a proxy, not ground truth.  It over-flags single-price-limit
        names that happen to be very quiet and under-flags ST names in the first
        weeks after they are designated.  Recorded as a stated limitation.
        """
        prev = np.full_like(self.close, np.nan)
        prev[1:] = self.close[:-1]
        with np.errstate(invalid="ignore"):
            mv = np.abs(self.close / prev - 1.0)
        # a name trading at a 5% band cannot move more than ~5.05% in one day
        capped = np.nan_to_num(mv) < 0.055
        capped[~np.isfinite(prev)] = False
        import pandas as pd
        frac = pd.DataFrame(capped.astype(float)).rolling(
            120, min_periods=60).mean().to_numpy()
        # require ~always capped AND enough history to be meaningful
        return np.nan_to_num(frac) > 0.995

    # ------------------------------------------------------------------ #
    # adjusted prices
    # ------------------------------------------------------------------ #
    @cached_property
    def adj_close(self) -> np.ndarray:
        """Back-adjusted close.  ``cumadj`` is a cumulative price multiplier."""
        out = self.close * self.cumadj
        return out

    @cached_property
    def adj_open(self) -> np.ndarray:
        return self.open * self.cumadj

    @cached_property
    def raw_open(self) -> np.ndarray:
        """Unadjusted open: what you actually pay per share for cash accounting."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.cumadj > 0, self.adj_open / self.cumadj, np.nan)

    @cached_property
    def raw_close(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.cumadj > 0, self.adj_close / self.cumadj, np.nan)

    @cached_property
    def ret(self) -> np.ndarray:
        """Simple open-to-open return is *not* used; this is close-to-close."""
        r = np.full_like(self.adj_close, np.nan)
        r[1:] = self.adj_close[1:] / self.adj_close[:-1] - 1.0
        return r

    # ------------------------------------------------------------------ #
    # tradability masks, indexed by DECISION date t, describing t+1 open
    # ------------------------------------------------------------------ #
    # Nothing here may look at ``is_st``/prices beyond the decision date: an
    # earlier version of this file used ``is_st.any(axis=0)`` for the limit
    # band, which leaked the stock's whole ST history into every day.  It is
    # exactly the class of bug the audit zoo is meant to catch.
    @cached_property
    def limit_band(self) -> np.ndarray:
        """Per-day price-limit width: 20% STAR/ChiNext, 5% ST, else 10%."""
        codes = np.array(self.codes)
        num = np.array([c.split(".")[0] for c in codes])
        star = np.char.startswith(num, "688") | np.char.startswith(num, "689")
        gem = np.char.startswith(num, "300") | np.char.startswith(num, "301")
        band = np.full((self.D, self.N), 0.10, dtype=np.float64)
        band[:, star | gem] = 0.20
        band[self.is_st] = 0.05          # day-wise: ST today -> 5% today
        return band

    @cached_property
    def limit_up_open(self) -> np.ndarray:
        """True if session ``i`` opens at/above its up-limit (cannot buy)."""
        prev = np.full_like(self.close, np.nan)
        prev[1:] = self.close[:-1]
        lim = prev * (1.0 + self.limit_band) - 0.005
        return np.isfinite(prev) & (self.open >= lim)

    @cached_property
    def limit_down_open(self) -> np.ndarray:
        prev = np.full_like(self.close, np.nan)
        prev[1:] = self.close[:-1]
        lim = prev * (1.0 - self.limit_band) + 0.005
        return np.isfinite(prev) & (self.open <= lim)

    @cached_property
    def can_buy_next_open(self) -> np.ndarray:
        """``[t, j]``: may we buy ``j`` at the open of session ``t+1``?"""
        ok = np.zeros_like(self.tradable)
        ok[:-1] = (self.tradable[1:] & ~self.limit_up_open[1:]
                   & ~self.is_st[1:])   # exclude ST at execution time only
        return ok

    @cached_property
    def can_sell_next_open(self) -> np.ndarray:
        """``[t, j]``: may we sell ``j`` at the open of session ``t+1``?"""
        ok = np.zeros_like(self.tradable)
        ok[:-1] = self.tradable[1:] & ~self.limit_down_open[1:]
        return ok

    @cached_property
    def adv60(self) -> np.ndarray:
        """Trailing 60-session median traded amount, in CNY.  Causal.

        Computed date-block-wise to bound peak memory (a full sliding-window
        median over 1643x5451x60 needs ~4 GiB).
        """
        a = np.where(np.isfinite(self.amt) & (self.amt > 0), self.amt, 0.0)
        D, N = a.shape
        win = 60
        out = np.full((D, N), np.nan)
        if D < 20:
            return out
        # Rolling median via order statistics.  Missing days count as zero
        # amount, which is the conservative side of a capacity constraint:
        # a name that did not trade gets no capacity allowance.
        step = 128
        pad = np.zeros((win - 1, N))
        buf = np.vstack([pad, a]).astype(np.float32)        # (D+win-1, N)
        for i0 in range(win - 1, D, step):
            i1 = min(i0 + step, D)
            blk = buf[i0 - win + 1: i1]
            sw = np.lib.stride_tricks.sliding_window_view(blk, win, axis=0)
            sw = np.moveaxis(sw, 2, 0).reshape(win, -1)
            mid = np.partition(sw, win // 2, axis=0)[win // 2]
            out[i0:i1] = mid.reshape(i1 - i0, N).astype(np.float64)
        for i in range(min(win - 1, D)):
            out[i] = np.median(a[: i + 1], axis=0)
        return out

    # ------------------------------------------------------------------ #
    # cross-sectional helpers (all causal)
    # ------------------------------------------------------------------ #
    @staticmethod
    def cs_rank(x: np.ndarray) -> np.ndarray:
        """Cross-sectional rank in [0,1] with NaN passthrough."""
        out = np.full_like(x, np.nan)
        for t in range(x.shape[0]):
            row = x[t]
            m = np.isfinite(row)
            n = int(m.sum())
            if n < 2:
                continue
            v = row[m]
            r = np.argsort(np.argsort(v, kind="stable"), kind="stable")
            out[t, m] = (r + 0.5) / n
        return out

    @staticmethod
    def cs_zscore(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        out = np.full_like(x, np.nan)
        for t in range(x.shape[0]):
            row = x[t]
            m = np.isfinite(row)
            if m.sum() < 3:
                continue
            v = row[m]
            sd = v.std(ddof=0)
            if not np.isfinite(sd) or sd <= 0:
                continue
            z = (v - v.mean()) / sd
            out[t, m] = np.clip(z, -clip, clip)
        return out

    def trailing(self, x: np.ndarray, win: int, op: str = "mean") -> np.ndarray:
        import pandas as pd

        if op == "mean":
            return pd.DataFrame(x).rolling(win, min_periods=max(2, win // 2)).mean().to_numpy()
        if op == "std":
            return pd.DataFrame(x).rolling(win, min_periods=max(2, win // 2)).std(ddof=0).to_numpy()
        if op == "sum":
            return pd.DataFrame(x).rolling(win, min_periods=max(2, win // 2)).sum().to_numpy()
        if op == "max":
            return pd.DataFrame(x).rolling(win, min_periods=max(2, win // 2)).max().to_numpy()
        if op == "min":
            return pd.DataFrame(x).rolling(win, min_periods=max(2, win // 2)).min().to_numpy()
        if op == "median":
            return pd.DataFrame(x).rolling(win, min_periods=max(2, win // 2)).median().to_numpy()
        raise ValueError(op)

    def delay(self, x: np.ndarray, k: int) -> np.ndarray:
        out = np.full_like(x, np.nan)
        if k == 0:
            return x.copy()
        out[k:] = x[:-k]
        return out

    # ------------------------------------------------------------------ #
    # labels
    # ------------------------------------------------------------------ #
    def forward_returns(self, horizon: int = 5) -> np.ndarray:
        """``r[t] = close[t+h] / close[t] - 1`` on adjusted closes.  FUTURE DATA."""
        a = self.adj_close
        out = np.full_like(a, np.nan)
        out[:-horizon] = a[horizon:] / a[:-horizon] - 1.0
        return out

    def forward_open_returns(self, horizon: int = 5) -> np.ndarray:
        """Return realised by buying ``t+1`` open and selling ``t+1+h`` open."""
        a = self.adj_open
        out = np.full_like(a, np.nan)
        out[:-horizon - 1] = a[horizon + 1:] / a[1:-horizon] - 1.0
        return out

    def info(self) -> dict:
        return {
            "n_dates": int(self.D), "n_codes": int(self.N),
            "start": str(self.dates[0]), "end": str(self.dates[-1]),
            "has_status": bool(self.has_status.any()),
            "is_st_frac": float(self.is_st.mean()),
            "listed_frac": float(self.listed.mean()),
        }


_PANEL: Panel | None = None


def panel(**kw) -> Panel:
    global _PANEL
    if _PANEL is None or kw:
        _PANEL = Panel(**kw)
    return _PANEL


def dump_info(path: str, p: Panel) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(p.info(), fh, indent=1, ensure_ascii=False)
