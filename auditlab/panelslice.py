"""A panel restricted to rows ``0..cut``.

This is the honest way to test prefix invariance: instead of hiding the future
from a pipeline that can still index it, we *delete* the future.  A pipeline
that needs it will either crash or return NaN, and either way it fails to
reproduce its own earlier decision.

The view is cheap: it slices rather than copies, and it exposes the same surface
a builder uses (``ret``, ``adj_close``, ``forward_returns``, ``trailing``,
``delay``, ``limit_up_open``, ...).
"""

from __future__ import annotations

import numpy as np


class SlicedPanel:
    def __init__(self, base, cut: int):
        self._b = base
        self._cut = int(cut)

    def _sl(self, a):
        return np.asarray(a)[: self._cut + 1]

    # -- shape ---------------------------------------------------------
    @property
    def N(self): return self._b.N
    @property
    def D(self): return self._cut + 1
    @property
    def dates(self): return self._b.dates[: self._cut + 1]
    @property
    def codes(self): return self._b.codes

    # -- arrays --------------------------------------------------------
    ret = property(lambda self: self._sl(self._b.ret))
    adj_close = property(lambda self: self._sl(self._b.adj_close))
    adj_open = property(lambda self: self._sl(self._b.adj_open))
    raw_close = property(lambda self: self._sl(self._b.raw_close))
    raw_open = property(lambda self: self._sl(self._b.raw_open))
    close = property(lambda self: self._sl(self._b.close))
    open = property(lambda self: self._sl(self._b.open))
    high = property(lambda self: self._sl(self._b.high))
    low = property(lambda self: self._sl(self._b.low))
    amt = property(lambda self: self._sl(self._b.amt))
    is_st = property(lambda self: self._sl(self._b.is_st))
    tradable = property(lambda self: self._sl(self._b.tradable))
    limit_up_open = property(lambda self: self._sl(self._b.limit_up_open))
    limit_down_open = property(lambda self: self._sl(self._b.limit_down_open))
    cumadj = property(lambda self: self._sl(self._b.cumadj))
    adv60 = property(lambda self: self._sl(self._b.adv60))

    # -- methods -------------------------------------------------------
    def forward_returns(self, horizon: int = 5):
        """Recomputed on the slice: the last ``horizon`` rows become NaN.

        This is what makes label-peeking detectable: a pipeline that uses
        ``forward_returns`` cannot produce a score at ``cut`` any more.
        """
        a = self.adj_close
        out = np.full(a.shape, np.nan)
        if a.shape[0] > horizon:
            out[:-horizon] = a[horizon:] / a[:-horizon] - 1.0
        return out

    def forward_open_returns(self, horizon: int = 5):
        a = self.adj_open
        out = np.full(a.shape, np.nan)
        if a.shape[0] > horizon + 1:
            out[:-horizon - 1] = a[horizon + 1:] / a[1:-horizon] - 1.0
        return out

    def trailing(self, x, win, op="mean"):
        import pandas as pd
        mp = max(2, win // 2)
        df = pd.DataFrame(np.asarray(x))
        if op == "mean":
            return df.rolling(win, min_periods=mp).mean().to_numpy()
        if op == "std":
            return df.rolling(win, min_periods=mp).std(ddof=0).to_numpy()
        if op == "median":
            return df.rolling(win, min_periods=mp).median().to_numpy()
        if op == "sum":
            return df.rolling(win, min_periods=mp).sum().to_numpy()
        if op == "max":
            return df.rolling(win, min_periods=mp).max().to_numpy()
        raise ValueError(op)

    def delay(self, x, k):
        x = np.asarray(x)
        if k == 0:
            return x.copy()
        out = np.full(x.shape, np.nan)
        out[k:] = x[:-k]
        return out

    def cs_zscore(self, x, clip: float = 5.0):
        from .panel import Panel
        return Panel.cs_zscore(x, clip)

    def __getattr__(self, item):
        return getattr(self._b, item)
