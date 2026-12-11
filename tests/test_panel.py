"""Panel invariants: causality, masks, and the two bugs found in this file.

Both bugs below were real, found by the audit machinery this project is about.
They are kept as regression tests because a causality leak in the *data layer*
is invisible to every downstream statistic -- it makes results look better, so
nothing ever complains.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def panel():
    from auditlab.panel import Panel
    return Panel()


def test_shapes_agree(panel):
    for name in ("close", "open", "high", "low", "amt", "cumadj"):
        assert getattr(panel, name).shape == (panel.D, panel.N), name


def test_forward_returns_only_look_forward(panel):
    """``forward_returns(h)[t]`` must equal ``close[t+h]/close[t]-1``."""
    a = panel.adj_close
    f = panel.forward_returns(5)
    t = 500
    j = int(np.flatnonzero(np.isfinite(a[t]) & np.isfinite(a[t + 5]))[0])
    assert f[t, j] == pytest.approx(a[t + 5, j] / a[t, j] - 1.0, rel=1e-12)


def test_forward_returns_tail_is_nan(panel):
    f = panel.forward_returns(5)
    assert np.isnan(f[-5:]).all(), "the last h rows have no label"


def test_limit_band_is_daywise_not_whole_history(panel):
    """Regression: the band used ``is_st.any(axis=0)``, leaking a stock's entire
    ST history into every day it ever traded.

    A name that is ST on some days and not on others must have a band that
    changes with the day.  If it is constant, the leak is back.
    """
    st = panel.is_st
    mixed = np.flatnonzero(st.any(axis=0) & ~st.all(axis=0))
    if len(mixed) == 0:
        pytest.skip("no ST/non-ST transition in this panel")
    j = int(mixed[0])
    b = panel.limit_band[:, j]
    assert len(np.unique(b)) > 1, "limit band is constant for a name that changes ST status"


def test_limit_band_values_are_legal(panel):
    b = panel.limit_band
    assert set(np.unique(b)) <= {0.05, 0.10, 0.20}


def test_can_buy_excludes_st_and_up_limit(panel):
    ok = panel.can_buy_next_open
    # ``ok[t]`` is about trading on day t+1, so it must be compared against the
    # day-(t+1) status arrays, shifted down by one row.
    shifted_st = np.zeros_like(ok, dtype=bool)
    shifted_st[:-1] = panel.is_st[1:]
    assert not (ok & shifted_st).any(), "buying an ST name must be disallowed"
    shifted_lu = np.zeros_like(ok, dtype=bool)
    shifted_lu[:-1] = panel.limit_up_open[1:]
    assert not (ok & shifted_lu).any(), "buying through an up-limit must be disallowed"


def test_masks_never_use_todays_future(panel):
    """``can_buy_next_open[t]`` must not depend on anything after ``t+1``."""
    ok = panel.can_buy_next_open
    assert not ok[-1].any(), "the last row has no t+1 to trade into"


def test_adv60_is_trailing(panel):
    """``adv60[t]`` must be a function of rows ``<= t`` only.

    Checked by the defining property rather than by re-deriving the median:
    recompute it on a truncated panel and compare.  Cheap on one date.
    """
    from auditlab.panelslice import SlicedPanel
    t = panel.D // 2
    full = panel.adv60[t]
    sliced = SlicedPanel(panel, t).adv60
    part = np.asarray(sliced)[t]
    m = np.isfinite(full) & np.isfinite(part)
    assert m.sum() > 100
    np.testing.assert_allclose(part[m], full[m], rtol=1e-5)


def test_cs_rank_is_bounded_and_nan_safe():
    from auditlab.panel import Panel
    x = np.array([[1.0, 2.0, np.nan, 4.0],
                  [np.nan, np.nan, np.nan, np.nan]])
    r = Panel.cs_rank(x)
    assert np.isnan(r[1]).all()
    fin = r[0][np.isfinite(r[0])]
    assert (fin > 0).all() and (fin < 1).all()
    assert np.isnan(r[0, 2])


def test_delay_shifts_correctly(panel):
    x = np.arange(10.0).reshape(5, 2)
    d = panel.delay(x, 2)
    assert np.isnan(d[:2]).all()
    np.testing.assert_allclose(d[2:], x[:-2])
