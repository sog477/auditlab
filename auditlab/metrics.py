"""Metrics and statistical inference.

The cohort's shared failure mode was "IC went up, money did not".  This module
exists so that no statistic can be quoted without its null: every headline
number comes with a bootstrap interval, and every "best of N candidates" claim
comes with the multiple-testing-adjusted threshold it should be judged against.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------- #
# rank IC and its inference
# ---------------------------------------------------------------------- #
def rank_ic(signal: np.ndarray, fwd: np.ndarray, min_names: int = 30) -> np.ndarray:
    """Per-date cross-sectional Spearman correlation. NaN when undefined.

    Vectorised across dates: ranking is done row-wise with ``rankdata(axis=1)``
    and the correlation is accumulated on the *pairwise-finite* mask, so a
    missing value in either input removes that name from that date only.  The
    per-date loop this replaces cost ~2s per call on a 1643x5451 panel, which
    dominated every probe that touches an IC.
    """
    from scipy.stats import rankdata

    a = np.asarray(signal, dtype=np.float64)
    b = np.asarray(fwd, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(axis=1).astype(np.float64)
    ok_row = n >= min_names
    out = np.full(a.shape[0], np.nan)
    if not ok_row.any():
        return out

    # Rank over the JOINT-finite entries only.  Ranking each side over its own
    # finite set and masking afterwards silently changes the population a name
    # is ranked against, which shifts the correlation by ~1e-3 -- small enough
    # to survive a loose test and large enough to break exact replay.
    rows = np.flatnonzero(ok_row)
    block = 256                       # bound peak memory on a 1643x5451 panel
    for i0 in range(0, len(rows), block):
        idx = rows[i0:i0 + block]
        mm = m[idx]
        aj = np.where(mm, a[idx], np.nan)
        bj = np.where(mm, b[idx], np.nan)
        ra = rankdata(aj, axis=1, nan_policy="omit")
        rb = rankdata(bj, axis=1, nan_policy="omit")
        ma = np.where(mm, ra, 0.0)
        mb = np.where(mm, rb, 0.0)
        nn = n[idx]
        sum_a = ma.sum(axis=1)
        sum_b = mb.sum(axis=1)
        cov = (ma * mb).sum(axis=1) - sum_a * sum_b / nn
        va = (ma * ma).sum(axis=1) - sum_a * sum_a / nn
        vb = (mb * mb).sum(axis=1) - sum_b * sum_b / nn
        den = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = np.where(den > 0, cov / den, np.nan)
    return out


def math_sqrt(x: float) -> float:
    return float(np.sqrt(x)) if x > 0 else 0.0


def ic_summary(ic: np.ndarray, nw_lag: int | None = None) -> dict:
    """Mean IC, ICIR, and a Newey-West t-stat with automatic bandwidth."""
    x = ic[np.isfinite(ic)]
    n = len(x)
    if n < 10:
        return {"n": int(n), "mean": float("nan"), "icir": float("nan"),
                "t": float("nan"), "p": float("nan"), "pos_frac": float("nan")}
    mu = float(x.mean())
    sd = float(x.std(ddof=1))
    lag = nw_lag if nw_lag is not None else int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    lag = max(1, min(lag, n - 2))
    e = x - mu
    var = float(e @ e) / n
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        var += 2.0 * w * float(e[l:] @ e[:-l]) / n
    se = np.sqrt(max(var, 1e-18) / n)
    t = mu / se if se > 0 else float("nan")
    from scipy.stats import norm
    p = float(2.0 * (1.0 - norm.cdf(abs(t)))) if np.isfinite(t) else float("nan")
    return {
        "n": int(n), "mean": mu, "sd": sd,
        "icir": float(mu / sd) if sd > 0 else float("nan"),
        "icir_ann": float(mu / sd * np.sqrt(252.0 / max(1, _spacing(n)))) if sd > 0 else float("nan"),
        "t": float(t), "p": p, "nw_lag": int(lag),
        "pos_frac": float((x > 0).mean()),
    }


def _spacing(n: int) -> int:
    return 1


def null_max_abs_ic(n_candidates: int, n_days: int) -> float:
    """Expected max |mean IC| when the true IC is 0 and we try N candidates.

    Under H0 with T independent dates and cross-sectional Spearman IC having
    roughly sd ~ 1/sqrt(T'), the maximum of N draws of |mean IC| concentrates
    near sd * sqrt(2 ln N).  This is the number a search must beat, and it is
    the single most useful reality check for a factor-evolution loop.
    """
    if n_candidates < 2 or n_days < 10:
        return float("nan")
    sd_mean = 1.0 / np.sqrt(n_days)
    return float(sd_mean * np.sqrt(2.0 * np.log(n_candidates)))


# ---------------------------------------------------------------------- #
# portfolio metrics
# ---------------------------------------------------------------------- #
def nav_metrics(nav: np.ndarray, ret: np.ndarray | None = None,
                periods: int = 252) -> dict:
    nav = np.asarray(nav, float)
    if len(nav) < 3:
        return {}
    if ret is None:
        ret = np.full(len(nav), np.nan)
        ret[1:] = nav[1:] / nav[:-1] - 1.0
    r = ret[np.isfinite(ret)]
    if len(r) < 2:
        return {}
    total = float(nav[-1] / nav[0] - 1.0)
    years = len(nav) / periods
    cagr = float((nav[-1] / nav[0]) ** (1.0 / max(years, 1e-9)) - 1.0)
    vol = float(r.std(ddof=1) * np.sqrt(periods))
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(periods)) if r.std(ddof=1) > 0 else float("nan")
    peak = np.maximum.accumulate(nav)
    dd = nav / peak - 1.0
    mdd = float(dd.min())
    downside = r[r < 0]
    sortino = float(r.mean() / downside.std(ddof=1) * np.sqrt(periods)) if len(downside) > 5 and downside.std(ddof=1) > 0 else float("nan")
    return {
        "total_return": total, "cagr": cagr, "ann_vol": vol,
        "sharpe": sharpe, "sortino": sortino, "max_dd": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        "n_days": int(len(nav)),
        "win_frac": float((r > 0).mean()),
    }


def deflated_sharpe(returns: np.ndarray, n_trials: int,
                    periods: int = 252) -> dict:
    """Bailey & Lopez de Prado (2014) deflated Sharpe ratio.

    Answers: given that we tried ``n_trials`` configurations, is the observed
    Sharpe still distinguishable from the best a zero-skill search would find?

    The formula, in per-observation units throughout:

        se(SR)   = sqrt((1 - skew*SR + (kurt-1)/4 * SR^2) / (n - 1))
        SR0      = se(SR) * E[max of N standard normals]
        DSR      = Phi((SR - SR0) / se(SR))

    Everything is computed at daily frequency and only the *reported* Sharpe is
    annualised -- mixing annualised and daily quantities inside the z-score is
    how this statistic usually gets mangled.
    """
    from scipy.stats import norm

    r = returns[np.isfinite(returns)]
    n = len(r)
    nan = {"sr": float("nan"), "sr0": float("nan"), "dsr": float("nan")}
    if n < 30 or n_trials < 2:
        return nan
    sd = r.std(ddof=1)
    if not sd > 0:
        return nan
    sr = float(r.mean() / sd)

    m2 = float(r.var(ddof=1))
    m3 = float(((r - r.mean()) ** 3).mean())
    m4 = float(((r - r.mean()) ** 4).mean())
    skew = m3 / m2 ** 1.5 if m2 > 0 else 0.0
    kurt = m4 / m2 ** 2 if m2 > 0 else 3.0

    # variance of the Sharpe estimator under non-normal returns
    var_sr = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) / (n - 1)
    se = float(np.sqrt(max(var_sr, 1e-18)))

    # E[max] of N iid standard normals (the "how good would the best of N
    # zero-skill trials look" benchmark)
    N = float(n_trials)
    emc = ((1.0 - np.euler_gamma) * norm.ppf(1.0 - 1.0 / N)
           + np.euler_gamma * norm.ppf(1.0 - 1.0 / (N * np.e)))
    sr0 = se * emc

    z = (sr - sr0) / se
    return {
        "sr": float(sr * np.sqrt(periods)),
        "sr0": float(sr0 * np.sqrt(periods)),
        "dsr": float(norm.cdf(z)),
        "z": float(z),
        "n_trials": int(n_trials),
        "n": int(n),
    }


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, block: int = 20,
                         n_draw: int = 2000, seed: int = 7) -> dict:
    """Bootstrap the mean of ``a - b`` with a circular block scheme."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[m]
    n = len(d)
    if n < 3 * block:
        return {"mean": float(d.mean()) if n else float("nan"),
                "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    out = np.empty(n_draw)
    for i in range(n_draw):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
        out[i] = d[idx[: n]].mean()
    lo, hi = np.percentile(out, [2.5, 97.5])
    p = float(2.0 * min((out <= 0).mean(), (out >= 0).mean()))
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "p": min(1.0, p), "n": int(n)}


def pbo_proxy(navs: np.ndarray) -> dict:
    """Cheap CSCV-style overfitting probability over a set of candidate NAVs.

    ``navs`` is (n_candidates, n_days).  Split the timeline into 16 blocks,
    form all balanced in/out combinations, pick the in-sample winner, and
    record how often it lands below the out-of-sample median.  That frequency
    is the (approximate) probability of backtest overfitting.
    """
    from itertools import combinations

    navs = np.asarray(navs, float)
    C, T = navs.shape
    if C < 4 or T < 64:
        return {"pbo": float("nan"), "n_split": 0}
    S = 16
    edges = np.linspace(0, T, S + 1).astype(int)
    blocks = [navs[:, edges[i]:edges[i + 1]] for i in range(S)]
    rets = []
    for b in blocks:
        r = np.full_like(b, np.nan)
        r[:, 1:] = b[:, 1:] / b[:, :-1] - 1.0
        rets.append(r)
    half = S // 2
    oos_rank = []
    for combo in combinations(range(S), half):
        ins = np.concatenate([rets[i] for i in combo], axis=1)
        oos = np.concatenate([rets[i] for i in range(S) if i not in combo], axis=1)
        sr_in = np.nanmean(ins, axis=1) / np.nanstd(ins, axis=1)
        sr_out = np.nanmean(oos, axis=1) / np.nanstd(oos, axis=1)
        best = int(np.nanargmax(sr_in))
        rank = (sr_out < sr_out[best]).mean()
        oos_rank.append(rank)
    oos_rank = np.array(oos_rank)
    return {"pbo": float((oos_rank <= 0.5).mean()), "n_split": int(len(oos_rank))}


def cost_decomposition(res) -> dict:
    """Split realised NAV into gross return, fees, and benchmark."""
    nav = res.nav
    fees = res.fees
    cap = res.meta.get("capital", 1.0)
    m = nav_metrics(nav)
    bm = nav_metrics(res.bench_nav)
    total_fee = float(np.nansum(fees))
    return {
        "net": m, "bench": bm,
        "fees_total": total_fee,
        "fees_pct_capital": total_fee / cap,
        "turnover_sum": float(np.nansum(res.turnover)),
        "turnover_ann": float(np.nansum(res.turnover) / max(len(nav) / 252.0, 1e-9)),
        "excess_total": m.get("total_return", np.nan) - bm.get("total_return", np.nan),
        "excess_sharpe": m.get("sharpe", np.nan) - bm.get("sharpe", np.nan),
    }
