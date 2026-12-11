"""The real research task: factor search admitted by an audit policy.

What this module measures
-------------------------
The zoo answers "can a policy *detect* faults".  This answers the question the
course actually cares about: **does auditing make the factor search produce a
better account?**

The loop
--------
A candidate is a short causal factor.  We propose ``n_cands`` of them by
mutating a small seed set, evaluate each on the development segment, and then
an *admission gate* decides whether it enters the book.  What varies between
arms is only the gate:

    A none       admit anything with a positive training IC   (cohort default)
    B struct     the free declarations only
    C handbuilt  the hand-written policy
    E evolved    the policy found by ``evolve.py``

Every candidate is also scored by the *full* probe sweep regardless of which
gate admitted it.  That is how we can report, for each arm, **how many broken
factors it let into the book** -- a ground truth the arm itself never sees.

Why the gate is precomputed
---------------------------
Auditing a candidate costs pipeline evaluations, and the search proposes dozens
of candidates.  Running the probe sweep inside the loop would make the
experiment take hours and, worse, would spend a different amount of compute per
arm -- which would destroy the fixed-budget comparison.  So instead:

1.  every candidate is materialised once,
2.  the full probe sweep runs on it once,
3.  each arm then plays *its own policy* against that shared table, exactly as
    ``auditor.run_policy`` does in the zoo.

The arms differ in what they consult, never in what was computed.  This mirrors
the zoo design and keeps the two halves of the project comparable.

The headline number
-------------------
**Net excess over the equal-weight benchmark of the same pool**, net of all
costs, on the validation segment.  Ten of the twelve surveyed submissions in
issue #10 died exactly here: their IC rose and their excess return went
negative.
"""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np

from .engine import Costs, build_schedule, run_account, topk_weights
from .metrics import (block_bootstrap_diff, cost_decomposition, deflated_sharpe,
                      ic_summary, nav_metrics, null_max_abs_ic, pbo_proxy,
                      rank_ic)


# ---------------------------------------------------------------------- #
# factor primitives
# ---------------------------------------------------------------------- #
#: Legitimate, strictly causal expressions.
EXPRS = ["reversal", "momentum", "vol", "amount", "range", "volume_trend",
         "close_pos", "accel", "idio_vol", "amihud"]

#: The defects a *search loop* actually produces, each written the way it really
#: gets written.  A search that only emits causal primitives cannot fail, and an
#: experiment where nothing can fail shows every audit gate producing the same
#: book -- which is what the first version of this module did: four arms, all
#: admitting 32/40, all reporting the identical excess.  That is a null result
#: produced by the design, not evidence about auditing.
LEAKY = {
    # the score contains a slice of the label it is supposed to predict
    "peek": lambda p, w, upto: p.forward_returns(w),
    # one-day lookahead: r[t] built from close[t+1]
    "ahead": lambda p, w, upto: _shift_back(p.adj_close, 1),
    # normalised with moments estimated on the whole sample
    "fullz": lambda p, w, upto: _full_sample_z(p.ret),
    # the universe is "names still listed on the last row I happen to hold"
    "survive": lambda p, w, upto: _survivor_mask(p),
}

WINDOWS = [3, 5, 10, 20, 40, 60]

#: Probability that a mutation injects a defect rather than a legitimate edit.
#: Tuned so that a plain positive-IC filter (the cohort's default) lets a
#: substantial number of broken candidates through -- otherwise there is nothing
#: for an audit to do.
P_FAULT = 0.40


class Factor:
    """A short, readable pipeline -- not an opaque expression tree."""

    __slots__ = ("name", "expr", "window", "sign", "parents", "fault")

    def __init__(self, expr: str, window: int, sign: int = 1,
                 parents: tuple[str, ...] = (), fault: str | None = None):
        self.expr = expr
        self.window = int(window)
        self.sign = int(sign)
        self.parents = parents
        #: ``None`` for a legitimate factor, otherwise the injected defect.
        self.fault = fault
        self.name = (f"{expr}{self.window}" + ("~" if sign < 0 else "")
                     + (f"!{fault}" if fault else ""))

    def __str__(self) -> str:
        return ("-" if self.sign < 0 else "") + f"{self.expr}[{self.window}]" + (
            f" !{self.fault}" if self.fault else "")

    def to_dict(self) -> dict:
        return {"name": self.name, "expr": self.expr, "window": self.window,
                "sign": self.sign, "parents": list(self.parents),
                "fault": self.fault}


def _cs_z(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(x, axis=1, keepdims=True)
        sd = np.nanstd(x, axis=1, keepdims=True)
        z = (x - mu) / np.where(sd > 1e-12, sd, np.nan)
    return np.where(np.isfinite(x), np.clip(z, -clip, clip), np.nan)


# -- the defect implementations ----------------------------------------- #
def _shift_back(a, k: int) -> np.ndarray:
    """``a[t+1]`` viewed at ``t`` -- a one-row lookahead."""
    a = np.asarray(a, dtype=np.float64)
    out = np.full(a.shape, np.nan)
    out[:-k] = a[k:]
    return out


def _full_sample_z(x) -> np.ndarray:
    """Z-scored with moments from the whole sample: the quiet leak."""
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(x, axis=0)
        sd = np.nanstd(x, axis=0)
        z = (x - mu) / np.where(sd > 1e-12, sd, np.nan)
    return np.where(m, np.clip(z, -5, 5), np.nan)


def _survivor_mask(p) -> np.ndarray:
    """Keep names still listed on the final row -- survivor bias."""
    last = np.asarray(p.adj_close).shape[0] - 1
    alive = np.isfinite(np.asarray(p.adj_close)[last]) & (np.asarray(p.amt)[last] > 0)
    return alive


def build_factor(panel, f: Factor, upto: int | None = None) -> np.ndarray:
    """Materialise a factor.  ``upto`` truncates -- this is what auditing needs.

    Every primitive reads only rows ``<= t``.  There is no ``forward_returns``
    anywhere in this function, on purpose: if a factor here leaked, the audit
    would be testing itself.
    """
    sl = slice(0, None if upto is None else upto + 1)
    R = panel.ret[sl]
    A = panel.amt[sl]
    hi = panel.high[sl]
    lo = panel.low[sl]
    cl = panel.adj_close[sl]
    w = f.window

    if f.expr == "reversal":
        x = -panel.trailing(R, w, "sum")
    elif f.expr == "momentum":
        x = panel.trailing(R, w, "sum")
    elif f.expr == "vol":
        x = -panel.trailing(R, w, "std")
    elif f.expr == "amount":
        x = -np.log(np.maximum(panel.trailing(A, w, "mean"), 1.0))
    elif f.expr == "range":
        x = -panel.trailing(hi / np.maximum(lo, 1e-9), w, "mean")
    elif f.expr == "volume_trend":
        a = panel.trailing(A, w, "mean")
        b = panel.trailing(A, max(2, w * 3), "mean")
        x = -(a / np.maximum(b, 1e-9))
    elif f.expr == "close_pos":
        h = panel.trailing(cl, w, "max")
        l = panel.trailing(cl, w, "min")
        x = -(cl - l) / np.maximum(h - l, 1e-9)
    elif f.expr == "accel":
        r1 = panel.trailing(R, w, "sum")
        past = np.full_like(r1, np.nan)
        past[w:] = r1[:-w]
        x = past - r1
    elif f.expr == "idio_vol":
        x = -(panel.trailing(R, w, "std") -
              panel.trailing(R, max(2, w // 2), "std"))
    elif f.expr == "amihud":
        x = panel.trailing(np.abs(R) / np.maximum(A, 1.0), w, "mean")
    else:
        raise ValueError(f.expr)

    out = _cs_z(f.sign * x)
    if f.fault:
        out = _apply_fault(panel, out, f, upto)
    return out


def _apply_fault(panel, out: np.ndarray, f: Factor,
                 upto: int | None) -> np.ndarray:
    """Overwrite the score with the injected defect.

    Each defect is written the way it appears in real code -- the leak *is* the
    score, not a perturbation of it.  That matters for the audit: a probe must
    be able to see the defect from the pipeline's output alone.
    """
    w = f.window
    if f.fault == "peek":
        return _cs_z(LEAKY["peek"](panel, w, upto))
    if f.fault == "ahead":
        return _cs_z(LEAKY["ahead"](panel, w, upto))
    if f.fault == "fullz":
        return _full_sample_z(out)
    if f.fault == "survive":
        alive = _survivor_mask(panel)
        out = out.copy()
        out[:, ~alive] = np.nan
        return out
    raise ValueError(f.fault)


def seed_factors() -> list[Factor]:
    return [Factor("reversal", 5), Factor("reversal", 20), Factor("vol", 20),
            Factor("amount", 20), Factor("momentum", 20), Factor("range", 10)]


def mutate_factor(f: Factor, rng: random.Random) -> Factor:
    """Edit a factor -- and sometimes break it, the way a search loop does.

    A search that can only produce causal, well-formed expressions has nothing
    for an audit to find, and every gate then admits the same book.  The first
    version of this experiment did exactly that and reported four identical
    arms; the gate comparison was vacuous, which is worse than a negative
    result because it looks like one.  Real search loops break things: they
    reach for the label, they normalise on the full sample, they filter the
    universe by "is it still trading".
    """
    if rng.random() < P_FAULT:
        return Factor(f.expr, f.window, f.sign, (f.name,),
                      fault=rng.choice(sorted(LEAKY)))
    kind = rng.choice(["window", "window", "expr", "sign", "both"])
    expr, win, sign = f.expr, f.window, f.sign
    if kind in ("window", "both"):
        win = rng.choice(WINDOWS)
    if kind in ("expr", "both"):
        expr = rng.choice(EXPRS)
    if kind == "sign":
        sign = -sign
    # an edit can also *repair* a defect, which is how a search loop sometimes
    # stumbles out of a bug
    return Factor(expr, win, sign, (f.name,))


# ---------------------------------------------------------------------- #
# evaluation
# ---------------------------------------------------------------------- #
def training_ic(panel, f: Factor, start: int, end: int, horizon: int = 5) -> dict:
    """RankIC on the development segment only.  This is the number the cohort
    optimised, and it is not enough."""
    sig = build_factor(panel, f)
    fwd = panel.forward_returns(horizon)
    return ic_summary(rank_ic(sig[start:end + 1], fwd[start:end + 1]))


def evaluate_account(panel, scores_by_factor: dict, start: int, end: int,
                     k: int = 100, every: int = 5,
                     capital: float = 1e9) -> dict:
    """Run one blended book: average the z-scores of every admitted factor."""
    if not scores_by_factor:
        return {"empty": True}
    lo = min(start, min(s.shape[0] for s in scores_by_factor.values()) - 1)
    hi = min(end, min(s.shape[0] for s in scores_by_factor.values()) - 1)
    if hi - lo < every * 4:
        return {"empty": True}
    blend = np.zeros((hi + 1, panel.N))
    n = 0
    for s in scores_by_factor.values():
        blend[: hi + 1] += np.nan_to_num(s[: hi + 1], nan=0.0)
        n += 1
    blend /= max(n, 1)
    sched = build_schedule(panel, blend, lo, hi - every - 2, k=k, every=every)
    res = run_account(panel, sched, lo, hi, capital=capital, costs=Costs())
    out = cost_decomposition(res)
    out["ret"] = res.ret
    out["nav"] = res.nav
    out["bench_nav"] = res.bench_nav
    out["turnover"] = res.turnover
    out["n_hold"] = res.n_hold
    out["blocked_days"] = res.meta.get("blocked_days", 0)
    return out


# ---------------------------------------------------------------------- #
# the search with a pluggable gate
# ---------------------------------------------------------------------- #
def run_search(panel, cases, gate_name: str, policy, mat: dict, budget: int,
               start_dev: int, end_dev: int, start_val: int, end_val: int,
               n_cands: int = 40, seed: int = 5, log=print) -> dict:
    """Propose candidates, let the gate admit or reject, then score the book.

    The gate sees only the development segment's IC and the audit verdict.
    The *account* is run on the validation segment, which the gate never saw.
    """
    from .auditor import run_policy
    from .evidence import build_matrix

    rng = random.Random(seed)
    seeds = seed_factors()
    pool = list(seeds)
    proposed: list[Factor] = []
    for i in range(n_cands):
        proposed.append(seeds[i] if i < len(seeds) else
                        mutate_factor(rng.choice(pool), rng))

    log(f"  {gate_name}: proposing {len(proposed)} candidates ...")
    rows = []
    scores: dict[str, np.ndarray] = {}
    for n, f in enumerate(proposed, 1):
        sig = build_factor(panel, f)
        scores[f.name] = sig
        tic = ic_summary(rank_ic(sig[start_dev:end_dev + 1],
                                 panel.forward_returns(5)[start_dev:end_dev + 1]))
        # ``fault`` is the ground truth.  It is recorded here so the report can
        # say how many *broken* factors each gate let into the book -- a number
        # no arm is allowed to see.
        rows.append({"factor": f.name, "expr": f.expr, "window": f.window,
                     "sign": f.sign, "fault": f.fault,
                     "train_ic": tic["mean"], "train_t": tic["t"],
                     "train_icir": tic["icir"]})
        if n % 10 == 0:
            log(f"    {n}/{len(proposed)} materialsed")

    # honest positive-IC precondition, applied identically to every arm
    for r in rows:
        r["positive_ic"] = bool(np.isfinite(r["train_ic"]) and r["train_ic"] > 0)

    if gate_name in ("none", "struct", "handbuilt", "evolved", "random"):
        # build one auditable case per candidate, then the shared evidence table
        audited = [f for f, r in zip(proposed, rows)
                   if r["positive_ic"] and f.name in scores]
        if audited:
            from .zoo.cases import Case
            acases = [
                Case(f"cand:{f.name}", "faulty" if f.fault else "sound",
                     f.fault or "none", str(f), str(f),
                     build=(lambda pp, e, _f=f: build_factor(pp, _f, e)),
                     horizon=5,
                     reported={"n_obs_frac": 1.0 / 5.0, "t": float("nan")})
                for f in audited
            ]
            cmat = build_matrix(acases, panel, start_dev, end_dev,
                                log=lambda *a: None)
            res = run_policy(policy, acases, cmat, budget=budget)
            verdict = {o.key.split(":", 1)[1]: o for o in res["outcomes"]}
        else:
            verdict = {}
    else:
        verdict = {}

    admitted = []
    for f, r in zip(proposed, rows):
        if not r["positive_ic"]:
            r["admitted"] = False
            r["reason"] = "训练期 IC 不为正"
            continue
        if gate_name == "none":
            r["admitted"] = True
            r["reason"] = "全部接收"
        else:
            o = verdict.get(f.name)
            if o is None:
                r["admitted"] = False
                r["reason"] = "未进入审计"
            elif o.rejected:
                r["admitted"] = False
                r["reason"] = "审计拒绝：" + "; ".join(o.fired)
            else:
                r["admitted"] = True
                r["reason"] = "通过审计"
        if r["admitted"]:
            admitted.append(f)

    # --- the out-of-sample account, identical machinery for every arm -----
    book = {f.name: scores[f.name] for f in admitted}
    acct = evaluate_account(panel, book, start_val, end_val)
    n_adm = len(admitted)
    n_faulty = sum(1 for r in rows if r["fault"])
    n_bad_in = sum(1 for r in rows if r["admitted"] and r["fault"])
    log(f"  {gate_name}: admitted {n_adm}/{len(proposed)} "
        f"({n_bad_in} 个坏因子), "
        f"OOS excess={acct.get('excess_total', float('nan')):+.4f}")

    return {"gate": gate_name, "n_candidates": len(proposed),
            "n_positive_ic": sum(r["positive_ic"] for r in rows),
            "n_admitted": n_adm, "candidates": rows,
            # ground truth, never visible to the gate
            "n_faulty_proposed": n_faulty,
            "n_faulty_admitted": n_bad_in,
            "admitted": [f.name for f in admitted], "account": acct}


# ---------------------------------------------------------------------- #
# full experiment
# ---------------------------------------------------------------------- #
def run_experiment(panel, cases, mat: dict, out_dir: str, budget: int = 3,
                   n_cands: int = 40, seed: int = 5, log=print) -> dict:
    """Run every arm on the same candidates and write ``research.json``."""
    from . import policy as pol_mod

    os.makedirs(out_dir, exist_ok=True)
    d = np.asarray(panel.dates)
    g = lambda s: int(np.searchsorted(d, np.datetime64(s, "D")))
    start_dev, end_dev = g("2024-01-02"), g("2025-12-31")
    start_val, end_val = g("2026-01-05"), g("2026-10-16")

    # One evolved policy, found on the zoo, frozen before it touches the task.
    evolved, hist = _champion(cases, mat, budget, out_dir, log)

    arms = [
        ("A_none", "none", pol_mod.seed_none()),
        ("B_struct", "struct", pol_mod.seed_struct_only()),
        ("C_handbuilt", "handbuilt", pol_mod.seed_handbuilt()),
        ("E_evolved", "evolved", evolved),
    ]
    results = {}
    t0 = time.time()
    for name, gate, pol in arms:
        log(f"\n[arm {name}]")
        results[name] = run_search(panel, cases, gate, pol, mat, budget,
                                   start_dev, end_dev, start_val, end_val,
                                   n_cands=n_cands, seed=seed, log=log)

    # --- inferences on the headline comparison -------------------------
    base = results["A_none"]
    comparisons = {}
    for name in ("B_struct", "C_handbuilt", "E_evolved"):
        a = results[name]["account"]
        if a.get("empty") or base["account"].get("empty"):
            comparisons[name] = {}
            continue
        diff = block_bootstrap_diff(a["ret"], base["account"]["ret"],
                                    block=20, n_draw=2000)
        comparisons[name] = {
            "excess_over_A": a["excess_total"] - base["account"]["excess_total"],
            "excess_vs_bench_A": base["account"]["excess_total"],
            "bootstrap": diff,
            "deflated": deflated_sharpe(np.nan_to_num(a["ret"]),
                                        max(1, a["net"]["n_days"] // 20), periods=252)
        }

    report = {
        "config": {"budget": budget, "n_cands": n_cands, "seed": seed,
                   "dev": [str(d[start_dev]), str(d[end_dev])],
                   "val": [str(d[start_val]), str(d[end_val])],
                   "seconds": round(time.time() - t0, 1)},
        "evolved_policy": evolved.to_dict(),
        "evolution_log": hist,
        "arms": results,
        "vs_baseline": comparisons,
        "null_ic_threshold": null_max_abs_ic(n_cands, end_dev - start_dev + 1),
    }
    with open(os.path.join(out_dir, "research.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=_enc)
    log(f"\nwrote research.json ({report['config']['seconds']}s)")
    return report


_CHAMP: tuple | None = None


def _champion(cases, mat, budget, out_dir, log):
    """The policy that stage 1 already evolved, loaded rather than re-derived.

    Re-evolving here would be the *wrong* thing even though it costs the same:
    the claim under test is that a policy found on the zoo transfers to the real
    task.  Searching again while looking at the task, even with an identical
    seed and an identical objective, would make the transfer a tautology.  So
    the file stage 1 wrote is the only source, and its absence is an error
    rather than a quiet fallback.
    """
    global _CHAMP
    if _CHAMP is not None:
        return _CHAMP
    from . import policy as pol_mod

    path = os.path.join(out_dir, "evolution.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found -- run scripts/run_experiment.py stage 1 first")
    with open(path, encoding="utf-8") as fh:
        evo = json.load(fh)
    pol = pol_mod.Policy.from_dict(evo["policies"]["E_evolved"])
    pol.validate()
    log(f"[frozen policy from stage 1] {pol}")
    _CHAMP = (pol, evo.get("evolution", []))
    return _CHAMP


def _enc(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
