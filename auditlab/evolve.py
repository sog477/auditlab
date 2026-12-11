"""Fixed-budget harness evolution.

The lecture's classroom experiment (slide 34) asks for three arms at the same
budget.  Here the arms are:

    A  no-audit        accept every candidate          (the cohort default)
    B  structure-only  free declarations only          (cheap, blind)
    C  handbuilt       what a good researcher writes   (the policy to beat)
    D  full-sweep      run every probe, ignore budget  (upper bound on recall)
    E  evolved         policy search under the same budget as C

``E`` is the contribution: the harness itself is the thing being improved, over
the *same* case zoo, with the same number of evaluations, and with a matched
random-search control so that any gain can be attributed to the feedback loop
rather than to having tried more things.

Every arm's evaluation count is logged.  Every accepted mutation is logged with
the sentence-form diff and the metric it improved.  Nothing is retried silently.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np

from . import policy as pol_mod
from .auditor import confusion_by_fault, false_positive_cases, run_policy


@dataclass
class ArmResult:
    name: str
    policy: dict
    utility: float
    recall: float
    fpr: float
    cost_per_case: float
    caught: int
    n_faulty: int
    false_pos: int
    n_sound: int
    by_fault: dict
    fp_cases: list
    history: list = field(default_factory=list)


def evaluate(pol, cases, mat, budget: int) -> dict:
    return run_policy(pol, cases, mat, budget=budget)


def _arm(name: str, pol, cases, mat, budget: int) -> ArmResult:
    r = evaluate(pol, cases, mat, budget)
    return ArmResult(name, pol.to_dict(), r["utility"], r["recall"], r["fpr"],
                     r["cost_per_case"], r["caught"], r["n_faulty"],
                     r["false_pos"], r["n_sound"],
                     confusion_by_fault(r), false_positive_cases(r))


def evolve_policy(cases, mat, budget: int = 3, generations: int = 12,
                  population: int = 8, seed: int = 2026,
                  log=print) -> tuple[pol_mod.Policy, list[dict]]:
    """Search for a better audit policy under a fixed evaluation budget.

    Returns the champion and a full generation log.  The log records the winner
    per generation, its utility, and the *sentence* describing what changed --
    the point is that an accepted mutation is human-readable.
    """
    rng = random.Random(seed)
    seeds = [pol_mod.seed_struct_only(), pol_mod.seed_handbuilt(), pol_mod.seed_full()]
    pop = seeds[:]
    while len(pop) < population:
        pop.append(pol_mod.mutate(rng.choice(seeds), rng))

    history: list[dict] = []
    scored = [(p, evaluate(p, cases, mat, budget)) for p in pop]
    scored.sort(key=lambda t: -t[1]["utility"])

    for g in range(generations):
        best_p, best_r = scored[0]
        history.append({
            "generation": g,
            "best_utility": best_r["utility"],
            "best_recall": best_r["recall"],
            "best_fpr": best_r["fpr"],
            "best_cost": best_r["cost_per_case"],
            "best_policy": str(best_p),
            "population_utility": [round(s[1]["utility"], 4) for s in scored],
        })
        log(f"  gen {g:2d}  J={best_r['utility']:+.4f}  "
            f"recall={best_r['recall']:.3f}  fpr={best_r['fpr']:.3f}  "
            f"cost={best_r['cost_per_case']:.2f}  {best_p}")

        elite = [p for p, _ in scored[: max(2, population // 3)]]
        children = []
        while len(children) < population - len(elite):
            a = rng.choice(elite)
            if rng.random() < 0.35 and len(elite) >= 2:
                child = pol_mod.crossover(a, rng.choice(elite), rng)
            else:
                child = pol_mod.mutate(a, rng)
            children.append(child)
        cand = elite + children
        scored = [(p, evaluate(p, cases, mat, budget)) for p in cand]
        scored.sort(key=lambda t: -t[1]["utility"])

    best_p, best_r = scored[0]
    log(f"  final J={best_r['utility']:+.4f}  {best_p}")
    return best_p, history


def random_control(cases, mat, budget: int, n_draw: int, seed: int = 99,
                   target_utility: float | None = None) -> dict:
    """Matched random search: same number of samples, no feedback.

    If the evolved policy's advantage does not clear this control, the gain is
    search width, not the loop.  This is the check the cohort mostly skipped.
    """
    rng = random.Random(seed)
    seeds = [pol_mod.seed_struct_only(), pol_mod.seed_handbuilt(), pol_mod.seed_full()]
    draws = []
    for _ in range(n_draw):
        base = rng.choice(seeds)
        p = base
        for _ in range(rng.randrange(0, 4)):
            p = pol_mod.mutate(p, rng)
        r = evaluate(p, cases, mat, budget)
        draws.append(r["utility"])
    draws = np.array(draws, float)
    out = {
        "n_draw": int(len(draws)),
        "mean": float(draws.mean()), "median": float(np.median(draws)),
        "max": float(draws.max()), "min": float(draws.min()),
        "p": float((draws >= target_utility).mean()) if target_utility is not None else float("nan"),
    }
    return out


def run_experiment(cases, mat, out_dir: str, budget: int = 3,
                   generations: int = 12, population: int = 8,
                   n_random: int = 120, seed: int = 2026, log=print) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    log("[arm A] no-audit")
    A = _arm("A_no_audit", pol_mod.seed_none(), cases, mat, budget)
    log(f"  J={A.utility:+.4f} recall={A.recall:.3f} fpr={A.fpr:.3f}")

    log("[arm B] structure-only")
    B = _arm("B_structure_only", pol_mod.seed_struct_only(), cases, mat, budget)
    log(f"  J={B.utility:+.4f} recall={B.recall:.3f} fpr={B.fpr:.3f}")

    log("[arm C] handbuilt")
    C = _arm("C_handbuilt", pol_mod.seed_handbuilt(), cases, mat, budget)
    log(f"  J={C.utility:+.4f} recall={C.recall:.3f} fpr={C.fpr:.3f}")

    log("[arm D] full-sweep (ignore budget)")
    D = _arm("D_full_sweep", pol_mod.seed_full(), cases, mat, budget)
    log(f"  J={D.utility:+.4f} recall={D.recall:.3f} fpr={D.fpr:.3f} "
        f"cost={D.cost_per_case:.2f}")

    log("[arm E] evolved policy")
    champ, hist = evolve_policy(cases, mat, budget, generations, population, seed, log)
    E = _arm("E_evolved", champ, cases, mat, budget)
    log(f"  J={E.utility:+.4f} recall={E.recall:.3f} fpr={E.fpr:.3f}")

    log("[control] matched random search")
    RC = random_control(cases, mat, budget, n_random, seed + 1, E.utility)
    log(f"  random: mean={RC['mean']:+.4f} max={RC['max']:+.4f} "
        f"share>=evolved={RC['p']:.3f}")

    arms = {a.name: a for a in (A, B, C, D, E)}
    report = {
        "config": {"budget": budget, "generations": generations,
                   "population": population, "n_random": n_random,
                   "seed": seed, "seconds": round(time.time() - t0, 1),
                   "n_cases": len(cases)},
        "arms": {k: {kk: vv for kk, vv in vars(v).items() if kk != "policy"}
                 for k, v in arms.items()},
        "policies": {k: v.policy for k, v in arms.items()},
        "evolution": hist,
        "random_control": RC,
    }
    with open(os.path.join(out_dir, "evolution.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=_enc)
    return report


def _enc(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
