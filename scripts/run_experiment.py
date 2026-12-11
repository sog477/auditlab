"""Run the fixed-budget experiment: evolve the audit policy, then use it.

    python -u scripts/run_experiment.py

Two stages, deliberately in this order and written to two files:

  1. ``reports/evolution.json``  -- arms A/B/C/D/E on the fault zoo, plus a
     matched random-search control.  Answers: *can* a policy be evolved?
  2. ``reports/research.json``   -- the evolved policy frozen and applied to a
     real factor search.  Answers: does it help where it counts?

The policy used in stage 2 is the one evolved in stage 1 with no further
tuning.  If stage 2 were allowed to feed back into stage 1, the out-of-sample
result would be contaminated and the whole exercise would commit the exact sin
it is built to catch.
"""

import os
import sys
import json
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from auditlab.panel import Panel
from auditlab.zoo.cases import build_zoo
from auditlab.evidence import load_matrix
from auditlab.evolve import run_experiment as zoo_experiment
from auditlab import research

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")


def main() -> int:
    t0 = time.time()
    p = Panel()
    d = np.asarray(p.dates)
    pos = lambda s: int(np.searchsorted(d, np.datetime64(s, "D")))
    end = pos("2026-10-16")
    cases = build_zoo(p, end)

    ev_path = os.path.join(REPORTS, "evidence.json")
    if not os.path.exists(ev_path):
        print("missing reports/evidence.json -- run scripts/build_evidence.py first")
        return 2
    mat = load_matrix(ev_path)
    print(f"loaded evidence matrix: {mat['n_cases']} cases x {mat['n_probes']} probes")

    budget = 3
    print("\n" + "=" * 72)
    print("STAGE 1  fixed-budget harness evolution on the fault zoo")
    print("=" * 72)
    evo = zoo_experiment(cases, mat, REPORTS, budget=budget, generations=12,
                         population=8, n_random=120, seed=2026)
    print("\narm summary")
    print(f"{'arm':16s} {'J':>8s} {'recall':>7s} {'fpr':>6s} {'cost/case':>10s}")
    for k, v in evo["arms"].items():
        print(f"{k:16s} {v['utility']:8.4f} {v['recall']:7.3f} "
              f"{v['fpr']:6.3f} {v['cost_per_case']:10.2f}")
    rc = evo["random_control"]
    print(f"\nmatched random search (n={rc['n_draw']}): mean={rc['mean']:+.4f} "
          f"max={rc['max']:+.4f}  share>=evolved={rc['p']:.3f}")

    print("\n" + "=" * 72)
    print("STAGE 2  the frozen evolved policy applied to a real factor search")
    print("=" * 72)
    res = research.run_experiment(p, cases, mat, REPORTS, budget=budget,
                                  n_cands=40, seed=5)

    print("\nout-of-sample account (2026-01-05 .. 2026-10-16), net of all costs")
    print(f"{'arm':16s} {'admitted':>9s} {'excess':>9s} {'sharpe':>8s} {'maxDD':>8s}")
    for k, v in res["arms"].items():
        a = v.get("account", {})
        if not a or a.get("empty"):
            print(f"{k:16s} {v['n_admitted']:9d}   (empty book)")
            continue
        print(f"{k:16s} {v['n_admitted']:9d} {a['excess_total']:+9.4f} "
              f"{a['net']['sharpe']:8.3f} {a['net']['max_dd']:8.3f}")

    print(f"\ntotal {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
