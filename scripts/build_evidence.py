"""Build the case x probe evidence matrix, once, then report probe quality.

This is step 1 of the experiment.  It must be run to completion before any
policy search, because every arm is scored against this one table -- that is
what makes the fixed-budget comparison fair.

    python -u scripts/build_evidence.py

Writes ``reports/evidence.json`` (the table) and ``reports/probe_quality.json``
(per-probe recall / false-positive rate against the zoo's ground truth).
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
from auditlab.evidence import build_matrix, quality_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")


def main() -> int:
    t0 = time.time()
    p = Panel()
    d = np.asarray(p.dates)
    pos = lambda s: int(np.searchsorted(d, np.datetime64(s, "D")))
    start, end = pos("2024-01-02"), pos("2026-10-16")

    print(f"panel: {p.info()}")
    print(f"window: rows {start}..{end}  ({d[start]} .. {d[end]})")
    print(f"ST source: {getattr(p, 'status_source', 'status.npz')}")
    print()

    cases = build_zoo(p, end)
    mat = build_matrix(cases, p, start, end,
                       out_path=os.path.join(REPORTS, "evidence.json"))

    q = quality_report(mat, cases)
    print("\n=== per-probe quality (against zoo ground truth) ===")
    print(f"{'probe':24s} {'recall':>7s} {'fpr':>6s}  caught  false-pos  misses")
    for k, v in q.items():
        misses = [f for f, s in v["by_fault"].items() if s.startswith("0/")]
        print(f"{k:24s} {v['recall']:7.2f} {v['fpr']:6.2f}  "
              f"{v['caught']:2d}/{v['n_faulty']:2d}   {v['false_pos']:2d}/{v['n_sound']:2d}"
              f"      {','.join(misses)}")
    with open(os.path.join(REPORTS, "probe_quality.json"), "w",
              encoding="utf-8") as fh:
        json.dump(q, fh, ensure_ascii=False, indent=1)

    n_cells = mat["n_cases"] * mat["n_probes"]
    print(f"\n{n_cells} cells over {mat['n_cases']} cases x {mat['n_probes']} probes "
          f"in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
