"""Pre-compute the case x probe evidence matrix, once.

Why this shape
--------------
A probe's verdict on a case does not depend on *which policy* asked for it.  So
the expensive part -- rebuilding a pipeline on a truncated panel -- is done once
per (case, probe) pair, and policy search becomes a cheap subset selection over
a table.  That is also what makes the fixed-budget comparison honest: every arm
sees exactly the same evidence, and the only thing that differs is *which cells
of the table it is allowed to look at*.

The matrix is persisted to ``reports/evidence.json`` so the evolution can be
re-run without touching the data again.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np

from . import probes as probe_mod


@dataclass
class Cell:
    case: str
    probe: str
    passed: bool
    cost: int
    detail: str


def build_matrix(cases, panel, start: int, end: int, log=print,
                 out_path: str | None = None) -> dict:
    """Evaluate every probe on every case.  Returns a dict-of-dicts."""
    t0 = time.time()
    ctx = {"panel": panel, "start": start, "end": end}
    sig: dict[str, np.ndarray] = {}

    log(f"building {len(cases)} case signals ...")
    for n, c in enumerate(cases, 1):
        t = time.time()
        sig[c.key] = c.build(panel, end)
        log(f"  [{n:2d}/{len(cases)}] {c.key:24s} {time.time()-t:5.1f}s")
    ctx["signal"] = sig

    matrix: dict[str, dict[str, Cell]] = {}
    log(f"running {len(probe_mod.ALL_PROBES)} probes on "
        f"{len(cases)} cases = {len(probe_mod.ALL_PROBES)*len(cases)} cells ...")
    shared = {"adv_row": panel.adv60[end]}      # one liquidity snapshot, reused
    for n, c in enumerate(cases, 1):
        row = {}
        cctx = dict(ctx, signal=sig[c.key], **shared)
        for pname, fn in probe_mod.ALL_PROBES.items():
            t = time.time()
            try:
                r = fn(c, cctx)
            except Exception as exc:
                r = probe_mod.ProbeResult(pname, False, 1, f"探针异常: {exc}")
            row[pname] = Cell(c.key, pname, r.passed, r.cost, r.detail)
            log(f"  {c.key:24s} x {pname:22s} "
                f"{'pass' if r.passed else 'FAIL'} {time.time()-t:5.1f}s  {r.detail}")
        matrix[c.key] = row

    out = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_cases": len(cases),
        "n_probes": len(probe_mod.ALL_PROBES),
        "seconds": round(time.time() - t0, 1),
        "cells": {ck: {pk: {"passed": v.passed, "cost": v.cost,
                            "detail": v.detail}
                       for pk, v in row.items()}
                  for ck, row in matrix.items()},
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        log(f"wrote {out_path} ({out['seconds']}s)")
    return out


def load_matrix(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def quality_report(mat: dict, cases) -> dict:
    """Per-probe detection rate and false-positive rate against the labels."""
    labels = {c.key: c.label for c in cases}
    faults = {c.key: c.fault for c in cases}
    out: dict[str, dict] = {}
    for pname in next(iter(mat["cells"].values())).keys():
        caught = n_fault = fp = n_sound = 0
        by_fault: dict[str, list[int]] = {}
        for ck, row in mat["cells"].items():
            cell = row[pname]
            failed = not cell["passed"]
            if labels[ck] == "faulty":
                n_fault += 1
                caught += int(failed)
                bf = by_fault.setdefault(faults[ck], [0, 0])
                bf[0] += int(failed); bf[1] += 1
            else:
                n_sound += 1
                fp += int(failed)
        out[pname] = {
            "recall": caught / n_fault if n_fault else float("nan"),
            "fpr": fp / n_sound if n_sound else float("nan"),
            "caught": caught, "n_faulty": n_fault,
            "false_pos": fp, "n_sound": n_sound,
            "by_fault": {k: f"{v[0]}/{v[1]}" for k, v in by_fault.items()},
        }
    return out


def matrix_to_mask(mat: dict, cases) -> dict:
    """Flatten to ``{(case_key, probe): passed}`` for the fast policy evaluator."""
    return {(ck, pk): cell["passed"]
            for ck, row in mat["cells"].items()
            for pk, cell in row.items()}
