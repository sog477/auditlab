"""Execute an audit policy against the pre-computed evidence matrix.

Because probe verdicts do not depend on the policy that asks for them, the
expensive part lives in ``evidence.py`` and runs once.  This module only does
*subset selection* over that table, which is what makes a fixed-budget
comparison of many policies feasible -- and what makes the comparison fair,
since every arm sees the same evidence and differs only in which cells it
consults.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import probes as probe_mod
from .policy import Policy

FREE_PROBES = set(probe_mod.STRUCTURAL)


@dataclass
class CaseOutcome:
    key: str
    label: str
    fault: str
    rejected: bool
    fired: list[str]
    cost: int
    notes: list[str]


def run_policy(pol: Policy, cases, mat: dict, budget: int = 3,
               verbose: bool = False) -> dict:
    """Apply ``pol`` to every case using the evidence matrix."""
    cells = mat["cells"]
    outcomes: list[CaseOutcome] = []
    total_cost = 0
    lim = budget if not pol.ignore_budget else 1 << 30

    unknown = set(pol.probes_used()) - set(probe_mod.ALL_PROBES)
    if unknown:
        raise ValueError(f"policy {pol.name!r} names unknown probes: "
                         f"{sorted(unknown)}")

    for case in cases:
        row = cells[case.key]
        fired: list[str] = []
        notes: list[str] = []
        spent = 0
        consulted: dict[str, bool] = {}

        def look(name: str) -> bool:
            """Consult a cell; charges its cost, enforcing the budget."""
            nonlocal spent
            if name in consulted:
                return consulted[name]
            cell = row.get(name)
            if cell is None:
                raise KeyError(f"evidence matrix has no cell {case.key}/{name}")
            passed = bool(cell["passed"])
            cost = int(cell.get("cost", 0))
            if cost and spent + cost > lim:
                notes.append(f"{name}: 预算不足，未查看")
                consulted[name] = True          # unexamined counts as pass
                return True
            spent += cost
            consulted[name] = passed
            return passed

        def eval_cond(cond) -> bool:
            if cond is None:
                return True
            pname, op, val = cond
            x = 1.0 if look(pname) else 0.0
            return {">": x > val, "<": x < val,
                    ">=": x >= val, "<=": x <= val}[op]

        def walk(steps):
            for s in steps:
                if not eval_cond(s.cond):
                    walk(s.orelse)
                    continue
                ok = look(s.probe)
                if not ok:
                    fired.append(s.probe)
                    d = row.get(s.probe, {}).get("detail", "")
                    if d:
                        notes.append(f"{s.probe}: {d}")
                walk(s.then)

        walk(pol.steps)
        rejected = bool(fired) if pol.reject_if_any_fail else False
        total_cost += spent
        outcomes.append(CaseOutcome(case.key, case.label, case.fault,
                                    rejected, fired, spent, notes))

    # A hand-written arm that refuses to reject anything is not an audit arm; it
    # is arm A wearing a costume.  Scoring it as utility 0 would be generous, so
    # it is scored honestly: it catches nothing.
    return _score(outcomes, total_cost, budget,
                  no_reject=not pol.reject_if_any_fail)


def _score(outcomes: list[CaseOutcome], total_cost: int, budget: int,
           lam_fp: float = 0.5, lam_cost: float = 0.06,
           no_reject: bool = False) -> dict:
    faulty = [o for o in outcomes if o.label == "faulty"]
    sound = [o for o in outcomes if o.label == "sound"]
    caught = sum(1 for o in faulty if o.rejected)
    missed = len(faulty) - caught
    fp = sum(1 for o in sound if o.rejected)
    recall = caught / len(faulty) if faulty else float("nan")
    fpr = fp / len(sound) if sound else float("nan")
    n = len(outcomes)
    cost_per_case = total_cost / n if n else 0.0
    j = recall - lam_fp * fpr - lam_cost * cost_per_case / max(budget, 1)
    return {
        "utility": float(j),
        "recall": float(recall),
        "fpr": float(fpr),
        "caught": caught, "missed": missed, "false_pos": fp,
        "n_faulty": len(faulty), "n_sound": len(sound),
        "cost_total": int(total_cost), "cost_per_case": float(cost_per_case),
        "no_reject": bool(no_reject),
        "outcomes": outcomes,
    }


def confusion_by_fault(result: dict) -> dict:
    out: dict[str, dict] = {}
    for o in result["outcomes"]:
        if o.label != "faulty":
            continue
        d = out.setdefault(o.fault, {"n": 0, "caught": 0, "missed_keys": []})
        d["n"] += 1
        d["caught"] += int(o.rejected)
        if not o.rejected:
            d["missed_keys"].append(o.key)
    return out


def false_positive_cases(result: dict) -> list[dict]:
    return [{"key": o.key, "fired": o.fired, "notes": o.notes}
            for o in result["outcomes"] if o.label == "sound" and o.rejected]
