"""The evidence matrix and the policy evaluator: the experiment's plumbing.

Two properties matter more than anything else here, because the entire
fixed-budget claim rests on them:

1.  every arm sees the *same* evidence table, and
2.  a policy that cannot afford a probe is charged nothing and told so.

If either breaks, the arms are not comparable and the comparison is theatre.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def toy():
    """A tiny synthetic case set: fast, deterministic, no data files needed."""
    from auditlab.zoo.cases import Case, ExecConfig

    def build_ok(panel, e):
        return np.zeros((e + 1, panel.N))

    def build_fail(panel, e):
        return np.full((e + 1, panel.N), np.nan)

    cases = [
        Case("ok", "sound", "none", "", "", build_ok),
        Case("f1", "faulty", "NO_COST", "", "", build_ok,
             ExecConfig(costs_zero=True)),
        Case("f2", "faulty", "T0_EXEC", "", "", build_ok,
             ExecConfig(t0_exec=True)),
    ]
    cells = {"ok": {}, "f1": {}, "f2": {}}
    return cases, {"cells": cells}


def test_policy_names_only_real_probes():
    """Arm C once named two probes that did not exist, which read as passes."""
    from auditlab import policy as P
    for f in (P.seed_none, P.seed_struct_only, P.seed_handbuilt, P.seed_full):
        f().validate()


def test_unknown_probe_raises_rather_than_passing():
    from auditlab.auditor import run_policy
    from auditlab.policy import Policy, Step
    pol = Policy([Step("does_not_exist")], name="bad")
    with pytest.raises(ValueError):
        run_policy(pol, [], {"cells": {}})


def test_missing_cell_raises(toy):
    """A missing evidence cell must be loud, not a silent pass."""
    from auditlab.auditor import run_policy
    from auditlab.policy import Policy, Step
    cases, mat = toy
    with pytest.raises(KeyError):
        run_policy(Policy([Step("declared_costs")]), cases, mat)


def test_conclusive_arm_recalls_everything(toy):
    from auditlab.auditor import run_policy
    from auditlab.policy import Policy, Step
    cases, mat = toy
    for k, row in mat["cells"].items():
        row["declared_costs"] = {"passed": k == "ok", "cost": 0, "detail": ""}
    r = run_policy(Policy([Step("declared_costs")]), cases, mat)
    assert r["recall"] == 1.0 and r["fpr"] == 0.0
    assert r["utility"] > 0


def test_no_audit_arm_catches_nothing(toy):
    from auditlab.auditor import run_policy
    from auditlab.policy import seed_none
    cases, mat = toy
    r = run_policy(seed_none(), cases, mat)
    assert r["recall"] == 0.0
    assert r["utility"] == pytest.approx(0.0)


def test_budget_blocks_the_expensive_probe(toy):
    """With budget 0, a cost-1 probe is never consulted and reports a pass."""
    from auditlab.auditor import run_policy
    from auditlab.policy import Policy, Step
    cases, mat = toy
    for row in mat["cells"].values():
        row["prefix_invariance"] = {"passed": False, "cost": 1, "detail": "leak"}
    pol = Policy([Step("prefix_invariance")])
    r0 = run_policy(pol, cases, mat, budget=0)
    r1 = run_policy(pol, cases, mat, budget=1)
    assert r0["recall"] == 0.0, "budget 0 must not buy a paid probe"
    assert r1["recall"] == 1.0
    assert r1["cost_per_case"] == 1.0


def test_budget_is_per_case_not_global(toy):
    from auditlab.auditor import run_policy
    from auditlab.policy import Policy, Step
    cases, mat = toy
    for row in mat["cells"].values():
        row["prefix_invariance"] = {"passed": True, "cost": 1, "detail": ""}
    r = run_policy(Policy([Step("prefix_invariance")]), cases, mat, budget=3)
    assert all(o.cost == 1 for o in r["outcomes"]), "budget leaked between cases"


def test_repeated_consultation_is_charged_once(toy):
    from auditlab.auditor import run_policy
    from auditlab.policy import Policy, Step
    cases, mat = toy
    for row in mat["cells"].values():
        row["prefix_invariance"] = {"passed": True, "cost": 1, "detail": ""}
    pol = Policy([Step("prefix_invariance"), Step("prefix_invariance")])
    r = run_policy(pol, cases, mat, budget=3)
    assert r["cost_per_case"] == 1.0


def test_full_sweep_ignores_the_budget(toy):
    """Arm D is the unbudgeted upper bound, and must be scored as such."""
    from auditlab.auditor import run_policy
    from auditlab.policy import seed_full
    cases, mat = toy
    from auditlab import probes as PR
    for row in mat["cells"].values():
        for name in PR.ALL_PROBES:
            row[name] = {"passed": name != "prefix_invariance", "cost": 1,
                         "detail": ""}
    pol = seed_full()
    assert pol.ignore_budget
    r = run_policy(pol, cases, mat, budget=1)
    assert r["recall"] == 1.0, "arm D was silently budget-limited"
    assert r["cost_per_case"] > 1.0


def test_mutants_do_not_inherit_the_unbudgeted_exemption():
    import random
    from auditlab import policy as P
    rng = random.Random(0)
    for _ in range(20):
        m = P.mutate(P.seed_full(), rng)
        assert not m.ignore_budget


def test_mutation_always_yields_a_valid_policy():
    import random
    from auditlab import policy as P
    rng = random.Random(1)
    pol = P.seed_handbuilt()
    for _ in range(200):
        pol = P.mutate(pol, rng)
        pol.validate()


def test_crossover_yields_a_valid_policy():
    import random
    from auditlab import policy as P
    rng = random.Random(2)
    for _ in range(100):
        c = P.crossover(P.seed_handbuilt(), P.seed_struct_only(), rng)
        c.validate()


def test_policy_round_trips_through_json():
    from auditlab import policy as P
    for f in (P.seed_none, P.seed_struct_only, P.seed_handbuilt, P.seed_full):
        a = f()
        b = P.Policy.from_dict(a.to_dict())
        assert str(a) == str(b)
        assert a.ignore_budget == b.ignore_budget


def test_utility_prices_false_positives_above_misses():
    from auditlab.auditor import CaseOutcome, _score
    # 1 of 2 faulty caught, 1 of 2 sound wrongly rejected
    outs = [CaseOutcome("a", "faulty", "X", True, ["p"], 0, []),
            CaseOutcome("b", "faulty", "X", False, [], 0, []),
            CaseOutcome("c", "sound", "none", True, ["p"], 0, []),
            CaseOutcome("d", "sound", "none", False, [], 0, [])]
    s = _score(outs, 0, 3)
    assert s["recall"] == 0.5 and s["fpr"] == 0.5
    # recall - 0.5 * fpr = 0.25; rejecting a good strategy costs real utility
    assert s["utility"] == pytest.approx(0.25)
