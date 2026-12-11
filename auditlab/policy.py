"""Audit-policy DSL: the object that actually gets evolved.

Every submission in issue #10 evolved a *factor*.  This project evolves a
*policy*: which probes to run, in which order, with which thresholds, and when
to stop.  The policy is a small, inspectable program -- not a blob of weights --
so an accepted mutation can be read, argued about, and reproduced.

Grammar (deliberately tiny, ~40 lines of evaluator):

    policy  := step+
    step    := probe [ "if" cond ] [ "else" step+ "end" ]
    cond    := name cmp value | "fails(" n ")"
    cmp     := ">" | "<" | ">=" | "<="

Costs
-----
Structural probes are free.  Behavioural probes cost a pipeline evaluation.
A policy is given a *budget* (default 3) per case, so the evolution has to learn
an ordering: spend the free evidence first, escalate only where it pays.

Fitness (fixed budget, higher is better)
----------------------------------------
    J = recall - lambda_fp * false_positive_rate - lambda_cost * cost/budget

``recall`` is the fraction of faulty pipelines caught; ``false_positive_rate``
is the fraction of sound pipelines wrongly rejected.  Rejecting a good strategy
is priced above missing a bad one (``lambda_fp`` = 0.5) because a research loop
that throws away its own good ideas fails silently.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import probes as probe_mod

#: Single source of truth: the probe registry.  An earlier version of this file
#: hard-coded the names and drifted out of sync with ``probes.py`` (it asked for
#: ``declared_universe`` and ``stats_inflation``, which do not exist), so the
#: seeds silently consulted blank cells and scored as if those checks passed.
#: Names are now derived, and ``Policy.validate`` refuses an unknown probe.
STRUCTURAL = set(probe_mod.STRUCTURAL)
BEHAVIOURAL = set(probe_mod.BEHAVIOURAL)
PROBES = STRUCTURAL | BEHAVIOURAL


@dataclass
class Step:
    probe: str
    cond: tuple[str, str, float] | None = None   # (probe_result, op, value)
    then: list["Step"] = field(default_factory=list)
    orelse: list["Step"] = field(default_factory=list)

    def __str__(self) -> str:
        s = self.probe
        if self.cond:
            s += f" if {self.cond[0]} {self.cond[1]} {self.cond[2]:g}"
        if self.then:
            s += " then " + "; ".join(str(x) for x in self.then)
        if self.orelse:
            s += " else " + "; ".join(str(x) for x in self.orelse)
        if self.then or self.orelse:
            s += " end"
        return s

    def to_dict(self) -> dict:
        return {"probe": self.probe,
                "cond": list(self.cond) if self.cond else None,
                "then": [x.to_dict() for x in self.then],
                "orelse": [x.to_dict() for x in self.orelse]}

    @staticmethod
    def from_dict(d: dict) -> "Step":
        cond = tuple(d["cond"]) if d.get("cond") else None
        return Step(d["probe"], cond,
                    [Step.from_dict(x) for x in d.get("then", [])],
                    [Step.from_dict(x) for x in d.get("orelse", [])])


@dataclass
class Policy:
    """An ordered list of audit steps plus the reject rule."""
    steps: list[Step]
    reject_if_any_fail: bool = True
    name: str = "policy"
    origin: str = "seed"
    #: Arm D only.  An unbudgeted upper bound is useful as a reference, but it
    #: is not a policy anyone could run, so its flag is never inherited.
    ignore_budget: bool = False

    def __str__(self) -> str:
        body = "; ".join(str(s) for s in self.steps) or "(no steps)"
        return f"[{self.name}] {body}  (reject_on_any={self.reject_if_any_fail})"

    def to_dict(self) -> dict:
        return {"name": self.name, "origin": self.origin,
                "reject_if_any_fail": self.reject_if_any_fail,
                "ignore_budget": self.ignore_budget,
                "steps": [s.to_dict() for s in self.steps]}

    @staticmethod
    def from_dict(d: dict) -> "Policy":
        return Policy([Step.from_dict(x) for x in d["steps"]],
                      d.get("reject_if_any_fail", True),
                      d.get("name", "policy"), d.get("origin", "seed"),
                      d.get("ignore_budget", False))

    def probes_used(self) -> list[str]:
        out = []

        def walk(steps):
            for s in steps:
                out.append(s.probe)
                walk(s.then); walk(s.orelse)
        walk(self.steps)
        return out

    def validate(self) -> None:
        """Refuse a policy naming a probe that the registry does not have.

        Cheap insurance against the exact bug that made arm C look better than
        it was: a typo turns a check into a no-op, and a no-op always passes.
        """
        bad = [p for p in self.probes_used() if p not in PROBES]
        if bad:
            raise ValueError(f"policy {self.name!r} names unknown probes: {bad}")


# ---------------------------------------------------------------------- #
# seeds: the fixed-budget arms
# ---------------------------------------------------------------------- #
def seed_none() -> Policy:
    """Arm A -- accept everything.  The 'IC went up so ship it' baseline."""
    return Policy([], reject_if_any_fail=False, name="A:no-audit", origin="seed")


def seed_struct_only() -> Policy:
    """Arm B -- the checks anyone writes in an afternoon.

    Four declarations you tick off when you set a backtest up, plus a glance at
    where the book actually sits.  All free.  Blind to leakage by construction.
    """
    return Policy([Step(p) for p in ["declared_costs", "declared_capacity",
                                     "declared_limits", "declared_timing",
                                     "holdings_concentration"]],
                  name="B:structure-only", origin="seed")


def seed_handbuilt() -> Policy:
    """Arm C -- what a researcher who has been burned once writes.

    Keeps arm B, adds the two free statistical screens, and spends its single
    expensive rebuild on the check that has never been wrong: delete the future
    and see whether the answer changes.  This is the policy to beat.
    """
    return Policy([
        Step("declared_costs"),
        Step("declared_capacity"),
        Step("declared_limits"),
        Step("declared_timing"),
        Step("holdings_concentration"),
        Step("label_peek"),
        Step("stats_inflation"),
        Step("prefix_invariance"),
    ], name="C:handbuilt", origin="seed")


def seed_full() -> Policy:
    """Arm D -- run every probe, ignore the budget.

    Included on purpose: it is the upper bound on detection and the lower bound
    on cost discipline.  If evolution cannot match its recall at a fraction of
    the cost, the budget framing bought nothing.
    """
    return Policy([Step(p) for p in sorted(PROBES)],
                  name="D:full-sweep", origin="seed", ignore_budget=True)


# ---------------------------------------------------------------------- #
# mutation
# ---------------------------------------------------------------------- #
def _all_nodes(steps: list[Step]) -> list[Step]:
    out = []
    for s in steps:
        out.append(s); out.extend(_all_nodes(s.then)); out.extend(_all_nodes(s.orelse))
    return out


def _random_cond(rng: random.Random) -> tuple[str, str, float]:
    return (rng.choice(sorted(PROBES)),
            rng.choice([">", "<", ">=", "<="]),
            rng.choice([0.0, 0.5, 0.9, 0.95, 0.99]))


def mutate(pol: Policy, rng: random.Random) -> Policy:
    """One of six structure-preserving edits, all readable as a sentence."""
    steps = [Step.from_dict(s.to_dict()) for s in pol.steps]
    kind = rng.choice(["swap", "insert", "drop", "dup", "wrap", "toggle"])

    if kind == "swap" and len(steps) >= 2:
        i, j = rng.sample(range(len(steps)), 2)
        steps[i], steps[j] = steps[j], steps[i]
    elif kind == "insert":
        steps.insert(rng.randrange(len(steps) + 1),
                     Step(rng.choice(sorted(PROBES)),
                          _random_cond(rng) if rng.random() < 0.3 else None))
    elif kind == "drop" and len(steps) > 1:
        steps.pop(rng.randrange(len(steps)))
    elif kind == "dup":
        s = steps[rng.randrange(len(steps))]
        steps.insert(rng.randrange(len(steps) + 1), Step.from_dict(s.to_dict()))
    elif kind == "wrap" and steps:
        i = rng.randrange(len(steps))
        steps[i] = Step(rng.choice(sorted(PROBES)), _random_cond(rng),
                        then=[steps[i]], orelse=[])
    elif kind == "toggle":
        return Policy(steps, not pol.reject_if_any_fail, pol.name + "~", "mutant", False)

    # dedupe identical bare probes, keep conditional ones
    seen, out = set(), []
    for s in steps:
        if s.cond is None and not s.then and not s.orelse:
            if s.probe in seen:
                continue
            seen.add(s.probe)
        out.append(s)
    # a mutant of arm D must not inherit its exemption from the budget
    return Policy(out, pol.reject_if_any_fail, pol.name + "+", "mutant")


def crossover(a: Policy, b: Policy, rng: random.Random) -> Policy:
    cut_a = rng.randrange(len(a.steps) + 1)
    cut_b = rng.randrange(len(b.steps) + 1)
    steps = (a.steps[:cut_a] + b.steps[cut_b:])[:10]
    if not steps:
        steps = a.steps or b.steps
    return Policy([Step.from_dict(s.to_dict()) for s in steps],
                  a.reject_if_any_fail, f"x({a.name},{b.name})", "crossover")
