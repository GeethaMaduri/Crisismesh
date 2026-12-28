"""Score a plan against the ground truth of a scenario."""

from __future__ import annotations

from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.constraints import unserved_demand, verify_plan
from crisismesh.simulation.reports import NoisyScenario
from crisismesh.state import DisasterState, Plan


def score_plan(truth: DisasterState, plan: Plan) -> dict:
    errors = verify_plan(truth, plan).errors
    return {
        "invalid": len(errors),
        "codes": sorted({e.code for e in errors}),
        "unmet": unserved_demand(truth, plan),  # people not really sheltered, scored on the truth
    }


def plan_from_belief(scn: NoisyScenario, t: float, policy: str) -> Plan:
    return make_plan(scn.belief(t, policy))


def stale_plan_score(scn: NoisyScenario) -> dict | None:
    """Score of the first plan (made at t_initial) if it is never revised.
    Only defined for scenarios D and E."""
    if scn.t_initial is None:
        return None
    plan = plan_from_belief(scn, scn.t_initial, "latest")
    return score_plan(scn.truth, plan)
