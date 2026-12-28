"""The three compared systems.

All three use a proposer for the allocation step and plan from a belief built
out of timestamped reports. They differ in which components they have:

  single       naive belief (newest report wins), one proposal, never revised
  multi        naive belief, shared state: replans when later reports arrive;
               no confidence handling, no verification
  crisismesh   confidence-weighted belief, replans when later reports arrive,
               and every proposal is verified before release: a rejected
               proposal is sent back with the reasons (up to max_repairs times),
               then the OR-Tools planner is used as the safe fallback

Each system returns the plan in force at decision time and the plan in force
after every report has arrived, so scenarios B, D and E can be scored fairly.
The multi-agent decomposition itself (separate agents on LangGraph) is a later
step; here "multi" means shared state with replanning.
"""

from __future__ import annotations

from dataclasses import dataclass

from crisismesh.agents.proposer import ProposalError, Proposer
from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.constraints import verify_plan
from crisismesh.simulation.reports import NoisyScenario
from crisismesh.state import DisasterState, Plan


@dataclass
class VerifyStats:
    attempts: int = 0
    rejected: int = 0
    parse_failures: int = 0
    fallback: bool = False


@dataclass
class SystemRun:
    plan_decision: Plan
    plan_final: Plan
    calls: int = 0
    rejected: int = 0
    fallbacks: int = 0
    parse_failures: int = 0


def _propose_once(proposer: Proposer, belief: DisasterState) -> tuple[Plan, bool]:
    """One unverified proposal. A reply that cannot be parsed becomes an empty plan."""
    try:
        return proposer.propose(belief), False
    except ProposalError:
        return Plan(), True


def verified_plan(
    belief: DisasterState, proposer: Proposer, max_repairs: int = 2
) -> tuple[Plan, VerifyStats]:
    stats = VerifyStats()
    feedback: list[str] | None = None
    for _ in range(max_repairs + 1):
        stats.attempts += 1
        try:
            plan = proposer.propose(belief, feedback)
        except ProposalError as e:
            stats.parse_failures += 1
            stats.rejected += 1
            feedback = [f"Your reply could not be parsed ({e}). Reply with one valid JSON object only."]
            continue
        result = verify_plan(belief, plan)
        if result.passed:
            return plan, stats
        stats.rejected += 1
        feedback = [f"{v.code}: {v.message}" for v in result.errors]
    stats.fallback = True
    return make_plan(belief), stats


def run_single(scn: NoisyScenario, proposer: Proposer) -> SystemRun:
    t = scn.t_initial if scn.t_initial is not None else scn.t_decision
    plan, failed = _propose_once(proposer, scn.belief(t, "latest"))
    return SystemRun(plan, plan, calls=proposer.calls, parse_failures=int(failed))


def run_multi(scn: NoisyScenario, proposer: Proposer) -> SystemRun:
    failures = 0
    plan_dec, failed = _propose_once(proposer, scn.belief(scn.t_decision, "latest"))
    failures += int(failed)
    if scn.t_final == scn.t_decision:
        plan_fin = plan_dec
    else:
        plan_fin, failed = _propose_once(proposer, scn.belief(scn.t_final, "latest"))
        failures += int(failed)
    return SystemRun(plan_dec, plan_fin, calls=proposer.calls, parse_failures=failures)


def run_crisismesh(scn: NoisyScenario, proposer: Proposer, max_repairs: int = 2) -> SystemRun:
    plan_dec, s1 = verified_plan(scn.belief(scn.t_decision, "confidence"), proposer, max_repairs)
    stats = [s1]
    if scn.t_final == scn.t_decision:
        plan_fin = plan_dec
    else:
        plan_fin, s2 = verified_plan(scn.belief(scn.t_final, "confidence"), proposer, max_repairs)
        stats.append(s2)
    return SystemRun(
        plan_dec,
        plan_fin,
        calls=proposer.calls,
        rejected=sum(s.rejected for s in stats),
        fallbacks=sum(int(s.fallback) for s in stats),
        parse_failures=sum(s.parse_failures for s in stats),
    )


RUNNERS = {"single": run_single, "multi": run_multi, "crisismesh": run_crisismesh}
SYSTEMS = tuple(RUNNERS)
