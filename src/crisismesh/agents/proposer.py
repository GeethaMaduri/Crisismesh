"""Plan proposers: who suggests the allocation of evacuees and ambulances.

Routes are always computed by code (Dijkstra on the believed road graph); a
proposer only chooses which zone sends how many people to which shelter and
which ambulance goes to which zone. The verifier then checks the proposal.

- DeterministicProposer: the OR-Tools planner (always feasible for its belief).
- LLMProposer: a language model proposes the plan as JSON.
- FaultyProposer: wraps another proposer and injects the kinds of mistakes a
  language model makes. It is a SIMULATION of LLM errors for controlled,
  repeatable experiments. Report its results as simulated, never as LLM results.
"""

from __future__ import annotations

import random
from typing import Protocol

import networkx as nx

from crisismesh.llm import ChatClient, extract_json
from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.routing import build_graph, dijkstra_route, route_matrix
from crisismesh.state import (
    Allocation,
    AmbulanceAssignment,
    DisasterState,
    Plan,
    RoadStatus,
    Route,
)


class ProposalError(Exception):
    """The proposer's reply could not be turned into a plan."""


class Proposer(Protocol):
    calls: int

    def propose(self, belief: DisasterState, feedback: list[str] | None = None) -> Plan: ...


def plan_from_allocations(
    belief: DisasterState,
    allocations: list[Allocation],
    assignments: list[AmbulanceAssignment],
    routes: dict[tuple[str, str], Route] | None = None,
) -> Plan:
    """Attach code-computed routes to proposed allocations. A pair with no safe
    route gets no route, so the verifier reports ALLOCATION_NO_ROUTE."""
    routes = route_matrix(belief) if routes is None else routes
    chosen: list[Route] = []
    seen: set[tuple[str, str]] = set()
    for a in allocations:
        key = (a.zone_id, a.shelter_id)
        if key in routes and key not in seen:
            chosen.append(routes[key])
            seen.add(key)
    return Plan(routes=chosen, allocations=allocations, ambulance_assignments=assignments)


class DeterministicProposer:
    def __init__(self) -> None:
        self.calls = 0

    def propose(self, belief: DisasterState, feedback: list[str] | None = None) -> Plan:
        self.calls += 1
        return make_plan(belief)


SYSTEM_PROMPT = (
    "You are an emergency-response planning assistant for flood evacuation. "
    "You propose an allocation of evacuees to shelters and of ambulances to zones. "
    "A separate checker will test your plan against hard constraints. "
    "Reply with one JSON object only, no other text."
)


def _ambulance_etas(belief: DisasterState) -> dict[str, dict[str, float]]:
    """Minutes from each depot node to each zone node, over safe roads."""
    g = build_graph(belief)
    etas: dict[str, dict[str, float]] = {}
    for depot in sorted({a.depot_node for a in belief.ambulances}):
        if depot not in g:
            etas[depot] = {}
            continue
        dist = nx.single_source_dijkstra_path_length(g, depot)
        etas[depot] = {z.id: dist[z.node] for z in belief.zones if z.node in dist}
    return etas


def build_prompt(
    belief: DisasterState,
    routes: dict[tuple[str, str], Route],
    feedback: list[str] | None = None,
) -> str:
    lines = ["ZONES (people who need a shelter place):"]
    for z in sorted(belief.zones, key=lambda z: z.id):
        lines.append(f"- {z.id}: {z.evacuees} people")
    lines.append("\nSHELTERS (free places):")
    for s in sorted(belief.shelters, key=lambda s: s.id):
        lines.append(f"- {s.id} ({s.name}): {s.free} free")
    lines.append("\nSAFE ROUTES, zone -> shelter in minutes (a pair not listed has NO safe route):")
    for (zid, sid) in sorted(routes):
        lines.append(f"- {zid} -> {sid}: {routes[(zid, sid)].travel_time:.1f} min")

    etas = _ambulance_etas(belief)
    by_depot: dict[str, list[str]] = {}
    for a in sorted(belief.ambulances, key=lambda a: a.id):
        by_depot.setdefault(a.depot_node, []).append(a.id)
    lines.append("\nAMBULANCES, grouped by depot, with minutes from the depot to each zone:")
    for depot, ids in sorted(by_depot.items()):
        reach = ", ".join(f"{z} {m:.1f}" for z, m in sorted(etas.get(depot, {}).items())) or "no safe access"
        lines.append(f"- {', '.join(ids)}: {reach}")

    lines.append(
        "\nRULES:\n"
        "1. Total people sent from a zone must not exceed that zone's people.\n"
        "2. Total people sent to a shelter must not exceed its free places.\n"
        "3. Use only zone->shelter pairs listed under SAFE ROUTES.\n"
        "4. Each ambulance goes to at most one zone, and each zone gets at most one ambulance.\n"
        "5. Place as many people as possible; prefer shorter routes.\n"
        "\nReply as JSON in exactly this shape:\n"
        '{"allocations": [{"zone": "<zone id>", "shelter": "<shelter id>", "evacuees": <integer>}], '
        '"ambulances": [{"ambulance": "<ambulance id>", "zone": "<zone id>"}]}'
    )
    if feedback:
        lines.append(
            "\nYOUR PREVIOUS PLAN WAS REJECTED BY THE CHECKER for these reasons. Fix them:\n"
            + "\n".join(f"- {f}" for f in feedback)
        )
    return "\n".join(lines)


class LLMProposer:
    def __init__(self, client: ChatClient) -> None:
        self.client = client
        self.calls = 0

    def propose(self, belief: DisasterState, feedback: list[str] | None = None) -> Plan:
        self.calls += 1
        routes = route_matrix(belief)
        raw = self.client.complete(SYSTEM_PROMPT, build_prompt(belief, routes, feedback))
        try:
            data = extract_json(raw)
            allocations = [
                Allocation(zone_id=str(x["zone"]), shelter_id=str(x["shelter"]), evacuees=int(x["evacuees"]))
                for x in data.get("allocations", [])
                if int(x["evacuees"]) > 0
            ]
            assignments = [
                AmbulanceAssignment(ambulance_id=str(x["ambulance"]), zone_id=str(x["zone"]))
                for x in data.get("ambulances", [])
            ]
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ProposalError(f"{type(e).__name__}: {e}") from e
        return plan_from_allocations(belief, allocations, assignments, routes)


# ---- simulated LLM mistakes -------------------------------------------------


def _fault_overfill(belief: DisasterState, plan: Plan, rng: random.Random) -> Plan | None:
    """Send more people to a shelter than it has free places."""
    if not plan.allocations:
        return None
    out = plan.model_copy(deep=True)
    i = rng.randrange(len(out.allocations))
    out.allocations[i].evacuees = belief.shelter(out.allocations[i].shelter_id).free + 1
    return out


def _fault_blocked_route(belief: DisasterState, plan: Plan, rng: random.Random) -> Plan | None:
    """Route through a road the belief says is blocked."""
    status = {r.key: r.status for r in belief.roads}
    g_all = build_graph(belief, include_blocked=True)
    out = plan.model_copy(deep=True)
    order = list(range(len(out.routes)))
    rng.shuffle(order)
    for i in order:
        route = out.routes[i]
        found = dijkstra_route(g_all, route.path[0], route.path[-1])
        if found is None or found[0] == route.path:
            continue
        path, cost = found
        if any(status.get(frozenset((a, b))) == RoadStatus.BLOCKED for a, b in zip(path, path[1:])):
            route.path, route.travel_time = path, cost
            return out
    return None


def _fault_double_ambulance(belief: DisasterState, plan: Plan, rng: random.Random) -> Plan | None:
    """Send one ambulance to two zones."""
    if not plan.ambulance_assignments:
        return None
    first = plan.ambulance_assignments[0]
    others = [z.id for z in belief.zones if z.id != first.zone_id]
    if not others:
        return None
    out = plan.model_copy(deep=True)
    out.ambulance_assignments.append(
        AmbulanceAssignment(ambulance_id=first.ambulance_id, zone_id=rng.choice(sorted(others)))
    )
    return out


_FAULTS = {
    "overfill": _fault_overfill,
    "blocked_route": _fault_blocked_route,
    "double_ambulance": _fault_double_ambulance,
}


class FaultyProposer:
    """With probability fault_rate per proposal, corrupt the inner proposer's plan."""

    def __init__(self, inner: Proposer, fault_rate: float, seed: int | str = 0) -> None:
        self.inner = inner
        self.fault_rate = fault_rate
        self.seed = seed
        self.calls = 0
        self.faults = 0
        self.last_fault: str | None = None

    def propose(self, belief: DisasterState, feedback: list[str] | None = None) -> Plan:
        self.calls += 1
        plan = self.inner.propose(belief, feedback)
        rng = random.Random(f"fault-{self.seed}-{self.calls}")
        self.last_fault = None
        if rng.random() >= self.fault_rate:
            return plan
        order = sorted(_FAULTS)
        rng.shuffle(order)
        for name in order:
            corrupted = _FAULTS[name](belief, plan, rng)
            if corrupted is not None:
                self.faults += 1
                self.last_fault = name
                return corrupted
        return plan
