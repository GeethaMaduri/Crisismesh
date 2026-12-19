"""Evacuee-to-shelter allocation with OR-Tools, plus a simple ambulance
assignment placeholder (replace with an OR-Tools scheduling model in Phase 3)."""

from __future__ import annotations

from ortools.linear_solver import pywraplp

from crisismesh.optimisation.routing import build_graph, dijkstra_route, route_matrix
from crisismesh.state import (
    Allocation,
    AmbulanceAssignment,
    DisasterState,
    Plan,
    Route,
)

UNMET_PENALTY = 1000.0  # much larger than any travel time, so coverage comes first


def allocate_evacuees(
    state: DisasterState, routes: dict[tuple[str, str], Route]
) -> list[Allocation]:
    """Integer program: send as many evacuees as possible to shelters within
    free capacity, preferring shorter travel times."""
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("SCIP solver not available in this OR-Tools build")

    x = {
        key: solver.IntVar(0, state.zone(key[0]).evacuees, f"x_{key[0]}_{key[1]}")
        for key in routes
    }
    for zone in state.zones:
        solver.Add(sum(v for (z, _), v in x.items() if z == zone.id) <= zone.evacuees)
    for shelter in state.shelters:
        solver.Add(sum(v for (_, s), v in x.items() if s == shelter.id) <= shelter.free)

    solver.Minimize(
        sum((routes[key].travel_time - UNMET_PENALTY) * var for key, var in x.items())
    )
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return []

    allocations = []
    for (zone_id, shelter_id), var in x.items():
        count = int(round(var.solution_value()))
        if count > 0:
            allocations.append(Allocation(zone_id=zone_id, shelter_id=shelter_id, evacuees=count))
    return allocations


def assign_ambulances(state: DisasterState) -> list[AmbulanceAssignment]:
    """Greedy placeholder: give each zone with evacuees the nearest unused
    ambulance by safe travel time from its depot."""
    g = build_graph(state)
    candidates = []
    for zone in state.zones:
        if zone.evacuees == 0:
            continue
        for amb in state.ambulances:
            found = dijkstra_route(g, amb.depot_node, zone.node)
            if found is not None:
                candidates.append((found[1], amb.id, zone.id))
    candidates.sort()
    used_amb: set[str] = set()
    used_zone: set[str] = set()
    out = []
    for _, amb_id, zone_id in candidates:
        if amb_id in used_amb or zone_id in used_zone:
            continue
        used_amb.add(amb_id)
        used_zone.add(zone_id)
        out.append(AmbulanceAssignment(ambulance_id=amb_id, zone_id=zone_id))
    return out


def make_plan(state: DisasterState) -> Plan:
    """Baseline deterministic planner: routes, then allocation, then ambulances."""
    routes = route_matrix(state)
    allocations = allocate_evacuees(state, routes)
    return Plan(
        routes=[routes[(a.zone_id, a.shelter_id)] for a in allocations],
        allocations=allocations,
        ambulance_assignments=assign_ambulances(state),
    )
