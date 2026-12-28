"""Deterministic plan verification.

This is the layer the research question is about: before any plan reaches a
human, plain code checks it against hard constraints and returns a typed list
of violations. No language model is involved.
"""

from __future__ import annotations

from collections import Counter

from crisismesh.state import (
    DisasterState,
    Plan,
    RoadStatus,
    VerificationResult,
    Violation,
)


def verify_plan(
    state: DisasterState, plan: Plan, min_open_confidence: float = 0.0
) -> VerificationResult:
    """Check a plan against the state. Errors are hard-constraint violations.
    Warnings flag roads on a route whose status confidence is below the
    threshold (use this once reports carry uncertainty)."""
    out: list[Violation] = []
    roads = {r.key: r for r in state.roads}
    zone_ids = {z.id for z in state.zones}
    shelter_ids = {s.id for s in state.shelters}

    # Route checks
    for route in plan.routes:
        for a, b in zip(route.path, route.path[1:]):
            road = roads.get(frozenset((a, b)))
            where = f"{route.zone_id}->{route.shelter_id}"
            if road is None:
                out.append(Violation(code="ROUTE_BROKEN", message=f"{where}: no road between {a} and {b}"))
            elif road.status == RoadStatus.BLOCKED:
                out.append(Violation(code="ROUTE_BLOCKED", message=f"{where}: uses blocked road {a}-{b}"))
            elif road.confidence < min_open_confidence:
                out.append(
                    Violation(
                        code="ROUTE_LOW_CONFIDENCE",
                        message=f"{where}: road {a}-{b} open with confidence {road.confidence:.2f}",
                        severity="warning",
                    )
                )

    # Allocation checks
    routed_pairs = {(r.zone_id, r.shelter_id) for r in plan.routes}
    per_shelter: Counter[str] = Counter()
    per_zone: Counter[str] = Counter()
    for alloc in plan.allocations:
        if alloc.zone_id not in zone_ids or alloc.shelter_id not in shelter_ids:
            out.append(Violation(code="ALLOCATION_UNKNOWN_ID", message=f"{alloc.zone_id}->{alloc.shelter_id}"))
            continue
        per_shelter[alloc.shelter_id] += alloc.evacuees
        per_zone[alloc.zone_id] += alloc.evacuees
        if (alloc.zone_id, alloc.shelter_id) not in routed_pairs:
            out.append(
                Violation(
                    code="ALLOCATION_NO_ROUTE",
                    message=f"{alloc.zone_id}->{alloc.shelter_id}: evacuees allocated with no route",
                )
            )
    for shelter in state.shelters:
        if per_shelter[shelter.id] > shelter.free:
            out.append(
                Violation(
                    code="SHELTER_OVER_CAPACITY",
                    message=f"{shelter.id}: {per_shelter[shelter.id]} allocated, {shelter.free} free",
                )
            )
    for zone in state.zones:
        if per_zone[zone.id] > zone.evacuees:
            out.append(
                Violation(
                    code="ZONE_OVER_ALLOCATED",
                    message=f"{zone.id}: {per_zone[zone.id]} allocated, only {zone.evacuees} need evacuation",
                )
            )

    # Ambulance checks
    amb_ids = {a.id for a in state.ambulances}
    amb_use = Counter(a.ambulance_id for a in plan.ambulance_assignments)
    for assignment in plan.ambulance_assignments:
        if assignment.ambulance_id not in amb_ids:
            out.append(Violation(code="AMBULANCE_UNKNOWN", message=assignment.ambulance_id))
        if assignment.zone_id not in zone_ids:
            out.append(Violation(code="AMBULANCE_UNKNOWN_ZONE", message=assignment.zone_id))
    for amb_id, count in amb_use.items():
        if count > 1:
            out.append(
                Violation(code="AMBULANCE_DOUBLE_ASSIGNED", message=f"{amb_id} assigned {count} times")
            )

    return VerificationResult(violations=out)


def unserved_demand(state: DisasterState, plan: Plan) -> int:
    """Evacuees the plan does NOT really shelter when scored against `state`.

    An allocation only counts if its zone->shelter route exists and uses no
    blocked road, and only up to the zone's people and the shelter's free
    places. A plan that looks complete on paper but sends people down flooded
    roads therefore leaves them unserved. Use this against the ground truth."""
    roads = {r.key: r.status for r in state.roads}
    routes = {(r.zone_id, r.shelter_id): r for r in plan.routes}
    zone_left = {z.id: z.evacuees for z in state.zones}
    shelter_left = {s.id: s.free for s in state.shelters}
    served = 0
    for a in plan.allocations:
        route = routes.get((a.zone_id, a.shelter_id))
        if route is None or a.zone_id not in zone_left or a.shelter_id not in shelter_left:
            continue
        if any(
            roads.get(frozenset((u, v))) != RoadStatus.OPEN for u, v in zip(route.path, route.path[1:])
        ):
            continue
        n = min(a.evacuees, zone_left[a.zone_id], shelter_left[a.shelter_id])
        zone_left[a.zone_id] -= n
        shelter_left[a.shelter_id] -= n
        served += n
    return max(sum(z.evacuees for z in state.zones) - served, 0)


def unmet_demand(state: DisasterState, plan: Plan) -> int:
    """Evacuees with no shelter place in the plan (a research metric)."""
    placed = sum(a.evacuees for a in plan.allocations)
    return max(sum(z.evacuees for z in state.zones) - placed, 0)
