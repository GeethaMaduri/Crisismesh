from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.constraints import unmet_demand, verify_plan
from crisismesh.optimisation.routing import astar_route, build_graph, dijkstra_route, route_matrix
from crisismesh.simulation.scenarios import make_scenario_a
from crisismesh.state import (
    Allocation,
    AmbulanceAssignment,
    Plan,
    RoadStatus,
    Route,
)


def blocked_pairs(state):
    return {r.key for r in state.roads if r.status == RoadStatus.BLOCKED}


def test_scenario_shape():
    s = make_scenario_a()
    assert len(s.zones) == 5
    assert len(s.shelters) == 3
    assert len(s.ambulances) == 8
    assert len(blocked_pairs(s)) == 2


def test_scenario_is_deterministic():
    assert make_scenario_a(seed=1) == make_scenario_a(seed=1)


def test_routes_avoid_blocked_roads():
    s = make_scenario_a()
    blocked = blocked_pairs(s)
    routes = route_matrix(s)
    assert routes, "expected reachable routes"
    for r in routes.values():
        for a, b in zip(r.path, r.path[1:]):
            assert frozenset((a, b)) not in blocked


def test_blocked_road_forces_detour():
    s = make_scenario_a()
    safe = dijkstra_route(build_graph(s), "Z_velachery", "S1")
    ignoring = dijkstra_route(build_graph(s, include_blocked=True), "Z_velachery", "S1")
    assert safe[1] > ignoring[1]  # the blocked shortcut would be faster


def test_astar_matches_dijkstra_without_heuristic():
    g = build_graph(make_scenario_a())
    assert astar_route(g, "Z_adyar", "S3") == dijkstra_route(g, "Z_adyar", "S3")


def test_unreachable_returns_none():
    s = make_scenario_a()
    for road in s.roads:
        if "S3" in (road.u, road.v):
            road.status = RoadStatus.BLOCKED
    assert dijkstra_route(build_graph(s), "Z_velachery", "S3") is None


def test_baseline_plan_is_feasible_and_complete():
    s = make_scenario_a()
    plan = make_plan(s)
    result = verify_plan(s, plan)
    assert result.passed, result.violations
    assert unmet_demand(s, plan) == 0
    assert len({a.ambulance_id for a in plan.ambulance_assignments}) == len(
        plan.ambulance_assignments
    )


def test_verifier_catches_blocked_route():
    s = make_scenario_a()
    plan = Plan(
        routes=[
            Route(
                zone_id="velachery",
                shelter_id="S1",
                path=["Z_velachery", "J_guindy", "S1"],  # Velachery-Guindy is blocked
                travel_time=15,
            )
        ],
        allocations=[Allocation(zone_id="velachery", shelter_id="S1", evacuees=100)],
    )
    codes = {v.code for v in verify_plan(s, plan).errors}
    assert codes == {"ROUTE_BLOCKED"}


def test_verifier_catches_broken_route():
    s = make_scenario_a()
    plan = make_plan(s)
    plan.routes[0].path = ["Z_adyar", "S3"]
    assert "ROUTE_BROKEN" in {v.code for v in verify_plan(s, plan).errors}


def test_verifier_catches_shelter_over_capacity():
    s = make_scenario_a()
    plan = make_plan(s)
    shelter = plan.allocations[0].shelter_id
    zone = plan.allocations[0].zone_id
    plan.allocations.append(Allocation(zone_id=zone, shelter_id=shelter, evacuees=9999))
    codes = {v.code for v in verify_plan(s, plan).errors}
    assert "SHELTER_OVER_CAPACITY" in codes
    assert "ZONE_OVER_ALLOCATED" in codes


def test_verifier_catches_double_assigned_ambulance():
    s = make_scenario_a()
    plan = make_plan(s)
    plan.ambulance_assignments.append(AmbulanceAssignment(ambulance_id="A1", zone_id="adyar"))
    plan.ambulance_assignments.append(AmbulanceAssignment(ambulance_id="A1", zone_id="tambaram"))
    assert "AMBULANCE_DOUBLE_ASSIGNED" in {v.code for v in verify_plan(s, plan).errors}


def test_capacity_drop_makes_old_plan_invalid():
    """Scenario D in miniature: the plan was fine, then a shelter shrinks."""
    s = make_scenario_a()
    plan = make_plan(s)
    s.shelter("S3").capacity = 10
    assert not verify_plan(s, plan).passed
    # Replanning on the new state restores feasibility (with some unmet demand).
    replanned = make_plan(s)
    assert verify_plan(s, replanned).passed


def test_unserved_demand_counts_only_really_sheltered_people():
    from crisismesh.optimisation.constraints import unserved_demand

    s = make_scenario_a()
    plan = make_plan(s)
    assert unserved_demand(s, plan) == 0
    # A plan that looks complete but routes through a blocked road serves nobody there.
    bad = Plan(
        routes=[Route(zone_id="velachery", shelter_id="S1", path=["Z_velachery", "J_guindy", "S1"], travel_time=15)],
        allocations=[Allocation(zone_id="velachery", shelter_id="S1", evacuees=350)],
    )
    assert unmet_demand(s, bad) == 1250 - 350  # on paper
    assert unserved_demand(s, bad) == 1250  # in reality
    # Over-allocation beyond real capacity is not counted as served either.
    s.shelter("S3").capacity = 10
    assert unserved_demand(s, plan) > 0
