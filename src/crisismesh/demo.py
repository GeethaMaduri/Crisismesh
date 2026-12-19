"""Run Scenario A end to end: plan, verify, print.

    python -m crisismesh.demo
"""

from __future__ import annotations

from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.constraints import unmet_demand, verify_plan
from crisismesh.simulation.scenarios import make_scenario_a


def main() -> None:
    state = make_scenario_a()
    plan = make_plan(state)
    result = verify_plan(state, plan)

    print(f"Scenario: {state.name}")
    print(f"Zones {len(state.zones)}, shelters {len(state.shelters)}, "
          f"ambulances {len(state.ambulances)}, "
          f"blocked roads {sum(r.status.value == 'blocked' for r in state.roads)}")
    print("\nAllocations:")
    for a in plan.allocations:
        route = next(r for r in plan.routes if (r.zone_id, r.shelter_id) == (a.zone_id, a.shelter_id))
        print(f"  {a.zone_id:13s} -> {a.shelter_id}: {a.evacuees:4d} people, "
              f"{route.travel_time:4.0f} min via {' > '.join(route.path)}")
    print("\nAmbulances:")
    for m in plan.ambulance_assignments:
        print(f"  {m.ambulance_id} -> {m.zone_id}")
    print(f"\nUnmet demand: {unmet_demand(state, plan)}")
    print(f"Verification: {'PASSED' if result.passed else 'FAILED'}")
    for v in result.violations:
        print(f"  [{v.severity}] {v.code}: {v.message}")


if __name__ == "__main__":
    main()
