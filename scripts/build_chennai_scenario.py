"""Turn the saved OSM graph into Chennai Scenario A, plan it, verify it, save it.

Run from the repo root after fetch_chennai_graph.py:

    python scripts/build_chennai_scenario.py

Output: data/processed/chennai_scenario_a.json
"""

import argparse
import json
from pathlib import Path

import osmnx as ox

from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.constraints import unmet_demand, verify_plan
from crisismesh.simulation.network import (
    apply_blocked,
    graph_to_state,
    pick_blocked_roads,
    save_state,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="data/chennai_config.json")
    p.add_argument("--graph", default="data/raw/chennai_drive.graphml")
    p.add_argument("--out", default="data/processed/chennai_scenario_a.json")
    p.add_argument("--blocked", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    G = ox.load_graphml(args.graph)
    print(f"Loaded graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    open_state = graph_to_state(G, cfg, name="chennai_scenario_a_clean", seed=args.seed)
    blocked = pick_blocked_roads(open_state, n=args.blocked, seed=args.seed)
    state = apply_blocked(open_state, blocked)
    print(f"Roads: {len(state.roads)}; blocked {len(blocked)}: "
          f"{[tuple(sorted(k)) for k in blocked]}")

    plan = make_plan(state)
    result = verify_plan(state, plan)
    print(f"\nAllocations ({len(plan.allocations)}):")
    for a in plan.allocations:
        route = next(r for r in plan.routes if (r.zone_id, r.shelter_id) == (a.zone_id, a.shelter_id))
        print(f"  {a.zone_id:13s} -> {a.shelter_id}: {a.evacuees:4d} people, "
              f"{route.travel_time:5.1f} min, {len(route.path)} nodes")
    print(f"Unmet demand: {unmet_demand(state, plan)}")
    print(f"Verification: {'PASSED' if result.passed else 'FAILED'}")
    for v in result.violations:
        print(f"  [{v.severity}] {v.code}: {v.message}")

    save_state(state, args.out)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
