"""Test the OSM converter on a synthetic graph shaped like OSMnx output."""

import networkx as nx

from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.constraints import verify_plan
from crisismesh.simulation.network import (
    apply_blocked,
    graph_to_state,
    load_state,
    nearest_node,
    pick_blocked_roads,
    save_state,
)
from crisismesh.state import RoadStatus


def synthetic_osm_graph(n: int = 12) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    for i in range(n):
        for j in range(n):
            G.add_node(i * n + j, y=12.90 + 0.01 * i, x=80.05 + 0.01 * j)
    for i in range(n):
        for j in range(n):
            u = i * n + j
            for di, dj in ((0, 1), (1, 0)):
                if i + di < n and j + dj < n:
                    v = (i + di) * n + (j + dj)
                    G.add_edge(u, v, travel_time=90.0)
                    G.add_edge(v, u, travel_time=120.0)  # slower direction
    return G


CONFIG = {
    "zones": [
        {"id": "z1", "name": "Z1", "lat": 12.91, "lon": 80.06, "evacuees": 100},
        {"id": "z2", "name": "Z2", "lat": 12.95, "lon": 80.10, "evacuees": 120},
        {"id": "z3", "name": "Z3", "lat": 12.99, "lon": 80.14, "evacuees": 80},
    ],
    "shelters": [
        {"id": "S1", "name": "S1", "lat": 12.93, "lon": 80.12, "capacity": 150},
        {"id": "S2", "name": "S2", "lat": 12.98, "lon": 80.08, "capacity": 150},
    ],
    "depots": [{"id": "D1", "lat": 12.92, "lon": 80.09, "ambulances": 3}],
}


def test_nearest_node_snaps_to_closest():
    G = synthetic_osm_graph()
    assert nearest_node(G, 12.901, 80.051) == 0


def test_converter_builds_valid_state():
    state = graph_to_state(synthetic_osm_graph(), CONFIG)
    assert len(state.zones) == 3 and len(state.shelters) == 2
    assert len(state.ambulances) == 3
    # fastest direction kept: 90 s = 1.5 min
    assert min(r.travel_time for r in state.roads) == 1.5
    assert all(r.status == RoadStatus.OPEN for r in state.roads)


def test_blocked_roads_are_deterministic_and_keep_zones_reachable():
    state = graph_to_state(synthetic_osm_graph(), CONFIG)
    a = pick_blocked_roads(state, n=2, seed=3)
    b = pick_blocked_roads(state, n=2, seed=3)
    assert a == b and len(a) == 2
    blocked = apply_blocked(state, a)
    assert sum(r.status == RoadStatus.BLOCKED for r in blocked.roads) == 2
    plan = make_plan(blocked)
    assert verify_plan(blocked, plan).passed
    assert sum(x.evacuees for x in plan.allocations) == 300


def test_state_json_round_trip(tmp_path):
    state = graph_to_state(synthetic_osm_graph(), CONFIG)
    save_state(state, tmp_path / "s.json")
    assert load_state(tmp_path / "s.json") == state
