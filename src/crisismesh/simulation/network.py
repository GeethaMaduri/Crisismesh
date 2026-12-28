"""Convert an OSMnx road graph into a CrisisMesh DisasterState.

This module does not import osmnx, so it can be tested with any NetworkX
graph whose nodes carry ``x`` (longitude) and ``y`` (latitude) and whose edges
carry ``travel_time`` in seconds (what ``ox.add_edge_travel_times`` produces).
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

from crisismesh.optimisation.routing import build_graph, route_matrix
from crisismesh.state import (
    Ambulance,
    DisasterState,
    Road,
    RoadStatus,
    Shelter,
    Zone,
)


def nearest_node(G: nx.Graph, lat: float, lon: float) -> Any:
    """Graph node closest to a latitude/longitude (equirectangular approximation,
    accurate enough at city scale)."""
    k = math.cos(math.radians(lat))
    best, best_d = None, math.inf
    for node, data in G.nodes(data=True):
        dy = data["y"] - lat
        dx = (data["x"] - lon) * k
        d = dx * dx + dy * dy
        if d < best_d:
            best, best_d = node, d
    if best is None:
        raise ValueError("graph has no nodes")
    return best


def _largest_component(G: nx.Graph) -> nx.Graph:
    undirected = G.to_undirected(as_view=True)
    biggest = max(nx.connected_components(undirected), key=len)
    return G.subgraph(biggest)


def graph_to_roads(G: nx.Graph) -> list[Road]:
    """One undirected Road per node pair, keeping the fastest direction.
    Travel time is converted from seconds to minutes."""
    best: dict[frozenset, tuple[str, str, float]] = {}
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        seconds = data.get("travel_time")
        if seconds is None:
            raise ValueError(
                "edge has no travel_time; call ox.add_edge_speeds and "
                "ox.add_edge_travel_times before converting"
            )
        minutes = max(float(seconds) / 60.0, 0.01)
        key = frozenset((u, v))
        if key not in best or minutes < best[key][2]:
            best[key] = (str(u), str(v), minutes)
    return [Road(u=u, v=v, travel_time=t) for u, v, t in best.values()]


def graph_to_state(
    G: nx.Graph, config: dict, name: str = "scenario_a_clean", seed: int = 0
) -> DisasterState:
    """Build a DisasterState from a road graph and a config dict
    (see data/chennai_config.json for the format)."""
    G = _largest_component(G)
    roads = graph_to_roads(G)

    def snap(item: dict) -> str:
        return str(nearest_node(G, item["lat"], item["lon"]))

    zones = [
        Zone(id=z["id"], name=z["name"], node=snap(z), evacuees=z["evacuees"])
        for z in config["zones"]
    ]
    shelters = [
        Shelter(id=s["id"], name=s["name"], node=snap(s), capacity=s["capacity"])
        for s in config["shelters"]
    ]
    ambulances: list[Ambulance] = []
    for depot in config["depots"]:
        node = snap(depot)
        for _ in range(depot["ambulances"]):
            ambulances.append(Ambulance(id=f"A{len(ambulances) + 1}", depot_node=node))

    nodes = sorted({n for r in roads for n in (r.u, r.v)})
    return DisasterState(
        name=name,
        seed=seed,
        nodes=nodes,
        roads=roads,
        zones=zones,
        shelters=shelters,
        ambulances=ambulances,
    )


def _every_zone_reaches_a_shelter(state: DisasterState, blocked: set[frozenset]) -> bool:
    g = build_graph(state)
    g.remove_edges_from([tuple(k) for k in blocked if g.has_edge(*tuple(k))])
    for zone in state.zones:
        if not any(
            zone.node in g and s.node in g and nx.has_path(g, zone.node, s.node)
            for s in state.shelters
        ):
            return False
    return True


def pick_blocked_roads(
    state: DisasterState, n: int = 2, seed: int = 0, top_k: int = 400, spread: bool = True
) -> list[frozenset]:
    """Choose n roads to block that matter (they sit on zone-to-shelter best
    routes) while leaving every zone able to reach some shelter.

    With spread=True (default) each blocked road is chosen by first picking a
    zone (zones take turns in a seed-dependent order), then a road on that
    zone's best routes. Zones with long routes therefore do not dominate the
    choice. With spread=False the old behaviour is kept: random among the
    top_k roads used by the most routes.
    Deterministic for a given seed. Call this on a state with nothing blocked."""
    rng = random.Random(seed)
    routes = route_matrix(state)
    chosen: list[frozenset] = []

    if not spread:
        usage: Counter[frozenset] = Counter()
        for route in routes.values():
            for a, b in zip(route.path, route.path[1:]):
                usage[frozenset((a, b))] += 1
        candidates = [k for k, _ in usage.most_common(top_k)]
        rng.shuffle(candidates)
        for key in candidates:
            if len(chosen) == n:
                break
            if _every_zone_reaches_a_shelter(state, set(chosen) | {key}):
                chosen.append(key)
        return chosen

    zone_edges: dict[str, list[frozenset]] = defaultdict(list)
    for (zone_id, _), route in sorted(routes.items()):
        for a, b in zip(route.path, route.path[1:]):
            key = frozenset((a, b))
            if key not in zone_edges[zone_id]:
                zone_edges[zone_id].append(key)
    zone_order = sorted(zone_edges)
    rng.shuffle(zone_order)
    for edges in zone_edges.values():
        edges.sort(key=lambda k: sorted(k))  # stable base order, then seeded shuffle
        rng.shuffle(edges)

    turn = 0
    while len(chosen) < n and turn < n + len(zone_order):
        zone_id = zone_order[turn % len(zone_order)] if zone_order else None
        turn += 1
        if zone_id is None:
            break
        for key in zone_edges[zone_id]:
            if key not in chosen and _every_zone_reaches_a_shelter(state, set(chosen) | {key}):
                chosen.append(key)
                break
    return chosen


def apply_blocked(state: DisasterState, keys: list[frozenset]) -> DisasterState:
    new = state.model_copy(deep=True)
    wanted = set(keys)
    for road in new.roads:
        if road.key in wanted:
            road.status = RoadStatus.BLOCKED
    return new


def save_state(state: DisasterState, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(state.model_dump_json(indent=1), encoding="utf-8")


def load_state(path: str | Path) -> DisasterState:
    return DisasterState.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
