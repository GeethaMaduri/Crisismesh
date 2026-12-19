"""Safe-path routing on the road graph (Dijkstra and A*)."""

from __future__ import annotations

from collections.abc import Callable

import networkx as nx

from crisismesh.state import DisasterState, RoadStatus, Route


def build_graph(state: DisasterState, include_blocked: bool = False) -> nx.Graph:
    """Road graph weighted by travel time. Blocked roads are left out unless
    include_blocked is True."""
    g = nx.Graph()
    g.add_nodes_from(state.nodes)
    for road in state.roads:
        if road.status == RoadStatus.BLOCKED and not include_blocked:
            continue
        g.add_edge(road.u, road.v, weight=road.travel_time)
    return g


def dijkstra_route(g: nx.Graph, source: str, target: str) -> tuple[list[str], float] | None:
    try:
        path = nx.dijkstra_path(g, source, target, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    return path, float(nx.path_weight(g, path, "weight"))


def astar_route(
    g: nx.Graph,
    source: str,
    target: str,
    heuristic: Callable[[str, str], float] | None = None,
) -> tuple[list[str], float] | None:
    """A* with an optional heuristic (for example straight-line distance
    converted to minutes). With no heuristic it behaves like Dijkstra."""
    try:
        path = nx.astar_path(g, source, target, heuristic=heuristic, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    return path, float(nx.path_weight(g, path, "weight"))


def route_matrix(state: DisasterState) -> dict[tuple[str, str], Route]:
    """Best safe route from every zone to every reachable shelter."""
    g = build_graph(state)
    routes: dict[tuple[str, str], Route] = {}
    for zone in state.zones:
        for shelter in state.shelters:
            found = dijkstra_route(g, zone.node, shelter.node)
            if found is None:
                continue
            path, cost = found
            routes[(zone.id, shelter.id)] = Route(
                zone_id=zone.id, shelter_id=shelter.id, path=path, travel_time=cost
            )
    return routes
