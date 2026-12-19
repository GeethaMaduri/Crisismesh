"""Scenario generators.

Scenario A is a small, hand-built network whose zone names are Chennai
areas that flood often. Road travel times, populations and capacities are
ILLUSTRATIVE PLACEHOLDERS so the pipeline runs offline. In Week 1, replace
the network with a graph clipped from OpenStreetMap (see README) and keep
the same DisasterState schema.
"""

from __future__ import annotations

from crisismesh.state import (
    Ambulance,
    DisasterState,
    Road,
    RoadStatus,
    Shelter,
    Zone,
)

# (u, v, travel_time_minutes)
_ROADS: list[tuple[str, str, float]] = [
    ("Z_velachery", "J_guindy", 12),
    ("Z_velachery", "J_perungudi", 10),
    ("Z_velachery", "Z_pallikaranai", 8),
    ("Z_pallikaranai", "J_perungudi", 9),
    ("Z_pallikaranai", "J_chromepet", 20),
    ("Z_adyar", "J_saidapet", 8),
    ("Z_adyar", "J_guindy", 14),
    ("Z_tambaram", "J_chromepet", 10),
    ("Z_mudichur", "Z_tambaram", 12),
    ("Z_mudichur", "J_chromepet", 15),
    ("J_chromepet", "J_guindy", 18),
    ("J_guindy", "J_saidapet", 6),
    ("J_guindy", "S1", 3),
    ("J_saidapet", "S2", 3),
    ("J_perungudi", "S3", 4),
    ("D1", "J_guindy", 7),
    ("D1", "J_saidapet", 5),
    ("D2", "J_perungudi", 8),
    ("D2", "J_chromepet", 14),
]

# Roads that are blocked in Scenario A.
_BLOCKED_A = {
    frozenset(("Z_velachery", "J_guindy")),
    frozenset(("Z_mudichur", "J_chromepet")),
}


def make_scenario_a(seed: int = 0) -> DisasterState:
    """Clean-information control scenario: 5 zones, 3 shelters, 8 ambulances,
    2 blocked roads. Fully deterministic."""
    roads = [
        Road(
            u=u,
            v=v,
            travel_time=t,
            status=RoadStatus.BLOCKED if frozenset((u, v)) in _BLOCKED_A else RoadStatus.OPEN,
        )
        for u, v, t in _ROADS
    ]
    zones = [
        Zone(id="velachery", name="Velachery", node="Z_velachery", evacuees=350),
        Zone(id="pallikaranai", name="Pallikaranai", node="Z_pallikaranai", evacuees=300),
        Zone(id="adyar", name="Adyar", node="Z_adyar", evacuees=150),
        Zone(id="tambaram", name="Tambaram", node="Z_tambaram", evacuees=200),
        Zone(id="mudichur", name="Mudichur", node="Z_mudichur", evacuees=250),
    ]
    shelters = [
        Shelter(id="S1", name="Shelter 1", node="S1", capacity=450),
        Shelter(id="S2", name="Shelter 2", node="S2", capacity=350),
        Shelter(id="S3", name="Shelter 3", node="S3", capacity=500),
    ]
    ambulances = [Ambulance(id=f"A{i}", depot_node="D1") for i in range(1, 5)] + [
        Ambulance(id=f"A{i}", depot_node="D2") for i in range(5, 9)
    ]
    nodes = sorted({n for u, v, _ in _ROADS for n in (u, v)})
    return DisasterState(
        name="scenario_a_clean",
        seed=seed,
        nodes=nodes,
        roads=roads,
        zones=zones,
        shelters=shelters,
        ambulances=ambulances,
    )
