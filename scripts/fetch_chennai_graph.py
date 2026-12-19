"""Download the Chennai drivable road network from OpenStreetMap and save it.

Run from the repo root, on a machine with internet access:

    python scripts/fetch_chennai_graph.py

Output: data/raw/chennai_drive.graphml (never edit this file by hand).
"""

import argparse
import json
from pathlib import Path

import osmnx as ox


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="data/chennai_config.json")
    p.add_argument("--out", default="data/raw/chennai_drive.graphml")
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    center = tuple(cfg["center"])
    print(f"Downloading drive network within {cfg['dist_m']} m of {center} ...")
    G = ox.graph_from_point(center, dist=cfg["dist_m"], network_type="drive")
    G = ox.truncate.largest_component(G, strongly=True)

    # osmnx 2.x moved these into ox.routing; older versions have them at top level
    routing = getattr(ox, "routing", ox)
    G = routing.add_edge_speeds(G)
    G = routing.add_edge_travel_times(G)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, args.out)
    print(f"Saved {args.out}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


if __name__ == "__main__":
    main()
