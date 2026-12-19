"""List real OSM places near each zone (schools, colleges, community centres,
hospitals) so you can pick real shelter and hospital locations.

    python scripts/list_candidates.py --radius 2500

Copy the lat/lon you choose into data/chennai_config.json.
"""

import argparse
import json
from pathlib import Path

import osmnx as ox

TAGS = {"amenity": ["school", "college", "community_centre", "hospital"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="data/chennai_config.json")
    p.add_argument("--radius", type=int, default=2500)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    fetch = getattr(ox, "features_from_point", None) or ox.geometries_from_point
    for z in cfg["zones"]:
        print(f"\n=== {z['name']} (within {args.radius} m) ===")
        gdf = fetch((z["lat"], z["lon"]), tags=TAGS, dist=args.radius)
        gdf = gdf[gdf.get("name").notna()] if "name" in gdf else gdf
        for _, row in gdf.head(15).iterrows():
            c = row.geometry.centroid
            print(f"  {row.get('amenity','?'):17s} {str(row.get('name'))[:45]:45s} "
                  f"{c.y:.5f}, {c.x:.5f}")


if __name__ == "__main__":
    main()
