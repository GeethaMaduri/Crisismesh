"""List real OSM places near each zone, largest buildings first, so you can pick
real shelters and ambulance depots.

    python scripts/list_candidates.py > data/candidates.txt

Then open data/candidates.txt. Shelters: big schools, colleges, community
centres. Depots: hospitals. Copy the lat/lon you choose into
data/chennai_config.json. Footprint area is a rough size hint, not a capacity.
"""

import argparse
import json
from pathlib import Path

SHELTER_TYPES = ["school", "college", "university", "community_centre"]
DEPOT_TYPES = ["hospital"]


def rank(gdf, amenities, top=8, min_area=0.0):
    """Named features of the given amenity types, largest footprint first.
    Returns a list of (amenity, name, lat, lon, area_m2)."""
    if gdf is None or len(gdf) == 0 or "amenity" not in gdf:
        return []
    gdf = gdf[gdf["amenity"].isin(amenities)]
    if "name" in gdf:
        gdf = gdf[gdf["name"].notna()]
    if len(gdf) == 0:
        return []
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if len(gdf) == 0:
        return []
    gdf["area_m2"] = gdf.geometry.to_crs(gdf.estimate_utm_crs()).area
    gdf = gdf[gdf["area_m2"] >= min_area].sort_values("area_m2", ascending=False).head(top)
    centroids = gdf.geometry.to_crs(gdf.estimate_utm_crs()).centroid.to_crs(gdf.crs)
    return [
        (row["amenity"], str(row["name"])[:42], c.y, c.x, row["area_m2"])
        for (_, row), c in zip(gdf.iterrows(), centroids)
    ]


def print_block(title, rows):
    print(f"  {title}")
    if not rows:
        print("    (none found)")
    for amenity, name, lat, lon, area in rows:
        print(f"    {amenity:16s} {name:42s} {lat:.5f}, {lon:.5f}  ~{area:,.0f} m2")


def main() -> None:
    import osmnx as ox

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="data/chennai_config.json")
    p.add_argument("--radius", type=int, default=3000)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    fetch = getattr(ox, "features_from_point", None) or ox.geometries_from_point
    tags = {"amenity": SHELTER_TYPES + DEPOT_TYPES}
    for z in cfg["zones"]:
        print(f"\n=== {z['name']} (within {args.radius} m of {z['lat']}, {z['lon']}) ===")
        gdf = fetch((z["lat"], z["lon"]), tags=tags, dist=args.radius)
        print_block("Shelter candidates (largest first)", rank(gdf, SHELTER_TYPES, 8, 1500))
        print_block("Hospitals (depot candidates)", rank(gdf, DEPOT_TYPES, 5, 500))


if __name__ == "__main__":
    main()