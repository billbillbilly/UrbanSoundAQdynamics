"""Step 3: drop images located inside building footprints (Overture Maps buildings), before sampling.

A Mapillary image whose position falls inside a building polygon was taken indoors, or its position is off; either way
it is not a view of the street at that point. Same rule as spatial_temporal_AQ/drop_indoor_points.py for the Flickr
photos: point-in-polygon against Overture buildings (read from S3 with DuckDB; the join itself with geopandas).

Per city:
  1. buildings in the boundary's bounding box -> data/cache/buildings/<city>.parquet (WKB + bbox), read once from the
     Overture S3 release (anonymous access); the release used is recorded in <city>.json, so reruns use the same one.
  2. a geopandas spatial join (point within polygon, STRtree index) of data/points/<city>.parquet with those buildings
     -> data/points/<city>_outdoor.parquet (input of 'sample') and data/points/<city>_indoor_ids.csv.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from .common import paths, read_boundary

S3 = "s3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*"


def _conn(tmp_dir, memory_limit):
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    try:                                   # keep Overture's geometry as raw WKB bytes (no spatial extension needed)
        con.execute("SET enable_geoparquet_conversion = false;")
    except Exception:
        pass
    con.execute("CREATE OR REPLACE SECRET overture_anon (TYPE s3, REGION 'us-west-2', URL_STYLE 'vhost');")
    con.execute(f"SET temp_directory = '{tmp_dir.as_posix()}';")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    return con


def _release(con, release):
    if release != "latest":
        return release
    row = con.execute("SELECT latest FROM 'https://stac.overturemaps.org/catalog.json'").fetchone()
    if not row:
        raise SystemExit("Could not resolve the latest Overture release; set buildings_filter.release.")
    return row[0]


def fetch_buildings(con, cfg, slug, cache_dir):
    """Overture buildings in the city's bounding box -> local parquet (wkb, xmin, ymin, xmax, ymax)."""
    out, meta = cache_dir / f"{slug}.parquet", cache_dir / f"{slug}.json"
    if out.exists() and meta.exists():
        return out, json.loads(meta.read_text(encoding="utf-8"))
    release = _release(con, cfg["buildings_filter"].get("release", "latest"))
    lon0, lat0, lon1, lat1 = read_boundary(cfg, slug).bounds
    pad = 0.002
    lon0, lat0, lon1, lat1 = lon0 - pad, lat0 - pad, lon1 + pad, lat1 + pad
    print(f"[{slug}] Overture {release}: buildings in lon [{lon0:.3f}, {lon1:.3f}] lat [{lat0:.3f}, {lat1:.3f}]", flush=True)
    t0 = time.time()
    tmp = out.with_suffix(".part")
    con.execute(f"""
        COPY (SELECT geometry AS wkb, bbox.xmin AS xmin, bbox.ymin AS ymin, bbox.xmax AS xmax, bbox.ymax AS ymax
              FROM read_parquet('{S3.format(release=release)}', hive_partitioning = true)
              WHERE bbox.xmin <= {lon1} AND bbox.xmax >= {lon0} AND bbox.ymin <= {lat1} AND bbox.ymax >= {lat0})
        TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    tmp.replace(out)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out.as_posix()}')").fetchone()[0]
    info = {"release": release, "bbox": [lon0, lat0, lon1, lat1], "buildings": int(n),
            "fetched": time.strftime("%Y-%m-%dT%H:%M:%S")}
    meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[{slug}] {n:,} buildings saved in {time.time() - t0:.0f} s -> {out}")
    return out, info


def indoor_ids(df, buildings):
    """Ids of the points (df: id, lon, lat) that fall inside at least one building polygon."""
    import geopandas as gpd
    import shapely
    b = pd.read_parquet(buildings, columns=["wkb"])
    geom = shapely.from_wkb(b.wkb.map(bytes).to_numpy(), on_invalid="ignore")
    bld = gpd.GeoDataFrame(geometry=geom[~shapely.is_missing(geom)], crs=4326)
    bld = bld[bld.geom_type.isin(["Polygon", "MultiPolygon"])]
    pts = gpd.GeoDataFrame({"id": df.id.astype(str).to_numpy()}, geometry=gpd.points_from_xy(df.lon, df.lat), crs=4326)
    hit = gpd.sjoin(pts, bld, how="inner", predicate="within")
    return set(hit.id)


def run(cfg, cities, force=False):
    P = paths(cfg)
    f = cfg.get("buildings_filter", {})
    cache_dir = P.root / "cache" / "buildings"
    tmp_dir = P.root / "cache" / "duckdb_tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = None
    for slug in cities:
        src = P.points / f"{slug}.parquet"
        out = P.points / f"{slug}_outdoor.parquet"
        if not src.exists():
            raise SystemExit(f"Missing {src}; run the 'enumerate' step first.")
        if out.exists() and not force and out.stat().st_mtime >= src.stat().st_mtime:
            print(f"[{slug}] outdoor points exist: {out} (use --force to redo)")
            continue
        con = con or _conn(tmp_dir, f.get("memory_limit", "4GB"))
        bfile, info = fetch_buildings(con, cfg, slug, cache_dir)
        df = pd.read_parquet(src)
        t0 = time.time()
        inside = indoor_ids(df, bfile)
        mask = df.id.astype(str).isin(inside)
        df[~mask].to_parquet(out, index=False)
        pd.DataFrame({"id": df.id[mask].astype(str)}).to_csv(P.points / f"{slug}_indoor_ids.csv", index=False)
        by = df.assign(inside=mask).groupby("year").inside.agg(images="size", inside="sum")
        by["inside_share"] = (by.inside / by.images).round(3)
        by.to_csv(P.points / f"{slug}_indoor_by_year.csv")
        print(f"[{slug}] {int(mask.sum()):,} of {len(df):,} images inside buildings ({mask.mean():.1%}; Overture "
              f"{info['release']}, {time.time() - t0:.0f} s) -> {out}\n{by.to_string()}")
    if con is not None:
        con.close()
