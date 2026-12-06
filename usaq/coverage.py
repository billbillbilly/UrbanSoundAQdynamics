"""Step 2: enumerate every Mapillary image inside each city boundary, captured 2014-2024 (local time).

Uses the coverage vector tiles (mly1_public, layer "image", zoom 14), which list every public image with
id, captured_at, is_pano, sequence_id, creator_id, organization_id, compass_angle and quality_score. This avoids
the 2,000-result / 0.01 deg^2 limits of the search API. Tiles are cached on disk (data/cache/tiles), so reruns and
overlapping cities cost no requests. Tile quota: 50,000 requests per day per app.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .common import mapillary_token, paths, read_boundary, session

TILE_URL = "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}"


class TileError(RuntimeError):
    pass


def tiles_for(geom, z):
    import mercantile
    from shapely.geometry import box
    from shapely.prepared import prep
    pg = prep(geom)
    w, s, e, n = geom.bounds
    return [t for t in mercantile.tiles(w, s, e, n, z)
            if pg.intersects(box(*mercantile.bounds(t)))]


def fetch_tile(sess, token, t, cache_dir):
    p = cache_dir / str(t.z) / str(t.x) / f"{t.y}.mvt"
    if p.exists():
        return p.read_bytes()
    p.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        r = sess.get(TILE_URL.format(z=t.z, x=t.x, y=t.y), params={"access_token": token}, timeout=60)
        ctype = r.headers.get("content-type", "").lower()
        if r.status_code in (204, 404):
            data = b""
            break
        if r.status_code == 200 and "html" not in ctype and "json" not in ctype:
            data = r.content
            break
        # rate limit can come back as 200 + HTML/JSON body (Mapillary forum); auth errors are JSON 4xx
        msg = r.text[:300].replace("\n", " ")
        if r.status_code in (401, 403):
            raise TileError(f"tile {t}: HTTP {r.status_code} {msg} (check MAPILLARY_TOKEN)")
        time.sleep(10 * (attempt + 1))
    else:
        raise TileError(f"tile {t}: no valid tile after retries (last HTTP {r.status_code}: {msg}). "
                        "Possibly the 50,000/day tile quota; rerun later, cached tiles are kept.")
    tmp = p.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(p)
    return data


def decode_tile(data, t):
    """Image points of one tile -> list of dicts with lon/lat and tile properties."""
    if not data:
        return []
    import mapbox_vector_tile
    import mercantile
    try:
        layers = mapbox_vector_tile.decode(data, default_options={"y_coord_down": True})
    except TypeError:                                   # mapbox-vector-tile < 2.0
        layers = mapbox_vector_tile.decode(data, y_coord_down=True)
    lyr = layers.get("image")
    if not lyr:
        return []
    ext = float(lyr.get("extent", 4096))
    b = mercantile.xy_bounds(t)
    out = []
    for f in lyr["features"]:
        g = f["geometry"]
        typ, coords = (g["type"], g["coordinates"]) if isinstance(g, dict) else ("Point", g)
        pts = [coords] if typ == "Point" else coords
        p = f.get("properties", {})
        for x, y in pts:
            lon, lat = mercantile.lnglat(b.left + x / ext * (b.right - b.left), b.top - y / ext * (b.top - b.bottom))
            out.append({
                "id": str(p.get("id", f.get("id"))), "lon": lon, "lat": lat,
                "captured_at_ms": p.get("captured_at"), "is_pano": bool(p.get("is_pano", False)),
                "sequence_id": p.get("sequence_id"), "creator_id": p.get("creator_id"),
                "organization_id": p.get("organization_id"), "compass_angle": p.get("compass_angle"),
                "quality_score": p.get("quality_score"),
            })
    return out


def add_time(df, tz, years):
    ts = pd.to_datetime(pd.to_numeric(df.captured_at_ms, errors="coerce"), unit="ms", utc=True).dt.tz_convert(tz)
    df = df.assign(local_time=ts.dt.strftime("%Y-%m-%dT%H:%M:%S"), year=ts.dt.year, month=ts.dt.month,
                   local_hour=ts.dt.hour + ts.dt.minute / 60.0)
    return df[df.year.between(years[0], years[1])]


def run(cfg, cities, force=False):
    import shapely
    P = paths(cfg)
    token = mapillary_token(cfg)
    m = cfg["mapillary"]
    z = int(m.get("tile_zoom", 14))
    sess = session()
    for slug in cities:
        out = P.points / f"{slug}.parquet"
        if out.exists() and not force:
            print(f"[{slug}] points exist: {out} (use --force to rebuild)")
            continue
        geom = read_boundary(cfg, slug)
        tz = cfg["cities"][slug]["timezone"]
        tiles = tiles_for(geom, z)
        print(f"[{slug}] {len(tiles)} z{z} tiles intersect the boundary")
        frames, done, t0 = [], 0, time.time()
        with ThreadPoolExecutor(int(m.get("tile_workers", 8))) as ex:
            futs = {ex.submit(fetch_tile, sess, token, t, P.tile_cache): t for t in tiles}
            for fu in as_completed(futs):
                t = futs[fu]
                rows = decode_tile(fu.result(), t)
                done += 1
                if rows:
                    d = pd.DataFrame(rows)
                    d = d[shapely.contains_xy(geom, d.lon.to_numpy(), d.lat.to_numpy())]
                    if len(d):
                        frames.append(add_time(d, tz, cfg["years"]))
                if done % 100 == 0:
                    print(f"  {done}/{len(tiles)} tiles, {time.time() - t0:.0f}s", flush=True)
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["id"])
        df = df.drop_duplicates("id").reset_index(drop=True)
        for c in ("sequence_id", "creator_id", "organization_id"):
            if c in df:
                df[c] = df[c].astype("string")
        df.to_parquet(out, index=False)
        if len(df):
            by = df.groupby("year").agg(images=("id", "size"), panos=("is_pano", "sum"),
                                        sequences=("sequence_id", "nunique"), creators=("creator_id", "nunique"))
            by.to_csv(P.points / f"{slug}_by_year.csv")
            print(f"[{slug}] {len(df):,} images in boundary {cfg['years'][0]}-{cfg['years'][1]} -> {out}\n{by.to_string()}")
        else:
            print(f"[{slug}] no images found")
