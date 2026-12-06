"""Step 1: city boundaries from US Census cartographic boundary files (shoreline-clipped, one vintage for all years).

Also writes a land outline, data/boundaries/<city>_land.geojson: the boundary minus the Census TIGER area-water
polygons (rivers, harbours, lakes, ponds) of every county it touches. The cartographic files are generalized and can
include wide rivers and harbours (Manhattan: 82 km2 with water, about 59 km2 of land), so maps and the photo clip in
the 'plot' step use the land outline.
"""
from __future__ import annotations

import json

from .common import paths, session, utm_crs

CB_URL = "https://www2.census.gov/geo/tiger/GENZ{v}/shp/cb_{v}_{scope}_{layer}_500k.zip"
WATER_URL = "https://www2.census.gov/geo/tiger/TIGER{v}/AREAWATER/tl_{v}_{county}_areawater.zip"


def _download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"  downloading {url}")
    r = session().get(url, timeout=300, stream=True)
    r.raise_for_status()
    tmp = dest.with_suffix(".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    return dest


def run(cfg, cities, force=False):
    import geopandas as gpd
    P = paths(cfg)
    v = cfg["boundary_vintage"]
    for slug in cities:
        c = cfg["cities"][slug]
        out = P.boundaries / f"{slug}.geojson"
        if out.exists() and not force:
            print(f"[{slug}] boundary exists: {out}")
            continue
        scope = "us" if c["layer"] == "county" else c["state_fips"]
        url = CB_URL.format(v=v, scope=scope, layer=c["layer"])
        z = _download(url, P.census_cache / url.rsplit("/", 1)[1])
        g = gpd.read_file(z)
        row = g[g["GEOID"].astype(str) == c["geoid"]]
        if row.empty or not str(row.iloc[0]["NAME"]).startswith(c["expected_name"]):
            near = g[g["NAME"].astype(str).str.contains(c["expected_name"].split("-")[0], case=False, na=False)]
            raise SystemExit(f"[{slug}] GEOID {c['geoid']} not found or name mismatch in {z.name}. "
                             f"Candidates:\n{near[['GEOID', 'NAME']].to_string(index=False)}\nFix config/cities.json.")
        row = row.to_crs(4326)
        geom = row.geometry.union_all() if hasattr(row.geometry, "union_all") else row.geometry.unary_union
        area = gpd.GeoSeries([geom], crs=4326).to_crs(utm_crs(geom)).area.iloc[0] / 1e6
        gdf = gpd.GeoDataFrame({"slug": [slug], "name": [c["name"]], "census_name": [row.iloc[0]["NAME"]],
                                "geoid": [c["geoid"]], "source": [url], "area_km2": [round(area, 2)]},
                               geometry=[geom], crs=4326)
        gdf.to_file(out, driver="GeoJSON")
        print(f"[{slug}] {row.iloc[0]['NAME']} ({c['geoid']}): {area:,.1f} km2 -> {out}")
    for slug in cities:
        land_outline(cfg, slug, force)
    _write_index(cfg, cities)


def land_outline(cfg, slug, force=False):
    """Boundary minus TIGER area water of the counties it touches -> data/boundaries/<slug>_land.geojson."""
    import geopandas as gpd
    import pandas as pd
    P = paths(cfg)
    v = cfg["boundary_vintage"]
    src, out = P.boundaries / f"{slug}.geojson", P.boundaries / f"{slug}_land.geojson"
    if out.exists() and not force:
        print(f"[{slug}] land outline exists: {out}")
        return out
    b = gpd.read_file(src).to_crs(4326)
    geom = b.geometry.union_all()
    url = CB_URL.format(v=v, scope="us", layer="county")
    counties = gpd.read_file(_download(url, P.census_cache / url.rsplit("/", 1)[1])).to_crs(4326)
    touch = counties[counties.intersects(geom)]
    waters = []
    for fips in sorted(touch["GEOID"].astype(str)):
        wurl = WATER_URL.format(v=v, county=fips)
        w = gpd.read_file(_download(wurl, P.census_cache / wurl.rsplit("/", 1)[1])).to_crs(4326)
        waters.append(w[w.intersects(geom)])
    crs = utm_crs(geom)
    land = gpd.GeoSeries([geom], crs=4326).to_crs(crs)
    if waters:
        water = gpd.GeoSeries(pd.concat(waters, ignore_index=True).geometry, crs=4326).to_crs(crs)
        land = land.difference(water.buffer(0).union_all())
    land = land.buffer(0)
    area_all = gpd.GeoSeries([geom], crs=4326).to_crs(crs).area.iloc[0] / 1e6
    area = land.area.iloc[0] / 1e6
    gpd.GeoDataFrame({"slug": [slug], "area_km2": [round(area, 2)], "boundary_km2": [round(area_all, 2)],
                      "water_source": [WATER_URL.format(v=v, county="<county>")],
                      "counties": [",".join(sorted(touch["GEOID"].astype(str)))]},
                     geometry=land.to_crs(4326).to_numpy(), crs=4326).to_file(out, driver="GeoJSON")
    print(f"[{slug}] land outline: {area:,.1f} of {area_all:,.1f} km2 -> {out}")
    return out


def _write_index(cfg, cities):
    import geopandas as gpd
    P = paths(cfg)
    rows = []
    for slug in cities:
        f = P.boundaries / f"{slug}.geojson"
        if f.exists():
            g = gpd.read_file(f)
            rows.append({k: g.iloc[0][k] for k in ("slug", "name", "census_name", "geoid", "area_km2", "source")})
    (P.boundaries / "index.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
