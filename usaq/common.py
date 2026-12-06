"""Shared helpers: config, paths, city selection, HTTP session, Mapillary token."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
AQ = ["pleasant", "eventful", "chaotic", "vibrant", "uneventful", "calm", "annoying", "monotonous"]


def resolve(p, base: Path = ROOT) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else base / p


def load_config(path=None) -> dict:
    path = resolve(path) if path else ROOT / "config" / "pipeline.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cities = json.loads((ROOT / "config" / "cities.json").read_text(encoding="utf-8"))["cities"]
    cfg["cities"] = {c["slug"]: c for c in cities}
    cfg["data_root"] = resolve(cfg.get("data_root", "data"))
    return cfg


def select_cities(cfg: dict, names) -> list[str]:
    if not names or list(names) == ["all"]:
        return list(cfg["cities"])
    unknown = [n for n in names if n not in cfg["cities"]]
    if unknown:
        raise SystemExit(f"Unknown city slug(s) {unknown}; choose from {list(cfg['cities'])}")
    return list(names)


def paths(cfg: dict) -> SimpleNamespace:
    d = cfg["data_root"]
    ns = SimpleNamespace(
        root=d,
        boundaries=d / "boundaries",
        census_cache=d / "cache" / "census",
        tile_cache=d / "cache" / "tiles",
        points=d / "points",
        samples=d / "samples",
        images=d / "images",
        images_rejected=d / "images_rejected",
        images_pano=d / "images_pano",
        images_unused=d / "images_unused",
        logs=d / "logs",
        filters=d / "filters",
        predictions=d / "predictions",
        summary=d / "summary",
    )
    for v in vars(ns).values():
        v.mkdir(parents=True, exist_ok=True)
    return ns


def session(retries: int = 5):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    retry = Retry(total=retries, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32))
    s.headers["User-Agent"] = "UrbanSoundAQdynamics/1.0 (research)"
    return s


def mapillary_token(cfg: dict) -> str:
    m = cfg["mapillary"]
    tok = os.environ.get(m.get("token_env", "MAPILLARY_TOKEN"), "").strip()
    if not tok and m.get("token_file"):
        f = resolve(m["token_file"])
        if f.exists():
            tok = f.read_text(encoding="utf-8").strip()
    if not tok.startswith("MLY|"):
        raise SystemExit("No Mapillary client token found. Set the MAPILLARY_TOKEN environment variable "
                         "(or put the token in config/mapillary_token.txt). It looks like MLY|<app id>|<secret>.")
    return tok


def read_boundary(cfg: dict, slug: str):
    import geopandas as gpd
    f = paths(cfg).boundaries / f"{slug}.geojson"
    if not f.exists():
        raise SystemExit(f"Missing boundary {f}; run the 'boundaries' step first.")
    g = gpd.read_file(f).to_crs(4326)
    return g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union


def utm_crs(geom):
    """Local UTM CRS (EPSG) for a lon/lat geometry, used for metric grid cells and areas."""
    from pyproj import CRS
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_utm_crs_info
    w, s, e, n = geom.bounds
    info = query_utm_crs_info(datum_name="WGS 84", area_of_interest=AreaOfInterest(w, s, e, n))
    return CRS.from_epsg(info[0].code)


PANO_YAWS = (0, 90, 180, 270)


def is_pano_type(cfg: dict, camera_type) -> bool:
    types = cfg["mapillary"].get("panorama_camera_types", ["spherical", "equirectangular"])
    return str(camera_type).lower() in {t.lower() for t in types}


def pano_view_names(image_id: str) -> list[str]:
    """File names of the 4 perspective views cut from one panorama (same naming as ViewingSoundPAQ make_views)."""
    return [f"{image_id}_yaw{yaw:03d}.jpg" for yaw in PANO_YAWS]
