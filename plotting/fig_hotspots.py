"""Hexagon Gi* with Benjamini-Hochberg FDR and input-column handling; from improved_soundscape_workflow.py
(F:/spatial_temporal_AQ/aq_analysis), only the parts paper_figures.py uses."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


STATE: dict = {
    "source": "flickr",
    "context_adjust": "hex_year",
    "hotspot_unit": "hex",
    "hotspot_min_n": 3,
    "hotspot_min_hexes": 10,
    "hotspot_rings": 1,
    "fdr": True,
    "broadcast": False,
    "hex_geoms": None,
    "ring_band": None,
    "boundary": None,
    "run": {},
}


W = None  # the original workflow module


ORIG: dict = {}


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def _apply_fdr(data: pd.DataFrame) -> pd.DataFrame:
    if not STATE["fdr"] or "gi_p" not in data.columns:
        return data
    p = data["gi_p"].to_numpy(dtype=float)
    data["gi_p_raw"] = p
    data["gi_p"] = bh_adjust(p)
    z = data["gi_z"].to_numpy(dtype=float)
    data["gi_bin"] = W.gi_bin_from_z_p(np.nan_to_num(z), np.where(np.isfinite(data["gi_p"]), data["gi_p"], 1.0))
    return data


def _positive(df, col):
    """esda's G_Local computes G* as a ratio to the sum of the values, so for variables whose sum is negative (e.g. the
    ISO coordinates, -1..1) the z-score comes out with the wrong sign. Gi* z is unchanged by adding a constant, so the
    values are shifted to be positive before the call (exactly the standardized Ord-Getis z)."""
    v = pd.to_numeric(df[col], errors="coerce")
    if v.notna().any() and v.min() <= 0:
        df = df.copy()
        df[col] = v - v.min() + 1.0
    return df


def getis_ord_gi_star_hex(gdf, value_col, distance_band_m=None, target_neighbors=8, min_features=30,
                          weights=None, neighbor_counts=None):
    src = STATE["run"].get("points_hex")
    if "hex_id" not in gdf.columns and src is not None and "hex_id" in src.columns and len(gdf) \
            and gdf.index.isin(src.index).all():
        # Several callers pass photo subsets without hex_id; recover it by row index.
        gdf = gdf.copy()
        gdf["hex_id"] = src.loc[gdf.index, "hex_id"].to_numpy()
    photo_level = (
        STATE["hotspot_unit"] == "hex"
        and STATE["hex_geoms"] is not None
        and "hex_id" in gdf.columns
        and gdf["hex_id"].duplicated().any()
    )
    if not photo_level:
        data, band = ORIG["getis_ord_gi_star"](_positive(gdf, value_col), value_col, distance_band_m,
                                                target_neighbors, min_features, weights, neighbor_counts)
        if value_col in gdf.columns:
            data[value_col] = pd.to_numeric(gdf[value_col], errors="coerce").reindex(data.index)
        return _apply_fdr(data), band

    import geopandas as gpd

    vals = pd.to_numeric(gdf[value_col], errors="coerce")
    d = pd.DataFrame({"hex_id": gdf["hex_id"].values, value_col: vals.values}, index=gdf.index)
    d = d.dropna()
    agg = d.groupby("hex_id")[value_col].agg(["mean", "size"])
    agg = agg[agg["size"] >= STATE["hotspot_min_n"]]
    agg = agg[agg.index.isin(STATE["hex_geoms"].index)]
    hexes = gpd.GeoDataFrame(
        {"hex_id": agg.index, value_col: agg["mean"].to_numpy(), "n_photos": agg["size"].to_numpy()},
        geometry=STATE["hex_geoms"].loc[agg.index].to_numpy(),
        crs=STATE["hex_geoms"].crs,
    ).reset_index(drop=True)
    band = max(float(distance_band_m or 0), STATE["ring_band"])
    data, band = ORIG["getis_ord_gi_star"](_positive(hexes, value_col), value_col, band, target_neighbors,
                                            STATE["hotspot_min_hexes"], None, None)
    data[value_col] = hexes[value_col].reindex(data.index).to_numpy()  # keep the real means
    data = _apply_fdr(data)
    if not STATE["broadcast"]:
        return data, band
    # Callers that align results with photo rows get one row per photo, carrying its hexagon's result.
    gi_cols = [c for c in ["gi_z", "gi_p", "gi_p_raw", "gi_bin", "gi_distance_band_m",
                           "gi_neighbor_count"] if c in data.columns]
    lookup = data.set_index("hex_id")[gi_cols]
    out = gdf.copy()
    for c in gi_cols:
        out[c] = out["hex_id"].map(lookup[c])
    out["gi_bin"] = out["gi_bin"].fillna(0).astype(int)
    return out, band


AQS = ["pleasant", "eventful", "chaotic", "vibrant", "uneventful", "calm", "annoying", "monotonous"]


def adapt_prediction_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept predict_photo_aq.py output (predicted_<aq>) and add ISOPls/ISOEvs if missing."""
    ren = {f"predicted_{a}": a for a in AQS if f"predicted_{a}" in df.columns and a not in df.columns}
    if ren:
        df = df.rename(columns=ren)
        print(f"  renamed predicted_<AQ> columns ({len(ren)})")
    # UrbanSoundAQdynamics data/predictions/<city>_aq.csv uses these names.
    alias = {"iso_pleasant": "ISOPls", "iso_eventful": "ISOEvs", "local_time": "datetaken", "creator_id": "owner"}
    alias = {k: v for k, v in alias.items() if k in df.columns and v not in df.columns}
    if alias:
        df = df.rename(columns=alias)
        print(f"  renamed {', '.join(f'{k}->{v}' for k, v in alias.items())}")
    if set(AQS).issubset(df.columns) and not {"ISOPls", "ISOEvs"}.issubset(df.columns):
        a = {k: pd.to_numeric(df[k], errors="coerce") for k in AQS}
        c45, scale = math.cos(math.radians(45)), 4 + math.sqrt(32)
        df["ISOPls"] = ((a["pleasant"] - a["annoying"]) + c45 * (a["calm"] - a["chaotic"])
                        + c45 * (a["vibrant"] - a["monotonous"])) / scale
        df["ISOEvs"] = ((a["eventful"] - a["uneventful"]) + c45 * (a["chaotic"] - a["calm"])
                        + c45 * (a["vibrant"] - a["monotonous"])) / scale
        print("  added ISOPls / ISOEvs (ISO/TS 12913-3)")
    return df

