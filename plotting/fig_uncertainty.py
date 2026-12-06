"""Parts of improved_soundscape_workflow.py (F:/spatial_temporal_AQ/aq_analysis) that paper_figures.py uses, cut out unchanged."""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import textwrap
from pathlib import Path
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
    "uncertainty": True,
    "error_corr": 0.0,
    "mc_draws": 200,
    "mc_seed": 0,
    "stability": 0.8,
    "require_stable": False,
    "mask_uncertain": False,
    "mask_z": 1.96,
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


Z80 = 1.2815515655446004


def sigma_col(c: str) -> str:
    return f"{c}_sigma"


def has_sigma(df, cols) -> bool:
    return STATE["uncertainty"] and all(sigma_col(c) in df.columns for c in cols)


def gi_star_z_matrix(X: np.ndarray, neighbors: list[np.ndarray]) -> np.ndarray:
    """Getis-Ord Gi* z for each row of X (draws x hexagons), binary weights incl. self."""
    n = X.shape[1]
    W = np.array([len(nb) for nb in neighbors], dtype=float)
    sums = np.stack([X[:, nb].sum(axis=1) for nb in neighbors], axis=1)
    xbar = X.mean(axis=1, keepdims=True)
    s = np.sqrt((X ** 2).mean(axis=1, keepdims=True) - xbar ** 2)
    den = s * np.sqrt((n * W - W ** 2) / (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (sums - xbar * W) / den


def gi_stability(hexes, value_col, means, noise_sd, band) -> pd.DataFrame:
    """Monte Carlo: redraw hexagon means within their prediction uncertainty and rerun Gi*."""
    from scipy.spatial import cKDTree

    c = hexes.geometry.centroid
    xy = np.column_stack([c.x.to_numpy(), c.y.to_numpy()])
    neighbors = [np.asarray(nb) for nb in cKDTree(xy).query_ball_point(xy, r=band)]
    rng = np.random.default_rng(STATE["mc_seed"])
    B = STATE["mc_draws"]
    X = means[None, :] + rng.standard_normal((B, len(means))) * noise_sd[None, :]
    Z = gi_star_z_matrix(X, neighbors)
    from scipy.special import erfc

    P = erfc(np.abs(Z) / math.sqrt(2))
    if STATE["fdr"]:
        P = np.vstack([bh_adjust(row) for row in P])
    out = pd.DataFrame(index=hexes.index)
    for level, alpha in [(1, 0.10), (2, 0.05), (3, 0.01)]:
        out[f"hot_prob_{level}"] = ((Z > 0) & (P <= alpha)).mean(axis=0)
        out[f"cold_prob_{level}"] = ((Z < 0) & (P <= alpha)).mean(axis=0)
    return out


def stable_bins(nominal: np.ndarray, stab: pd.DataFrame, threshold: float) -> np.ndarray:
    """Highest confidence level with the nominal sign that holds in >= threshold of draws."""
    out = np.zeros(len(nominal), dtype=int)
    for i, b in enumerate(np.asarray(nominal, dtype=int)):
        if b == 0:
            continue
        side = "hot" if b > 0 else "cold"
        level = 0
        for lv in (1, 2, 3):
            if lv <= abs(b) and stab[f"{side}_prob_{lv}"].iat[i] >= threshold:
                level = lv
        out[i] = level if b > 0 else -level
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
        data, band = ORIG["getis_ord_gi_star"](gdf, value_col, distance_band_m, target_neighbors,
                                                min_features, weights, neighbor_counts)
        return _apply_fdr(data), band

    import geopandas as gpd

    vals = pd.to_numeric(gdf[value_col], errors="coerce")
    d = pd.DataFrame({"hex_id": gdf["hex_id"].values, value_col: vals.values}, index=gdf.index)
    # Photo-level prediction sigma, looked up from the full photo table by row index.
    use_sigma = (
        STATE["uncertainty"] and src is not None and sigma_col(value_col) in src.columns
        and gdf.index.isin(src.index).all()
    )
    if use_sigma:
        d["s2"] = pd.to_numeric(src.loc[gdf.index, sigma_col(value_col)], errors="coerce") ** 2
        d["s"] = np.sqrt(d["s2"])
    d = d.dropna()
    agg = d.groupby("hex_id")[value_col].agg(["mean", "size"])
    if use_sigma:
        agg["s2_sum"] = d.groupby("hex_id")["s2"].sum()
        agg["s_mean"] = d.groupby("hex_id")["s"].mean()
    agg = agg[agg["size"] >= STATE["hotspot_min_n"]]
    agg = agg[agg.index.isin(STATE["hex_geoms"].index)]
    hexes = gpd.GeoDataFrame(
        {"hex_id": agg.index, value_col: agg["mean"].to_numpy(), "n_photos": agg["size"].to_numpy()},
        geometry=STATE["hex_geoms"].loc[agg.index].to_numpy(),
        crs=STATE["hex_geoms"].crs,
    ).reset_index(drop=True)
    band = max(float(distance_band_m or 0), STATE["ring_band"])
    data, band = ORIG["getis_ord_gi_star"](hexes, value_col, band, target_neighbors,
                                            STATE["hotspot_min_hexes"], None, None)
    data = _apply_fdr(data)
    if use_sigma and len(data) == len(hexes) and np.isfinite(data["gi_z"]).any():
        rho = STATE["error_corr"]
        n = agg["size"].to_numpy(float)
        noise = np.sqrt((1 - rho) * agg["s2_sum"].to_numpy() / n ** 2 + rho * agg["s_mean"].to_numpy() ** 2)
        data["mean_se_prediction"] = noise
        stab = gi_stability(hexes, value_col, agg["mean"].to_numpy(), noise, band)
        stab.index = data.index
        data = data.join(stab)
        data["gi_bin_nominal"] = data["gi_bin"].astype(int)
        if STATE["require_stable"]:
            data["gi_bin"] = stable_bins(data["gi_bin_nominal"].to_numpy(), stab, STATE["stability"])
    if not STATE["broadcast"]:
        return data, band
    # Callers that align results with photo rows get one row per photo, carrying its hexagon's result.
    gi_cols = [c for c in ["gi_z", "gi_p", "gi_p_raw", "gi_bin", "gi_bin_nominal", "gi_distance_band_m",
                           "gi_neighbor_count", "hot_prob_2", "cold_prob_2"] if c in data.columns]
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
    # 80% prediction ranges -> sigma per AQ; ISO sigmas assume independent AQ errors.
    have = [a for a in AQS if {f"lower_{a}", f"upper_{a}"}.issubset(df.columns)]
    for a in have:
        lo, hi = pd.to_numeric(df[f"lower_{a}"], errors="coerce"), pd.to_numeric(df[f"upper_{a}"], errors="coerce")
        df[sigma_col(a)] = (hi - lo) / (2 * Z80)
    if len(have) == len(AQS):
        s2 = {a: df[sigma_col(a)] ** 2 for a in AQS}
        scale2 = (4 + math.sqrt(32)) ** 2
        df[sigma_col("ISOPls")] = np.sqrt((s2["pleasant"] + s2["annoying"] + 0.5 * (s2["calm"] + s2["chaotic"])
                                           + 0.5 * (s2["vibrant"] + s2["monotonous"])) / scale2)
        df[sigma_col("ISOEvs")] = np.sqrt((s2["eventful"] + s2["uneventful"] + 0.5 * (s2["chaotic"] + s2["calm"])
                                           + 0.5 * (s2["vibrant"] + s2["monotonous"])) / scale2)
        print("  added <AQ>_sigma from the 80% ranges (sigma = width / 2.563)")
    elif STATE["uncertainty"]:
        print("  no lower_/upper_ columns: uncertainty outputs skipped")
    return df

