#!/usr/bin/env python3
"""City analysis of the predicted AQs: season / time of day, Flickr vs Mapillary, and soundscape variability.

    python analysis/analyze_city.py --city manhattan \
        --flickr F:/spatial_temporal_AQ/aq_final/predictions_siglip.csv \
        --boundary F:/spatial_temporal_AQ/aq_analysis/boundary/manhattan_land_2020.geojson

Reads data/raw/<city>/<city>_image_aq.csv (the 'export' step); writes tables/*.csv, figures/*.pdf and summary.md to
data/analysis/<city>/.

Data
- Mapillary: every predicted image inside the study area. Panoramas are left out of the main analysis
  ("perspective_only"): a panorama (mean of 4 views) sits at a different level than a single photo and panoramas are
  concentrated in a few years.
- Flickr (optional): photos inside the study area, thinned to one photo per owner x day x 50 m cell (as in the paper
  figures). Flickr times are camera clock times.
- Spatial unit ("cell" in the code and table names): the same hexagons as the paper figures (plotting/paper_figures.py):
  pointy-top hexagons with --hex-size 200 m from centre to vertex, a grid anchored to the bounds of the study area
  (--boundary) in the city's UTM zone, built by plotting/fig_workflow.create_hex_grid; both sources use the same grid.
  --unit square gives the older 200 m UTM squares (cell_id = floor(x/200)_floor(y/200)).

Methods (all effects come with 95% intervals clustered by cell, so photos of the same place are not treated
as independent)
1. Season and time of day: effects within cell-year (cell x year fixed effects), so a season is compared with other
   seasons in the same place and year; shown as deviations from the mean of the seasons (or time bins). Time bins
   follow the paper (Morning 05-12, Afternoon 12-17, Evening-Night 17-05). Both sources use all hours by default;
   --hours 7-19 restricts both to 07:00-19:00 (robustness check; the pipeline sampled 07-19 only before 2026-12-09).
   Mapillary season effects are also given for 2014-2018 and 2019-2024.
   Season pattern stability: whether the same places stand out in each season (correlation of cell means between
   seasons, corrected for each season's split-half reliability).
2. Flickr vs Mapillary: cells with >= 3 photos in both sources, same years (overlap) and hours (all, or --hours). Correlation of
   cell means, each source's split-half reliability, the correlation corrected for that unreliability, and the mean
   level difference.
3. Soundscape variability: each photo's 80% AQ ranges say how much the sound at that kind of scene can vary from
   moment to moment (they were learned from where the recorded sound fell around the photo prediction). Variability =
   mean width over the 8 AQs. Reported: how it varies (between cells, with the predicted AQs, camera, uploader), agreement of
   the two sources on the same cells, season / time of day within cell-year. "Residual variability"
   removes the part a linear fit on the 8 predicted AQs explains (one fit over both sources).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AQ = ["pleasant", "eventful", "chaotic", "vibrant", "uneventful", "calm", "annoying", "monotonous"]
VARS = [f"predicted_{a}" for a in AQ] + ["iso_pleasant", "iso_eventful"]
LABEL = {**{f"predicted_{a}": a.capitalize() for a in AQ}, "iso_pleasant": "ISOPleasant", "iso_eventful": "ISOEventful",
         "variability": "Variability", "variability_resid": "Residual variability"}
VARV = ["variability", "variability_resid"]
SEASONS = ["Winter", "Spring", "Summer", "Fall"]
TODS = ["Morning", "Afternoon", "Evening-Night"]
Z80 = 1.2815515655446004
CELL = 200.0
UNIT = {"kind": "hex", "size": 200.0, "grid": None}  # set in main(); the grid is built once from the study area
WIN = {"h0": 0, "h1": 24, "lab": "all hours"}          # local-hour window for both sources; set in main() (--hours)
MAPL, FLW = "Mapillary all hours", "Flickr all hours"  # source labels for the window; set by set_window()


def set_window(spec):
    """'all' or 'H0-H1' (e.g. 7-19): local hours [H0, H1) kept for both sources."""
    global MAPL, FLW
    if spec in (None, "", "all"):
        WIN.update(h0=0, h1=24, lab="all hours")
    else:
        h0, h1 = (int(x) for x in spec.split("-"))
        WIN.update(h0=h0, h1=h1, lab=f"{h0:02d}-{h1:02d} h")
    MAPL, FLW = f"Mapillary {WIN['lab']}", f"Flickr {WIN['lab']}"


def inwin(h):
    return (h >= WIN["h0"]) & (h < WIN["h1"])


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------

def iso_coords(df):
    """ISO/TS 12913-3 ISOPleasant / ISOEventful from the 8 AQs (1-5 scale), range -1..1."""
    c = np.cos(np.pi / 4)
    g = {a: df[f"predicted_{a}"] for a in AQ}
    p = (g["pleasant"] - g["annoying"]) + c * (g["calm"] - g["chaotic"]) + c * (g["vibrant"] - g["monotonous"])
    e = (g["eventful"] - g["uneventful"]) + c * (g["chaotic"] - g["calm"]) + c * (g["vibrant"] - g["monotonous"])
    k = 4 + np.sqrt(32)
    return p / k, e / k


def season_of(m):
    return np.select([np.isin(m, [12, 1, 2]), np.isin(m, [3, 4, 5]), np.isin(m, [6, 7, 8])],
                     ["Winter", "Spring", "Summer"], "Fall")


def tod_of(h):
    return np.select([(h >= 5) & (h < 12), (h >= 12) & (h < 17)], ["Morning", "Afternoon"], "Evening-Night")


def demean(M, groups, w, tol=1e-9, max_iter=500):
    """Weighted within-transformation for one or more fixed effects (alternating projections)."""
    M = np.array(M, dtype=float, copy=True)
    if M.ndim == 1:
        M = M[:, None]
    codes = [pd.factorize(g)[0] for g in groups]
    sw = [np.bincount(c, weights=w) for c in codes]
    for _ in range(max_iter if len(codes) > 1 else 1):
        before = M.copy()
        for c, s in zip(codes, sw):
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(c, weights=w * M[:, j]) / s)[c]
        if len(codes) == 1 or np.abs(M - before).max() < tol:
            break
    return M


def fe_ols(y, X, groups, w=None, cluster=None):
    """WLS of y on X after absorbing the fixed effects in `groups`; CR1 sandwich clustered by `cluster`."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    Z = demean(np.column_stack([y, X]), groups, w)
    yt, Xt = Z[:, 0], Z[:, 1:]
    keep = np.abs(Xt).sum(0) > 1e-10          # columns absorbed by the fixed effects
    Xt = Xt[:, keep]
    XtW = Xt * w[:, None]
    A = np.linalg.pinv(Xt.T @ XtW)
    b = A @ (XtW.T @ yt)
    e = yt - Xt @ b
    cl = pd.factorize(cluster)[0] if cluster is not None else np.arange(len(y))
    G = cl.max() + 1
    S = np.zeros((G, Xt.shape[1]))
    np.add.at(S, cl, XtW * e[:, None])
    k = Xt.shape[1]
    adj = G / max(G - 1, 1) * (len(y) - 1) / max(len(y) - k, 1)
    V = adj * A @ (S.T @ S) @ A
    bf = np.full(X.shape[1], np.nan)
    Vf = np.full((X.shape[1], X.shape[1]), np.nan)
    bf[keep] = b
    Vf[np.ix_(keep, keep)] = V
    return bf, Vf, G


def contrasts_from_dummies(b, V, levels, ref):
    """Effects as deviations from the mean of all levels, from dummies coded against `ref`."""
    names = [l for l in levels if l != ref]
    k = len(levels)
    # map dummy coefficients to level effects: eff_l = d_l - mean(d), d_ref = 0
    T = np.zeros((k, len(names)))
    for i, l in enumerate(levels):
        for j, n in enumerate(names):
            T[i, j] = (1.0 if l == n else 0.0) - 1.0 / k
    eff = T @ b
    se = np.sqrt(np.clip(np.diag(T @ V @ T.T), 0, None))
    return eff, se


def effects_within(df, factor, levels, fe, label, cluster="cell_id", vars_=None):
    """Effect of each level of `factor` within the fixed-effect groups `fe` (e.g. cell x year)."""
    d = df[df[factor].isin(levels)].copy()
    present = [l for l in levels if (d[factor] == l).any()]
    ref = present[0]
    D = np.column_stack([(d[factor] == l).to_numpy(float) for l in present if l != ref])
    grp = d[fe].astype(str).agg("|".join, axis=1) if isinstance(fe, list) else d[fe].astype(str)
    # only groups that contain >= 2 levels identify anything
    nlev = d.groupby(grp)[factor].transform("nunique")
    d, D, grp = d[nlev >= 2], D[(nlev >= 2).to_numpy()], grp[nlev >= 2]
    rows = []
    for v in (vars_ or VARS):
        b, V, G = fe_ols(d[v], D, [grp.to_numpy()], cluster=d[cluster].to_numpy())
        eff, se = contrasts_from_dummies(b, V, present, ref)
        for l, e_, s_ in zip(present, eff, se):
            rows.append({"source": label, "factor": factor, "level": l, "aq": LABEL[v], "effect": e_,
                         "ci95_lo": e_ - 1.96 * s_, "ci95_hi": e_ + 1.96 * s_, "photos": int((d[factor] == l).sum()),
                         "groups_used": int(grp.nunique()), "cells": G})
    return rows


def read_boundary(path, crs):
    import geopandas as gpd
    b = gpd.read_file(path).to_crs(crs)
    return b.geometry.union_all() if hasattr(b.geometry, "union_all") else b.geometry.unary_union


def hex_grid(area, crs, size):
    """The paper figures' hexagon grid (same function, same anchor: the study area's bounds)."""
    import sys
    sys.path.insert(0, str(ROOT / "plotting"))
    from fig_workflow import create_hex_grid
    return create_hex_grid(area.bounds, size, crs)


def add_cells(df, crs):
    from pyproj import Transformer
    t = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = t.transform(df.lon.to_numpy(), df.lat.to_numpy())
    df["x"], df["y"] = x, y
    if UNIT["kind"] == "square" or UNIT["grid"] is None:
        df["cell_id"] = (np.floor(x / CELL).astype(int).astype(str) + "_" + np.floor(y / CELL).astype(int).astype(str))
        return df
    import geopandas as gpd
    pts = gpd.GeoDataFrame(index=df.index, geometry=gpd.points_from_xy(x, y), crs=crs)
    j = gpd.sjoin(pts, UNIT["grid"][["hex_id", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    df["cell_id"] = j["hex_id"].reindex(df.index)
    return df[df.cell_id.notna()].copy()  # as paper_figures (inner join): points on a hexagon edge drop out


def inside(df, area):
    import shapely
    return shapely.contains_xy(area, df.x.to_numpy(), df.y.to_numpy())


# ----------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------

def load_mapillary(city, area, crs, log):
    f = ROOT / "data" / "raw" / city / f"{city}_image_aq.csv"
    df = pd.read_csv(f, dtype={"id": str, "cell_id": str, "creator_id": str, "sequence_id": str})
    log["mapillary_file"] = str(f.relative_to(ROOT))
    log["mapillary_images"] = len(df)
    df = add_cells(df.drop(columns=["cell_id"]), crs)
    df = df[inside(df, area)].copy()
    log["mapillary_in_study_area"] = len(df)
    df = df[inwin(df.local_hour)].copy()
    log[f"mapillary_{WIN['lab'].replace(' ', '_')}"] = len(df)
    df["is_pano"] = df.is_pano.astype(str).str.lower().isin(["true", "1"])
    df["hour"] = np.floor(df.local_hour).astype(int)
    df["season"] = season_of(df.month.to_numpy())
    df["tod"] = tod_of(df.hour.to_numpy())
    df["camera"] = (df["make"].fillna("?").str.lower().str.strip() + " " + df["model"].fillna("?").astype(str))
    df["source"] = "Mapillary"
    return df


def load_flickr(path, area, crs, log, thin_m=50.0):
    df = pd.read_csv(path, dtype={"id": str, "owner": str})
    log["flickr_file"] = str(path)
    log["flickr_photos"] = len(df)
    df["dt"] = pd.to_datetime(df.datetaken, errors="coerce")
    df = df.dropna(subset=["dt", "lon", "lat"])
    df = add_cells(df, crs)
    df = df[inside(df, area)].copy()
    log["flickr_in_study_area"] = len(df)
    df["date"] = df.dt.dt.date.astype(str)
    key = df.owner.astype(str) + "|" + df.date + "|" + np.floor(df.x / thin_m).astype(int).astype(str) + "_" + \
        np.floor(df.y / thin_m).astype(int).astype(str)
    df = df.loc[~key.duplicated()].copy()
    log[f"flickr_after_thinning_{thin_m:g}m"] = len(df)
    df["year"], df["month"] = df.dt.dt.year, df.dt.dt.month
    df["local_hour"] = df.dt.dt.hour + df.dt.dt.minute / 60
    df["hour"] = df.dt.dt.hour
    df["season"] = season_of(df.month.to_numpy())
    df["tod"] = tod_of(df.hour.to_numpy())
    df["iso_pleasant"], df["iso_eventful"] = iso_coords(df)
    df["source"] = "Flickr"
    return df


def panorama_offsets(df):
    pano = df.is_pano
    out = {}
    for v in VARS:
        t = df.groupby(["cell_id", "year", pano])[v].agg(["mean", "size"]).unstack().dropna()
        if t.empty:
            continue
        w = 2 / (1 / t[("size", True)] + 1 / t[("size", False)])
        out[v] = float((w * (t[("mean", True)] - t[("mean", False)])).sum() / w.sum())
    return out


def variants(m):
    off = panorama_offsets(m)
    adj = m.copy()
    for v, o in off.items():
        adj.loc[adj.is_pano, v] -= o
    return {"perspective_only": m[~m.is_pano].copy(), "panorama_offset_removed": adj, "all": m}, off


# ----------------------------------------------------------------------------------------------------------------
# 1. season and time of day
# ----------------------------------------------------------------------------------------------------------------

def season_tod(m, flickr, out):
    rows = []
    m = m.copy()
    m["cy"] = m.cell_id + "|" + m.year.astype(str)
    rows += effects_within(m, "season", SEASONS, "cy", MAPL)
    rows += effects_within(m, "tod", TODS, "cy", MAPL)
    for lab, yrs in [("Mapillary 2014-2018", range(2014, 2019)), ("Mapillary 2019-2024", range(2019, 2025))]:
        rows += effects_within(m[m.year.isin(yrs)], "season", SEASONS, "cy", lab)
    hours = list(range(WIN["h0"], WIN["h1"]))
    m["hour_s"] = m.hour.astype(str)
    rows += effects_within(m, "hour_s", [str(h) for h in hours], "cy", MAPL)
    if flickr is not None:
        f = flickr.copy()
        f["cy"] = f.cell_id + "|" + f.year.astype(str)
        f["hour_s"] = f.hour.astype(str)
        day = f[inwin(f.local_hour)]
        rows += effects_within(day, "season", SEASONS, "cy", FLW)
        rows += effects_within(day, "tod", TODS, "cy", FLW)
        if FLW != "Flickr all hours":
            rows += effects_within(f, "season", SEASONS, "cy", "Flickr all hours")
            rows += effects_within(f, "tod", TODS, "cy", "Flickr all hours")
        rows += effects_within(f, "hour_s", [str(h) for h in range(24)], "cy", "Flickr all hours")
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "season_time_effects.csv", index=False)
    # raw shares, so it is clear where each source has data
    sh = []
    for lab, d in [("Mapillary", m)] + ([("Flickr", flickr)] if flickr is not None else []):
        for fac in ["season", "tod"]:
            c = d[fac].value_counts()
            sh += [{"source": lab, "factor": fac, "level": k, "photos": int(n), "share": n / len(d)} for k, n in c.items()]
        ys = d.groupby(["season", "year"]).size().rename("photos").reset_index()
        ys["source"] = lab
        ys.to_csv(out / "tables" / f"photos_by_season_year_{lab.lower()}.csv", index=False)
    pd.DataFrame(sh).to_csv(out / "tables" / "photos_by_season_and_time.csv", index=False)
    return t


def season_pattern_stability(m, f, out, min_n=3, reps=30, seed=0):
    """Do the same places stand out in every season? For each pair of seasons: correlation of cell means (cells with
    >= min_n photos in both seasons), each season's split-half reliability (halves by Mapillary sequence / Flickr
    owner), and the correlation corrected for that unreliability. Values are year-adjusted as in the paper figures
    (each photo minus its year's mean). Corrected r near 1 = the same spatial pattern in both seasons; clearly below
    1 = places change differently between seasons (local seasonal dynamics) beyond what noise explains."""
    def rel(d, v, grp):
        rng = np.random.default_rng(seed)
        gid = pd.factorize(d[grp].astype(str))[0]
        r = []
        for _ in range(reps):
            h = (rng.random(gid.max() + 1) < 0.5)[gid]
            a, b = d[h].groupby("cell_id")[v].agg(["mean", "size"]), d[~h].groupby("cell_id")[v].agg(["mean", "size"])
            j = a.index[a["size"] >= 2].intersection(b.index[b["size"] >= 2])
            if len(j) > 10:
                rr = np.corrcoef(a.loc[j, "mean"], b.loc[j, "mean"])[0, 1]
                r.append(2 * rr / (1 + rr))
        return float(np.mean(r)) if r else np.nan
    rows = []
    srcs = [("Mapillary", m, "sequence_id")] + ([("Flickr", f, "owner")] if f is not None else [])
    for lab, d, grp in srcs:
        d = d.copy()
        for v in VARS:
            d[v] = d[v] - d.groupby("year")[v].transform("mean") + d[v].mean()
        for v in VARS:
            R = {s_: rel(d[d.season == s_], v, grp) for s_ in SEASONS}
            M = {s_: d[d.season == s_].groupby("cell_id")[v].agg(["mean", "size"]) for s_ in SEASONS}
            for i in range(4):
                for k in range(i + 1, 4):
                    a, b = M[SEASONS[i]], M[SEASONS[k]]
                    j = a.index[a["size"] >= min_n].intersection(b.index[b["size"] >= min_n])
                    r = np.corrcoef(a.loc[j, "mean"], b.loc[j, "mean"])[0, 1]
                    r1, r2 = R[SEASONS[i]], R[SEASONS[k]]
                    rows.append({"source": lab, "aq": LABEL[v], "season_1": SEASONS[i], "season_2": SEASONS[k],
                                 "cells": len(j), "r": r, "reliability_1": r1, "reliability_2": r2,
                                 "r_corrected": r / np.sqrt(r1 * r2) if r1 > 0 and r2 > 0 else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "season_pattern_stability.csv", index=False)
    return t


# ----------------------------------------------------------------------------------------------------------------
# 2. Flickr vs Mapillary
# ----------------------------------------------------------------------------------------------------------------

def split_half(d, v, group, reps=50, seed=0):
    """Split-half reliability of cell means (Spearman-Brown). Whole groups (Mapillary sequences, Flickr owners) go to
    one half, so near-identical frames of one sequence or one photographer cannot appear in both halves."""
    rng = np.random.default_rng(seed)
    gid = pd.factorize(d[group].astype(str))[0]
    r = []
    for _ in range(reps):
        h = (rng.random(gid.max() + 1) < 0.5)[gid]
        a = d[h].groupby("cell_id")[v].mean()
        b = d[~h].groupby("cell_id")[v].mean()
        j = a.index.intersection(b.index)
        if len(j) > 10:
            rr = np.corrcoef(a[j], b[j])[0, 1]
            r.append(2 * rr / (1 + rr))
    return float(np.mean(r)) if r else np.nan


def compare_sources(m, f, out, min_n=3, reps=1000, seed=0):
    yrs = sorted(set(m.year) & set(f.year))
    md = m[m.year.isin(yrs)]
    fd = f[f.year.isin(yrs) & inwin(f.local_hour)]
    cm = md.groupby("cell_id")
    cf = fd.groupby("cell_id")
    nm, nf = cm.size(), cf.size()
    cells = nm[nm >= min_n].index.intersection(nf[nf >= min_n].index)
    md, fd = md[md.cell_id.isin(cells)], fd[fd.cell_id.isin(cells)]
    A = md.groupby("cell_id")[VARS].mean().loc[cells]
    B = fd.groupby("cell_id")[VARS].mean().loc[cells]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cells), size=(reps, len(cells)))
    rows = []
    for v in VARS:
        a, b = A[v].to_numpy(), B[v].to_numpy()
        r = np.corrcoef(a, b)[0, 1]
        rb = np.array([np.corrcoef(a[i], b[i])[0, 1] for i in idx])
        diff = b - a
        db = diff[idx].mean(1)
        relm, relf = split_half(md, v, "sequence_id"), split_half(fd, v, "owner")
        rows.append({"aq": LABEL[v], "cells": len(cells), "r": r, "r_ci95_lo": np.quantile(rb, .025),
                     "r_ci95_hi": np.quantile(rb, .975), "spearman": pd.Series(a).corr(pd.Series(b), method="spearman"),
                     "reliability_mapillary": relm, "reliability_flickr": relf,
                     "r_corrected": r / np.sqrt(relm * relf) if relm > 0 and relf > 0 else np.nan,
                     "mean_mapillary": a.mean(), "mean_flickr": b.mean(), "flickr_minus_mapillary": diff.mean(),
                     "diff_ci95_lo": np.quantile(db, .025), "diff_ci95_hi": np.quantile(db, .975),
                     "sd_cells_mapillary": a.std(), "sd_cells_flickr": b.std()})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "flickr_vs_mapillary_cells.csv", index=False)
    cellt = A.add_prefix("mapillary_").join(B.add_prefix("flickr_")).join(nm.rename("mapillary_photos")) \
        .join(nf.rename("flickr_photos")).reset_index()
    cellt.to_csv(out / "tables" / "flickr_vs_mapillary_cell_means.csv", index=False)
    # all photos, both sources, same years and hours
    allr = []
    for lab, d in [("Mapillary", m[m.year.isin(yrs)]), ("Flickr", f[f.year.isin(yrs) & inwin(f.local_hour)])]:
        for v in VARS:
            allr.append({"source": lab, "aq": LABEL[v], "photos": len(d), "cells": d.cell_id.nunique(),
                         "mean": d[v].mean(), "sd": d[v].std()})
    pd.DataFrame(allr).to_csv(out / "tables" / "flickr_vs_mapillary_all_photos.csv", index=False)
    meta = {"years": [int(min(yrs)), int(max(yrs))], "cells_both": len(cells), "min_photos_per_cell": min_n,
            "mapillary_photos_in_shared_cells": len(md), "flickr_photos_in_shared_cells": len(fd),
            "cells_mapillary_only": int(len(nm[nm >= min_n].index.difference(cells))),
            "cells_flickr_only": int(len(nf[nf >= min_n].index.difference(cells)))}
    return t, cellt, meta



# ----------------------------------------------------------------------------------------------------------------
# 3. soundscape variability (width of the per-photo 80% ranges)
# ----------------------------------------------------------------------------------------------------------------

def add_variability(d, coef=None, center=None):
    """variability = mean width of the 8 AQs' 80% ranges (1-5 scale): how much the sound at this kind of scene can
    vary from moment to moment. variability_resid = the part not explained by a linear fit on the 8 predicted AQs
    (one fit over all sources, as in paper Figure 1), i.e. residual variability: what the predicted AQs do not already say."""
    d = d.copy()
    d["variability"] = np.mean([d[f"upper_{a}"] - d[f"lower_{a}"] for a in AQ], axis=0)
    X = np.column_stack([np.ones(len(d))] + [d[f"predicted_{a}"] for a in AQ])
    if coef is None:
        coef = np.linalg.lstsq(X, d["variability"].to_numpy(), rcond=None)[0]
    d["variability_resid"] = d["variability"] - X @ coef + (d["variability"].mean() if center is None else center)
    return d, coef


def fe_r2(d, v, fes):
    """Share of the variance of v explained by the fixed effects in fes (plain, unweighted)."""
    y = d[v].to_numpy(float)
    r = demean(y, [d[f].astype(str).to_numpy() for f in fes], np.ones(len(y)))[:, 0]
    return 1 - r.var() / y.var()


def variability(m, f, out):
    both = m if f is None else pd.concat([m, f], ignore_index=True)
    both, coef = add_variability(both)
    center = both["variability"].mean()
    m, _ = add_variability(m, coef, center)
    rows, eff = [], []
    srcs = [("Mapillary", m, "sequence_id")]
    if f is not None:
        f, _ = add_variability(f, coef, center)
        srcs.append(("Flickr", f, "owner"))
    # A/B/C: distribution, where the variance lies, link with the predicted AQs
    for lab, d, grp in srcs:
        X = np.column_stack([np.ones(len(d))] + [d[f"predicted_{a}"] for a in AQ])
        fit = X @ np.linalg.lstsq(X, d["variability"].to_numpy(), rcond=None)[0]
        r = {"source": lab, "photos": len(d), "mean": d.variability.mean(), "sd": d.variability.std(),
             "p05": d.variability.quantile(.05), "p95": d.variability.quantile(.95),
             "r2_from_8_aq_levels": 1 - np.var(d.variability - fit) / d.variability.var(),
             "share_between_cells": fe_r2(d, "variability", ["cell_id"]),
             "share_between_cell_years": fe_r2(d, "variability", ["cell_id", "year"]),
             **{f"r_with_{LABEL[v]}": d["variability"].corr(d[v]) for v in VARS}}
        if lab == "Mapillary":
            r["share_camera"] = fe_r2(d, "variability", ["camera"])
            r["share_uploader"] = fe_r2(d, "variability", ["creator_id"])
            r["share_cells_after_camera_uploader"] = fe_r2(d, "variability", ["camera", "creator_id", "cell_id"]) - \
                fe_r2(d, "variability", ["camera", "creator_id"])
            r["r_with_image_width_px_within_cell"] = float(np.corrcoef(
                demean(d.variability.to_numpy(float), [d.cell_id.to_numpy()], np.ones(len(d)))[:, 0],
                demean(d.width.fillna(d.width.median()).to_numpy(float), [d.cell_id.to_numpy()],
                       np.ones(len(d)))[:, 0])[0, 1])
        rows.append(r)
        for a in AQ:
            rows[-1][f"mean_width_{a}"] = (d[f"upper_{a}"] - d[f"lower_{a}"]).mean()
    desc = pd.DataFrame(rows)
    desc.to_csv(out / "tables" / "variability_description.csv", index=False)

    # D: same places in both sources (and Mapillary after camera + uploader effects)
    comp = None
    if f is not None:
        yrs = sorted(set(m.year) & set(f.year))
        md = m[m.year.isin(yrs)].copy()
        fd = f[f.year.isin(yrs) & inwin(f.local_hour)].copy()
        r_cu = demean(md.variability.to_numpy(float), [md.camera.astype(str).to_numpy(),
                                                      md.creator_id.astype(str).to_numpy()], np.ones(len(md)))[:, 0]
        md["variability_cam_upl"] = r_cu + md.variability.mean()
        nm, nf = md.groupby("cell_id").size(), fd.groupby("cell_id").size()
        cells = nm[nm >= 3].index.intersection(nf[nf >= 3].index)
        crow = []
        for v, vm in [("variability", "variability"), ("variability_resid", "variability_resid"),
                      ("variability", "variability_cam_upl")]:
            a = md[md.cell_id.isin(cells)].groupby("cell_id")[vm].mean().loc[cells]
            b = fd[fd.cell_id.isin(cells)].groupby("cell_id")[v].mean().loc[cells]
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(cells), size=(1000, len(cells)))
            rb = np.array([np.corrcoef(a.values[i], b.values[i])[0, 1] for i in idx])
            relm = split_half(md, vm, "sequence_id")
            relf = split_half(fd, v, "owner")
            rr = np.corrcoef(a, b)[0, 1]
            crow.append({"mapillary": vm, "flickr": v, "cells": len(cells), "r": rr, "r_ci95_lo": np.quantile(rb, .025),
                         "r_ci95_hi": np.quantile(rb, .975), "reliability_mapillary": relm, "reliability_flickr": relf,
                         "r_corrected": rr / np.sqrt(relm * relf) if relm > 0 and relf > 0 else np.nan,
                         "sd_cells_mapillary": a.std(), "sd_cells_flickr": b.std()})
        comp = pd.DataFrame(crow)
        comp.to_csv(out / "tables" / "variability_flickr_vs_mapillary.csv", index=False)

    # E: season, time of day, hour within cell-year
    mm = m.copy()
    mm["cy"] = mm.cell_id + "|" + mm.year.astype(str)
    mm["hour_s"] = mm.hour.astype(str)
    eff += effects_within(mm, "season", SEASONS, "cy", MAPL, vars_=VARV)
    eff += effects_within(mm, "tod", TODS, "cy", MAPL, vars_=VARV)
    eff += effects_within(mm, "hour_s", [str(h) for h in range(WIN["h0"], WIN["h1"])], "cy", MAPL, vars_=VARV)
    if f is not None:
        ff = f.copy()
        ff["cy"] = ff.cell_id + "|" + ff.year.astype(str)
        ff["hour_s"] = ff.hour.astype(str)
        day = ff[inwin(ff.local_hour)]
        eff += effects_within(day, "season", SEASONS, "cy", FLW, vars_=VARV)
        eff += effects_within(day, "tod", TODS, "cy", FLW, vars_=VARV)
        if FLW != "Flickr all hours":
            eff += effects_within(ff, "season", SEASONS, "cy", "Flickr all hours", vars_=VARV)
            eff += effects_within(ff, "tod", TODS, "cy", "Flickr all hours", vars_=VARV)
        eff += effects_within(ff, "hour_s", [str(h) for h in range(24)], "cy", "Flickr all hours", vars_=VARV)
    eff = pd.DataFrame(eff)
    eff.to_csv(out / "tables" / "variability_season_time_effects.csv", index=False)

    return desc, comp, eff, m, f


def variability_figures(out, desc, comp, eff, m, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = out / "figures"
    col = {MAPL: "#1b6ca8", FLW: "#d95f02", "Flickr all hours": "#fdb863"}
    srcs = [s for s in col if (eff.source == s).any()]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.4))
    for r, v in enumerate(["Variability", "Residual variability"]):
        for c_, (fac, levels) in enumerate([("season", SEASONS), ("tod", TODS)]):
            ax = axs[r, c_]
            wdt = 0.8 / len(srcs)
            for i, s in enumerate(srcs):
                g = eff[(eff.source == s) & (eff.factor == fac) & (eff.aq == v)].set_index("level").reindex(levels)
                x = np.arange(len(levels)) + (i - (len(srcs) - 1) / 2) * wdt
                ax.bar(x, g.effect, width=wdt, color=col[s], label=s)
                ax.vlines(x, g.ci95_lo, g.ci95_hi, color="k", lw=0.8)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels(levels)
            ax.set_title(f"{v} by {'season' if fac == 'season' else 'time of day'}", fontsize=8)
            ax.set_ylabel("Difference from the mean (range width)")
        ax = axs[r, 2]
        for s, cc in [(MAPL, col[MAPL]), ("Flickr all hours", col[FLW])]:
            g = eff[(eff.source == s) & (eff.factor == "hour_s") & (eff.aq == v)].copy()
            if g.empty:
                continue
            g["h"] = g.level.astype(int)
            g = g.sort_values("h")
            ax.plot(g.h, g.effect, "o-", ms=2.5, lw=1, color=cc, label=s.split(" ")[0])
            ax.fill_between(g.h, g.ci95_lo, g.ci95_hi, color=cc, alpha=0.2, lw=0)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour (local)")
        ax.set_title(f"{v} by hour", fontsize=8)
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Soundscape variability (mean width of the 8 AQs' 80% ranges) within cell-year; 95% CI by cell",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "F_variability_season_time.pdf")
    plt.close(fig)
    if comp is None:
        return
    yrs = sorted(set(m.year) & set(f.year))
    md = m[m.year.isin(yrs)]
    fdd = f[f.year.isin(yrs) & inwin(f.local_hour)]
    nm, nf = md.groupby("cell_id").size(), fdd.groupby("cell_id").size()
    cells = nm[nm >= 3].index.intersection(nf[nf >= 3].index)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, v, rr in zip(axs, ["variability", "variability_resid"], comp.iloc[:2].itertuples()):
        a = md[md.cell_id.isin(cells)].groupby("cell_id")[v].mean().loc[cells]
        b = fdd[fdd.cell_id.isin(cells)].groupby("cell_id")[v].mean().loc[cells]
        ax.scatter(a, b, s=4, alpha=0.5, color="#555555", lw=0)
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.5, ls="--")
        ax.set_title(f"{LABEL[v]}\nr = {rr.r:.2f} [{rr.r_ci95_lo:.2f}, {rr.r_ci95_hi:.2f}], corrected {rr.r_corrected:.2f}"
                     f" ({rr.cells} cells)", fontsize=7.5)
        ax.set_xlabel("Mapillary cell mean")
        ax.set_ylabel("Flickr cell mean")
    fig.tight_layout()
    fig.savefig(fd / "G_variability_flickr_vs_mapillary.pdf")
    plt.close(fig)

# ----------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------

def figures(out, st, comp, cellt, area, crs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fd = out / "figures"
    col = {"perspective_only": "#1b6ca8", "panorama_offset_removed": "#7aa6c2", "all": "#bbbbbb",
           "Mapillary": "#1b6ca8", "Flickr": "#d95f02"}

    # Figure A: season and time-of-day effects, ISOP / ISOE, both sources
    srcs = [s for s in dict.fromkeys([MAPL, FLW, "Flickr all hours"]) if (st.source == s).any()]
    scol = {MAPL: col["Mapillary"], FLW: col["Flickr"], "Flickr all hours": "#fdb863"}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5))
    for r, (fac, levels) in enumerate([("season", SEASONS), ("tod", TODS)]):
        for c_, aq in enumerate(["ISOPleasant", "ISOEventful"]):
            ax = axs[r, c_]
            wdt = 0.8 / len(srcs)
            for i, s in enumerate(srcs):
                g = st[(st.source == s) & (st.factor == fac) & (st.aq == aq)].set_index("level").reindex(levels)
                x = np.arange(len(levels)) + (i - (len(srcs) - 1) / 2) * wdt
                ax.bar(x, g.effect, width=wdt, color=scol[s], label=s)
                ax.vlines(x, g.ci95_lo, g.ci95_hi, color="k", lw=0.8)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels(levels)
            ax.set_title(f"{aq} by {'season' if fac == 'season' else 'time of day'} (within cell-year)", fontsize=8)
            ax.set_ylabel("Difference from the mean")
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "A_season_time_of_day_iso.pdf")
    plt.close(fig)

    # Figure B: heatmap of all 8 AQs, season and time, both sources
    rows = []
    for s in srcs + [x for x in ["Mapillary 2014-2018", "Mapillary 2019-2024"] if (st.source == x).any()]:
        for fac, levels in [("season", SEASONS), ("tod", TODS)]:
            for l in levels:
                g = st[(st.source == s) & (st.factor == fac) & (st.level == l)].set_index("aq")
                if len(g):
                    rows.append((f"{s}: {l}", g.reindex([LABEL[f'predicted_{a}'] for a in AQ]).effect.to_numpy(),
                                 ((g.ci95_lo > 0) | (g.ci95_hi < 0)).reindex([LABEL[f'predicted_{a}'] for a in AQ]).to_numpy()))
    M = np.array([r[1] for r in rows])
    S = np.array([r[2] for r in rows])
    lim = np.nanmax(np.abs(M))
    fig, ax = plt.subplots(figsize=(6.5, 0.22 * len(rows) + 1.2))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.3f}" + ("" if S[i, j] else "·"), ha="center", va="center", fontsize=5.5,
                    color="k" if S[i, j] else "#777777")
    ax.set_xticks(range(len(AQ)))
    ax.set_xticklabels([a.capitalize() for a in AQ], rotation=30)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6)
    fig.colorbar(im, ax=ax, label="Difference from the mean (1-5 scale)", shrink=0.6)
    ax.set_title("Season and time-of-day effects within cell-year (grey with dot: 95% CI includes 0)", fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "B_season_time_of_day_all_aqs.pdf")
    plt.close(fig)

    # Figure C: hourly profile
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, aq in zip(axs, ["ISOPleasant", "ISOEventful"]):
        for s, c in [(MAPL, col["Mapillary"]), ("Flickr all hours", col["Flickr"])]:
            g = st[(st.source == s) & (st.factor == "hour_s") & (st.aq == aq)].copy()
            if g.empty:
                continue
            g["h"] = g.level.astype(int)
            g = g.sort_values("h")
            ax.plot(g.h, g.effect, "o-", ms=2.5, lw=1, color=c, label=s.split(" ")[0])
            ax.fill_between(g.h, g.ci95_lo, g.ci95_hi, color=c, alpha=0.2, lw=0)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("Hour (local)")
        ax.set_ylabel("Difference from the mean of the hours")
        ax.set_title(f"{aq} by hour (within cell-year)", fontsize=8)
        ax.set_xticks(range(0, 24, 3))
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "C_hourly_profile_iso.pdf")
    plt.close(fig)

    if comp is None:
        return
    # Figure D: Flickr vs Mapillary cell means
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))
    for ax, aq in zip(axs[:2], ["iso_pleasant", "iso_eventful"]):
        a, b = cellt[f"mapillary_{aq}"], cellt[f"flickr_{aq}"]
        ax.scatter(a, b, s=4, alpha=0.5, color="#555555", lw=0)
        lo, hi = np.nanmin([a.min(), b.min()]), np.nanmax([a.max(), b.max()])
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.5, ls="--")
        r = comp[comp.aq == LABEL[aq]].iloc[0]
        ax.set_title(f"{LABEL[aq]}: r = {r.r:.2f} [{r.r_ci95_lo:.2f}, {r.r_ci95_hi:.2f}], corrected {r.r_corrected:.2f}"
                     f"\n{int(r.cells)} cells with >= 3 photos in both", fontsize=7.5)
        ax.set_xlabel("Mapillary cell mean")
        ax.set_ylabel("Flickr cell mean")
    ax = axs[2]
    yy = np.arange(len(comp))[::-1]
    ax.hlines(yy, comp.r_ci95_lo, comp.r_ci95_hi, color="#555555")
    ax.scatter(comp.r, yy, color="#555555", s=12, label="r")
    ax.scatter(comp.r_corrected, yy, color="#d95f02", marker="x", s=14, label="corrected for reliability")
    ax.set_yticks(yy)
    ax.set_yticklabels(comp.aq)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Correlation of cell means")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(fd / "D_flickr_vs_mapillary_cells.pdf")
    plt.close(fig)

    # Figure E: maps of cell means and difference
    import geopandas as gpd
    from shapely.geometry import box
    if UNIT["grid"] is not None:
        g = UNIT["grid"].set_index("hex_id").geometry
        geo = gpd.GeoDataFrame(cellt, geometry=g.loc[cellt.cell_id].to_numpy(), crs=crs)
    else:
        ij = cellt.cell_id.str.split("_", expand=True).astype(int)
        geo = gpd.GeoDataFrame(cellt, geometry=[box(i * CELL, j * CELL, (i + 1) * CELL, (j + 1) * CELL)
                                                for i, j in zip(ij[0], ij[1])], crs=crs)
    outline = gpd.GeoSeries([area], crs=crs)
    fig, axs = plt.subplots(2, 3, figsize=(8, 8.5))
    for r, aq in enumerate(["iso_pleasant", "iso_eventful"]):
        vals = np.r_[geo[f"mapillary_{aq}"], geo[f"flickr_{aq}"]]
        vmin, vmax = np.nanpercentile(vals, 2), np.nanpercentile(vals, 98)
        geo["diff"] = geo[f"flickr_{aq}"] - geo[f"mapillary_{aq}"]
        dl = np.nanpercentile(np.abs(geo["diff"]), 98)
        for c_, (colname, cm, lims, title) in enumerate([
                (f"mapillary_{aq}", "viridis", (vmin, vmax), f"Mapillary {LABEL[aq]}"),
                (f"flickr_{aq}", "viridis", (vmin, vmax), f"Flickr {LABEL[aq]}"),
                ("diff", "RdBu_r", (-dl, dl), f"Flickr - Mapillary {LABEL[aq]}")]):
            ax = axs[r, c_]
            outline.boundary.plot(ax=ax, color="#999999", lw=0.4)
            geo.plot(column=colname, cmap=cm, vmin=lims[0], vmax=lims[1], ax=ax, legend=True,
                     legend_kwds={"shrink": 0.5})
            ax.set_title(title, fontsize=8)
            ax.set_axis_off()
    unit = f"{UNIT['size']:g} m hexagons" if UNIT["grid"] is not None else f"{CELL:g} m cells"
    fig.suptitle(f"{unit} with >= 3 photos in both sources (same years, {WIN['lab']})", fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "E_flickr_vs_mapillary_maps.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------

def summary_md(out, log, st, comp, meta, off, vres=None, sps=None):
    def fmt(r, k="slope_per_decade"):
        return f"{r[k]:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]"
    L = [f"# {log['city'].capitalize()}: analysis of predicted AQs", "",
         "Generated by analysis/analyze_city.py. All numbers are on the model's scales (AQs 1-5; ISO coordinates -1..1).",
         "", f"Spatial unit (\"cell\" below): {log.get('spatial_unit', '200 m UTM squares')}.", "", "## Data", ""]
    L += [f"- {k}: {v}" for k, v in log.items() if k != "city"]
    L += ["", "Panorama offset (panorama minus single photo, same cell and year): " +
          ", ".join(f"{LABEL[k]} {v:+.3f}" for k, v in off.items() if k.startswith("iso")), ""]
    L += ["## 1. Season and time of day (within cell-year; difference from the mean, 95% CI)", ""]
    for s in dict.fromkeys(st.source):
        for fac, levels in [("season", SEASONS), ("tod", TODS)]:
            g = st[(st.source == s) & (st.factor == fac)].set_index(["level", "aq"])
            if g.empty:
                continue
            parts = []
            for l in levels:
                if (l, "ISOPleasant") not in g.index:
                    continue
                p, e = g.loc[(l, "ISOPleasant")], g.loc[(l, "ISOEventful")]
                parts.append(f"{l} P {p.effect:+.3f} [{p.ci95_lo:+.3f}, {p.ci95_hi:+.3f}], "
                             f"E {e.effect:+.3f} [{e.ci95_lo:+.3f}, {e.ci95_hi:+.3f}]")
            L.append(f"- {s}, {'season' if fac == 'season' else 'time of day'}: " + "; ".join(parts))
    if sps is not None:
        L += ["", "Do the same places stand out in every season? Mean over the 6 season pairs of the correlation of cell "
              "means, and corrected for each season's reliability (1 = same spatial pattern; below 1 = places change "
              "differently between seasons):", ""]
        g = sps.groupby(["source", "aq"])[["r", "r_corrected"]].mean()
        for (src, aq), r in g.iterrows():
            if aq in ("ISOPleasant", "ISOEventful"):
                L.append(f"- {src}, {aq}: r {r.r:.2f}, corrected {r.r_corrected:.2f}")
    if comp is not None:
        L += ["", "## 2. Flickr vs Mapillary", "", "Shared cells: " + ", ".join(f"{k} {v}" for k, v in meta.items()), "",
              "Reliability = split-half reliability of cell means (halves by Mapillary sequence / Flickr owner).", "",
              "| AQ | r [95% CI] | reliability M / F | r corrected | Flickr - Mapillary [95% CI] |", "|---|---|---|---|---|"]
        for r in comp.itertuples():
            L.append(f"| {r.aq} | {r.r:.2f} [{r.r_ci95_lo:.2f}, {r.r_ci95_hi:.2f}] | {r.reliability_mapillary:.2f} / "
                     f"{r.reliability_flickr:.2f} | {r.r_corrected:.2f} | {r.flickr_minus_mapillary:+.3f} "
                     f"[{r.diff_ci95_lo:+.3f}, {r.diff_ci95_hi:+.3f}] |")
    if vres is not None:
        vdesc, vcomp, veff = vres
        L += ["", "## 3. Soundscape variability (mean width of the 8 AQs' 80% ranges, 1-5 scale)", ""]
        for r in vdesc.itertuples():
            L.append(f"- {r.source}: mean {r.mean:.3f}, SD {r.sd:.3f} (5-95%: {r.p05:.2f}-{r.p95:.2f}); variance "
                     f"between cells {r.share_between_cells:.0%}, between cell-years {r.share_between_cell_years:.0%}; "
                     f"explained by the 8 predicted AQs {r.r2_from_8_aq_levels:.0%}; r with ISOPleasant "
                     f"{getattr(r, 'r_with_ISOPleasant'):+.2f}, ISOEventful {getattr(r, 'r_with_ISOEventful'):+.2f}")
            if r.source == "Mapillary":
                L.append(f"  - camera explains {r.share_camera:.0%}, uploader {r.share_uploader:.0%}; cells add "
                         f"{r.share_cells_after_camera_uploader:.0%} after both; within-cell r with image width (px) "
                         f"{r.r_with_image_width_px_within_cell:+.2f}")
        if vcomp is not None:
            L += ["", "Same cells in both sources:", "", "| Mapillary | Flickr | cells | r [95% CI] | reliability M / F | r corrected |",
                  "|---|---|---|---|---|---|"]
            for r in vcomp.itertuples():
                L.append(f"| {r.mapillary} | {r.flickr} | {r.cells} | {r.r:.2f} [{r.r_ci95_lo:.2f}, {r.r_ci95_hi:.2f}] | "
                         f"{r.reliability_mapillary:.2f} / {r.reliability_flickr:.2f} | {r.r_corrected:.2f} |")
        L += ["", "Season / time of day (within cell-year, difference from the mean):"]
        for s_ in dict.fromkeys(veff.source):
            for fac, levels in [("season", SEASONS), ("tod", TODS)]:
                g = veff[(veff.source == s_) & (veff.factor == fac) & (veff.aq == "Variability")].set_index("level")
                if g.empty:
                    continue
                L.append(f"- {s_}, {fac}: " + "; ".join(f"{l} {g.loc[l].effect:+.4f} [{g.loc[l].ci95_lo:+.4f}, "
                                                         f"{g.loc[l].ci95_hi:+.4f}]" for l in levels if l in g.index))
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", default="manhattan")
    ap.add_argument("--flickr", default=None, help="Flickr predictions CSV (datetaken, lat, lon, owner, predicted_*)")
    ap.add_argument("--boundary", default=None, help="study area (default data/boundaries/<city>_land.geojson, "
                                                     "else <city>.geojson)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--unit", choices=["hex", "square"], default="hex",
                    help="spatial unit: the paper figures' hexagons (default) or 200 m UTM squares")
    ap.add_argument("--hex-size", type=float, default=200.0, help="hexagon size, centre to vertex (m), as paper_figures")
    ap.add_argument("--hours", default="all", help="local hours for both sources: all (default) or e.g. 7-19")
    a = ap.parse_args()
    city = a.city
    set_window(a.hours)
    out = Path(a.outdir) if a.outdir else ROOT / "data" / "analysis" / (
        city if WIN["lab"] == "all hours" else f"{city}_hours_{WIN['h0']:02d}-{WIN['h1']:02d}")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    bdir = ROOT / "data" / "boundaries"
    bpath = Path(a.boundary) if a.boundary else next(
        (p for p in [bdir / f"{city}_land.geojson", bdir / f"{city}.geojson"] if p.exists()), None)
    if bpath is None:
        raise SystemExit("No boundary; pass --boundary")
    log = {"city": city, "boundary": str(bpath), "hours": WIN["lab"]}
    raw = pd.read_csv(ROOT / "data" / "raw" / city / f"{city}_image_aq.csv", usecols=["utm_epsg"], nrows=5)
    crs = f"EPSG:{int(raw.utm_epsg.iloc[0])}"
    log["crs"] = crs
    area = read_boundary(bpath, crs)
    UNIT["kind"], UNIT["size"] = a.unit, a.hex_size
    if a.unit == "hex":
        UNIT["grid"] = hex_grid(area, crs, a.hex_size)
    log["spatial_unit"] = f"{a.hex_size:g} m hexagons (paper grid)" if a.unit == "hex" else f"{CELL:g} m UTM squares"
    m = load_mapillary(city, area, crs, log)
    vs, off = variants(m)
    log["mapillary_perspective_photos"] = len(vs["perspective_only"])
    log["mapillary_panoramas"] = int(m.is_pano.sum())
    f = load_flickr(a.flickr, area, crs, log) if a.flickr else None
    if f is not None:
        log["flickr_years"] = f"{int(f.year.min())}-{int(f.year.max())}"

    print("season / time of day ...", flush=True)
    st = season_tod(vs["perspective_only"], f, out)
    sps = season_pattern_stability(vs["perspective_only"], f, out)
    comp = cellt = meta = None
    if f is not None:
        print("Flickr vs Mapillary ...", flush=True)
        comp, cellt, meta = compare_sources(vs["perspective_only"], f, out)
    print("soundscape variability ...", flush=True)
    vdesc, vcomp, veff, vm, vf = variability(vs["perspective_only"], f, out)
    print("figures ...", flush=True)
    figures(out, st, comp, cellt, area, crs)
    variability_figures(out, vdesc, vcomp, veff, vm, vf)
    summary_md(out, log, st, comp, meta, off, (vdesc, vcomp, veff), sps)
    (out / "run_log.json").write_text(json.dumps({**log, "flickr_vs_mapillary": meta}, indent=2, default=str))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
