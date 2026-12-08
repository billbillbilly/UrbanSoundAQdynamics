#!/usr/bin/env python3
"""Make only the paper figures (1, 2 and appendix S1, S2), with the improved methods.

Figure 1  Where the soundscape is pleasant / eventful, and where it is more or less variable (rows), for all seasons
          and each season (columns), on 200 m hexagons (>= --min-hex-n photos per hexagon-season); Gi* with
          Benjamini-Hochberg FDR per map:
            rows 1-2  hot / cold spots of ISO pleasantness and ISO eventfulness. The 8 AQs come in opposite pairs on
                      the ISO circumplex (pleasant vs annoying, calm vs chaotic, eventful vs uneventful, vibrant vs
                      monotonous: Gi* z r = -0.96 to -1.00), so the two ISO coordinates carry the pattern;
            row 3     hot / cold spots of soundscape variability = width of each photo's 80% AQ range (mean over the
                      8 AQs, 1-5 scale), i.e. how much the sound at that kind of scene can vary from moment to moment
                      ("more" / "less variable");
            row 4     the same for residual variability (what a linear fit on the 8 predicted AQs does not explain; one
                      fit over all sources).
Figure S1 Hot / cold spots by season for each of the 8 AQs (8 rows x 4 seasons), for the appendix.
Figure S2 Hexagon means of variability and of residual variability (same columns), for the appendix.
Figure 2  Season x time-of-day AQ response types on the same hexagons (--fig2-unit block:
          Census blocks), same plot as before. No clustering: each hexagon-context gets its
          type from its own shift on the ISO circumplex (More peaceful / More lively / More stressful /
          More boring than usual by quadrant, Close to usual below --close-threshold);
          unit-contexts need >= --min-group photos.

For Mapillary, the panorama offset is removed first (panorama_offset_removed.csv; --no-pano-adjust keeps it).
Both figures use AQs with the city-wide year effect removed (each photo minus
its year's mean, plus the overall mean), so a season or time of day does not
carry the level of the year that dominates it. --no-year-adjust turns this off.

Inputs are read as is: ViewingSoundPAQ predict_photo_aq.py output
(predicted_/lower_/upper_ columns) or UrbanSoundAQdynamics <city>_aq.csv.

    python paper_figures.py --input F:/spatial_temporal_AQ/aq_final/predictions_siglip.csv \
        --source flickr --boundary boundary/nybb.shp \
        --census-blocks boundary/census_blocks_2020/nyc_census_blocks_2020_epsg32618.gpkg \
        --census-layer manhattan_census_blocks_2020 --outdir output/pdf
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.home() / ".matplotlib-cache"))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fig_types_plot as paper  # noqa: E402
import fig_hotspots as I  # noqa: E402
import fig_workflow  # noqa: E402

AQS = I.AQS
VAR = "variability"   # mean width of the 8 AQs' 80% ranges (1-5 scale)
VARR = "residual_variability"   # VAR minus a linear fit on the 8 predicted AQs (plus the mean), one fit over all sources


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

def load_study_area(path: Path, crs: str) -> gpd.GeoDataFrame:
    area = gpd.read_file(path)
    if "BoroName" in area.columns:  # NYC borough file (nybb)
        area = area[area["BoroName"].eq("Manhattan")]
    area = area[area.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    if area.crs is None:
        area = area.set_crs("EPSG:4326")
    projected = area.to_crs(crs)
    if not np.isfinite(projected.total_bounds).all():  # legacy nybb EPSG:2263 definition
        projected = area.set_crs("EPSG:6539", allow_override=True).to_crs(crs)
    return projected[["geometry"]].copy()


def load_points(args, area, log):
    W = I.W
    df = W.read_flickr_aq_csv(args.input)
    log["input_rows"] = len(df)
    df = I.adapt_prediction_columns(df)
    missing = [c for c in AQS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing AQ columns: {missing}")
    widths = [f"{a}" for a in AQS if {f"lower_{a}", f"upper_{a}"}.issubset(df.columns)]
    if len(widths) == len(AQS):
        df[VAR] = np.mean([pd.to_numeric(df[f"upper_{a}"], errors="coerce") - pd.to_numeric(df[f"lower_{a}"], errors="coerce")
                           for a in AQS], axis=0)
    df = W.add_temporal_fields(df)
    df = W.drop_rows_without_aq_values(df, AQS)
    pts = W.make_points_gdf(df, args.projected_crs)
    pts = pts[pts.geometry.within(area.geometry.union_all())].copy()
    log["in_study_area"] = len(pts)
    if args.source == "flickr" and args.thin_m > 0 and "owner" in pts.columns:
        key = pd.DataFrame({
            "o": pts["owner"].astype(str).values, "d": pts["date"].astype(str).values,
            "x": np.floor(pts.geometry.x.to_numpy() / args.thin_m).astype("int64"),
            "y": np.floor(pts.geometry.y.to_numpy() / args.thin_m).astype("int64"),
        })
        pts = pts[~key.duplicated().to_numpy()].copy()
        log[f"after_thinning_{args.thin_m:g}m"] = len(pts)
    return pts


def pano_adjust(pts, cols, outdir: Path, log):
    """Remove the panorama offset: in cells and years that have both, a panorama (mean of its 4 views) predicts a
    different level than a single photo. The offset per AQ is the weighted mean of (panorama mean - photo mean) over
    those cell-years (weight = harmonic mean of the two counts) and is subtracted from every panorama."""
    pano = pts["is_pano"].astype(str).str.lower().isin(["true", "1"])
    if not pano.any() or "cell_id" not in pts.columns:
        return pts
    key = [pts["cell_id"].astype(str), pts["year"]]
    rows = []
    for c in cols:
        v = pd.to_numeric(pts[c], errors="coerce")
        g = pd.DataFrame({"v": v, "p": pano}).groupby(key + [pano])["v"].agg(["mean", "size"]).unstack()
        g = g.dropna()
        if g.empty:
            continue
        w = 2 / (1 / g[("size", True)] + 1 / g[("size", False)])
        d = g[("mean", True)] - g[("mean", False)]
        off = float((w * d).sum() / w.sum())
        pts.loc[pano, c] = v[pano] - off
        rows.append({"AQ": c, "panorama_offset_removed": off, "cell_years_with_both": len(g),
                     "panoramas": int(pano.sum())})
    pd.DataFrame(rows).round(4).to_csv(outdir / "panorama_offset_removed.csv", index=False)
    log["panorama_offset_removed"] = {r["AQ"]: round(r["panorama_offset_removed"], 4) for r in rows}
    return pts


def year_adjust(pts, cols, outdir: Path):
    """Remove the city-wide year effect: value - year mean + overall mean."""
    effects = {}
    for c in cols:
        v = pd.to_numeric(pts[c], errors="coerce")
        shift = v.groupby(pts["year"]).transform("mean") - v.mean()
        pts[c] = v - shift
        effects[c] = v.groupby(pts["year"]).mean() - v.mean()
    eff = pd.DataFrame(effects)
    eff.insert(0, "photos", pts.groupby("year").size())
    eff.index.name = "year"
    eff.round(4).to_csv(outdir / "year_effects_removed.csv")
    return pts


# ---------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------

def hex_results(args, points_hex, cols=None):
    """Gi* per season x variable on hexagon means."""
    W = I.W
    out = {}
    for season in W.SEASON_ORDER:
        sub = points_hex[points_hex["season"].eq(season)]
        for c in (cols or AQS):
            res, _ = I.getis_ord_gi_star_hex(sub[["hex_id", c, "geometry"]], c, 250, min_features=args.min_hex_n)
            if res.empty or "gi_z" not in res.columns:
                continue
            res = res.rename(columns={c: "hex_mean"})
            res["gi_bin"] = res["gi_bin"].astype(int)
            out[(season, c)] = (res, int(len(sub)))
    return out


ROW_LABEL = {"ISOPls": "ISO pleasantness", "ISOEvs": "ISO eventfulness"}


def plot_figure_1(results, boundary, extent, outpath, title, rows_=None):
    """Layout of the original Figure 1 (AQ rows x season columns), drawn on hexagons."""
    from matplotlib.patches import Patch

    W = I.W
    colors, labels = W.HOTSPOT_COLORS, W.HOTSPOT_LABELS
    seasons = list(W.SEASON_ORDER)
    rows_ = rows_ or AQS
    fig, axes = plt.subplots(len(rows_), len(seasons), figsize=(3.6 * len(seasons), 3.15 * len(rows_)), squeeze=False)
    rows = []
    for r, aq in enumerate(rows_):
        for c, season in enumerate(seasons):
            ax = axes[r, c]
            W.apply_map_context(ax, boundary=boundary, extent=extent, base_layers=None)
            res, n_photos = results.get((season, aq), (None, 0))
            hot = cold = 0
            if res is not None:
                b_ = res["gi_bin"].to_numpy()
                res[b_ == 0].plot(ax=ax, facecolor=colors[0], edgecolor="#d9d9d9", linewidth=0.15, zorder=1.0)
                for b in [1, -1, 2, -2, 3, -3]:
                    sel = res[b_ == b]
                    if not sel.empty:
                        sel.plot(ax=ax, facecolor=colors[b], edgecolor="#3b3b3b" if abs(b) >= 2 else "none",
                                 linewidth=0.25, zorder=2.5)
                hot, cold = int((b_ >= 2).sum()), int((b_ <= -2).sum())
                rows.append({"AQ": aq, "season": season, "n_photos": n_photos, "n_hexes": len(res),
                             **{labels[b]: int((b_ == b).sum()) for b in [3, 2, 1, -1, -2, -3]}})
            label = f"95%/99%: {hot} hot, {cold} cold" if hot or cold else "No 95%/99% clusters"
            ax.text(0.03, 0.97, label, transform=ax.transAxes, ha="left", va="top", fontsize=7,
                    color="#222222" if hot or cold else "#777777",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.4}, zorder=4)
            ax.text(0.97, 0.04, f"n={n_photos:,}\nhexagons={0 if res is None else len(res):,}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.5, color="#222222",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.6}, zorder=4)
            if r == 0:
                ax.set_title(season, fontsize=12, fontweight="bold", pad=6)
            if c == 0:
                ax.text(-0.055, 0.5, ROW_LABEL.get(aq, aq), transform=ax.transAxes, ha="right", va="center", fontsize=11,
                        fontweight="bold", rotation=90 if aq in ROW_LABEL else 0)
    handles = [Patch(facecolor=colors[b], edgecolor="#3b3b3b" if abs(b) >= 2 else "#d9d9d9", linewidth=0.4,
                     label=labels[b]) for b in [3, 2, 1, 0, -1, -2, -3]]
    short = len(rows_) <= 3
    fig.suptitle(title, fontsize=14 if short else 16, y=1.0 if short else 0.985)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0 if short else 0.009), ncol=7 if short else 4,
               fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.1 if short else 0.05, top=0.88 if short else 0.945,
                        wspace=0.025, hspace=0.08)
    W.add_figure_north_arrow_and_scale_bar(fig, axes[0, 0], extent)
    W.savefig(outpath)
    return pd.DataFrame(rows)


def figure_s1(args, pts, boundary, extent, area, outdir: Path, log):
    """Appendix: hot / cold spots of each of the 8 AQs by season."""
    W = I.W
    # the grid is anchored to the study area, so every source uses the same hexagons
    hexgrid = W.create_hex_grid(area.total_bounds, args.hex_size, args.projected_crs)
    points_hex, used = W.assign_hex_ids(pts, hexgrid)
    clipped = used.copy()
    clipped["geometry"] = clipped.geometry.intersection(area.geometry.union_all())
    clipped = clipped[~clipped.geometry.is_empty]
    I.STATE["run"] = {"points_hex": points_hex, "aq_cols": AQS}
    I.STATE["hex_geoms"] = clipped.set_index("hex_id").geometry
    results = hex_results(args, points_hex, AQS)
    title = f"Hexagon-level Gi* AQ hot/cold spots by season ({args.hex_size:g} m hexagons, FDR-adjusted)"
    counts = plot_figure_1(results, boundary, extent, outdir / "figure_S1_hexagon_gi_star_aq_hotspots_by_season.pdf",
                           title, AQS)
    counts.to_csv(outdir / "figure_S1_counts.csv", index=False)
    table = pd.concat([res.drop(columns="geometry").assign(season=s_, AQ=c) for (s_, c), (res, _) in results.items()])
    table.round(5).to_csv(outdir / "figure_S1_hexagon_results.csv", index=False)
    log["figure_S1_hot_cold_95"] = int((table["gi_bin"].abs() >= 2).sum())


# ---------------------------------------------------------------------
# Figure 1: AQ hot / cold spots + soundscape variability
# ---------------------------------------------------------------------

def figure_1(args, pts, boundary, extent, area, outdir: Path, log, limits=None):
    """Rows: Gi* hot/cold spots of ISO pleasantness and eventfulness; hexagon means and Gi* of soundscape variability
    and of residual variability. Columns: all seasons, then each season.
    limits: {column: (lo, hi)} colour limits shared by all sources."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch

    W = I.W
    hexgrid = W.create_hex_grid(area.total_bounds, args.hex_size, args.projected_crs)
    points_hex, used = W.assign_hex_ids(pts, hexgrid)
    clipped = used.copy()
    clipped["geometry"] = clipped.geometry.intersection(area.geometry.union_all())
    clipped = clipped[~clipped.geometry.is_empty]
    iso = [c for c in ["ISOPls", "ISOEvs"] if c in points_hex.columns]
    vcols = [c for c in [VAR, VARR] if c in points_hex.columns]
    I.STATE["run"] = {"points_hex": points_hex, "aq_cols": iso + vcols}
    I.STATE["hex_geoms"] = clipped.set_index("hex_id").geometry
    cols = [("All seasons", points_hex)] + [(s, points_hex[points_hex["season"].eq(s)]) for s in W.SEASON_ORDER]
    results = {}
    for v in iso + vcols:
        for name, sub in cols:
            res, _ = I.getis_ord_gi_star_hex(sub[["hex_id", v, "geometry"]], v, 250, min_features=args.min_hex_n)
            if res.empty or "gi_z" not in res.columns:
                continue
            res = res.rename(columns={v: "hex_mean"})
            res["gi_bin"] = res["gi_bin"].astype(int)
            results[(v, name)] = (res, len(sub))
    limits = dict(limits or {})
    for v in vcols:
        if v not in limits:
            m = pd.concat([r["hex_mean"] for (vv, _), (r, _n) in results.items() if vv == v])
            limits[v] = (float(m.quantile(0.02)), float(m.quantile(0.98)))
    colors, labels = W.HOTSPOT_COLORS, W.HOTSPOT_LABELS
    row_names = {"ISOPls": "ISO pleasantness", "ISOEvs": "ISO eventfulness", VAR: "Variability",
                 VARR: "Residual variability"}
    def draw(spec, path, title):
        nrow = len(spec)
        fig, axes = plt.subplots(nrow, len(cols), figsize=(3.6 * len(cols), 3.3 * nrow), squeeze=False)
        rows = []
        for r, (v, kind) in enumerate(spec):
            cmap = "viridis" if v == VAR else "PuOr_r"
            for c, (name, _) in enumerate(cols):
                res, n = results.get((v, name), (None, 0))
                ax = axes[r, c]
                W.apply_map_context(ax, boundary=boundary, extent=extent, base_layers=None)
                if r == 0:
                    first = next((results[(vv, name)] for vv, _k in spec if (vv, name) in results), None)
                    ax.text(0.5, 1.09, name, transform=ax.transAxes, ha="center", va="bottom", fontsize=12,
                            fontweight="bold")
                    if first is not None:
                        ax.text(0.5, 1.02, f"n = {first[1]:,} photos, {len(first[0]):,} hexagons",
                                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color="#333333")
                if c == 0:
                    lab = row_names[v] + (":\nhexagon mean" if kind == "mean" else "")
                    ax.text(-0.055, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=10,
                            fontweight="bold", rotation=90)
                if res is None:
                    continue
                if kind == "mean":
                    res.plot(ax=ax, column="hex_mean", cmap=cmap, norm=Normalize(*limits[v]), edgecolor="none", zorder=2)
                else:
                    b_ = res["gi_bin"].to_numpy()
                    res[b_ == 0].plot(ax=ax, facecolor=colors[0], edgecolor="#d9d9d9", linewidth=0.15, zorder=1.0)
                    for b in [1, -1, 2, -2, 3, -3]:
                        sel = res[b_ == b]
                        if not sel.empty:
                            sel.plot(ax=ax, facecolor=colors[b], edgecolor="#3b3b3b" if abs(b) >= 2 else "none",
                                     linewidth=0.25, zorder=2.5)
                    hot, cold = int((b_ >= 2).sum()), int((b_ <= -2).sum())
                    words = ("hot", "cold") if v in iso else ("more variable", "less variable")
                    ax.text(0.5, -0.01, f"95%/99%: {hot} {words[0]}, {cold} {words[1]}", transform=ax.transAxes,
                            ha="center", va="top", fontsize=8, color="#222222", clip_on=False)
                    rows.append({"variable": v, "season": name, "n_photos": n, "n_hexes": len(res),
                                 "mean": float(res["hex_mean"].mean()), "sd_hex_means": float(res["hex_mean"].std()),
                                 **{labels[b]: int((b_ == b).sum()) for b in [3, 2, 1, -1, -2, -3]}})
        has_bar = any(k == "mean" for _, k in spec)
        fig.subplots_adjust(left=0.05, right=0.93 if has_bar else 0.995, bottom=0.04 + 0.04 / nrow + (0.025 if any(k == "spots" for _, k in spec) else 0),
                            top=1 - 0.26 / nrow, wspace=0.025, hspace=0.2 if any(k == "spots" for _, k in spec) else 0.12)
        for v in [v for v, k in spec if k == "mean"]:
            pos = axes[spec.index((v, "mean")), -1].get_position()
            cax = fig.add_axes([0.945, pos.y0 + 0.1 * pos.height, 0.008, 0.8 * pos.height])
            fig.colorbar(ScalarMappable(norm=Normalize(*limits[v]), cmap="viridis" if v == VAR else "PuOr_r"), cax=cax,
                         label="Mean 80% range width (1-5)" if v == VAR else "Residual variability (1-5)")
        hot_lab = {3: "Hot spot / more variable 99%", 2: "Hot spot / more variable 95%", 1: "Hot spot / more variable 90%",
                   0: "Not significant", -1: "Cold spot / less variable 90%", -2: "Cold spot / less variable 95%",
                   -3: "Cold spot / less variable 99%"}
        handles = [Patch(facecolor=colors[b], edgecolor="#3b3b3b" if abs(b) >= 2 else "#d9d9d9", linewidth=0.4,
                         label=hot_lab[b]) for b in [3, 2, 1, 0, -1, -2, -3]]
        if any(k == "spots" for _, k in spec):
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, frameon=False)
        fig.suptitle(title, fontsize=13, y=0.995)
        W.add_figure_north_arrow_and_scale_bar(fig, axes[0, 0], extent)
        W.savefig(path)
        return rows

    spots = [(v, "spots") for v in iso + vcols]
    rows = draw(spots, outdir / "figure_1_hexagon_aq_and_variability_by_season.pdf",
                "Soundscape by season: hot and cold spots of ISO pleasantness / eventfulness and of soundscape "
                f"variability (width of the photos' 80% AQ ranges) ({args.hex_size:g} m hexagons; Gi* with FDR)")
    pd.DataFrame(rows).round(4).to_csv(outdir / "figure_1_counts.csv", index=False)
    if vcols:
        draw([(v, "mean") for v in vcols], outdir / "figure_S2_hexagon_variability_means_by_season.pdf",
             f"Soundscape variability: hexagon means ({args.hex_size:g} m hexagons, >= {args.min_hex_n} photos)")
    table = pd.concat([res.drop(columns="geometry").assign(variable=v, season=k) for (v, k), (res, _) in results.items()])
    table.round(5).to_csv(outdir / "figure_1_hexagon_results.csv", index=False)
    log["figure_1_hexagons"] = int(points_hex["hex_id"].nunique())
    log["figure_1_hot_cold_95"] = {v: int((table[table["variable"].eq(v) & ~table["season"].eq("All seasons")]["gi_bin"]
                                           .abs() >= 2).sum()) for v in iso + vcols}
    log["figure_1_color_limits"] = {k: [round(x, 4) for x in lim] for k, lim in limits.items()}
    return limits


# ---------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------

def load_blocks(args, area, crs):
    kw = {"layer": args.census_layer} if args.census_layer else {}
    blocks = gpd.read_file(args.census_blocks, **kw)
    idcol = next((c for c in ["geoid", "GEOID20", "GEOID", "geoid20"] if c in blocks.columns), None)
    if idcol is None:
        raise RuntimeError("Census block file needs a geoid / GEOID20 column.")
    blocks = blocks.rename(columns={idcol: "geoid"})[["geoid", "geometry"]].drop_duplicates("geoid")
    blocks["geoid"] = blocks["geoid"].astype(str)
    blocks = blocks.to_crs(crs)
    return blocks[blocks.geometry.intersects(area.geometry.union_all())].copy()


def block_contexts(args, pts, blocks):
    joined = gpd.sjoin(pts.drop(columns=["index_left", "index_right"], errors="ignore"),
                       blocks, how="inner", predicate="within").drop(columns="index_right", errors="ignore")
    base = joined.groupby("geoid")[AQS].mean().rename(columns={c: f"{c}_baseline" for c in AQS})
    key = ["geoid", "season", "time_of_day4"]
    g = joined.groupby(key)
    ctx = g[AQS].mean()
    ctx["n_group"] = g.size()
    ctx = ctx.reset_index().merge(base.reset_index(), on="geoid", how="left")
    ctx["n_block"] = ctx["geoid"].map(joined.groupby("geoid").size())
    for c in AQS:
        ctx[f"{c}_resid"] = ctx[c] - ctx[f"{c}_baseline"]
        ctx[f"{c}_pct_resid"] = ctx[f"{c}_resid"] / ctx[f"{c}_baseline"].replace(0, np.nan) * 100
    return joined, ctx


# Types come from where a hexagon-context's residual profile sits on the ISO circumplex (ISO/TS 12913-3),
# computed from its 8 percent residuals: the direction says how the hexagon's sound differs in that season and
# time of day from its own average, the length says by how much.
TYPE_STYLE: dict[int, tuple[str, str]] = {}


def circumplex(profile: pd.Series) -> tuple[float, float]:
    g = lambda a: float(profile[f"{a}_pct_resid"])  # noqa: E731
    c = math.cos(math.radians(45))
    p = (g("pleasant") - g("annoying")) + c * (g("calm") - g("chaotic")) + c * (g("vibrant") - g("monotonous"))
    e = (g("eventful") - g("uneventful")) + c * (g("chaotic") - g("calm")) + c * (g("vibrant") - g("monotonous"))
    return p, e


QUADRANTS = {  # id: (name, colour); ISO circumplex quadrants of the shift from the hexagon's own average
    1: ("More peaceful than usual", "#6A3D9A"),    # more pleasant, less eventful
    2: ("More lively than usual", "#E6AB02"),      # more pleasant, more eventful
    3: ("More stressful than usual", "#C51B7D"),   # less pleasant, more eventful
    4: ("More boring than usual", "#3182BD"),      # less pleasant, less eventful
    5: ("Close to usual", "#BDBDBD"),
}


def classify_contexts(usable, close_threshold):
    """Give every unit-context a type from its own residual profile, without clustering: its position on the ISO
    circumplex (ISO pleasantness / eventfulness of the 8 percent residuals). A shift shorter than close_threshold
    (percent) is 'Close to usual'; otherwise the quadrant gives More peaceful (P+, E-), More lively (P+, E+), More stressful
    (P-, E+) or More boring (P-, E-) than usual. The same rule applies to every source."""
    usable = usable.copy()
    pe = np.array([circumplex(r) for _, r in usable.iterrows()])
    usable["iso_pleasant_shift"], usable["iso_eventful_shift"] = pe[:, 0], pe[:, 1]
    usable["shift_size"] = np.hypot(pe[:, 0], pe[:, 1])
    p, e = pe[:, 0], pe[:, 1]
    q = np.where(p >= 0, np.where(e < 0, 1, 2), np.where(e >= 0, 3, 4))
    usable["cluster"] = np.where(usable["shift_size"] < close_threshold, 5, q)
    usable["cluster_type"] = usable["cluster"].map({k: v[0] for k, v in QUADRANTS.items()})
    TYPE_STYLE.clear()
    TYPE_STYLE.update(QUADRANTS)
    return usable


def hex_units(args, pts, area):
    """The Figure 1 hexagon grid, clipped to the study area, as units with a string id in 'geoid'."""
    W = I.W
    grid = W.create_hex_grid(area.total_bounds, args.hex_size, args.projected_crs)
    grid = grid[grid.geometry.intersects(area.geometry.union_all())].copy()
    grid["geometry"] = grid.geometry.intersection(area.geometry.union_all())
    grid = grid[~grid.geometry.is_empty]
    return gpd.GeoDataFrame({"geoid": grid["hex_id"].astype(str).to_numpy()}, geometry=grid.geometry.to_numpy(),
                            crs=grid.crs)


def fig2_contexts(args, pts, area, outdir: Path):
    """Unit x season x time-of-day residual profiles; returns what fig2_write needs."""
    hexes = args.fig2_unit == "hexagon"
    units = hex_units(args, pts, area) if hexes else load_blocks(args, area, args.projected_crs)
    tag, label = ("hexagon", "hexagons") if hexes else ("block", "blocks")
    joined, ctx = block_contexts(args, pts, units)
    ctx = ctx.rename(columns={"n_block": "n_unit"})
    ctx.round(5).to_csv(outdir / f"figure_2_{tag}_context_residuals.csv", index=False)
    # A unit photographed in only one context has a residual of 0 by construction.
    usable = ctx[ctx["n_group"].ge(args.min_group) & ctx["n_unit"].gt(ctx["n_group"])].copy()
    usable = usable[usable[[f"{c}_pct_resid" for c in AQS]].notna().sum(axis=1).ge(4)]
    if len(usable) < 12:
        raise RuntimeError(f"Only {len(usable)} {tag}-contexts with >= {args.min_group} photos.")
    return {"units": units, "joined": joined, "ctx": ctx, "usable": usable, "tag": tag, "label": label,
            "hexes": hexes, "title_unit": f"{args.hex_size:g} m hexagon" if hexes else "Census-block"}


def fig2_write(args, prep, usable, boundary, extent, outdir: Path, log, title_note=""):
    tag, label, units = prep["tag"], prep["label"], prep["units"]
    cols = ["geoid", "season", "time_of_day4", "cluster", "cluster_type", "n_group"] + [f"{c}_pct_resid" for c in AQS]
    extra = [c for c in ["iso_pleasant_shift", "iso_eventful_shift", "shift_size"]
             if c in usable.columns]
    clusters = usable[cols + extra]
    clusters.rename(columns={"geoid": "hex_id" if prep["hexes"] else "geoid"}).round(5).to_csv(
        outdir / f"figure_2_{tag}_clusters.csv", index=False)
    summary = usable.groupby(["season", "time_of_day4", "cluster", "cluster_type"]).agg(
        **{f"n_{label}": ("geoid", "count")}, total_group_photos=("n_group", "sum"), mean_n_group=("n_group", "mean"),
        **{f"mean_{c}_pct_resid": (f"{c}_pct_resid", "mean") for c in AQS},
    ).reset_index().rename(columns={"time_of_day4": "time_of_day"})
    summary.to_csv(outdir / "figure_2_cluster_summary.csv", index=False)
    prof = usable.groupby(["cluster", "cluster_type"]).agg(
        **{f"{tag}_contexts": ("geoid", "count"), label: ("geoid", "nunique")}, photos=("n_group", "sum"),
        **{f"mean_{c}_pct_resid": (f"{c}_pct_resid", "mean") for c in AQS},
    ).reset_index()
    prof.round(4).to_csv(outdir / "figure_2_archetype_profiles.csv", index=False)

    occupied = units[units["geoid"].isin(usable["geoid"])]
    occupied.to_file(outdir / f"figure_2_{label}.gpkg", layer=f"aq_{label}", driver="GPKG")
    present = set(usable["cluster"].astype(int))
    paper.CLUSTER_COLORS = {k: v[1] for k, v in TYPE_STYLE.items() if k in present}
    paper.plot_season_time_of_day_cluster_matrix(
        occupied, clusters, summary, boundary, extent,
        outdir / f"figure_2_{tag}_season_time_of_day_aq_response_types.pdf",
        unit_id_col="geoid", unit_label=label,
        figure_title=(f"{prep['title_unit'][0].upper()}{prep['title_unit'][1:]} season x time-of-day AQ response types"
                      f" (shift from each {tag}'s average; 'close to usual' < {args.close_threshold:g}%;"
                      f" >= {args.min_group} photos per {tag}-context)"),
        cluster_labels={k: v[0] for k, v in TYPE_STYLE.items()}, shared_profile=True,
    )
    log.update({
        "figure_2_unit": tag,
        f"figure_2_photos_in_{label}": int(len(prep["joined"])),
        f"figure_2_{tag}_contexts_all": int(len(prep["ctx"])),
        f"figure_2_{tag}_contexts_used": int(len(usable)),
        f"figure_2_{label}_used": int(usable["geoid"].nunique()),
        "figure_2_photos_per_used_context_median": float(usable["n_group"].median()),
        "figure_2_types": usable["cluster_type"].value_counts().to_dict(),
        "figure_2_type_rule": f"circumplex quadrant of the shift; 'Close to usual' if shift < {args.close_threshold:g}%",
        "figure_2_shift_size_median": round(float(usable["shift_size"].median()), 2),
    })


def figure_2(args, pts, boundary, extent, area, outdir: Path, log):
    prep = fig2_contexts(args, pts, area, outdir)
    usable = classify_contexts(prep["usable"], args.close_threshold)
    fig2_write(args, prep, usable, boundary, extent, outdir, log)


def figure_2_shared(args, runs, boundary, extent, area):
    """Figure 2 for every source in one run; the type rule is the same for all, so names mean the same thing."""
    for r in runs:
        prep = fig2_contexts(r["args"], r["pts"], area, r["outdir"])
        usable = classify_contexts(prep["usable"], args.close_threshold)
        fig2_write(r["args"], prep, usable, boundary, extent, r["outdir"], r["log"])


# ---------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True)
    p.add_argument("--source", choices=["flickr", "mapillary"], default="flickr")
    p.add_argument("--boundary", required=True, help="Study-area polygon (nybb.shp -> Manhattan, or any polygon file).")
    p.add_argument("--census-blocks", help="Census block polygons (geoid / GEOID20). Without it, Figure 2 is skipped.")
    p.add_argument("--census-layer", default=None)
    p.add_argument("--fig2-unit", choices=["hexagon", "block"], default="hexagon",
                   help="Figure 2 units: the Figure 1 hexagons (default) or Census blocks (needs --census-blocks).")
    p.add_argument("--outdir", default="output/pdf")
    p.add_argument("--projected-crs", default="EPSG:32618")
    p.add_argument("--hex-size", type=float, default=200)
    p.add_argument("--min-hex-n", type=int, default=3, help="Figure 1: photos per hexagon-season.")
    p.add_argument("--min-group", type=int, default=3, help="Figure 2: photos per block-context.")
    p.add_argument("--thin-m", type=float, default=50, help="Flickr burst thinning (owner x day x cell); 0 = off.")
    p.add_argument("--no-year-adjust", action="store_true")
    p.add_argument("--no-pano-adjust", action="store_true", help="Keep the panorama offset (Mapillary).")
    p.add_argument("--no-fdr", action="store_true")
    p.add_argument("--figures", nargs="+", choices=["1", "2", "S1"], default=["1", "2", "S1"])
    p.add_argument("--close-threshold", type=float, default=5.0,
                   help="Figure 2: a unit-context whose circumplex shift is below this (percent) is 'Close to usual'.")
    p.add_argument("--input2", help="A second source (e.g. Mapillary next to Flickr). Figure 2 then uses one set of "
                                     "types for both sources.")
    p.add_argument("--source2", choices=["flickr", "mapillary"])
    p.add_argument("--outdir2", help="Output folder for the second source.")
    args = p.parse_args(argv)
    if args.input2 and not (args.source2 and args.outdir2):
        p.error("--input2 needs --source2 and --outdir2")

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    I.W = fig_workflow
    I.ORIG["getis_ord_gi_star"] = I.W.getis_ord_gi_star
    I.W.getis_ord_gi_star = I.getis_ord_gi_star_hex
    area = load_study_area(Path(args.boundary), args.projected_crs)
    boundary = I.W.prepare_boundary_base(area, args.projected_crs)[["layer", "geometry"]].copy()
    extent = paper.padded_extent(boundary)

    sources = [(args.input, args.source, args.outdir)]
    if args.input2:
        sources.append((args.input2, args.source2, args.outdir2))
    runs = []
    for inp, src, out in sources:
        a = argparse.Namespace(**{**vars(args), "input": inp, "source": src, "outdir": out})
        outdir = Path(out)
        outdir.mkdir(parents=True, exist_ok=True)
        I.STATE.update(
            source=src, hotspot_unit="hex", hotspot_min_n=args.min_hex_n, hotspot_min_hexes=10,
            fdr=not args.no_fdr, ring_band=1.05 * math.sqrt(3) * args.hex_size,
        )
        log = {"input": str(inp), "source": src}
        pts = load_points(a, area, log)
        cols = AQS + [c for c in ["ISOPls", "ISOEvs", VAR] if c in pts.columns]
        if "is_pano" in pts.columns and not args.no_pano_adjust:
            pts = pano_adjust(pts, cols, outdir, log)
        log["pano_adjust"] = "is_pano" in pts.columns and not args.no_pano_adjust
        if not args.no_year_adjust:
            pts = year_adjust(pts, cols, outdir)
        log["year_adjust"] = not args.no_year_adjust
        if "S1" in args.figures:
            figure_s1(a, pts, boundary, extent, area, outdir, log)
        runs.append({"args": a, "pts": pts, "outdir": outdir, "log": log})

    if "1" in args.figures:
        withv = [r for r in runs if VAR in r["pts"].columns]
        if withv:
            # residual variability: one linear fit on the 8 AQs over all sources, so it means the same thing
            X = np.vstack([np.column_stack([np.ones(len(r["pts"]))] + [r["pts"][a].to_numpy(float) for a in AQS])
                           for r in withv])
            y = np.concatenate([r["pts"][VAR].to_numpy(float) for r in withv])
            ok = np.isfinite(X).all(1) & np.isfinite(y)
            coef = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
            for r in withv:
                Xr = np.column_stack([np.ones(len(r["pts"]))] + [r["pts"][a].to_numpy(float) for a in AQS])
                r["pts"][VARR] = r["pts"][VAR].to_numpy(float) - Xr @ coef + float(y[ok].mean())
                r["log"]["figure_1_residual_fit_r2"] = round(float(1 - np.var(y[ok] - X[ok] @ coef) / np.var(y[ok])), 4)
            # one colour scale per variable for all sources (2nd-98th percentile of their hexagon means)
            lim = {}
            for v in [VAR, VARR]:
                means = []
                for r in withv:
                    hg = I.W.create_hex_grid(area.total_bounds, args.hex_size, args.projected_crs)
                    ph, _ = I.W.assign_hex_ids(r["pts"], hg)
                    g = ph.groupby("hex_id")[v].agg(["mean", "size"])
                    means.append(g.loc[g["size"] >= args.min_hex_n, "mean"])
                m = pd.concat(means)
                lim[v] = (float(m.quantile(0.02)), float(m.quantile(0.98)))
        else:
            lim = {}
            print("No lower_/upper_ columns: Figure 1 shows the ISO rows only.")
        for r in runs:
            figure_1(r["args"], r["pts"], boundary, extent, area, r["outdir"], r["log"], limits=lim)

    if "2" in args.figures:
        if args.fig2_unit == "block" and not args.census_blocks:
            print("No --census-blocks: Figure 2 skipped.")
        elif len(runs) > 1:
            figure_2_shared(args, runs, boundary, extent, area)
        else:
            r = runs[0]
            figure_2(r["args"], r["pts"], boundary, extent, area, r["outdir"], r["log"])

    for r in runs:
        log_path = r["outdir"] / "paper_figures_log.json"
        log = r["log"]
        if log_path.exists():  # keep numbers from an earlier run of the other figure
            try:
                log = {**json.loads(log_path.read_text(encoding="utf-8")), **log}
            except ValueError:
                pass
        log_path.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
        print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
