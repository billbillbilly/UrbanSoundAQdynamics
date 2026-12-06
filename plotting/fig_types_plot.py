"""Parts of paper_results_workflow.py (F:/spatial_temporal_AQ/aq_analysis) that paper_figures.py uses, cut out unchanged."""
from __future__ import annotations

import argparse
import os
import shutil
import warnings
from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from PIL import Image, ImageDraw, ImageFont


AQ_ORDER = [
    "pleasant",
    "eventful",
    "chaotic",
    "vibrant",
    "uneventful",
    "calm",
    "annoying",
    "monotonous",
]


SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]


TOD_ORDER = ["Morning", "Afternoon", "Evening-Night"]


CLUSTER_COLORS = {
    1: "#6A3D9A",
    2: "#E69F00",
    3: "#009E73",
    4: "#D1009F",
    5: "#CC79A7",
    6: "#56B4E9",
}


AQ_ARCHETYPE_LABELS = {
    1: "Restorative",
    2: "Lively-positive",
    3: "Activated-adverse",
    4: "Near-baseline subdued",
}


BOUNDARY_COLOR = "#8f8f86"


def padded_extent(gdf: gpd.GeoDataFrame, pad_fraction: float = 0.035) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = gdf.total_bounds
    pad_x = (maxx - minx) * pad_fraction
    pad_y = (maxy - miny) * pad_fraction
    return minx - pad_x, maxx + pad_x, miny - pad_y, maxy + pad_y


def style_map_axis(ax, boundary: gpd.GeoDataFrame, extent: tuple[float, float, float, float]) -> None:
    if not boundary.empty:
        line_boundary = boundary[boundary.geom_type.isin(["LineString", "MultiLineString"])].copy()
        if line_boundary.empty:
            line_boundary = boundary.boundary
        line_boundary.plot(ax=ax, color=BOUNDARY_COLOR, linewidth=0.16, alpha=0.9, zorder=0)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")


def compute_shared_pca_projection(clusters: pd.DataFrame):
    """Project all context-hex AQ residual profiles into one comparable PCA space."""
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    feature_cols = [f"{aq}_pct_resid" for aq in AQ_ORDER]
    data = clusters.dropna(subset=["season", "time_of_day4", "cluster"]).copy()
    if data.empty:
        raise RuntimeError("No season-time AQ clusters are available for the PCA projection.")
    x = SimpleImputer(strategy="median").fit_transform(data[feature_cols])
    x = StandardScaler().fit_transform(x)
    pca = PCA(n_components=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        projection = pca.fit_transform(x)
    if not np.isfinite(projection).all():
        raise RuntimeError("The shared PCA projection contains non-finite coordinates.")
    data["PC1"] = projection[:, 0]
    data["PC2"] = projection[:, 1]
    return data, pca


def add_shared_cartographic_key(
    fig,
    reference_ax,
    extent: tuple[float, float, float, float],
    scale_length_m: float = 2000.0,
) -> None:
    """Add one scale bar and north arrow for maps sharing the same extent."""
    xmin, xmax, ymin, ymax = extent
    map_width = xmax - xmin
    if map_width <= 0 or ymax <= ymin:
        return

    length = min(float(scale_length_m), map_width * 0.42)
    bar_width = reference_ax.get_position().width * length / map_width
    x0 = 0.835
    y0 = 0.030
    tick = 0.0032
    for xs, ys, linewidth in [
        ([x0, x0 + bar_width], [y0, y0], 1.45),
        ([x0, x0], [y0 - tick, y0 + tick], 1.05),
        ([x0 + bar_width, x0 + bar_width], [y0 - tick, y0 + tick], 1.05),
    ]:
        fig.add_artist(
            Line2D(
                xs,
                ys,
                transform=fig.transFigure,
                color="#202020",
                linewidth=linewidth,
                solid_capstyle="butt",
                zorder=20,
            )
        )
    label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    fig.text(
        x0 + bar_width / 2,
        y0 + 0.006,
        label,
        ha="center",
        va="bottom",
        fontsize=8,
        color="#202020",
        zorder=21,
    )

    arrow_x = x0 + bar_width + 0.025
    fig.add_artist(
        FancyArrowPatch(
            (arrow_x, y0 - 0.004),
            (arrow_x, y0 + 0.019),
            transform=fig.transFigure,
            arrowstyle="-|>",
            color="#202020",
            linewidth=1.1,
            mutation_scale=9,
            zorder=20,
        )
    )
    fig.text(
        arrow_x,
        y0 + 0.021,
        "N",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color="#202020",
        zorder=21,
    )


def plot_season_time_of_day_cluster_matrix(
    spatial_units: gpd.GeoDataFrame,
    clusters: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    boundary: gpd.GeoDataFrame,
    extent: tuple[float, float, float, float],
    outpath: Path,
    unit_id_col: str = "hex_id",
    unit_label: str = "hex",
    figure_title: str = "Season x time-of-day AQ temporal-response clusters",
    cluster_labels: dict[int, str] | None = None,
    shared_profile: bool = False,
) -> None:
    pca_data, pca = compute_shared_pca_projection(clusters)
    xpad = max((pca_data["PC1"].max() - pca_data["PC1"].min()) * 0.05, 0.5)
    ypad = max((pca_data["PC2"].max() - pca_data["PC2"].min()) * 0.05, 0.5)
    pca_xlim = (pca_data["PC1"].min() - xpad, pca_data["PC1"].max() + xpad)
    pca_ylim = (pca_data["PC2"].min() - ypad, pca_data["PC2"].max() + ypad)
    pca_xticks = np.arange(
        np.ceil(pca_xlim[0] / 2.5) * 2.5,
        np.floor(pca_xlim[1] / 2.5) * 2.5 + 0.01,
        2.5,
    )
    pca_yticks = np.arange(
        np.ceil(pca_ylim[0] / 2.0) * 2.0,
        np.floor(pca_ylim[1] / 2.0) * 2.0 + 0.01,
        2.0,
    )
    profile_cols = [f"mean_{aq}_pct_resid" for aq in AQ_ORDER]
    cluster_feature_cols = [f"{aq}_pct_resid" for aq in AQ_ORDER]
    if shared_profile:
        shared_profile_data = (
            clusters.groupby("cluster")[cluster_feature_cols]
            .mean()
            .reset_index()
            .sort_values("cluster")
        )
        profile_values = shared_profile_data[cluster_feature_cols].to_numpy(dtype=float)
    else:
        shared_profile_data = pd.DataFrame()
        profile_values = cluster_summary[profile_cols].to_numpy(dtype=float)
    vmax = float(np.nanmax(np.abs(profile_values))) if profile_values.size else 10.0
    vmax = max(5.0, float(np.ceil(vmax / 5.0) * 5.0))

    fig = plt.figure(figsize=(27, 19 if shared_profile else 22))
    outer = fig.add_gridspec(
        len(TOD_ORDER),
        len(SEASON_ORDER),
        left=0.025,
        right=0.965,
        top=0.965,
        bottom=0.225 if shared_profile else 0.075,
        wspace=0.06,
        hspace=0.11,
    )
    reference_map_ax = None
    for r, tod in enumerate(TOD_ORDER):
        for c, season in enumerate(SEASON_ORDER):
            if shared_profile:
                inner = outer[r, c].subgridspec(
                    2,
                    1,
                    height_ratios=[0.18, 4.15],
                    hspace=0.08,
                )
            else:
                inner = outer[r, c].subgridspec(
                    3,
                    1,
                    height_ratios=[0.18, 4.15, 1.72],
                    hspace=0.16,
                )
            header_ax = fig.add_subplot(inner[0])
            header_ax.axis("off")
            if r == 0:
                header_ax.text(0.5, 0.35, season, ha="center", va="center", fontsize=13)
            visual_slot = inner[1].subgridspec(1, 2, width_ratios=[0.53, 0.47], wspace=0.035)
            ax = fig.add_subplot(visual_slot[0])
            if reference_map_ax is None:
                reference_map_ax = ax
            scatter_ax = fig.add_subplot(visual_slot[1])
            profile_ax = None
            if not shared_profile:
                profile_slot = inner[2].subgridspec(
                    1,
                    3,
                    width_ratios=[0.08, 0.84, 0.08],
                    wspace=0,
                )
                profile_ax = fig.add_subplot(profile_slot[1])
            style_map_axis(ax, boundary, extent)
            subset = clusters[clusters["season"].eq(season) & clusters["time_of_day4"].eq(tod)].copy()
            panel = spatial_units[[unit_id_col, "geometry"]].merge(
                subset, on=unit_id_col, how="inner"
            )
            cluster_ids = sorted(int(cluster_id) for cluster_id in panel["cluster"].dropna().unique())
            for cluster_id in cluster_ids:
                part = panel[panel["cluster"].eq(cluster_id)]
                if part.empty:
                    continue
                part.plot(
                    ax=ax,
                    facecolor=CLUSTER_COLORS.get(cluster_id, "#969696"),
                    edgecolor="none",
                    alpha=0.96,
                    zorder=1.4,
                )
            n_units = len(panel)
            n_photos = int(pd.to_numeric(panel.get("n_group", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
            ax.text(
                0.97,
                0.04,
                f"{unit_label}={n_units:,}\nphotos={n_photos:,}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 1.8},
            )
            if c == 0:
                ax.text(
                    -0.04,
                    0.5,
                    tod.replace("-", "/"),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=13,
                    fontweight="bold",
                )

            pca_panel = pca_data[
                pca_data["season"].eq(season) & pca_data["time_of_day4"].eq(tod)
            ].copy()
            scatter_ax.axhline(0, color="#dddddd", linewidth=0.45, zorder=0)
            scatter_ax.axvline(0, color="#dddddd", linewidth=0.45, zorder=0)
            for cluster_id in sorted(
                pd.to_numeric(pca_panel["cluster"], errors="coerce").dropna().astype(int).unique()
            ):
                part = pca_panel[pca_panel["cluster"].eq(cluster_id)]
                sizes = 7 + 0.75 * np.sqrt(
                    pd.to_numeric(part["n_group"], errors="coerce").fillna(1).clip(lower=1)
                )
                scatter_ax.scatter(
                    part["PC1"],
                    part["PC2"],
                    s=sizes,
                    color=CLUSTER_COLORS.get(cluster_id, "#777777"),
                    alpha=0.76,
                    edgecolors="white",
                    linewidths=0.18,
                    zorder=2,
                )
            scatter_ax.set_xlim(*pca_xlim)
            scatter_ax.set_ylim(*pca_ylim)
            scatter_ax.set_box_aspect(1)
            scatter_ax.set_title("PCA", fontsize=7.5, pad=3)
            scatter_ax.set_xticks(pca_xticks)
            scatter_ax.set_yticks(pca_yticks)
            scatter_ax.tick_params(labelsize=5.2, length=1.5, pad=1.5, color="#777777")
            scatter_ax.set_xlabel(
                f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)",
                fontsize=6,
                labelpad=2,
            )
            scatter_ax.text(
                0.03,
                0.96,
                f"{unit_label}={len(pca_panel):,}; k={pca_panel['cluster'].nunique()}",
                transform=scatter_ax.transAxes,
                ha="left",
                va="top",
                fontsize=5.7,
                color="#444444",
            )
            scatter_ax.set_ylabel(
                f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)",
                fontsize=6,
                labelpad=2,
            )
            for spine in scatter_ax.spines.values():
                spine.set_color("#bdbdbd")
                spine.set_linewidth(0.45)

            if profile_ax is not None:
                profile = cluster_summary[
                    cluster_summary["season"].eq(season)
                    & cluster_summary["time_of_day"].eq(tod)
                ].copy()
                profile = profile.sort_values("cluster")
                if profile.empty:
                    profile_ax.axis("off")
                    continue
                x = np.arange(len(AQ_ORDER), dtype=float)
                for _, profile_row in profile.iterrows():
                    cluster_id = int(profile_row["cluster"])
                    profile_ax.plot(
                        x,
                        profile_row[profile_cols].to_numpy(dtype=float),
                        color=CLUSTER_COLORS.get(cluster_id, "#777777"),
                        marker="o",
                        markersize=3.0,
                        markeredgecolor="white",
                        markeredgewidth=0.25,
                        linewidth=1.25,
                        alpha=0.95,
                        zorder=2,
                    )
                profile_ax.axhline(0, color="#555555", linewidth=0.55, zorder=1)
                profile_ax.set_xlim(-0.55, len(AQ_ORDER) - 0.45)
                profile_ax.set_ylim(-vmax, vmax)
                profile_ax.set_xticks(x)
                profile_ax.set_xticklabels(
                    AQ_ORDER,
                    rotation=45,
                    ha="right",
                    fontsize=10.0,
                )
                profile_ax.set_yticks([-vmax, 0, vmax])
                if c == 0:
                    profile_ax.set_ylabel("Mean residual (%)", fontsize=6.5, labelpad=2)
                    profile_ax.tick_params(axis="y", labelsize=5.5, length=1.5, pad=1)
                else:
                    profile_ax.set_yticklabels([])
                    profile_ax.tick_params(axis="y", length=1.5)
                profile_ax.tick_params(axis="x", length=0, pad=1)
                profile_ax.grid(axis="y", color="#e2e2e2", linewidth=0.4, zorder=0)
                for spine in profile_ax.spines.values():
                    spine.set_linewidth(0.4)
                    spine.set_color("#bdbdbd")

    if shared_profile and not shared_profile_data.empty:
        profile_ax = fig.add_axes([0.235, 0.055, 0.54, 0.115])
        x = np.arange(len(AQ_ORDER), dtype=float)
        for _, profile_row in shared_profile_data.iterrows():
            cluster_id = int(profile_row["cluster"])
            context_profiles = cluster_summary[
                pd.to_numeric(cluster_summary["cluster"], errors="coerce").eq(
                    cluster_id
                )
            ][profile_cols].to_numpy(dtype=float)
            if context_profiles.size:
                profile_ax.fill_between(
                    x,
                    np.nanmin(context_profiles, axis=0),
                    np.nanmax(context_profiles, axis=0),
                    color=CLUSTER_COLORS.get(cluster_id, "#777777"),
                    alpha=0.13,
                    linewidth=0,
                    zorder=1,
                )
            profile_ax.plot(
                x,
                profile_row[cluster_feature_cols].to_numpy(dtype=float),
                color=CLUSTER_COLORS.get(cluster_id, "#777777"),
                marker="o",
                markersize=5.0,
                markeredgecolor="white",
                markeredgewidth=0.4,
                linewidth=1.8,
                alpha=0.98,
                zorder=2,
            )
        profile_ax.axhline(0, color="#555555", linewidth=0.65, zorder=1)
        profile_ax.set_xlim(-0.35, len(AQ_ORDER) - 0.65)
        profile_ax.set_ylim(-vmax, vmax)
        profile_ax.set_xticks(x)
        profile_ax.set_xticklabels(AQ_ORDER, fontsize=10.0)
        profile_ax.set_ylabel("Mean residual (%)", fontsize=9)
        profile_ax.set_title(
            "Shared eight-AQ response-type profiles\n"
            "Lines: pooled means; shaded bands: min-max across 12 season-time contexts",
            fontsize=10.5,
            pad=4,
        )
        profile_ax.tick_params(axis="both", labelsize=8, length=2, pad=2)
        profile_ax.grid(axis="y", color="#e2e2e2", linewidth=0.45, zorder=0)
        for spine in profile_ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("#bdbdbd")

    cluster_labels = cluster_labels or {}
    handles = [
        Patch(
            facecolor=CLUSTER_COLORS[cluster_id],
            edgecolor="none",
            label=cluster_labels.get(cluster_id, f"Cluster {cluster_id}"),
        )
        for cluster_id in sorted(CLUSTER_COLORS)
        if cluster_id in set(pd.to_numeric(clusters["cluster"], errors="coerce").dropna().astype(int))
    ]
    fig.suptitle(figure_title, fontsize=20, y=0.993)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.025, 0.018), fontsize=9, frameon=True, ncol=6)
    if reference_map_ax is not None:
        add_shared_cartographic_key(fig, reference_map_ax, extent)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=280, bbox_inches="tight")
    plt.close()
    print(f"Saved {outpath}")

