"""Parts of spatiotemporal_soundscape_workflow.py (F:/spatial_temporal_AQ/aq_analysis) that paper_figures.py uses, cut out unchanged."""
from __future__ import annotations

import argparse
import ast
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Rectangle
from matplotlib.patches import FancyArrowPatch
from shapely.ops import polygonize
try:
    import geopandas as gpd
    from shapely.geometry import Polygon
except ModuleNotFoundError as exc:
    missing = exc.name or "a required geospatial package"
    sys.stderr.write(
        f"Missing dependency: {missing}\n"
        "Install the workflow dependencies with:\n"
        "  python -m pip install -r requirements.txt\n"
    )
    raise SystemExit(1) from exc


SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]


TOD_ORDER = ["Morning", "Afternoon", "Evening-Night"]


def read_flickr_aq_csv(path: str | Path) -> pd.DataFrame:
    """Read potentially messy Flickr CSV robustly."""
    path = Path(path)
    encodings = ["utf-8", "utf-8-sig", "latin1", "ISO-8859-1"]

    last_error = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, engine="python", on_bad_lines="skip")
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    raise RuntimeError(f"Could not read {path}. Last error: {last_error}")


def add_temporal_fields(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["datetaken"] = pd.to_datetime(df["datetaken"], errors="coerce")
    dropped_dates = df["datetaken"].isna().sum()
    if dropped_dates:
        print(f"Dropped {dropped_dates:,} row(s) with invalid or missing datetaken.")
    df = df.dropna(subset=["datetaken"]).copy()

    df["year"] = df["datetaken"].dt.year
    df["month"] = df["datetaken"].dt.month
    df["hour"] = df["datetaken"].dt.hour
    df["date"] = df["datetaken"].dt.date
    df["weekday"] = df["datetaken"].dt.day_name()
    df["is_weekend"] = df["datetaken"].dt.dayofweek >= 5
    df["weekpart"] = np.where(df["is_weekend"], "Weekend", "Weekday")

    def month_to_season(m: int) -> str:
        if m in [12, 1, 2]:
            return "Winter"
        if m in [3, 4, 5]:
            return "Spring"
        if m in [6, 7, 8]:
            return "Summer"
        return "Fall"

    def hour_to_tod(h: int) -> str:
        if 5 <= h < 12:
            return "Morning"
        if 12 <= h < 17:
            return "Afternoon"
        return "Evening-Night"

    df["season"] = df["month"].apply(month_to_season)
    df["time_of_day4"] = df["hour"].apply(hour_to_tod)
    # Preserve the narrower conventional night indicator for legacy analyses.
    df["is_night"] = (df["hour"] >= 21) | (df["hour"] < 5)

    # Useful for COVID-era sensitivity checks, if desired.
    df["period"] = pd.cut(
        df["year"],
        bins=[-np.inf, 2019, 2021, np.inf],
        labels=["pre_2020", "2020_2021", "post_2021"],
    )

    return df


def drop_rows_without_aq_values(df: pd.DataFrame, aq_cols: Sequence[str]) -> pd.DataFrame:
    before = len(df)
    out = df.dropna(subset=list(aq_cols), how="all").copy()
    dropped = before - len(out)
    if dropped:
        print(f"Dropped {dropped:,} row(s) with all AQ values missing.")
    return out


def make_points_gdf(df: pd.DataFrame, projected_crs: str) -> gpd.GeoDataFrame:
    df = df.copy()
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    dropped_coords = df[["lon", "lat"]].isna().any(axis=1).sum()
    if dropped_coords:
        print(f"Dropped {dropped_coords:,} row(s) with invalid or missing coordinates.")
    df = df.dropna(subset=["lon", "lat"]).copy()

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )
    return gdf.to_crs(projected_crs)


def create_hex_grid(
    bounds: tuple[float, float, float, float],
    hex_size: float,
    crs: str,
    buffer: float | None = None,
) -> gpd.GeoDataFrame:
    """
    Create pointy-top hexagons.

    hex_size is the radius from center to vertex, in CRS units.
    For EPSG:32618, units are meters.
    """
    minx, miny, maxx, maxy = bounds
    if buffer is None:
        buffer = hex_size * 2

    minx -= buffer
    miny -= buffer
    maxx += buffer
    maxy += buffer

    r = hex_size
    width = math.sqrt(3) * r
    height = 2 * r
    x_step = width
    y_step = 1.5 * r

    hexes = []
    ids = []
    row = 0
    y = miny
    hid = 0
    while y <= maxy + height:
        x_offset = width / 2 if row % 2 else 0
        x = minx + x_offset
        while x <= maxx + width:
            vertices = []
            for angle_deg in [30, 90, 150, 210, 270, 330]:
                angle = math.radians(angle_deg)
                vertices.append((x + r * math.cos(angle), y + r * math.sin(angle)))
            hexes.append(Polygon(vertices))
            ids.append(f"hex_{hid:06d}")
            hid += 1
            x += x_step
        y += y_step
        row += 1

    grid = gpd.GeoDataFrame({"hex_id": ids}, geometry=hexes, crs=crs)
    return grid


def assign_hex_ids(points: gpd.GeoDataFrame, hexgrid: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    points = points.drop(columns=["index_left", "index_right"], errors="ignore")
    joined = gpd.sjoin(
        points,
        hexgrid[["hex_id", "geometry"]],
        how="inner",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")

    used_hexes = hexgrid[hexgrid["hex_id"].isin(joined["hex_id"].unique())].copy()
    return joined, used_hexes


def prepare_boundary_base(boundary: gpd.GeoDataFrame, target_crs: str) -> gpd.GeoDataFrame:
    if boundary.empty:
        return boundary
    if boundary.crs is None:
        boundary = boundary.set_crs("EPSG:4326")
    boundary = boundary.to_crs(target_crs)

    polygon_part = boundary[boundary.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    line_part = boundary[boundary.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()

    fills = []
    if not polygon_part.empty:
        fills.append(
            gpd.GeoDataFrame(
                {"layer": ["land_fill"] * len(polygon_part)},
                geometry=list(polygon_part.geometry),
                crs=boundary.crs,
            )
        )
    if not line_part.empty:
        line_polys = list(polygonize(line_part.geometry))
        if line_polys:
            fills.append(
                gpd.GeoDataFrame(
                    {"layer": ["land_fill"] * len(line_polys)},
                    geometry=line_polys,
                    crs=boundary.crs,
                )
            )

    outlines = []
    if not polygon_part.empty:
        outlines.append(
            gpd.GeoDataFrame(
                {"layer": ["shoreline"] * len(polygon_part)},
                geometry=list(polygon_part.geometry.boundary),
                crs=boundary.crs,
            )
        )
    if not line_part.empty:
        outlines.append(
            gpd.GeoDataFrame(
                {"layer": ["shoreline"] * len(line_part)},
                geometry=list(line_part.geometry),
                crs=boundary.crs,
            )
        )

    parts = fills + outlines
    if not parts:
        return gpd.GeoDataFrame({"layer": []}, geometry=[], crs=boundary.crs)
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=boundary.crs)


def apply_map_context(
    ax,
    boundary: gpd.GeoDataFrame | None = None,
    extent: tuple[float, float, float, float] | None = None,
    base_layers: dict[str, gpd.GeoDataFrame] | None = None,
) -> None:
    if base_layers:
        local_water = base_layers.get("local_water")
        if local_water is not None and not local_water.empty:
            local_water.plot(ax=ax, color="#dbeaf3", edgecolor="none", alpha=0.85, zorder=-1.0)
        osm_water = base_layers.get("osm_water")
        if osm_water is not None and not osm_water.empty:
            osm_water.plot(ax=ax, color="#b9d8e8", linewidth=0.35, alpha=0.65, zorder=-0.8)
        osm_green = base_layers.get("osm_green")
        if osm_green is not None and not osm_green.empty:
            osm_green.plot(ax=ax, color="#d9ead3", edgecolor="none", alpha=0.6, zorder=-0.7)
        osm_roads = base_layers.get("osm_roads")
        if osm_roads is not None and not osm_roads.empty:
            osm_roads.plot(ax=ax, color="#d8d8d8", linewidth=0.18, alpha=0.45, zorder=-0.5)
        osm_rail = base_layers.get("osm_rail")
        if osm_rail is not None and not osm_rail.empty:
            osm_rail.plot(ax=ax, color="#b0b0b0", linewidth=0.3, alpha=0.55, zorder=-0.4)
    if boundary is not None and not boundary.empty:
        if "layer" in boundary.columns:
            land_fill = boundary[boundary["layer"].eq("land_fill")]
            shoreline = boundary[boundary["layer"].eq("shoreline")]
        else:
            land_fill = boundary.iloc[0:0]
            shoreline = boundary
        if not shoreline.empty:
            shoreline.plot(ax=ax, color="#858585", linewidth=0.65, alpha=0.92, zorder=0.4)
    if extent is not None:
        xmin, xmax, ymin, ymax = extent
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
    ax.set_axis_off()
    ax.set_aspect("equal")


def add_figure_north_arrow_and_scale_bar(
    fig,
    reference_ax,
    extent: tuple[float, float, float, float],
    scale_length_m: float = 2000.0,
) -> None:
    """Add a cartographic key in the figure margin, outside all map panels."""
    xmin, xmax, ymin, ymax = extent
    width = xmax - xmin
    if width <= 0 or ymax <= ymin:
        return

    length = min(float(scale_length_m), width * 0.42)
    panel_width = reference_ax.get_position().width
    bar_width = panel_width * length / width
    x0 = 0.018
    y0 = 0.023
    tick = 0.003
    for xs, ys, linewidth in [
        ([x0, x0 + bar_width], [y0, y0], 1.35),
        ([x0, x0], [y0 - tick, y0 + tick], 1.0),
        ([x0 + bar_width, x0 + bar_width], [y0 - tick, y0 + tick], 1.0),
    ]:
        fig.add_artist(Line2D(
            xs,
            ys,
            transform=fig.transFigure,
            color="#202020",
            linewidth=linewidth,
            solid_capstyle="butt",
            zorder=20,
        ))
    label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    fig.text(
        x0 + bar_width / 2,
        y0 + 0.006,
        label,
        ha="center",
        va="bottom",
        fontsize=7,
        color="#202020",
        zorder=21,
    )

    arrow_x = x0 + bar_width + 0.024
    fig.add_artist(FancyArrowPatch(
        (arrow_x, y0 - 0.004),
        (arrow_x, y0 + 0.016),
        transform=fig.transFigure,
        arrowstyle="-|>",
        color="#202020",
        linewidth=1.0,
        mutation_scale=8,
        zorder=20,
    ))
    fig.text(
        arrow_x,
        y0 + 0.018,
        "N",
        ha="center",
        va="bottom",
        fontsize=7,
        fontweight="bold",
        color="#202020",
        zorder=21,
    )


def savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


HOTSPOT_COLORS = {
    3: "#a50026",
    2: "#d73027",
    1: "#f46d43",
    0: "#f2f2f2",
    -1: "#74add1",
    -2: "#4575b4",
    -3: "#313695",
}


HOTSPOT_LABELS = {
    3: "Hot spot 99%",
    2: "Hot spot 95%",
    1: "Hot spot 90%",
    0: "Not significant",
    -1: "Cold spot 90%",
    -2: "Cold spot 95%",
    -3: "Cold spot 99%",
}


def two_sided_normal_pvalue(z: np.ndarray) -> np.ndarray:
    return np.vectorize(lambda value: math.erfc(abs(value) / math.sqrt(2)))(z)


def gi_bin_from_z_p(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    bins = np.zeros(len(z), dtype=int)
    positive = z > 0
    negative = z < 0
    bins[positive & (p <= 0.10)] = 1
    bins[positive & (p <= 0.05)] = 2
    bins[positive & (p <= 0.01)] = 3
    bins[negative & (p <= 0.10)] = -1
    bins[negative & (p <= 0.05)] = -2
    bins[negative & (p <= 0.01)] = -3
    return bins


def getis_ord_gi_star(
    gdf: gpd.GeoDataFrame,
    value_col: str,
    distance_band_m: float | None = None,
    target_neighbors: int = 8,
    min_features: int = 30,
    weights=None,
    neighbor_counts: np.ndarray | None = None,
) -> tuple[gpd.GeoDataFrame, float]:
    data = gdf.copy()
    data[value_col] = pd.to_numeric(data[value_col], errors="coerce")
    data = data.dropna(subset=[value_col, "geometry"]).copy()
    if len(data) < min_features or data[value_col].nunique(dropna=True) < 2:
        data["gi_z"] = np.nan
        data["gi_p"] = np.nan
        data["gi_bin"] = 0
        return data, np.nan

    try:
        from esda.getisord import G_Local
        from libpysal.weights import DistanceBand
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Getis-Ord Gi* hotspot maps require libpysal and esda. Install dependencies with:\n"
            "  python -m pip install -r requirements.txt"
        ) from exc

    centroids = data.geometry.centroid
    xy = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
    values = data[value_col].to_numpy(dtype=float)
    n = len(values)

    if weights is not None:
        distance_band = (
            float(distance_band_m) if distance_band_m is not None else np.nan
        )
    elif distance_band_m is None:
        from scipy.spatial import cKDTree

        tree = cKDTree(xy)
        k = min(target_neighbors + 1, n)
        distances, _ = tree.query(xy, k=k)
        distances = np.asarray(distances)
        if distances.ndim == 1:
            distance_band = float(np.nanmax(distances))
        else:
            target_dist = distances[:, -1]
            nearest_dist = distances[:, 1] if distances.shape[1] > 1 else distances[:, 0]
            distance_band = float(max(np.nanmedian(target_dist), np.nanmax(nearest_dist)))
    else:
        distance_band = float(distance_band_m)
    if weights is None and (not np.isfinite(distance_band) or distance_band <= 0):
        data["gi_z"] = np.nan
        data["gi_p"] = np.nan
        data["gi_bin"] = 0
        return data, np.nan

    if weights is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            weights = DistanceBand.from_dataframe(
                data,
                threshold=distance_band,
                binary=True,
                silence_warnings=True,
            )
    if neighbor_counts is None:
        neighbor_counts = np.array([len(weights.neighbors.get(i, [])) for i in range(n)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gi = G_Local(
            values,
            weights,
            transform="B",
            permutations=0,
            star=True,
            n_jobs=1,
            island_weight=0,
        )
    z_scores = np.asarray(gi.Zs, dtype=float)
    p_values = two_sided_normal_pvalue(z_scores)
    z_scores = np.where(neighbor_counts > 0, z_scores, np.nan)
    p_values = np.where(neighbor_counts > 0, p_values, np.nan)
    data["gi_z"] = z_scores
    data["gi_p"] = p_values
    data["gi_bin"] = gi_bin_from_z_p(z_scores, p_values)
    data["gi_distance_band_m"] = distance_band
    data["gi_neighbor_count"] = neighbor_counts
    return data, distance_band

