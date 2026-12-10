"""Step 4: spatio-temporal stratified sample of the enumerated images.

Design (per city):
  * filters: panoramas only if include_panoramas (each panorama is later cut into 4 perspective views whose
    predictions are averaged, and counts as one image of its stratum), optional local hours (local_hours;
    null = all hours, the default since 2026-12-09), optional
    quality_score floor;
  * a fixed square grid (cell_size_m, local UTM) shared by all years -> strata = (cell, year);
  * one random permutation of all cells per city, shared by all years; each year takes its covered cells in that
    order up to max_cells_per_year. Because the order is shared, the same cells are picked again in other years
    whenever they are covered, which maximises the cell panel used for within-cell year effects;
  * random keys are a hash of (seed, city, image id / cell id), so adding or removing images from the pool does
    not reshuffle the others;
  * min_spacing_m_within_sequence ([40, 25]): within a stratum, frames are picked in passes, first those >= 40 m from
    every frame already picked from the same sequence, then those >= 25 m; closer frames go to the end of the list, so the picks show other street segments, not consecutive frames. A
    stratum's target (stratum_target) is min(images_per_cell_year, number of spaced images); the other frames are
    only backups;
  * inside a stratum candidates are ranked randomly, first image of each distinct sequence first, so backups come
    from other capture sessions. The first images_per_cell_year accepted images are kept; the rest are backups
    used when an image fails the camera-type / download / street-view classifier (LORA_J) checks.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .common import paths, read_boundary, utm_crs


def city_seed(seed, slug):
    return int(hashlib.sha256(f"{seed}:{slug}".encode()).hexdigest()[:8], 16)


def _u(seed, key) -> float:
    """Stable uniform(0, 1) draw for one key."""
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:13], 16) / 16 ** 13


def stratify(df, s, crs, seed):
    from pyproj import Transformer
    fw = Transformer.from_crs(4326, crs, always_xy=True)
    bw = Transformer.from_crs(crs, 4326, always_xy=True)
    size = float(s["cell_size_m"])
    x, y = fw.transform(df.lon.to_numpy(), df.lat.to_numpy())
    ix, iy = np.floor(x / size).astype(np.int64), np.floor(y / size).astype(np.int64)
    df = df.assign(cell_ix=ix, cell_iy=iy, cell_id=[f"{a}_{b}" for a, b in zip(ix, iy)], _x=x, _y=y)
    cells = sorted(df.cell_id.unique(), key=lambda c: _u(seed, f"cell:{c}"))
    order = dict(zip(cells, range(len(cells))))
    df["cell_rank"] = df.cell_id.map(order)

    cy = df.groupby(["year", "cell_id"], as_index=False).cell_rank.first().sort_values(["year", "cell_rank"])
    cy["order_in_year"] = cy.groupby("year").cumcount()
    if s.get("max_cells_per_year"):
        cy = cy[cy.order_in_year < int(s["max_cells_per_year"])]
    df = df.merge(cy[["year", "cell_id"]], on=["year", "cell_id"])

    df["rand"] = [_u(seed, f"img:{i}") for i in df.id.astype(str)]
    df = df.sort_values(["year", "cell_id", "rand"])
    df["seq_order"] = df.groupby(["year", "cell_id", df.sequence_id.fillna("")]).cumcount()
    df = df.sort_values(["year", "cell_id", "seq_order", "rand"])
    n_img, n_bak = int(s["images_per_cell_year"]), int(s["backups_per_cell_year"])
    keep = n_img + n_bak
    spacing = s.get("min_spacing_m_within_sequence") or 0
    spacing = [float(v) for v in spacing] if isinstance(spacing, (list, tuple)) else ([float(spacing)] if spacing else [])
    if spacing:
        order, n_spaced = _spaced(df, keep, n_bak, spacing)
        df = df.loc[order]
        df["stratum_target"] = df.set_index(["year", "cell_id"]).index.map(n_spaced).to_numpy()
        df["stratum_target"] = df["stratum_target"].clip(upper=n_img)
    else:
        df["stratum_target"] = n_img
    df["rank"] = df.groupby(["year", "cell_id"]).cumcount()
    df = df[df["rank"] < df["stratum_target"] + n_bak].copy()
    cx, cyy = bw.transform((df.cell_ix.to_numpy() + 0.5) * size, (df.cell_iy.to_numpy() + 0.5) * size)
    df["cell_lon"], df["cell_lat"] = cx, cyy
    return df.drop(columns=["rand", "seq_order", "_x", "_y"])


def _spaced(df, keep, n_backups, spacings):
    """Order each stratum in passes, one per spacing (e.g. [40, 25] m): a pass walks the frames in rank order and
    picks a frame that is >= that spacing from every frame already picked from the same sequence (frames of one drive
    are a few metres apart; different sequences are not thinned). Earlier passes come first, so a smaller later
    spacing only adds frames and never drops the picks of a larger one. The remaining frames follow in rank order as
    backups only. Returns the row order and, per stratum, the number of spaced frames (the stratum's target is
    min(images_per_cell_year, that number))."""
    out, n_spaced = [], {}
    for key, g in df.groupby(["year", "cell_id"], sort=False):
        rows = list(zip(g.index, g.sequence_id.fillna("").to_numpy(), g._x.to_numpy(), g._y.to_numpy()))
        picked, used, pts = [], set(), {}
        for spacing in spacings:
            sp2 = spacing * spacing
            for idx, sq, x, y in rows:
                if len(picked) >= keep:
                    break
                if idx in used:
                    continue
                seen = pts.setdefault(sq, [])
                if all((x - a) ** 2 + (y - b) ** 2 >= sp2 for a, b in seen):
                    seen.append((x, y))
                    picked.append(idx)
                    used.add(idx)
        rest = [idx for idx, *_ in rows if idx not in used][:n_backups]
        n_spaced[key] = len(picked)
        out.extend(picked + rest)
    return out, n_spaced


def coverage_table(all_df, filt_df, covered, cand):
    sel = cand[cand["rank"] == 0]
    by = pd.DataFrame({
        "images_all": all_df.groupby("year").size(),
        "images_after_filters": filt_df.groupby("year").size(),
        "panos_after_filters": filt_df.groupby("year").is_pano.sum(),
        "cells_covered": covered.groupby("year").cell_id.nunique(),
        "cells_selected": sel.groupby("year").cell_id.nunique(),
        "sequences_selected": sel.groupby("year").sequence_id.nunique(),
        "creators_selected": sel.groupby("year").creator_id.nunique(),
    }).fillna(0).astype(int)
    top = sel.groupby("year").creator_id.agg(lambda s: s.value_counts(normalize=True).iloc[0] if len(s) else np.nan)
    by["top_creator_share"] = top.round(3)
    years_per_cell = sel.groupby("cell_id").year.nunique()
    panel = sel.cell_id.map(years_per_cell)
    by["selected_cells_in_ge2_years"] = (panel >= 2).groupby(sel.year).sum().reindex(by.index).fillna(0).astype(int)
    by["selected_cells_in_ge5_years"] = (panel >= 5).groupby(sel.year).sum().reindex(by.index).fillna(0).astype(int)
    return by


def run(cfg, cities, force=False):
    P = paths(cfg)
    s = cfg["sampling"]
    for slug in cities:
        out = P.samples / f"{slug}_candidates.csv"
        if out.exists() and not force:
            print(f"[{slug}] sample exists: {out} (use --force to redraw; downloads already made are reused)")
            continue
        if cfg.get("buildings_filter", {}).get("enabled", True):
            src = P.points / f"{slug}_outdoor.parquet"            # images inside building footprints removed
            if not src.exists():
                raise SystemExit(f"Missing {src}; run the 'buildings' step first.")
        else:
            src = P.points / f"{slug}.parquet"
            if not src.exists():
                raise SystemExit(f"Missing {src}; run the 'enumerate' step first.")
        all_df = pd.read_parquet(src)
        df = all_df
        if not s.get("include_panoramas", False):
            df = df[~df.is_pano.astype(bool)]
        if s.get("local_hours"):
            h0, h1 = s["local_hours"]
            df = df[(df.local_hour >= h0) & (df.local_hour < h1)]
        if s.get("min_quality_score") is not None:
            q = pd.to_numeric(df.quality_score, errors="coerce")
            df = df[q.isna() | (q >= float(s["min_quality_score"]))]
        if df.empty:
            print(f"[{slug}] nothing left after filters")
            continue
        crs = utm_crs(read_boundary(cfg, slug))
        cand = stratify(df.reset_index(drop=True), s, crs, city_seed(s["seed"], slug))
        cand.insert(0, "city", slug)
        cand["utm_epsg"] = crs.to_epsg()
        cand.to_csv(out, index=False)
        # one row per covered (cell, year) of the filtered pool, for the coverage table
        covered = stratify(df.reset_index(drop=True), {**s, "max_cells_per_year": None, "images_per_cell_year": 1,
                                                        "backups_per_cell_year": 0}, crs, city_seed(s["seed"], slug))
        cov = coverage_table(all_df, df, covered, cand)
        cov.to_csv(P.samples / f"{slug}_coverage.csv")
        print(f"[{slug}] {cand[cand['rank'] == 0].shape[0]:,} strata (cell x year), {len(cand):,} candidates incl. backups "
              f"-> {out}\n{cov.to_string()}")
