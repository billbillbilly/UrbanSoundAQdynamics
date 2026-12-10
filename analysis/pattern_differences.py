#!/usr/bin/env python3
"""Do the spatial patterns of the predicted AQs differ between seasons, times of day, weekdays / weekends, or the two
photo sources? Exploration before deciding which maps go into the paper.

    python analysis/pattern_differences.py --city manhattan \
        --flickr F:/spatial_temporal_AQ/aq_final/predictions_siglip.csv \
        --boundary F:/spatial_temporal_AQ/aq_analysis/boundary/manhattan_land_2020.geojson

Same data preparation as analyze_city.py (Mapillary perspective photos; Flickr thinned to one photo per owner x day x
50 m; the paper's 200 m hexagons, as in analyze_city.py; values adjusted for the year, i.e. each photo minus its year's
mean within its source).

For every pair of groups (e.g. Winter vs Summer, Weekday vs Weekend, Mapillary vs Flickr) and every variable:
- cells with >= MIN_N photos in both groups;
- r: correlation of the cell means between the two groups;
- reliability of each group's cell means (split-half, Spearman-Brown; halves by Mapillary sequence / Flickr owner, so
  drives of one day or one photographer never sit in both halves);
- r_corrected = r / sqrt(rel_1 * rel_2): the correlation the two maps would have without sampling noise;
- a 95% interval for r_corrected from a bootstrap over cells (reliabilities re-estimated in each draw).
Reading: r_corrected near 1 (interval reaching 1) = the same places stand out in both groups, i.e. no detectable
difference in spatial distribution; an interval clearly below 1 = the spatial pattern differs between the groups
beyond what noise explains.
Placebo: photo occasions assigned to two random groups; shows what the method gives when nothing differs. A low reliability (< 0.5) means that group's map is mostly noise and the comparison is weak.

Writes data/analysis/<city>/pattern_differences/{pattern_differences.csv, summary.md, pattern_differences.pdf}.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_city as A  # noqa: E402

ROOT = A.ROOT
MAIN = ["iso_pleasant", "iso_eventful", "variability", "variability_resid"]
DAYTYPES = ["Weekday", "Weekend"]
MIN_N = 3


def add_daytype(d, ts):
    d["daytype"] = np.where(pd.to_datetime(ts, errors="coerce").dt.dayofweek.to_numpy() >= 5, "Weekend", "Weekday")
    return d


def year_adjust(d, vars_):
    d = d.copy()
    for v in vars_:
        d[v] = d[v] - d.groupby("year")[v].transform("mean") + d[v].mean()
    return d


def half_means(d, v, grp, cells, k, rng):
    """k random group splits -> two arrays (k x cells) of half means (NaN where a half has < 2 photos)."""
    gid = pd.factorize(d[grp].astype(str))[0]
    ci = pd.Index(cells)
    pos = ci.get_indexer(d.cell_id)
    keep = pos >= 0
    pos, gid, y = pos[keep], gid[keep], d[v].to_numpy(float)[keep]
    H1 = np.full((k, len(ci)), np.nan)
    H2 = np.full((k, len(ci)), np.nan)
    for i in range(k):
        h = (rng.random(gid.max() + 1) < 0.5)[gid]
        for H, mask in [(H1, h), (H2, ~h)]:
            s = np.bincount(pos[mask], y[mask], len(ci))
            n = np.bincount(pos[mask], minlength=len(ci))
            H[i] = np.where(n >= 2, s / np.maximum(n, 1), np.nan)
    return H1, H2


def sb_rel(H1, H2, idx):
    """Mean Spearman-Brown split-half reliability over the k splits, on the cells in idx."""
    out = []
    for a, b in zip(H1[:, idx], H2[:, idx]):
        ok = ~(np.isnan(a) | np.isnan(b))
        if ok.sum() > 10:
            r = np.corrcoef(a[ok], b[ok])[0, 1]
            out.append(2 * r / (1 + r))
    return float(np.mean(out)) if out else np.nan


def compare(d1, d2, g1, g2, v, rng, k=10, boot=300):
    n1, n2 = d1.groupby("cell_id").size(), d2.groupby("cell_id").size()
    cells = n1[n1 >= MIN_N].index.intersection(n2[n2 >= MIN_N].index)
    if len(cells) < 20:
        return None
    a = d1[d1.cell_id.isin(cells)].groupby("cell_id")[v].mean().loc[cells].to_numpy()
    b = d2[d2.cell_id.isin(cells)].groupby("cell_id")[v].mean().loc[cells].to_numpy()
    H = [half_means(d1, v, g1, cells, k, rng), half_means(d2, v, g2, cells, k, rng)]
    allidx = np.arange(len(cells))
    r = np.corrcoef(a, b)[0, 1]
    r1, r2 = sb_rel(*H[0], allidx), sb_rel(*H[1], allidx)
    rc = r / np.sqrt(r1 * r2) if r1 > 0 and r2 > 0 else np.nan
    bs = []
    for _ in range(boot):
        i = rng.integers(0, len(cells), len(cells))
        rb = np.corrcoef(a[i], b[i])[0, 1]
        q1, q2 = sb_rel(*H[0], i), sb_rel(*H[1], i)
        if q1 > 0 and q2 > 0:
            bs.append(rb / np.sqrt(q1 * q2))
    bs = np.array(bs) if boot else np.array([])
    return {"cells": len(cells), "photos_1": int(d1.cell_id.isin(cells).sum()), "photos_2": int(d2.cell_id.isin(cells).sum()),
            "r": r, "reliability_1": r1, "reliability_2": r2, "r_corrected": rc,
            "r_corrected_ci95_lo": np.quantile(bs, .025) if len(bs) else np.nan,
            "r_corrected_ci95_hi": np.quantile(bs, .975) if len(bs) else np.nan,
            "mean_1": a.mean(), "mean_2": b.mean(), "sd_cells_1": a.std(), "sd_cells_2": b.std()}


def perm_null(d, factor, l1, l2, grp, v, rng, P):
    """Null distribution of r_corrected when the two groups do not differ: the labels l1 / l2 are shuffled across
    sampling units (occasion x group, so the photos of one occasion in one group move together and the group sizes
    are kept), then the same statistic is computed."""
    sub = d[d[factor].isin([l1, l2])]
    unit = sub[grp].astype(str) + "#" + sub[factor].astype(str)
    codes, uniq = pd.factorize(unit)
    lab = np.array([u.rsplit("#", 1)[1] for u in uniq])
    out = []
    for _ in range(P):
        perm = rng.permutation(lab)[codes]
        res = compare(sub[perm == l1], sub[perm == l2], grp, grp, v, rng, k=5, boot=0)
        if res and np.isfinite(res["r_corrected"]):
            out.append(res["r_corrected"])
    return np.array(out)


def add_null(row, null):
    row["null_median"] = float(np.median(null)) if len(null) else np.nan
    row["null_q05"] = float(np.quantile(null, .05)) if len(null) else np.nan
    row["p_lower_than_null"] = float((np.sum(null <= row["r_corrected"]) + 1) / (len(null) + 1)) if len(null) else np.nan
    row["permutations"] = len(null)
    return row


def run(m, f, vars_, seed=0, perms=100):
    rng = np.random.default_rng(seed)
    rows = []
    srcs = [("Mapillary", m, "occasion")] + ([("Flickr", f, "owner")] if f is not None else [])
    for lab, d, grp in srcs:
        d = year_adjust(d, vars_)
        # placebo: occasions assigned to two random groups; any r_corrected below 1 here is method, not time
        occ = d[grp].astype(str)
        u = occ.unique()
        pick = dict(zip(u, rng.random(len(u)) < 0.5))
        d["placebo"] = np.where(occ.map(pick), "Random A", "Random B")
        for v in vars_:
            res = compare(d[d.placebo == "Random A"], d[d.placebo == "Random B"], grp, grp, v, rng)
            if res:
                rows.append({"comparison": "placebo", "source": lab, "group_1": "Random A", "group_2": "Random B",
                             "variable": A.LABEL[v], **res})
        for factor, levels in [("season", A.SEASONS), ("tod", A.TODS), ("daytype", DAYTYPES)]:
            for l1, l2 in combinations(levels, 2):
                for v in vars_:
                    res = compare(d[d[factor] == l1], d[d[factor] == l2], grp, grp, v, rng)
                    if res:
                        row = {"comparison": factor, "source": lab, "group_1": l1, "group_2": l2,
                               "variable": A.LABEL[v], **res}
                        if v in MAIN and perms:
                            row = add_null(row, perm_null(d, factor, l1, l2, grp, v, rng, perms))
                        rows.append(row)
            print(f"  {lab} {factor}", flush=True)
    if f is not None:
        yrs = sorted(set(m.year) & set(f.year))
        md = year_adjust(m[m.year.isin(yrs)], vars_)
        fd = year_adjust(f[f.year.isin(yrs) & A.inwin(f.local_hour)], vars_)
        for v in vars_:
            res = compare(md, fd, "occasion", "owner", v, rng)
            if res:
                row = {"comparison": "source", "source": f"both (shared years, {A.WIN['lab']})", "group_1": "Mapillary",
                       "group_2": "Flickr", "variable": A.LABEL[v], **res}
                if v in MAIN and perms:
                    bd = pd.concat([md.assign(_src="Mapillary", _occ=md.occasion.astype(str)),
                                    fd.assign(_src="Flickr", _occ="F" + fd.owner.astype(str))], ignore_index=True)
                    row = add_null(row, perm_null(bd, "_src", "Mapillary", "Flickr", "_occ", v, rng, perms))
                rows.append(row)
        print("  sources", flush=True)
    return pd.DataFrame(rows)


def figure(t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = t[t.variable.isin([A.LABEL[v] for v in MAIN])].copy()
    t["pair"] = t.group_1 + " vs " + t.group_2
    blocks = [("placebo", "Mapillary"), ("placebo", "Flickr"), ("season", "Mapillary"), ("season", "Flickr"), ("tod", "Mapillary"), ("tod", "Flickr"),
              ("daytype", "Mapillary"), ("daytype", "Flickr"), ("source", None)]
    blocks = [b for b in blocks if ((t.comparison == b[0]) & ((t.source == b[1]) if b[1] else True)).any()]
    nrow = sum(len(t[(t.comparison == c) & ((t.source == s) if s else True)].pair.unique()) for c, s in blocks)
    fig, axes = plt.subplots(1, len(MAIN), figsize=(3.2 * len(MAIN), 0.32 * nrow + 1.4), sharey=True)
    cols = {"Mapillary": "#2a6fdb", "Flickr": "#d9622b"}
    for ax, v in zip(axes, MAIN):
        y, ticks, labels = 0, [], []
        for c, s in blocks:
            sub = t[(t.comparison == c) & (t.variable == A.LABEL[v]) & ((t.source == s) if s else True)]
            for _, r in sub.iterrows():
                col = cols.get(r.source, "#444")
                lo, hi = r.r_corrected_ci95_lo, r.r_corrected_ci95_hi
                ax.plot([lo, hi], [y, y], color=col, lw=1.6)
                ax.plot(r.r_corrected, y, "o", color=col, ms=4)
                if np.isfinite(r.get("null_median", np.nan)):
                    ax.plot(r.null_median, y, "|", color="#222", ms=8, mew=1.5)
                ticks.append(y)
                labels.append(f"{s or 'Mapillary vs Flickr'}: {r.pair}" if c != "source" else "Mapillary vs Flickr")
                y += 1
            y += 0.6
        ax.axvline(1, color="#ccc", lw=0.8, ls="--")
        ax.set_title(A.LABEL[v], fontsize=10)
        ax.set_xlabel("corrected r of cell means")
        ax.set_xlim(0, 1.3)
        ax.invert_yaxis()
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(labels, fontsize=7)
    fig.suptitle("Same places stand out? Correlation of hexagon means between groups, corrected for noise "
                 "(95% bootstrap interval). Black tick = value when the groups do not differ (median of label shuffles)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summary(t, path, log):
    L = ["# Spatial pattern differences", "",
         "Corrected r = correlation of hexagon (200 m) means between two groups divided by the square root of the two "
         "groups' split-half reliabilities. Near 1 (interval reaching 1) = same spatial pattern; clearly below 1 = "
         "the pattern differs beyond noise.", "", "```", json.dumps(log, indent=1, default=str), "```", ""]
    for c in ["placebo", "season", "tod", "daytype", "source"]:
        sub = t[(t.comparison == c) & t.variable.isin([A.LABEL[v] for v in MAIN])]
        if sub.empty:
            continue
        L += [f"## {c}", "", "| Source | Groups | Variable | Cells | r | Reliability 1 / 2 | Corrected r [95% CI] | "
              "No-difference value (median of shuffles) | p (lower than shuffles) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            L.append(f"| {r.source} | {r.group_1} vs {r.group_2} | {r.variable} | {r.cells} | {r.r:.2f} | "
                     f"{r.reliability_1:.2f} / {r.reliability_2:.2f} | {r.r_corrected:.2f} "
                     f"[{r.r_corrected_ci95_lo:.2f}, {r.r_corrected_ci95_hi:.2f}] | "
                     f"{r.get('null_median', float('nan')):.2f} | {r.get('p_lower_than_null', float('nan')):.3f} |")
        L.append("")
    path.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", default="manhattan")
    ap.add_argument("--flickr", default=None)
    ap.add_argument("--boundary", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--unit", choices=["hex", "square"], default="hex")
    ap.add_argument("--hex-size", type=float, default=200.0)
    ap.add_argument("--perms", type=int, default=100, help="label shuffles per comparison (4 main variables)")
    ap.add_argument("--all-aqs", action="store_true", help="also compare the 8 AQs (slower)")
    ap.add_argument("--hours", default="all", help="local hours for both sources: all (default) or e.g. 7-19")
    a = ap.parse_args()
    city = a.city
    A.set_window(a.hours)
    sub = city if A.WIN["lab"] == "all hours" else f"{city}_hours_{A.WIN['h0']:02d}-{A.WIN['h1']:02d}"
    out = Path(a.outdir) if a.outdir else ROOT / "data" / "analysis" / sub / "pattern_differences"
    out.mkdir(parents=True, exist_ok=True)
    bdir = ROOT / "data" / "boundaries"
    bpath = Path(a.boundary) if a.boundary else next(
        (p for p in [bdir / f"{city}_land.geojson", bdir / f"{city}.geojson"] if p.exists()), None)
    if bpath is None:
        raise SystemExit("No boundary; pass --boundary")
    log = {"city": city, "boundary": str(bpath), "hours": A.WIN["lab"], "min_photos_per_cell_and_group": MIN_N}
    raw = pd.read_csv(ROOT / "data" / "raw" / city / f"{city}_image_aq.csv", usecols=["utm_epsg"], nrows=5)
    crs = f"EPSG:{int(raw.utm_epsg.iloc[0])}"
    area = A.read_boundary(bpath, crs)
    A.UNIT["kind"], A.UNIT["size"] = a.unit, a.hex_size
    if a.unit == "hex":
        A.UNIT["grid"] = A.hex_grid(area, crs, a.hex_size)
    log["spatial_unit"] = f"{a.hex_size:g} m hexagons (paper grid)" if a.unit == "hex" else "200 m UTM squares"
    m = A.load_mapillary(city, area, crs, log)
    m = add_daytype(m[~m.is_pano].copy(), m.loc[~m.is_pano, "local_time"].astype(str).str.slice(0, 19))
    # one occasion = one uploader on one day: drives of the same day share weather, works and traffic, so they must
    # stay in the same split half (splitting by sequence alone would overstate the reliability)
    m["occasion"] = m.creator_id.astype(str) + "|" + m.local_time.astype(str).str.slice(0, 10)
    f = A.load_flickr(a.flickr, area, crs, log) if a.flickr else None
    if f is not None:
        f = add_daytype(f[A.inwin(f.local_hour)].copy(), f.loc[A.inwin(f.local_hour), "dt"])
    both = m if f is None else pd.concat([m, f], ignore_index=True)
    both, coef = A.add_variability(both)
    center = both["variability"].mean()
    m, _ = A.add_variability(m, coef, center)
    if f is not None:
        f, _ = A.add_variability(f, coef, center)
    for lab, d in [("mapillary", m)] + ([("flickr", f)] if f is not None else []):
        for fac in ["season", "tod", "daytype"]:
            log[f"{lab}_photos_by_{fac}"] = d[fac].value_counts().to_dict()
    vars_ = MAIN + ([f"predicted_{x}" for x in A.AQ] if a.all_aqs else [])
    t = run(m, f, vars_, perms=a.perms)
    t.to_csv(out / "pattern_differences.csv", index=False)
    figure(t, out / "pattern_differences.pdf")
    summary(t, out / "summary.md", log)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
