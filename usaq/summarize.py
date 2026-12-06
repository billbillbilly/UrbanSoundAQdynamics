"""Step 8: city x year summaries of the predicted AQs.

Outputs in data/summary/:
  city_year_raw.csv          n, mean, sd, 95% CI (normal approx.) per city, year and AQ, over all sampled images, plus
                             the mean 80% prediction width and the prediction-only standard error of the mean
  city_year_within_cell.csv  year means after removing each cell's mean (cells seen in >= 2 years), plus the city's
                             panel mean, so values stay on the AQ scale. Separates real change from changes in WHERE
                             Mapillary images were taken in a given year. Computed on cell-year means, so a cell-year
                             counts once however many photos it has. One block per variant (see below)
  city_trends.csv            within-cell (cell fixed-effects) linear trend per year on cell-year means, with a
                             cell-cluster bootstrap 95% CI (cells = cells in >= 2 years, n = their cell-years),
                             for three variants:
                               all                      every photo as predicted
                               panorama_offset_removed  the panorama offset (below) subtracted from every panorama
                               perspective_only         panoramas left out
  city_panorama_offset.csv   per city and AQ: how much a panorama (mean of its 4 views) differs from the ordinary
                             photos of the same cell and year (weighted mean over cell-years with both; weight =
                             harmonic mean of the two counts), with a cell-year bootstrap 95% CI. Panoramas are
                             concentrated in some years, so this offset can bias trends; compare the variants
  city_overall.csv           city means over all years (raw and with equal weight per year)
  coverage.csv               sampled / accepted images per city and year, panel share, top-creator share
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import AQ, paths

VARS = [f"predicted_{a}" for a in AQ] + ["iso_pleasant", "iso_eventful"]
Z80 = 1.2815515655446004


def _name(v):
    return v.replace("predicted_", "")


def _long(df, keys, vars_):
    g = df.groupby(keys)
    rows = []
    for v in vars_:
        a = g[v].agg(["size", "mean", "std", "median"]).reset_index()
        a.insert(len(keys), "aq", _name(v))
        rows.append(a)
    out = pd.concat(rows, ignore_index=True).rename(columns={"size": "n", "std": "sd"})
    out["ci95_lo"] = out["mean"] - 1.96 * out.sd / np.sqrt(out.n)
    out["ci95_hi"] = out["mean"] + 1.96 * out.sd / np.sqrt(out.n)
    return out


def _ranges(df, keys):
    """Mean 80% width and the prediction-only SE of the mean (sigma = width / 2.563, photos independent)."""
    rows = []
    for a in AQ:
        lo, hi = f"lower_{a}", f"upper_{a}"
        if lo not in df or hi not in df:
            continue
        w = df[hi] - df[lo]
        s2 = (w / (2 * Z80)) ** 2
        g = pd.DataFrame({"w": w, "s2": s2}).groupby([df[k] for k in keys])
        t = pd.DataFrame({"mean_width80": g.w.mean(), "se_prediction": np.sqrt(g.s2.sum()) / g.size()}).reset_index()
        t.insert(len(keys), "aq", a)
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else None


def within_cell(df):
    yrs = df.groupby(["city", "cell_id"]).year.transform("nunique")
    p = df[yrs >= 2].copy()
    for v in VARS:
        p[v] = p[v] - p.groupby(["city", "cell_id"])[v].transform("mean") + p.groupby("city")[v].transform("mean")
    return p


def fe_trend(df, v, reps=1000, seed=0):
    """Slope of v on year with cell fixed effects; CI by resampling cells."""
    p = df[df.groupby("cell_id").year.transform("nunique") >= 2]
    if p.cell_id.nunique() < 10:
        return dict(slope=np.nan, ci95_lo=np.nan, ci95_hi=np.nan, cells=p.cell_id.nunique(), n=len(p))
    dy = p.year - p.groupby("cell_id").year.transform("mean")
    dv = p[v] - p.groupby("cell_id")[v].transform("mean")
    sxy = (dy * dv).groupby(p.cell_id).sum().to_numpy()
    sxx = (dy * dy).groupby(p.cell_id).sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sxy), size=(reps, len(sxy)))
    boot = sxy[idx].sum(1) / sxx[idx].sum(1)
    return dict(slope=sxy.sum() / sxx.sum(), ci95_lo=np.quantile(boot, 0.025), ci95_hi=np.quantile(boot, 0.975),
                cells=len(sxy), n=len(p))


def _is_pano(df):
    if "is_pano" not in df:
        return pd.Series(False, index=df.index)
    return df["is_pano"].astype(str).str.lower().isin(["true", "1"])


def panorama_offset(df, reps=1000, seed=0):
    """Per city and AQ: weighted mean of (panorama mean - photo mean) over cell-years that have both."""
    pano = _is_pano(df)
    rows = []
    for city, g in df.groupby("city"):
        pg = pano.loc[g.index]
        if not pg.any() or pg.all():
            continue
        for v in VARS:
            t = g.groupby(["cell_id", "year", pg])[v].agg(["mean", "size"]).unstack().dropna()
            if t.empty:
                continue
            w = (2 / (1 / t[("size", True)] + 1 / t[("size", False)])).to_numpy()
            d = (t[("mean", True)] - t[("mean", False)]).to_numpy()
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, len(d), size=(reps, len(d)))
            boot = (w[idx] * d[idx]).sum(1) / w[idx].sum(1)
            rows.append({"city": city, "aq": _name(v), "offset": float((w * d).sum() / w.sum()),
                         "ci95_lo": np.quantile(boot, 0.025), "ci95_hi": np.quantile(boot, 0.975),
                         "cell_years_with_both": len(d), "panoramas": int(pg.sum()), "photos": int((~pg).sum())})
    return pd.DataFrame(rows)


def variants(df, offsets):
    """Photo tables for the three trend variants."""
    pano = _is_pano(df)
    out = {"all": df}
    if pano.any():
        adj = df.copy()
        for r in offsets.itertuples():
            col = f"predicted_{r.aq}" if r.aq in AQ else r.aq
            m = pano & adj.city.eq(r.city)
            adj.loc[m, col] = adj.loc[m, col] - r.offset
        out["panorama_offset_removed"] = adj
        out["perspective_only"] = df[~pano]
    return out


def cell_years(df):
    return (df.groupby(["city", "cell_id", "year"])[VARS].mean()      # one value per cell-year (mean of its photos)
            .join(df.groupby(["city", "cell_id", "year"]).size().rename("photos")).reset_index())


def run(cfg, cities):
    P = paths(cfg)
    frames = [pd.read_csv(f, dtype={"id": str, "cell_id": str})
              for f in (P.predictions / f"{c}_aq.csv" for c in cities) if f.exists()]
    if not frames:
        raise SystemExit("No data/predictions/<city>_aq.csv yet; run the 'predict' step first.")
    df = pd.concat(frames, ignore_index=True)
    out = P.summary

    raw = _long(df, ["city", "year"], VARS)
    rng = _ranges(df, ["city", "year"])
    if rng is not None:
        raw = raw.merge(rng, on=["city", "year", "aq"], how="left")
    raw.to_csv(out / "city_year_raw.csv", index=False)

    offsets = panorama_offset(df)
    if not offsets.empty:
        offsets.to_csv(out / "city_panorama_offset.csv", index=False)

    trends, within = [], []
    for name, d in variants(df, offsets).items():
        cy = cell_years(d)
        within.append(_long(within_cell(cy), ["city", "year"], VARS).assign(variant=name))
        trends += [{"variant": name, "city": c, "aq": _name(v), **fe_trend(g, v)}
                   for c, g in cy.groupby("city") for v in VARS]
    pd.concat(within, ignore_index=True).to_csv(out / "city_year_within_cell.csv", index=False)
    t = pd.DataFrame(trends)
    t.to_csv(out / "city_trends.csv", index=False)

    ov = _long(df, ["city"], VARS)
    ym = df.groupby(["city", "year"])[VARS].mean().groupby("city").mean()
    ov["mean_equal_year_weight"] = [ym.at[c, f"predicted_{a}" if a not in ("iso_pleasant", "iso_eventful") else a]
                                    for c, a in zip(ov.city, ov.aq)]
    ov.to_csv(out / "city_overall.csv", index=False)
    cov = []
    for c in cities:
        f = P.samples / f"{c}_coverage.csv"
        if f.exists():
            cv = pd.read_csv(f)
            cv.insert(0, "city", c)
            cv = cv.merge(df[df.city == c].groupby("year").size().rename("predicted_images").reset_index(),
                          on="year", how="left")
            cov.append(cv)
    if cov:
        pd.concat(cov).fillna({"predicted_images": 0}).to_csv(out / "coverage.csv", index=False)

    print(f"Summaries for {df.city.nunique()} cities, {len(df):,} images -> {out}")
    if not offsets.empty:
        print("Panorama offset (panorama minus photo, same cell and year):")
        print(offsets[offsets.aq.isin(["iso_pleasant", "iso_eventful"])].round(4).to_string(index=False))
    print("Within-cell trend per year:")
    print(t[t.aq.isin(["iso_pleasant", "iso_eventful"])].round(4).to_string(index=False))
