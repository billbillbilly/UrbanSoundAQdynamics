"""Step 8: save the raw data of the current run -> data/raw/<city>/.

Files (one set per city; earlier exports are kept in data/raw/<city>/history/<exported_at>/ when anything changed):
- <city>_sample_images.csv   every image drawn into the sample (selected + backups): Mapillary metadata, position,
                             cell-year stratum, rank, street-view classifier probability, and `outcome` (what happened
                             to it: predicted, not_street_like, download_rejected, beyond_stratum_target,
                             not_predicted, not_downloaded) with `outcome_reason`.
- <city>_image_aq.csv        one row per predicted image: the 8 predicted AQs, their 80% ranges (lower_/upper_),
                             ISOPleasant/ISOEventful, n_views (4 for panoramas = mean of the 4 views), and metadata.
- <city>_panorama_view_aq.csv one row per panorama view (yaw 0/90/180/270): the view's own predictions and ranges and
                             its street-view probability.
- manifest.json              export time, model (Hugging Face repo, commit, md5), sampling settings, row counts and
                             file md5s.
data/raw/README.md describes the columns. No local file paths and no tokens are written (`file` is the image file
name; `mapillary_url` links to the image on Mapillary).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

from .common import AQ, is_pano_type, paths

VIEW = re.compile(r"_yaw(\d{3})$")
URL = "https://www.mapillary.com/app/?pKey={}"
STR = {"id": str, "cell_id": str, "sequence_id": str, "creator_id": str, "organization_id": str}


def _md5(f):
    h = hashlib.md5()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _stem(p):
    return str(p).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _scores(P, slug):
    """Street-view classifier probability per file stem (image id, or <id>_yawNNN for panorama views)."""
    f = P.filters / f"{slug}_streetlike_kept.scores.csv"
    if not f.exists():
        return pd.Series(dtype=float)
    s = pd.read_csv(f)
    s["stem"] = s.path.map(_stem)
    return s.drop_duplicates("stem", keep="last").set_index("stem").streetview_probability


def _view_predictions(P, slug):
    from .predict import PRED
    files = sorted((P.predictions / slug).glob(f"*/{PRED}"))
    if not files:
        return pd.DataFrame()
    pr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    pr["stem"] = pr.file.map(_stem)
    return pr.drop(columns=["image", "folder"], errors="ignore").drop_duplicates("stem", keep="last")


def build(cfg, slug):
    from .download import current_accepted, read_log, read_rejected
    P = paths(cfg)
    aq_f = P.predictions / f"{slug}_aq.csv"
    cand_f = P.samples / f"{slug}_candidates.csv"
    if not aq_f.exists() or not cand_f.exists():
        print(f"[{slug}] no predictions or sample yet; nothing to export")
        return None
    aq = pd.read_csv(aq_f, dtype=STR)
    cand = pd.read_csv(cand_f, dtype=STR)
    log = read_log(P, slug)
    rejected = read_rejected(P, slug)
    current = set(current_accepted(cfg, P, slug).id)
    scores = _scores(P, slug)

    # ---- per-image predictions
    img = aq.drop(columns=["path"], errors="ignore").copy()
    img["streetview_probability"] = img.id.map(scores)
    pano = img.is_pano.astype(bool)
    if pano.any():
        vs = {i: [scores.get(f"{i}_yaw{y:03d}", np.nan) for y in (0, 90, 180, 270)] for i in img.id[pano]}
        img.loc[pano, "streetview_probability"] = img.id[pano].map(lambda i: np.nanmean(vs[i]))
    img["mapillary_url"] = img.id.map(URL.format)

    # ---- panorama views
    vp = _view_predictions(P, slug)
    if len(vp):
        vp = vp[vp.stem.str.contains("_yaw")].copy()
        vp["id"] = vp.stem.map(lambda s: VIEW.sub("", s))
        vp["yaw"] = vp.stem.map(lambda s: int(VIEW.search(s).group(1)))
        vp = vp[vp.id.isin(set(img.id[pano]))]
        vp["streetview_probability"] = vp.stem.map(scores)
        num = [c for c in vp.columns if c.startswith(("predicted_", "lower_", "upper_"))]
        vp = vp[["id", "yaw", "file"] + num + ["streetview_probability"]].sort_values(["id", "yaw"])

    # ---- every sampled image and what happened to it
    s = cand.copy()
    meta_cols = ["camera_type", "make", "model", "width", "height", "lon", "lat", "attempted_at", "status", "reason"]
    lg = log[["id"] + [c for c in meta_cols if c in log.columns]].rename(
        columns={"lon": "lon_computed", "lat": "lat_computed"})
    s = s.merge(lg, on="id", how="left")
    s["outcome"], s["outcome_reason"] = "not_downloaded", ""
    acc = s.status.eq("accepted")
    s.loc[acc, "outcome"] = "beyond_stratum_target"
    s.loc[acc & s.id.isin(current), "outcome"] = "not_predicted"
    s.loc[acc & s.id.isin(rejected), "outcome"] = "not_street_like"
    rj = s.status.eq("rejected")
    s.loc[rj, "outcome"] = "download_rejected"
    s.loc[rj, "outcome_reason"] = s.loc[rj, "reason"].fillna("")
    s.loc[s.id.isin(set(img.id)), "outcome"] = "predicted"
    np_ = s.outcome.eq("not_predicted")
    s.loc[np_ & ~s.id.isin(set(scores.index) | {VIEW.sub("", i) for i in scores.index}),
          "outcome_reason"] = "not checked by the street-view classifier"
    s.loc[np_ & s.outcome_reason.eq(""), "outcome_reason"] = "panorama without all 4 view predictions or file missing"
    s["is_pano"] = s.camera_type.map(lambda t: is_pano_type(cfg, t)).where(s.camera_type.notna(), s.is_pano)
    s["streetview_probability"] = s.id.map(scores)
    sp = s.is_pano.astype(bool) & s.streetview_probability.isna()
    s.loc[sp, "streetview_probability"] = s.id[sp].map(
        lambda i: np.nanmean([scores.get(f"{i}_yaw{y:03d}", np.nan) for y in (0, 90, 180, 270)])
        if any(f"{i}_yaw{y:03d}" in scores.index for y in (0, 90, 180, 270)) else np.nan)
    s["file"] = np.where(s.outcome.eq("predicted"), s.id + ".jpg", "")
    s["mapillary_url"] = s.id.map(URL.format)
    s = s.drop(columns=["status", "reason"]).sort_values(["year", "cell_id", "rank"])
    return {"sample_images": s, "image_aq": img, "panorama_view_aq": vp}


def run(cfg, cities):
    P = paths(cfg)
    raw = P.root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    readme = raw / "README.md"
    from pathlib import Path
    src = Path(__file__).with_name("raw_README.md")
    if src.exists():
        shutil.copyfile(src, readme)
    model = json.loads((P.predictions / "model.json").read_text()) if (P.predictions / "model.json").exists() else {}
    for slug in cities:
        out = build(cfg, slug)
        if out is None:
            continue
        d = raw / slug
        tmp = raw / f".{slug}_new"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        counts, md5 = {}, {}
        for k, df in out.items():
            f = tmp / f"{slug}_{k}.csv"
            df.to_csv(f, index=False)
            counts[f.name], md5[f.name] = len(df), _md5(f)
        s = out["sample_images"]
        man = {
            "city": slug,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "model": {k: v for k, v in model.items() if k != "model"},
            "sampling": cfg.get("sampling", {}),
            "panoramas": cfg.get("panoramas", {}),
            "rows": counts,
            "outcomes": s.outcome.value_counts().to_dict(),
            "predicted_panoramas": int(out["image_aq"].is_pano.astype(bool).sum()),
            "cell_years_predicted": int(out["image_aq"][["year", "cell_id"]].drop_duplicates().shape[0]),
            "md5": md5,
        }
        old = d / "manifest.json"
        if old.exists():
            prev = json.loads(old.read_text())
            if prev.get("md5") == md5:
                shutil.rmtree(tmp)
                print(f"[{slug}] raw data unchanged since {prev.get('exported_at')} ({d})")
                continue
            hist = d / "history" / prev.get("exported_at", "previous").replace(":", "")
            hist.mkdir(parents=True, exist_ok=True)
            for f in d.iterdir():
                if f.is_file():
                    shutil.move(str(f), str(hist / f.name))
            print(f"[{slug}] previous export kept in {hist}")
        d.mkdir(parents=True, exist_ok=True)
        (tmp / "manifest.json").write_text(json.dumps(man, indent=2))
        for f in tmp.iterdir():
            shutil.move(str(f), str(d / f.name))
        tmp.rmdir()
        print(f"[{slug}] raw data -> {d}: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
        print(f"[{slug}] sample outcomes: " + ", ".join(f"{k} {v:,}" for k, v in man["outcomes"].items()))
