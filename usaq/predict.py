"""Step 7: predict the 8 perceived affective qualities (AQs) with the final photo-only model.

Model = the final ViewingSoundPAQ model from the Hugging Face repo xiaohaoy/ViewingSoundPAQ
(models/final/model_siglip_krr_pe.npz, run with its scripts/model/inference/predict_photo_aq.py --krr --model; see
viewingsoundpaq.py): kernel ridge (RBF) on SigLIP 2 giant + Perception Encoder
PE-Core bigG features (4,352-d), fitted on the 16,422 final training pairs, with a kernel ridge spread model for the
photo-dependent 80% range. A panorama is predicted through its 4 perspective views (<id>_yawNNN.jpg); its
predictions, lower and upper values are the means over the 4 views (n_views, is_pano in the output). Nothing else runs at prediction time (no localization pipeline). ISOPleasant / ISOEventful
(ISO/TS 12913-3) are computed from the 8 predictions.

The shipped model file is used as is (no fitting); the repo commit and the model's md5 are recorded in
data/predictions/model.json so every city/year is known to use the same model. Runs are per city/year folder and skipped when predictions already cover
every image in the folder; features are cached per folder, so an interrupted folder resumes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np
import pandas as pd

from .common import AQ, is_pano_type, pano_view_names, paths, resolve
from .download import current_accepted
from .viewingsoundpaq import ensure_repo

EXTS = {".jpg", ".jpeg", ".png"}


PRED = "predictions_siglip.csv"


def _model_args(cfg, vs):
    m = cfg["model"]
    return [m["python"], "scripts/model/inference/predict_photo_aq.py", "--krr", "--model", str(vs.model),
            "--device", m.get("device", "cuda"), "--batch-size", str(m.get("batch_size", 32))]


def check_model(cfg, vs):
    """The final model must be the kernel ridge one; repo commit + md5 are recorded so all outputs trace back to it."""
    if not vs.model.exists():
        raise SystemExit(f"Final model not found: {vs.model}")
    with np.load(vs.model) as z:
        if "s_alpha" not in z.files:
            raise SystemExit(f"{vs.model} is not the final kernel ridge model (no kernel ridge spread model)")
        pairs = int(z["train_pairs"])
    P = paths(cfg)
    md5 = hashlib.md5(vs.model.read_bytes()).hexdigest()
    meta = P.predictions / "model.json"
    if meta.exists():
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old.get("md5") != md5:
            raise SystemExit(f"The model differs from the one used for earlier predictions ({meta}); "
                             "move data/predictions away to start over with the new model.")
    else:
        meta.write_text(json.dumps({"hf_repo": vs.hf_repo, "commit": vs.commit, "model": str(vs.model), "md5": md5,
                                    "train_pairs": pairs, "first_used": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                   indent=2), encoding="utf-8")


def iso_coords(df):
    c, k = np.cos(np.pi / 4), 4 + np.sqrt(32)
    g = lambda a: df[f"predicted_{a}"]  # noqa: E731
    p = ((g("pleasant") - g("annoying")) + c * (g("calm") - g("chaotic")) + c * (g("vibrant") - g("monotonous"))) / k
    e = ((g("eventful") - g("uneventful")) + c * (g("chaotic") - g("calm")) + c * (g("vibrant") - g("monotonous"))) / k
    return p, e


def run(cfg, cities, years=None):
    P = paths(cfg)
    vs = ensure_repo(cfg)
    check_model(cfg, vs)
    repo, base = vs.dir, _model_args(cfg, vs)
    for slug in cities:
        city_dir = P.images / slug
        if not city_dir.exists():
            print(f"[{slug}] no images")
            continue
        park_unused(cfg, P, slug)
        for ydir in sorted(d for d in city_dir.iterdir() if d.is_dir()):
            if years and int(ydir.name) not in years:
                continue
            imgs = {p.name for p in ydir.iterdir() if p.suffix.lower() in EXTS}
            if not imgs:
                continue
            out = P.predictions / slug / ydir.name
            pred = out / PRED
            old = pd.read_csv(pred) if pred.exists() else pd.DataFrame(columns=["file"])
            old = old[old.file.isin(imgs)]
            new = sorted(imgs - set(old.file))
            if not new:
                if len(old) != len(imgs) or (pred.exists() and len(pd.read_csv(pred)) != len(old)):
                    old.to_csv(pred, index=False)
                print(f"[{slug} {ydir.name}] up to date ({len(imgs)} images)")
                continue
            out.mkdir(parents=True, exist_ok=True)
            # only the images without a prediction go through the model (in a temporary folder of hard links/copies)
            tmp_in, tmp_out = P.root / "predict_tmp" / slug / ydir.name, P.root / "predict_tmp" / slug / f"{ydir.name}_out"
            for d in (tmp_in, tmp_out):
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
            for name in new:
                try:
                    os.link(ydir / name, tmp_in / name)
                except OSError:
                    shutil.copy2(ydir / name, tmp_in / name)
            print(f"[{slug} {ydir.name}] predicting {len(new)} new images ({len(old)} already predicted)", flush=True)
            subprocess.run(base + ["--images", str(tmp_in), "--output-dir", str(tmp_out)], cwd=repo, check=True)
            add = pd.read_csv(tmp_out / PRED)
            pd.concat([old, add], ignore_index=True).to_csv(pred, index=False)
            shutil.rmtree(tmp_in.parent, ignore_errors=True)
        merge(cfg, slug)


def expected_files(cfg, acc):
    """Image files that belong to the current sample: <id>.jpg, or the 4 <id>_yawNNN.jpg views of a panorama."""
    out = set()
    for r in acc.itertuples():
        out.update(pano_view_names(r.id) if is_pano_type(cfg, r.camera_type) else [f"{r.id}.jpg"])
    return out


def park_unused(cfg, P, slug):
    """Move images that are not in the current sample (earlier draws) to data/images_unused, so they are not predicted."""
    acc = current_accepted(cfg, P, slug)
    keep = expected_files(cfg, acc)
    files = [f for y in (P.images / slug).iterdir() if y.is_dir() for f in y.iterdir() if f.suffix.lower() in EXTS]
    n_out = sum(f.name not in keep for f in files)
    if files and (not keep or n_out > 0.6 * len(files)):
        raise SystemExit(f"[{slug}] {n_out:,} of {len(files):,} images are not in the current sample; refusing to move "
                         "them. Run download and streetlike for the current sample first.")
    moved = 0
    for ydir in (P.images / slug).iterdir():
        if not ydir.is_dir():
            continue
        for f in ydir.iterdir():
            if f.suffix.lower() in EXTS and f.name not in keep:
                dst = P.images_unused / slug / ydir.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(dst))
                moved += 1
    if moved:
        print(f"[{slug}] moved {moved:,} images that are not in the current sample to {P.images_unused / slug}")


VIEW = re.compile(r"_yaw(\d{3})$")


def classifier_checked(P, slug):
    """Ids (panorama ids for views) that the street-view classifier has scored (its score cache)."""
    f = P.filters / f"{slug}_streetlike_kept.scores.csv"
    if not f.exists():
        return set()
    paths = pd.read_csv(f, usecols=["path"]).path.astype(str)
    stems = paths.map(lambda s: s.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0])
    return set(stems.map(lambda s: VIEW.sub("", s)))


def merge(cfg, slug):
    """Join per-year predictions with the image metadata -> data/predictions/<city>_aq.csv."""
    P = paths(cfg)
    files = sorted((P.predictions / slug).glob(f"*/{PRED}"))
    if not files:
        return None
    pr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    stem = pr.file.map(lambda s: s.rsplit(".", 1)[0]).astype(str)
    pr["id"] = stem.map(lambda s: VIEW.sub("", s))
    pr = pr.drop(columns=["image", "folder", "file"], errors="ignore")
    num = [c for c in pr.columns if c.startswith(("predicted_", "lower_", "upper_"))]
    g = pr.groupby("id")
    pr = g[num].mean().join(g.size().rename("n_views")).reset_index()     # panorama = mean of its 4 views
    pr["file"] = pr.id + ".jpg"
    meta = current_accepted(cfg, P, slug).drop(columns=["status", "reason"])
    meta["is_pano"] = meta.camera_type.map(lambda t: is_pano_type(cfg, t))
    if cfg.get("streetlike_filter", {}).get("enabled", True):
        # images downloaded after the last 'streetlike' run have not been checked by the classifier yet
        checked = classifier_checked(P, slug)
        unchecked = ~meta.id.isin(checked)
        if unchecked.any():
            print(f"[{slug}] {int(unchecked.sum()):,} downloaded images have not been checked by the street-view "
                  "classifier and are left out: run 'streetlike', then 'download' and 'streetlike' again until no "
                  "new images are downloaded, then 'predict'")
            meta = meta[~unchecked]
    cand = pd.read_csv(P.samples / f"{slug}_candidates.csv", dtype={"id": str, "cell_id": str})
    cand = cand[["id", "lon", "lat", "cell_lon", "cell_lat", "local_time", "month", "local_hour", "utm_epsg"]]
    df = pr.merge(meta, on="id", how="inner").merge(cand, on="id", how="left", suffixes=("_computed", ""))
    bad = df.is_pano & df.n_views.ne(4)
    if bad.any():
        print(f"[{slug}] {int(bad.sum())} panoramas without all 4 view predictions dropped")
        df = df[~bad]
    # lon/lat = the position the image was sampled with (Mapillary coverage tiles, inside its cell); the Graph API's
    # computed position is kept as lon_computed/lat_computed (it is occasionally far off or invalid)
    df["iso_pleasant"], df["iso_eventful"] = iso_coords(df)
    lead = ["city", "id", "year", "month", "local_time", "local_hour", "cell_id", "cell_lon", "cell_lat", "lon", "lat"]
    aqc = [f"predicted_{a}" for a in AQ] + ["iso_pleasant", "iso_eventful"]
    rest = [c for c in df.columns if c not in lead + aqc]
    df = df[lead + aqc + rest].sort_values(["year", "cell_id"])
    out = P.predictions / f"{slug}_aq.csv"
    df.to_csv(out, index=False)
    print(f"[{slug}] {len(df):,} predicted images -> {out}"
          + (f" ({len(pr) - len(df)} predictions without metadata dropped)" if len(pr) > len(df) else ""))
    return out
