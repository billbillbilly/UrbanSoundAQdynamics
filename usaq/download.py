"""Step 5: fetch image metadata (Graph API) and download thumbnails for the sampled strata.

For each (cell, year) stratum, candidates are tried in rank order until images_per_cell_year are accepted.
An image is accepted if camera_type is in mapillary.camera_types (default perspective), the thumbnail downloads and
opens, and its short side >= min_image_side. With sampling.include_panoramas, panoramas (panorama_camera_types) are
accepted too: the pano_thumb_size (2048) equirectangular thumbnail goes to data/images_pano/<city>/<year>/<id>.jpg and
is cut into 4 perspective views (yaw 0/90/180/270, 90 degree FOV, 512 px; the training view format, code from the
ViewingSoundPAQ repo) saved as data/images/<city>/<year>/<id>_yawNNN.jpg. The 4 views are predicted and averaged. Ids listed in
data/filters/<city>_rejected.csv (e.g. by the street-view classifier (LORA_J)) are skipped, so rerunning this step fills
their strata with the next backup. Fully resumable: data/logs/<city>_downloads.csv records every attempt.
Thumbnail URLs expire, so metadata is always fetched right before downloading.
"""
from __future__ import annotations

import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .common import is_pano_type, mapillary_token, paths, session

GRAPH = "https://graph.mapillary.com/{id}"
LOG_COLS = ["id", "city", "year", "cell_id", "rank", "status", "reason", "path", "camera_type", "make", "model",
            "width", "height", "captured_at_ms", "lon", "lat", "compass_angle", "quality_score", "sequence_id",
            "creator_id", "attempted_at"]


def read_log(P, slug):
    f = P.logs / f"{slug}_downloads.csv"
    if not f.exists():
        return pd.DataFrame(columns=LOG_COLS)
    d = pd.read_csv(f, dtype={"id": str, "cell_id": str, "sequence_id": str, "creator_id": str})
    return d.drop_duplicates("id", keep="last")


def read_rejected(P, slug):
    f = P.filters / f"{slug}_rejected.csv"
    return set(pd.read_csv(f, dtype={"id": str}).id) if f.exists() else set()


def _meta(sess, token, image_id, size, pano_size):
    thumbs = ",".join(sorted({f"thumb_{size}_url", f"thumb_{pano_size}_url"}))
    fields = (f"id,captured_at,camera_type,is_pano,make,model,width,height,geometry,computed_geometry,"
              f"compass_angle,computed_compass_angle,sequence,creator,{thumbs}")
    r = sess.get(GRAPH.format(id=image_id), params={"fields": fields},
                 headers={"Authorization": f"OAuth {token}"}, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def _try_one(sess, token, row, cfg, P):
    m = cfg["mapillary"]
    size = int(m.get("thumb_size", 1024))
    pano_size = int(m.get("pano_thumb_size", 2048))
    base = {"id": row.id, "city": row.city, "year": int(row.year), "cell_id": row.cell_id, "rank": int(row["rank"]),
            "sequence_id": row.sequence_id, "creator_id": row.creator_id, "quality_score": row.quality_score,
            "attempted_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        md = _meta(sess, token, row.id, size, pano_size)
    except Exception as e:                                       # network / server error: retry on a later run
        return {**base, "status": "error", "reason": f"metadata: {e}"[:200]}
    if md is None:
        return {**base, "status": "rejected", "reason": "not_found"}
    geo = md.get("computed_geometry") or md.get("geometry") or {}
    lon, lat = (geo.get("coordinates") or [row.lon, row.lat])[:2]
    info = {"camera_type": md.get("camera_type"), "make": md.get("make"), "model": md.get("model"),
            "width": md.get("width"), "height": md.get("height"), "captured_at_ms": md.get("captured_at"),
            "lon": lon, "lat": lat, "compass_angle": md.get("computed_compass_angle", md.get("compass_angle")),
            "creator_id": (md.get("creator") or {}).get("id", row.creator_id)}
    base.update(info)
    pano = bool(md.get("is_pano")) or is_pano_type(cfg, md.get("camera_type"))
    if pano:
        if not cfg["sampling"].get("include_panoramas", False):
            return {**base, "status": "rejected", "reason": f"panorama camera_type={md.get('camera_type')}"}
        base["camera_type"] = md.get("camera_type") or "spherical"
    elif str(md.get("camera_type")).lower() not in {c.lower() for c in m["camera_types"]}:
        return {**base, "status": "rejected", "reason": f"camera_type={md.get('camera_type')}"}
    url = md.get(f"thumb_{pano_size if pano else size}_url")
    if not url:
        return {**base, "status": "rejected", "reason": "no_thumbnail"}
    folder = P.images_pano if pano else P.images
    dest = folder / row.city / str(int(row.year)) / f"{row.id}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = sess.get(url, timeout=120)
        r.raise_for_status()
        from PIL import Image
        with Image.open(io.BytesIO(r.content)) as im:
            im.load()
            w, h = im.size
            if min(w, h) < int(m.get("min_image_side", 400)):
                return {**base, "status": "rejected", "reason": f"too_small {w}x{h}"}
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(r.content)                               # original bytes, no re-encoding
        tmp.replace(dest)
    except Exception as e:
        return {**base, "status": "error", "reason": f"download: {e}"[:200]}
    if pano:
        try:
            views, ok = _make_views(cfg)(dest, P.images / row.city / str(int(row.year)), str(row.id),
                                         int(cfg.get("panoramas", {}).get("view_size", 512)))
        except Exception as e:
            return {**base, "status": "error", "reason": f"panorama views: {e}"[:200]}
        if not ok:   # not a 360 image after all (aspect < 1.8): make_views saved it as one ordinary image
            base["camera_type"] = f"{base['camera_type']}_not_360"
    return {**base, "status": "accepted", "reason": "", "path": str(dest), "width": w, "height": h}


_MAKE_VIEWS = {}


def _make_views(cfg):
    """make_views from the ViewingSoundPAQ repo (scripts/common/panorama_views.py), i.e. the training view format."""
    if "f" not in _MAKE_VIEWS:
        import importlib.util
        from .viewingsoundpaq import ensure_repo
        src = ensure_repo(cfg).dir / "scripts" / "common" / "panorama_views.py"
        spec = importlib.util.spec_from_file_location("vsp_panorama_views", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MAKE_VIEWS["f"] = mod.make_views
    return _MAKE_VIEWS["f"]


def _pending(rows, need, done_ids, skip_ids):
    """True if the stratum's sample is not yet filled in rank order: walking the candidates by rank (rejected ones
    skipped), a candidate that is neither downloaded nor rejected comes before `need` downloaded ones. Counting any
    downloaded candidate instead would keep images from an earlier draw of the sample when the pool changes (e.g.
    after widening local_hours), so higher-ranked new candidates would never be fetched."""
    have = 0
    for i in rows.id:
        if have >= need:
            return False
        if i in skip_ids:
            continue
        if i in done_ids:
            have += 1
        else:
            return True
    return False


def _stratum(sess, token, rows, need, done_ids, skip_ids, cfg, P):
    """Fill the stratum in rank order: already downloaded candidates count where they rank, missing ones are fetched."""
    out, have = [], 0
    for _, row in rows.iterrows():
        if have >= need:
            break
        if row.id in skip_ids:
            continue
        if row.id in done_ids:
            have += 1
            continue
        res = _try_one(sess, token, row, cfg, P)
        out.append(res)
        if res["status"] == "accepted":
            have += 1
    return out, have


def run(cfg, cities, limit_strata=None):
    P = paths(cfg)
    token = mapillary_token(cfg)
    need = int(cfg["sampling"]["images_per_cell_year"])
    sess = session()
    if cfg["sampling"].get("include_panoramas", False):
        _make_views(cfg)                                          # load once, before the download threads start
    for slug in cities:
        src = P.samples / f"{slug}_candidates.csv"
        if not src.exists():
            raise SystemExit(f"Missing {src}; run the 'sample' step first.")
        cand = pd.read_csv(src, dtype={"id": str, "cell_id": str, "sequence_id": str, "creator_id": str})
        log = read_log(P, slug)
        rejected = read_rejected(P, slug)
        ok = log[(log.status == "accepted") & log.path.notna()]
        done_ids = {i for i, p in zip(ok.id, ok.path) if i not in rejected and _exists(p)}
        final = set(log.id[log.status == "rejected"]) | rejected               # never retried
        groups = [g.sort_values("rank") for _, g in cand.groupby(["year", "cell_id"])]
        target = (lambda g: int(g.stratum_target.iloc[0])) if "stratum_target" in cand else (lambda g: need)
        todo = [g for g in groups if _pending(g, target(g), done_ids, final)]
        short = [g for g in groups if sum(1 for i in g.id if i in done_ids) < target(g)]
        print(f"[{slug}] {len(groups):,} strata: {len(groups) - len(todo):,} complete in rank order, "
              f"{len(todo):,} to do ({len(short):,} below target by count)")
        if limit_strata:
            todo = todo[:limit_strata]
        if not todo:
            continue
        logf = P.logs / f"{slug}_downloads.csv"
        new = not logf.exists()
        n_acc = n_short = 0
        t0 = time.time()
        with open(logf, "a", newline="", encoding="utf-8") as fh, \
                ThreadPoolExecutor(int(cfg["mapillary"].get("download_workers", 16))) as ex:
            w = csv.DictWriter(fh, fieldnames=LOG_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            futs = {ex.submit(_stratum, sess, token, g, target(g), done_ids, final, cfg, P): target(g) for g in todo}
            for k, fu in enumerate(as_completed(futs), 1):
                rows, have = fu.result()
                for r in rows:
                    w.writerow(r)
                n_acc += sum(r["status"] == "accepted" for r in rows)
                n_short += have < futs[fu]
                if k % 200 == 0:
                    fh.flush()
                    print(f"  {k}/{len(todo)} strata, {n_acc} accepted, {time.time() - t0:.0f}s", flush=True)
        print(f"[{slug}] accepted {n_acc} new images; {n_short} strata still short "
              f"(no usable candidate left, or transient errors: rerun to retry errors)")
        summarize_log(P, slug)


def _exists(p):
    from pathlib import Path
    return isinstance(p, str) and Path(p).exists()


def summarize_log(P, slug):
    log = read_log(P, slug)
    rejected = read_rejected(P, slug)
    acc = log[(log.status == "accepted") & ~log.id.isin(rejected)]
    tab = acc.groupby("year").size().rename("accepted_images").to_frame()
    tab["rejections"] = log[log.status == "rejected"].groupby("year").size()
    tab["filtered_out"] = log[log.id.isin(rejected)].groupby("year").size()
    tab["errors"] = log[log.status == "error"].groupby("year").size()
    tab = tab.fillna(0).astype(int)
    tab.to_csv(P.logs / f"{slug}_downloads_by_year.csv")
    print(tab.to_string())


def current_accepted(cfg, P, slug):
    """Accepted, not rejected images of the CURRENT sample (at most images_per_cell_year per stratum, by rank).

    Images downloaded for an earlier draw of the sample stay on disk but are not part of the analysis."""
    log = read_log(P, slug)
    rej = read_rejected(P, slug)
    acc = log[(log.status == "accepted") & ~log.id.isin(rej) & log.path.map(_exists)].drop(columns=["rank"])
    acc = acc.copy()
    cand = pd.read_csv(P.samples / f"{slug}_candidates.csv", dtype={"id": str, "cell_id": str},
                       usecols=lambda c: c in ("id", "rank", "stratum_target"))
    acc = acc.merge(cand, on="id", how="inner").sort_values("rank")
    if "stratum_target" not in acc:
        acc["stratum_target"] = int(cfg["sampling"]["images_per_cell_year"])
    pos = acc.groupby(["year", "cell_id"]).cumcount()
    return acc[pos < acc["stratum_target"]].drop(columns="stratum_target")
