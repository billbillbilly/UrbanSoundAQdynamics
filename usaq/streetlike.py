"""Step 6 (optional, on by default): street-view classifier (LORA_J), the one used for the YFCC data.

Runs scripts/data_preparation/datasets/score_streetview_like.py of the ViewingSoundPAQ repo (Hugging Face; visual-soundscape env) on every accepted image that has
not been scored yet. Images it rejects (close-ups, interiors incl. vehicle interiors, parks without street context,
skylines, ...) are listed in data/filters/<city>_rejected.csv and moved to data/images_rejected/, so the next
'download' run fills their strata with backups. Scores are cached by the classifier script, so repeated rounds
only score new images.

Panoramas are scored through their 4 perspective views; a panorama is kept when at least
panoramas.min_streetlike_views (2) of its views pass, otherwise the panorama and its views are rejected.
"""
from __future__ import annotations

import shutil
import subprocess

import pandas as pd

from .common import is_pano_type, pano_view_names, paths, resolve
from .download import current_accepted
from .viewingsoundpaq import ensure_repo


def run(cfg, cities):
    P = paths(cfg)
    f = cfg["streetlike_filter"]
    m = cfg["model"]
    repo = ensure_repo(cfg).dir
    total_new_rejects = 0
    for slug in cities:
        acc = current_accepted(cfg, P, slug).copy()
        if acc.empty:
            print(f"[{slug}] no accepted images to score")
            continue
        inp = P.filters / f"{slug}_streetlike_input.csv"
        out = P.filters / f"{slug}_streetlike_kept.csv"
        acc["pano"] = acc.camera_type.map(lambda t: is_pano_type(cfg, t))
        rows = []
        for r in acc.itertuples():
            if r.pano:      # score the 4 views; ids <id>_yawNNN
                vdir = P.images / slug / str(int(r.year))
                for name in pano_view_names(r.id):
                    rows.append({"id": name[:-4], "base_id": r.id, "year": r.year, "photo_path": str(vdir / name)})
            else:
                rows.append({"id": r.id, "base_id": r.id, "year": r.year, "photo_path": str(resolve(r.path))})
        views = pd.DataFrame(rows)
        views = views[views.photo_path.map(lambda q: resolve(q).exists())]
        views[["id", "year", "photo_path"]].to_csv(inp, index=False)
        cmd = [m["python"], "scripts/data_preparation/datasets/score_streetview_like.py", "--input", str(inp), "--path-column", "photo_path",
               "--output", str(out), "--device", m.get("device", "cuda")]
        if f.get("classifier_root"):
            cmd += ["--classifier-root", str(resolve(f["classifier_root"]))]
        if f.get("threshold") is not None:
            cmd += ["--threshold", str(f["threshold"])]
        print(f"[{slug}] scoring {len(acc):,} images: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=repo, check=True)
        kept_views = set(pd.read_csv(out, dtype={"id": str}).id)
        n_kept = views.assign(k=views.id.isin(kept_views)).groupby("base_id").k.sum()
        need_views = int(cfg.get("panoramas", {}).get("min_streetlike_views", 2))
        keep = acc.apply(lambda r: n_kept.get(r.id, 0) >= (need_views if r.pano else 1), axis=1)
        drop = acc[~keep]
        if len(drop):
            rej_f = P.filters / f"{slug}_rejected.csv"
            drop[["id", "year"]].assign(reason="not_street_like").to_csv(rej_f, mode="a", index=False,
                                                                         header=not rej_f.exists())
            for _, r in drop.iterrows():
                files = [resolve(r.path)]
                if r.pano:
                    files += [P.images / slug / str(int(r.year)) / n for n in pano_view_names(r.id)]
                for src in files:
                    dst = P.images_rejected / slug / str(int(r.year)) / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if src.exists():
                        shutil.move(str(src), str(dst))
        total_new_rejects += len(drop)
        print(f"[{slug}] street-view classifier (LORA_J): kept {len(acc) - len(drop):,}, rejected {len(drop):,}"
              f" (panoramas: kept {int((acc.pano & keep).sum()):,} of {int(acc.pano.sum()):,})")
    return total_new_rejects
