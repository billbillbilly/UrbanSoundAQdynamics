#!/usr/bin/env python3
"""UrbanSoundAQdynamics pipeline: Mapillary street views 2014-2024 in 10 US cities -> photo-only AQ predictions.

Steps (run in order; every step resumes and skips finished work):
  boundaries   city boundaries (Census cartographic files)            -> data/boundaries/<city>.geojson
  enumerate    all Mapillary images in the boundary, 2014-2024         -> data/points/<city>.parquet
  buildings    drop images inside building footprints (Overture)     -> data/points/<city>_outdoor.parquet
  sample       (200 m cell x year) stratified sample with backups      -> data/samples/<city>_candidates.csv
  download     metadata + thumbnails of the sample                     -> data/images/<city>/<year>/<id>.jpg
  streetlike   street-view classifier (LORA_J), rejects -> backups   -> data/filters/<city>_rejected.csv
  predict      8 AQ + ISOPleasant/ISOEventful with the final photo model (ViewingSoundPAQ) -> data/predictions/<city>_aq.csv
  export       raw data: sampled images + outcome, per-image AQs, panorama views -> data/raw/<city>/
  summarize    city x year tables, panorama offset, coverage           -> data/summary/*.csv
  plot         paper Figures 1, 2, S1, S2 per city (plotting/paper_figures.py) -> data/figures/<city>/*.pdf
  all          everything above; download/streetlike alternate up to streetlike_filter.rounds times

Examples:
  python run_pipeline.py boundaries
  python run_pipeline.py enumerate --cities manhattan boston
  python run_pipeline.py sample --cities all --force
  python run_pipeline.py download --cities manhattan --limit-strata 20      # quick test
  python run_pipeline.py all --cities manhattan
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from usaq.common import load_config, select_cities  # noqa: E402

STEPS = ["boundaries", "enumerate", "buildings", "sample", "download", "streetlike", "predict", "export", "summarize", "plot"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS + ["all"])
    ap.add_argument("--cities", nargs="+", default=["all"], help="city slugs from config/cities.json, or 'all'")
    ap.add_argument("--config", default=None, help="pipeline config (default config/pipeline.json)")
    ap.add_argument("--force", action="store_true", help="rebuild boundaries / points / outdoor points / sample even if present")
    ap.add_argument("--limit-strata", type=int, default=None, help="download: only this many strata per city (testing)")
    ap.add_argument("--years", type=int, nargs="+", default=None, help="predict: only these years")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cities = select_cities(cfg, a.cities)
    steps = STEPS if a.step == "all" else [a.step]

    from usaq import boundaries, buildings, coverage, download, export, plot, predict, sample, streetlike, summarize
    for st in steps:
        print(f"\n===== {st} =====", flush=True)
        if st == "boundaries":
            boundaries.run(cfg, cities, a.force)
        elif st == "enumerate":
            coverage.run(cfg, cities, a.force)
        elif st == "buildings":
            if not cfg.get("buildings_filter", {}).get("enabled", True):
                print("building-footprint filter disabled in config")
                continue
            buildings.run(cfg, cities, a.force)
        elif st == "sample":
            sample.run(cfg, cities, a.force)
        elif st == "download":
            download.run(cfg, cities, a.limit_strata)
        elif st == "streetlike":
            if not cfg["streetlike_filter"].get("enabled", True):
                print("street-view classifier (LORA_J) disabled in config")
                continue
            # score -> refill rejected strata from backups -> score the new images, until nothing new is rejected;
            # it always ends with a scoring pass, so 'predict' never sees unchecked images
            rounds = int(cfg["streetlike_filter"].get("rounds", 5))
            n = streetlike.run(cfg, cities)
            for r in range(rounds):
                if n == 0:
                    break
                print(f"\n----- refill round {r + 1}: download backups for {n} rejected images -----")
                download.run(cfg, cities, a.limit_strata)
                n = streetlike.run(cfg, cities)
        elif st == "predict":
            predict.run(cfg, cities, a.years)
        elif st == "export":
            export.run(cfg, cities)
        elif st == "summarize":
            summarize.run(cfg, cities)
        elif st == "plot":
            plot.run(cfg, cities)


if __name__ == "__main__":
    main()
