"""Step 9: the two paper figures for each city, made with plotting/paper_figures.py (from the analysis
folder F:\\spatial_temporal_AQ\\aq_analysis; only the functions it uses are kept, in plotting/fig_*.py).

  Figure 1  AQ hot / cold spots by season: Gi* on 200 m hexagon means, FDR, levels that hold in >= 80% of redraws
            within the photos' 80% prediction ranges drawn solid, the rest faded.
  Figure 2  season x time-of-day response types per hexagon: More peaceful / More lively / More stressful /
            More boring than usual (ISO circumplex quadrant of the shift from the hexagon's own average) or
            Close to usual (shift < plot.close_threshold %).

Input data/predictions/<city>_aq.csv; panorama offset and city-wide year effect removed first (see paper_figures.py).
Study area = data/boundaries/<city>_land.geojson (falls back to <city>.geojson). Hexagons use the city's UTM zone.
Output data/figures/<city>/. plot.python can name another Python environment with the plotting packages.
"""
from __future__ import annotations

import subprocess
import sys

from .common import ROOT, paths, read_boundary, utm_crs


def run(cfg, cities):
    P = paths(cfg)
    c = cfg.get("plot", {})
    py = c.get("python") or sys.executable
    script = ROOT / "plotting" / "paper_figures.py"
    for slug in cities:
        inp = P.predictions / f"{slug}_aq.csv"
        if not inp.exists():
            print(f"[{slug}] no predictions ({inp}); run 'predict' first")
            continue
        land = P.boundaries / f"{slug}_land.geojson"
        area = land if land.exists() else P.boundaries / f"{slug}.geojson"
        if not land.exists():
            print(f"[{slug}] no land outline yet; using {area.name} (run 'boundaries' to make {land.name})")
        epsg = utm_crs(read_boundary(cfg, slug)).to_epsg()
        out = P.root / "figures" / slug
        out.mkdir(parents=True, exist_ok=True)
        cmd = [py, str(script), "--input", str(inp), "--source", "mapillary", "--boundary", str(area),
               "--outdir", str(out), "--projected-crs", f"EPSG:{epsg}",
               "--hex-size", str(c.get("hex_size", 200)), "--min-group", str(c.get("min_group", 3)),
               "--close-threshold", str(c.get("close_threshold", 5.0)),
               "--figures", *[str(f) for f in c.get("figures", ["1", "2"])]]
        print(f"[{slug}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        print(f"[{slug}] figures -> {out}")
