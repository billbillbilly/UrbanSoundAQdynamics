# UrbanSoundAQdynamics

Predict how city soundscapes *look like they sound* from 2014 to 2024. We sample Mapillary street-view photos inside the
boundaries of 10 US cities, up to 20 per 200 m grid cell per year, and run our photo-only AQ model on each photo.
The model is the final ViewingSoundPAQ model from Hugging Face ([xiaohaoy/ViewingSoundPAQ](https://huggingface.co/xiaohaoy/ViewingSoundPAQ), `models/final/model_siglip_krr_pe.npz`). It predicts the 8 perceived affective qualities
(pleasant, eventful, chaotic, vibrant, uneventful, calm, annoying, monotonous).

Cities: Manhattan, Seattle, Los Angeles, San Francisco, Chicago, Austin, Miami, Washington DC, Boston, Nashville.

## 1. Setup

```bash
conda create -n urbansound-aq python=3.11 -y
conda activate urbansound-aq
pip install -r requirements.txt
hf auth login        # once, if the Hugging Face repo is private (or set HF_TOKEN)
```

**Mapillary token.** Create an app at https://www.mapillary.com/dashboard/developers and copy its *client token*
(`MLY|<app id>|<secret>`). Read-only access is enough. Then do one of these:

- PowerShell: `$env:MAPILLARY_TOKEN = "MLY|..."` (or `setx MAPILLARY_TOKEN "MLY|..."` to keep it).
- bash: `export MAPILLARY_TOKEN="MLY|..."`
- Put it in `config/mapillary_token.txt`. That file is git-ignored.

## 2. Run

All steps in one go, with a log in `data/logs/run_all_<date>.log` (stops at the first error; re-running resumes):

```bash
bash run_all.sh                    # all cities
bash run_all.sh manhattan boston   # only these
SMOKE_TEST=1 bash run_all.sh       # with the 20-strata download test first
```

## 3. Sampling

- **Strata.** A fixed 200 m grid per city; a stratum is one cell in one year. `images_per_cell_year` (20) is the most
  images kept per stratum. `backups_per_cell_year` (10) more are drawn as replacements for images that fail the download
  checks or the street-view classifier, so a stratum can end up with fewer than 20 when its candidates run out.
- **Spacing.** `min_spacing_m_within_sequence` ([40, 25]): frames of one drive are a few metres apart, so frames are
  picked in passes: first those at least 40 m from every frame already picked from the same capture sequence, then
  those at least 25 m. A later, smaller spacing only adds frames; it never drops a pick of an earlier pass. Images from
  different sequences are not thinned. A stratum's target (`stratum_target` in the candidates file) is min(20, number of
  spaced frames); closer frames are used only as backups, so a stratum whose few spaced frames are all rejected still
  gets replacements. Most cell-years have only 1-4 sequences, so most targets are below 20 (Manhattan: 50,067 picks in
  5,330 cell-years, 1,126 with the full 20; with 40 m alone 41,159 and 745).
- **Predict** runs the model only on images without a prediction (through a temporary folder) and keeps the earlier
  predictions of the same year folder.
- **Order.** Candidates are ranked by a random key that is a hash of the seed and the image id, first image of each
  capture sequence first, so backups come from other drives. Changing the pool (for example adding panoramas) does not
  reshuffle the other images.
- **Panoramas** (`sampling.include_panoramas`, on). A panorama counts as one image of its stratum. Its 2048 px
  equirectangular thumbnail is kept in `data/images_pano/` and cut into 4 perspective views (yaw 0/90/180/270, 90 degree
  field of view, 512 px; the view format of all training pairs, code from the ViewingSoundPAQ repo):
  `data/images/<city>/<year>/<id>_yaw000.jpg` ... `_yaw270.jpg`. The street-view classifier scores the 4 views and keeps
  the panorama when at least `panoramas.min_streetlike_views` (2) pass. The model predicts the 4 views and the panorama's
  predictions, lower and upper values are their means (`n_views` = 4, `is_pano` = true in `<city>_aq.csv`).


## 4. Figures (`plot`, files in `data/figures/<city>/`)

The paper figures for each city, made by `plotting/paper_figures.py` (from `F:\spatial_temporal_AQ\aq_analysis`).
Only the functions it uses are kept: `fig_workflow.py` (hexagons, Gi*, map frame), `fig_hotspots.py` (hexagon Gi*
with FDR, input columns; shifts values to positive before esda's Gi*, which otherwise flips the sign for negative
variables such as the ISO coordinates) and `fig_types_plot.py` (Figure 2 matrix). Settings in the `plot` block of `config/pipeline.json`.

- Input `data/predictions/<city>_aq.csv`. The panorama offset and the city-wide year effect are removed first
  (`panorama_offset_removed.csv`, `year_effects_removed.csv`).
- Study area `data/boundaries/<city>_land.geojson`: the `boundaries` step now also writes this land outline, the city
  boundary minus the Census TIGER area-water polygons of every county it touches (Manhattan: about 59 of 82 km2). Run
  `python run_pipeline.py boundaries` once to make it for cities that already have a boundary.
- Hexagons of `plot.hex_size` (200 m) in the city's UTM zone.
- Figure 1 (`figure_1_hexagon_aq_and_variability_by_season.pdf`): columns all seasons + each season; four rows of hot
  and cold spots: ISO pleasantness, ISO eventfulness, soundscape variability (width of each photo's 80% AQ range,
  mean over the 8 AQs: how much the sound at that kind of scene can vary from moment to moment) and residual
  variability (the part a linear fit on the 8 predicted AQs does not explain). Gi* on hexagon means with FDR; grey = tested, not
  significant. The 8 AQs come in opposite pairs
  (pleasant/annoying, calm/chaotic, eventful/uneventful, vibrant/monotonous), so the two ISO coordinates carry the
  pattern. Appendix: Figure S1 (`figure_S1_hexagon_gi_star_aq_hotspots_by_season.pdf`) has the 8 AQs; Figure S2
  (`figure_S2_hexagon_variability_means_by_season.pdf`, made with Figure 1) the hexagon means of the two variability
  measures.
- Figure 2 (`figure_2_hexagon_season_time_of_day_aq_response_types.pdf`): for each hexagon, season and time of day, the
  shift of the 8 AQs from the hexagon's own average, placed on the ISO circumplex: More peaceful / More lively / More
  stressful / More boring than usual by quadrant, or Close to usual (shift under `plot.close_threshold`, 5%).
- Needs matplotlib, libpysal and esda (in `requirements.txt`). `plot.python` can name another Python environment.

## 5. Raw data (`export`, files in `data/raw/<city>/`)

Saved after `predict` (also part of `all`). Columns are described in `data/raw/README.md` (copied from
`usaq/raw_README.md`). No local paths or tokens are written. If anything changed since the last export, the earlier
files are moved to `data/raw/<city>/history/<exported_at>/` first, so earlier runs are kept.

- `<city>_sample_images.csv`: every image drawn into the sample (selected images and backups) with its Mapillary
  metadata, cell-year, rank, street-view probability and `outcome` (predicted, not_street_like, download_rejected,
  beyond_stratum_target, not_predicted, not_downloaded).
- `<city>_image_aq.csv`: one row per predicted image: 8 AQs, their 80% ranges, ISOPleasant/ISOEventful, metadata,
  Mapillary link.
- `<city>_panorama_view_aq.csv`: the 4 views of each panorama with their own predictions (the panorama row is their mean).
- `manifest.json`: export time, model commit and md5, sampling settings, row counts, outcome counts, file md5s.

## 6. City analysis (`analysis/analyze_city.py`, files in `data/analysis/<city>/`)

Season and time of day, (optional) Flickr vs Mapillary, and soundscape variability, from `data/raw/<city>/<city>_image_aq.csv`.
Method notes are at the top of the script; results in `summary.md`, `tables/` and `figures/`.

```bash
python analysis/analyze_city.py --city manhattan --flickr F:/spatial_temporal_AQ/aq_final/predictions_siglip.csv \
    --boundary F:/spatial_temporal_AQ/aq_analysis/boundary/manhattan_land_2020.geojson
```
