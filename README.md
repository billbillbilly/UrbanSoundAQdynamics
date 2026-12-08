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
