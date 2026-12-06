# Raw data (`python run_pipeline.py export`)

One folder per city, rewritten after each run. If anything changed, the earlier export is moved to
`<city>/history/<exported_at>/` first. These files hold no local paths and no tokens.

## `<city>_sample_images.csv`: every image drawn into the sample, one row each

| column | meaning |
|---|---|
| city, id | city slug; Mapillary image id |
| lon, lat | position the image was sampled with (Mapillary coverage tiles, WGS84) |
| lon_computed, lat_computed | position from the Mapillary Graph API (empty if never downloaded; occasionally far off) |
| captured_at_ms, local_time, year, month, local_hour | capture time (UTC ms; local time of the city) |
| is_pano, camera_type, make, model, width, height | camera information from Mapillary |
| compass_angle, quality_score | Mapillary compass angle (deg) and quality score |
| sequence_id, creator_id, organization_id | Mapillary sequence, uploader, organization |
| cell_ix, cell_iy, cell_id, cell_lon, cell_lat, utm_epsg | 200 m grid cell in the city's UTM zone, and its centre |
| cell_rank | random order of the cell within the city-year (cells beyond the cell cap are not sampled) |
| rank | order of the image within its cell-year (lower = used first; higher ranks are backups) |
| stratum_target | images wanted for this cell-year (at most 20; fewer when fewer frames are far enough apart) |
| attempted_at | when the download was tried |
| outcome | `predicted`: in `<city>_image_aq.csv`. `not_street_like`: rejected by the street-view classifier. `download_rejected`: rejected at download (see `outcome_reason`, e.g. fisheye, too small). `beyond_stratum_target`: downloaded but its cell-year already had enough images. `not_predicted`: in the sample but not predicted (see `outcome_reason`). `not_downloaded`: a backup that was not needed. |
| outcome_reason | details for `download_rejected` / `not_predicted` |
| streetview_probability | street-view classifier (LORA_J) probability; for a panorama, the mean over its 4 views |
| file | image file name (only for predicted images) |
| mapillary_url | link to the image on Mapillary |

## `<city>_image_aq.csv`: one row per predicted image

The 8 AQs (pleasant, eventful, chaotic, vibrant, uneventful, calm, annoying, monotonous) on the 1-5 scale, from the
photo-only ViewingSoundPAQ model (see `manifest.json` for the Hugging Face commit and the model file's md5).

| column | meaning |
|---|---|
| predicted_<aq> | predicted AQ |
| lower_<aq>, upper_<aq> | 80% prediction range for this photo (rough per-photo SD = (upper - lower) / 2.563) |
| iso_pleasant, iso_eventful | ISOPleasant / ISOEventful (ISO/TS 12913-3) from the 8 predictions |
| n_views | 1 for a normal photo; 4 for a panorama (values are the means of its 4 views) |
| streetview_probability | as above |
| other columns | the same metadata as in `<city>_sample_images.csv` |

## `<city>_panorama_view_aq.csv`: one row per panorama view

id (panorama id), yaw (0 / 90 / 180 / 270 degrees, the view's direction within the panorama), file, predicted_<aq>, lower_<aq>,
upper_<aq>, streetview_probability of that view. The panorama's row in `<city>_image_aq.csv` is the mean of these 4.

## `manifest.json`

Export time, model (repo, commit, md5, number of training pairs), the sampling and panorama settings, row counts,
counts per outcome, and the md5 of each file.
