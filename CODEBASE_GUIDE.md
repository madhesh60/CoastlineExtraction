# CoastlineExtraction — The Story of the Code

> **A simple, deep guide to `fwitmer/CoastlineExtraction`**
> Branch `dev` · commit `300c1a6` · rewritten 2026-10-29
>
> ⚠️ **Personal study aid, written with an AI assistant (Claude).** Keep it local. **Never commit it.** Never copy its text into Discussions, PRs or your proposal. The Alaska AI policy asks for your own words.
>
> **How citations work.** `file.py:120` means "open this file at line 120". Line numbers are valid for `dev@300c1a6`.
> - **Verified**: read in the code, or measured from file headers.
> - **Likely**: follows from reading the code, but not run.
> - **UNCLEAR**: cannot be confirmed from this repo.
>
> No pipeline or training script was executed while writing this guide.

---

## How to read this guide

This guide is a **story**. It follows **one satellite photo** from space until it becomes a **coastline line with an error score in metres**.

Every chapter in Part 2 has the same boxes:

| Box | What it tells you |
|---|---|
| 📖 **The story** | What happens, in plain words |
| ⚙️ **How the code does it** | The steps, with `file:line` |
| 📥 **In** → 📤 **Out** | What the step reads and what it writes |
| ⚠️ **Watch out** | Problems. IDs like **A1** point to [Part 4](#part-4--things-that-look-broken) |
| 💡 **Innovation** | Where you can improve things. IDs like **I1** point to [Part 3](#part-3--where-you-can-innovate) |

## Contents

- [Part 1 — The big picture](#part-1--the-big-picture)
- [Part 2 — The story, chapter by chapter](#part-2--the-story-chapter-by-chapter)
  - [Chapter 0 — The address book (settings)](#chapter-0--the-address-book-settings)
  - [Chapter 1 — Taking the photo (download)](#chapter-1--taking-the-photo-download)
  - [Chapter 2 — Finding the water (NDWI labels)](#chapter-2--finding-the-water-ndwi-labels)
  - [Chapter 3 — Stacking every photo on one map (alignment)](#chapter-3--stacking-every-photo-on-one-map-alignment)
  - [Chapter 4 — Writing the answer keys (masks for many photos)](#chapter-4--writing-the-answer-keys-masks-for-many-photos)
  - [Chapter 5 — Cutting puzzle pieces (tiles and augmentation)](#chapter-5--cutting-puzzle-pieces-tiles-and-augmentation)
  - [Chapter 6 — The students (training three models)](#chapter-6--the-students-training-three-models)
  - [Chapter 7 — The exam (prediction and evaluation)](#chapter-7--the-exam-prediction-and-evaluation)
  - [Chapter 8 — The ruler (RMSE in metres)](#chapter-8--the-ruler-rmse-in-metres)
  - [Chapter 9 — The report card (results so far)](#chapter-9--the-report-card-results-so-far)
  - [Chapter 10 — Side roads (legacy and side tools)](#chapter-10--side-roads-legacy-and-side-tools)
- [Part 3 — Where you can innovate](#part-3--where-you-can-innovate) ⭐
- [Part 4 — Things that look broken](#part-4--things-that-look-broken)
- [Part 5 — Set up and run safely](#part-5--set-up-and-run-safely)
- [Part 6 — Data cheat sheet](#part-6--data-cheat-sheet)
- [Part 7 — Questions for the mentors](#part-7--questions-for-the-mentors)
- [Part 8 — One-week reading plan](#part-8--one-week-reading-plan)
- [Part 9 — Glossary](#part-9--glossary)
- [Appendix — Folder map](#appendix--folder-map)

---

## Part 1 — The big picture

### 1.1 The story in 60 seconds

A small village in Alaska is losing its coast to the sea. Satellites photograph it often, but someone must trace the coastline on each photo by hand. This repo tries to do that automatically.

- **2024:** it used a physics trick — *water swallows near-infrared light* — to mark water pixels (**NDWI**) and draw the coastline. That worked well.
- **2025:** it built a "factory" to align photos, cut them into tiles and make answer keys.
- **2026:** it trained deep neural networks on those answer keys.

**The surprise:** the simple physics trick is **still the best**. Reading the code shows likely reasons:
1. The networks are never shown the near-infrared band.
2. The exam squeezes each photo into a tiny thumbnail.
3. One of the "trusted" lines used for scoring is not a coastline at all.

Each of these reasons is a door for your innovation.

### 1.2 The problem

**Deering** is a village on the north-west coast of Alaska (about 66.08° N, 162.72° W — `process_snap_data.py:40`). The Arctic is warming. Sea ice that used to protect the shore melts earlier, and storms hit harder. The coast is wearing away.

To predict how fast the coast will retreat, scientists need **many dated coastline positions**: where land met sea in 2016, 2017, 2018, and so on. Tracing these by hand is slow (Alaska GSoC ideas page, `uaanchorage/GSoC README.md:19`).

**Goal of this repo:** let a computer draw the coastline from satellite photos, and measure, in metres, how close its line is to a trusted line.

### 1.3 The idea in one line

```
  satellite photo  ──►  water mask  ──►  coastline line  ──►  error score (RMSE)
  (PlanetScope,         (each pixel:     (the edge of         (how far the line is
   3–5 m pixels)         water or land)   the water mask)      from a trusted line,
                                                               in metres; lower = better)
```

Four words to remember:

| Word | Meaning in one sentence |
|---|---|
| **NDWI** | A number per pixel, computed from green and near-infrared (NIR) light. High over water, low over land (`ndwi_labels.py:75`). |
| **Mask** | A picture where each pixel is 1 = water or 0 = land. |
| **Transect** | A short survey line drawn across the beach by the USGS. We measure where coastlines cross it. |
| **RMSE** | A kind of average distance, in metres, between two coastlines, measured along transects (`rmse.py:20-70`). |

### 1.4 Three summers of work

GSoC students built the repo over three years. Each one added a layer. This explains why some files look old or repeat each other.

| Year | Student (report folder) | What they added | Main files |
|---|---|---|---|
| before 2024 | earlier work (2020–22) | Old toolbox: TOA reflectance, k-means, AROSICS, GSW labels | `rastertools.py`, `batchprocess.py`, `label_inputs.py` |
| **2024** | Rawan Elframawy (`GSoC_Reports/GSoC-2024-Final-Report/`) | Auto-download, **sliding-window NDWI labels**, RMSE rewrite | `DeeringAutoDownloadCode.py`, `ndwi_labels.py`, `rmse.py` |
| **2025** | Ritika Kumari (`GSoC_Reports/GSoC-2025-Final-Report/`) | Config system, utils, **preprocessing pipeline** (align → mask → tile → augment) | `load_config.py`, `data_preprocessing/*`, `utils/*` |
| **2026** | Het Shah (`GSoC_Reports/GSoC-2026-Final-Report/`) | 2021–2025 data, **cloud quality control**, U-Net / Attention U-Net, DeepWaterMap, **SAM**, RMSE table | `clean_tiles.py`, `coastline_data_analysis.py`, `training_pipeline/*` |

### 1.5 The journey map

```
  LANE A - 2024: no learning                   LANE B - 2025/2026: deep learning
  ──────────────────────────                   ─────────────────────────────────

  Ch 0  config_template.json + load_config.py   (the address book every script reads)

  Ch 1  DeeringAutoDownloadCode.py  →  photos (.tif) + UDM quality masks
                 │                                                │
                 ▼                                                ▼
  Ch 2  ndwi_labels.py                         Ch 3  batch_align.py → georeference.py
        NDWI + local Otsu                            every photo on one 3.125 m grid
        → water mask → coastline                                  │
                 │                                                ▼
                 │                             Ch 4  create_masks.py               (2025)
                 │                                   clean_tiles.py +
                 │                                   coastline_data_analysis.py    (2026)
                 │                                   → NDWI answer keys
                 │                                                │
                 │                                                ▼
                 │                             Ch 5  tile_images.py → augment_tiles.py
                 │                                   512×512 pieces + 7 turned copies
                 │                                                │
                 │                                                ▼
                 │                             Ch 6  train_unet.py
                 │                                   train_deepwatermap.py
                 │                                   train_sam.py      → weights (.pth)
                 │                                                │
                 │                                                ▼
                 │                             Ch 7  evaluate_unet.py  (own copy of the ruler)
                 │                                   predict.py · run_sam_inference.py
                 ▼                                                │
  Ch 8  rmse.py = the ruler (gaps along USGS transects)           │
                 │                                                │
                 ▼                                                │
  Ch 9  RMSE in metres → the results table  ◄─────────────────────┘
        (lower = better)
```

**The whole pipeline on one page:**

| Ch | Step | Main file(s) | Reads | Writes |
|---|---|---|---|---|
| 0 | Settings | `config_template.json`, `load_config.py` | JSON | path strings |
| 1 | Download | `DeeringAutoDownloadCode.py` | API key, dates, area | photos + UDM2 masks |
| 2 | One-scene labels | `ndwi_labels.py`, `utils/shapefile_generator.py` | 1 photo + transect points | water mask `.tif` + coastline `.shp` |
| 3 | Align | `data_preprocessing/batch_align.py`, `georeference.py` | `raw_data/*.tif` | `*_aligned.tif`, `*_GeoRegistered.tif` |
| 4 | Answer keys | `create_masks.py` (2025); `clean_tiles.py`, `coastline_data_analysis.py` (2026) | aligned photos / 2026 tiles | NDWI masks |
| 5 | Tiles | `tile_images.py`, `augment_tiles.py`, `add_mask_band.py` | photos + masks | 512×512 tile pairs |
| 6 | Train | `train_unet.py`, `train_deepwatermap.py`, `train_sam.py` | tile pairs | `.pth` weights |
| 7 | Exam | `evaluate_unet.py`, `predict.py`, `run_sam_inference.py` | weights + test photos | coastline `.shp`, numbers |
| 8 | Score | `rmse.py` | 2 coastlines + transects | RMSE (stored in variables only) |

---

## Part 2 — The story, chapter by chapter

### Chapter 0 — The address book (settings)

**Files:** `config_template.json`, `load_config.py`

📖 **The story.**
Before any script can work, it must know *where things are*: which photo, which shapefile, which output folder. Instead of writing paths inside every script, the 2025 team put them in one "address book" (a JSON file) plus one helper file that turns entries into full paths.

⚙️ **How the code does it.**
1. `load_config.py:24-26` uses `config.json` if it exists, otherwise `config_template.json`.
2. The JSON holds folder names and **numbered lists of files**. Scripts pick a file **by its position in the list** (index 0, 1, 2…).
3. Helpers such as `get_image_path(config, 0)` join "repo folder + config folder + file name" (`load_config.py:33-67`).
4. Paths are relative to the repo folder (`:35`). **Always run scripts from the repo root.**

The list entries you will meet most:

| List[index] | File | Used by |
|---|---|---|
| `image_files[0]` | `268898_0369619_2016-10-15_0e14_BGRN_SR_clip.tif` | `ndwi_labels.py:297` |
| `shapefiles[0]` | `Deering_transect_points_2016_fw.shp` | `ndwi_labels.py:298` |
| `ground_truth_files[0]` | `2016_HiRes_Final_Coastline.shp` | `create_masks.py:354` (used as "points"!), `utils/rasterize_shapefile.py:71` |
| `ground_truth_files[2]` | `2016_HiRes_Final_Coastline_UTM3N.tif` | `georeference.py:174` (base image) |
| `ground_truth_files[3]` | `9-5-2016_Ortho_4Band_NDWI.tif` | **file is not in the repo** |
| `ground_truth_files[4]` | `9-5-2016_Ortho_4Band_NDWI_3.125m.tif` | `batch_align.py:43` (variable never used) |

*Helpers that exist:* `load_config` (`:28`) · `get_image_path` (`:33`) · `get_raw_data_path` (`:37`) · `get_shapefile_path` (`:41`) · `get_ground_truth_path` (`:45`) · `get_aligned_data_path` (`:49`) · `get_aligned_data_folder` (`:53`) · `get_georeference_output_folder` (`:57`) · `get_tile_images_output_folder` (`:61`) · `get_create_mask_output_folder` (`:65`, default `processed_data/results_create_mask`)

📥 **In:** `config.json` or `config_template.json` → 📤 **Out:** path strings for almost every script.

⚠️ **Watch out.**
- **A1 — the biggest blocker in the repo.** Five helpers that other scripts import **do not exist**:
  `get_augment_tiles_output_folder`, `get_training_config`, `get_model_save_path`, `get_georeference_files`, `get_add_mask_band_output_folder`.
  The `training` block shown in `README.md:96-104` is also missing from the template. Result: **7 scripts crash on import**, including training, prediction and evaluation (Verified).
- `config.json` is **not** in `.gitignore`. Never `git add` it.
- `raw_data_files` lists 32 scenes, but only 2 exist in `raw_data/`.

💡 **Innovation:** **I0** — restore the missing helpers. It is the foundation for everything else.

---

### Chapter 1 — Taking the photo (download)

**Files:** `DeeringAutoDownloadCode.py` (and the legacy `gsw_monthly_labels.py`)

📖 **The story.**
Planet Labs runs a fleet of small satellites called **PlanetScope**. They photograph the Earth's land almost every day. Each photo has 4 colours, called **bands**: Blue, Green, Red and Near-Infrared (NIR). This script is like ordering photos from Planet's shop: *"Give me clear summer photos of Deering between these dates, cut to this area."*

⚙️ **How the code does it.**
1. Read the API key from the environment variable `PL_API_KEY` (`:38-39`).
2. Build a search filter: cloud cover ≤ 10%, the Deering area polygon, a date range (`:172-220`).
3. Ask Planet's Data API for matching scene IDs (`:225-253`).
4. Throw away winter scenes and keep day-of-year 137–289 (`:283-309`), because snow and sea ice hide the coast.
5. Place an order that clips scenes to the area (`:318-348`). Product: `analytic_sr_udm2` = surface reflectance + UDM2 quality mask (`:417`).
6. Check every 60 seconds until the order is ready (`:353-376`), then download (`:381-405`).

Hard-coded today: item type `PSScene` (`:416`) · dates 2023-08-01 → 2023-08-10 (`:424-425`) · folder `D:/GSoC/download/` (`:433`) · area polygon (`:435-451`).

*Key functions:* `get_filter` (`:172`) · `get_images_ids` (`:225`) · `get_image_date` (`:258`) · `rem_winter` (`:283`) · `place_order` (`:318`) · `poll_for_success` (`:353`) · `download_results` (`:381`). Unused by the main block: `save_polygon` (`:61`), `get_boundry_from_file` (`:85`), `p` (`:108`).

📥 **In:** API key, dates, area → 📤 **Out:** GeoTIFF photos + UDM2 files (Planet decides the file names). You copy them into `raw_data/` by hand. The 2026 folder layout (`../new_data/<year>/tiles/`) was made by a step that is **not in the repo** (UNCLEAR).

> **What is a UDM?**
> The *Usable Data Mask* is a quality layer that Planet ships with every photo. It marks each pixel as clear, cloud, haze, shadow, snow, and so on.
> - **UDM1** = 1 band (old). The 2016 sample data in this repo only has UDM1.
> - **UDM2** = 8 bands (new). The 2026 work uses UDM2.

⚠️ **Watch out.** **E3** (the date check reads global variables, not its own parameters) · **E4** (only the first page of search results is read, so long date ranges may miss scenes — Likely).

💡 **Innovation:** **I10** — more data: dates and area from config, read all result pages, more years.

*Legacy cousin:* `gsw_monthly_labels.py` downloaded 30 m **Global Surface Water** (GSW) maps from Google Earth Engine to use as labels. It was the old baseline, with RMSE **72.16** (2024 report `:79`), far worse than NDWI. That is why NDWI became the label source.

---

### Chapter 2 — Finding the water (NDWI labels)

**Files:** `ndwi_labels.py`, `utils/shapefile_generator.py`, `utils/check_crs.py`, `utils/spatial_analysis.py`

📖 **The story.**
How can a computer know which pixel is water *without any learning*? It uses physics. **Water swallows near-infrared light**, while land and plants reflect it. Green light behaves the other way over water. So one simple formula separates them:

```
            Green − NIR
  NDWI  =  ─────────────        range: −1 … +1
            Green + NIR
```

| Surface | Green | NIR | NDWI |
|---|---|---|---|
| Water | medium | **very low** | **positive** (towards +1) |
| Land / plants | low to medium | **high** | **negative** (towards −1) |

Now we need a **cut-off** (threshold): "NDWI above *t* means water". One cut-off for the whole photo is unfair, because light, haze and mud in the water change across the scene. So the 2024 method acts like **a fair local judge**. It looks at a small neighbourhood around each transect point and picks the best cut-off *for that neighbourhood*. It uses **Otsu's method**, which finds the value that best splits a histogram into two groups.

Finally, the water mask is turned into a **line**: the coastline.

⚙️ **How the code does it** (`ndwi_labels.py`, function `get_ndwi_label` at `:36`).
1. Green = band 2. NIR = **the last band** (`:69-71`): band 4 for PlanetScope, band 5 for RapidEye.
2. Compute NDWI per pixel (`:75`). Divide-by-zero becomes 0 (`:76`).
3. Smooth it with a 9×9 Gaussian blur, sigma 6 (`:29-31`, `:80-82`).
4. Move the 252 transect points into the photo's coordinate system (`:100-103`).
5. Around each point, cut a 201×201 px window (±100 px, `:36`, `:130`). Skip windows cut off by the image edge (`:161-163`).
6. Turn NDWI into 8-bit with `×127 + 128`, giving values 1…255 (`:145-153`).
7. **Otsu threshold inside each window** (`:167`). Water = NDWI ≥ threshold (`:169`). Windows are combined with OR (`:170`).
8. Outside all windows, use one global threshold = mean of the window thresholds **+ 10** (`:186-188`).
9. Final mask = window result where windows exist, global result elsewhere (`:191-192`).
10. Save the mask and draw its coastline (`:209`), plus PNG plots (`:212`).

**From mask to line** (`utils/shapefile_generator.py`):
1. Save the mask as a uint8 GeoTIFF, 1 = water (`:229-246`).
2. Clean it with **Chan–Vese**, an "active contour" that splits an image into two regions, for 5 steps (`:141`, `:148-149`).
3. Remove specks: open + close with a 9×9 kernel (`:152`).
4. Trace the 0.5 contour (`:155`). Convert pixel (row, col) into map metres (`:85-103`).
5. Save it as a MultiLineString shapefile in EPSG:32603 (`:106-119`).

*Small helpers:* `utils/check_crs.py` prints and compares coordinate systems (`check_crs` `:18`, `crs_match` `:47`). `utils/spatial_analysis.py` prints whether the points and the photo overlap (`log_spatial_info` `:9`).

*Key functions:* `get_ndwi_label` (`ndwi_labels.py:36`) · `save_ndwi_plots` (`:218`) · `morph_transform` (`shapefile_generator.py:33`) · `extract_contours` (`:62`) · `contours_to_multilinestring` (`:85`) · `save_shapefile` (`:106`) · `coastline_shp_from_raster` (`:122`) · `create_intersect_points` (`:169`) · `save_and_process` (`:199`) · `save_concatenated_ndwi_with_shapefile` (`:216`)

📥 **In:**
- `sample_data/PlanetLabs/268898_0369619_2016-10-15_0e14_BGRN_SR_clip.tif` (4 bands, uint16, 2186×1699 px, 3.125 m)
- `USGS_Coastlines/Deering_transect_points_2016_fw.shp` (252 points)

📤 **Out** (into `result_ndwi_labels/`, a **tracked** folder):
- `…_concatenated_ndwi.tif` (water mask)
- `…_concatenated_ndwi_Coast_Contour.shp` (coastline)
- `reprojected_points.shp`, and 3 PNG plots

> **🔑 Key idea — remember this, it matters later.**
> These NDWI masks become the **answer keys** (pseudo-labels) for every deep model. They are made automatically, not drawn by humans. So the deep models are trained to **imitate NDWI**. Human-drawn lines are used only for the final score.

⚠️ **Watch out.** **D7** (a "majority vote" result is computed but never saved) · **D8** (the `+10` magic number) · **D9** (land is tagged as "no data").

💡 **Innovation:** **I6** (better answer keys) · **I5** (ignore cloudy pixels before Otsu) · **I8** (window size near cliffs).

---

### Chapter 3 — Stacking every photo on one map (alignment)

**Files:** `data_preprocessing/batch_align.py`, `data_preprocessing/georeference.py`

📖 **The story.**
Photos from different days and satellites don't line up perfectly. Their pixel sizes differ (3 m, 5 m), and their positions shift a little. Think of stacking tracing papers: the same rock must land on the same spot on every sheet. That takes two steps:
1. **Put every photo on the same grid**: same map projection, same pixel size, same edges (`batch_align.py`).
2. **Nudge** each photo by a few pixels, so its features match a reference exactly. This is called **coregistration** (`georeference.py`).

⚙️ **How the code does it.**

*`batch_align.py`* runs the GDAL tool `gdalwarp` on every `.tif` in `raw_data/` (`:65-81`):

| Setting | Value | Line |
|---|---|---|
| Projection | EPSG:32603 (UTM zone 3N, metres) | `:60` |
| Pixel size | 3.125 m | `:61` |
| Area | [598355.0, 7326619.0, 605849.5, 7334628.5] → 2398×2563 px | `:62` |
| Resampling | bilinear | `:76` |

This grid matches `ground_truth/9-5-2016_Ortho_4Band_NDWI_3.125m.tif` exactly (Verified).

*`georeference.py`* is meant to use the **AROSICS** library:
1. Measure small shifts against a base image: `COREG(max_shift=2, window_size=(128,128), grid_res=50, min_corr=0.3)` (`:113-118`).
2. If any shift is > 0.1, correct it (`:124-129`). Otherwise, copy the file (`:130-134`).
3. On any error, copy the file (`:138-144`).

*Key functions:* `check_image_extent` (`:38`) · `georeference` (`:64`). `batch_align.py` has no functions; it is one loop (`:65-81`).

📥 **In:** `raw_data/*.tif` (1 PlanetScope 4-band, 1 RapidEye 5-band)
📤 **Out:** `processed_data/results_batch_align/<name>_aligned.tif` → `processed_data/results_georeference/<name>_aligned_GeoRegistered.tif`

⚠️ **Watch out.**
- **A2 — coregistration never happens.** The AROSICS import is commented out (`georeference.py:30`), so every file is just copied. The committed `_GeoRegistered.tif` files are **byte-identical** to the aligned ones (Verified with md5). Also, `glob` is never imported (`:209`), so running the script directly crashes (Likely).
- **D10** — the committed aligned files use an **older 5.5328 m** grid, not the 3.125 m grid in the code. The docstring says 0.5 m.
- **D11** — the base image is a thin rasterized *line* (`:174`), which is a poor reference for image matching (Likely).

💡 **Innovation:** **I13** (make coregistration real) · **I11** (put SWIR or elevation layers on this same grid).

---

### Chapter 4 — Writing the answer keys (masks for many photos)

**Files:**
- 2025: `data_preprocessing/create_masks.py`
- 2026: `data_preprocessing/clean_tiles.py`, `data_preprocessing/coastline_data_analysis.py`, `data_preprocessing/generate_outputs_and_pdfs.py`

📖 **The story.**
A student needs many examples with answers. Chapter 2 made an answer key for *one* photo. Now we need answer keys for *many* photos.
- The **2025** team copied the Chapter 2 method into a batch script.
- The **2026** team went further. First they **threw out cloudy tiles**. Then they made a mask for each tile. When a tile's coastline looked unreliable, they **repaired it using that month's average coastline**.

#### 4a. The 2025 way — `create_masks.py`

It repeats the steps of `ndwi_labels.py` (`:66-201`), with these differences:

| | `ndwi_labels.py` (2024) | `create_masks.py` (2025) |
|---|---|---|
| Majority threshold | 0.55 | 0.05 (`:37`) |
| Final mask | window result, else global (`:192`) | global **OR** windows, a union (`:217-223`) |
| Windows with threshold 0 or 1 | kept | skipped (`:181-187`) |
| No valid window | — | threshold defaults to 128 (`:204-207`) |
| Points reprojected | always | only if the CRS differs (`:111-115`) |
| Output | `result_ndwi_labels/` | one folder per image in `processed_data/results_create_mask/` |

*Key functions:* `get_ndwi_label` (`:40`) · `save_ndwi_plots` (`:278`)

⚠️ **A1** (it imports the missing `get_georeference_files` at `:25`, so it crashes) · **D6** (its "points" file is really the hi-res coastline *polyline*, `:354`) · **A3** (a save call passes 4 arguments to a 3-parameter function; the error is hidden, so no coastline is written — Likely).

#### 4b. The 2026 way — quality first

**`clean_tiles.py` — the cloud bouncer ("Configuration 7").** For each tile:
1. Valid pixels = Blue > 0 (`:50`).
2. Read the UDM2 layers: snow, shadow, light haze, heavy haze, cloud (`:56-60`).
3. Reject the tile if UDM cloud + haze > 20% (`:63-74`).
4. Brightness = mean(B, G, R) / 10000 (`:78`). Run Otsu on brightness, × 0.95; use it only if ≥ 0.20 (`:81-92`).
5. "Custom haze" = brightness > 0.14 (`:102-103`).
6. Final cloud = UDM cloud OR Otsu cloud OR custom haze. **Keep the tile if ≤ 15%** (`:108`, `:112`).

It runs from the command line with 4 folders (`:167-171`) and copies the kept tiles. *Key functions:* `calculate_tile_quality` (`:26`) · `clean_directory` (`:123`).

**`coastline_data_analysis.py` — the 2026 label factory** (`main` at `:178`):
1. For every Deering transect, record where the two reference lines cross it (`:205-232`).
2. Quality-filter every tile, using its **own copy** of the Config 7 rule (`:60-109`, `:241-289`).
3. Per tile: NDWI → 9×9 blur → 8-bit → **one Otsu threshold for the whole tile** → mask → contour (`:111-148`).
4. Group tiles by month (`:273-308`). For each month and transect, average the crossing positions (`:316-361`).
5. Compute monthly RMSE against the reference lines and write JSON (`:363-398`).
6. Build a **monthly average coastline** (`:401-417`).
7. If a tile's crossings vary too much (variance > 100 m², i.e. std > 10 m), **rebuild its mask** from the monthly line: split the tile along the line and vote water/land on each side. Otherwise keep the tile's own mask (`:424-492`).
8. Save tile + mask pairs for training (`:494-511`), and a PDF with 10 samples (`:518-667`).

*Key functions:* `plot_geometry_on_tile` (`:41`) · `calculate_tile_quality` (`:60`, a copy) · `extract_tile_coastline` (`:111`) · `extend_line` (`:150`, lengthens a line by 5 km) · `main` (`:178`)

> **Important difference.** 2026 labels use **one Otsu threshold per tile** (`coastline_data_analysis.py:132`), not the 2024 sliding window (`ndwi_labels.py:167`).

**`generate_outputs_and_pdfs.py` — the photo album.** It picks 10 random scenes (seed 42), colours the quality classes, draws NDWI water, and writes 2 PDFs. Nothing downstream uses it; it is a quality-check tool. Careful: it **deletes** `../new_data/samples` first (`:55-59`), and it uses the Linux folder `/tmp`.

📥 **In (2026):** `../new_data/<year>/tiles/tif/*.tif` and `tiles/udm_masks/…` for 2021–2025 — **outside the repo**.
📤 **Out:**
- `../new_data/training_dataset/` (tiles + `<base>_concatenated_ndwi_mask_clip_<XX-of-YY>.tif`)
- `../new_data/monthly_rmse_statistics.json`, `coastline_analysis_report.pdf`, `coastline_pipeline.log`

⚠️ **Watch out.** **A4** (the 2026 scripts crash without the sibling `../new_data/` folders, so nobody can rebuild the 2026 dataset from the repo) · **D4** (two diverged copies of the quality filter) · **D5** (shadow is computed but unused; haze uses visible brightness, not NIR as the report says) · **D12** (`generate_outputs_and_pdfs.py` deletes a folder and assumes Linux).

💡 **Innovation:** **I5** (use the UDM per pixel, not only per tile) · **I6** (one clean, tested label method) · **I9** (shadows and haze).

---

### Chapter 5 — Cutting puzzle pieces (tiles and augmentation)

**Files:** `data_preprocessing/tile_images.py`, `data_preprocessing/augment_tiles.py`, `data_preprocessing/add_mask_band.py`

📖 **The story.**
A whole photo is too big for a neural network's memory. So we cut it into **puzzle pieces** (tiles) of 512×512 pixels, each with the matching piece of the answer key. Then we make extra pieces by **turning and flipping** each one. Water is still water when you rotate the photo, so the student gets more examples for free. This is called **augmentation**.

⚙️ **How the code does it.**

*`tile_images.py`* (`make_tiles_tiff` at `:71`):
1. Take the **first 5** masks in `results_create_mask/` (`:196-199`). Find each matching image (`:157-176`).
2. Slide a 512×512 window every 256 px, so tiles overlap by half (`:83-88`).
3. Write every window with its size forced to 512 (`:94-95`).
4. Name them `<image>_XX-of-YY.tif` and `<image>_concatenated_ndwi_mask_XX-of-YY.tif` (`:105-108`). YY = 30 for the committed scenes, and 110 for the current 3.125 m grid.

*`augment_tiles.py`* (`augment_tiles` at `:142`) writes 7 versions of each image + mask pair (`:235-243`):

```
  _rot90   _rot180   _rot270   _flip   _rot90_flip   _rot180_flip   _rot270_flip
```

The same change is applied to the image and to its mask. "Flip" is vertical (`:66`).

*`add_mask_band.py`* stacks the mask as an extra last band (4 + 1 = 5 bands) for the 2025 DeepWaterMap path (`:49-57`). No TensorFlow or TFRecord code exists on `dev`, so where these files went next is UNCLEAR.

*Key functions:* `make_tiles_tiff` (`tile_images.py:71`) · `find_corresponding_image` (`:157`) · unused: `make_tiles` (`:43`), `make_tiles_png` (`:120`) · `_augment_and_write_tiff` (`augment_tiles.py:43`) · `augment_tiles` (`:142`) · `add_mask_band` (`add_mask_band.py:13`) · `find_corresponding_mask` (`:69`) · `visualize_bands` (`:98`)

📥 **In:** aligned photos + masks
📤 **Out:** `processed_data/results_tile_images/` (60 image tiles committed, no mask tiles) → the augment folder (its name is UNCLEAR, because the config key is missing)

⚠️ **Watch out.**
- **D3** — edge windows are **stretched**, not padded (Verified on tile 04). 9 of the 30 committed tiles are 100% empty and still kept.
- **D2** — the original orientation is never written (only the 7 copies). Rotated tiles keep the unrotated georeference.
- **D1** — the training pair-finder can't match `_rot90_flip`-style names, so **3 of the 7 augmentations are silently skipped** with 2025 data (Likely).
- **A1** — `augment_tiles.py:41` and `add_mask_band.py:11` import missing helpers.

💡 **Innovation:** **I5** (tile the UDM next to the image) · **I9** (richer augmentations) · **I4** (split by scene, so rotated copies don't leak between training and validation).

---

### Chapter 6 — The students (training three models)

**Files:** `training_pipeline/train_unet.py`, `training_pipeline/deepwatermap_model.py`, `training_pipeline/train_deepwatermap.py`, `training_pipeline/train_sam.py`

📖 **The story.**
Now three "students" study the puzzle pieces and their answer keys. Each one learns to say *water* or *land* for every pixel.

| Student | Its personality in one line |
|---|---|
| **U-Net** (3 versions) | Shrinks the picture to understand *what* is there, then grows it back to say *where*. **Skip connections** copy fine details across, so edges stay sharp. |
| **DeepWaterMap** | A network designed for water mapping (originally on 30 m Landsat). Here it is the only student that **sees all 4 bands, including NIR**. |
| **SAM** | Meta's huge pretrained "Segment Anything" model. You give it a hint (a box) and it outlines the object. Here, only its last part (the mask decoder) is retrained. |

#### 6a. U-Net — `train_unet.py`

1. **Find pairs** of image + mask by file name (`_find_image_mask_pairs`, `:59-90`).
2. **Load one pair** (`__getitem__`, `:96-123`):
   - read **bands [3, 2, 1] = Red, Green, Blue** (`:108`)
   - ÷ 10000 → clip → × 255 → **uint8** (`:109`) → PIL RGB image (`:110-111`)
   - mask: band 1 > 0 means water (`:114-116`)
3. **Resize** both to 256×256 (`:662-665`). Random 80/20 split (`:673-676`).
4. **Build the model** with `n_channels=3` (`:683-688`). Three choices:

   | Model | Line | What is special | Size |
   |---|---|---|---|
   | `ClassicUNet` | `:169` | the textbook U-Net | ≈ 31 M parameters |
   | `UNet` = `DeepUNet` | `:255` | 5 levels, residual blocks, GroupNorm | ≈ 193 M |
   | `AttentionUNet` (default) | `:384` | adds **attention gates** that learn to switch off areas far from the coast | ≈ 194 M |

5. **Train** with `BCEWithLogitsLoss` + Adam, learning rate 1e-4, 30 epochs, batch 8 (`:574-583`). Validate every epoch, keep the best by validation loss, save a checkpoint every 5 epochs, auto-resume (`:593-641`).

*Key functions/classes:* `SegmentationDataset` (`:44`) · `_init_weights` (`:128`) · `ClassicDoubleConv` (`:146`) · `ClassicUNet` (`:169`) · `DoubleConv` (`:221`) · `UNet` (`:255`) · `AttentionGate` (`:336`) · `AttentionUNet` (`:384`) · `save_training_checkpoint` (`:480`) · `load_training_checkpoint` (`:508`) · `train_model` (`:558`)

(Parameter counts were computed by hand from the layer definitions, not by running PyTorch. In the deep and attention U-Nets, the 2048-channel middle block alone is ≈ 96.5 M parameters.)

> **🔑 The biggest finding in the codebase (Verified).**
> The answer keys are made from **NIR**: NDWI = (Green − NIR) / (Green + NIR).
> But the U-Net reads only **Red, Green and Blue** (`train_unet.py:108`). **It never sees NIR.**
> It is like asking a student to copy a teacher's answers when the teacher used a calculator the student may not touch.
> On top of that, the 8-bit squeeze (`:109`) leaves the visible bands with only about **20–31 of 256 levels** in a sample tile (Part 6.3). Most detail is thrown away.
> Evidence that it matters: the only 4-band model (DeepWaterMap) beats every RGB model in the 2026 table. This is consistent with the problem, but does not prove it.

#### 6b. DeepWaterMap — `deepwatermap_model.py` + `train_deepwatermap.py`

1. Read **all bands** and force exactly 4: pad with a copy of Red if there are fewer, keep the first 4 if there are more (`deepwatermap_model.py:207-212`).
2. Scale each tile to 0…1 with min-max (`:217-222`). Resize: bilinear for the image, **nearest for the mask** (`:233-235`).
3. Augment on the fly: flips, 90° rotations, brightness × 0.85–1.15, noise, crop (`:238-279`).
4. Model `DeepWaterMap4Chan` (`:94`): a 1×1 "band mixer" → 4 down units → bottleneck → 4 up units with PixelShuffle. Skip connections are **added**, not concatenated. ≈ 37 M parameters.
5. Loss = **BCE + Dice**, 50/50 (`:18-38`). Training: 125 epochs, batch 16, Adam 1e-4 + ReduceLROnPlateau (`train_deepwatermap.py:36-39`, `:73-76`).
6. Saves `output_models/deepwatermap_planetlabs_best.pth` (`:30-34`). **There is no DeepWaterMap evaluation script on `dev`.**

*Key classes:* `BCEDiceLoss` (`:18`) · `ConvBlockDWM` (`:40`) · `DownscalingUnitDWM` (`:56`) · `UpscalingUnitDWM` (`:68`) · `BottleneckUnitDWM` (`:82`) · `DeepWaterMap4Chan` (`:94`) · `SegmentationDataset4Chan` (`:150`) · `train_deepwatermap` (`train_deepwatermap.py:27`)

#### 6c. SAM — `train_sam.py`

1. Read bands [3, 2, 1], ÷ **3000** → uint8 (`:93`, `:100-101`). Resize the long side to 1024 and pad to 1024×1024 (`:104-111`).
2. The hint (box) = the bounding box of the **true water pixels** (`:119-123`).
3. Freeze the image encoder (~86 M parameters) and the prompt encoder. Train only the mask decoder (~4 M) (`:198-205`).
4. Loss = 0.5·BCE + 0.5·Dice. AdamW + cosine schedule. 15 epochs, batch 2 (`:135-215`).
5. Keep the epoch with the best validation IoU (`:316-319`) → `best_sam_coastal_model.pth`.

*Key functions:* `SAMCoastalDataset` (`:30`) · `SAMDiceBCELoss` (`:135`) · `train_sam` (`:174`) · `main` (`:352`)

**The three students side by side:**

| | U-Net | DeepWaterMap | SAM |
|---|---|---|---|
| Bands in | 3 (R, G, B) | **4 (B, G, R, NIR)** | 3 (R, G, B) |
| Scaling | ÷ 10000 → uint8 | per-tile min-max (float) | ÷ 3000 → uint8 |
| Input size | 256 | 256 | 1024 |
| Loss | BCE | BCE + Dice | BCE + Dice |
| Augmentation while training | none (only the 7 pre-made copies) | flips, rotations, brightness, noise, crop | none |
| Split | random 80/20, **no seed** | random 80/20, **no seed** | 85/15, seed 42 |
| Best model chosen by | validation loss | validation loss | validation IoU |

⚠️ **Watch out.** **A1** (`train_unet.py` and `train_deepwatermap.py` crash on import) · **B1** (the band problem above) · **B2** (the mask is resized with bilinear, so water grows ~1 px at every edge) · **B3** (with 5-band RapidEye, DeepWaterMap takes Red Edge as "NIR") · **C4** (unseeded splits; rotated copies leak between training and validation) · **C6** (SAM's training box comes from the answer) · **E1** (auto-resume surprises).
Also: the weight names "…_8epochs.pth" (`evaluate_unet.py:347-348`) hint that the reported U-Nets were trained for 8 epochs, not 30 (UNCLEAR).

💡 **Innovation:** **I1** (let the U-Net see NIR — your planned task) · **I7** (coastline-aware loss) · **I4** (fair splits) · **I12** (fix SAM's prompts) · **I9** (augmentation for the U-Net).

---

### Chapter 7 — The exam (prediction and evaluation)

**Files:** `training_pipeline/evaluate_unet.py`, `training_pipeline/predict.py`, `training_pipeline/run_sam_inference.py`

📖 **The story.**
The students now sit an exam on photos they have never seen: two **RapidEye** scenes from **4 and 6 September 2016**. Each student draws a water mask. The mask becomes a coastline. The coastline is measured against trusted lines.

⚙️ **How the code does it.**

*`evaluate_unet.py`* — the main exam (`main` at `:317`):
1. Load the weights and auto-detect Attention vs Deep U-Net (`:346-375`).
2. Read the scene. RGB = bands 3, 2, 1, ÷ 10000 → uint8 (`:73-82`).
3. **Resize the whole scene to 256×256**, predict, then stretch the probabilities back to full size (`:84`, `:94-95`).
4. Blur (σ 1.5), trace the 0.5 contour, drop pieces near no-data edges and pieces shorter than 30 m, smooth the lines (`:98-121`, `:46-65`).
5. Make an NDWI baseline for comparison: Green = band 2, "NIR" = band 4, fixed threshold 0.0 (`:125-160`).
6. Transect RMSE against the Planet 9/9/2016, "USGS" and hi-res lines (`:183-208`, `:417-431`). Regional RMSE against Planet only (`:210-223`).
7. Save the coastline shapefile and a comparison plot into `inference_outputs/` (`:391-446`).
8. If the augment folder exists, compute pixel metrics on a seed-42 split (`:228-265`, `:448-470`).

*`predict.py`* — quick prediction on ordinary pictures. It opens images with PIL `.convert("RGB")` (`:66`), resizes to 256 → model → sigmoid → > 0.5 → resizes back (`:69-83`). It saves PNG masks **without map coordinates** into the current folder, so `rmse.py` can't use them.

*`run_sam_inference.py`* — the SAM test. It uses the last 15% of tiles after a seed-42 shuffle (`:86-89`). The box = the **whole image** (`:130`). It prints IoU, Dice and a pixel boundary-distance RMSE (`:150-186`), and saves nothing.

*Key functions:* `smooth_linestring` (`evaluate_unet.py:46`) · `extract_model_coastline` (`:67`) · `extract_ndwi_coastline` (`:125`) · `compute_transect_rmse` (`:183`) · `compute_regional_rmse` (`:210`) · `evaluate_validation_metrics` (`:228`) · `load_trained_model` (`predict.py:18`) · `predict_image` (`:51`) · `predict_batch` (`:87`) · `compute_boundary_distance_rmse` (`run_sam_inference.py:29`) · `evaluate_sam_test_set` (`:55`)

📥 **In:** weights (`output_models/…`), test scenes in `test_data_4_6_sept/` — **both not in the repo**; reference lines in `ground_truth/` and `USGS_Coastlines/`
📤 **Out:** `inference_outputs/<tile>_eval_predicted_coastline.shp`, `…_eval_comparison_plot.png`, printed numbers

⚠️ **Watch out — these three problems may explain most of the U-Net vs NDWI gap.**

> **🔍 C1 — The exam shrinks the photo.**
> The whole test scene is squeezed into 256×256 (`evaluate_unet.py:84`, `:378-382`), even though the docstring (`:69`) promises a sliding window. A 1367×1062 px RapidEye scene at 5 m becomes **~21–27 m pixels**. Training only shrank 512 px tiles by 2×. The student studied close-ups, but sits the exam with a blurry thumbnail. (Likely a large part of the gap.)
>
> **🔍 C2 — The "USGS" line is not a coastline.**
> `usgs_gdf` is loaded from the **transects file** (`:333`, `:338`). Every crossing point lies *on* its own transect, so "RMSE vs USGS" comes out ≈ 0 m (Likely). The real 2016 USGS shoreline, `USGS_Coastlines/Deering_shorelines_2016.shp`, is used by **no script**.
>
> **🔍 C3 — The NDWI baseline uses the wrong band on RapidEye.**
> NIR is hard-coded as band 4 (`:129`). On RapidEye, band 4 is Red Edge (external spec; the RapidEye files here have 5 bands). `ndwi_labels.py:70` does it right: it takes the last band.

Also: **A1** (all three U-Net scripts crash on import) · **B4** (`predict.py` prepares images differently from training) · **C7** (`NameError` if no weights are found — Likely).

💡 **Innovation:** **I2** (full-resolution, tile-by-tile prediction) · **I3** (honest scoring).

---

### Chapter 8 — The ruler (RMSE in metres)

**File:** `rmse.py` (the same method is copied into `evaluate_unet.py:165-208`)

📖 **The story.**
How do you measure the distance between two wiggly lines? You lay down "railway sleepers" across the beach. These are the USGS **transects**, each about 500 m long, cast across the shore from a baseline. On each transect you mark where the **true** coastline crosses it and where the **predicted** coastline crosses it, and you measure the gap. Then you combine all the gaps into one number.

```
  A close-up of ONE transect:

                 sea
                  │        ← one transect (a USGS survey line across the beach)
                  │
  ~~~~~~~~~~~~~~~~○~~~~~~~~~~~~~~~    predicted coastline crosses here (○)
                  │  ┐
                  │  │  d = the gap, in metres
                  │  ┘
  ════════════════●═══════════════    true coastline crosses here (●)
                  │
                 land

  Do this on every transect along the coast, then combine all the gaps.
```

⚙️ **How the code does it.**
1. Load the USGS transects. Keep **BaselineID 117** = Deering (`:74-75`).
2. Remove 5 river transects, TransOrder 17332–17336 (`:17`, `:53-55`).
3. Reproject everything to EPSG:32603, so all units are metres (`:58-60`).
4. Intersect each coastline with the transects to get crossing points (`:64-65`).
5. For each transect, find the crossing points that lie on it (distance < ε = 2⁻¹⁶ m, `:15`, `:33-34`).
6. **Use a transect only if each line crosses it exactly once** (`:37`). The gap *d* = distance between the two points (`:41`).
7. RMSE = √((d₁² + d₂² + … + d_N²) / N) (`:20-23`).
8. Repeat for 5 regions (`:79-101`):

| Region | TransOrder | Transects | What it is |
|---|---|---|---|
| R1 Western | ≥ 17443 | 197 | western coast |
| R2 Northern Cliff | 17394–17442 | 46 | 45 of 46 are rocky (cliffs) |
| R3 Central | 17370–17393 | 24 | central shore |
| R4 Town | 17337–17369 | 33 | near buildings |
| R5 East | < 17337 | 114 | east shore and cliffs |

*Key functions:* `calc_rmse` (`:20`) · `find_distances` (`:26`) · `calc_transects_rmse` (`:46`)

**Worked example.** Three usable transects have gaps of 10 m, 20 m and 40 m.

```
  RMSE = √((10² + 20² + 40²) / 3) = √((100 + 400 + 1600) / 3) = √700 ≈ 26.5 m
  Plain average = (10 + 20 + 40) / 3 ≈ 23.3 m
```

RMSE punishes big misses more than a plain average does.

> **Scale check.** One pixel is 3–5 m wide, so an RMSE of 20 m means the line is about 4–7 pixels off.

📥 **In:** a transects file, a predicted coastline, a true coastline → 📤 **Out:** the variables `rmse_mean` and `rmse_region1…5` (nothing is printed or saved).

⚠️ **Watch out.**
- **A5** — three hard-coded `D:/GSoC2024/...` paths (`:10-12`). Results are stored in variables and **never printed**.
- **C5** — **N is never reported.** Transects with 0 or 2+ crossings are silently skipped (`:37`), so a noisy prediction can look better than it is.
- The scripts use **different RMSE definitions**. Don't compare their numbers directly:

| Script | "True" line | Method |
|---|---|---|
| `rmse.py` | Planet 9/9/2016 (`:12`) | point-to-point distance on each transect |
| `evaluate_unet.py` | Planet, "USGS" (= the transects!), hi-res | same as `rmse.py` |
| `coastline_data_analysis.py` | Planet, hi-res (named "usgs" in code) | signed distance along the transect, earliest crossing, no river removal, monthly means |
| `run_sam_inference.py` | the tile's own NDWI mask | pixel boundary distance × pixel size — **not** transects |

💡 **Innovation:** **I3** (one honest ruler: print N, use the real USGS line, one shared function) · **I8** (score by shore type, e.g. cliffs).

---

### Chapter 9 — The report card (results so far)

**2024** (`GSoC-2024 report :79-81`). The test scene and reference are not stated (UNCLEAR). `rmse.py`'s defaults suggest the 2016-09-06 scene vs the Planet 9/9/2016 line, in metres.

| Method | RMSE |
|---|---|
| Global Surface Water labels | 72.16 |
| NDWI, one threshold | 19.744 |
| NDWI, sliding window | **12.9** |

**2025** (`GSoC-2025 report :186-194`). No RMSE was reported. The dataset: 32 scenes aligned → only **5** masked → 1,100 tile pairs → 8,800 after augmentation.

**2026** (`GSoC-2026 report :76-91`). Test scenes 9/4 and 9/6/2016, in metres, lower = better. The data grew to 3,800+ tiles. *Sorted best → worst here; the report lists them in a different order.*

| Model | Bands | 9/4 vs "USGS" | 9/4 vs Hi-Res | 9/6 vs "USGS" | 9/6 vs Hi-Res |
|---|---|---|---|---|---|
| Planet NDWI (no learning) | G + NIR | **28.08** | **27.44** | **21.45** | **21.28** |
| DeepWaterMap | 4 | 38.35 | 38.31 | 28.23 | 28.29 |
| Deeper Attention U-Net, "coastline pixels only" | 3 | 43.89 | 45.57 | 42.65 | 44.19 |
| SAM | 3 | 55.45 | 55.78 | 54.23 | 55.21 |
| Deeper Attention U-Net | 3 | 62.69 | 62.43 | 61.56 | 60.74 |
| Attention U-Net | 3 | 65.52 | 69.28 | 70.35 | 71.12 |
| Vanilla U-Net | 3 | 67.78 | 70.56 | 75.43 | 78.32 |

**How to read it:**
1. NDWI, with no learning at all, is still the champion.
2. The only model that sees NIR (DeepWaterMap) comes second.
3. Every RGB-only model is far behind.
4. The "coastline pixels only" trick helped a lot, but **its code is not on `dev`** (**C8**). The report's "~35%" was computed against the Vanilla row, not the Deeper Attention row.
5. The "USGS" column can't be traced to a USGS shoreline file in any script (**C2**).

> **So where is the room to win?**
> Give the students NIR (**I1**), give them a sharp exam photo (**I2**), and use an honest ruler (**I3**). Part 3 turns each of these into a concrete plan.

---

### Chapter 10 — Side roads (legacy and side tools)

Read these last. They explain the history; none of them is part of the current pipeline.

| File | What it does | Status today |
|---|---|---|
| `rastertools.py` | 2020–22 toolbox: DN → TOA reflectance, NDWI (17×17 blur), k-means + sliding Otsu, AROSICS, fill no-data, Chan–Vese (`get_snake` `:561`, later moved to `utils/shapefile_generator.py`) | Fails on a modern stack: old `import gdal`, removed `np.bool`, `flopy` (**A6**) |
| `batchprocess.py` | Merge same-day scenes in `./data`, then NDWI via `rastertools` | Depends on `rastertools` |
| `data_preprocessing.py` (top level) | Older tiling + 5-band augmentation | ⚠️ Same name as the `data_preprocessing/` folder; `import data_preprocessing` loads this file |
| `label_inputs.py` | Add the closest-month GSW label to each image as band 5 | Old training data |
| `gsw_monthly_labels.py` | GSW monthly water maps from Google Earth Engine | Old baseline (RMSE 72.16) |
| `pad_tif.py` | Append empty bands to a GeoTIFF | Stops in the debugger (`pdb.set_trace()`, `:27`) |
| `plotfiles.py` | Show each image, press Y/N, **deletes** rejected files | Manual cleaning tool |
| `process_snap_data.py` | SNAP climate data (temperature, wind, sea ice) per transect → CSV | Side project for erosion modelling; wind direction uses `arcsin` (`:285`) |
| `snap_tools.py` | Merge and plot SNAP CSVs | Side project; uses the removed `DataFrame.append` (`:134`) |
| `utils/gis_tools.py` | Transect × coastline intersection points; clip a shapefile | Not imported anywhere |
| `utils/rasterize_shapefile.py` | Burn the hi-res coastline into a GeoTIFF | ⚠️ **Overwrites** the tracked `ground_truth/2016_HiRes_Final_Coastline.tif` (**D13**) |
| `data_tools/AROSICS_Installation_Guide.txt`, `data_tools/gdal_cheatsheet.txt` | Install steps and `gdalwarp` examples | Setup help |

---

## Part 3 — Where you can innovate

This is the most important part for your GSoC preparation. For each idea you get: **what the code does today**, **why it matters**, **which files and lines** to touch, and **how to prove it worked**.

> **Rules of the road (from your AGENT.md).** Open a GitHub Discussion and wait for mentor feedback **before** changing anything. You write all the code yourself. Keep diffs minimal. This guide only points at places; it contains no implementation code.

> **Golden rule: fix the ruler before you race.** You can't prove an improvement if the measurement is broken. So the honest-scoring ideas (**I3**, **I4**) come before the model ideas.

### 3.1 The innovation map

**Size:** **S** = a few hours, one small PR · **M** = a few days · **L** = a project-sized piece (GSoC scale).

| ID | Idea | Main file(s) | Today | Size |
|---|---|---|---|---|
| **I0** | Restore the missing config helpers | `load_config.py`, `config_template.json` | 7 scripts crash on import | S |
| **I1** | Let the U-Net see NIR (4-band float input) ⭐ *your planned task* | `train_unet.py`, `predict.py`, `evaluate_unet.py` | RGB only, squeezed to 8-bit | M |
| **I2** | Full-resolution, tile-by-tile prediction | `evaluate_unet.py`, `predict.py` | whole scene squeezed to 256×256 | M |
| **I3** | One honest ruler | `rmse.py`, `evaluate_unet.py` | "USGS" = transects; N hidden; 4 RMSE definitions | S–M |
| **I4** | Fair, reproducible splits | `train_unet.py`, `train_deepwatermap.py`, `train_sam.py` | no seed; rotated copies leak | S |
| **I5** | Use the UDM per pixel *(ideas page #1)* | `tile_images.py`, `clean_tiles.py`, `ndwi_labels.py`, `train_unet.py` | whole-tile keep/reject only | M–L |
| **I6** | Better answer keys (pseudo-labels) | `ndwi_labels.py`, `create_masks.py`, `coastline_data_analysis.py` | two diverged methods, magic numbers | M |
| **I7** | Coastline-aware training loss | `train_unet.py` | plain BCE; "coastline pixels only" code missing | M |
| **I8** | Cliff areas *(ideas page #3)* | `rmse.py`, `evaluate_unet.py`, `train_unet.py` | results only for the whole coast and 5 regions | M |
| **I9** | Challenging conditions *(ideas page #4)* | `clean_tiles.py`, `train_unet.py`, `deepwatermap_model.py` | no U-Net augmentation; shadow unused | M |
| **I10** | Data expansion *(ideas page #2)* | `DeeringAutoDownloadCode.py`, `config_template.json`, `load_config.py` | hard-coded dates; data outside the repo | M–L |
| **I11** | SWIR + elevation *(ideas page #5)* | `batch_align.py`, `train_unet.py`, `deepwatermap_model.py` | no SWIR or DEM data or code | L |
| **I12** | Fix SAM's prompts and inputs | `train_sam.py`, `run_sam_inference.py` | training box from the answer; test box = whole image | M |
| **I13** | Make coregistration real | `georeference.py` | AROSICS import commented out | S–M |

"Ideas page" = the Alaska GSoC ideas list (`uaanchorage/GSoC README.md:23-28`). That text still says "progress made in 2024 and 2025" and "currently using data from 2017 to 2019" (`:21`, `:25`), so it was written before the 2026 work.

### 3.2 Innovation hot-spots, file by file

Open a file and ask "what could I improve here?" — this table answers it.

| File | What you can improve there | Ideas |
|---|---|---|
| `load_config.py`, `config_template.json` | missing helpers; `training` block; a channel-count setting; glob-based file lists | I0, I1, I10 |
| `DeeringAutoDownloadCode.py` | dates and area from config; read all result pages; more years | I10 |
| `ndwi_labels.py` | save the majority vote; explain or tune `+10`; skip cloudy pixels; adaptive window | I5, I6, I8 |
| `data_preprocessing/create_masks.py` | merge with `ndwi_labels.py`; fix the save call | I6 |
| `data_preprocessing/clean_tiles.py` | per-pixel masks; use the shadow mask; NIR-based haze | I5, I9 |
| `data_preprocessing/coastline_data_analysis.py` | reuse `clean_tiles.py`; lower memory use; label repair logic | I5, I6 |
| `data_preprocessing/tile_images.py` | pad edges instead of stretching; drop empty tiles; tile the UDM too | I5 |
| `data_preprocessing/augment_tiles.py` | keep the original; fix the rotated georeference | I9 |
| `data_preprocessing/georeference.py` | enable AROSICS; use a better base image | I13 |
| `training_pipeline/train_unet.py` | 4-band float input; NDWI channel; nearest mask resize; seeded split; boundary loss; augmentation | I1, I4, I7, I9 |
| `training_pipeline/deepwatermap_model.py` | correct band choice for RapidEye; add an evaluator | I3 |
| `training_pipeline/train_sam.py` | consistent prompts; SAM normalization | I12 |
| `training_pipeline/evaluate_unet.py` | tiled full-resolution inference; real USGS line; NIR = last band | I2, I3 |
| `training_pipeline/predict.py` | read GeoTIFFs like training does; write georeferenced output | I1, I2 |
| `rmse.py` | command-line paths; print N; shore-type breakdown | I3, I8 |

### 3.3 The ideas, one by one

#### I0 — Restore the missing config helpers (the foundation)

- **Today.** Five helpers are imported but not defined in `load_config.py` (**A1**). The template has no `training` block and no keys for `augment_tiles_output_folder`, `model_save_path` or `add_mask_band_output_folder`.
- **Why it matters.** It unblocks 7 scripts: `train_unet.py:39`, `predict.py:15`, `evaluate_unet.py:37`, `train_deepwatermap.py:24`, `augment_tiles.py:41`, `add_mask_band.py:11`, `create_masks.py:25`. Every other idea depends on them running.
- **Where.** `load_config.py:28-67` (add next to the existing helpers, in the same style) and `config_template.json` (add keys that match `README.md:96-104`).
- **Prove it.** Each of the 7 scripts gets past its import line.
- **Ask first.** Maybe a local version was never pushed (**Q1**).

#### I1 — Let the U-Net see NIR ⭐ (your planned task)

- **Today.** `train_unet.py:108` reads `[3, 2, 1]` (R, G, B). `:109` squeezes to 8-bit. `:110-111` makes a PIL image. `n_channels=3` is hard-coded at `train_unet.py:683-688`, `predict.py:37-45` and `evaluate_unet.py:368-371`.
- **Why it matters.** The labels are defined by NIR, which the model never sees (**B1**). The 8-bit step leaves only ~20–31 of 256 levels. The only 4-band model beat every RGB model (Chapter 9).
- **Where.**

  | File | Lines | What changes |
  |---|---|---|
  | `train_unet.py` | 107-111 | read bands 1–4 as float32; normalize; skip the 8-bit and PIL steps |
  | `train_unet.py` | 118-122 | resize the mask with **nearest**, not bilinear (**B2**) |
  | `train_unet.py` | 662-665 | today `Resize` + `ToTensor` work on PIL images; a multi-band float array needs a different path |
  | `train_unet.py` | 683-688 | read `n_channels` from config |
  | `predict.py` | 37-45, 66-74 | same reading and channel count as training |
  | `evaluate_unet.py` | 79-84, 368-371 | same reading and channel count as training |
  | `config_template.json` | — | a channel-count setting; default 3 keeps the old behaviour |

- **Decide with mentors.** Which normalization: ÷ 10000, per-band percentiles, or per-tile min-max like `deepwatermap_model.py:217-222` (**Q5**)?
- **Stretch goal.** Add NDWI = (G − NIR) / (G + NIR + ε) as a 5th channel.
- **Prove it.** Same split, same epochs, same evaluation. Make a table `model | channels | RMSE vs USGS | RMSE vs hi-res`, plus one prediction-vs-truth picture.
- **Check first.** The upstream branch `add-bands` may already touch this (not inspected).

#### I2 — Predict at full resolution, tile by tile

- **Today.** `evaluate_unet.py:84` and `:378-382` resize the whole scene to 256×256, then stretch the result back (`:94-95`). The docstring at `:69` promises a sliding window. `predict.py:69-83` does the same.
- **Why it matters.** A RapidEye scene of 1367×1062 px at 5 m becomes ~21–27 m effective pixels at the exam, while training saw 512 px tiles shrunk only 2× (**C1**). Likely a big part of the U-Net gap.
- **Where.** `evaluate_unet.py:67-123` (`extract_model_coastline`) and `predict.py:51-85`. The window logic already exists in `tile_images.py:83-88` (512 window, 256 step). Reuse the idea: predict each window at training scale, blend the overlaps, then trace the contour once.
- **Prove it.** Same weights, old vs new inference → RMSE before and after. Nothing else changes, so the gain is clean.

#### I3 — One honest ruler

- **Today.**
  - "USGS" in `evaluate_unet.py:333`, `:338` is the transects file, so its RMSE is ≈ 0 m (**C2**).
  - `rmse.py` prints nothing and hides N (**A5**, **C5**).
  - Four different RMSE definitions exist (Chapter 8 table).
  - The NDWI baseline uses band 4 on RapidEye (**C3**).
  - No transect evaluation exists for DeepWaterMap or SAM (**C7**).
- **Why it matters.** Every future claim like "my model is X m better" depends on this.
- **Where.**

  | Fix | File:line |
  |---|---|
  | Use `USGS_Coastlines/Deering_shorelines_2016.shp` (USGS FODAR survey, 2016-08-31) as the USGS reference | `evaluate_unet.py:333`, `:338` |
  | Print N used and N skipped, per region | `rmse.py:37`, `:76-101`; `evaluate_unet.py:183-223` |
  | Take paths from the command line instead of `D:/...` | `rmse.py:10-12` |
  | One shared RMSE function instead of copies | `rmse.py:20-70` vs `evaluate_unet.py:165-208` |
  | NIR = last band; Otsu instead of a fixed 0.0 | `evaluate_unet.py:129`, `:136` |
  | Transect evaluation for DeepWaterMap and SAM | new, reusing `evaluate_unet.py:183-223` |

- **Prove it.** Re-score the committed `result_ndwi_labels/…_Coast_Contour.shp`: the numbers are now printed, together with N.

#### I4 — Fair, reproducible splits

- **Today.** `random_split` runs without a seed (`train_unet.py:676`, `train_deepwatermap.py:60`). Evaluation uses seed 42 (`evaluate_unet.py:461`). SAM's "test" set equals its validation set (`train_sam.py:54-61`, `run_sam_inference.py:86-89`). Rotated copies of one tile can land in both training and validation (**C4**).
- **Why it matters.** Validation numbers are too optimistic, and runs can't be repeated.
- **Where.** The split lines above. Split by **scene or date** (the date is in the file name), fix the seed, and save the split list to a file.
- **Prove it.** Two runs give identical splits, and no scene appears in two splits.

#### I5 — Use the UDM per pixel (ideas page #1)

- **Today.** The UDM only accepts or rejects **whole tiles** (`clean_tiles.py:112`). The filter is duplicated (`coastline_data_analysis.py:60-109`). Shadow is computed but unused (`clean_tiles.py:98`). The committed samples only have UDM1.
- **Why it matters.** A tile with 14% cloud is kept, and its cloudy pixels still become "answers". Clouds are bright in every band, so NDWI over a cloud says nothing about the water below.
- **Where.**

  | Step | File:line |
  |---|---|
  | The download already includes UDM2 | `DeeringAutoDownloadCode.py:417` |
  | Tile the UDM next to the image | `tile_images.py:71-118` |
  | Ignore cloudy pixels before Otsu | `ndwi_labels.py:167`; `create_masks.py:174`; `coastline_data_analysis.py:132` |
  | Leave cloudy pixels out of the loss | `train_unet.py:96-123` (also return a valid-pixel mask), `:582` (loss) |
  | One shared filter | `clean_tiles.py:26-121`, used by `coastline_data_analysis.py:271` |

- **Prove it.** Compare label coastlines and model RMSE with and without per-pixel masking, on the same tiles.

#### I6 — Better answer keys (pseudo-labels)

- **Today.** The models imitate NDWI labels, so label errors become model errors.
  - The two label scripts disagree (Chapter 4 table).
  - The majority vote is computed but not saved (**D7**).
  - The `+10` shift is unexplained (**D8**).
  - 2026 uses one Otsu threshold per tile, not the sliding window.
  - Masks tag land as "no data" (**D9**).
- **Why it matters.** A student can rarely beat its answer key.
- **Where.** `ndwi_labels.py:167-192` · `create_masks.py:174-223` · `coastline_data_analysis.py:111-148`, `:424-492` · `utils/shapefile_generator.py:237-241` (nodata).
- **Idea.** Score the **labels themselves** with the RMSE ruler before training (they can already be turned into coastlines). Choose the label method with the lowest RMSE, then train on it.
- **Prove it.** A table: `label method | label RMSE vs hi-res | model RMSE`.

#### I7 — Coastline-aware loss

- **Today.** The U-Net uses plain BCE (`train_unet.py:582`). Most pixels are far from the coast and easy. The hard ones sit at the edge. The 2026 report says training on "coastline pixels only" cut the error by ~35%, but no such code is on `dev` (**C8**).
- **Where.** `train_unet.py:582` (the loss) and `:96-123` (build a weight map around the mask edge). `deepwatermap_model.py:18-38` already has BCE + Dice that you can reuse.
- **Prove it.** Same split: BCE vs BCE + Dice vs edge-weighted loss → RMSE table.
- **Ask first.** Where is the "coastline pixels only" code (**Q2**)?

#### I8 — Cliff areas (ideas page #3)

- **Today.** The transects carry a `SHORETYPE` field (Verified). Along baseline 117: 177 "Exposed Mainland, rocky", 163 "Exposed Mainland", 74 "Exposed Barrier Spit". Region R2 "Northern Cliff" is 45 of 46 rocky. But results are only split by number ranges, not by shore type.
- **Where.** Add a per-`SHORETYPE` breakdown in `rmse.py:79-101` and `evaluate_unet.py:210-223`. Then try: sample more cliff tiles (`train_unet.py:59-90`), weight them in the loss (`:582`), or change the window size near cliffs (`ndwi_labels.py:36`, `:130`).
- **Prove it.** RMSE per shore type, before and after.

#### I9 — Challenging conditions: shadows, buildings, artefacts (ideas page #4)

- **Today.** The U-Net has **no** training-time augmentation (`train_unet.py:662-665`). DeepWaterMap has flips, rotations, brightness, noise and crop (`deepwatermap_model.py:238-279`). Shadow rules are computed but unused (`clean_tiles.py:96-108`). There is no per-condition evaluation.
- **Where.** Port DeepWaterMap's augmentation to the U-Net dataset. Use the shadow mask. Report region R4 "Town" (buildings, `rmse.py:94-96`) on its own. Review the post-processing (`evaluate_unet.py:98-121`, `utils/shapefile_generator.py:141-152`).
- **Prove it.** R4 RMSE and hazy-scene RMSE, before and after.

#### I10 — Data expansion (ideas page #2)

- **Today.** Download dates, area and folder are hard-coded (`DeeringAutoDownloadCode.py:416-451`). Only page 1 of search results is read (`:242-249`). The config has fixed 32-item file lists (`config_template.json:13-46`). The 2026 data lives outside the repo, and the scene → tile step is missing.
- **Where.** Make the downloader driven by config or command line, with pagination. Add folder/glob helpers in `load_config.py`. Remove hard-coded years in `coastline_data_analysis.py:24`, `:183`, `:242-243` and `generate_outputs_and_pdfs.py:38-39`. Write the missing scene → tile step.
- **Prove it.** Anyone can rebuild the training set from a clean clone with one documented list of commands.

#### I11 — SWIR and elevation (ideas page #5)

- **Today.** PlanetScope has no SWIR (its bands are B, G, R, NIR). There is no SWIR or elevation (DEM) data or code in the repo.
- **Where.** SWIR needs another sensor (for example Sentinel-2 or Landsat — external fact). Put it on the common grid (`batch_align.py:60-62`), coregister it (`georeference.py`), stack the bands (pattern in `add_mask_band.py:49`, `label_inputs.py:55-60`), and raise the channel counts (`train_unet.py:108`, `:683-688`; `deepwatermap_model.py:98`, `:207-212`).
- **Depends on** I1 (multi-channel input) being done first. DEM source: ask the mentors.

#### I12 — Fix SAM's prompts and inputs

- **Today.** Training boxes come from the true mask (`train_sam.py:119-123`), so the answer leaks into the hint. The test box is the whole image (`run_sam_inference.py:130`). There is no SAM mean/std normalization, only RGB ÷ 3000. The boundary RMSE returns 0 for tiles without edges (`run_sam_inference.py:45-46`).
- **Where.** Use the same prompt type in training and testing (for example a whole-image box, or automatic points). Add proper normalization. Evaluate along transects via I3.
- **Prove it.** SAM RMSE with consistent prompts vs the 2026 row (≈ 55 m).

#### I13 — Make coregistration real

- **Today.** `georeference.py:30` has the AROSICS import commented out, so it only copies files. `glob` is missing (`:209`). The base image is a thin coastline raster (`:174`), not the NDWI 3.125 m image that the docstring names (`:14`).
- **Where.** Enable the import (AROSICS needs its own conda env, see `data_tools/AROSICS_Installation_Guide.txt`), import `glob`, and use `ground_truth/9-5-2016_Ortho_4Band_NDWI_3.125m.tif` as the base (**Q10**).
- **Prove it.** Print the measured shifts per scene. Compare label coastlines before and after.

### 3.4 A sensible order

```
  Step 1   Make it run         I0   restore the missing helpers
  Step 2   Fix the ruler       I3   honest RMSE        +   I4   fair splits
  Step 3   Fix the exam        I2   full-resolution prediction
  Step 4   Feed the student    I1   4-band input       (→ optional NDWI channel)
  Step 5   Teach better        I7   loss   ·   I6   labels   ·   I5   UDM   ·   I9   augmentation
  Step 6   Go further          I8   cliffs ·   I10  data     ·   I11  SWIR/DEM ·   I12  SAM  ·  I13  coreg
```

Each step makes the next one measurable.

---

## Part 4 — Things that look broken

Do **not** fix these yet. Discuss them first. The IDs are used throughout this guide.

### A. Scripts that stop before doing any work

| ID | Where | What's wrong | Effect |
|---|---|---|---|
| A1 | imports at `train_unet.py:39`, `predict.py:15`, `evaluate_unet.py:37`, `train_deepwatermap.py:24`, `augment_tiles.py:41`, `add_mask_band.py:11`, `create_masks.py:25` | 5 helpers missing from `load_config.py`; no `training` block in the template | **7 scripts raise ImportError** (Verified). Why they are missing is UNCLEAR |
| A2 | `georeference.py:30`, `:113`, `:138-144`, `:209` | AROSICS import commented out → `NameError` is caught → file copied; `glob` not imported | no coregistration; outputs identical to inputs (Verified md5) |
| A3 | `create_masks.py:265` vs `utils/shapefile_generator.py:216` | 4 arguments passed to a 3-parameter function; an `except` hides it | no coastline; mask saved with the float32 profile (Likely) |
| A4 | `coastline_data_analysis.py:24`, `:27-35`, `:188`, `:242-243` | opens a log in `../new_data/` at import; reads `../new_data/` and `../existing_data/` | crashes without those folders; 2026 dataset not reproducible |
| A5 | `rmse.py:10-12`, `:76-101` | hard-coded `D:/` paths; results never printed; `sys`, `argparse`, `plt`, `os` imported but unused | running it shows nothing |
| A6 | `pad_tif.py:27`; `rastertools.py:33`, `:38`, `:235`, `:261` | leftover `pdb.set_trace()`; `flopy`, old `import gdal`, removed `np.bool` | legacy scripts stop or fail to import |

### B. What the model sees

| ID | Where | What's wrong | Effect |
|---|---|---|---|
| B1 | `train_unet.py:108-111` | reads only R, G, B; drops NIR; squeezes to uint8 via PIL | the model must guess NIR-defined labels without NIR; ~20–31 of 256 levels used (Verified). SAM is RGB-only too (`train_sam.py:93`) |
| B2 | `train_unet.py:118-122` | mask resized with bilinear, then `> 0` | water grows ~1 px at every edge (DeepWaterMap uses nearest, `deepwatermap_model.py:235`) |
| B3 | `deepwatermap_model.py:208-212` | more than 4 bands → keeps the first 4 | for 5-band RapidEye, "NIR" becomes Red Edge |
| B4 | `predict.py:66` vs `train_unet.py:107-111`; `:290-293`; `:311-315`; `:34-45` | PIL `.convert("RGB")` without ÷ 10000; inverted save logic; PNGs without coordinates; can't auto-load ClassicUNet | training and inference prepare images differently (Likely); outputs can't feed `rmse.py` |

### C. The exam and the score

| ID | Where | What's wrong | Effect |
|---|---|---|---|
| C1 | `evaluate_unet.py:84`, `:94`, `:378-382` | whole scene resized to 256×256 | ~21–27 m effective pixels (Likely a large share of the gap) |
| C2 | `evaluate_unet.py:333`, `:338`, `:420`, `:293` | "USGS" = the transects layer, even plotted as "USGS Coastline" | RMSE vs "USGS" ≈ 0 m (Likely); the real USGS shoreline is unused |
| C3 | `evaluate_unet.py:129`, `:136` | NIR = band 4 on RapidEye; fixed 0.0 threshold | the "NDWI baseline" isn't NDWI on RapidEye |
| C4 | `train_unet.py:676`; `train_deepwatermap.py:60`; `evaluate_unet.py:461`; `train_sam.py:54-61`; `run_sam_inference.py:86-89` | unseeded splits; SAM test = validation; no split by scene | leaky, optimistic validation |
| C5 | `rmse.py:37` | N never printed; 0 or 2+ crossings silently skipped | noisy lines can look better than they are |
| C6 | `train_sam.py:119-123` vs `run_sam_inference.py:130`; `train_sam.py:105`, `:235` | training box from the true mask; test box = whole image; no SAM normalization (UNCLEAR if intended) | prompt mismatch + label leak |
| C7 | `run_sam_inference.py:45-46`, `:55`; `evaluate_unet.py:449-454`, `:99`, `:405`; no DeepWaterMap evaluator | boundary RMSE = 0 when no edges; `out_dir` unused; `NameError` if no weights (Likely); dead variables | DeepWaterMap/SAM rows of the 2026 table can't be regenerated |
| C8 | 2026 report `:88-93`; `training_pipeline/` (no matches) | no "coastline pixels only" code; the "35%" is computed against the Vanilla row (`:82`), not the Deeper Attention row (`:86`) | the best published model can't be reproduced |

### D. Data pipeline

| ID | Where | What's wrong | Effect |
|---|---|---|---|
| D1 | `train_unet.py:72`, `:79-87`; `deepwatermap_model.py:184` | the pair regex `(.+)_\d+-of-\d+(_[^_]+)?\.tif$` can't match `_rot90_flip` names, and builds a wrong mask name for 2025 tiles; the warning sits inside `if base_match` | 3 of 7 augmentations silently skipped (Likely). 2026 names match |
| D2 | `augment_tiles.py:235-274`, `:103-128`, `:159-162`, `:178`, `:193` | original never written; geotransform not rotated; "mask" filter tests the full path; loop variable `i` reused | missing orientation; wrong georeference; a path containing "mask" filters out everything |
| D3 | `tile_images.py:94-95`, `:112-118` | edge windows forced to 512 | stretched, not padded (Verified); 9 of 30 empty tiles kept; on today's grid the last row of windows has only 3 px of data |
| D4 | `coastline_data_analysis.py:60-109` vs `clean_tiles.py:26-121`; `:93`; `:286`; `:291` | two diverged quality filters; silent `except`; `skimage.filters` used without an explicit import; all tiles kept in RAM; a log line prints the same count twice | two different "Config 7"s; ~8 GB RAM for 3,800 tiles (estimate) |
| D5 | `clean_tiles.py:98`, `:78`, `:48`, `:136-141` | shadow unused; haze uses visible bands, not NIR (vs report `:49`); only 5 of 8 UDM2 bands; assumes 4-part IDs | the report and the code disagree; can't run on the UDM1 samples |
| D6 | `create_masks.py:354`, `:134-135`, `:164-165` | "points" = a polyline; `!= -1` on uint8 is always True | wrong or failing windows (Likely) |
| D7 | `ndwi_labels.py:183`, `:192`; `create_masks.py:201`, `:217-223` | majority vote computed but not saved; 0.55 vs 0.05 | the documented method ≠ the saved labels |
| D8 | `ndwi_labels.py:186`; `create_masks.py:205` | `+10` (≈ +0.08 NDWI) with no explanation | shifts every global label |
| D9 | `utils/shapefile_generator.py:237-241`; `coastline_data_analysis.py:506` | `nodata=0` while 0 = land | GIS tools treat land as missing |
| D10 | `batch_align.py:14`, `:43`, `:56-62`, `:76` | docstring 0.5 m, code 3.125 m, committed files 5.5328 m; `base_img` unused; 5 m RapidEye upsampled with bilinear | sample data doesn't match the code; false detail |
| D11 | `georeference.py:14` vs `:174`; `:246-250` | docstring says NDWI base image; code uses a thin line raster | poor matching reference (Likely) |
| D12 | `generate_outputs_and_pdfs.py:39`, `:52`, `:55-58`, `:84-85` | different years than the analysis script; crashes with < 10 scenes; **deletes** `samples/`; Linux `/tmp` | fragile on Windows; QA sample not representative |
| D13 | `utils/rasterize_shapefile.py:75`, `:102-103` | overwrites a tracked ground-truth file; burns lines, not a water mask | easy to damage protected data |
| D14 | `add_mask_band.py:111`; 2025 report `:224-227` | band 1 called "Red" | contradicts the code (band 1 = Blue) |

### E. Surprises and hard-coded values

| ID | Where | What's wrong |
|---|---|---|
| E1 | `train_unet.py:593-599`, `:640` | auto-resumes from `_checkpoint_latest.pth`; if training already finished, `avg_train_loss` is undefined → surprise continuation or `UnboundLocalError` (Likely) |
| E2 | `train_sam.py:357-359`; `run_sam_inference.py:193-196`; `gsw_monthly_labels.py:78`; `plotfiles.py:55`; `process_snap_data.py:44-53`; `DeeringAutoDownloadCode.py:433` | personal machine paths (`/home/het22213/…`, `D:/…`, `E:/…`, `/usr/local/coastal/…`) |
| E3 | `DeeringAutoDownloadCode.py:141-142`, `:30`, `:41`, `:424-425` | the date check reads **global** variables instead of its parameters; `planet` SDK imported but unused; placeholder key fallback; hard-coded dates |
| E4 | `DeeringAutoDownloadCode.py:242-249` | only the first page of search results is read; Planet pages its results (external fact), so long ranges may miss scenes (Likely) |

**Magic numbers worth knowing:**

| Value | Where | Meaning |
|---|---|---|
| 9×9 blur, σ = 6 | `ndwi_labels.py:29-31` | NDWI smoothing |
| ±100 px | `ndwi_labels.py:36` | local Otsu window |
| 200 px | `ndwi_labels.py:161` | minimum window size |
| +10 | `ndwi_labels.py:186` | global threshold shift |
| 512 / 256 | `tile_images.py:83` | tile size / step |
| 256 | `train_unet.py:653` | model input size |
| ÷ 10000 vs ÷ 3000 | `train_unet.py:109`; `train_sam.py:100` | reflectance scaling |
| 0.20 / 0.95 / 0.14 / 0.03 / 15% | `clean_tiles.py:26-28`, `:67` | quality-control thresholds |
| 100 m² | `coastline_data_analysis.py:424` | label repair trigger (variance) |
| 2⁻¹⁶ | `rmse.py:15` | "on the transect" tolerance |
| 17332–17336 | `rmse.py:54` | river transects removed |
| 117 | `rmse.py:75` | Deering baseline ID |
| σ = 2, 30 m, erosion 4 | `evaluate_unet.py:46`, `:101`, `:119` | line smoothing, minimum length |
| max_shift 2, window 128, min_corr 0.3 | `georeference.py:113-118` | AROSICS settings |

### F. Dead code and documentation mismatches (low impact)

- **Dead code:**
  - `tile_images.py:43`, `:120` (unused functions); `:252-340` (commented old version)
  - `augment_tiles.py:354-567` (commented old version)
  - `ndwi_labels.py:131`, `:281-286`; `create_masks.py:138`, `:341-346` (unused variables)
  - `clean_tiles.py:21`; `train_unet.py:29-30`; `predict.py:9` (unused imports)
  - `coastline_data_analysis.py:86` ("dummy" call)
  - `DeeringAutoDownloadCode.py:61`, `:85`, `:108` (helpers not called by the main block)
  - `utils/gis_tools.py` and `utils/rasterize_shapefile.py` are not imported anywhere
- **Documentation mismatches:**
  - `README.md:34` clones `coastline-extraction`; the repo is `CoastlineExtraction`.
  - `README.md:159` says "not main"; the default branch is `master`.
  - `tile_images.py:14` claims "parallel processing"; it exists only in commented code (`:337-340`).
  - `train_deepwatermap.py:4` says 50 epochs; the code uses 125 (`:37`).
  - The 2026 report (`:67`) says SAM uses BCE loss; the code uses BCE + Dice (`train_sam.py:215`).
  - The 2026 report (`:68`) claims sliding-window inference in `predict.py`; the file doesn't do it.
- **Side project:**
  - `process_snap_data.py:285` uses `arcsin` for wind direction, which only covers −90…90°; a full direction needs `atan2`.
  - `snap_tools.py:134` uses `DataFrame.append`, removed in pandas 2.

---

## Part 5 — Set up and run safely

### 5.1 Your local git state

- Local `dev` tracks `upstream/dev` at `300c1a6`. The clone is **shallow**: only the newest commit, no history.
- Your fork `madhesh60/CoastlineExtraction` has only `master`. The `dev` branch exists only on `upstream` (`fwitmer`).
- **Before you push a branch based on `dev`:** run `git fetch --unshallow upstream dev` on a stable network, and create a `dev` branch on your fork.
- GitHub drops long transfers on your network. Prefer small, targeted fetches.
- Optional cleanup: about 420 MB of half-downloaded `tmp_pack_*` files sit in `.git/objects/pack/`. `git gc --prune=now` removes them. Your choice.
- Upstream also has `add-bands`, `update-autodownload` and `revert-18-patch-3` (not inspected). `add-bands` may relate to **I1**.

### 5.2 Environment (Anaconda Prompt)

GDAL from `pip` often fails on Windows, so use conda-forge (as `README.md:23` and `data_tools/AROSICS_Installation_Guide.txt:31` suggest). Open **Anaconda Prompt** from the Start menu.

```bat
cd C:\Users\RAJ\Desktop\PROJs\GSOC\Alaska\CoastlineExtraction
git status
:: expect: "On branch dev ... up to date with 'upstream/dev'"

conda create -n coast python=3.10 -y
conda activate coast
conda install -c conda-forge gdal rasterio geopandas fiona shapely pyproj scikit-image opencv scipy matplotlib pandas tqdm pillow requests -y
pip install torch torchvision
:: CPU build. For an NVIDIA GPU, use the install command from pytorch.org.

:: Optional extras. Install only for the script that needs them:
:: AROSICS (georeference.py, rastertools.py) - the guide suggests a separate env:
::   conda create -n arosics_env python=3.10 -y && conda activate arosics_env && conda install -c conda-forge arosics -y
pip install planet
:: DeeringAutoDownloadCode.py:30
pip install segment-anything
:: train_sam.py:25, run_sam_inference.py:24
pip install earthengine-api geemap geetools
:: gsw_monthly_labels.py:17-19
pip install netCDF4
:: process_snap_data.py:21
```

`README.md:16-17` says the project was tested with Python 3.13.5 but recommends 3.10 for conda. This guide follows the 3.10 advice.

### 5.3 Configuration

```bat
copy config_template.json config.json
```

- `load_config.py:24-26` uses `config.json` if it exists, else `config_template.json`.
- `config.json` is **not** in `.gitignore`. Never `git add` it.
- **Run every script from the repo root.** Some scripts write to relative folders (`ndwi_labels.py:106`, `utils/shapefile_generator.py:229`).

### 5.4 Safe first commands (they only print)

```bat
python load_config.py
python utils\check_crs.py sample_data\PlanetLabs\268898_0369619_2016-10-15_0e14_BGRN_SR_clip.tif USGS_Coastlines\Deering_shorelines_2016.shp
```

- `load_config.py:71-78` prints a few resolved paths.
- `utils/check_crs.py:81-86` prints each file's coordinate system (CRS).

### 5.5 Protect the tracked data

Several scripts write into folders that are committed to git. Your rules say never to edit them.

| Script | Writes into (tracked!) | Evidence |
|---|---|---|
| `ndwi_labels.py` | `result_ndwi_labels/` | `ndwi_labels.py:106-112`, `:243-275`; `utils/shapefile_generator.py:229-246` |
| `data_preprocessing/batch_align.py` | `processed_data/results_batch_align/` | `batch_align.py:46`, `:68-70` |
| `data_preprocessing/georeference.py` | `processed_data/results_georeference/` | `georeference.py:180`, `:105-106` |
| `data_preprocessing/tile_images.py` | `processed_data/results_tile_images/` | `tile_images.py:186`, `:110` |
| `utils/rasterize_shapefile.py` | **overwrites** `ground_truth/2016_HiRes_Final_Coastline.tif` | `utils/rasterize_shapefile.py:75`, `:106-116` |

**Simplest protection:** run experiments in a throw-away second checkout.

```bat
git worktree add --detach ..\CoastlineExtraction-scratch dev
cd ..\CoastlineExtraction-scratch
```

If you do run something in the main folder: check `git status`, undo with `git restore <folder>`, and preview untracked files with `git clean -n` before deleting anything.

### 5.6 Run order, and what to expect today

"Expect" = from reading the code (Likely, not run). Don't fix anything yet; ask the mentors first (Part 7).

| Stage | Command | Expect today |
|---|---|---|
| 0 Download | `set PL_API_KEY=your_key` then `python DeeringAutoDownloadCode.py` | needs your own key; edit dates/folder at `:424-433` first |
| 1 Labels | `python ndwi_labels.py` | should run; writes into tracked `result_ndwi_labels/` |
| 2 Align | `python data_preprocessing\batch_align.py` | needs `gdalwarp` (conda `gdal` provides it) |
| 3 Coregister | `python data_preprocessing\georeference.py` | `NameError: glob` at `:209` |
| 4 Masks | `python data_preprocessing\create_masks.py` | `ImportError` (`:25`) |
| 5 Tiles | `python data_preprocessing\tile_images.py` | runs, but needs Stage 4 masks |
| 6 Augment | `python data_preprocessing\augment_tiles.py` | `ImportError` (`:41`) |
| 7 Train U-Net | `python training_pipeline\train_unet.py` | `ImportError` (`:39`) — **don't train during your read-only week** |
| 7 Train DWM | `python training_pipeline\train_deepwatermap.py` | `ImportError` (`:24`) |
| 7 Train SAM | `python training_pipeline\train_sam.py --data-dir <tiles> --checkpoint <sam_vit_b_01ec64.pth> --out-dir <out>` | needs data + SAM checkpoint |
| 8 Predict | `python training_pipeline\predict.py --image <rgb.png>` | `ImportError` (`:15`) |
| 8 Evaluate | `python training_pipeline\evaluate_unet.py` | `ImportError` (`:37`) |
| 8 SAM test | `python training_pipeline\run_sam_inference.py --data-dir <tiles> --model-path <best_sam_coastal_model.pth> --checkpoint <sam_vit_b_01ec64.pth>` | needs data |
| 9 RMSE | `python rmse.py` | edit the 3 paths at `:10-12` first; prints nothing |

**2026 track** (needs `..\new_data\`, which is not in the repo):

```bat
python data_preprocessing\clean_tiles.py <input_tif_dir> <input_udm_dir> <output_tif_dir> <output_udm_dir>
python data_preprocessing\coastline_data_analysis.py
python data_preprocessing\generate_outputs_and_pdfs.py
```

**Inspecting data files (read-only).** A standard-library script lives outside the repo at `C:\Users\RAJ\AppData\Local\Temp\claude_guide_scripts\inspect_headers.py`. Run `python -I inspect_headers.py <files...>`. It prints raster size, bands, dtype, pixel size, EPSG and nodata, plus shapefile type and fields. It never writes files.

---

## Part 6 — Data cheat sheet

### 6.1 Bands

| Band | PlanetScope 4-band ("BGRN") | RapidEye 3A | Evidence |
|---|---|---|---|
| 1 | **Blue** | Blue | `rastertools.py:77`; `clean_tiles.py:35`; `generate_outputs_and_pdfs.py:110` |
| 2 | **Green** | Green | `rastertools.py:81`; `ndwi_labels.py:69` |
| 3 | **Red** | Red | `rastertools.py:85`; `train_unet.py:108` reads [3, 2, 1] as RGB |
| 4 | **NIR** | Red Edge *(external fact: RapidEye spec)* | `rastertools.py:89`; `coastline_data_analysis.py:117` |
| 5 | — | NIR | `ndwi_labels.py:70` takes NIR as the **last** band |

- **Confirmed for PlanetScope:** 1 = Blue, 2 = Green, 3 = Red, 4 = NIR. File names say "BGRN" too.
- **Contradiction:** `add_mask_band.py:111` and the 2025 report (`:224-227`) call band 1 "Red". Everywhere else, band 1 = Blue.

### 6.2 Image sizes (Verified from GeoTIFF headers)

| File | W × H (px) | Bands | Type | Pixel | CRS | Nodata |
|---|---|---|---|---|---|---|
| `sample_data/…/20160909_*_SR_clip.tif` (4 files) | 1122–2106 × 1618–1702 | 4 | uint16 | 3.0 m | EPSG:32603 | 0 |
| `sample_data/…/20160909_*_DN_udm_clip.tif` (UDM1) | same as scene | 1 | uint8 | 3.0 m | EPSG:32603 | 1 |
| `…/268898_0369619_2016-10-15_0e14_BGRN_SR_clip.tif` | 2186 × 1699 | 4 | uint16 | 3.125 m | EPSG:32603 | 0 |
| `raw_data/369619_2016-06-16_RE4_…_SR_clip.tif` (RapidEye) | 1367 × 1062 | 5 | uint16 | 5.0 m | EPSG:32603 | 0 |
| `processed_data/results_batch_align/*` (committed) | 1312 × 1079 | 4 / 5 | uint16 | 5.5328 m | EPSG:32603 | 0 |
| `processed_data/results_tile_images/*` | 512 × 512 | 4 / 5 | uint16 | 5.5328 m | EPSG:32603 | 0 |
| current `batch_align.py` output (computed) | 2398 × 2563 | as input | as input | 3.125 m | EPSG:32603 | — |
| `ground_truth/9-5-2016_Ortho_4Band_NDWI_3.125m.tif` | 2398 × 2563 | 1 | float32 | 3.125 m | EPSG:32603 | 2 |
| `ground_truth/2016_HiRes_Final_Coastline.tif` | 1560 × 513 | 1 | uint8 | 0.0001° | EPSG:4326 | none |
| `ground_truth/2016_HiRes_Final_Coastline_UTM3N.tif` | 1312 × 1079 | 1 | uint8 | 5.5328 m | EPSG:32603 | none |
| `result_ndwi_labels/…_concatenated_ndwi.tif` | 2186 × 1699 | 1 | uint8 | 3.125 m | EPSG:32603 | **0** |

**Model input sizes:** tiles are 512×512 (`tile_images.py:220`) → U-Net and DeepWaterMap resize to **256×256** (`train_unet.py:653`; `train_deepwatermap.py:52`) → SAM resizes the long side to **1024** and pads (`train_sam.py:36`, `:104-111`).

**Sample scene metadata** (`sample_data/PlanetLabs/*_metadata.json`, `*_metadata_clip.xml`): acquired 2016-09-09 ~21:31–21:34 UTC · 0% cloud · GSD 4.1 m delivered at 3 m pixels · instrument "PS2" · EPSG 32603.

### 6.3 Value ranges

- **Surface reflectance (SR)** is stored as uint16 = reflectance × 10,000. The code assumes this scale (`train_unet.py:109`, `evaluate_unet.py:80`, `clean_tiles.py:77-78`).
- **Measured on committed tiles** (p2 / median / p98):

  | Band | PlanetScope tile (2016-10-15) | RapidEye tile 01 |
  |---|---|---|
  | Blue | 124 / 168 / 329 | 339 / 567 / 814 |
  | Green | 163 / 261 / 559 | 288 / 661 / 956 |
  | Red | 145 / 226 / 873 | 228 / 630 / 1090 |
  | Red Edge | — | 261 / 776 / 1674 |
  | NIR | 35 / 116 / **2131** | 312 / 856 / 2649 |

- After `train_unet.py:109` (÷ 10000 × 255 → uint8), the visible bands of the PlanetScope tile use only **about 20–31 distinct levels out of 256**. NIR is where water and land differ most (p2 35 vs p98 2131), and it is the band that gets dropped.
- **NDWI:** −1 to +1. The 8-bit version uses `×127 + 128`, giving 1…255 (`ndwi_labels.py:147`, `:187`).
- **UDM1** (sample data): 1 band, uint8, nodata = 1. The meaning of its bits is not in the repo (UNCLEAR).
- **UDM2** (2026 data): 8 bands. The code tests `== 1` per band (`clean_tiles.py:56-60`). Bands 7–8 are not used anywhere.

### 6.4 Labels and masks

- **Format:** uint8 GeoTIFF, **1 = water**, **0 = land**. The files carry `nodata=0`, so land is also tagged "no data" (**D9**).
- **Training reads** `mask > 0` as water (`train_unet.py:115`; `deepwatermap_model.py:226`; `train_sam.py:97`).
- **Names:** 2025 = `<image>_concatenated_ndwi_mask_XX-of-YY.tif` · 2026 = `<base>_concatenated_ndwi_mask_clip_XX-of-YY.tif`
- These are **automatic pseudo-labels** from NDWI, not human ground truth. Ground truth is used only for RMSE.

### 6.5 Coordinate systems and units

- **Imagery:** EPSG:32603 = WGS 84 / **UTM zone 3N**. Coordinates are metres east and north.
- **All shapefiles** (USGS + `ground_truth/`): EPSG:4326 = latitude/longitude in degrees. The code reprojects them to UTM 3N before measuring (`rmse.py:58-60`, `evaluate_unet.py:191-193`, `coastline_data_analysis.py:191-194`).
- **Units:** pixel sizes, extents and RMSE are in **metres**. Erosion rates (`EPR`) are in metres/year. The 2016 USGS shoreline uncertainty (`Uncy`) is 2.5 m.
- **The Deering grid:** x 598355 – 605849.5 m, y 7326619 – 7334628.5 m (`batch_align.py:62`).

### 6.6 The trusted lines (ground truth)

| Reference | File | Source | Used by |
|---|---|---|---|
| USGS shorelines 1948–2016 | `USGS_Coastlines/WestChukchi_shorelines/` (2,328 lines) | NOAA T-sheets + aerial orthophotos; Gibbs, Snyder & Richmond (2019), USGS Open-File Report 2019-1146, doi:10.5066/P9H1S1PV | no script |
| **USGS 2016 shoreline at Deering** | `USGS_Coastlines/Deering_shorelines_2016.shp` (14 lines) | 2016-08-31, Fairbanks FODAR SfM orthoimagery at 20 cm; uncertainty 2.5 m | **no script** (only listed in `config_template.json:50`) |
| USGS transects (DSAS v4.4) | `USGS_Coastlines/WestChukchi_exposed_STepr_rates/` (12,888 lines, ~500 m long) | same USGS report; baseline **117** = Deering: 414 transects, TransOrder 17221–17644; has a `SHORETYPE` field | `rmse.py:74-75`; `evaluate_unet.py:341`; `coastline_data_analysis.py:192` |
| Transect points 2016 | `USGS_Coastlines/Deering_transect_points_2016_fw.shp` (252 points) | 2016 shoreline × baseline-117 transects | window centres in `ndwi_labels.py:298` |
| Manual hi-res coastline | `ground_truth/2016_HiRes_Final_Coastline.shp` (2 lines) | **UNCLEAR** (no source attribute); 2026 report calls it the "manual high-resolution reference" (`:74`) | `evaluate_unet.py:330`; `coastline_data_analysis.py:187` |
| Planet reference 9/9/2016 | `ground_truth/9_9_16_PlanetCoastline.shp` (2 lines) | "Official September 9, 2016 Planet Labs reference coastline" (2026 report `:58`); who digitized it is **UNCLEAR** | `rmse.py:12`; `evaluate_unet.py:329`; `coastline_data_analysis.py:188` |

Shore types along baseline 117 (from the `.dbf`): 177 "Exposed Mainland, rocky" · 163 "Exposed Mainland" · 74 "Exposed Barrier Spit". Useful for **I8**.

### 6.7 Data you will NOT find in the repo

- `test_data_4_6_sept/` — the test scenes (`evaluate_unet.py:385-389`)
- `output_models/` — trained weights (`evaluate_unet.py:346-348`)
- `../new_data/` — the 2021–2025 data (`coastline_data_analysis.py:24`), and `../existing_data/` (`:188`)
- the SAM checkpoint `sam_vit_b_01ec64.pth` (`train_sam.py:358`)
- 30 of the 32 raw scenes listed in `config_template.json:13-46`
- `9-5-2016_Ortho_4Band_NDWI.tif` (`config_template.json:60`)
- any `results_create_mask/` or augment folder
- a Planet API key

---

## Part 7 — Questions for the mentors

Ask each one in its **own** GitHub Discussion thread, **in your own words**, and keep it short (`uaanchorage/GSoC README.md:39`; your AGENT.md §8.3 and §10).

| # | Topic | The question | Related |
|---|---|---|---|
| Q1 | Missing config helpers | Seven scripts import helpers that `load_config.py` lacks. Was there a local `load_config.py` / `config.json` with a `training` block that never got pushed? Would a small PR restoring them be welcome? | A1, I0 |
| Q2 | "Coastline pixels only" | Where is the code behind the best U-Net row (2026 report `:88-93`)? On `add-bands`, or in a fork? | C8, I7 |
| Q3 | The 2026 table | `evaluate_unet.py:338` loads the transects as "USGS". Should the reference be `Deering_shorelines_2016.shp`? How were the DeepWaterMap and SAM rows computed? | C2, C7 |
| Q4 | Full-resolution inference | Should `evaluate_unet.py` predict tile by tile at training scale, instead of resizing the whole scene to 256×256? | C1, I2 |
| Q5 | U-Net inputs | Is 4-band float input (B, G, R, NIR) the direction you want? Which normalization do you prefer? | B1, I1 |
| Q6 | Test data access | Can contributors get `test_data_4_6_sept/`, the 2021–2025 `new_data/`, and trained weights? | 6.7 |
| Q7 | Ground-truth provenance | Who digitized `2016_HiRes_Final_Coastline.shp` and `9_9_16_PlanetCoastline.shp`, from which images? Which should be the primary metric? | 6.6 |
| Q8 | Splits | Should splits be by scene or date, with a fixed seed, so rotated copies can't leak? | C4, I4 |
| Q9 | RapidEye | The test scenes are RapidEye (band 4 = Red Edge). Should evaluation use "NIR = last band"? Is RapidEye still in scope? | C3 |
| Q10 | Coregistration | Should `georeference.py` really run AROSICS? Against which base image: the NDWI 3.125 m image or the coastline raster? | A2, D11, I13 |

---

## Part 8 — One-week reading plan

| Day | In this guide | In the repo | Goal | Self-check |
|---|---|---|---|---|
| 1 | Part 1, Chapter 0 | `README.md`; the 3 reports in `GSoC_Reports/`; the ideas page; `config_template.json`; `load_config.py` | See the whole story and the data layout. Open a sample `.tif` and `Deering_shorelines_2016.shp` together in QGIS | Which list index does `ndwi_labels.py` use for the image, and which for the points? |
| 2 | Chapters 1–2, Part 6 | `DeeringAutoDownloadCode.py`; `ndwi_labels.py`; `utils/check_crs.py`, `utils/spatial_analysis.py`, `utils/shapefile_generator.py` | Understand NDWI, Otsu, sliding windows, and mask → line | Why does the code multiply by 127 and add 128? |
| 3 | Chapters 3–5 | `batch_align.py`, `georeference.py`, `create_masks.py` (diff it against `ndwi_labels.py`), `tile_images.py`, `augment_tiles.py`, `add_mask_band.py`, `data_tools/*.txt` | Follow one scene from raw photo to tiles | Name 3 differences between `create_masks.py` and `ndwi_labels.py` |
| 4 | Chapter 4b | `clean_tiles.py`, `coastline_data_analysis.py`, `generate_outputs_and_pdfs.py` | Understand the 2026 labels: quality control, per-tile Otsu, monthly repair | When does a tile get the "monthly average" mask? |
| 5 | Chapter 6 | `train_unet.py` (dataset → models → loop), `deepwatermap_model.py`, `train_deepwatermap.py`, `train_sam.py` | Know every input shape, channel count and loss | What tensor shape enters `AttentionUNet` for one batch? |
| 6 | Chapters 7–9 | `predict.py`, `evaluate_unet.py`, `run_sam_inference.py`, `rmse.py` | Do the RMSE example by hand; trace "USGS" in `evaluate_unet.py` | Why could "RMSE vs USGS" come out near 0 m? |
| 7 | Chapter 10, Parts 3, 4, 7 | Skim the legacy files | Write your **own** notes; pick one question from Part 7 to post yourself | Can you explain A1, B1 and C1 without looking? |

---

## Part 9 — Glossary

- **Active contour / Chan–Vese** — an algorithm that moves a boundary until it separates two regions with different average values (`utils/shapefile_generator.py:148-149`).
- **Adam / AdamW** — common optimizers that adjust weights during training; AdamW adds weight decay.
- **AOI** — area of interest; the polygon you search and clip imagery to (`DeeringAutoDownloadCode.py:435-451`).
- **AROSICS** — a Python library that measures and corrects small shifts between two images (coregistration).
- **Attention gate** — a small layer that learns a 0…1 weight map to switch skip-connection features on or off.
- **Augmentation** — making extra training examples by rotating, flipping or adding noise to existing ones.
- **Band** — one layer of a multispectral image, for one colour of light (e.g. Blue, NIR).
- **Baseline (DSAS)** — the reference line from which USGS transects are cast. Baseline 117 is Deering.
- **Batch** — the group of samples processed together in one training step.
- **BatchNorm / GroupNorm** — layers that rescale activations to keep training stable; GroupNorm works per channel group and doesn't depend on batch size.
- **BCE (binary cross-entropy)** — a loss for yes/no outputs. `BCEWithLogitsLoss` applies the sigmoid inside.
- **Checkpoint** — a saved file with model weights (and maybe optimizer state), so training can resume.
- **Contour** — a line that follows one value (e.g. 0.5) across an image; this is how a mask becomes a coastline.
- **Coregistration** — aligning one image to a reference so the same ground features overlap exactly.
- **CRS (coordinate reference system)** — the rule that says what coordinates mean on Earth (degrees, or metres in a projection).
- **DEM** — digital elevation model; a raster of ground height.
- **DeepWaterMap** — a published neural network for surface-water mapping, originally trained on 30 m Landsat (`README.md:3`).
- **Dice loss** — a loss based on the overlap between predicted and true masks; good for thin or small classes.
- **DN** — digital number; the raw value a sensor records.
- **DSAS** — Digital Shoreline Analysis System; USGS software that makes transects and erosion rates.
- **Epoch** — one full pass over the training data.
- **EPR (end point rate)** — shoreline change rate (m/yr) between the oldest and newest shorelines on a transect.
- **EPSG code** — the ID number of a CRS: 4326 = latitude/longitude WGS84; 32603 = UTM zone 3N.
- **FODAR / SfM** — an aerial photo survey processed with structure-from-motion into orthophotos and elevation models.
- **gdalwarp** — the GDAL command that reprojects, resamples and crops rasters.
- **GeoTIFF** — a TIFF image plus tags that store its CRS and where each pixel sits on the ground.
- **Ground truth** — trusted reference data (here: the digitized coastlines) used to score results.
- **GSD** — ground sample distance; the real ground size of one sensor pixel.
- **GSW** — Global Surface Water; a 30 m water dataset from Landsat (`gsw_monthly_labels.py:35`).
- **IoU (Jaccard)** — intersection divided by union of two masks; 1 = perfect overlap.
- **Learning rate** — how big each weight update is.
- **Logits** — raw model outputs before the sigmoid.
- **Mask / label** — an image whose pixels say which class they are (here: 1 = water, 0 = land).
- **Morphological opening / closing** — erosion then dilation (or the reverse), to remove small specks and fill small holes.
- **NDWI** — Normalized Difference Water Index = (Green − NIR) / (Green + NIR); high over water.
- **NIR** — near-infrared light; water absorbs it strongly, so water looks dark in NIR.
- **Nodata** — a pixel value that means "no measurement here".
- **Orthophoto / ortho tile** — an image corrected so that distances are true on the map.
- **Otsu's method** — picks the threshold that best splits a histogram into two groups.
- **Overfitting** — the model memorizes the training data and does worse on new data.
- **PixelShuffle** — an upsampling layer that rearranges channels into a 2× larger image.
- **PlanetScope / RapidEye** — Planet's satellite fleets: PlanetScope ~3 m with 4 bands here; RapidEye 5 m with 5 bands here.
- **Precision / Recall / F1** — of predicted water, how much is right / of true water, how much was found / their harmonic mean.
- **Prompt (SAM)** — a hint for SAM, such as a box or points, telling it what to segment.
- **Pseudo-label** — an automatic label (here from NDWI) used as if it were the truth for training.
- **Raster / vector** — a grid of pixels / geometry made of points, lines and polygons.
- **Reflectance (SR, TOA)** — the fraction of light reflected. SR = surface reflectance (atmosphere removed); TOA = top of atmosphere.
- **Residual block** — a block that adds its input to its output, which helps deep networks train.
- **Resampling (nearest, bilinear, cubic)** — ways to compute new pixel values when changing grid or size; use nearest for masks.
- **RMSE** — root-mean-square error = √(mean of squared errors); here, the distance in metres between coastlines along transects.
- **SAM** — Segment Anything Model; a large pretrained segmentation model (ViT-B = its "base" size).
- **Shapefile** — the classic vector file format, split into `.shp` (shapes), `.shx` (index), `.dbf` (attribute table), `.prj` (CRS), `.cpg` (text encoding), `.sbn`/`.sbx` (spatial index).
- **Shoreline vs coastline** — used almost interchangeably here: the land–water boundary line.
- **Sigmoid** — squashes any number into 0…1, read as a probability.
- **Skip connection** — a shortcut that copies encoder features to the decoder in a U-Net.
- **Sliding window** — processing an image piece by piece with a moving square; here, a local Otsu threshold around each transect point.
- **SNAP** — Scenarios Network for Alaska + Arctic Planning; source of the climate data in `process_snap_data.py:3-12`.
- **SWIR** — short-wave infrared light; very good at separating water from land, but PlanetScope does not have it.
- **Tile** — a small square piece cut from a big image (here 512×512).
- **Transect** — a short survey line drawn across the shore; measuring where coastlines cross it gives distances.
- **Train / validation / test split** — data used to learn / to tune and pick checkpoints / to give the final, untouched score.
- **U-Net** — an encoder–decoder neural network with skip connections, made for pixel-wise segmentation.
- **UDM (UDM1, UDM2)** — Planet's Usable Data Mask: per-pixel quality flags (clear, cloud, haze, shadow, snow…). UDM1 = 1 band; UDM2 = 8 bands.
- **UTM** — Universal Transverse Mercator; a map projection in 60 zones. Deering is in zone 3N.
- **ViT** — Vision Transformer; the image encoder architecture inside SAM.
- **WGS84** — the global latitude/longitude datum used by GPS (EPSG:4326).

---

## Appendix — Folder map

Every file on `dev` is listed. Repeated data files are grouped (224 files in total, counted with `git ls-tree`).

```
CoastlineExtraction/
├── README.md ............................ intro, install, config, contributing (PRs go to dev)
├── LICENSE .............................. GNU GPL v3
├── .gitignore ........................... ignores venv/, .idea/, *.pyc, *.env, /data/, *.code-workspace
├── config_template.json ................. Ch 0  folder names + file lists (scripts pick files by index)
├── load_config.py ....................... Ch 0  turns config entries into full paths
├── DeeringAutoDownloadCode.py ........... Ch 1  search, order and download Planet imagery
├── ndwi_labels.py ....................... Ch 2  NDWI sliding-window water mask + coastline, one scene
├── rmse.py .............................. Ch 8  transect-based RMSE between two coastlines
├── rastertools.py ....................... Ch 10 legacy toolbox (2020–22)
├── batchprocess.py ...................... Ch 10 legacy: mosaic same-day scenes, then NDWI
├── data_preprocessing.py ................ Ch 10 legacy tiling (same name as the folder!)
├── label_inputs.py ...................... Ch 10 legacy: GSW labels as band 5
├── gsw_monthly_labels.py ................ Ch 10 legacy baseline: GSW monthly water maps
├── pad_tif.py ........................... Ch 10 legacy: append empty bands
├── plotfiles.py ......................... Ch 10 legacy: view images, delete rejected ones
├── process_snap_data.py ................. Ch 10 side project: SNAP climate data per transect
├── snap_tools.py ........................ Ch 10 side project: merge/plot SNAP CSVs
├── data_preprocessing/
│   ├── batch_align.py ................... Ch 3  gdalwarp every raw scene onto one grid
│   ├── georeference.py .................. Ch 3  AROSICS fine shift (today it only copies)
│   ├── create_masks.py .................. Ch 4  NDWI masks for aligned scenes (2025)
│   ├── clean_tiles.py ................... Ch 4  UDM2 + Otsu cloud/haze filter (2026)
│   ├── coastline_data_analysis.py ....... Ch 4  quality filter + per-tile masks + monthly repair (2026)
│   ├── generate_outputs_and_pdfs.py ..... Ch 4  quality-check pictures + 2 PDFs (2026)
│   ├── tile_images.py ................... Ch 5  512×512 tiles, half-tile overlap
│   ├── augment_tiles.py ................. Ch 5  7 rotated/flipped copies per tile
│   └── add_mask_band.py ................. Ch 5  mask stacked as an extra band
├── training_pipeline/
│   ├── train_unet.py .................... Ch 6  dataset, 3 U-Nets, training loop
│   ├── deepwatermap_model.py ............ Ch 6  4-channel DeepWaterMap, BCE+Dice, dataset
│   ├── train_deepwatermap.py ............ Ch 6  DeepWaterMap training script
│   ├── train_sam.py ..................... Ch 6  fine-tune SAM's mask decoder
│   ├── predict.py ....................... Ch 7  U-Net on pictures → PNG masks
│   ├── evaluate_unet.py ................. Ch 7  U-Net + NDWI on test scenes → coastlines + RMSE
│   └── run_sam_inference.py ............. Ch 7  SAM test metrics (IoU, Dice, boundary RMSE)
├── utils/
│   ├── check_crs.py ..................... Ch 2  print / compare coordinate systems
│   ├── spatial_analysis.py .............. Ch 2  raster vs point bounds and overlap
│   ├── shapefile_generator.py ........... Ch 2  mask → Chan–Vese → contours → coastline shapefile
│   ├── gis_tools.py ..................... Ch 10 transect × coastline points; clip (not imported)
│   └── rasterize_shapefile.py ........... Ch 10 burn hi-res coastline into a GeoTIFF (not imported)
├── data_tools/
│   ├── AROSICS_Installation_Guide.txt ... conda steps to install AROSICS
│   └── gdal_cheatsheet.txt .............. gdalinfo / gdalwarp examples
├── GSoC_Reports/
│   ├── REPORTS_NOTE.txt ................. why reports are copied here + links
│   ├── GSoC-2024-Final-Report/ .......... Rawan Elframawy (README + 12 images)
│   ├── GSoC-2025-Final-Report/ .......... Ritika Kumari (README + 14 images)
│   └── GSoC-2026-Final-Report/ .......... Het Shah (README + 4 images)
├── sample_data/PlanetLabs/ (17 files)
│   ├── 20160909_<time>_<sat>_3B_AnalyticMS_SR_clip.tif ×4 ...... PlanetScope SR, 4 bands
│   ├── 20160909_<time>_<sat>_3B_AnalyticMS_DN_udm_clip.tif ×4 .. UDM1 quality masks
│   ├── 20160909_<time>_<sat>_3B_AnalyticMS_metadata_clip.xml ×4  Planet metadata
│   ├── 20160909_<time>_<sat>_metadata.json ×4 .................. scene properties
│   └── 268898_0369619_2016-10-15_0e14_BGRN_SR_clip.tif ......... config image 0 (3.125 m)
├── raw_data/ (4 files)
│   ├── 268898_0369619_2016-10-15_0e14_BGRN_SR_clip.tif (+ .aux.xml) ... PlanetScope, 4 bands
│   └── 369619_2016-06-16_RE4_3A_Analytic_SR_clip.tif (+ .aux.xml) ..... RapidEye, 5 bands
├── processed_data/ (64 files)
│   ├── results_batch_align/ ×2 .......... aligned scenes (old 5.5328 m grid)
│   ├── results_georeference/ ×2 ......... "_GeoRegistered" copies (identical to aligned)
│   └── results_tile_images/ ×60 ......... 30 image tiles per scene; no mask tiles
├── result_ndwi_labels/ (14 files) ....... committed output of ndwi_labels.py (mask, coastline, points, PNGs)
├── ground_truth/ (13 files)
│   ├── 2016_HiRes_Final_Coastline.{shp,…} ........ "manual hi-res" reference (2 lines, WGS84)
│   ├── 2016_HiRes_Final_Coastline.tif ............ same lines burned into a 0.0001° raster
│   ├── 2016_HiRes_Final_Coastline_UTM3N.tif ...... same, on the old 5.5328 m grid
│   ├── 9-5-2016_Ortho_4Band_NDWI_3.125m.tif ...... NDWI of a 2016-09-05 orthophoto; defines the grid
│   └── 9_9_16_PlanetCoastline.{shp,…} ............ Planet reference coastline, 9 Sep 2016
└── USGS_Coastlines/ (38 files)
    ├── Deering_shorelines_2016.{shp,…} ............ USGS 2016 shoreline near Deering (14 lines)
    ├── Deering_transect_points_2016_fw.{shp,…} .... 252 points: 2016 shoreline × transects
    ├── WestChukchi_Baselines/ + metadata.xml ...... DSAS baselines (52 lines)
    ├── WestChukchi_exposed_STepr_rates/ + ….xml ... DSAS transects (12,888 lines)
    └── WestChukchi_shorelines/ + metadata.xml ..... shorelines 1948–2016 (2,328 lines)
```
