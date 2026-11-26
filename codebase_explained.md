# 🗂️ CoastlineExtraction Codebase — Plain-English Explanation

This document explains **every file** shown in the project tree below, and then gives simple definitions of all the key concepts and jargon.

![Project file tree](C:/Users/RAJ/.gemini/antigravity/brain/3a50f2a0-78df-4b79-8f59-a1688fe343a6/media_1793280043322_be6312d1.jpg)

---

## Part 1 — What Each File Does

### Root-level files

| File | What it does (simple) |
|---|---|
| **README.md** | The "front page" of the project — how to install, configure, and contribute. |
| **LICENSE** | Legal license (GNU GPL v3) — anyone can use/modify the code if they share changes. |
| **.gitignore** | Tells Git which files to skip (virtual environments, compiled files, data folders, IDE files). |
| **config_template.json** | A JSON template that holds all folder names and file lists. Scripts pick which file to process by list index. |
| **load_config.py** | Helper that reads `config_template.json` and converts relative folder names into full absolute paths so every other script can find its files. |
| **DeeringAutoDownloadCode.py** | **Stage 0** — Searches, orders, and downloads satellite imagery from the Planet Labs API for the Deering, Alaska area. This is where raw data comes from. |
| **ndwi_labels.py** | **Stage 1 (2024 version)** — Takes one satellite scene, computes **NDWI** (see below), uses a sliding window to classify water vs. land, and draws a coastline. |
| **rmse.py** | **Stage 9** — Measures accuracy: draws transect lines across the coastline and computes **RMSE** (Root Mean Square Error) between the predicted coastline and a known ground-truth coastline shapefile. |
| **rastertools.py** | **Legacy toolbox (2020–22)** — An older all-in-one script that could do TOA conversion, NDWI, k-means/Otsu classification, AROSICS alignment, and Chan-Vese segmentation. Superseded by the newer per-stage scripts. |
| **batchprocess.py** | **Legacy** — Finds all same-day satellite scenes in `./data`, **mosaics** them together (stitches side-by-side images into one), then runs NDWI via `rastertools`. |
| **data_preprocessing.py** | **Legacy** — An older version of tiling + 5-band augmentation (shares its name with the `data_preprocessing/` folder, which is the newer version). |
| **label_inputs.py** | **Legacy** — Adds **Global Surface Water (GSW)** water labels to Planet satellite images as a 5th band, creating a 5-band image (Blue, Green, Red, NIR, Water-label). |
| **gsw_monthly_labels.py** | **Legacy baseline** — Connects to Google Earth Engine and downloads monthly water maps from the **Global Surface Water (GSW)** dataset for the study area. |
| **pad_tif.py** | Utility — Appends empty (zero-filled) bands to a GeoTIFF so it has the right number of bands for downstream scripts. |
| **plotfiles.py** | Utility — Opens each image one at a time, shows it to the user (press Y/N), and deletes rejected files. A manual quality-control helper. |
| **process_snap_data.py** | **Side project** — Reads SNAP (Scenarios Network for Alaska and Arctic Planning) climate NetCDF files — temperature, wind speed, sea-ice concentration — for each coastal transect and writes them into CSV tables. |
| **snap_tools.py** | **Side project** — Merges and plots the CSV outputs from `process_snap_data.py`. |

---

### `data_preprocessing/` folder (the modern pipeline)

These scripts run in order as **Stages 2–6** to turn raw satellite images into training-ready tiles.

| File | Stage | What it does |
|---|---|---|
| **batch_align.py** | Stage 2 | Runs **gdalwarp** (see below) on every raw scene to reproject and snap them all to the same geographic grid (UTM Zone 3N, EPSG:32603, 0.5 m pixels). Output: aligned images in a common coordinate system. |
| **georeference.py** | Stage 3 | Fine-tunes alignment with **AROSICS** (a sub-pixel co-registration library). Currently just copies files (§10 placeholder). |
| **create_masks.py** | Stage 4 | Computes **NDWI masks** for each aligned scene — a binary image where white = water, black = land. Uses Otsu thresholding + sliding windows (2025 variant of `ndwi_labels.py`). |
| **tile_images.py** | Stage 5 | Chops every full-size image **and** its mask into 512×512 pixel tiles with 50% overlap. This is needed because deep-learning models work on small fixed-size patches. |
| **augment_tiles.py** | Stage 6 | **Data augmentation** — takes each 512×512 tile pair (image + mask) and creates **7 extra copies**: 3 rotations (90°, 180°, 270°) + 4 flipped variants. So 1 tile becomes 8 total, giving the model more varied training examples. |
| **add_mask_band.py** | Stage 6b | Stacks the binary water mask onto the satellite image as an extra band (used by the 2025 DeepWaterMap path). |
| **clean_tiles.py** | 2026 | **Quality filter** — examines each tile's **UDM2** cloud/haze mask (see below) + runs **Otsu thresholding** on brightness to detect clouds, shadows, and haze. Tiles with >15% bad pixels are thrown out. |
| **coastline_data_analysis.py** | 2026 | Per-tile **NDWI mask** generation + quality filtering + monthly-fallback logic → produces the final clean training set. |
| **generate_outputs_and_pdfs.py** | 2026 | Picks 10 random scenes, generates quality-check images, and bundles them into **2 PDF reports** so humans can visually verify the pipeline output. |

---

### `training_pipeline/` folder (the models)

| File | What it does |
|---|---|
| **train_unet.py** | Defines a PyTorch `Dataset` class that loads tiles, builds **3 U-Net models** (small/medium/large), runs the training loop, and saves checkpoints. U-Net is a popular neural network for image segmentation. |
| **predict.py** | Loads a trained U-Net and runs it on new images to produce **PNG masks** (water vs. land predictions). |
| **evaluate_unet.py** | Tests the U-Net on specific dates (9/4 and 9/6/2016), extracts coastlines from the predicted masks, and reports RMSE + pixel-level metrics. |
| **deepwatermap_model.py** | Defines the **DeepWaterMap** architecture — a 4-channel CNN that takes Blue, Green, Red, NIR bands and outputs a water probability map. Uses BCE+Dice loss, and includes online data augmentation. |
| **train_deepwatermap.py** | Training script specifically for the DeepWaterMap4Chan model. |
| **train_sam.py** | Fine-tunes **SAM** (Segment Anything Model) — specifically the ViT-B mask decoder — for coastline segmentation. |
| **run_sam_inference.py** | Runs the fine-tuned SAM on test data and reports IoU, Dice score, and boundary RMSE metrics. |

---

## Part 2 — Key Concepts Explained Simply

### 🔧 gdalwarp

**GDAL** is a library for reading/writing geospatial raster data (satellite images, maps, etc.). **`gdalwarp`** is its command-line tool for:
- **Reprojecting** an image from one coordinate system to another (e.g., from latitude/longitude to UTM meters)
- **Resampling** to a different pixel size (e.g., making all images exactly 0.5 m per pixel)
- **Cropping** to a specific geographic extent

In this project, `batch_align.py` calls `gdalwarp` to make every satellite scene line up on the same grid so they can be compared pixel-by-pixel.

---

### 🌊 NDWI (Normalized Difference Water Index)

A simple formula that highlights **water** in satellite images:

$$\text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$$

- **Water** reflects a lot of green light but absorbs near-infrared (NIR) → NDWI is **positive** (close to +1)
- **Land/vegetation** reflects a lot of NIR but less green → NDWI is **negative** (close to −1)

The pipeline computes NDWI for every pixel, then uses a threshold to classify each pixel as water or land. The boundary between them is the **coastline**.

---

### ☁️ UDM2 (Usable Data Mask, version 2)

UDM2 is a **quality mask** that Planet Labs delivers alongside every satellite image. It has **8 bands**, each flagging a different issue:

| Band | What it flags |
|---|---|
| 0 | Clear (usable) pixels |
| 1 | Snow |
| 2 | Shadow |
| 3 | Light haze |
| 4 | Heavy haze |
| 5 | Cloud |
| 6 | Confidence |
| 7 | Unusable |

In `clean_tiles.py`, the UDM2 mask is checked first to see how much of the tile is covered by clouds or haze. If Planet's own mask says >15% of pixels are bad, the tile is rejected before any further analysis.

---

### 📊 Otsu Thresholding

**Otsu's method** is an algorithm that automatically picks the best threshold to separate an image into two groups (e.g., "bright" and "dark"). It finds the threshold value that minimizes the variance within each group.

In this project, Otsu is used in two places:
1. **NDWI classification** — finding the best cutoff between water (positive NDWI) and land (negative NDWI)
2. **Cloud detection** (`clean_tiles.py`) — finding a brightness threshold to separate cloudy pixels from clear ones, with a safety floor so it doesn't pick a crazy value

---

### 🎭 Masks

A **mask** is a binary image (just black and white) that labels every pixel:
- **White (1)** = water
- **Black (0)** = land (or vice versa, depending on context)

Different kinds of masks in this project:
- **NDWI masks** — generated from the NDWI formula + Otsu threshold
- **UDM2 masks** — provided by Planet, flagging clouds/shadows/haze
- **Training masks** — the "ground truth" the model learns from
- **Prediction masks** — the model's output for new images

---

### 🧹 Filter (Quality Filtering)

**Filtering** means throwing away bad tiles before training. A tile can be bad because:
- It has too many **clouds** (detected by UDM2 + Otsu)
- It has too much **haze** or **shadow**
- It is mostly **no-data** (black/empty areas at image edges)
- The **NDWI mask looks wrong** (e.g., labels the whole ocean as land)

`clean_tiles.py` and `coastline_data_analysis.py` implement multi-step quality filtering to ensure only clean, trustworthy tiles enter the training set.

---

### 🌡️ SNAP Climate Data

**SNAP** = Scenarios Network for Alaska and Arctic Planning (University of Alaska Fairbanks). They provide historical and projected climate datasets for Alaska including:
- **Surface temperature** (tsk, t2)
- **Wind speed and direction** (U10, V10 components)
- **Sea-ice concentration**
- **Surface pressure**

`process_snap_data.py` reads these NetCDF climate files, interpolates the values at each coastal transect location, and writes daily averages to CSV. This lets researchers see how climate variables (temperature, wind, ice) correlate with coastline changes over time.

---

### 🧠 DeepWaterMap Model

**DeepWaterMap** is a convolutional neural network (CNN) designed specifically for water body detection in satellite images. In this project:
- It takes **4-channel input**: Blue, Green, Red, NIR bands
- It outputs a **probability map** (0–1 for each pixel: how likely is this pixel to be water?)
- It's trained with **BCE+Dice loss** — a combined loss function that penalizes both per-pixel errors and poor boundary shapes
- The architecture uses convolutional blocks with batch normalization

It's one of three model architectures used in the project (alongside U-Net and SAM).

---

### 📄 PDF Files (generate_outputs_and_pdfs.py)

The PDF files are **visual quality-check reports**. The script:
1. Randomly picks 10 scenes from the processed data
2. For each scene, generates side-by-side images showing: the satellite photo, the NDWI map, the water mask, and the detected coastline
3. Bundles everything into **2 PDF documents**

These PDFs are for **human review** — researchers open them to quickly eyeball whether the pipeline is working correctly, without having to run GIS software.

---

### 🌍 GSW (Global Surface Water)

**GSW** = the JRC (Joint Research Centre) **Global Surface Water** dataset. It maps where water has been on Earth's surface from 1984 to present, using Landsat satellite imagery.

In this project, `gsw_monthly_labels.py` pulls **monthly water maps** from GSW via Google Earth Engine for the Deering, Alaska study area. These were used as an independent "ground truth" to label water vs. land before the team had enough manually-verified data.

---

### 🧩 Mosaic

**Mosaicking** = stitching multiple overlapping satellite images into one large seamless image. Because satellites capture images in strips/tiles, a single pass may not cover the full study area. `batchprocess.py` finds all images taken on the same day and merges them into one big image using `rasterio.merge`.

---

### 🔲 Tiling

**Tiling** = the opposite of mosaicking — cutting one big image into many small pieces. `tile_images.py` chops each full-size image into **512×512 pixel tiles** with **50% overlap** (half-tile overlap). Why?
- Deep learning models expect fixed-size inputs
- 512×512 is a practical size for GPU memory
- The 50% overlap means every part of the image appears in at least 2 tiles, reducing edge artifacts

---

### 🔄 5-Band (Augmentation)

The term **"5-band"** refers to satellite images that have been augmented from 4 bands (Blue, Green, Red, NIR) to **5 bands** by adding a label band:

| Band | Content |
|---|---|
| 1 | Blue |
| 2 | Green |
| 3 | Red |
| 4 | NIR (Near-Infrared) |
| 5 | Water label (from GSW or NDWI mask) |

`label_inputs.py` does this — it takes the 4-band Planet image and appends a 5th band that is the GSW water/land classification. This was the **legacy** approach; the newer pipeline keeps images and masks as separate files instead.

---

### 🔁 Data Augmentation (augment_tiles.py)

**Data augmentation** artificially increases the training set size by creating modified copies of each tile. `augment_tiles.py` creates **7 augmented versions** of every tile:

| # | Transform |
|---|---|
| 1 | Rotate 90° |
| 2 | Rotate 180° |
| 3 | Rotate 270° |
| 4 | Horizontal flip |
| 5 | Flip + Rotate 90° |
| 6 | Flip + Rotate 180° |
| 7 | Flip + Rotate 270° |

So **1 original tile → 8 total** (including the original). The same transform is applied to both the image and its mask so they stay aligned. This helps the model learn that coastlines can run in any direction, not just the orientations in the original data.

---

## Part 3 — Overall Pipeline Flow

```mermaid
flowchart TD
    A["Stage 0: Download satellite images\n(DeeringAutoDownloadCode.py)"] --> B["Stage 2: Align all images to same grid\n(batch_align.py → gdalwarp)"]
    B --> C["Stage 3: Fine-tune alignment\n(georeference.py → AROSICS)"]
    C --> D["Stage 4: Create NDWI water masks\n(create_masks.py)"]
    D --> E["Stage 5: Cut into 512×512 tiles\n(tile_images.py)"]
    E --> F["Stage 6: Augment tiles ×8\n(augment_tiles.py)"]
    F --> G["Quality filter: Remove cloudy/bad tiles\n(clean_tiles.py → UDM2 + Otsu)"]
    G --> H["Build training set\n(coastline_data_analysis.py)"]
    H --> I["Train models\n(U-Net / DeepWaterMap / SAM)"]
    I --> J["Predict coastlines\n(predict.py / run_sam_inference.py)"]
    J --> K["Evaluate accuracy\n(evaluate_unet.py / rmse.py)"]
    H --> L["Generate PDF reports\n(generate_outputs_and_pdfs.py)"]
```

> [!TIP]
> The **legacy scripts** (rastertools.py, batchprocess.py, data_preprocessing.py, label_inputs.py, gsw_monthly_labels.py) are older versions that did similar things in a less modular way. The **modern pipeline** lives in `data_preprocessing/` and `training_pipeline/`.
