# TileScan

**Finds holes, edge chips and cracks in photos of tiles, and says what each defect means before the tile is laid.**

TileScan is a YOLO11s detector built on a dataset of 7,992 tile-section images, wrapped in a Streamlit app. Give it a photo of a tile and it marks each defect, decides *Accept* or *Reject* against limits you set, explains the risk of installing the tile as it is, and writes a report.

![TileScan checking a tile](docs/app.jpg)

## Contents

- [What it detects](#what-it-detects)
- [How it works](#how-it-works)
- [The app](#the-app)
- [Installation](#installation)
- [Model weights](#model-weights)
- [Results](#results)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluating and fine-tuning](#evaluating-and-fine-tuning)
- [Project structure](#project-structure)
- [Limits](#limits)

## What it detects

| Defect | Class name | Risk if installed | What to do |
|---|---|---|---|
| Crack | `line` | **High.** It can spread, and water can reach the adhesive | Replace the tile, or cut away the cracked part |
| Edge chip | `edge-chipping` | **Medium.** Visible gap or uneven grout line, and it can chip further | Check whether grout covers it, turn it to a cut side, or fill it |
| Hole | `hole` | **Low to medium.** Traps dirt and moisture | Fill with matching resin or epoxy before installing |

These notes are general guidance, not a quality standard.

## How it works

```mermaid
flowchart TD
    A["Tile photo"] --> B["Rotate using the photo's EXIF data"]
    B --> C["Split into 3 x 3 sections"]
    C --> D["YOLO11s on each section at 640 px"]
    D --> E["Confidence filter for each defect type"]
    E --> F["Remove duplicate boxes"]
    F --> G["Accept or Reject"]
    G --> H["Marked photo, risk notes, reports"]
```

1. **Sections, not the whole photo.** Defects are small compared with a tile. The photo is cut into 9 sections, which is also how the training images were prepared, so each defect reaches the model at a larger size.
2. **Two confidence levels.** Holes and edge chips need 25% confidence by default. Thin cracks tend to score low, so they need only 10%.
3. **Duplicate removal.** A box is dropped when more than 60% of the smaller box overlaps a more confident box of the same type.
4. **Decision.** The tile is rejected when the count of any defect is above its limit. All limits start at zero.

## The app

Photos can be JPG, PNG, BMP or WEBP. Three sample photos are included.

### One tile

| View | What you see |
|---|---|
| Compare | A slider between the original and the marked photo |
| Marked | A numbered box on every defect |
| Spotlight | Everything goes dark except the defects |
| Anomaly | Experimental heat map of unusual areas (see below) |

- Show or hide each defect type.
- Read the risk notes, with a close-up and the confidence of each defect.
- Download the marked image, or a CSV report (number, defect, confidence, box, risk, action).
- **Save for training** keeps the photo and the model's boxes in `my_photos/`.

### Many tiles

Upload several photos at once. You get the number accepted and rejected, a table with the counts for each tile, the marked photos, and one CSV report for the batch.

### Settings

| Setting | Default | Effect |
|---|---|---|
| Minimum confidence: holes and edge chips | 0.25 | Lower finds more and raises more false alarms |
| Minimum confidence: cracks | 0.10 | The same, for cracks only |
| Split into 3 × 3 sections | On | Turn off if the photo is already a close-up of part of a tile |
| Accept a tile with at most | 0 of each | How many defects of each type are tolerated |

### Screenshots

**Spotlight**

<img src="docs/spotlight.jpg" alt="Spotlight view: only the defects stay lit" width="700">

**Anomaly view**

<img src="docs/anomaly.jpg" alt="Anomaly view: a heat map follows a crack across the tile" width="700">

The anomaly view does not use defect labels. It compares each part of the tile with the rest of the same tile (a CARE-Core memory bank built on features from the trained model) and highlights what looks unlike the rest. It can point to something the detector missed, but it cannot name it. A slider sets how unusual a spot must be before it is boxed.

**Risk notes**

<img src="docs/risk-cards.jpg" alt="Risk notes for cracks and edge chips, with close-ups" width="700">

**Many tiles**

<img src="docs/batch.jpg" alt="Batch check of three tiles with a decision for each" width="700">

## Installation

You need Python 3.10 or newer. The app does not need a GPU.

```bash
git clone https://github.com/longlivewama/tilescan-tile-defect-detection.git
cd tilescan-tile-defect-detection

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# download the weights (next section) into this folder as best.pt
streamlit run app.py
```

Then open http://localhost:8501.

On macOS or Linux, `bash run.command` creates the environment, installs the requirements and starts the app in one step.

## Model weights

The weights are not stored in this repository.

**[Download the trained model from Google Drive (19 MB)](https://drive.google.com/file/d/1VFEQ_lTG9izVnU-zgjM4bi_3_mCkLleh/view?usp=sharing)**

Use the download button (do not unzip the file) and save it next to `app.py` with the name **`best.pt`**.

## Results

**Test split:** 792 images, 1,829 labelled defects.

| Defect | Images | Defects | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Hole | 485 | 652 | 0.872 | 0.911 | 0.935 | 0.592 |
| Edge chip | 354 | 617 | 0.713 | 0.765 | 0.794 | 0.500 |
| Crack | 238 | 560 | 0.558 | 0.257 | 0.333 | 0.163 |
| **All** | **792** | **1,829** | **0.714** | **0.644** | **0.687** | **0.418** |

**Validation split:** 1,602 images, 3,532 labelled defects.

| Defect | Images | Defects | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Hole | 946 | 1,266 | 0.849 | 0.907 | 0.923 | 0.567 |
| Edge chip | 710 | 1,221 | 0.661 | 0.727 | 0.755 | 0.465 |
| Crack | 477 | 1,045 | 0.535 | 0.229 | 0.308 | 0.158 |
| **All** | **1,602** | **3,532** | **0.682** | **0.621** | **0.662** | **0.397** |

For each defect, "Images" is the number of images that contain it.

**Cracks are the weak point.** Holes are found reliably, but at the evaluation threshold about three cracks in four are missed. The app uses a lower threshold for cracks (0.10), which finds more of them and also raises more false alarms. Check important tiles by eye.

## Dataset

[Tile defect detection on Roboflow Universe](https://universe.roboflow.com/tutorial-xpbao/tile-defect-detection-yzp7q), version 3, Public Domain.

888 photos, each cut into 3 × 3 sections, giving 7,992 images:

| Split | Images | Original photos |
|---|---|---|
| Train | 5,598 | 622 |
| Validation | 1,602 | 178 |
| Test | 792 | 88 |

## Training

The released weights came from these settings, which are also the defaults of `train.py`:

| Setting | Value |
|---|---|
| Model | YOLO11s (9.4 million parameters), starting from COCO weights |
| Image size | 640 |
| Batch | 16 |
| Epochs | 100, with early stopping patience 20 |
| Optimizer | AdamW, learning rate 0.00143 (chosen by Ultralytics) |
| Augmentation | Mosaic (off for the last 10 epochs), colour jitter, shift, scale, horizontal flip |
| Hardware | Google Colab T4 GPU, about 3.6 hours |

To train it again you need your own Roboflow API key (in Roboflow under Settings > API Keys):

```bash
export ROBOFLOW_API_KEY=your_key     # Windows PowerShell: $env:ROBOFLOW_API_KEY="your_key"
python download_dataset.py           # downloads into ./dataset
python train.py                      # trains, then measures on the test split
```

`train.py` copies the weights to a backup folder every 10 epochs. If training stops halfway, run the same command again and it continues from the last copy.

| Option of `train.py` | Default |
|---|---|
| `--data` | `./dataset` |
| `--weights` | `yolo11s.pt` |
| `--epochs`, `--patience` | 100, 20 |
| `--imgsz`, `--batch` | 640, 16 |
| `--save-dir`, `--save-every` | `runs/backup`, 10 |

On Google Colab, keep the copies on Google Drive so that a disconnect does not lose them. Mount Drive in a cell:

```python
from google.colab import drive
drive.mount("/content/drive")
```

then pass a Drive folder:

```bash
python train.py --save-dir /content/drive/MyDrive/tile_yolo11s_weights
```

## Evaluating and fine-tuning

```bash
python evaluate.py --data dataset    # per-defect test results, saved to test_metrics.json
python retrain.py  --data dataset    # fine-tune from best.pt with your own photos added
```

`evaluate.py` writes the per-defect table that the app shows in its sidebar.

To teach the model your own tiles:

1. Press **Save for training** in the app.
2. Correct the boxes in `my_photos/labels`.
3. Run `retrain.py`. It cuts your photos into sections and adds them to the training set.

Training on uncorrected boxes only teaches the model its own mistakes.

## Project structure

```
app.py                 Streamlit interface
infer.py               splits the photo, runs the model, removes duplicate boxes
anomaly.py             CARE-Core scan for unusual spots
download_dataset.py    downloads the dataset from Roboflow
train.py               trains the model
evaluate.py            measures it on the test split
retrain.py             fine-tunes it with your own photos
test_metrics.json      test results shown in the app
requirements.txt       Python packages
run.command            one-step start on macOS and Linux
.streamlit/            app theme and server settings
test_images/           three sample photos the app can load
docs/                  screenshots used on this page
```

## Limits

- Trained on plain, light tiles photographed flat. Veined or coloured marble needs your own labelled photos.
- Faint cracks are often missed.
- A long crack is reported as several boxes, so the crack count is a count of boxes.
- The model does not measure how deep or how long a defect is.
- The anomaly view skips the outer edge of the tile and raises false alarms on patterned surfaces.

## Built with

[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0 license), [Streamlit](https://streamlit.io), PyTorch and OpenCV.
