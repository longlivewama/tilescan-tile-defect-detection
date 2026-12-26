# TileScan

Finds **holes, edge chips and cracks** in photos of tiles, and says what each defect means before the tile is laid. A YOLO11s model with a Streamlit app around it.

![TileScan checking a tile](docs/app.jpg)

## Model weights

The weights are not stored in this repository.

**[Download the trained model from Google Drive (19 MB)](https://drive.google.com/file/d/1VFEQ_lTG9izVnU-zgjM4bi_3_mCkLleh/view?usp=sharing)**

Save it in the project folder, next to `app.py`, with the name **`best.pt`**.

## Run it

```bash
git clone https://github.com/longlivewama/tilescan-tile-defect-detection.git
cd tilescan-tile-defect-detection
# put best.pt here
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. On macOS or Linux, `bash run.command` does the same inside its own virtual environment.

## What the app does

- **Accept or reject** each tile, using a limit you set for each defect.
- **Before and after** slider, marked image, and a **Spotlight** view that darkens everything except the defects.
- **Risk notes** with close-ups: what can happen if the tile is installed, and what to do.
- **Many tiles** at once, with a table and a CSV report.
- **Anomaly view** (experimental): a CARE-Core memory bank that highlights unusual spots the detector did not mark.
- **Save for training**: keeps a photo and the model's boxes in `my_photos/` for later fine-tuning.

### Spotlight

<img src="docs/spotlight.jpg" alt="Spotlight view: only the defects stay lit" width="700">

### Anomaly view

<img src="docs/anomaly.jpg" alt="Anomaly view: a heat map follows a crack across the tile" width="700">

### Risk notes

<img src="docs/risk-cards.jpg" alt="Risk notes for cracks and edge chips, with close-ups" width="700">

### Many tiles

<img src="docs/batch.jpg" alt="Batch check of three tiles with a decision for each" width="700">

## Results

Test split: 792 images with 1,829 labelled defects.

| Defect | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Hole | 0.872 | 0.911 | 0.935 | 0.592 |
| Edge chip | 0.713 | 0.765 | 0.794 | 0.500 |
| Crack | 0.558 | 0.257 | 0.333 | 0.163 |
| **All** | **0.714** | **0.644** | **0.687** | **0.418** |

Validation split (1,602 images): precision 0.682, recall 0.621, mAP50 0.662, mAP50-95 0.397.

**Cracks are the weak point.** Holes are found reliably, but at the evaluation threshold about three cracks in four are missed. The app uses a lower threshold for cracks (0.10), which finds more of them and also raises more false alarms. Check important tiles by eye.

## Data

[Tile defect detection on Roboflow Universe](https://universe.roboflow.com/tutorial-xpbao/tile-defect-detection-yzp7q), version 3, Public Domain.

888 photos, each cut into 3 × 3 sections, giving 7,992 images: 5,598 train, 1,602 validation, 792 test. Classes: `hole`, `edge-chipping`, `line` (crack).

## Training

[`train_colab.ipynb`](train_colab.ipynb) is the notebook used to train the model: YOLO11s starting from COCO weights, image size 640, batch 16, 100 epochs, AdamW, on a Colab T4 GPU (about 3.6 hours). It copies the weights to Google Drive every 10 epochs.

To run it, add your own Roboflow key to Colab Secrets under the name `ROBOFLOW_API_KEY`.

Two more scripts:

```bash
python evaluate.py --data <dataset folder>   # test-split results per defect, saved to test_metrics.json
python retrain.py  --data <dataset folder>   # fine-tune on your own corrected photos in my_photos/
```

## Project layout

| File | What is in it |
|---|---|
| `app.py` | The Streamlit interface |
| `infer.py` | Splits a photo into sections, runs the model, removes duplicate boxes |
| `anomaly.py` | The CARE-Core unknown-defect scan |
| `evaluate.py`, `retrain.py` | Measuring and fine-tuning |
| `train_colab.ipynb` | Training notebook |
| `test_images/` | Three sample photos the app can load |

## Limits

- Trained on plain, light tiles photographed flat. Veined or coloured marble needs your own labelled photos.
- Faint cracks are often missed, and a long crack is reported as several boxes.
- The anomaly view skips the outer edge of the tile and raises false alarms on patterned surfaces.
- The risk notes are general guidance, not a quality standard. The model does not measure how deep a defect is.
