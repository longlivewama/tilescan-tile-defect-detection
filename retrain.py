"""Add your own photos (my_photos) to the dataset and fine-tune from best.pt.

    python retrain.py --data /content/Tile-defect-detection-3

First correct the boxes in my_photos/labels (for example by uploading the photos and labels to
Roboflow). Training on uncorrected boxes only teaches the model its own mistakes.
"""
import argparse
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).parent


def add_photo(photo, label_file, data):
    """Cut one photo into 3 x 3 sections, as the training set was, and add them to train."""
    image = Image.open(photo).convert("RGB")
    w, h = image.size
    boxes = []
    for line in label_file.read_text().split("\n"):
        if line.strip():
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            boxes.append((c, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    for row in range(3):
        for col in range(3):
            left, top = col * w // 3, row * h // 3
            right, bottom = (col + 1) * w // 3, (row + 1) * h // 3
            kept = []
            for c, x1, y1, x2, y2 in boxes:
                ix1, iy1, ix2, iy2 = max(x1, left), max(y1, top), min(x2, right), min(y2, bottom)
                if ix2 > ix1 and iy2 > iy1 and (ix2 - ix1) * (iy2 - iy1) >= 0.25 * (x2 - x1) * (y2 - y1):
                    tw, th = right - left, bottom - top
                    kept.append(f"{c} {((ix1 + ix2) / 2 - left) / tw:.6f} {((iy1 + iy2) / 2 - top) / th:.6f} "
                                f"{(ix2 - ix1) / tw:.6f} {(iy2 - iy1) / th:.6f}")
            name = f"mine_{photo.stem}_{row}{col}"
            image.crop((left, top, right, bottom)).save(data / "train" / "images" / f"{name}.jpg", quality=95)
            (data / "train" / "labels" / f"{name}.txt").write_text("\n".join(kept))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--data", required=True, help="folder of the Roboflow dataset (holds data.yaml)")
    args.add_argument("--photos", default=str(ROOT / "my_photos"))
    args.add_argument("--weights", default=str(ROOT / "best.pt"))
    args.add_argument("--epochs", type=int, default=30)
    args = args.parse_args()

    data, photos = Path(args.data), Path(args.photos)
    added = 0
    for photo in sorted((photos / "images").glob("*.jpg")):
        label_file = photos / "labels" / f"{photo.stem}.txt"
        if label_file.exists():
            add_photo(photo, label_file, data)
            added += 1
    if not added:
        raise SystemExit("No labelled photos found in my_photos.")
    print(f"Added {added} photos ({added * 9} sections) to the training set.")
    YOLO(args.weights).train(data=str(data / "data.yaml"), epochs=args.epochs, imgsz=640, batch=16,
                             patience=10, name="tile_finetune")
