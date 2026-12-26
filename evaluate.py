"""Measure best.pt on the test split, defect by defect.

    python evaluate.py --data /content/Tile-defect-detection-3

Writes test_metrics.json next to this file; TileScan then shows the table in its sidebar.
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--data", required=True, help="folder of the Roboflow dataset (holds data.yaml)")
args.add_argument("--weights", default=str(ROOT / "best.pt"))
args = args.parse_args()

model = YOLO(args.weights)
box = model.val(data=str(Path(args.data) / "data.yaml"), split="test", imgsz=640).box
rows = []
for i, class_id in enumerate(box.ap_class_index):
    precision, recall, map50, map5095 = box.class_result(i)
    rows.append({"class": model.names[int(class_id)], "precision": float(precision), "recall": float(recall),
                 "map50": float(map50), "map50_95": float(map5095)})
(ROOT / "test_metrics.json").write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
