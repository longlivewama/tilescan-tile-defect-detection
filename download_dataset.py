"""Download the training dataset from Roboflow (version 3, Public Domain, YOLO format).

    export ROBOFLOW_API_KEY=your_key        # Windows PowerShell: $env:ROBOFLOW_API_KEY="your_key"
    python download_dataset.py

The key is read from the environment so that it never ends up in the code.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).parent
WORKSPACE, PROJECT, VERSION = "tutorial-xpbao", "tile-defect-detection-yzp7q", 3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "dataset"), help="folder to download into (default: ./dataset)")
    args = parser.parse_args()

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY first. You find it in Roboflow under Settings > API Keys.")

    from roboflow import Roboflow

    version = Roboflow(api_key=key).workspace(WORKSPACE).project(PROJECT).version(VERSION)
    dataset = version.download("yolov11", location=args.out)
    print(f"Dataset saved to {dataset.location}")


if __name__ == "__main__":
    main()
