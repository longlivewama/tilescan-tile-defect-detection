"""Train the tile defect model (YOLO11s). The defaults are the settings used for the released weights.

    python train.py                                 # expects the dataset in ./dataset
    python train.py --data <dataset folder> --save-dir <backup folder>

Every 10 epochs the best and latest weights are copied to the backup folder (a mounted Google
Drive folder, for example). If training is interrupted, run the same command again and it
continues from the last copy. At the end the best weights are measured on the test split.
"""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(ROOT / "dataset"), help="dataset folder that holds data.yaml")
    parser.add_argument("--weights", default="yolo11s.pt", help="starting weights (default: COCO yolo11s)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20, help="stop early after this many epochs without gain")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--save-dir", default=str(ROOT / "runs" / "backup"), help="where to keep the weight copies")
    parser.add_argument("--save-every", type=int, default=10, help="copy the weights every N epochs")
    args = parser.parse_args()

    data = Path(args.data).resolve() / "data.yaml"
    if not data.exists():
        raise SystemExit(f"{data} not found. Run download_dataset.py first, or pass --data.")
    if not torch.cuda.is_available():
        print("No GPU found. Training on a CPU takes very long (a Colab T4 GPU needed about 3.6 hours).")

    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    last = save_dir / "last.pt"

    def backup(trainer):
        epoch = trainer.epoch + 1
        if epoch % args.save_every == 0:
            shutil.copy(trainer.best, save_dir / f"best_epoch{epoch}.pt")
            shutil.copy(trainer.last, last)
            print(f"Saved epoch {epoch} to {save_dir}")

    resume = last.exists()
    model = YOLO(str(last) if resume else args.weights)
    model.add_callback("on_model_save", backup)

    if resume:
        print(f"Continuing the interrupted run from {last}")
        model.train(resume=True)
    else:
        model.train(data=str(data), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                    batch=args.batch, project=str(ROOT / "runs"), name="tile_yolo11s")

    best = save_dir / "tile_yolo11s_best.pt"
    shutil.copy(model.trainer.best, best)
    last.unlink(missing_ok=True)          # the run finished, so there is nothing left to continue
    print(f"Best weights: {best}")
    print("Copy that file next to app.py as best.pt to use it in the app.")
    print(YOLO(str(best)).val(data=str(data), split="test", imgsz=args.imgsz).results_dict)


if __name__ == "__main__":
    main()
