"""Phase 4, step 4: train YOLO-pose to find a card and its 4 corners, on synthetic images only.

    uv run python src/train_yolo.py --test-run    # 500 images, 5 epochs: does everything work?
    uv run python src/train_yolo.py               # the full training

Saves the model and the training curves in models/yolo/<name>/.
"""
import argparse

from ultralytics import YOLO

from matching import DATA, ROOT

WEIGHTS = ROOT / "models" / "yolo26n-pose.pt"  # pretrained on people; downloaded the first time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cards")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16, help="use 8 if the GPU runs out of memory")
    ap.add_argument("--test-run", action="store_true")
    args = ap.parse_args()

    YOLO(WEIGHTS).train(
        data=DATA / "synthetic" / "cards.yaml",
        project=str(ROOT / "models" / "yolo"),
        name="test_run" if args.test_run else args.name,
        exist_ok=args.test_run,
        epochs=5 if args.test_run else args.epochs,
        fraction=500 / 3000 if args.test_run else 1.0,
        patience=10, imgsz=640, batch=args.batch, workers=4, seed=0,
        # Mirrored cards don't exist. The generator already varies size and position; doing it
        # again here (or combining photos: mosaic) cuts cards off, which makes their corners wrong.
        fliplr=0.0, mosaic=0.0, scale=0.0, translate=0.0,
    )


if __name__ == "__main__":  # needed on Windows
    main()
