"""Phase 4, step 5: find the card with the trained YOLO-pose model.

Check it on the 75 real validation photos (never the test set) and choose MIN_CONF:

    uv run python src/detect_yolo.py
    uv run python src/detect_yolo.py --weights models/yolo/test_run/weights/best.pt

Add --opencv to score the OpenCV detector on the same photos. Saves the photos with YOLO's
corners (numbers) and the clicked corners (white) to data/debug/yolo/<name>/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from matching import DATA, ROOT, load_image, read_csv

WEIGHTS = ROOT / "models" / "yolo" / "cards" / "weights" / "best.pt"
MIN_CONF = 0.5     # chosen on the validation photos, see LOG.md
WORK_SIZE = 1024   # shrink the photo to the size of the training images first
_models = {}


def shrink(image):
    scale = WORK_SIZE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def predict(image, weights=WEIGHTS, min_conf=0.01, scale=None):
    """`scale` is only given if the image went through shrink() already.
    Returns all detections, best first: confidences (n), boxes (n x 4), corners (n x 4 x 2), in photo pixels."""
    from ultralytics import YOLO
    if weights not in _models:
        if not Path(weights).exists():
            raise SystemExit(f"{weights} not found: run src/train_yolo.py first")
        _models[weights] = YOLO(weights)
    small = image
    if scale is None:
        small, scale = shrink(image)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)  # Ultralytics expects BGR
    r = _models[weights].predict(bgr, imgsz=640, conf=min_conf, verbose=False)[0]
    return (r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy() / scale,
            r.keypoints.xy.cpu().numpy().reshape(-1, 4, 2) / scale)


def largest(conf, corners, min_conf):
    """The target is the largest card. Returns its row number, or None."""
    rows = [i for i in range(len(conf)) if conf[i] >= min_conf]
    return max(rows, key=lambda i: cv2.contourArea(cv2.convexHull(corners[i])), default=None)


def detect(image):
    """Corners of the main card (4 x 2, from its own top-left, clockwise), or None."""
    conf, _, corners = predict(image, min_conf=MIN_CONF)
    i = largest(conf, corners, MIN_CONF)
    return None if i is None else corners[i]


def main():
    from detect_contour import detect as detect_contour
    from evaluate import GOOD_IOU, overlap
    from label_corners import OUTPUT, VAL_PHOTOS, corners_of

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--opencv", action="store_true", help="also score the OpenCV detector (slow)")
    args = ap.parse_args()
    out = DATA / "debug" / "yolo" / args.weights.resolve().parents[1].name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()

    rows = read_csv(OUTPUT["val"])
    truth = [corners_of(r) for r in rows]
    with ThreadPoolExecutor(4) as pool:  # loading the large photos takes the most time
        images = pool.map(lambda r: shrink(load_image(VAL_PHOTOS / r["photo"])), rows)
        found = [predict(small, args.weights, scale=scale) for small, scale in images]

    def score(name, shapes):
        iou = np.array([overlap(s, t) if s is not None else 0.0 for s, t in zip(shapes, truth)])
        hit = [s for s in iou if s > 0]
        print(f"{name:>12} {(iou >= GOOD_IOU).sum():>9} {(iou >= 0.9).sum():>9} {sum(s is None for s in shapes):>9} "
              f"{np.median(hit) if hit else 0:>11.3f}")
        return iou

    print(f"{len(rows)} validation photos")
    print(f"{'':>12} {'found':>9} {'IoU>=0.9':>9} {'nothing':>9} {'median IoU':>11}")
    if args.opencv:
        with ThreadPoolExecutor(4) as pool:
            score("OpenCV", list(pool.map(lambda r: detect_contour(load_image(VAL_PHOTOS / r["photo"])), rows)))
    for conf in (0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        picks = [largest(c, k, conf) for c, _, k in found]
        iou = score(f"YOLO {conf}", [None if i is None else k[i] for i, (_, _, k) in zip(picks, found)])
        if conf == MIN_CONF:
            kept, kept_iou = picks, iou
    # does YOLO also know which end is up?
    near = [np.linalg.norm(k[i] - t, axis=1).mean() < np.linalg.norm(np.roll(k[i], 2, axis=0) - t, axis=1).mean()
            for i, (_, _, k), t, v in zip(kept, found, truth, kept_iou) if v >= GOOD_IOU]
    print(f"Right way up at {MIN_CONF}: {sum(near)} of {len(near)} found cards")

    from make_synthetic import draw, save
    for row, t, i, (_, _, k), v in zip(rows, truth, kept, found, kept_iou):
        image = load_image(VAL_PHOTOS / row["photo"])
        scale = 1000 / max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.polylines(image, [(t * scale).round().astype(int)], True, (255, 255, 255), 2)
        shown = [] if i is None else [k[i] * scale]
        save(out / f"{'ok' if v >= GOOD_IOU else 'WRONG'}_{v:.2f}_{Path(row['photo']).stem}.jpg", draw(image, shown))
    print(f"Photos: {out}")


if __name__ == "__main__":
    main()
