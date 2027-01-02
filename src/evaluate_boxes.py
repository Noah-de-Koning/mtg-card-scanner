"""Phase 4: box scores of the detectors (mAP, precision, recall), separate from the card matching.

    uv run python src/evaluate_boxes.py val     # validation photos
    uv run python src/evaluate_boxes.py test    # test photos: only once, at the end

Only uses photos without an M flag: on the others, a second card that YOLO rightly finds
has no label and would count as a mistake. OpenCV gives no confidence, so it has no mAP.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np
from tqdm import tqdm

import detect_contour
import detect_yolo
from evaluate import EVAL
from label_corners import OUTPUT, corners_of, photo_list
from matching import load_image, read_csv

IOUS = np.linspace(0.5, 0.95, 10)


def box(corners):
    return np.concatenate([corners.min(axis=0), corners.max(axis=0)])


def box_iou(a, b):
    shared = np.prod(np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None))
    return shared / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - shared)


def correct(boxes, truth):
    """Per detection (best first) and IoU limit: right or not. One card can only be found once."""
    result = np.zeros((len(boxes), len(IOUS)), bool)
    for j, limit in enumerate(IOUS):
        for i, b in enumerate(boxes):
            if box_iou(b, truth) >= limit:
                result[i, j] = True
                break
    return result


def scores(photos):
    """photos: [(confidences, correct)], one labelled card per photo."""
    from ultralytics.utils.metrics import ap_per_class
    conf = np.concatenate([c for c, _ in photos])
    right = np.concatenate([r for _, r in photos])
    kept = conf >= detect_yolo.MIN_CONF
    row = {"photos": len(photos), "precision": right[kept, 0].sum() / max(kept.sum(), 1),
           "recall": right[kept, 0].sum() / len(photos), "mAP50": 0.0, "mAP50-95": 0.0}
    if len(conf):
        ap = ap_per_class(right, conf, np.zeros(len(conf)), np.zeros(len(photos)))[5][0]
        row.update({"mAP50": ap[0], "mAP50-95": ap.mean()})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["val", "test"])
    split = ap.parse_args().split

    flags = {r["photo"]: r["multi_card"] == "1" for r in read_csv(OUTPUT[split])}
    clicked = ({r["photo"]: corners_of(r) for r in read_csv(OUTPUT["val"])} if split == "val"
               else {name: corners for name, _, corners in photo_list("test")})
    groups = {"yolo": defaultdict(list), "contour": defaultdict(list)}
    for name, path, _ in tqdm([p for p in photo_list(split) if not flags[p[0]]]):
        image, truth = load_image(path), box(clicked[name])
        conf, boxes, _ = detect_yolo.predict(image, min_conf=0.001)
        quad = detect_contour.detect(image)
        found = [] if quad is None else [box(quad)]
        for group in {"all", name.split("/")[0] if split == "test" else "all"}:
            groups["yolo"][group].append((conf, correct(boxes, truth)))
            groups["contour"][group].append((np.ones(len(found)), correct(found, truth)))

    table = []
    for detector, per_group in groups.items():
        for group in sorted(per_group):
            row = scores(per_group[group])
            if detector == "contour":
                row["mAP50"] = row["mAP50-95"] = "-"
            table.append({"detector": detector, "group": group,
                          **{k: f"{100 * v:.1f}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()}})
    path = EVAL / f"boxes_{split}.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    for row in [dict(zip(table[0], table[0])), *table]:
        print("  ".join(f"{v!s:>10}" for v in row.values()))
    print(f"Precision and recall: box overlap of 50%, YOLO at confidence {detect_yolo.MIN_CONF}. Saved to {path}")


if __name__ == "__main__":
    main()
