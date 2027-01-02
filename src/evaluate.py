"""Phase 3 and 4: score the scanner on the test set.

    uv run python src/evaluate.py --corners labels     # corners you clicked: tests the matching only
    uv run python src/evaluate.py --corners contour    # OpenCV finds the card: the full baseline
    uv run python src/evaluate.py --corners yolo       # the trained YOLO model finds the card (Phase 4)

Two scores, each as top-1 (best match is right) and top-5 (right one is in the best 5):
  card      right card, any printing      -> all photos
  printing  right set + collector number  -> only photos of cards with 2+ printings
Language is not scored yet, that is up to the OCR step.

Adds a line per condition to eval/results.csv and saves every photo's result in
eval/<run>.csv. Wrong matches are shown in data/debug/<run>/: photo | match | right card.
"""
import argparse
import csv
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
from tqdm import tqdm

import detect_contour
import detect_yolo
from matching import CARD_H, CARD_W, DATA, MODELS, ROOT, Embedder, Index, load_image, order_corners, read_csv, warp

PHOTOS = ROOT / "test" / "photos"
EVAL = ROOT / "eval"
GOOD_IOU = 0.8  # a detected card counts as found from this overlap with the clicked corners


def overlap(a, b):
    """IoU of two 4-corner shapes: shared area / total area."""
    a, b = order_corners(a), order_corners(b)
    shared = cv2.intersectConvexConvex(a, b)[0]
    return shared / (cv2.contourArea(a) + cv2.contourArea(b) - shared)


def save_mistake(path, crop, match, right):
    tiles = [crop if crop is not None else np.zeros((CARD_H, CARD_W, 3), np.uint8)]
    for row in (match, right):
        tile = load_image(DATA / row["image_path"]) if row else np.zeros((CARD_H, CARD_W, 3), np.uint8)
        tiles.append(cv2.resize(tile, (CARD_W, CARD_H)))
    cv2.imencode(".jpg", cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))[1].tofile(path)


def percent(rows, column):
    return f"{100 * sum(r[column] for r in rows) / len(rows):.1f}" if rows else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="dinov2")
    ap.add_argument("--corners", choices=["labels", "contour", "yolo"], default="labels")
    ap.add_argument("--random-weights", action="store_true", help="only for testing the code")
    args = ap.parse_args()
    run = f"{args.model}_{args.corners}"
    detect = {"contour": detect_contour.detect, "yolo": detect_yolo.detect}.get(args.corners)

    labels = read_csv(ROOT / "test" / "labels.csv")
    cards = {c["scryfall_id"]: c for c in read_csv(DATA / "cards.csv")}
    printings = defaultdict(set)
    for c in cards.values():
        printings[c["oracle_id"]].add((c["set"], c["collector_number"]))
    index = Index(args.model)
    reference = {}
    for r in index.rows:
        reference.setdefault((r["set"], r["collector_number"]), r)
    missing = [r["photo"] for r in labels if (r["set"], r["collector_number"]) not in reference]
    if missing:
        print(f"WARNING: {len(missing)} photos can never match, their card has no reference image: {missing}")

    embed = Embedder(args.model, pretrained=not args.random_weights)
    debug = DATA / "debug" / run
    debug.mkdir(parents=True, exist_ok=True)
    for old in debug.glob("*.jpg"):
        old.unlink()

    results = []
    for lab in tqdm(labels):
        image = load_image(PHOTOS / lab["photo"])
        if image.shape[:2] != (int(lab["height"]), int(lab["width"])):
            raise SystemExit(f"{lab['photo']}: size differs from labels.csv, so the corners don't fit")
        clicked = np.float32([[lab[f"x{i}"], lab[f"y{i}"]] for i in range(1, 5)])
        corners = clicked if args.corners == "labels" else detect(image)

        crop, top = None, []
        if corners is not None:
            crop = warp(image, corners)
            # the short side is on top, but the card can be upside down: try both
            top = index.search(embed([crop, np.ascontiguousarray(crop[::-1, ::-1])]))

        right = (lab["set"], lab["collector_number"])
        oracle = cards[lab["scryfall_id"]]["oracle_id"]
        same_card = [cards[row["scryfall_id"]]["oracle_id"] == oracle for _, row in top]
        same_printing = [(row["set"], row["collector_number"]) == right for _, row in top]
        match = top[0][1] if top else None
        iou = overlap(corners, clicked) if corners is not None else 0.0
        results.append({
            "photo": lab["photo"], "condition": lab["condition"], "name": lab["name"],
            "set": lab["set"], "collector_number": lab["collector_number"], "lang": lab["lang"],
            "multi_printing": int(len(printings[oracle]) > 1),
            "iou": f"{iou:.3f}", "card_found": int(iou >= GOOD_IOU),
            "match": f"{match['name']} ({match['set']} {match['collector_number']})" if match else "",
            "score": f"{top[0][0]:.3f}" if top else "",
            "card_top1": int(any(same_card[:1])), "card_top5": int(any(same_card)),
            "printing_top1": int(any(same_printing[:1])), "printing_top5": int(any(same_printing)),
        })
        last = results[-1]
        if not last["card_top1"] or (last["multi_printing"] and not last["printing_top1"]):
            kind = "printing" if last["card_top1"] else "card"
            save_mistake(debug / f"{kind}_{lab['photo'].replace('/', '_').rsplit('.', 1)[0]}.jpg", crop, match, reference.get(right))

    EVAL.mkdir(exist_ok=True)
    with open(EVAL / f"{run}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(results[0]))
        w.writeheader()
        w.writerows(results)

    groups = [("all", results)]
    for column in ("condition", "lang"):
        for value in sorted({r[column] for r in results}):
            groups.append((value, [r for r in results if r[column] == value]))
    table = []
    for name, rows in groups:
        multi = [r for r in rows if r["multi_printing"]]
        table.append({"date": f"{datetime.now():%Y-%m-%d %H:%M}", "run": run, "group": name,
                      "photos": len(rows), "card_found": percent(rows, "card_found"),
                      "card_top1": percent(rows, "card_top1"), "card_top5": percent(rows, "card_top5"),
                      "photos_2plus": len(multi),
                      "printing_top1": percent(multi, "printing_top1"),
                      "printing_top5": percent(multi, "printing_top5")})
    path = EVAL / "results.csv"
    new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        if new:
            w.writeheader()
        w.writerows(table)

    print(f"\n{run} (percentages)")
    columns = [c for c in table[0] if c not in ("date", "run")]
    for row in [dict(zip(columns, columns)), *table]:
        print("  ".join(f"{row[c]!s:>13}" for c in columns))
    print(f"\nPer photo: eval/{run}.csv   Mistakes: {debug}")


if __name__ == "__main__":
    main()