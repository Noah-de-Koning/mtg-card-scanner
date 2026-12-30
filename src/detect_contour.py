"""Phase 3, step 3: find the card with classic image processing (OpenCV, no training).

Finds edges and dark areas (most cards have a black border), keeps upright
rectangles with the proportions of a card, and returns the largest one.
Cards held sideways are not found: an artwork box on its side has almost the same
proportions as a card, so only upright shapes are accepted.

Preview it on photos that are NOT in the test set, to tune the settings below:

    uv run python src/detect_contour.py "C:/path/to/all/photos" --list data/unused_easy.txt

Saves the photos with the detected card outlined to data/debug/contour/.
"""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from matching import DATA, load_image, order_corners

# --- settings to tune (on the unused photos only) ---
WORK_SIZE = 1000            # the photo is shrunk to this many pixels on its long side
MIN_AREA = 0.05             # a card covers at least this part of the photo
MAX_AREA = 0.95             # larger is probably the photo's own border
RATIO = (0.64, 0.79)        # short side / long side; a card seen straight on is 0.716
MAX_SKEW = 10               # corners may differ this many degrees from 90
MIN_PARALLEL = 0.85         # opposite sides: the shorter is at least this part of the longer
EDGE_MARGIN = 4             # a shape this close (pixels) to the photo's edge is not a card
CANNY = [(30, 90), (75, 200)]  # edge thresholds: the first pair finds weaker edges
DARK = [35, 50, 65, 80, 100]   # brightness (0-255) below which a pixel counts as black border


def edge_maps(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel = np.ones((3, 3), np.uint8)
    for low, high in CANNY:
        edges = cv2.Canny(blur, low, high)
        # closing joins small gaps in the card's outline, but can also glue the card to
        # the hand or the cards behind it, so try a lightly thickened version too
        yield cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        yield cv2.dilate(edges, np.ones((2, 2), np.uint8))
    yield cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    for level in DARK:
        yield (blur < level).astype(np.uint8) * 255


def four_corners(contour):
    """Simplify a contour to 4 corners, or None if it isn't a 4-sided shape."""
    hull = cv2.convexHull(contour)
    length = cv2.arcLength(hull, True)
    for tolerance in (0.02, 0.03, 0.04, 0.05):
        quad = cv2.approxPolyDP(hull, tolerance * length, True)
        if len(quad) == 4:
            quad = quad.reshape(4, 2).astype(np.float32)
            # the 4 corners must really cover the shape
            return quad if cv2.contourArea(quad) > 0.9 * cv2.contourArea(hull) else None
    return None


def is_card_shape(quad, width, height):
    """True for an upright rectangle with the proportions of a card."""
    p = order_corners(quad)  # the first side is a short side
    sides = [p[(i + 1) % 4] - p[i] for i in range(4)]
    length = [float(np.linalg.norm(s)) for s in sides]
    if min(length) < 1:
        return False
    if abs(sides[0][0]) < abs(sides[0][1]):  # short side runs up and down: lying on its side
        return False
    for i in range(4):
        j = (i + 1) % 4
        if abs(sides[i] @ sides[j]) / (length[i] * length[j]) > np.sin(np.radians(MAX_SKEW)):
            return False
    for i in (0, 1):
        if min(length[i], length[i + 2]) < MIN_PARALLEL * max(length[i], length[i + 2]):
            return False
    if not RATIO[0] <= (length[0] + length[2]) / (length[1] + length[3]) <= RATIO[1]:
        return False
    return bool(p.min() >= EDGE_MARGIN and p[:, 0].max() < width - EDGE_MARGIN
                and p[:, 1].max() < height - EDGE_MARGIN)


def detect(image):
    """Corners of the card in the photo (4 x 2 array), or None if nothing was found."""
    scale = WORK_SIZE / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    best, best_area = None, 0
    for edges in edge_maps(gray):
        for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(cv2.convexHull(contour)) < MIN_AREA * gray.size:
                continue
            quad = four_corners(contour)
            if quad is None:
                continue
            area = cv2.contourArea(quad)
            if best_area < area < MAX_AREA * gray.size and is_card_shape(quad, gray.shape[1], gray.shape[0]):
                best, best_area = quad, area
    return None if best is None else order_corners(best / scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--list", type=Path, help="text file with the file names to use")
    args = ap.parse_args()

    photos = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.list:
        text = args.list.read_text(encoding="utf-8-sig")
        wanted = {n.lower() for n in re.findall(r"[^\\/\r\n,;\t]+\.(?:jpe?g|png)", text, re.I)}
        wanted = {n.strip() for n in wanted}
        photos = [p for p in photos if p.name.lower() in wanted]
    if not photos:
        raise SystemExit("No photos found: check the folder and the list")

    out = DATA / "debug" / "contour"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    found = 0
    for p in photos:
        image = load_image(p)
        quad = detect(image)
        found += quad is not None
        if quad is not None:
            cv2.polylines(image, [quad.astype(np.int32)], True, (255, 0, 0), max(image.shape) // 150)
        scale = 800 / max(image.shape[:2])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        name = f"{'found' if quad is not None else 'MISSED'}_{p.stem}.jpg"
        cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))[1].tofile(out / name)
    print(f"Something found in {found} of {len(photos)} photos. Check in {out} whether it's the right outline.")


if __name__ == "__main__":
    main()