"""Phase 4, step 3: make training images for the card detector by pasting Scryfall cards on photos.

    uv run python src/make_synthetic.py --preview 30    # only 30 images with the corners drawn on them
    uv run python src/make_synthetic.py                 # 3,000 training + 300 validation images

Labels are in YOLO-pose format: box + 4 corners, starting at the card's own top-left, clockwise.
Cards in test/labels.csv are left out, in every printing. Training and validation images
use different cards and different backgrounds. The same --seed gives the same images.
"""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from matching import CARD_H, CARD_W, DATA, ROOT, load_image, order_corners, read_csv

BACKGROUNDS = DATA / "backgrounds"
OUT = DATA / "synthetic"
PREVIEW = DATA / "debug" / "synthetic"

# --- settings ---
W, H = 768, 1024            # portrait, like the phone photos; YOLO shrinks it to 640 high
VAL_PART = 10               # 1 in 10 cards and backgrounds is kept for validation images
# how often each kind of background is used
SOURCES = {"own/paper": 0.3, "own/surface": 0.2, "coco": 0.5}
P_EMPTY = 0.08              # no card at all: teaches YOLO what is not a card
P_OTHERS = 0.45             # other loose cards around the main card
P_STACK = 0.5               # main card lies on a stack
P_FINGERS = 0.3             # drawn fingers over the edge of the main card
P_SLEEVE, P_FOIL, P_GLARE = 0.25, 0.2, 0.4
P_ANY_ANGLE = 0.3           # turned any way round; otherwise at most 20 degrees from upright
MAIN_HEIGHT = (0.32, 0.85)  # height of the main card / height of the image
MAX_TILT = 35               # degrees the card leans away from the camera
MIN_VISIBLE = 0.9           # a card covered more than this by other cards gets no label
CORNER_RADIUS = 23          # pixels, on a 488 x 680 card (about 3 mm)


def card_list():
    """(training images, validation images), without any card of the test set."""
    cards = {c["scryfall_id"]: c for c in read_csv(DATA / "cards.csv")}
    test = read_csv(ROOT / "test" / "labels.csv")
    names = {part for r in test for part in r["name"].split(" // ")}
    oracles = {cards[r["scryfall_id"]]["oracle_id"] for r in test}
    by_card = {}
    for r in read_csv(DATA / "images.csv"):
        card = cards[r["scryfall_id"]]
        # the id also catches names written differently, like "Mountain // Mountain"
        if card["oracle_id"] in oracles or names & set(r["name"].split(" // ")):
            continue
        if card["layout"] in ("planar", "split"):  # printed sideways: "top" would be unclear
            continue
        by_card.setdefault(card["oracle_id"], []).append(str(DATA / r["image_path"]))
    return split([by_card[k] for k in sorted(by_card)])


def split(items):
    items = list(items)
    random.Random(0).shuffle(items)
    cut = max(1, len(items) // VAL_PART) if len(items) > 1 else 0
    return items[cut:], items[:cut]


def background_list():
    """{source: (training, validation)}"""
    found = {}
    for source in SOURCES:
        files = sorted(str(p) for p in (BACKGROUNDS / source).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if files:
            found[source] = split(files)
    if not found:
        raise SystemExit(f"No photos in {BACKGROUNDS}")
    return found


# --- building blocks; images are RGB float32, 0-255 ---

def background(rng, path):
    img = load_image(path)
    h, w = img.shape[:2]
    scale = max(W / w, H / h) * rng.uniform(1, 1.6)
    img = cv2.resize(img, (max(W, round(w * scale)), max(H, round(h * scale))),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    y, x = rng.integers(0, img.shape[0] - H + 1), rng.integers(0, img.shape[1] - W + 1)
    return img[y:y + H, x:x + W].astype(np.float32)


def rounded_mask(margin=0):
    """Card shape with round corners, on a canvas with `margin` pixels around the card."""
    mask = np.zeros((CARD_H + 2 * margin, CARD_W + 2 * margin), np.uint8)
    r, x2, y2 = CORNER_RADIUS, mask.shape[1] - 1, mask.shape[0] - 1
    cv2.rectangle(mask, (r, 0), (x2 - r, y2), 255, -1)
    cv2.rectangle(mask, (0, r), (x2, y2 - r), 255, -1)
    for cx in (r, x2 - r):
        for cy in (r, y2 - r):
            cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask.astype(np.float32) / 255


def card_matrix(rng, height, centre, angle):
    """Perspective matrix from card pixels to image pixels: turn, lean away from the camera, project."""
    tilt_x, tilt_y = np.radians(rng.uniform(-MAX_TILT, MAX_TILT, 2) * rng.random())
    a = np.radians(angle)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(tilt_x), -np.sin(tilt_x)], [0, np.sin(tilt_x), np.cos(tilt_x)]])
    ry = np.array([[np.cos(tilt_y), 0, np.sin(tilt_y)], [0, 1, 0], [-np.sin(tilt_y), 0, np.cos(tilt_y)]])
    rot = rx @ ry @ rz
    s, distance = height / CARD_H, 2.5 * H
    to_plane = np.array([[s, 0, -s * CARD_W / 2], [0, s, -s * CARD_H / 2], [0, 0, 1]])
    flat = np.column_stack([rot[:, 0], rot[:, 1], [0, 0, distance]])
    camera = np.array([[distance, 0, centre[0]], [0, distance, centre[1]], [0, 0, 1]])
    return camera @ flat @ to_plane


def project(matrix, points):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def corners_of(matrix):
    return project(matrix, [[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])


def paste(scene, texture, alpha, matrix):
    """Blend a flat texture into the scene. Returns where it landed (0-1 mask)."""
    # shrink first, otherwise the small text turns into noise
    p = corners_of(matrix)
    factor = min(1.0, 1.2 * np.linalg.norm(p[1] - p[2]) / CARD_H)
    if factor < 0.9:
        h, w = alpha.shape
        size = (max(1, round(w * factor)), max(1, round(h * factor)))
        texture = cv2.resize(texture, size, interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        matrix = matrix @ np.diag([w / size[0], h / size[1], 1])
    mask = cv2.warpPerspective(alpha, matrix, (W, H), flags=cv2.INTER_LINEAR)
    layer = cv2.warpPerspective(texture, matrix, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    scene[:] = scene * (1 - mask[..., None]) + layer * mask[..., None]
    return mask


def shadow(rng, scene, mask):
    size = H // 50 * 2 + 1
    move = np.float32([[1, 0, rng.uniform(-12, 12)], [0, 1, rng.uniform(0, 14)]])
    soft = cv2.GaussianBlur(cv2.warpAffine(mask, move, (W, H)), (size, size), 0)
    scene *= 1 - rng.uniform(0.2, 0.6) * soft[..., None]


def gradient(rng, h, w):
    """Smooth ramp from 0 to 1 in a random direction."""
    a = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(a) * np.linspace(-1, 1, w)[None] + np.sin(a) * np.linspace(-1, 1, h)[:, None]
    return ((ramp - ramp.min()) / np.ptp(ramp)).astype(np.float32)


def card_surface(rng, path, effects=True):
    """The card as photographed: duller than the scan, maybe foil, glare or a sleeve."""
    img = cv2.resize(load_image(path), (CARD_W, CARD_H)).astype(np.float32)
    img = img * rng.uniform(0.6, 1.0) + rng.uniform(0, 30)
    margin = 0
    if effects and rng.random() < P_FOIL:
        hue = ((gradient(rng, CARD_H, CARD_W) * rng.uniform(1, 4) + rng.random()) % 1 * 179).astype(np.uint8)
        full = np.full_like(hue, 255)
        rainbow = cv2.cvtColor(np.dstack([hue, full, full]), cv2.COLOR_HSV2RGB).astype(np.float32)
        img += rainbow * rng.uniform(0.1, 0.35) * gradient(rng, CARD_H, CARD_W)[..., None]
    if effects and rng.random() < P_SLEEVE:
        margin = int(rng.integers(8, 20))
        edge = rng.uniform(20, 200, 3) if rng.random() < 0.5 else np.full(3, rng.uniform(10, 60))
        img = cv2.copyMakeBorder(img, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=edge.tolist())
        img += rng.uniform(0, 35)
    if effects and rng.random() < P_GLARE:
        h, w = img.shape[:2]
        spot = np.zeros((h, w), np.float32)
        for _ in range(rng.integers(1, 4)):
            centre = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            axes = (int(rng.integers(20, 200)), int(rng.integers(20, 320)))
            cv2.ellipse(spot, centre, axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.3, 1)), -1)
        spot = cv2.GaussianBlur(spot, (0, 0), float(rng.uniform(8, 50)))[..., None]
        img = img * (1 - spot) + 250 * spot
    return np.clip(img, 0, 255), rounded_mask(margin), np.array([[1, 0, -margin], [0, 1, -margin], [0, 0, 1.0]])


def fingers(rng, scene, matrix):
    """Simple skin-coloured fingers that reach over an edge of the card."""
    skin = np.array([rng.uniform(120, 235), 0, 0])
    skin[1:] = skin[0] * np.array([rng.uniform(0.66, 0.8), rng.uniform(0.5, 0.68)])
    side = rng.choice([0, 1, 1, 1, 2, 3, 3, 3])  # mostly the long sides
    for _ in range(rng.integers(1, 5)):
        t, reach, width = rng.uniform(0.05, 0.95), rng.uniform(25, 150), rng.uniform(32, 52)
        slant = rng.uniform(-120, 120)
        if side in (1, 3):
            inner, y = (CARD_W - reach if side == 1 else reach), t * CARD_H
            tip, base = (inner, y), (CARD_W + 700 if side == 1 else -700, y + slant)
        else:
            inner, x = (CARD_H - reach if side == 2 else reach), t * CARD_W
            tip, base = (x, inner), (x + slant, CARD_H + 700 if side == 2 else -700)
        (x1, y1), (x2, y2) = project(matrix, [tip, base])
        thick = max(6, int(2 * width * np.linalg.norm(np.diff(corners_of(matrix)[:2], axis=0)) / CARD_W))
        mask = np.zeros((H, W), np.uint8)
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thick, cv2.LINE_AA)
        # darker towards the sides, so the finger looks round
        depth = np.clip(cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 3) / (thick / 2), 0, 1)
        shade = (0.55 + 0.45 * np.sqrt(depth))[..., None] * skin.astype(np.float32)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (3, 3), 0)[..., None]
        scene[:] = scene * (1 - soft) + shade * soft


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def four_sides(points):
    """Smallest-growing 4-sided shape around the points: drop one side at a time and
    extend its neighbours until they meet. This rebuilds a corner that is covered."""
    poly = cv2.approxPolyDP(cv2.convexHull(points), 2, True).reshape(-1, 2).astype(np.float64)
    while len(poly) > 4:
        best = None
        for i in range(len(poly)):
            a, b, c, d = (poly[(i + j) % len(poly)] for j in (-1, 0, 1, 2))  # drop side b-c
            turn = cross(b - a, c - d)
            if abs(turn) < 1e-9:
                continue
            t, u = cross(c - b, c - d) / turn, cross(b - a, b - c) / turn
            corner = b + t * (b - a)
            extra = abs(cross(c - b, corner - b)) / 2
            if t > 0 and u > 0 and (best is None or extra < best[0]):
                best = (extra, i, corner)
        if best is None:
            break
        _, i, corner = best
        poly[i] = corner
        poly = np.delete(poly, (i + 1) % len(poly), axis=0)
    return poly.astype(np.float32)


@lru_cache(maxsize=32)
def sleeve_photo(path):
    """Photo of a hand holding a blue sleeve: (image, where it is blue 0-1, the sleeve's 4 corners)."""
    img = load_image(path)
    scale = 1.5 * H / img.shape[0]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    blue, other = img[..., 2], img[..., :2].max(axis=2)
    alpha = np.clip((blue - 1.15 * other) / (0.2 * blue + 1), 0, 1)
    solid = cv2.morphologyEx((alpha > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    _, parts, stats, _ = cv2.connectedComponentsWithStats(solid)
    sleeve = (parts == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    outline = np.vstack(cv2.findContours(sleeve, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    # smallest 4-sided shape around the blue: also gives a corner that is behind a finger
    quad = order_corners(four_sides(outline))
    if quad[0][1] + quad[1][1] > quad[2][1] + quad[3][1]:
        quad = np.roll(quad, 2, axis=0)  # start at the top of the photo
    alpha *= cv2.dilate(sleeve, np.ones((9, 9), np.uint8))
    near = cv2.dilate(sleeve, np.ones((15, 15), np.uint8))[..., None]
    grey = np.dstack([img[..., :2], np.minimum(blue, other)])  # no blue glow on the fingers
    return np.where(near * (alpha[..., None] < 1), grey, img).astype(np.float32), alpha, quad


def hand_scene(rng, photo, card):
    """Replace the blue sleeve in a real photo by a card. Real fingers stay in front of it."""
    img, alpha, quad = sleeve_photo(photo)
    h, w = alpha.shape
    if rng.random() < 0.5:  # the other hand; the card is pasted later, so it isn't mirrored
        img, alpha = img[:, ::-1], alpha[:, ::-1]
        quad = (np.float32([w - 1, 0]) + quad * [-1, 1])[[1, 0, 3, 2]].astype(np.float32)
    if rng.random() < 0.15:
        quad = np.roll(quad, 2, axis=0)  # card upside down in the hand

    # turn, zoom and move the photo, with the card completely in the frame
    centre = quad.mean(axis=0)
    for _ in range(50):
        move = cv2.getRotationMatrix2D(centre.tolist(), float(rng.uniform(-15, 15)), float(rng.uniform(0.7, 1.15)))
        move[:, 2] += rng.uniform([0.3 * W, 0.3 * H], [0.7 * W, 0.7 * H]) - centre
        corners = (quad @ move[:, :2].T + move[:, 2]).astype(np.float32)
        frame = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        back = (frame - move[:, 2]) @ np.linalg.inv(move[:, :2]).T
        inside = back.min() > -0.04 * w and back[:, 0].max() < 1.04 * w and back[:, 1].max() < 1.04 * h
        if inside and in_frame(corners, 5):
            break
    else:
        move = np.float32([[W / w, 0, 0], [0, H / h, 0]])
        corners = (quad * [W / w, H / h]).astype(np.float32)
    shrink = {"flags": cv2.INTER_LINEAR, "borderMode": cv2.BORDER_REFLECT}
    scene = cv2.warpAffine(img, move, (W, H), **shrink)
    alpha = cv2.warpAffine(alpha.astype(np.float32), move, (W, H))

    # the sleeve's own light and shadow, to put back on the card
    light = scene.max(axis=2)
    typical = np.median(light[alpha > 0.9])
    light = cv2.GaussianBlur(np.where(alpha > 0.9, light, typical).astype(np.float32), (0, 0), 5) / typical
    layer = np.full_like(scene, rng.uniform(8, 45))  # shows at the round corners
    texture, shape, shift = card_surface(rng, card)
    th, tw = shape.shape  # a sleeve edge, if there is one, falls inside the blue area as well
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), corners)
    paste(layer, texture, shape, matrix)
    layer = np.clip(layer * np.clip(light, 0.4, 1.6)[..., None] * rng.uniform(0.8, 1.1), 0, 255)
    scene = scene * (1 - alpha[..., None]) + layer * alpha[..., None]
    return scene, corners_of(matrix @ np.linalg.inv(shift))


def camera(rng, scene):
    """Light, blur, noise and JPEG: the same for the whole photo."""
    light = rng.uniform(0.45, 1.15) * (1 - rng.uniform(0, 0.5) * gradient(rng, H, W))
    scene = scene * light[..., None] * rng.uniform(0.88, 1.12, 3).astype(np.float32)
    if rng.random() < 0.5:
        scene = cv2.GaussianBlur(scene, (0, 0), float(rng.uniform(0.4, 2.2)))
    elif rng.random() < 0.3:  # the hand moved
        n = int(rng.integers(3, 12))
        kernel = np.zeros((n, n), np.float32)
        kernel[n // 2] = 1
        kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), float(rng.uniform(0, 180)), 1), (n, n))
        scene = cv2.filter2D(scene, -1, kernel / max(kernel.sum(), 1e-6))
    scene = scene + rng.normal(0, rng.uniform(0, 8), scene.shape).astype(np.float32)
    return np.clip(scene, 0, 255).astype(np.uint8)


def in_frame(corners, margin=0):
    return bool(corners.min() >= margin and corners[:, 0].max() < W - margin and corners[:, 1].max() < H - margin)


def make_scene(rng, cards, backgrounds):
    """Returns (image, list of 4 x 2 corner arrays of the labelled cards)."""
    def pick_card():
        return str(rng.choice(cards[rng.integers(len(cards))]))

    sources = [s for s in backgrounds if backgrounds[s]]
    weights = np.array([SOURCES[s] for s in sources])
    source = str(rng.choice(sources, p=weights / weights.sum()))
    files = backgrounds[source]
    if source == "own/paper":
        scene, corners = hand_scene(rng, files[rng.integers(len(files))], pick_card())
        return camera(rng, scene), [corners]
    scene = background(rng, files[rng.integers(len(files))])
    placed = []  # [corners, mask, pixels still visible]

    def add(path, matrix, label, effects=True):
        texture, alpha, shift = card_surface(rng, path, effects)
        full = matrix @ shift
        probe = cv2.warpPerspective(alpha, full, (W, H))
        shadow(rng, scene, probe)
        mask = paste(scene, texture, alpha, full) > 0.5
        for other in placed:
            other[2] &= ~mask
        if label:
            placed.append([corners_of(matrix), mask, mask.copy()])

    if rng.random() >= P_EMPTY:
        height = H * rng.uniform(*MAIN_HEIGHT)
        if rng.random() < P_OTHERS:
            size = height * rng.uniform(0.35, 0.95)  # further away than the main card
            for _ in range(rng.integers(1, 6)):
                add(pick_card(), card_matrix(rng, size, rng.uniform([0, 0], [W, H]), rng.uniform(0, 360)), True)
        angle = rng.uniform(0, 360) if rng.random() < P_ANY_ANGLE else rng.uniform(-20, 20)
        for _ in range(50):  # the main card must be completely in the photo
            matrix = card_matrix(rng, height, rng.uniform([0.2 * W, 0.2 * H], [0.8 * W, 0.8 * H]), angle)
            if in_frame(corners_of(matrix), 5):
                break
            height *= 0.97
        if rng.random() < P_STACK:
            drift = rng.uniform(-5, 5, 2)
            n = int(rng.integers(1, 9))
            for i in range(n, 0, -1):  # cards peeking out below the main card: no label
                turn = cv2.getRotationMatrix2D((CARD_W / 2, CARD_H / 2), float(rng.normal(0, 1.8)), 1)
                turn[:, 2] += drift * i + rng.normal(0, 5, 2)
                add(pick_card(), matrix @ np.vstack([turn, [0, 0, 1]]), False, effects=False)
        add(pick_card(), matrix, True)
        if rng.random() < P_FINGERS:
            fingers(rng, scene, matrix)
    labels = [c for c, mask, visible in placed if in_frame(c) and visible.sum() >= MIN_VISIBLE * mask.sum()]
    return camera(rng, scene), labels


def label_lines(labels):
    lines = []
    for corners in labels:
        p = corners / [W, H]
        low, high = p.min(axis=0), p.max(axis=0)
        values = [*(low + high) / 2, *(high - low), *p.ravel()]
        lines.append("0 " + " ".join(f"{v:.6f}" for v in values))
    return "\n".join(lines)


def draw(image, labels):
    """Corner numbers in yellow, green line = top of the card."""
    image = image.copy()
    for corners in labels:
        pts = corners.round().astype(int)
        cv2.polylines(image, [pts], True, (255, 0, 0), 3)
        cv2.line(image, tuple(map(int, pts[0])), tuple(map(int, pts[1])), (0, 255, 0), 6)
        for i, (x, y) in enumerate(pts):
            cv2.putText(image, str(i + 1), (int(x) - 12, int(y) + 12), 0, 1.3, (0, 0, 0), 8)
            cv2.putText(image, str(i + 1), (int(x) - 12, int(y) + 12), 0, 1.3, (255, 255, 0), 3)
    return image


def save(path, image):
    cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(path)


def work(job, seed, cards, backgrounds, preview):
    part, i = job
    cv2.setNumThreads(1)
    k = part == "val"
    image, labels = make_scene(np.random.default_rng([seed, k, i]), cards[k], {s: b[k] for s, b in backgrounds.items()})
    if preview:
        save(PREVIEW / f"{i:03}.jpg", draw(image, labels))
    else:
        save(OUT / "images" / part / f"{i:05}.jpg", image)
        (OUT / "labels" / part / f"{i:05}.txt").write_text(label_lines(labels))
    return len(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--preview", type=int, default=0, help="only make this many images, with corners drawn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    cards, backgrounds = card_list(), background_list()
    print(f"Cards: {len(cards[0])} training, {len(cards[1])} validation (test cards left out)")
    for source, (train, val) in backgrounds.items():
        print(f"Backgrounds {source}: {len(train)} training, {len(val)} validation")
    folders = [PREVIEW] if args.preview else [OUT / kind / part for kind in ("images", "labels") for part in ("train", "val")]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        for old in [*folder.glob("*.jpg"), *folder.glob("*.txt")]:
            old.unlink()
    jobs = [("train", i) for i in range(args.preview or args.train)] + [("val", i) for i in range(0 if args.preview else args.val)]
    job = partial(work, seed=args.seed, cards=cards, backgrounds=backgrounds, preview=bool(args.preview))
    with ProcessPoolExecutor(args.workers) as pool:
        counts = list(tqdm(pool.map(job, jobs, chunksize=4), total=len(jobs)))
    print(f"{len(counts)} images, {sum(counts)} labelled cards, {counts.count(0)} without a card")
    if args.preview:
        print(f"Look at them in {PREVIEW}")
        return
    (OUT / "cards.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n"
        "kpt_shape: [4, 2]  # the card's own top-left, top-right, bottom-right, bottom-left\n"
        "names:\n  0: card\n", encoding="utf-8")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
