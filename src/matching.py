"""Shared code for the scanner: load images, straighten the card, embed it, search the index.

Used by build_index.py and evaluate.py, so reference images and photos go
through exactly the same model and preprocessing.
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CARD_W, CARD_H = 488, 680  # size of a straightened card (a real card is 63 x 88 mm)

# name -> (timm model, input height, input width). Height and width must be a
# multiple of the patch size (14 or 16). DINOv2 gets a card-shaped input.
MODELS = {
    "dinov2": ("vit_small_patch14_dinov2.lvd142m", 308, 224),
    "clip": ("vit_base_patch16_clip_224.openai", 224, 224),
}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_image(path):
    """RGB array, with the phone's rotation flag applied (same as label_photos.py)."""
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def order_corners(points):
    """Clockwise, starting so that the first side is a short side of the card."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))]
    side = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
    if side[0] + side[2] > side[1] + side[3]:
        pts = np.roll(pts, -1, axis=0)
    return pts


def warp(image, corners):
    """Cut the card out and straighten it. It can still be upside down."""
    target = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
    matrix = cv2.getPerspectiveTransform(order_corners(corners), target)
    return cv2.warpPerspective(image, matrix, (CARD_W, CARD_H), flags=cv2.INTER_AREA)


class Embedder:
    """Turns card images into vectors of length 1, so inner product = cosine similarity."""

    def __init__(self, name, pretrained=True):
        import timm
        model_name, self.h, self.w = MODELS[name]
        torch.manual_seed(0)  # only matters for --random-weights
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0,
                                       img_size=(self.h, self.w)).eval().to(self.device)
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, images):
        x = np.stack([cv2.resize(i, (self.w, self.h), interpolation=cv2.INTER_AREA) for i in images])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
        x = ((x - self.mean) / self.std).to(self.device)
        v = self.model(x).float().cpu().numpy()
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Index:
    """The reference cards: FAISS vectors plus the matching rows of images.csv."""

    def __init__(self, name):
        import faiss
        path = DATA / "index" / f"{name}.faiss"
        if not path.exists():
            raise SystemExit(f"{path} not found: run src/build_index.py --model {name} first")
        # FAISS can't open paths with special characters on Windows, so read the bytes ourselves
        self.index = faiss.deserialize_index(np.fromfile(path, dtype=np.uint8))
        self.rows = read_csv(DATA / "index" / f"{name}.csv")

    def search(self, vectors, k=5):
        """vectors: the same card in different rotations. Returns the k best printings.

        A printing can occur several times (both rotations, front and back), so
        only its best score counts.
        """
        n = min(50, len(self.rows))
        scores, ids = self.index.search(np.ascontiguousarray(vectors, dtype=np.float32), n)
        best = {}
        for score, i in zip(scores.ravel(), ids.ravel()):
            row = self.rows[i]
            key = (row["set"], row["collector_number"])
            if key not in best or score > best[key][0]:
                best[key] = (float(score), row)
        return sorted(best.values(), key=lambda b: -b[0])[:k]