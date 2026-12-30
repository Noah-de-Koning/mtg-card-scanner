"""Phase 3, step 1: embed every Scryfall reference image and store them in a FAISS index.

    uv run python src/build_index.py                 # DINOv2
    uv run python src/build_index.py --model clip    # optional comparison

Writes data/index/<model>.faiss (vectors) and data/index/<model>.csv (which card
each vector is). Run it again whenever the reference images change.
"""
import argparse
import csv

import faiss
import numpy as np
from tqdm import tqdm

from matching import DATA, MODELS, Embedder, load_image, read_csv

BATCH = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="dinov2")
    ap.add_argument("--random-weights", action="store_true", help="only for testing the code")
    args = ap.parse_args()

    rows = read_csv(DATA / "images.csv")
    embed = Embedder(args.model, pretrained=not args.random_weights)
    print(f"{len(rows)} reference images, model {args.model} on {embed.device}")

    vectors = []
    for i in tqdm(range(0, len(rows), BATCH)):
        vectors.append(embed([load_image(DATA / r["image_path"]) for r in rows[i:i + BATCH]]))
    vectors = np.concatenate(vectors).astype(np.float32)

    # "Flat" = compare with every card. Exact, and fast enough for this many images.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    out = DATA / "index"
    out.mkdir(exist_ok=True)
    faiss.serialize_index(index).tofile(out / f"{args.model}.faiss")
    with open(out / f"{args.model}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {index.ntotal} vectors of length {vectors.shape[1]} to {out}")


if __name__ == "__main__":
    main()