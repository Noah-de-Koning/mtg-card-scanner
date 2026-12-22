"""
Phase 1 - Download Scryfall reference data.

Reads Scryfall's `all_cards` bulk file (every printing, every language), keeps the printings from the chosen sets plus their companion sets (Commander, promos, ...), writes metadata CSVs and downloads reference images.

Images: one per English printing (per face for double-faced cards). 
Non-English printings only get an image when no English printing with the same set + collector number exists (e.g. Japanese-only alternate-art cards).

Output (all under data/, which is git-ignored):
  raw/all_cards.jsonl.gz  cached bulk file (~220 MB gzipped JSON Lines, downloaded once)
  sets.csv             the sets that were included
  cards.csv            one row per printing, all languages
  images.csv           one row per downloaded image (reference set for matching)
  images/<set>/<scryfall_id>_<face>.jpg

Usage:
  uv run python src/download_scryfall.py
  uv run python src/download_scryfall.py --extra-sets war neo   # add more sets later
  uv run python src/download_scryfall.py --refresh              # re-download bulk file
"""

import argparse
import csv
import gzip
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

API = "https://api.scryfall.com"
HEADERS = {"User-Agent": "mtg-card-scanner/0.1 (student project)", "Accept": "application/json"}

CORE_SETS = ["tdm", "tla", "hob", "lci", "iko"] # Since these are the sets i have the most cards from
SKIP_SET_TYPES = {"token", "memorabilia", "alchemy", "minigame"}  # not real playable cards
IMAGE_SIZE = "normal"  # 488x680 jpg; "large" is 672x936 if more detail is needed

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
IMG = DATA / "images"


def get_json(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    time.sleep(0.1)  # Scryfall asks for 50-100 ms between API requests
    return r.json()


def resolve_sets(codes):
    # The given sets plus every set whose parent is one of them (commander promos, ...).
    sets = get_json(f"{API}/sets")["data"]
    known = {s["code"] for s in sets}
    unknown = [c for c in codes if c not in known]
    if unknown:
        raise SystemExit(f"Unknown set codes: {unknown}")
    return {
        s["code"]: s
        for s in sets
        if (s["code"] in codes or s.get("parent_set_code") in codes)
        and s["set_type"] not in SKIP_SET_TYPES
        and not s.get("digital")
    }


def download_bulk(refresh):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "all_cards.jsonl.gz"
    if path.exists() and not refresh:
        print(f"Using cached {path.relative_to(ROOT)} (--refresh to re-download)")
        return path
    info = next(b for b in get_json(f"{API}/bulk-data")["data"] if b["type"] == "all_cards")
    tmp = path.with_suffix(".part")
    # Scryfall now only offers bulk data as gzipped JSON Lines (one card object per line)
    with requests.get(info["jsonl_download_uri"], headers=HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = info.get("compressed_size")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="Downloading all_cards") as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(path)
    return path


def collect_cards(bulk, set_codes):
    """Stream the bulk file (too big to load at once) and keep the wanted printings."""
    cards = []
    with gzip.open(bulk, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc="Scanning bulk file", unit=" cards"):
            if not line.strip():
                continue
            c = json.loads(line)
            if c["set"] in set_codes and not c.get("digital"):
                cards.append(c)
    return cards


def image_urls(card):
    """One URL per face (double-faced cards have no top-level image_uris)."""
    if "image_uris" in card:
        return [card["image_uris"][IMAGE_SIZE]]
    return [f["image_uris"][IMAGE_SIZE] for f in card.get("card_faces", []) if "image_uris" in f]


def first_face(card, key):
    if card.get(key):
        return card[key]
    faces = card.get("card_faces") or [{}]
    return faces[0].get(key, "")


def fetch(url, dest):
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=30)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return True
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return False


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-sets", nargs="*", default=[], help="extra set codes, e.g. war neo")
    ap.add_argument("--refresh", action="store_true", help="re-download the bulk file")
    ap.add_argument("--workers", type=int, default=4, help="parallel image downloads")
    args = ap.parse_args()

    codes = CORE_SETS + [c.lower() for c in args.extra_sets]
    sets = resolve_sets(codes)
    print(f"{len(sets)} sets: {', '.join(sorted(sets))}")

    cards = collect_cards(download_bulk(args.refresh), set(sets))
    en_keys = {(c["set"], c["collector_number"]) for c in cards if c["lang"] == "en"}

    card_rows, image_rows, jobs = [], [], []
    for c in cards:
        needs_image = c.get("image_status") != "missing" and (
            c["lang"] == "en" or (c["set"], c["collector_number"]) not in en_keys
        )
        paths = []
        if needs_image:
            for face, url in enumerate(image_urls(c)):
                dest = IMG / c["set"] / f"{c['id']}_{face}.jpg"
                rel = dest.relative_to(DATA).as_posix()
                paths.append(rel)
                jobs.append((url, dest))
                image_rows.append({
                    "image_path": rel, "scryfall_id": c["id"], "face": face, "name": c["name"],
                    "set": c["set"], "collector_number": c["collector_number"], "lang": c["lang"],
                })
        card_rows.append({
            "scryfall_id": c["id"],
            "oracle_id": first_face(c, "oracle_id"),  # An ID shared by all printings of the same card
            "name": c["name"],
            "printed_name": first_face(c, "printed_name"),
            "lang": c["lang"],
            "set": c["set"],
            "set_name": c["set_name"],
            "collector_number": c["collector_number"],
            "rarity": c.get("rarity", ""),
            "layout": c.get("layout", ""),
            "frame": c.get("frame", ""),
            "border_color": c.get("border_color", ""),
            "full_art": c.get("full_art", False),
            "promo": c.get("promo", False),
            "image_status": c.get("image_status", ""),
            "image_paths": paths,  # joined after downloading, without failed images
        })
    if not card_rows:
        raise SystemExit("No printings found for these sets - check the set codes and the bulk file.")


    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, url, dest): dest for url, dest in jobs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Images"):
            if not fut.result():
                failed.append(futures[fut])
    failed_set = {p.relative_to(DATA).as_posix() for p in failed}
    image_rows = [r for r in image_rows if r["image_path"] not in failed_set]
    for r in card_rows:  # only list images that actually exist
        r["image_paths"] = ";".join(p for p in r["image_paths"] if p not in failed_set)

    write_csv(DATA / "sets.csv", ["code", "name", "set_type", "parent_set_code", "released_at", "card_count"],
              [{k: s.get(k, "") for k in ["code", "name", "set_type", "parent_set_code", "released_at", "card_count"]}
               for s in sorted(sets.values(), key=lambda s: s["code"])])
    write_csv(DATA / "cards.csv", list(card_rows[0]), card_rows)
    write_csv(DATA / "images.csv",
              ["image_path", "scryfall_id", "face", "name", "set", "collector_number", "lang"], image_rows)
    
    langs = Counter(r["lang"] for r in card_rows)
    print(f"\nPrintings: {len(card_rows)} ({', '.join(f'{k} {v}' for k, v in langs.most_common())})")
    print(f"Reference images: {len(image_rows)}  |  failed downloads: {len(failed)}")
    for p in failed[:10]:
        print("  failed:", p.relative_to(ROOT))


if __name__ == "__main__":
    main()