"""Label own card photos with their exact printing and card corners.

Photos go in test/photos/<condition>/ (easy, sleeved, foil, hard); the folder
name becomes the condition. Labels are written to test/labels.csv after every
photo, so you can stop and resume at any time.

    uv run python src/label_photos.py            # label the unlabelled photos
    uv run python src/label_photos.py --check    # counts and sanity checks

Per photo: click the 4 card corners, type "set number [lang]" and press Enter
to look the card up, compare, press Enter again to save.
Only a number reuses the previous set; the language defaults to English.
"""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PHOTOS = ROOT / "test" / "photos"
LABELS = ROOT / "test" / "labels.csv"
EXTS = {".jpg", ".jpeg", ".png"}
CORNERS = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]
FIELDS = ["photo", "condition", "scryfall_id", "name", "set", "collector_number", "lang",
          "width", "height", *CORNERS]
# language codes as printed on the card -> Scryfall codes
LANGS = {"sp": "es", "jp": "ja", "cs": "zhs", "ct": "zht", "kr": "ko"}


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_labels(rows):
    tmp = LABELS.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LABELS)


def find_photos():
    # by file name, not folder: timestamped names then follow the shooting order
    return sorted((p for p in PHOTOS.rglob("*") if p.suffix.lower() in EXTS), key=lambda p: p.name)


def rel(path):
    return path.relative_to(PHOTOS).as_posix()


def load_cards():
    cards = {(card["set"], card["collector_number"].lower(), card["lang"]): card
             for card in read_csv(DATA / "cards.csv")}
    if not cards:
        raise SystemExit("data/cards.csv is missing or empty: run src/download_scryfall.py first")
    return cards


def look_up(text, cards, last_set):
    # Return (card, None) or (None, error message).
    parts = text.lower().split()
    if len(parts) == 1 and last_set:
        parts = [last_set, *parts]
    if len(parts) not in (2, 3):
        return None, 'Type: set number [lang], e.g. "tdm 123" or "neo 45 ja"'
    set_code, number = parts[0], parts[1].split("/")[0].lstrip("0")
    lang = LANGS.get(parts[2], parts[2]) if len(parts) == 3 else "en"
    card = cards.get((set_code, number, lang))
    if card:
        return card, None
    if not any(s == set_code for s, _, _ in cards):
        return None, f'Set "{set_code}" is not in cards.csv: rerun the download with --extra-sets'
    langs = sorted(la for s, n, la in cards if (s, n) == (set_code, number))
    if langs:
        return None, f"{set_code} {number} has no '{lang}' printing, only: {', '.join(langs)}"
    return None, f"No card {number} in {set_code}"


def order_corners(points):
    # Clockwise, starting at the corner nearest the photo's top left.
    cx, cy = sum(x for x, _ in points) / 4, sum(y for _, y in points) / 4
    pts = sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(4), key=lambda i: sum(pts[i]))
    return pts[start:] + pts[:start]


def check():
    rows, photos = read_csv(LABELS), {rel(p) for p in find_photos()}
    labelled = {r["photo"] for r in rows}
    print(f"{len(rows)} labels, {len(photos)} photos")
    for col in ("condition", "set", "lang"):
        counts = Counter(r[col] for r in rows).most_common()
        print(f"  {col}: " + ", ".join(f"{k} {v}" for k, v in counts))
    repeats = {k: v for k, v in Counter(r["scryfall_id"] for r in rows).items() if v > 1}
    print(f"  unique printings: {len({r['scryfall_id'] for r in rows})}"
          f" ({len(repeats)} photographed more than once)")
    known = {c["scryfall_id"] for c in load_cards().values()}
    problems = [
        ("photos without label", sorted(photos - labelled)),
        ("labels without photo", sorted(labelled - photos)),
        ("labels not in cards.csv", [r["photo"] for r in rows if r["scryfall_id"] not in known]),
    ]
    for title, items in problems:
        if items:
            print(f"  PROBLEM {title}: {len(items)}, e.g. {', '.join(items[:5])}")
    if rows and not any(items for _, items in problems):
        print("  OK")
    other = [p.name for p in PHOTOS.rglob("*") if p.is_file() and p.suffix.lower() not in EXTS
             and not p.name.startswith(".")]
    if other:
        print(f"  WARNING {len(other)} files skipped (not jpg/png), e.g. {other[0]}")


class Labeler:
    def __init__(self):
        import tkinter as tk
        from PIL import ImageTk

        self.ImageTk = ImageTk
        self.cards = load_cards()
        self.rows = read_csv(LABELS)
        done = {r["photo"] for r in self.rows}
        self.todo = [p for p in find_photos() if rel(p) not in done]
        self.refs = {}
        for r in read_csv(DATA / "images.csv"):
            if r["face"] == "0":
                key = (r["set"], r["collector_number"].lower())
                if key not in self.refs or r["lang"] == "en":
                    self.refs[key] = DATA / r["image_path"]
        self.last_set = self.rows[-1]["set"] if self.rows else None

        self.root = tk.Tk()
        self.root.title("Label photos")
        self.view_h = min(850, self.root.winfo_screenheight() - 220)
        self.title = tk.Label(self.root, font=("", 11))
        self.title.pack()
        body = tk.Frame(self.root)
        body.pack()
        self.canvas = tk.Canvas(body, width=self.view_h, height=self.view_h, cursor="crosshair")
        self.canvas.pack(side="left")
        self.ref = tk.Label(body)
        self.ref.pack(side="left", padx=10)
        self.entry = tk.Entry(self.root, font=("", 18), width=20)
        self.entry.pack()
        self.msg = tk.Label(self.root, font=("", 13))
        self.msg.pack()
        tk.Label(self.root, fg="gray", text="click 4 corners  |  set number [lang]  |  Enter = look up, "
                 "Enter again = save  |  right-click = redo corners  |  Ctrl+Z = undo last photo  |  "
                 "Esc = quit").pack(pady=4)
        self.canvas.bind("<Button-1>", self.on_click)
        for button in ("<Button-2>", "<Button-3>"):
            self.canvas.bind(button, lambda e: self.reset_corners())
        self.entry.bind("<Return>", self.on_enter)
        self.root.bind("<Control-z>", self.undo)
        self.root.bind("<Escape>", lambda e: self.root.destroy())
        self.show()

    def show(self):
        self.points, self.pending = [], None
        self.canvas.delete("all")
        self.entry.delete(0, "end")
        self.ref.config(image="")
        if not self.todo:
            self.title.config(text=f"All done: {len(self.rows)} photos labelled")
            self.say("Close this window and run with --check")
            return
        # apply the phone's rotation flag, like cv2.imread does by default
        img = ImageOps.exif_transpose(Image.open(self.todo[0])).convert("RGB")
        self.size = img.size
        self.scale = self.view_h / max(img.size)
        img = img.resize((round(img.width * self.scale), round(img.height * self.scale)))
        self.photo_tk = self.ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo_tk)
        self.title.config(text=f"{rel(self.todo[0])}   ({len(self.rows)} done, {len(self.todo)} to go)")
        self.say(f"Click the 4 corners (last set: {self.last_set or '-'})")
        self.entry.focus_set()

    def say(self, text, color="black"):
        self.msg.config(text=text, fg=color)

    def on_click(self, event):
        if not self.todo or len(self.points) == 4:
            return
        w, h = self.size
        self.points.append((min(max(event.x / self.scale, 0), w - 1),
                            min(max(event.y / self.scale, 0), h - 1)))
        x, y = event.x, event.y
        self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline="red", width=2, tags="corner")
        if len(self.points) == 4:
            flat = [v * self.scale for p in order_corners(self.points) for v in p]
            self.canvas.create_polygon(flat, outline="red", fill="", width=2, tags="corner")
        self.entry.focus_set()

    def reset_corners(self):
        self.points = []
        self.canvas.delete("corner")

    def on_enter(self, _event=None):
        text = self.entry.get().strip()
        if not self.todo or not text:
            return
        if self.pending and self.pending[0] == text:
            if len(self.points) != 4:
                self.say(f"Click all 4 corners first ({len(self.points)}/4)", "red")
                return
            self.save(self.pending[1])
            return
        card, error = look_up(text, self.cards, self.last_set)
        self.pending = (text, card) if card else None
        self.ref.config(image="")
        if error:
            self.say(error, "red")
            return
        path = self.refs.get((card["set"], card["collector_number"].lower()))
        if path and path.exists():
            img = Image.open(path).convert("RGB")
            img.thumbnail((400, 560))
            self.ref_tk = self.ImageTk.PhotoImage(img)
            self.ref.config(image=self.ref_tk)
        self.say(f"{card['name']}  [{card['set']} {card['collector_number']} {card['lang']}]"
                 "  -  Enter to save", "dark green")

    def save(self, card):
        path = self.todo[0]
        flat = [round(v, 1) for p in order_corners(self.points) for v in p]
        row = {k: card[k] for k in ("scryfall_id", "name", "set", "collector_number", "lang")}
        row.update(photo=rel(path), condition=path.relative_to(PHOTOS).parts[0],
                   width=self.size[0], height=self.size[1], **dict(zip(CORNERS, flat)))
        write_labels(self.rows + [row])
        self.rows.append(row)
        self.todo.pop(0)
        self.last_set = card["set"]
        self.show()

    def undo(self, _event=None):
        if self.rows:
            path = PHOTOS / self.rows[-1]["photo"]
            write_labels(self.rows[:-1])
            self.rows.pop()
            if path.exists():
                self.todo.insert(0, path)
            self.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print counts and problems, no window")
    args = ap.parse_args()
    PHOTOS.mkdir(parents=True, exist_ok=True)
    if args.check:
        check()
        return
    loose = [p.name for p in PHOTOS.iterdir() if p.suffix.lower() in EXTS]
    if loose:
        raise SystemExit(f"{len(loose)} photos are not in a condition folder (easy, sleeved, foil, hard)")
    if not find_photos():
        raise SystemExit(f"No jpg/png photos in {PHOTOS}")
    Labeler().root.mainloop()


if __name__ == "__main__":
    main()