"""Phase 4, step 1: click card corners on the validation photos and flag photos with several cards.

    uv run python src/label_corners.py val     # click the corners on the unused photos
    uv run python src/label_corners.py test    # only flag the test photos (corners exist already)
    uv run python src/label_corners.py check   # counts + a sheet of straightened cards to look at

val:  click the card's OWN top-left corner first, then clockwise (top-right, bottom-right,
      bottom-left). The clicks are never re-sorted: YOLO-pose needs this fixed order.
both: press M if more than one card is (almost) completely visible, Enter to save.
      Those photos are left out of mAP, because only the main card has a label.

Saved after every photo, so you can stop and resume. Writes test/val_corners.csv and
test/multi_card.csv; test/labels.csv is only read, never changed.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from label_photos import CORNERS, DATA, LABELS, PHOTOS, ROOT, read_csv

VAL_PHOTOS = ROOT.parent / "project_test_set"
VAL_LIST = DATA / "unused_easy.txt"
OUTPUT = {"val": ROOT / "test" / "val_corners.csv", "test": ROOT / "test" / "multi_card.csv"}
FIELDS = {"val": ["photo", "width", "height", *CORNERS, "multi_card"], "test": ["photo", "multi_card"]}
NAMES = ["top-left", "top-right", "bottom-right", "bottom-left"]


def open_photo(path, size=1000):
    """Photo at reduced size (fast) plus its full (width, height), rotation flag applied."""
    img = Image.open(path)
    w, h = img.size
    if img.getexif().get(0x0112, 1) >= 5:  # rotated a quarter turn
        w, h = h, w
    img.draft("RGB", (size, size))
    return ImageOps.exif_transpose(img).convert("RGB"), (w, h)


def corners_of(row):
    return np.float32([[row[f"x{i}"], row[f"y{i}"]] for i in range(1, 5)])


def problem(points):
    """Why these clicks can't be a card clicked in the right order, or None."""
    p = np.float32(points)
    side = [p[(i + 1) % 4] - p[i] for i in range(4)]
    turns = [side[i][0] * side[(i + 1) % 4][1] - side[i][1] * side[(i + 1) % 4][0] for i in range(4)]
    if min(turns) <= 0:
        return "Not clockwise"
    length = [np.linalg.norm(s) for s in side]
    if length[0] + length[2] > length[1] + length[3]:
        return "The first side is a long side, so you didn't start at the card's top-left"
    return None


def photo_list(mode):
    """[(name, path, corners or None)]"""
    if mode == "test":
        return [(r["photo"], PHOTOS / r["photo"], corners_of(r)) for r in read_csv(LABELS)]
    names = VAL_LIST.read_text(encoding="utf-8-sig").split()
    return [(n, VAL_PHOTOS / n, None) for n in names]


class App:
    def __init__(self, mode):
        import tkinter as tk
        from PIL import ImageTk

        self.ImageTk, self.mode = ImageTk, mode
        self.rows = read_csv(OUTPUT[mode])
        self.items = photo_list(mode)
        done = {r["photo"] for r in self.rows}
        self.todo = [i for i in self.items if i[0] not in done]
        self.root = tk.Tk()
        self.root.title(f"Phase 4 corners: {mode}")
        self.view = min(1000, self.root.winfo_screenheight() - 200)
        self.title = tk.Label(self.root, font=("", 11))
        self.title.pack()
        self.canvas = tk.Canvas(self.root, width=self.view, height=self.view, cursor="crosshair")
        self.canvas.pack()
        self.msg = tk.Label(self.root, font=("", 13))
        self.msg.pack()
        tk.Label(self.root, fg="gray", text="M = more than one full card (toggle)  |  Enter = save  |  "
                 "right-click = redo corners  |  Ctrl+Z = undo last photo  |  Esc = quit").pack(pady=4)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Button-3>", self.on_redo)
        self.root.bind("m", self.on_multi)
        self.root.bind("<Return>", self.on_enter)
        self.root.bind("<Control-z>", self.on_undo)
        self.root.bind("<Escape>", lambda e: self.root.destroy())
        self.show()

    def show(self):
        self.points, self.multi = [], False
        self.canvas.delete("all")
        if not self.todo:
            self.title.config(text=f"All {len(self.rows)} photos done")
            self.msg.config(text="Close this window and run: label_corners.py check", fg="black")
            return
        name, path, corners = self.todo[0]
        img, self.size = open_photo(path, self.view)
        self.scale = self.view / max(self.size)
        img = img.resize((round(self.size[0] * self.scale), round(self.size[1] * self.scale)))
        self.photo_tk = self.ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo_tk)
        self.title.config(text=f"{name}   ({len(self.rows)} done, {len(self.todo)} to go)")
        if corners is not None:
            self.points = [tuple(map(float, p)) for p in corners]
        self.draw()

    def draw(self):
        self.canvas.delete("mark")
        xy = [(x * self.scale, y * self.scale) for x, y in self.points]
        if len(xy) == 4:
            self.canvas.create_polygon(*[v for p in xy for v in p], outline="red", fill="", width=2, tags="mark")
            self.canvas.create_line(*xy[0], *xy[1], fill="lime", width=4, tags="mark")  # the card's top
        for i, (x, y) in enumerate(xy):
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, outline="red", width=2, tags="mark")
            self.canvas.create_text(x - 12, y - 12, text=str(i + 1), fill="yellow", font=("", 15, "bold"), tags="mark")
        flag = "   [MORE THAN ONE FULL CARD]" if self.multi else ""
        if len(xy) < 4:
            self.msg.config(text=f"Click the card's {NAMES[len(xy)]} corner{flag}", fg="black")
        else:
            error = problem(self.points)
            self.msg.config(text=error or f"Green line = top of the card? Enter to save{flag}",
                            fg="red" if error else "dark green")

    def on_click(self, event):
        if self.todo and len(self.points) < 4:
            w, h = self.size
            self.points.append((min(max(event.x / self.scale, 0), w - 1), min(max(event.y / self.scale, 0), h - 1)))
            self.draw()

    def on_redo(self, _event=None):
        if self.todo and self.mode == "val":
            self.points = []
            self.draw()

    def on_multi(self, _event=None):
        if self.todo:
            self.multi = not self.multi
            self.draw()

    def on_enter(self, _event=None):
        if not self.todo or len(self.points) < 4 or problem(self.points):
            return
        row = {"photo": self.todo[0][0], "multi_card": int(self.multi)}
        if self.mode == "val":
            row.update(width=self.size[0], height=self.size[1],
                       **dict(zip(CORNERS, [round(v, 1) for p in self.points for v in p])))
        self.rows.append(row)
        self.write()
        self.todo.pop(0)
        self.show()

    def on_undo(self, _event=None):
        if self.rows:
            name = self.rows.pop()["photo"]
            self.write()
            self.todo.insert(0, next(i for i in self.items if i[0] == name))
            self.show()

    def write(self):
        path = OUTPUT[self.mode]
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, FIELDS[self.mode])
            w.writeheader()
            w.writerows(self.rows)
        tmp.replace(path)


def straightened(path, corners, size=(150, 209)):
    """Small upright card, using the corners in exactly the given order (no re-sorting)."""
    img, (w, _) = open_photo(path)
    img = np.array(img)
    target = np.float32([[0, 0], [size[0], 0], size, [0, size[1]]])
    matrix = cv2.getPerspectiveTransform(np.float32(corners) * (img.shape[1] / w), target)
    return cv2.warpPerspective(img, matrix, size, flags=cv2.INTER_AREA)


def check():
    val, flags = read_csv(OUTPUT["val"]), read_csv(OUTPUT["test"])
    for mode, rows in (("val", val), ("test", flags)):
        multi = sum(int(r["multi_card"]) for r in rows)
        print(f"{mode}: {len(rows)} of {len(photo_list(mode))} photos done, {multi} with more than one full card")
    sets = {"val": [(VAL_PHOTOS / r["photo"], corners_of(r)) for r in val],
            "test": [(path, corners) for _, path, corners in photo_list("test")]}
    out = DATA / "debug" / "corners"
    out.mkdir(parents=True, exist_ok=True)
    for name, items in sets.items():
        bad = [p.name for p, c in items if problem(c)]
        print(f"{name}: {len(items)} labels, wrong corner order: {bad or 'none'}")
        if not items:
            continue
        with ThreadPoolExecutor(4) as pool:
            tiles = list(pool.map(lambda i: straightened(*i), items))
        columns = 15
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
        sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
        Image.fromarray(sheet).save(out / f"{name}.jpg", quality=90)
        print(f"  every card must stand upright in {out / f'{name}.jpg'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["val", "test", "check"])
    mode = ap.parse_args().mode
    if mode == "check":
        check()
        return
    missing = [n for n, path, _ in photo_list(mode) if not path.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} photos not found, e.g. {missing[0]}")
    App(mode).root.mainloop()


if __name__ == "__main__":
    main()
