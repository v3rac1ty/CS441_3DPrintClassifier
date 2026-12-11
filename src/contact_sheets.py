# makes a grid image of frames from each print so I can label a whole print at a glance
# each tile is stamped with its frame index so the failure start frame can be read off
# usage: python src/contact_sheets.py train|test [--tiles 40] [--cols 8] [--tile 200]
#        python src/contact_sheets.py zoom <split> <print_dir> <start> <end>   (dense sheet for one range)
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from config import FRAMES, SHEETS


def make_sheet(frame_dir, idxs, out_path, cols=8, tile=200, title=""):
    frame_dir = Path(frame_dir)
    imgs = []
    for i in idxs:
        im = cv2.imread(str(frame_dir / f"{i:04d}.jpg"))
        h, w = im.shape[:2]
        s = tile / max(h, w)
        im = cv2.resize(im, (round(w * s), round(h * s)))
        canvas = np.zeros((tile, tile, 3), np.uint8)
        y0, x0 = (tile - im.shape[0]) // 2, (tile - im.shape[1]) // 2
        canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        cv2.rectangle(canvas, (0, 0), (48, 20), (0, 0, 0), -1)
        cv2.putText(canvas, str(i), (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        imgs.append(canvas)
    while len(imgs) % cols:
        imgs.append(np.zeros((tile, tile, 3), np.uint8))
    rows = [np.hstack(imgs[r:r + cols]) for r in range(0, len(imgs), cols)]
    sheet = np.vstack(rows)
    if title:
        bar = np.zeros((26, sheet.shape[1], 3), np.uint8)
        cv2.putText(bar, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        sheet = np.vstack([bar, sheet])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])


def overview(split, tiles=40, cols=8, tile=200):
    for d in sorted((FRAMES / split).iterdir()):
        if not (d / "frames.csv").exists():
            continue
        try:
            n = len(pd.read_csv(d / "frames.csv"))
        except pd.errors.EmptyDataError:
            n = 0
        if n == 0:
            print("empty:", d.name)
            continue
        idxs = sorted(set(np.linspace(0, n - 1, min(tiles, n)).round().astype(int)))
        make_sheet(d, idxs, SHEETS / split / f"{d.name}.jpg", cols, tile, f"{d.name}  ({n} frames)")


if __name__ == "__main__":
    if sys.argv[1] == "zoom":
        split, name, a, b = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        idxs = sorted(set(np.linspace(a, b, min(40, b - a + 1)).round().astype(int)))
        make_sheet(FRAMES / split / name, idxs, SHEETS / "zoom" / f"{name}_{a}_{b}.jpg",
                   title=f"{name} frames {a}-{b}")
    else:
        overview(sys.argv[1])
