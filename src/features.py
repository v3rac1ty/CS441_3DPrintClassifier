# hand-built features for the KNN / random forest baselines
# per frame: small grayscale pixels (PCA'd later), color histogram, edge density grid,
# and how much the frame changed compared to a few frames (~layers) earlier
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from config import FRAMES, FEATS

PIX = 48            # grayscale thumbnail size for the PCA pixel features
LAGS = (5, 15)      # compare against this many sampled frames earlier


def load_small(path):
    im = cv2.imread(str(path))
    # center crop to square first so every camera gets the same aspect
    h, w = im.shape[:2]
    s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)


def frame_feats(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    pix = cv2.resize(gray, (PIX, PIX), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    hist = hist / hist.sum()
    edges = cv2.Canny(gray, 80, 160) > 0
    # edge density on a 4x4 grid, spaghetti makes lots of thin random edges
    edge_grid = edges.reshape(4, 32, 4, 32).mean(axis=(1, 3)).ravel()
    return pix, hist, edge_grid, gray.astype(np.float32) / 255


def diff_feats(g_now, g_prev):
    d = np.abs(g_now - g_prev)
    grid = d.reshape(4, 32, 4, 32).mean(axis=(1, 3)).ravel()   # where in the image it changed
    return np.concatenate([[d.mean(), d.std(), (d > 0.15).mean()], grid])


def print_features(frame_dir):
    frame_dir = Path(frame_dir)
    meta = pd.read_csv(frame_dir / "frames.csv")
    pix, hist, edge, grays = [], [], [], []
    for f in meta["file"]:
        p, h, e, g = frame_feats(load_small(frame_dir / f))
        pix.append(p); hist.append(h); edge.append(e); grays.append(g)
    diffs = []
    for lag in LAGS:
        # for the first few frames just compare against frame 0
        diffs.append(np.stack([diff_feats(grays[i], grays[max(0, i - lag)]) for i in range(len(grays))]))
    return {"pix": np.stack(pix), "hist": np.stack(hist), "edge": np.stack(edge),
            "diff": np.concatenate(diffs, axis=1)}


def _job(args):
    split, name = args
    out = FEATS / split / f"{name}.npz"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **print_features(FRAMES / split / name))


def build(split):
    # skip videos opencv couldn't decode (empty frames.csv)
    names = [d.name for d in sorted((FRAMES / split).iterdir())
             if (d / "frames.csv").exists() and (d / "frames.csv").stat().st_size > 40]
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(_job, [(split, n) for n in names]))
    print(split, len(names), "prints featurized")


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
