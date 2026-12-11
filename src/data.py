# loads labels and turns them into per-frame tables
# a print's frames before failure_start are "normal" (0), frames from failure_start on get the failure class
import numpy as np
import pandas as pd
from config import FRAMES, FEATS, LABELS


def load_prints(split):
    """one row per print: print_id, cls (0-4), failure_start (frame idx, -1 if normal), n_frames"""
    lab = pd.read_csv(LABELS / f"{split}_labels.csv")
    lab = lab[lab["include"] == 1].copy()
    lab["cls"] = lab["cls"].astype(int)
    lab["failure_start"] = lab["failure_start"].fillna(-1).astype(int)
    lab["n_frames"] = [len(pd.read_csv(FRAMES / frame_split(split) / p / "frames.csv")) for p in lab["print_id"]]
    return lab.reset_index(drop=True)


def frame_split(split):
    # test prints are re-cut from the downloaded videos into their own folders
    return "train" if split == "train" else "test_prints"


def frame_labels(row):
    y = np.zeros(row.n_frames, dtype=int)
    if row.cls > 0 and row.failure_start >= 0:
        y[row.failure_start:] = row.cls
    return y


def frame_table(split):
    """long table: print_id, idx, y (0-4), group (print index)"""
    prints = load_prints(split)
    rows = []
    for g, r in prints.iterrows():
        y = frame_labels(r)
        rows.append(pd.DataFrame({"print_id": r.print_id, "idx": np.arange(r.n_frames), "y": y, "group": g}))
    return prints, pd.concat(rows, ignore_index=True)


def load_feature_block(split, prints, kind):
    """stack a cached feature type for all prints in order (handcrafted npz or cnn npz)"""
    out = []
    for p in prints["print_id"]:
        if kind == "cnn":
            z = np.load(FEATS / f"cnn_{frame_split(split)}" / f"{p}.npz"); out.append(z["emb"])
        elif kind in ("clip", "clip_zs"):
            z = np.load(FEATS / f"clip_{frame_split(split)}" / f"{p}.npz")
            out.append(z["emb"] if kind == "clip" else z["zeroshot"][:, None])
        else:
            z = np.load(FEATS / frame_split(split) / f"{p}.npz"); out.append(z[kind])
    return np.concatenate(out)
