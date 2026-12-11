# builds a leak-free binary (failure / normal) training set from the Hugging Face dataset
# Masamsa/3d-print-failure-detection. this is extra TRAINING data only; the test set is still my
# own labeled YouTube prints.
#
# why not just use its published train/val/test split? most rows are frames from timelapses, so
# almost-identical frames of the same print end up on both sides of the split. so:
#   1. pool every row from all three published splits
#   2. drop exact pixel duplicates
#   3. group near-duplicates into "scenes" with a dhash (connected components of close pairs)
#   4. count how many scenes straddle the published splits (= how leaky the original split is)
#   5. drop scenes whose frames disagree on the label
#   6. drop scenes that look like any frame of MY test set (so the test stays truly unseen)
#   7. re-split by scene, per label, ~70/15/15
# output: data/masamsa_bin/{train,val,test}/{failure,normal}/*.jpg + split_report.json
# usage: python src/build_binary_dataset.py
import io
import json
import random
import shutil
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
from config import DATA, FRAMES

RAW = DATA / "hf_binary_raw"
OUT = DATA / "masamsa_bin"
SEED = 1337
HASH_DIST = 6           # dhash hamming distance (out of 64 bits) that counts as "same scene" (10 chained 968 images into one scene)
TEST_HASH_DIST = 6      # cutoff for "this looks like one of my test frames"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SIZE = 256


def dhash(img, n=8):
    # difference hash: shrink to (n+1) x n grayscale, compare each pixel to its right neighbor
    g = np.asarray(img.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits)  # 8 bytes


def hamming_matrix(A, B):
    # A: (n, 8) uint8, B: (m, 8) uint8 -> (n, m) hamming distances
    # (popcount lookup table per byte, done in chunks so memory stays small)
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    out = np.empty((len(A), len(B)), dtype=np.uint8)
    for s in range(0, len(A), 500):
        out[s:s + 500] = pop[np.bitwise_xor(A[s:s + 500, None, :], B[None, :, :])].sum(2)
    return out


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def resize_crop(img):
    # same geometry as my frames: short side to SIZE, then center crop square
    w, h = img.size
    s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - SIZE) // 2, (h - SIZE) // 2
    return img.crop((l, t, l + SIZE, t + SIZE))


def main():
    # --- 1. pool all rows ---
    rows = []
    for split in ["train", "validation", "test"]:
        df = pd.read_parquet(RAW / f"{split}.parquet")
        for i, r in df.iterrows():
            rows.append({"uid": f"{split}:{i:06d}", "orig_split": split, "label": int(r["label"]),
                         "bytes": r["image"]["bytes"]})
    print("pooled", len(rows), "rows", Counter(r["label"] for r in rows))

    # --- 2. exact duplicates ---
    seen, kept = set(), []
    for r in rows:
        img = Image.open(io.BytesIO(r["bytes"])).convert("RGB")
        key = hash(img.tobytes())
        if key in seen:
            continue
        seen.add(key)
        r["dhash"] = dhash(img)
        kept.append(r)
    n_exact = len(rows) - len(kept)
    rows = kept
    print("exact duplicates dropped:", n_exact)

    # --- 3. near-duplicate scenes (union-find over close pairs) ---
    H = np.stack([r["dhash"] for r in rows])
    D = hamming_matrix(H, H)
    parent = list(range(len(rows)))
    ii, jj = np.where(np.triu(D <= HASH_DIST, 1))
    for a, b in zip(ii, jj):
        ra, rb = find(parent, a), find(parent, b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    scene = np.array([find(parent, i) for i in range(len(rows))])
    sizes = Counter(scene)
    print("scenes:", len(sizes), "largest:", max(sizes.values()))

    # --- 4. leakage in the published split ---
    splits_of = {}
    for r, s in zip(rows, scene):
        splits_of.setdefault(s, set()).add(r["orig_split"])
    straddle = sum(len(v) > 1 for v in splits_of.values())
    print("scenes straddling the published splits:", straddle)

    # --- 5. mixed-label scenes ---
    labels_of = {}
    for r, s in zip(rows, scene):
        labels_of.setdefault(s, set()).add(r["label"])
    mixed = {s for s, v in labels_of.items() if len(v) > 1}

    # --- 6. overlap with my test set ---
    test_hashes = []
    for d in sorted((FRAMES / "test_prints").iterdir()):
        for f in sorted(d.glob("*.jpg"))[::2]:  # every other frame is plenty
            test_hashes.append(dhash(Image.open(f)))
    T = np.stack(test_hashes)
    close_to_test = hamming_matrix(H, T).min(1) <= TEST_HASH_DIST
    test_overlap = set(scene[close_to_test])
    print("scenes that look like my test frames (dropped):", len(test_overlap))

    drop = mixed | test_overlap
    keep_idx = [i for i in range(len(rows)) if scene[i] not in drop]

    # --- 7. split by scene, per label, greedy toward the target ratio ---
    scene_label = {scene[i]: rows[i]["label"] for i in keep_idx}
    scene_size = Counter(scene[i] for i in keep_idx)
    split_of = {}
    per_split_scenes = {s: Counter() for s in RATIOS}
    for lab in (0, 1):
        ids = sorted(s for s, l in scene_label.items() if l == lab)
        random.Random(SEED + lab).shuffle(ids)
        assigned, total = Counter(), 0
        for s in ids:
            total += scene_size[s]
            best = max(RATIOS, key=lambda k: RATIOS[k] * total - assigned[k])
            split_of[s] = best
            assigned[best] += scene_size[s]
            per_split_scenes[best]["failure" if lab else "normal"] += 1

    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {s: Counter() for s in RATIOS}
    meta = []
    for i in keep_idx:
        r = rows[i]
        sp, cname = split_of[scene[i]], ("failure" if r["label"] == 1 else "normal")
        dest = OUT / sp / cname / f"{r['uid'].replace(':', '_')}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        resize_crop(Image.open(io.BytesIO(r["bytes"])).convert("RGB")).save(dest, quality=90)
        counts[sp][cname] += 1
        meta.append({"file": str(dest.relative_to(OUT)), "split": sp, "label": r["label"], "scene": int(scene[i])})
    pd.DataFrame(meta).to_csv(OUT / "index.csv", index=False)

    report = {
        "source": "Masamsa/3d-print-failure-detection", "seed": SEED, "hash_distance": HASH_DIST,
        "rows_pooled": len(rows) + n_exact, "exact_duplicates_dropped": n_exact,
        "independent_scenes": len(sizes), "largest_scene": max(sizes.values()),
        "scenes_straddling_published_split": straddle,
        "mixed_label_scenes_dropped": len(mixed),
        "scenes_overlapping_my_test_set_dropped": len(test_overlap),
        "images_per_split": {k: dict(v) for k, v in counts.items()},
        "scenes_per_split": {k: dict(v) for k, v in per_split_scenes.items()},
    }
    (OUT / "split_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
