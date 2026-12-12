# YOLO26 classifier (Ultralytics' newest model family, ImageNet-pretrained -cls weights) trained on the same
# leak-free Masamsa images as the other round 2 models, then scored the same way:
#   - model size (n or s) picked on Masamsa validation AP
#   - smoothing window + pause rule picked on my Bambu training prints (the model never sees them)
#   - YouTube test prints used once at the end
# saved as m_yolo_cls in results/per_model, so analysis.py picks it up like everything else.
# every size's own test result also goes to results/extras/yolo_sizes.csv (a size comparison, not used to choose).
# usage: python src/train_yolo.py            (reuses already-trained sizes)
#        python src/train_yolo.py --retrain
import os
os.environ["YOLO_AUTOINSTALL"] = "false"   # don't let ultralytics pip-install things (cv2 comes from opencv-python-headless)
import sys
import shutil
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from ultralytics import YOLO, settings
from config import DATA, FRAMES, CKPT, RESULTS
from data import frame_table, frame_split
import train_masamsa as TM
from analysis import bootstrap_ap

settings.update({"sync": False})   # no usage analytics
MB = DATA / "masamsa_bin"
YD = DATA / "masamsa_yolo"
OUT = RESULTS / "per_model"
SIZES = ("n", "s", "m", "l", "x")
PICK_FROM = ("n", "s")   # the grid fixed before the test set was scored; m/l/x were added later for the size comparison only


def build_folders(idx):
    """ultralytics wants <root>/<split>/<class>/*.jpg. hard links, so no extra disk space"""
    if YD.exists():
        shutil.rmtree(YD)
    for r in idx.itertuples():
        d = YD / r.split / ("failure" if r.label == 1 else "normal")
        d.mkdir(parents=True, exist_ok=True)
        dst = d / os.path.basename(r.file)
        if not dst.exists():
            os.link(MB / r.file, dst)


def p_failure(model, paths, batch=256):
    """probability of the 'failure' class for every image path"""
    fi = [k for k, v in model.names.items() if v == "failure"][0]
    out = []
    for s in range(0, len(paths), batch):
        res = model.predict([str(p) for p in paths[s:s + batch]], imgsz=224, batch=batch, verbose=False, half=True)
        out += [float(r.probs.data[fi]) for r in res]
    return np.array(out)


def frame_paths(split, ft):
    root = FRAMES / frame_split(split)
    return [root / p / f"{i:04d}.jpg" for p, i in zip(ft.print_id, ft.idx)]


def train_size(size):
    """fine-tune one YOLO26 size on the Masamsa train folder (all layers, from ImageNet weights); returns best.pt path"""
    name = f"yolo26{size}-cls"
    best = CKPT / "yolo" / name / "weights" / "best.pt"
    if best.exists() and "--retrain" not in sys.argv:
        return best
    YOLO(f"{name}.pt").train(data=str(YD), epochs=30, patience=8, imgsz=224, batch=64, seed=0, deterministic=True,
                             workers=4, project=str(CKPT / "yolo"), name=name, exist_ok=True, plots=False, verbose=False)
    return best


def main():
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    idx, _ = TM.masamsa_feats()   # same leak filter as the other Masamsa models
    if not YD.exists() or "--retrain" in sys.argv:
        build_folders(idx)
    va, te = idx[idx.split == "val"], idx[idx.split == "test"]

    os.chdir(CKPT)   # pretrained weights download here instead of into the repo
    runs = []
    for size in SIZES:
        name = f"yolo26{size}-cls"
        model = YOLO(str(train_size(size)))
        cache = CKPT / "yolo" / name / "preds.npz"
        if cache.exists() and "--retrain" not in sys.argv:
            c = np.load(cache); p_va, p_mte, p_cal, p_te = c["p_va"], c["p_mte"], c["p_cal"], c["p_te"]
        else:
            p_va = p_failure(model, [MB / f for f in va.file])
            p_mte = p_failure(model, [MB / f for f in te.file])
            p_cal = p_failure(model, frame_paths("train", tr_ft))
            p_te = p_failure(model, frame_paths("test", te_ft))
            np.savez(cache, p_va=p_va, p_mte=p_mte, p_cal=p_cal, p_te=p_te)
        ap = average_precision_score(va.label.values, p_va)
        n_params = sum(p.numel() for p in model.model.parameters())
        print(name, "Masamsa val AP", round(ap, 4), flush=True)
        runs.append(dict(size=size, name=name, val_AP=ap, n_params=n_params,
                         masamsa_test_AP=average_precision_score(te.label.values, p_mte), p_cal=p_cal, p_te=p_te))
    pd.DataFrame([{"model": "m_yolo_cls", "size": r["size"], "val_AP": r["val_AP"]} for r in runs if r["size"] in PICK_FROM]).to_csv(
        OUT / "m_yolo_cls_validation.csv", index=False)

    # the real model: the size with the best Masamsa validation AP among the original grid (ties go to the smaller model)
    best = max([r for r in runs if r["size"] in PICK_FROM], key=lambda r: (round(r["val_AP"], 4), -r["n_params"]))
    TM.evaluate("m_yolo_cls", {"model": best["name"]}, best["p_cal"], tr_prints, tr_ft.y.values, best["p_te"],
                te_prints, te_ft, best["val_AP"], {"masamsa_test_AP": best["masamsa_test_AP"]})

    # size comparison: every size gets its own smoothing + pause rule from the Bambu prints, then its test score
    rows, P = [], {}
    for r in runs:
        row = TM.evaluate(r["name"], {"model": r["name"]}, r["p_cal"], tr_prints, tr_ft.y.values, r["p_te"],
                          te_prints, te_ft, r["val_AP"], save=False, verbose=False)
        win = int(__import__("json").loads(row["hp"])["win"])
        P[r["name"]] = TM.smooth(r["p_te"], te_prints, win)
        rows.append({"size": r["size"], "params_M": r["n_params"] / 1e6, "masamsa_val_AP": r["val_AP"],
                     "masamsa_test_AP": r["masamsa_test_AP"], "test_AP": row["test_AP"],
                     "detected": round(row["test_detect_rate"] * row["test_n_failed"]),
                     "false_alarm_normal": round(row["test_false_alarm_rate_normal"] * (row["test_n_prints"] - row["test_n_failed"])),
                     "picked": r is best})
    ci, pair = bootstrap_ap(te_ft.y.values, te_ft.group.values, P)
    sz = pd.DataFrame(rows)
    sz["test_AP_lo"], sz["test_AP_hi"] = ci.AP_lo.values, ci.AP_hi.values
    (RESULTS / "extras").mkdir(exist_ok=True)
    sz.to_csv(RESULTS / "extras" / "yolo_sizes.csv", index=False)
    pair.to_csv(RESULTS / "extras" / "yolo_sizes_pairwise.csv", index=False)
    print(sz.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
