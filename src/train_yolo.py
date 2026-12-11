# YOLO26 classifier (Ultralytics' newest model family, ImageNet-pretrained -cls weights) trained on the same
# leak-free Masamsa images as the other round 2 models, then scored the same way:
#   - model size (n or s) picked on Masamsa validation AP
#   - smoothing window + pause rule picked on my Bambu training prints (the model never sees them)
#   - YouTube test prints used once at the end
# saved as m_yolo_cls in results/per_model, so analysis.py picks it up like everything else.
# usage: python src/train_yolo.py
import os
os.environ["YOLO_AUTOINSTALL"] = "false"   # don't let ultralytics pip-install things (cv2 comes from opencv-python-headless)
import shutil
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from ultralytics import YOLO, settings
from config import DATA, FRAMES, CKPT, RESULTS
from data import frame_table, frame_split
import train_masamsa as TM

settings.update({"sync": False})   # no usage analytics
MB = DATA / "masamsa_bin"
YD = DATA / "masamsa_yolo"
OUT = RESULTS / "per_model"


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


def main():
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    idx, _ = TM.masamsa_feats()   # same leak filter as the other Masamsa models
    build_folders(idx)
    va, te = idx[idx.split == "val"], idx[idx.split == "test"]

    os.chdir(CKPT)   # pretrained weights download here instead of into the repo
    rows, best = [], None
    for size in ("n", "s"):
        name = f"yolo26{size}-cls"
        model = YOLO(f"{name}.pt")
        model.train(data=str(YD), epochs=30, patience=8, imgsz=224, batch=64, seed=0, deterministic=True,
                    workers=4, project=str(CKPT / "yolo"), name=name, exist_ok=True, plots=False, verbose=False)
        model = YOLO(str(CKPT / "yolo" / name / "weights" / "best.pt"))
        ap = average_precision_score(va.label.values, p_failure(model, [MB / f for f in va.file]))
        rows.append({"model": "m_yolo_cls", "size": size, "val_AP": ap})
        print(name, "Masamsa val AP", round(ap, 4), flush=True)
        if best is None or ap > best[0]:
            best = (ap, size, model)
    pd.DataFrame(rows).to_csv(OUT / "m_yolo_cls_validation.csv", index=False)

    ap, size, model = best
    m_te_ap = average_precision_score(te.label.values, p_failure(model, [MB / f for f in te.file]))
    p_cal = p_failure(model, frame_paths("train", tr_ft))
    p_te = p_failure(model, frame_paths("test", te_ft))
    TM.evaluate("m_yolo_cls", {"model": f"yolo26{size}-cls"}, p_cal, tr_prints, tr_ft.y.values, p_te, te_prints, te_ft, ap,
                {"masamsa_test_AP": m_te_ap})


if __name__ == "__main__":
    main()
