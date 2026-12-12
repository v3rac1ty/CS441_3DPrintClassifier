# how much does a YOLO26 result move just from the random seed?
# (done after the main results, analysis only. nothing in Table 1 was picked with this)
# trains YOLO26s on the same leak-free Masamsa folders as train_yolo.py, with two recipes x 3 seeds:
#   cs441 - my recipe from train_yolo.py (224 px, ultralytics defaults, 30 epochs)
#   argus - the recipe from the argus-monitor project (320 px, AdamW lr 0.001, cosine lr, 100 epochs)
# each run gets its own smoothing + pause rule from the Bambu prints (same as every other model), then one test score.
# results -> results/extras/yolo_seeds.csv
# usage: python src/yolo_seeds.py   (run train_yolo.py first so the Masamsa yolo folders exist)
import os
os.environ["YOLO_AUTOINSTALL"] = "false"
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from ultralytics import YOLO, settings
from config import DATA, CKPT, RESULTS
from data import frame_table
import train_masamsa as TM
from train_yolo import frame_paths

settings.update({"sync": False})
YD = DATA / "masamsa_yolo"
RUNS = CKPT / "yolo_seeds"
SEEDS = (0, 1, 2)
RECIPES = {
    "cs441": dict(epochs=30, patience=8, batch=64, imgsz=224, deterministic=True),
    "argus": dict(epochs=100, patience=20, batch=32, imgsz=320, optimizer="AdamW", lr0=0.001, cos_lr=True,
                  fliplr=0.5, flipud=0.0),
}


def p_failure(model, paths, imgsz, batch=128):
    """p(failure) for every image (same as train_yolo.py but the image size can change)"""
    fi = [k for k, v in model.names.items() if v == "failure"][0]
    out = []
    for s in range(0, len(paths), batch):
        res = model.predict([str(p) for p in paths[s:s + batch]], imgsz=imgsz, batch=batch, verbose=False, half=True)
        out += [float(r.probs.data[fi]) for r in res]
    return np.array(out)


def main():
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    va = sorted((YD / "val").glob("*/*.jpg"))
    y_va = np.array([p.parent.name == "failure" for p in va])
    os.chdir(CKPT)   # pretrained weights download here, not into the repo
    rows = []
    for recipe, hp in RECIPES.items():
        for seed in SEEDS:
            run = RUNS / f"seed_{recipe}_{seed}"
            if not (run / "weights" / "best.pt").exists():
                YOLO("yolo26s-cls.pt").train(data=str(YD), seed=seed, workers=4, project=str(RUNS), name=run.name,
                                             exist_ok=True, plots=False, verbose=False, **hp)
            cache = run / "preds.npz"   # predictions are slow, so keep them
            if cache.exists():
                c = np.load(cache)
                p_va, p_cal, p_te = c["p_va"], c["p_cal"], c["p_te"]
            else:
                m = YOLO(str(run / "weights" / "best.pt"))
                sz = hp["imgsz"]
                p_va = p_failure(m, va, sz)
                p_cal = p_failure(m, frame_paths("train", tr_ft), sz)
                p_te = p_failure(m, frame_paths("test", te_ft), sz)
                np.savez(cache, p_va=p_va, p_cal=p_cal, p_te=p_te)
            val_ap = average_precision_score(y_va, p_va)
            row = TM.evaluate(run.name, {}, p_cal, tr_prints, tr_ft.y.values, p_te, te_prints, te_ft, val_ap,
                              save=False, verbose=False)
            rows.append({"recipe": recipe, "seed": seed, "masamsa_val_AP": val_ap, "test_AP": row["test_AP"],
                         "detected": round(row["test_detect_rate"] * row["test_n_failed"]),
                         "false_alarm_normal": round(row["test_false_alarm_rate_normal"] * (row["test_n_prints"] - row["test_n_failed"]))})
    df = pd.DataFrame(rows)
    (RESULTS / "extras").mkdir(exist_ok=True)
    df.to_csv(RESULTS / "extras" / "yolo_seeds.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(df.groupby("recipe")[["masamsa_val_AP", "test_AP"]].agg(["mean", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
