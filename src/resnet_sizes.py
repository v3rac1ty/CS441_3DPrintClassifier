# size comparison for the ResNet fine-tuned on Masamsa (m_ft_resnet is ResNet-18).
# ResNet-34/50/101/152 get the exact same recipe as ResNet-18 (finetune_masamsa: full fine-tune from ImageNet,
# lr {1e-4, 3e-4} picked on Masamsa val AP, 12 epochs with early stopping), then the same smoothing + pause rule
# picked on my Bambu prints and one score on the YouTube test prints.
# this was added after the main results, so it is a comparison only: m_ft_resnet in the main table stays ResNet-18.
# usage: python src/resnet_sizes.py   (reuses checkpoints and cached predictions if they exist)
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import average_precision_score
from config import CKPT, RESULTS
from data import frame_table
import finetune as FT
import train_masamsa as TM
from analysis import bootstrap_ap

DEPTHS = (18, 34, 50, 101, 152)
MB = TM.MB


def make(depth):
    """ImageNet ResNet-<depth> with a fresh 2-class head"""
    m = getattr(torchvision.models, f"resnet{depth}")(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def get_model(depth, idx):
    if depth == 18:   # the original m_ft_resnet checkpoint, so these numbers match the main table
        old = pd.read_csv(RESULTS / "per_model" / "m_ft_resnet_validation.csv").sort_values("val_AP").iloc[-1]
        m = make(18); m.load_state_dict(torch.load(CKPT / "m_ft_resnet.pt", map_location="cpu"))
        return m.to(FT.dev), old.val_AP, old.lr
    ck = CKPT / f"m_ft_resnet{depth}.pt"
    if ck.exists() and "--retrain" not in sys.argv:
        info = json.loads((CKPT / f"m_ft_resnet{depth}.json").read_text())
        m = make(depth); m.load_state_dict(torch.load(ck, map_location="cpu"))
        return m.to(FT.dev), info["val_AP"], info["lr"]
    best = None
    for lr in (1e-4, 3e-4):
        print(f"ResNet-{depth} lr={lr}", flush=True)
        m, ap, ep = TM.finetune_masamsa(idx, lr, make_model=lambda: make(depth))
        if best is None or ap > best[1]:
            best = (m, ap, lr)
        else:
            del m
        torch.cuda.empty_cache()
    m, ap, lr = best
    torch.save(m.state_dict(), ck)
    (CKPT / f"m_ft_resnet{depth}.json").write_text(json.dumps({"val_AP": float(ap), "lr": lr}))
    return m, ap, lr


def main():
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    idx, _ = TM.masamsa_feats()
    te = idx[idx.split == "test"]
    rows, P = [], {}
    for d in DEPTHS:
        model, val_ap, lr = get_model(d, idx)
        cache = CKPT / f"m_ft_resnet{d}_preds.npz"
        if cache.exists() and "--retrain" not in sys.argv:
            c = np.load(cache); p_mte, p_cal, p_te = c["p_mte"], c["p_cal"], c["p_te"]
        else:
            p_mte = FT.predict(model, TM.Imgs([MB / f for f in te.file], te.label.values, FT.eval_tf))[0]
            p_cal = FT.predict(model, FT.Frames("train", tr_ft, FT.eval_tf))[0]
            p_te = FT.predict(model, FT.Frames("test", te_ft, FT.eval_tf))[0]
            np.savez(cache, p_mte=p_mte, p_cal=p_cal, p_te=p_te)
        name = f"ResNet-{d}"
        row = TM.evaluate(name, {"lr": lr}, p_cal, tr_prints, tr_ft.y.values, p_te, te_prints, te_ft, val_ap,
                          save=False, verbose=False)
        P[name] = TM.smooth(p_te, te_prints, json.loads(row["hp"])["win"])
        n_failed = row["test_n_failed"]
        rows.append({"depth": d, "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "lr": lr,
                     "masamsa_val_AP": val_ap, "masamsa_test_AP": average_precision_score(te.label.values, p_mte),
                     "test_AP": row["test_AP"], "detected": round(row["test_detect_rate"] * n_failed),
                     "false_alarm_normal": round(row["test_false_alarm_rate_normal"] * (row["test_n_prints"] - n_failed)),
                     "in_main_table": d == 18})
        print(rows[-1], flush=True)
        del model; torch.cuda.empty_cache()
    ci, pair = bootstrap_ap(te_ft.y.values, te_ft.group.values, P)
    out = pd.DataFrame(rows)
    out["test_AP_lo"], out["test_AP_hi"] = ci.AP_lo.values, ci.AP_hi.values
    (RESULTS / "extras").mkdir(exist_ok=True)
    out.to_csv(RESULTS / "extras" / "resnet_sizes.csv", index=False)
    pair.to_csv(RESULTS / "extras" / "resnet_sizes_pairwise.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
