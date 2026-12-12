# extra experiment: train on the leak-free Masamsa failure images (built by build_binary_dataset.py)
# and test on the same 37 YouTube prints as everything else.
# my Bambu training set only has 7 failed prints, so recall was bad. Masamsa has ~137 independent
# failure scenes in its train split, from lots of different printers, which should help.
#
# models (all binary: failure vs normal):
#   m_clip_probe        logistic regression on CLIP embedding + zero-shot score, trained on Masamsa train
#   m_clip_probe_bambu  same, but trained on Masamsa train + my Bambu frames together
#   m_ft_resnet         ResNet-18 fine-tuned on Masamsa train (early stopping on Masamsa val)
#   m_ensemble          average of m_clip_probe_bambu and CLIP zero-shot
# picking things:
#   - C / learning rate / epochs: AP on the Masamsa scene-split val set
#   - causal smoothing window + pause rule (thr, m): on my Bambu training prints, which are full
#     sequences. those are unseen by m_clip_probe / m_ft_resnet; for the models that train on Bambu
#     frames I use out-of-fold predictions (5-fold by print) so it's still held out.
#   - the YouTube test prints are only used at the very end.
# usage: python src/train_masamsa.py            (reuses checkpoints/m_ft_resnet.pt if it exists)
#        python src/train_masamsa.py --retrain  (fine-tunes the ResNet again from scratch)
import json
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from config import DATA, FEATS, RESULTS, CKPT
from data import frame_table, load_feature_block
from metrics import best_alarm_rule, print_level, summarize_prints, frame_level
import finetune as FT

MB = DATA / "masamsa_bin"
# second leakage filter: the dhash check in build_binary_dataset.py only catches near-identical frames,
# but Masamsa also has OTHER frames from some of my YouTube test videos (CLIP cosine similarity up to 0.99).
# my Bambu frames can't come from those videos and their max similarity to any test frame is 0.948
# (99th percentile 0.941), so any Masamsa scene with an image >= 0.93 similar to a test frame is dropped.
LEAK_SIM = 0.93
OUT = RESULTS / "per_model"
OUT.mkdir(exist_ok=True)


def split_by_print(arr, prints):
    out, s = [], 0
    for n in prints["n_frames"]:
        out.append(arr[s:s + n]); s += n
    return out


def smooth(v, prints, win, kind="mean"):
    # causal moving average (or moving median) inside each print (only looks at past frames).
    # the median version is from lecture 11: one weird frame can drag a mean up a lot, but not a median
    out = []
    for x in split_by_print(v, prints):
        if kind == "median":
            out.append(np.array([np.median(x[max(i - win + 1, 0):i + 1]) for i in range(len(x))]))
        else:
            c = np.cumsum(np.insert(x, 0, 0)); idx = np.arange(len(x)); lo = np.maximum(idx - win + 1, 0)
            out.append((c[idx + 1] - c[lo]) / (idx + 1 - lo))
    return np.concatenate(out)


def masamsa_feats():
    f = FEATS / "clip_masamsa.npz"
    idx = pd.read_csv(MB / "index.csv")
    if not f.exists():
        from clip_embed import embed_files
        E, zs = embed_files([str(MB / p) for p in idx.file])
        np.savez(f, emb=E, zeroshot=zs)
    z = np.load(f)
    X = np.hstack([z["emb"], z["zeroshot"][:, None]])
    # drop whole scenes that are too similar to any of my test frames
    from data import frame_table as _ft
    te_prints, _ = _ft("test")
    T = load_feature_block("test", te_prints, "clip")
    sim = (z["emb"] @ T.T).max(1)
    bad_scenes = set(idx.scene[sim >= LEAK_SIM])
    keep = ~idx.scene.isin(bad_scenes).values
    print(f"leak filter: dropped {len(bad_scenes)} scenes / {(~keep).sum()} images (sim >= {LEAK_SIM})", flush=True)
    print("kept per split:", idx[keep].groupby(["split", "label"]).size().to_dict(), flush=True)
    return idx[keep].reset_index(drop=True), X[keep]


def fit_lr(X, y, C):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]


def evaluate(name, hp, p_cal, cal_prints, cal_y, p_te, te_prints, te_ft, val_ap, extra=None, kinds=("mean",),
             out=OUT, save=True, verbose=True):
    """pick smoothing window + pause rule on the Bambu prints, then score the YouTube test prints once"""
    best = None
    for kind in kinds:
        for win in (1, 5, 15):
            ap = average_precision_score(cal_y > 0, smooth(p_cal, cal_prints, win, kind))
            if best is None or ap > best[0]:
                best = (ap, win, kind)
    _, win, kind = best
    pc, pt = smooth(p_cal, cal_prints, win, kind), smooth(p_te, te_prints, win, kind)
    thr, m, met = best_alarm_rule(cal_prints, split_by_print(pc, cal_prints))
    cal = summarize_prints(print_level(cal_prints, split_by_print(pc, cal_prints), thr, m))
    t = np.ones(len(pt), int)
    fl = frame_level(te_ft.y.values, pt, t, thr)
    rows = print_level(te_prints, split_by_print(pt, te_prints), thr, m)
    pl = summarize_prints(rows)
    row = {"model": name, "hp": json.dumps({**hp, "win": win, "smooth": kind}), "thr": thr, "m": m, "fa_budget_met_on_val": met,
           "val_AP": val_ap, "val_detect": cal["detect_rate"], "val_fa_per_print": cal["false_alarms_per_print"],
           "test_AP": fl["AP"], "test_precision": fl["precision"], "test_recall": fl["recall"], "test_f1": fl["f1"],
           **{f"test_{k}": v for k, v in pl.items()}, **(extra or {})}
    if save:
        out.mkdir(exist_ok=True, parents=True)
        pd.DataFrame([row]).to_csv(out / f"{name}_test.csv", index=False)
        pd.DataFrame([{"model": name, **r} for r in rows]).to_csv(out / f"{name}_per_print.csv", index=False)
        np.savez(out / f"{name}_preds.npz", p=pt, t=t, y=te_ft.y.values, group=te_ft.group.values)
        # unsmoothed predictions too, so lecture_extras.py can try other smoothing without retraining
        np.savez(out / f"{name}_raw.npz", p_cal=p_cal, p_te=p_te, val_ap=val_ap, hp=json.dumps(hp))
    if verbose:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return pt if save else row


class Imgs(torch.utils.data.Dataset):
    def __init__(self, files, ys, tf):
        self.files, self.ys, self.tf = list(files), list(ys), tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB")), self.ys[i]


def finetune_masamsa(idx, lr, epochs=12, samples_per_epoch=4000, make_model=None):
    """make_model: optional function returning a fresh 2-class network (default: ResNet-18)"""
    tr, va = idx[idx.split == "train"], idx[idx.split == "val"]
    if make_model is None:
        model = FT.build("full"); model.fc = nn.Linear(512, 2)
    else:
        model = make_model()
    model = model.to(FT.dev)
    y = tr.label.values
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())
    sampler = torch.utils.data.WeightedRandomSampler(w, samples_per_epoch, replacement=True)
    dl = torch.utils.data.DataLoader(Imgs([MB / f for f in tr.file], y, FT.train_tf), batch_size=64, sampler=sampler, num_workers=6)
    va_ds = Imgs([MB / f for f in va.file], va.label.values, FT.eval_tf)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    scaler = torch.amp.GradScaler()
    best = (-1, None, 0)
    for ep in range(epochs):
        model.train()
        for x, yy in dl:
            x, yy = x.to(FT.dev), yy.to(FT.dev)
            with torch.autocast(FT.dev, dtype=torch.float16):
                loss = nn.functional.cross_entropy(model(x), yy, label_smoothing=0.05)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        p, _ = FT.predict(model, va_ds)
        ap = average_precision_score(va.label.values, p)
        print(f"  masamsa ft lr={lr} epoch {ep + 1}: val AP={ap:.3f}", flush=True)
        if ap > best[0]:
            best = (ap, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[1])
    return model, best[0], best[2]


def main():
    tr_prints, tr_ft = frame_table("train")   # my Bambu prints = calibration set for the pause rule
    te_prints, te_ft = frame_table("test")    # my YouTube prints = final test
    idx, Xm = masamsa_feats()
    ym = idx.label.values
    is_tr, is_va, is_te = (idx.split == "train").values, (idx.split == "val").values, (idx.split == "test").values
    Xb = np.hstack([load_feature_block("train", tr_prints, "clip"), load_feature_block("train", tr_prints, "clip_zs")])
    Xt = np.hstack([load_feature_block("test", te_prints, "clip"), load_feature_block("test", te_prints, "clip_zs")])
    yb = (tr_ft.y.values > 0).astype(int)
    val_rows = []

    # ---- m_clip_probe: Masamsa only ----
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        ap = average_precision_score(ym[is_va], fit_lr(Xm[is_tr], ym[is_tr], C)(Xm[is_va]))
        val_rows.append({"model": "m_clip_probe", "C": C, "val_AP": ap}); print("m_clip_probe C", C, "val AP", round(ap, 3))
        if best is None or ap > best[0]:
            best = (ap, C)
    ap, C = best
    f = fit_lr(Xm[is_tr], ym[is_tr], C)
    m_te_ap = average_precision_score(ym[is_te], f(Xm[is_te]))
    evaluate("m_clip_probe", {"C": C}, f(Xb), tr_prints, tr_ft.y.values, f(Xt), te_prints, te_ft, ap,
             {"masamsa_test_AP": m_te_ap})

    # ---- m_clip_probe_bambu: Masamsa + Bambu frames ----
    # Bambu has ~58k frames vs ~1.1k Masamsa, so subsample Bambu normals to keep Masamsa from being drowned out
    rng = np.random.default_rng(0)
    best = None
    for C in (0.001, 0.01, 0.1):
        sub = np.where((yb == 1) | (rng.random(len(yb)) < 0.05))[0]
        p = fit_lr(np.vstack([Xm[is_tr], Xb[sub]]), np.r_[ym[is_tr], yb[sub]], C)(Xm[is_va])
        ap = average_precision_score(ym[is_va], p)
        val_rows.append({"model": "m_clip_probe_bambu", "C": C, "val_AP": ap}); print("m_clip_probe_bambu C", C, "val AP", round(ap, 3))
        if best is None or ap > best[0]:
            best = (ap, C)
    ap, C = best
    # out-of-fold predictions on the Bambu prints for calibrating the pause rule
    p_oof = np.zeros(len(yb))
    for tr_i, va_i in GroupKFold(5).split(Xb, yb, tr_ft.group.values):
        sub = tr_i[(yb[tr_i] == 1) | (rng.random(len(tr_i)) < 0.05)]
        p_oof[va_i] = fit_lr(np.vstack([Xm[is_tr], Xb[sub]]), np.r_[ym[is_tr], yb[sub]], C)(Xb[va_i])
    sub = np.where((yb == 1) | (rng.random(len(yb)) < 0.05))[0]
    f = fit_lr(np.vstack([Xm[is_tr], Xb[sub]]), np.r_[ym[is_tr], yb[sub]], C)
    m_te_ap = average_precision_score(ym[is_te], f(Xm[is_te]))
    p_cpb_te = evaluate("m_clip_probe_bambu", {"C": C}, p_oof, tr_prints, tr_ft.y.values, f(Xt), te_prints, te_ft, ap,
                        {"masamsa_test_AP": m_te_ap})
    p_cpb_cal = p_oof

    # ---- m_ensemble: average with CLIP zero-shot (no extra training) ----
    zs_b, zs_t = Xb[:, -1], Xt[:, -1]
    evaluate("m_ensemble", {"parts": "m_clip_probe_bambu + clip_zeroshot"}, (p_cpb_cal + zs_b) / 2, tr_prints,
             tr_ft.y.values, (f(Xt) + zs_t) / 2, te_prints, te_ft, ap)

    # ---- m_ft_resnet: fine-tune ResNet-18 on Masamsa ----
    # fine-tuning on the GPU isn't exactly repeatable, so by default I reuse the saved checkpoint
    if (CKPT / "m_ft_resnet.pt").exists() and "--retrain" not in sys.argv:
        old = pd.read_csv(OUT / "m_ft_resnet_validation.csv").sort_values("val_AP").iloc[-1]
        model = FT.build("full"); model.fc = nn.Linear(512, 2)
        model.load_state_dict(torch.load(CKPT / "m_ft_resnet.pt", map_location="cpu")); model = model.to(FT.dev)
        ap, lr, ep = old.val_AP, old.lr, int(old.best_epoch)
        print(f"reusing m_ft_resnet checkpoint (lr={lr}, epoch {ep}, val AP={ap:.3f})", flush=True)
    else:
        best = None
        for lr in (1e-4, 3e-4):
            model, ap, ep = finetune_masamsa(idx, lr)
            val_rows.append({"model": "m_ft_resnet", "lr": lr, "best_epoch": ep, "val_AP": ap})
            if best is None or ap > best[1]:
                best = (model, ap, lr, ep)
            else:
                del model
        model, ap, lr, ep = best
        torch.save(model.state_dict(), CKPT / "m_ft_resnet.pt")
    te_ds = Imgs([MB / f for f in idx.file[is_te]], ym[is_te], FT.eval_tf)
    m_te_ap = average_precision_score(ym[is_te], FT.predict(model, te_ds)[0])
    p_cal, _ = FT.predict(model, FT.Frames("train", tr_ft, FT.eval_tf))
    p_te, _ = FT.predict(model, FT.Frames("test", te_ft, FT.eval_tf))
    evaluate("m_ft_resnet", {"lr": lr, "epochs": ep}, p_cal, tr_prints, tr_ft.y.values, p_te, te_prints, te_ft, ap,
             {"masamsa_test_AP": m_te_ap})

    val = pd.DataFrame(val_rows)
    for name in val.model.unique():
        val[val.model == name].to_csv(OUT / f"{name}_validation.csv", index=False)


if __name__ == "__main__":
    main()
