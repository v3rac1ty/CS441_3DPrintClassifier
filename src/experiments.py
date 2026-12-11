# main experiment script: KNN baseline, random forest baseline, CNN linear probe, CNN temporal probe
# 1) 5-fold cross validation on the training prints (split by whole print) to pick hyperparameters
# 2) pick the pause rule (threshold + consecutive frames) on the out-of-fold predictions
# 3) refit on all training prints and run once on the held-out test prints
# usage: python src/experiments.py
import json
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from data import frame_table, load_feature_block
from metrics import best_alarm_rule, print_level, summarize_prints, frame_level
from config import RESULTS

SEED = 0


# ---------- feature builders (each returns a frame x feature matrix for a split) ----------
def hand_feats(split, prints):
    return {k: load_feature_block(split, prints, k) for k in ["pix", "hist", "edge", "diff"]}


def temporal(emb, prints, lag):
    """[e_t, e_t - e_(t-lag)] computed inside each print (so we never look across prints)"""
    out, start = [], 0
    for n in prints["n_frames"]:
        e = emb[start:start + n]
        prev = e[np.maximum(np.arange(n) - lag, 0)]
        out.append(np.hstack([e, e - prev]))
        start += n
    return np.vstack(out)


# ---------- models ----------
def make_model(name, hp):
    if name == "knn_pca":
        return make_pipeline(StandardScaler(), PCA(hp["pca"], random_state=SEED),
                             KNeighborsClassifier(hp["k"], weights="distance"))
    if name == "rf_hand":
        return RandomForestClassifier(n_estimators=200, max_depth=hp["depth"], min_samples_leaf=hp["leaf"],
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    if name in ("probe", "probe_temporal", "clip_probe", "clip_temporal"):
        return make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], class_weight="balanced", max_iter=3000))


def smooth(v, prints, win):
    """causal moving average inside each print (only looks backwards, so it could run live)"""
    out, s = [], 0
    for n in prints["n_frames"]:
        x = v[s:s + n]; c = np.cumsum(np.insert(x, 0, 0))
        idx = np.arange(n); lo = np.maximum(idx - win + 1, 0)
        out.append((c[idx + 1] - c[lo]) / (idx + 1 - lo)); s += n
    return np.concatenate(out)


def X_for(name, hp, F, prints):
    if name == "knn_pca":
        return F["pix"]
    if name == "rf_hand":
        # pixels get PCA'd inside the fold (see fit_predict) so here just the other blocks
        return np.hstack([F["pix"], F["hist"], F["edge"], F["diff"]])
    if name == "probe":
        return F["cnn"]
    if name == "probe_temporal":
        return temporal(F["cnn"], prints, hp["lag"])
    if name == "clip_zeroshot":
        return smooth(F["clip_zs"][:, 0], prints, hp["win"])[:, None]
    if name == "clip_probe":
        return np.hstack([F["clip"], F["clip_zs"]])
    if name == "clip_temporal":
        return np.hstack([temporal(F["clip"], prints, hp["lag"]), F["clip_zs"]])
    if name == "anomaly":
        # just the change part of the temporal features: e_t - e_(t-lag)
        return temporal(F["cnn"], prints, hp["lag"])[:, 512:]


def anomaly_predict(hp, Xtr, ytr, Xte, gte, Xtr_groups):
    """
    one-class / novelty model: learn what NORMAL layer-to-layer change looks like (from normal frames only),
    then score how unusual each new frame's change is. needs no failure labels at all, which matters
    because the training set only has a handful of failed prints.
    scores are normalized per print with a causal running median (only uses frames seen so far,
    so it could run live) to cancel out camera/printer differences, then mapped to [0,1] using the
    distribution of normal training scores.
    """
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(SEED)
    norm_idx = np.where(ytr == 0)[0]
    fit_idx = rng.choice(norm_idx, min(20000, len(norm_idx)), replace=False)
    sc = StandardScaler().fit(Xtr[fit_idx])
    pca = PCA(64, random_state=SEED).fit(sc.transform(Xtr[fit_idx]))
    Z = lambda X: pca.transform(sc.transform(X))
    nn = NearestNeighbors(n_neighbors=hp["k"]).fit(Z(Xtr[fit_idx]))

    def raw(X):
        d, _ = nn.kneighbors(Z(X))
        return d.mean(1)

    def causal_norm(s, groups):
        out = np.empty_like(s)
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            v = s[idx]
            run_med = np.array([np.median(v[:max(i + 1, 10)]) for i in range(len(v))])
            out[idx] = v / (run_med + 1e-6)
        return out

    # reference distribution = normalized scores of other normal training frames (not the fitted ones)
    ref_idx = np.setdiff1d(norm_idx, fit_idx)
    ref_idx = ref_idx if len(ref_idx) > 1000 else norm_idx
    ref = np.sort(causal_norm(raw(Xtr[ref_idx]), Xtr_groups[ref_idx]))
    s = causal_norm(raw(Xte), gte)
    p = np.searchsorted(ref, s) / len(ref)
    return p, np.ones(len(p), int)   # no failure type for the unsupervised model (guess spaghetti)


def fit_predict(name, hp, Xtr, ytr, Xte):
    """returns p_fail (prob of any failure) and the predicted failure type (1-4) for each test frame"""
    if name == "clip_zeroshot":
        # no training at all: the score is CLIP's text-prompt probability of a failure
        return Xte[:, 0], np.ones(len(Xte), int)
    if name == "rf_hand":
        # compress the raw pixel block with PCA fit on the training fold only
        npix = 48 * 48
        pca = PCA(50, random_state=SEED).fit(Xtr[:, :npix])
        Xtr = np.hstack([pca.transform(Xtr[:, :npix]), Xtr[:, npix:]])
        Xte = np.hstack([pca.transform(Xte[:, :npix]), Xte[:, npix:]])
    if name == "knn_pca":
        # knn has no class weights, so balance by subsampling normal frames to 3x the failure frames
        rng = np.random.default_rng(SEED)
        fail, norm = np.where(ytr > 0)[0], np.where(ytr == 0)[0]
        keep = np.concatenate([fail, rng.choice(norm, min(len(norm), 3 * max(len(fail), 1)), replace=False)])
        Xtr, ytr = Xtr[keep], ytr[keep]
    m = make_model(name, hp).fit(Xtr, ytr)
    P = np.zeros((len(Xte), 5))
    P[:, m.classes_] = m.predict_proba(Xte)
    p_fail = 1 - P[:, 0]
    y_type = 1 + P[:, 1:].argmax(1)
    return p_fail, y_type


GRIDS = {
    "knn_pca": [{"pca": p, "k": k} for p in (20, 50) for k in (5, 15, 45)],
    "rf_hand": [{"depth": d, "leaf": l} for d in (8, None) for l in (5, 20)],
    "probe": [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)],
    "probe_temporal": [{"C": c, "lag": lag} for c in (0.001, 0.01, 0.1) for lag in (5, 15, 30)],
    "anomaly": [{"k": k, "lag": lag} for k in (5, 20) for lag in (5, 15, 30)],
    "clip_zeroshot": [{"win": w} for w in (1, 5, 15)],
    "clip_probe": [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)],
    "clip_temporal": [{"C": c, "lag": lag} for c in (0.001, 0.01, 0.1) for lag in (5, 15, 30)],
}


def split_by_print(arr, prints):
    out, s = [], 0
    for n in prints["n_frames"]:
        out.append(arr[s:s + n]); s += n
    return out


def cross_val(name, hp, F, prints, ft, folds=5):
    X, y, g = X_for(name, hp, F, prints), ft["y"].values, ft["group"].values
    p_oof, t_oof = np.zeros(len(y)), np.zeros(len(y), int)
    for tr, va in GroupKFold(folds).split(X, y, g):
        if name == "anomaly":
            p_oof[va], t_oof[va] = anomaly_predict(hp, X[tr], y[tr], X[va], g[va], g[tr])
        else:
            p_oof[va], t_oof[va] = fit_predict(name, hp, X[tr], y[tr], X[va])
    return p_oof, t_oof


def main():
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    Ftr = hand_feats("train", tr_prints); Ftr["cnn"] = load_feature_block("train", tr_prints, "cnn")
    Fte = hand_feats("test", te_prints); Fte["cnn"] = load_feature_block("test", te_prints, "cnn")
    import sys
    if any(a.startswith("clip") for a in sys.argv[1:]):
        for F, sp, pr in [(Ftr, "train", tr_prints), (Fte, "test", te_prints)]:
            F["clip"] = load_feature_block(sp, pr, "clip"); F["clip_zs"] = load_feature_block(sp, pr, "clip_zs")
    print(f"train: {len(tr_prints)} prints / {len(tr_ft)} frames ({(tr_ft.y > 0).sum()} failure frames)")
    print(f"test:  {len(te_prints)} prints / {len(te_ft)} frames ({(te_ft.y > 0).sum()} failure frames)")

    import sys
    todo = sys.argv[1:] or list(GRIDS)
    for name in todo:
        grid = GRIDS[name]
        val_rows, test_rows, per_print, preds = [], [], [], {}
        # --- validation: pick hyperparameters by out-of-fold frame AP ---
        best = None
        for hp in grid:
            p, t = cross_val(name, hp, Ftr, tr_prints, tr_ft)
            ap = average_precision_score(tr_ft.y > 0, p)
            val_rows.append({"model": name, **{k: str(v) for k, v in hp.items()}, "val_AP": ap})
            print(name, hp, f"val AP={ap:.3f}")
            if best is None or ap > best[0]:
                best = (ap, hp, p, t)
        ap, hp, p_oof, t_oof = best
        # --- pick the pause rule on the out-of-fold predictions ---
        thr, m, met = best_alarm_rule(tr_prints, split_by_print(p_oof, tr_prints))
        val_print = summarize_prints(print_level(tr_prints, split_by_print(p_oof, tr_prints), thr, m))
        # --- refit on all training prints, test once ---
        if name == "anomaly":
            p_te, t_te = anomaly_predict(hp, X_for(name, hp, Ftr, tr_prints), tr_ft.y.values,
                                         X_for(name, hp, Fte, te_prints), te_ft.group.values, tr_ft.group.values)
        else:
            p_te, t_te = fit_predict(name, hp, X_for(name, hp, Ftr, tr_prints), tr_ft.y.values,
                                     X_for(name, hp, Fte, te_prints))
        fl = frame_level(te_ft.y.values, p_te, t_te, thr)
        pl_rows = print_level(te_prints, split_by_print(p_te, te_prints), thr, m)
        pl = summarize_prints(pl_rows)
        preds[name] = {"p": p_te, "t": t_te}
        per_print += [{"model": name, **r} for r in pl_rows]
        test_rows.append({"model": name, "hp": json.dumps(hp, default=str), "thr": thr, "m": m, "fa_budget_met_on_val": met,
                          "val_AP": ap, "val_detect": val_print["detect_rate"], "val_fa_per_print": val_print["false_alarms_per_print"],
                          "test_AP": fl["AP"], "test_precision": fl["precision"], "test_recall": fl["recall"], "test_f1": fl["f1"],
                          **{f"test_{k}": v for k, v in pl.items()}})
        np.savetxt(RESULTS / f"confusion_{name}.csv", fl["confusion"], fmt="%d", delimiter=",")
        print(test_rows[-1])
        out = RESULTS / "per_model"; out.mkdir(exist_ok=True)
        pd.DataFrame(val_rows).to_csv(out / f"{name}_validation.csv", index=False)
        pd.DataFrame(test_rows).to_csv(out / f"{name}_test.csv", index=False)
        pd.DataFrame(per_print).to_csv(out / f"{name}_per_print.csv", index=False)
        np.savez(out / f"{name}_preds.npz", p=preds[name]["p"], t=preds[name]["t"], y=te_ft.y.values, group=te_ft.group.values)


if __name__ == "__main__":
    main()
