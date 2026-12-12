# extra experiments tied to things from lecture. run after train_masamsa.py (it needs the *_raw.npz files)
#   1. CLIP kNN (lecture 20 lists 4 ways to adapt CLIP: zero-shot, linear probe, nearest neighbor, fine-tune.
#      I already had zero-shot and the probe, so this adds the nearest neighbor one). saved as a real model
#      (m_clip_knn) in results/per_model so it shows up in the main table.
#   2. moving median vs moving mean smoothing (lecture 11: the median is robust to outliers, the mean isn't)
#   3. learning curve: test AP vs how much Masamsa training data I use (lecture 13/17 plots like this)
#   4. results split up by failure type (lecture 22: disaggregated evaluation instead of one number)
#   5. t-SNE of the CLIP embeddings colored by data source, plus how easy it is to tell the sources apart
#      (lecture 5 for t-SNE, and it's a way to actually look at the domain gap I talk about in the report)
# the YouTube test prints are used for reporting here, but nothing in the main table is picked with them.
# 2-5 are analysis only and were run after the main results, so I keep them out of Table 1.
# usage: python src/lecture_extras.py          (everything)
#        python src/lecture_extras.py domain   (only part 5, the t-SNE + separability)
#        python src/lecture_extras.py types    (only part 4, after adding a model)
#        python src/lecture_extras.py sizes    (only the model-size figure, after train_yolo.py and resnet_sizes.py)
import json
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
import sys
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from config import RESULTS, CLASSES
from data import frame_table, load_feature_block
import train_masamsa as TM
from analysis import ORDER, NAMES, bootstrap_ap

PM = RESULTS / "per_model"
EX = RESULTS / "extras"
EX.mkdir(exist_ok=True)


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def fit_knn(X, y, k):
    # cosine similarity = dot product of unit vectors, so plain euclidean kNN on unit vectors ranks the same
    knn = KNeighborsClassifier(k, weights="distance").fit(unit(X), y)
    return lambda Z: knn.predict_proba(unit(Z))[:, 1]


def boot_diff(y, group, a, b, n=2000, seed=0):
    """paired bootstrap over prints for AP(a) - AP(b), same as analysis.py"""
    _, pair = bootstrap_ap(y, group, {"a": a, "b": b}, n, seed)
    return pair.AP_diff.iloc[0], pair.p_value.iloc[0]


def plot_by_type(bt):
    show = [m for m in ["rf_hand", "ft_full", "clip_zeroshot", "m_clip_probe", "m_clip_knn", "m_ft_resnet", "m_yolo_cls", "m_ensemble"]
            if m in set(bt.model)]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    types = ["spaghetti", "bed_detachment"]
    w = 0.8 / len(show)
    for i, m in enumerate(show):
        v = [bt[(bt.model == m) & (bt.failure_type == t)].frame_AP_vs_normal.iloc[0] for t in types]
        ax.bar(np.arange(len(types)) + i * w, v, w, label=NAMES[m], color=plt.cm.tab10(i))
    for j, t in enumerate(types):
        ch = bt[bt.failure_type == t].chance_AP.iloc[0]
        ax.hlines(ch, j - 0.05, j + 0.85, color="k", ls="--", lw=1)
    n = bt.drop_duplicates("failure_type").set_index("failure_type").n_prints
    ax.set_xticks(np.arange(len(types)) + 0.4 - w / 2, [f"{t} ({n[t]} prints)" for t in types])
    ax.set_ylabel("frame AP (this type vs normal frames)"); ax.set_title("Test AP by failure type (dashed = chance)", fontsize=9)
    ax.set_ylim(0, 1.2); ax.legend(fontsize=7, ncol=3, loc="upper center"); fig.tight_layout()
    return fig


def plot_learning_curve(lc, base):
    """lc = learning_curve.csv, base = test AP of the Bambu-only CLIP models (reference lines)"""
    agg = lc.groupby("frac").agg(n_fail=("n_failure_images", "mean"), ap=("test_AP", "mean"), ap_sd=("test_AP", "std"),
                                 det=("test_detect_rate", "mean"), det_sd=("test_detect_rate", "std")).fillna(0).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].errorbar(agg.n_fail, agg.ap, yerr=agg.ap_sd, marker="o", capsize=3, label="CLIP probe on Masamsa subsets")
    for m, ls in (("clip_zeroshot", "--"), ("clip_probe", ":")):
        ax[0].axhline(base[m], color="gray", ls=ls, lw=1, label=f"{NAMES[m]} ({base[m]:.2f})")
    ax[0].set_xscale("log"); ax[0].set_xlabel("Masamsa failure images used for training"); ax[0].set_ylabel("YouTube test AP")
    ax[0].legend(fontsize=7)
    ax[1].errorbar(agg.n_fail, agg.det, yerr=agg.det_sd, marker="o", capsize=3, color="C1")
    ax[1].set_xscale("log"); ax[1].set_xlabel("Masamsa failure images used for training"); ax[1].set_ylabel("failed test prints detected")
    fig.suptitle("Learning curve (mean ± sd over 5 random scene subsets)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_tsne(pts):
    """pts = tsne_points.csv (x, y, source, failure)"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for s, c in zip(sorted(pts.source.unique()), ["C0", "C2", "C3"]):
        q = pts[pts.source == s]
        ax[0].scatter(q.x, q.y, s=3, c=c, label=s, alpha=0.6)
    ax[0].legend(markerscale=4, fontsize=8); ax[0].set_title("CLIP embeddings colored by source", fontsize=9)
    n, f = pts[~pts.failure], pts[pts.failure]
    ax[1].scatter(n.x, n.y, s=3, c="lightgray", label="normal")
    ax[1].scatter(f.x, f.y, s=3, c="crimson", label="failure")
    ax[1].legend(markerscale=4, fontsize=8); ax[1].set_title("same points colored by label", fontsize=9)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    return fig


def plot_sizes(yolo, resnet):
    """test AP (with bootstrap CI) and Masamsa val AP vs number of parameters, for the YOLO26 and ResNet size sweeps"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for df, label, key, c, dy in ((resnet, "ResNet (fine-tuned on Masamsa)", "depth", "C5", -12), (yolo, "YOLO26-cls (fine-tuned on Masamsa)", "size", "C6", 4)):
        ax[0].errorbar(df.params_M, df.test_AP, yerr=[df.test_AP - df.test_AP_lo, df.test_AP_hi - df.test_AP],
                       marker="o", capsize=3, color=c, label=label)
        for x, yv, k in zip(df.params_M, df.test_AP, df[key]):
            ax[0].annotate(str(k), (x, yv), textcoords="offset points", xytext=(5, dy), fontsize=7, color=c)
        ax[1].plot(df.params_M, df.masamsa_val_AP, marker="o", color=c, label=label)
    ax[0].axhline(0.27, color="gray", ls="--", lw=1, label="chance (0.27)")
    ax[0].set_ylabel("YouTube test AP (95% CI)"); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=7, loc="lower right")
    ax[1].set_ylabel("Masamsa validation AP"); ax[1].set_ylim(0.95, 1.0)
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("parameters (millions)")
    fig.suptitle("Model size: in-domain validation stays ~0.99, transfer to new cameras does not", fontsize=9)
    fig.tight_layout()
    return fig


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=150); plt.close(fig)


def by_type(te_prints, y_te):
    """part 4: detection and frame AP split by failure type, for every model"""
    models = [m for m in ORDER if (PM / f"{m}_per_print.csv").exists()]
    bt = []
    for m in models:
        pp = pd.read_csv(PM / f"{m}_per_print.csv").merge(te_prints[["print_id", "cls"]], on="print_id")
        p = np.load(PM / f"{m}_preds.npz")["p"]
        for c in sorted(te_prints.cls[te_prints.cls > 0].unique()):
            sub = pp[pp.cls == c]
            mask = (y_te == 0) | (y_te == c)
            bt.append({"model": m, "failure_type": CLASSES[c], "n_prints": len(sub), "detected": int(sub.detected.sum()),
                       "detect_rate": sub.detected.mean(), "frame_AP_vs_normal": average_precision_score(y_te[mask] == c, p[mask]),
                       "chance_AP": (y_te[mask] == c).mean()})
    bt = pd.DataFrame(bt); bt.to_csv(RESULTS / "test_by_failure_type.csv", index=False)
    save(plot_by_type(bt), "fig_by_failure_type")


def domain_gap(Eb, Em, Et, tr_ft, te_ft, idx):
    """part 5: t-SNE of the three image sources + how well a linear classifier can tell them apart"""
    rng = np.random.default_rng(1)
    ym, y_te = idx.label.values, te_ft.y.values

    def sample(y, k):
        # keep the failure frames represented, otherwise they'd be <1% of the Bambu sample
        f_i, n_i = np.where(y > 0)[0], np.where(y == 0)[0]
        f_i = rng.choice(f_i, min(len(f_i), k // 4), replace=False)
        n_i = rng.choice(n_i, min(len(n_i), k - len(f_i)), replace=False)
        return np.r_[f_i, n_i]
    sb, st = sample(tr_ft.y.values, 1500), sample(y_te, 1500)
    E = np.vstack([Eb[sb], Em, Et[st]])
    src = np.array(["Bambu (train)"] * len(sb) + ["Masamsa (train)"] * len(Em) + ["YouTube (test)"] * len(st))
    lab = np.r_[tr_ft.y.values[sb] > 0, ym > 0, y_te[st] > 0]
    Z = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(unit(E)))
    pts = pd.DataFrame({"x": Z[:, 0], "y": Z[:, 1], "source": src, "failure": lab})
    pts.to_csv(EX / "tsne_points.csv", index=False)
    save(plot_tsne(pts), "fig_tsne_clip")

    # if a linear classifier can tell two sources apart, the images look systematically different (domain gap).
    # grouped by print/scene so it can't just memorize one video.
    gb, gt, gm = tr_ft.group.values[sb], te_ft.group.values[st] + 10000, idx.scene.values + 20000
    sep = []
    for name, (A, ga), (B, gb2) in [("Bambu vs YouTube test", (Eb[sb], gb), (Et[st], gt)),
                                     ("Masamsa vs YouTube test", (Em, gm), (Et[st], gt)),
                                     ("Bambu vs Masamsa", (Eb[sb], gb), (Em, gm))]:
        X = np.vstack([A, B]); yy = np.r_[np.zeros(len(A)), np.ones(len(B))]; g = np.r_[ga, gb2]
        pred = np.zeros(len(yy))
        for a_i, b_i in GroupKFold(5).split(X, yy, g):
            sc = StandardScaler().fit(X[a_i])
            clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000).fit(sc.transform(X[a_i]), yy[a_i])
            pred[b_i] = clf.predict(sc.transform(X[b_i]))
        sep.append({"pair": name, "balanced_accuracy": balanced_accuracy_score(yy, pred)})
    sep = pd.DataFrame(sep); sep.to_csv(EX / "domain_separability.csv", index=False)
    print(sep.to_string(index=False))


def main():
    tr_prints, tr_ft = frame_table("train")
    te_prints, te_ft = frame_table("test")
    idx, Xm = TM.masamsa_feats()
    ym = idx.label.values
    is_tr, is_va, is_te = (idx.split == "train").values, (idx.split == "val").values, (idx.split == "test").values
    Eb = load_feature_block("train", tr_prints, "clip")
    Et = load_feature_block("test", te_prints, "clip")
    zs_b = load_feature_block("train", tr_prints, "clip_zs")[:, 0]
    zs_t = load_feature_block("test", te_prints, "clip_zs")[:, 0]
    Em = Xm[:, :-1]
    y_te = te_ft.y.values
    if sys.argv[1:] == ["sizes"]:
        save(plot_sizes(pd.read_csv(EX / "yolo_sizes.csv"), pd.read_csv(EX / "resnet_sizes.csv")), "fig_model_size")
        return
    if sys.argv[1:] == ["domain"]:
        domain_gap(Eb, Em, Et, tr_ft, te_ft, idx)
        return
    if sys.argv[1:] == ["types"]:
        by_type(te_prints, y_te)
        return

    # ---------- 1. CLIP kNN trained on Masamsa ----------
    val_rows, best = [], None
    for k in (5, 15, 45):
        ap = average_precision_score(ym[is_va], fit_knn(Em[is_tr], ym[is_tr], k)(Em[is_va]))
        val_rows.append({"model": "m_clip_knn", "k": k, "val_AP": ap}); print("m_clip_knn k", k, "val AP", round(ap, 3))
        if best is None or ap > best[0]:
            best = (ap, k)
    ap, k = best
    f = fit_knn(Em[is_tr], ym[is_tr], k)
    pd.DataFrame(val_rows).to_csv(PM / "m_clip_knn_validation.csv", index=False)
    TM.evaluate("m_clip_knn", {"k": k}, f(Eb), tr_prints, tr_ft.y.values, f(Et), te_prints, te_ft, ap,
                {"masamsa_test_AP": average_precision_score(ym[is_te], f(Em[is_te]))})

    # ---------- 2. moving mean vs moving median ----------
    raw = {"clip_zeroshot": (zs_b, zs_t)}
    for name in ["m_clip_probe", "m_clip_probe_bambu", "m_ft_resnet", "m_ensemble", "m_clip_knn"]:
        z = np.load(PM / f"{name}_raw.npz")
        raw[name] = (z["p_cal"], z["p_te"])
    rows = []
    for name, (pc, pt) in raw.items():
        sm = {}
        for kind in ("mean", "median"):
            r = TM.evaluate(name, {}, pc, tr_prints, tr_ft.y.values, pt, te_prints, te_ft, np.nan,
                            kinds=(kind,), save=False, verbose=False)
            hp = json.loads(r["hp"])
            sm[kind] = TM.smooth(pt, te_prints, hp["win"], kind)
            rows.append({"model": name, "smoothing": kind, "win": hp["win"], "test_AP": r["test_AP"],
                         "detected": round(r["test_detect_rate"] * r["test_n_failed"]),
                         "false_alarm_normal": round(r["test_false_alarm_rate_normal"] * (r["test_n_prints"] - r["test_n_failed"])),
                         "median_delay_frac": r["test_median_delay_frac"]})
        d, p = boot_diff(y_te, te_ft.group.values, sm["median"], sm["mean"])
        rows[-1].update({"AP_diff_vs_mean": d, "p_value": p})
        print(pd.DataFrame(rows[-2:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(EX / "smoothing_mean_vs_median.csv", index=False)

    # ---------- 3. learning curve on Masamsa training scenes ----------
    rng = np.random.default_rng(0)
    tr_scenes = idx.scene[is_tr].unique()
    lc = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        for seed in range(5 if frac < 1 else 1):
            pick = set(rng.choice(tr_scenes, max(2, round(frac * len(tr_scenes))), replace=False)) if frac < 1 else set(tr_scenes)
            use = is_tr & idx.scene.isin(pick).values
            if len(set(ym[use])) < 2:
                continue
            best = None
            for C in (0.001, 0.01, 0.1, 1.0):
                g = TM.fit_lr(Xm[use], ym[use], C)
                a = average_precision_score(ym[is_va], g(Xm[is_va]))
                if best is None or a > best[0]:
                    best = (a, C, g)
            a, C, g = best
            Xb = np.hstack([Eb, zs_b[:, None]]); Xt = np.hstack([Et, zs_t[:, None]])
            r = TM.evaluate("lc", {"C": C}, g(Xb), tr_prints, tr_ft.y.values, g(Xt), te_prints, te_ft, a,
                            save=False, verbose=False)
            lc.append({"frac": frac, "seed": seed, "n_scenes": len(pick), "n_images": int(use.sum()),
                       "n_failure_images": int(ym[use].sum()), "C": C, "masamsa_val_AP": a, "test_AP": r["test_AP"],
                       "test_detect_rate": r["test_detect_rate"], "test_false_alarm_rate_normal": r["test_false_alarm_rate_normal"]})
            print(lc[-1], flush=True)
    lc = pd.DataFrame(lc); lc.to_csv(EX / "learning_curve.csv", index=False)
    save(plot_learning_curve(lc, pd.read_csv(RESULTS / "test_results_all.csv").set_index("model").test_AP), "fig_learning_curve")

    # ---------- 4. results by failure type ----------
    by_type(te_prints, y_te)

    # ---------- 5. domain gap ----------
    domain_gap(Eb, Em, Et, tr_ft, te_ft, idx)

if __name__ == "__main__":
    main()
