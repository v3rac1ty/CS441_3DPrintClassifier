# makes the report figures + significance tests from the saved test predictions
# usage: python src/analysis.py
import json
import numpy as np
import pandas as pd
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")   # no window when run as a script; the notebook shows the figures inline
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
from data import load_prints
from config import RESULTS, CLASSES
from metrics import print_level, summarize_prints

NAMES = {"knn_pca": "KNN (PCA pixels)", "rf_hand": "Random forest (hand features)",
         "probe": "ResNet-18 linear probe", "probe_temporal": "ResNet-18 temporal probe",
         "ft_layer2": "Fine-tuned ResNet-18 (to layer2)", "ft_layer3": "Fine-tuned ResNet-18 (to layer3)",
         "ft_full": "Fine-tuned ResNet-18 (full)", "anomaly": "Normal-change novelty model", "clip_zeroshot": "CLIP zero-shot (text prompts)", "clip_probe": "CLIP linear probe", "clip_temporal": "CLIP temporal probe",
         "m_clip_probe": "CLIP probe trained on Masamsa", "m_clip_probe_bambu": "CLIP probe on Masamsa + Bambu",
         "m_ft_resnet": "ResNet-18 fine-tuned on Masamsa", "m_clip_knn": "CLIP kNN on Masamsa", "m_yolo_cls": "YOLO26 classifier on Masamsa", "m_ensemble": "Ensemble: Masamsa+Bambu probe + zero-shot"}


ORDER = ["knn_pca", "rf_hand", "probe", "probe_temporal", "anomaly", "clip_zeroshot", "clip_probe", "clip_temporal", "ft_layer2", "ft_layer3", "ft_full",
         "m_clip_probe", "m_clip_probe_bambu", "m_clip_knn", "m_ft_resnet", "m_yolo_cls", "m_ensemble"]


def load_preds():
    d = RESULTS / "per_model"
    P, y, group = {}, None, None
    for k in ORDER:
        f = d / f"{k}_preds.npz"
        if f.exists():
            a = np.load(f)
            P[k], y, group = a["p"], a["y"], a["group"]
    return y, group, P


def load_tables():
    d = RESULTS / "per_model"
    res = pd.concat([pd.read_csv(d / f"{k}_test.csv") for k in ORDER if (d / f"{k}_test.csv").exists()], ignore_index=True)
    pp = pd.concat([pd.read_csv(d / f"{k}_per_print.csv") for k in ORDER if (d / f"{k}_per_print.csv").exists()], ignore_index=True)
    res.to_csv(RESULTS / "test_results_all.csv", index=False)
    return res, pp


def bootstrap_ap(y, group, P, n=2000, seed=0):
    """resample whole test prints with replacement -> CI for each model's AP and for pairwise differences"""
    rng = np.random.default_rng(seed)
    g_ids = np.unique(group)
    idx_by_g = {g: np.where(group == g)[0] for g in g_ids}
    names = list(P)
    samples = {k: [] for k in names}
    for _ in range(n):
        pick = rng.choice(g_ids, len(g_ids), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        yb = y[idx] > 0
        if yb.all() or not yb.any():
            continue
        for k in names:
            samples[k].append(average_precision_score(yb, P[k][idx]))
    S = {k: np.array(v) for k, v in samples.items()}
    rows = []
    for k in names:
        rows.append({"model": k, "AP": average_precision_score(y > 0, P[k]),
                     "AP_lo": np.percentile(S[k], 2.5), "AP_hi": np.percentile(S[k], 97.5)})
    pair = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = S[a] - S[b]
            # two-sided bootstrap p-value for "no difference"
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            pair.append({"model_a": a, "model_b": b, "AP_diff": d.mean(), "lo": np.percentile(d, 2.5),
                         "hi": np.percentile(d, 97.5), "p_value": min(p, 1.0)})
    return pd.DataFrame(rows), pd.DataFrame(pair)


def mcnemar_prints(per_print, a, b):
    """exact mcnemar test on print-level correct/incorrect (detected failure or no false alarm on a normal print)"""
    from scipy.stats import binomtest
    def correct(df):
        return np.where(df.failed == 1, df.detected == 1, df.false_alarm == 0).astype(int)
    A = per_print[per_print.model == a].sort_values("print_id")
    B = per_print[per_print.model == b].sort_values("print_id")
    ca, cb = correct(A), correct(B)
    n01, n10 = int(((ca == 1) & (cb == 0)).sum()), int(((ca == 0) & (cb == 1)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


# ---------- figures (each returns a matplotlib figure so the notebook can draw them inline) ----------

def plot_pr(y, P):
    """figure 1: precision-recall curves on the test set"""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.set_prop_cycle(color=plt.cm.tab20(np.linspace(0, 1, 20)))
    for k in P:
        pr, rc, _ = precision_recall_curve(y > 0, P[k])
        ax.plot(rc, pr, label=f"{NAMES.get(k, k)} (AP={average_precision_score(y > 0, P[k]):.2f})")
    ax.axhline((y > 0).mean(), color="gray", ls="--", lw=1, label="chance")
    ax.set_xlabel("recall (failure frames)"); ax.set_ylabel("precision"); ax.set_title("Test set precision-recall (frame level)")
    ax.legend(fontsize=7); fig.tight_layout()
    return fig


def plot_ap_ci(ci):
    """figure 2: test AP with bootstrap CIs"""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    order = ci.sort_values("AP")
    ax.barh([NAMES.get(k, k) for k in order.model], order.AP,
            xerr=[order.AP - order.AP_lo, order.AP_hi - order.AP], color="#4C72B0", capsize=3)
    ax.set_xlabel("test AP (95% bootstrap CI over prints)"); ax.set_xlim(0, 1); fig.tight_layout()
    return fig


def split_prints(p, prints):
    start = np.cumsum([0] + list(prints.n_frames))
    return [p[start[g]:start[g + 1]] for g in range(len(prints))]


def plot_timelines(p, name, thr, prints):
    """figure 4: failure probability over time for a few test prints"""
    show = list(prints[prints.cls > 0].print_id[:4]) + list(prints[prints.cls == 0].print_id[:2])
    per = split_prints(p, prints)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharey=True)
    for ax, pid in zip(axes.ravel(), show):
        g = prints.index[prints.print_id == pid][0]
        ax.plot(per[g], lw=1); ax.axhline(thr, color="r", ls=":", lw=1)
        fs = prints.failure_start[g]
        if fs >= 0:
            ax.axvline(fs, color="k", ls="--", lw=1)
        ax.set_title(f"{pid} ({CLASSES[prints.cls[g]]})", fontsize=9); ax.set_ylim(0, 1)
    fig.supxlabel("frame (≈ layer)"); fig.supylabel("p(failure)")
    fig.suptitle(f"{NAMES.get(name, name)}: dashed = labeled failure start, dotted = alarm threshold", fontsize=9)
    fig.tight_layout()
    return fig


def plot_confusion(cm, name):
    """confusion matrix of failure TYPE predictions (frames)"""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(5), CLASSES, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(5), CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{NAMES.get(name, name)} (frames)", fontsize=9)
    fig.tight_layout()
    return fig


TRADEOFF_MODELS = ["rf_hand", "probe_temporal", "ft_layer2", "clip_zeroshot", "clip_probe",
                   "m_clip_probe", "m_clip_probe_bambu", "m_ft_resnet", "m_yolo_cls", "m_ensemble"]


def print_tradeoff(P, prints, models=TRADEOFF_MODELS, m=3):
    """print-level detection vs false alarms for every threshold (alarm = m frames in a row)"""
    rows = []
    for k in [k for k in models if k in P]:
        per = split_prints(P[k], prints)
        for thr in np.linspace(0.02, 0.98, 49):
            rows.append({"model": k, "thr": thr, **summarize_prints(print_level(prints, per, thr, m))})
    return pd.DataFrame(rows)


def plot_tradeoff(tradeoff):
    """figure 3: the trade-off curve from print_tradeoff()"""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.set_prop_cycle(color=plt.cm.tab10(np.linspace(0, 1, 10)))
    for k, g in tradeoff.groupby("model", sort=False):
        pts = sorted(set(zip(g.false_alarm_rate_normal, g.detect_rate)))
        ax.step([a for a, b in pts], [b for a, b in pts], where="post", label=NAMES.get(k, k))
    ax.set_xlabel("fraction of normal test prints with a false alarm"); ax.set_ylabel("fraction of failed test prints detected")
    ax.set_title("Print-level trade-off on the test set (alarm = 3 frames in a row)", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout()
    return fig


def best_typed_model(ci):
    typed = [k for k in ci.sort_values("AP").model if (RESULTS / f"confusion_{k}.csv").exists() and k != "clip_zeroshot"]
    return typed[-1]


def main():
    y, group, P = load_preds()
    ci, pair = bootstrap_ap(y, group, P)
    ci.to_csv(RESULTS / "test_ap_bootstrap.csv", index=False)
    pair.to_csv(RESULTS / "test_ap_pairwise.csv", index=False)
    print(ci.to_string()); print(pair.to_string())

    # print-level mcnemar between every pair of models
    res, pp = load_tables()
    models = list(pp.model.unique())
    mc = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            n01, n10, p = mcnemar_prints(pp, a, b)
            mc.append({"model_a": a, "model_b": b, "a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": p})
    pd.DataFrame(mc).to_csv(RESULTS / "test_print_mcnemar.csv", index=False)

    prints = load_prints("test")
    best = ci.sort_values("AP").model.iloc[-1]
    thr = float(res[res.model == best].thr.iloc[0])
    bt = best_typed_model(ci)
    tradeoff = print_tradeoff(P, prints)
    tradeoff.to_csv(RESULTS / "test_print_tradeoff.csv", index=False)
    figs = {"fig_pr_curves": plot_pr(y, P), "fig_ap_ci": plot_ap_ci(ci),
            "fig_timelines": plot_timelines(P[best], best, thr, prints),
            "fig_confusion": plot_confusion(np.loadtxt(RESULTS / f"confusion_{bt}.csv", delimiter=","), bt),
            "fig_print_tradeoff": plot_tradeoff(tradeoff)}
    for name, fig in figs.items():
        fig.savefig(RESULTS / f"{name}.png", dpi=150); plt.close(fig)
    print("best model:", best)


if __name__ == "__main__":
    main()
