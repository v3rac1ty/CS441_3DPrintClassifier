# frame-level and print-level metrics
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, confusion_matrix


def first_alarm(p, thr, m):
    """index of the first frame where p has been > thr for m frames in a row (None if never)"""
    run = 0
    for i, v in enumerate(p):
        run = run + 1 if v > thr else 0
        if run >= m:
            return i
    return None


def print_level(prints, probs, thr, m):
    """
    simulate the pause rule on every print.
    normal print: any alarm = false alarm.
    failed print: alarm before failure_start = false alarm (it would have paused a fine print),
                  alarm at/after start = detected (delay = alarm - start), no alarm = missed.
    returns a dict of per-print outcomes + summary numbers
    """
    out = []
    for r, p in zip(prints.itertuples(), probs):
        a = first_alarm(p, thr, m)
        failed = r.cls > 0
        if not failed:
            out.append(dict(print_id=r.print_id, failed=0, false_alarm=int(a is not None), detected=0, delay=np.nan, delay_frac=np.nan))
        else:
            early = a is not None and a < r.failure_start
            det = a is not None and not early
            d = (a - r.failure_start) if det else np.nan
            out.append(dict(print_id=r.print_id, failed=1, false_alarm=int(early), detected=int(det),
                            delay=d, delay_frac=d / r.n_frames if det else np.nan))
    return out


def summarize_prints(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    f, n = df[df.failed == 1], df[df.failed == 0]
    return {
        "n_prints": len(df), "n_failed": len(f),
        "detect_rate": f.detected.mean() if len(f) else np.nan,
        # false alarms per print = (alarms on good prints + early alarms on failed prints) / all prints
        "false_alarms_per_print": df.false_alarm.sum() / len(df),
        "false_alarm_rate_normal": n.false_alarm.mean() if len(n) else np.nan,
        "median_delay_frames": f.delay.median(),
        "median_delay_frac": f.delay_frac.median(),
    }


def frame_level(y, p_fail, y_type_pred, thr):
    """y: 0-4 true labels, p_fail: prob of failure, y_type_pred: predicted class 1-4 (type head)"""
    yb = (y > 0).astype(int)
    pred = (p_fail > thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yb, pred, average="binary", zero_division=0)
    # 5-class prediction = normal if below threshold, otherwise the type head's guess
    y5 = np.where(pred == 1, y_type_pred, 0)
    return {
        "AP": average_precision_score(yb, p_fail) if yb.any() else np.nan,
        "precision": pr, "recall": rc, "f1": f1,
        "confusion": confusion_matrix(y, y5, labels=[0, 1, 2, 3, 4]),
    }


def best_alarm_rule(prints, probs, max_fa_per_print=0.05, thrs=np.linspace(0.05, 0.95, 19), ms=(1, 2, 3, 5, 8)):
    """pick (thr, m) with the best detection rate while keeping false alarms <= 1 per 20 prints"""
    best, fallback = None, None
    for t in thrs:
        for m in ms:
            s = summarize_prints(print_level(prints, probs, t, m))
            key = (s["detect_rate"], -s["false_alarms_per_print"], -(s["median_delay_frames"] if s["median_delay_frames"] == s["median_delay_frames"] else 1e9))
            if s["false_alarms_per_print"] <= max_fa_per_print and (best is None or key > best[0]):
                best = (key, t, m)
            # if nothing meets the false alarm budget, take the best detect - false alarm tradeoff
            fk = s["detect_rate"] - s["false_alarms_per_print"]
            if fallback is None or fk > fallback[0]:
                fallback = (fk, t, m)
    return (best[1], best[2], True) if best else (fallback[1], fallback[2], False)
