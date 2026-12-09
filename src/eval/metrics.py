"""Point-wise and event-level evaluation of anomaly detectors on imbalanced data (accuracy is not reported)."""
import numpy as np
from sklearn.metrics import average_precision_score

from src.common import config as C


def runs(a):
    """Contiguous runs of True/1 as (start, end) inclusive index pairs."""
    a = np.asarray(a).astype(int)
    d = np.diff(np.r_[0, a, 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def pointwise(y, pred):
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp, fn, tn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-12), fpr=fp / max(fp + tn, 1))


def point_adjust(y, pred):
    """Point-adjust protocol (reported only as a secondary, optimistic figure)."""
    pred = np.asarray(pred).astype(bool).copy()
    for s, e in runs(y):
        if pred[s:e + 1].any():
            pred[s:e + 1] = True
    return pred


def event_level(y, pred, tol: int = 5, step_min: float = C.STEP_MIN):
    """Event = labelled anomaly segment. Detected if any flag falls inside [start, end + tol].
    Time-to-detection = first such flag - segment start (0 if a flag run already covers the start)."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(bool)
    segs, alerts = runs(y), runs(pred)
    ttd, detected = [], 0
    for s, e in segs:
        hit = np.flatnonzero(pred[s:e + tol + 1])
        if hit.size:
            detected += 1
            ttd.append(hit[0] * step_min)
    tp_alerts = sum(any(a0 <= e + tol and a1 >= s for s, e in segs) for a0, a1 in alerts)
    days = max(len(y) * step_min / 1440.0, 1e-9)
    return dict(
        n_events=len(segs), event_recall=detected / max(len(segs), 1),
        alert_precision=tp_alerts / max(len(alerts), 1), n_alerts=len(alerts),
        false_alerts_per_day=(len(alerts) - tp_alerts) / days,
        median_ttd_min=float(np.median(ttd)) if ttd else np.nan,
        p90_ttd_min=float(np.percentile(ttd, 90)) if ttd else np.nan,
    )


def evaluate(y, pred, scores=None, tol: int = 5):
    y = np.asarray(y).astype(int)
    out = pointwise(y, pred)
    out["pa_f1"] = pointwise(y, point_adjust(y, pred))["f1"]
    out.update(event_level(y, pred, tol))
    if scores is not None and y.sum() > 0 and not np.isnan(scores).all():
        out["pr_auc"] = float(average_precision_score(y, np.nan_to_num(np.asarray(scores, dtype=float))))
    else:
        out["pr_auc"] = np.nan
    return out
