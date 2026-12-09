"""Detectors, thresholds, per-machine stateful scorer and alert policy (no I/O, fully unit-testable).

Detectors (higher score = more anomalous):
  z     rolling Z-score of the newest value against its 15-min window, max over metrics
  ewma  EWMA control-chart statistic against training mean/std, max over metrics
  if    Isolation Forest on the window feature vector (primary ML model)
  ae    autoencoder reconstruction error (optional; sklearn MLPRegressor trained to reconstruct its input)
"""
from collections import deque

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.common import config as C
from src.common.features import blocks, feature_names, window_features

DETECTORS = ("z", "ewma", "if", "ae")


# --------------------------------------------------------------------------- raw scores
def ewma_scan(last: np.ndarray, lam: float, state=None):
    """S_t = lam*x_t + (1-lam)*S_{t-1}, S_0 = x_0 (or the carried-over state). Returns (S, final_state)."""
    S = np.empty_like(last, dtype=float)
    s = state
    for t in range(len(last)):
        s = last[t].astype(float).copy() if s is None else lam * last[t] + (1.0 - lam) * s
        S[t] = s
    return S, s


def zscore_raw(last, mean, std, eps: float = C.EPS):
    return np.abs((last - mean) / (std + eps)).max(axis=1)


def ewma_raw(S, mu0, sd0, lam: float):
    c = np.sqrt(lam / (2.0 - lam))  # asymptotic std factor of an EWMA statistic
    return (np.abs(S - mu0) / (np.maximum(sd0, C.SD_FLOOR) * c)).max(axis=1)


def fit_bundle(machine: str, X_train: np.ndarray, metrics, seed: int = 42, with_ae: bool = True) -> dict:
    """Fit scaler + Isolation Forest (+ autoencoder) + EWMA baseline on the training partition only."""
    feat_cols = feature_names(metrics)
    F = window_features(X_train, metrics).dropna()
    scaler = StandardScaler().fit(F[feat_cols].to_numpy())
    Z = scaler.transform(F[feat_cols].to_numpy())
    iforest = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Z)
    ae = None
    if with_ae:
        rng = np.random.RandomState(seed)
        sub = rng.choice(len(Z), size=min(len(Z), 20000), replace=False)
        ae = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu", max_iter=200,
                          early_stopping=True, random_state=seed).fit(Z[sub], Z[sub])
    last = np.asarray(X_train)[:, list(metrics)]
    return dict(
        machine=machine, metrics=[int(j) for j in metrics], feat_cols=feat_cols, scaler=scaler,
        iforest=iforest, ae=ae, mu0=last.mean(axis=0), sd0=np.maximum(last.std(axis=0), C.SD_FLOOR),
        lam=C.EWMA_LAMBDA, thresholds={}, sklearn_version=sklearn.__version__,
    )


def compute_scores(bundle: dict, F: pd.DataFrame, ewma_state=None):
    """Score window-feature rows (no NaN allowed). Returns (DataFrame, new_ewma_state)."""
    metrics = bundle["metrics"]
    last, mean, std, _, _ = blocks(F, metrics)
    Z = bundle["scaler"].transform(F[bundle["feat_cols"]].to_numpy(dtype=float))
    out = pd.DataFrame(index=F.index)
    out["z"] = zscore_raw(last, mean, std)
    S, state = ewma_scan(last, bundle["lam"], ewma_state)
    out["ewma"] = ewma_raw(S, bundle["mu0"], bundle["sd0"], bundle["lam"])
    out["if"] = -bundle["iforest"].score_samples(Z)
    if bundle.get("ae") is not None:
        out["ae"] = ((Z - bundle["ae"].predict(Z)) ** 2).mean(axis=1)
    else:
        out["ae"] = np.nan
    dev = np.abs(last - bundle["mu0"]) / bundle["sd0"]  # deviation from the training baseline
    top = np.argsort(-dev, axis=1)[:, :3]
    mid = np.asarray(metrics)
    out["top_metrics"] = [";".join(f"m{mid[i]}:{dev[r, i]:.1f}" for i in top[r]) for r in range(len(out))]
    return out, state


# --------------------------------------------------------------------------- thresholds
def select_threshold(scores, y, fpr_cap: float = C.FPR_CAP, n_cand: int = 400) -> float:
    """Threshold maximising point-wise F1 subject to FPR <= fpr_cap (validation data only)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(bool)
    fallback = float(np.quantile(s, 0.995))
    if len(s) == 0 or np.isnan(s).all() or y.sum() == 0:
        return fallback
    neg = max((~y).sum(), 1)
    best_f1, best_t = -1.0, fallback
    for t in np.unique(np.quantile(s, np.linspace(0.5, 0.9995, n_cand))):
        pred = s > t
        tp = (pred & y).sum()
        fp = (pred & ~y).sum()
        fn = (~pred & y).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if fp / neg <= fpr_cap and f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def fit_thresholds(scores: pd.DataFrame, y, fpr_cap: float = C.FPR_CAP) -> dict:
    return {d: (select_threshold(scores[d].to_numpy(), y, fpr_cap) if scores[d].notna().any() else float("nan"))
            for d in DETECTORS}


class DynThreshold:
    """Adaptive threshold = max(rolling quantile of the previous scores, floor)."""

    def __init__(self, floor: float, q: float = C.DYN_Q, window: int = C.DYN_WINDOW, min_hist: int = C.DYN_MIN_HIST):
        self.floor, self.q, self.min_hist = floor, q, min_hist
        self.hist = deque(maxlen=window)

    def threshold(self) -> float:
        if len(self.hist) < self.min_hist:
            return self.floor
        return max(float(np.quantile(self.hist, self.q)), self.floor)

    def update(self, score: float):
        self.hist.append(score)


# --------------------------------------------------------------------------- scorer / alerts
class MachineScorer:
    """Stateful scorer for one machine. Used by the Spark job, the fallback consumer and the offline evaluation,
    which guarantees that all three paths produce identical scores for identical window features."""

    def __init__(self, bundle: dict):
        self.b = bundle
        self.ewma_state = None
        self.dyn = DynThreshold(floor=bundle["thresholds"]["if"] * C.DYN_FLOOR_FACTOR)

    def score(self, F: pd.DataFrame) -> pd.DataFrame:
        sc, self.ewma_state = compute_scores(self.b, F, self.ewma_state)
        thr = self.b["thresholds"]
        for d in DETECTORS:
            sc[f"{d}_flag"] = sc[d].to_numpy() > thr[d]
        dyn_thr, dyn_flag = [], []
        for s in sc["if"].to_numpy():
            t = self.dyn.threshold()
            dyn_thr.append(t)
            dyn_flag.append(bool(s > t))
            self.dyn.update(float(s))
        sc["if_thr_dyn"] = dyn_thr
        sc["if_dyn_flag"] = dyn_flag
        return sc


class AlertPolicy:
    """Raise an alert after `consecutive` flagged windows in a row, then stay quiet for `cooldown_min`."""

    def __init__(self, consecutive: int = C.ALERT_CONSECUTIVE, cooldown_min: float = C.ALERT_COOLDOWN_MIN):
        self.consecutive, self.cooldown_ms = consecutive, cooldown_min * 60_000
        self.run, self.last_alert_ms = 0, None

    def step(self, flag: bool, event_ms: int) -> bool:
        self.run = self.run + 1 if flag else 0
        if flag and self.run >= self.consecutive:
            if self.last_alert_ms is None or event_ms - self.last_alert_ms >= self.cooldown_ms:
                self.last_alert_ms = event_ms
                return True
        return False


def alert_series(flags, step_min: float = C.STEP_MIN, consecutive: int = C.ALERT_CONSECUTIVE,
                 cooldown_min: float = C.ALERT_COOLDOWN_MIN) -> np.ndarray:
    """Offline version of AlertPolicy: boolean array marking the rows that would raise an alert."""
    pol, out = AlertPolicy(consecutive, cooldown_min), np.zeros(len(flags), dtype=bool)
    for i, f in enumerate(flags):
        out[i] = pol.step(bool(f), int(i * step_min * 60_000))
    return out
