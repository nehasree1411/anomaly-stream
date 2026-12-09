"""Window features shared by the offline pipeline and the streaming job.

For metric j and a trailing window of WINDOW_MIN rows ending at row i the features are
last, mean, std (population, ddof=0), min and max. Spark computes the same five statistics
with last=max_by(value, event_time), avg, stddev_pop, min, max, so both paths agree.
"""
import numpy as np
import pandas as pd

from src.common import config as C

STATS = ("last", "mean", "std", "min", "max")


def feature_names(metrics):
    return [f"m{j}_{s}" for j in metrics for s in STATS]


def window_features(X: np.ndarray, metrics, window: int = C.WINDOW_MIN) -> pd.DataFrame:
    """Row i holds the features of the window ending at row i (NaN for the first window-1 rows)."""
    cols = [f"m{j}" for j in metrics]
    df = pd.DataFrame(np.asarray(X)[:, list(metrics)], columns=cols)
    r = df.rolling(window, min_periods=window)
    parts = {"last": df, "mean": r.mean(), "std": r.std(ddof=0), "min": r.min(), "max": r.max()}
    out = {f"m{j}_{s}": parts[s][f"m{j}"].to_numpy() for j in metrics for s in STATS}
    return pd.DataFrame(out)


def blocks(F: pd.DataFrame, metrics):
    """Return (last, mean, std, min, max) as (T, K) arrays in metric order."""
    return tuple(
        np.column_stack([F[f"m{j}_{s}"].to_numpy(dtype=float) for j in metrics]) for s in STATS
    )


def select_metrics(train_list, k: int):
    """Global top-k metrics by mean training variance across machines (metrics are scaled to [0, 1])."""
    var = np.mean([np.asarray(X).var(axis=0) for X in train_list], axis=0)
    return sorted(np.argsort(-var)[:k].tolist())
