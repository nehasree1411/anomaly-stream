"""Offline training: feature selection, per-machine models and validation thresholds.

SMD's train files are unlabeled, so threshold tuning needs labels from the test file. The test file is split
chronologically: validation = prefix holding ~VAL_SEG_FRAC of its anomaly segments, test = the remainder
(split point = midpoint of the gap between two segments). Features only look backwards, and the final test
block is never used for any tuning.

    python -m src.models.train                       # machines from $MACHINES
    python -m src.models.train --machines all --no-ae
"""
import argparse
import json
import math

import joblib
import numpy as np

from src.common import config as C
from src.common.data import load_split
from src.common.features import STATS, select_metrics, window_features
from src.eval.metrics import runs
from src.models.detectors import compute_scores, fit_bundle, fit_thresholds


def choose_val_end(y, seg_frac: float = C.VAL_SEG_FRAC) -> int:
    segs = runs(y)
    if len(segs) < 2:
        return int(len(y) * 0.3)
    k = min(max(1, round(seg_frac * len(segs))), len(segs) - 1)
    return int((segs[k - 1][1] + segs[k][0]) // 2) + 1  # first row of the test block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", default=",".join(C.MACHINES))
    ap.add_argument("--no-ae", action="store_true", help="skip the optional autoencoder")
    ap.add_argument("--fpr-cap", type=float, default=C.FPR_CAP)
    args = ap.parse_args()
    machines = C.ALL_MACHINES if args.machines == "all" else args.machines.split(",")

    (C.ART_DIR / "models").mkdir(parents=True, exist_ok=True)
    train = {m: load_split(m, "train")[0] for m in machines}
    metrics = select_metrics(list(train.values()), C.N_SELECTED)
    spec = dict(metrics=metrics, window=C.WINDOW_MIN, n_metrics=C.N_METRICS, stats=list(STATS), machines=machines)
    print("selected metrics:", metrics)

    splits = {}
    for m in machines:
        Xte, yte = load_split(m, "test")
        bundle = fit_bundle(m, train[m], metrics, with_ae=not args.no_ae)
        F = window_features(Xte, metrics)
        ok = ~F.isna().any(axis=1)
        sc, _ = compute_scores(bundle, F[ok])
        idx = F.index[ok].to_numpy()
        val_end = choose_val_end(yte)
        mask = idx < val_end
        bundle["thresholds"] = fit_thresholds(sc[mask], yte[idx][mask], args.fpr_cap)
        bundle["val_end"] = val_end
        joblib.dump(bundle, C.ART_DIR / "models" / f"{m}.joblib")
        splits[m] = dict(n_train=len(train[m]), n_test=len(Xte), val_end=val_end,
                         val_anomaly_points=int(yte[:val_end].sum()), val_segments=len(runs(yte[:val_end])),
                         test_segments=len(runs(yte[val_end:])), thresholds={k: (None if math.isnan(v) else v) for k, v in bundle["thresholds"].items()})
        print(m, splits[m])

    (C.ART_DIR / "feature_spec.json").write_text(json.dumps(spec, indent=2))
    (C.ART_DIR / "splits.json").write_text(json.dumps(splits, indent=2))
    print("saved ->", C.ART_DIR)


if __name__ == "__main__":
    main()
