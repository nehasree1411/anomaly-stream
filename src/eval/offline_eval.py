"""Offline evaluation on the held-out test block (rows >= val_end), using the exact scorer of the streaming path.

    python -m src.eval.offline_eval   ->  results/offline_results.csv, results/offline_summary.csv
"""
import json

import joblib
import numpy as np
import pandas as pd

from src.common import config as C
from src.common.data import load_split
from src.common.features import window_features
from src.eval.metrics import evaluate
from src.models.detectors import MachineScorer, alert_series

VARIANTS = [  # (name, flag column, score column)
    ("Rolling Z-score", "z_flag", "z"),
    ("EWMA", "ewma_flag", "ewma"),
    ("Isolation Forest (static thr)", "if_flag", "if"),
    ("Isolation Forest (dynamic thr)", "if_dyn_flag", "if"),
    ("Autoencoder (optional)", "ae_flag", "ae"),
    ("Isolation Forest + alert policy", None, "if"),
]


def offline_scores(machine: str):
    """Return (scores DataFrame indexed by test row, labels y, bundle)."""
    bundle = joblib.load(C.ART_DIR / "models" / f"{machine}.joblib")
    X, y = load_split(machine, "test")
    F = window_features(X, bundle["metrics"])
    ok = ~F.isna().any(axis=1)
    sc = MachineScorer(bundle).score(F[ok])
    sc.index = F.index[ok]
    return sc, y, bundle


def main():
    spec = json.loads((C.ART_DIR / "feature_spec.json").read_text())
    rows = []
    for m in spec["machines"]:
        sc, y, bundle = offline_scores(m)
        te = sc.index.to_numpy() >= bundle["val_end"]
        yt = y[sc.index.to_numpy()][te]
        for name, flag, score in VARIANTS:
            if score == "ae" and sc["ae"].isna().all():
                continue
            pred = sc[flag].to_numpy()[te] if flag else alert_series(sc["if_flag"].to_numpy()[te])
            rows.append(dict(machine=m, model=name, **evaluate(yt, pred, sc[score].to_numpy()[te])))
    res = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.RESULTS_DIR / "offline_results.csv", index=False)
    summ = res.drop(columns="machine").groupby("model", sort=False).mean(numeric_only=True).round(4)
    summ.to_csv(C.RESULTS_DIR / "offline_summary.csv")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(res.round(3).to_string(index=False))
    print("\nMacro average over machines:\n", summ.to_string())


if __name__ == "__main__":
    main()
