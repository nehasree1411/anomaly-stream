"""Evaluate the STREAMING run from PostgreSQL.

    python -m src.eval.stream_eval detection   # detection quality of the streamed scores (should equal offline)
    python -m src.eval.stream_eval parity      # streamed scores vs offline scores, max abs difference
    python -m src.eval.stream_eval latency     # end-to-end latency p50/p95/p99, throughput, consumer lag
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.common import config as C
from src.common import db
from src.common.data import load_split
from src.eval.metrics import evaluate
from src.eval.offline_eval import VARIANTS, offline_scores
from src.models.detectors import alert_series

COLS = "machine_id, event_time, z_score, ewma_score, if_score, ae_score, z_flag, ewma_flag, if_flag, if_dyn_flag, ae_flag"


def _load(machine: str) -> pd.DataFrame:
    df = db.query_df(f"SELECT {COLS} FROM scores WHERE machine_id = %s ORDER BY event_time", (machine,))
    t = pd.to_datetime(df["event_time"], utc=True)
    df["idx"] = ((t - pd.Timestamp(C.SYNTH_START_MS, unit="ms", tz="UTC")) // pd.Timedelta(minutes=1)).astype(int)
    return df


def detection():
    spec = json.loads((C.ART_DIR / "feature_spec.json").read_text())
    splits = json.loads((C.ART_DIR / "splits.json").read_text())
    rows = []
    for m in spec["machines"]:
        df = _load(m)
        if df.empty:
            print("no streamed scores for", m)
            continue
        _, y = load_split(m, "test")
        n, v0 = len(y), splits[m]["val_end"]
        full = {}
        for name, flag, score in VARIANTS:
            col = {"z": "z_score", "ewma": "ewma_score", "if": "if_score", "ae": "ae_score"}[score]
            s = np.full(n, np.nan)
            s[df["idx"]] = df[col].to_numpy(dtype=float)
            if flag:
                f = np.zeros(n, dtype=bool)
                f[df["idx"]] = df[flag].fillna(False).to_numpy(dtype=bool)
            else:
                f = alert_series(_flags(df, n))
            full[name] = (f, s)
        for name, (f, s) in full.items():
            if np.isnan(s).all():
                continue
            rows.append(dict(machine=m, model=name, coverage=round(float(df["idx"].ge(v0).sum() / max(n - v0, 1)), 3),
                             **evaluate(y[v0:], f[v0:], s[v0:])))
    res = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.RESULTS_DIR / "stream_results.csv", index=False)
    summ = res.drop(columns="machine").groupby("model", sort=False).mean(numeric_only=True).round(4)
    summ.to_csv(C.RESULTS_DIR / "stream_summary.csv")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(summ.to_string())


def _flags(df, n):
    f = np.zeros(n, dtype=bool)
    f[df["idx"]] = df["if_flag"].fillna(False).to_numpy(dtype=bool)
    return f


def parity():
    spec = json.loads((C.ART_DIR / "feature_spec.json").read_text())
    for m in spec["machines"]:
        df = _load(m)
        if df.empty:
            continue
        off, _, _ = offline_scores(m)
        common = df[df["idx"].isin(off.index)]
        o = off.loc[common["idx"]]
        out = {k: float(np.nanmax(np.abs(common[c].to_numpy(dtype=float) - o[k].to_numpy())))
               for k, c in [("z", "z_score"), ("ewma", "ewma_score"), ("if", "if_score"), ("ae", "ae_score")]
               if common[c].notna().any()}
        print(m, f"streamed rows: {len(df)} / offline rows: {len(off)}", {k: f"{v:.2e}" for k, v in out.items()})
    print("EWMA is stateful: it matches only if no window was skipped or reordered.")


def latency():
    q = db.query_df("""SELECT count(*) AS windows,
        percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
        percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
        percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99_ms,
        max(latency_ms) AS max_ms,
        EXTRACT(EPOCH FROM (max(written_at) - min(written_at))) AS span_s
        FROM v_scores WHERE produced_at IS NOT NULL""")
    r = q.iloc[0]
    print("End-to-end latency (producer send of the newest event -> row inserted), includes watermark wait:")
    print(q.round(1).to_string(index=False))
    if r["span_s"] and r["span_s"] > 0:
        print(f"scored windows per second over the run: {r['windows'] / r['span_s']:.1f}")
    sm = db.query_df("""SELECT count(*) AS batches, avg(processed_rows_per_sec) AS avg_processed_rps,
        max(processed_rows_per_sec) AS max_processed_rps, avg(input_rows_per_sec) AS avg_input_rps,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY batch_duration_ms) AS p50_batch_ms,
        percentile_cont(0.95) WITHIN GROUP (ORDER BY batch_duration_ms) AS p95_batch_ms,
        max(lag_rows) AS max_consumer_lag, avg(lag_rows) AS avg_consumer_lag
        FROM stream_metrics WHERE num_input_rows > 0""")
    print("\nSpark micro-batch metrics (rows = Kafka records):")
    print(sm.round(1).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detection", "parity", "latency"])
    {"detection": detection, "parity": parity, "latency": latency}[ap.parse_args().cmd]()
