"""Window-feature rows -> scores + alerts (+ PostgreSQL writer). Pure pandas, so it runs in Spark's foreachBatch
(driver side), in the fallback Python consumer and in unit tests."""
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from psycopg2.extras import execute_values

from src.common import config as C
from src.common.features import feature_names
from src.models.detectors import AlertPolicy, MachineScorer

log = logging.getLogger("scoring")
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

SCORE_COLS = ["machine_id", "event_time", "n_events", "z_score", "ewma_score", "if_score", "ae_score",
              "z_flag", "ewma_flag", "if_flag", "if_dyn_flag", "ae_flag", "if_threshold_dyn", "label",
              "top_metrics", "produced_at", "scored_at", "batch_id"]
ALERT_COLS = ["machine_id", "event_time", "detector", "score", "threshold", "consecutive", "top_metrics"]


def _utc(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    return ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")


def _py(v):
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, pd.Timestamp):
        return v.floor("us").to_pydatetime()
    return v


class Scorer:
    def __init__(self, bundles: dict = None, metrics=None, art_dir=C.ART_DIR):
        if bundles is None:
            spec = json.loads((art_dir / "feature_spec.json").read_text())
            metrics = spec["metrics"]
            bundles = {m: joblib.load(art_dir / "models" / f"{m}.joblib") for m in spec["machines"]}
        self.metrics, self.bundles = list(metrics), bundles
        self.feat_cols = feature_names(self.metrics)
        self.scorers = {m: MachineScorer(b) for m, b in bundles.items()}
        self.policies = {m: AlertPolicy() for m in bundles}
        self._warned = set()

    def process(self, pdf: pd.DataFrame):
        """pdf columns: machine_id, last_event_time, n, produced_ms, label + window feature columns."""
        score_parts, alerts = [], []
        det = C.ALERT_DETECTOR
        flag_col = "if_dyn_flag" if (det == "if" and C.ALERT_USE_DYNAMIC) else f"{det}_flag"
        for m, g in pdf.groupby("machine_id"):
            if m not in self.scorers:
                if m not in self._warned:
                    log.warning("no trained model for %s - skipping its windows", m)
                    self._warned.add(m)
                continue
            g = g[g["n"] == C.WINDOW_MIN].copy()  # only complete windows are scored
            if g.empty:
                continue
            g["_t"] = _utc(g["last_event_time"])
            g = g.sort_values("_t").reset_index(drop=True)
            res = self.scorers[m].score(g[self.feat_cols].astype(float))
            thr = self.bundles[m]["thresholds"]
            ms = ((g["_t"] - _EPOCH) // pd.Timedelta(milliseconds=1)).to_numpy()
            pol = self.policies[m]
            for i in range(len(g)):
                if pol.step(bool(res[flag_col].iat[i]), int(ms[i])):
                    dyn = flag_col == "if_dyn_flag"
                    alerts.append(dict(machine_id=m, event_time=g["_t"].iat[i], detector=det + ("_dyn" if dyn else ""),
                                       score=float(res[det].iat[i]),
                                       threshold=float(res["if_thr_dyn"].iat[i] if dyn else thr[det]),
                                       consecutive=pol.run, top_metrics=res["top_metrics"].iat[i]))
            out = pd.DataFrame(dict(
                machine_id=m, event_time=g["_t"], n_events=g["n"].astype(int),
                z_score=res["z"], ewma_score=res["ewma"], if_score=res["if"], ae_score=res["ae"],
                z_flag=res["z_flag"], ewma_flag=res["ewma_flag"], if_flag=res["if_flag"],
                if_dyn_flag=res["if_dyn_flag"], ae_flag=res["ae_flag"], if_threshold_dyn=res["if_thr_dyn"],
                label=g["label"], top_metrics=res["top_metrics"],
                produced_at=pd.to_datetime(g["produced_ms"], unit="ms", utc=True)))
            score_parts.append(out)
        scores = pd.concat(score_parts, ignore_index=True) if score_parts else pd.DataFrame(columns=SCORE_COLS)
        return scores, pd.DataFrame(alerts, columns=ALERT_COLS)

    @staticmethod
    def write(conn, scores: pd.DataFrame, alerts: pd.DataFrame, batch_id: int = -1):
        """Idempotent insert (ON CONFLICT DO NOTHING) so a replayed micro-batch never duplicates rows."""
        if scores.empty and alerts.empty:
            return
        scored_at = pd.Timestamp.now(tz="UTC")
        with conn, conn.cursor() as cur:
            if not scores.empty:
                s = scores.assign(scored_at=scored_at, batch_id=batch_id)[SCORE_COLS]
                rows = [tuple(_py(v) for v in r) for r in s.itertuples(index=False, name=None)]
                execute_values(cur, f"INSERT INTO scores ({','.join(SCORE_COLS)}) VALUES %s "
                                    "ON CONFLICT (machine_id, event_time) DO NOTHING", rows, page_size=1000)
            if not alerts.empty:
                rows = [tuple(_py(v) for v in r) for r in alerts[ALERT_COLS].itertuples(index=False, name=None)]
                execute_values(cur, f"INSERT INTO alerts ({','.join(ALERT_COLS)}) VALUES %s "
                                    "ON CONFLICT (machine_id, event_time, detector) DO NOTHING", rows)
