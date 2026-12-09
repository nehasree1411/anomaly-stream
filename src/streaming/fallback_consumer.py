"""FALLBACK path (no Spark): plain Python Kafka consumer with pandas rolling windows.

Same topic, same window features (src.common.features), same models/thresholds/alert policy (Scorer),
same PostgreSQL schema as the Spark job, so Grafana, the alerter and the evaluation scripts work unchanged.
Differences: no tumbling_metrics table, no DLQ-by-Spark (invalid records go to dlq_events here too),
no watermark (events are assumed in order per machine - Kafka keys guarantee that), one event = one window.

    python -m src.streaming.fallback_consumer
"""
import json
import logging
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from src.common import config as C
from src.common import db
from src.common.features import STATS
from src.streaming.scoring import Scorer

log = logging.getLogger("fallback")


def parse(raw: bytes, n_metrics: int = C.N_METRICS):
    """Return the event dict or None if invalid (same rules as the Spark job)."""
    try:
        m = json.loads(raw)
        x = m["x"]
        if not (isinstance(x, list) and len(x) == n_metrics and all(isinstance(v, (int, float)) and not math.isnan(v) for v in x)):
            return None
        return dict(machine_id=m["machine_id"], event_ms=int(m["event_ms"]), seq=int(m["seq"]),
                    produced_ms=m.get("produced_ms"), label=int(m.get("label", 0)), x=np.asarray(x, dtype=float))
    except Exception:
        return None


class WindowBuffer:
    """Keeps the last WINDOW_MIN events per machine and emits one window-feature row per new event."""

    def __init__(self, metrics, window: int = C.WINDOW_MIN):
        self.metrics, self.window = list(metrics), window
        self.buf = defaultdict(lambda: deque(maxlen=window))
        self.seen = defaultdict(set)

    def add(self, ev: dict):
        key = (ev["machine_id"], ev["seq"])
        if ev["seq"] in self.seen[ev["machine_id"]]:      # duplicate
            return None
        self.seen[ev["machine_id"]].add(ev["seq"])
        b = self.buf[ev["machine_id"]]
        b.append((ev["event_ms"], ev["x"][self.metrics]))
        row = dict(machine_id=ev["machine_id"], last_event_time=pd.Timestamp(ev["event_ms"], unit="ms", tz="UTC"),
                   n=len(b), produced_ms=ev["produced_ms"], label=ev["label"])
        W = np.vstack([v for _, v in b])
        stats = dict(last=W[-1], mean=W.mean(0), std=W.std(0), min=W.min(0), max=W.max(0))
        for k, j in enumerate(self.metrics):
            for s in STATS:
                row[f"m{j}_{s}"] = stats[s][k]
        return row


def main():
    from confluent_kafka import Consumer

    logging.basicConfig(level=logging.INFO)
    scorer = Scorer()
    wb = WindowBuffer(scorer.metrics)
    conn = db.connect()
    c = Consumer({"bootstrap.servers": C.KAFKA_BOOTSTRAP, "group.id": "fallback-consumer",
                  "auto.offset.reset": "earliest", "enable.auto.commit": True})
    c.subscribe([C.TOPIC_RAW])
    rows, bad, batch = [], [], 0
    try:
        while True:
            msg = c.poll(0.5)
            if msg is not None and msg.error() is None:
                ev = parse(msg.value())
                if ev is None:
                    bad.append((msg.value().decode(errors="replace"), "invalid_or_unparseable", None))
                else:
                    r = wb.add(ev)
                    if r is not None:
                        rows.append(r)
            if rows and (msg is None or len(rows) >= 200):
                scores, alerts = scorer.process(pd.DataFrame(rows))
                scorer.write(conn, scores, alerts, batch)
                batch += 1
                rows = []
            if bad and (msg is None or len(bad) >= 200):
                from psycopg2.extras import execute_values
                with conn, conn.cursor() as cur:
                    execute_values(cur, "INSERT INTO dlq_events (raw, reason, kafka_ts) VALUES %s", bad)
                bad = []
    finally:
        c.close()


if __name__ == "__main__":
    main()
