"""End-to-end check of the Spark window/feature/scoring logic WITHOUT Kafka: a file-based streaming source feeds the
same pipeline functions used by src/streaming/job.py (watermark, de-duplication, append mode, foreachBatch).
Skipped automatically when pyspark or java is unavailable."""
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("java not installed", allow_module_level=True)

from pyspark.sql import SparkSession, functions as F  # noqa: E402

from src.common import config as C  # noqa: E402
from src.common.features import window_features  # noqa: E402
from src.models.detectors import MachineScorer, fit_bundle  # noqa: E402
from src.streaming import job  # noqa: E402
from src.streaming.scoring import Scorer  # noqa: E402

METRICS = [0, 3, 7]
N = 400


@pytest.fixture(scope="module")
def spark():
    s = (SparkSession.builder.master("local[2]").appName("test").config("spark.sql.shuffle.partitions", "2")
         .config("spark.sql.session.timeZone", "UTC").config("spark.ui.enabled", "false").getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def _events(X, machine="m1"):
    ev = []
    for i in range(len(X)):
        ev.append(json.dumps(dict(machine_id=machine, event_ms=C.SYNTH_START_MS + i * 60_000, seq=i,
                                  produced_ms=C.SYNTH_START_MS + i, label=int(i % 50 == 0), x=X[i].tolist())))
    return ev


def test_streaming_features_and_scores_match_offline(spark, tmp_path):
    rng = np.random.RandomState(0)
    X = np.clip(0.5 + 0.02 * rng.randn(N + 600, 38).cumsum(axis=0) * 0.1 + 0.03 * rng.randn(N + 600, 38), 0, 1)
    train, test = X[:600], X[600:]
    bundle = fit_bundle("m1", train, METRICS, with_ae=False)
    bundle["thresholds"] = {"z": 3.0, "ewma": 5.0, "if": 0.55, "ae": float("nan")}

    lines = _events(test)
    lines += [lines[100], lines[101]]                           # duplicates must be ignored
    lines += ["not json at all", json.dumps(dict(machine_id="m1", event_ms=1, seq=-1, x=[None] * 38))]  # bad rows
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    t0 = time.time() - 1000
    for n, k in enumerate(range(0, len(lines), 50)):          # Spark reads files oldest-first (by mtime)
        f = src_dir / f"f{k:05d}.json"
        f.write_text("\n".join(lines[k:k + 50]) + "\n")
        os.utime(f, (t0 + n, t0 + n))

    raw = (spark.readStream.option("maxFilesPerTrigger", 1).text(str(src_dir))
           .select(F.col("value").alias("raw"), F.current_timestamp().alias("kafka_ts")))
    valid, invalid = job.split_valid(job.parse_events(raw), METRICS)
    feats = job.sliding_features(valid, METRICS)

    scorer = Scorer(bundles={"m1": bundle}, metrics=METRICS)
    got, bad = [], []

    def sink(df, bid):
        s, _ = scorer.process(df.toPandas())
        got.append(s)

    q1 = (feats.writeStream.outputMode("append").foreachBatch(sink).option("checkpointLocation", str(tmp_path / "c1"))
          .trigger(availableNow=True).start())
    q2 = (invalid.writeStream.outputMode("append").foreachBatch(lambda df, b: bad.append(df.toPandas()))
          .option("checkpointLocation", str(tmp_path / "c2")).trigger(availableNow=True).start())
    q1.awaitTermination(180)
    q2.awaitTermination(180)

    res = pd.concat([g for g in got if len(g)], ignore_index=True).sort_values("event_time").reset_index(drop=True)
    assert len(res) > N - 30                                     # all but the windows still open at the end
    assert res["event_time"].is_unique                           # duplicates removed, windows not double counted
    assert sum(len(b) for b in bad) == 2                         # both invalid records routed to the DLQ path

    # parity with the offline pipeline on the same rows
    F_off = window_features(test, METRICS)
    ok = ~F_off.isna().any(axis=1)
    off = MachineScorer(bundle).score(F_off[ok].reset_index(drop=True))
    off.index = F_off.index[ok]
    idx = ((pd.to_datetime(res["event_time"], utc=True) - pd.Timestamp(C.SYNTH_START_MS, unit="ms", tz="UTC")) // pd.Timedelta(minutes=1)).to_numpy()
    for stat in ["z", "if"]:                                     # stateless detectors: identical per row
        assert np.allclose(res[f"{stat}_score"].to_numpy(), off.loc[idx, stat].to_numpy(), atol=1e-9), stat
    assert (res["label"].to_numpy() == (idx % 50 == 0).astype(int)).all()
