"""Spark Structured Streaming job: Kafka -> validate -> windows -> features -> scoring -> PostgreSQL.

Three queries read events.raw:
  score  : 15-min sliding windows (1-min slide) per machine -> window features -> models -> scores/alerts
  tumble : 5-min tumbling windows per machine -> event volume + per-metric means (dashboard)
  dlq    : records failing validation -> dlq_events

Run (inside the streaming container):  python -m src.streaming.job
Env: KAFKA_BOOTSTRAP, STARTING_OFFSETS, MAX_OFFSETS_PER_TRIGGER, TRIGGER, DEDUP (set 0 to disable de-duplication).
"""
import json
import logging
import os
import time

from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.sql.streaming import StreamingQueryListener

from src.common import config as C
from src.common import db

log = logging.getLogger("job")
DEDUP = os.getenv("DEDUP", "1") == "1"

SCHEMA = T.StructType([
    T.StructField("machine_id", T.StringType()),
    T.StructField("event_ms", T.LongType()),      # event time, epoch ms (synthetic axis, 1 row = 1 min)
    T.StructField("seq", T.LongType()),
    T.StructField("produced_ms", T.LongType()),   # wall clock when the producer sent the event
    T.StructField("label", T.IntegerType()),      # ground truth, used ONLY for evaluation columns
    T.StructField("x", T.ArrayType(T.DoubleType())),
])


# ------------------------------------------------------------------ pure DataFrame logic (also used by tests)
def parse_events(raw_df):
    """raw_df has columns `raw` (string) and `kafka_ts`."""
    return raw_df.withColumn("j", F.from_json("raw", SCHEMA))


def _ok_condition():
    return F.coalesce(
        F.col("j.machine_id").isNotNull() & F.col("j.event_ms").isNotNull() & F.col("j.seq").isNotNull()
        & F.col("j.x").isNotNull() & (F.size("j.x") == C.N_METRICS)
        & ~F.exists("j.x", lambda v: v.isNull() | F.isnan(v)),
        F.lit(False))


def split_valid(parsed, metrics):
    ok = _ok_condition()
    valid = parsed.where(ok).select(
        F.col("j.machine_id").alias("machine_id"),
        (F.col("j.event_ms") / 1000).cast("timestamp").alias("event_time"),
        F.col("j.seq").alias("seq"), F.col("j.produced_ms").alias("produced_ms"),
        F.col("j.label").alias("label"),
        *[F.col("j.x")[j].alias(f"m{j}") for j in metrics])
    invalid = parsed.where(~ok).select("raw", "kafka_ts")
    return valid, invalid


def _prep(valid):
    ev = valid.withWatermark("event_time", C.WATERMARK)
    return ev.dropDuplicates(["machine_id", "seq", "event_time"]) if DEDUP else ev


def sliding_features(valid, metrics):
    aggs = [F.count(F.lit(1)).alias("n"), F.max("produced_ms").alias("produced_ms"),
            F.max("event_time").alias("last_event_time"), F.max_by("label", "event_time").alias("label")]
    for j in metrics:
        c = f"m{j}"
        aggs += [F.max_by(c, "event_time").alias(f"{c}_last"), F.avg(c).alias(f"{c}_mean"),
                 F.stddev_pop(c).alias(f"{c}_std"), F.min(c).alias(f"{c}_min"), F.max(c).alias(f"{c}_max")]
    win = F.window("event_time", f"{C.WINDOW_MIN} minutes", f"{C.SLIDE_MIN} minute")
    return _prep(valid).groupBy("machine_id", win).agg(*aggs).drop("window")


def tumbling_features(valid, metrics):
    aggs = [F.count(F.lit(1)).alias("n_events"), F.max("produced_ms").alias("max_produced_ms")]
    aggs += [F.avg(f"m{j}").alias(f"m{j}") for j in metrics]
    win = F.window("event_time", f"{C.TUMBLE_MIN} minutes")
    return (_prep(valid).groupBy("machine_id", win).agg(*aggs)
            .select("machine_id", F.col("window.start").alias("window_start"), F.col("window.end").alias("window_end"),
                    "n_events", "max_produced_ms", *[f"m{j}" for j in metrics]))


# ------------------------------------------------------------------ sinks (driver side)
_scorer = None


def get_scorer():
    global _scorer
    if _scorer is None:
        from src.streaming.scoring import Scorer
        _scorer = Scorer()
    return _scorer


def score_batch(df, batch_id):
    t0 = time.time()
    pdf = df.toPandas()
    if pdf.empty:
        return
    scorer = get_scorer()
    scores, alerts = scorer.process(pdf)
    scorer.write(db.get_conn(), scores, alerts, batch_id)
    log.info("batch %s: %d windows -> %d scored, %d alerts (%.2fs)", batch_id, len(pdf), len(scores), len(alerts),
             time.time() - t0)


def make_tumble_batch(metrics):
    def tumble_batch(df, batch_id):
        pdf = df.toPandas()
        if pdf.empty:
            return
        rows = []
        for r in pdf.itertuples(index=False):
            means = {f"m{j}": getattr(r, f"m{j}") for j in metrics}
            rows.append((r.machine_id, r.window_start, r.window_end, int(r.n_events),
                         json.dumps(means), None if r.max_produced_ms is None else int(r.max_produced_ms)))
        from psycopg2.extras import execute_values
        with db.get_conn() as conn, conn.cursor() as cur:
            execute_values(cur, "INSERT INTO tumbling_metrics (machine_id, window_start, window_end, n_events, "
                                "metric_means, max_produced_ms) VALUES %s ON CONFLICT DO NOTHING", rows)
    return tumble_batch


def dlq_batch(df, batch_id):
    pdf = df.toPandas()
    if pdf.empty:
        return
    rows = []
    for raw, ts in zip(pdf["raw"], pdf["kafka_ts"]):
        try:
            json.loads(raw)
            reason = "invalid_fields"        # parsed, but null/NaN/wrong-length metrics or missing keys
        except Exception:
            reason = "unparseable_json"
        rows.append((raw, reason, ts))
    from psycopg2.extras import execute_values
    with db.get_conn() as conn, conn.cursor() as cur:
        execute_values(cur, "INSERT INTO dlq_events (raw, reason, kafka_ts) VALUES %s", rows)


class ProgressListener(StreamingQueryListener):
    """Writes throughput and Kafka consumer lag (latest offset - processed offset) of the `score` query."""

    def onQueryStarted(self, event):
        pass

    def onQueryIdle(self, event):
        pass

    def onQueryTerminated(self, event):
        pass

    def onQueryProgress(self, event):
        p = event.progress
        if p.name != "score":
            return
        lag = 0
        try:
            for s in p.sources:
                end, latest = json.loads(s.endOffset), json.loads(s.latestOffset)
                for topic, parts in latest.items():
                    for part, off in parts.items():
                        lag += int(off) - int(end.get(topic, {}).get(part, off))
        except Exception:
            lag = None
        try:
            with db.connect(retries=1) as conn, conn.cursor() as cur:
                cur.execute("INSERT INTO stream_metrics (batch_id, num_input_rows, input_rows_per_sec, "
                            "processed_rows_per_sec, batch_duration_ms, lag_rows) VALUES (%s,%s,%s,%s,%s,%s)",
                            (p.batchId, p.numInputRows, p.inputRowsPerSecond, p.processedRowsPerSecond,
                             (p.durationMs or {}).get("triggerExecution"), lag))
        except Exception as e:  # metrics must never break the pipeline
            log.warning("could not write stream_metrics: %s", e)


# ------------------------------------------------------------------ main
def read_kafka(spark):
    r = (spark.readStream.format("kafka")
         .option("kafka.bootstrap.servers", C.KAFKA_BOOTSTRAP)
         .option("subscribe", C.TOPIC_RAW)
         .option("startingOffsets", os.getenv("STARTING_OFFSETS", "earliest"))
         .option("maxOffsetsPerTrigger", os.getenv("MAX_OFFSETS_PER_TRIGGER", "20000"))
         .option("failOnDataLoss", "false").load())
    return r.select(F.col("value").cast("string").alias("raw"), F.col("timestamp").alias("kafka_ts"))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    spec = json.loads((C.ART_DIR / "feature_spec.json").read_text())
    metrics = spec["metrics"]
    spark = (SparkSession.builder.appName("anomaly-stream").master(os.getenv("SPARK_MASTER", "local[2]"))
             .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3")
             .config("spark.sql.shuffle.partitions", "4").config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    spark.streams.addListener(ProgressListener())
    trigger = os.getenv("TRIGGER", "2 seconds")
    ck = str(C.CKPT_DIR)

    valid, _ = split_valid(parse_events(read_kafka(spark)), metrics)
    _, invalid = split_valid(parse_events(read_kafka(spark)), metrics)
    valid_t, _ = split_valid(parse_events(read_kafka(spark)), metrics)

    (sliding_features(valid, metrics).writeStream.queryName("score").outputMode("append")
     .foreachBatch(score_batch).option("checkpointLocation", f"{ck}/score").trigger(processingTime=trigger).start())
    (tumbling_features(valid_t, metrics).writeStream.queryName("tumble").outputMode("append")
     .foreachBatch(make_tumble_batch(metrics)).option("checkpointLocation", f"{ck}/tumble")
     .trigger(processingTime=trigger).start())
    (invalid.writeStream.queryName("dlq").outputMode("append").foreachBatch(dlq_batch)
     .option("checkpointLocation", f"{ck}/dlq").trigger(processingTime=trigger).start())
    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
