# Real-time anomaly detection and alerting (SMD replay)

Python producer → **Kafka** → **Spark Structured Streaming** (windows, features, scoring) → **PostgreSQL** → **Grafana** → **Slack/e-mail alerts**, all in Docker Compose. Detectors: rolling Z-score, EWMA, **Isolation Forest** (primary), optional autoencoder.

> **Simulated real time.** Events are replayed from the SMD files with timestamp-based pacing (`--speed`). Nothing here is live production traffic, and throughput/latency numbers describe a single-node Docker run.

```
SMD files → src/producer (replay, speed factor, fault injection)
        → Kafka  events.raw (key = machine_id, 3 partitions)
        → Spark Structured Streaming (src/streaming/job.py)
             • validate + de-duplicate + 2-min watermark
             • sliding windows 15 min / 1 min slide → window features → models (foreachBatch)
             • tumbling windows 5 min → volume + per-metric means
             • invalid records → dlq_events
        → PostgreSQL (scores, alerts, tumbling_metrics, dlq_events, stream_metrics)
        → Grafana dashboard + src/alerting/alerter.py (Slack / SMTP)
```

## Quick start

Prerequisites: Python 3.11+ (VS Code with the Python + Jupyter extensions), Docker Desktop.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python scripts/download_smd.py                            # 3 machines (use --machines all for all 28)
python -m src.models.train                                # fits models + thresholds -> artifacts/
python -m src.eval.offline_eval                           # offline comparison table -> results/
python -m pytest tests -q                                 # unit tests (+ Spark test if Java is installed)

docker compose up -d --build                              # kafka, postgres, grafana, spark job, alerter
docker compose run --rm producer --speed 60               # replay (60 = 1 event-minute per wall-clock second)
# Grafana: http://localhost:3000  (admin / admin) -> dashboard "Real-time anomaly detection (SMD replay)"
python -m src.eval.stream_eval detection                  # also: parity, latency
docker compose --profile replay down -v                   # full reset before a new run
```

**Use the same library versions to train and to serve**: the models are pickled with `requirements.txt` pins (the streaming image installs the same file). Train inside the venv created from `requirements-dev.txt`.

Notebooks (`notebooks/*.py`) are VS Code "# %%" cell files: open one and click *Run Cell* / *Run All*. They cover EDA, preprocessing and splits, model training/tuning, and streaming evaluation.

## Slack / e-mail

Set `SLACK_WEBHOOK_URL` (or `SMTP_HOST`, `SMTP_USER`, `SMTP_PASS`, `ALERT_EMAIL_TO`) in `.env` (see `.env.example`), then `docker compose up -d alerter`. Without them the alerter prints alerts to its log (`docker compose logs -f alerter`). Each message has the replayed event timestamp, detector, score, threshold and the metrics deviating most from the training baseline.

Alert rule: `ALERT_CONSECUTIVE` flagged windows in a row (default 2), then `ALERT_COOLDOWN_MIN` minutes of silence (default 10) per machine.

## Methodology and design decisions

* **Dataset:** SMD (Server Machine Dataset, OmniAnomaly repo), 38 metrics at 1-min sampling. Row *i* of every machine is mapped to event time `2024-01-01 + i min`, so all machines share one event-time axis and Spark's global watermark behaves consistently. The Grafana dashboard's default range (2024-01-01 → 2024-01-21) matches.
* **Features:** 12 global top-variance metrics × (last, mean, std, min, max) over a 15-min trailing window. Offline (`pandas.rolling`), Spark (`max_by`, `avg`, `stddev_pop`, `min`, `max`) and the fallback consumer share the definition; `tests/` checks that they agree.
* **Scoring:** `foreachBatch` converts each micro-batch to pandas and runs `src.models.detectors.MachineScorer` (the same class the offline evaluation uses, so streamed and offline scores are identical for identical features). Spark MLlib has no Isolation Forest, hence scikit-learn models served on the driver. Per-machine state (EWMA value, dynamic-threshold history, alert counters) lives in driver memory; checkpoint recovery re-runs the micro-batch and inserts are idempotent (`ON CONFLICT DO NOTHING`), but that in-memory state is not restored after a restart.
* **Splits (important):** SMD's train files are **unlabeled**. Models/scalers are fitted on train only; the labeled test file is split chronologically into *validation* (prefix containing ~35% of its anomaly segments; the split point is the midpoint of the gap between two segments) and the final *test block*. Thresholds (max F1 subject to FPR ≤ 1%) are tuned on validation only. A fixed time fraction was not used because some machines (e.g. `machine-1-1`) have no anomalies in the first 40% of the test file.
* **Thresholds:** static (validation-tuned) for all detectors; adaptive for Isolation Forest = max(rolling 99.5th percentile of the previous 360 scores, 0.8 × static threshold).
* **Metrics:** point-wise precision/recall/F1/FPR/PR-AUC; event-level event recall, alert precision, false alerts/day, time-to-detection (median/p90), where an event is a labelled segment detected if any flag falls in `[start, end + 5 min]`. Point-adjusted F1 is reported as a secondary column only because it is optimistic. Accuracy is deliberately not reported.
* **DLQ:** invalid records (unparseable JSON, null/NaN/short metric vectors) go to the `dlq_events` table (not a Kafka topic). Duplicates are removed by `(machine_id, seq, event_time)` inside the watermark (set `DEDUP=0` if your Spark build rejects chained stateful operators).
* **Latency:** `written_at − produced_at` of the newest event in a window. It includes the watermark wait by design (windows are emitted in append mode only after the watermark passes them) plus the trigger interval, so it is an upper bound on pure processing time. Use `stream_metrics.batch_duration_ms` for processing time alone.

## Experiments to run for the report

| Goal | How |
|---|---|
| Detection quality | `python -m src.eval.offline_eval`, then `stream_eval detection` after a replay (the two should agree) |
| Throughput | `producer --speed 60`, `--speed 600`, `--speed 0`; `MACHINES=all` (train with `--machines all`) for more load; read `stream_eval latency` |
| Latency p50/p95 | `python -m src.eval.stream_eval latency` or the dashboard panel |
| Consumer lag | dashboard panel / `stream_metrics.lag_rows` (Spark `latestOffset − endOffset`) |
| Resources | `python scripts/log_docker_stats.py --seconds 300` during the replay |
| Robustness | `producer --drop 0.01 --dup 0.01 --corrupt 0.01 --late 0.01` and compare `dlq_events`, coverage and scores |

Repeat benchmarks at least three times and report medians. Do not quote numbers that were not measured on your machine.

## Fallbacks

* **Spark too heavy/unstable:** run `python -m src.streaming.fallback_consumer` (plain Kafka consumer + pandas windows, same models, schema, dashboard and alerts; no tumbling table). Start it instead of the `streaming` service (`docker compose stop streaming`).
* **Kafka trouble:** swap `apache/kafka` for a Redpanda container exposing the same two listeners.
* **No Docker for modelling:** everything in `src/models` and `src/eval/offline_eval.py` runs without Kafka, Spark or PostgreSQL.

## Layout

```
src/common     config, data loading, shared window features
src/models     detectors, thresholds, per-machine scorer, alert policy, training
src/producer   replay producer with fault injection
src/streaming  Spark job, scoring + DB writer, fallback consumer
src/alerting   Slack / SMTP dispatcher
src/eval       metrics, offline evaluation, streaming evaluation (detection, parity, latency)
sql/ grafana/ docker/ docker-compose.yml notebooks/ scripts/ tests/
```

## Known limitations

* Simulated (replayed) stream; single-node deployment; models trained offline, no drift handling or online retraining.
* Driver-side scoring and in-memory per-machine state limit horizontal scaling.
* SMD labels are imperfect, and unsupervised detectors score modestly on it; expect low F1 on several machines. Report results honestly, including negative ones.
* Kafka, the Spark–Kafka connector, Grafana provisioning and Docker Compose were written against the documented images/versions (Kafka 3.8, Spark 3.5.3, Grafana 11.2, Postgres 16) but must be exercised on your machine; see the test section below for what has been verified.

## What is tested

`pytest tests` covers window features, EWMA state carry-over, thresholds, alert policy, event metrics, scorer chunking invariance, producer faults and the fallback window buffer. `tests/test_spark_stream.py` runs the real Spark pipeline code (parsing, validation, de-duplication, watermark, sliding windows, append mode, foreachBatch scoring) on a file-based stream and checks parity with the offline features.
