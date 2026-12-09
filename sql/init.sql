-- Schema auto-applied by the postgres container on first start.
CREATE TABLE IF NOT EXISTS scores (
    id               BIGSERIAL PRIMARY KEY,
    machine_id       TEXT        NOT NULL,
    event_time       TIMESTAMPTZ NOT NULL,          -- event time of the newest row in the window (synthetic axis)
    n_events         INT,
    z_score          DOUBLE PRECISION,
    ewma_score       DOUBLE PRECISION,
    if_score         DOUBLE PRECISION,
    ae_score         DOUBLE PRECISION,
    z_flag           BOOLEAN,
    ewma_flag        BOOLEAN,
    if_flag          BOOLEAN,
    if_dyn_flag      BOOLEAN,
    ae_flag          BOOLEAN,
    if_threshold_dyn DOUBLE PRECISION,
    label            SMALLINT,                      -- ground truth, evaluation only
    top_metrics      TEXT,
    produced_at      TIMESTAMPTZ,                   -- wall clock: producer sent the newest event of the window
    scored_at        TIMESTAMPTZ,                   -- wall clock: scoring finished
    written_at       TIMESTAMPTZ DEFAULT clock_timestamp(),   -- wall clock: row inserted
    batch_id         BIGINT,
    UNIQUE (machine_id, event_time)
);
CREATE INDEX IF NOT EXISTS scores_time_idx ON scores (event_time);
CREATE INDEX IF NOT EXISTS scores_written_idx ON scores (written_at);

CREATE TABLE IF NOT EXISTS alerts (
    id          BIGSERIAL PRIMARY KEY,
    machine_id  TEXT        NOT NULL,
    event_time  TIMESTAMPTZ NOT NULL,
    detector    TEXT        NOT NULL,
    score       DOUBLE PRECISION,
    threshold   DOUBLE PRECISION,
    consecutive INT,
    top_metrics TEXT,
    created_at  TIMESTAMPTZ DEFAULT clock_timestamp(),
    notified    BOOLEAN     DEFAULT FALSE,
    notified_at TIMESTAMPTZ,
    UNIQUE (machine_id, event_time, detector)
);

CREATE TABLE IF NOT EXISTS tumbling_metrics (
    machine_id       TEXT        NOT NULL,
    window_start     TIMESTAMPTZ NOT NULL,
    window_end       TIMESTAMPTZ NOT NULL,
    n_events         INT,
    metric_means     JSONB,
    max_produced_ms  BIGINT,
    written_at       TIMESTAMPTZ DEFAULT clock_timestamp(),
    PRIMARY KEY (machine_id, window_start)
);

CREATE TABLE IF NOT EXISTS dlq_events (
    id         BIGSERIAL PRIMARY KEY,
    raw        TEXT,
    reason     TEXT,
    kafka_ts   TIMESTAMPTZ,
    written_at TIMESTAMPTZ DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS stream_metrics (
    id                     BIGSERIAL PRIMARY KEY,
    ts                     TIMESTAMPTZ DEFAULT clock_timestamp(),
    batch_id               BIGINT,
    num_input_rows         BIGINT,
    input_rows_per_sec     DOUBLE PRECISION,
    processed_rows_per_sec DOUBLE PRECISION,
    batch_duration_ms      DOUBLE PRECISION,
    lag_rows               BIGINT
);

-- Latency of a scored window = wall-clock time between the producer sending its newest event and the row insert.
-- It includes the deliberate watermark wait of the sliding window (see README, "Latency").
CREATE OR REPLACE VIEW v_scores AS
SELECT s.*, EXTRACT(EPOCH FROM (written_at - produced_at)) * 1000.0 AS latency_ms
FROM scores s;
