# %% [markdown]
# # 04 - Streaming evaluation from PostgreSQL
# Requires a finished replay (`make up`, `make replay`). Uses PG* env vars (defaults: localhost:5432, anomaly/anomaly).

# %%
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists())
sys.path.insert(0, str(ROOT))

import pandas as pd, matplotlib.pyplot as plt
from src.common import db
from src.eval import stream_eval

# %% [markdown]
# ## Detection quality of the streamed scores (event-level, held-out test block)

# %%
stream_eval.detection()

# %% [markdown]
# ## Parity: streamed scores vs offline scores

# %%
stream_eval.parity()

# %% [markdown]
# ## Latency distribution (producer send -> row inserted)

# %%
lat = db.query_df("SELECT latency_ms FROM v_scores WHERE produced_at IS NOT NULL")["latency_ms"].astype(float)
print(lat.describe(percentiles=[.5, .95, .99]).round(1))
lat.plot.hist(bins=60, figsize=(7, 3)); plt.xlabel("latency (ms)"); plt.show()

# %% [markdown]
# ## Throughput and consumer lag per micro-batch

# %%
sm = db.query_df("SELECT ts, processed_rows_per_sec, input_rows_per_sec, batch_duration_ms, lag_rows FROM stream_metrics WHERE num_input_rows > 0 ORDER BY ts")
sm.set_index("ts")[["processed_rows_per_sec", "input_rows_per_sec"]].astype(float).plot(figsize=(9, 3)); plt.show()
sm.set_index("ts")["lag_rows"].astype(float).plot(figsize=(9, 2), title="consumer lag (records)"); plt.show()

# %% [markdown]
# ## Resource usage (after running `python scripts/log_docker_stats.py` during the replay)

# %%
p = ROOT / "results" / "docker_stats.csv"
if p.exists():
    d = pd.read_csv(p)
    print(d.groupby("container")[["cpu_percent", "mem_percent"]].agg(["mean", "max"]).round(1))
