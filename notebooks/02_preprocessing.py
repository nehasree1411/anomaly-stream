# %% [markdown]
# # 02 - Preprocessing, window features and time-based splits

# %%
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists())
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from src.common import config as C
from src.common.data import load_split
from src.common.features import window_features, select_metrics
from src.models.train import choose_val_end
from src.eval.metrics import runs

# %% [markdown]
# ## Window features (15-min trailing window: last, mean, std, min, max per selected metric)
# Spark computes exactly the same statistics (`max_by`, `avg`, `stddev_pop`, `min`, `max`).

# %%
m = C.MACHINES[0]
Xtr, _ = load_split(m, "train"); Xte, y = load_split(m, "test")
metrics = select_metrics([load_split(k, "train")[0] for k in C.MACHINES], C.N_SELECTED)
F = window_features(Xte, metrics)
print("rows without a full window (never scored):", int(F.isna().any(axis=1).sum()))
F.dropna().head()

# %% [markdown]
# ## Brute-force check of one window against the vectorised implementation

# %%
i = 5000
w = Xte[i - C.WINDOW_MIN + 1:i + 1, metrics[0]]
assert np.isclose(F[f"m{metrics[0]}_mean"].iat[i], w.mean()) and np.isclose(F[f"m{metrics[0]}_std"].iat[i], w.std())
print("window ending at row", i, "OK")

# %% [markdown]
# ## Time-based splitting
# * **train**: SMD train file (unlabeled, chronological) - only used to fit scalers and models.
# * **validation / test**: the SMD test file split chronologically; threshold tuning uses validation only.

# %%
val_end = choose_val_end(y)
print(f"train rows {len(Xtr)} | validation rows 0..{val_end - 1} ({len(runs(y[:val_end]))} segments) | "
      f"test rows {val_end}..{len(y) - 1} ({len(runs(y[val_end:]))} segments)")
