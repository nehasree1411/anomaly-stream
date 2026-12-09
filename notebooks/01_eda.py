# %% [markdown]
# # 01 - Dataset exploration (SMD)
# Run cell by cell in VS Code (Python Interactive / Jupyter). Requires `python scripts/download_smd.py` first.

# %%
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists())
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.common import config as C
from src.common.data import load_split
from src.eval.metrics import runs
from src.common.features import select_metrics

# %% [markdown]
# ## Sizes, anomaly ratio and segments per machine

# %%
rows = []
for m in C.MACHINES:
    Xtr, _ = load_split(m, "train"); Xte, y = load_split(m, "test")
    segs = runs(y)
    rows.append(dict(machine=m, train_rows=len(Xtr), test_rows=len(Xte), anomaly_pct=round(100 * y.mean(), 2),
                     segments=len(segs), median_seg_len=int(np.median([e - s + 1 for s, e in segs])),
                     missing=int(np.isnan(Xtr).sum() + np.isnan(Xte).sum())))
pd.DataFrame(rows)

# %% [markdown]
# ## Metric behaviour around anomalies (first machine)

# %%
m = C.MACHINES[0]
Xte, y = load_split(m, "test")
metrics = select_metrics([load_split(k, "train")[0] for k in C.MACHINES], C.N_SELECTED)
fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
for ax, j in zip(axes, metrics[:4]):
    ax.plot(Xte[:, j], lw=0.6)
    for s, e in runs(y):
        ax.axvspan(s, e, color="red", alpha=0.2)
    ax.set_ylabel(f"m{j}")
axes[0].set_title(f"{m}: test metrics, anomalies shaded (1 row = 1 minute)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Feature selection: global top-variance metrics (train data only)

# %%
var = np.mean([load_split(k, "train")[0].var(axis=0) for k in C.MACHINES], axis=0)
pd.Series(var, name="mean train variance").rename_axis("metric").sort_values(ascending=False).head(15).to_frame().assign(selected=lambda d: d.index.isin(metrics))
