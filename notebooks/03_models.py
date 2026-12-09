# %% [markdown]
# # 03 - Models: train, tune thresholds, compare offline
# `python -m src.models.train` does the same for all machines; this notebook shows the steps for one machine.

# %%
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists())
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from src.common import config as C
from src.common.data import load_split
from src.common.features import window_features, select_metrics
from src.models.detectors import fit_bundle, compute_scores, fit_thresholds, MachineScorer
from src.models.train import choose_val_end

m = C.MACHINES[0]
Xtr, _ = load_split(m, "train"); Xte, y = load_split(m, "test")
metrics = select_metrics([load_split(k, "train")[0] for k in C.MACHINES], C.N_SELECTED)

# %% [markdown]
# ## Fit on the training partition only

# %%
bundle = fit_bundle(m, Xtr, metrics, with_ae=True)
F = window_features(Xte, metrics); ok = ~F.isna().any(axis=1)
scores, _ = compute_scores(bundle, F[ok]); idx = F.index[ok].to_numpy()
val_end = choose_val_end(y); val = idx < val_end

# %% [markdown]
# ## Thresholds from validation only (max F1 subject to FPR cap), then apply to the held-out test block

# %%
bundle["thresholds"] = fit_thresholds(scores[val], y[idx][val], C.FPR_CAP)
print(bundle["thresholds"])
final = MachineScorer(bundle).score(F[ok].reset_index(drop=True)); final.index = idx

# %% [markdown]
# ## Precision-recall curves on the test block (accuracy is not used: anomalies are rare)

# %%
test = idx >= val_end
plt.figure(figsize=(6, 4))
for d in ["z", "ewma", "if", "ae"]:
    p, r, _ = precision_recall_curve(y[idx][test], final[d].to_numpy()[test])
    plt.plot(r, p, label=d)
plt.xlabel("recall"); plt.ylabel("precision"); plt.legend(); plt.title(f"{m} test block"); plt.show()

# %% [markdown]
# ## Full comparison table over all trained machines (requires `python -m src.models.train`)

# %%
from src.eval import offline_eval
offline_eval.main()
