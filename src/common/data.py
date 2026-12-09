"""SMD loading helpers. Expected layout: data/smd/{train,test,test_label}/<machine>.txt"""
import numpy as np
import pandas as pd

from src.common import config as C


def load_split(machine: str, split: str):
    """Return (X, y). X: (T, 38) float array. y: point labels (zeros for the unlabeled train split)."""
    X = pd.read_csv(C.DATA_DIR / split / f"{machine}.txt", header=None).to_numpy(dtype=float)
    if split == "test":
        y = pd.read_csv(C.DATA_DIR / "test_label" / f"{machine}.txt", header=None).to_numpy().ravel().astype(int)
    else:
        y = np.zeros(len(X), dtype=int)
    return X, y
