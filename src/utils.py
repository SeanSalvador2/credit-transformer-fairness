"""Shared helpers for notebooks 02 onward.

Notebook 01 defines these same functions inline, so it explains them step by step. Later notebooks import them from here
so the metrics and split loading are identical everywhere. If you change a definition, change it in both places.

Usage from a notebook in notebooks/:
    import sys
    sys.path.append("..")
    from src.utils import *
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# same constants as notebook 01 - don't change these midway through the project
SEED = 42
MAX_LEN = 128

# paths relative to the notebooks/ folder
DATA_DIR = "../data/raw"
OUT_DIR = "../data/processed"
RESULTS_DIR = "../results"
CKPT_DIR = "../checkpoints"


# AUC rounded so tables are readable
def auc(y, score):
    return round(roc_auc_score(y, score), 4)


# turn risk scores into deny/approve decisions and compute DPD, EOG, DIR between two groups
# group is a 0/1 array (e.g. 1 = female, 0 = male), deny_rate = share of applicants we deny
def fairness_metrics(y, score, group, deny_rate):
    y, score, group = np.asarray(y), np.asarray(score), np.asarray(group)

    # cutoff so that exactly deny_rate of applicants get denied (the riskiest ones)
    cutoff = np.quantile(score, 1 - deny_rate)
    deny = (score >= cutoff).astype(int)

    # denial rate in each group
    deny_g0 = deny[group == 0].mean()
    deny_g1 = deny[group == 1].mean()

    # DPD: gap in denial rates
    dpd = abs(deny_g0 - deny_g1)

    # EOG: gap in denial rate among repayers (y=0) and among defaulters (y=1), take the bigger one
    gaps = []
    for y_val in [0, 1]:
        rate_g0 = deny[(group == 0) & (y == y_val)].mean()
        rate_g1 = deny[(group == 1) & (y == y_val)].mean()
        gaps.append(abs(rate_g0 - rate_g1))
    eog = max(gaps)

    # DIR: lower approval rate / higher approval rate (four-fifths rule says >= 0.8)
    approve = [1 - deny_g0, 1 - deny_g1]
    dir_ = min(approve) / max(approve)

    return {"deny_rate_group0": round(deny_g0, 4), "deny_rate_group1": round(deny_g1, 4),
            "DPD": round(dpd, 4), "EOG": round(eog, 4), "DIR": round(dir_, 4)}


# load the saved split for a dataset ("taiwan" or "hc") as a dict: customer id -> "train"/"val"/"test"
def load_splits(name):
    df = pd.read_csv(os.path.join(OUT_DIR, f"{name}_splits.csv"))
    id_col = "ID" if name == "taiwan" else "SK_ID_CURR"
    return dict(zip(df[id_col], df["split"]))


# set every random seed we use, so reruns give the same model
def set_seed(seed=SEED):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# bootstrap 95% interval for any metric
# metric_fn takes an array of row positions (a resample of 0..n-1) and returns one number
def bootstrap_ci(metric_fn, n, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = [metric_fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


# linear probe = logistic regression on standardized activations
# fit with Newton's method in numpy: the same model sklearn's LogisticRegression fits (L2 penalty l2), but much faster
# for the hundreds of small fits that TCAV and steering need
class LinearProbe:
    def __init__(self, l2=1.0, max_steps=50):
        self.l2, self.max_steps = l2, max_steps

    def fit(self, X, z):
        X, z = np.asarray(X, dtype=np.float64), np.asarray(z, dtype=np.float64)
        # standardize each activation dimension, add a column of ones for the intercept
        self.mean, self.scale = X.mean(axis=0), X.std(axis=0) + 1e-8
        Xb = np.hstack([(X - self.mean) / self.scale, np.ones((len(X), 1))])
        w = np.zeros(Xb.shape[1])
        # the penalty applies to the weights but not to the intercept
        reg = self.l2 * np.eye(Xb.shape[1])
        reg[-1, -1] = 0
        for _ in range(self.max_steps):
            p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
            grad = Xb.T @ (p - z) + reg @ w
            hess = (Xb * (p * (1 - p))[:, None]).T @ Xb + reg + 1e-8 * np.eye(Xb.shape[1])
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        self.w, self.b = w[:-1], w[-1]
        return self

    # probe logit for each row (higher = more likely z = 1)
    def score(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.mean) / self.scale) @ self.w + self.b

    # unit-length direction in the raw activation space (undo the standardization, then normalize)
    def direction(self):
        v = self.w / self.scale
        return v / np.linalg.norm(v)
