"""Helpers shared by notebooks 05 and 06.

Notebook 03 defines its tools inline so it can explain them step by step. These are the same tools, written so they
take the data and the customers to run on as arguments. If you change a definition in notebook 03, change it here too.
"""
import os
import numpy as np
import torch
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

from .utils import SEED, OUT_DIR, LinearProbe


# load the tensors saved by notebook 02 ("taiwan") or 04 ("hc"); returns the data dict plus row numbers per split
def load_data(dataset):
    data = torch.load(os.path.join(OUT_DIR, f"{dataset}_tensors.pt"), weights_only=False)
    if "pad" not in data:
        data["pad"] = None
    # per-customer features: only the rich-input Home Credit model has them
    if "static" not in data:
        data["static"] = None
    idx = {s: np.where(data["split"] == s)[0] for s in ["train", "val", "test"]}
    return data, idx


# run a model on the customers in idx; returns logits and {layer: [CLS] vectors}, in the order of idx
# edit_layer / edit_fn: change the [CLS] vector after that layer before the rest of the model runs
# static: per-customer features; if not given, the ones saved with the data are used (None for payment-only models)
@torch.no_grad()
def run_model(model, data, idx, static=None, edit_layer=None, edit_fn=None, device="cpu", batch_size=4096):
    if static is None:
        static = data.get("static")
    logits, acts = [], {l: [] for l in range(1, model.n_layers + 1)}
    for start in range(0, len(idx), batch_size):
        b = idx[start:start + batch_size]
        s = static[b].to(device) if static is not None else None
        pad = data["pad"][b].to(device) if data["pad"] is not None else None
        logit, a = model(data["cat"][b].to(device), data["num"][b].to(device), pad_mask=pad, static=s,
                         edit_layer=edit_layer, edit_fn=edit_fn, return_acts=True)
        logits.append(logit.cpu().numpy())
        for l in acts:
            acts[l].append(a[l - 1].cpu().numpy())
    return np.concatenate(logits), {l: np.concatenate(v) for l, v in acts.items()}


# fit a probe on (acts_fit, z_fit), return AUC on (acts_eval, z_eval); kind = "linear" or "mlp"
def probe_auc(acts_fit, z_fit, acts_eval, z_eval, kind="linear"):
    if kind == "linear":
        scores = LinearProbe().fit(acts_fit, z_fit).score(acts_eval)
    else:
        clf = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, max_iter=300, random_state=SEED))
        scores = clf.fit(acts_fit, z_fit).predict_proba(acts_eval)[:, 1]
    return round(roc_auc_score(z_eval, scores), 4)


# LEACE-style removal (see notebook 03, part C): returns an edit function for the [CLS] vector
# conditional=True equalizes the group means separately among repayers and defaulters (needs y)
def make_leace(acts_fit, z_fit, y_fit=None, conditional=False, device="cpu"):
    A = acts_fit.astype(np.float64)
    if conditional:
        D = np.stack([A[(z_fit == 1) & (y_fit == c)].mean(axis=0) - A[(z_fit == 0) & (y_fit == c)].mean(axis=0) for c in [0, 1]])
    else:
        D = (A[z_fit == 1].mean(axis=0) - A[z_fit == 0].mean(axis=0))[None, :]
    cov = np.cov(A, rowvar=False) + 1e-6 * np.eye(A.shape[1])
    U = np.linalg.solve(cov, D.T).T
    U = np.linalg.solve(U @ D.T, U)
    read = torch.tensor(U, dtype=torch.float32, device=device)
    write = torch.tensor(D, dtype=torch.float32, device=device)
    center = torch.tensor(A.mean(axis=0), dtype=torch.float32, device=device)
    return lambda cls: cls - ((cls - center) @ read.T) @ write
