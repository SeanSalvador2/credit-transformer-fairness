# Extended TCAV tests: why does the TCAV score flip between training seeds, and does a different
# concept vector or score give a stable answer?
#
# For every trained seed (and the leak control, which is given gender, so the answer is known) and every layer:
#   - three kinds of concept vector (CAV) for gender:
#       "probe"      = the direction at right angles to a logistic-regression probe's boundary (the original TCAV CAV)
#       "mean diff"  = the difference between the average summary vector of women and of men
#       "within label" = that difference measured among repayers and among defaulters separately, then averaged,
#                      so it leaves out the part of the gender difference that comes from women defaulting less
#       "random"     = 30 CAVs fit on random labels (the TCAV paper's control)
#   - three scores for each CAV:
#       TCAV score           = share of test applicants whose default score rises along the CAV (the lecture's score)
#       TCAV by class        = the same share among defaulters and among repayers separately (as in the TCAV paper, per class)
#       average cosine       = how much of each applicant's gradient points along the CAV (size, not just sign)
#       finite step          = change in the average predicted default rate after actually moving everyone 1 SD along the CAV
#   - spread: the same scores for 30 CAVs fit on random halves of the training applicants
#
# Run from the project root (CPU is fine for Taiwan; Home Credit is quicker on a GPU):
#   DATASET=taiwan  python scripts/tcav_extended.py
#   DATASET=hc      python scripts/tcav_extended.py
#   DATASET=hc_rich python scripts/tcav_extended.py
# Writes results/<dataset>_<attr>_tcav_extended.csv and results/<dataset>_<attr>_tcav_extended_summary.csv

import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats

# same folder layout as the notebooks: paths in src/utils.py are relative to notebooks/
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks"))
sys.path.append("..")
from src.utils import *
from src.model import load_model

DATASET = os.environ.get("DATASET", "taiwan")
ATTR = os.environ.get("ATTR", "female")
N_CAVS = 30
MAX_FIT = 30000
device = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(SEED)

# same customers as notebook 03: up to 30,000 training applicants to fit directions, all test applicants to score
full = torch.load(os.path.join(OUT_DIR, f"{DATASET}_tensors.pt"), weights_only=False)
fit_rows = np.where(full["split"] == "train")[0]
if len(fit_rows) > MAX_FIT:
    fit_rows = np.sort(rng.choice(fit_rows, MAX_FIT, replace=False))
keep = np.concatenate([fit_rows, np.where(full["split"] == "test")[0]])
data = {"cat": full["cat"][keep], "num": full["num"][keep], "pad": full["pad"][keep] if "pad" in full else None}
static_base = full["static"][keep] if "static" in full else None
y = full["y"][keep].numpy()
z = full[ATTR][keep].numpy()
idx_train = np.arange(len(fit_rows))
idx_test = np.arange(len(fit_rows), len(keep))

# the leak control is given the attribute as one more input (after the rich features, if any)
static_leak = full["female"][keep].unsqueeze(1).float()
if static_base is not None:
    static_leak = torch.cat([static_base, static_leak], dim=1)
del full


# summary vectors at every layer, for all kept applicants
@torch.no_grad()
def activations(model, static, edit_layer=None, edit_fn=None, batch_size=4096):
    logits, acts = [], {l: [] for l in range(1, model.n_layers + 1)}
    for start in range(0, len(y), batch_size):
        b = np.arange(start, min(start + batch_size, len(y)))
        s = static[b].to(device) if static is not None else None
        pad = data["pad"][b].to(device) if data["pad"] is not None else None
        logit, a = model(data["cat"][b].to(device), data["num"][b].to(device), pad_mask=pad, static=s,
                         edit_layer=edit_layer, edit_fn=edit_fn, return_acts=True)
        logits.append(logit.cpu().numpy())
        for l in acts:
            acts[l].append(a[l - 1].cpu().numpy())
    return np.concatenate(logits), {l: np.concatenate(v) for l, v in acts.items()}


# gradient of the default logit with respect to the summary vector at one layer, for the test applicants
def gradients(model, static, layer, batch_size=4096):
    grads = []
    for start in range(0, len(idx_test), batch_size):
        b = idx_test[start:start + batch_size]
        delta = torch.zeros(len(b), model.d, device=device, requires_grad=True)
        s = static[b].to(device) if static is not None else None
        pad = data["pad"][b].to(device) if data["pad"] is not None else None
        logit = model(data["cat"][b].to(device), data["num"][b].to(device), pad_mask=pad, static=s,
                      edit_layer=layer, edit_fn=lambda cls: cls + delta)
        logit.sum().backward()
        grads.append(delta.grad.cpu().numpy())
    return np.concatenate(grads)


# the two ways to turn "women vs men" into a direction
def probe_cav(acts, labels, rows):
    return LinearProbe().fit(acts[rows], labels[rows]).direction()


def mean_diff_cav(acts, labels, rows):
    v = acts[rows][labels[rows] == 1].mean(axis=0) - acts[rows][labels[rows] == 0].mean(axis=0)
    return v / np.linalg.norm(v)


# women vs men among repayers and among defaulters separately, then averaged: the part of the gender
# difference that is NOT explained by women defaulting less often
def within_label_cav(acts, labels, rows):
    parts = [acts[r][labels[r] == 1].mean(axis=0) - acts[r][labels[r] == 0].mean(axis=0)
             for r in [rows[y[rows] == 0], rows[y[rows] == 1]]]
    v = np.mean(parts, axis=0)
    return v / np.linalg.norm(v)


# all scores for one direction v
def scores(model, static, layer, acts, grads, v, base_prob):
    sens = grads @ v
    ytest = y[idx_test]
    # finite step: move every applicant 1 SD along v (SD of their positions along v) and rerun the rest of the model
    step = float(np.std(acts[idx_test] @ v))
    vt = torch.tensor(v * step, dtype=torch.float32, device=device)
    logit_step, _ = activations(model, static, edit_layer=layer, edit_fn=lambda cls: cls + vt)
    prob_step = 1 / (1 + np.exp(-logit_step[idx_test]))
    return {"tcav": float((sens > 0).mean()),
            "tcav_defaulters": float((sens[ytest == 1] > 0).mean()),
            "tcav_repayers": float((sens[ytest == 0] > 0).mean()),
            "avg_cosine": float(np.mean(sens / (np.linalg.norm(grads, axis=1) + 1e-12))),
            "step_change_default_rate": float(prob_step.mean() - base_prob.mean())}


# which models to test: every trained seed that exists, plus the leak control
runs = [(f"seed {s}", f"{DATASET}_seed{s}.pt", None) for s in [42, 43, 44]
        if os.path.exists(os.path.join(CKPT_DIR, f"{DATASET}_seed{s}.pt"))]
if os.path.exists(os.path.join(CKPT_DIR, f"{DATASET}_leak.pt")):
    runs.append(("leak control", f"{DATASET}_leak.pt", static_leak))

rows = []
for name, ckpt, extra in runs:
    model = load_model(os.path.join(CKPT_DIR, ckpt), device)
    static = static_base if extra is None else extra
    logit, acts_all = activations(model, static)
    base_prob = 1 / (1 + np.exp(-logit[idx_test]))
    for layer in range(1, model.n_layers + 1):
        acts = acts_all[layer]
        grads = gradients(model, static, layer)
        # direction the model's risk score moves along: difference between defaulters' and repayers' averages
        risk = mean_diff_cav(acts, y, idx_train)
        for kind, fit in [("probe", probe_cav), ("mean diff", mean_diff_cav), ("within label", within_label_cav)]:
            v = fit(acts, z, idx_train)
            main = scores(model, static, layer, acts, grads, v, base_prob)
            # 30 CAVs of this kind on random halves of the training applicants: how stable is the answer?
            halves = [fit(acts, z, rng.choice(idx_train, len(idx_train) // 2, replace=False)) for _ in range(N_CAVS)]
            half_tcav = [float(((grads @ h) > 0).mean()) for h in halves]
            # 30 CAVs of the same kind fit on random labels: what does a meaningless concept give?
            rand = [fit(acts, rng.integers(0, 2, len(y)), rng.choice(idx_train, len(idx_train) // 2, replace=False)) for _ in range(N_CAVS)]
            rand_tcav = [float(((grads @ r) > 0).mean()) for r in rand]
            rand_cos = [float(np.mean((grads @ r) / (np.linalg.norm(grads, axis=1) + 1e-12))) for r in rand]
            rows.append({"dataset": DATASET, "attribute": ATTR, "model": name, "layer": layer, "cav": kind,
                         **{k: round(val, 4) for k, val in main.items()},
                         "tcav_halves_mean": round(np.mean(half_tcav), 4), "tcav_halves_std": round(np.std(half_tcav), 4),
                         "tcav_random_mean": round(np.mean(rand_tcav), 4), "tcav_random_std": round(np.std(rand_tcav), 4),
                         "p_vs_random": float(f"{stats.ttest_ind(half_tcav, rand_tcav, equal_var=False).pvalue:.2g}"),
                         # size of the effect in units of the random CAVs' spread (|z| > 2 = clearly beyond chance)
                         "cosine_z_vs_random": round((main["avg_cosine"] - np.mean(rand_cos)) / (np.std(rand_cos) + 1e-12), 2),
                         "cos_cav_risk": round(float(v @ risk), 3)})
        print(f"done: {name}, layer {layer}", flush=True)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RESULTS_DIR, f"{DATASET}_{ATTR}_tcav_extended.csv"), index=False)

# one line per CAV kind at the last layer, across the trained seeds: does the sign agree?
last = out[(out["layer"] == out["layer"].max()) & out["model"].str.startswith("seed")]
summary = last.groupby("cav").agg(tcav_per_seed=("tcav", lambda s: " / ".join(f"{x:.2f}" for x in s)),
                                  step_change_per_seed=("step_change_default_rate", lambda s: " / ".join(f"{x:+.4f}" for x in s)),
                                  cos_cav_risk=("cos_cav_risk", "mean")).reset_index()
summary.to_csv(os.path.join(RESULTS_DIR, f"{DATASET}_{ATTR}_tcav_extended_summary.csv"), index=False)
print(out.to_string())
print(summary.to_string())
