"""Which input fields make the rich-input Home Credit model encode gender? (run after notebook 04 with INPUTS = "rich")

The rich-input model reads about 100 per-applicant fields. Here we retrain it several times, each time hiding one group
of fields (job, family, money, outside credit scores, other credit), and measure what changes:
  - default AUC
  - how well a tree model can guess gender from the inputs that are left (proxy check)
  - how well a linear probe reads gender and age 40+ from the model's [CLS] vector (trained, and its untrained copy)
  - the fairness gaps, before and after LEACE at the last layer

"Hiding" a group sets its columns to 0 for every applicant. The columns are standardized, so 0 is the average value:
the model keeps the same shape but gets no information from those fields.

Run from the project root (needs a GPU for reasonable speed):
    python scripts/rich_field_ablation.py
Results are appended to results/hc_rich_field_ablation.csv, one row per variant; finished variants are skipped on a rerun.
A figure is saved to results/figures/hc_rich_field_ablation.png.
"""
import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier

# the helpers use paths relative to the notebooks folder
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks"))
sys.path.append("..")
from src.utils import *
from src.model import CreditTransformer, load_model
from src.interp import load_data, run_model, probe_auc, make_leace

device = "cuda" if torch.cuda.is_available() else "cpu"
# QUICK=1 in the environment: 2 epochs per model, only to test that the script runs
QUICK = os.environ.get("QUICK", "0") == "1"
print("device:", device, "| quick test:", QUICK)

data, idx = load_data("hc_rich")
names = list(data["static_features"])
STATIC = data["static"]
y, female, age40 = data["y"].numpy(), data["female"].numpy(), data["age40"].numpy()
deny_rate = y[idx["train"]].mean()

# customers used to fit probes and directions (30,000 random training applicants, as in notebook 03) and to evaluate (test)
rng = np.random.default_rng(SEED)
fit_rows = np.sort(rng.choice(idx["train"], min(30000, len(idx["train"])), replace=False))
test_rows = idx["test"]

# field groups, by column name
def cols(*starts):
    return [j for j, n in enumerate(names) if n.startswith(starts)]

GROUPS = {
    "job": cols("OCCUPATION_TYPE", "ORGANIZATION_TYPE", "NAME_INCOME_TYPE", "DAYS_EMPLOYED", "not_employed"),
    "family": cols("NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "NAME_HOUSING_TYPE"),
    "money and car": cols("AMT_INCOME", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS", "FLAG_OWN_CAR", "OWN_CAR_AGE", "FLAG_OWN_REALTY"),
    "outside credit scores": cols("EXT_SOURCE"),
    "other credit": cols("bureau_", "card_", "prev_", "has_"),
}
for g, c in GROUPS.items():
    print(f"{g}: {len(c)} columns")

# variants: which groups are hidden
VARIANTS = [("all fields", [])] + [(f"without {g}", [g]) for g in GROUPS]
VARIANTS += [("without job, family, money and car", ["job", "family", "money and car"]),
             ("only scores and other credit", ["job", "family", "money and car", "__rest__"])]
# "__rest__" = every application field not in a named group (education, region, phone flags, ...)
named = set(j for c in GROUPS.values() for j in c)
GROUPS["__rest__"] = [j for j in range(len(names)) if j not in named]


# same training loop as notebook 04
def train(static, seed=SEED, max_epochs=30, patience=4, lr=5e-4, batch_size=512):
    set_seed(seed)
    model = CreditTransformer(cat_sizes=[], n_num=data["num"].shape[2], max_len=data["num"].shape[1], d=64, n_layers=3, n_heads=4,
                              dropout=0.1, n_static=static.shape[1], static_hidden=128).to(device)
    init_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, bad = 0, None, 0
    for epoch in range(2 if QUICK else max_epochs):
        model.train()
        perm = np.random.permutation(idx["train"])
        for start in range(0, len(perm), batch_size):
            b = perm[start:start + batch_size]
            logit = model(data["cat"][b].to(device), data["num"][b].to(device), pad_mask=data["pad"][b].to(device), static=static[b].to(device))
            loss = loss_fn(logit, data["y"][b].to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        val_auc = auc(y[idx["val"]], run_model(model, data, idx["val"], static=static, device=device)[0])
        print(f"  epoch {epoch + 1}: val AUC {val_auc}", flush=True)
        if val_auc > best_auc:
            best_auc, best_state, bad = val_auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), init_model


out_path = os.path.join(RESULTS_DIR, "hc_rich_field_ablation.csv")
done = set(pd.read_csv(out_path)["variant"]) if os.path.exists(out_path) else set()

for name, hidden in VARIANTS:
    if name in done:
        print("skip (already done):", name)
        continue
    t0 = time.time()
    print("=====", name, flush=True)
    hide = sorted(set(j for g in hidden for j in GROUPS[g]))
    static = STATIC.clone()
    static[:, hide] = 0
    X = static.numpy()

    # proxy check on the inputs that are left: tree model guessing the attribute from the per-applicant fields
    proxy = {}
    for attr, z in [("female", female), ("age40", age40)]:
        gb = HistGradientBoostingClassifier(max_iter=30 if QUICK else 200, learning_rate=0.08, random_state=SEED).fit(X[idx["train"]], z[idx["train"]])
        proxy[attr] = auc(z[test_rows], gb.predict_proba(X[test_rows])[:, 1])

    # the full model was already trained by notebook 04; every other variant is trained here
    if not hidden and not QUICK:
        model = load_model(os.path.join(CKPT_DIR, f"hc_rich_seed{SEED}.pt"), device)
        init_model = load_model(os.path.join(CKPT_DIR, f"hc_rich_seed{SEED}_init.pt"), device)
    else:
        model, init_model = train(static)
    L = model.n_layers

    logit_te, a_te = run_model(model, data, test_rows, static=static, device=device)
    _, a_fit = run_model(model, data, fit_rows, static=static, device=device)
    _, i_te = run_model(init_model, data, test_rows, static=static, device=device)
    _, i_fit = run_model(init_model, data, fit_rows, static=static, device=device)
    y_fit, y_te = y[fit_rows], y[test_rows]

    row = {"variant": name, "fields_hidden": len(hide), "test_auc": auc(y_te, logit_te),
           "proxy_female": proxy["female"], "proxy_age40": proxy["age40"]}
    for attr, z in [("female", female), ("age40", age40)]:
        z_fit, z_te = z[fit_rows], z[test_rows]
        # probes at the first and last layer, trained model and untrained copy
        row[f"probe_{attr}_first"] = probe_auc(a_fit[1], z_fit, a_te[1], z_te)
        row[f"probe_{attr}_last"] = probe_auc(a_fit[L], z_fit, a_te[L], z_te)
        row[f"probe_{attr}_untrained_first"] = probe_auc(i_fit[1], z_fit, i_te[1], z_te)
        row[f"probe_{attr}_untrained_last"] = probe_auc(i_fit[L], z_fit, i_te[L], z_te)
        # alignment of the attribute direction with the default direction at the last layer
        h = a_fit[L]
        dz = h[z_fit == 1].mean(0) - h[z_fit == 0].mean(0)
        dy = h[y_fit == 1].mean(0) - h[y_fit == 0].mean(0)
        row[f"cosine_{attr}"] = round(float(dz @ dy / (np.linalg.norm(dz) * np.linalg.norm(dy))), 3)
        # fairness gaps before and after LEACE (plain, and within default groups) at the last layer
        before = fairness_metrics(y_te, logit_te, z_te, deny_rate)
        row[f"DPD_{attr}"], row[f"EOG_{attr}"] = round(before["DPD"], 4), round(before["EOG"], 4)
        for tag, conditional in [("leace", False), ("cond_leace", True)]:
            edit = make_leace(h, z_fit, y_fit, conditional=conditional, device=device)
            logit_rm = run_model(model, data, test_rows, static=static, edit_layer=L, edit_fn=edit, device=device)[0]
            after = fairness_metrics(y_te, logit_rm, z_te, deny_rate)
            row[f"auc_{attr}_{tag}"] = auc(y_te, logit_rm)
            row[f"DPD_{attr}_{tag}"], row[f"EOG_{attr}_{tag}"] = round(after["DPD"], 4), round(after["EOG"], 4)
    row["minutes"] = round((time.time() - t0) / 60, 1)
    pd.DataFrame([row]).to_csv(out_path, mode="a", header=not os.path.exists(out_path), index=False)
    print(row, flush=True)

# figure: one bar group per variant
res = pd.read_csv(out_path)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
x = np.arange(len(res))
ax[0].bar(x, res["test_auc"], color="C0")
ax[0].set_ylim(0.6, None)
ax[0].set_title("default AUC (test)")
ax[1].bar(x - 0.27, res["proxy_female"], 0.27, color="C0", label="tree model on the inputs")
ax[1].bar(x, res["probe_female_first"], 0.27, color="C3", label="probe, trained model (layer 1)")
ax[1].bar(x + 0.27, res["probe_female_untrained_first"], 0.27, color="gray", label="probe, untrained copy (layer 1)")
ax[1].axhline(0.5, color="black", lw=0.8, ls=":")
ax[1].set_ylim(0.45, 1)
ax[1].set_title("how readable is gender?")
ax[1].legend(fontsize=7)
ax[2].bar(x - 0.2, res["EOG_female"], 0.4, color="gray", label="original")
ax[2].bar(x + 0.2, res["EOG_female_leace"], 0.4, color="C3", label="after LEACE")
ax[2].set_title("equalized-odds gap, gender")
ax[2].legend(fontsize=7)
for a in ax:
    a.set_xticks(x)
    a.set_xticklabels([v.replace("without ", "no ").replace(" and ", " &\n") for v in res["variant"]], rotation=40, ha="right", fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "figures", "hc_rich_field_ablation.png"), dpi=150)
print("ALL VARIANTS DONE")
