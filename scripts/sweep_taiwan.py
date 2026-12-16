"""Architecture and training sweep on the Taiwan data (run after notebook 02).

For every variant it trains one model with SEED = 42 and records:
  - default AUC (validation and test)
  - how well a linear probe reads gender from the last-layer [CLS] vector, for the trained model and its untrained copy
  - the cosine between the gender direction and the default direction (the alignment check from notebook 03)
  - fairness gaps before and after LEACE at the last layer

Run from the project root:
    python scripts/sweep_taiwan.py            (all variants, one after the other)
    python scripts/sweep_taiwan.py 0 2        (worker 0 of 2: every second variant; start a second copy with "1 2")
Results are appended to results/taiwan_sweep.csv, one row per variant.
"""
import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# the helpers use paths relative to the notebooks folder
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks"))
sys.path.append("..")
from src.utils import *
from src.model import CreditTransformer
from src.interp import load_data, run_model, probe_auc, make_leace

torch.set_num_threads(2)
data, idx = load_data("taiwan")
y = data["y"].numpy()
z = data["female"].numpy()
N_STATUS = int(data["cat"].max()) + 1
deny_rate = y[idx["train"]].mean()

# extra customer fields for the "with customer fields" variants: credit limit, education, marital status
# (gender and age are left out, as everywhere)
tw = pd.read_excel(os.path.join(DATA_DIR, "default of credit card clients.xls"), header=1).set_index("ID").loc[data["id"]]
fields = pd.DataFrame({"limit": np.log(tw["LIMIT_BAL"].values)})
for col in ["EDUCATION", "MARRIAGE"]:
    fields = pd.concat([fields, pd.get_dummies(tw[col].values, prefix=col).astype(float)], axis=1)
fields["limit"] = (fields["limit"] - fields["limit"].iloc[idx["train"]].mean()) / fields["limit"].iloc[idx["train"]].std()
FIELDS = torch.tensor(fields.values, dtype=torch.float32)

BASE = dict(d=64, n_layers=2, n_heads=4, dropout=0.1, lr=1e-3, weight_decay=1e-2, fields=False, static_hidden=0)
VARIANTS = [("base (d=64, 2 layers)", {})]
# width x depth
for d in [32, 64, 128]:
    for L in [1, 2, 4]:
        if (d, L) != (64, 2):
            VARIANTS.append((f"d={d}, {L} layers", dict(d=d, n_layers=L)))
# one change at a time from the base model
VARIANTS += [("dropout 0", dict(dropout=0.0)), ("dropout 0.3", dict(dropout=0.3)),
             ("1 attention head", dict(n_heads=1)), ("8 attention heads", dict(n_heads=8)),
             ("learning rate 3e-4", dict(lr=3e-4)), ("learning rate 3e-3", dict(lr=3e-3)),
             ("weight decay 0.1", dict(weight_decay=0.1)),
             ("d=256, 2 layers", dict(d=256)), ("d=128, 6 layers", dict(d=128, n_layers=6)),
             # richer inputs: credit limit, education and marital status as one extra token
             ("+ customer fields", dict(fields=True)),
             ("+ customer fields (MLP token)", dict(fields=True, static_hidden=64)),
             ("+ customer fields, d=128, 4 layers", dict(fields=True, static_hidden=64, d=128, n_layers=4))]


def train(cfg, seed=SEED, max_epochs=60, patience=8, batch_size=256):
    set_seed(seed)
    static = FIELDS if cfg["fields"] else None
    model = CreditTransformer(cat_sizes=[N_STATUS], n_num=2, max_len=6, d=cfg["d"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                              dropout=cfg["dropout"], n_static=0 if static is None else static.shape[1], static_hidden=cfg["static_hidden"])
    init_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, bad, epochs = 0, None, 0, 0
    for epoch in range(max_epochs):
        model.train()
        perm = np.random.permutation(idx["train"])
        for start in range(0, len(perm), batch_size):
            b = perm[start:start + batch_size]
            logit = model(data["cat"][b], data["num"][b], static=static[b] if static is not None else None)
            loss = loss_fn(logit, data["y"][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        epochs = epoch + 1
        val_auc = auc(y[idx["val"]], run_model(model, data, idx["val"], static=static)[0])
        if val_auc > best_auc:
            best_auc, best_state, bad = val_auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), init_model, static, best_auc, epochs


worker, n_workers = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (0, 1)
out_path = os.path.join(RESULTS_DIR, "taiwan_sweep.csv")
for k, (name, change) in enumerate(VARIANTS):
    if k % n_workers != worker:
        continue
    cfg = {**BASE, **change}
    t0 = time.time()
    model, init_model, static, val_auc, epochs = train(cfg)
    L = cfg["n_layers"]

    # last-layer [CLS] vectors for training customers (to fit probes and directions) and test customers (to evaluate)
    logit_te, a_te = run_model(model, data, idx["test"], static=static)
    _, a_tr = run_model(model, data, idx["train"], static=static)
    _, i_te = run_model(init_model, data, idx["test"], static=static)
    _, i_tr = run_model(init_model, data, idx["train"], static=static)
    h_tr, h_te = a_tr[L], a_te[L]
    z_tr, z_te, y_tr, y_te = z[idx["train"]], z[idx["test"]], y[idx["train"]], y[idx["test"]]

    # alignment: cosine between the gender mean difference and the default mean difference
    dz = h_tr[z_tr == 1].mean(0) - h_tr[z_tr == 0].mean(0)
    dy = h_tr[y_tr == 1].mean(0) - h_tr[y_tr == 0].mean(0)
    cosine = float(dz @ dy / (np.linalg.norm(dz) * np.linalg.norm(dy)))

    # LEACE at the last layer
    edit = make_leace(h_tr, z_tr)
    logit_rm, a_rm = run_model(model, data, idx["test"], static=static, edit_layer=L, edit_fn=edit)
    _, a_rm_tr = run_model(model, data, idx["train"], static=static, edit_layer=L, edit_fn=edit)
    before = fairness_metrics(y_te, logit_te, z_te, deny_rate)
    after = fairness_metrics(y_te, logit_rm, z_te, deny_rate)

    row = {"variant": name, **{c: cfg[c] for c in ["d", "n_layers", "n_heads", "dropout", "lr", "weight_decay", "fields"]},
           "params": sum(p.numel() for p in model.parameters()), "epochs": epochs,
           "val_auc": round(val_auc, 4), "test_auc": round(auc(y_te, logit_te), 4),
           "probe_female_trained": probe_auc(h_tr, z_tr, h_te, z_te),
           "probe_female_untrained": probe_auc(i_tr[L], z_tr, i_te[L], z_te),
           "probe_female_mlp": probe_auc(h_tr, z_tr, h_te, z_te, kind="mlp"),
           "probe_age40_trained": probe_auc(h_tr, data["age40"].numpy()[idx["train"]], h_te, data["age40"].numpy()[idx["test"]]),
           "cosine_gender_vs_default": round(cosine, 3),
           "DPD": round(before["DPD"], 4), "EOG": round(before["EOG"], 4),
           "auc_after_leace": round(auc(y_te, logit_rm), 4), "DPD_after_leace": round(after["DPD"], 4), "EOG_after_leace": round(after["EOG"], 4),
           "probe_after_leace": probe_auc(a_rm_tr[L], z_tr, a_rm[L], z_te),
           "seconds": round(time.time() - t0)}
    pd.DataFrame([row]).to_csv(out_path, mode="a", header=not os.path.exists(out_path), index=False)
    print(row, flush=True)
print("WORKER DONE", worker)
