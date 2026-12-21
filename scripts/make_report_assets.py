"""Turn the CSV files in results/ into the LaTeX tables and the cross-dataset figures the report uses.

Run from the project root after any notebook has produced new results:
    python scripts/make_report_assets.py

It only uses the datasets whose results exist, so it works with Taiwan alone and picks up
Home Credit ("hc" = payment history only, "hc_rich" = rich inputs) as soon as those files appear.
Tables go to docs/report/tables/*.tex, figures to results/figures/compare_*.png.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results"
FIG = os.path.join(RES, "figures")
TAB = os.path.join("docs", "report", "tables")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# short name used in file names -> name printed in the report
NAMES = {"taiwan": "Taiwan", "hc": "Home Credit (payments)", "hc_rich": "Home Credit (rich inputs)"}


# read a results file, or return None if that notebook has not been run yet
def read(name):
    path = os.path.join(RES, name)
    return pd.read_csv(path) if os.path.exists(path) else None


# write one LaTeX table body (the report wraps it in a table environment)
def write_table(name, header, rows, align):
    lines = ["\\begin{tabular}{" + align + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(str(c) for c in r) + " \\\\" if r != "rule" else "\\midrule" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(TAB, name + ".tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name + ".tex")


f3 = lambda x: "--" if x is None or pd.isna(x) else f"{x:.3f}"
f4 = lambda x: "--" if x is None or pd.isna(x) else f"{x:.4f}"
pct = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}\\%"

# the datasets that have probe results
done = [d for d in NAMES if read(f"{d}_probes.csv") is not None]
print("datasets with results:", done)

# ---------- Table 1: default-prediction AUC
rows = []
base = read("baseline_auc.csv")
for d in NAMES:
    t = read("transformer_auc.csv" if d == "taiwan" else f"{d}_transformer_auc.csv")
    if t is None:
        continue
    if d == "hc_rich":
        tree = read("hc_rich_tree_check.csv")
        best = tree.loc[tree["target"] == "TARGET", "test_auc"].iloc[0]
    else:
        best = base.loc[base["dataset"] == {"taiwan": "taiwan", "hc": "home_credit"}[d], "test_auc"].max()
    tr = t.loc[t["model"] == "transformer (trained)", "test_auc"]
    get = lambda m: t.loc[t["model"] == m, "test_auc"].iloc[0] if (t["model"] == m).any() else np.nan
    spread = f" $\\pm$ {tr.std():.4f}" if len(tr) > 1 else ""
    rows.append([NAMES[d], f3(best), f"{tr.mean():.4f}{spread}", len(tr), f3(get("transformer (untrained)")), f3(get("leak control (sees gender)"))])
if rows:
    write_table("auc", ["Dataset", "Best tree baseline", "Transformer", "Seeds", "Untrained", "Leak control"], rows, "lccccc")

# ---------- Table 2: probes (best layer), with floor, references and the known-answer control
rows = []
for d in done:
    p, ci = read(f"{d}_probes.csv"), read(f"{d}_probe_ci.csv")
    for attr in ["female", "age40"]:
        c = ci[(ci["model"] == "trained") & (ci["attribute"] == attr)].iloc[0]
        u = ci[(ci["model"] == "untrained") & (ci["attribute"] == attr)].iloc[0]
        best = lambda model, kind: p[(p["model"] == model) & (p["attribute"] == attr) & (p["probe"] == kind)]["test_auc"].max()
        leak = f"{best('leak control', 'linear'):.3f} / {best('leak control', 'mlp'):.3f}" if attr == "female" else "--"
        rows.append([NAMES[d], {"female": "female", "age40": "age $\\geq 40$"}[attr], f"{c['probe_auc']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]",
                     f3(best("trained", "mlp")), f3(u["probe_auc"]), f3(c["proxy_check"]), f3(c["ceiling"]), leak])
if rows:
    write_table("probes", ["Dataset", "Attribute", "Trained, linear [95\\% CI]", "Trained, MLP", "Untrained", "Tree proxy", "Ceiling", "Leak control (lin / MLP)"],
                rows, "llcccccc")

# ---------- Table 3: removal at the last layer (gender), one block per dataset
rows = []
for d in done:
    r = read(f"{d}_female_removal.csv")
    if r is None:
        continue
    last = r["layer"].max()
    r = r[r["layer"] == last]
    if rows:
        rows.append("rule")
    for model, kinds in [("trained", ["nothing", "probe CAV", "mean difference", "LEACE", "LEACE within default groups", "random direction (mean of 20)"]),
                         ("leak control", ["nothing", "LEACE"])]:
        for k in kinds:
            x = r[(r["model"] == model) & (r["removed"] == k)]
            if len(x) == 0:
                continue
            x = x.iloc[0]
            rows.append([NAMES[d], model, k.replace("LEACE within default groups", "conditional LEACE").replace(" (mean of 20)", ""), f4(x["test_auc"]), f4(x["DPD"]), f4(x["EOG"]),
                         pct(x["flips"]), f3(x["reprobe_linear"]), f3(x["reprobe_mlp"])])
if rows:
    write_table("removal", ["Dataset", "Model", "Removed", "AUC", "DPD", "EOG", "Flips", "Re-probe lin.", "Re-probe MLP"], rows, "lllcccccc")

# ---------- Table 4: is the attribute direction the risk direction?
rows = []
for d in done:
    for attr in ["female", "age40"]:
        a = read(f"{d}_{attr}_alignment.csv")
        if a is None:
            continue
        a = a[a["layer"] == a["layer"].max()].set_index("model")
        rows.append([NAMES[d], {"female": "female", "age40": "age $\\geq 40$"}[attr], f"{a.loc['trained', 'cosine_attr_vs_default']:.2f}", f"{a.loc['trained', 'group_gap_in_sd']:.2f}",
                     f"{a.loc['leak control', 'cosine_attr_vs_default']:.2f}", f"{a.loc['leak control', 'group_gap_in_sd']:.2f}"])
if rows:
    write_table("alignment", ["Dataset", "Attribute", "Cosine (trained)", "Gap in SD (trained)", "Cosine (leak)", "Gap in SD (leak)"], rows, "llcccc")

# ---------- Table 5: audit of the unedited model, and Table 6: comparison of mitigations (gender)
audit_rows, trade_rows = [], []
for d in done:
    a = read(f"{d}_female_audit.csv")
    if a is not None:
        a = a.rename(columns={a.columns[0]: "gap_name"}).set_index("gap_name")
        for g, label in [("DPD", "statistical parity"), ("TPR_gap", "TPR gap"), ("FPR_gap", "FPR gap"), ("EOG", "equalized odds")]:
            x = a.loc[g]
            audit_rows.append([NAMES[d], label, f"{x['gap']:.4f} [{x['lo']:.3f}, {x['hi']:.3f}]", f3(x["chance_level_mean"]), f3(x["p_value"])])
    t = read(f"{d}_female_tradeoff.csv")
    if t is not None:
        if trade_rows:
            trade_rows.append("rule")
        for _, x in t.iterrows():
            name = x["method"].replace(" (uses gender at decision time)", "$^\\dagger$").replace("λ", "$\\lambda$").replace("LEACE within default groups", "conditional LEACE")
            trade_rows.append([NAMES[d], name, f4(x["test_auc"]), f"{x['EOG']:.3f} [{x['EOG_lo']:.3f}, {x['EOG_hi']:.3f}]", f"{x['DPD']:.4f} [{x['DPD_lo']:.3f}, {x['DPD_hi']:.3f}]"])
if audit_rows:
    write_table("audit", ["Dataset", "Gap", "Value [95\\% CI]", "Under shuffled groups", "$p$"], audit_rows, "llccc")
if trade_rows:
    write_table("tradeoff", ["Dataset", "Method", "AUC", "EOG [95\\% CI]", "DPD [95\\% CI]"], trade_rows, "llccc")

# ---------- Table 7: seeds (gender, LEACE at the last layer)
rows = []
for d in done:
    s = read(f"{d}_female_seeds.csv")
    if s is None:
        continue
    for _, x in s.iterrows():
        rows.append([NAMES[d], int(x["seed"]), f4(x["default_auc"]), f3(x["probe_trained"]), f3(x["probe_untrained"]), f3(x["tcav"]), f4(x["auc_after_removal"]), f3(x["EOG_before"]), f3(x["EOG_after"])])
if rows:
    write_table("seeds", ["Dataset", "Seed", "AUC", "Probe", "Probe (untrained)", "TCAV", "AUC after LEACE", "EOG before", "EOG after"], rows, "lcccccccc")

# ---------- Figure: gender probe AUC across datasets (the "does richer input leak more?" picture)
if done:
    fig, ax = plt.subplots(figsize=(max(6.5, 2.2 + 2.6 * len(done)), 3.8))
    series = [("untrained (floor)", "gray"), ("trained", "C3"), ("tree proxy on inputs", "C0"), ("leak control", "C2")]
    width = 0.2
    for i, d in enumerate(done):
        p, ci = read(f"{d}_probes.csv"), read(f"{d}_probe_ci.csv")
        c = ci[(ci["model"] == "trained") & (ci["attribute"] == "female")].iloc[0]
        u = ci[(ci["model"] == "untrained") & (ci["attribute"] == "female")].iloc[0]
        leak = p[(p["model"] == "leak control") & (p["attribute"] == "female") & (p["probe"] == "linear")]["test_auc"].max()
        vals = [u["probe_auc"], c["probe_auc"], c["proxy_check"], leak]
        for k, ((label, color), v) in enumerate(zip(series, vals)):
            ax.bar(i + (k - 1.5) * width, v, width, color=color, label=label if i == 0 else None)
        # 95% interval on the trained probe
        ax.errorbar(i - 0.5 * width, c["probe_auc"], yerr=[[c["probe_auc"] - c["lo"]], [c["hi"] - c["probe_auc"]]], color="black", capsize=3)
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.set_xticks(range(len(done)))
    ax.set_xticklabels([NAMES[d] for d in done])
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("AUC for reading gender (linear probe, test)")
    ax.set_title("How readable is gender from the model?")
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "compare_gender_probe.png"), dpi=150)
    plt.close()
    print("wrote compare_gender_probe.png")

# ---------- Figure: what LEACE changes, per dataset (AUC, statistical parity gap, equalized-odds gap)
# drawn at the size it is printed (full text width), so the labels stay readable in the report
have = [d for d in done if read(f"{d}_female_removal.csv") is not None]
if have:
    short = {"taiwan": "Taiwan", "hc": "HC\npayments", "hc_rich": "HC\nrich inputs"}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for k, (col, title) in enumerate([("test_auc", "Default AUC"), ("DPD", "Denial-rate gap (DPD)"), ("EOG", "Equalized-odds gap (EOG)")]):
        for i, d in enumerate(have):
            r = read(f"{d}_female_removal.csv")
            r = r[(r["layer"] == r["layer"].max()) & (r["model"] == "trained")].set_index("removed")
            for off, key, color, label in [(-0.21, "nothing", "gray", "original"), (0.21, "LEACE", "C3", "after LEACE")]:
                v = r.loc[key, col]
                ax[k].bar(i + off, v, 0.4, color=color, label=label if i == 0 else None)
                # value on top of each bar
                ax[k].text(i + off, v, f"{v:.3f}", ha="center", va="bottom", fontsize=5.8)
        ax[k].set_xticks(range(len(have)))
        ax[k].set_xticklabels([short.get(d, d) for d in have], fontsize=8)
        ax[k].set_title(title, fontsize=9)
        ax[k].tick_params(axis="y", labelsize=7.5)
        ax[k].spines[["top", "right"]].set_visible(False)
        if col == "test_auc":
            ax[k].set_ylim(0.6, 0.8)
        else:
            ax[k].set_ylim(0, ax[k].get_ylim()[1] * 1.12)
    # one legend above the three panels, so it never covers a bar
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.9))
    plt.savefig(os.path.join(FIG, "compare_leace_cost.png"), dpi=200)
    plt.close()
    print("wrote compare_leace_cost.png")

# ---------- Architecture sweep on Taiwan (scripts/sweep_taiwan.py): table and figure
sweep = read("taiwan_sweep.csv")
if sweep is not None:
    order = sweep.sort_values(["fields", "params"])
    rows = []
    for _, x in order.iterrows():
        if x["fields"] and not rows[-1] == "rule" and not order.loc[order.index[list(order.index).index(_) - 1], "fields"]:
            rows.append("rule")
        rows.append([x["variant"].replace("+ ", "with ").replace("1 layers", "1 layer"), f"{x['params'] / 1000:.0f}k", f4(x["test_auc"]), f3(x["probe_female_trained"]), f3(x["probe_female_untrained"]),
                     f"{x['cosine_gender_vs_default']:.2f}", f4(x["auc_after_leace"]), f3(x["EOG"]), f3(x["EOG_after_leace"])])
    write_table("sweep", ["Variant", "Parameters", "Test AUC", "Gender probe", "Probe (untrained)", "Cosine", "AUC after LEACE", "EOG", "EOG after LEACE"], rows, "lcccccccc")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for flag, color, label in [(False, "C0", "payment history only"), (True, "C1", "+ credit limit, education, marital status")]:
        s = sweep[sweep["fields"] == flag]
        ax[0].scatter(s["params"], s["test_auc"], color=color, label=label)
        ax[1].scatter(s["probe_female_untrained"], s["probe_female_trained"], color=color)
        ax[2].scatter(s["cosine_gender_vs_default"], s["auc_after_leace"] - s["test_auc"], color=color)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("model parameters")
    ax[0].set_ylabel("test AUC (default)")
    ax[0].set_title("Default AUC vs. model size")
    ax[0].legend(fontsize=7, loc="lower left")
    lim = [0.53, 0.61]
    ax[1].plot(lim, lim, color="black", lw=0.8, ls=":")
    ax[1].set_xlabel("gender probe AUC, untrained copy")
    ax[1].set_ylabel("gender probe AUC, trained model")
    ax[1].set_title("Gender probe: trained vs. untrained")
    ax[2].set_xlabel("cosine(gender direction, default direction)")
    ax[2].set_ylabel("change in test AUC after LEACE")
    ax[2].set_title("Cost of LEACE vs. alignment")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "taiwan_sweep.png"), dpi=150)
    plt.close()
    print("wrote taiwan_sweep.png")
