# Draws the project diagram for the report. Run from the project root: python scripts/diagrams/<this file>.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = "#1c2330"; BLUE = "#dbe6f3"; BLUE_E = "#12355b"; GRAY = "#eef0f3"; GRAY_E = "#8a93a3"
RED = "#fbe3dc"; RED_E = "#c8553d"; GREEN = "#e3f1e4"; GREEN_E = "#3d8b4f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})

def box(ax, x, y, w, h, text, fc=BLUE, ec=BLUE_E, lw=1.2, ls="-", fs=7.6, bold=False, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    tx = x + w / 2 if ha == "center" else x + 0.08
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)

def arrow(ax, x0, y0, x1, y1, color=INK, ls="-", lw=1.2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

fig, ax = plt.subplots(figsize=(10, 4.3))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.3); ax.axis("off")

# ---- inputs (one token per record)
ax.text(1.25, 4.12, "Inputs: one token per record", ha="center", fontsize=9, fontweight="bold", color=INK)
box(ax, 0.15, 3.45, 2.2, 0.42, "[CLS] token (learned)", fc=GRAY, ec=GRAY_E)
recs = ["payment record 1", "payment record 2", "...", "payment record T"]
for k, r in enumerate(recs):
    y = 2.9 - k * 0.5
    if r == "...":
        ax.text(1.25, y + 0.2, "...", ha="center", fontsize=11, color=INK)
    else:
        box(ax, 0.15, y, 2.2, 0.42, r)
box(ax, 0.15, 0.55, 2.2, 0.62, "rich-input model only:\n108 application and\nother-credit fields -> 1 token",
    fc="white", ec=BLUE_E, ls="--", fs=7.0)
ax.text(1.25, 0.2, "T = 6 (Taiwan), up to 128 (Home Credit)\ntoken = categories + numbers + position",
        ha="center", fontsize=6.4, color="#555")

# ---- encoder
box(ax, 3.0, 1.0, 1.75, 2.9, "Transformer\nencoder\n\nL pre-norm layers\nwidth 64, 4 heads\n\nL = 2 (Taiwan)\nL = 3 (Home Credit)",
    fc=BLUE, ec=BLUE_E, bold=False)
for y in (3.66, 3.11, 2.6, 1.6, 0.86):
    arrow(ax, 2.4, y, 2.97, min(max(y, 1.1), 3.8))

# ---- CLS vector and head
box(ax, 5.15, 2.25, 1.65, 0.6, "summary vector h\n([CLS] output)", fc=GRAY, ec=GRAY_E, bold=True)
arrow(ax, 4.78, 2.55, 5.12, 2.55)
box(ax, 7.15, 2.25, 1.0, 0.6, "MLP head", fc=BLUE, ec=BLUE_E)
arrow(ax, 6.83, 2.55, 7.12, 2.55)
box(ax, 8.5, 2.25, 1.45, 0.6, "P(default)\ndeny or approve", fc=GREEN, ec=GREEN_E)
arrow(ax, 8.18, 2.55, 8.47, 2.55)

# ---- audit tools on h
box(ax, 4.95, 3.35, 2.05, 0.68, "Q1  Probe:\nlogistic regression that\nguesses gender from h", fc=RED, ec=RED_E, fs=7.0)
arrow(ax, 5.97, 2.88, 5.97, 3.32, color=RED_E)
box(ax, 4.95, 0.95, 2.05, 0.85, "Q2  LEACE edit h -> h':\nmen and women get the\nsame mean; the head\nthen runs on h'", fc=RED, ec=RED_E, fs=7.0)
arrow(ax, 5.97, 2.22, 5.97, 1.83, color=RED_E)
ax.add_patch(FancyArrowPatch((7.02, 1.6), (7.5, 2.22), arrowstyle="-|>", mutation_scale=9, color=RED_E,
                             lw=1.1, ls="--", connectionstyle="arc3,rad=0.25"))
box(ax, 7.55, 0.95, 2.4, 0.85, "Q2/Q3  Fairness on decisions:\nequalized-odds gap; compared\nwith reweighting, penalty and\ngroup cutoffs (Lecture 14)", fc=GREEN, ec=GREEN_E, fs=7.0)
arrow(ax, 9.2, 2.22, 9.2, 1.83, color=GREEN_E)

# ---- controls and attributes
box(ax, 3.0, 0.08, 6.95, 0.62, "", fc="white", ec=GRAY_E, lw=0.9)
ax.text(3.12, 0.38, "Gender and age are never inputs; they are used only as probe labels and for fairness metrics.\n"
        "Controls: untrained copy (floor), leak control given gender (known answer),\nrandom direction, 3 training seeds.", fontsize=6.8, va="center", color=INK)
fig.savefig("results/figures/diagram_architecture.pdf", bbox_inches="tight"); fig.savefig("results/figures/diagram_architecture.png", dpi=200, bbox_inches="tight")
