# Draws the project diagram for the report. Run from the project root: python scripts/diagrams/<this file>.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
INK="#1c2330"; BLUE="#dbe6f3"; BLUE_E="#12355b"; GRAY="#eef0f3"; GRAY_E="#8a93a3"
RED="#fbe3dc"; RED_E="#c8553d"; GREEN="#e3f1e4"; GREEN_E="#3d8b4f"; AMB="#fdf1d8"; AMB_E="#b7802a"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7})
def box(ax,x,y,w,h,t,fc,ec,fs=6.9,bold=False,ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.06",fc=fc,ec=ec,lw=1.1,ls=ls))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=INK,fontweight="bold" if bold else "normal",linespacing=1.25)
def arrow(ax,x0,y0,x1,y1,c=INK,ls="-"):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=9,color=c,lw=1.1,ls=ls,shrinkA=0,shrinkB=0))

stages=[
 ("1. Data, baselines","Taiwan (30k) and\nHome Credit (292k);\nfixed splits; tree\nbaselines; what the\ninputs give away",
  "Trees: AUC 0.77\nand 0.64; inputs\nreveal little gender\n(tree 0.58, 0.56)"),
 ("2. Taiwan pilot","Transformer and\ncontrols; probes,\nTCAV, LEACE, SAE,\nLecture 14 fixes",
  "Gender not encoded\n(0.553 vs 0.556\nuntrained); erasure\nmakes gap worse"),
 ("3. Size sweep","21 variants of\nwidth, depth, heads,\ndropout and\nlearning rate",
  "AUC 0.760-0.769;\nevery finding holds\nfor every variant"),
 ("4. Realistic inputs","Add rich-input model:\npayments + 108\napplication and\nother-credit fields",
  "Why: payment history\nalone gave the tools\nnothing to find"),
 ("5. Home Credit (GPU)","Payment-only and\nrich-input models,\n3 seeds each; full\npipeline on Bouchet",
  "Rich model encodes\ngender (0.697 vs\n0.616); erasure cuts\ngap 0.070 -> 0.021,\ncosts 0.016 AUC"),
 ("6. Field ablation","Retrain rich model\nhiding one group of\nfields at a time",
  "Job fields drive\nthe gap: hiding them\ngives 0.021 at\n-0.003 AUC"),
]
n=len(stages); W=1.52; gap=0.14; x0=0.05
fig,ax=plt.subplots(figsize=(10,4.1)); ax.set_xlim(0,10.05); ax.set_ylim(0,4.1); ax.axis("off")
ax.text(0.05,3.95,"Blue: what we did      Green: what we found      Amber: why the plan changed",fontsize=7.2,color=INK)
for i,(t,what,found) in enumerate(stages):
    x=x0+i*(W+gap)
    box(ax,x,3.42,W,0.38,t,GRAY,GRAY_E,fs=6.7,bold=True)
    box(ax,x,2.22,W,1.12,what,BLUE,BLUE_E,fs=6.5)
    fc,ec=(AMB,AMB_E) if i==3 else (GREEN,GREEN_E)
    box(ax,x,0.98,W,0.95,found,fc,ec,fs=6.5)
    arrow(ax,x+W/2,2.2,x+W/2,1.96,c=GREEN_E)
    if i<n-1:
        arrow(ax,x+W+0.01,2.78,x+W+gap-0.01,2.78)
box(ax,0.05,0.08,9.95,0.62,"",GRAY,GRAY_E)
ax.text(0.17,0.39,"Tried, did not help:   TCAV scores flipped across seeds   |   sparse autoencoder found no gender feature   |\n"
        "removing the probe direction changed no decisions   |   a nonlinear probe still reads gender after erasure",
        fontsize=6.9,va="center",color=INK)
fig.savefig("results/figures/diagram_process.pdf",bbox_inches="tight"); fig.savefig("results/figures/diagram_process.png",dpi=200,bbox_inches="tight")
