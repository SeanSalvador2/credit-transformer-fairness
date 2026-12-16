# Do Credit Transformers Rebuild Gender?
**Probing and steering protected attributes in credit-history models**
Sean Salvador · CPSC 4710/5710 Trustworthy Deep Learning (Prof. Rex Ying) · Yale, Fall 2026

## What this project is
Banks are starting to use transformers that read a customer's raw payment history to predict credit default. Lenders can't use sex in credit decisions, so it's left out of the inputs. But a model can rebuild it from proxies in the history.

This project trains a small credit-history transformer and asks two questions:
1. **Is it encoded?** Does the model internally encode a customer's **gender** (primary) and **age** (secondary), even though it never sees them?
2. **Is it used?** If so, does the model actually use that information to predict default?

Explainability tools answer both, and steering tests what happens to accuracy and fairness when the information is removed.

## Approach (pipeline)
```
data + baselines → transformer (+ controls) → probes → TCAV → removal / steering → SAE → fairness comparison
       01              02 (Taiwan), 04 (HC)    └──────────── 03 ────────────┘     05          06
```
| Step | Question it answers | Course link |
|---|---|---|
| **Probes** | Can a simple classifier read gender off the model's internal `[CLS]` vector? | L07 p7, L06 p21–22 |
| **TCAV** | Is the default prediction sensitive to the gender direction? | L06 p20–26 |
| **Removal / steering** | If we remove or push the gender direction, do predictions and fairness gaps change, and at what accuracy cost? | L07; LEACE goes beyond the lectures |
| **SAE** | Which internal features carry gender, and what payment patterns trigger them? | L07 p15–32 |
| **Fairness comparison** | Is there a gap to fix, and how does steering compare with group cutoffs and a fairness penalty? | L14 p17–19, p25, p31–51 |

Every result is read against controls: an **untrained** copy of the model (floor), the same architecture **trained to predict gender** (ceiling), a twin model that is **given gender** (known-answer test), and **random directions**.

Fairness metrics: demographic parity difference (DPD), **equalized odds gap (EOG, main)**, disparate impact ratio (DIR).

## Data
| Dataset | Role | Inputs the model sees | Label | Protected attrs (never inputs) |
|---|---|---|---|---|
| [Taiwan Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | pilot, for fast debugging | 6 months × (repayment status, bill, amount paid) | `default payment next month` | `SEX`, `AGE` |
| [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) | main | up to the 128 most recent installment payments (`installments_payments.csv`) | `TARGET` | `CODE_GENDER`, `DAYS_BIRTH` |

Raw data is **not** in the repo. See `SETUP.md` → "Get the data".

## Repo layout
```
credit_transformer_fairness/
├── README.md            ← you are here
├── PLAN.md              ← day-by-day plan to Dec 20, run order, risks
├── DECISIONS.md         ← every design decision + why (for the report)
├── RESULTS.md           ← running log of numbers (notebook 01 filled in; the rest are empty tables)
├── SETUP.md             ← Bouchet environment + data download
├── requirements.txt
├── notebooks/
│   ├── 01_data_eda_baselines.ipynb        ← data, EDA, splits, baselines, proxy check (both datasets)
│   ├── 02_transformer_taiwan.ipynb        ← Taiwan model, extra seeds, leak control, ceiling
│   ├── 03_probes_tcav_steering.ipynb      ← probes, TCAV, removal, steering (set DATASET at the top)
│   ├── 04_transformer_home_credit.ipynb   ← Home Credit model and the same controls (GPU)
│   ├── 05_sae.ipynb                       ← sparse autoencoder (set DATASET at the top)
│   └── 06_fairness_audit_baselines.ipynb  ← audit + group cutoffs + fairness penalty + steering on one plot
├── src/
│   ├── utils.py         ← metrics, fairness, bootstrap, split loading, fast linear probe
│   ├── model.py         ← the transformer (with the hook that lets us read and edit the [CLS] vector)
│   └── interp.py        ← tools from notebook 03 packaged for notebooks 05 and 06
├── scripts/             ← env setup, data download, batch job
├── data/raw/            ← downloaded files (git-ignored)
├── data/processed/      ← splits, sequences, tensors, activations (git-ignored)
├── results/             ← result CSVs + figures (tracked)
├── checkpoints/         ← model weights (git-ignored)
└── docs/
    ├── report/          ← final report skeleton (LaTeX) + references.bib
    ├── literature/      ← literature review (short and full)
    ├── milestone_outline.md
    └── proposal/        ← submitted proposal (pdf + LaTeX source)
```

## How to run
1. One-time setup on Bouchet: `SETUP.md`.
2. Run the notebooks from the `notebooks/` folder in this order: **01 → 02 → 03 → 05 → 06** for Taiwan (CPU, about 15 minutes in total), then **04 → 03 → 05 → 06** for Home Credit (GPU), twice: once with `INPUTS = "payments"` in 04 and `DATASET = "hc"` in the others, once with `INPUTS = "rich"` and `DATASET = "hc_rich"`. The step-by-step run order is the last section of `SETUP.md`. Afterwards `python scripts/make_report_assets.py` rebuilds the report tables and comparison figures.
3. After each notebook, copy the key numbers into `RESULTS.md`, and any new choices into `DECISIONS.md`.

**Status (Dec 15):** notebooks 02, 03, 05 and 06 have been run on the real Taiwan data. Results are in `RESULTS.md`, tables in `results/`, plots in `results/figures/`, and the notebooks with their outputs in `notebooks/executed/`. Both Home Credit paths (payment-only and rich inputs) have only been code-tested on made-up stand-in data and have no real results yet. `docs/report/report.tex` is a draft with the Taiwan results filled in and red placeholders for Home Credit; it has not been compiled yet, so expect to fix small LaTeX errors on the first Overleaf build.

**Fixed for the whole project** (don't change midway, or earlier results stop matching): `SEED = 42`, the saved splits in `data/processed/*_splits.csv`, and `MAX_LEN = 128`.

## Key dates
| Date | What |
|---|---|
| Fri Nov 13, 11:59pm ET | **Milestone** (15%) |
| Thu Dec 10 | Exam |
| Sun Dec 20 | **Final report** (20%) |

## Docs
- `PLAN.md`: what to do next and by when
- `DECISIONS.md`: why things are the way they are
- `RESULTS.md`: what we've found so far
- `docs/literature/`: literature review and what it changed in the design
- `docs/report/`: final report skeleton
- `docs/proposal/proposal.pdf`: the submitted proposal

**New here? Start with `docs/walkthrough/walkthrough.pdf` (slides) or `docs/walkthrough/WALKTHROUGH.md`.**
