# Do Credit Transformers Rebuild Gender?
**Probing and steering protected attributes in credit-history models**
Sean Salvador · CPSC 4710/5710 Trustworthy Deep Learning (Prof. Rex Ying) · Yale, Fall 2026

**Report:** [`docs/report/report.pdf`](docs/report/report.pdf) · **Walkthrough slides:** [`docs/walkthrough/walkthrough.pdf`](docs/walkthrough/walkthrough.pdf) · **All numbers:** [`RESULTS.md`](RESULTS.md)

## What this project is
Banks are starting to use transformers that read a customer's raw payment history to predict credit default. Lenders can't use sex in credit decisions, so it's left out of the inputs. But a model could rebuild it from proxies.

This project trains small credit-history transformers that never see gender or age and asks:
1. **Encoded:** can gender (primary) or age 40+ (secondary) be read from the model's internal summary of an applicant?
2. **Used:** if that information is removed inside the model, do decisions and fairness gaps change?
3. **Cost:** how does removing it compare with the standard fairness fixes from Lecture 14?

## Main findings
| Model | AUC (tree baseline) | Gender probe, trained / untrained | Equalized-odds gap | Gap after erasure (AUC) |
|---|---|---|---|---|
| Taiwan, payment history | 0.767 (0.774) | 0.553 / 0.556 | 0.052 (not significant) | 0.095 (0.758) |
| Home Credit, payment history | 0.644 (0.635) | 0.532 / 0.537 | 0.027 | 0.027 (0.635) |
| Home Credit, rich inputs | 0.762 (0.754) | 0.697 / 0.616 | 0.070 (p < 0.01) | 0.021 (0.746) |

- From payment history alone the model does not rebuild gender, and erasing it does not help.
- With realistic application inputs it does, and its decisions show significant gender and age gaps. Erasure (LEACE) cuts the gender gap by about 70% in all three seeds, but costs accuracy because the gender direction nearly coincides with the risk direction.
- Reweighting the training data (gap 0.012, -0.002 AUC) or leaving out the job fields (gap 0.021, -0.003 AUC) does as well for gender at a lower cost.

## Data
| Dataset | Role | Inputs the model sees | Protected attributes (never inputs) |
|---|---|---|---|
| [Taiwan Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | pilot | 6 months of repayment status, bill and payment | `SEX`, `AGE` |
| [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) | main | up to 128 installment payments; the rich model also gets 108 application and other-credit columns | `CODE_GENDER`, `DAYS_BIRTH` |

Raw data is not in the repo (size and Kaggle terms). `scripts/download_data.sh` downloads it; see `SETUP.md`.

## How to reproduce
1. **Environment** (Python 3.11): `pip install -r requirements.txt`. Bouchet-specific steps are in `SETUP.md`.
2. **Data:** put the Taiwan file and the five Home Credit files in `data/raw/` (`bash scripts/download_data.sh` with a Kaggle token).
3. **Data prep and baselines (CPU):** run `notebooks/01_data_eda_baselines.ipynb`.
4. **Everything else, unattended (one GPU, about 3 hours):**
   ```bash
   mkdir -p logs
   sbatch scripts/run_all.sbatch          # or: nohup bash scripts/run_all.sbatch > logs/run_all.out 2>&1 &
   sbatch scripts/run_extras.sbatch       # field ablation (7 retrains), about 1.5 to 2.5 hours
   cat logs/progress.log                  # progress; finished steps are skipped on a rerun
   ```
   `run_all` executes notebooks 04 (both input sets), 02, then 03, 05 and 06 for every model and attribute, and saves each executed notebook with its outputs to `notebooks/executed/`.
5. **Architecture sweep (optional, CPU is enough):** `python scripts/sweep_taiwan.py` (21 Taiwan variants, writes `results/taiwan_sweep.csv`).
6. **Tables and figures for the report:** `python scripts/make_report_assets.py` (rebuilds `docs/report/tables/` and the comparison figures from `results/`). The two diagrams come from `python scripts/diagrams/architecture.py` and `python scripts/diagrams/process.py`.

Fixed for the whole project: `SEED = 42` (plus seeds 43 and 44 for repeats), the saved splits in `data/processed/*_splits.csv`, and `MAX_LEN = 128`.

To run a single notebook by hand, open it in Jupyter and set the variables in its first code cell (`DATASET = "taiwan" | "hc" | "hc_rich"`, `ATTR = "female" | "age40"`, and `INPUTS = "payments" | "rich"` in notebook 04).

## Code
| File | What it does |
|---|---|
| `notebooks/01_data_eda_baselines.ipynb` | data cleaning, statistics, fixed splits, tree baselines, how much the inputs give away about gender |
| `notebooks/02_transformer_taiwan.ipynb` | Taiwan transformer (3 seeds), untrained copy, ceiling model, leak control |
| `notebooks/04_transformer_home_credit.ipynb` | the same for Home Credit, payment-only or rich inputs |
| `notebooks/03_probes_tcav_steering.ipynb` | main analysis: probes, TCAV, erasure (LEACE), steering, alignment |
| `notebooks/05_sae.ipynb` | sparse autoencoder on the summary vector |
| `notebooks/06_fairness_audit_baselines.ipynb` | fairness gaps with intervals; reweighting, penalty and group cutoffs compared with erasure |
| `scripts/rich_field_ablation.py` | retrains the rich model with one group of input fields hidden at a time |
| `scripts/sweep_taiwan.py` | 21 architecture variants on Taiwan |
| `scripts/tcav_extended.py`, `scripts/run_tcav.sbatch` | TCAV with three kinds of concept vector, per-class scores and a finite-step check, on every seed and the leak control |
| `scripts/make_report_assets.py` | report tables and comparison figures |
| `scripts/diagrams/architecture.py`, `scripts/diagrams/process.py` | the model diagram and the project-process diagram in the report |
| `scripts/run_all.sbatch`, `scripts/run_extras.sbatch` | Slurm jobs that run everything above unattended (see `SETUP.md`) |
| `scripts/run_notebook.sbatch`, `scripts/setup_env.sh`, `scripts/download_data.sh` | run one notebook as a job; create the conda environment; download the data |
| `src/model.py`, `src/interp.py`, `src/utils.py` | the transformer; probes and LEACE; metrics, bootstrap and data loading |

Each notebook explains what a step does and how to read its output before the code.

## Outputs
- `results/*.csv`: every number, named `<dataset>_<attribute>_<what>.csv` (dataset is `taiwan`, `hc` or `hc_rich`)
- `results/figures/*.png`: every plot, same naming
- `notebooks/executed/`: notebooks with their outputs, from the Bouchet run (index in its `README.md`)
- `RESULTS.md`: all results with a plain reading of each; `DECISIONS.md`: why each design choice was made
- `docs/report/`: the report (`report.pdf`, source `report.tex`; `report_long.tex` is a longer draft with more detail)
- `docs/walkthrough/`: slides that walk through the whole project
- `docs/literature/`: literature review
- `docs/proposal/`: the original proposal
- `docs/archive/`: older planning files, kept for the record

## Use of AI tools
Claude (Anthropic) helped me execute, write and debug the code and formalize the report from my own drafts, plots and analysis.
