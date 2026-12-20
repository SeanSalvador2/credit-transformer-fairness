# Executed notebooks
Copies of the notebooks with all their outputs. Open an `.ipynb` in Jupyter, or an `.html` in any browser.
Names are `<notebook>_<model>_<attribute>`; model is `taiwan`, `hc` (Home Credit, payment history only) or `hc_rich` (Home Credit, rich inputs).

| File | What it is | Where it ran |
|---|---|---|
| `01_data_eda_baselines.html` | data, statistics, splits, tree baselines (both datasets) | Bouchet, by hand (HTML export) |
| `02_taiwan.html` | Taiwan transformer, 3 seeds, controls | Bouchet GPU, by hand (HTML export) |
| `04_hc_rich.*` | Home Credit transformer, rich inputs | Bouchet GPU, `scripts/run_all.sbatch` |
| `03_*` | probes, TCAV, erasure, steering | Bouchet GPU, `run_all` |
| `05_*` | sparse autoencoder | Bouchet GPU, `run_all` |
| `06_*` | fairness audit and Lecture 14 fixes | Bouchet GPU, `run_all` |
| `01_taiwan_part_cloud_cpu.ipynb`, `02_taiwan_cloud_cpu.ipynb` | earlier Taiwan runs on CPU, same numbers to the third decimal | cloud workspace, Dec 15 |

The payment-only Home Credit training notebook (`04_transformer_home_credit.ipynb` with `INPUTS = "payments"`) was run by hand in Jupyter, so it has no saved copy here; its results are in `results/hc_*.csv` and `results/hc_transformer_auc.csv`.
