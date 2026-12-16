# Setup: Bouchet + data
One-time setup. Commands follow the YCRC docs as of Nov 2026 ([Bouchet](https://docs.ycrc.yale.edu/clusters/bouchet/), [conda guide](https://docs.ycrc.yale.edu/clusters-at-yale/guides/conda/)). If something doesn't match what you see, the YCRC docs win. Course accounts may also have their own partition or account name, so check what your allocation uses.

## 1. Where to put the project
- Put this folder in **project space**, not scratch. Scratch files are purged after 30 days, and the final report is more than 30 days away.
- Run `mydirectories` on Bouchet to see your paths. There's also a `~/project_pi_<netid>` shortcut.
- Upload with Open OnDemand's file browser (https://ood-bouchet.ycrc.yale.edu), `scp`, or `git clone` if you push this to GitHub.

## 2. Conda environment (once)
YCRC says to create conda envs on a **compute node, not the login node**. `scripts/setup_env.sh` has all of this:
```bash
# get a small interactive CPU session
salloc --partition=devel --mem=15G --time=2:00:00 --cpus-per-task=2

module load miniconda
conda create -y -n tdl python=3.11 pip
conda activate tdl
pip install -r requirements.txt

# make the env show up in Open OnDemand's Jupyter menu
module reset
ycrc_conda_env.sh update
```
Then in Open OnDemand: **Develop → Restart Web Server**, so the `tdl` env appears in the Jupyter app's environment menu.

Check the GPU from a GPU session:
```bash
salloc --partition=gpu_devel --gpus=1 --mem=16G --time=1:00:00
module load miniconda && conda activate tdl
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Jupyter sessions
Open OnDemand → Jupyter app → pick the `tdl` environment.
| Work | Partition | GPUs | Memory | Time |
|---|---|---|---|---|
| Notebook 01 (data + baselines) | `day` or `devel` (CPU) | 0 | **16 GB** | 1–2 h |
| Taiwan transformer | CPU is fine, or `gpu_devel` | 0–1 | 8 GB | 1 h |
| Home Credit transformer, probes, SAE, steering | `education_gpu` (course account); see "Session settings that work" at the end | 1 | 64 GB total (8 cores × 8 GB) | 2–6 h |

One small GPU is plenty; the models are tiny. Bigger GPUs (H100/H200) usually mean longer queue waits. To run a whole notebook as a batch job instead, see `scripts/run_notebook.sbatch`.

## 4. Get the data
`scripts/download_data.sh` does both. It needs internet; if a compute node can't reach the internet, run it on a login node, or download on your laptop and upload to `data/raw/`.

**Taiwan (UCI):** downloads automatically (also handled inside notebook 01).

**Home Credit (Kaggle):** this needs a login, so:
1. Go to https://www.kaggle.com/competitions/home-credit-default-risk and accept the competition rules. This is needed even though the competition is closed.
2. Kaggle → Settings → **Create New API Token** → downloads `kaggle.json`.
3. On Bouchet: `mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
4. Run `bash scripts/download_data.sh` from the project root.

Every notebook needs two Home Credit files: `application_train.csv` (~160 MB) and `installments_payments.csv` (~720 MB). The rich-input model (notebook 04 with `INPUTS = "rich"`) also reads `bureau.csv` (~170 MB), `credit_card_balance.csv` (~425 MB) and `previous_application.csv` (~405 MB). The script downloads all five. If one of the three extra files is missing, notebook 04 skips that source and says so.

**Expected `data/raw/` contents:**
```
data/raw/
├── default of credit card clients.xls
├── application_train.csv
├── installments_payments.csv
├── bureau.csv                    (rich inputs only)
├── credit_card_balance.csv       (rich inputs only)
└── previous_application.csv      (rich inputs only)
```

## 5. Git (optional but recommended)
`.gitignore` already excludes data, checkpoints, and `kaggle.json`. Commit after each phase so you can always get back to a working version.

## Notes added Dec 14
- **Outage:** a Bouchet banner on Dec 14 says about half the compute nodes are down, with a fix expected around Dec 16. Taiwan (notebooks 02, 03, 05, 06) needs no GPU and runs in about 15 minutes on a CPU node. See "Bouchet outage" in `PLAN.md` for the Home Credit fallbacks.
- **New package:** `scipy` (for the TCAV t-test). `pip install -r requirements.txt` picks it up.
- **Home Credit notebooks (04, then 03/05/06 with `DATASET = "hc"`):** ask for 1 GPU and 32 GB RAM.

## Home Credit run order (added Dec 15)
Taiwan is already done (results are in the folder). This is everything left to run. Use one Jupyter session with 1 GPU and 32 GB RAM for steps 3 to 6.

| Step | Notebook | Setting to change in the first code cell | Rough time on a GPU |
|---|---|---|---|
| 1 | get the data | `bash scripts/download_data.sh` (5 Home Credit files) | 10 min |
| 2 | 01 (CPU, 16 GB) | none; run top to bottom | 20 to 40 min |
| 3 | 04 | `QUICK = True`, `INPUTS = "payments"`: a fast check that everything runs | a few minutes |
| 4 | 04 | `QUICK = False`, `INPUTS = "payments"` | 1 to 2 h |
| 5 | 03, 05, 06 | `DATASET = "hc"`; in 03 and 06 run once with `ATTR = "female"` and once with `ATTR = "age40"` | about 1 h in total |
| 6 | 04, then 03, 05, 06 | `INPUTS = "rich"` in 04, then `DATASET = "hc_rich"` in the others | same again |
| 7 | report assets | `python scripts/make_report_assets.py` from the project root | seconds |

Times are estimates: the Home Credit notebooks have only been run on small made-up data so far. The two `INPUTS` runs save under different names (`hc_*` and `hc_rich_*`) and do not overwrite each other. Each `*_tensors.pt` file is about 1.6 GB.

If the queue is short on time, the order of value is: step 4 and 5 with `ATTR = "female"` first, then step 6, then the `age40` reruns.

To run a notebook without keeping a browser open: `sbatch scripts/run_notebook.sbatch notebooks/04_transformer_home_credit.ipynb` (edit the setting in the notebook first).

When done, zip `results/` (it is small) and send it back; the checkpoints and tensors can stay on Bouchet.

## Session settings that work (added Dec 16, after a kernel crash)
The course account uses the **`education_gpu`** partition, not `gpu_devel`. In the Open OnDemand Jupyter form:

| Field | Value | Why |
|---|---|---|
| Number of hours | 6 | the full notebook 04 run trains six models |
| Number of cores | 8 | |
| Memory per CPU core in GiB | 8 | **memory is per core**: total = cores × this = 64 GB. The form's default of 1 core × 4 GiB gives only 4 GB in total, and the kernel dies while loading Home Credit ("The kernel appears to have died") |
| Partitions | `education_gpu` | |
| Number of GPUs per node | 1 | |

Notebook 04 prints the memory the session was given in its first code cell. After the Dec 16 fix it needs roughly 8 GB on the full data, so anything from 32 GB total is comfortable. A "kernel died" popup with no Python error almost always means the session ran out of memory.

For batch jobs, `scripts/run_notebook.sbatch` now uses the same partition and 64 GB.

## Run everything as one batch job (added Dec 16)
No notebook editing and no open browser tab. From the project root:
```bash
git pull
mkdir -p logs
sbatch scripts/run_all.sbatch
```
It runs, in order: Home Credit payment-only (04, then 03/05/06 for gender and age), Home Credit rich inputs (same), Taiwan (03/05/06), then the report tables and figures. Steps whose outputs already exist are skipped, and a job that stops for any reason continues from the first unfinished step when you submit it again.

| To do this | Run this |
|---|---|
| see progress, one line per step | `cat logs/progress.log` |
| see if the job is still running | `squeue --me` |
| see the full output or an error | `tail -n 50 logs/run_all_<jobid>.out` |
| stop it | `scancel <jobid>` |
| run only one part | `ONLY=hc_rich sbatch scripts/run_all.sbatch` (also `taiwan`, `03_hc_female`, ...) |
| fast test of the whole chain on a sample | `QUICK=1 sbatch scripts/run_all.sbatch` (then delete `logs/done/` before the real run) |

It is finished when `logs/progress.log` ends with `ALL DONE`. Every notebook with its outputs is saved in `notebooks/executed/` as `.ipynb` and `.html`.

The job asks for 6 hours. If `sbatch` rejects that, check the partition's limit with `sinfo -p education_gpu -o "%l"` and pass a shorter one, for example `sbatch --time=04:00:00 scripts/run_all.sbatch`; resubmit when it runs out and it carries on. Do not run the same notebook in Jupyter while the job is on that step: both would write the same files.

## Follow-up experiments (after run_all has finished)

`scripts/run_extras.sbatch` runs the field ablation on the rich-input Home Credit model
(`scripts/rich_field_ablation.py`: retrain 7 times, each time hiding one group of input fields, to see which
fields make the model encode gender) and then rebuilds the report tables. About 1.5 to 2.5 hours on one GPU.

```bash
cd /nfs/roberts/project/cpsc4710/cpsc4710_ss5327/credit-transformer-fairness
git pull
mkdir -p logs
# inside a Jupyter GPU session (8 cores x 8 GB):
nohup bash scripts/run_extras.sbatch > logs/run_extras_manual.out 2>&1 &
# or, when no session is running:
sbatch scripts/run_extras.sbatch
# progress
cat logs/progress.log
```

It is finished when the log says `EXTRAS ALL DONE`. Then `zip -r results_extras.zip results docs/report/tables`.
New files: `results/hc_rich_field_ablation.csv`, `results/figures/hc_rich_field_ablation.png`.
