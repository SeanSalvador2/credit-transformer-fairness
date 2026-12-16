#!/bin/bash
# Follow-up experiments after the main run (scripts/run_all.sbatch). Unattended and resumable, like run_all.
#
# From the project root:
#   mkdir -p logs
#   sbatch scripts/run_extras.sbatch
# or, inside a Jupyter GPU session (when the account allows only one job at a time):
#   nohup bash scripts/run_extras.sbatch > logs/run_extras_manual.out 2>&1 &
#
# What it runs
#   1. scripts/rich_field_ablation.py : retrains the rich-input Home Credit model 7 times, each time hiding one group
#      of input fields (job, family, money, outside scores, other credit), to see which fields make the model
#      encode gender. Needs the files from notebook 04 with INPUTS = "rich" (already there after run_all).
#   2. scripts/make_report_assets.py  : rebuilds the report tables and figures.
#
# Progress: logs/progress.log (same file as run_all). Finished variants are skipped when you run it again.
# Do not "git pull" while it is running.

#SBATCH --job-name=tdl_extras
#SBATCH --partition=education_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/run_extras_%j.out
#SBATCH --mail-type=END,FAIL

if [ ! -f scripts/run_extras.sbatch ]; then cd "${SLURM_SUBMIT_DIR:-$(pwd)}"; fi
if [ ! -f scripts/run_extras.sbatch ]; then echo "Run this from the project root (the folder that has scripts/ and notebooks/)."; exit 1; fi
mkdir -p logs

if command -v module >/dev/null 2>&1; then
    module reset
    module load miniconda
    conda activate "${CONDA_ENV:-tdl}"
fi

log () { echo "$(date '+%b %d %H:%M') $*" | tee -a logs/progress.log; }

log "===== extras started on $(hostname) ====="
FAILED=0

log "START  rich_field_ablation"
t0=$SECONDS
if python scripts/rich_field_ablation.py; then
    log "DONE   rich_field_ablation ($(( (SECONDS - t0) / 60 )) min)"
else
    log "FAILED rich_field_ablation: see the end of the output file; run again to continue from the last finished variant"
    FAILED=1
fi

log "START  report_assets"
if python scripts/make_report_assets.py; then log "DONE   report_assets"; else log "FAILED report_assets"; FAILED=1; fi

if [ $FAILED -eq 0 ]; then
    log "===== EXTRAS ALL DONE: zip the results folder and upload it ====="
else
    log "===== EXTRAS FINISHED WITH FAILURES ====="
fi
exit $FAILED
