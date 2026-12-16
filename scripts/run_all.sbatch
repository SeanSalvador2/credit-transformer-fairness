#!/bin/bash
# Run every remaining step of the project unattended, in order, as one batch job.
#
# From the project root:
#   mkdir -p logs
#   sbatch scripts/run_all.sbatch
#
# What it does
#   1. Home Credit, payment history only:  notebook 04, then 03 / 05 / 06 (gender and age 40+)
#   2. Home Credit, rich inputs:           notebook 04, then 03 / 05 / 06 (gender and age 40+)
#   3. Taiwan:                             02 if it has not been run here, then 03 / 05 / 06
#   4. scripts/make_report_assets.py       (report tables and comparison figures)
#
# You never edit a notebook: the settings (DATASET, ATTR, INPUTS) are passed in as environment variables.
# Each finished step leaves a marker in logs/done/, so if the job stops (time limit, error, cancel),
# submitting it again continues from the first unfinished step.
#
# Where to look
#   logs/progress.log                 one line per step: START / DONE (minutes) / SKIP / FAILED
#   logs/run_all_<jobid>.out          full output, including the Python error if a step failed
#   notebooks/executed/*.ipynb, *.html   every notebook with its outputs
#
# Without sbatch (for example inside a Jupyter GPU session, when the account allows only one job at a time):
#   nohup bash scripts/run_all.sbatch > logs/run_all_manual.out 2>&1 &
# It stops when that session ends; start it again in a new session and it continues.
# Do not "git pull" while it is running: changing this file under a running copy can break the run.
#
# Options (put them in front of sbatch, e.g.  ONLY=taiwan sbatch scripts/run_all.sbatch)
#   ONLY=<text>     run only the steps whose name contains this text (hc_rich, taiwan, 03_hc_female, ...)
#   FORCE=1         rerun steps even if they are marked done
#   QUICK=1         notebook 04 trains on a 20,000-applicant sample (a fast test of the whole chain, not for results)
#   CONDA_ENV=name  conda environment to use (default: tdl)

#SBATCH --job-name=tdl_all
#SBATCH --partition=education_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/run_all_%j.out
#SBATCH --mail-type=END,FAIL

# make sure we are in the project root: stay if we are already there (run by hand with bash),
# otherwise go to the folder sbatch was called from
if [ ! -f scripts/run_all.sbatch ]; then cd "${SLURM_SUBMIT_DIR:-$(pwd)}"; fi
if [ ! -f scripts/run_all.sbatch ]; then echo "Run this from the project root (the folder that has scripts/ and notebooks/)."; exit 1; fi
mkdir -p logs/done notebooks/executed

# load the conda environment (skipped quietly on machines without the module system)
if command -v module >/dev/null 2>&1; then
    module reset
    module load miniconda
    conda activate "${CONDA_ENV:-tdl}"
fi
nvidia-smi 2>/dev/null | head -n 15

log () { echo "$(date '+%b %d %H:%M') $*" | tee -a logs/progress.log; }

# run_step <step name> <notebook file without .ipynb> [VAR=value ...]
# runs the notebook with those settings and saves the executed copy as notebooks/executed/<step name>.ipynb and .html
run_step () {
    local name=$1 nb=$2
    shift 2
    if [ -n "$ONLY" ] && [[ "$name" != *"$ONLY"* ]]; then return 0; fi
    if [ -f "logs/done/$name.done" ] && [ -z "$FORCE" ]; then log "SKIP   $name (already done)"; return 0; fi
    log "START  $name"
    local t0=$SECONDS
    if ( cd notebooks && env "$@" jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
            --output-dir executed --output "$name.ipynb" "$nb.ipynb" ); then
        ( cd notebooks/executed && jupyter nbconvert --to html "$name.ipynb" >/dev/null 2>&1 )
        touch "logs/done/$name.done"
        log "DONE   $name ($(( (SECONDS - t0) / 60 )) min)"
    else
        log "FAILED $name ($(( (SECONDS - t0) / 60 )) min): see the end of logs/run_all_${SLURM_JOB_ID:-local}.out"
        return 1
    fi
}

# mark a step as done if its outputs are already there from a run in Jupyter
# already_done <step name> <file> [<file> ...]
already_done () {
    local name=$1
    shift
    [ -f "logs/done/$name.done" ] && return 0
    for f in "$@"; do [ -f "$f" ] || return 0; done
    touch "logs/done/$name.done"
    log "FOUND  $name (its output files already exist, so it will be skipped)"
}

# the three analysis notebooks for one dataset; stops at the first failure
analyze () {
    local d=$1
    run_step "03_${d}_female" 03_probes_tcav_steering DATASET=$d ATTR=female &&
    run_step "03_${d}_age40"  03_probes_tcav_steering DATASET=$d ATTR=age40 &&
    run_step "05_${d}_female" 05_sae DATASET=$d ATTR=female &&
    run_step "06_${d}_female" 06_fairness_audit_baselines DATASET=$d ATTR=female &&
    run_step "06_${d}_age40"  06_fairness_audit_baselines DATASET=$d ATTR=age40
}

log "===== job ${SLURM_JOB_ID:-local} started on $(hostname) ====="
FAILED=0

# is this a finished FULL run of notebook 04? A QUICK test run trains one seed and no age-40 ceiling model,
# so we require three trained seeds in the results table on top of the files below
full_run () { [ -f "results/$1_transformer_auc.csv" ] && [ "$(grep -c 'transformer (trained)' "results/$1_transformer_auc.csv")" -eq 3 ]; }

if [ -z "$QUICK" ]; then
    full_run hc &&
    already_done 04_hc      checkpoints/hc_seed44.pt checkpoints/hc_leak.pt checkpoints/hc_ceiling_age40.pt results/hc_transformer_auc.csv data/processed/hc_tensors.pt
    full_run hc_rich &&
    already_done 04_hc_rich checkpoints/hc_rich_seed44.pt checkpoints/hc_rich_leak.pt checkpoints/hc_rich_ceiling_age40.pt results/hc_rich_transformer_auc.csv data/processed/hc_rich_tensors.pt
fi
already_done 02_taiwan checkpoints/taiwan_seed44.pt checkpoints/taiwan_leak.pt checkpoints/taiwan_ceiling_age40.pt data/processed/taiwan_tensors.pt

# 1. Home Credit, payment history only
{ run_step 04_hc 04_transformer_home_credit INPUTS=payments QUICK=${QUICK:-0} && analyze hc; } || FAILED=1

# 2. Home Credit, rich inputs
{ run_step 04_hc_rich 04_transformer_home_credit INPUTS=rich QUICK=${QUICK:-0} && analyze hc_rich; } || FAILED=1

# 3. Taiwan
{ run_step 02_taiwan 02_transformer_taiwan && analyze taiwan; } || FAILED=1

# 4. report tables and comparison figures, from whatever results exist
if [ -z "$ONLY" ] || [[ "report_assets" == *"$ONLY"* ]]; then
    log "START  report_assets"
    if python scripts/make_report_assets.py; then log "DONE   report_assets"; else log "FAILED report_assets"; FAILED=1; fi
fi

if [ $FAILED -eq 0 ]; then
    log "===== ALL DONE: zip the results folder (zip -r results.zip results) and send it back ====="
else
    log "===== FINISHED WITH FAILURES: see the FAILED lines above; fix, then submit again to continue ====="
fi
exit $FAILED
