#!/bin/bash
# Extended TCAV tests (scripts/tcav_extended.py) on all three models. No training: it only loads the saved
# checkpoints from run_all (seeds 42, 43, 44 and the leak control), so it takes about 15 to 30 minutes on one GPU.
#
# From the project root:
#   mkdir -p logs
#   sbatch scripts/run_tcav.sbatch
# or, inside a Jupyter GPU session (when the account allows only one job at a time):
#   nohup bash scripts/run_tcav.sbatch > logs/run_tcav_manual.out 2>&1 &
#
# Progress: logs/progress.log. When it says TCAV ALL DONE, zip the new files:
#   zip tcav_results.zip results/*_tcav_extended*.csv logs/progress.log

#SBATCH --job-name=tdl_tcav
#SBATCH --partition=education_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/run_tcav_%j.out
#SBATCH --mail-type=END,FAIL

if [ ! -f scripts/run_tcav.sbatch ]; then cd "${SLURM_SUBMIT_DIR:-$(pwd)}"; fi
if [ ! -f scripts/run_tcav.sbatch ]; then echo "Run this from the project root (the folder that has scripts/ and notebooks/)."; exit 1; fi
mkdir -p logs

if command -v module >/dev/null 2>&1; then
    module reset
    module load miniconda
    conda activate "${CONDA_ENV:-tdl}"
fi

log () { echo "$(date '+%b %d %H:%M') $*" | tee -a logs/progress.log; }

log "===== tcav started on $(hostname) ====="
FAILED=0
for ds in taiwan hc hc_rich; do
    for attr in female age40; do
        log "START  tcav_extended $ds $attr"
        t0=$SECONDS
        if DATASET=$ds ATTR=$attr python scripts/tcav_extended.py; then
            log "DONE   tcav_extended $ds $attr ($(( (SECONDS - t0) / 60 )) min)"
        else
            log "FAILED tcav_extended $ds $attr: see the end of the output file"
            FAILED=1
        fi
    done
done

if [ $FAILED -eq 0 ]; then
    log "===== TCAV ALL DONE: zip results/*_tcav_extended*.csv and upload it ====="
else
    log "===== TCAV FINISHED WITH FAILURES ====="
fi
exit $FAILED
