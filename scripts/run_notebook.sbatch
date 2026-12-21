#!/bin/bash
# Run a whole notebook as a batch job and save the executed copy with all outputs.
# Use this for long runs (e.g. the Home Credit transformer) so you don't need to keep a Jupyter tab open.
#
# From the project root:
#   mkdir -p logs
#   sbatch scripts/run_notebook.sbatch notebooks/04_transformer_home_credit.ipynb
#
# The executed notebook is saved next to the original as <name>_executed.ipynb.
# Partition/GPU names are from the YCRC Bouchet docs (Nov 2026). Course allocations may need an --account line.

#SBATCH --job-name=tdl_nb
#SBATCH --partition=education_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

NB=$1
if [ -z "$NB" ]; then echo "usage: sbatch scripts/run_notebook.sbatch notebooks/<name>.ipynb"; exit 1; fi

module reset
module load miniconda
conda activate tdl

nvidia-smi

# run from inside notebooks/ so the notebook's relative paths (../data, ../results) work
cd "$(dirname "$NB")"
NAME=$(basename "$NB" .ipynb)
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output "${NAME}_executed.ipynb" "${NAME}.ipynb"
