#!/bin/bash
# One-time conda environment setup on Bouchet.
# Run INSIDE an interactive compute session (YCRC says env creation fails on login nodes):
#   salloc --partition=devel --mem=15G --time=2:00:00 --cpus-per-task=2
#   cd <project folder>
#   bash scripts/setup_env.sh
set -e

module load miniconda

# create the env (skip if it already exists)
if ! conda env list | grep -q "^tdl "; then
    conda create -y -n tdl python=3.11 pip
fi

# conda activate needs this inside a script
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tdl

# install everything in requirements.txt
pip install -r requirements.txt

# make the env show up in Open OnDemand's Jupyter menu
module reset
ycrc_conda_env.sh update

echo "Done. In Open OnDemand: Develop -> Restart Web Server, then pick 'tdl' in the Jupyter app."
