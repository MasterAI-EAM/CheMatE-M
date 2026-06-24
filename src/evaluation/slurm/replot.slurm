#!/bin/bash
#SBATCH --job-name=replot
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=logs/replot_%j.log
#SBATCH --error=logs/replot_err_%j.log

# Regenerate the CD ranking (Demsar) and Tukey plots from the raw cv20 folds CSV. Pure
# post-processing, no GPU/models needed. Example SLURM script for CSCS Clariden; set the paths
# for your own cluster or override from the environment.
REPO="${REPO:-/path/to/CheMatE}"
CONTAINER="${CONTAINER:-$HOME/.edf/your_container.toml}"
EVAL_DIR="$REPO/src/evaluation"
RAW_CSV="${RAW_CSV:-$EVAL_DIR/post_processing/data/cv20_raw_folds_mean.csv}"
OUT_DIR="${OUT_DIR:-$REPO/figures_regen_cv20}"

set -uo pipefail

SRUN_ARGS=" \
    --wait=60 \
    --kill-on-bad-exit=1 \
    --jobid $SLURM_JOB_ID \
    --nodes=1 \
    --ntasks=1 \
    --ntasks-per-node=1 \
    --gpus-per-task=1 \
    --container-writable \
    --environment=$CONTAINER
"

srun $SRUN_ARGS /bin/bash -lc "

    echo '--- Node: '\$(hostname)' ---'
    python --version; which python

    pip install -q pandas numpy matplotlib scipy statsmodels scikit-posthocs openpyxl

    export PAPER_CSV=$RAW_CSV
    export PAPER_OUT_DIR=$OUT_DIR

    cd $EVAL_DIR/post_processing

    echo '=== Input CSV ==='; ls -la \$PAPER_CSV; wc -l \$PAPER_CSV
    echo '=== CD ranking (Demsar) ==='; python cd_diagrams.py && echo 'CD DONE' || echo 'CD FAILED'
    echo '=== Tukey plots (Walters) ==='; python tukey_plots.py && echo 'TUKEY DONE' || echo 'TUKEY FAILED'

    echo '=== Generated outputs ==='
    ls -la \$PAPER_OUT_DIR
    find \$PAPER_OUT_DIR -type f \( -name '*.png' -o -name '*.pdf' \) | wc -l
"
