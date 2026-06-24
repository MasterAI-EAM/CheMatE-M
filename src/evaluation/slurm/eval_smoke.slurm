#!/bin/bash
#SBATCH --job-name=eval_smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_smoke_%j.log
#SBATCH --error=logs/eval_smoke_err_%j.log

# Example SLURM script for CSCS Clariden. Set the account, container and venv for
# your own cluster, or override any of these from the environment.
REPO="${REPO:-/path/to/CheMatE}"
VENV="${VENV:-/path/to/venv/bin/activate}"
CONTAINER="${CONTAINER:-$HOME/.edf/your_container.toml}"

CFG_CLS="configs/config_classification_chemate_mean_cv20.yaml"
CFG_REG="configs/config_regression_chemate_mean_cv20.yaml"
EVAL_DIR="$REPO/src/evaluation"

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
    source $VENV

    pip install -q seaborn statsmodels

    cd $EVAL_DIR

    echo '=== [1/2] Classification (smoke) ==='; python eval_runner/eval_classification.py $CFG_CLS --test && echo 'DONE' || echo 'FAILED'
    echo '=== [2/2] Regression (smoke) ==='; python eval_runner/eval_regression.py $CFG_REG --test && echo 'DONE' || echo 'FAILED'

    echo '--- Smoke test done ---'
"
