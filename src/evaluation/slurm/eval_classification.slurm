#!/bin/bash
#SBATCH --job-name=eval_classification
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=logs/eval_classification_%j.log
#SBATCH --error=logs/eval_classification_err_%j.log

# Example SLURM script for CSCS Clariden. Set the account, container and venv for
# your own cluster, or override any of these from the environment.
REPO="${REPO:-/path/to/CheMatE}"
VENV="${VENV:-/path/to/venv/bin/activate}"
CONTAINER="${CONTAINER:-$HOME/.edf/your_container.toml}"
SCRATCH="${SCRATCH:-$HOME/.cache}"

CFG="${CFG:-configs/config_classification_chemate_mean_cv20.yaml}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EVAL_DIR="$REPO/src/evaluation"
HF_CACHE_DIR="${HF_HOME:-$SCRATCH/hf_cache}"

set -euo pipefail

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

    echo '--- Node: '
    hostname
    source $VENV

    export HF_HOME='$HF_CACHE_DIR'
    export HF_DATASETS_CACHE='$HF_CACHE_DIR'
    export TRANSFORMERS_CACHE='$HF_CACHE_DIR'
    export HUGGINGFACE_HUB_TOKEN='${HUGGINGFACE_HUB_TOKEN:-${HF_TOKEN:-}}'
    export HF_TOKEN='${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-}}'

    pip install -q matplotlib seaborn statsmodels

    cd $EVAL_DIR

    echo '=== Classification CheMatE Mean 20-fold sweep ==='
    echo 'Config: '$CFG
    echo 'Extra args: '$EXTRA_ARGS
    python eval_runner/eval_classification.py $CFG $EXTRA_ARGS
    echo '--- Classification CheMatE Mean sweep done ---'
"
