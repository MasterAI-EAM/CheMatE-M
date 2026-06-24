#!/bin/bash
#SBATCH --job-name=train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=72
#SBATCH --time=00:30:00
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_err_%j.log

# Example SLURM script for CSCS Clariden. Set the account, container, venv and
# data/repo paths for your own cluster, or override any of these from the environment.
# Exported so they propagate into the srun container shell below.
export REPO="${REPO:-/path/to/CheMatE}"
export VENV="${VENV:-/path/to/venv/bin/activate}"
export CONTAINER="${CONTAINER:-$HOME/.edf/your_container.toml}"
export SCRATCH="${SCRATCH:-$HOME/.cache}"
export DATA_ROOT="${DATA_ROOT:-/path/to/CEMB_v1_HF}"

export NUM_WORKERS="${1:-12}"
export BATCH_SIZE="${2:-8}"
export GRADIENT_ACCUMULATION_STEPS="${3:-1}"
export DETERMINISM_VARIANT="${4:-2}"

echo "NUM_WORKERS: $NUM_WORKERS"
echo "BATCH_SIZE: $BATCH_SIZE"

set -e # Exit on any error

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$((10000 + $RANDOM % 10000))
# Load secrets (WANDB_API_KEY, etc.) from ~/.secrets
[ -f ~/.secrets ] && source ~/.secrets || echo "WARNING: ~/.secrets not found, WANDB logging may fail"

# export WANDB_RESUME="must"
# export WANDB_RUN_ID="u1a3mw8b"

export NCCL_SOCKET_IFNAME=^docker0,lo
export NCCL_NSOCKS_PERTHREAD=4
export NCCL_SOCKET_NTHREADS=2

# export NCCL_DEBUG=INFO
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=1800
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=0

export OMP_NUM_THREADS=8

export WANDB_PROJECT="${WANDB_PROJECT:-CheMatE}"

echo "/// Job Info ///"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "MASTER_ADDR: ${MASTER_ADDR}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "NODELIST: $SLURM_JOB_NODELIST"
echo "////////////////"

BASE_SAVE_DIR="$SCRATCH/CheMatE_outputs/models_big_training"
export UNIQUE_OUTPUT_DIR="${BASE_SAVE_DIR}/run_${SLURM_JOB_ID}"

echo "This job's unique output path is: ${UNIQUE_OUTPUT_DIR}"

mkdir -p "${UNIQUE_OUTPUT_DIR}"

SRUN_ARGS=" \
    --wait=60 \
    --kill-on-bad-exit=1 \
    --jobid $SLURM_JOB_ID \
    --nodes=$SLURM_NNODES \
    --ntasks=$SLURM_NNODES \
    --ntasks-per-node=1 \
    --gpus-per-task=4 \
    --container-writable \
    --environment=$CONTAINER
"

export JOBREPORT="${JOBREPORT:-$HOME/jobreport}"
export PROFILING_FOLDER="$SCRATCH/jobreports/jobreport_${SLURM_JOB_ID}"

srun $SRUN_ARGS $JOBREPORT monitor -o "$PROFILING_FOLDER" -- /bin/bash -lc '

    echo "/// Starting Task on $(hostname) (Node ID: $SLURM_NODEID) ///"

    source $VENV

    # Configure torchrun for given node.
    TORCHRUN_ARGS="
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=4 \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    "

    echo "Launching torchrun on $(hostname) with args: $TORCHRUN_ARGS"

    # Launch training script using torch.distributed.run
    python -m torch.distributed.run $TORCHRUN_ARGS $REPO/src/encoder_training/training/train_master.py\
        --data_dirs "$DATA_ROOT" \
        --text_column "text_annotated_v1" \
        --folder_limit 1 \
        --batch_size ${BATCH_SIZE} \
        --num_workers ${NUM_WORKERS} \
        --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
        --tokens_per_sample 7168 \
        --cache_size 2 \
        --output_path "${UNIQUE_OUTPUT_DIR}" \
        --determinism_variant ${DETERMINISM_VARIANT}
'

echo "/// Job Finished ///"

$JOBREPORT print "$PROFILING_FOLDER"
