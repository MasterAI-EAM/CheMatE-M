#!/bin/bash
#SBATCH --job-name=train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=72
#SBATCH --time=06:00:00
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

export NUM_WORKERS="${1:-8}"
export BATCH_SIZE="${2:-32}"
export GRADIENT_ACCUMULATION_STEPS="${3:-2}"
export LEARNING_RATE="${4:-2e-5}"
export NUM_EPOCHS="${5:-3}"
export MODEL_PATH="${6:-answerdotai/ModernBERT-base}"
export LOSS_TYPE="${7:-mnrl}"
export MAX_SEQ_LENGTH="${8:-512}"
export PROJECTION_DIM="${9:-}"
export MATRYOSHKA_DIMS="${10:-}"
export WANDB_PROJECT="${WANDB_PROJECT:-CheMatE-contrastive}"

echo "NODES: $SLURM_NNODES"
echo "BATCH_SIZE: $BATCH_SIZE"
echo "LR: $LEARNING_RATE"
echo "LOSS: $LOSS_TYPE"
echo "MODEL: $MODEL_PATH"

set -e

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$((10000 + $RANDOM % 10000))
# Load secrets (WANDB_API_KEY, etc.) from ~/.secrets — never commit keys to git
# Create ~/.secrets with: export WANDB_API_KEY=<your_key>
[ -f ~/.secrets ] && source ~/.secrets || echo "WARNING: ~/.secrets not found, WANDB logging may fail"

export NCCL_SOCKET_IFNAME=^docker0,lo
export NCCL_NSOCKS_PERTHREAD=4
export NCCL_SOCKET_NTHREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=1800
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=0
export OMP_NUM_THREADS=8

BASE_SAVE_DIR="$SCRATCH/CheMatE_outputs/contrastive_training"
export UNIQUE_OUTPUT_DIR="${BASE_SAVE_DIR}/run_${SLURM_JOB_ID}"
mkdir -p "${UNIQUE_OUTPUT_DIR}"

export JOBREPORT="${JOBREPORT:-$HOME/jobreport}"
export PROFILING_FOLDER="$SCRATCH/jobreports/contrastive_${SLURM_JOB_ID}"

echo "Output dir: ${UNIQUE_OUTPUT_DIR}"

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

EXTRA_ARGS=""
if [ -n "$PROJECTION_DIM" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --projection_dim ${PROJECTION_DIM}"
fi
if [ -n "$MATRYOSHKA_DIMS" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --matryoshka_dims ${MATRYOSHKA_DIMS}"
fi

srun $SRUN_ARGS $JOBREPORT monitor -o "$PROFILING_FOLDER" -- /bin/bash -lc '

    echo "/// Node $(hostname) | NodeID $SLURM_NODEID ///"

    source $VENV

    python -m torch.distributed.run \
        --nnodes=$SLURM_NNODES \
        --nproc_per_node=4 \
        --node_rank=$SLURM_NODEID \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        $REPO/src/contrastive_training/training/train_contrastive.py \
        --data_dirs "$DATA_ROOT" \
        --text_column "text_annotated_v1" \
        --folder_limit 50 \
        --batch_size ${BATCH_SIZE} \
        --num_workers ${NUM_WORKERS} \
        --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
        --max_seq_length ${MAX_SEQ_LENGTH} \
        --learning_rate ${LEARNING_RATE} \
        --num_epochs ${NUM_EPOCHS} \
        --model_path ${MODEL_PATH} \
        --loss_type ${LOSS_TYPE} \
        --output_path "${UNIQUE_OUTPUT_DIR}" \
        --wandb_project "${WANDB_PROJECT}" \
        '"${EXTRA_ARGS}"'
'

echo "/// Job Finished ///"
$JOBREPORT print "$PROFILING_FOLDER"
