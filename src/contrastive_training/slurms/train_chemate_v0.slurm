#!/bin/bash
#SBATCH --job-name=train_chemate_v0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=72
#SBATCH --time=01:00:00
#SBATCH --output=logs/train_chemate_v0_%j.log
#SBATCH --error=logs/train_chemate_v0_err_%j.log

# Example SLURM script for CSCS Clariden. Set the account, container, venv and
# data/model paths for your own cluster, or override any of these from the environment.
# Exported so they propagate into the srun container shell below.
export REPO="${REPO:-/path/to/CheMatE}"
export VENV="${VENV:-/path/to/venv/bin/activate}"
export CONTAINER="${CONTAINER:-$HOME/.edf/your_container.toml}"
export SCRATCH="${SCRATCH:-$HOME/.cache}"
export DATA_ROOT="${DATA_ROOT:-/path/to/CEMB_contrastive_cleaned_pos1_neg2}"
export BASE_MODEL="${BASE_MODEL:-SchwallerGroup/CheMatE-v0-MLM}"

set -euo pipefail

export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((10000 + RANDOM % 10000))

[ -f "$HOME/.secrets" ] && source "$HOME/.secrets" || echo "WARNING: ~/.secrets not found, WANDB logging may fail"

export NCCL_SOCKET_IFNAME=^docker0,lo
export NCCL_NSOCKS_PERTHREAD=4
export NCCL_SOCKET_NTHREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=1800
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CUDA_LAUNCH_BLOCKING=0
export OMP_NUM_THREADS=8

BASE_SAVE_DIR="$SCRATCH/CheMatE_outputs/contrastive_matryoshka_v0_filtered_mean_debug"
export UNIQUE_OUTPUT_DIR="${BASE_SAVE_DIR}/run_${SLURM_JOB_ID}"
mkdir -p "${UNIQUE_OUTPUT_DIR}"

echo "Contrastive Matryoshka V0-filtered mean debug config"
echo "DATA_DIR: $DATA_ROOT"
echo "MODEL_PATH: $BASE_MODEL"
echo "LOSS: mnrl"
echo "MATRYOSHKA: 64 128 256 512 768"
echo "POOLING: mean"
echo "MIN_TEXT_LEN: 64"
echo "BATCH_SIZE: 16"
echo "GRAD_ACCUM: 2"
echo "NUM_WORKERS: 8"
echo "LR: 2e-5"
echo "NUM_EPOCHS: 3"
echo "MAX_SEQ_LEN: 512"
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
    --environment=$CONTAINER \
"

srun $SRUN_ARGS /bin/bash -lc '
    echo "/// Node $(hostname) | NodeID $SLURM_NODEID ///"

    source $VENV
    pip install -q sentence-transformers

    python -m torch.distributed.run \
        --nnodes=$SLURM_NNODES \
        --nproc_per_node=4 \
        --node_rank=$SLURM_NODEID \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        $REPO/src/contrastive_training/training/train_contrastive.py \
        --data_dirs "$DATA_ROOT" \
        --text_column "anchor" \
        --positive_column "positive_1" \
        --min_text_length 64 \
        --pooling mean \
        --batch_size 16 \
        --num_workers 8 \
        --gradient_accumulation_steps 2 \
        --max_seq_length 512 \
        --learning_rate 2e-5 \
        --num_epochs 3 \
        --model_path "$BASE_MODEL" \
        --tokenizer_name "answerdotai/ModernBERT-base" \
        --loss_type mnrl \
        --matryoshka_dims 64 128 256 512 768 \
        --save_steps 1000 \
        --log_steps 100 \
        --output_path "$UNIQUE_OUTPUT_DIR" \
        --wandb_project "${WANDB_PROJECT:-CheMatE-contrastive}" \
        --export_hf_every_epoch \
        --export_sentence_transformer
'

echo "/// Job Finished ///"
