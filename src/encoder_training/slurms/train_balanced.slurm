#!/bin/bash
#SBATCH --job-name=train_balanced
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=72
#SBATCH --time=00:10:00
#SBATCH --output=logs/train_balanced_%j.log
#SBATCH --error=logs/train_balanced_err_%j.log

# Example SLURM script for CSCS Clariden. Set the account, container, venv and
# data/repo paths for your own cluster, or override any of these from the environment.
# DATA_ROOT points at the CEMB v1 HF root; the per-source subdirs are listed below.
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
export PERMUTE_N_BINS="${5:-100}"
export MAX_PADDED_TOKENS="${6:-60000}"
export MAX_BATCH_COST="${7:-500000000}"
export BATCH_COST_METHOD="${8:-squared}"
export MAX_TOKENS="${9:--1}"
export LEARNING_RATE="${10:-5e-5}"
export NUM_EPOCHS="${11:-1}"
export MODEL_PATH="${12:-answerdotai/ModernBERT-base}"
export MLM_PROBABILITY="${13:-0.15}"

echo "NUM_WORKERS: $NUM_WORKERS"
echo "BATCH_SIZE: $BATCH_SIZE"
echo "PERMUTE_N_BINS: $PERMUTE_N_BINS"
echo "MAX_PADDED_TOKENS: $MAX_PADDED_TOKENS"
echo "MAX_BATCH_COST: $MAX_BATCH_COST"
echo "BATCH_COST_METHOD: $BATCH_COST_METHOD"
echo "MLM_PROBABILITY: $MLM_PROBABILITY"

set -e # Exit on any error

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$((10000 + $RANDOM % 10000))
# Load secrets (WANDB_API_KEY, etc.) from ~/.secrets — never commit keys to git
# Create ~/.secrets with: export WANDB_API_KEY=<your_key>
[ -f ~/.secrets ] && source ~/.secrets || echo "WARNING: ~/.secrets not found, WANDB logging may fail"

# export WANDB_RESUME="must"
# export WANDB_RUN_ID="iq64i37t"


# export NCCL_SOCKET_IFNAME=^docker0,lo
# export NCCL_NSOCKS_PERTHREAD=4
# export NCCL_SOCKET_NTHREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Force NCCL to use socket transport instead of the aws-ofi-nccl/OFI plugin.
# The container has aws-ofi-nccl built-in which probes for AWS EFA hardware
# that doesn't exist on Clariden's Slingshot network. When it fails, NCCL permanently
# aborts the communicator, making all subsequent collective ops (barrier, etc.) crash
# with ncclInvalidUsage. For a single-node job this has zero performance cost since
# intra-node GPU communication still goes over NVLink/P2P regardless of NCCL_NET.
# export NCCL_NET=Socket

# export NCCL_DEBUG=INFO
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

    echo "/// libfabric ///"
    ls /usr/lib64/libfabric* 2>/dev/null || echo "NOT FOUND"
    echo "/// aws-ofi-nccl ///"
    ls /opt/amazon/aws-ofi-nccl/lib/ 2>/dev/null || echo "NOT FOUND"
    echo "/// libnccl-net specific paths ///"
    ls /usr/lib/libnccl-net.so 2>/dev/null || echo "NOT FOUND in /usr/lib"
    ls /usr/lib64/libnccl-net.so 2>/dev/null || echo "NOT FOUND in /usr/lib64"
    echo "/// NCCL_NET_PLUGIN ///"
    echo $NCCL_NET_PLUGIN
    echo "/// END DIAGNOSTIC ///"

    # source $VENV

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
        --data_dirs \
            "$DATA_ROOT/FineWeb-chemV1" \
            "$DATA_ROOT/chempile-education-LibreText_Chemistry-default" \
            "$DATA_ROOT/chempile-education-mit-ocw-lecture-transcripts-default" \
            "$DATA_ROOT/chempile-education-us-olympiad-problems-default" \
            "$DATA_ROOT/chempile-education-youtube-transcripts-as-lectures-default" \
            "$DATA_ROOT/chempile-paper-arxiv-cond-mat.mtrl-sci_processed-default" \
            "$DATA_ROOT/chempile-paper-arxiv-physics.chem-ph_processed-default" \
            "$DATA_ROOT/chempile-paper-biorxiv_processed-default" \
            "$DATA_ROOT/chempile-paper-euro_pmc_chemistry_abstracts-default" \
            "$DATA_ROOT/chempile-paper-euro_pmc_chemistry_papers-default" \
            "$DATA_ROOT/chempile-paper-medrxiv_processed-default" \
        --text_column "text_annotated_v1" \
        --batch_size ${BATCH_SIZE} \
        --num_workers ${NUM_WORKERS} \
        --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
        --tokens_per_sample 7168 \
        --cache_size 2 \
        --output_path "${UNIQUE_OUTPUT_DIR}" \
        --determinism_variant ${DETERMINISM_VARIANT} \
        --permute_n_bins ${PERMUTE_N_BINS} \
        --max_padded_tokens ${MAX_PADDED_TOKENS} \
        --max_batch_cost ${MAX_BATCH_COST} \
        --batch_cost_method ${BATCH_COST_METHOD} \
        --max_tokens ${MAX_TOKENS} \
        --learning_rate ${LEARNING_RATE} \
        --num_epochs ${NUM_EPOCHS} \
        --model_path ${MODEL_PATH} \
        --mlm_probability ${MLM_PROBABILITY} \
'

echo "/// Job Finished ///"

$JOBREPORT print "$PROFILING_FOLDER"
