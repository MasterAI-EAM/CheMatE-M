#!/bin/bash
#SBATCH --job-name=60-ep
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:30:00
#SBATCH --partition=debug
#SBATCH --output=/iopsstor/scratch/cscs/davidsegura/results/logs/output_%j_%N.log  
#SBATCH --error=/iopsstor/scratch/cscs/davidsegura/results/logs/error_%j_%N.log  
#SBATCH --no-requeue
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=32
#SBATCH -A a-a05  



export MASTER_ADDR=$(hostname)
export WANDB_DIR=/users/davidsegura/modernbert-chemsitry/wandb_logs
export WANDB_API_KEY=
# export HF_TOKEN=None
export MASTER_PORT=25678
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_P2P_LEVEL=NVL

set -eo pipefail
    
#export ENROOT_LIBRARY_PATH=/capstor/scratch/cscs/fmohamed/enrootlibn

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export TORCH_DISTRIBUTED_DEBUG=INFO
export CUDA_LAUNCH_BLOCKING=1


export PYTHONPATH="/iopsstor/scratch/cscs/davidsegura/modernbert-inference/modernbert-venv24/lib/python3.10/site-packages:$PYTHONPATH"

srun -ul --container-writable --environment=/users/davidsegura/.edf/vllm071.toml bash -c '
export NCCL_DEBUG=INFO

source /iopsstor/scratch/cscs/davidsegura/modernbert-inference/modernbert-venv24/bin/activate

# pip install --no-deps "accelerate==0.26.0"

TORCHRUN_ARGS="
--nnodes=1 \
--nproc_per_node=4 \
--node-rank=$SLURM_PROCID \
--master-addr=$MASTER_ADDR \
--master-port=$MASTER_PORT \
--nnodes=$SLURM_NNODES \
"
echo "Launching torchrun with: $TORCHRUN_ARGS"
NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 python -m torch.distributed.run $TORCHRUN_ARGS /iopsstor/scratch/cscs/davidsegura/scripts/modernbert-mlm-ft-fineweb-NEW-FINEWEB-8192-token.py
'