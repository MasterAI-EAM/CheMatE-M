#!/bin/bash
#SBATCH --job-name=modernbert_jobreport
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=4
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --output=/iopsstor/scratch/cscs/davidsegura/results/logs/%x_%j.out
#SBATCH --error=/iopsstor/scratch/cscs/davidsegura/results/logs/%x_%j.err
#SBATCH --no-requeue
#SBATCH -A a-a131

set -euo pipefail

#--------------------------------------
# 1) Profiling / env setup
#--------------------------------------
export MASTER_ADDR=$(hostname)
export MASTER_PORT=25678

export JOBREPORT=/iopsstor/scratch/cscs/davidsegura/jobreport
export PROFILING_FOLDER=/iopsstor/scratch/cscs/davidsegura/jobreport_${SLURM_JOB_ID}

# activate your venv
source /iopsstor/scratch/cscs/davidsegura/modernbert-inference/modernbert-venv24/bin/activate

srun --unbuffered \
     --container-writable \
     --environment=/users/davidsegura/.edf/vllm071.toml \
  $JOBREPORT monitor -o "$PROFILING_FOLDER" -- /bin/bash <<TRAINING
    set -euo pipefail

    # SLURM vars *will* be expanded here:
    echo "NODELIST=\$SLURM_JOB_NODELIST  PROCID=\$SLURM_PROCID of \$SLURM_NNODES"

    # launch distributed training
    torchrun \
      --nnodes=\$SLURM_NNODES \
      --nproc-per-node=4 \
      --node-rank=\$SLURM_PROCID \
      --master-addr=\$MASTER_ADDR \
      --master-port=\$MASTER_PORT \
      /iopsstor/scratch/cscs/davidsegura/scripts/modernbert-mlm-ft-fineweb-procedures-8192-token.py
TRAINING

$JOBREPORT print "$PROFILING_FOLDER"
