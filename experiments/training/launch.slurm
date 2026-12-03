#!/bin/bash
#SBATCH -A gen150
#SBATCH -J qwen3-train
#SBATCH -p batch
#SBATCH --qos=develop
#SBATCH -N 1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=7
#SBATCH -t 00:10:00
#SBATCH --no-requeue

set -euo pipefail

root=${1:?Usage: sbatch [Slurm options] experiments/training/launch.slurm /scratch/training-root [train.py arguments]}
shift
repo=$SLURM_SUBMIT_DIR

module reset
module load PrgEnv-gnu cpe/26.03 rocm/7.0.2 craype-accel-amd-gfx90a
unset LD_PRELOAD PYTHONPATH
export LD_LIBRARY_PATH="$repo/build/elpa-install/lib:$repo/build/math-install/lib:${CRAY_LD_LIBRARY_PATH:-}:$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export ELPA_LIBRARY="$repo/build/elpa-install/lib/libelpa.so"
export SOAP_BLOCKED_PANEL_LIBRARY="$repo/build/libblocked_panel_qr.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1 USE_CUDA_GRAPH_OPTIM=0
export HF_HOME="$root/cache" TMPDIR=/tmp

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 30000))
export WORLD_SIZE=$SLURM_NTASKS

srun --kill-on-bad-exit=1 --gpus-per-task=1 --gpu-bind=closest \
    "$root/env/bin/python" "$repo/experiments/training/train.py" "$@"
