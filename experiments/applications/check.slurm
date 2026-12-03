#!/bin/bash
#SBATCH -A gen150
#SBATCH -J qwen3-smoke
#SBATCH -p batch
#SBATCH --qos=develop
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH -t 00:05:00
#SBATCH --no-requeue

set -euo pipefail

repo=$SLURM_SUBMIT_DIR
root=${1:?Usage: sbatch experiments/applications/check.slurm /scratch/application-root [0.6B|8B|both]}
models=${2:-both}

module reset
module load PrgEnv-gnu cpe/26.03 rocm/7.0.2 craype-accel-amd-gfx90a
unset LD_PRELOAD PYTHONPATH
export LD_LIBRARY_PATH="${CRAY_LD_LIBRARY_PATH:-}:$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1 TMPDIR=/tmp

srun --kill-on-bad-exit=1 -N1 -n1 -c7 --gpus-per-task=1 --gpu-bind=closest \
    "$root/env/bin/python" "$repo/experiments/applications/qwen3.py" smoke --root "$root" --models "$models"
