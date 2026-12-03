#!/bin/bash
#SBATCH -A gen150
#SBATCH -J soap-references
#SBATCH -p batch
#SBATCH --qos=develop
#SBATCH -N 1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=7
#SBATCH -t 00:05:00
#SBATCH --no-requeue

set -euo pipefail

root=$SLURM_SUBMIT_DIR
env=${1:?Usage: sbatch experiments/reference/check.slurm /absolute/reference-env}

module reset
module load PrgEnv-gnu cpe/26.03 rocm/7.0.2 craype-accel-amd-gfx90a
unset LD_PRELOAD PYTHONPATH
export LD_LIBRARY_PATH="${CRAY_LD_LIBRARY_PATH:-}:$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29571
export WORLD_SIZE=2
export USE_CUDA_GRAPH_OPTIM=0

for implementation in soap canzona tp_rekls; do
    srun --kill-on-bad-exit=1 -N1 -n2 -c7 --gpus-per-task=1 --gpu-bind=closest \
        bash -c 'export RANK=$SLURM_PROCID LOCAL_RANK=0; exec "$@"' \
        bash "$env/bin/python" "$root/experiments/reference/check_updates.py" "$implementation"
done
