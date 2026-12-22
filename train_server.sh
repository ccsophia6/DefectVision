#!/usr/bin/env bash
# Run from the deployed project inside the defectvision environment.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 9>logs/train.lock
flock -n 9 || { echo "Training already active"; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME="$PWD/.cache/torch"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
echo $$ > logs/train.pid
trap 'echo "$(date -Is) exit=$?"' EXIT
for seed in 42 43 44; do
    echo "$(date -Is) seed=$seed"
    python train.py --device cuda --workers 4 --batch 64 --epochs 30 --seed "$seed" --resume
done
echo "$(date -Is) all experiments complete"
