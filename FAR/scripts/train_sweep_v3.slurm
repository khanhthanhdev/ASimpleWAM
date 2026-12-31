#!/usr/bin/env bash
#SBATCH --job-name=far-sweep80-v3
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a5000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=/home/25thanh.tk/code/ASimpleWAM/FAR/outputs/slurm/%x_%j.out

set -euo pipefail
mkdir -p /home/25thanh.tk/code/ASimpleWAM/FAR/outputs/slurm
cd /home/25thanh.tk/code/ASimpleWAM/FAR

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | GPUs: ${CUDA_VISIBLE_DEVICES:-unset} | Backbone: ${BACKBONE:-V-JEPA2-L}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

export NUM_GPUS=2
export WORKERS=3
export BACKBONE="${BACKBONE:-V-JEPA2-L}"
export EPOCHS="${EPOCHS:-8}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"

bash /home/25thanh.tk/code/ASimpleWAM/FAR/scripts/train_sweep_v3.sh
