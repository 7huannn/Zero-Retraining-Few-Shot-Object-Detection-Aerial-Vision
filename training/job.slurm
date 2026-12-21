#!/bin/bash
# Submit from the project folder on /data/work:  sbatch repo/training/job.slurm
#SBATCH -J fewshot-train
#SBATCH -p ws
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/train-%j.out
set -euo pipefail
ROOT="$SLURM_SUBMIT_DIR"
export XDG_CACHE_HOME="$ROOT/.cache" HF_HOME="$ROOT/.cache/huggingface" YOLO_CONFIG_DIR="$ROOT/.cache" OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$ROOT/repo"
[ -f ../pack/train.ok ] || { echo "Training pack is not ready"; exit 1; }
PY=../venv/bin/python
# Resumes from last_state.pt when the job is submitted again.
$PY -m training.train --data ../pack --output ../runs/finetune --batch 12 --steps 30000 --workers 16
# Real, never-trained-on videos decide whether the new weights are worth using.
$PY predict.py --dataset data/train --yoloe-weights ../runs/finetune/best.pt --features ../runs/finetune/features --output ../runs/finetune/train.json
$PY evaluate.py --features ../runs/finetune/features
