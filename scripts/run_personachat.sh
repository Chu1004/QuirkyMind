#!/bin/bash
#SBATCH --job-name=quirky_personachat
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/personachat_%j.log

# Run from repo root:  sbatch scripts/run_personachat.sh
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

# 1) download + convert PersonaChat (only needed once)
python -m quirkymind.personachat_eval --download_data

# 2) run evaluation with Liu et al. (2024) metrics
python -m quirkymind.personachat_eval \
    --csv dataset/personachat_converted.csv \
    --test_liu_metrics \
    --output_dir results/personachat
