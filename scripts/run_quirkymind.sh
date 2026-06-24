#!/bin/bash
#SBATCH --job-name=quirkymind
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/quirkymind_%j.log

# Run from repo root:  sbatch scripts/run_quirkymind.sh
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

CSV="dataset/MT_test.csv"
MODEL="meta-llama/Llama-3.1-8B-Instruct"

python -m quirkymind.quirkymind \
    --csv "$CSV" \
    --model_name "$MODEL" \
    --training_mode full \
    --s1_epochs 10 \
    --s2_epochs 5 \
    --seed 42 \
    --out_dir results/quirkymind
