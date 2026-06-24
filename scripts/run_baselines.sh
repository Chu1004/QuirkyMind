#!/bin/bash
#SBATCH --job-name=quirky_baselines
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/baselines_%j.log

# Run from repo root:  sbatch scripts/run_baselines.sh
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

CSV="dataset/personachat_converted_validation.csv"
MODEL="meta-llama/Llama-3.1-8B-Instruct"
SEEDS=(42 123 2024)   # multi-seed for bootstrap significance

echo "===== Baseline: PSP ====="
for SEED in "${SEEDS[@]}"; do
    echo "  Seed: $SEED"
    python -m quirkymind.baselines.psp \
        --csv "$CSV" \
        --model_name "$MODEL" \
        --seed "$SEED" \
        --n_clusters 50 \
        --sp_tokens 16 \
        --s2_epochs 5 \
        --out_dir "results/baseline_psp"
done

echo "===== Baseline: Prefix Tuning + SBERT ====="
for SEED in "${SEEDS[@]}"; do
    echo "  Seed: $SEED"
    python -m quirkymind.baselines.prefix \
        --csv "$CSV" \
        --model_name "$MODEL" \
        --seed "$SEED" \
        --prefix_len 16 \
        --s2_epochs 5 \
        --out_dir "results/baseline_prefix"
done

echo "===== All done ====="
