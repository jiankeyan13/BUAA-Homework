#!/usr/bin/env bash
set -euo pipefail

# Batch 1: Data cleaning strategy ablation across 4x RTX 4090 D GPUs in parallel
# Fixed model: BiLSTM (hidden=100, embed=100, pool, dropout=0.3, max_len=300, seed=42)

mkdir -p logs

CUDA_VISIBLE_DEVICES=0 uv run python train_eval.py \
  --exp-name exp1_clean_raw \
  --clean-mode raw --arch pool --dropout 0.3 --max-len 300 --epochs 12 --patience 4 --seed 42 \
  > logs/exp1_clean_raw.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 uv run python train_eval.py \
  --exp-name exp2_clean_fix_basic \
  --clean-mode fix_basic --arch pool --dropout 0.3 --max-len 300 --epochs 12 --patience 4 --seed 42 \
  > logs/exp2_clean_fix_basic.log 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=2 uv run python train_eval.py \
  --exp-name exp3_clean_alpha \
  --clean-mode alpha_clean --arch pool --dropout 0.3 --max-len 300 --epochs 12 --patience 4 --seed 42 \
  > logs/exp3_clean_alpha.log 2>&1 &
PID2=$!

CUDA_VISIBLE_DEVICES=3 uv run python train_eval.py \
  --exp-name exp4_clean_paper_heavy \
  --clean-mode paper_heavy --arch pool --dropout 0.3 --max-len 300 --epochs 12 --patience 4 --seed 42 \
  > logs/exp4_clean_paper_heavy.log 2>&1 &
PID3=$!

echo "Launched Batch 1 PIDs: $PID0 $PID1 $PID2 $PID3"
wait $PID0 $PID1 $PID2 $PID3
echo "Batch 1 completed successfully!"
