#!/usr/bin/env bash
set -euo pipefail

# Batch 2 (Wave 2A + Wave 2B): Architecture, Sequence Length/Truncation, and Data Scale Ablations
# All controlled on clean_mode=alpha_clean (best genuine semantic cleaning from Batch 1), seed=42

mkdir -p logs

echo "=== Starting Wave 2A on 4 GPUs ==="

CUDA_VISIBLE_DEVICES=0 uv run python train_eval.py \
  --exp-name exp5_arch_last_baseline \
  --clean-mode alpha_clean --arch last --dropout 0.0 --max-len 300 --epochs 12 --patience 4 --seed 42 \
  > logs/exp5_arch_last_baseline.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 uv run python train_eval.py \
  --exp-name exp6_arch_attn \
  --clean-mode alpha_clean --arch attn --dropout 0.3 --max-len 300 --epochs 12 --patience 4 --seed 42 \
  > logs/exp6_arch_attn.log 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=2 uv run python train_eval.py \
  --exp-name exp7_len500_headtail \
  --clean-mode alpha_clean --arch pool --dropout 0.3 --max-len 500 --truncation head_tail --epochs 12 --patience 4 --seed 42 \
  > logs/exp7_len500_headtail.log 2>&1 &
PID2=$!

CUDA_VISIBLE_DEVICES=3 uv run python train_eval.py \
  --exp-name exp8_sample5k \
  --clean-mode alpha_clean --arch pool --dropout 0.3 --max-len 300 --sample-train 5000 --epochs 15 --patience 5 --seed 42 \
  > logs/exp8_sample5k.log 2>&1 &
PID3=$!

echo "Launched Wave 2A PIDs: $PID0 $PID1 $PID2 $PID3"
wait $PID0 $PID1 $PID2 $PID3
echo "=== Wave 2A completed! Starting Wave 2B on 4 GPUs ==="

CUDA_VISIBLE_DEVICES=0 uv run python train_eval.py \
  --exp-name exp9_len150_head \
  --clean-mode alpha_clean --arch pool --dropout 0.3 --max-len 150 --truncation head --epochs 12 --patience 4 --seed 42 \
  > logs/exp9_len150_head.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 uv run python train_eval.py \
  --exp-name exp10_len500_head \
  --clean-mode alpha_clean --arch pool --dropout 0.3 --max-len 500 --truncation head --epochs 12 --patience 4 --seed 42 \
  > logs/exp10_len500_head.log 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=2 uv run python train_eval.py \
  --exp-name exp11_2layer_len500_ht \
  --clean-mode alpha_clean --arch pool --num-layers 2 --dropout 0.3 --max-len 500 --truncation head_tail --epochs 12 --patience 4 --seed 42 \
  > logs/exp11_2layer_len500_ht.log 2>&1 &
PID2=$!

CUDA_VISIBLE_DEVICES=3 uv run python train_eval.py \
  --exp-name exp12_raw_arch_last \
  --clean-mode raw --arch last --dropout 0.0 --max-len 300 --epochs 12 --patience 4 --seed 42 \
  > logs/exp12_raw_arch_last.log 2>&1 &
PID3=$!

echo "Launched Wave 2B PIDs: $PID0 $PID1 $PID2 $PID3"
wait $PID0 $PID1 $PID2 $PID3
echo "=== All Batch 2 experiments completed successfully! ==="
