#!/usr/bin/env bash
# launch_8xh100.sh
# ----------------
# Llançador d'entrenament distribuït a 8x NVIDIA H100 (80GB) amb DeepSpeed ZeRO-2.
# Ús:
#   MODE=lora bash launch_8xh100.sh     # Recomanat (DoRA r=64 + embed_audio complet, ràpid i sense oblit)
#   MODE=full bash launch_8xh100.sh     # Full fine-tuning del LLM + embed_audio (visió congelada)

set -euo pipefail

NUM_GPUS="${NUM_GPUS:-8}"
MODE="${MODE:-lora}"
MODEL_ID="${MODEL_ID:-google/gemma-4-12B-it}"
DATA_DIR="${DATA_DIR:-./data/gemma4_ca_audio}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/gemma-4-12B-it-ca-${MODE}}"

# Optimitzacions NCCL / PyTorch per a nodes 8x H100 NVLink
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
export OMP_NUM_THREADS=8
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"

EXTRA_ARGS=()
if [[ "${MODE}" == "lora" ]]; then
  # Batch efectiu = 8 GPUs * 4 micro_batch * 4 grad_accum = 128 clips per step
  EXTRA_ARGS+=(
    --mode lora
    --lora-r 64
    --lora-alpha 128
    --use-dora
    --learning-rate 1e-4
    --per-device-train-batch-size 4
    --gradient-accumulation-steps 4
  )
else
  # Full fine-tuning a 8x H100 80GB amb ZeRO-2 (~38-45 GB VRAM/GPU amb grad checkpointing)
  EXTRA_ARGS+=(
    --mode full
    --learning-rate 1.5e-5
    --per-device-train-batch-size 2
    --gradient-accumulation-steps 8
  )
fi

torchrun \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT:-29505}" \
  train_gemma4_cat.py \
  --model-id "${MODEL_ID}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --deepspeed configs/ds_zero2_8xh100.json \
  --epochs 2.0 \
  --attn-implementation flash_attention_2 \
  --eval-steps 250 \
  --save-steps 250 \
  "${EXTRA_ARGS[@]}" \
  "$@"
