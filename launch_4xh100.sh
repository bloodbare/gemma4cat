#!/usr/bin/env bash
# launch_4xh100.sh
# ----------------
# Llançador d'entrenament distribuït a 4x NVIDIA H100 (80GB) amb DeepSpeed ZeRO-2.
# Ús:
#   MODE=lora bash launch_4xh100.sh     # Recomanat (~36 GB VRAM/GPU, DoRA r=64 + embed_audio complet)
#   MODE=full bash launch_4xh100.sh     # Full fine-tuning a 4x H100 (ZeRO-2 + CPU optimizer offload)

set -euo pipefail

NUM_GPUS="${NUM_GPUS:-4}"
MODE="${MODE:-lora}"
MODEL_ID="${MODEL_ID:-google/gemma-4-12B-it}"
DATA_DIR="${DATA_DIR:-./data/gemma4_ca_audio}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/gemma-4-12B-it-ca-${MODE}}"

# Optimitzacions NCCL / PyTorch per a nodes 4x H100 (80GB)
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
export OMP_NUM_THREADS=8
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"

EXTRA_ARGS=()
if [[ "${MODE}" == "lora" ]]; then
  # Batch efectiu idèntic al de 8 GPUs: 4 GPUs * 4 micro_batch * 8 grad_accum = 128 clips/step
  DS_CONFIG="configs/ds_zero2_4xh100.json"
  EXTRA_ARGS+=(
    --mode lora
    --lora-r 64
    --lora-alpha 128
    --use-dora
    --learning-rate 1e-4
    --per-device-train-batch-size 4
    --gradient-accumulation-steps 8
  )
else
  # A 4x H100 (320 GB totals), els estats fp32 d'AdamW de 12B (~212 GB) + pesos bf16 (24.5 GB/GPU)
  # saturarien 80 GB en ZeRO-2 pur: activem offload d'optimitzador a RAM CPU pinned (~34 GB VRAM/GPU).
  # Batch efectiu: 4 GPUs * 2 micro_batch * 16 grad_accum = 128 clips/step
  DS_CONFIG="configs/ds_zero2_full_4xh100.json"
  EXTRA_ARGS+=(
    --mode full
    --learning-rate 1.5e-5
    --per-device-train-batch-size 2
    --gradient-accumulation-steps 16
  )
fi

torchrun \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT:-29505}" \
  train_gemma4_cat.py \
  --model-id "${MODEL_ID}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --deepspeed "${DS_CONFIG}" \
  --epochs 2.0 \
  --attn-implementation flash_attention_2 \
  --eval-steps 250 \
  --save-steps 250 \
  "${EXTRA_ARGS[@]}" \
  "$@"
