#!/bin/bash
set -e
# ═══════════════════════════════════════════════════════════════════════
# Qwen3.5 27B Dense — TurboQuant+ llama-server entrypoint
# Claude 4.6 Opus Reasoning Distilled (Qwopus3.5)
# ═══════════════════════════════════════════════════════════════════════

# ── Model ──
MODEL_REPO="${MODEL_REPO:-Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-GGUF}"
MODEL_QUANT="${MODEL_QUANT:-Q4_K_M}"

# ── Context & KV cache ──
CONTEXT_SIZE="${CONTEXT_SIZE:-262144}"
CACHE_TYPE_K="${CACHE_TYPE_K:-q8_0}"
CACHE_TYPE_V="${CACHE_TYPE_V:-turbo4}"
KV_LOCATION="${KV_LOCATION:-gpu}"

# ── GPU ──
N_GPU_LAYERS="${N_GPU_LAYERS:-99}"
FLASH_ATTN="${FLASH_ATTN:-on}"

# ── Server ──
SERVER_HOST="${SERVER_HOST:-0.0.0.0}"
SERVER_PORT="${SERVER_PORT:-8001}"
N_PARALLEL="${N_PARALLEL:-1}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen3.5-27b-qwopus}"

# ── Batch sizes ──
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"

# ── Layer Adaptive (boundary layers at q8_0 for quality) ──
TURBO_LAYER_ADAPTIVE="${TURBO_LAYER_ADAPTIVE:-}"

# ── Reasoning / Thinking ──
REASONING="${REASONING:-on}"
REASONING_BUDGET="${REASONING_BUDGET:-16384}"

# ── Extra args ──
EXTRA_ARGS="${EXTRA_ARGS:-}"

# ═══════════════════════════════════════════════════════════════════════
# Build command
# ═══════════════════════════════════════════════════════════════════════
CMD=(
    /app/build/bin/llama-server
    -hf "${MODEL_REPO}:${MODEL_QUANT}"
    --host "$SERVER_HOST"
    --port "$SERVER_PORT"
    -ngl "$N_GPU_LAYERS"
    -c "$CONTEXT_SIZE"
    -b "$BATCH_SIZE"
    -ub "$UBATCH_SIZE"
    --flash-attn "$FLASH_ATTN"
    --cache-type-k "$CACHE_TYPE_K"
    --cache-type-v "$CACHE_TYPE_V"
    -np "$N_PARALLEL"
    --jinja
    --alias "$MODEL_ALIAS"
    --no-mmap
    --reasoning "$REASONING"
    --reasoning-budget "$REASONING_BUDGET"
    --reasoning-format deepseek
)

# KV location
if [ "$KV_LOCATION" = "cpu" ]; then
    CMD+=(--no-kv-offload)
fi

# Export layer adaptive setting if specified
if [ -n "$TURBO_LAYER_ADAPTIVE" ]; then
    export TURBO_LAYER_ADAPTIVE
fi

# Append extra args
if [ -n "$EXTRA_ARGS" ]; then
    read -ra EXTRA_ARRAY <<< "$EXTRA_ARGS"
    CMD+=("${EXTRA_ARRAY[@]}")
fi

# ═══════════════════════════════════════════════════════════════════════
# Print config and launch
# ═══════════════════════════════════════════════════════════════════════
echo "┌──────────────────────────────────────────────────────────────┐"
echo "│ Qwen3.5 27B Qwopus — TurboQuant+ (TheTom/signalnine V12)   │"
echo "├──────────────────────────────────────────────────────────────┤"
echo "│ Model:       ${MODEL_REPO}:${MODEL_QUANT}"
echo "│ Context:     ${CONTEXT_SIZE} tokens"
echo "│ KV cache K:  ${CACHE_TYPE_K}"
echo "│ KV cache V:  ${CACHE_TYPE_V}"
echo "│ KV location: ${KV_LOCATION}"
echo "│ Flash Attn:  ${FLASH_ATTN}"
echo "│ GPU layers:  ${N_GPU_LAYERS}"
echo "│ Parallel:    ${N_PARALLEL}"
echo "│ Batch:       ${BATCH_SIZE} / ${UBATCH_SIZE}"
echo "│ Reasoning:   ${REASONING} (budget: ${REASONING_BUDGET} tokens)"
if [ -n "$TURBO_LAYER_ADAPTIVE" ]; then
echo "│ Layer Adapt: ${TURBO_LAYER_ADAPTIVE}"
fi
echo "└──────────────────────────────────────────────────────────────┘"

exec "${CMD[@]}"
