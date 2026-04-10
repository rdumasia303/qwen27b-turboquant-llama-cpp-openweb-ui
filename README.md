# Qwen3.5 27B Qwopus + TurboQuant+ KV Cache

> **Heads up:** This was built and tested on an RTX 5090. It *should* work on other NVIDIA GPUs (3090, 4090, etc.) with the right `CUDA_ARCH` setting, but I haven't personally verified that. If something doesn't work on your hardware, you're welcome to debug it, open a PR, or ask your favourite AI assistant for help — but I probably won't be able to troubleshoot your specific setup. This is a personal project shared as-is, with no warranty. Please review the configuration (especially anything network-exposed) and apply your own security best practices before deploying.

Run [Qwen3.5-27B with Claude 4.6 Opus reasoning distillation](https://huggingface.co/Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-GGUF) at **full 256K context** using [TurboQuant+](https://github.com/TheTom/turboquant_plus) KV cache compression on llama.cpp via Docker Compose.

Uses [TheTom's llama-cpp-turboquant fork](https://github.com/TheTom/llama-cpp-turboquant) with signalnine's V12 fused CUDA kernels for near-native TurboQuant performance.

## Supported GPUs

| GPU | VRAM | Recommended Quant | 256K Context Headroom |
|---|---|---|---|
| RTX 5090 (Blackwell) | 32 GB | Q4_K_M | ~12 GB |
| RTX 4090 (Ada) | 24 GB | Q4_K_M | ~3.5 GB |
| RTX 3090 Ti (Ampere) | 24 GB | Q4_K_M | ~3.5 GB |
| RTX 3090 (Ampere) | 24 GB | Q3_K_M | ~6.7 GB |

Set `CUDA_ARCH` in `.env` for your GPU (see below).

## Quick Start

```bash
# 1. Edit .env — set CUDA_ARCH for your GPU, tweak quant/context if needed
#    Default: Q4_K_M, 256K context, q8_0/turbo4 asymmetric KV cache

# 2. Build and launch (first build takes ~10 min for CUDA compilation)
docker compose up -d

# 3. Watch model download and startup
docker logs -f qwopus-turboquant

# 4. Test
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-27b-qwopus","messages":[{"role":"user","content":"Hello!"}],"max_tokens":100}'
```

The stack exposes:
- **llama-server** on port `8001` — OpenAI-compatible API
- **LiteLLM** on port `4001` — proxy with model routing
- **Open WebUI** on port `3001` — chat interface

## GPU Architecture Setup

Set `CUDA_ARCH` in `.env` to match your GPU:

```bash
# RTX 3090 / 3090 Ti (Ampere)
CUDA_ARCH=86

# RTX 4090 (Ada Lovelace)
CUDA_ARCH=89

# RTX 5090 (Blackwell)
CUDA_ARCH=120

# Both Ampere and Blackwell (larger binary, works on either)
CUDA_ARCH=86;120
```

After changing `CUDA_ARCH`, rebuild the image:

```bash
docker compose build --no-cache llama-server
docker compose up -d --force-recreate
```

## VRAM Budget

With Q4_K_M weights and q8_0/turbo4 asymmetric KV cache at 256K context:

| Component | VRAM |
|---|---|
| Model weights (Q4_K_M) | ~16.5 GB |
| KV cache (q8_0 K + turbo4 V @ 256K) | ~3.1 GB |
| Compute buffers | ~0.8 GB |
| **Total (1 slot)** | **~20.4 GB** |

For 24 GB GPUs this leaves ~3.5 GB headroom. If that's too tight, either:
- Use `Q3_K_M` (13.3 GB weights, ~6.7 GB headroom)
- Reduce `CONTEXT_SIZE` to `131072` (128K)
- Set `KV_LOCATION=cpu` to offload the KV cache to system RAM

## Configuration

All config is in `.env`. After editing:

```bash
docker compose up -d --force-recreate llama-server
```

### KV Cache — Important for Qwen

**Qwen Q4_K_M requires asymmetric KV config.** Symmetric turbo (e.g. turbo3/turbo3) causes catastrophic perplexity per TurboQuant+ benchmarks. The default `q8_0` keys + `turbo4` values is the recommended configuration.

| Config (K/V) | PPL vs q8_0 | V Compression | Notes |
|---|---|---|---|
| `q8_0/turbo4` | +1.0% | 3.8x | **Default** |
| `q8_0/turbo3` | +2.0% | 4.6x | More aggressive |
| `q8_0/turbo2` | higher | 6.4x | Use with Boundary V |
| `q8_0/q8_0` | baseline | 1.9x | Near-lossless, no TQ compression |

### Weight Quantization

```bash
MODEL_QUANT=Q3_K_M   # 13.3 GB — more headroom on 24 GB GPUs
MODEL_QUANT=Q4_K_M   # 16.5 GB — best balance (default)
MODEL_QUANT=Q8_0     # 28.6 GB — near-lossless (32 GB GPUs only)
```

## Model Details

- **Base**: Qwen3.5-27B (Dense, not MoE)
- **Fine-tune**: LoRA + SFT with Claude 4.6 Opus reasoning distillation
- **Context**: 262K (256K) native
- **Reasoning**: `<think>...</think>` delimiters, enabled by default
- **License**: Apache 2.0
- **Text-only** (no vision/multimodal)

## Files

```
.env                 — All configuration (GPU arch, model, quant, context, KV cache)
Dockerfile           — Builds llama.cpp from TheTom's fork with CUDA_ARCH build arg
entrypoint.sh        — Server startup script with env var handling
docker-compose.yml   — Three-service stack: llama-server + LiteLLM + Open WebUI
litellm_config.yaml  — LiteLLM model routing config
```

## Rebuilding

```bash
# Full rebuild (after changing CUDA_ARCH or upstream fork updates)
docker compose build --no-cache llama-server

# Normal rebuild (uses Docker cache)
docker compose build llama-server

# Rebuild and restart
docker compose up -d --build llama-server
```

## Acknowledgements

- [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) — TurboQuant research and reference implementation
- [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) — llama.cpp integration with fused FA kernels
- [signalnine](https://github.com/signalnine/llama-cpp-turboquant-cuda) — V12 fused CUDA mmvq kernel
- [Jackrong](https://huggingface.co/Jackrong) — Qwen3.5-27B Claude 4.6 Opus reasoning distillation (Qwopus3.5)
