# TurboQuant+ llama.cpp — TheTom's fork with signalnine's V12 fused kernel
# Research repo: TheTom/turboquant_plus
# Fused FA for turbo3/turbo4/turbo2 KV cache at dk=64/128/256
# MMA tensor core FA for dk=512 (global attention)
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

# CUDA compute capability — set via docker-compose build arg from .env
# Examples: "86" (Ampere), "89" (Ada), "120" (Blackwell), "86;120" (multi)
ARG CUDA_ARCH="86;120"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    git build-essential cmake curl libcurl4-openssl-dev libssl-dev python3 \
    && rm -rf /var/lib/apt/lists/*

# Clone TheTom's llama-cpp-turboquant fork (feature/turboquant-kv-cache branch)
# This is the llama.cpp integration of TurboQuant+ (research repo: TheTom/turboquant_plus)
# Contains: signalnine V12 fused mmvq, fused FA vec_dot for turbo types,
# InnerQ per-channel equalization, norm correction, WHT CUDA ops
RUN git clone --depth 50 --branch feature/turboquant-kv-cache \
    https://github.com/TheTom/llama-cpp-turboquant.git /app

WORKDIR /app

# Build with:
#   - CUDA for target architecture(s)
#   - Flash Attention ON (turbo types have fused FA kernels)
#   - FA_ALL_QUANTS ON (enables asymmetric K/V combos like q8_0 K + turbo V)
#   - CURL (HuggingFace model downloads)
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.1
RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DGGML_CUDA_FA=ON \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_CUDA_FORCE_CUBLAS=OFF \
    -DLLAMA_CURL=ON \
    -DLLAMA_OPENSSL=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    && cmake --build build --config Release -j$(nproc) \
    && rm -f /usr/lib/x86_64-linux-gnu/libcuda.so.1

COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 8001

ENTRYPOINT ["/app/entrypoint.sh"]
