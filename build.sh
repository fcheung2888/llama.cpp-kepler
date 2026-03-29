#!/usr/bin/env bash
set -euo pipefail

# llama.cpp Kepler Build Script
# Tested GPU: Quadro K2000M (GK107, sm_30, 2GB VRAM)
# Requires: CUDA 10.2, GCC 8.x

GCC_PATH="${GCC_PATH:-$HOME/gcc-8/bin}"
CUDA_PATH="${CUDA_10_PATH:-/usr/local/cuda-10.2}"

echo "=== Cloning llama.cpp ==="
cd ~
rm -rf llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

echo "=== Applying Kepler patches ==="
python3 ~/llama.cpp-kepler/kepler-patch-all.py

echo "=== Configuring ==="
export CUDA_HOME="$CUDA_PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64"

mkdir build && cd build
cmake .. \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="30" \
  -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$GCC_PATH/gcc" \
  -DCMAKE_C_COMPILER="$GCC_PATH/gcc" \
  -DCMAKE_CXX_COMPILER="$GCC_PATH/g++" \
  -DGGML_CUDA_FA=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_RPATH="$CUDA_PATH/lib64" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON

echo "=== Building ==="
make -j$(nproc)

echo ""
echo "=== BUILD COMPLETE ==="
echo "Binaries in ~/llama.cpp/build/bin/"
echo "Try: ~/llama.cpp/build/bin/llama-cli -hf ggml-org/gemma-3-1b-it-GGUF -ngl 99 -c 2048 -cnv"
