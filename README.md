# llama.cpp on Quadro K2000M (Kepler sm_30) — From Scratch

## Prerequisites
- CUDA Toolkit 10.2 installed at `/usr/local/cuda-10.2/`
- GCC 8.5 installed at `~/gcc-8/` (or adjust path below)
- Ubuntu 24.04 (or similar)
- NVIDIA driver 470.x (last Kepler legacy branch)

## Build Steps

```bash
# 1. Fresh clone
cd ~
rm -rf llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

# 2. Apply all Kepler/CUDA 10.2 patches
python3 ~/kepler-patch-all.py

# 3. Set environment (CRITICAL — prevents CUDA 11.x headers from leaking in)
#    LD_LIBRARY_PATH only needed during build; rpath bakes it into binaries
export CUDA_HOME=/usr/local/cuda-10.2
export CUDA_PATH=/usr/local/cuda-10.2
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64

# 4. Configure
mkdir build && cd build
cmake .. \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="30" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-10.2/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/home/fcheung/gcc-8/bin/gcc \
  -DCMAKE_C_COMPILER=/home/fcheung/gcc-8/bin/gcc \
  -DCMAKE_CXX_COMPILER=/home/fcheung/gcc-8/bin/g++ \
  -DGGML_CUDA_FA=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_RPATH="/usr/local/cuda-10.2/lib64" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON

# 5. Build (takes 20-40 minutes for CUDA files)
make -j$(nproc)
```

## What the patch does

### Files modified: 10

| File | Changes |
|------|---------|
| `vendors/cuda.h` | Kepler warp intrinsic shims (`__shfl_sync` → `__shfl`), bf16 stub types, `std::is_same_v` C++14 polyfill |
| `common.cuh` | `GGML_CUDA_CC_KEPLER` define, `is_any` fold expression → recursive template, `inline constexpr` → `constexpr`, structured bindings → `.first/.second` |
| `ggml-cuda.cu` | Structured bindings, BF16 `#if CUDART_VERSION >= 11000` guards, `static inline const` → `static constexpr`, `[[maybe_unused]]` removal, if-with-initializer fix, `cudaStreamWaitEvent` 3-arg fix |
| `softmax.cu` | `cooperative_groups/reduce.h` guard, `cg::this_grid()` Pascal+ guard, fold expression rewrite |
| `binbcast.cu` | Comma fold expressions → C++14 array trick |
| `fattn-common.cuh` | `__builtin_assume` → `GGML_CUDA_ASSUME` |
| `fattn-vec.cuh` | `__builtin_assume` → `GGML_CUDA_ASSUME` |
| `CMakeLists.txt` (ggml-cuda) | Add `30-virtual` arch for CUDA < 12 |
| `CMakeLists.txt` (ggml) | `CMAKE_CUDA_STANDARD 14` |
| `CMakeLists.txt` (ggml/src) | Link `stdc++fs` for GCC 8 |

### Categories of fixes

1. **Kepler hardware** (sm_30 has no `_sync` warp intrinsics) — macro shims in `vendors/cuda.h`
2. **CUDA 10.2 missing features** (no bf16, no `cooperative_groups/reduce.h`, no `__builtin_assume`, `cudaStreamWaitEvent` needs 3 args) — stubs and guards
3. **nvcc 10.2 C++17 parser limitations** (no structured bindings, no fold expressions, no `inline constexpr` variables, no `[[maybe_unused]]`, no if-with-initializer) — mechanical rewrites to C++14
4. **nvcc 10.2 does NOT support `--std=c++17`** — force `CMAKE_CUDA_STANDARD 14`; nvcc tolerates `if constexpr` and `std::is_same_v` (via polyfill) under C++14 with warnings
5. **GCC 8 quirk** — `std::filesystem` requires explicit `-lstdc++fs` linking

### What's disabled

- **Flash Attention** (`-DGGML_CUDA_FA=OFF`) — requires FP16 compute + tensor cores (Pascal+/Volta+)
- **BF16 code paths** — guarded with `#if CUDART_VERSION >= 11000`, stub types prevent compile errors
- **CUDA Graphs** — runtime-disabled on pre-Ampere (existing upstream guard)

### What works

All quantized inference paths (Q4_0, Q4_K, Q5_K, Q8_0, etc.), FP32 matmul, partial GPU layer offload.

## Usage

```bash
# With 2GB VRAM, use small models with partial offload
# No LD_LIBRARY_PATH needed — rpath is baked into binaries
./build/bin/llama-cli \
  -m model-q4_0.gguf \
  -ngl 10 \
  -c 512 \
  --threads $(nproc)

# Start with -ngl 1, increase until OOM, back off by 2
# Monitor with nvidia-smi
```
