#!/usr/bin/env python3
"""
llama.cpp Kepler/CUDA 10.2 Patch Script
========================================
Patches latest llama.cpp to compile with:
  - nvcc 10.2 (last toolkit supporting sm_30 / Kepler)
  - gcc 8.5 (max host compiler for nvcc 10.2)

Target GPU: Quadro K2000M (GK107, compute capability 3.0)

Run from inside a fresh llama.cpp clone:
    cd ~/llama.cpp
    python3 ~/kepler-patch-all.py

Then build with the cmake invocation printed at the end.
"""

import re
import sys
import os

def patch_file(filepath, replacements, description=""):
    """Apply a list of (old, new) replacements to a file."""
    with open(filepath, 'r') as f:
        content = f.read()
    original = content
    for old, new in replacements:
        if old not in content:
            print(f"  WARNING: pattern not found in {filepath}:")
            print(f"    {old[:80]}...")
            continue
        content = content.replace(old, new, 1)
    if content != original:
        with open(filepath, 'w') as f:
            f.write(content)
        print(f"  PATCHED: {filepath} — {description}")
    else:
        print(f"  SKIPPED: {filepath} — already patched or pattern not found")

def patch_file_regex(filepath, pattern, replacement, description=""):
    """Apply a regex replacement to a file."""
    with open(filepath, 'r') as f:
        content = f.read()
    new_content = re.sub(pattern, replacement, content)
    if new_content != content:
        with open(filepath, 'w') as f:
            f.write(new_content)
        print(f"  PATCHED: {filepath} — {description}")


# ============================================================
# Verify we're in the right directory
# ============================================================
if not os.path.exists('ggml/src/ggml-cuda/common.cuh'):
    print("ERROR: Run this from inside the llama.cpp directory")
    sys.exit(1)

print("=" * 60)
print("Patching llama.cpp for CUDA 10.2 / Kepler (sm_30)")
print("=" * 60)

# ============================================================
# 1. vendors/cuda.h — Kepler warp intrinsic shims + bf16 stubs + is_same_v polyfill
# ============================================================
print("\n[1/12] vendors/cuda.h — Kepler shims, bf16 stubs, is_same_v polyfill")

CUDA_H = 'ggml/src/ggml-cuda/vendors/cuda.h'

patch_file(CUDA_H, [(
    '#include <cuda_bf16.h>',
    '''#if CUDART_VERSION >= 11000
#include <cuda_bf16.h>
#else
// Stub types for bf16 — CUDA 10.2 has no bf16 support.
// These compile but bf16 code paths never execute on Kepler.
struct __align__(2) nv_bfloat16 {
    unsigned short __x;
    __host__ __device__ nv_bfloat16() {}
    __host__ __device__ nv_bfloat16(float f) : __x(0) { (void)f; }
    __host__ __device__ operator float() const { return 0.0f; }
};
struct __align__(4) nv_bfloat162 {
    nv_bfloat16 x, y;
};
static __host__ __device__ nv_bfloat16 __float2bfloat16(float f) { nv_bfloat16 r; r.__x = 0; (void)f; return r; }
static __host__ __device__ float __bfloat162float(nv_bfloat16 h) { (void)h; return 0.0f; }
static __host__ __device__ nv_bfloat162 make_bfloat162(nv_bfloat16 a, nv_bfloat16 b) { nv_bfloat162 r; r.x = a; r.y = b; return r; }
#define CUDA_R_16BF 0
#endif'''
)], "bf16 stubs")

patch_file(CUDA_H, [(
    '#if CUDART_VERSION < 11020',
    '''// Kepler (cc 3.x) compatibility shims.
// Warps are implicitly synchronized on Kepler, so the _sync variants
// (introduced in CUDA 9 for Volta independent thread scheduling) are
// unnecessary and unavailable. Map them to the legacy non-sync versions,
// mirroring the pattern used in vendors/hip.h for HIP/ROCm.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define __shfl_sync(mask, var, srcLane, width)       __shfl((var), (srcLane), (width))
#define __shfl_up_sync(mask, var, delta, width)      __shfl_up((var), (delta), (width))
#define __shfl_down_sync(mask, var, delta, width)    __shfl_down((var), (delta), (width))
#define __shfl_xor_sync(mask, var, laneMask, width)  __shfl_xor((var), (laneMask), (width))
#define __all_sync(mask, predicate)                  __all((predicate))
#define __any_sync(mask, predicate)                  __any((predicate))
#define __syncwarp(...)                              /* implicit warp sync on Kepler */
#endif // __CUDA_ARCH__ < 700

// C++14 polyfill: std::is_same_v is C++17.
// nvcc 10.2 compiles in C++14 mode so it is not available.
#if !defined(__cplusplus) || __cplusplus < 201703L
#include <type_traits>
namespace std {
    template<class T, class U>
    constexpr bool is_same_v = is_same<T, U>::value;
}
#endif

#if CUDART_VERSION < 11020'''
)], "Kepler warp shims + is_same_v polyfill")


# ============================================================
# 2. common.cuh — CC define, is_any rewrite, inline constexpr, __builtin_assume
# ============================================================
print("\n[2/12] common.cuh — CC define, is_any, inline constexpr")

COMMON = 'ggml/src/ggml-cuda/common.cuh'

# Add GGML_CUDA_CC_KEPLER
patch_file(COMMON, [(
    '#define GGML_CUDA_CC_PASCAL          600',
    '#define GGML_CUDA_CC_KEPLER          300\n#define GGML_CUDA_CC_PASCAL          600'
)], "add KEPLER CC define")

# Fix is_any: inline constexpr + fold expression → C++14 recursive template
patch_file(COMMON, [(
    '''template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);''',
    '''// C++14 compatible is_any (replaces fold expression)
template <typename T, typename... Ts>
struct is_any_impl : std::false_type {};

template <typename T, typename First, typename... Rest>
struct is_any_impl<T, First, Rest...> {
    static constexpr bool value = std::is_same<T, First>::value || is_any_impl<T, Rest...>::value;
};

template <typename T, typename... Ts>
constexpr bool is_any = is_any_impl<T, Ts...>::value;'''
)], "is_any fold expression → C++14 recursive template")

# Fix ggml_cuda_dependent_false_v: inline constexpr → constexpr
patch_file(COMMON, [(
    'inline constexpr bool ggml_cuda_dependent_false_v',
    'constexpr bool ggml_cuda_dependent_false_v'
)], "remove inline from constexpr variable template")


# ============================================================
# 3. common.cuh — Structured bindings
# ============================================================
print("\n[3/12] common.cuh — structured bindings")

# stream_mapping bindings (there are two)
for i in range(2):
    patch_file(COMMON, [(
        'for (const auto & [tensor, stream] : stream_mapping) {',
        'for (const auto & _sm : stream_mapping) { const auto & tensor = _sm.first; const auto & stream = _sm.second;'
    )], f"stream_mapping structured binding #{i+1}")

# cuda_graphs bindings (key is unused, there are two)
for i in range(2):
    patch_file(COMMON, [(
        'for (const auto & [key, graph] : cuda_graphs) {',
        'for (const auto & _cg : cuda_graphs) { const auto & graph = _cg.second;'
    )], f"cuda_graphs structured binding #{i+1}")


# ============================================================
# 4. softmax.cu — cooperative_groups guard, fold expression, closing brace
# ============================================================
print("\n[4/12] softmax.cu — cooperative_groups, fold expression, arch guard")

SOFTMAX = 'ggml/src/ggml-cuda/softmax.cu'

# Guard cooperative_groups/reduce.h
patch_file(SOFTMAX, [(
    '#include <cooperative_groups.h>\n#include <cooperative_groups/reduce.h>',
    '#include <cooperative_groups.h>\n#if CUDART_VERSION >= 11000\n#include <cooperative_groups/reduce.h>\n#endif'
)], "guard cooperative_groups/reduce.h")

# Guard cooperative_groups device function with CUDA_ARCH >= PASCAL
patch_file(SOFTMAX, [(
    '''static __device__ void soft_max_f32_parallelize_cols_single_row(const float * __restrict__ x,
                                                                float * __restrict__ dst,
                                                                float * __restrict__ tmp_maxs,
                                                                float * __restrict__ tmp_sums,
                                                                const soft_max_params p) {
    namespace cg = cooperative_groups;

    const cg::grid_group g = cg::this_grid();''',
    '''static __device__ void soft_max_f32_parallelize_cols_single_row(const float * __restrict__ x,
                                                                float * __restrict__ dst,
                                                                float * __restrict__ tmp_maxs,
                                                                float * __restrict__ tmp_sums,
                                                                const soft_max_params p) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    namespace cg = cooperative_groups;

    const cg::grid_group g = cg::this_grid();'''
)], "guard cg::this_grid() for Pascal+")

# Add #else/#endif at end of that function
patch_file(SOFTMAX, [(
    '''        col += step_size * n_elem_per_thread;
    }
}

#ifdef __clang__''',
    '''        col += step_size * n_elem_per_thread;
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(dst); GGML_UNUSED(tmp_maxs); GGML_UNUSED(tmp_sums); GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

#ifdef __clang__'''
)], "close CUDA_ARCH guard")

# Fix fold expression: || ... → C++14 array trick
patch_file(SOFTMAX, [(
    '''    // unary fold over launch_kernel
    if ((launch_kernel(std::integral_constant<int, Ns>{}) || ...)) {
        return;
    }''',
    '''    // C++14 compatible fold over launch_kernel
    { bool _found = false; int _dummy[] = {0, (_found ? 0 : (_found = launch_kernel(std::integral_constant<int, Ns>{}), 0))...}; (void)_dummy; if (_found) {
        return;
    }
    } // end fold block'''
)], "fold expression → C++14 array trick")


# ============================================================
# 5. binbcast.cu — fold expressions
# ============================================================
print("\n[5/12] binbcast.cu — fold expressions")

BINBCAST = 'ggml/src/ggml-cuda/binbcast.cu'

# Replace comma fold expressions (there are two identical ones)
for i in range(2):
    patch_file(BINBCAST, [(
        'result = (..., (result = bin_op(result, (float)src1s[i_src1 + i10*s10])));',
        '{ int _dummy[] = {0, (result = bin_op(result, (float)src1s[i_src1 + i10*s10]), 0)...}; (void)_dummy; }'
    )], f"comma fold expression #{i+1}")


# ============================================================
# 6. fattn files — __builtin_assume
# ============================================================
print("\n[6/12] fattn files — __builtin_assume → GGML_CUDA_ASSUME")

patch_file('ggml/src/ggml-cuda/fattn-common.cuh', [(
    '__builtin_assume(tid < D);',
    'GGML_CUDA_ASSUME(tid < D);'
)], "__builtin_assume")

patch_file('ggml/src/ggml-cuda/fattn-vec.cuh', [(
    '__builtin_assume(tid < nthreads);',
    'GGML_CUDA_ASSUME(tid < nthreads);'
)], "__builtin_assume")


# ============================================================
# 7. ggml-cuda.cu — structured bindings
# ============================================================
print("\n[7/12] ggml-cuda.cu — structured bindings")

GGML_CUDA = 'ggml/src/ggml-cuda/ggml-cuda.cu'

patch_file(GGML_CUDA, [(
    'for (const auto & [tensor, event] : stream_ctx.concurrent_events) {',
    'for (const auto & _ce : stream_ctx.concurrent_events) { const auto & tensor = _ce.first; const auto & event = _ce.second;'
)], "concurrent_events const binding")

patch_file(GGML_CUDA, [(
    'for (auto & [fork_node, event] : stream_ctx.concurrent_events) {',
    'for (auto & _ce : stream_ctx.concurrent_events) { const auto & fork_node = _ce.first; auto & event = _ce.second;'
)], "concurrent_events mutable binding")

patch_file(GGML_CUDA, [(
    'for (const auto & [root_node, count] : fan_out) {',
    'for (const auto & _fo : fan_out) { const auto & root_node = _fo.first; const auto & count = _fo.second;'
)], "fan_out binding")

patch_file(GGML_CUDA, [(
    'for (const auto & [start, end] : concurrent_node_ranges) {',
    'for (const auto & _nr : concurrent_node_ranges) { const auto & start = _nr.first; const auto & end = _nr.second;'
)], "concurrent_node_ranges binding")


# ============================================================
# 8. ggml-cuda.cu — BF16 guards
# ============================================================
print("\n[8/12] ggml-cuda.cu — BF16 guards (CUDART_VERSION >= 11000)")

# Guard the BF16 cublas code path in the if-else chain
patch_file(GGML_CUDA, [(
    '    if (supports_bf16 && src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0) && row_diff == src0->ne[1]) {',
    '''#if CUDART_VERSION >= 11000
    if (supports_bf16 && src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0) && row_diff == src0->ne[1]) {'''
)], "BF16 cublas if-block open guard")

# Close guard before the else-if, restructure for C preprocessor
patch_file(GGML_CUDA, [(
    '''        to_fp32_cuda(dst_bf16.get(), dst_dd_i, row_diff*src1_ncols, stream);
    } else if (fast_fp16_hardware_available(cc) && use_fp16) {''',
    '''        to_fp32_cuda(dst_bf16.get(), dst_dd_i, row_diff*src1_ncols, stream);
    } else
#endif // CUDART_VERSION >= 11000
    if (fast_fp16_hardware_available(cc) && use_fp16) {'''
)], "BF16 cublas if-block close guard")

# Guard the BF16 traits struct
patch_file(GGML_CUDA, [(
    '''template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {''',
    '''#if CUDART_VERSION >= 11000
template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {'''
)], "BF16 traits struct open guard")

# Close guard after the BF16 struct
patch_file(GGML_CUDA, [(
    '''    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {''',
    '''    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};
#endif // CUDART_VERSION >= 11000

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {'''
)], "BF16 traits struct close guard")

# Guard the BF16 case in batched cublas dispatch switch
patch_file(GGML_CUDA, [(
    '''        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:''',
    '''#if CUDART_VERSION >= 11000
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
#endif // CUDART_VERSION >= 11000
        case GGML_TYPE_F16:'''
)], "BF16 switch case guard")


# ============================================================
# 9. ggml-cuda.cu — static inline const → static constexpr (C++17 inline variables)
# ============================================================
print("\n[9/12] ggml-cuda.cu — static inline const → static constexpr")

with open(GGML_CUDA, 'r') as f:
    content = f.read()

# Fix data members in trait structs (not functions — leave static inline const void* alone)
content = content.replace('    static inline const cublasComputeType_t', '    static constexpr cublasComputeType_t')
content = content.replace('    static inline const cudaDataType_t', '    static constexpr cudaDataType_t')
content = content.replace('    static inline const ggml_type', '    static constexpr ggml_type')
content = content.replace('    static inline const float alpha', '    static constexpr float alpha')
content = content.replace('    static inline const float beta', '    static constexpr float beta')

# half can't be constexpr in CUDA 10.2 — remove the members and hardcode in functions
content = content.replace('    static inline const half alpha = 1.0;\n', '')
content = content.replace('    static inline const half beta = 0.0;\n', '')
content = content.replace('static const half val = alpha;', 'static const half val = 1.0;')
content = content.replace('static const half val = beta;', 'static const half val = 0.0;')

with open(GGML_CUDA, 'w') as f:
    f.write(content)
print(f"  PATCHED: {GGML_CUDA} — trait struct inline const fixes")


# ============================================================
# 10. ggml-cuda.cu — Other C++17 syntax
# ============================================================
print("\n[10/12] ggml-cuda.cu — [[maybe_unused]], if-with-initializer, cudaStreamWaitEvent")

with open(GGML_CUDA, 'r') as f:
    content = f.read()

# [[maybe_unused]] — C++17 attribute
content = content.replace('[[maybe_unused]] ', '')

# if-with-initializer — C++17
content = content.replace(
    'if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped)',
    'const bool swapped = ggml_get_op_params_i32(glu, 1);\n    if (swapped)')

# cudaStreamWaitEvent needs 3 args in CUDA 10.2 (no default for flags)
content = content.replace(
    'cudaStreamWaitEvent(stream, concurrent_event->fork_event))',
    'cudaStreamWaitEvent(stream, concurrent_event->fork_event, 0))')
content = content.replace(
    'cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]))',
    'cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1], 0))')

with open(GGML_CUDA, 'w') as f:
    f.write(content)
print(f"  PATCHED: {GGML_CUDA} — C++17 syntax fixes")


# ============================================================
# 11. CMakeLists.txt changes
# ============================================================
print("\n[11/12] CMakeLists.txt — CUDA arch 30, CUDA standard 14, stdc++fs")

# ggml-cuda CMakeLists.txt — add arch 30 for CUDA < 12
CUDA_CMAKE = 'ggml/src/ggml-cuda/CMakeLists.txt'
patch_file(CUDA_CMAKE, [(
    '''        if (GGML_NATIVE AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.6" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES "native")
        else()
            if (CUDAToolkit_VERSION VERSION_LESS "13")''',
    '''        if (GGML_NATIVE AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.6" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES "native")
        else()
            if (CUDAToolkit_VERSION VERSION_LESS "12")
                # Kepler (cc 3.0) support requires CUDA 11.x or 10.x; CUDA 12 dropped it
                list(APPEND CMAKE_CUDA_ARCHITECTURES 30-virtual)
            endif()

            if (CUDAToolkit_VERSION VERSION_LESS "13")'''
)], "add arch 30 for Kepler")

# ggml CMakeLists.txt — set CUDA standard to 14
GGML_CMAKE = 'ggml/CMakeLists.txt'
patch_file(GGML_CMAKE, [(
    'set(CMAKE_CXX_STANDARD 17)\nset(CMAKE_CXX_STANDARD_REQUIRED true)',
    'set(CMAKE_CXX_STANDARD 17)\nset(CMAKE_CXX_STANDARD_REQUIRED true)\nset(CMAKE_CUDA_STANDARD 14)'
)], "set CUDA standard to 14")

# Link stdc++fs for GCC 8 std::filesystem support
GGML_SRC_CMAKE = 'ggml/src/CMakeLists.txt'
with open(GGML_SRC_CMAKE, 'a') as f:
    f.write('\ntarget_link_libraries(ggml PRIVATE stdc++fs)\n')
print(f"  PATCHED: {GGML_SRC_CMAKE} — link stdc++fs")


# ============================================================
# 12. Verify
# ============================================================
print("\n[12/12] Verification")

def count_pattern(pattern, directory='ggml/src/ggml-cuda/'):
    import subprocess
    try:
        r = subprocess.run(['grep', '-rn', pattern, directory,
                           '--include=*.cu', '--include=*.cuh'],
                          capture_output=True, text=True)
        return len([l for l in r.stdout.strip().split('\n') if l and '//' not in l])
    except:
        return -1

issues = []

n = count_pattern('auto & \\[')
if n > 0:
    issues.append(f"  {n} structured bindings remaining")
else:
    print("  ✓ Structured bindings: all fixed")

n = count_pattern('inline constexpr')
if n > 0:
    issues.append(f"  {n} inline constexpr remaining")
else:
    print("  ✓ inline constexpr: all fixed")

if 'is_same_v = is_same' in open('ggml/src/ggml-cuda/vendors/cuda.h').read():
    print("  ✓ std::is_same_v polyfill: present")
else:
    issues.append("  std::is_same_v polyfill missing")

if '__shfl_sync' not in open('ggml/src/ggml-cuda/vendors/cuda.h').read():
    issues.append("  Kepler warp shims missing")
else:
    print("  ✓ Kepler warp shims: present")

if 'CMAKE_CUDA_STANDARD 14' not in open('ggml/CMakeLists.txt').read():
    issues.append("  CMAKE_CUDA_STANDARD 14 missing")
else:
    print("  ✓ CMAKE_CUDA_STANDARD 14: set")

if issues:
    print("\nWARNINGS:")
    for i in issues:
        print(i)
else:
    print("\n  ALL PATCHES APPLIED SUCCESSFULLY")

print("""
================================================================
BUILD INSTRUCTIONS
================================================================

export CUDA_HOME=/usr/local/cuda-10.2
export CUDA_PATH=/usr/local/cuda-10.2
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64  # needed during build only

cd ~/llama.cpp
rm -rf build && mkdir build && cd build

cmake .. \\
  -DGGML_CUDA=ON \\
  -DCMAKE_CUDA_ARCHITECTURES="30" \\
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-10.2/bin/nvcc \\
  -DCMAKE_CUDA_HOST_COMPILER=/home/fcheung/gcc-8/bin/gcc \\
  -DCMAKE_C_COMPILER=/home/fcheung/gcc-8/bin/gcc \\
  -DCMAKE_CXX_COMPILER=/home/fcheung/gcc-8/bin/g++ \\
  -DGGML_CUDA_FA=OFF \\
  -DCMAKE_BUILD_TYPE=Release \\
  -DCMAKE_INSTALL_RPATH="/usr/local/cuda-10.2/lib64" \\
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON

make -j$(nproc)
================================================================
""")
