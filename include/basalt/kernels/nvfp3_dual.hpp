// include/basalt/kernels/nvfp3_dual.hpp - Blackwell NVFP3-DUAL (W3.5A8) shared weight compression and int8 TC MMVQ.
// Stores 3.5 bits/weight: 2-bit base plane [rows, K/4], 1-bit sign/hi plane [rows, K/8], and 1-byte UE4M3 micro-scale
// per 16 weights [rows, K/16] whose unused Bit 7 (sign bit of non-negative scale) selects Even {0,1,2,4} vs Odd
// {0.5,1.5,3,6} FP4-E2M1 sub-codebooks with zero extra memory overhead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

/// Exact 256-byte-aligned GPU arena bytes for an NVFP3-DUAL [rows, K] matrix (rows % 16 == 0, K % 128 == 0).
inline uint64_t nvfp3_dual_bytes(int64_t rows, int64_t K) noexcept {
    auto a256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    return a256((uint64_t) rows * (uint64_t) (K / 4)) +
           a256((uint64_t) rows * (uint64_t) (K / 8)) +
           a256((uint64_t) rows * (uint64_t) (K / 16));
}

struct Nvfp3Planes {
    uint8_t* base = nullptr;   // [rows, K/4]
    uint8_t* hi = nullptr;     // [rows, K/8]
    uint8_t* sc = nullptr;     // [rows, K/16]
};

inline Nvfp3Planes nvfp3_dual_split(uint8_t* arena, int64_t rows, int64_t K) noexcept {
    auto a256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint64_t b0 = a256((uint64_t) rows * (uint64_t) (K / 4));
    const uint64_t b1 = a256((uint64_t) rows * (uint64_t) (K / 8));
    return {arena, arena + b0, arena + b0 + b1};
}

/// Quantize a GPU-resident block_mxfp8 [rows, K] matrix into MSE-optimal NVFP3-DUAL planes inside `dst_arena`.
/// Writes the tensor global scale into `*out_gscale` (synchronizes stream).
bool nvfp3_dual_from_mxfp8(const uint8_t* src_mxfp8, int64_t rows, int64_t K, uint8_t* dst_arena,
                           float* out_gscale, void* stream);

/// Quantize a GPU-resident BF16 [rows, K] matrix into MSE-optimal NVFP3-DUAL planes inside `dst_arena`.
/// Writes the tensor global scale into `*out_gscale` (synchronizes stream).
bool nvfp3_dual_from_bf16(const uint16_t* src_bf16, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream);

/// Quantize a GPU-resident GGML block_q8_0 [rows, K] matrix (34B per 32 vals) into MSE-optimal NVFP3-DUAL planes.
/// Writes the tensor global scale into `*out_gscale` (synchronizes stream).
bool nvfp3_dual_from_q8_0(const uint8_t* src_q8_0, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream);

/// Quantize a GPU-resident NVFP4_PLANES [rows, K] matrix + FP32 tensor scale into MSE-optimal NVFP3-DUAL planes.
/// `src_gscale` is the host FP32 tensor scale (`weight_scale_2`). Writes output scale into `*out_gscale`.
bool nvfp3_dual_from_nvfp4_planes(const uint8_t* src_planes, float src_gscale, int64_t rows, int64_t K,
                                  uint8_t* dst_arena, float* out_gscale, void* stream);

/// Quantize BF16 activation rows [ncols, K] directly into GGML block_q8_1 [ncols, K/32] (36B/block) for nvfp3_dual_mmvq.
/// PDL-enabled and CUDA-graph-capturable; K must be a multiple of 32.
void nvfp3_dual_quantize_bf16_to_q8_1(const uint16_t* src_bf16, void* dst_q8_1, int K, int ncols, void* stream);

/// Decode / verify W3.5A8 matrix-vector/matrix product on int8 Tensor Cores (mma.m16n8k16.s32.s8.s8.s32):
/// y[col * rows + r] = dot(W_nvfp3[r], x_q8_1[col]) for col in [0, ncols), rows % 16 == 0, K % 128 == 0.
void nvfp3_dual_mmvq(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                     const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream);

/// Fused W3.5A8 Gate+Up SwiGLU emitting packed Q8_1 rows directly for L.down (rows % 32 == 0, K % 128 == 0).
void nvfp3_dual_mmvq_swiglu_q8_1(const uint8_t* g_base, const uint8_t* g_hi, const uint8_t* g_sc, float g_gscale,
                                 const uint8_t* u_base, const uint8_t* u_hi, const uint8_t* u_sc, float u_gscale,
                                 const void* x_q8_1, void* dst_q8_1, int K, int rows, int ncols, void* stream);

/// Up to 3 NVFP3-DUAL matrices of identical K sharing one Q8_1 activation buffer in ONE launch (e.g. Q+K+V or Gate+Up).
struct Nvfp3MultiMat {
    const uint8_t* base = nullptr;
    const uint8_t* hi = nullptr;
    const uint8_t* sc = nullptr;
    float gscale = 1.0f;
    float* y = nullptr;
    int rows = 0;
};
void nvfp3_dual_mmvq_multi(const Nvfp3MultiMat* mats, int n, const void* x_q8_1, int K, int ncols, void* stream);

/// Dequantize rows [row0, row0 + n_rows) of an NVFP3-DUAL matrix into block_mxfp8 [n_rows, K] for PromptPath FP8 TMA GEMM.
void nvfp3_dual_to_mxfp8(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                         int64_t row0, int64_t n_rows, int64_t K, uint8_t* dst_mxfp8, void* stream);

/// Self-test verifying NVFP3-DUAL quantize (MXFP8 + Q8_0 + BF16->Q8_1) & NVFP4 W4.5A8 -> MMVQ exactness.
bool nvfp3_dual_selftest(std::string& err);

// ---- NVFP4 (W4.5A8): 4-bit signed FP4-E2M1 codes [rows, K/2] + 7-bit UE4M3 micro-scales [rows, K/16] ----
inline uint64_t nvfp4_w4a8_bytes(int64_t rows, int64_t K) noexcept {
    auto a256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    return a256((uint64_t) rows * (uint64_t) (K / 2)) +
           a256((uint64_t) rows * (uint64_t) (K / 16));
}

struct Nvfp4W4A8Planes {
    uint8_t* codes = nullptr;   // [rows, K/2]
    uint8_t* sc = nullptr;      // [rows, K/16]
};

inline Nvfp4W4A8Planes nvfp4_w4a8_split(uint8_t* arena, int64_t rows, int64_t K) noexcept {
    auto a256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint64_t b0 = a256((uint64_t) rows * (uint64_t) (K / 2));
    return {arena, arena + b0};
}

bool nvfp4_w4a8_from_mxfp8(const uint8_t* src_mxfp8, int64_t rows, int64_t K, uint8_t* dst_arena,
                           float* out_gscale, void* stream);

bool nvfp4_w4a8_from_bf16(const uint16_t* src_bf16, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream);

void nvfp4_w4a8_mmvq(const uint8_t* codes, const uint8_t* sc, float gscale,
                     const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream);

void nvfp4_w4a8_to_mxfp8(const uint8_t* codes, const uint8_t* sc, float gscale,
                         int64_t row0, int64_t n_rows, int64_t K, uint8_t* dst_mxfp8, void* stream);

// ---- NVFP2.5-DUAL (W2.5A8): 2-bit codes [rows, K/4] + 1B UE4M3 micro-scale/16 (bit 7 selects {-3,-1,1,3} vs {-6,-1,1,6}) ----
inline uint64_t nvfp25_dual_bytes(int64_t rows, int64_t K) noexcept {
    auto a256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    return a256((uint64_t) rows * (uint64_t) (K / 4)) +
           a256((uint64_t) rows * (uint64_t) (K / 16));
}

struct Nvfp25Planes {
    uint8_t* base = nullptr;   // [rows, K/4]
    uint8_t* sc = nullptr;     // [rows, K/16]
};

inline Nvfp25Planes nvfp25_dual_split(uint8_t* arena, int64_t rows, int64_t K) noexcept {
    auto a256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint64_t b0 = a256((uint64_t) rows * (uint64_t) (K / 4));
    return {arena, arena + b0};
}

bool nvfp25_dual_from_nvfp4_planes(const uint8_t* src_planes, float src_gscale, int64_t rows, int64_t K,
                                   uint8_t* dst_arena, float* out_gscale, void* stream);

void nvfp25_dual_mmvq(const uint8_t* base, const uint8_t* sc, float gscale,
                      const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream);

void nvfp25_dual_mmvq_swiglu_q8_1(const uint8_t* g_base, const uint8_t* g_sc, float g_gscale,
                                  const uint8_t* u_base, const uint8_t* u_sc, float u_gscale,
                                  const void* x_q8_1, void* dst_q8_1, int K, int rows, int ncols, void* stream);

}  // namespace basalt::kernels
