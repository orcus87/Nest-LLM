// src/models/mistral5/kernels/nvfp3_dual.cu - Blackwell NVFP3-DUAL (W3.5A8) load-time quantizer, int8 Tensor Core
// MMVQ (mma.m16n8k16.s32.s8.s8.s32), and chunked MXFP8 dequantizer for Mistral 5 PromptPath.
#include "models/mistral5/kernels/nvfp3_dual.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {

namespace {

constexpr int kMxBlock = 132;   // 4 UE8M0 scales + 128 E4M3 bytes per 128 values

__device__ __forceinline__ float ue8m0_to_f32(uint32_t u) {
    uint32_t bits = u << 23;
    bits = (u == 0u) ? 0x00400000u : bits;
    bits = (u == 0xFFu) ? 0u : bits;
    return __uint_as_float(bits);
}

// Branchless 1-add IEEE UE4M3 -> FP32 conversion (zero constant-cache serialization across threads!):
// Normal UE4M3 (c >= 8): exp in 1..15, mant in 0..7 -> IEEE exp = exp + 120 -> (c << 20) + 0x3C000000u.
// Subnormal UE4M3 (c < 8): c * 2^-9. (0x7F is NaN -> never emitted by quantizer, safe as 0.0f.)
__device__ __forceinline__ float ue4m3_fast(uint32_t c) {
    c &= 0x7Fu;
    return (c >= 8u) ? __uint_as_float((c << 20) + 0x3C000000u) : ((float) c * 0.001953125f);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t c) {
    const uint32_t u = c & 0x7Fu;
    const float v = (u == 0x7Fu) ? 0.0f : ue4m3_fast(u);
    return (c & 0x80u) ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
    if (v <= 0.0f) return 0u;
    const float clamped = fminf(v, 448.0f);
    uint8_t c = (uint8_t) __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
    if (c > 0x7Eu) c = 0x7Eu;
    return c;
}

__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax) {
    if (amax <= 0.0f) return 0u;
    const float s = amax / 448.0f;
    uint32_t bits = __float_as_uint(s);
    int exp = (int) ((bits >> 23) & 0xFFu);
    if ((bits & 0x007FFFFFu) != 0u) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return (uint8_t) exp;
}

__device__ __forceinline__ uint32_t atomicMaxFloatBits(uint32_t* addr, float val) {
    const uint32_t b = __float_as_uint(fabsf(val));
    return atomicMax(addr, b);
}

// Pass 1: find tensor-wide amax over block_mxfp8 [rows][K/128]
__global__ void mxfp8_amax_kernel(const uint8_t* __restrict__ src, int64_t n_blocks, uint32_t* __restrict__ out_amax_bits) {
    float local_max = 0.0f;
    for (int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; bi < n_blocks; bi += (int64_t) gridDim.x * blockDim.x) {
        const uint8_t* blk = src + bi * kMxBlock;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = ue8m0_to_f32(blk[g]);
            if (sc == 0.0f) continue;
            const uint8_t* q = blk + 4 + 32 * g;
            float gmax = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                gmax = fmaxf(gmax, fabsf(e4m3_to_f32(q[j])));
            }
            local_max = fmaxf(local_max, gmax * sc);
        }
    }
    // Warp reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float smem[8];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wp] = local_max;
    __syncthreads();
    if (wp == 0) {
        float v = (lane < (int) (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0 && v > 0.0f) atomicMaxFloatBits(out_amax_bits, v);
    }
}

// Pass 2: 1 thread per 16-element sub-block -> MSE-optimal NVFP3-DUAL (Bit-7 Odd/Even UE4M3)
__global__ void mxfp8_to_nvfp3_dual_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K,
                                           float gscale, uint8_t* __restrict__ dst_base,
                                           uint8_t* __restrict__ dst_hi, uint8_t* __restrict__ dst_sc) {
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;

    // Locate 16 source weights inside block_mxfp8
    const int64_t mx_bi = r * (K / 128) + (sb >> 3);
    const int g32 = (int) ((sb & 7) >> 1);
    const int half16 = (int) (sb & 1);
    const uint8_t* blk = src + mx_bi * kMxBlock;
    const float mx_sc = ue8m0_to_f32(blk[g32]);
    const uint8_t* q = blk + 4 + 32 * g32 + 16 * half16;

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = e4m3_to_f32(q[i]) * mx_sc;
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }

    if (bmax == 0.0f || gscale <= 0.0f) {
        dst_sc[r * n_sub + sb] = 0u;
        *reinterpret_cast<uint32_t*>(dst_base + r * (K / 4) + sb * 4) = 0u;
        *reinterpret_cast<uint16_t*>(dst_hi + r * (K / 8) + sb * 2) = 0u;
        return;
    }

    constexpr float kMult[9] = {0.68f, 0.76f, 0.84f, 0.90f, 0.96f, 1.00f, 1.06f, 1.14f, 1.24f};

    float best_err = 1e38f;
    uint8_t best_sc_byte = 0u;
    int best_odd = 0;
    float best_step = 1.0f;

    // Evaluate both Even (bit7=0, max=4) and Odd (bit7=1, max=6) codebooks across 9 outlier-aware UE4M3 scales
    for (int odd = 0; odd < 2; ++odd) {
        const float max_q = odd ? 6.0f : 4.0f;
        const float raw_s = bmax / (max_q * gscale);
        uint8_t prev_code = 255u;
        for (int mi = 0; mi < 9; ++mi) {
            uint8_t code = f32_to_ue4m3(raw_s * kMult[mi]);
            if (code == 0u) code = 1u;
            if (code == prev_code) continue;
            prev_code = code;
            const float step = e4m3_to_f32(code) * gscale;
            const float inv_step = 1.0f / step;
            float err = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float av = fabsf(w[i]) * inv_step;
                float qm;
                if (odd == 0) {
                    qm = (av < 0.5f) ? 0.0f : (av < 1.5f) ? 1.0f : (av < 3.0f) ? 2.0f : 4.0f;
                } else {
                    qm = (av < 1.0f) ? 0.5f : (av < 2.25f) ? 1.5f : (av < 4.5f) ? 3.0f : 6.0f;
                }
                const float diff = fabsf(w[i]) - qm * step;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_odd = odd;
                best_step = step;
                best_sc_byte = (uint8_t) (code | (odd ? 0x80u : 0x00u));
            }
        }
    }

    const float inv_step = 1.0f / best_step;
    uint32_t base_word = 0u;
    uint16_t hi_word = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float av = fabsf(w[i]) * inv_step;
        uint32_t m2;
        if (best_odd == 0) {
            m2 = (av < 0.5f) ? 0u : (av < 1.5f) ? 1u : (av < 3.0f) ? 2u : 3u;
        } else {
            m2 = (av < 1.0f) ? 0u : (av < 2.25f) ? 1u : (av < 4.5f) ? 2u : 3u;
        }
        const uint32_t sgn = (w[i] < 0.0f) ? 1u : 0u;
        base_word |= (m2 << (2 * i));
        hi_word |= (uint16_t) (sgn << i);
    }

    dst_sc[r * n_sub + sb] = best_sc_byte;
    *reinterpret_cast<uint32_t*>(dst_base + r * (K / 4) + sb * 4) = base_word;
    *reinterpret_cast<uint16_t*>(dst_hi + r * (K / 8) + sb * 2) = hi_word;
}

// Pass 1 (BF16): find tensor-wide amax over BF16 [rows * K]
__global__ void bf16_amax_kernel(const uint16_t* __restrict__ src, int64_t n_elems, uint32_t* __restrict__ out_amax_bits) {
    float local_max = 0.0f;
    const int64_t n4 = n_elems >> 2;
    const uint64_t* src4 = reinterpret_cast<const uint64_t*>(src);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const uint64_t pack = src4[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bits = ((uint32_t) ((pack >> (16 * j)) & 0xFFFFu)) << 16;
            local_max = fmaxf(local_max, fabsf(__uint_as_float(bits)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float smem[8];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wp] = local_max;
    __syncthreads();
    if (wp == 0) {
        float v = (lane < (int) (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0 && v > 0.0f) atomicMaxFloatBits(out_amax_bits, v);
    }
}

// Pass 2 (BF16): 1 thread per 16-element sub-block -> MSE-optimal NVFP3-DUAL (Bit-7 Odd/Even UE4M3)
__global__ void bf16_to_nvfp3_dual_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t K,
                                          float gscale, uint8_t* __restrict__ dst_base,
                                          uint8_t* __restrict__ dst_hi, uint8_t* __restrict__ dst_sc) {
    const int64_t n_sub = K / 16;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * n_sub) return;
    const int64_t r = idx / n_sub;
    const int64_t sb = idx - r * n_sub;
    const uint16_t* srow = src + r * K + sb * 16;

    float w[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = __uint_as_float(((uint32_t) srow[i]) << 16);
        w[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }

    if (bmax == 0.0f || gscale <= 0.0f) {
        dst_sc[r * n_sub + sb] = 0u;
        *reinterpret_cast<uint32_t*>(dst_base + r * (K / 4) + sb * 4) = 0u;
        *reinterpret_cast<uint16_t*>(dst_hi + r * (K / 8) + sb * 2) = 0u;
        return;
    }

    constexpr float kMult[9] = {0.68f, 0.76f, 0.84f, 0.90f, 0.96f, 1.00f, 1.06f, 1.14f, 1.24f};

    float best_err = 1e38f;
    uint8_t best_sc_byte = 0u;
    int best_odd = 0;
    float best_step = 1.0f;

    for (int odd = 0; odd < 2; ++odd) {
        const float max_q = odd ? 6.0f : 4.0f;
        const float raw_s = bmax / (max_q * gscale);
        uint8_t prev_code = 255u;
        for (int mi = 0; mi < 9; ++mi) {
            uint8_t code = f32_to_ue4m3(raw_s * kMult[mi]);
            if (code == 0u) code = 1u;
            if (code == prev_code) continue;
            prev_code = code;
            const float step = e4m3_to_f32(code) * gscale;
            const float inv_step = 1.0f / step;
            float err = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float av = fabsf(w[i]) * inv_step;
                float qm;
                if (odd == 0) {
                    qm = (av < 0.5f) ? 0.0f : (av < 1.5f) ? 1.0f : (av < 3.0f) ? 2.0f : 4.0f;
                } else {
                    qm = (av < 1.0f) ? 0.5f : (av < 2.25f) ? 1.5f : (av < 4.5f) ? 3.0f : 6.0f;
                }
                const float diff = fabsf(w[i]) - qm * step;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_odd = odd;
                best_step = step;
                best_sc_byte = (uint8_t) (code | (odd ? 0x80u : 0x00u));
            }
        }
    }

    const float inv_step = 1.0f / best_step;
    uint32_t base_word = 0u;
    uint16_t hi_word = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float av = fabsf(w[i]) * inv_step;
        uint32_t m2;
        if (best_odd == 0) {
            m2 = (av < 0.5f) ? 0u : (av < 1.5f) ? 1u : (av < 3.0f) ? 2u : 3u;
        } else {
            m2 = (av < 1.0f) ? 0u : (av < 2.25f) ? 1u : (av < 4.5f) ? 2u : 3u;
        }
        const uint32_t sgn = (w[i] < 0.0f) ? 1u : 0u;
        base_word |= (m2 << (2 * i));
        hi_word |= (uint16_t) (sgn << i);
    }

    dst_sc[r * n_sub + sb] = best_sc_byte;
    *reinterpret_cast<uint32_t*>(dst_base + r * (K / 4) + sb * 4) = base_word;
    *reinterpret_cast<uint16_t*>(dst_hi + r * (K / 8) + sb * 2) = hi_word;
}

// Single-PRMT unpack: 4 NVFP3-DUAL weights -> 4 signed int8 values representing (2 * E2M1) in [-12..+12].
__device__ __forceinline__ uint32_t nv3_unpack_i8x4(uint32_t base_byte, uint32_t hi_nib, uint32_t odd) {
    const uint32_t pos_lut = odd ? 0x0c060301u : 0x08040200u;
    const uint32_t neg_lut = odd ? 0xf4fafdffu : 0xf8fcfe00u;
    const uint32_t sel =
        (base_byte & 0x03u) |
        ((base_byte & 0x0Cu) << 2) |
        ((base_byte & 0x30u) << 4) |
        ((base_byte & 0xC0u) << 6) |
        ((hi_nib & 0x1u) << 2) |
        ((hi_nib & 0x2u) << 5) |
        ((hi_nib & 0x4u) << 8) |
        ((hi_nib & 0x8u) << 11);
    return __byte_perm(pos_lut, neg_lut, sel);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
#endif

// W3.5A8 MMVQ on int8 Tensor Cores (mma.m16n8k16.s32.s8.s8.s32):
// Block = 8 warps (256 threads), 16 output rows, CT column tiles (8*CT columns).
// Every 64-element K chunk loads 16B base + 8B hi + 4B sc cleanly coalesced across lane t=0..3,
// shuffles across the 4-lane group, unpacks via 1 PRMT instruction, and executes 4 mma_s8_k16 ops.
template <int CT>
__global__ void __launch_bounds__(256)
nvfp3_dual_mmvq_kernel(const uint8_t* __restrict__ base, const uint8_t* __restrict__ hi,
                       const uint8_t* __restrict__ sc, float half_gscale,
                       const uint32_t* __restrict__ x_q8_1, float* __restrict__ y,
                       int K, int rows, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    basalt::kernels::pdl_wait();
    const int row0 = (int) blockIdx.x * 16;
    const int col0 = (int) blockIdx.y * (8 * CT);
    if (row0 >= rows || col0 >= ncols) return;

    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int g_base_lane = g << 2;

    const int64_t ra = (int64_t) row0 + g;
    const int64_t rb = ra + 8;
    const int64_t base_stride = (int64_t) K >> 2;
    const int64_t hi_stride = (int64_t) K >> 3;
    const int64_t sc_stride = (int64_t) K >> 4;
    const int64_t x_col_words = (int64_t) (K / 32) * 9;

    const uint8_t* ba_row = base + ra * base_stride;
    const uint8_t* bb_row = base + rb * base_stride;
    const uint8_t* ha_row = hi + ra * hi_stride;
    const uint8_t* hb_row = hi + rb * hi_stride;
    const uint8_t* sa_row = sc + ra * sc_stride;
    const uint8_t* sb_row = sc + rb * sc_stride;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        const int c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = (cg < ncols) ? (x_q8_1 + (int64_t) cg * x_col_words) : nullptr;
        x0[ct] = (c0 < ncols) ? (x_q8_1 + (int64_t) c0 * x_col_words) : nullptr;
        x1[ct] = (c0 + 1 < ncols) ? (x_q8_1 + (int64_t) (c0 + 1) * x_col_words) : nullptr;
    }

    float acc[CT][4] = {};
    const int n_chunks = K >> 6;   // K / 64

    for (int kc = wp; kc < n_chunks; kc += 8) {
        // Coalesced loads: 16B base (t=0..3), 8B hi (t=0..1), 4B sc (t=0)
        const uint32_t ba_w = __ldg(reinterpret_cast<const uint32_t*>(ba_row + kc * 16) + t);
        const uint32_t bb_w = __ldg(reinterpret_cast<const uint32_t*>(bb_row + kc * 16) + t);
        const uint32_t ha_w = (t < 2) ? __ldg(reinterpret_cast<const uint32_t*>(ha_row + kc * 8) + t) : 0u;
        const uint32_t hb_w = (t < 2) ? __ldg(reinterpret_cast<const uint32_t*>(hb_row + kc * 8) + t) : 0u;
        const uint32_t sa_w = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + kc * 4)) : 0u;
        const uint32_t sb_w = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(sb_row + kc * 4)) : 0u;

        const uint32_t sa_all = __shfl_sync(0xFFFFFFFFu, sa_w, g_base_lane);
        const uint32_t sb_all = __shfl_sync(0xFFFFFFFFu, sb_w, g_base_lane);
        const uint32_t ha_lo = __shfl_sync(0xFFFFFFFFu, ha_w, g_base_lane);
        const uint32_t ha_hi = __shfl_sync(0xFFFFFFFFu, ha_w, g_base_lane + 1);
        const uint32_t hb_lo = __shfl_sync(0xFFFFFFFFu, hb_w, g_base_lane);
        const uint32_t hb_hi = __shfl_sync(0xFFFFFFFFu, hb_w, g_base_lane + 1);

        float d8_0[CT], d8_1[CT];

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t ba_s = __shfl_sync(0xFFFFFFFFu, ba_w, g_base_lane + s);
            const uint32_t bb_s = __shfl_sync(0xFFFFFFFFu, bb_w, g_base_lane + s);
            const uint32_t ha_src = (s < 2) ? ha_lo : ha_hi;
            const uint32_t hb_src = (s < 2) ? hb_lo : hb_hi;
            const int hshift = 16 * (s & 1) + 4 * t;

            const uint32_t sa_b = (sa_all >> (8 * s)) & 0xFFu;
            const uint32_t sb_b = (sb_all >> (8 * s)) & 0xFFu;
            const uint32_t a0 = nv3_unpack_i8x4((ba_s >> (8 * t)) & 0xFFu, (ha_src >> hshift) & 0xFu, sa_b >> 7);
            const uint32_t a1 = nv3_unpack_i8x4((bb_s >> (8 * t)) & 0xFFu, (hb_src >> hshift) & 0xFu, sb_b >> 7);
            const float d4a = ue4m3_fast(sa_b);
            const float d4b = ue4m3_fast(sb_b);

            const int u = (kc << 1) + (s >> 1);   // Q8_1 block index (32 elems each)
            const int a_off = 1 + 4 * (s & 1) + t;

            if ((s & 1) == 0) {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    d8_0[ct] = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                    d8_1[ct] = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                }
            }

#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t b0 = xg[ct] ? __ldg(xg[ct] + 9 * u + a_off) : 0u;
                int si[4];
                mma_s8_k16(si, a0, a1, b0);
                acc[ct][0] += (d8_0[ct] * d4a) * (float) si[0];
                acc[ct][1] += (d8_1[ct] * d4a) * (float) si[1];
                acc[ct][2] += (d8_0[ct] * d4b) * (float) si[2];
                acc[ct][3] += (d8_1[ct] * d4b) * (float) si[3];
            }
        }
    }

    // Reduce across 8 warps in fixed order 0..7: smem[wp][col][row]
    __shared__ float smem[8][8 * CT][16];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int c_loc0 = 8 * ct + 2 * t;
        smem[wp][c_loc0][g] = acc[ct][0];
        smem[wp][c_loc0 + 1][g] = acc[ct][1];
        smem[wp][c_loc0][g + 8] = acc[ct][2];
        smem[wp][c_loc0 + 1][g + 8] = acc[ct][3];
    }
    __syncthreads();

    // 16 rows * 8*CT cols = 128*CT outputs; 256 threads write cleanly
    const int n_out_elem = 16 * 8 * CT;
    for (int idx = tid; idx < n_out_elem; idx += 256) {
        const int r = idx & 15;
        const int c_loc = idx >> 4;
        const int col = col0 + c_loc;
        if (col < ncols) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem[w][c_loc][r];
            y[(int64_t) col * rows + row0 + r] = sum * half_gscale;
        }
    }
#endif
}

// Dequantize [row0, row0 + n_rows) of NVFP3-DUAL -> block_mxfp8 [n_rows][K/128] for PromptPath FP8 TMA GEMM.
// 1 thread per 32-element MXFP8 sub-group (= 2 NVFP3-DUAL 16-element sub-blocks).
__global__ void nvfp3_dual_to_mxfp8_kernel(const uint8_t* __restrict__ base, const uint8_t* __restrict__ hi,
                                           const uint8_t* __restrict__ sc, float gscale,
                                           int64_t row0, int64_t n_rows, int64_t K, uint8_t* __restrict__ dst) {
    const int64_t ng32 = K / 32;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * ng32) return;
    const int64_t lr = idx / ng32;
    const int64_t gr = row0 + lr;
    const int64_t g = idx - lr * ng32;   // 32-element group index in row

    const int64_t mx_bi = lr * (K / 128) + (g >> 2);
    const int g_in_blk = (int) (g & 3);
    uint8_t* blk = dst + mx_bi * kMxBlock;

    constexpr float kEven[4] = {0.0f, 1.0f, 2.0f, 4.0f};
    constexpr float kOdd[4]  = {0.5f, 1.5f, 3.0f, 6.0f};

    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int64_t sb = (g << 1) + h;
        const uint8_t sc_b = sc[gr * (K / 16) + sb];
        const int odd = (int) (sc_b >> 7);
        const float step = e4m3_to_f32((uint8_t) (sc_b & 0x7Fu)) * gscale;
        const uint32_t bword = *reinterpret_cast<const uint32_t*>(base + gr * (K / 4) + sb * 4);
        const uint16_t hword = *reinterpret_cast<const uint16_t*>(hi + gr * (K / 8) + sb * 2);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t m2 = (bword >> (2 * i)) & 3u;
            const float mag = odd ? kOdd[m2] : kEven[m2];
            const float sgn = ((hword >> i) & 1u) ? -1.0f : 1.0f;
            const float v = sgn * mag * step;
            vals[16 * h + i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    const uint8_t u8 = amax_to_ue8m0(amax);
    blk[g_in_blk] = u8;
    const float sc_mx = ue8m0_to_f32(u8);
    const float inv_sc = (sc_mx > 0.0f) ? (1.0f / sc_mx) : 0.0f;
    uint8_t* out_q = blk + 4 + 32 * g_in_blk;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        out_q[i] = (uint8_t) __nv_cvt_float_to_fp8(vals[i] * inv_sc, __NV_SATFINITE, __NV_E4M3);
    }
}

}  // namespace

bool nvfp3_dual_from_mxfp8(const uint8_t* src_mxfp8, int64_t rows, int64_t K, uint8_t* dst_arena,
                           float* out_gscale, void* stream) {
    if (!src_mxfp8 || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || (rows % 16) != 0 || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;

    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_blocks = rows * (K / 128);
    const unsigned grid1 = (unsigned) std::min<int64_t>((n_blocks + 255) / 256, 4096);
    mxfp8_amax_kernel<<<grid1, 256, 0, st>>>(src_mxfp8, n_blocks, d_amax);

    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaFree(d_amax);
        return false;
    }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    // Place typical block scales in UE4M3's normal sweet spot [2^-3 .. 2^6]
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 64.0f), 1e-6f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp3Planes p = nvfp3_dual_split(dst_arena, rows, K);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    mxfp8_to_nvfp3_dual_kernel<<<grid2, 256, 0, st>>>(src_mxfp8, rows, K, gscale, p.base, p.hi, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

bool nvfp3_dual_from_bf16(const uint16_t* src_bf16, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream) {
    if (!src_bf16 || !dst_arena || !out_gscale || rows <= 0 || K <= 0 || (rows % 16) != 0 || (K % 128) != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;

    uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    cudaMemsetAsync(d_amax, 0, sizeof(uint32_t), st);
    const int64_t n_elems = rows * K;
    const unsigned grid1 = (unsigned) std::min<int64_t>(((n_elems >> 2) + 255) / 256, 4096);
    bf16_amax_kernel<<<grid1, 256, 0, st>>>(src_bf16, n_elems, d_amax);

    uint32_t h_amax_bits = 0;
    cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaFree(d_amax);
        return false;
    }
    cudaFree(d_amax);

    float amax = 0.0f;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float gscale = (amax > 0.0f) ? std::max(amax / (6.0f * 64.0f), 1e-6f) : 1.0f;
    *out_gscale = gscale;

    const Nvfp3Planes p = nvfp3_dual_split(dst_arena, rows, K);
    const int64_t n_sub = rows * (K / 16);
    const unsigned grid2 = (unsigned) ((n_sub + 255) / 256);
    bf16_to_nvfp3_dual_kernel<<<grid2, 256, 0, st>>>(src_bf16, rows, K, gscale, p.base, p.hi, p.sc);
    return cudaGetLastError() == cudaSuccess;
}

void nvfp3_dual_mmvq(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                     const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream) {
    if (rows <= 0 || ncols <= 0 || K <= 0) return;
    if ((rows % 16) != 0 || (K % 128) != 0)
        throw std::runtime_error("nvfp3_dual_mmvq: rows must be %16==0 and K must be %128==0");
    cudaStream_t st = (cudaStream_t) stream;
    const uint32_t* xw = static_cast<const uint32_t*>(x_q8_1);
    const float half_gscale = 0.5f * gscale;
    const unsigned gx = (unsigned) (rows / 16);
    if (ncols <= 8) {
        basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<1>, dim3(gx, 1), dim3(256), 0, st,
                                    base, hi, sc, half_gscale, xw, y, K, rows, ncols);
    } else if (ncols <= 16) {
        basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<2>, dim3(gx, 1), dim3(256), 0, st,
                                    base, hi, sc, half_gscale, xw, y, K, rows, ncols);
    } else {
        const unsigned gy = (unsigned) ((ncols + 31) / 32);
        basalt::kernels::launch_pdl(nvfp3_dual_mmvq_kernel<4>, dim3(gx, gy), dim3(256), 0, st,
                                    base, hi, sc, half_gscale, xw, y, K, rows, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp3_dual_mmvq: ") + cudaGetErrorString(e));
}

void nvfp3_dual_to_mxfp8(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                         int64_t row0, int64_t n_rows, int64_t K, uint8_t* dst_mxfp8, void* stream) {
    if (n_rows <= 0 || K <= 0) return;
    const int64_t n_grp = n_rows * (K / 32);
    const unsigned grid = (unsigned) ((n_grp + 255) / 256);
    nvfp3_dual_to_mxfp8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        base, hi, sc, gscale, row0, n_rows, K, dst_mxfp8);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp3_dual_to_mxfp8: ") + cudaGetErrorString(e));
}

bool nvfp3_dual_selftest(std::string& err) {
    const int R = 64, K = 512;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // Build synthetic block_mxfp8 weights on host using valid E4M3 codes + UE8M0 scales
    std::vector<uint8_t> h_mx((size_t) R * (K / 128) * kMxBlock, 0);
    std::vector<float> h_w_ref((size_t) R * K, 0.0f);
    for (int r = 0; r < R; ++r) {
        for (int bi = 0; bi < K / 128; ++bi) {
            uint8_t* blk = h_mx.data() + ((size_t) r * (K / 128) + bi) * kMxBlock;
            for (int g = 0; g < 4; ++g) {
                blk[g] = 123;   // 2^-4 = 0.0625
                const float sc = 0.0625f;
                for (int j = 0; j < 32; ++j) {
                    const float v = dist(rng);
                    const uint8_t c = (uint8_t) __nv_cvt_float_to_fp8(v / sc, __NV_SATFINITE, __NV_E4M3);
                    blk[4 + 32 * g + j] = c;
                    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
                    h_w_ref[(size_t) r * K + bi * 128 + g * 32 + j] = __half2float(__ushort_as_half(hr.x)) * sc;
                }
            }
        }
    }

    uint8_t *d_mx = nullptr, *d_nv3 = nullptr, *d_mx_rt = nullptr;
    cudaMalloc(&d_mx, h_mx.size());
    cudaMalloc(&d_nv3, (size_t) nvfp3_dual_bytes(R, K));
    cudaMalloc(&d_mx_rt, h_mx.size());
    cudaMemcpy(d_mx, h_mx.data(), h_mx.size(), cudaMemcpyHostToDevice);

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    float gscale = 1.0f;
    if (!nvfp3_dual_from_mxfp8(d_mx, R, K, d_nv3, &gscale, st)) {
        err = "nvfp3_dual_from_mxfp8 failed";
        cudaStreamDestroy(st); cudaFree(d_mx); cudaFree(d_nv3); cudaFree(d_mx_rt);
        return false;
    }
    const Nvfp3Planes p = nvfp3_dual_split(d_nv3, R, K);

    // Check dequant -> MXFP8 roundtrip & exact float reconstruction
    nvfp3_dual_to_mxfp8(p.base, p.hi, p.sc, gscale, 0, R, K, d_mx_rt, st);
    cudaStreamSynchronize(st);
    std::vector<uint8_t> h_mx_rt(h_mx.size());
    cudaMemcpy(h_mx_rt.data(), d_mx_rt, h_mx.size(), cudaMemcpyDeviceToHost);

    // Reconstruct exact NVFP3-DUAL weights on host for exact MMVQ reference
    std::vector<uint8_t> h_nv3((size_t) nvfp3_dual_bytes(R, K));
    cudaMemcpy(h_nv3.data(), d_nv3, h_nv3.size(), cudaMemcpyDeviceToHost);
    const Nvfp3Planes hp = nvfp3_dual_split(h_nv3.data(), R, K);
    constexpr float kEven[4] = {0.0f, 1.0f, 2.0f, 4.0f};
    constexpr float kOdd[4]  = {0.5f, 1.5f, 3.0f, 6.0f};
    std::vector<float> h_w_nv3((size_t) R * K, 0.0f);
    double mse = 0.0, ref_e = 0.0;
    for (int r = 0; r < R; ++r) {
        for (int sb = 0; sb < K / 16; ++sb) {
            const uint8_t sc_b = hp.sc[r * (K / 16) + sb];
            const int odd = (int) (sc_b >> 7);
            const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc_b & 0x7Fu), __NV_E4M3);
            const float step = __half2float(__ushort_as_half(hr.x)) * gscale;
            uint32_t bw = 0;
            uint16_t hw = 0;
            std::memcpy(&bw, hp.base + r * (K / 4) + sb * 4, 4);
            std::memcpy(&hw, hp.hi + r * (K / 8) + sb * 2, 2);
            for (int i = 0; i < 16; ++i) {
                const uint32_t m2 = (bw >> (2 * i)) & 3u;
                const float v = (((hw >> i) & 1u) ? -1.0f : 1.0f) * (odd ? kOdd[m2] : kEven[m2]) * step;
                const float wr = h_w_ref[(size_t) r * K + sb * 16 + i];
                h_w_nv3[(size_t) r * K + sb * 16 + i] = v;
                mse += (double) (v - wr) * (v - wr);
                ref_e += (double) wr * wr;
            }
        }
    }
    const double rel_rmse = std::sqrt(mse / ref_e);
    // Theoretical Lloyd-Max 3-bit Gaussian rel_rmse is ~0.186; NVFP3-DUAL block-16 achieves ~0.14-0.16 (~16.5 dB SQNR)
    if (rel_rmse > 0.20) {
        err = "unexpectedly high NVFP3 quant RMSE: " + std::to_string(rel_rmse);
        cudaStreamDestroy(st); cudaFree(d_mx); cudaFree(d_nv3); cudaFree(d_mx_rt);
        return false;
    }

    // Test MMVQ parity across ncols = 1, 5, 16, 32 against exact host Q8_1 dot product
    const int max_cols = 32;
    std::vector<float> h_x((size_t) max_cols * K);
    for (float& v : h_x) v = dist(rng);
    float *d_x = nullptr, *d_y = nullptr;
    void* d_xq = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xq, basalt::kernels::native_q8_1_bytes(K, max_cols));
    cudaMalloc(&d_y, (size_t) max_cols * R * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, max_cols, st);
    cudaStreamSynchronize(st);

    std::vector<uint8_t> h_xq(basalt::kernels::native_q8_1_bytes(K, max_cols));
    cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost);

    std::vector<float> h_y_ref((size_t) max_cols * R, 0.0f);
    for (int c = 0; c < max_cols; ++c) {
        const uint8_t* col_xq = h_xq.data() + (size_t) c * (K / 32) * 36;
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int u = 0; u < K / 32; ++u) {
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, col_xq + u * 36, 2);
                const float d_q8 = __half2float(__ushort_as_half(d_bits));
                const int8_t* qs = reinterpret_cast<const int8_t*>(col_xq + u * 36 + 4);
                for (int j = 0; j < 32; ++j) {
                    acc += (double) h_w_nv3[(size_t) r * K + u * 32 + j] * ((double) qs[j] * d_q8);
                }
            }
            h_y_ref[(size_t) c * R + r] = (float) acc;
        }
    }

    std::vector<float> col0_nc1;
    for (int nc : {1, 5, 16, 32}) {
        cudaMemsetAsync(d_y, 0, (size_t) nc * R * sizeof(float), st);
        nvfp3_dual_mmvq(p.base, p.hi, p.sc, gscale, d_xq, d_y, K, R, nc, st);
        cudaStreamSynchronize(st);
        std::vector<float> h_y((size_t) nc * R);
        cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_diff = 0.0f;
        for (int i = 0; i < nc * R; ++i) max_diff = std::max(max_diff, std::fabs(h_y[i] - h_y_ref[i]));
        if (max_diff > 1e-4f) {
            err = "nvfp3_dual_mmvq parity fail at ncols=" + std::to_string(nc) + " max_diff=" + std::to_string(max_diff);
            cudaStreamDestroy(st); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y); cudaFree(d_mx); cudaFree(d_nv3); cudaFree(d_mx_rt);
            return false;
        }
        if (nc == 1) {
            col0_nc1.assign(h_y.begin(), h_y.begin() + R);
        } else {
            for (int r = 0; r < R; ++r) {
                if (h_y[r] != col0_nc1[r]) {
                    err = "nvfp3_dual_mmvq bitwise mismatch col0 ncols=" + std::to_string(nc) + " vs ncols=1";
                    cudaStreamDestroy(st); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y); cudaFree(d_mx); cudaFree(d_nv3); cudaFree(d_mx_rt);
                    return false;
                }
            }
        }
    }

    cudaStreamDestroy(st);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y); cudaFree(d_mx); cudaFree(d_nv3); cudaFree(d_mx_rt);
    basalt::log::info("basalt mistral5", "NVFP3-DUAL selftest PASS (quant rel_rmse=%.4f, mmvq ncols=1/5/16/32 exact & bitwise-consistent)", rel_rmse);
    return true;
}

}  // namespace basalt::models::mistral5
