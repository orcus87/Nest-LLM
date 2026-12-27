// src/models/mistral5/kernels/dflash2_kernels.cu - GPU kernels for NemoChonk-Nano-95B-A7B DFlash2 (NVFP3-DUAL).
// Exact TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 contract:
//   - 5 target taps (SDSA layers 5, 21, 39, 57 + final output_norm), E = 3072 -> [5, 3072]
//   - conv_k = 4, conv_group = 16, groups = 192 (causal in-block dynamic depthwise conv, pre + post residual add)
//   - 24 Q / 8 KV, head_dim = 128, rms_eps = 1e-6, NeoX RoPE theta = 10000 on layers 0..3, no_rope + full_attn on layer 4
//   - 100% CUDA-Graph-capturable decode draft pass (anchor & anchor_pos read from device meta buffer)
#include "models/mistral5/dflash2.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(((uint32_t) u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    const __half h = __float2half(f);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

// 1. Window tap scatter: src [rows, E] -> dst_taps [rows, 5, E] at slot s
__global__ void df2_scatter_tap_f32_kernel(const float4* __restrict__ src, int rows, int e4, int slot,
                                           float4* __restrict__ dst) {
    basalt::kernels::pdl_wait();
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int r = (int) blockIdx.y;
    if (c >= e4 || r >= rows) return;
    dst[((size_t) r * 5 + slot) * e4 + c] = src[(size_t) r * e4 + c];
}

// 2. Prompt tap scatter into mapped host BF16 ring [cap, 5, E] for positions >= keep_from
__global__ void df2_scatter_tap_prompt_bf16_kernel(const float4* __restrict__ src, const int32_t* __restrict__ pos_d,
                                                   int rows, int e4, int slot, int64_t keep_from, int cap,
                                                   uint64_t* __restrict__ dst_ring_bf16) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int r = (int) blockIdx.y;
    if (c >= e4 || r >= rows) return;
    const int64_t p = (int64_t) pos_d[r];
    if (p < keep_from) return;
    const int ring_slot = (int) (p & (cap - 1));
    const float4 v = src[(size_t) r * e4 + c];
    const uint64_t pack =
        ((uint64_t) f32_to_bf16(v.x)) |
        ((uint64_t) f32_to_bf16(v.y) << 16) |
        ((uint64_t) f32_to_bf16(v.z) << 32) |
        ((uint64_t) f32_to_bf16(v.w) << 48);
    dst_ring_bf16[((size_t) ring_slot * 5 + slot) * e4 + c] = pack;
}

// 3. Gather consecutive prompt taps [pos0 .. pos0+n-1] from BF16 ring [cap, K] -> FP32 [n, K]
__global__ void df2_gather_prompt_taps_f32_kernel(const uint64_t* __restrict__ src_ring_bf16, int64_t pos0, int n,
                                                  int cap, int k4, float4* __restrict__ dst_f32) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int r = (int) blockIdx.y;
    if (c >= k4 || r >= n) return;
    const int ring_slot = (int) ((pos0 + r) & (cap - 1));
    const uint64_t pack = src_ring_bf16[(size_t) ring_slot * k4 + c];
    dst_f32[(size_t) r * k4 + c] = make_float4(
        bf16_to_f32((uint16_t) (pack & 0xFFFFu)),
        bf16_to_f32((uint16_t) ((pack >> 16) & 0xFFFFu)),
        bf16_to_f32((uint16_t) ((pack >> 32) & 0xFFFFu)),
        bf16_to_f32((uint16_t) ((pack >> 48) & 0xFFFFu)));
}

// 4. Build B-row block input from BF16 embedding table: row 0 = emb[meta_d[0]], rows 1..B-1 = emb[mask_id]
__global__ void df2_build_block_inputs_kernel(const uint16_t* __restrict__ embd, const int32_t* __restrict__ meta_d,
                                              int mask_id, int B, int E, float* __restrict__ x_out) {
    basalt::kernels::pdl_wait();
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int r = (int) blockIdx.y;
    if (c >= E || r >= B) return;
    const int32_t tok = (r == 0) ? meta_d[0] : mask_id;
    x_out[(size_t) r * E + c] = bf16_to_f32(embd[(size_t) tok * E + c]);
}

// 5. Causal 4-tap grouped dynamic conv (side=0: pre-conv write out; side=1: post-conv residual add into out)
// dyn layout: [B, 2, 4, groups], base layout: [2, 4, H], conv_group = H / groups = 16
template <int SIDE>
__global__ void df2_conv4_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                 const float* __restrict__ base, float* __restrict__ out,
                                 int B, int H, int groups) {
    basalt::kernels::pdl_wait();
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int o = (int) blockIdx.y;
    if (c >= H || o >= B) return;
    const int g = c >> 4;   // conv_group = 16
    const int ld_dyn = 8 * groups;
    const float* dyn_o = dyn + (size_t) o * ld_dyn + (SIDE * 4) * groups;
    const float* base_s = base + (size_t) (SIDE * 4) * H;
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (o >= t) {
            const float k = base_s[(size_t) t * H + c] + dyn_o[t * groups + g];
            acc += x[(size_t) (o - t) * H + c] * k;
        }
    }
    if constexpr (SIDE == 0) out[(size_t) o * H + c] = acc;
    else out[(size_t) o * H + c] += acc;
}

// 6. Commit context K/V into ring: RMSNorm(K, k_norm) + optional NeoX RoPE -> FP16 ring[slot] + ring_pos[slot]
// Grid: (n_kv, n), Block: 64 threads (1 thread per NeoX pair (i, i + 64) for hd = 128)
__global__ void df2_kv_commit_kernel(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                     const float* __restrict__ k_norm, float eps, int do_rope, float theta,
                                     int64_t pos0, int n, int n_kv, int cap,
                                     uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                                     int32_t* __restrict__ ring_pos) {
    basalt::kernels::pdl_wait();
    const int h = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int i = (int) threadIdx.x;   // 0..63
    if (h >= n_kv || r >= n || i >= 64) return;

    const int64_t pos = pos0 + r;
    const int slot = (int) (pos & (cap - 1));
    const size_t in_off = ((size_t) r * n_kv + h) * 128;
    const float k0 = k_in[in_off + i];
    const float k1 = k_in[in_off + i + 64];

    // Exact FP32 sum of squares across 128 dims (64 threads -> 2 warps)
    float ss = k0 * k0 + k1 * k1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float warp_ss[2];
    if ((i & 31) == 0) warp_ss[i >> 5] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / 128.0f) + eps);

    float rk0 = k0 * inv_rms * k_norm[i];
    float rk1 = k1 * inv_rms * k_norm[i + 64];
    if (do_rope) {
        const float freq = (float) pos / powf(theta, (float) (2 * i) * (1.0f / 128.0f));
        float s, c;
        __sincosf(freq, &s, &c);
        const float n0 = rk0 * c - rk1 * s;
        const float n1 = rk1 * c + rk0 * s;
        rk0 = n0;
        rk1 = n1;
    }

    const size_t out_off = ((size_t) slot * n_kv + h) * 128;
    k_ring[out_off + i] = f32_to_f16(rk0);
    k_ring[out_off + i + 64] = f32_to_f16(rk1);
    v_ring[out_off + i] = f32_to_f16(v_in[in_off + i]);
    v_ring[out_off + i + 64] = f32_to_f16(v_in[in_off + i + 64]);
    if (ring_pos && h == 0 && i == 0) ring_pos[slot] = (int32_t) pos;
}

// 7. Block Q/K/V prep from fused qkv_in [B, ld_qkv] (row o = [Q(3072) | K(1024) | V(1024)]):
// reads anchor_pos = meta_d[1], RMSNorm Q & K + optional NeoX RoPE -> q_out (FP32), kb/vb (FP16)
// Grid: (n_head + n_kv, B), Block: 64 threads
__global__ void df2_block_qk_prep_kernel(const float* __restrict__ qkv_in, int ld_qkv, const float* __restrict__ q_norm,
                                         const float* __restrict__ k_norm, float eps, int do_rope, float theta,
                                         const int32_t* __restrict__ meta_d, int B, int n_head, int n_kv,
                                         float* __restrict__ q_out, uint16_t* __restrict__ kb_out,
                                         uint16_t* __restrict__ vb_out) {
    basalt::kernels::pdl_wait();
    const int hx = (int) blockIdx.x;
    const int o = (int) blockIdx.y;
    const int i = (int) threadIdx.x;
    if (o >= B || i >= 64) return;

    const int pos = meta_d[1] + o;
    const bool is_q = hx < n_head;
    const int h = is_q ? hx : (hx - n_head);
    const int q_dim = n_head * 128;
    const int kv_dim = n_kv * 128;
    const float* row = qkv_in + (size_t) o * ld_qkv;
    const float* src = is_q ? (row + h * 128) : (row + q_dim + h * 128);
    const float* v_src = row + q_dim + kv_dim + h * 128;
    const float* nrm = is_q ? q_norm : k_norm;

    const float x0 = src[i];
    const float x1 = src[i + 64];
    float ss = x0 * x0 + x1 * x1;
#pragma unroll
    for (int s_off = 16; s_off > 0; s_off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, s_off);
    __shared__ float warp_ss[2];
    if ((i & 31) == 0) warp_ss[i >> 5] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / 128.0f) + eps);

    float y0 = x0 * inv_rms * nrm[i];
    float y1 = x1 * inv_rms * nrm[i + 64];
    if (do_rope) {
        const float freq = (float) pos / powf(theta, (float) (2 * i) * (1.0f / 128.0f));
        float s, c;
        __sincosf(freq, &s, &c);
        const float n0 = y0 * c - y1 * s;
        const float n1 = y1 * c + y0 * s;
        y0 = n0;
        y1 = n1;
    }

    const size_t out_off = ((size_t) o * (is_q ? n_head : n_kv) + h) * 128;
    if (is_q) {
        q_out[out_off + i] = y0;
        q_out[out_off + i + 64] = y1;
    } else {
        kb_out[out_off + i] = f32_to_f16(y0);
        kb_out[out_off + i + 64] = f32_to_f16(y1);
        vb_out[out_off + i] = f32_to_f16(v_src[i]);
        vb_out[out_off + i + 64] = f32_to_f16(v_src[i + 64]);
    }
}

// 8. Fused GQA Flash-style Attention for B=16 block over ring context + 16 bidirectional block keys/values.
// Grid: (B, n_kv) = (16, 8) = 128 CTAs; Block: 128 threads (4 warps x 32 lanes, 4 dims/lane = 128 dims).
// Each CTA handles 1 (query_row o, kv_head kv) -> ALL 3 Q heads sharing kv simultaneously (3x KV reuse!).
__global__ void __launch_bounds__(128)
df2_attn_b16_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_ring,
                    const uint16_t* __restrict__ v_ring, const int32_t* __restrict__ ring_pos,
                    const uint16_t* __restrict__ k_blk, const uint16_t* __restrict__ v_blk,
                    const int32_t* __restrict__ meta_d, int B, int n_head, int n_kv,
                    int cap, int window, int full_attn, float* __restrict__ out) {
    basalt::kernels::pdl_wait();
    const int o = (int) blockIdx.x;
    const int kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;
    const int q_base = kv * 3;
    constexpr float kScale = 0.08838834764831844f;   // 1 / sqrt(128)

    // Load 3 Q heads for (o, kv) into registers once
    float q_reg[3][4];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const float4 qv = *reinterpret_cast<const float4*>(q + ((size_t) o * n_head + q_base + g) * 128 + d0);
        q_reg[g][0] = qv.x;
        q_reg[g][1] = qv.y;
        q_reg[g][2] = qv.z;
        q_reg[g][3] = qv.w;
    }

    float m_reg[3] = {-1e30f, -1e30f, -1e30f};
    float l_reg[3] = {0.0f, 0.0f, 0.0f};
    float o_acc[3][4] = {};

    auto attend_one = [&](const uint16_t* kp, const uint16_t* vp) {
        const uint2 kpack = *reinterpret_cast<const uint2*>(kp);
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&kpack.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&kpack.y);
        const float2 kf0 = __half22float2(kh0);
        const float2 kf1 = __half22float2(kh1);

        const uint2 vpack = *reinterpret_cast<const uint2*>(vp);
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vpack.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vpack.y);
        const float2 vf0 = __half22float2(vh0);
        const float2 vf1 = __half22float2(vh1);

#pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = q_reg[g][0] * kf0.x + q_reg[g][1] * kf0.y + q_reg[g][2] * kf1.x + q_reg[g][3] * kf1.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const float sc = dot * kScale;
            const float m_new = fmaxf(m_reg[g], sc);
            const float alpha = __expf(m_reg[g] - m_new);
            const float p = __expf(sc - m_new);
            l_reg[g] = l_reg[g] * alpha + p;
            o_acc[g][0] = o_acc[g][0] * alpha + p * vf0.x;
            o_acc[g][1] = o_acc[g][1] * alpha + p * vf0.y;
            o_acc[g][2] = o_acc[g][2] * alpha + p * vf1.x;
            o_acc[g][3] = o_acc[g][3] * alpha + p * vf1.y;
            m_reg[g] = m_new;
        }
    };

    const int anchor_pos = meta_d[1];
    int lo = anchor_pos - cap;
    if (lo < 0) lo = 0;
    if (!full_attn) {
        const int wlo = (anchor_pos + o) - window + 1;
        if (wlo > lo) lo = wlo;
    }

    const int mask = cap - 1;
    for (int pos = lo + wp; pos < anchor_pos; pos += 4) {
        const int slot = pos & mask;
        if (ring_pos[slot] != pos) continue;
        const size_t off = ((size_t) slot * n_kv + kv) * 128 + d0;
        attend_one(k_ring + off, v_ring + off);
    }

    // Bidirectional in-block attention over all B rows
    for (int b = wp; b < B; b += 4) {
        const size_t off = ((size_t) b * n_kv + kv) * 128 + d0;
        attend_one(k_blk + off, v_blk + off);
    }

    // Merge 4 warps in shared memory
    __shared__ float sm_m[3][4];
    __shared__ float sm_l[3][4];
    __shared__ float sm_o[3][4][128];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (lane == 0) {
            sm_m[g][wp] = m_reg[g];
            sm_l[g][wp] = l_reg[g];
        }
        sm_o[g][wp][d0 + 0] = o_acc[g][0];
        sm_o[g][wp][d0 + 1] = o_acc[g][1];
        sm_o[g][wp][d0 + 2] = o_acc[g][2];
        sm_o[g][wp][d0 + 3] = o_acc[g][3];
    }
    __syncthreads();

    if (wp == 0) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const float m_all = fmaxf(fmaxf(sm_m[g][0], sm_m[g][1]), fmaxf(sm_m[g][2], sm_m[g][3]));
            float l_all = 0.0f;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float lw = sm_l[g][w];
                if (lw > 0.0f) {
                    const float fac = __expf(sm_m[g][w] - m_all);
                    l_all += lw * fac;
                    r0 += sm_o[g][w][d0 + 0] * fac;
                    r1 += sm_o[g][w][d0 + 1] * fac;
                    r2 += sm_o[g][w][d0 + 2] * fac;
                    r3 += sm_o[g][w][d0 + 3] * fac;
                }
            }
            const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float4* dst = reinterpret_cast<float4*>(out + ((size_t) o * n_head + q_base + g) * 128 + d0);
            *dst = make_float4(r0 * inv, r1 * inv, r2 * inv, r3 * inv);
        }
    }
}

// 9. Fused SiLU(gate) * up from interleaved fused gu_in [B, 2*ff] (row o = [gate(ff) | up(ff)]) -> Q8_1 blocks
__global__ void df2_swiglu_gu_q8_1_kernel(const float* __restrict__ gu_in, int ff, int B,
                                          uint8_t* __restrict__ dst_q8_1) {
    basalt::kernels::pdl_wait();
    const int64_t bi = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t blocks_per_row = ff / 32;
    if (bi >= (int64_t) B * blocks_per_row) return;
    const int lane = threadIdx.x & 31;
    const int o = (int) (bi / blocks_per_row);
    const int c = (int) ((bi - (int64_t) o * blocks_per_row) * 32 + lane);
    const float* row = gu_in + (size_t) o * (2 * ff);

    const float g = row[c];
    const float u = row[ff + c];
    const float val = (g / (1.0f + __expf(-g))) * u;

    float amax = fabsf(val);
    float sum = val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }

    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * inv_d);
    const int8_t qs = (int8_t) (q > 127 ? 127 : (q < -127 ? -127 : q));

    uint8_t* blk = dst_q8_1 + bi * 36;
    if (lane == 0) {
        const __half2 ds = __floats2half2_rn(d, sum);
        *reinterpret_cast<__half2*>(blk) = ds;
    }
    reinterpret_cast<int8_t*>(blk + 4)[lane] = qs;
}

// 10. Clear ring_pos entries >= trim_pos (set to -1)
__global__ void df2_trim_ring_pos_kernel(int32_t* __restrict__ ring_pos, int cap, int32_t trim_pos) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < cap && ring_pos[i] >= trim_pos) ring_pos[i] = -1;
}

void check_df2_err(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void df2_scatter_tap_f32(const float* src, int rows, int E, int slot, float* dst_taps, void* stream) {
    if (rows <= 0) return;
    const int e4 = E / 4;
    const dim3 grid((unsigned) ((e4 + 127) / 128), (unsigned) rows);
    basalt::kernels::launch_pdl(df2_scatter_tap_f32_kernel, grid, dim3(128), 0, (cudaStream_t) stream,
                                reinterpret_cast<const float4*>(src), rows, e4, slot,
                                reinterpret_cast<float4*>(dst_taps));
    check_df2_err("df2_scatter_tap_f32");
}

void df2_scatter_tap_prompt_bf16(const float* src, const int32_t* pos_d, int rows, int E, int slot,
                                 int64_t keep_from, int cap, uint16_t* dst_ring_bf16, void* stream) {
    if (rows <= 0) return;
    const int e4 = E / 4;
    const dim3 grid((unsigned) ((e4 + 127) / 128), (unsigned) rows);
    df2_scatter_tap_prompt_bf16_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src), pos_d, rows, e4, slot, keep_from, cap,
        reinterpret_cast<uint64_t*>(dst_ring_bf16));
    check_df2_err("df2_scatter_tap_prompt_bf16");
}

void df2_gather_prompt_taps_f32(const uint16_t* src_ring_bf16, int64_t pos0, int n, int cap, int K,
                                float* dst_f32, void* stream) {
    if (n <= 0) return;
    const int k4 = K / 4;
    const dim3 grid((unsigned) ((k4 + 127) / 128), (unsigned) n);
    df2_gather_prompt_taps_f32_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint64_t*>(src_ring_bf16), pos0, n, cap, k4,
        reinterpret_cast<float4*>(dst_f32));
    check_df2_err("df2_gather_prompt_taps_f32");
}

void df2_build_block_inputs(const uint16_t* embd_dev, const int32_t* meta_d, int mask_id, int B, int E,
                            float* x_out, void* stream) {
    const dim3 grid((unsigned) ((E + 127) / 128), (unsigned) B);
    basalt::kernels::launch_pdl(df2_build_block_inputs_kernel, grid, dim3(128), 0, (cudaStream_t) stream,
                                embd_dev, meta_d, mask_id, B, E, x_out);
    check_df2_err("df2_build_block_inputs");
}

void df2_conv4_pre(const float* x, const float* dyn, const float* base, float* out, int B, int H, int groups,
                   void* stream) {
    const dim3 grid((unsigned) ((H + 127) / 128), (unsigned) B);
    basalt::kernels::launch_pdl(df2_conv4_kernel<0>, grid, dim3(128), 0, (cudaStream_t) stream,
                                x, dyn, base, out, B, H, groups);
    check_df2_err("df2_conv4_pre");
}

void df2_conv4_post_add(const float* x, const float* dyn, const float* base, float* h_inout, int B, int H, int groups,
                        void* stream) {
    const dim3 grid((unsigned) ((H + 127) / 128), (unsigned) B);
    basalt::kernels::launch_pdl(df2_conv4_kernel<1>, grid, dim3(128), 0, (cudaStream_t) stream,
                                x, dyn, base, h_inout, B, H, groups);
    check_df2_err("df2_conv4_post_add");
}

void df2_kv_commit(const float* k_in, const float* v_in, const float* k_norm, float eps, bool do_rope, float theta,
                   int64_t pos0, int n, int n_kv, int cap, uint16_t* k_ring, uint16_t* v_ring, int32_t* ring_pos,
                   void* stream) {
    if (n <= 0) return;
    const dim3 grid((unsigned) n_kv, (unsigned) n);
    basalt::kernels::launch_pdl(df2_kv_commit_kernel, grid, dim3(64), 0, (cudaStream_t) stream,
                                k_in, v_in, k_norm, eps, do_rope ? 1 : 0, theta, pos0, n, n_kv, cap,
                                k_ring, v_ring, ring_pos);
    check_df2_err("df2_kv_commit");
}

void df2_block_qk_prep(const float* qkv_in, int ld_qkv, const float* q_norm,
                       const float* k_norm, float eps, bool do_rope, float theta, const int32_t* meta_d, int B,
                       int n_head, int n_kv, float* q_out, uint16_t* kb_out, uint16_t* vb_out, void* stream) {
    const dim3 grid((unsigned) (n_head + n_kv), (unsigned) B);
    basalt::kernels::launch_pdl(df2_block_qk_prep_kernel, grid, dim3(64), 0, (cudaStream_t) stream,
                                qkv_in, ld_qkv, q_norm, k_norm, eps, do_rope ? 1 : 0, theta, meta_d, B,
                                n_head, n_kv, q_out, kb_out, vb_out);
    check_df2_err("df2_block_qk_prep");
}

void df2_attn_b16(const float* q, const uint16_t* k_ring, const uint16_t* v_ring, const int32_t* ring_pos,
                  const uint16_t* k_blk, const uint16_t* v_blk, const int32_t* meta_d, int B, int n_head, int n_kv,
                  int cap, int window, bool full_attn, float* out, void* stream) {
    const dim3 grid((unsigned) B, (unsigned) n_kv);
    basalt::kernels::launch_pdl(df2_attn_b16_kernel, grid, dim3(128), 0, (cudaStream_t) stream,
                                q, k_ring, v_ring, ring_pos, k_blk, v_blk, meta_d, B, n_head, n_kv,
                                cap, window, full_attn ? 1 : 0, out);
    check_df2_err("df2_attn_b16");
}

void df2_swiglu_gu_q8_1(const float* gu_in, int ff, int B, void* dst_q8_1, void* stream) {
    const int64_t n_blocks = (int64_t) B * (ff / 32);
    constexpr int kWarpsPerBlock = 8;
    const unsigned grid = (unsigned) ((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock);
    basalt::kernels::launch_pdl(df2_swiglu_gu_q8_1_kernel, dim3(grid), dim3(kWarpsPerBlock * 32), 0,
                                (cudaStream_t) stream, gu_in, ff, B, static_cast<uint8_t*>(dst_q8_1));
    check_df2_err("df2_swiglu_gu_q8_1");
}

void df2_trim_ring_pos(int32_t* ring_pos, int cap, int32_t trim_pos, void* stream) {
    const unsigned grid = (unsigned) ((cap + 255) / 256);
    df2_trim_ring_pos_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(ring_pos, cap, trim_pos);
    check_df2_err("df2_trim_ring_pos");
}

}  // namespace basalt::models::mistral5
