// src/models/mistral5/kernels/nvfp3_dual.hpp - Blackwell NVFP3-DUAL (W3.5A8) dense weight compression for Mistral 5.
// Stores 3.5 bits/weight: 2-bit base plane [rows, K/4], 1-bit sign/hi plane [rows, K/8], and 1-byte UE4M3 micro-scale
// per 16 weights [rows, K/16] whose unused Bit 7 (sign bit of non-negative scale) selects Even {0,1,2,4} vs Odd
// {0.5,1.5,3,6} FP4-E2M1 sub-codebooks with zero extra memory overhead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace basalt::models::mistral5 {

enum class Nvfp3Mode : int {
    Off = 0,
    Ffn = 1,       // blk.*.ffn_up/down + blk.*.shexp_up/down + mtp.shexp_up/down (~1.06 GB -> 0.45 GB)
    FfnGdp = 2,    // Ffn + blk.*.gdp_in/out (~3.09 GB -> 1.31 GB, frees ~1.74 GiB VRAM)
    All = 3,       // FfnGdp + attn_qkv/out + mtp.eh_proj/attn (~3.36 GB -> 1.42 GB, frees ~1.89 GiB VRAM)
    Mtp = 4,       // 100% lossless on target: ONLY mtp.{eh_proj,attn_qkv,attn_out,shexp_up,shexp_down} (~70 -> 30 MiB)
};

/// Reads BASALT_MISTRAL5_NVFP3 env var once ("ffn", "ffn+gdp", "all", "mtp"; default Off). Header-only so CPU tests link cleanly.
inline Nvfp3Mode nvfp3_mode_from_env() noexcept {
    static const Nvfp3Mode cached = []() -> Nvfp3Mode {
        const char* env = std::getenv("BASALT_MISTRAL5_NVFP3");
        if (!env || !*env) return Nvfp3Mode::Off;
        std::string s(env);
        for (char& c : s) {
            if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        }
        if (s == "ffn" || s == "1") return Nvfp3Mode::Ffn;
        if (s == "ffn+gdp" || s == "gdp" || s == "2") return Nvfp3Mode::FfnGdp;
        if (s == "all" || s == "3") return Nvfp3Mode::All;
        if (s == "mtp" || s == "4") return Nvfp3Mode::Mtp;
        return Nvfp3Mode::Off;
    }();
    return cached;
}

/// Whether the active NVFP3 mode quantizes any target-model (`blk.*`) dense matrices used by PromptPath.
inline bool nvfp3_touches_target(Nvfp3Mode mode) noexcept {
    return mode == Nvfp3Mode::Ffn || mode == Nvfp3Mode::FfnGdp || mode == Nvfp3Mode::All;
}

/// Whether a named dense MXFP8 tensor should be quantized to NVFP3-DUAL at load time.
inline bool nvfp3_want_tensor(const std::string& name, Nvfp3Mode mode) noexcept {
    if (mode == Nvfp3Mode::Off) return false;
    if (name == "output" || name.find("idx_q") != std::string::npos) return false;
    auto ends_with = [&](const char* suf) {
        const size_t n = std::strlen(suf);
        return name.size() >= n && name.compare(name.size() - n, n, suf) == 0;
    };
    if (mode == Nvfp3Mode::Mtp) {
        if (name.rfind("mtp.", 0) != 0) return false;
        return ends_with(".eh_proj") || ends_with(".attn_qkv") || ends_with(".attn_out") ||
               ends_with(".shexp_up") || ends_with(".shexp_down");
    }
    const bool is_ffn = ends_with(".ffn_up") || ends_with(".ffn_down") ||
                        ends_with(".shexp_up") || ends_with(".shexp_down");
    if (mode == Nvfp3Mode::Ffn) return is_ffn;
    const bool is_gdp = ends_with(".gdp_in") || ends_with(".gdp_out");
    if (mode == Nvfp3Mode::FfnGdp) return is_ffn || is_gdp;
    const bool is_attn = ends_with(".attn_qkv") || ends_with(".attn_out") || ends_with(".eh_proj");
    return is_ffn || is_gdp || is_attn;
}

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

/// Reads BASALT_MISTRAL5_DFLASH2 env var once (path to DFlash2 model.safetensors; empty = off). Header-only.
inline std::string dflash2_path_from_env() {
    static const std::string cached = []() -> std::string {
        const char* env = std::getenv("BASALT_MISTRAL5_DFLASH2");
        if (!env || !*env) return {};
        return std::string(env);
    }();
    return cached;
}

/// Optional A/B flag: BASALT_MISTRAL5_DFLASH2_CONV_BF16=1 keeps conv kernel_projection in BF16 instead of NVFP3-DUAL.
inline bool dflash2_keep_conv_bf16_from_env() noexcept {
    static const bool cached = []() -> bool {
        const char* env = std::getenv("BASALT_MISTRAL5_DFLASH2_CONV_BF16");
        return env && (*env == '1' || *env == 't' || *env == 'T' || *env == 'y' || *env == 'Y');
    }();
    return cached;
}

/// Quantize a GPU-resident block_mxfp8 [rows, K] matrix into MSE-optimal NVFP3-DUAL planes inside `dst_arena`.
/// Writes the tensor global scale into `*out_gscale` (synchronizes stream).
bool nvfp3_dual_from_mxfp8(const uint8_t* src_mxfp8, int64_t rows, int64_t K, uint8_t* dst_arena,
                           float* out_gscale, void* stream);

/// Quantize a GPU-resident BF16 [rows, K] matrix into MSE-optimal NVFP3-DUAL planes inside `dst_arena`.
/// Writes the tensor global scale into `*out_gscale` (synchronizes stream).
bool nvfp3_dual_from_bf16(const uint16_t* src_bf16, int64_t rows, int64_t K, uint8_t* dst_arena,
                          float* out_gscale, void* stream);

/// Decode / verify W3.5A8 matrix-vector/matrix product on int8 Tensor Cores (mma.m16n8k16.s32.s8.s8.s32):
/// y[col * rows + r] = dot(W_nvfp3[r], x_q8_1[col]) for col in [0, ncols), rows % 16 == 0, K % 128 == 0.
void nvfp3_dual_mmvq(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                     const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream);

/// Dequantize rows [row0, row0 + n_rows) of an NVFP3-DUAL matrix into block_mxfp8 [n_rows, K] for PromptPath FP8 TMA GEMM.
void nvfp3_dual_to_mxfp8(const uint8_t* base, const uint8_t* hi, const uint8_t* sc, float gscale,
                         int64_t row0, int64_t n_rows, int64_t K, uint8_t* dst_mxfp8, void* stream);

/// Self-test verifying bit-exact NVFP3-DUAL quantize -> MMVQ vs float reference & MXFP8 roundtrip on GPU.
bool nvfp3_dual_selftest(std::string& err);

}  // namespace basalt::models::mistral5
