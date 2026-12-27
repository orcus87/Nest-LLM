// src/models/mistral5/kernels/nvfp3_dual.hpp - Mistral 5 NVFP3-DUAL mode selector & shared kernel aliases.
#pragma once

#include "basalt/kernels/nvfp3_dual.hpp"

#include <cstdlib>
#include <cstring>
#include <string>

namespace basalt::models::mistral5 {

using basalt::kernels::Nvfp3Planes;
using basalt::kernels::nvfp3_dual_bytes;
using basalt::kernels::nvfp3_dual_from_bf16;
using basalt::kernels::nvfp3_dual_from_mxfp8;
using basalt::kernels::nvfp3_dual_from_q8_0;
using basalt::kernels::nvfp3_dual_mmvq;
using basalt::kernels::nvfp3_dual_quantize_bf16_to_q8_1;
using basalt::kernels::nvfp3_dual_selftest;
using basalt::kernels::nvfp3_dual_split;
using basalt::kernels::nvfp3_dual_to_mxfp8;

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

}  // namespace basalt::models::mistral5
