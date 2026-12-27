// src/models/mistral5/dflash2.cpp - NVFP3-DUAL DFlash2 loader, commit, fused QKV/GateUp single-graph drafter,
// and ultra-fast host-RAM CandidateSelector (~0.015 ms on CPU, 0 VRAM, 0 PCIe stalls) for Mistral 5.
#include "models/mistral5/dflash2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/model.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

bool parse_safetensors_header(const std::string& json, std::unordered_map<std::string, StTensor>& out, std::string& err) {
    size_t p = 0;
    const size_t n = json.size();
    auto skip_ws = [&] {
        while (p < n && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
    };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (p >= n || json[p] != '"') return false;
        ++p;
        s.clear();
        while (p < n && json[p] != '"') {
            if (json[p] == '\\' && p + 1 < n) { ++p; s.push_back(json[p++]); }
            else s.push_back(json[p++]);
        }
        if (p >= n) return false;
        ++p;
        return true;
    };
    auto parse_u64 = [&](uint64_t& v) -> bool {
        skip_ws();
        if (p >= n || !std::isdigit((unsigned char) json[p])) return false;
        v = 0;
        while (p < n && std::isdigit((unsigned char) json[p])) v = v * 10 + (uint64_t) (json[p++] - '0');
        return true;
    };
    auto skip_val = [&](auto&& self) -> bool {
        skip_ws();
        if (p >= n) return false;
        if (json[p] == '"') { std::string tmp; return parse_str(tmp); }
        if (json[p] == '{') {
            ++p; skip_ws();
            if (p < n && json[p] == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= n || json[p] != ':') return false;
                ++p;
                if (!self(self)) return false;
                skip_ws();
                if (p < n && json[p] == ',') { ++p; continue; }
                if (p < n && json[p] == '}') { ++p; return true; }
                return false;
            }
        }
        if (json[p] == '[') {
            ++p; skip_ws();
            if (p < n && json[p] == ']') { ++p; return true; }
            for (;;) {
                if (!self(self)) return false;
                skip_ws();
                if (p < n && json[p] == ',') { ++p; continue; }
                if (p < n && json[p] == ']') { ++p; return true; }
                return false;
            }
        }
        while (p < n && json[p] != ',' && json[p] != '}' && json[p] != ']' && !std::isspace((unsigned char) json[p])) ++p;
        return true;
    };

    skip_ws();
    if (p >= n || json[p] != '{') { err = "safetensors header does not start with '{'"; return false; }
    ++p; skip_ws();
    if (p < n && json[p] == '}') return true;
    for (;;) {
        std::string name;
        if (!parse_str(name)) { err = "safetensors: malformed tensor key"; return false; }
        skip_ws();
        if (p >= n || json[p] != ':') { err = "safetensors: expected ':'"; return false; }
        ++p;
        if (name == "__metadata__") {
            if (!skip_val(skip_val)) { err = "safetensors: malformed __metadata__"; return false; }
        } else {
            skip_ws();
            if (p >= n || json[p] != '{') { err = "safetensors: expected object for " + name; return false; }
            ++p;
            StTensor t;
            skip_ws();
            if (p < n && json[p] != '}') {
                for (;;) {
                    std::string field;
                    if (!parse_str(field)) { err = "safetensors: bad field in " + name; return false; }
                    skip_ws();
                    if (p >= n || json[p] != ':') { err = "safetensors: expected ':' in " + name; return false; }
                    ++p;
                    if (field == "dtype") {
                        if (!parse_str(t.dtype)) return false;
                    } else if (field == "shape") {
                        skip_ws();
                        if (p >= n || json[p] != '[') return false;
                        ++p; skip_ws();
                        if (p < n && json[p] != ']') {
                            for (;;) {
                                uint64_t d = 0;
                                if (!parse_u64(d)) return false;
                                t.shape.push_back((int64_t) d);
                                skip_ws();
                                if (p < n && json[p] == ',') { ++p; continue; }
                                if (p < n && json[p] == ']') break;
                                return false;
                            }
                        }
                        if (p >= n || json[p] != ']') return false;
                        ++p;
                    } else if (field == "data_offsets") {
                        skip_ws();
                        if (p >= n || json[p] != '[') return false;
                        ++p;
                        if (!parse_u64(t.off0)) return false;
                        skip_ws();
                        if (p >= n || json[p] != ',') return false;
                        ++p;
                        if (!parse_u64(t.off1)) return false;
                        skip_ws();
                        if (p >= n || json[p] != ']') return false;
                        ++p;
                    } else {
                        if (!skip_val(skip_val)) return false;
                    }
                    skip_ws();
                    if (p < n && json[p] == ',') { ++p; continue; }
                    if (p < n && json[p] == '}') { ++p; break; }
                    return false;
                }
            } else {
                ++p;
            }
            out.emplace(std::move(name), std::move(t));
        }
        skip_ws();
        if (p < n && json[p] == ',') { ++p; continue; }
        if (p < n && json[p] == '}') return true;
        err = "safetensors: unexpected token in header";
        return false;
    }
}

inline float host_bf16_to_f32(uint16_t u) {
    const uint32_t bits = ((uint32_t) u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint64_t align256(uint64_t b) { return (b + 255ull) & ~255ull; }

inline bool env_flag_on(const char* name) {
    const char* e = std::getenv(name);
    return e && (*e == '1' || *e == 't' || *e == 'T' || *e == 'y' || *e == 'Y');
}

inline int head_draft_rows_from_env() {
    static const int cached = []() -> int {
        const char* e = std::getenv("BASALT_MISTRAL5_DFLASH2_HEAD_DRAFTS");
        if (!e || !*e) return Dflash2Drafter::kMaxDrafts;
        const int v = std::atoi(e);
        return std::clamp(v, 1, Dflash2Drafter::kMaxDrafts);
    }();
    return cached;
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    clear_graphs();
    for (void* p : dev_allocs_) cudaFree(p);
    for (void* p : pinned_allocs_) cudaFreeHost(p);
}

void Dflash2Drafter::clear_graphs() {
    draft_graph_ = core::CapturedGraph{};
    draft_warmed_ = false;
    draft_nocapture_ = false;
    graph_logits_ = nullptr;
    graph_lp_ = nullptr;
    graph_vproxy_ = nullptr;
}

void* Dflash2Drafter::dev_alloc(size_t bytes, bool& ok) {
    const size_t n = std::max<size_t>(bytes, 16);
    void* p = core::device_take(dev_allocs_, n, ok);
    if (p) vram_bytes_ += n;
    return p;
}

bool Dflash2Drafter::load(const std::string& safetensors_path, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const int fd = platform::open_fd_utf8(safetensors_path);
    if (fd < 0) {
        err = "dflash2: cannot open " + safetensors_path;
        return false;
    }
    struct FdGuard {
        int fd;
        ~FdGuard() { if (fd >= 0) platform::close_fd(fd); }
    } fd_guard{fd};

    uint64_t hdr_len = 0;
    if (!platform::pread_all(fd, &hdr_len, sizeof(hdr_len), 0) || hdr_len == 0 || hdr_len > (64ull << 20)) {
        err = "dflash2: invalid safetensors header length";
        return false;
    }
    std::string hdr_json((size_t) hdr_len, '\0');
    if (!platform::pread_all(fd, hdr_json.data(), (size_t) hdr_len, 8)) {
        err = "dflash2: failed reading safetensors header";
        return false;
    }
    std::unordered_map<std::string, StTensor> tensors;
    if (!parse_safetensors_header(hdr_json, tensors, err)) return false;
    const uint64_t data_base = 8ull + hdr_len;

    const bool all_bf16 = env_flag_on("BASALT_MISTRAL5_DFLASH2_ALL_BF16");
    const bool keep_conv_bf16 = all_bf16 || dflash2_keep_conv_bf16_from_env();

    if (!nvfp3_dual_selftest(err)) {
        err = "dflash2: NVFP3-DUAL selftest failed: " + err;
        return false;
    }

    auto find_t = [&](const std::string& name, uint64_t expect_bytes) -> const StTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "dflash2: missing tensor " + name; return nullptr; }
        if (it->second.dtype != "BF16") { err = "dflash2: tensor " + name + " is not BF16"; return nullptr; }
        const uint64_t nb = it->second.off1 - it->second.off0;
        if (nb != expect_bytes) {
            err = "dflash2: tensor " + name + " has " + std::to_string(nb) + " bytes, expected " + std::to_string(expect_bytes);
            return nullptr;
        }
        return &it->second;
    };

    const int64_t kQkvDim = kQDim + 2 * kKvDim;   // 5120
    const int64_t kGuDim = 2 * kFF;                // 24576

    uint64_t arena_bytes = 0;
    auto count_mat = [&](int64_t rows, int64_t K, bool as_bf16 = false) {
        arena_bytes += align256(as_bf16 ? (uint64_t) rows * K * 2 : nvfp3_dual_bytes(rows, K));
    };
    count_mat(kE, kTapDim, all_bf16);
    for (int l = 0; l < kLayers; ++l) {
        count_mat(kDynDim, kE, keep_conv_bf16);
        count_mat(kQkvDim, kE, all_bf16);
        count_mat(kE, kQDim, all_bf16);
        count_mat(kDynDim, kE, keep_conv_bf16);
        count_mat(kGuDim, kE, all_bf16);
        count_mat(kE, kFF, all_bf16);
    }

    bool ok = true;
    nv3_arena_ = static_cast<uint8_t*>(dev_alloc(arena_bytes, ok));
    if (!ok) {
        err = "dflash2: out of device memory for weight arena (" + std::to_string(arena_bytes >> 20) + " MiB)";
        return false;
    }
    uint64_t arena_at = 0;

    // Max fused staging matrix is gate_up [24576, 3072] BF16 = 144 MiB
    const size_t max_stage_b = (size_t) std::max<int64_t>(kGuDim * kE, kE * kTapDim) * 2;
    std::vector<uint8_t> h_stage(max_stage_b);
    uint16_t* d_stage = nullptr;
    if (cudaMalloc(&d_stage, max_stage_b) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "dflash2: out of device memory for load staging";
        return false;
    }
    struct StageGuard {
        uint16_t* p;
        ~StageGuard() { if (p) cudaFree(p); }
    } stage_guard{d_stage};

    cudaStream_t load_st = nullptr;
    if (cudaStreamCreateWithFlags(&load_st, cudaStreamNonBlocking) != cudaSuccess) {
        err = "dflash2: cannot create load stream";
        return false;
    }
    struct StreamGuard {
        cudaStream_t s;
        ~StreamGuard() { if (s) cudaStreamDestroy(s); }
    } st_guard{load_st};

    uint64_t raw_bf16_bytes = 0;
    auto quantize_from_host = [&](int64_t rows, int64_t K, Nv3Mat& out, bool as_bf16) -> bool {
        const uint64_t nb_bf16 = (uint64_t) rows * K * 2;
        if (as_bf16) {
            uint8_t* dst = nv3_arena_ + arena_at;
            arena_at += align256(nb_bf16);
            if (cudaMemcpyAsync(dst, h_stage.data(), (size_t) nb_bf16, cudaMemcpyHostToDevice, load_st) != cudaSuccess) {
                err = "dflash2: cudaMemcpy failed";
                return false;
            }
            out = {nullptr, nullptr, nullptr, reinterpret_cast<const uint16_t*>(dst), 1.0f, rows, K};
            return true;
        }
        const uint64_t nb_nv3 = nvfp3_dual_bytes(rows, K);
        uint8_t* dst = nv3_arena_ + arena_at;
        arena_at += align256(nb_nv3);
        if (cudaMemcpyAsync(d_stage, h_stage.data(), (size_t) nb_bf16, cudaMemcpyHostToDevice, load_st) != cudaSuccess) {
            err = "dflash2: cudaMemcpy failed";
            return false;
        }
        float gscale = 1.0f;
        if (!nvfp3_dual_from_bf16(d_stage, rows, K, dst, &gscale, load_st)) {
            err = "dflash2: nvfp3_dual_from_bf16 failed";
            return false;
        }
        const Nvfp3Planes pl = nvfp3_dual_split(dst, rows, K);
        out = {pl.base, pl.hi, pl.sc, nullptr, gscale, rows, K};
        return true;
    };

    auto load_mat = [&](const std::string& name, int64_t rows, int64_t K, Nv3Mat& out, bool as_bf16 = false) -> bool {
        const uint64_t nb_bf16 = (uint64_t) rows * K * 2;
        const StTensor* t = find_t(name, nb_bf16);
        if (!t) return false;
        raw_bf16_bytes += nb_bf16;
        if (!platform::pread_all(fd, h_stage.data(), (size_t) nb_bf16, data_base + t->off0)) {
            err = "dflash2: failed reading " + name;
            return false;
        }
        return quantize_from_host(rows, K, out, as_bf16);
    };

    auto load_concat_mat = [&](const std::vector<std::pair<std::string, int64_t>>& parts, int64_t K, Nv3Mat& out,
                               bool as_bf16) -> bool {
        int64_t total_rows = 0;
        size_t off_h = 0;
        for (const auto& [name, rows] : parts) {
            const uint64_t nb = (uint64_t) rows * K * 2;
            const StTensor* t = find_t(name, nb);
            if (!t) return false;
            raw_bf16_bytes += nb;
            if (!platform::pread_all(fd, h_stage.data() + off_h, (size_t) nb, data_base + t->off0)) {
                err = "dflash2: failed reading " + name;
                return false;
            }
            off_h += (size_t) nb;
            total_rows += rows;
        }
        return quantize_from_host(total_rows, K, out, as_bf16);
    };

    auto slice_mat = [](const Nv3Mat& parent, int64_t row0, int64_t rows) -> Nv3Mat {
        if (parent.bf16) {
            return {nullptr, nullptr, nullptr, parent.bf16 + (size_t) row0 * parent.K, 1.0f, rows, parent.K};
        }
        return {
            parent.base + (size_t) row0 * (parent.K / 4),
            parent.hi + (size_t) row0 * (parent.K / 8),
            parent.sc + (size_t) row0 * (parent.K / 16),
            nullptr,
            parent.gscale,
            rows,
            parent.K,
        };
    };

    auto load_f32_vec = [&](const std::string& name, int64_t elems, const float*& out) -> bool {
        const StTensor* t = find_t(name, (uint64_t) elems * 2);
        if (!t) return false;
        std::vector<uint16_t> raw((size_t) elems);
        if (!platform::pread_all(fd, raw.data(), (size_t) elems * 2, data_base + t->off0)) {
            err = "dflash2: failed reading " + name;
            return false;
        }
        std::vector<float> f32((size_t) elems);
        for (int64_t i = 0; i < elems; ++i) f32[(size_t) i] = host_bf16_to_f32(raw[(size_t) i]);
        float* d = static_cast<float*>(dev_alloc((size_t) elems * 4, ok));
        if (!ok || cudaMemcpyAsync(d, f32.data(), (size_t) elems * 4, cudaMemcpyHostToDevice, load_st) != cudaSuccess) {
            err = "dflash2: out of device memory for " + name;
            return false;
        }
        out = d;
        return true;
    };

    if (!load_mat("fc.weight", kE, kTapDim, fc_, all_bf16) ||
        !load_f32_vec("hidden_norm.weight", kE, hidden_norm_) ||
        !load_f32_vec("norm.weight", kE, norm_))
        return false;

    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& L = layers_[l];
        L.full_attn = (l == 4);
        L.do_rope = (l != 4);
        if (!load_f32_vec(p + "input_layernorm.weight", kE, L.attn_norm) ||
            !load_f32_vec(p + "post_attention_layernorm.weight", kE, L.post_norm) ||
            !load_f32_vec(p + "self_attn.q_norm.weight", kHeadDim, L.q_norm) ||
            !load_f32_vec(p + "self_attn.k_norm.weight", kHeadDim, L.k_norm) ||
            !load_f32_vec(p + "attention_conv.base_kernel", 2LL * kConvK * kE, L.base_a) ||
            !load_f32_vec(p + "mlp_conv.base_kernel", 2LL * kConvK * kE, L.base_f) ||
            !load_mat(p + "attention_conv.kernel_projection.weight", kDynDim, kE, L.conv_a, keep_conv_bf16) ||
            !load_concat_mat({{p + "self_attn.q_proj.weight", kQDim},
                              {p + "self_attn.k_proj.weight", kKvDim},
                              {p + "self_attn.v_proj.weight", kKvDim}}, kE, L.qkv, all_bf16) ||
            !load_mat(p + "self_attn.o_proj.weight", kE, kQDim, L.o, all_bf16) ||
            !load_mat(p + "mlp_conv.kernel_projection.weight", kDynDim, kE, L.conv_f, keep_conv_bf16) ||
            !load_concat_mat({{p + "mlp.gate_proj.weight", kFF},
                              {p + "mlp.up_proj.weight", kFF}}, kE, L.gate_up, all_bf16) ||
            !load_mat(p + "mlp.down_proj.weight", kE, kFF, L.down, all_bf16))
            return false;
        // Zero-copy K & V views inside fused QKV for context commits
        L.k = slice_mat(L.qkv, kQDim, kKvDim);
        L.v = slice_mat(L.qkv, kQDim + kKvDim, kKvDim);
    }

    // candidate_selector.hidden_projection [256, 3072] BF16 on GPU (1.5 MiB)
    {
        const uint64_t nb = (uint64_t) kRank * kE * 2;
        const StTensor* t = find_t("candidate_selector.hidden_projection.weight", nb);
        if (!t) return false;
        if (!platform::pread_all(fd, h_stage.data(), (size_t) nb, data_base + t->off0)) {
            err = "dflash2: failed reading candidate_selector.hidden_projection.weight";
            return false;
        }
        uint16_t* d = static_cast<uint16_t*>(dev_alloc((size_t) nb, ok));
        if (!ok || cudaMemcpyAsync(d, h_stage.data(), (size_t) nb, cudaMemcpyHostToDevice, load_st) != cudaSuccess) {
            err = "dflash2: out of device memory for selector hidden_projection";
            return false;
        }
        sel_h_bf16_ = d;
    }

    if (cudaStreamSynchronize(load_st) != cudaSuccess) {
        err = "dflash2: load stream sync failed";
        return false;
    }
    cudaFree(d_stage);
    stage_guard.p = nullptr;
    std::vector<uint8_t>().swap(h_stage);

    // Load candidate_selector predecessor & successor codebooks in plain fast CPU RAM (256 MiB RAM, 0 VRAM, 0 PCIe stalls!)
    const uint64_t cb_elems = (uint64_t) kVocab * kRank;
    const uint64_t cb_bytes = cb_elems * 2;
    auto load_cpu_cb = [&](const std::string& name, std::vector<uint16_t>& dst) -> bool {
        const StTensor* t = find_t(name, cb_bytes);
        if (!t) return false;
        dst.resize((size_t) cb_elems);
        if (!platform::pread_all(fd, dst.data(), (size_t) cb_bytes, data_base + t->off0)) {
            err = "dflash2: failed reading " + name;
            return false;
        }
        return true;
    };
    if (!load_cpu_cb("candidate_selector.predecessor_codebook", pred_host_) ||
        !load_cpu_cb("candidate_selector.successor_codebook", succ_host_))
        return false;

    // Prompt tap ring in mapped pinned host RAM ([4096, 5, 3072] BF16 = 120 MiB RAM, 0 MiB VRAM!)
    {
        const size_t pt_bytes = (size_t) kCap * kTapDim * sizeof(uint16_t);
        void* h = nullptr;
        void* d = nullptr;
        if (cudaHostAlloc(&h, pt_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
            if (h) cudaFreeHost(h);
            (void) cudaGetLastError();
            err = "dflash2: cannot allocate mapped pinned RAM for prompt taps";
            return false;
        }
        pinned_allocs_.push_back(h);
        prompt_taps_dev_ = static_cast<uint16_t*>(d);
    }

    // Context KV rings on GPU: 5 * 2 * 4096 * 1024 * 2 B = 80 MiB
    {
        const size_t one_ring = (size_t) kCap * kKvDim * sizeof(uint16_t);
        uint8_t* rings_base = static_cast<uint8_t*>(dev_alloc(one_ring * 2 * kLayers, ok));
        if (!ok) {
            err = "dflash2: out of device memory for KV rings (80 MiB)";
            return false;
        }
        cudaMemset(rings_base, 0, one_ring * 2 * kLayers);
        for (int l = 0; l < kLayers; ++l) {
            k_ring_[l] = reinterpret_cast<uint16_t*>(rings_base + (size_t) (2 * l) * one_ring);
            v_ring_[l] = reinterpret_cast<uint16_t*>(rings_base + (size_t) (2 * l + 1) * one_ring);
        }
        ring_pos_ = static_cast<int32_t*>(dev_alloc((size_t) kCap * sizeof(int32_t), ok));
        if (ok) cudaMemset(ring_pos_, 0xFF, (size_t) kCap * sizeof(int32_t));
    }

    // GPU scratch (~14 MiB)
    win_taps_d_ = static_cast<float*>(dev_alloc((size_t) kSoloRows * kTapDim * sizeof(float), ok));
    commit_taps_d_ = static_cast<float*>(dev_alloc((size_t) kCommitChunk * kTapDim * sizeof(float), ok));
    const size_t xq_bytes = std::max(bk::native_q8_1_bytes(kTapDim, kCommitChunk),
                                     bk::native_q8_1_bytes(kFF, kBlock));
    xq_d_ = dev_alloc(xq_bytes, ok);
    ctx_d_ = static_cast<float*>(dev_alloc((size_t) kCommitChunk * kE * sizeof(float), ok));
    ctx_n_d_ = static_cast<float*>(dev_alloc((size_t) kCommitChunk * kE * sizeof(float), ok));
    x_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kE * sizeof(float), ok));
    xn_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kE * sizeof(float), ok));
    conv_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kE * sizeof(float), ok));
    dyn_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kDynDim * sizeof(float), ok));
    qkv_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kQkvDim * sizeof(float), ok));
    qr_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kQDim * sizeof(float), ok));
    k_d_ = static_cast<float*>(dev_alloc((size_t) kCommitChunk * kKvDim * sizeof(float), ok));
    v_d_ = static_cast<float*>(dev_alloc((size_t) kCommitChunk * kKvDim * sizeof(float), ok));
    kb_d_ = static_cast<uint16_t*>(dev_alloc((size_t) kBlock * kKvDim * sizeof(uint16_t), ok));
    vb_d_ = static_cast<uint16_t*>(dev_alloc((size_t) kBlock * kKvDim * sizeof(uint16_t), ok));
    att_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kQDim * sizeof(float), ok));
    tmp_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kE * sizeof(float), ok));
    gu_d_ = static_cast<float*>(dev_alloc((size_t) kBlock * kGuDim * sizeof(float), ok));
    sel_h_out_d_ = static_cast<float*>(dev_alloc((size_t) kMaxDrafts * kRank * sizeof(float), ok));
    lp_out_d_ = static_cast<float*>(dev_alloc((size_t) kMaxDrafts * bk::kLogprobStride * sizeof(float), ok));
    picks_zero_d_ = static_cast<int32_t*>(dev_alloc((size_t) kMaxDrafts * sizeof(int32_t), ok));
    meta_d_ = static_cast<int32_t*>(dev_alloc(2 * sizeof(int32_t), ok));

    if (ok) {
        cudaMemset(picks_zero_d_, 0, (size_t) kMaxDrafts * sizeof(int32_t));
        const size_t h_floats = 4 + (size_t) kMaxDrafts * bk::kLogprobStride + (size_t) kMaxDrafts * kRank;
        void* hm = nullptr;
        if (cudaHostAlloc(&hm, h_floats * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            ok = false;
        } else {
            pinned_allocs_.push_back(hm);
            meta_h_ = static_cast<int32_t*>(hm);
            lp_out_h_ = reinterpret_cast<float*>(meta_h_ + 4);
            sel_h_out_h_ = lp_out_h_ + (size_t) kMaxDrafts * bk::kLogprobStride;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        err = "dflash2: out of device memory allocating scratch buffers";
        return false;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt mistral5",
                      "NVFP3-DUAL DFlash2 loaded in %.0f ms: %.1f MiB weights (from %.1f MiB BF16, %.2fx), "
                      "80.0 MiB KV ring, %.1f MiB total VRAM, 0 MiB codebooks (CPU RAM, head_drafts=%d)%s",
                      ms, (double) arena_bytes / 1048576.0, (double) raw_bf16_bytes / 1048576.0,
                      (double) raw_bf16_bytes / (double) arena_bytes, (double) vram_bytes_ / 1048576.0,
                      head_draft_rows_from_env(),
                      all_bf16 ? " [ALL=BF16]" : (keep_conv_bf16 ? " [conv=BF16]" : ""));
    return true;
}

void Dflash2Drafter::reset(cudaStream_t stream) {
    valid_lo_ = 0;
    valid_hi_ = 0;
    pending_ = 0;
    cudaMemsetAsync(ring_pos_, 0xFF, (size_t) kCap * sizeof(int32_t), stream);
}

void Dflash2Drafter::trim(int64_t pos, cudaStream_t stream) {
    pending_ = 0;
    if (pos <= 0) {
        reset(stream);
        return;
    }
    if (pos < valid_hi_) {
        valid_hi_ = pos;
        if (valid_lo_ > valid_hi_) valid_lo_ = valid_hi_;
        df2_trim_ring_pos(ring_pos_, kCap, (int32_t) pos, stream);
    }
}

void Dflash2Drafter::capture_window_tap(const float* src, int rows, int slot, cudaStream_t stream) {
    df2_scatter_tap_f32(src, rows, kE, slot, win_taps_d_, stream);
}

void Dflash2Drafter::capture_prompt_tap(const float* src, const int32_t* pos_d, int rows, int slot, cudaStream_t stream) {
    df2_scatter_tap_prompt_bf16(src, pos_d, rows, kE, slot, prompt_keep_from_, kCap, prompt_taps_dev_, stream);
}

void Dflash2Drafter::matmul(const Nv3Mat& m, const float* x_f32, void* x_q8, int rows, float* y,
                            cudaStream_t stream) const {
    if (m.bf16) {
        bk::bf16_gemv_fp32_mmvf_multi(x_f32, m.K, m.bf16, y, m.rows, m.K, m.rows, rows, stream);
        return;
    }
    if (x_f32) bk::native_quantize_q8_1(x_f32, x_q8, (int) m.K, rows, stream);
    nvfp3_dual_mmvq(m.base, m.hi, m.sc, m.gscale, x_q8, y, (int) m.K, (int) m.rows, rows, stream);
}

void Dflash2Drafter::commit_taps_chunk(const float* taps_f32, int n, int64_t pos0, cudaStream_t stream) {
    matmul(fc_, taps_f32, xq_d_, n, ctx_d_, stream);
    bk::rms_norm_rows(ctx_d_, hidden_norm_, n, kE, kEps, ctx_n_d_, stream);
    if (!layers_[0].k.bf16) bk::native_quantize_q8_1(ctx_n_d_, xq_d_, kE, n, stream);

    for (int l = 0; l < kLayers; ++l) {
        const Layer& L = layers_[l];
        matmul(L.k, L.k.bf16 ? ctx_n_d_ : nullptr, xq_d_, n, k_d_, stream);
        matmul(L.v, L.v.bf16 ? ctx_n_d_ : nullptr, xq_d_, n, v_d_, stream);
        df2_kv_commit(k_d_, v_d_, L.k_norm, kEps, L.do_rope, kTheta, pos0, n, kKvHeads, kCap,
                      k_ring_[l], v_ring_[l], l == 0 ? ring_pos_ : nullptr, stream);
    }
}

bool Dflash2Drafter::commit_window(int kept, int64_t pos0, cudaStream_t stream, std::string& err) {
    if (kept <= 0) return true;
    try {
        const bk::PdlScope pdl(true, true);
        commit_taps_chunk(win_taps_d_, kept, pos0, stream);
    } catch (const std::exception& e) {
        err = std::string("dflash2 commit_window: ") + e.what();
        return false;
    }
    const int64_t end = pos0 + kept;
    if (valid_hi_ == 0 || pos0 > valid_hi_ || end < valid_lo_) valid_lo_ = pos0;
    else valid_lo_ = std::max(std::min(valid_lo_, pos0), end - kCap);
    valid_hi_ = end;
    return true;
}

bool Dflash2Drafter::commit_prompt_tail(int64_t pos0, int rows, cudaStream_t stream, std::string& err) {
    if (rows <= 0) return true;
    const int64_t end = pos0 + rows;
    const int64_t start = std::max<int64_t>(pos0, end - kCap);
    try {
        for (int64_t p = start; p < end; p += kCommitChunk) {
            const int n = (int) std::min<int64_t>(kCommitChunk, end - p);
            df2_gather_prompt_taps_f32(prompt_taps_dev_, p, n, kCap, kTapDim, commit_taps_d_, stream);
            commit_taps_chunk(commit_taps_d_, n, p, stream);
        }
    } catch (const std::exception& e) {
        err = std::string("dflash2 commit_prompt_tail: ") + e.what();
        return false;
    }
    if (valid_hi_ == 0 || start > valid_hi_ || end < valid_lo_) valid_lo_ = start;
    else valid_lo_ = std::max(std::min(valid_lo_, start), end - kCap);
    valid_hi_ = end;
    return true;
}

void Dflash2Drafter::emit_draft_body(const uint16_t* embd_dev, const Mx8& head, const uint8_t* vproxy,
                                     void* vhead_scr, float* logits_buf, float* lp_buf, cudaStream_t stream) {
    const int n_head_rows = head_draft_rows_from_env();
    const bool exact_head = env_flag_on("BASALT_MISTRAL5_DFLASH2_EXACT_HEAD");
    const bool prof = env_flag_on("BASALT_DF2_PROFILE");
    static int prof_n = 0;
    const bool do_prof = prof && (prof_n < 12);
    cudaEvent_t ev[6] = {};
    if (do_prof) {
        for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], stream);
    }

    const int64_t kQkvDim = kQDim + 2 * kKvDim;
    const bk::PdlScope pdl(true, true);
    df2_build_block_inputs(embd_dev, meta_d_, kMaskId, kBlock, kE, x_d_, stream);
    if (do_prof) cudaEventRecord(ev[1], stream);

    for (int l = 0; l < kLayers; ++l) {
        const Layer& L = layers_[l];
        // Attention sublayer (fused QKV = 1 launch!)
        bk::rms_norm_rows(x_d_, L.attn_norm, kBlock, kE, kEps, xn_d_, stream);
        matmul(L.conv_a, xn_d_, xq_d_, kBlock, dyn_d_, stream);
        df2_conv4_pre(xn_d_, dyn_d_, L.base_a, conv_d_, kBlock, kE, kGroups, stream);

        matmul(L.qkv, conv_d_, xq_d_, kBlock, qkv_d_, stream);
        df2_block_qk_prep(qkv_d_, (int) kQkvDim, L.q_norm, L.k_norm, kEps, L.do_rope, kTheta, meta_d_,
                          kBlock, kHeads, kKvHeads, qr_d_, kb_d_, vb_d_, stream);
        df2_attn_b16(qr_d_, k_ring_[l], v_ring_[l], ring_pos_, kb_d_, vb_d_, meta_d_,
                     kBlock, kHeads, kKvHeads, kCap, kWindow, L.full_attn, att_d_, stream);

        matmul(L.o, att_d_, xq_d_, kBlock, tmp_d_, stream);
        df2_conv4_post_add(tmp_d_, dyn_d_, L.base_a, x_d_, kBlock, kE, kGroups, stream);

        // MLP sublayer (fused Gate+Up = 1 launch!)
        bk::rms_norm_rows(x_d_, L.post_norm, kBlock, kE, kEps, xn_d_, stream);
        matmul(L.conv_f, xn_d_, xq_d_, kBlock, dyn_d_, stream);
        df2_conv4_pre(xn_d_, dyn_d_, L.base_f, conv_d_, kBlock, kE, kGroups, stream);

        matmul(L.gate_up, conv_d_, xq_d_, kBlock, gu_d_, stream);
        if (L.down.bf16) {
            // BF16 diagnostic fallback: reuse xq_d_? No, compute SwiGLU in FP32 inside gu_d_ first half!
            bk::swiglu_scaled(gu_d_, gu_d_ + kFF, nullptr, nullptr, gu_d_, kBlock, kFF, 2 * kFF, stream);
            matmul(L.down, gu_d_, xq_d_, kBlock, tmp_d_, stream);
        } else {
            df2_swiglu_gu_q8_1(gu_d_, kFF, kBlock, xq_d_, stream);
            matmul(L.down, nullptr, xq_d_, kBlock, tmp_d_, stream);
        }
        df2_conv4_post_add(tmp_d_, dyn_d_, L.base_f, x_d_, kBlock, kE, kGroups, stream);
    }
    if (do_prof) cudaEventRecord(ev[2], stream);

    // Final norm on rows 1..n_head_rows
    bk::rms_norm_rows(x_d_ + kE, norm_, n_head_rows, kE, kEps, xn_d_, stream);
    bk::native_quantize_q8_1(xn_d_, xq_d_, kE, n_head_rows, stream);

    if (!exact_head && vproxy && vhead_scr && bk::mx_vhead_supported(kE, (int) head.rows, n_head_rows)) {
        bk::mx_vhead(vproxy, head.w, xq_d_, logits_buf, kE, (int) head.rows, n_head_rows, vhead_scr, stream);
    } else {
        bk::native_mxfp8_mmvq(head.w, xq_d_, logits_buf, kE, (int) head.rows, n_head_rows, stream);
    }
    if (do_prof) cudaEventRecord(ev[3], stream);

    bk::row_logprobs(logits_buf, n_head_rows, (int) head.rows, picks_zero_d_, kTopK, lp_out_d_, lp_buf, stream);
    if (do_prof) cudaEventRecord(ev[4], stream);

    bk::bf16_gemv_fp32_mmvf_multi(xn_d_, kE, sel_h_bf16_, sel_h_out_d_, kRank, kE, kRank, n_head_rows, stream);
    if (do_prof) {
        cudaEventRecord(ev[5], stream);
        cudaEventSynchronize(ev[5]);
        float ms[5] = {};
        for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
        basalt::log::info("basalt df2_prof", "#%d: emb=%.3f ms | 5L=%.3f ms | vhead(%d)=%.3f ms | logp=%.3f ms | sel_h=%.3f ms | GPU_TOT=%.3f ms",
                          prof_n, ms[0], ms[1], n_head_rows, ms[2], ms[3], ms[4], ms[0]+ms[1]+ms[2]+ms[3]+ms[4]);
        for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
        ++prof_n;
    }
}

bool Dflash2Drafter::draft_begin(int32_t anchor, int64_t pos, int n, const uint16_t* embd_dev, const Mx8& head,
                                 const uint8_t* vproxy, void* vhead_scr, float* logits_buf, float* lp_buf,
                                 cudaStream_t stream, std::string& err) {
    pending_ = 0;
    const int n_head_rows = head_draft_rows_from_env();
    n = std::min({n, kMaxDrafts, n_head_rows});
    if (n < 1 || !has_context_up_to(pos)) return true;

    last_anchor_ = anchor;
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    if (cudaMemcpyAsync(meta_d_, meta_h_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "dflash2: failed copying draft metadata";
        return false;
    }

    if (draft_graph_.valid() &&
        (graph_logits_ != logits_buf || graph_lp_ != lp_buf || graph_vproxy_ != vproxy)) {
        clear_graphs();
    }

    const bool prof_env = env_flag_on("BASALT_DF2_PROFILE");
    try {
        if (!prof_env && draft_graph_.valid()) {
            if (!draft_graph_.launch(stream, err)) return false;
        } else if (prof_env || !draft_warmed_ || draft_nocapture_) {
            emit_draft_body(embd_dev, head, vproxy, vhead_scr, logits_buf, lp_buf, stream);
            draft_warmed_ = true;
        } else {
            core::CapturedGraph gr;
            bool ok = gr.begin(stream, err);
            if (ok) {
                emit_draft_body(embd_dev, head, vproxy, vhead_scr, logits_buf, lp_buf, stream);
                ok = gr.end(stream, err, core::CapturedGraph::Priority::Captured) && gr.launch(stream, err);
            }
            if (ok) {
                draft_graph_ = std::move(gr);
                graph_logits_ = logits_buf;
                graph_lp_ = lp_buf;
                graph_vproxy_ = vproxy;
            } else {
                (void) cudaGetLastError();
                err.clear();
                draft_nocapture_ = true;
                basalt::log::warn("basalt mistral5", "dflash2: graph capture fell back to direct launch");
                emit_draft_body(embd_dev, head, vproxy, vhead_scr, logits_buf, lp_buf, stream);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }

    // Copy tiny top-32 logprobs (~3.8 KB) + selector hidden projections (~15 KB) to host for 15-us CPU walk!
    if (cudaMemcpyAsync(lp_out_h_, lp_out_d_, (size_t) n * bk::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(sel_h_out_h_, sel_h_out_d_, (size_t) n * kRank * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "dflash2: failed reading back selector inputs";
        return false;
    }
    pending_ = n;
    return true;
}

bool Dflash2Drafter::draft_end(int32_t* ids, float* conf, int max_n, int& n, cudaStream_t stream, std::string& err) {
    n = 0;
    if (pending_ == 0) return true;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = std::string("dflash2: sync failed: ") + cudaGetErrorString(cudaGetLastError());
        pending_ = 0;
        return false;
    }

    // Exact CandidateSelector walk on host CPU (~0.015 ms in L2/L3 cache, zero PCIe stalls!):
    // gate[r] = pred_cb[prev][r] * h[i][r]; score[k] = unary_lp[i][k] + dot(succ_cb[cand[k]], gate)
    const int lim = std::min(pending_, max_n);
    int32_t prev = last_anchor_;
    float gate[kRank];
    float scores[kTopK];
    int32_t cands[kTopK];

    for (int i = 0; i < lim; ++i) {
        const float* row = lp_out_h_ + (size_t) i * bk::kLogprobStride;
        const float* hi = sel_h_out_h_ + (size_t) i * kRank;
        const bool have_prev = (prev >= 0 && prev < kVocab);
        if (have_prev) {
            const uint16_t* pr = pred_host_.data() + (size_t) prev * kRank;
            for (int r = 0; r < kRank; ++r) gate[r] = host_bf16_to_f32(pr[r]) * hi[r];
        }
        int best = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < kTopK; ++k) {
            int32_t cid = -1;
            std::memcpy(&cid, &row[2 + 2 * k], sizeof(int32_t));
            cands[k] = cid;
            if (cid < 0 || cid >= kVocab) {
                scores[k] = -std::numeric_limits<float>::infinity();
                continue;
            }
            float dot = 0.0f;
            if (have_prev) {
                const uint16_t* sr = succ_host_.data() + (size_t) cid * kRank;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int r = 0; r < kRank; r += 4) {
                    s0 += host_bf16_to_f32(sr[r + 0]) * gate[r + 0];
                    s1 += host_bf16_to_f32(sr[r + 1]) * gate[r + 1];
                    s2 += host_bf16_to_f32(sr[r + 2]) * gate[r + 2];
                    s3 += host_bf16_to_f32(sr[r + 3]) * gate[r + 3];
                }
                dot = (s0 + s1) + (s2 + s3);
            }
            const float sc = row[3 + 2 * k] + dot;
            scores[k] = sc;
            if (best < 0 || sc > best_s) {
                best = k;
                best_s = sc;
            }
        }
        if (best < 0) break;
        float z = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            if (std::isfinite(scores[k])) z += std::exp(scores[k] - best_s);
        }
        const int32_t pick = cands[best];
        ids[n] = pick;
        conf[n] = (z > 0.0f) ? (1.0f / z) : 0.0f;
        ++n;
        prev = pick;
    }
    pending_ = 0;
    return true;
}

}  // namespace basalt::models::mistral5
