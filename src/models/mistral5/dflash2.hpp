// src/models/mistral5/dflash2.hpp - NVFP3-DUAL DFlash2 parallel block drafter for Mistral 5 Nano (95B-A7B).
// Compresses the 1.84 GB BF16 TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 safetensors into ~344 MiB VRAM NVFP3-DUAL
// weights + 80 MiB FP16 KV ring + 0 MiB VRAM CandidateSelector codebooks (pinned mapped host RAM), reusing the
// target model's mx_vhead 2-bit verify proxy & session logits/logprobs scratch (zero extra head VRAM!).
#pragma once

#include "basalt/core/graph.hpp"
#include "models/mistral5/kernels/nvfp3_dual.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Mx8;

// Low-level GPU kernels (kernels/dflash2_kernels.cu)
void df2_scatter_tap_f32(const float* src, int rows, int E, int slot, float* dst_taps, void* stream);
void df2_scatter_tap_prompt_bf16(const float* src, const int32_t* pos_d, int rows, int E, int slot,
                                 int64_t keep_from, int cap, uint16_t* dst_ring_bf16, void* stream);
void df2_gather_prompt_taps_f32(const uint16_t* src_ring_bf16, int64_t pos0, int n, int cap, int K,
                                float* dst_f32, void* stream);
void df2_build_block_inputs(const uint16_t* embd_dev, const int32_t* meta_d, int mask_id, int B, int E,
                            float* x_out, void* stream);
void df2_conv4_pre(const float* x, const float* dyn, const float* base, float* out, int B, int H, int groups,
                   void* stream);
void df2_conv4_post_add(const float* x, const float* dyn, const float* base, float* h_inout, int B, int H, int groups,
                        void* stream);
void df2_kv_commit(const float* k_in, const float* v_in, const float* k_norm, float eps, bool do_rope, float theta,
                   int64_t pos0, int n, int n_kv, int cap, uint16_t* k_ring, uint16_t* v_ring, int32_t* ring_pos,
                   void* stream);
void df2_block_qk_prep(const float* qkv_in, int ld_qkv, const float* q_norm,
                       const float* k_norm, float eps, bool do_rope, float theta, const int32_t* meta_d, int B,
                       int n_head, int n_kv, float* q_out, uint16_t* kb_out, uint16_t* vb_out, void* stream);
void df2_attn_b16(const float* q, const uint16_t* k_ring, const uint16_t* v_ring, const int32_t* ring_pos,
                  const uint16_t* k_blk, const uint16_t* v_blk, const int32_t* meta_d, int B, int n_head, int n_kv,
                  int cap, int window, bool full_attn, float* out, void* stream);
void df2_swiglu_gu_q8_1(const float* gu_in, int ff, int B, void* dst_q8_1, void* stream);
void df2_trim_ring_pos(int32_t* ring_pos, int cap, int32_t trim_pos, void* stream);

class Dflash2Drafter {
public:
    static constexpr int kLayers = 5;
    static constexpr int kBlock = 16;
    static constexpr int kMaxDrafts = kBlock - 1;   // 15 parallel drafts per round
    static constexpr int kE = 3072;
    static constexpr int kTapSlots = 5;
    static constexpr int kTapDim = kTapSlots * kE;  // 15360
    static constexpr int kHeads = 24;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kQDim = kHeads * kHeadDim;     // 3072
    static constexpr int kKvDim = kKvHeads * kHeadDim;  // 1024
    static constexpr int kFF = 12288;
    static constexpr int kConvK = 4;
    static constexpr int kConvGroup = 16;
    static constexpr int kGroups = kE / kConvGroup;     // 192
    static constexpr int kDynDim = 2 * kConvK * kGroups; // 1536
    static constexpr int kMaskId = 999;
    static constexpr int kRank = 256;
    static constexpr int kTopK = 32;
    static constexpr int kVocab = 262144;
    static constexpr int kCap = 4096;               // power-of-2 ring matching sliding_window=4096
    static constexpr int kWindow = 4096;
    static constexpr int kCommitChunk = 64;         // prompt commit batch chunk size
    static constexpr float kEps = 1e-6f;
    static constexpr float kTheta = 10000.0f;

    struct Nv3Mat {
        const uint8_t* base = nullptr;
        const uint8_t* hi = nullptr;
        const uint8_t* sc = nullptr;
        const uint16_t* bf16 = nullptr;   // optional BF16 override (BASALT_MISTRAL5_DFLASH2_CONV_BF16=1)
        float gscale = 1.0f;
        int64_t rows = 0;
        int64_t K = 0;
    };

    struct Layer {
        const float* attn_norm = nullptr;
        const float* post_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* base_a = nullptr;   // [2, 4, 3072]
        const float* base_f = nullptr;   // [2, 4, 3072]
        Nv3Mat conv_a, conv_f;
        Nv3Mat qkv;    // fused [q; k; v] = [5120, 3072] (1 launch instead of 3!)
        Nv3Mat k, v;   // context commit projections (views into qkv!)
        Nv3Mat o;
        Nv3Mat gate_up; // fused [gate; up] = [24576, 3072] (1 launch instead of 2!)
        Nv3Mat down;
        bool full_attn = false;
        bool do_rope = true;
    };

    Dflash2Drafter() = default;
    ~Dflash2Drafter();

    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Load & quantize TensorFold DFlash2 safetensors into NVFP3-DUAL VRAM arena + mapped RAM codebooks.
    bool load(const std::string& safetensors_path, std::string& err);

    /// Total GPU VRAM bytes owned by weights + KV ring + scratch (for memory planning & reporting).
    uint64_t vram_bytes() const { return vram_bytes_; }

    /// Reset context ring state at conversation start (pos == 0).
    void reset(cudaStream_t stream);

    /// Trim ring state on rollback / kv_trim.
    void trim(int64_t pos, cudaStream_t stream);

    /// Set minimum prompt position to keep in mapped prompt tap ring before a prompt pass.
    void set_prompt_keep_from(int64_t keep_from) { prompt_keep_from_ = keep_from; }

    /// Capture one target tap slot (0..4) during a solo decode window (rows <= 32, graph-capturable).
    void capture_window_tap(const float* src, int rows, int slot, cudaStream_t stream);

    /// Capture one target tap slot (0..4) during a prompt chunk into pinned mapped BF16 ring.
    void capture_prompt_tap(const float* src, const int32_t* pos_d, int rows, int slot, cudaStream_t stream);

    /// Commit the first `kept` rows of the last decode window (positions [pos0, pos0 + kept)) into KV rings.
    bool commit_window(int kept, int64_t pos0, cudaStream_t stream, std::string& err);

    /// Commit the tail [max(pos0, pos0 + rows - kCap), pos0 + rows) from prompt tap ring into KV rings.
    bool commit_prompt_tail(int64_t pos0, int rows, cudaStream_t stream, std::string& err);

    /// Whether the KV ring has committed context up through `pos - 1` (required to draft at `pos`).
    bool has_context_up_to(int64_t pos) const { return pos >= 1 && valid_hi_ >= pos && valid_lo_ < pos; }

    /// Launch parallel 15-token DFlash2 draft pass (CUDA-Graph-captured after first warmup call).
    /// Reuses target's `head`, `vproxy`, `vhead_scr`, `logits_buf` ([>=15, V]), and `lp_buf` (row_logprobs scratch).
    bool draft_begin(int32_t anchor, int64_t pos, int n, const uint16_t* embd_dev, const Mx8& head,
                     const uint8_t* vproxy, void* vhead_scr, float* logits_buf, float* lp_buf,
                     cudaStream_t stream, std::string& err);

    /// Synchronize and copy drafted tokens + calibrated confidences out.
    bool draft_end(int32_t* ids, float* conf, int max_n, int& n, cudaStream_t stream, std::string& err);

    /// Evict captured draft graph (e.g. if session buffers change).
    void clear_graphs();

private:
    void matmul(const Nv3Mat& m, const float* x_f32, void* x_q8, int rows, float* y, cudaStream_t stream) const;
    void commit_taps_chunk(const float* taps_f32, int n, int64_t pos0, cudaStream_t stream);
    void emit_draft_body(const uint16_t* embd_dev, const Mx8& head, const uint8_t* vproxy, void* vhead_scr,
                         float* logits_buf, float* lp_buf, cudaStream_t stream);
    void* dev_alloc(size_t bytes, bool& ok);

    uint64_t vram_bytes_ = 0;
    std::vector<void*> dev_allocs_;
    std::vector<void*> pinned_allocs_;

    // Weights
    uint8_t* nv3_arena_ = nullptr;
    Nv3Mat fc_;
    const float* hidden_norm_ = nullptr;
    const float* norm_ = nullptr;
    const uint16_t* sel_h_bf16_ = nullptr;      // [256, 3072] BF16 on GPU
    std::vector<uint16_t> pred_host_;           // [262144, 256] BF16 in fast CPU RAM (0 VRAM, 0 PCIe stalls!)
    std::vector<uint16_t> succ_host_;           // [262144, 256] BF16 in fast CPU RAM (0 VRAM, 0 PCIe stalls!)
    Layer layers_[kLayers];

    // Context KV rings (5 x 2 x 4096 x 1024 x 2B = 80 MiB) + ring_pos[4096] (16 KB)
    uint16_t* k_ring_[kLayers] = {};
    uint16_t* v_ring_[kLayers] = {};
    int32_t* ring_pos_ = nullptr;
    int64_t valid_lo_ = 0;
    int64_t valid_hi_ = 0;
    int64_t prompt_keep_from_ = 0;

    // Tap staging: GPU [32, 5, 3072] FP32 for decode windows; mapped host RAM [4096, 5, 3072] BF16 for prompt chunks
    float* win_taps_d_ = nullptr;
    uint16_t* prompt_taps_dev_ = nullptr;       // mapped host pointer (0 VRAM)
    float* commit_taps_d_ = nullptr;            // [kCommitChunk, 15360] FP32 on GPU (3.75 MiB)

    // Scratch buffers (shared between commit chunks <= 64 and B=16 draft pass)
    void* xq_d_ = nullptr;                      // Q8_1 activations (max(64*15360, 16*12288))
    float* ctx_d_ = nullptr;                    // [kCommitChunk, 3072]
    float* ctx_n_d_ = nullptr;                  // [kCommitChunk, 3072]
    float* x_d_ = nullptr;                      // [16, 3072]
    float* xn_d_ = nullptr;                     // [16, 3072]
    float* conv_d_ = nullptr;                   // [16, 3072]
    float* dyn_d_ = nullptr;                    // [16, 1536]
    float* qkv_d_ = nullptr;                    // [16, 5120] fused Q|K|V output
    float* qr_d_ = nullptr;                     // [16, 3072]
    float* k_d_ = nullptr;                      // [kCommitChunk, 1024]
    float* v_d_ = nullptr;                      // [kCommitChunk, 1024]
    uint16_t* kb_d_ = nullptr;                  // [16, 1024] FP16
    uint16_t* vb_d_ = nullptr;                  // [16, 1024] FP16
    float* att_d_ = nullptr;                    // [16, 3072]
    float* tmp_d_ = nullptr;                    // [16, 3072]
    float* gu_d_ = nullptr;                     // [16, 24576] fused Gate|Up output
    float* sel_h_out_d_ = nullptr;              // [15, 256]
    float* lp_out_d_ = nullptr;                 // [15, kLogprobStride]
    int32_t* picks_zero_d_ = nullptr;           // [15] zeroed dummy picks for row_logprobs
    int32_t* meta_d_ = nullptr;                 // [2] = {anchor, anchor_pos}

    // Pinned host staging (~19 KB D2H per draft round -> CPU 9950X3D CandidateSelector in ~0.015 ms!)
    int32_t* meta_h_ = nullptr;                 // [2]
    float* lp_out_h_ = nullptr;                 // [15, kLogprobStride]
    float* sel_h_out_h_ = nullptr;              // [15, 256]
    int32_t last_anchor_ = 0;

    // Captured single-launch draft graph (keyed by logits_buf / lp_buf / vproxy pointer tuple)
    core::CapturedGraph draft_graph_;
    bool draft_warmed_ = false;
    bool draft_nocapture_ = false;
    const void* graph_logits_ = nullptr;
    const void* graph_lp_ = nullptr;
    const void* graph_vproxy_ = nullptr;
    int pending_ = 0;
};

}  // namespace basalt::models::mistral5
