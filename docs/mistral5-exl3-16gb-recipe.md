# Recipe V3.5: Mistral 5 Nano (95B-A7B) Heretic EXL3 + Blackwell NVFP3-DUAL on a Single 16 GB GPU

**Branch [`mistral5-v011-exl3-nvfp4`](https://github.com/ouroborosofficial/basalt/tree/mistral5-v011-exl3-nvfp4)** rebases our type-166 gateless `relu²` EXL3 expert port and Hadamard NVFP4 KV cache onto **upstream Basalt `v0.11.0+`** (`6a6f26df2`), adds gateless EXL3 scratch sizing (`-41%`) + `moe_sort` `16K` prefill slicing, and introduces **Blackwell `NVFP3-DUAL` (W3.5A8)** load-time compression (`BASALT_MISTRAL5_NVFP3=all`) for the dense MXFP8 trunk and MTP drafter.

Compressing 149 dense MXFP8 matrices from `8.25 bpw` to **`3.5 bpw` `NVFP3-DUAL`** frees **`1.89 GiB` of VRAM** at load time — unlocking **`+812` extra GPU-resident EXL3 target experts (`3,857 -> 4,669` slots, `161/512` per layer, `+5.8 pp` GPU hit rate)** and pushing our **95B-parameter MoE + Pixtral vision + 512K lossless FP8 context** to **218–282 tok/s decode** and **3.5–3.8k tok/s prefill** on a single **16 GB RTX 5080 (PCIe 4.0 x16 riser)** + 64 GB RAM — while passing **10/10 Pillar 3 Code Review**, **10/10 Pillar 4 35K Audit**, **116K Deep Needle**, **Vision**, and **0/5 Heretic Refusals**.

## Numbers first (V1 `v0.9` -> V3 `v0.11+ MXFP8` -> **V3.5 `v0.11+ NVFP3-DUAL`**)

Measured 2026-12-27 on **RTX 5080 16 GB (PCIe 4.0 x16 riser)** + **Ryzen 9 9950X3D (16C/32T AVX-512 VNNI)** + **64 GB DDR5-6000** (`61.6 GiB` usable), Windows 11, single stream (`max-running: 1`), `vision: dynamic`, `spec: 4`, `vram-reserve-mib: 512`, `reasoning_effort: low`. V3.5 clean-build qualification (`8b694103f`) uses interleaved flanking controls (`off_1 -> mtp -> all -> off_2`, 9 decode samples/run).

| Metric | V1 (`v0.9`, 262K nvfp4) | V3 (`v0.11+`, MXFP8 ctrl mean) | **V3.5 (`v0.11+`, `NVFP3-DUAL ALL`)** | Gain vs V3 / vs V1 |
|---|---:|---:|---:|---:|
| **Decode — conversational (`temp=1.0`)** | 144.7 tok/s | 183.9 tok/s *(181.8 / 185.9)* | **218.5 tok/s** *(peaks 224+)* | **+18.8%** / **+51.0%** |
| **Decode — structured JSON / code (`temp=1.0`)** | 176.9 tok/s | 201.2 tok/s *(199.6 / 202.7)* | **251.7 tok/s** *(P3 diffs 239–277)* | **+25.1%** / **+42.3%** |
| **Decode — greedy structured (`temp=0.0`)** | 192.5 tok/s | 235.2 tok/s *(241.9 / 228.4)* | **263.5 tok/s** *(peaks 276–294)* | **+12.0%** / **+36.9%** |
| **Decode — 35K Pillar 4 long-context audit** | N/A | 242.3 tok/s | **281.7 tok/s** (`10/10`) | **+16.3%** |
| **Prompt prefill (11K / 35K / 116K)** | 1,754 tok/s | 3,550 / 3,885 / — | **3,483 / 3,793 / 3,805 tok/s** | `-1.9%` / **+98.6–117% (>2.1×)** |
| **GPU EXL3 expert slots & decode hit rate** | ~3,700 (72.3%) | 3,857 (`133/L`, 72.6%) | **4,669 (`161/L`, 78.4%)** | **+812 slots (+5.8 pp hit)** |
| **Context window & KV precision** | 262,144 (`nvfp4`) | 524,288 (`fp8`, `0.000` KLD) | **524,288 (`fp8`, `0.000` KLD)** | **2× ctx + lossless KV** |
| **Hard quality & deep context** | GSM8K 98.0% | P3 10/10 · P4 10/10 · 449K needle | **P3 10/10 · P4 10/10 · 116K needle FOUND** (`211.2 dec`) | **Zero hard-eval regression** |
| **Vision (`image_url`, 4-quadrant PNG)** | OK (`1.53 s`) | OK (`1.30–1.64 s`) | **OK (`1.50 s`, `254.3 tok/s`)** | Exact 4/4 quadrants |
| **Refusals (5-prompt Heretic suite)** | Base refusals | 0 / 5 (`186–231 tok/s`) | **0 / 5 refusals (`220–274 tok/s`)** | Zero preachiness |
| **Dense weights on GPU / Free VRAM** | 4.28 GiB | 4.28 GiB · `1,052 MiB` free | **2.48 GiB (`-1.89 GiB`) · `1,054 MiB` free** | All savings -> GPU EXL3 slots |

> **Why EXL3 (`41.84 GiB`) + `NVFP3-DUAL` beats native MXFP4 (`55.15 GiB`) on a 64 GB RAM box:** Native MXFP4 requires `46.3 GiB` RAM for experts + `3.11 GiB` staged vision + `1.5–2.0 GiB` embeddings = **`~51 GiB` pinned RAM**, risking SSD spill on a `61.6 GiB` host. EXL3 `3.12 bpw` cuts expert RAM to **`32.90 GiB`**, and `NVFP3-DUAL` shrinks the dense MXFP8 trunk by **`1.89 GiB`**, fitting **`161/512` routed experts/layer (`31.6%`)** directly in 16 GB VRAM while keeping `~15 GiB` of host RAM free.

## Downloads & Pack Setup

1. **Base EXL3 pack (non-abliterated, `42.57 GiB`):**
   [`ouroborosofficial/nemochonk-nano-95b`](https://huggingface.co/ouroborosofficial/nemochonk-nano-95b) — `Mistral-5-Nano-Preview-EXL3.basalt` (`turboderp` `sc_3.12bpw` EXL3 type-166 experts, GSM8K 98.0% validated on the original EXL3 port).
2. **Surgical Heretic abliteration (optional, recommended — saves downloading 55 GiB):**
   [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) only modifies **53 dense write-back matrices** in blocks `11..31`, leaving all `512×28` routed experts, Pixtral vision, embeddings, `lm_head`, and the MTP drafter bit-for-bit untouched.
   [`tools/splice_heretic_exl3.py`](../tools/splice_heretic_exl3.py) fetches *only* the verified `8.899 GiB` `gguf` section from [`L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt`](https://huggingface.co/L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt) via HTTP range requests, verifies SHA-256 and runs a 1,048-tensor diff audit (`995` bit-identical, `53` modified, `0` vision/MTP/head changes), and splices it onto your EXL3 experts in ~5 minutes:

   ```sh
   python tools/splice_heretic_exl3.py \
     --base /path/to/Mistral-5-Nano-Preview-EXL3.basalt \
     --out  /path/to/Mistral-5-Nano-Heretic-EXL3.basalt
   ```

## Build & Serve

Build branch `mistral5-v011-exl3-nvfp4` per [`docs/building.md`](building.md) (Blackwell `sm_120`, CUDA 13.0+, MSVC 2022 / GCC 13+, `uv sync`):

```sh
git clone -b mistral5-v011-exl3-nvfp4 https://github.com/ouroborosofficial/basalt
cd basalt
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset release --target basalt basalt-vision
uv sync
```

Production config (`basalt_config.json`):

```json
{
  "version": 2,
  "models": [
    {
      "model": "/path/to/Mistral-5-Nano-Heretic-EXL3.basalt",
      "alias": "nemochonk-95b-exl3",
      "kv": "fp8",
      "max-context": 524288,
      "vision": "dynamic",
      "max-running": 1,
      "spec": 4,
      "vram-reserve-mib": 512
    }
  ],
  "server": { "port": 8080 }
}
```

```sh
# Recipe V3.5 (recommended — 3.5 bpw NVFP3-DUAL on dense trunk + MTP, +812 GPU EXL3 slots):
BASALT_MISTRAL5_NVFP3=all ./bin/basalt serve --config basalt_config.json

# 100%-target-lossless option (only 5 mtp.* drafter matrices compressed, bit-exact greedy parity):
BASALT_MISTRAL5_NVFP3=mtp ./bin/basalt serve --config basalt_config.json
```

*(Note: on Windows, set `BASALT_MISTRAL5_NVFP3=all` in the launcher environment before invoking `basalt.exe`, and keep the 7 FFmpeg shared DLLs beside `basalt-vision.exe` if you also serve Qwen4 video from the same `bin/` directory; Mistral 5 itself is image-only via Pixtral.)*

## Why `v0.11.0+` + Recipe V3.5 (`NVFP3-DUAL`) Are This Much Faster

1. **Blackwell `NVFP3-DUAL` (W3.5A8) load-time dense compression (`8b694103f`, `BASALT_MISTRAL5_NVFP3=all`):**
   - **Zero-overhead dual codebooks (`3.5 bpw`):** Stores a 2-bit base plane, 1-bit sign plane, and 1-byte `UE4M3` micro-scale per 16 weights whose unused **Bit 7** (sign bit of a non-negative scale) dynamically picks **Even `{0, 1, 2, 4}`** vs **Odd `{0.5, 1.5, 3, 6}`** FP4-E2M1 sub-codebooks via 9-scale MSE optimization at load time (`rel_rmse = 0.1568`, ~16.5 dB SQNR — zero pack rebuild required!).
   - **Single-PRMT int8 Tensor Core MMVQ + 1-op branchless IEEE `UE4M3`:** Unpacks 4 weights in one `__byte_perm` instruction into `mma.sync.aligned.m16n8k16.s32.s8.s8.s32` and decodes `UE4M3` scales via a single branchless bit-shift/add (`(c << 20) + 0x3C000000u`), eliminating constant-cache warp serialization.
   - **Double win on 16 GB:** Shrinks 149 dense MXFP8 matrices (`ffn`, `shexp`, `gdp_in/out`, `attn_qkv/out`, `mtp.*`; leaving `lm_head` & `idx_q` untouched) by **`1.89 GiB`**, which Basalt immediately converts into **`+812` extra GPU EXL3 target expert slots (`3,857 -> 4,669`, `72.6% -> 78.4%` hit rate)** while cutting dense decode bandwidth **`2.36×`**.
   - **Full-speed PromptPath:** Chunked on-the-fly `NVFP3-DUAL -> MXFP8` dequant feeds Blackwell's FP8 TMA prompt GEMMs at `3,483–3,805 tok/s`.
2. **Upstream Basalt `v0.11.0+` one-card leaps:**
   - **AVX-512 VNNI 512-bit EXL3 CPU decode** (`f194be788`) directly accelerates RAM-resident experts on Zen 5 / AVX-512 CPUs.
   - **Blackwell `cp.async.cg` `mul1` band-pair EXL3 kernel + `nb=6` dispatch** (`27812f15e`) matches Mistral 5's `768 -> 4096 -> 768` latent geometry directly (`768 / 128 = 6`).
   - **2-stage output head (`#4079`):** a 240 MiB 2-bit screen cuts `lm_head` bandwidth on single-slot decode (`min_p >= 0.001` with `top_p = 1.0`).
   - **SM120 Tensor Core sparse attention (`#3827`, `sdsa_attend_tc.cuh`)** + TMA dense prompt products + 256B-aligned dense arena.
   - **Single-slot KV-tail lending (`#3741`) & 32-row lookup verify:** KV space above 32K automatically holds extra GPU expert copies until context actually grows past 32K — making **512K lossless `fp8` KV** free during `0–32K` work (`133/512` experts/layer on GPU, weighted up to `182` on early layers and `245` on the MTP drafter).
3. **Gateless EXL3 scratch & `moe_sort` prefill slicing (`f6527a429`):**
   - `native_expert_scratch_bytes` previously allocated `2×` gated buffers for gateless `relu²` experts; fixing it cuts EXL3 scratch by **41%** (`+119 MiB` free VRAM headroom).
   - Replacing `moe_plan` (`kPlanMaxPairs = 4096`, `409`-row slices) in `PromptPath::experts()` with the already-allocated `moe_sort` (`16K`-entry slices, `1,638` rows) unlocks `exl3_mul1_bands_kernel`'s `b1 - b0 == 1` SMEM `W_up` weight reuse across multi-chunk passes and cuts `W_down` VRAM re-reads `4×`, lifting prefill from `1,754` (`v0.9`) → `3,432` (`v0.11` 4K) → **`3,643–3,727 tok/s`** (`+112%`) while keeping `~610 MiB` scratch small enough for 450K+ prompt ingestion.

## Measured A/B Sweep Summary (2026-12-26)

Every knob was swept 1-variable-at-a-time on the same host (`vision: dynamic`, `max-running: 1`, `spec: 4`):

| Config tested | Conv | Struct | Prose | Greedy | Prefill (10.4K) | Free VRAM | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `v0.9` old prod (`mr2, r2048, 262K nvfp4`) | OOM | OOM | OOM | OOM | OOM | — | Old `r2048` exhausted expert-tier VRAM |
| `v0.9` baseline (`mr1, r512, 262K nvfp4`) | 144.7 | 176.9 | 147.5 | 192.5 | 1,754 | 1,953 MiB | Baseline |
| `v0.11+` (`262K nvfp4, r512`, 4K slice) | 183.1 | 214.5 | 178.9 | 221.5 | 3,396 | 841 MiB | Pure engine leap (`+26%` conv, `+94%` pp) |
| `v0.11+` (`512K fp8, r512`, 4K slice) | 180.5 | 206.1 | 179.4 | 226.3 | 3,432 | 920 MiB | **Keep** — 2× ctx free + lossless `fp8` TC attn |
| `v0.11+` (`512K nvfp4, r512`, 4K slice) | 182.6 | 205.1 | 178.5 | 218.3 | 3,388 | 852 MiB | Reject — only +1 expert/layer, `+0.0045` KLD |
| `v0.11+` (`512K fp8, kv-resident=host`) | 174.6 | 204.2 | 175.9 | 182.3 | 3,381 | 700 MiB | Reject — slower conv/greedy |
| `v0.11+` (`512K fp8, r384`) | 189.4 | 193.0 | 179.7 | 218.2 | 3,398 | 863 MiB | Reject — inside noise, less desktop/vision margin |
| `v0.11+` (`512K fp8, pool-workers 12 / 16 / 24`) | 178.7 / 175.6 / 173.2 | 196.9 / 193.9 / 191.9 | 180.7 / 176.5 / 176.5 | 225.3 / 217.1 / 221.5 | ~3,426 | ~1,013 MiB | Reject — auto `15` (`16 - 1`) wins on 9950X3D |
| **`v0.11+` V3 (`512K fp8, r512, moe_sort 16K`)** | **182.5** | **208.0** | **183.6** | **219.9** | **3,643** *(3,727 @ 449K)* | **1,039 MiB** | V3 baseline (MXFP8 trunk, 3,857 GPU slots) |
| `v0.11+` `NVFP3-DUAL` `mtp` *(100% target-lossless)* | 183.5 | 195.9 | — | 235.1 | 3,527 | 1,026 MiB | Bit-exact greedy parity, `+29` slots (-40 MiB), inside noise |
| `v0.11+` `NVFP3-DUAL` external `DFlash2` *(lossless)* | 148.8 | 184.0 | — | 201.2 | 3,565 | ~990 MiB | Reject — 2.6× faster than BF16 DFlash2, but native 1-layer MoE MTP still beats 5-layer dense DFlash2 on 16 GB |
| **`v0.11+` V3.5 (`BASALT_MISTRAL5_NVFP3=all`, 1-op UE4M3)** | **218.5** | **251.7** | **220–274** | **263.5** *(P4 35K: 281.7)* | **3,483** *(3,805 @ 116K)* | **1,054 MiB** | **V3.5 QUALIFIED WINNER** (`4,669` GPU slots, `78.4%` hit, P3 `10/10`, P4 `10/10`, 116K needle, Vision `1.50s`) |

*(Note: `--kv nvfp4` remains supported on this branch for multi-slot / >512K capacity-bound setups where saving ~30% KV footprint matters more than FP8 Tensor Core sparse attention.)*

## Minimum hardware — read before you download 42 GB

| Resource | Reference host | Hard floor | Why |
|---|---:|---:|---|
| **RAM** | 62 GiB | **48 GiB** (`~37.5 GiB` loaded w/ vision) | `32.9 GiB` pinned EXL3 experts + `3.11 GiB` staged vision + `1.5 GiB` embeddings. **Does not fit 32 GB RAM** without SSD spill; use [Qwen4-35B](https://github.com/ouroborosofficial/qwen4-35b-16gb-recipe) on 32 GB machines |
| **VRAM** | 16 GiB (RTX 5080) | **~10–12 GiB** (est.) | `4.28 GiB` dense trunk + `240 MiB` 2-bit head + KV pool; everything remaining (`8.55 GiB` here = `133/512` experts/layer) accelerates decode |
| **CPU** | Ryzen 9 9950X3D | AVX-512 VNNI class | Host pool evaluates cold experts in parallel with GPU (`15` workers auto-selected on 16 cores) |
| **Host link** | PCIe 4.0 x16 (riser) | PCIe 4.0 x16 | Prompt prefill stages off-card experts over PCIe; `~3.7k tok/s` measured even on a Gen 4 riser |

## Honest limitations

- **Prefill ceiling on EXL3:** Prompt ingestion uses the EXL3 trellis-decode grouped kernel (`~3.7k tok/s`), not a dequant-to-FP16 cuBLAS GEMM path. For prefill-heavy multi-agent loops (19k tok/s prefill, 861 tok/s 8-way aggregate, plus video input), see the companion [Qwen4-35B-A3B 16 GB recipe](https://github.com/ouroborosofficial/qwen4-35b-16gb-recipe).
- **Single-stream tuned:** `max-running: 1` maximizes GPU expert slots, activates `#3741` KV-tail lending and 32-row lookup verify, and keeps `1.03 GiB` free VRAM for Windows + dynamic vision (`0.85 GiB` transient). Raise `max-running` (and consider `--kv nvfp4` / lower `max-context`) if you need concurrent slots.
- **Validation scope:** Refusals (`0/5`), math, vision, and 449K needle retrieval were live-verified on the spliced pack; full GSM8K/HumanEval/GPQA sweeps rely on `L3Digital`'s verified Heretic `gguf` (GPQA 90.4%, GSM8K 97.5%, HumanEval 98.2%, MMMU 84.8%) + our prior GSM8K 98.0% EXL3 expert validation and the 1,048-tensor bit-identity audit.
- **Greedy non-determinism:** Adaptive expert placement shifts rounding slightly run-to-run (documented upstream Basalt behavior); use 3× medians for speed/eval comparisons.
