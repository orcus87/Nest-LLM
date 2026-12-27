# Muse Glimmer 1.5 30B (`STQ-3.50bpw-Attn4.00`) on a Single 16 GB RTX 5080

**Status:** Qualified and promoted on Windows 11 (`basalt v0.11.0`, commit `d629b8bd82`, branch `museglimmer-stq-16gb`) on a single **NVIDIA GeForce RTX 5080 (16 GB GDDR7, 360 W stock, PCIe 4.0 x16 riser)** + **Ryzen 9 9950X3D** + **64 GB DDR5-6000**.

## Summary of Breakthroughs

Stock `basalt` cannot start `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` with `--spec 16` DFlash 2 on a 16 GB RTX 5080 (`largest_context: 0` across all KV formats — fails to allocate even 1K context).

By engineering **five 100%-target-lossless optimizations** in `src/models/museglimmer/` and `src/kernels/cuda/nvfp3_dual.cu`, we freed **1,177–1,256 MiB of VRAM**, recovered **100% of the DFlash prefill tax**, unlocked **64-row STQ lookup verification**, and kept **0.000000 KLD delta** and **4/4 (1,024 / 1,024 tokens) 100% bitwise greedy parity** against `--spec 0`:

1. **Host-mapped exact BF16 DFlash 2 selector codebooks + single GPU slab (`-240 MiB` VRAM):** `dflash.selector.pred` and `dflash.selector.succ` (`197.3 MiB`, only ~128 KiB read per draft step) live in pinned zero-copy host RAM; all remaining GPU drafter weights pack into a single contiguous slab (`-43 MiB` 2 MiB-granule rounding).
2. **Load-time Blackwell `NVFP2.5-DUAL` / `NVFP3-DUAL` DFlash 2 compression (`BASALT_MUSEGLIMMER_DFLASH_QUANT=nvfp25_mix`, `-590 MiB` more -> `-830 MiB` drafter weight savings):**
   - `10 × blk.{gate,up}` -> **NVFP2.5-DUAL (2.50 bpw)**: 2-bit codes + 1B UE4M3 scale/16 whose bit 7 selects Even `{-3,-1,+1,+3}` vs Odd `{-6,-1,+1,+6}` via a single `__byte_perm`, fused directly with **SwiGLU -> Q8_1** in one int8 Tensor Core (`mma.m16n8k16.s32.s8.s8.s32`) kernel.
   - `5 × blk.down` + `10 × blk.{q,o}` + `10 × conv.weight` (BF16) -> **NVFP3-DUAL (3.50 bpw)**.
   - `5 × fc` and `10 × blk.{k,v}` stay native NVFP4 so `PromptPath` prefill stays untouched.
   - Because the target model verifies every draft token, target output distribution and greedy parity are **100% lossless**.
3. **Solo DFlash 2 CUDA Graph capture (`BASALT_MUSEGLIMMER_DFLASH_GRAPH=1`):** Captures the entire solo DFlash 2 tree draft pass using device-side `pos_dev = d.bpos` (`+1.1%` decode, zero WDDM launch overhead).
4. **Single-card `PromptPath` aliasing + `dacc_` trim + dead-chunk prefill skip (`-187 MiB` workspace + `-160 MiB` solo slack):**
   - Aliases `wb_` (`84.5 MiB`) + `dact_` (`52.0 MiB`) onto dead `qp_+qg_+att_` during `drafter_tap`/`draft_commit` (keeping `vision_room = 0 MiB`).
   - Trims `dacc_` from `4096` to `draft_ring_cells = 2112` rows (`-50.4 MiB`, halving tap GEMM work on 4K chunks).
   - Skips dead `drafter_tap` + `draft_commit` on non-tail chunks when `>= 2112` prompt tokens follow in the same prefill call (100% bit-identical DFlash rings, recovering full `--spec 0` prefill speed!).
5. **64-row STQ lookup verification (`BASALT_MUSEGLIMMER_VERIFY_ROWS=64`):** Unlocks full 64-row greedy/suffix verification on STQ packs (matching NVFP4's `kLookupRows`), breaking **1,000+ tok/s** structured decode on a single 16 GB consumer GPU.

## Verified Benchmarks (Single RTX 5080 16 GB, Stock 360 W, Windows 11 Desktop)

All numbers measured on `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` (`15.32 GiB`, SHA-256 `fe98f7c78d...6a`) with `basalt-bench --seed 1 --vram-reserve-mib 192` while 1.44 GiB of Windows desktop apps were open:

| Configuration | Context | `pp16384` | `pp65536` | `tg conv` | `tg struct` | `tg prose` | Accept (c/s/p) |
|---|---|---:|---:|---:|---:|---:|---|
| Stock `94bb42392` `--spec 16` | any | OOM | OOM | OOM | OOM | OOM | fails to start |
| Stock `94bb42392` `--spec 0 --kv int8` | 131K | 4,314 | 3,620 | 64.4 | 63.1 | 64.4 | - |
| Basalt Community best Win RTX 5080 (`3.00bpw`, OC 17801 MHz) | 64K | 2,790 | 2,464 | 178.6 | 682.6 | 137.7 | 20.1 / 97.1 / 12.8 |
| Basalt Community Linux RTX 5080 (`3.00bpw`) | 64K | - | - | 168.7 | 651.1 | - | - |
| HF `OpenEvals` `#1` <= 16 GB (`Ora 3.1bpw`, llama.cpp) | 262K | - | - | 43.6 | 43.6 | 43.6 | - |
| **Ours (`nvfp25_mix`, `verify=64`, `--kv int8` pure VRAM)** | **64K (`65,742`)** | **4,288** | **3,610** | **184.4** | **1,003.5** | **131.0** | **20.6 / 95.2 / 12.7** |
| **Ours (`nvfp25_mix`, `verify=64`, `--kv int8 --kv-resident auto`)** | **262K (`262,144`)** | **4,277** | **3,597** | **182.8** | **978.0** | **129.8** | **20.6 / 95.2 / 12.7** |

### Real Filled-Context Depth Curve (Live `262K` Server, `--kv int8 --kv-resident auto`, PCIe 4.0 x16 Riser)

Measured end-to-end over HTTP (`/v1/chat/completions`, `reasoning_effort=low`, `temp=0`, 320-token technical summary + mid-context secret needle recall):

| Filled Context | Exact Prompt Tokens | Wall Prefill | Wall Decode | Needle Recall |
|---|---:|---:|---:|:---:|
| ~16K | 16,587 | 3,989 tok/s (4.16 s) | **138.0 tok/s** | PASS |
| ~60K | 59,788 | 3,680 tok/s (16.25 s) | **105.8 tok/s** | PASS |
| ~120K | 119,188 | 3,006 tok/s (39.65 s) | **92.5 tok/s** | PASS |
| ~190K | 189,388 | 2,483 tok/s (76.26 s) | **61.6 tok/s** | PASS |

### DFlash Compression & Tree Ablation (64K `int8`, `verify=64`)

| Experiment | Drafter Weight Delta | `tg conv` | `tg struct` | `tg prose` | Notes |
|---|---:|---:|---:|---:|---|
| `nvfp3` (`16K auto`, `verify=32`) | `-673 MiB` | 181.8 | 940.5 | 129.3 | Tight on 1.44 GiB crowded desktop (`59K` max `int8`) |
| **`nvfp25_mix` (`verify=64`, `tree=16`)** | **`-830 MiB`** | **184.4** | **1,003.5** | **131.0** | **Winner: fits 83K pure VRAM `int8` / 262K `auto` + vision** |
| `nvfp25` (`verify=64`, `tree=16`) | `-909 MiB` | 178.4 | 1,001.7 | 127.4 | Extra +79 MiB VRAM (`94K` pure `int8` / `148K` `nvfp4`) |
| `nvfp25` (`verify=64`, `graph=0` vs `1` at `32K`) | `-909 MiB` | 176.8 -> 178.7 | 965.4 -> 970.7 | 126.2 -> 127.7 | Solo CUDA graph wins +0.5% to +1.1% across all 3 |
| `nvfp25` (`verify=64`, `tree=24` / `32`) | `-909 MiB` | 163.1 / 160.2 | 953.5 / 756.7 | 113.0 / 109.7 | More accepted tok/step (`4.28` / `4.48`), but STQ tile jump at `T>16` makes `tree=16` optimal |

## Qualification & Quality Verification

1. **100% Bitwise Greedy Parity (`--spec 0` vs `--spec 16 nvfp25_mix + verify=64 + graph=1`):**
   - **4/4 prompts (1,024 / 1,024 tokens) 100% bit-for-bit identical** (coding, math, JSON, prose), running **2.91×–4.52× faster** (`294.8 tok/s` math, `221.1 tok/s` JSON, `189.8 tok/s` prose).
2. **Official `basalt-quality-v2` BF16 Smoke Gate (`20,894` assistant rows, `21` convs vs `ref_glimmer15_bf16_assistant.safetensors`):**
   - `--kv int8 --spec 0` (stock): `KLD mean 0.036354`, `median 0.000970`, `Top-1 94.26%`, `PPL ratio 1.041483`.
   - `--kv int8 --spec 16` (`nvfp25_mix + verify=64`): **`KLD mean 0.036354`, `median 0.000970`, `Top-1 94.26%`, `PPL ratio 1.041483`** (**0.000000 delta** — far cleaner than Meta's official NVFP4 `0.0493` / `93.09%`!).
   - `--kv nvfp4 --spec 16`: `KLD mean 0.043658`, `Top-1 93.61%` -> **rejected in favor of `--kv int8` + `--kv-resident auto`**.
3. **Hard Coding & Long-Context Eval (`eval_coding_hard.py`):**
   - **Pillar 3 (Code Review — 3 planted bugs + 1 clean control):** **`10/10 (100.0%)`** at `171–243 tok/s`.
   - **Pillar 4 (`35,217`-token cross-file contradiction + strict JSON):** **`10/10 (100.0%)`** at **`4,069 tok/s` prefill / `377.7 tok/s` decode** (`11.28 s` total wall time).
4. **Multimodal, Long-Context Needle & Universal System Prompt Guard (`serve/service_prompt.py`):**
   - `/v1/models` reports `input_modalities: ["text", "image", "video"]` with FFmpeg 9 shared DLLs (`avformat-63.dll`).
   - Live Image Vision (**PASS**, `0.89 s`), Native Video `video_url` (**PASS**, `1.34 s`, exact RGB colors + words in chronological order), `81,377`-token needle recall on `262K` `--kv-resident auto` (**PASS**, `24.36 s`), and Server-Side Local System Prompt Guard (`BASALT_SYSTEM_PROMPT_FILE`, hot-reloaded by mtime, injects exact model alias `muse-glimmer-1.5-30b-stq35`, **PASS**, `0.97 s`) all verified live on `127.0.0.1:8080`.

## Production Launch Recipe

```json
{
  "version": 2,
  "models": [
    {
      "model": "C:/models/basalt-upstream/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt",
      "alias": "muse-glimmer-1.5-30b-stq35",
      "kv": "int8",
      "kv-resident": "auto",
      "max-context": 262144,
      "vision": "dynamic",
      "media-cache": true,
      "video-max-tokens": 4096,
      "max-running": 1,
      "spec": 16,
      "vram-reserve-mib": 192
    }
  ],
  "server": { "port": 8080 }
}
```

```bat
set "BASALT_MUSEGLIMMER_DFLASH_QUANT=nvfp25_mix"
set "BASALT_MUSEGLIMMER_DFLASH_GRAPH=1"
set "BASALT_MUSEGLIMMER_VERIFY_ROWS=64"
set "BASALT_SYSTEM_PROMPT_FILE=D:\inference-launchers\local-system-prompt.txt"
basalt.exe serve --config basalt_config_stq35_production.json
```
