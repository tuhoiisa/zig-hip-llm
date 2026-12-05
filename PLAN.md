# Zig + Native HIP (`gfx1200`) LLM Engine — Experiment & Hill-Climb Log

## Targets & Constraints
- **Target Hardware:** AMD Radeon RX 9060 XT 16 GB GDDR6 (`gfx1200`, `HIP_VISIBLE_DEVICES=0`) on Windows 11 WDDM.
- **VRAM Cap:** 15.2 GiB hard ceiling (zero host-RAM spilling).
- **Context:** Up to 262,144 tokens (256K) verified with Needle-in-a-Haystack at 50% (128K) and ~100% (250K+).
- **Quality:** Greedy (`temp=0`) token parity / tight KL-divergence vs `hybrid-engine` (`llama.cpp` fork) reference.
- **Metrics:** `c1` decode tok/s (median of ≥7 runs), prefill tok/s (`pp512`, `pp2048`), VRAM MiB, NIAH pass/fail.

## Experiment Log

| Iter | Description | c1 Decode (tok/s) | pp512 (tok/s) | pp2048 (tok/s) | VRAM (MiB) | Gate | Verdict | Reason |
|---|---|---:|---:|---:|---:|---|---|---|
| 0 | Hardware probe + D2D BW (`283.5 GB/s`) + HSACO Graph Replay test | - | - | - | - | PASS | BASELINE_HW | `zig clang` + `amdhip64_7.dll` + `hipGraphLaunch` verified |
| 1 | Minimal vertical slice (Wave64 scalar GEMV + HIP Graph + FP16 KV 8K) | **33.68** | - | - | 13,050 | PASS | ACCEPT | Coherent output; 37.0% of 91.12 tok/s ceiling. Bottleneck: 55/64 lanes idle in 256-elem block GEMVs (`nb=9`) |
| 2 | 8 threads/block for 256-elem block GEMVs (`Q4_K`, `Q6_K`, `IQ3_S`, `IQ3_XXS`) | **47.22** | - | - | 13,050 | PASS | ACCEPT | +40.2% over Iter 1; identical greedy output. Remaining gap: tail wave idle (`72 % 64 = 8`) & 32-elem block GEMVs |
| 3 | Sub-wave row-parallel GEMV (32–64 rows/WG, 4–8 lanes/row) | 44.61 | - | - | 13,050 | PASS | REJECT | -5.5% vs Iter 2; cutting grid 8x starved CU latency hiding (2.25 WGs/CU vs 18 WGs/CU) |
| 4 | Zero-copy pointer-aliased `buildLayer` (eliminate redundant D2D memcpys) | **47.89** | - | - | 13,050 | PASS | ACCEPT | +1.4% over Iter 2; identical greedy output |
| 5 | Vectorized `uint32_t` + `float4` loads in `Q4_K`, `Q5_0`, `IQ4_NL` GEMVs | **49.10** | - | - | 13,050 | PASS | ACCEPT | +2.5% over Iter 4; `moe_gemv_q5_0` hit 249.5 GB/s (88% BW) |
| 6 | Cache normalized blocks + `mix_attn_fused_f32` (cut ~350 launches/tok) | **51.27** | - | - | 13,050 | PASS | ACCEPT | +4.4% over Iter 5 (56.3% of 91.12 tok/s ceiling) |
| 7 | `Q4_0` KV cache for 262,144 (256K) ctx (FP16 for 40 SWA slots) | **50.82** | - | - | 15,098 | PASS | ACCEPT | Unlocks 256K ctx at 14.74 GiB (< 15.2 GiB cap) with identical greedy output |
| 8 | Fuse residual add into `shortconv_decode_f32` + `d_tau` into `clip_l2_f32` | 50.01 | - | - | 15,098 | PASS | NEUTRAL | Within ±1.5% noise; confirms decode time is inside main GEMV kernels |
| 9 | Wave32 WMMA prefill (`s_wait_dscnt 0` before `s_barrier` on `gfx1200`) + Grouped MoE (`moe_group_experts_prefill` + `moe_grouped_*_prefill`) | 50.82 | 159.40 | 145.73 | 15,184 | PASS (12/12) | ACCEPT | Fixed gfx1200 LDS barrier race; +39.5% pp512 / +35.7% pp2048 vs initial Wave32 (114.24 / 107.42) |
| 10 | Batched `ctrl_prep_prefill_f32` + `loop_control_prefill_f32` + `deinterleave3_prefill_f32` | 50.82 | 212.88 | 189.52 | 15,184 | PASS (12/12) | ACCEPT | Eliminated ~11,776 per-token WDDM dispatches/chunk (+33.6% pp512) |
| 11 | Increase Wave32 prefill `M_chunk` 64 → 128 | 50.82 | 228.13 | 205.54 | 15,207 | PASS (12/12) | ACCEPT | Halved launch count & doubled MoE grouping density (+7.2% pp512, +8.5% pp2048) |
| 12 | Tiled FlashAttention-2 Q4_0 (`attn_rel_prefill_q4_0`: 8 queries × 3 GQA heads, 16-pos KV in 8 KB LDS) + `LDS_BARRIER()` (`s_wait_dscnt 0`) across all kernels | 50.82 | 226.73 | 208.66 | 15,207 | PASS (12/12) | ACCEPT | Eliminated all gfx1200 LDS barrier nondeterminism; 8K NIAH `180.0 -> 193.1 tok/s` (`pass=true`) |
| 13 | Tiled FlashAttention-2 Q4_0 `BK=32` (16 KB LDS) + `dist < n_extent` gating; 128K & 256K NIAH gates | 50.82 | 226.73 | 208.66 | 15,207 | **PASS** (8K, 128K, 256K) | ACCEPT | 8K: `199.4 tok/s`; 128K (50%): `92.5 tok/s`; 256K (~98%): `55.8 tok/s` |
| 14 | DSpark Q4_0/Q8_0 Speculative Decoding (`{5,23,41,48}` visit-input taps, row-wise softmax `dspark_fuse`, `Q8_0` `W_fold`, `shortconv` checkpoints, HIP-Graphed `verify4` + `draft` backbone) | 49.01 (JSON n_max=2) | - | - | 15,448 | **PASS** (`128/128` parity) | ACCEPT | JSON `69.8%` accept (`1.40/2`), `56.7%` (`1.70/3`); Code `50.8%` (`1.02/2`), `40.9%` (`1.23/3`); +378% vs initial `10.26 tok/s` |
| 15 | Wave64 `subwave8`/`subwave4` low-VGPR `gemm_m4_*` + `moe_grouped_m4_*` verify (`w[16]` streaming, zero `w[32]`) + `subwave8` decode GEMVs (`Q4_K`, `Q6_K`, `IQ3_S`, `IQ3_XXS`) | **51.36** (`53.81` JSON `n_max=3`, `48.33` Code `n_max=2`) | 226.73 | 208.66 | 15,098 / 15,448 | **PASS** (`128/128` parity) | ACCEPT | `gemm_m4_q6_k` hit `276.3 GB/s` (97.5% BW); `moe_gemv_iq3_s` hit `308.8 GB/s`; `verify` `46.2 -> 39.3 ms` (`M=4`), `40.5 -> 36.2 ms` (`M=3`); +16.1% Code `n_max=2` |
| 16 | Fused MoE `gate+up+Situ` (`moe_gemv_*_situ`, `moe_grouped_m4_*_situ`) | 44.41 (`49.66` JSON `n_max=2`) | - | - | 15,448 | **PASS** (`128/128` parity) | REJECT | Halved grid parallelism (`1152` vs `2304` rows) and doubled VGPRs (`wg[16]+wu[16]`), regressing `c1` and `verify` |
| 17 | Graph Node Fusion (`ctrl_down_norm_f32`, `loop_control_apply_f32`, `qkv_r_post_f32`, `rmsnorm3_f32`, `shortconv_kv_decode_f32`, `moe_reduce_shortconv_f32` + `*_m4_f32` verify mirrors) | **56.73** (`51.52` Code `n_max=2`, `50.73` Code `n_max=3`) | 226.73 | 208.66 | 15,098 / 15,448 | **PASS** (`128/128` parity) | ACCEPT | Cut `c1` kernel launches `2,032 -> 1,352` (-680) and `verify M=4` graph nodes `2,101 -> 1,653` (-448); `c1` +10.5%, `verify` `33.5-38.1 ms` |

### Iteration 18: RDNA 4 (`gfx1200`) Optimization Campaign Baseline (`e20ffff`)
- **`c1` Decode HIP Graph Nodes:** `total=1453` (`kernel=1352`, `memcpy=101`, `memset=0`)
- **`Verify M=4` HIP Graph Nodes:** `total=1653` (`kernel=1548`, `memcpy=105`, `memset=0`)
- **Microbenchmark (`profile_gemvs.zig`, ceiling `283.5 GB/s`):**
  - `gemv_q6_k` (`200058x2304`): `1.388 ms` (`272.5 GB/s`, `96.1% BW`)
  - `gemv_q4_k` (`3072x2304` / `2304x3072`): `0.029 ms` / `0.028 ms` (`139.3` / `143.6 GB/s`)
  - `gemv_q8_0` (`3072x2304`): `0.017 ms` (`442.4 GB/s` L2/ICache-hit)
  - `gemv_f32` (`128x2304` router): `0.011 ms` (`108.2 GB/s`, `38.2% BW`)
  - `moe_gemv_iq3_s` / `iq3_xxs`: `0.065 ms` (`280.3 GB/s`) / `0.055 ms` (`293.4 GB/s`)
  - `moe_gemv_q5_0` / `iq4_nl` (`2304x1152`, k=8): `0.057 ms` (`257.9 GB/s`) / `0.057 ms` (`208.4 GB/s`)
  - `attn_rel_decode_f32` (`pos=1023`, `win=1024`, x40): `0.582 ms` (`7.2 GB/s` uniq KV, `23.27 ms/tok`)
  - `attn_rel_decode_q4_0` (`pos=16383`, `win=262144`, x8): `9.057 ms` (`2.1 GB/s` uniq KV, `72.46 ms/tok`)

### Iteration 19: RDNA 4 (`gfx1200`) Low-Level Optimization Campaign (Steps 1–7)
| Metric | Baseline (`e20ffff`) | After Campaign | Delta / Notes |
| --- | --- | --- | --- |
| `c1` Decode (`main.zig` median-of-7) | `56.73 tok/s` | **`64.01 tok/s`** (`max=64.43`) | **+12.8%** (`15,098 MiB` VRAM, 0 spilling) |
| `c1` HIP Graph Nodes | `1,453` (`1,352` kernel + `101` memcpy) | **`1,111`** (`1,111` kernel + `0` memcpy) | **-342 nodes** (100% D2D memcpy eliminated) |
| `Verify M=4` HIP Graph Nodes | `1,653` (`1,548` kernel + `105` memcpy) | **`1,352`** (`1,352` kernel + `0` memcpy) | **-301 nodes** (100% D2D memcpy eliminated) |
| `Verify M=4` Latency (`n_max=2` / `n_max=3`) | `33.51` / `38.11 ms` | **`31.25`** / **`34.86 ms`** | **-6.8% / -8.5%** |
| DSpark JSON `n_max=3` / Code `n_max=2` | `53.81` / `51.52 tok/s` | **`57.28`** / **`53.07 tok/s`** | `128/128` greedy parity, `15,448 MiB` VRAM |
| `moe_gemv_q5_0` / `iq4_nl` (`subwave4`) | `257.9` / `208.4 GB/s` | **`311.3`** / **`281.3 GB/s`** | Fixed 28/64 idle lanes |
| `gemv_q4_k` (`Q8_1` + `v_dot4_i32_iu8`) | `130.1 GB/s` (`0.031 ms`) | **`457.6 GB/s`** (`0.009 ms`) | 3.44x faster, fused into `rmsnorm`/`combine` |
| `attn_rel_split_f32` (`pos=1023`, SWA) | `0.489 ms` (`19.58 ms/tok`) | **`0.225 ms`** (`8.99 ms/tok`) | **2.18x faster** (GQA 3-head + 4-split) |
| `attn_rel_split_q4_0` (`pos=16383`, 16K) | `6.329 ms` (`50.63 ms/tok`) | **`0.874 ms`** (`6.99 ms/tok`) | **7.24x faster** (GQA 3-head + 16-split) |
| 8K NIAH (`ctx=8192`, 50% depth) | `199.4 tok/s` (41.1s) | **`232.8 tok/s`** (35.2s) | **PASS** (`15,221 MiB` VRAM) |
| `TH_LOAD_NT` (`__builtin_nontemporal_load`) | `62.19 tok/s` | `35.97 tok/s` | **REVERTED** (broke coalesced 32-bit loads) |

### M1: Load-Time Memory/Bandwidth Unlock & Launch Trim
- **Pinned Host `token_embd.weight` (`248.5 MiB`):** Offloaded via `hipHostMalloc(..., Portable|Mapped)` + `hipHostGetDevicePointer` (`15,098 -> 14,849 MiB` VRAM, 0 WDDM TDR).
- **Load-Time `F32 -> BF16` Loop Controllers & Routers:** Converted `ctrl_{down,gain,forget}` and `ffn_gate_inp` to `BF16` (`uint4` 8-BF16 loads), dropping VRAM to **`14,785 MiB`** and hitting **`65.97 tok/s`** (`max=66.93`) with `128/128` parity.
- **SoA 16-Byte Aligned (`uint4`) Repacking:** Repacked `Q4_K`, `Q6_K` (unpadded `200,058` rows -> `14,783 MiB` VRAM), `IQ3_XXS`, `IQ3_S`, `Q5_0`, `IQ4_NL` at load time (`361` `global_load_b128` instructions). Reverted `TH_LOAD_NT` (`b128`) after A/B regression (`52.46` vs `62.93 tok/s`).
- **Launch Reduction (`1,111 -> 927` nodes):** Added `mix_attn_rmsnorm_f32` (-48), `ctrl_down_norm3_f32` + `loop_control_apply3_f32` (-96), and fused FP16 `kv_store` into `qkv_r_post_f32` (-40). `128/128` greedy parity PASS (`15,133 MiB` VRAM with DSpark).

### M2: Wave32 FP16 WMMA Prefill & Zero-Shuffle FlashAttention
- **Zero-Shuffle 3-Warp GQA-Shared WMMA FlashAttention (`attn_rel_prefill_wmma_{f16,q4_0}`):** Eliminated 2,368 B/thread scratch spills (0 B spill), shared `Ks_fa`/`Vs_fa` across all 3 GQA heads (`Block: 96`), and used `permlanex16` (`0x76543210, 0xfedcba98`) intra-wave reductions.
- **Wave32 WMMA Grouped MoE (`moe_grouped_wmma_{iq3_s,iq3_xxs,q5_0,iq4_nl}`):** `M_tile = 32`, `K_tile = 64` (`As_moe[32*72]`, `Bs_moe[64*72]`), vectorized `half4`/`half8` LDS writes, LDS lookup tables (`lds_iq3_grid`), and `uint4` loads (`15.77 ms -> 2.21 ms` on `iq3_s` at `M=512`).
- **Wave32 WMMA BF16 GEMM (`gemm_bf16_wmma_prefill`) & `M_chunk = 512`:** Replaced scalar `gemm_f32_prefill` for router/loop-control GEMMs (`M >= 16`), upgraded `gemm_f16_wmma_prefill` to `K=32` + `+8` LDS pad, and raised `M_chunk = 512` with aliased scratch buffers (`14,960 MiB` VRAM).
- **Verified Gates:** `12/12` prefill vs decode parity PASS; `pp512: 1,088.51–1,227.09 tok/s` (+4.8x–5.4x vs `226.73`); `pp2048: 1,042.04–1,161.35 tok/s` (+5.0x–5.6x vs `208.66`); `8K NIAH: 10.2s (803.2 tok/s)` PASS; `128K NIAH: 190.7s (687.3 tok/s, 7.43x faster vs 1,417.1s)` PASS; `bench_spec.zig`: `128/128` parity PASS (`61.11 tok/s` JSON `n_max=2`, `15,186 MiB` VRAM).

### M3: Opt-in `--fp8-prefill` (`v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`)
- **FP8 E4M3 Prefill Kernels:** Added `f32_to_fp8_pad`, `dequant_{q4_k,q8_0,q6_k}_fp8`, `gemm_fp8_wmma_prefill`, `gemm_bf16_fp8_wmma_prefill`, and `moe_grouped_fp8_{iq3_s,iq3_xxs,q5_0,iq4_nl}` using hardware `v_cvt_pk_fp8_f32` and `v_wmma_f32_16x16x16_fp8_fp8` (`6.9 KB` MoE LDS).
- **Verified Gates (`--fp8-prefill`):** `12/12` prefill vs decode greedy parity PASS (`100%` top-1 agreement); `pp512: 1,148.28 tok/s`, `pp2048: 1,095.83 tok/s`, `8K NIAH: 10.1s (814.9 tok/s)` PASS, `14,960 MiB` VRAM.

### M4: `q4rot` FWHT-128 KV Rotation & 0-VRAM Suffix Decoding
- **`q4rot` Wave32/Wave64 FWHT-128 (`fwht128_f32`):** Added in-place Hadamard-128 rotation on full-attention `Q` and `K` (`--kv-q4rot`, opt-in; note default `Q4_0` remains primary since per-32-block scales already isolate RoPE frequency bands).
- **0-VRAM Suffix Matcher (`src/suffix.zig`):** Added `<5 us` 4-gram CPU suffix drafter integrated with DSpark in `src/bench_spec.zig` (`draft` `9.05 -> 7.40 ms` JSON `n_max=2`, `54.36 tok/s` Code `n_max=3`, `128/128` greedy parity PASS, `15,186 MiB` VRAM).

### M5: DFlash2 Q8_0 Speculative Decoding (`n_max=7`, SWA-2048)
- **DFlash2 Kernels & Engine (`kernels/dflash2.c`, `src/dflash2.zig`, `src/bench_dflash2.zig`):** Implemented 5-layer DFlash2 block-diffusion drafter with target hidden-tap injection (`layers {5, 23, 41, 48}`), grouped dynamic conv (`k=2, g=16`), non-causal SWA-2048 FP16 attention, `float4` 1-pass per-thread `topk16_f32` (`0.82 ms`), bilinear path selector (`rank=256, softcap=30`), and `draft_graph_exec` HIP Graph capture.
- **`Q8_1` + SoA `Q8_0` + `v_dot4_i32_iu8` (`sudot4`):** Added load-time `Q8_0` SoA repacking (`32B` `uint4` `qs` plane + `2B` `d` plane, 0% VRAM overhead), shared `quantize_q8_1_m`, and `gemm_q8_0_q8_1_m` (`43 VGPRs`, 0 scratch spills, `v_dot4_i32_iu8`), cutting `ffn_down` (`x5`) from `3.17 -> 0.49 ms` and 5-layer `draftBlock` to **`5.01–5.60 ms`** (**`~2.7 ms`** 5-layer body) when unspilled (`14,292 MiB` @ 128K KV -> **`78.50 tok/s` Code**).
- **M<=8 `Q8_1` + `sudot4` Verify & Kernel Fusions (`src/engine.zig`, `kernels/inkling_decode.c`):** Generalized `gemm_m4_{q4_k,q6_k,q8_0}` and `runBlockBody` to `M <= 8` (`verifyBlock8Graph`), expanded `d_conv_hist_ckpts` to `8 x 48` layers, offloaded `selector_{predecessor,successor}.weight` (`98 MiB`) to pinned mapped host memory, and added single-pass `moe_grouped_m8_{iq3_s,iq3_xxs,q5_0,iq4_nl}_q8_1` (`49–69` VGPRs, 0 spills), `gemm_m8_q4_k_q8_1` (`wo`), `gemm_m8_q8_0_gate_sink_q8_1`, `gemm_m8_q6_k_q8_1` (`lm_head`), plus fused `situ_mul_q8_1_f32` and `rmsnorm_q8_1_m8_f32` (`1,404` verify graph nodes, `verify = 40.48 ms` vs `47.23 ms`).
- **Verified (`bench_dflash2.zig`, `n_max=7`, 128K KV, `14,298 MiB` / `15,565 MiB` cap):** Code **`91.92 tok/s`** (`mean_accept=3.33/7 = 47.6%`, **`128/128` greedy parity**); JSON **`78.02 tok/s`** (`mean_accept=2.69/7 = 38.4%`, `77/128`); Boilerplate **`67.00 tok/s`** (`mean_accept=2.23/7 = 31.8%`, **`128/128` parity**). Regression checks: `main.zig` (`63.60 tok/s`, `14,783 MiB` VRAM), `bench_spec.zig` (`128/128` parity on `n_max=2` JSON & Code).
- **`n_max` Sweet-Spot Sweep (`verifyBlockNGraph` for `M ∈ {4, 5, 6, 8}`, full-8 `draft_graph_exec`, 128K KV, `14,298 MiB` VRAM):** `n_max=4` (`M=5`) wins overall average (`80.27 tok/s` across Code/JSON/Boiler, default `--n-max 4`), `n_max=5` wins JSON (`78.84 tok/s`), and `n_max=7` wins Code (`91.54 tok/s`). `128/128` greedy parity on Code & Boiler across all `n_max ∈ {3, 4, 5, 7}`:

  | Suite | `n_max` (`M`) | `draft_ms` | `verify_ms` | `mean_accept` | `tok_per_step` | `tok/s` | `greedy_parity` |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | Code | 3 (4) | 4.98 | 31.23 | 2.02/3 (67.4%) | 3.02 | 81.22 | 128/128 |
  | Code | 4 (5) | 5.00 | 34.36 | 2.58/4 (64.6%) | 3.58 | 89.22 | 128/128 |
  | Code | 5 (6) | 5.04 | 35.57 | 2.77/5 (55.4%) | 3.77 | 89.00 | 128/128 |
  | Code | 7 (8) | 5.44 | 40.62 | 3.33/7 (47.6%) | 4.33 | 91.54 | 128/128 |
  | JSON | 3 (4) | 5.55 | 31.33 | 1.32/3 (44.0%) | 2.32 | 61.22 | 68/128 |
  | JSON | 4 (5) | 5.18 | 33.85 | 2.07/4 (51.8%) | 3.07 | 77.16 | 77/128 |
  | JSON | 5 (6) | 5.24 | 35.92 | 2.31/5 (46.2%) | 3.31 | 78.84 | 77/128 |
  | JSON | 7 (8) | 5.41 | 40.90 | 2.69/7 (38.4%) | 3.69 | 78.06 | 77/128 |
  | Boiler | 3 (4) | 5.30 | 31.71 | 1.78/3 (59.4%) | 2.78 | 74.33 | 128/128 |
  | Boiler | 4 (5) | 5.14 | 33.48 | 1.93/4 (48.3%) | 2.93 | 74.43 | 128/128 |
  | Boiler | 5 (6) | 5.28 | 36.44 | 2.07/5 (41.4%) | 3.07 | 72.19 | 128/128 |
  | Boiler | 7 (8) | 5.30 | 41.82 | 2.23/7 (31.8%) | 3.23 | 67.13 | 128/128 |

### M6: Linux ROCm KFD Portability
- **Cross-OS HIP & GGUF (`src/hip.zig`, `src/gguf.zig`, `src/main.zig`):** Added `builtin.os.tag == .linux` paths using `std.DynLib.open("libamdhip64.so")` (with `.so.6` fallback), `std.os.linux.open`/`lseek`/`close` + `std.posix.mmap`/`munmap`, and `std.os.linux.clock_gettime(.MONOTONIC)`.
- **Verified:** `zig build-exe -target x86_64-linux-gnu -O ReleaseFast src/main.zig` **PASS**; Windows native `c1` decode `65.38 tok/s` (median-of-7, `14,783 MiB` VRAM) **PASS**.

---

## Daily-Driver OpenAI Server + Sampler + Prefix Cache + Adaptive Gate — **COMPLETE**
- **Phase 1 (`src/sampler.zig`, `src/engine.zig`, `src/dflash2.zig`):** Implemented `SamplerParams` (`temperature`, `top_p`, `min_p`, `top_k`, `repeat_penalty`, `repeat_last_n`, `seed`), `logit_softcap_f32` (`cap = 30.0`) before sampling on `c1` and `verifyBlockNGraphLogits` while preserving the `temperature = 0.0` greedy fast-path, and lossless speculative rejection sampling for DFlash2.
- **Phase 2 (`src/prefix_cache.zig`, `src/engine.zig`):** Implemented SWA-1024-safe prefix caching with pure continuation and 2 host-RAM `conv_hist` checkpoint slots (`~3.66 MiB` each, `0` VRAM overhead; `hit 20/42 tokens via slot 0` verified).
- **Phase 3 (`src/adaptive.zig`):** Implemented sliding-window (`6` steps) `dflash2 -> c1` fallback (`< 30%` accept) and `c1 -> dflash2` promotion (`16`-token cooldown or code cues) with clean `draft.reset()` + `M=1` tap re-seeding.
- **Phase 4 (`src/tokenizer.zig`, `src/server.zig`):** Added atomic `<|...|>` special-token encoding, `Utf8StreamDecoder`, Inkling-2-Mini GGUF `chat_template` formatting, `std.Io.net` + `std.http.Server` OpenAI endpoints (`/health`, `/v1/models`, `/v1/chat/completions` stream & non-stream, CORS), and Windows WDDM 8-second VRAM keep-alive.
- **Verified:**
  - `zig build-exe -O ReleaseFast src/server.zig` (Windows & `-target x86_64-linux-gnu` Linux) **PASS**.
  - `main.zig` (`65.25 tok/s` median, `14,783 MiB`), `bench_dflash2.zig` (`Code 94.20 tok/s 128/128`, `Boiler 74.66 tok/s 128/128`, `14,298 MiB`), `bench_spec.zig` (`128/128` on `JSON/Code n_max=2`) **PASS**.
  - Live HTTP `/health`, `/v1/models`, `/v1/chat/completions` (`T=0.0` JSON, `T=0.7` SSE), prefix cache hit, adaptive `dflash2 <-> c1` switching, and 15s idle WDDM keep-alive **PASS**.

---

## P0: Critical Correctness, Memory & Server State Fixes — **COMPLETE**
- **P0.1 Loop Message Bank Ping-Pong (`src/engine.zig`):** Fixed `ip == 12` `b_slot` aliasing across `pass 1`/`pass 2` using 4-slot ping-pong (`slot 2` on even pass, `slot 3` on odd pass, `0` extra VRAM).
- **P0.2 DFlash2 & Server State (`src/server.zig`, `src/prefix_cache.zig`):** Fixed `injectContext` off-by-1 hole (`n_accept + 1`), separated `committed_tokens` (`== cur_pos`) from `anchor` for `PrefixCache`, added `errdefer` cache invalidation on cancelled streams, capped `preparePrefill` reuse at `min(lcp, new_tokens.len - 1)` for fresh logits/taps, added `StopStringFilter` across streaming/non-streaming `c1` and `dflash2`, and warned/ignored dead `--kv-f16`.
- **P0.3 SWA-2048 & Aux Slot Isolation (`src/engine.zig`, `src/prefix_cache.zig`, `src/server.zig`):** Doubled Main Slot 0 SWA ring capacity (`1024 -> 2048`, `swa_cap=2048` while keeping `n_swa=1024` attention window), updated rollback guard to `(cached.len - s.len) <= (swa_cap - 1024)`, and added isolated Aux Slot 1 (`2K` Full Q4_0 + `1K` SWA + `conv_hist`) with per-slot HIP Graph arrays so short unrelated title/summary requests never evict Main Slot 0.
- **P0.4 Kernel, Staging, Sampler, Launcher & Tokenizer Fixes:**
  - Re-enabled `M=5..8` `Q/K/V/R` `sudot4` via `rmsnorm3_q8_1_m8_f32` (`0` spills) + `gemm_m8_q4_k_qkvr_q8_1`.
  - Verified `global_inv scope:SCOPE_DEV` in `moe_router_fused32_f32` (`inkling_decode.s`).
  - Replaced unpinned stack `hipMemcpyAsync` transfers with persistent `hipHostMalloc` `HostStaging` in `Engine` and `DFlash2Draft`.
  - Fixed `prepareCandidatesTop64` `top_p` normalization against surviving `min_p`/`top_k` mass (`top_p * surv_sum`).
  - Replaced `page_allocator` log leaks in `src/launcher.zig` with static `[400][512]u8` ring, added `kernels/*.c -> *.hsaco` freshness checks with `-mwavefrontsize64`/`-mno-wavefrontsize64`, `childWaiterThread` crash detection, and `op_mutex` locking.
  - Implemented `o200k_base` UTF-8 pre-tokenization in `src/tokenizer.zig` (preserving indentation and Turkish UTF-8 `ÇçĞğİıÖöŞşÜü`).
- **Verified (Gate P0):**
  - `main.zig` (`64.77 tok/s` median `c1`), `run_niah.zig -- 8192` (`1091.2 tok/s`, `pass=true`, `15,109 MiB`), `bench_dflash2.zig` (`128/128` Code parity, `14,426 MiB`), `tokenizer` round-trip (`Code`, Python indent, Turkish UTF-8 `true`), and 10-turn OpenCode stress test (`4.6K–5.3K` main turns + isolated `Aux Slot 1`, `14,682 MiB < 15,565 MiB`, zero OOB/TDR) **PASS**.
  - Built `zig-out/server.exe`, `zig-out/launcher.exe`, and `zig-out/server-linux` (`x86_64-linux-gnu`) **PASS**.

---

## P1: Multi-WG GPU Sampling + Probabilistic DFlash2 Drafting — **COMPLETE**
- **P1.1 3-Pass Multi-WG GPU Sampler (`kernels/inkling_decode.c`, `src/engine.zig`, `src/server.zig`):**
  - Replaced single-WG `topk64_softcap_f32` and removed redundant `argmax_f32` from `decode_graph_exec_sampled` and `verify_graph_execs_sampled[M]`.
  - Implemented `sample_max_pass1_f32` (`32` WGs/row `float4` raw max), `sample_filter_pass2_f32` (`min_p` raw-domain threshold filter + top-16/WG fallback), and `sample_reduce_pass3_f32` (in-graph `repeat_penalty`, `softcap`, `min_p`, `top_k`, renormalized `top_p`, and stateless Philox rejection sampling with fixed `rng_counter += n_max + 2`, copying only `8 B` D2H).
- **P1.2 Lossless Probabilistic DFlash2 Drafting (`src/dflash2.zig`, `src/server.zig`):**
  - Added `draftBlockSampled` with `NaN`/`-inf` score sanitization (`vLLM #70538` guard) and sequential conditional softmax sampling over the top-16 bilinear selector scores, passing realized `q_{T_d}(d_i)` into GPU rejection sampling while leaving `T=0.0` greedy untouched.
- **Verified (Gate P1):**
  - `c1` `T=0.70` **`65.7 tok/s`** vs `c1` `T=0.00` `61.3 tok/s`.
  - 4.7K Code `T=0.70`: **`74.5 tok/s`** (`spec_acc=82/156 = 52.6%`); 4.1K Chat `T=0.70`: **`60.6 tok/s`** (`spec_acc=67/136 = 49.3%`), zero `!!!!` degeneration, `14,682 MiB` VRAM.

---

## P2: SoA `Q4_0` KV Cache & M-Shared WMMA FlashDecoding — **COMPLETE**
- **P2.1 Zero-Overhead SoA `Q4_0` KV Cache (`kernels/inkling_decode.c`, `kernels/inkling_prefill.c`, `kernels/dflash2.c`):**
  - Split `block_q4_0` (`18 B`) into contiguous `qs_plane` (`[capacity, nb_row, 16 B]`, 16B-aligned `uint4`) + `d_plane` (`[capacity, nb_row, 2 B]`, `uint2` 64-bit scale fetch) with `0.0%` VRAM overhead.
  - Replaced all `% capacity` with `& (capacity - 1)` bitmasks and widened KV offsets to `uint64_t`.
- **P2.2 M-Shared Single-Tile GFX12 Wave32 WMMA FlashDecoding (`kernels/inkling_prefill.c`, `src/engine.zig`):**
  - Added `attn_rel_split_m_wmma_f16` and `attn_rel_split_m_wmma_q4_0` (`grid = (8, n_splits, 1)`, `block = (64, 1, 1)`) so each KV row is read **once** per split across all `M * 3` queries using `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`.
- **Verified (Gate P2):**
  - `main.zig` (`64.31 tok/s` median `c1`), `bench_dflash2.zig` (`Code 128/128` parity, `14,426 MiB`), `run_niah.zig -- 8192` (`1094.1 tok/s`, `pass=true`, `15,109 MiB`), and 4.1K–4.7K `T=0.70` server benchmark (`14,682 MiB` VRAM) **PASS**.

---

## P3: Hybrid `SuffixMatcher` + `DFlash2` & EMA Hysteresis — **COMPLETE**
- **P3.1 Full-History `SuffixMatcher` (`src/suffix.zig`, `src/server.zig`):**
  - Generalized `SuffixMatcher` to `min_match`-gram exact verification (`--suffix-min-match`, default `6`) over full `committed_tokens` history (`0..pos`) with zero-copy `draftWithAnchor`.
  - Wired `SuffixMatcher` ahead of `DFlash2` `draftBlock*` in `src/server.zig` so exact suffix matches skip `DFlash2` drafting (`-4.5 ms`) while still updating `DFlash2` context taps on committed tokens.
- **P3.2 EMA Dual-Threshold Hysteresis (`src/adaptive.zig`):**
  - Replaced fixed-window threshold with `ema_accept` (`alpha=0.25`, demote `< 0.28` after `>= 6` steps), exponential cooldown (`48 -> 96 -> 192`, resetting to `48` above `0.35`), and code/tool cue promotion (` ``` `, `{`, `fn `, `def `, `import `, `"arguments"`).
- **Verified (Gate P3):** `zig-out/server.exe`, `zig-out/launcher.exe`, `zig-out/server-linux`, and live P3 code-editing + prose `T=0.70` server run (`suffix_hits=1`, `spec_acc=45.2%–52.0%`, `14,682 MiB` VRAM) **PASS**.

---

## P4: Fused Dequant-WMMA, `M_tile=64` MoE & `1x128` Block-Scaled FP8 Prefill — **COMPLETE**
- **P4.1 Fused Dequant-WMMA Prefill (`kernels/inkling_prefill.c`, `src/engine.zig`):**
  - Added `gemm_f16_{q4_k,q8_0,q6_k}_wmma_prefill` to dequantize weights directly from VRAM into LDS (`Bs_w[64*40]`), eliminating the `d_w_f16` global memory roundtrip.
  - Added activation conversion caching `(last_a_src, last_a_m, last_a_k, last_a_fp8)` and grouped `inp_q`/`inp_k`/`inp_v` projections in `buildLayerPrefill`.
- **P4.2 `M_tile=64` Hot-Expert MoE & `M_chunk=1024` (`kernels/inkling_prefill.c`, `src/engine.zig`):**
  - Upgraded `moe_grouped_wmma_{iq3_s,iq3_xxs,q5_0,iq4_nl}` from `M_tile=32` to `M_tile=64` (`As_moe[64*72]`, `acc0..acc3`), halving hot-expert weight reads per chunk, and raised prefill chunk size `C = 512 -> 1024`.
- **P4.3 `1x128` Block-Scaled Double-K (`K=32`) FP8 Prefill (`kernels/inkling_prefill.c`, `src/engine.zig`):**
  - Added `f32_to_fp8_1x128_pad`, fused `gemm_fp8_1x128_{q4_k,q8_0,q6_k}_wmma`, and `M_tile=64` `moe_grouped_fp8_1x128_{iq3_s,iq3_xxs,q5_0,iq4_nl}` with analytical/register `1x128` weight upper-bound scaling (`lds_b_scale[64]`) and Double-K (`K=32`) FP8 WMMA.
- **Verified (Gate P4):**
  - `debug_prefill.zig` (deterministic across trials), `main.zig` (`65.09 tok/s` `c1` median, `14,911 MiB` VRAM), `bench_dflash2.zig` (`Code 128/128` parity, `14,622 MiB` VRAM) **PASS**.
  - `bench_prefill_niah.zig`: FP16 **`12/12` parity**, `pp512 = 1,214.10 tok/s`, `pp2048 = 1,271.16 tok/s`; `--fp8-prefill` **`12/12` parity**, `pp512 = 1,356.10 tok/s`, `pp2048 = 1,373.95 tok/s` (`15,305 MiB` VRAM < `15,565 MiB` cap) **PASS**.
  - `run_niah.zig`: 8K FP16 **`1,207.9 tok/s` (`6.8s`) PASS**, 8K `--fp8-prefill` **`1,260.0 tok/s` (`6.5s`) PASS**, 128K (`ctx=131072`) **`890.7 tok/s` (`147.2s`) PASS**.

---

## P2.2 Dispatch Rollback (`attn_rel_split_m_wmma_*` -> `attn_rel_split_m_*`) — **COMPLETE**
- **Root Cause:** `attn_rel_split_m_wmma_{f16,q4_0}` (`M = 2..8`) incurred high VGPR pressure (~140–160 VGPRs), idle wave 1 for `M <= 5`, and 64 scalar 16-bit LDS loads/thread for `Vs_fa` transpose.
- **Change ([src/engine.zig](src/engine.zig)):** Removed the `M >= 2 and M <= 8` `attn_rel_split_m_wmma_{f16,q4_0}` dispatch branches in `buildLayerPrefill`, routing all `M <= 8` verify steps directly to the low-VGPR `attn_rel_split_m_f16` and `attn_rel_split_m_q4_0` kernels while keeping P2.1 SoA `Q4_0` KV cache, P0, P1, P3, and P4 intact.
- **Verified:**
  - `bench_dflash2.zig`: `Code 128/128` greedy parity (`verify = 31.37 ms`, `43.18 tok/s` at `0.97/4` accept, `14,622 MiB` VRAM < `15,565 MiB`).
  - Rebuilt `zig-out/server.exe`, `zig-out/launcher.exe`, and `zig-out/server-linux` (`x86_64-linux-gnu`).
  - Live `server.exe` (`T=0.70`, `14,814 MiB` VRAM): `prompt=23` (`76.9 tok/s`, `spec_acc=25/32 = 78.1%`), `prompt=6761` (`prefill=1,154.1 tok/s`, `gen=128` `31.2 tok/s`, `spec_acc=45/112 = 40.2%`, `suffix_hits=4`).

---

## DFlash2 `draft_ms` & `mean_accept` Regression Fix — **COMPLETE**
- **Root Causes:**
  1. **`mean_accept` collapse (`64.6% -> 24.2%`):** In `src/dflash2.zig` (`P0`), `injectContext` mutated pinned `h_stage.pos_pair[0]` before calling `hipMemcpyAsync(..., HostToDevice, stream)` without synchronizing against subsequent `injectContext` or `draftBlock` writes to `h_stage.pos_pair[0]`, causing the host to overwrite `pos_start` before the async H2D DMA executed. Fixed by giving `injectContext` a dedicated `h_stage.inj_pos` field in `HostStaging` with `hipStreamSynchronize(stream)` before mutating it.
  2. **`draft_ms` regression (`5.0 ms -> 13.15 ms`):** `DFlash2Draft.init` was called *after* `eng.initPrefill` (`C=1024`), pushing allocations past `14.5 GiB` and causing Windows WDDM to spill DFlash2 weights to host RAM. Moving `DFlash2Draft.init` before `eng.initPrefill` in `src/bench_dflash2.zig` and `src/server.zig` keeps DFlash2 weights in dedicated VRAM (`~5.5 ms` draft).
  3. **`ip == 12` `b_slot` collision (`src/engine.zig`):** Fixed `ip == 12` ping-pong slot from `2/3` (which collided with `ip == 8` at slot `2`) to `3/6`.
- **Verified:**
  - `bench_dflash2.zig` (`n_max=4`, `14,622 MiB` VRAM):
    - `Code`: **`88.95 tok/s`** (`draft=5.51ms`, `verify=32.91ms`, `mean_accept=2.51/4 = 62.8%`, **`128/128` greedy parity**).
    - `JSON`: **`80.13 tok/s`** (`draft=5.45ms`, `verify=33.00ms`, `mean_accept=2.10/4 = 52.4%`).
    - `Boiler`: **`83.82 tok/s`** (`draft=5.54ms`, `verify=34.13ms`, `mean_accept=2.37/4 = 59.2%`).
  - Rebuilt `zig-out/server.exe`, `zig-out/launcher.exe`, and `zig-out/server-linux` (`x86_64-linux-gnu`); live `server.exe` (`T=0.70`, `14,814 MiB` VRAM): `prompt=23` (`spec_acc=26/28 = 92.9%`, `55.3 tok/s`), `prompt=5513` (`gen=128` `39.0 tok/s`, `spec_acc=78/148 = 52.7%`, `suffix_hits=4`).

---

## P5: Phase 5.1 (`IQ4_NL` DFlash2 + `sudot4` LM Head) & Phase 5.2 (`hipEventQuery` Spin-Wait) on Linux ROCm (`gfx1200`) — **COMPLETE**
- **Environment:** Native Linux ROCm KFD (`CachyOS`, `AMD Ryzen 7 9700X`, `AMD Radeon RX 9060 XT 16 GB` `gfx1200`, `libamdhip64.so.7` HIP `10.2-1`, `zig 0.17.1` linked with `-lc` for glibc `dlopen`/`dlsym` symbol resolution).
- **Phase 5.1 — `IQ4_NL` DFlash2 Drafter + Dual-Schema Loader + `sudot4` LM Head (`kernels/dflash2.c`, `src/dflash2.zig`, `src/server.zig`, `src/bench_dflash2.zig`):**
  - Added `gemm_iq4_nl_q8_1_m` (`subwave4` + `kvalues_iq4nl[16]` + `v_dot4_i32_iu8` / `sudot4` for `M <= 8`), compiling cleanly under `zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mwavefrontsize64 -O3` with **`43 VGPRs` and `0` scratch spills**.
  - Added per-tensor `WeightTensor` (`Q8_0` vs `IQ4_NL`) 16B-aligned SoA repacking (`0%` VRAM overhead) and dual-schema GGUF tensor name resolution supporting both `ggml` (`blk.{d}.*`) and HuggingFace/Ember (`layers.{d}.*`, `hidden_norm.weight`, `norm.weight`, `candidate_selector.*`) naming, reusing target `eng.tok_norm` when `token_embd_norm.weight` is omitted and slicing `201,024`-padded codebooks to `200,058`.
  - Upgraded DFlash2's `M=7` LM head (`200,058 x 2,304` `Q6_K`) from scalar `gemm_m4_q6_k` to `rmsnorm_q8_1_m8_f32` + `gemm_m8_q6_k_q8_1` (`sudot4`, `0` extra VRAM), shaving another `-0.21 ms` off `draft_ms` on both `Q8_0` and `IQ4_NL`.
  - Defaulted `src/server.zig` to `models/dflash2-Inkling-2-Mini-IQ4_NL.gguf` when present, falling back to `models/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`.
- **Phase 5.2 — `hipEventQuery` Spin-Wait Re-Measurement on Linux ROCm (`src/hip.zig`, `src/engine.zig`, `src/dflash2.zig`, `src/main.zig`, `src/bench_dflash2.zig`, `src/server.zig`):**
  - Ran noise-controlled `Control 1 (--no-spin-wait)` -> `Candidate (--spin-wait)` -> `Control 2 (--no-spin-wait)` A/B experiments on Linux ROCm KFD:
    - `main` (`c1` 7x64 median): `58.82` -> `57.68` -> `57.30 tok/s` (neutral/noise; warm startup `1.39s`, `0` GTT spill).
    - `bench_dflash2` (`Q8_0`, `n_max=4`): `draft_ms = 6.14 -> 6.16 -> 6.09 ms`, `Code = 83.89 -> 84.04 -> 85.07 tok/s` (`0.02 ms` delta = noise).
    - `bench_dflash2` (`IQ4_NL`, `n_max=4`, pre-`sudot4` LM head): `draft_ms = 5.33 -> 5.35 -> 5.32 ms`, `Code = 88.79 -> 88.39 -> 88.24 tok/s` (`0.02 ms` delta = noise).
  - **Verdict (Linux Adaptation):** Unlike Windows WDDM interrupt-wakeup jitter, ROCm KFD's `hipStreamSynchronize` already waits directly on user-mode HSA completion signals (`hsa_signal_wait_scacquire`) without kernel-wakeup jitter, while `hipEventRecord` + `hipEventQuery` adds a barrier packet and burns 100% of a CPU core. Defaulted `spin_wait = (builtin.os.tag == .windows)` (`--spin-wait` opt-in on Linux, `--no-spin-wait` opt-out on Windows).
- **Verified Gates (Linux ROCm `gfx1200`, `HIP_VISIBLE_DEVICES=0`):**
  - **`Q8_0` vs `IQ4_NL` DFlash2 (`n_max=4`, 128K Target KV + SWA-2048 Draft):**
    - `Q8_0`: `14,790 MiB` VRAM, `draft=5.91ms`, `verify=33.99ms`, `Code = 85.54 tok/s` (`2.51/4 = 62.8%`, **`128/128` parity**), `JSON = 75.86 tok/s`, `Boiler = 82.64 tok/s`.
    - `IQ4_NL`: **`14,584 MiB` VRAM (`-206 MiB` engine / `-303 MiB` `amdgpu` residency, `0` GTT spill)**, **`draft=5.09–5.12ms` (`-1.02 ms` / `-16.6%` vs `6.14ms` baseline)**, **`Code = 89.57 tok/s`** (`2.61/4 = 65.3%`, **`128/128` parity**), `JSON = 74.90 tok/s`, `Boiler = 83.87 tok/s` (`84.97 tok/s` at `n_max=5`). `128/128` Code parity verified across full `n_max ∈ {3, 4, 5, 7}` sweep (`Code n_max=7 = 89.54 tok/s`, `3.59/7 = 51.2%`).
  - **Regression & Stability Gates:**
    - `bench_spec` (`DSpark Q4_0`, 128K KV, `14,538 MiB`): `JSON n_max=2` `57.35 tok/s` **`128/128` parity**, `Code n_max=2` `63.91 tok/s` **`128/128` parity** **PASS**.
    - `bench_prefill_niah` (256K KV, `15,452 MiB`): FP16 **`12/12` parity** (`pp512 = 1,096.41`, `pp2048 = 1,125.78 tok/s`); `--fp8-prefill` **`12/12` parity** (`pp512 = 1,243.81`, `pp2048 = 1,307.47 tok/s`) **PASS**.
    - `run_niah 8192 50 839247`: **`1,136.7 tok/s` (`7.2s`), `pass=true`** **PASS**.
    - Live `zig-out/server-linux` (`ctx=131072`, `IQ4_NL` DFlash2, `--fp8-prefill`, `14,776 MiB` VRAM, `15,578 / 16,304 MiB` total card residency, `0` GTT spill): loaded in **`1.84s`**, Turn 1 `T=0.70` **`75.7 tok/s`** (`spec_acc=55.7%`, `suffix_hits=9`), Turn 2 SSE + `PrefixCache` (`hit 24/75` via slot 0) **`61.7 tok/s`** **PASS**.

---

## Q0–Q4: Native Qwen4-35B-A3B (`qwen4exp`) Architecture Support (Offline / Compile + ISA Verified) — **COMPLETE (GPU RUNS PENDING)**
- **Constraint:** Implemented and verified strictly **offline** (zero GPU/HIP executions) while the RX 9060 XT was in active gaming use. Post-gaming GPU runtime & differential-logit verification commands are recorded in `PENDING_GPU_TESTS.md`.
- **Zero Regression on `Inkling-2-Mini`:** `kernels/inkling_decode.c`, `kernels/inkling_prefill.c`, and `kernels/dflash2.c` were **not modified**. `InklingEngine` remains intact behind `src/engine_iface.zig` (`AnyEngine`).
- **Phase Q0 (`src/gguf.zig`, `src/quant_repack.zig`, `src/engine_iface.zig`, `src/tokenizer.zig`):**
  - Added `general.architecture` auto-detection (`inkling2_loop` vs `qwen4exp`), `Qwen4Config` metadata parser, and `GgufBundle` multi-shard auto-discovery (`-00001-of-0000N.gguf`) + pageable host-mmap `--ple` + companion `--mtp` (`output.weight` deduplication).
  - Extracted shared 16B-aligned SoA `uint4` weight repacking (`Q4_0`, `Q5_0`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) + PLE 64-bit XOR hash math into `src/quant_repack.zig` (bit-exact round-trip CPU unit tests PASS).
  - Added Qwen4 BPE `allow_special=false` anti-injection encoding, ChatML formatter, `reasoning_effort` (`off`/`low`/`high`/`xhigh`, mapping `none->off`, `medium->high`), `enable_thinking`, and `preserve_thinking` in `src/tokenizer.zig` (CPU unit tests PASS).
- **Phase Q1 (`kernels/qwen4_tables.h`, `kernels/qwen4_decode.c`, `src/qwen4_engine.zig`):**
  - Implemented 35 Wave64 `gfx1200` decode kernels: 4-stream HC (`hc_norm_q8_1`, `hc_down_act_q8_1`, `hc_up_mix_q8_1`, `hc_post_write`), Layer-2 N-gram PLE (`ple_dequant_16x128_q8_1`, `ple_gate_conv_fuse` with `dilation=3`), GDN (`gdn_conv_silu`, `gdn_qk_l2norm`, single-pass column-major `gdn_recurrence_decode` at **22 VGPRs**, `gdn_gated_rmsnorm_q8_1`), QSA + 100% GPU 2-pass 8-bit LDS radix `qsa_idx_topk512` + `qsa_sparse_flashdecode_{q4_0,kvarn}` (**50 / 48 VGPRs**), folded-shared 256-expert MoE (`qwen4_moe_gemv_{iq2,q34}_q8_1` at **54 / 57 VGPRs**), and 3-pass multi-WG GPU sampler.
  - **ISA Gate Q1:** All 35 kernels in `kernels/qwen4_decode.hsaco`: **0 B scratch spills**, **max VGPRs = 70 <= 72**, **0 forbidden `gfx1250` instructions**.
- **Phase Q2 (`kernels/qwen4_prefill.c`):**
  - Implemented Wave32 WMMA prefill kernels: Chunked WY-representation GDN (`C=64`, **91 VGPRs**), Block-Sparse Zero-Shuffle QSA FlashAttention (`D=256`, **100 VGPRs**), FP16 WMMA GEMM (**80 VGPRs**), `1×128` block-scaled Double-K FP8 E4M3 WMMA GEMM (**95 VGPRs**), and Grouped 256-expert MoE WMMA (**82 VGPRs**).
  - **ISA Gate Q2:** All 5 kernels in `kernels/qwen4_prefill.hsaco`: **0 B scratch spills**, **max VGPRs = 100 <= 128**, **27× `v_wmma_f32_16x16x16_f16` + 16× `v_wmma_f32_16x16x16_fp8_fp8`**, **0 forbidden `gfx1250` instructions**.
- **Phase Q3 (`src/quant_repack.zig`, `src/qwen4_engine.zig`):**
  - Wired embedded/companion MTP (`blk.40`, dense QSA, no indexer) with load-time `IQ2_XS` expert compression (`--mtp-quant iq2_xs`, CPU unit test PASS), optional `--mtp-shortlist`, `M=2..4` verify HIP Graphs, and exact atomic rollback of GDN FP32 states, GDN `conv1d`, PLE `conv1d`, PLE 2-token history, and QSA KV + indexer count.
- **Phase Q4 (`src/prefix_cache.zig`, `src/server.zig`, `src/launcher.zig`):**
  - Added architecture-agnostic `PrefixCache` (`63.09 MiB` GDN+PLE host checkpoints), Qwen4 OpenAI `/v1/chat/completions` (`reasoning_effort`, `enable_thinking`, `preserve_thinking`, `<think>`/`</think>` -> `reasoning_content` SSE, XML `<tool_call>` parsing, `SuffixMatcher` + MTP + `AdaptiveController`), and `launcher.zig` `qwen4_*.hsaco` freshness & CLI options.
  - **Compile Gate Q4:** All Linux native binaries (`main`, `bench_dflash2`, `bench_spec`, `run_niah`, `server-linux`, `launcher-linux`) and all pure-CPU unit tests PASS.
