# Pending GPU Verification Checklist (Post-Gaming)

All Phase Q0–Q4 code, AMDGPU `gfx1200` kernels (`kernels/qwen4_decode.hsaco`, `kernels/qwen4_prefill.hsaco`), and Linux native binaries were verified **offline (compile-only + pure-CPU unit tests + `.s` ISA spill/VGPR audits)** because the RX 9060 XT was in active gaming use.

Run these commands once the GPU is idle (`HIP_VISIBLE_DEVICES=0`):

## 1. Build Freshness & Kernel Audit
```bash
cd ~/zig-hip-llm
zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mwavefrontsize64 -O3 -c kernels/qwen4_decode.c -o kernels/qwen4_decode.o
zig ld.lld -shared kernels/qwen4_decode.o -o kernels/qwen4_decode.hsaco
zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mno-wavefrontsize64 -O3 -c kernels/qwen4_prefill.c -o kernels/qwen4_prefill.o
zig ld.lld -shared kernels/qwen4_prefill.o -o kernels/qwen4_prefill.hsaco
```

## 2. Inkling-2-Mini Zero-Regression Gate
```bash
export HIP_VISIBLE_DEVICES=0
./zig-out/main                                                          # expect ~58+ tok/s, 15,016 MiB VRAM, 0 GTT spill
./zig-out/bench_dflash2 --draft models/dflash2-Inkling-2-Mini-IQ4_NL.gguf  # expect Code 128/128 parity, ~89.5 tok/s, ~14,584 MiB
./zig-out/bench_spec                                                    # expect JSON/Code n_max=2 128/128 parity, ~14,538 MiB
./zig-out/run_niah 8192 50 839247                                       # expect pass=true, ~1,136 tok/s
```

## 3. Qwen4-35B-A3B (`qwen4exp`) Differential Logits & Runtime Gates
Place Qwen4-35B-A3B GGUF shards (e.g., `models/Qwen4-35B-A3B-IQ2_XS-00001-of-00002.gguf` + Shard 2 PLE or `--ple <path>`, plus optional companion `--mtp <path>`):

### 3a. Load-Time Norm & `ssm_a` Audit + `c1` / MTP Server Smoke Test
```bash
export HIP_VISIBLE_DEVICES=0
./zig-out/server-linux \
  --model models/Qwen4-35B-A3B-IQ2_XS-00001-of-00002.gguf \
  --ctx 65536 --mtp-depth 2 --mtp-quant iq2_xs --fp8-prefill
```
Check startup stderr for:
- `[qwen4-audit] blk.0.hc_attn_norm.weight mean=... -> zero_centered=...`
- `[qwen4-audit] blk.0.ssm_a mean=...`
- `[qwen4] PLE table mapped in host RAM: ... MiB` (confirm **0 GPU VRAM** used by PLE table!)
- Total card residency `< 15,565 MiB` (`cat /sys/class/drm/card1/device/mem_info_vram_used` and `mem_info_gtt_used` delta ~0).

### 3b. Differential Logits & Greedy Parity vs `llama.cpp` (`qwen4exp`)
Compare greedy (`temperature=0.0`) token IDs over 64 tokens on a fixed prompt against `llama-cli --temp 0` for the same GGUF:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","temperature":0.0,"max_tokens":64,"reasoning_effort":"off","messages":[{"role":"user","content":"Write a Zig function binarySearch."}]}'
```

### 3c. Thinking (`reasoning_effort`), SSE Streaming, Tool Call & Prefix Cache Checks
- Test `reasoning_effort`: `"off"`, `"low"`, `"high"`, `"xhigh"` and `enable_thinking: false` + `preserve_thinking: true`.
- Verify `<think>` / `</think>` routes to `reasoning_content` SSE deltas and `<tool_call>` populates `tool_calls`.
- Send a 2-turn conversation and verify `[prefix-cache] hit ... via slot 0` (63.09 MiB GDN+PLE host checkpoint restore in ~3–6 ms).
- Verify `--kv-kvarn` halves QSA KV cache VRAM footprint at `64K` / `256K` context.

### 3d. Throughput & Long-Context NIAH
- Measure `c1` decode tok/s (`--mtp-depth 0`) vs MTP speculative decode (`--mtp-depth 2` / `--mtp-depth 3`, with and without `--mtp-shortlist 65536`).
- Measure `pp512` / `pp2048` prefill tok/s (FP16 and `--fp8-prefill`).
- Run `64K` and `256K` NIAH passkey retrieval tests to confirm QSA block indexer (`top-512` GPU radix select) + GDN WY chunked prefill accuracy.

## Status after CPU Reference Bisection & GPU Verification (2026-12-05)
- **Root Cause Found & Fixed via upstream `llama.cpp` (`qwen4exp.cpp` / `ggml-cpu/ops.cpp`) CPU bisection:**
  - `gdn_recurrence_decode_f32` used `qk_h = h >> 1` instead of upstream GGML's tiled `qk_h = h & 15u` (`ik1 = iv1 % nek1`).
  - `qsa_sparse_flashdecode_{q4_0,kvarn}` dereferenced `sel_blks` without a null check during dense MTP `blk.40` (no indexer).
- **Verified GPU Results on RX 9060 XT 16 GB (Linux ROCm/KFD):**
  - **ISA Audit:** `kernels/qwen4_decode.hsaco` **36/36 kernels, 0 B scratch spills, max 70 VGPRs** (`<= 72`).
  - **Load & Memory:** `Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-Abliterated` (`14.17 GiB` shard 1 + `10.73 GiB` shard 2 PLE) loads in **1.77 s** at **15,130 MiB VRAM** (`ctx=32768`, **0 MiB GPU** used by the `10,986 MiB` host-`mmap` PLE table, **0 GTT spill**).
  - **Logit Parity vs `llama.cpp` (`llama-eval-callback` CPU):** `hc_init`, `blk.0` GDN, `blk.1` PLE, `result_norm`, and `result_output` match closely on 1-token and 4-token prompts (`"The capital of France"` -> `argmax = 369` `" is"`).
  - **Coherent Generation (`c1`, Q4_0 KV):**
    - `"What is the capital of France?"` (`reasoning_effort="off"`): accurate answer (`"The capital of France is **Paris**..."`, `finish_reason="stop"`, **42.7 tok/s**).
    - `"Write a Zig function binarySearch."` (`reasoning_effort="off"`): clean idiomatic Zig code (**50.1 tok/s**, prefix cache hit `11/30` via slot 0).
    - `"What is 17 * 23?"` (`reasoning_effort="low"`): clean `<think>` -> `reasoning_content` (`340 + 51 = 391`, **47.5 tok/s**).
  - **MTP `blk.40` (`--mtp-quant iq2_xs --mtp-depth 2`):** loads in **2.07 s** at **15,310 MiB VRAM** (`ctx=16384`), generates cleanly with zero GPU faults.
  - **Inkling-2-Mini Zero-Regression:** `main` **59.83 tok/s** (`15,016 MiB`), `bench_dflash2` (`IQ4_NL`) Code **91.34 tok/s** (`128/128` parity, `14,584 MiB`), `run_niah 8192 50 839247` **pass=true** (`1,167.2 tok/s`), `server-linux` **101.1 tok/s**.
- **Verified GPU Upgrades (2026-12-05):**
  1. **2-bit `--kv-kvarn` (`qsa_qkv_rope_store_kvarn` [34 VGPRs, 0 spills] + `qsa_sparse_flashdecode_kvarn` [48 VGPRs, 0 spills]):** **65,536 (64K) context** fits in **15,140–15,150 MiB VRAM** (same footprint as 32K Q4_0), **50.5 tok/s** decode, exact chain-of-thought math (`17 * 23 = 391`), and exact 685-token passkey retrieval (`839247`).
  2. **MTP `blk.40` (branchless SWAR `IQ3_S`/`IQ3_XXS`, `Q4_0` dense/MoE kernel, 8192-wide `nextn.hnorm`, `M=2..4` QSA verify, `output_hc` stride fix, hole-free `mtp_k_cache`, SoA `total_rows` `Q6_K` shortlist, zero-replay `m=0` GDN snapshot):**
     - `--mtp-depth 1 --mtp-shortlist 65536`: **`mtp_acc = 60/68 (88.2%)`**, **66.5 tok/s** (**+33% over c1 50 tok/s**, clean Zig code).
     - `--mtp-depth 2 --mtp-shortlist 65536`: **`mtp_acc = 71/112 (63.4%)`**.
  3. **Wave32 WMMA + Hoisted-SWAR Grouped-MoE Chunk-128 HIP-Graph Prefill (`kernels/qwen4_prefill.hsaco` [7/7 kernels, 0 spills, max 104 VGPRs] + `qwen4_moe_group_sort_u32` + hoisted SWAR `qwen4_moe_grouped_q34_q8_1` [90 VGPRs, 0 spills], `15,244 MiB` VRAM at 64K `--kv-kvarn`, 0 GTT spill):**
     - `pp2048+` (`2,130` new tokens): **289.9 tok/s** (**7.4× faster** than single-token prefill), exact passkey `519402`.
     - `pp512+` (`674` new tokens): **282.1 tok/s** (**7.2× faster**), exact passkey `839247`.
     - `8K NIAH` (`7,861` tokens, 50% depth, 64K `--kv-kvarn`): **100% exact passkey `742918`**.
     - `M = 4` no-LM-head HIP Graph (`117.6 tok/s`) preserved as tail/fallback.
  - **ISA Audits:** `kernels/qwen4_decode.hsaco` **42/42 kernels, 0 B spills** (all 38 decode kernels `<= 70 VGPRs`); `kernels/qwen4_prefill.hsaco` **7/7 kernels, 0 B spills, max 104 VGPRs** (`<= 128`).
- **Verified Decode `100+ tok/s` & Prefill `1,000+ tok/s` Hill-Climb (2026-12-05):**
  - **Decode Optimizations (`kernels/qwen4_decode.c`, `src/qwen4_engine.zig`):**
    - Wide subwave32 `uint4` GEMVs (`qwen4_gemv_bf16_f32_wide` [37 VGPRs, 0 spills], `qwen4_gemv_q8_0_q8_1_wide` [36 VGPRs, 0 spills]) + warp-parallel `qwen4_moe_topk_f32` [34 VGPRs, 0 spills] to eliminate 1-WG MoE router and 5-WG `hc_down_inject` CU starvation.
    - M-hoisted fused `hc_up_mix_gemv_q8_0_q8_1` [19 VGPRs, 0 spills] (eliminates 80 launches + `d_hc_up` DRAM traffic), hoisted `uint4` `qwen4_gemv_q5_k_q8_1` + vectorized `uint4` `Q4_K` metadata, LDS-cached LUT fused `qwen4_moe_gate_up_swiglu_q34_q8_1` [69 VGPRs, 0 spills] and `qwen4_moe_down_reduce_q34_q8_1` [80 VGPRs, 0 spills], register-kept `gdn_recurrence_decode_f32` (`grid_y = 8`, 0 spills), and HIP-Graph-captured `draftMtpTokens` + `updateMtpKvFromR` (skipping unused `qsa_wq`).
    - **`c1` decode median (7×32 tok, `bench_qwen4`):** **74.63 tok/s** (peak **75.17 tok/s**, `13.40 ms/tok` — **+49.3%** over `50.00 tok/s`).
    - **MTP `depth=1` (`--mtp-shortlist 65536 --spec dflash2 --kv-kvarn --ctx 16384`, 6 warm prompts):** **104.1 tok/s median**, **110.6 tok/s peak** (`98.0–110.6 tok/s`, `73.9–86.0%` acceptance, clean coherent output).
  - **Prefill Optimizations (`kernels/qwen4_prefill.c`, `src/qwen4_engine.zig`):**
    - Vectorized `uint4` Wave32 FP16 WMMA (`qwen4_gemm_f16_wmma` [81 VGPRs, 0 spills] + small-N `qwen4_gemm_f16_wmma_sm` [36 VGPRs, 0 spills]), 8-elem/thread coalesced `qwen4_dequant_soa_to_f16` [23 VGPRs, 0 spills], single-pass `grid_z=4` `qwen4_qsa_block_sparse_wmma` [103 VGPRs, 0 spills], Wave32 FP16 WMMA grouped MoE with inline LDS `IQ3_S`/`IQ3_XXS` dequant (`qwen4_moe_grouped_iq3_wmma`, `M_tile=32`, 81 VGPRs, 0 spills, 0 extra VRAM) + `qwen4_swiglu_to_f16` [10 VGPRs, 0 spills], exact FP32 LDS-cached 4×-parallel `qwen4_gdn_wy_chunk64_wmma` (`grid = (32, 4, 1)`, 65 VGPRs, 0 spills), and `C = 256` HIP-Graph chunked prefill.
    - **`pp512` warm prefill (`bench_qwen4`):** **1,070.3 tok/s** (`513 tok in 479.3 ms` — **3.8×** over `282.1 tok/s`).
    - **`pp2048` warm prefill (`bench_qwen4`):** **1,028.0 tok/s** (`2,049 tok in 1,993.3 ms` — **3.5×** over `289.9 tok/s`).
    - **Passkey & NIAH Verification (`server-linux --ctx 65536 --kv-kvarn`, `15,306 MiB` VRAM, 0 GTT spill):** `pp512+` (`839247`), `pp2048+` (`519402`), and `8K NIAH` (`742918`) all **100% PASS**.
  - **ISA Audits & Inkling-2-Mini Zero-Regression:** `kernels/qwen4_decode.hsaco` **0 spills**, `kernels/qwen4_prefill.hsaco` **10/10 kernels, 0 spills, max 103 VGPRs**, **0 forbidden `gfx1250` instructions**. `kernels/inkling_*` & `kernels/dflash2.c` untouched; Inkling-2-Mini `c1` **59.54 tok/s**, `bench_dflash2` Code **91.80 tok/s (`128/128` parity)**.
