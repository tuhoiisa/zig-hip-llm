# Theoretical Ceilings — Inkling-2-Mini-APEX-I-MiniPlus-V2.1 (`inkling2_loop`) on AMD Radeon RX 9060 XT (16 GB GDDR6, `gfx1200`)

## 1. Measured Hardware Baselines (`HIP_VISIBLE_DEVICES=0`, Windows 11 WDDM)
* **Device:** AMD Radeon RX 9060 XT (`gfx1200`, 32 CUs, 16,304 MiB VRAM, 32 MB Infinity Cache)
* **Measured GDDR6 Device-to-Device Copy Bandwidth** (`src/bench_hw.zig`, median of 11 runs):
  * 64 MiB: **290.14 GB/s** (partially Infinity Cache resident)
  * 256 MiB: **283.57 GB/s**
  * 512 MiB: **284.91 GB/s**
  * 1024 MiB: **283.26 GB/s**
  * **Working Practical Bandwidth Ceiling:** **283.5 GB/s** (88.6% of 320 GB/s spec sheet)
* **VRAM Cap:** **15.2 GiB** (15,565 MiB) hard ceiling (leaving ~0.8 GiB for Windows 11 WDDM compositor; zero host-RAM spilling).

---

## 2. Model Byte Breakdown (`Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf`)
* **Architecture:** `inkling2_loop`
  * Physical layers: **24** (`0..23`)
  * Looped layers: `6..17` executed **3×** (`loop.start = 6`, `loop.end = 18`, `loop.count = 3`, `loop.gate_rank = 64`) → **48 logical layers** per token
  * Hidden dim (`n_embd`): **2,304**
  * Attention: `head_dim = 128`, SWA `1024` pattern across layers, relative position bias (`n_relative = 16`, `n_relative_extent = 1024`), short convolutions (`l_cache = 4`), Block Attention Residuals (`attn_res.block_size = 6`)
  * MoE: **128 experts**, **top-8 active**, `expert_ffn = 1152`, `Situ` activation (`beta = 4`, `linear_beta = 25`), `ffn_gate_up_exps` in `IQ3_S`/`IQ3_XXS`, `ffn_down_exps` in `Q5_0`/`IQ4_NL`
  * Vocab: `201,024` padded (`200,058` unpadded), `output.weight` in `Q6_K`, `token_embd.weight` in `Q4_K`
* **Total Model Weight Footprint in VRAM:** **12.075 GiB** (`12.966 GB`)
  * Remaining VRAM budget under 15.2 GiB cap: **3.125 GiB** (for KV cache + shortconv recurrent state + activations + graph workspace).

### Active Bytes Read per Token (c1 Decode, Short Context)
Because layers `6..17` loop 3× and total looped weights (~5.77 GB) far exceed the 32 MB Infinity Cache, each loop iteration streams from GDDR6:
* **Active dense weights** (`attn`, `conv`, `rel`, `res_query`, `router`, `norms`): **1.322 GB**
* **Active MoE experts** (`8 / 128` of routed expert tensors across 48 logical layers): **1.409 GB**
* **LM head** (`output.weight`, `Q6_K`, `2304 × 201024`): **0.380 GB**
* **Total active bytes / token (short context, no KV):** **3.111 GB**

---

## 3. Theoretical Roofline Ceilings

### A. Single-User Decode (`c1`)
| Regime | Active Bytes / Token | Practical Ceiling (@ 283.5 GB/s) | Spec Ceiling (@ 320 GB/s) |
|---|---:|---:|---:|
| **Target only, short ctx (0K)** | 3.111 GB | **91.12 tok/s** | 102.85 tok/s |
| **Target only, 128K ctx (Q4 KV)** | ~3.18–3.25 GB (est. w/ SWA + full-attn KV) | **~87–89 tok/s** | ~98–100 tok/s |
| **DSpark Q4_0 Speculative** (`k=8`, `a=3.0` est.) | `(verify_bytes + draft_bytes) / a` | **~160–190 tok/s** | ~180–215 tok/s |

*(Exact 128K/256K KV bytes/token will be updated once we read `sliding_window_pattern` from the GGUF array.)*

### B. KV Cache Capacity for 256K Context (262,144 tokens)
* With 24 physical layers (SWA layers only need `1024` slots; full-attention layers need `262,144` slots), low-bit quantized KV (Q4/KVarN4 + FP16 tail) easily fits **262,144 tokens in < 1.5 GiB VRAM**, well within the **3.125 GiB** headroom under the **15.2 GiB** cap.
