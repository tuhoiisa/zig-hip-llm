# zig-hip-llm

A zero-dependency **Zig + native AMDGPU C (`gfx1200` / RDNA 4)** LLM inference engine built from scratch for the `inkling2_loop` architecture on **Windows 11 WDDM** (`amdhip64_7.dll`).

## Highlights

- **Zero third-party runtime dependencies:** Pure Zig host (`CreateFileMappingA` zero-copy GGUF loader, GPT-2 byte-level BPE tokenizer, dynamic `amdhip64_7.dll` HIP ABI bindings, HIP Graph capture/replay) + bare-metal AMDGPU C kernels compiled directly to `.hsaco` via `zig clang` + `zig ld.lld`.
- **Dual-Wavefront RDNA 4 (`gfx1200`) Architecture:**
  - **Wave64 (`-mwavefrontsize64`)** decode GEMV/MMVQ kernels (`Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`) with `uint32`/`float4` vectorized loads and HIP Graph replay (`hipGraphExec_t`) to eliminate WDDM per-kernel launch overhead.
  - **Wave32 (`-mno-wavefrontsize64`)** prefill kernels using RDNA 4 `v_wmma_f32_16x16x16_f16` matrix cores, grouped MoE prefill (`moe_group_experts_prefill` + `moe_grouped_*_prefill`), and tiled FlashAttention-2 (`attn_rel_prefill_q4_0`).
- **256K Context in 16 GB VRAM:** `Q4_0` KV cache on the 8 full-attention slots + FP16 on the 40 sliding-window (`1024`) slots fits **262,144 tokens** inside **15,207 MiB** VRAM (under the 15.2 GiB / 15,565 MiB WDDM cap).

> **Note:** This engine currently targets the `inkling2_loop` architecture (`Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf`). You must download the GGUF model separately into `models/`.

## Hardware & Roofline (`RX 9060 XT 16 GB`, `gfx1200`)

| Metric | Value | Notes |
| --- | --- | --- |
| GPU | AMD Radeon RX 9060 XT 16 GB | 32 CUs, `gfx1200` (RDNA 4), `HIP_VISIBLE_DEVICES=0` |
| Measured D2D Bandwidth | **283.5 GB/s** | Median of 11 runs (88.6% of 320 GB/s spec) |
| Active Bytes / Token (short ctx) | **3.111 GB** | 1.322 GB dense + 1.409 GB (8/128 experts) + 0.380 GB LM head |
| Practical `c1` Decode Ceiling | **91.12 tok/s** | `283.5 GB/s / 3.111 GB` |

## Verified Benchmarks

| Benchmark | Result | VRAM | Gate / Notes |
| --- | --- | --- | --- |
| Single-stream Decode (`c1`) | **65.09 tok/s** (median) | 14,911 MiB | HIP Graph (`927` kernel nodes, `0` memcpy), pinned `token_embd`, BF16 ctrl/router, SoA `uint4` |
| Prefill `pp512` | **1,214.10 tok/s** (median) | 15,305 MiB | Fused Dequant-WMMA (`M_chunk=1024`, `M_tile=64` MoE, `12/12` decode parity) |
| Prefill `pp512` (`--fp8-prefill`) | **1,356.10 tok/s** (median) | 15,305 MiB | `1x128` block-scaled Double-K (`K=32`) FP8 WMMA (`12/12` parity, `8K NIAH` PASS `1,260.0 tok/s`) |
| Prefill `pp2048` | **1,271.16 tok/s** (median) | 15,305 MiB | Fused Dequant-WMMA + 3-warp GQA-shared FlashAttention |
| Prefill `pp2048` (`--fp8-prefill`) | **1,373.95 tok/s** (median) | 15,305 MiB | `1x128` block-scaled Double-K (`K=32`) FP8 WMMA (`12/12` decode parity) |
| 8K NIAH (`ctx=8192`, 50% depth) | **1,207.9 tok/s** (6.8s) | 15,305 MiB | **PASS** (FP8: **1,260.0 tok/s**, 6.5s, exact passkey recall) |
| 128K NIAH (`ctx=131072`, 50% depth) | **890.7 tok/s** (147.2s) | 15,305 MiB | **PASS** (9.63x faster than baseline `1,417.1s`) |
| 256K NIAH (`ctx=256000`, ~98% depth) | **55.8 tok/s** (4587.4s) | 15,207 MiB | **PASS** (exact passkey recall) |
| DSpark Q4_0 Speculative (JSON, `n_max=3`) | **57.28 tok/s** (`54.9%` accept) | 15,448 MiB | **PASS** (`128/128` parity, `34.86 ms` verify) |
| DSpark Q4_0 Speculative (Code, `n_max=2`) | **58.44 tok/s** (`55.8%` accept) | 15,207 MiB | **PASS** (`128/128` parity, 256K KV) |
| DFlash2 Q8_0 Speculative (Code, `n_max=7`) | **91.92 tok/s** (`47.6%` accept) | 14,298 MiB | **PASS** (`128/128` parity, `40.48 ms` verify, `5.41 ms` draft, 128K KV) |
| DFlash2 IQ4_NL Speculative (Code, `n_max=4`, Linux ROCm) | **89.57 tok/s** (`65.3%` accept) | 14,584 MiB | **PASS** (`128/128` parity, `5.12 ms` draft, `-206 MiB` VRAM vs Q8_0, 128K KV) |
| DFlash2 Q8_0 Speculative (JSON, `n_max=7`) | **78.02 tok/s** (`38.4%` accept) | 14,298 MiB | `40.86 ms` verify, `5.48 ms` draft, 128K KV |
| DFlash2 Q8_0 Speculative (Boiler, `n_max=7`) | **67.00 tok/s** (`31.8%` accept) | 14,298 MiB | **PASS** (`128/128` parity, `41.87 ms` verify, `5.34 ms` draft, 128K KV) |

## Build & Run

Requires Zig 0.17.1+ and AMD Adrenalin / ROCm HIP runtime (`amdhip64_7.dll` in `System32` on Windows, or `libamdhip64.so` on Linux ROCm).

1. Place `Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf` in `models/`.
2. Compile the Wave64 decode and Wave32 prefill `.hsaco` kernel modules:

```powershell
# Wave64 decode kernels
zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mwavefrontsize64 -O3 -c kernels/inkling_decode.c -o kernels/inkling_decode.o
zig ld.lld -shared kernels/inkling_decode.o -o kernels/inkling_decode.hsaco

# Wave32 prefill kernels
zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mno-wavefrontsize64 -O3 -c kernels/inkling_prefill.c -o kernels/inkling_prefill.o
zig ld.lld -shared kernels/inkling_prefill.o -o kernels/inkling_prefill.hsaco

# DFlash2 speculative draft kernels
zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mwavefrontsize64 -O3 -c kernels/dflash2.c -o kernels/dflash2.o
zig ld.lld -shared kernels/dflash2.o -o kernels/dflash2.hsaco
```

3. Run decode, prefill benchmarks, or Needle-in-a-Haystack (isolating the discrete GPU with `HIP_VISIBLE_DEVICES=0`):

```powershell
$env:HIP_VISIBLE_DEVICES = "0"

# Decode benchmark / generation
zig run -O ReleaseFast src/main.zig

# Wave32 prefill parity + pp512/pp2048 benchmark
zig run -O ReleaseFast src/bench_prefill_niah.zig

# Needle-in-a-Haystack (ctx_len, depth_pct, passkey)
zig run -O ReleaseFast src/run_niah.zig -- 8192 50 839247

# DFlash2 Q8_0 speculative decode benchmark (requires Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf in models/)
zig run -O ReleaseFast src/bench_dflash2.zig
```

## OpenAI-Compatible HTTP Server

Zero-dependency OpenAI-compatible server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with SSE streaming, real sampling, lossless DFlash2 rejection sampling, SWA-2048-safe multi-turn prefix caching, isolated Aux Slot 1 for short title/summary requests, adaptive DFlash2 <-> `c1` switching, `o200k_base` UTF-8 tokenization, and Windows WDDM 8-second VRAM keep-alive):

```powershell
$env:HIP_VISIBLE_DEVICES = "0"

# Build & run with DFlash2 IQ4_NL/Q8_0 + 128K target KV (~14.6 GiB VRAM)
# Windows:
zig build-exe -O ReleaseFast src/server.zig -femit-bin=zig-out/server.exe
./zig-out/server.exe --host 127.0.0.1 --port 8080

# Linux ROCm (pass -lc for glibc dlopen/dlsym on libamdhip64.so):
HIP_VISIBLE_DEVICES=0 zig build-exe -O ReleaseFast -lc src/server.zig -femit-bin=zig-out/server-linux
HIP_VISIBLE_DEVICES=0 ./zig-out/server-linux --host 127.0.0.1 --port 8080 --fp8-prefill

# Or c1-only with 256K target KV (~14.8 GiB VRAM)
./zig-out/server.exe --no-draft --host 127.0.0.1 --port 8080
```

Client configuration (Zed / OpenCode / Open WebUI):
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model ID:** `Inkling-2-Mini`
- **API Key:** any non-empty placeholder (e.g. `local`)

## Third-Party Notices

The `IQ3_S`, `IQ3_XXS`, and `IQ4_NL` quantization lookup tables and block layouts in `kernels/inkling_decode.c` and `kernels/inkling_prefill.c` are derived from `ggml` / `llama.cpp` (MIT License). RDNA 4 (`gfx1200`) kernel optimization analysis also references `llama-cpp-rdna-boosts` (MIT License).

## License

MIT License — see [LICENSE](LICENSE).
