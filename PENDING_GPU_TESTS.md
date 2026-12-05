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

## Status after first GPU boot (2026-12-05)
- Qwen4 loads (~2-5 s, 15.1 GiB VRAM, PLE table 10,986 MiB in host RAM), serves HTTP, decodes ~40-53 tok/s (c1, no MTP).
- **Output is NOT yet correct** (topical but degenerate text). Fixed so far: PLE layout (shared V, BF16 conv1d, per-stream norms), real GGUF KV key names, Q5_K and IQ3_XXS kernels, server/keepalive crash on the Qwen4 path, RoPE pairing switched to rotate_half (i, i+32) (unverified).
- Next: needs a reference (llama.cpp b12973+ with qwen4exp) to diff per-layer residual stats / logits. Suspects: RoPE pairing, GDN key-head mapping (v/2 vs v%16), GDN qkv/ba channel order, IQ3_S/Q5_K dot kernels, HC math, MoE router/shared gate.
