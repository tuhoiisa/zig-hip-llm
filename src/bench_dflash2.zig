const std = @import("std");
const gguf = @import("gguf.zig");
const tokenizer = @import("tokenizer.zig");
const engine = @import("engine.zig");
const dflash2 = @import("dflash2.zig");
const suffix = @import("suffix.zig");

extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *i64) callconv(.winapi) std.os.windows.BOOL;
extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *i64) callconv(.winapi) std.os.windows.BOOL;

fn nowNs() u64 {
    var cnt: i64 = 0;
    var freq: i64 = 0;
    _ = QueryPerformanceCounter(&cnt);
    _ = QueryPerformanceFrequency(&freq);
    return @intCast(@divTrunc(@as(i128, cnt) * 1_000_000_000, @as(i128, freq)));
}

fn benchOne(
    alloc: std.mem.Allocator,
    eng: *engine.Engine,
    draft: *dflash2.DFlash2Draft,
    tok: *const tokenizer.Tokenizer,
    label: []const u8,
    prompt: []const u8,
    n_max: usize,
    gen_len: usize,
) !void {
    const prompt_ids = try tok.encode(alloc, prompt);

    // 1. Plain greedy reference
    try eng.resetState();
    var next_tok: u32 = 0;
    for (prompt_ids) |pid| next_tok = try eng.stepToken(pid);
    const ref_tokens = try alloc.alloc(u32, gen_len);
    ref_tokens[0] = next_tok;
    for (1..gen_len) |i| {
        ref_tokens[i] = try eng.stepToken(ref_tokens[i - 1]);
    }

    // 2. DFlash2 speculative decode
    try eng.resetState();
    var cur_pos: u32 = 0;
    var last_out_tok: u32 = 0;
    while (cur_pos < prompt_ids.len) {
        const chunk_len: usize = @min(8, prompt_ids.len - cur_pos);
        var tmp_out: [8]u32 = undefined;
        const is_last = (cur_pos + chunk_len == prompt_ids.len);
        try eng.runBlock(
            cur_pos,
            prompt_ids[cur_pos .. cur_pos + chunk_len],
            true,
            if (is_last) eng.k.gemm_m4_q6_k else null,
            if (is_last) tmp_out[0..chunk_len] else null,
        );
        try draft.injectContext(eng.d_p_taps, @intCast(chunk_len), @intCast(chunk_len), cur_pos);
        if (is_last) last_out_tok = tmp_out[chunk_len - 1];
        cur_pos += @intCast(chunk_len);
    }
    if (false) {
        var cp: u32 = 0;
        while (cp < prompt_ids.len) {
            const chunk_len: usize = @min(8, prompt_ids.len - cp);
            try eng.runBlock(cp, prompt_ids[cp .. cp + chunk_len], true, null, null);
            try draft.injectContext(eng.d_p_taps, @intCast(chunk_len), @intCast(chunk_len), cp);
            cp += @intCast(chunk_len);
        }
    }

    const spec_tokens = try alloc.alloc(u32, gen_len);
    var sfx = suffix.SuffixMatcher.init(alloc);
    defer sfx.deinit();
    for (prompt_ids) |pid| try sfx.push(pid);
    try sfx.push(last_out_tok);
    var generated: usize = 0;
    var anchor: u32 = last_out_tok;
    spec_tokens[generated] = anchor;
    generated += 1;

    var total_accepted: usize = 0;
    var steps: usize = 0;
    const m_verify: usize = n_max + 1;
    var ns_draft: u64 = 0;
    var ns_verify: u64 = 0;
    var ns_rb: u64 = 0;
    var ns_inj: u64 = 0;

    eng.save_conv_ckpts = true;
    const t0 = nowNs();
    while (generated < gen_len) {
        const td0 = nowNs();
        var drafts: [7]u32 = undefined;
        if (sfx.draft(drafts[0..n_max]) == 0) {
            try draft.draftBlock(anchor, cur_pos, drafts[0..n_max]);
        }
        ns_draft += nowNs() - td0;

        var block_in: [8]u32 = undefined;
        block_in[0] = anchor;
        for (0..n_max) |i| block_in[i + 1] = drafts[i];

        const tv0 = nowNs();
        var verify_out: [8]u32 = undefined;
        if (m_verify == 8) {
            try eng.verifyBlock8Graph(cur_pos, &block_in, eng.k.gemm_m4_q6_k, &verify_out);
        } else if (m_verify == 4) {
            try eng.verifyBlock4Graph(cur_pos, block_in[0..4], eng.k.gemm_m4_q6_k, verify_out[0..4]);
        } else {
            try eng.runBlock(cur_pos, block_in[0..m_verify], true, eng.k.gemm_m4_q6_k, verify_out[0..m_verify]);
        }
        ns_verify += nowNs() - tv0;

        var n_accept: usize = 0;
        while (n_accept < n_max and verify_out[n_accept] == drafts[n_accept]) : (n_accept += 1) {}
        total_accepted += n_accept;
        steps += 1;

        for (0..n_accept) |i| {
            try sfx.push(drafts[i]);
            if (generated < gen_len) {
                spec_tokens[generated] = drafts[i];
                generated += 1;
            }
        }
        const bonus = verify_out[n_accept];
        try sfx.push(bonus);
        if (generated < gen_len) {
            spec_tokens[generated] = bonus;
            generated += 1;
        }
        const tr0 = nowNs();
        if (n_accept < n_max) {
            try eng.restoreConvHistCheckpoint(n_accept);
        }
        ns_rb += nowNs() - tr0;
        const ti0 = nowNs();
        try draft.injectContext(eng.d_p_taps, @intCast(n_accept + 1), @intCast(m_verify), cur_pos);
        ns_inj += nowNs() - ti0;
        cur_pos += @intCast(n_accept + 1);
        anchor = bonus;
    }
    const dt_s: f64 = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
    eng.save_conv_ckpts = false;
    std.debug.print("  [profile/step] draft={d:.2}ms verify={d:.2}ms rb={d:.2}ms inj={d:.2}ms\n", .{
        @as(f64, @floatFromInt(ns_draft)) / (@as(f64, @floatFromInt(steps)) * 1e6),
        @as(f64, @floatFromInt(ns_verify)) / (@as(f64, @floatFromInt(steps)) * 1e6),
        @as(f64, @floatFromInt(ns_rb)) / (@as(f64, @floatFromInt(steps)) * 1e6),
        @as(f64, @floatFromInt(ns_inj)) / (@as(f64, @floatFromInt(steps)) * 1e6),
    });

        var parity: usize = 0;
    var first_mismatch: ?usize = null;
    for (0..gen_len) |i| {
        if (ref_tokens[i] == spec_tokens[i]) {
            parity += 1;
        } else if (first_mismatch == null) {
            first_mismatch = i;
        }
    }
    if (first_mismatch) |fm| {
        std.debug.print("  [first_mismatch] idx={d} ref={d} spec={d} ref_next={d} spec_next={d}\n", .{
            fm,
            ref_tokens[fm],
            spec_tokens[fm],
            if (fm + 1 < gen_len) ref_tokens[fm + 1] else 0,
            if (fm + 1 < gen_len) spec_tokens[fm + 1] else 0,
        });
    }
    const sf: f64 = @floatFromInt(steps);
    std.debug.print("{s} n_max={d} | {d:.2} tok/s | mean_accept={d:.2}/{d} ({d:.1}%) | parity={d}/{d}\n", .{
        label,
        n_max,
        @as(f64, @floatFromInt(gen_len - 1)) / dt_s,
        @as(f64, @floatFromInt(total_accepted)) / sf,
        n_max,
        100.0 * @as(f64, @floatFromInt(total_accepted)) / (@as(f64, @floatFromInt(n_max)) * sf),
        parity,
        gen_len,
    });
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const model_path = "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf";
    var gf = try gguf.GgufFile.open(alloc, model_path);
    defer gf.close();
    const tok = try tokenizer.Tokenizer.init(alloc, &gf);

    var eng = try engine.Engine.init(alloc, model_path, "kernels/inkling_decode.hsaco", 131072);
    try eng.initPrefill("kernels/inkling_prefill.hsaco");
    var draft = try dflash2.DFlash2Draft.init(alloc, &eng, "models/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf", "kernels/dflash2.hsaco");
    std.debug.print("=== M5 DFlash2 Q8_0 (128K Target KV + SWA-2048 Draft | VRAM: {d} MiB / cap 15565 MiB) ===\n", .{try eng.vramUsedMiB()});

    const json_prompt = "Generate a structured JSON configuration object for a GPU inference server with host, port, model_path, max_ctx, and quantization fields:\n```json\n{\n";
    const code_prompt = "Write a clean Zig function `quicksort(items: []i32) void` with Lomuto partitioning and recursive calls:\n```zig\n";
    const boiler_prompt = "Write a standard TypeScript CRUD repository class `UserRepository` with `findById`, `findAll`, `create`, `update`, and `delete` methods using async/await:\n```typescript\n";

    try benchOne(alloc, &eng, &draft, &tok, "JSON  ", json_prompt, 7, 128);
    try benchOne(alloc, &eng, &draft, &tok, "Code  ", code_prompt, 7, 128);
    try benchOne(alloc, &eng, &draft, &tok, "Boiler", boiler_prompt, 7, 128);
}
