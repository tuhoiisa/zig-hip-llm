const std = @import("std");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const tokenizer = @import("tokenizer.zig");
const engine = @import("engine.zig");
const dspark = @import("dspark.zig");

extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *i64) callconv(.winapi) std.os.windows.BOOL;
extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *i64) callconv(.winapi) std.os.windows.BOOL;

fn nowNs() u64 {
    var cnt: i64 = 0;
    var freq: i64 = 0;
    _ = QueryPerformanceCounter(&cnt);
    _ = QueryPerformanceFrequency(&freq);
    return @intCast(@divTrunc(@as(i128, cnt) * 1_000_000_000, @as(i128, freq)));
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const model_path = "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf";
    const dspark_path = "models/dspark-Inkling-2-Mini-Q4_0.gguf";
    const dec_hsaco = "kernels/inkling_decode.hsaco";
    const pre_hsaco = "kernels/inkling_prefill.hsaco";
    const dsp_hsaco = "kernels/dspark.hsaco";

    var gf = try gguf.GgufFile.open(alloc, model_path);
    defer gf.close();
    const tok = try tokenizer.Tokenizer.init(alloc, &gf);

    var eng = try engine.Engine.init(alloc, model_path, dec_hsaco, 262144);
    try eng.initPrefill(pre_hsaco);
    var draft = try dspark.DsparkDraft.init(alloc, &eng, dspark_path, dsp_hsaco);
    const vram_mib = try eng.vramUsedMiB();
    std.debug.print("Loaded Target + DSpark Q4_0 | VRAM: {d} MiB (cap 15565 MiB)\n", .{vram_mib});

    const prompt_str = "Write a detailed technical explanation of how RDNA 4 Wave64 GEMV kernels achieve high GDDR6 memory bandwidth on AMD Radeon RX 9060 XT:";
    const prompt_ids = try tok.encode(alloc, prompt_str);
    const gen_len: usize = 64;

    // 1. Reference greedy decode (target-only)
    try eng.resetState();
    var ref_next = try eng.prefill(prompt_ids);
    var ref_tokens: [gen_len]u32 = undefined;
    ref_tokens[0] = ref_next;
    for (1..gen_len) |i| {
        ref_next = try eng.stepToken(ref_next);
        ref_tokens[i] = ref_next;
    }

    // 2. DSpark speculative decode (with exact KV + shortconv rollback)
    try eng.resetState();
    // Prefill prompt in blocks <= 8 so all prompt taps are injected into DSpark KV cache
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
            if (is_last) draft.dk.gemm_q6_k_m8 else null,
            if (is_last) tmp_out[0..chunk_len] else null,
        );
        try draft.injectContext(eng.d_p_taps, @intCast(chunk_len), cur_pos);
        if (is_last) last_out_tok = tmp_out[chunk_len - 1];
        cur_pos += @intCast(chunk_len);
    }

    var spec_tokens: [gen_len]u32 = undefined;
    var generated: usize = 0;
    var anchor: u32 = last_out_tok;
    spec_tokens[generated] = anchor;
    generated += 1;

    var total_drafted: usize = 0;
    var total_accepted: usize = 0;
    var steps: usize = 0;

    const t0 = nowNs();
    while (generated < gen_len) {
        var drafts: [7]u32 = undefined;
        try draft.draftBlock(anchor, cur_pos, &drafts);

        var block_in: [8]u32 = undefined;
        block_in[0] = anchor;
        for (0..7) |i| block_in[i + 1] = drafts[i];

        try eng.snapshotConvHist();
        var verify_out: [8]u32 = undefined;
        try eng.runBlock(cur_pos, &block_in, true, draft.dk.gemm_q6_k_m8, &verify_out);

        var n_accept: usize = 0;
        while (n_accept < 7 and verify_out[n_accept] == drafts[n_accept]) : (n_accept += 1) {}

        total_drafted += 7;
        total_accepted += n_accept;
        steps += 1;

        // Commit accepted tokens + bonus token
        for (0..n_accept) |i| {
            if (generated < gen_len) {
                spec_tokens[generated] = drafts[i];
                generated += 1;
            }
        }
        const bonus = verify_out[n_accept];
        if (generated < gen_len) {
            spec_tokens[generated] = bonus;
            generated += 1;
        }

        if (n_accept < 7) {
            // Rollback shortconv and replay only the n_accept + 1 committed tokens
            try eng.restoreConvHist();
            try eng.runBlock(cur_pos, block_in[0 .. n_accept + 1], true, null, null);
        }

        // Inject committed taps [0..n_accept+1] into draft KV cache
        // Note: d_p_taps is [4, M, dim], where M = n_accept + 1 (if replayed) or 8 (if full accept)
        try draft.injectContext(eng.d_p_taps, @intCast(n_accept + 1), cur_pos);
        cur_pos += @intCast(n_accept + 1);
        anchor = bonus;
    }
    const dt_s: f64 = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;

    var matches: usize = 0;
    for (0..gen_len) |i| {
        if (ref_tokens[i] == spec_tokens[i]) matches += 1;
    }
    std.debug.print("DSpark Speculative Decode: {d} tok in {d:.3}s = {d:.2} tok/s | accept={d:.2}/7 ({d:.1}%) | parity={d}/{d}\n", .{
        gen_len - 1,
        dt_s,
        @as(f64, @floatFromInt(gen_len - 1)) / dt_s,
        @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(steps)),
        100.0 * @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(total_drafted)),
        matches,
        gen_len,
    });
    std.debug.print("  Ref : ", .{});
    for (ref_tokens[0..24]) |id| std.debug.print("{s}", .{try tok.decodeToken(alloc, id)});
    std.debug.print("\n  Spec: ", .{});
    for (spec_tokens[0..24]) |id| std.debug.print("{s}", .{try tok.decodeToken(alloc, id)});
    std.debug.print("\n", .{});
}
