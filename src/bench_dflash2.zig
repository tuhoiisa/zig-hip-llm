const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const tokenizer = @import("tokenizer.zig");
const engine = @import("engine.zig");
const dflash2 = @import("dflash2.zig");
const suffix = @import("suffix.zig");

extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *i64) callconv(.winapi) std.os.windows.BOOL;
extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *i64) callconv(.winapi) std.os.windows.BOOL;

fn nowNs() u64 {
    if (builtin.os.tag == .windows) {
        var cnt: i64 = 0;
        var freq: i64 = 0;
        _ = QueryPerformanceCounter(&cnt);
        _ = QueryPerformanceFrequency(&freq);
        return @intCast(@divTrunc(@as(i128, cnt) * 1_000_000_000, @as(i128, freq)));
    } else {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
    }
}

const BenchResult = struct {
    label: []const u8,
    n_max: usize,
    m_verify: usize,
    draft_ms: f64,
    verify_ms: f64,
    mean_accept: f64,
    accept_pct: f64,
    tok_per_step: f64,
    tok_s: f64,
    parity: usize,
    gen_len: usize,
};

fn benchOne(
    alloc: std.mem.Allocator,
    eng: *engine.Engine,
    draft: *dflash2.DFlash2Draft,
    tok: *const tokenizer.Tokenizer,
    label: []const u8,
    prompt: []const u8,
    n_max: usize,
    gen_len: usize,
) !BenchResult {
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
    try draft.reset();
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
    var sfx = suffix.SuffixMatcher.init(alloc, 6);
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
            try eng.verifyBlockNGraph(8, cur_pos, &block_in, eng.k.gemm_m4_q6_k, &verify_out);
        } else if (m_verify == 6) {
            try eng.verifyBlockNGraph(6, cur_pos, block_in[0..6], eng.k.gemm_m4_q6_k, verify_out[0..6]);
        } else if (m_verify == 5) {
            try eng.verifyBlockNGraph(5, cur_pos, block_in[0..5], eng.k.gemm_m4_q6_k, verify_out[0..5]);
        } else if (m_verify == 4) {
            try eng.verifyBlockNGraph(4, cur_pos, block_in[0..4], eng.k.gemm_m4_q6_k, verify_out[0..4]);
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
    const draft_ms = @as(f64, @floatFromInt(ns_draft)) / (sf * 1e6);
    const verify_ms = @as(f64, @floatFromInt(ns_verify)) / (sf * 1e6);
    const mean_accept = @as(f64, @floatFromInt(total_accepted)) / sf;
    const accept_pct = 100.0 * @as(f64, @floatFromInt(total_accepted)) / (@as(f64, @floatFromInt(n_max)) * sf);
    const tok_s = @as(f64, @floatFromInt(gen_len - 1)) / dt_s;
    std.debug.print("{s} n_max={d} | {d:.2} tok/s | mean_accept={d:.2}/{d} ({d:.1}%) | parity={d}/{d}\n", .{
        label,
        n_max,
        tok_s,
        mean_accept,
        n_max,
        accept_pct,
        parity,
        gen_len,
    });
    return .{
        .label = label,
        .n_max = n_max,
        .m_verify = m_verify,
        .draft_ms = draft_ms,
        .verify_ms = verify_ms,
        .mean_accept = mean_accept,
        .accept_pct = accept_pct,
        .tok_per_step = mean_accept + 1.0,
        .tok_s = tok_s,
        .parity = parity,
        .gen_len = gen_len,
    };
}

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var n_max_opt: usize = 4;
    var do_sweep = false;
    var spin_wait = (builtin.os.tag == .windows);
    var draft_path: [:0]const u8 = "models/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf";
    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--sweep")) {
            do_sweep = true;
        } else if (std.mem.eql(u8, arg, "--no-spin-wait")) {
            spin_wait = false;
        } else if (std.mem.eql(u8, arg, "--spin-wait")) {
            spin_wait = true;
        } else if (std.mem.eql(u8, arg, "--n-max")) {
            if (args_it.next()) |v| {
                n_max_opt = std.fmt.parseInt(usize, v, 10) catch 4;
                if (n_max_opt < 1 or n_max_opt > 7) n_max_opt = 4;
            }
        } else if (std.mem.eql(u8, arg, "--draft")) {
            if (args_it.next()) |v| draft_path = v;
        }
    }

    const model_path = "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf";
    var gf = try gguf.GgufFile.open(alloc, model_path);
    defer gf.close();
    const tok = try tokenizer.Tokenizer.init(alloc, &gf);

    var eng = try engine.Engine.init(alloc, model_path, "kernels/inkling_decode.hsaco", 131072);
    eng.spin_wait = spin_wait;
    var draft = try dflash2.DFlash2Draft.init(alloc, &eng, draft_path, "kernels/dflash2.hsaco");
    try eng.initPrefill("kernels/inkling_prefill.hsaco");
    std.debug.print("=== M5 DFlash2 ({s} | 128K Target KV + SWA-2048 Draft | VRAM: {d} MiB / cap 15565 MiB) ===\n", .{ draft_path, try eng.vramUsedMiB() });

    const json_prompt = "Generate a structured JSON configuration object for a GPU inference server with host, port, model_path, max_ctx, and quantization fields:\n```json\n{\n";
    const code_prompt = "Write a clean Zig function `quicksort(items: []i32) void` with Lomuto partitioning and recursive calls:\n```zig\n";
    const boiler_prompt = "Write a standard TypeScript CRUD repository class `UserRepository` with `findById`, `findAll`, `create`, `update`, and `delete` methods using async/await:\n```typescript\n";

    const suites = [_]struct { name: []const u8, prompt: []const u8 }{
        .{ .name = "Code", .prompt = code_prompt },
        .{ .name = "JSON", .prompt = json_prompt },
        .{ .name = "Boiler", .prompt = boiler_prompt },
    };

    const sweep_ns = [_]usize{ 3, 4, 5, 7 };
    const single_ns = [_]usize{n_max_opt};
    const ns_to_run: []const usize = if (do_sweep) &sweep_ns else &single_ns;

    var results: std.ArrayList(BenchResult) = .empty;
    for (suites) |s| {
        for (ns_to_run) |nm| {
            const res = try benchOne(alloc, &eng, &draft, &tok, s.name, s.prompt, nm, 128);
            try results.append(alloc, res);
        }
    }

    std.debug.print("\n| Suite | n_max (M) | draft_ms | verify_ms | mean_accept | tok_per_step | tok/s | greedy_parity |\n", .{});
    std.debug.print("| --- | --- | --- | --- | --- | --- | --- | --- |\n", .{});
    for (results.items) |r| {
        std.debug.print("| {s} | {d} ({d}) | {d:.2} | {d:.2} | {d:.2}/{d} ({d:.1}%) | {d:.2} | {d:.2} | {d}/{d} |\n", .{
            r.label, r.n_max, r.m_verify, r.draft_ms, r.verify_ms,
            r.mean_accept, r.n_max, r.accept_pct, r.tok_per_step, r.tok_s,
            r.parity, r.gen_len,
        });
    }
}
