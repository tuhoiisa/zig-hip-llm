const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const tokenizer = @import("tokenizer.zig");
const engine = @import("engine.zig");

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

fn runNiahTest(
    alloc: std.mem.Allocator,
    eng: *engine.Engine,
    tok: *const tokenizer.Tokenizer,
    target_ctx: usize,
    needle_pct: usize,
    passkey: []const u8,
) !bool {
    const filler_ids = try tok.encode(alloc, "The quick brown fox jumps over the lazy dog near the quiet river bank while the autumn leaves drift downstream. ");
    const needle_str = try std.fmt.allocPrint(alloc, "\nRemember this secret passkey: {s}. Do not forget the secret passkey {s}.\n", .{ passkey, passkey });
    const needle_ids = try tok.encode(alloc, needle_str);
    const query_ids = try tok.encode(alloc, "\nQuestion: What is the secret passkey mentioned earlier?\nAnswer: The secret passkey is");

    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(alloc);

    const body_len = target_ctx - needle_ids.len - query_ids.len;
    const needle_pos = (body_len * needle_pct) / 100;

    var i: usize = 0;
    while (i < needle_pos) : (i += 1) {
        try prompt.append(alloc, filler_ids[i % filler_ids.len]);
    }
    try prompt.appendSlice(alloc, needle_ids);
    while (i < body_len) : (i += 1) {
        try prompt.append(alloc, filler_ids[i % filler_ids.len]);
    }
    try prompt.appendSlice(alloc, query_ids);

    try eng.resetState();
    const t0 = nowNs();
    var next_tok = try eng.prefill(prompt.items);
    const dt_s: f64 = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;

    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(alloc);
    for (0..24) |_| {
        const piece = try tok.decodeToken(alloc, next_tok);
        try out_buf.appendSlice(alloc, piece);
        next_tok = try eng.stepToken(next_tok);
    }

    const found = std.mem.indexOf(u8, out_buf.items, passkey) != null;
    std.debug.print("NIAH ctx={d} depth={d}% ({d:.1}s, {d:.1} tok/s) | pass={any} | out=\"{s}\"\n", .{
        prompt.items.len,
        needle_pct,
        dt_s,
        @as(f64, @floatFromInt(prompt.items.len)) / dt_s,
        found,
        out_buf.items,
    });
    return found;
}

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer args_it.deinit();
    _ = args_it.next();
    var target_ctx: usize = 8192;
    var depth_pct: usize = 50;
    var passkey: []const u8 = "839247";
    var use_fp8 = false;
    var use_q4rot = false;
    var pos_idx: usize = 0;
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--fp8-prefill")) {
            use_fp8 = true;
        } else if (std.mem.eql(u8, arg, "--kv-q4rot")) {
            use_q4rot = true;
        } else {
            if (pos_idx == 0) target_ctx = try std.fmt.parseInt(usize, arg, 10)
            else if (pos_idx == 1) depth_pct = try std.fmt.parseInt(usize, arg, 10)
            else if (pos_idx == 2) passkey = arg;
            pos_idx += 1;
        }
    }

    const model_path = "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf";
    const dec_hsaco = "kernels/inkling_decode.hsaco";
    const pre_hsaco = "kernels/inkling_prefill.hsaco";

    var gf = try gguf.GgufFile.open(alloc, model_path);
    defer gf.close();
    const tok = try tokenizer.Tokenizer.init(alloc, &gf);

    var eng = try engine.Engine.init(alloc, model_path, dec_hsaco, 262144);
    try eng.initPrefill(pre_hsaco);
    eng.fp8_prefill = use_fp8;
    eng.kv_q4rot = use_q4rot;
    const vram_mib = try eng.vramUsedMiB();
    std.debug.print("Loaded ({s}) | VRAM: {d} MiB (cap 15565 MiB)\n", .{
        if (use_fp8) "FP8" else "FP16", vram_mib,
    });

    const ok = try runNiahTest(alloc, &eng, &tok, target_ctx, depth_pct, passkey);
    if (!ok) std.process.exit(1);
}
