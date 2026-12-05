//! Per-component GPU profiler & benchmark for Qwen4-35B-A3B (c1 decode, MTP, and C=128 prefill).
const std = @import("std");
const hip = @import("hip.zig");
const qwen4_engine = @import("qwen4_engine.zig");

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.page_allocator;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    _ = it.next();
    var model_path: [:0]const u8 = "models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-Abliterated-00001-of-00002.gguf";
    var mtp_path: ?[:0]const u8 = null;
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model")) {
            if (it.next()) |v| model_path = v;
        } else if (std.mem.eql(u8, arg, "--mtp")) {
            if (it.next()) |v| mtp_path = v;
        }
    }

    var eng = try qwen4_engine.Qwen4Engine.init(alloc, model_path.ptr, "kernels/qwen4_decode.hsaco", .{
        .full_ctx_cap = 16384,
        .mtp_path = if (mtp_path) |m| m.ptr else null,
        .mtp_shortlist = 65536,
        .kv_kvarn = true,
    });
    try eng.initPrefill("kernels/qwen4_prefill.hsaco");
    std.debug.print("Loaded Qwen4 | VRAM: {d} MiB\n", .{try eng.vramUsedMiB()});

    // Warmup c1 decode graph
    var tok: u32 = 760;
    for (0..8) |_| tok = try eng.stepToken(tok);

    // 1. Measure c1 decode median (7 runs x 32 tok)
    var c1_tps: [7]f64 = undefined;
    for (0..7) |r| {
        const t0 = nowNs();
        for (0..32) |_| tok = try eng.stepToken(tok);
        const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        c1_tps[r] = 32.0 / dt;
    }
    std.mem.sort(f64, &c1_tps, {}, std.sort.asc(f64));
    std.debug.print("c1 decode median (7x32 tok): {d:.2} tok/s (min={d:.2}, max={d:.2}, {d:.2} ms/tok)\n", .{
        c1_tps[3], c1_tps[0], c1_tps[6], 1000.0 / c1_tps[3],
    });

    // 2. Micro-profile individual components of 1 decode token (averaged over 5 runs)
    try eng.profileDecodeBreakdown();

    // 3. Measure C=256 prefill (warm HIP Graph, 512 & 2048 tokens)
    try eng.resetState();
    var prompt: [2049]u32 = undefined;
    for (0..2049) |i| prompt[i] = 760 + @as(u32, @intCast(i % 200));
    _ = try eng.prefill(prompt[0..257]); // warm capture C=256
    try eng.resetState();
    const tp0 = nowNs();
    _ = try eng.prefill(prompt[0..513]);
    const tp_ms = @as(f64, @floatFromInt(nowNs() - tp0)) / 1e6;
    std.debug.print("pp512 warm prefill: 513 tok in {d:.1} ms = {d:.1} tok/s\n", .{ tp_ms, 513.0 / (tp_ms / 1000.0) });

    try eng.resetState();
    const tp1 = nowNs();
    _ = try eng.prefill(&prompt);
    const tp2_ms = @as(f64, @floatFromInt(nowNs() - tp1)) / 1e6;
    std.debug.print("pp2048 warm prefill: 2049 tok in {d:.1} ms = {d:.1} tok/s\n", .{ tp2_ms, 2049.0 / (tp2_ms / 1000.0) });

    // 4. Micro-profile individual components of 1 C=128 prefill chunk
    try eng.profilePrefillBreakdown();
}
