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

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var use_fp8 = false;
    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--fp8-prefill")) use_fp8 = true;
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
    const vram_mib = try eng.vramUsedMiB();
    std.debug.print("Engine + Wave32 Prefill ({s}) loaded | VRAM used: {d} MiB (cap 15565 MiB)\n", .{
        if (use_fp8) "FP8" else "FP16", vram_mib,
    });

    // Gate 1: Equivalence on 64-token prompt (decode step-by-step vs Wave32 prefill)
    const test_text = "In modern GPU architecture, memory bandwidth and register pressure determine kernel performance. Let us explain how Wave32 matrix cores work in detail:";
    const base_ids = try tok.encode(alloc, test_text);
    const eq_ids = try alloc.alloc(u32, 64);
    for (0..64) |i| eq_ids[i] = base_ids[i % base_ids.len];

    try eng.resetState();
    var dec_next: u32 = 0;
    for (eq_ids) |id| dec_next = try eng.stepToken(id);
    var dec_out: [12]u32 = undefined;
    dec_out[0] = dec_next;
    for (1..12) |i| dec_out[i] = try eng.stepToken(dec_out[i - 1]);

    try eng.resetState();
    const pre_next = try eng.prefill(eq_ids);
    var pre_out: [12]u32 = undefined;
    pre_out[0] = pre_next;
    for (1..12) |i| pre_out[i] = try eng.stepToken(pre_out[i - 1]);

    var matches: usize = 0;
    for (0..12) |i| {
        if (dec_out[i] == pre_out[i]) matches += 1;
    }
    std.debug.print("Gate 1 (64-tok Prefill vs Decode parity): {d}/12 greedy tokens match ({s})\n", .{
        matches,
        if (matches >= 10) "PASS" else "CHECK",
    });
    std.debug.print("  Decode : ", .{});
    for (dec_out) |id| std.debug.print("{s}", .{try tok.decodeToken(alloc, id)});
    std.debug.print("\n  Prefill: ", .{});
    for (pre_out) |id| std.debug.print("{s}", .{try tok.decodeToken(alloc, id)});
    std.debug.print("\n", .{});

    // Gate 2: pp512 and pp2048 throughput (median of 5 runs)
    const pp_lengths = [_]usize{ 512, 2048 };
    for (pp_lengths) |plen| {
        const pids = try alloc.alloc(u32, plen);
        for (0..plen) |i| pids[i] = base_ids[i % base_ids.len];
        // Warmup
        try eng.resetState();
        _ = try eng.prefill(pids);

        var samples: [5]f64 = undefined;
        for (0..samples.len) |s| {
            try eng.resetState();
            const t0 = nowNs();
            _ = try eng.prefill(pids);
            const dt_ns: f64 = @floatFromInt(nowNs() - t0);
            samples[s] = @as(f64, @floatFromInt(plen)) / (dt_ns / 1e9);
        }
        std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
        std.debug.print("Prefill pp{d}: median {d:.2} tok/s (min={d:.2}, max={d:.2})\n", .{
            plen, samples[2], samples[0], samples[4],
        });
    }
}
