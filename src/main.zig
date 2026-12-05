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

    var spin_wait = (builtin.os.tag == .windows);
    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--no-spin-wait")) {
            spin_wait = false;
        } else if (std.mem.eql(u8, arg, "--spin-wait")) {
            spin_wait = true;
        }
    }

    const model_path = "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf";
    const hsaco_path = "kernels/inkling_decode.hsaco";

    const t_start = nowNs();
    var gf = try gguf.GgufFile.open(alloc, model_path);
    defer gf.close();
    const tok = try tokenizer.Tokenizer.init(alloc, &gf);

    var eng = try engine.Engine.init(alloc, model_path, hsaco_path, 262144);
    eng.spin_wait = spin_wait;
    const startup_ms = (nowNs() - t_start) / 1_000_000;
    const vram_mib = try eng.vramUsedMiB();
    std.debug.print("Engine loaded in {d} ms | VRAM used: {d} MiB\n", .{ startup_ms, vram_mib });

    const prompt = "The capital of France is";
    const prompt_ids = try tok.encode(alloc, prompt);
    std.debug.print("Prompt ({d} tokens): \"{s}\"\nOutput: {s}", .{ prompt_ids.len, prompt, prompt });

    try eng.resetState();
    var next_tok: u32 = 0;
    for (prompt_ids) |pid| {
        next_tok = try eng.stepToken(pid);
    }

    // Generate 32 tokens
    const gen_t0 = nowNs();
    var gen_count: usize = 0;
    for (0..32) |_| {
        const piece = try tok.decodeToken(alloc, next_tok);
        std.debug.print("{s}", .{piece});
        gen_count += 1;
        if (next_tok == tok.eos_id) break;
        next_tok = try eng.stepToken(next_tok);
    }
    const gen_ns = nowNs() - gen_t0;
    const tok_s = @as(f64, @floatFromInt(gen_count)) / (@as(f64, @floatFromInt(gen_ns)) / 1e9);
    std.debug.print("\n\nGenerated {d} tokens in {d:.1} ms => {d:.2} tok/s\n", .{
        gen_count,
        @as(f64, @floatFromInt(gen_ns)) / 1e6,
        tok_s,
    });

    // Benchmark 7 runs of 64-token c1 decode (short context) for median
    var samples: [7]f64 = undefined;
    for (0..samples.len) |s| {
        try eng.resetState();
        var cur: u32 = prompt_ids[0];
        const t0 = nowNs();
        for (0..64) |_| {
            cur = try eng.stepToken(cur);
        }
        const dt_ns: f64 = @floatFromInt(nowNs() - t0);
        samples[s] = 64.0 / (dt_ns / 1e9);
    }
    std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
    std.debug.print("c1 decode median (7 runs x 64 tok): {d:.2} tok/s (min={d:.2}, max={d:.2})\n", .{
        samples[samples.len / 2],
        samples[0],
        samples[samples.len - 1],
    });
}
