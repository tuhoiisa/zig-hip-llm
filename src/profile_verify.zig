const std = @import("std");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const engine = @import("engine.zig");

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

    var eng = try engine.Engine.init(alloc, "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf", "kernels/inkling_decode.hsaco", 65536);
    try eng.initPrefill("kernels/inkling_prefill.hsaco");
    const pk = &eng.pk.?;
    const lw0 = &eng.layers[0];
    const lw6 = &eng.layers[6];

    const M: u32 = 4;
    // Populate realistic unique 8 experts per token for M=4
    var h_ids: [4 * 8]i32 = undefined;
    for (0..4) |t| {
        for (0..8) |k| h_ids[t * 8 + k] = @intCast((t * 7 + k * 13) % 128);
    }
    try hip.check(eng.rt.hipMemcpy(eng.d_p_exp_ids, &h_ids, 4 * 8 * 4, hip.hipMemcpyHostToDevice));
    {
        var id_arg = eng.d_p_exp_ids;
        var cnt_arg = eng.d_p_exp_counts;
        var off_arg = eng.d_p_exp_offsets;
        var pt_arg = eng.d_p_pair_tok;
        var ps_arg = eng.d_p_pair_slot;
        var m_arg = M;
        var tk_arg: u32 = 8;
        var args = [_]?*anyopaque{ @ptrCast(&id_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&m_arg), @ptrCast(&tk_arg) };
        try eng.rt.launch(pk.moe_group_experts_prefill, 1, 1, 1, 256, 1, 1, 0, null, &args);
    }
    try hip.check(eng.rt.hipDeviceSynchronize());

    const iters: usize = 50;
    const cases = [_]struct { name: []const u8, f: hip.hipFunction_t, is_moe: bool, w: ?*anyopaque, x: ?*anyopaque, y: ?*anyopaque, out_d: u32, in_d: u32, gx: u32, gy: u32, mult: usize, bytes: f64 }{
        .{ .name = "gemm_m4_q4_k (wq 3072x2304)", .f = eng.k.gemm_m4_q4_k, .is_moe = false, .w = lw0.wq, .x = eng.d_p_cur, .y = eng.d_p_q, .out_d = 3072, .in_d = 2304, .gx = 3072 / 32, .gy = 1, .mult = 48, .bytes = 3072.0 * 9.0 * 144.0 },
        .{ .name = "gemm_m4_q4_k (wo 2304x3072)", .f = eng.k.gemm_m4_q4_k, .is_moe = false, .w = lw0.wo, .x = eng.d_p_attn_out, .y = eng.d_p_attn_proj, .out_d = 2304, .in_d = 3072, .gx = 2304 / 32, .gy = 1, .mult = 48, .bytes = 2304.0 * 12.0 * 144.0 },
        .{ .name = "gemm_m4_q6_k (lm_head)", .f = eng.k.gemm_m4_q6_k, .is_moe = false, .w = eng.output, .x = eng.d_p_cur, .y = eng.d_p_logits, .out_d = eng.n_vocab_unpadded, .in_d = 2304, .gx = (eng.n_vocab_unpadded + 31) / 32, .gy = 1, .mult = 1, .bytes = @as(f64, @floatFromInt(eng.n_vocab_unpadded)) * 9.0 * 210.0 },
        .{ .name = "moe_grouped_m4_iq3_s (M=4)", .f = eng.k.moe_grouped_m4_iq3_s, .is_moe = true, .w = lw0.ffn_gate_up_exps, .x = eng.d_p_cur, .y = eng.d_p_exp_gate_up, .out_d = 2304, .in_d = 2304, .gx = 2304 / 32, .gy = 128, .mult = 24, .bytes = 29.0 * 2304.0 * 9.0 * 110.0 },
        .{ .name = "moe_grouped_m4_iq3_xxs (M=4)", .f = eng.k.moe_grouped_m4_iq3_xxs, .is_moe = true, .w = lw6.ffn_gate_up_exps, .x = eng.d_p_cur, .y = eng.d_p_exp_gate_up, .out_d = 2304, .in_d = 2304, .gx = 2304 / 32, .gy = 128, .mult = 24, .bytes = 29.0 * 2304.0 * 9.0 * 98.0 },
        .{ .name = "moe_grouped_m4_q5_0 (M=4)", .f = eng.k.moe_grouped_m4_q5_0, .is_moe = true, .w = lw0.ffn_down_exps, .x = eng.d_p_exp_act, .y = eng.d_p_exp_down, .out_d = 2304, .in_d = 1152, .gx = 2304 / 64, .gy = 128, .mult = 24, .bytes = 29.0 * 2304.0 * 36.0 * 22.0 },
        .{ .name = "moe_grouped_m4_iq4_nl (M=4)", .f = eng.k.moe_grouped_m4_iq4_nl, .is_moe = true, .w = lw6.ffn_down_exps, .x = eng.d_p_exp_act, .y = eng.d_p_exp_down, .out_d = 2304, .in_d = 1152, .gx = 2304 / 64, .gy = 128, .mult = 24, .bytes = 29.0 * 2304.0 * 36.0 * 18.0 },
    };

    std.debug.print("Verify (M=4) per-kernel profile (roofline = 283.5 GB/s):\n", .{});
    var tot_ms: f64 = 0.0;
    for (cases) |c| {
        const launch_one = struct {
            fn go(rt: *const hip.HipRuntime, eng_p: *engine.Engine, cs: anytype) !void {
                if (cs.is_moe) {
                    var w_arg = cs.w;
                    var x_arg = cs.x;
                    var cnt_arg = eng_p.d_p_exp_counts;
                    var off_arg = eng_p.d_p_exp_offsets;
                    var pt_arg = eng_p.d_p_pair_tok;
                    var ps_arg = eng_p.d_p_pair_slot;
                    var y_arg = cs.y;
                    var o_arg = cs.out_d;
                    var i_arg = cs.in_d;
                    var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                    try rt.launch(cs.f, cs.gx, cs.gy, 1, 256, 1, 1, 0, null, &args);
                } else {
                    var w_arg = cs.w;
                    var x_arg = cs.x;
                    var y_arg = cs.y;
                    var m_arg: u32 = 4;
                    var o_arg = cs.out_d;
                    var i_arg = cs.in_d;
                    var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                    try rt.launch(cs.f, cs.gx, cs.gy, 1, 256, 1, 1, 0, null, &args);
                }
            }
        }.go;

        for (0..5) |_| try launch_one(&eng.rt, &eng, c);
        try hip.check(eng.rt.hipDeviceSynchronize());
        const t0 = nowNs();
        for (0..iters) |_| try launch_one(&eng.rt, &eng, c);
        try hip.check(eng.rt.hipDeviceSynchronize());
        const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(iters)) * 1e6);
        const bw = (c.bytes / 1e9) / (dt_ms / 1e3);
        const step_ms = dt_ms * @as(f64, @floatFromInt(c.mult));
        tot_ms += step_ms;
        std.debug.print("  {s: <30} | {d:6.3} ms | {d:5.1} GB/s ({d:4.1}% BW) | x{d:2} = {d:5.2} ms/step\n", .{
            c.name, dt_ms, bw, 100.0 * bw / 283.5, c.mult, step_ms,
        });
    }
    std.debug.print("  Sum of profiled verify GEMM/MoE = {d:.2} ms/step\n", .{tot_ms});
}
