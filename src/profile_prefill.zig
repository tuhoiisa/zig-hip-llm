const std = @import("std");
const hip = @import("hip.zig");

fn timeKernel(
    rt: *const hip.HipRuntime,
    func: hip.hipFunction_t,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    args: []?*anyopaque,
    iters: usize,
) !f32 {
    for (0..2) |_| {
        try rt.launch(func, gx, gy, gz, bx, by, bz, 0, null, args);
    }
    try hip.check(rt.hipDeviceSynchronize());
    var ev_s: hip.hipEvent_t = null;
    var ev_e: hip.hipEvent_t = null;
    try hip.check(rt.hipEventCreate(&ev_s));
    try hip.check(rt.hipEventCreate(&ev_e));
    defer _ = rt.hipEventDestroy(ev_s);
    defer _ = rt.hipEventDestroy(ev_e);
    try hip.check(rt.hipEventRecord(ev_s, null));
    for (0..iters) |_| {
        try rt.launch(func, gx, gy, gz, bx, by, bz, 0, null, args);
    }
    try hip.check(rt.hipEventRecord(ev_e, null));
    try hip.check(rt.hipEventSynchronize(ev_e));
    var ms: f32 = 0;
    try hip.check(rt.hipEventElapsedTime(&ms, ev_s, ev_e));
    return ms / @as(f32, @floatFromInt(iters));
}

pub fn main() !void {
    const rt = try hip.HipRuntime.init();
    var pmod: hip.hipModule_t = null;
    try hip.check(rt.hipModuleLoad(&pmod, "kernels\\inkling_prefill.hsaco"));
    var dmod: hip.hipModule_t = null;
    try hip.check(rt.hipModuleLoad(&dmod, "kernels\\inkling_decode.hsaco"));

    const M: u32 = 512;
    const dim: u32 = 2304;
    const q_dim: u32 = 2048;
    const n_ff: u32 = 1152;
    const N_EXP: u32 = 128;
    const TOP_K: u32 = 8;

    const d_w = try rt.alloc(128 * 2304 * 1152);
    const d_a = try rt.alloc(M * 2304 * 4);
    const d_b = try rt.alloc(q_dim * dim * 2);
    const d_c = try rt.alloc(M * TOP_K * 2304 * 4);
    const d_cnt = try rt.alloc(N_EXP * 4);
    const d_off = try rt.alloc(N_EXP * 4);
    const d_pt = try rt.alloc(M * TOP_K * 4);
    const d_ps = try rt.alloc(M * TOP_K * 4);
    try hip.check(rt.hipMemset(d_w, 0x11, 128 * 2304 * 1152));
    try hip.check(rt.hipMemset(d_a, 0x3C, M * 2304 * 4));
    try hip.check(rt.hipMemset(d_b, 0x3C, q_dim * dim * 2));

    var h_cnt: [N_EXP]u32 = @splat(32);
    var h_off: [N_EXP]u32 = @splat(0);
    for (0..N_EXP) |i| h_off[i] = @intCast(i * 32);
    var h_pt: [M * TOP_K]u32 = undefined;
    var h_ps: [M * TOP_K]u32 = undefined;
    for (0..M * TOP_K) |i| {
        h_pt[i] = @intCast(i / TOP_K);
        h_ps[i] = @intCast(i % TOP_K);
    }
    try rt.upload(d_cnt, std.mem.sliceAsBytes(&h_cnt));
    try rt.upload(d_off, std.mem.sliceAsBytes(&h_off));
    try rt.upload(d_pt, std.mem.sliceAsBytes(&h_pt));
    try rt.upload(d_ps, std.mem.sliceAsBytes(&h_ps));

    var f: hip.hipFunction_t = null;

    // 1. dequant_q4_k_f16 (2048 x 2304)
    try hip.check(rt.hipModuleGetFunction(&f, pmod, "dequant_q4_k_f16"));
    {
        var w = d_w;
        var o = d_b;
        var n: u32 = q_dim;
        var k: u32 = dim;
        var args = [_]?*anyopaque{ @ptrCast(&w), @ptrCast(&o), @ptrCast(&n), @ptrCast(&k) };
        const ms = try timeKernel(&rt, f, (q_dim * (dim >> 8) + 7) / 8, 1, 1, 256, 1, 1, &args, 20);
        std.debug.print("dequant_q4_k_f16 (2048x2304): {d:.3} ms\n", .{ms});
    }

    // 2. gemm_f16_wmma_prefill (512 x 2048 x 2304)
    try hip.check(rt.hipModuleGetFunction(&f, pmod, "gemm_f16_wmma_prefill"));
    {
        var a = d_a;
        var b = d_b;
        var c = d_c;
        var m = M;
        var n = q_dim;
        var k = dim;
        var args = [_]?*anyopaque{ @ptrCast(&a), @ptrCast(&b), @ptrCast(&c), @ptrCast(&m), @ptrCast(&n), @ptrCast(&k) };
        const ms = try timeKernel(&rt, f, (q_dim + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, &args, 20);
        std.debug.print("gemm_f16_wmma_prefill (512x2048x2304): {d:.3} ms\n", .{ms});
    }

    // 3. shortconv_prefill_f32 (M=512, dim=2304)
    try hip.check(rt.hipModuleGetFunction(&f, pmod, "shortconv_prefill_f32"));
    {
        var c = d_a;
        var w = d_b;
        var d: ?*anyopaque = null;
        var h = d_c;
        var r = d_a;
        var o = d_c;
        var m = M;
        var nc = dim;
        var nh: u32 = 1;
        var hc = d_c;
        var cs: u32 = 0;
        var args = [_]?*anyopaque{ @ptrCast(&c), @ptrCast(&w), @ptrCast(&d), @ptrCast(&h), @ptrCast(&r), @ptrCast(&o), @ptrCast(&m), @ptrCast(&nc), @ptrCast(&nh), @ptrCast(&hc), @ptrCast(&cs) };
        const ms = try timeKernel(&rt, f, (dim + 255) / 256, 1, 1, 256, 1, 1, &args, 20);
        std.debug.print("shortconv_prefill_f32 (M=512, dim=2304): {d:.3} ms\n", .{ms});
    }

    // 4. moe_grouped_wmma_iq3_s vs moe_grouped_m4_iq3_s
    try hip.check(rt.hipModuleGetFunction(&f, pmod, "moe_grouped_wmma_iq3_s"));
    {
        var w = d_w;
        var x = d_a;
        var cnt = d_cnt;
        var off = d_off;
        var pt = d_pt;
        var ps = d_ps;
        var y = d_c;
        var o: u32 = 2 * n_ff;
        var i = dim;
        var args = [_]?*anyopaque{ @ptrCast(&w), @ptrCast(&x), @ptrCast(&cnt), @ptrCast(&off), @ptrCast(&pt), @ptrCast(&ps), @ptrCast(&y), @ptrCast(&o), @ptrCast(&i) };
        const ms = try timeKernel(&rt, f, (o + 63) / 64, N_EXP, 1, 128, 1, 1, &args, 10);
        std.debug.print("moe_grouped_wmma_iq3_s (M=512, cnt=32): {d:.3} ms\n", .{ms});
    }
    try hip.check(rt.hipModuleGetFunction(&f, dmod, "moe_grouped_m4_iq3_s"));
    {
        var w = d_w;
        var x = d_a;
        var cnt = d_cnt;
        var off = d_off;
        var pt = d_pt;
        var ps = d_ps;
        var y = d_c;
        var o: u32 = 2 * n_ff;
        var i = dim;
        var args = [_]?*anyopaque{ @ptrCast(&w), @ptrCast(&x), @ptrCast(&cnt), @ptrCast(&off), @ptrCast(&pt), @ptrCast(&ps), @ptrCast(&y), @ptrCast(&o), @ptrCast(&i) };
        const ms = try timeKernel(&rt, f, (o + 31) / 32, N_EXP, 1, 256, 1, 1, &args, 10);
        std.debug.print("moe_grouped_m4_iq3_s   (M=512, cnt=32): {d:.3} ms\n", .{ms});
    }

    // 5. moe_grouped_wmma_q5_0 vs moe_grouped_m4_q5_0
    try hip.check(rt.hipModuleGetFunction(&f, pmod, "moe_grouped_wmma_q5_0"));
    {
        var w = d_w;
        var x = d_c;
        var cnt = d_cnt;
        var off = d_off;
        var pt = d_pt;
        var ps = d_ps;
        var y = d_c;
        var o = dim;
        var i = n_ff;
        var args = [_]?*anyopaque{ @ptrCast(&w), @ptrCast(&x), @ptrCast(&cnt), @ptrCast(&off), @ptrCast(&pt), @ptrCast(&ps), @ptrCast(&y), @ptrCast(&o), @ptrCast(&i) };
        const ms = try timeKernel(&rt, f, (o + 63) / 64, N_EXP, 1, 128, 1, 1, &args, 10);
        std.debug.print("moe_grouped_wmma_q5_0 (M=512, cnt=32): {d:.3} ms\n", .{ms});
    }
    try hip.check(rt.hipModuleGetFunction(&f, dmod, "moe_grouped_m4_q5_0"));
    {
        var w = d_w;
        var x = d_c;
        var cnt = d_cnt;
        var off = d_off;
        var pt = d_pt;
        var ps = d_ps;
        var y = d_c;
        var o = dim;
        var i = n_ff;
        var args = [_]?*anyopaque{ @ptrCast(&w), @ptrCast(&x), @ptrCast(&cnt), @ptrCast(&off), @ptrCast(&pt), @ptrCast(&ps), @ptrCast(&y), @ptrCast(&o), @ptrCast(&i) };
        const ms = try timeKernel(&rt, f, (o + 63) / 64, N_EXP, 1, 256, 1, 1, &args, 10);
        std.debug.print("moe_grouped_m4_q5_0   (M=512, cnt=32): {d:.3} ms\n", .{ms});
    }

    // 6. gemm_f32_prefill (M=512, N=128, K=2304)
    try hip.check(rt.hipModuleGetFunction(&f, pmod, "gemm_f32_prefill"));
    {
        var a = d_a;
        var b = d_b;
        var c = d_c;
        var m = M;
        var n = N_EXP;
        var k = dim;
        var args = [_]?*anyopaque{ @ptrCast(&a), @ptrCast(&b), @ptrCast(&c), @ptrCast(&m), @ptrCast(&n), @ptrCast(&k) };
        const ms = try timeKernel(&rt, f, N_EXP, M, 1, 64, 1, 1, &args, 10);
        std.debug.print("gemm_f32_prefill (512x128x2304): {d:.3} ms\n", .{ms});
    }

    // 7. moe_group_experts_prefill (M=512, top_k=8)
    try hip.check(rt.hipModuleGetFunction(&f, pmod, "moe_group_experts_prefill"));
    {
        var ids = d_pt; // valid u32s, we'll just use d_ps (0..7)
        var cnt = d_cnt;
        var off = d_off;
        var pt = d_pt;
        var ps = d_ps;
        var m = M;
        var tk = TOP_K;
        var args = [_]?*anyopaque{ @ptrCast(&ids), @ptrCast(&cnt), @ptrCast(&off), @ptrCast(&pt), @ptrCast(&ps), @ptrCast(&m), @ptrCast(&tk) };
        const ms = try timeKernel(&rt, f, 1, 1, 1, 256, 1, 1, &args, 10);
        std.debug.print("moe_group_experts_prefill (M=512): {d:.3} ms\n", .{ms});
    }
}
