const std = @import("std");
const hip = @import("hip.zig");

fn benchKernel(
    rt: *const hip.HipRuntime,
    hmod: hip.hipModule_t,
    name: [*:0]const u8,
    bytes_per_block: usize,
    elems_per_block: usize,
    out_dim: u32,
    in_dim: u32,
    top_k: u32,
    is_moe: bool,
    repeats_per_token: u32,
    rows_per_wg: u32,
) !void {
    const nb = in_dim / elems_per_block;
    const w_bytes: usize = @as(usize, if (is_moe) 128 else 1) * out_dim * nb * bytes_per_block;
    var dW = try rt.alloc(w_bytes);
    defer _ = rt.hipFree(dW);
    var dX = try rt.alloc(@as(usize, if (is_moe) top_k else 1) * in_dim * 4);
    defer _ = rt.hipFree(dX);
    var dY = try rt.alloc(@as(usize, top_k) * out_dim * 4);
    defer _ = rt.hipFree(dY);
    var dIds = try rt.alloc(8 * 4);
    defer _ = rt.hipFree(dIds);

    const ids = [8]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    try rt.upload(dIds, std.mem.sliceAsBytes(&ids));
    try hip.check(rt.hipMemset(dW, 0x11, w_bytes));
    try hip.check(rt.hipMemset(dX, 0x3C, @as(usize, if (is_moe) top_k else 1) * in_dim * 4));
    try hip.check(rt.hipDeviceSynchronize());

    var hfunc: hip.hipFunction_t = null;
    try hip.check(rt.hipModuleGetFunction(&hfunc, hmod, name));

    var ev_s: hip.hipEvent_t = null;
    var ev_e: hip.hipEvent_t = null;
    try hip.check(rt.hipEventCreate(&ev_s));
    try hip.check(rt.hipEventCreate(&ev_e));
    defer _ = rt.hipEventDestroy(ev_s);
    defer _ = rt.hipEventDestroy(ev_e);

    var o_arg = out_dim;
    var i_arg = in_dim;
    const gx = (out_dim + rows_per_wg - 1) / rows_per_wg;

    // Warmup
    for (0..3) |_| {
        if (is_moe) {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dIds), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, top_k, 1, 256, 1, 1, 0, null, &args);
        } else {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, 1, 1, 256, 1, 1, 0, null, &args);
        }
    }
    try hip.check(rt.hipDeviceSynchronize());

    var samples: [11]f32 = undefined;
    for (0..samples.len) |s| {
        try hip.check(rt.hipEventRecord(ev_s, null));
        if (is_moe) {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dIds), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, top_k, 1, 256, 1, 1, 0, null, &args);
        } else {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, 1, 1, 256, 1, 1, 0, null, &args);
        }
        try hip.check(rt.hipEventRecord(ev_e, null));
        try hip.check(rt.hipEventSynchronize(ev_e));
        var ms: f32 = 0;
        try hip.check(rt.hipEventElapsedTime(&ms, ev_s, ev_e));
        samples[s] = ms;
    }
    std.mem.sort(f32, &samples, {}, std.sort.asc(f32));
    const med_ms = samples[samples.len / 2];
    const active_bytes: f64 = @floatFromInt(@as(usize, top_k) * out_dim * nb * bytes_per_block);
    const gbs = (active_bytes / 1e9) / (@as(f64, med_ms) / 1000.0);
    const total_ms = med_ms * @as(f32, @floatFromInt(repeats_per_token));
    std.debug.print("  {s:18} {d:6}x{d:4} (k={d}): {d:6.3} ms | {d:6.1} GB/s ({d:4.1}% BW) | x{d:2} = {d:5.2} ms/tok\n", .{
        name, out_dim, in_dim, top_k, med_ms, gbs, (gbs / 283.5) * 100.0, repeats_per_token, total_ms,
    });
}

pub fn main() !void {
    var rt = try hip.HipRuntime.init();
    defer rt.deinit();
    try hip.check(rt.hipSetDevice(0));

    var hmod: hip.hipModule_t = null;
    try hip.check(rt.hipModuleLoad(&hmod, "kernels/inkling_decode.hsaco"));
    defer _ = rt.hipModuleUnload(hmod);

    std.debug.print("Per-kernel GEMV profile on RX 9060 XT (ceiling = 283.5 GB/s):\n", .{});
    try benchKernel(&rt, hmod, "gemv_q6_k", 210, 256, 200058, 2304, 1, false, 1, 32);
    try benchKernel(&rt, hmod, "gemv_q4_k", 144, 256, 3072, 2304, 1, false, 48, 32);
    try benchKernel(&rt, hmod, "gemv_q4_k", 144, 256, 2304, 3072, 1, false, 48, 32);
    try benchKernel(&rt, hmod, "gemv_q8_0", 34, 32, 3072, 2304, 1, false, 48, 4);
    try benchKernel(&rt, hmod, "moe_gemv_iq3_s", 110, 256, 2304, 2304, 8, true, 24, 32);
    try benchKernel(&rt, hmod, "moe_gemv_iq3_xxs", 98, 256, 2304, 2304, 8, true, 24, 32);
    try benchKernel(&rt, hmod, "moe_gemv_q5_0", 22, 32, 2304, 1152, 8, true, 24, 4);
    try benchKernel(&rt, hmod, "moe_gemv_iq4_nl", 18, 32, 2304, 1152, 8, true, 24, 4);
}
