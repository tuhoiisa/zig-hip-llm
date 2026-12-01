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

    const bx: u32 = if (bytes_per_block == 4) 64 else 256;

    // Warmup
    for (0..3) |_| {
        if (is_moe) {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dIds), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, top_k, 1, bx, 1, 1, 0, null, &args);
        } else {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, 1, 1, bx, 1, 1, 0, null, &args);
        }
    }
    try hip.check(rt.hipDeviceSynchronize());

    var samples: [11]f32 = undefined;
    for (0..samples.len) |s| {
        try hip.check(rt.hipEventRecord(ev_s, null));
        if (is_moe) {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dIds), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, top_k, 1, bx, 1, 1, 0, null, &args);
        } else {
            var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dY), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(hfunc, gx, 1, 1, bx, 1, 1, 0, null, &args);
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
    try benchKernel(&rt, hmod, "gemv_q4_k_q8_1_sudot4", 144, 256, 3072, 2304, 1, false, 48, 32);
    try benchKernel(&rt, hmod, "gemv_q4_k", 144, 256, 2304, 3072, 1, false, 48, 32);
    try benchKernel(&rt, hmod, "gemv_q4_k_q8_1_sudot4", 144, 256, 2304, 3072, 1, false, 48, 32);
    try benchKernel(&rt, hmod, "gemv_q8_0", 34, 32, 3072, 2304, 1, false, 48, 32);
    try benchKernel(&rt, hmod, "gemv_f32", 4, 1, 128, 2304, 1, false, 48, 4);
    try benchKernel(&rt, hmod, "moe_gemv_iq3_s", 110, 256, 2304, 2304, 8, true, 24, 32);
    try benchKernel(&rt, hmod, "moe_gemv_iq3_xxs", 98, 256, 2304, 2304, 8, true, 24, 32);
    try benchKernel(&rt, hmod, "moe_gemv_q5_0", 22, 32, 2304, 1152, 8, true, 24, 64);
    try benchKernel(&rt, hmod, "moe_gemv_iq4_nl", 18, 32, 2304, 1152, 8, true, 24, 64);
    try benchAttn(&rt, hmod, "attn_rel_decode_f32", false, 1023, 1024, 1024, 40);
    try benchAttnSplit(&rt, hmod, "attn_rel_split_f32", false, 1023, 1024, 1024, 4, 40);
    try benchAttn(&rt, hmod, "attn_rel_decode_q4_0", true, 16383, 262144, 16384, 8);
    try benchAttnSplit(&rt, hmod, "attn_rel_split_q4_0", true, 16383, 262144, 16384, 16, 8);
}

fn benchAttnSplit(
    rt: *const hip.HipRuntime,
    hmod: hip.hipModule_t,
    name: [*:0]const u8,
    is_q4: bool,
    pos_val: u32,
    window: u32,
    capacity: u32,
    n_splits: u32,
    repeats_per_token: u32,
) !void {
    const n_head: u32 = 24;
    const n_head_kv: u32 = 8;
    const head_dim: u32 = 128;
    const n_rel: u32 = 16;
    const n_extent: u32 = 1024;
    const qk_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    const kv_elem_bytes: usize = if (is_q4) 18 else 2;
    const kv_elems_per_row: usize = if (is_q4) (head_dim / 32) else head_dim;
    const kv_bytes: usize = @as(usize, capacity) * n_head_kv * kv_elems_per_row * kv_elem_bytes;

    var dQ = try rt.alloc(n_head * head_dim * 4);
    defer _ = rt.hipFree(dQ);
    var dK = try rt.alloc(kv_bytes);
    defer _ = rt.hipFree(dK);
    var dV = try rt.alloc(kv_bytes);
    defer _ = rt.hipFree(dV);
    var dR = try rt.alloc(n_head * n_rel * 4);
    defer _ = rt.hipFree(dR);
    var dRel = try rt.alloc(n_extent * n_rel * 4);
    defer _ = rt.hipFree(dRel);
    var dSplit = try rt.alloc(@as(usize, n_splits) * n_head * (head_dim + 2) * 4);
    defer _ = rt.hipFree(dSplit);
    var dSinks = try rt.alloc(n_head * 4);
    defer _ = rt.hipFree(dSinks);
    var dOut = try rt.alloc(n_head * head_dim * 4);
    defer _ = rt.hipFree(dOut);
    var dPos = try rt.alloc(4);
    defer _ = rt.hipFree(dPos);

    try rt.upload(dPos, std.mem.asBytes(&pos_val));
    try hip.check(rt.hipMemset(dK, 0x11, kv_bytes));
    try hip.check(rt.hipMemset(dV, 0x11, kv_bytes));
    try hip.check(rt.hipMemset(dQ, 0x3C, n_head * head_dim * 4));
    try hip.check(rt.hipMemset(dR, 0x3C, n_head * n_rel * 4));
    try hip.check(rt.hipMemset(dRel, 0x3C, n_extent * n_rel * 4));
    try hip.check(rt.hipMemset(dSinks, 0x00, n_head * 4));
    try hip.check(rt.hipDeviceSynchronize());

    var hfunc: hip.hipFunction_t = null;
    try hip.check(rt.hipModuleGetFunction(&hfunc, hmod, name));
    var hcomb: hip.hipFunction_t = null;
    try hip.check(rt.hipModuleGetFunction(&hcomb, hmod, "attn_rel_combine_f32"));

    var ev_s: hip.hipEvent_t = null;
    var ev_e: hip.hipEvent_t = null;
    try hip.check(rt.hipEventCreate(&ev_s));
    try hip.check(rt.hipEventCreate(&ev_e));
    defer _ = rt.hipEventDestroy(ev_s);
    defer _ = rt.hipEventDestroy(ev_e);

    var nh = n_head;
    var nhkv = n_head_kv;
    var hd = head_dim;
    var cap = capacity;
    var win = window;
    var nr = n_rel;
    var ne = n_extent;
    var sc = qk_scale;
    var ns = n_splits;
    var null_gate: ?*anyopaque = null;
    var null_q8: ?*anyopaque = null;

    for (0..3) |_| {
        var args = [_]?*anyopaque{
            @ptrCast(&dQ), @ptrCast(&dK), @ptrCast(&dV), @ptrCast(&dR),
            @ptrCast(&dRel), @ptrCast(&dSplit), @ptrCast(&dPos),
            @ptrCast(&nh), @ptrCast(&nhkv), @ptrCast(&hd), @ptrCast(&cap),
            @ptrCast(&win), @ptrCast(&nr), @ptrCast(&ne), @ptrCast(&sc), @ptrCast(&ns),
        };
        try rt.launch(hfunc, n_head_kv, n_splits, 1, 64, 1, 1, 0, null, &args);
        var cargs = [_]?*anyopaque{
            @ptrCast(&dSplit), @ptrCast(&dSinks), @ptrCast(&null_gate), @ptrCast(&dOut), @ptrCast(&null_q8),
            @ptrCast(&nh), @ptrCast(&hd), @ptrCast(&ns),
        };
        try rt.launch(hcomb, n_head, 1, 1, 64, 1, 1, 0, null, &cargs);
    }
    try hip.check(rt.hipDeviceSynchronize());

    var samples: [11]f32 = undefined;
    for (0..samples.len) |s| {
        try hip.check(rt.hipEventRecord(ev_s, null));
        var args = [_]?*anyopaque{
            @ptrCast(&dQ), @ptrCast(&dK), @ptrCast(&dV), @ptrCast(&dR),
            @ptrCast(&dRel), @ptrCast(&dSplit), @ptrCast(&dPos),
            @ptrCast(&nh), @ptrCast(&nhkv), @ptrCast(&hd), @ptrCast(&cap),
            @ptrCast(&win), @ptrCast(&nr), @ptrCast(&ne), @ptrCast(&sc), @ptrCast(&ns),
        };
        try rt.launch(hfunc, n_head_kv, n_splits, 1, 64, 1, 1, 0, null, &args);
        var cargs = [_]?*anyopaque{
            @ptrCast(&dSplit), @ptrCast(&dSinks), @ptrCast(&null_gate), @ptrCast(&dOut), @ptrCast(&null_q8),
            @ptrCast(&nh), @ptrCast(&hd), @ptrCast(&ns),
        };
        try rt.launch(hcomb, n_head, 1, 1, 64, 1, 1, 0, null, &cargs);
        try hip.check(rt.hipEventRecord(ev_e, null));
        try hip.check(rt.hipEventSynchronize(ev_e));
        var ms: f32 = 0;
        try hip.check(rt.hipEventElapsedTime(&ms, ev_s, ev_e));
        samples[s] = ms;
    }
    std.mem.sort(f32, &samples, {}, std.sort.asc(f32));
    const med_ms = samples[samples.len / 2];
    const seq_len: usize = @min(@as(usize, pos_val) + 1, @as(usize, window));
    const unique_kv_bytes: f64 = @floatFromInt(2 * seq_len * n_head_kv * kv_elems_per_row * kv_elem_bytes);
    const gbs_unique = (unique_kv_bytes / 1e9) / (@as(f64, med_ms) / 1000.0);
    const total_ms = med_ms * @as(f32, @floatFromInt(repeats_per_token));
    std.debug.print("  {s:18} pos={d:5} win={d:6}: {d:6.3} ms | {d:6.1} GB/s (uniq KV) | x{d:2} = {d:5.2} ms/tok\n", .{
        name, pos_val, window, med_ms, gbs_unique, repeats_per_token, total_ms,
    });
}

fn benchAttn(
    rt: *const hip.HipRuntime,
    hmod: hip.hipModule_t,
    name: [*:0]const u8,
    is_q4: bool,
    pos_val: u32,
    window: u32,
    capacity: u32,
    repeats_per_token: u32,
) !void {
    const n_head: u32 = 24;
    const n_head_kv: u32 = 8;
    const head_dim: u32 = 128;
    const n_rel: u32 = 16;
    const n_extent: u32 = 1024;
    const qk_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    const kv_elem_bytes: usize = if (is_q4) 18 else 2;
    const kv_elems_per_row: usize = if (is_q4) (head_dim / 32) else head_dim;
    const kv_bytes: usize = @as(usize, capacity) * n_head_kv * kv_elems_per_row * kv_elem_bytes;

    var dQ = try rt.alloc(n_head * head_dim * 4);
    defer _ = rt.hipFree(dQ);
    var dK = try rt.alloc(kv_bytes);
    defer _ = rt.hipFree(dK);
    var dV = try rt.alloc(kv_bytes);
    defer _ = rt.hipFree(dV);
    var dR = try rt.alloc(n_head * n_rel * 4);
    defer _ = rt.hipFree(dR);
    var dRel = try rt.alloc(n_extent * n_rel * 4);
    defer _ = rt.hipFree(dRel);
    var dSinks = try rt.alloc(n_head * 4);
    defer _ = rt.hipFree(dSinks);
    var dOut = try rt.alloc(n_head * head_dim * 4);
    defer _ = rt.hipFree(dOut);
    var dPos = try rt.alloc(4);
    defer _ = rt.hipFree(dPos);

    try rt.upload(dPos, std.mem.asBytes(&pos_val));
    try hip.check(rt.hipMemset(dK, 0x11, kv_bytes));
    try hip.check(rt.hipMemset(dV, 0x11, kv_bytes));
    try hip.check(rt.hipMemset(dQ, 0x3C, n_head * head_dim * 4));
    try hip.check(rt.hipMemset(dR, 0x3C, n_head * n_rel * 4));
    try hip.check(rt.hipMemset(dRel, 0x3C, n_extent * n_rel * 4));
    try hip.check(rt.hipMemset(dSinks, 0x00, n_head * 4));
    try hip.check(rt.hipDeviceSynchronize());

    var hfunc: hip.hipFunction_t = null;
    try hip.check(rt.hipModuleGetFunction(&hfunc, hmod, name));

    var ev_s: hip.hipEvent_t = null;
    var ev_e: hip.hipEvent_t = null;
    try hip.check(rt.hipEventCreate(&ev_s));
    try hip.check(rt.hipEventCreate(&ev_e));
    defer _ = rt.hipEventDestroy(ev_s);
    defer _ = rt.hipEventDestroy(ev_e);

    var nh = n_head;
    var nhkv = n_head_kv;
    var hd = head_dim;
    var cap = capacity;
    var win = window;
    var nr = n_rel;
    var ne = n_extent;
    var sc = qk_scale;

    for (0..3) |_| {
        var args = [_]?*anyopaque{
            @ptrCast(&dQ), @ptrCast(&dK), @ptrCast(&dV), @ptrCast(&dR),
            @ptrCast(&dRel), @ptrCast(&dSinks), @ptrCast(&dOut), @ptrCast(&dPos),
            @ptrCast(&nh), @ptrCast(&nhkv), @ptrCast(&hd), @ptrCast(&cap),
            @ptrCast(&win), @ptrCast(&nr), @ptrCast(&ne), @ptrCast(&sc),
        };
        try rt.launch(hfunc, n_head, 1, 1, 64, 1, 1, 0, null, &args);
    }
    try hip.check(rt.hipDeviceSynchronize());

    var samples: [11]f32 = undefined;
    for (0..samples.len) |s| {
        try hip.check(rt.hipEventRecord(ev_s, null));
        var args = [_]?*anyopaque{
            @ptrCast(&dQ), @ptrCast(&dK), @ptrCast(&dV), @ptrCast(&dR),
            @ptrCast(&dRel), @ptrCast(&dSinks), @ptrCast(&dOut), @ptrCast(&dPos),
            @ptrCast(&nh), @ptrCast(&nhkv), @ptrCast(&hd), @ptrCast(&cap),
            @ptrCast(&win), @ptrCast(&nr), @ptrCast(&ne), @ptrCast(&sc),
        };
        try rt.launch(hfunc, n_head, 1, 1, 64, 1, 1, 0, null, &args);
        try hip.check(rt.hipEventRecord(ev_e, null));
        try hip.check(rt.hipEventSynchronize(ev_e));
        var ms: f32 = 0;
        try hip.check(rt.hipEventElapsedTime(&ms, ev_s, ev_e));
        samples[s] = ms;
    }
    std.mem.sort(f32, &samples, {}, std.sort.asc(f32));
    const med_ms = samples[samples.len / 2];
    const seq_len: usize = @min(@as(usize, pos_val) + 1, @as(usize, window));
    // Unique KV bytes (2 * seq_len * n_head_kv * head_dim_bytes) vs 3x GQA read bytes
    const unique_kv_bytes: f64 = @floatFromInt(2 * seq_len * n_head_kv * kv_elems_per_row * kv_elem_bytes);
    const gbs_unique = (unique_kv_bytes / 1e9) / (@as(f64, med_ms) / 1000.0);
    const total_ms = med_ms * @as(f32, @floatFromInt(repeats_per_token));
    std.debug.print("  {s:18} pos={d:5} win={d:6}: {d:6.3} ms | {d:6.1} GB/s (uniq KV) | x{d:2} = {d:5.2} ms/tok\n", .{
        name, pos_val, window, med_ms, gbs_unique, repeats_per_token, total_ms,
    });
}
