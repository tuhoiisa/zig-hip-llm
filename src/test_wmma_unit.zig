const std = @import("std");
const hip = @import("hip.zig");

pub fn main() !void {
    var rt = try hip.HipRuntime.init();
    defer rt.deinit();
    try hip.check(rt.hipSetDevice(0));

    var hmod: hip.hipModule_t = null;
    try hip.check(rt.hipModuleLoad(&hmod, "kernels/inkling_prefill.hsaco"));
    defer _ = rt.hipModuleUnload(hmod);

    var h_gemm: hip.hipFunction_t = null;
    try hip.check(rt.hipModuleGetFunction(&h_gemm, hmod, "gemm_f16_wmma_prefill"));
    var h_clip: hip.hipFunction_t = null;
    try hip.check(rt.hipModuleGetFunction(&h_clip, hmod, "clip_l2_prefill_f32"));

    const M: u32 = 64;
    const N: u32 = 3072;
    const K: u32 = 2304;
    const alloc = std.heap.page_allocator;
    const A = try alloc.alloc(f16, M * K);
    const B = try alloc.alloc(f16, N * K);
    for (0..A.len) |i| A[i] = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    for (0..B.len) |i| B[i] = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);

    var dA = try rt.alloc(A.len * 2);
    defer _ = rt.hipFree(dA);
    var dB = try rt.alloc(B.len * 2);
    defer _ = rt.hipFree(dB);
    var dC = try rt.alloc(M * N * 4);
    defer _ = rt.hipFree(dC);

    try rt.upload(dA, std.mem.sliceAsBytes(A));
    try rt.upload(dB, std.mem.sliceAsBytes(B));

    const C_gpu = try alloc.alloc(f32, M * N);
    for (0..5) |t| {
        var m_a = M;
        var n_a = N;
        var k_a = K;
        var args = [_]?*anyopaque{ @ptrCast(&dA), @ptrCast(&dB), @ptrCast(&dC), @ptrCast(&m_a), @ptrCast(&n_a), @ptrCast(&k_a) };
        try rt.launch(h_gemm, (N + 63) / 64, 1, 1, 128, 1, 1, 0, null, &args);
        try hip.check(rt.hipDeviceSynchronize());
        try rt.download(std.mem.sliceAsBytes(C_gpu), dC);
        var s: f64 = 0;
        for (C_gpu) |v| s += v;
        std.debug.print("WMMA trial {d}: sum={d:.1}\n", .{ t, s });
    }
}
