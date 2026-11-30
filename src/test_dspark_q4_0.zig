const std = @import("std");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const quant = @import("quant.zig");
const engine = @import("engine.zig");

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const rt = try hip.HipRuntime.init();
    var hmod: hip.hipModule_t = null;
    try hip.check(rt.hipModuleLoad(&hmod, "kernels/dspark.hsaco"));
    const gemm_q4_0 = try engine.Kernels.getF(&rt, hmod, "dspark_gemm_q4_0_f32");

    var gf = try gguf.GgufFile.open(alloc, "models/dspark-Inkling-2-Mini-Q4_0.gguf");
    defer gf.close();

    const idx = gf.tensor_map.get("blk.0.attn_q.weight").?;
    const ti = gf.tensors[idx];
    const in_dim: u32 = @intCast(ti.dims[0]); // 2304
    const out_dim: u32 = @intCast(ti.dims[1]); // 3072
    const w_bytes = gf.tensorData(ti);
    const M: u32 = 8;

    const h_x = try alloc.alloc(f32, M * in_dim);
    for (0..h_x.len) |i| {
        h_x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.03125;
    }

    const d_w = try rt.alloc(w_bytes.len);
    const d_x = try rt.alloc(h_x.len * 4);
    const d_y = try rt.alloc(M * out_dim * 4);
    try hip.check(rt.hipMemcpy(d_w, w_bytes.ptr, w_bytes.len, hip.hipMemcpyHostToDevice));
    try hip.check(rt.hipMemcpy(d_x, h_x.ptr, h_x.len * 4, hip.hipMemcpyHostToDevice));

    var w_arg = d_w;
    var x_arg = d_x;
    var y_arg = d_y;
    var m_arg = M;
    var o_arg = out_dim;
    var i_arg = in_dim;
    var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
    try rt.launch(gemm_q4_0, (out_dim + 3) / 4, 1, 1, 256, 1, 1, 0, null, &args);
    try hip.check(rt.hipDeviceSynchronize());

    const h_y = try alloc.alloc(f32, M * out_dim);
    try hip.check(rt.hipMemcpy(h_y.ptr, d_y, h_y.len * 4, hip.hipMemcpyDeviceToHost));

    // CPU FP64 reference over Q4_0 split-half nibble layout
    const nb = in_dim / 32;
    var max_err: f64 = 0.0;
    for (0..M) |m| {
        for (0..out_dim) |r| {
            var acc: f64 = 0.0;
            for (0..nb) |b| {
                const blk_off = (r * nb + b) * 18;
                const d_bits = std.mem.readInt(u16, w_bytes[blk_off..][0..2], .little);
                const d_val: f64 = @floatCast(@as(f16, @bitCast(d_bits)));
                for (0..16) |j| {
                    const q = w_bytes[blk_off + 2 + j];
                    const lo: f64 = @floatFromInt(@as(i32, q & 0x0F) - 8);
                    const hi: f64 = @floatFromInt(@as(i32, q >> 4) - 8);
                    acc += d_val * lo * @as(f64, h_x[m * in_dim + b * 32 + j]);
                    acc += d_val * hi * @as(f64, h_x[m * in_dim + b * 32 + 16 + j]);
                }
            }
            const err = @abs(acc - @as(f64, h_y[m * out_dim + r]));
            if (err > max_err) max_err = err;
        }
    }
    std.debug.print("Gate 0 Q4_0 CPU-vs-GPU (M=8, 3072x2304): max_abs_err = {e:.3} ({s})\n", .{
        max_err,
        if (max_err < 1e-4) "PASS" else "FAIL",
    });
    if (max_err >= 1e-4) std.process.exit(1);
}
