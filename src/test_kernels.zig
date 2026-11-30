const std = @import("std");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const quant = @import("quant.zig");

fn testTensorGemv(
    alloc: std.mem.Allocator,
    rt: *const hip.HipRuntime,
    hmod: hip.hipModule_t,
    gf: *const gguf.GgufFile,
    tensor_name: []const u8,
    kernel_name: [*:0]const u8,
) !void {
    const idx = gf.tensor_map.get(tensor_name) orelse return error.MissingTensor;
    const t = gf.tensors[idx];
    const in_dim: usize = @intCast(t.dims[0]);
    const out_dim: usize = @intCast(t.dims[1]);
    const raw = gf.tensorData(t);
    const slice_bytes = (raw.len / @as(usize, @intCast(t.dims[2]))); // handle 2D or 1st expert of 3D
    const w_bytes = raw[0..slice_bytes];

    const x = try alloc.alloc(f32, in_dim);
    defer alloc.free(x);
    for (0..in_dim) |i| {
        x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.125;
    }

    // CPU FP64 reference
    const row_f32 = try alloc.alloc(f32, in_dim);
    defer alloc.free(row_f32);
    const y_ref = try alloc.alloc(f32, out_dim);
    defer alloc.free(y_ref);
    const row_bytes = slice_bytes / out_dim;
    for (0..out_dim) |r| {
        try quant.dequantizeRow(t.ggml_type, w_bytes[r * row_bytes .. (r + 1) * row_bytes], row_f32);
        var acc: f64 = 0.0;
        for (0..in_dim) |c| {
            acc += @as(f64, row_f32[c]) * @as(f64, x[c]);
        }
        y_ref[r] = @floatCast(acc);
    }

    // GPU
    var dW = try rt.alloc(w_bytes.len);
    defer _ = rt.hipFree(dW);
    var dX = try rt.alloc(in_dim * 4);
    defer _ = rt.hipFree(dX);
    var dY = try rt.alloc(out_dim * 4);
    defer _ = rt.hipFree(dY);

    try rt.upload(dW, w_bytes);
    try rt.upload(dX, std.mem.sliceAsBytes(x));

    var hfunc: hip.hipFunction_t = null;
    try hip.check(rt.hipModuleGetFunction(&hfunc, hmod, kernel_name));

    var out_u32: u32 = @intCast(out_dim);
    var in_u32: u32 = @intCast(in_dim);
    const gx: u32 = (@as(u32, @intCast(out_dim)) + 3) / 4;

    if (t.dims[2] > 1) {
        var exp_id: i32 = 0;
        var dExp = try rt.alloc(4);
        defer _ = rt.hipFree(dExp);
        try rt.upload(dExp, std.mem.asBytes(&exp_id));
        var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dExp), @ptrCast(&dY), @ptrCast(&out_u32), @ptrCast(&in_u32) };
        try rt.launch(hfunc, gx, 1, 1, 256, 1, 1, 0, null, &args);
    } else {
        var args = [_]?*anyopaque{ @ptrCast(&dW), @ptrCast(&dX), @ptrCast(&dY), @ptrCast(&out_u32), @ptrCast(&in_u32) };
        try rt.launch(hfunc, gx, 1, 1, 256, 1, 1, 0, null, &args);
    }
    try hip.check(rt.hipDeviceSynchronize());

    const y_gpu = try alloc.alloc(f32, out_dim);
    defer alloc.free(y_gpu);
    try rt.download(std.mem.sliceAsBytes(y_gpu), dY);

    var max_err: f32 = 0.0;
    for (0..out_dim) |r| {
        const diff = @abs(y_gpu[r] - y_ref[r]);
        if (diff > max_err) max_err = diff;
    }
    std.debug.print("  {s:32} ({s:8}, {d}x{d}): max_abs_err = {e:.3} {s}\n", .{
        tensor_name,
        @tagName(t.ggml_type),
        out_dim,
        in_dim,
        max_err,
        if (max_err < 1e-3) "PASS" else "FAIL",
    });
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var rt = try hip.HipRuntime.init();
    defer rt.deinit();
    try hip.check(rt.hipSetDevice(0));

    var hmod: hip.hipModule_t = null;
    try hip.check(rt.hipModuleLoad(&hmod, "kernels/inkling_decode.hsaco"));
    defer _ = rt.hipModuleUnload(hmod);

    var gf = try gguf.GgufFile.open(alloc, "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf");
    defer gf.close();

    std.debug.print("Verifying GPU Wave64 GEMV kernels vs CPU FP64 on real Inkling weights:\n", .{});
    try testTensorGemv(alloc, &rt, hmod, &gf, "blk.0.attn_gate.weight", "gemv_q8_0");
    try testTensorGemv(alloc, &rt, hmod, &gf, "blk.0.attn_q.weight", "gemv_q4_k");
    try testTensorGemv(alloc, &rt, hmod, &gf, "blk.0.ffn_down_exps.weight", "moe_gemv_q5_0");
    try testTensorGemv(alloc, &rt, hmod, &gf, "blk.0.ffn_gate_up_exps.weight", "moe_gemv_iq3_s");
    // Find an IQ3_XXS and IQ4_NL tensor in blk.6..17
    for (gf.tensors) |t| {
        if (t.ggml_type == .IQ3_XXS) {
            try testTensorGemv(alloc, &rt, hmod, &gf, t.name, "moe_gemv_iq3_xxs");
            break;
        }
    }
    for (gf.tensors) |t| {
        if (t.ggml_type == .IQ4_NL) {
            try testTensorGemv(alloc, &rt, hmod, &gf, t.name, "moe_gemv_iq4_nl");
            break;
        }
    }
}
