const std = @import("std");
const engine = @import("engine.zig");
const hip = @import("hip.zig");

fn checkBuf(rt: *const hip.HipRuntime, label: []const u8, ptr: ?*anyopaque, n: usize) !void {
    const buf = try std.heap.page_allocator.alloc(f32, n);
    defer std.heap.page_allocator.free(buf);
    try rt.download(std.mem.sliceAsBytes(buf), ptr);
    var nans: usize = 0;
    var max_v: f32 = 0;
    for (buf) |v| {
        if (std.math.isNan(v) or std.math.isInf(v)) nans += 1 else if (@abs(v) > max_v) max_v = @abs(v);
    }
    std.debug.print("  {s:16}: nans={d}/{d}, max={e:.3}\n", .{ label, nans, n, max_v });
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const model_path = "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf";
    const dec_hsaco = "kernels/inkling_decode.hsaco";
    const pre_hsaco = "kernels/inkling_prefill.hsaco";

    var eng = try engine.Engine.init(alloc, model_path, dec_hsaco, 8192);
    try eng.initPrefill(pre_hsaco);
    const pk = &eng.pk.?;

    var ids: [64]u32 = undefined;
    for (0..64) |i| ids[i] = @intCast(100 + i * 7);

    for (0..3) |trial| {
        try eng.resetState();
        try eng.rt.upload(eng.d_p_tok_ids, std.mem.sliceAsBytes(&ids));
        {
            var e_arg = eng.tok_embd;
            var id_arg = eng.d_p_tok_ids;
            var o_arg = eng.d_p_cur;
            var d_arg = eng.n_embd;
            var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try eng.rt.launch(pk.embed_lookup_prefill_q4_k, (eng.n_embd + 255) / 256, 64, 1, 256, 1, 1, 0, eng.stream, &args);
        }
        var blocks: std.ArrayList(?*anyopaque) = .empty;
        defer blocks.deinit(alloc);
        try eng.buildLayerPrefill(0, 0, 64, 0, &blocks, null, null);
        try hip.check(eng.rt.hipStreamSynchronize(eng.stream));
        var sum_q: f64 = 0;
        var sum_ao: f64 = 0;
        var sum_ag: f64 = 0;
        var sum_ap: f64 = 0;
        var buf: [64 * 3072]f32 = undefined;
        try eng.rt.download(std.mem.sliceAsBytes(&buf), eng.d_p_q);
        for (buf) |v| sum_q += v;
        try eng.rt.download(std.mem.sliceAsBytes(&buf), eng.d_p_attn_out);
        for (buf) |v| sum_ao += v;
        try eng.rt.download(std.mem.sliceAsBytes(&buf), eng.d_p_attn_gate);
        for (buf) |v| sum_ag += v;
        try eng.rt.download(std.mem.sliceAsBytes(buf[0 .. 64 * 2304]), eng.d_p_attn_proj);
        for (buf[0 .. 64 * 2304]) |v| sum_ap += v;
        std.debug.print("Trial {d}: sum_q={d:.3} sum_ao={d:.3} sum_ag={d:.3} sum_ap={d:.3}\n", .{ trial, sum_q, sum_ao, sum_ag, sum_ap });
    }
}
