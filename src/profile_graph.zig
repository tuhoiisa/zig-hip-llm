const std = @import("std");
const hip = @import("hip.zig");
const engine = @import("engine.zig");

fn printCounts(name: []const u8, eng: *const engine.Engine, map: *std.AutoHashMap(usize, usize)) void {
    const Entry = struct { name: []const u8, ptr: usize };
    var known: std.ArrayList(Entry) = .empty;
    defer known.deinit(std.heap.page_allocator);

    const k_names = [_][]const u8{
        "gemv_f32", "gemv_q8_0", "gemv_q8_0_gate_sink", "gemv_q5_0", "gemv_q4_k", "gemv_q4_k_qkvr", "gemv_q4_k_q8_1_sudot4", "gemv_q4_k_qkvr_q8_1", "gemv_q6_k", "gemv_iq4_nl",
        "moe_gemv_iq3_s", "moe_gemv_iq3_xxs", "moe_gemv_q5_0", "moe_gemv_iq4_nl",
        "gemm_m4_q4_k", "gemm_m4_q4_k_qkvr", "gemm_m4_q6_k", "gemm_m4_q8_0", "gemm_m4_q8_0_gate_sink",
        "moe_grouped_m4_iq3_s", "moe_grouped_m4_iq3_xxs", "moe_grouped_m4_q5_0", "moe_grouped_m4_iq4_nl",
        "rmsnorm_f32", "rmsnorm_q8_1_f32", "rmsnorm3_f32", "rmsnorm3_q8_1_f32", "rmsnorm3_m4_f32", "clip_l2_f32", "mix_attn_f32", "mix_attn_fused_f32", "mix_attn_rmsnorm_f32",
        "shortconv_decode_f32", "shortconv_kv_decode_f32", "moe_router_topk_f32", "moe_router_fused32_f32", "qkv_r_post_f32", "qkv_r_post_m4_f32",
        "situ_mul_f32", "moe_reduce_f32", "moe_reduce_shortconv_f32",
        "vec_add_f32", "vec_mul_sigmoid_f32", "loop_control_f32", "ctrl_down_norm_f32", "loop_control_apply_f32", "ctrl_down_norm3_f32", "loop_control_apply3_f32",
        "ctrl_down_norm_m4_f32", "loop_control_apply_m4_f32", "logit_softcap_f32",
        "kv_store_f16", "attn_rel_decode_f32", "attn_rel_split_f32", "kv_store_q4_0", "attn_rel_decode_q4_0", "attn_rel_split_q4_0", "attn_rel_combine_f32",
        "argmax_f32", "embed_lookup_q4_k", "compute_tau_f32", "inc_pos_u32", "vec_scale_dev_f32",
    };
    inline for (k_names) |fname| {
        known.append(std.heap.page_allocator, .{ .name = fname, .ptr = @intFromPtr(@field(eng.k, fname)) }) catch {};
    }
    if (eng.pk) |pk| {
        const pk_names = [_][]const u8{
            "f32_to_f16_pad", "dequant_q4_k_f16", "dequant_q8_0_f16", "dequant_q6_k_f16",
            "gemm_f16_wmma_prefill", "gemm_f32_prefill", "shortconv_prefill_f32",
            "kv_store_prefill_f16", "kv_store_prefill_q4_0", "attn_rel_prefill_f16", "attn_rel_prefill_q4_0",
            "embed_lookup_prefill_q4_k", "clip_l2_prefill_f32", "mix_attn_prefill_f32",
            "moe_router_topk_prefill_f32", "moe_reduce_prefill_f32", "moe_group_experts_prefill",
            "moe_grouped_iq3_s_prefill", "moe_grouped_iq3_xxs_prefill", "moe_grouped_q5_0_prefill", "moe_grouped_iq4_nl_prefill",
            "ctrl_prep_prefill_f32", "loop_control_prefill_f32", "deinterleave3_prefill_f32",
        };
        inline for (pk_names) |fname| {
            known.append(std.heap.page_allocator, .{ .name = fname, .ptr = @intFromPtr(@field(pk, fname)) }) catch {};
        }
    }

    const Row = struct { name: []const u8, count: usize };
    var rows: std.ArrayList(Row) = .empty;
    defer rows.deinit(std.heap.page_allocator);

    var total: usize = 0;
    var it = map.iterator();
    while (it.next()) |kv| {
        total += kv.value_ptr.*;
        var label: []const u8 = "unknown";
        for (known.items) |k| {
            if (k.ptr == kv.key_ptr.*) {
                label = k.name;
                break;
            }
        }
        rows.append(std.heap.page_allocator, .{ .name = label, .count = kv.value_ptr.* }) catch {};
    }

    std.mem.sort(Row, rows.items, {}, struct {
        fn cmp(_: void, a: Row, b: Row) bool {
            return a.count > b.count;
        }
    }.cmp);

    std.debug.print("\n=== {s} Kernel Launch Audit (total kernel launches = {d}) ===\n", .{ name, total });
    for (rows.items) |r| {
        std.debug.print("  {s: <32} | {d:4} launches\n", .{ r.name, r.count });
    }
}

fn printGraphNodeTypes(name: []const u8, rt: *const hip.HipRuntime, graph: hip.hipGraph_t, alloc: std.mem.Allocator) !void {
    var total: usize = 0;
    try hip.check(rt.hipGraphGetNodes(graph, null, &total));
    const nodes = try alloc.alloc(hip.hipGraphNode_t, total);
    defer alloc.free(nodes);
    var n: usize = total;
    try hip.check(rt.hipGraphGetNodes(graph, @ptrCast(nodes.ptr), &n));
    var n_kernel: usize = 0;
    var n_memcpy: usize = 0;
    var n_memset: usize = 0;
    var n_other: usize = 0;
    for (nodes[0..n]) |node| {
        var ntype: hip.hipGraphNodeType = 999;
        try hip.check(rt.hipGraphNodeGetType(node, &ntype));
        switch (ntype) {
            hip.hipGraphNodeTypeKernel => n_kernel += 1,
            hip.hipGraphNodeTypeMemcpy => n_memcpy += 1,
            hip.hipGraphNodeTypeMemset => n_memset += 1,
            else => n_other += 1,
        }
    }
    std.debug.print("=== {s} HIP Graph Nodes: total={d} (kernel={d}, memcpy={d}, memset={d}, other={d}) ===\n", .{
        name, n, n_kernel, n_memcpy, n_memset, n_other,
    });
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var counts = std.AutoHashMap(usize, usize).init(alloc);
    defer counts.deinit();

    counts.clearRetainingCapacity();
    hip.HipRuntime.audit_counts = &counts;
    var eng = try engine.Engine.init(alloc, "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf", "kernels/inkling_decode.hsaco", 4096);
    hip.HipRuntime.audit_counts = null;
    try printGraphNodeTypes("c1 Decode", &eng.rt, eng.decode_graph, alloc);
    printCounts("c1 Decode Graph", &eng, &counts);

    try eng.initPrefill("kernels/inkling_prefill.hsaco");
    counts.clearRetainingCapacity();
    hip.HipRuntime.audit_counts = &counts;
    var toks = [4]u32{ 1, 2, 3, 4 };
    var out_toks: [4]u32 = undefined;
    try eng.verifyBlock4Graph(1, &toks, eng.k.gemm_m4_q6_k, &out_toks);
    hip.HipRuntime.audit_counts = null;
    try printGraphNodeTypes("Verify M=4", &eng.rt, eng.verify_graph_4, alloc);
    printCounts("Verify M=4 Graph", &eng, &counts);
}
