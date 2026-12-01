const std = @import("std");
const hip = @import("hip.zig");
const engine = @import("engine.zig");

fn printCounts(name: []const u8, eng: *const engine.Engine, map: *std.AutoHashMap(usize, usize)) void {
    const Entry = struct { name: []const u8, ptr: usize };
    var known: std.ArrayList(Entry) = .empty;
    defer known.deinit(std.heap.page_allocator);

    const k_names = [_][]const u8{
        "gemv_f32", "gemv_q8_0", "gemv_q5_0", "gemv_q4_k", "gemv_q6_k", "gemv_iq4_nl",
        "moe_gemv_iq3_s", "moe_gemv_iq3_xxs", "moe_gemv_q5_0", "moe_gemv_iq4_nl",
        "gemm_m4_q4_k", "gemm_m4_q6_k", "gemm_m4_q8_0",
        "moe_grouped_m4_iq3_s", "moe_grouped_m4_iq3_xxs", "moe_grouped_m4_q5_0", "moe_grouped_m4_iq4_nl",
        "rmsnorm_f32", "clip_l2_f32", "mix_attn_f32", "mix_attn_fused_f32",
        "shortconv_decode_f32", "moe_router_topk_f32", "situ_mul_f32", "moe_reduce_f32",
        "vec_add_f32", "vec_mul_sigmoid_f32", "loop_control_f32", "logit_softcap_f32",
        "kv_store_f16", "attn_rel_decode_f32", "kv_store_q4_0", "attn_rel_decode_q4_0",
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

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var counts = std.AutoHashMap(usize, usize).init(alloc);
    defer counts.deinit();

    counts.clearRetainingCapacity();
    hip.HipRuntime.audit_counts = &counts;
    var eng = try engine.Engine.init(alloc, "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf", "kernels/inkling_decode.hsaco", 65536);
    hip.HipRuntime.audit_counts = null;
    printCounts("c1 Decode Graph", &eng, &counts);

    try eng.initPrefill("kernels/inkling_prefill.hsaco");
    counts.clearRetainingCapacity();
    hip.HipRuntime.audit_counts = &counts;
    var toks = [4]u32{ 1, 2, 3, 4 };
    var out_toks: [4]u32 = undefined;
    try eng.verifyBlock4Graph(1, &toks, eng.k.gemm_m4_q6_k, &out_toks);
    hip.HipRuntime.audit_counts = null;
    var v4_nodes: usize = 0;
    try hip.check(eng.rt.hipGraphGetNodes(eng.verify_graph_4, null, &v4_nodes));
    std.debug.print("Verify M=4 hipGraphGetNodes = {d}\n", .{v4_nodes});
    printCounts("Verify M=4 Graph", &eng, &counts);
}
