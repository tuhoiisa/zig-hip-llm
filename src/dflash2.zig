const std = @import("std");
const hip = @import("hip.zig");
const gguf = @import("gguf.zig");
const engine = @import("engine.zig");

pub const DFlash2Kernels = struct {
    hmod: hip.hipModule_t,
    pack_taps_f32: hip.hipFunction_t,
    rmsnorm_rows_f32: hip.hipFunction_t,
    qk_norm_rope_f32: hip.hipFunction_t,
    kv_store_f16: hip.hipFunction_t,
    dflash2_conv_f32: hip.hipFunction_t,
    dflash2_attn_f32: hip.hipFunction_t,
    swiglu_f32: hip.hipFunction_t,
    add_res_f32: hip.hipFunction_t,
    gemm_q8_0_m: hip.hipFunction_t,
    quantize_q8_1_m: hip.hipFunction_t,
    gemm_q8_0_q8_1_m: hip.hipFunction_t,
    gemm_iq4_nl_q8_1_m: hip.hipFunction_t,
    topk16_f32: hip.hipFunction_t,
    selector_score_f32: hip.hipFunction_t,
    dflash2_gemm_q6_k_m8: hip.hipFunction_t,

    pub fn load(rt: *const hip.HipRuntime, path: [*:0]const u8) !DFlash2Kernels {
        var hmod: hip.hipModule_t = null;
        try hip.check(rt.hipModuleLoad(&hmod, path));
        return .{
            .hmod = hmod,
            .pack_taps_f32 = try engine.Kernels.getF(rt, hmod, "pack_taps_f32"),
            .rmsnorm_rows_f32 = try engine.Kernels.getF(rt, hmod, "rmsnorm_rows_f32"),
            .qk_norm_rope_f32 = try engine.Kernels.getF(rt, hmod, "qk_norm_rope_f32"),
            .kv_store_f16 = try engine.Kernels.getF(rt, hmod, "kv_store_f16"),
            .dflash2_conv_f32 = try engine.Kernels.getF(rt, hmod, "dflash2_conv_f32"),
            .dflash2_attn_f32 = try engine.Kernels.getF(rt, hmod, "dflash2_attn_f32"),
            .swiglu_f32 = try engine.Kernels.getF(rt, hmod, "swiglu_f32"),
            .add_res_f32 = try engine.Kernels.getF(rt, hmod, "add_res_f32"),
            .gemm_q8_0_m = try engine.Kernels.getF(rt, hmod, "gemm_q8_0_m"),
            .quantize_q8_1_m = try engine.Kernels.getF(rt, hmod, "quantize_q8_1_m"),
            .gemm_q8_0_q8_1_m = try engine.Kernels.getF(rt, hmod, "gemm_q8_0_q8_1_m"),
            .gemm_iq4_nl_q8_1_m = try engine.Kernels.getF(rt, hmod, "gemm_iq4_nl_q8_1_m"),
            .topk16_f32 = try engine.Kernels.getF(rt, hmod, "topk16_f32"),
            .selector_score_f32 = try engine.Kernels.getF(rt, hmod, "selector_score_f32"),
            .dflash2_gemm_q6_k_m8 = try engine.Kernels.getF(rt, hmod, "dflash2_gemm_q6_k_m8"),
        };
    }
};

pub const WeightTensor = struct {
    ptr: ?*anyopaque,
    gtype: gguf.GgmlType,
};

pub const DFlash2Layer = struct {
    attn_norm: ?*anyopaque,
    attn_conv_base: ?*anyopaque,
    attn_conv_proj: WeightTensor,
    wq: WeightTensor,
    wk: WeightTensor,
    wv: WeightTensor,
    wo: WeightTensor,
    q_norm: ?*anyopaque,
    k_norm: ?*anyopaque,
    ffn_norm: ?*anyopaque,
    ffn_conv_base: ?*anyopaque,
    ffn_conv_proj: WeightTensor,
    ffn_gate: WeightTensor,
    ffn_up: WeightTensor,
    ffn_down: WeightTensor,
};

pub const DFlash2Draft = struct {
    eng: *engine.Engine,
    dk: DFlash2Kernels,
    alloc: std.mem.Allocator,

    n_layer: usize = 5,
    block_size: usize = 8,
    dim: u32 = 2304,
    n_ff: u32 = 6912,
    n_head: u32 = 32,
    n_head_kv: u32 = 8,
    head_dim: u32 = 128,
    swa: u32 = 2048,
    rope_theta: f32 = 10000.0,
    rms_eps: f32 = 1e-6,
    conv_g: u32 = 16,
    sel_rank: u32 = 256,
    sel_top_k: u32 = 16,
    softcap: f32 = 30.0,
    mask_tok: u32 = 200056,

    tok_embd_norm: ?*anyopaque,
    fc_w: WeightTensor,
    enc_out_norm: ?*anyopaque,
    out_norm: ?*anyopaque,
    sel_hidden: WeightTensor,
    sel_pred: ?*anyopaque,
    sel_succ: ?*anyopaque,
    layers: []DFlash2Layer,

    k_caches: [5]?*anyopaque,
    v_caches: [5]?*anyopaque,

    // Scratch buffers
    ctx_start_pos: u32 = 0,
    d_tok_ids: ?*anyopaque,
    d_pos: ?*anyopaque,
    d_ctx_in: ?*anyopaque,
    d_ctx_g: ?*anyopaque,
    d_x: ?*anyopaque,
    d_norm: ?*anyopaque,
    d_dyn: ?*anyopaque,
    d_q: ?*anyopaque,
    d_k: ?*anyopaque,
    d_v: ?*anyopaque,
    d_attn_out: ?*anyopaque,
    d_proj: ?*anyopaque,
    d_gate: ?*anyopaque,
    d_up: ?*anyopaque,
    d_logits: ?*anyopaque,
    d_cand: ?*anyopaque,
    d_unary: ?*anyopaque,
    d_gate_sel: ?*anyopaque,
    d_scores: ?*anyopaque,
    d_xq: ?*anyopaque,
    d_xd: ?*anyopaque,
    h_stage: *HostStaging = undefined,
    draft_graph: hip.hipGraph_t = null,
    draft_graph_exec: hip.hipGraphExec_t = null,

    pub const HostStaging = struct {
        pos_pair: [2]u32 = .{ 0, 0 },
        inj_pos: u32 = 0,
        tok_ids: [8]u32 = @splat(0),
        cand: [7][16]u32 = undefined,
        scores: [7][16][16]f32 = undefined,
    };

    fn resolveTensorIdx(gf: *const gguf.GgufFile, name: []const u8, alt_name: []const u8) ?usize {
        if (gf.tensor_map.get(name)) |idx| return idx;
        if (alt_name.len > 0) {
            if (gf.tensor_map.get(alt_name)) |idx| return idx;
        }
        return null;
    }

    fn uploadWeightSoA(alloc: std.mem.Allocator, rt: *const hip.HipRuntime, gf: *const gguf.GgufFile, name: []const u8, alt_name: []const u8) !WeightTensor {
        const idx = resolveTensorIdx(gf, name, alt_name) orelse {
            std.debug.print("[dflash2] MissingTensor (SoA): {s} / {s}\n", .{ name, alt_name });
            return error.MissingTensor;
        };
        const t = gf.tensors[idx];
        const data = gf.tensorData(t);
        const soa = try alloc.alloc(u8, data.len);
        defer alloc.free(soa);
        if (t.ggml_type == .Q8_0) {
            const n_blocks = data.len / 34;
            const qs_dst = soa[0 .. n_blocks * 32];
            const d_dst = soa[n_blocks * 32 .. data.len];
            for (0..n_blocks) |b| {
                @memcpy(d_dst[b * 2 .. b * 2 + 2], data[b * 34 .. b * 34 + 2]);
                @memcpy(qs_dst[b * 32 .. b * 32 + 32], data[b * 34 + 2 .. b * 34 + 34]);
            }
        } else if (t.ggml_type == .IQ4_NL) {
            const n_blocks = data.len / 18;
            const qs_dst = soa[0 .. n_blocks * 16];
            const d_dst = soa[n_blocks * 16 .. data.len];
            for (0..n_blocks) |b| {
                @memcpy(d_dst[b * 2 .. b * 2 + 2], data[b * 18 .. b * 18 + 2]);
                @memcpy(qs_dst[b * 16 .. b * 16 + 16], data[b * 18 + 2 .. b * 18 + 18]);
            }
        } else {
            std.debug.print("[dflash2] Unsupported tensor type {} for {s}\n", .{ t.ggml_type, name });
            return error.UnsupportedTensorType;
        }
        const ptr = try rt.alloc(data.len);
        try rt.upload(ptr, soa);
        return .{ .ptr = ptr, .gtype = t.ggml_type };
    }

    fn uploadRaw(rt: *const hip.HipRuntime, gf: *const gguf.GgufFile, name: []const u8, alt_name: []const u8) !?*anyopaque {
        const idx = resolveTensorIdx(gf, name, alt_name) orelse {
            std.debug.print("[dflash2] MissingTensor (Raw): {s} / {s}\n", .{ name, alt_name });
            return error.MissingTensor;
        };
        const data = gf.tensorData(gf.tensors[idx]);
        const ptr = try rt.alloc(data.len);
        try rt.upload(ptr, data);
        return ptr;
    }

    fn uploadPinnedMapped(rt: *const hip.HipRuntime, gf: *const gguf.GgufFile, name: []const u8, alt_name: []const u8, max_bytes: usize) !?*anyopaque {
        const idx = resolveTensorIdx(gf, name, alt_name) orelse {
            std.debug.print("[dflash2] MissingTensor (Pinned): {s} / {s}\n", .{ name, alt_name });
            return error.MissingTensor;
        };
        const full_data = gf.tensorData(gf.tensors[idx]);
        const data = full_data[0..@min(full_data.len, max_bytes)];
        var host_ptr: ?*anyopaque = null;
        try hip.check(rt.hipHostMalloc(&host_ptr, data.len, hip.hipHostMallocPortable | hip.hipHostMallocMapped));
        @memcpy(@as([*]u8, @ptrCast(host_ptr.?))[0..data.len], data);
        var dev_ptr: ?*anyopaque = null;
        try hip.check(rt.hipHostGetDevicePointer(&dev_ptr, host_ptr, 0));
        return dev_ptr;
    }

    pub fn init(alloc: std.mem.Allocator, eng: *engine.Engine, gguf_path: [*:0]const u8, hsaco_path: [*:0]const u8) !DFlash2Draft {
        var gf = try gguf.GgufFile.open(alloc, gguf_path);
        defer gf.close();
        const rt = &eng.rt;
        const dk = try DFlash2Kernels.load(rt, hsaco_path);

        const layers = try alloc.alloc(DFlash2Layer, 5);
        for (0..5) |l| {
            var buf: [64]u8 = undefined;
            var alt: [80]u8 = undefined;
            layers[l] = .{
                .attn_norm = try uploadRaw(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.input_layernorm.weight", .{l})),
                .attn_conv_base = try uploadRaw(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_conv_base", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.attention_conv.base_kernel", .{l})),
                .attn_conv_proj = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_conv_proj.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.attention_conv.kernel_projection.weight", .{l})),
                .wq = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.self_attn.q_proj.weight", .{l})),
                .wk = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.self_attn.k_proj.weight", .{l})),
                .wv = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.self_attn.v_proj.weight", .{l})),
                .wo = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.self_attn.o_proj.weight", .{l})),
                .q_norm = try uploadRaw(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q_norm.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.self_attn.q_norm.weight", .{l})),
                .k_norm = try uploadRaw(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_norm.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.self_attn.k_norm.weight", .{l})),
                .ffn_norm = try uploadRaw(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_norm.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.post_attention_layernorm.weight", .{l})),
                .ffn_conv_base = try uploadRaw(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_conv_base", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.mlp_conv.base_kernel", .{l})),
                .ffn_conv_proj = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_conv_proj.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.mlp_conv.kernel_projection.weight", .{l})),
                .ffn_gate = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.mlp.gate_proj.weight", .{l})),
                .ffn_up = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.mlp.up_proj.weight", .{l})),
                .ffn_down = try uploadWeightSoA(alloc, rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.weight", .{l}), try std.fmt.bufPrint(&alt, "layers.{d}.mlp.down_proj.weight", .{l})),
            };
        }

        const kv_bytes: usize = 2048 * 8 * 128 * 2;
        var k_caches: [5]?*anyopaque = undefined;
        var v_caches: [5]?*anyopaque = undefined;
        for (0..5) |l| {
            k_caches[l] = try rt.alloc(kv_bytes);
            v_caches[l] = try rt.alloc(kv_bytes);
            try hip.check(rt.hipMemset(k_caches[l], 0, kv_bytes));
            try hip.check(rt.hipMemset(v_caches[l], 0, kv_bytes));
        }

        const dim: usize = 2304;
        const max_m: usize = 8;
        const cb_max_bytes: usize = @as(usize, eng.n_vocab_unpadded) * 8 * 34;
        var h_stage_ptr: ?*anyopaque = null;
        try hip.check(rt.hipHostMalloc(&h_stage_ptr, @sizeOf(HostStaging), 0));
        const h_stage: *HostStaging = @ptrCast(@alignCast(h_stage_ptr.?));
        h_stage.* = .{};
        return .{
            .eng = eng,
            .dk = dk,
            .alloc = alloc,
            .tok_embd_norm = if (gf.tensor_map.contains("token_embd_norm.weight")) try uploadRaw(rt, &gf, "token_embd_norm.weight", "") else eng.tok_norm,
            .fc_w = try uploadWeightSoA(alloc, rt, &gf, "fc.weight", ""),
            .enc_out_norm = try uploadRaw(rt, &gf, "enc.output_norm.weight", "hidden_norm.weight"),
            .out_norm = try uploadRaw(rt, &gf, "output_norm.weight", "norm.weight"),
            .sel_hidden = try uploadWeightSoA(alloc, rt, &gf, "selector_hidden.weight", "candidate_selector.hidden_projection.weight"),
            .sel_pred = try uploadPinnedMapped(rt, &gf, "selector_predecessor.weight", "candidate_selector.predecessor_codebook", cb_max_bytes),
            .sel_succ = try uploadPinnedMapped(rt, &gf, "selector_successor.weight", "candidate_selector.successor_codebook", cb_max_bytes),
            .layers = layers,
            .k_caches = k_caches,
            .v_caches = v_caches,
            .d_tok_ids = try rt.alloc(max_m * 4),
            .d_pos = try rt.alloc(8),
            .d_ctx_in = try rt.alloc(max_m * 4 * dim * 4),
            .d_ctx_g = try rt.alloc(max_m * dim * 4),
            .d_x = try rt.alloc(max_m * dim * 4),
            .d_norm = try rt.alloc(max_m * dim * 4),
            .d_dyn = try rt.alloc(max_m * 576 * 4),
            .d_q = try rt.alloc(max_m * 4096 * 4),
            .d_k = try rt.alloc(max_m * 1024 * 4),
            .d_v = try rt.alloc(max_m * 1024 * 4),
            .d_attn_out = try rt.alloc(max_m * 4096 * 4),
            .d_proj = try rt.alloc(max_m * dim * 4),
            .d_gate = try rt.alloc(max_m * 6912 * 4),
            .d_up = try rt.alloc(max_m * 6912 * 4),
            .d_logits = try rt.alloc(7 * eng.n_vocab_unpadded * 4),
            .d_cand = try rt.alloc(7 * 16 * 4),
            .d_unary = try rt.alloc(7 * 16 * 4),
            .d_gate_sel = try rt.alloc(7 * 256 * 4),
            .d_scores = try rt.alloc(7 * 16 * 16 * 4),
            .d_xq = try rt.alloc(max_m * 4 * dim),
            .d_xd = try rt.alloc(max_m * (4 * dim / 32) * 4),
            .h_stage = h_stage,
        };
    }

    fn launchQuantizeQ8_1(self: *DFlash2Draft, x: ?*anyopaque, m: u32, in_dim: u32) !void {
        const nb = in_dim >> 5;
        var x_arg = x;
        var q_arg = self.d_xq;
        var d_arg = self.d_xd;
        var i_arg = in_dim;
        var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&q_arg), @ptrCast(&d_arg), @ptrCast(&i_arg) };
        try self.eng.rt.launch(self.dk.quantize_q8_1_m, (nb + 7) / 8, m, 1, 256, 1, 1, 0, self.eng.stream, &args);
    }

    fn launchGemmQ8SoA(self: *DFlash2Draft, w: WeightTensor, y: ?*anyopaque, m: u32, out_dim: u32, in_dim: u32) !void {
        var w_arg = w.ptr;
        var q_arg = self.d_xq;
        var d_arg = self.d_xd;
        var y_arg = y;
        var m_arg = m;
        var o_arg = out_dim;
        var i_arg = in_dim;
        var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&q_arg), @ptrCast(&d_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
        const fn_gemm = if (w.gtype == .IQ4_NL) self.dk.gemm_iq4_nl_q8_1_m else self.dk.gemm_q8_0_q8_1_m;
        try self.eng.rt.launch(fn_gemm, (out_dim + 63) / 64, 1, 1, 256, 1, 1, 0, self.eng.stream, &args);
    }

    fn launchRmsNorm(self: *DFlash2Draft, x: ?*anyopaque, w: ?*anyopaque, out: ?*anyopaque, m: u32, dim: u32) !void {
        var x_arg = x;
        var w_arg = w;
        var o_arg = out;
        var d_arg = dim;
        var e_arg = self.rms_eps;
        var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&w_arg), @ptrCast(&o_arg), @ptrCast(&d_arg), @ptrCast(&e_arg) };
        try self.eng.rt.launch(self.dk.rmsnorm_rows_f32, m, 1, 1, 256, 1, 1, 0, self.eng.stream, &args);
    }

    fn launchQkRope(self: *DFlash2Draft, x: ?*anyopaque, w: ?*anyopaque, n_heads: u32, m: u32) !void {
        var x_arg = x;
        var w_arg = w;
        var p_arg = self.d_pos;
        var nh_arg = n_heads;
        var th_arg = self.rope_theta;
        var e_arg = self.rms_eps;
        var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&w_arg), @ptrCast(&p_arg), @ptrCast(&nh_arg), @ptrCast(&th_arg), @ptrCast(&e_arg) };
        try self.eng.rt.launch(self.dk.qk_norm_rope_f32, n_heads, m, 1, 64, 1, 1, 0, self.eng.stream, &args);
    }

    fn launchConv(self: *DFlash2Draft, hidden: ?*anyopaque, dyn: ?*anyopaque, base: ?*anyopaque, out: ?*anyopaque, m: u32, side: u32) !void {
        var h_arg = hidden;
        var d_arg = dyn;
        var b_arg = base;
        var o_arg = out;
        var dim_arg = self.dim;
        var g_arg = self.conv_g;
        var s_arg = side;
        var args = [_]?*anyopaque{ @ptrCast(&h_arg), @ptrCast(&d_arg), @ptrCast(&b_arg), @ptrCast(&o_arg), @ptrCast(&dim_arg), @ptrCast(&g_arg), @ptrCast(&s_arg) };
        try self.eng.rt.launch(self.dk.dflash2_conv_f32, (self.dim + 255) / 256, m, 1, 256, 1, 1, 0, self.eng.stream, &args);
    }

    pub fn reset(self: *DFlash2Draft) !void {
        return self.resetAt(0);
    }

    pub fn resetAt(self: *DFlash2Draft, start_pos: u32) !void {
        const kv_bytes: usize = @as(usize, self.swa) * 1024 * 2;
        for (0..self.n_layer) |l| {
            try hip.check(self.eng.rt.hipMemsetAsync(self.k_caches[l], 0, kv_bytes, self.eng.stream));
            try hip.check(self.eng.rt.hipMemsetAsync(self.v_caches[l], 0, kv_bytes, self.eng.stream));
        }
        self.ctx_start_pos = start_pos;
        self.h_stage.pos_pair = .{ start_pos, start_pos };
        try hip.check(self.eng.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos_pair, 8, hip.hipMemcpyHostToDevice, self.eng.stream));
        try hip.check(self.eng.rt.hipStreamSynchronize(self.eng.stream));
    }

    pub fn injectContext(self: *DFlash2Draft, d_taps: ?*anyopaque, n_tokens: u32, tap_stride: u32, pos_start: u32) !void {
        const rt = &self.eng.rt;
        const stream = self.eng.stream;
        try hip.check(rt.hipStreamSynchronize(stream));
        self.h_stage.inj_pos = pos_start;
        try hip.check(rt.hipMemcpyAsync(self.d_pos, &self.h_stage.inj_pos, 4, hip.hipMemcpyHostToDevice, stream));

        {
            var t_arg = d_taps;
            var o_arg = self.d_ctx_in;
            var n_arg = n_tokens;
            var ts_arg = tap_stride;
            var d_arg = self.dim;
            var args = [_]?*anyopaque{ @ptrCast(&t_arg), @ptrCast(&o_arg), @ptrCast(&n_arg), @ptrCast(&ts_arg), @ptrCast(&d_arg) };
            try rt.launch(self.dk.pack_taps_f32, (self.dim + 255) / 256, n_tokens, 1, 256, 1, 1, 0, stream, &args);
        }
        try self.launchQuantizeQ8_1(self.d_ctx_in, n_tokens, 4 * self.dim);
        try self.launchGemmQ8SoA(self.fc_w, self.d_ctx_g, n_tokens, self.dim, 4 * self.dim);
        try self.launchRmsNorm(self.d_ctx_g, self.enc_out_norm, self.d_ctx_g, n_tokens, self.dim);

        try self.launchQuantizeQ8_1(self.d_ctx_g, n_tokens, self.dim);
        for (0..self.n_layer) |l| {
            const lw = &self.layers[l];
            try self.launchGemmQ8SoA(lw.wk, self.d_k, n_tokens, 1024, self.dim);
            try self.launchGemmQ8SoA(lw.wv, self.d_v, n_tokens, 1024, self.dim);
            try self.launchQkRope(self.d_k, lw.k_norm, self.n_head_kv, n_tokens);
            var k_arg = self.d_k;
            var v_arg = self.d_v;
            var kc_arg = self.k_caches[l];
            var vc_arg = self.v_caches[l];
            var p_arg = self.d_pos;
            var c_arg = self.swa;
            var kvd_arg: u32 = 1024;
            var args = [_]?*anyopaque{ @ptrCast(&k_arg), @ptrCast(&v_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&p_arg), @ptrCast(&c_arg), @ptrCast(&kvd_arg) };
            try rt.launch(self.dk.kv_store_f16, (1024 + 255) / 256, n_tokens, 1, 256, 1, 1, 0, stream, &args);
        }
    }

    pub fn draftBlock(self: *DFlash2Draft, anchor_tok: u32, pos_anchor: u32, out_drafts: []u32) !void {
        const rt = &self.eng.rt;
        const stream = self.eng.stream;
        const M: u32 = 8;

        self.h_stage.tok_ids = .{ anchor_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok };
        self.h_stage.pos_pair = .{ pos_anchor, self.ctx_start_pos };
        try hip.check(rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, 8 * 4, hip.hipMemcpyHostToDevice, stream));
        try hip.check(rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos_pair, 8, hip.hipMemcpyHostToDevice, stream));

        if (self.draft_graph_exec == null) {
            try hip.check(rt.hipStreamBeginCapture(stream, 0));
            // 1. Target token embeddings + tok_embd_norm
        {
            const pk = &self.eng.pk.?;
            var e_arg = self.eng.tok_embd;
            var id_arg = self.d_tok_ids;
            var o_arg = self.d_x;
            var d_arg = self.dim;
            var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try rt.launch(pk.embed_lookup_prefill_q4_k, (self.dim + 255) / 256, M, 1, 256, 1, 1, 0, stream, &args);
        }
        try self.launchRmsNorm(self.d_x, self.tok_embd_norm, self.d_x, M, self.dim);

        // 2. 5 DFlash2 layers
        const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        for (0..self.n_layer) |l| {
            const lw = &self.layers[l];
            try self.launchRmsNorm(self.d_x, lw.attn_norm, self.d_norm, M, self.dim);
            try self.launchQuantizeQ8_1(self.d_norm, M, self.dim);
            try self.launchGemmQ8SoA(lw.attn_conv_proj, self.d_dyn, M, 576, self.dim);
            try self.launchConv(self.d_norm, self.d_dyn, lw.attn_conv_base, self.d_ctx_g, M, 0);
            try self.launchQuantizeQ8_1(self.d_ctx_g, M, self.dim);
            try self.launchGemmQ8SoA(lw.wq, self.d_q, M, 4096, self.dim);
            try self.launchGemmQ8SoA(lw.wk, self.d_k, M, 1024, self.dim);
            try self.launchGemmQ8SoA(lw.wv, self.d_v, M, 1024, self.dim);
            try self.launchQkRope(self.d_q, lw.q_norm, self.n_head, M);
            try self.launchQkRope(self.d_k, lw.k_norm, self.n_head_kv, M);

            {
                var q_arg = self.d_q;
                var kc_arg = self.k_caches[l];
                var vc_arg = self.v_caches[l];
                var kb_arg = self.d_k;
                var vb_arg = self.d_v;
                var o_arg = self.d_attn_out;
                var p_arg = self.d_pos;
                var nh_arg = self.n_head;
                var nhkv_arg = self.n_head_kv;
                var w_arg = self.swa;
                var m_arg = M;
                var sc_arg = qk_scale;
                var args = [_]?*anyopaque{ @ptrCast(&q_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&kb_arg), @ptrCast(&vb_arg), @ptrCast(&o_arg), @ptrCast(&p_arg), @ptrCast(&nh_arg), @ptrCast(&nhkv_arg), @ptrCast(&w_arg), @ptrCast(&m_arg), @ptrCast(&sc_arg) };
                try rt.launch(self.dk.dflash2_attn_f32, self.n_head, M, 1, 64, 1, 1, 0, stream, &args);
            }

            try self.launchQuantizeQ8_1(self.d_attn_out, M, 4096);
            try self.launchGemmQ8SoA(lw.wo, self.d_proj, M, self.dim, 4096);
            try self.launchConv(self.d_proj, self.d_dyn, lw.attn_conv_base, self.d_ctx_g, M, 1);
            {
                var a_arg = self.d_x;
                var b_arg = self.d_ctx_g;
                var o_arg = self.d_x;
                var n_arg: u32 = M * self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.add_res_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }

            try self.launchRmsNorm(self.d_x, lw.ffn_norm, self.d_norm, M, self.dim);
            try self.launchQuantizeQ8_1(self.d_norm, M, self.dim);
            try self.launchGemmQ8SoA(lw.ffn_conv_proj, self.d_dyn, M, 576, self.dim);
            try self.launchConv(self.d_norm, self.d_dyn, lw.ffn_conv_base, self.d_ctx_g, M, 0);
            try self.launchQuantizeQ8_1(self.d_ctx_g, M, self.dim);
            try self.launchGemmQ8SoA(lw.ffn_gate, self.d_gate, M, self.n_ff, self.dim);
            try self.launchGemmQ8SoA(lw.ffn_up, self.d_up, M, self.n_ff, self.dim);
            {
                var g_arg = self.d_gate;
                var u_arg = self.d_up;
                var o_arg = self.d_gate;
                var d_arg = self.n_ff;
                var args = [_]?*anyopaque{ @ptrCast(&g_arg), @ptrCast(&u_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
                try rt.launch(self.dk.swiglu_f32, (self.n_ff + 255) / 256, M, 1, 256, 1, 1, 0, stream, &args);
            }
            try self.launchQuantizeQ8_1(self.d_gate, M, self.n_ff);
            try self.launchGemmQ8SoA(lw.ffn_down, self.d_proj, M, self.dim, self.n_ff);
            try self.launchConv(self.d_proj, self.d_dyn, lw.ffn_conv_base, self.d_ctx_g, M, 1);
            {
                var a_arg = self.d_x;
                var b_arg = self.d_ctx_g;
                var o_arg = self.d_x;
                var n_arg: u32 = M * self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.add_res_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }
        }

        // 3. Output norm + LM head + Top-16 + Bilinear Selector (positions 1..7)
        const h_pos1: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_x.?) + @as(usize, self.dim) * 4);
        {
            var x_a = h_pos1;
            var w_a = self.out_norm;
            var y_a = h_pos1;
            var yq_a = self.eng.d_p_q8_cur;
            var d_a = self.dim;
            var eps_a = self.rms_eps;
            var args = [_]?*anyopaque{ @ptrCast(&x_a), @ptrCast(&w_a), @ptrCast(&y_a), @ptrCast(&yq_a), @ptrCast(&d_a), @ptrCast(&eps_a) };
            try rt.launch(self.eng.k.rmsnorm_q8_1_m8_f32, 7, 1, 1, 256, 1, 1, 0, stream, &args);
        }
        {
            var w_arg = self.eng.output;
            var x_arg = self.eng.d_p_q8_cur;
            var y_arg = self.d_logits;
            var m_arg: u32 = 7;
            var o_arg = self.eng.n_vocab_unpadded;
            var i_arg = self.dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(self.eng.k.gemm_m8_q6_k_q8_1, (self.eng.n_vocab_unpadded + 31) / 32, 1, 1, 256, 1, 1, 0, stream, &args);
        }
        {
            var l_arg = self.d_logits;
            var id_arg = self.d_cand;
            var val_arg = self.d_unary;
            var v_arg = self.eng.n_vocab_unpadded;
            var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&id_arg), @ptrCast(&val_arg), @ptrCast(&v_arg) };
            try rt.launch(self.dk.topk16_f32, 7, 1, 1, 256, 1, 1, 0, stream, &args);
        }
        try self.launchQuantizeQ8_1(h_pos1, 7, self.dim);
        try self.launchGemmQ8SoA(self.sel_hidden, self.d_gate_sel, 7, self.sel_rank, self.dim);
        {
            var p_arg = self.sel_pred;
            var s_arg = self.sel_succ;
            var g_arg = self.d_gate_sel;
            var c_arg = self.d_cand;
            var u_arg = self.d_unary;
            var a_arg = self.d_tok_ids;
            var o_arg = self.d_scores;
            var cap_arg = self.softcap;
            var args = [_]?*anyopaque{ @ptrCast(&p_arg), @ptrCast(&s_arg), @ptrCast(&g_arg), @ptrCast(&c_arg), @ptrCast(&u_arg), @ptrCast(&a_arg), @ptrCast(&o_arg), @ptrCast(&cap_arg) };
            try rt.launch(self.dk.selector_score_f32, 7, 16, 1, 64, 1, 1, 0, stream, &args);
        }
            try hip.check(rt.hipStreamEndCapture(stream, &self.draft_graph));
            try hip.check(rt.hipGraphInstantiate(&self.draft_graph_exec, self.draft_graph, null, null, 0));
        }
        try hip.check(rt.hipGraphLaunch(self.draft_graph_exec, stream));

        try hip.check(rt.hipMemcpyAsync(&self.h_stage.cand, self.d_cand, 7 * 16 * 4, hip.hipMemcpyDeviceToHost, stream));
        try hip.check(rt.hipMemcpyAsync(&self.h_stage.scores, self.d_scores, 7 * 16 * 16 * 4, hip.hipMemcpyDeviceToHost, stream));
        try rt.syncStreamFast(stream, self.eng.sync_event, self.eng.spin_wait);
        const h_cand = &self.h_stage.cand;
        const h_scores = &self.h_stage.scores;

        // 4. Viterbi / max-sum path walk over 7 x 16 x 16
        var dp: [7][16]f32 = undefined;
        var back: [7][16]usize = undefined;
        for (0..16) |s| {
            dp[0][s] = h_scores[0][0][s];
            back[0][s] = 0;
        }
        for (1..7) |p| {
            for (0..16) |s| {
                var best_v: f32 = -1e30;
                var best_pi: usize = 0;
                for (0..16) |pi| {
                    const v = dp[p - 1][pi] + h_scores[p][pi][s];
                    if (v > best_v) {
                        best_v = v;
                        best_pi = pi;
                    }
                }
                dp[p][s] = best_v;
                back[p][s] = best_pi;
            }
        }
        var cur_s: usize = 0;
        var best_end: f32 = dp[6][0];
        for (1..16) |s| {
            if (dp[6][s] > best_end) {
                best_end = dp[6][s];
                cur_s = s;
            }
        }
        var path_idx: [7]usize = undefined;
        var p_rev: usize = 7;
        while (p_rev > 0) {
            p_rev -= 1;
            path_idx[p_rev] = cur_s;
            cur_s = back[p_rev][cur_s];
        }
        const n_out = @min(out_drafts.len, 7);
        for (0..n_out) |i| {
            out_drafts[i] = h_cand[i][path_idx[i]];
        }
    }

    /// Probabilistic DFlash2 drafting over top-16 bilinear selector scores with NaN/-inf guard (vLLM #70538).
    pub fn draftBlockSampled(
        self: *DFlash2Draft,
        anchor_tok: u32,
        pos_anchor: u32,
        draft_temp: f32,
        rng: std.Random,
        out_drafts: []u32,
        out_probs: []f32,
    ) !void {
        if (draft_temp <= 0.0) {
            try self.draftBlock(anchor_tok, pos_anchor, out_drafts);
            for (out_probs) |*p| p.* = 1.0;
            return;
        }
        const rt = &self.eng.rt;
        const stream = self.eng.stream;
        const M: u32 = 8;

        self.h_stage.tok_ids = .{ anchor_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok, self.mask_tok };
        self.h_stage.pos_pair = .{ pos_anchor, self.ctx_start_pos };
        try hip.check(rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, 8 * 4, hip.hipMemcpyHostToDevice, stream));
        try hip.check(rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos_pair, 8, hip.hipMemcpyHostToDevice, stream));
        if (self.draft_graph_exec == null) {
            try self.draftBlock(anchor_tok, pos_anchor, out_drafts);
            for (out_probs) |*p| p.* = 1.0;
            return;
        }
        try hip.check(rt.hipGraphLaunch(self.draft_graph_exec, stream));
        try hip.check(rt.hipMemcpyAsync(&self.h_stage.cand, self.d_cand, 7 * 16 * 4, hip.hipMemcpyDeviceToHost, stream));
        try hip.check(rt.hipMemcpyAsync(&self.h_stage.scores, self.d_scores, 7 * 16 * 16 * 4, hip.hipMemcpyDeviceToHost, stream));
        try rt.syncStreamFast(stream, self.eng.sync_event, self.eng.spin_wait);

        const h_cand = &self.h_stage.cand;
        const h_scores = &self.h_stage.scores;
        const n_out = @min(out_drafts.len, 7);
        const inv_t = 1.0 / @max(draft_temp, 1e-6);

        var prev_idx: usize = 0;
        for (0..n_out) |p| {
            var max_s: f32 = -std.math.inf(f32);
            var any_finite = false;
            for (0..16) |s| {
                const v = h_scores[p][prev_idx][s];
                if (std.math.isFinite(v)) {
                    if (!any_finite or v > max_s) max_s = v;
                    any_finite = true;
                }
            }
            var probs: [16]f32 = @splat(0.0);
            var sum: f32 = 0.0;
            if (any_finite) {
                for (0..16) |s| {
                    const v = h_scores[p][prev_idx][s];
                    if (std.math.isFinite(v)) {
                        const pr = @exp((v - max_s) * inv_t);
                        probs[s] = pr;
                        sum += pr;
                    }
                }
            }
            if (!any_finite or sum <= 0.0 or !std.math.isFinite(sum)) {
                out_drafts[p] = h_cand[p][0];
                out_probs[p] = 1.0;
                prev_idx = 0;
                continue;
            }
            const inv_sum = 1.0 / sum;
            for (0..16) |s| probs[s] *= inv_sum;

            const u = rng.float(f32);
            var acc: f32 = 0.0;
            var chosen: usize = 15;
            for (0..16) |s| {
                acc += probs[s];
                if (u <= acc) {
                    chosen = s;
                    break;
                }
            }
            out_drafts[p] = h_cand[p][chosen];
            out_probs[p] = probs[chosen];
            prev_idx = chosen;
        }
        _ = M;
    }
};
