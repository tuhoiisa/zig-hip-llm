const std = @import("std");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const engine = @import("engine.zig");

pub const DsparkLayer = struct {
    dflare_norm: ?*anyopaque,
    wk_ctx: ?*anyopaque,
    wv_ctx: ?*anyopaque,
    k_ctx_norm: ?*anyopaque,
    attn_norm: ?*anyopaque,
    wq: ?*anyopaque,
    wk: ?*anyopaque,
    wv: ?*anyopaque,
    wo: ?*anyopaque,
    q_norm: ?*anyopaque,
    k_norm: ?*anyopaque,
    ffn_norm: ?*anyopaque,
    ffn_gate: ?*anyopaque,
    ffn_up: ?*anyopaque,
    ffn_down: ?*anyopaque,
};

pub const DsparkKernels = struct {
    hmod: hip.hipModule_t,
    mix_norm_f32: hip.hipFunction_t,
    gemm_q4_0_f32: hip.hipFunction_t,
    gemm_q8_0_f32: hip.hipFunction_t,
    head_norm_rope_f32: hip.hipFunction_t,
    kv_store_f16: hip.hipFunction_t,
    attn_noncausal_f16: hip.hipFunction_t,
    swiglu_f32: hip.hipFunction_t,
    markov_pack_f32: hip.hipFunction_t,
    bf16_gemv_bias: hip.hipFunction_t,
    gru_update_f32: hip.hipFunction_t,
    gemm_q6_k_m8: hip.hipFunction_t,
    add_f32: hip.hipFunction_t,
    add_copy_f32: hip.hipFunction_t,
    fill_mask_f32: hip.hipFunction_t,
    fold_q6k_bf16_to_q8_0: hip.hipFunction_t,
    gemv_q8_0_add_f32: hip.hipFunction_t,

    pub fn load(rt: *const hip.HipRuntime, path: [*:0]const u8) !DsparkKernels {
        var hmod: hip.hipModule_t = null;
        try hip.check(rt.hipModuleLoad(&hmod, path));
        return .{
            .hmod = hmod,
            .mix_norm_f32 = try engine.Kernels.getF(rt, hmod, "dspark_mix_norm_f32"),
            .gemm_q4_0_f32 = try engine.Kernels.getF(rt, hmod, "dspark_gemm_q4_0_f32"),
            .gemm_q8_0_f32 = try engine.Kernels.getF(rt, hmod, "dspark_gemm_q8_0_f32"),
            .head_norm_rope_f32 = try engine.Kernels.getF(rt, hmod, "dspark_head_norm_rope_f32"),
            .kv_store_f16 = try engine.Kernels.getF(rt, hmod, "dspark_kv_store_f16"),
            .attn_noncausal_f16 = try engine.Kernels.getF(rt, hmod, "dspark_attn_noncausal_f16"),
            .swiglu_f32 = try engine.Kernels.getF(rt, hmod, "dspark_swiglu_f32"),
            .markov_pack_f32 = try engine.Kernels.getF(rt, hmod, "dspark_markov_pack_f32"),
            .bf16_gemv_bias = try engine.Kernels.getF(rt, hmod, "dspark_bf16_gemv_bias"),
            .gru_update_f32 = try engine.Kernels.getF(rt, hmod, "dspark_gru_update_f32"),
            .gemm_q6_k_m8 = try engine.Kernels.getF(rt, hmod, "dspark_gemm_q6_k_m8"),
            .add_f32 = try engine.Kernels.getF(rt, hmod, "dspark_add_f32"),
            .add_copy_f32 = try engine.Kernels.getF(rt, hmod, "dspark_add_copy_f32"),
            .fill_mask_f32 = try engine.Kernels.getF(rt, hmod, "dspark_fill_mask_f32"),
            .fold_q6k_bf16_to_q8_0 = try engine.Kernels.getF(rt, hmod, "dspark_fold_q6k_bf16_to_q8_0"),
            .gemv_q8_0_add_f32 = try engine.Kernels.getF(rt, hmod, "dspark_gemv_q8_0_add_f32"),
        };
    }
};

pub const DsparkDraft = struct {
    eng: *engine.Engine,
    gf: gguf.GgufFile,
    dk: DsparkKernels,
    is_unsloth: bool,
    is_q8: bool,
    mask_count: u32,
    markov_vocab: u32,

    dim: u32 = 2304,
    n_head: u32 = 24,
    n_head_kv: u32 = 8,
    head_dim: u32 = 128,
    n_ff: u32 = 9216,
    rank: u32 = 256,
    cap: u32 = 2048,
    rms_eps: f32 = 1e-6,
    rope_base: f32 = 1_000_000.0,

    fuse: ?*anyopaque,
    dspark_norm: ?*anyopaque,
    tok_embd_norm: ?*anyopaque,
    hidden_out_w: ?*anyopaque,
    hidden_out_b: ?*anyopaque,
    markov_w2_w: ?*anyopaque,
    markov_w2_b: ?*anyopaque,
    joint_w: ?*anyopaque,
    joint_b: ?*anyopaque,
    h_markov_w1: []const u8,
    d_prev_w1: ?*anyopaque,
    mask_embd: ?*anyopaque,
    output_norm: ?*anyopaque,
    layers: [3]DsparkLayer,

    kc: [3]?*anyopaque,
    vc: [3]?*anyopaque,

    // Scratchpads (M <= 8)
    d_inp: ?*anyopaque,
    d_x: ?*anyopaque,
    d_q: ?*anyopaque,
    d_k: ?*anyopaque,
    d_v: ?*anyopaque,
    d_attn_out: ?*anyopaque,
    d_proj: ?*anyopaque,
    d_gate: ?*anyopaque,
    d_up: ?*anyopaque,
    d_f_rnn: ?*anyopaque,
    d_state: ?*anyopaque,
    d_joint_in: ?*anyopaque,
    d_joint_out: ?*anyopaque,
    d_m_out: ?*anyopaque,
    d_h_delta: ?*anyopaque,
    d_w2_logits: ?*anyopaque,
    d_base_logits: ?*anyopaque,
    d_w_fold: ?*anyopaque,
    d_b_fold: ?*anyopaque,
    d_tok_id: ?*anyopaque,
    d_draft_pos: ?*anyopaque,
    draft_graph_2: hip.hipGraph_t = null,
    draft_graph_exec_2: hip.hipGraphExec_t = null,
    draft_graph_3: hip.hipGraph_t = null,
    draft_graph_exec_3: hip.hipGraphExec_t = null,

    fn upload(rt: *const hip.HipRuntime, gf: *const gguf.GgufFile, name: []const u8) !?*anyopaque {
        const idx = gf.tensor_map.get(name) orelse return error.MissingTensor;
        const ti = gf.tensors[idx];
        const sz = ti.byteSize();
        const d_ptr = try rt.alloc(sz);
        const h_ptr = gf.tensorData(ti);
        try hip.check(rt.hipMemcpy(d_ptr, h_ptr.ptr, sz, hip.hipMemcpyHostToDevice));
        return d_ptr;
    }

    fn uploadOpt(rt: *const hip.HipRuntime, gf: *const gguf.GgufFile, name: []const u8) !?*anyopaque {
        const idx = gf.tensor_map.get(name) orelse return null;
        const ti = gf.tensors[idx];
        const sz = ti.byteSize();
        const d_ptr = try rt.alloc(sz);
        const h_ptr = gf.tensorData(ti);
        try hip.check(rt.hipMemcpy(d_ptr, h_ptr.ptr, sz, hip.hipMemcpyHostToDevice));
        return d_ptr;
    }

    pub fn init(alloc: std.mem.Allocator, eng: *engine.Engine, dspark_path: [*:0]const u8, hsaco_path: [*:0]const u8) !DsparkDraft {
        var gf = try gguf.GgufFile.open(alloc, dspark_path);
        const rt = &eng.rt;
        const dk = try DsparkKernels.load(rt, hsaco_path);

        const is_unsloth = gf.tensor_map.get("dspark_fuse.weight") != null;
        const q_idx = gf.tensor_map.get("blk.0.attn_q.weight").?;
        const is_q8 = gf.tensors[q_idx].ggml_type == .Q8_0;
        const mask_idx = gf.tensor_map.get("mask_embd.weight").?;
        const mask_count: u32 = @intCast(gf.tensors[mask_idx].dims[1]);
        const w1_idx = gf.tensor_map.get("markov_w1.weight").?;
        const markov_vocab: u32 = @intCast(gf.tensors[w1_idx].dims[1]);

        var fuse_host: [16]f32 = undefined;
        if (is_unsloth) {
            // 54-tensor Unsloth layout: row-wise FP32 softmax(dim=-1) over dspark_fuse [4, 4]
            const f_idx = gf.tensor_map.get("dspark_fuse.weight").?;
            const f_raw: [*]const f32 = @ptrCast(@alignCast(gf.tensorData(gf.tensors[f_idx]).ptr));
            for (0..4) |r| {
                var max_v: f32 = f_raw[r * 4];
                for (1..4) |c| {
                    if (f_raw[r * 4 + c] > max_v) max_v = f_raw[r * 4 + c];
                }
                var sum_e: f32 = 0.0;
                for (0..4) |c| {
                    const e = @exp(f_raw[r * 4 + c] - max_v);
                    fuse_host[r * 4 + c] = e;
                    sum_e += e;
                }
                for (0..4) |c| fuse_host[r * 4 + c] /= sum_e;
            }
        } else {
            // 58-tensor Mainline PR #32218: pre-softmaxed ctx_mix [4] per layer + markov_ctx_mix [4]
            for (0..3) |il| {
                var buf: [64]u8 = undefined;
                const m_idx = gf.tensor_map.get(try std.fmt.bufPrint(&buf, "blk.{d}.ctx_mix.weight", .{il})).?;
                const m_raw: [*]const f32 = @ptrCast(@alignCast(gf.tensorData(gf.tensors[m_idx]).ptr));
                for (0..4) |c| fuse_host[il * 4 + c] = m_raw[c];
            }
            const mc_idx = gf.tensor_map.get("markov_ctx_mix.weight").?;
            const mc_raw: [*]const f32 = @ptrCast(@alignCast(gf.tensorData(gf.tensors[mc_idx]).ptr));
            for (0..4) |c| fuse_host[3 * 4 + c] = mc_raw[c];
        }
        const d_fuse = try rt.alloc(16 * 4);
        try hip.check(rt.hipMemcpy(d_fuse, &fuse_host, 16 * 4, hip.hipMemcpyHostToDevice));

        var layers: [3]DsparkLayer = undefined;
        for (0..3) |il| {
            var buf: [64]u8 = undefined;
            const dnorm_name = if (is_unsloth)
                try std.fmt.bufPrint(&buf, "blk.{d}.dflare_norm.weight", .{il})
            else
                try std.fmt.bufPrint(&buf, "blk.{d}.ctx_norm.weight", .{il});
            const dflare_norm = try upload(rt, &gf, dnorm_name);
            layers[il] = .{
                .dflare_norm = dflare_norm,
                .wk_ctx = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_ctx.weight", .{il})),
                .wv_ctx = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v_ctx.weight", .{il})),
                .k_ctx_norm = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_ctx_norm.weight", .{il})),
                .attn_norm = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{il})),
                .wq = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{il})),
                .wk = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{il})),
                .wv = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{il})),
                .wo = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{il})),
                .q_norm = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q_norm.weight", .{il})),
                .k_norm = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_norm.weight", .{il})),
                .ffn_norm = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_norm.weight", .{il})),
                .ffn_gate = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.weight", .{il})),
                .ffn_up = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.weight", .{il})),
                .ffn_down = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.weight", .{il})),
            };
        }

        const cap: usize = 1024;
        const kv_bytes: usize = cap * 1024 * 2;
        var kc: [3]?*anyopaque = undefined;
        var vc: [3]?*anyopaque = undefined;
        for (0..3) |il| {
            kc[il] = try rt.alloc(kv_bytes);
            vc[il] = try rt.alloc(kv_bytes);
        }

        const dim: usize = 2304;
        const dspark_norm = if (is_unsloth)
            try upload(rt, &gf, "dspark_norm.weight")
        else
            try upload(rt, &gf, "markov_ctx_norm.weight");
        const tok_embd_norm = (try uploadOpt(rt, &gf, "token_embd_norm.weight")) orelse eng.tok_norm;
        const hidden_out_w = try uploadOpt(rt, &gf, "dspark_hidden_out.weight");
        const hidden_out_b = try uploadOpt(rt, &gf, "dspark_hidden_out.bias");

        // Pre-fold W_fold = W_lm_head (Q6_K) @ W_hidden_out (BF16) -> Q8_0 [n_vocab_unpadded, 256]
        var d_w_fold: ?*anyopaque = null;
        var d_b_fold: ?*anyopaque = null;
        if (is_unsloth) {
            const nv = eng.n_vocab_unpadded;
            d_w_fold = try rt.alloc(@as(usize, nv) * (256 / 32) * 34);
            d_b_fold = try rt.alloc(@as(usize, nv) * 4);
            {
                var wlm_arg = eng.output;
                var who_arg = hidden_out_w;
                var wf_arg = d_w_fold;
                var nv_arg = nv;
                var d_arg: u32 = 2304;
                var r_arg: u32 = 256;
                var args = [_]?*anyopaque{ @ptrCast(&wlm_arg), @ptrCast(&who_arg), @ptrCast(&wf_arg), @ptrCast(&nv_arg), @ptrCast(&d_arg), @ptrCast(&r_arg) };
                try rt.launch(dk.fold_q6k_bf16_to_q8_0, nv, 1, 1, 256, 1, 1, 0, eng.stream, &args);
            }
            try eng.launchGemv(eng.output, eng.output_type, hidden_out_b, d_b_fold, nv, 2304);
            try hip.check(rt.hipStreamSynchronize(eng.stream));
        }

        return .{
            .eng = eng,
            .gf = gf,
            .dk = dk,
            .is_unsloth = is_unsloth,
            .is_q8 = is_q8,
            .mask_count = mask_count,
            .markov_vocab = markov_vocab,
            .cap = @intCast(cap),
            .fuse = d_fuse,
            .dspark_norm = dspark_norm,
            .tok_embd_norm = tok_embd_norm,
            .hidden_out_w = hidden_out_w,
            .hidden_out_b = hidden_out_b,
            .markov_w2_w = try uploadOpt(rt, &gf, "markov_w2.weight"),
            .markov_w2_b = try uploadOpt(rt, &gf, "markov_w2.bias"),
            .joint_w = try upload(rt, &gf, "joint_proj.weight"),
            .joint_b = try upload(rt, &gf, "joint_proj.bias"),
            .h_markov_w1 = gf.tensorData(gf.tensors[w1_idx]),
            .d_prev_w1 = try rt.alloc(256 * 2),
            .mask_embd = try upload(rt, &gf, "mask_embd.weight"),
            .output_norm = try upload(rt, &gf, "output_norm.weight"),
            .layers = layers,
            .kc = kc,
            .vc = vc,
            .d_inp = try rt.alloc(8 * dim * 4),
            .d_x = try rt.alloc(8 * dim * 4),
            .d_q = try rt.alloc(8 * 3072 * 4),
            .d_k = try rt.alloc(8 * 1024 * 4),
            .d_v = try rt.alloc(8 * 1024 * 4),
            .d_attn_out = try rt.alloc(8 * 3072 * 4),
            .d_proj = try rt.alloc(8 * dim * 4),
            .d_gate = try rt.alloc(8 * 9216 * 4),
            .d_up = try rt.alloc(8 * 9216 * 4),
            .d_f_rnn = try rt.alloc(dim * 4),
            .d_state = try rt.alloc(256 * 4),
            .d_joint_in = try rt.alloc((512 + 2 * dim) * 4),
            .d_joint_out = try rt.alloc(768 * 4),
            .d_m_out = try rt.alloc(256 * 4),
            .d_h_delta = try rt.alloc(dim * 4),
            .d_w2_logits = try rt.alloc(eng.n_vocab_unpadded * 4),
            .d_base_logits = try rt.alloc(3 * eng.n_vocab_unpadded * 4),
            .d_w_fold = d_w_fold,
            .d_b_fold = d_b_fold,
            .d_tok_id = try rt.alloc(4),
            .d_draft_pos = try rt.alloc(4),
        };
    }

    fn launchGemm(self: *DsparkDraft, w: ?*anyopaque, x: ?*anyopaque, y: ?*anyopaque, M: u32, out_dim: u32, in_dim: u32) !void {
        const fn_gemm = if (self.is_q8) self.dk.gemm_q8_0_f32 else self.dk.gemm_q4_0_f32;
        var w_arg = w;
        var x_arg = x;
        var y_arg = y;
        var m_arg = M;
        var o_arg = out_dim;
        var i_arg = in_dim;
        var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
        try self.eng.rt.launch(fn_gemm, (out_dim + 3) / 4, 1, 1, 256, 1, 1, 0, self.eng.stream, &args);
    }

    pub fn injectContext(self: *DsparkDraft, taps: ?*anyopaque, M: u32, tap_stride_m: u32, pos_start: u32) !void {
        const rt = &self.eng.rt;
        const stream = self.eng.stream;
        const kv_dim: u32 = self.n_head_kv * self.head_dim;
        var ps_mut = pos_start;
        try hip.check(rt.hipMemcpyAsync(self.d_draft_pos, &ps_mut, 4, hip.hipMemcpyHostToDevice, stream));

        for (0..3) |il| {
            const lw = &self.layers[il];
            {
                var t_arg = taps;
                var f_arg = self.fuse;
                var n_arg = lw.dflare_norm;
                var o_arg = self.d_x;
                var mi_arg: u32 = @intCast(il);
                var ts_arg = tap_stride_m;
                var d_arg = self.dim;
                var e_arg = self.rms_eps;
                var args = [_]?*anyopaque{ @ptrCast(&t_arg), @ptrCast(&f_arg), @ptrCast(&n_arg), @ptrCast(&o_arg), @ptrCast(&mi_arg), @ptrCast(&ts_arg), @ptrCast(&d_arg), @ptrCast(&e_arg) };
                try rt.launch(self.dk.mix_norm_f32, M, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            try self.launchGemm(lw.wk_ctx, self.d_x, self.d_k, M, kv_dim, self.dim);
            try self.launchGemm(lw.wv_ctx, self.d_x, self.d_v, M, kv_dim, self.dim);
            {
                var x_arg = self.d_k;
                var nw_arg = lw.k_ctx_norm;
                var ps_arg = self.d_draft_pos;
                var nh_arg = self.n_head_kv;
                var hd_arg = self.head_dim;
                var eps_arg = self.rms_eps;
                var rb_arg = self.rope_base;
                var dr_arg: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&nw_arg), @ptrCast(&ps_arg), @ptrCast(&nh_arg), @ptrCast(&hd_arg), @ptrCast(&eps_arg), @ptrCast(&rb_arg), @ptrCast(&dr_arg) };
                try rt.launch(self.dk.head_norm_rope_f32, self.n_head_kv, M, 1, 64, 1, 1, 0, stream, &args);
            }
            {
                var k_arg = self.d_k;
                var v_arg = self.d_v;
                var kc_arg = self.kc[il];
                var vc_arg = self.vc[il];
                var ps_arg = self.d_draft_pos;
                var c_arg = self.cap;
                var kvd_arg = kv_dim;
                var args = [_]?*anyopaque{ @ptrCast(&k_arg), @ptrCast(&v_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&ps_arg), @ptrCast(&c_arg), @ptrCast(&kvd_arg) };
                try rt.launch(self.dk.kv_store_f16, (kv_dim + 255) / 256, M, 1, 256, 1, 1, 0, stream, &args);
            }
        }
        {
            var t_arg = taps;
            var f_arg = self.fuse;
            var n_arg = self.dspark_norm;
            var o_arg = self.d_x;
            var mi_arg: u32 = 3;
            var ts_arg = tap_stride_m;
            var d_arg = self.dim;
            var e_arg = self.rms_eps;
            var args = [_]?*anyopaque{ @ptrCast(&t_arg), @ptrCast(&f_arg), @ptrCast(&n_arg), @ptrCast(&o_arg), @ptrCast(&mi_arg), @ptrCast(&ts_arg), @ptrCast(&d_arg), @ptrCast(&e_arg) };
            try rt.launch(self.dk.mix_norm_f32, M, 1, 1, 256, 1, 1, 0, stream, &args);
        }
        const src_last: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_x.?) + (M - 1) * self.dim * 4);
        try hip.check(rt.hipMemcpyAsync(self.d_f_rnn, src_last, self.dim * 4, hip.hipMemcpyDeviceToDevice, stream));
    }

    fn runBackboneBody(self: *DsparkDraft, n_draft: usize) !void {
        const rt = &self.eng.rt;
        const stream = self.eng.stream;
        const M: u32 = 8;
        const q_dim: u32 = self.n_head * self.head_dim;
        const kv_dim: u32 = self.n_head_kv * self.head_dim;

        {
            var e_arg = self.eng.tok_embd;
            var id_arg = self.d_tok_id;
            var o_arg = self.d_inp;
            var d_arg = self.dim;
            var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try rt.launch(self.eng.k.embed_lookup_q4_k, (self.dim + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
        }
        try self.eng.launchRmsNorm(self.d_inp, self.tok_embd_norm, self.d_inp, 1, self.dim);
        {
            var dst_arg = self.d_inp;
            var msk_arg = self.mask_embd;
            var m_arg = M;
            var d_arg = self.dim;
            var mc_arg = self.mask_count;
            var args = [_]?*anyopaque{ @ptrCast(&dst_arg), @ptrCast(&msk_arg), @ptrCast(&m_arg), @ptrCast(&d_arg), @ptrCast(&mc_arg) };
            try rt.launch(self.dk.fill_mask_f32, (self.dim + 255) / 256, M - 1, 1, 256, 1, 1, 0, stream, &args);
        }

        const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        for (0..3) |il| {
            const lw = &self.layers[il];
            try self.eng.launchRmsNorm(self.d_inp, lw.attn_norm, self.d_x, M, self.dim);

            try self.launchGemm(lw.wq, self.d_x, self.d_q, M, q_dim, self.dim);
            try self.launchGemm(lw.wk, self.d_x, self.d_k, M, kv_dim, self.dim);
            try self.launchGemm(lw.wv, self.d_x, self.d_v, M, kv_dim, self.dim);
            {
                var x_arg = self.d_q;
                var nw_arg = lw.q_norm;
                var ps_arg = self.d_draft_pos;
                var nh_arg = self.n_head;
                var hd_arg = self.head_dim;
                var eps_arg = self.rms_eps;
                var rb_arg = self.rope_base;
                var dr_arg: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&nw_arg), @ptrCast(&ps_arg), @ptrCast(&nh_arg), @ptrCast(&hd_arg), @ptrCast(&eps_arg), @ptrCast(&rb_arg), @ptrCast(&dr_arg) };
                try rt.launch(self.dk.head_norm_rope_f32, self.n_head, M, 1, 64, 1, 1, 0, stream, &args);
            }
            {
                var x_arg = self.d_k;
                var nw_arg = lw.k_norm;
                var ps_arg = self.d_draft_pos;
                var nh_arg = self.n_head_kv;
                var hd_arg = self.head_dim;
                var eps_arg = self.rms_eps;
                var rb_arg = self.rope_base;
                var dr_arg: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&nw_arg), @ptrCast(&ps_arg), @ptrCast(&nh_arg), @ptrCast(&hd_arg), @ptrCast(&eps_arg), @ptrCast(&rb_arg), @ptrCast(&dr_arg) };
                try rt.launch(self.dk.head_norm_rope_f32, self.n_head_kv, M, 1, 64, 1, 1, 0, stream, &args);
            }
            {
                var k_arg = self.d_k;
                var v_arg = self.d_v;
                var kc_arg = self.kc[il];
                var vc_arg = self.vc[il];
                var ps_arg = self.d_draft_pos;
                var c_arg = self.cap;
                var kvd_arg = kv_dim;
                var args = [_]?*anyopaque{ @ptrCast(&k_arg), @ptrCast(&v_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&ps_arg), @ptrCast(&c_arg), @ptrCast(&kvd_arg) };
                try rt.launch(self.dk.kv_store_f16, (kv_dim + 255) / 256, M, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var q_arg = self.d_q;
                var kc_arg = self.kc[il];
                var vc_arg = self.vc[il];
                var o_arg = self.d_attn_out;
                var ps_arg = self.d_draft_pos;
                var m_arg = M;
                var nh_arg = self.n_head;
                var nhkv_arg = self.n_head_kv;
                var hd_arg = self.head_dim;
                var c_arg = self.cap;
                var sc_arg = qk_scale;
                var args = [_]?*anyopaque{ @ptrCast(&q_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&o_arg), @ptrCast(&ps_arg), @ptrCast(&m_arg), @ptrCast(&nh_arg), @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg), @ptrCast(&sc_arg) };
                try rt.launch(self.dk.attn_noncausal_f16, self.n_head, M, 1, 64, 1, 1, 0, stream, &args);
            }
            try self.launchGemm(lw.wo, self.d_attn_out, self.d_proj, M, self.dim, q_dim);
            {
                var a_arg = self.d_inp;
                var b_arg = self.d_proj;
                var n_arg = M * self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.add_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }

            try self.eng.launchRmsNorm(self.d_inp, lw.ffn_norm, self.d_x, M, self.dim);
            try self.launchGemm(lw.ffn_gate, self.d_x, self.d_gate, M, self.n_ff, self.dim);
            try self.launchGemm(lw.ffn_up, self.d_x, self.d_up, M, self.n_ff, self.dim);
            {
                var g_arg = self.d_gate;
                var u_arg = self.d_up;
                var o_arg = self.d_gate;
                var n_arg = self.n_ff;
                var args = [_]?*anyopaque{ @ptrCast(&g_arg), @ptrCast(&u_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.swiglu_f32, (self.n_ff + 255) / 256, M, 1, 256, 1, 1, 0, stream, &args);
            }
            try self.launchGemm(lw.ffn_down, self.d_gate, self.d_proj, M, self.dim, self.n_ff);
            {
                var a_arg = self.d_inp;
                var b_arg = self.d_proj;
                var n_arg = M * self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.add_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }
        }

        // Apply final backbone norm (output_norm) to get H_draft[0..7]
        try self.eng.launchRmsNorm(self.d_inp, self.output_norm, self.d_inp, M, self.dim);

        // Compute base_logits[1..n_draft] in ONE batched Q6_K GEMM (reads 380 MB output.weight ONCE!)
        const h_slots: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_inp.?) + self.dim * 4);
        {
            var w_arg = self.eng.output;
            var x_arg = h_slots;
            var y_arg = self.d_base_logits;
            var m_arg: u32 = @intCast(n_draft);
            var o_arg = self.eng.n_vocab_unpadded;
            var i_arg = self.dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try rt.launch(self.dk.gemm_q6_k_m8, (self.eng.n_vocab_unpadded + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
        }
        try hip.check(rt.hipMemsetAsync(self.d_state, 0, self.rank * 4, stream));
    }

    pub fn draftBlock(self: *DsparkDraft, anchor_tok: u32, pos_anchor: u32, n_draft: usize, enable_markov: bool, out_drafts: []u32) !void {
        const rt = &self.eng.rt;
        const stream = self.eng.stream;

        var tok_mut = anchor_tok;
        var pos_mut = pos_anchor;
        try hip.check(rt.hipMemcpyAsync(self.d_tok_id, &tok_mut, 4, hip.hipMemcpyHostToDevice, stream));
        try hip.check(rt.hipMemcpyAsync(self.d_draft_pos, &pos_mut, 4, hip.hipMemcpyHostToDevice, stream));

        if (n_draft == 2) {
            if (self.draft_graph_exec_2 == null) {
                try hip.check(rt.hipStreamBeginCapture(stream, 0));
                try self.runBackboneBody(2);
                try hip.check(rt.hipStreamEndCapture(stream, &self.draft_graph_2));
                try hip.check(rt.hipGraphInstantiate(&self.draft_graph_exec_2, self.draft_graph_2, null, null, 0));
            }
            try hip.check(rt.hipGraphLaunch(self.draft_graph_exec_2, stream));
        } else if (n_draft == 3) {
            if (self.draft_graph_exec_3 == null) {
                try hip.check(rt.hipStreamBeginCapture(stream, 0));
                try self.runBackboneBody(3);
                try hip.check(rt.hipStreamEndCapture(stream, &self.draft_graph_3));
                try hip.check(rt.hipGraphInstantiate(&self.draft_graph_exec_3, self.draft_graph_3, null, null, 0));
            }
            try hip.check(rt.hipGraphLaunch(self.draft_graph_exec_3, stream));
        } else {
            try self.runBackboneBody(n_draft);
        }

        if (!enable_markov) {
            for (0..n_draft) |i| {
                const row_logits: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_base_logits.?) + i * self.eng.n_vocab_unpadded * 4);
                var l_arg = row_logits;
                var o_arg = self.eng.d_out_id;
                var n_arg = self.eng.n_vocab_unpadded;
                var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                try rt.launch(self.eng.k.argmax_f32, 1, 1, 1, 256, 1, 1, 0, stream, &args);
                var tok: u32 = 0;
                try hip.check(rt.hipMemcpyAsync(&tok, self.eng.d_out_id, 4, hip.hipMemcpyDeviceToHost, stream));
                try hip.check(rt.hipStreamSynchronize(stream));
                out_drafts[i] = tok;
            }
            return;
        }

        // Markov RNN head over positions 1..n_draft
        var prev: u32 = anchor_tok;
        for (1..n_draft + 1) |i| {
            const h_i: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_inp.?) + i * self.dim * 4);
            const base_i: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_base_logits.?) + (i - 1) * self.eng.n_vocab_unpadded * 4);
            const row_off: usize = @as(usize, prev) * self.rank * 2;
            try hip.check(rt.hipMemcpyAsync(self.d_prev_w1, self.h_markov_w1[row_off..].ptr, self.rank * 2, hip.hipMemcpyHostToDevice, stream));
            {
                var s_arg = self.d_state;
                var w1_arg = self.d_prev_w1;
                var hi_arg = h_i;
                var fr_arg = self.d_f_rnn;
                var ji_arg = self.d_joint_in;
                var pt_arg = prev;
                var r_arg = self.rank;
                var d_arg = self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&s_arg), @ptrCast(&w1_arg), @ptrCast(&hi_arg), @ptrCast(&fr_arg), @ptrCast(&ji_arg), @ptrCast(&pt_arg), @ptrCast(&r_arg), @ptrCast(&d_arg) };
                try rt.launch(self.dk.markov_pack_f32, (2 * self.rank + 2 * self.dim + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var w_arg = self.joint_w;
                var b_arg = self.joint_b;
                var x_arg = self.d_joint_in;
                var y_arg = self.d_joint_out;
                var o_arg: u32 = 3 * self.rank;
                var i_arg: u32 = 2 * self.rank + 2 * self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&b_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.bf16_gemv_bias, (o_arg + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var jo_arg = self.d_joint_out;
                var s_arg = self.d_state;
                var mo_arg = self.d_m_out;
                var r_arg = self.rank;
                var args = [_]?*anyopaque{ @ptrCast(&jo_arg), @ptrCast(&s_arg), @ptrCast(&mo_arg), @ptrCast(&r_arg) };
                try rt.launch(self.dk.gru_update_f32, (self.rank + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            if (self.is_unsloth) {
                // Fast pre-folded Markov correction: logits = base_i + b_fold + W_fold @ u (54.4 MB Q8_0!)
                var wf_arg = self.d_w_fold;
                var bf_arg = self.d_b_fold;
                var bl_arg = base_i;
                var u_arg = self.d_m_out;
                var ol_arg = self.eng.d_logits;
                var od_arg = self.eng.n_vocab_unpadded;
                var rk_arg = self.rank;
                var args = [_]?*anyopaque{ @ptrCast(&wf_arg), @ptrCast(&bf_arg), @ptrCast(&bl_arg), @ptrCast(&u_arg), @ptrCast(&ol_arg), @ptrCast(&od_arg), @ptrCast(&rk_arg) };
                try rt.launch(self.dk.gemv_q8_0_add_f32, (self.eng.n_vocab_unpadded + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            } else {
                // Mainline: logits[k] = base_i + markov_w2(u) + markov_w2_bias
                {
                    var w_arg = self.markov_w2_w;
                    var b_arg = self.markov_w2_b;
                    var x_arg = self.d_m_out;
                    var y_arg = self.d_w2_logits;
                    var o_arg = self.markov_vocab;
                    var i_arg = self.rank;
                    var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&b_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                    try rt.launch(self.dk.bf16_gemv_bias, (o_arg + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
                }
                {
                    var a_arg = base_i;
                    var b_arg = self.d_w2_logits;
                    var o_arg = self.eng.d_logits;
                    var n_arg = @min(self.markov_vocab, self.eng.n_vocab_unpadded);
                    var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                    try rt.launch(self.dk.add_copy_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
                }
            }
            {
                var l_arg = self.eng.d_logits;
                var o_arg = self.eng.d_out_id;
                var n_arg = self.eng.n_vocab_unpadded;
                var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                try rt.launch(self.eng.k.argmax_f32, 1, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            try hip.check(rt.hipMemcpyAsync(&prev, self.eng.d_out_id, 4, hip.hipMemcpyDeviceToHost, stream));
            try hip.check(rt.hipStreamSynchronize(stream));
            out_drafts[i - 1] = prev;
        }
    }
};
