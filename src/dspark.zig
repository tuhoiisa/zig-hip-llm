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
    head_norm_rope_f32: hip.hipFunction_t,
    kv_store_f16: hip.hipFunction_t,
    attn_noncausal_f16: hip.hipFunction_t,
    swiglu_f32: hip.hipFunction_t,
    markov_pack_f32: hip.hipFunction_t,
    bf16_gemv_bias: hip.hipFunction_t,
    gru_update_f32: hip.hipFunction_t,
    gemm_q6_k_m8: hip.hipFunction_t,
    add_f32: hip.hipFunction_t,
    fill_mask_f32: hip.hipFunction_t,

    pub fn load(rt: *const hip.HipRuntime, path: [*:0]const u8) !DsparkKernels {
        var hmod: hip.hipModule_t = null;
        try hip.check(rt.hipModuleLoad(&hmod, path));
        return .{
            .hmod = hmod,
            .mix_norm_f32 = try engine.Kernels.getF(rt, hmod, "dspark_mix_norm_f32"),
            .gemm_q4_0_f32 = try engine.Kernels.getF(rt, hmod, "dspark_gemm_q4_0_f32"),
            .head_norm_rope_f32 = try engine.Kernels.getF(rt, hmod, "dspark_head_norm_rope_f32"),
            .kv_store_f16 = try engine.Kernels.getF(rt, hmod, "dspark_kv_store_f16"),
            .attn_noncausal_f16 = try engine.Kernels.getF(rt, hmod, "dspark_attn_noncausal_f16"),
            .swiglu_f32 = try engine.Kernels.getF(rt, hmod, "dspark_swiglu_f32"),
            .markov_pack_f32 = try engine.Kernels.getF(rt, hmod, "dspark_markov_pack_f32"),
            .bf16_gemv_bias = try engine.Kernels.getF(rt, hmod, "dspark_bf16_gemv_bias"),
            .gru_update_f32 = try engine.Kernels.getF(rt, hmod, "dspark_gru_update_f32"),
            .gemm_q6_k_m8 = try engine.Kernels.getF(rt, hmod, "dspark_gemm_q6_k_m8"),
            .add_f32 = try engine.Kernels.getF(rt, hmod, "dspark_add_f32"),
            .fill_mask_f32 = try engine.Kernels.getF(rt, hmod, "dspark_fill_mask_f32"),
        };
    }
};

pub const DsparkDraft = struct {
    eng: *engine.Engine,
    gf: gguf.GgufFile,
    dk: DsparkKernels,

    dim: u32 = 2304,
    n_head: u32 = 24,
    n_head_kv: u32 = 8,
    head_dim: u32 = 128,
    n_ff: u32 = 9216,
    rank: u32 = 256,
    cap: u32 = 1024,
    rms_eps: f32 = 1e-6,
    rope_base: f32 = 1_000_000.0,

    fuse: ?*anyopaque,
    dspark_norm: ?*anyopaque,
    hidden_out_w: ?*anyopaque,
    hidden_out_b: ?*anyopaque,
    joint_w: ?*anyopaque,
    joint_b: ?*anyopaque,
    markov_w1: ?*anyopaque,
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
    d_tok_id: ?*anyopaque,

    fn upload(rt: *const hip.HipRuntime, gf: *const gguf.GgufFile, name: []const u8) !?*anyopaque {
        const idx = gf.tensor_map.get(name) orelse return error.MissingTensor;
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

        var layers: [3]DsparkLayer = undefined;
        for (0..3) |il| {
            var buf: [64]u8 = undefined;
            layers[il] = .{
                .dflare_norm = try upload(rt, &gf, try std.fmt.bufPrint(&buf, "blk.{d}.dflare_norm.weight", .{il})),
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

        const kv_bytes: usize = 1024 * 1024 * 2;
        var kc: [3]?*anyopaque = undefined;
        var vc: [3]?*anyopaque = undefined;
        for (0..3) |il| {
            kc[il] = try rt.alloc(kv_bytes);
            vc[il] = try rt.alloc(kv_bytes);
        }

        const dim: usize = 2304;
        return .{
            .eng = eng,
            .gf = gf,
            .dk = dk,
            .fuse = try upload(rt, &gf, "dspark_fuse.weight"),
            .dspark_norm = try upload(rt, &gf, "dspark_norm.weight"),
            .hidden_out_w = try upload(rt, &gf, "dspark_hidden_out.weight"),
            .hidden_out_b = try upload(rt, &gf, "dspark_hidden_out.bias"),
            .joint_w = try upload(rt, &gf, "joint_proj.weight"),
            .joint_b = try upload(rt, &gf, "joint_proj.bias"),
            .markov_w1 = try upload(rt, &gf, "markov_w1.weight"),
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
            .d_tok_id = try rt.alloc(4),
        };
    }

    pub fn injectContext(self: *DsparkDraft, taps: ?*anyopaque, M: u32, pos_start: u32) !void {
        const rt = &self.eng.rt;
        const stream = self.eng.stream;
        const kv_dim: u32 = self.n_head_kv * self.head_dim;

        for (0..3) |il| {
            const lw = &self.layers[il];
            {
                var t_arg = taps;
                var f_arg = self.fuse;
                var n_arg = lw.dflare_norm;
                var o_arg = self.d_x;
                var mi_arg: u32 = @intCast(il);
                var m_arg = M;
                var d_arg = self.dim;
                var e_arg = self.rms_eps;
                var args = [_]?*anyopaque{ @ptrCast(&t_arg), @ptrCast(&f_arg), @ptrCast(&n_arg), @ptrCast(&o_arg), @ptrCast(&mi_arg), @ptrCast(&m_arg), @ptrCast(&d_arg), @ptrCast(&e_arg) };
                try rt.launch(self.dk.mix_norm_f32, M, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var w_arg = lw.wk_ctx;
                var x_arg = self.d_x;
                var y_arg = self.d_k;
                var m_arg = M;
                var o_arg = kv_dim;
                var i_arg = self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.gemm_q4_0_f32, (kv_dim + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var w_arg = lw.wv_ctx;
                var x_arg = self.d_x;
                var y_arg = self.d_v;
                var m_arg = M;
                var o_arg = kv_dim;
                var i_arg = self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.gemm_q4_0_f32, (kv_dim + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var x_arg = self.d_k;
                var nw_arg = lw.k_ctx_norm;
                var ps_arg = pos_start;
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
                var ps_arg = pos_start;
                var c_arg = self.cap;
                var kvd_arg = kv_dim;
                var args = [_]?*anyopaque{ @ptrCast(&k_arg), @ptrCast(&v_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&ps_arg), @ptrCast(&c_arg), @ptrCast(&kvd_arg) };
                try rt.launch(self.dk.kv_store_f16, (kv_dim + 255) / 256, M, 1, 256, 1, 1, 0, stream, &args);
            }
        }
        // f_rnn for the last token in taps (offset (M-1)*dim)
        const taps_last: ?*anyopaque = @ptrFromInt(@intFromPtr(taps.?) + (M - 1) * self.dim * 4);
        var t_arg = taps_last;
        var f_arg = self.fuse;
        var n_arg = self.dspark_norm;
        var o_arg = self.d_f_rnn;
        var mi_arg: u32 = 3;
        var m_arg: u32 = 1;
        var d_arg = self.dim;
        var e_arg = self.rms_eps;
        var args = [_]?*anyopaque{ @ptrCast(&t_arg), @ptrCast(&f_arg), @ptrCast(&n_arg), @ptrCast(&o_arg), @ptrCast(&mi_arg), @ptrCast(&m_arg), @ptrCast(&d_arg), @ptrCast(&e_arg) };
        try rt.launch(self.dk.mix_norm_f32, 1, 1, 1, 256, 1, 1, 0, stream, &args);
    }

    pub fn draftBlock(self: *DsparkDraft, anchor_tok: u32, pos_anchor: u32, out_drafts: *[7]u32) !void {
        const rt = &self.eng.rt;
        const stream = self.eng.stream;
        const M: u32 = 8;
        const q_dim: u32 = self.n_head * self.head_dim;
        const kv_dim: u32 = self.n_head_kv * self.head_dim;

        var tok_mut = anchor_tok;
        try hip.check(rt.hipMemcpyAsync(self.d_tok_id, &tok_mut, 4, hip.hipMemcpyHostToDevice, stream));
        {
            var e_arg = self.eng.tok_embd;
            var id_arg = self.d_tok_id;
            var o_arg = self.d_inp;
            var d_arg = self.dim;
            var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try rt.launch(self.eng.k.embed_lookup_q4_k, (self.dim + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
        }
        try self.eng.launchRmsNorm(self.d_inp, self.eng.tok_norm, self.d_inp, 1, self.dim);
        {
            var dst_arg = self.d_inp;
            var msk_arg = self.mask_embd;
            var m_arg = M;
            var d_arg = self.dim;
            var args = [_]?*anyopaque{ @ptrCast(&dst_arg), @ptrCast(&msk_arg), @ptrCast(&m_arg), @ptrCast(&d_arg) };
            try rt.launch(self.dk.fill_mask_f32, (self.dim + 255) / 256, M - 1, 1, 256, 1, 1, 0, stream, &args);
        }

        const start_pos: u32 = if (pos_anchor + M > self.cap) pos_anchor + M - self.cap else 0;
        const end_pos: u32 = pos_anchor + M;
        const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        for (0..3) |il| {
            const lw = &self.layers[il];
            try self.eng.launchRmsNorm(self.d_inp, lw.attn_norm, self.d_x, M, self.dim);

            // Q, K, V
            inline for (.{ .{ lw.wq, self.d_q, q_dim }, .{ lw.wk, self.d_k, kv_dim }, .{ lw.wv, self.d_v, kv_dim } }) |proj| {
                var w_arg = proj[0];
                var x_arg = self.d_x;
                var y_arg = proj[1];
                var m_arg = M;
                var o_arg: u32 = proj[2];
                var i_arg = self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.gemm_q4_0_f32, (proj[2] + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var x_arg = self.d_q;
                var nw_arg = lw.q_norm;
                var ps_arg = pos_anchor;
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
                var ps_arg = pos_anchor;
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
                var ps_arg = pos_anchor;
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
                var sp_arg = start_pos;
                var ep_arg = end_pos;
                var nh_arg = self.n_head;
                var nhkv_arg = self.n_head_kv;
                var hd_arg = self.head_dim;
                var c_arg = self.cap;
                var sc_arg = qk_scale;
                var args = [_]?*anyopaque{ @ptrCast(&q_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&o_arg), @ptrCast(&sp_arg), @ptrCast(&ep_arg), @ptrCast(&nh_arg), @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg), @ptrCast(&sc_arg) };
                try rt.launch(self.dk.attn_noncausal_f16, self.n_head, M, 1, 64, 1, 1, 0, stream, &args);
            }
            {
                var w_arg = lw.wo;
                var x_arg = self.d_attn_out;
                var y_arg = self.d_proj;
                var m_arg = M;
                var o_arg = self.dim;
                var i_arg = q_dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.gemm_q4_0_f32, (self.dim + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var a_arg = self.d_inp;
                var b_arg = self.d_proj;
                var n_arg = M * self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.add_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }

            try self.eng.launchRmsNorm(self.d_inp, lw.ffn_norm, self.d_x, M, self.dim);
            {
                var w_arg = lw.ffn_gate;
                var x_arg = self.d_x;
                var y_arg = self.d_gate;
                var m_arg = M;
                var o_arg = self.n_ff;
                var i_arg = self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.gemm_q4_0_f32, (self.n_ff + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var w_arg = lw.ffn_up;
                var x_arg = self.d_x;
                var y_arg = self.d_up;
                var m_arg = M;
                var o_arg = self.n_ff;
                var i_arg = self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.gemm_q4_0_f32, (self.n_ff + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var g_arg = self.d_gate;
                var u_arg = self.d_up;
                var o_arg = self.d_gate;
                var n_arg = self.n_ff;
                var args = [_]?*anyopaque{ @ptrCast(&g_arg), @ptrCast(&u_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.swiglu_f32, (self.n_ff + 255) / 256, M, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var w_arg = lw.ffn_down;
                var x_arg = self.d_gate;
                var y_arg = self.d_proj;
                var m_arg = M;
                var o_arg = self.dim;
                var i_arg = self.n_ff;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.gemm_q4_0_f32, (self.dim + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var a_arg = self.d_inp;
                var b_arg = self.d_proj;
                var n_arg = M * self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.add_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }
        }

        // Markov RNN head over positions 1..7
        try hip.check(rt.hipMemsetAsync(self.d_state, 0, self.rank * 4, stream));
        var prev: u32 = anchor_tok;
        for (1..8) |i| {
            const h_i: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_inp.?) + i * self.dim * 4);
            {
                var s_arg = self.d_state;
                var w1_arg = self.markov_w1;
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
            {
                var w_arg = self.hidden_out_w;
                var b_arg = self.hidden_out_b;
                var x_arg = self.d_m_out;
                var y_arg = self.d_h_delta;
                var o_arg = self.dim;
                var i_arg = self.rank;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&b_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try rt.launch(self.dk.bf16_gemv_bias, (self.dim + 3) / 4, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            {
                var a_arg = self.d_h_delta;
                var b_arg = h_i;
                var n_arg = self.dim;
                var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&n_arg) };
                try rt.launch(self.dk.add_f32, (self.dim + 255) / 256, 1, 1, 256, 1, 1, 0, stream, &args);
            }
            try self.eng.launchRmsNorm(self.d_h_delta, self.output_norm, self.d_h_delta, 1, self.dim);
            try self.eng.launchGemv(self.eng.output, self.eng.output_type, self.d_h_delta, self.eng.d_logits, self.eng.n_vocab_unpadded, self.dim);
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
