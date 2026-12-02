const std = @import("std");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const sampler = @import("sampler.zig");

pub const MAX_PHYS_LAYERS = 24;
pub const MAX_LOGICAL_LAYERS = 48;
pub const N_EXPERT = 128;
pub const TOP_K = 8;

pub const LayerWeights = struct {
    wq: ?*anyopaque = null,
    wq_type: gguf.GgmlType = .Q4_K,
    wk: ?*anyopaque = null,
    wk_type: gguf.GgmlType = .Q4_K,
    wv: ?*anyopaque = null,
    wv_type: gguf.GgmlType = .Q4_K,
    wo: ?*anyopaque = null,
    wo_type: gguf.GgmlType = .Q4_K,
    wqkv_gate: ?*anyopaque = null,
    wqkv_gate_type: gguf.GgmlType = .Q8_0,

    attn_q_clip: ?*anyopaque = null,
    attn_sink_proj: ?*anyopaque = null,
    attn_sink_proj_type: gguf.GgmlType = .Q8_0,

    attn_rel: ?*anyopaque = null,
    attn_rel_type: gguf.GgmlType = .Q4_K,
    attn_rel_bias: ?*anyopaque = null,
    attn_rel_clip: ?*anyopaque = null,

    attn_k_conv: ?*anyopaque = null,
    attn_v_conv: ?*anyopaque = null,
    attn_post_conv: ?*anyopaque = null,
    ffn_post_conv: ?*anyopaque = null,

    attn_norm: ?*anyopaque = null,
    attn_q_inp_norm: ?*anyopaque = null,
    attn_k_inp_norm: ?*anyopaque = null,
    attn_v_inp_norm: ?*anyopaque = null,
    attn_k_conv_proj: ?*anyopaque = null,
    attn_k_conv_proj_type: gguf.GgmlType = .Q8_0,
    attn_v_conv_proj: ?*anyopaque = null,
    attn_v_conv_proj_type: gguf.GgmlType = .Q8_0,

    attn_res_query: ?*anyopaque = null,
    ffn_res_query: ?*anyopaque = null,

    ffn_norm: ?*anyopaque = null,
    ffn_gate_inp: ?*anyopaque = null,
    ffn_exp_probs_b: ?*anyopaque = null,
    ffn_gate_up_exps: ?*anyopaque = null,
    ffn_gate_up_type: gguf.GgmlType = .IQ3_S,
    ffn_down_exps: ?*anyopaque = null,
    ffn_down_type: gguf.GgmlType = .Q5_0,
};

pub const LoopWeights = struct {
    msg_query: ?*anyopaque = null,
    ctrl_down: [4]?*anyopaque = .{ null, null, null, null },
    ctrl_down_type: [4]gguf.GgmlType = .{ .Q8_0, .Q8_0, .Q8_0, .Q8_0 },
    ctrl_gain: [4]?*anyopaque = .{ null, null, null, null },
    ctrl_gain_type: [4]gguf.GgmlType = .{ .Q8_0, .Q8_0, .Q8_0, .Q8_0 },
    ctrl_forget: [4]?*anyopaque = .{ null, null, null, null },
    ctrl_forget_type: [4]gguf.GgmlType = .{ .Q8_0, .Q8_0, .Q8_0, .Q8_0 },
};

pub const Kernels = struct {
    hmod: hip.hipModule_t,
    gemv_f32: hip.hipFunction_t,
    gemv_q8_0: hip.hipFunction_t,
    gemv_q8_0_gate_sink: hip.hipFunction_t,
    gemv_q5_0: hip.hipFunction_t,
    gemv_q4_k: hip.hipFunction_t,
    gemv_q4_k_qkvr: hip.hipFunction_t,
    gemv_q4_k_q8_1_sudot4: hip.hipFunction_t,
    gemv_q4_k_qkvr_q8_1: hip.hipFunction_t,
    gemv_q6_k: hip.hipFunction_t,
    gemv_iq4_nl: hip.hipFunction_t,
    moe_gemv_iq3_s: hip.hipFunction_t,
    moe_gemv_iq3_xxs: hip.hipFunction_t,
    moe_gemv_q5_0: hip.hipFunction_t,
    moe_gemv_iq4_nl: hip.hipFunction_t,
    moe_gemv_iq3_s_batch: hip.hipFunction_t,
    moe_gemv_iq3_xxs_batch: hip.hipFunction_t,
    moe_gemv_q5_0_batch: hip.hipFunction_t,
    moe_gemv_iq4_nl_batch: hip.hipFunction_t,
    gemm_m4_q4_k: hip.hipFunction_t,
    gemm_m4_q4_k_qkvr: hip.hipFunction_t,
    gemm_m4_q6_k: hip.hipFunction_t,
    gemm_m4_q8_0: hip.hipFunction_t,
    gemm_m4_q8_0_gate_sink: hip.hipFunction_t,
    moe_grouped_m4_iq3_s: hip.hipFunction_t,
    moe_grouped_m4_iq3_xxs: hip.hipFunction_t,
    moe_grouped_m4_q5_0: hip.hipFunction_t,
    moe_grouped_m4_iq4_nl: hip.hipFunction_t,
    rmsnorm_f32: hip.hipFunction_t,
    rmsnorm_q8_1_f32: hip.hipFunction_t,
    rmsnorm3_f32: hip.hipFunction_t,
    rmsnorm3_q8_1_f32: hip.hipFunction_t,
    rmsnorm3_m4_f32: hip.hipFunction_t,
    rmsnorm3_q8_1_m8_f32: hip.hipFunction_t,
    clip_l2_f32: hip.hipFunction_t,
    mix_attn_f32: hip.hipFunction_t,
    mix_attn_fused_f32: hip.hipFunction_t,
    mix_attn_rmsnorm_f32: hip.hipFunction_t,
    shortconv_decode_f32: hip.hipFunction_t,
    shortconv_kv_decode_f32: hip.hipFunction_t,
    moe_router_topk_f32: hip.hipFunction_t,
    moe_router_fused32_f32: hip.hipFunction_t,
    qkv_r_post_f32: hip.hipFunction_t,
    qkv_r_post_m4_f32: hip.hipFunction_t,
    situ_mul_f32: hip.hipFunction_t,
    moe_reduce_f32: hip.hipFunction_t,
    moe_reduce_shortconv_f32: hip.hipFunction_t,
    vec_add_f32: hip.hipFunction_t,
    vec_mul_sigmoid_f32: hip.hipFunction_t,
    loop_control_f32: hip.hipFunction_t,
    ctrl_down_norm_f32: hip.hipFunction_t,
    loop_control_apply_f32: hip.hipFunction_t,
    ctrl_down_norm3_f32: hip.hipFunction_t,
    loop_control_apply3_f32: hip.hipFunction_t,
    ctrl_down_norm_m4_f32: hip.hipFunction_t,
    loop_control_apply_m4_f32: hip.hipFunction_t,
    logit_softcap_f32: hip.hipFunction_t,
    kv_store_f16: hip.hipFunction_t,
    attn_rel_decode_f32: hip.hipFunction_t,
    attn_rel_split_f32: hip.hipFunction_t,
    kv_store_q4_0: hip.hipFunction_t,
    attn_rel_decode_q4_0: hip.hipFunction_t,
    attn_rel_split_q4_0: hip.hipFunction_t,
    attn_rel_combine_f32: hip.hipFunction_t,
    argmax_f32: hip.hipFunction_t,
    embed_lookup_q4_k: hip.hipFunction_t,
    compute_tau_f32: hip.hipFunction_t,
    inc_pos_u32: hip.hipFunction_t,
    vec_scale_dev_f32: hip.hipFunction_t,
    fwht128_f32: hip.hipFunction_t,
    quantize_q8_1_f32: hip.hipFunction_t,
    moe_grouped_m8_iq3_s_q8_1: hip.hipFunction_t,
    moe_grouped_m8_iq3_xxs_q8_1: hip.hipFunction_t,
    moe_grouped_m8_q5_0_q8_1: hip.hipFunction_t,
    moe_grouped_m8_iq4_nl_q8_1: hip.hipFunction_t,
    gemm_m8_q4_k_q8_1: hip.hipFunction_t,
    gemm_m8_q4_k_qkvr_q8_1: hip.hipFunction_t,
    gemm_m8_q8_0_q8_1: hip.hipFunction_t,
    gemm_m8_q8_0_gate_sink_q8_1: hip.hipFunction_t,
    gemm_m8_q6_k_q8_1: hip.hipFunction_t,
    situ_mul_q8_1_f32: hip.hipFunction_t,
    rmsnorm_q8_1_m8_f32: hip.hipFunction_t,
    topk64_softcap_f32: hip.hipFunction_t,
    sample_max_pass1_f32: hip.hipFunction_t,
    sample_filter_pass2_f32: hip.hipFunction_t,
    sample_reduce_pass3_f32: hip.hipFunction_t,
    attn_rel_split_m_q4_0: hip.hipFunction_t,
    attn_rel_split_m_f16: hip.hipFunction_t,
    attn_rel_combine_m_f32: hip.hipFunction_t,

    pub fn load(rt: *const hip.HipRuntime, path: [*:0]const u8) !Kernels {
        var hmod: hip.hipModule_t = null;
        try hip.check(rt.hipModuleLoad(&hmod, path));
        return .{
            .hmod = hmod,
            .gemv_f32 = try getF(rt, hmod, "gemv_f32"),
            .gemv_q8_0 = try getF(rt, hmod, "gemv_q8_0"),
            .gemv_q8_0_gate_sink = try getF(rt, hmod, "gemv_q8_0_gate_sink"),
            .gemv_q5_0 = try getF(rt, hmod, "gemv_q5_0"),
            .gemv_q4_k = try getF(rt, hmod, "gemv_q4_k"),
            .gemv_q4_k_qkvr = try getF(rt, hmod, "gemv_q4_k_qkvr"),
            .gemv_q4_k_q8_1_sudot4 = try getF(rt, hmod, "gemv_q4_k_q8_1_sudot4"),
            .gemv_q4_k_qkvr_q8_1 = try getF(rt, hmod, "gemv_q4_k_qkvr_q8_1"),
            .gemv_q6_k = try getF(rt, hmod, "gemv_q6_k"),
            .gemv_iq4_nl = try getF(rt, hmod, "gemv_iq4_nl"),
            .moe_gemv_iq3_s = try getF(rt, hmod, "moe_gemv_iq3_s"),
            .moe_gemv_iq3_xxs = try getF(rt, hmod, "moe_gemv_iq3_xxs"),
            .moe_gemv_q5_0 = try getF(rt, hmod, "moe_gemv_q5_0"),
            .moe_gemv_iq4_nl = try getF(rt, hmod, "moe_gemv_iq4_nl"),
            .moe_gemv_iq3_s_batch = try getF(rt, hmod, "moe_gemv_iq3_s_batch"),
            .moe_gemv_iq3_xxs_batch = try getF(rt, hmod, "moe_gemv_iq3_xxs_batch"),
            .moe_gemv_q5_0_batch = try getF(rt, hmod, "moe_gemv_q5_0_batch"),
            .moe_gemv_iq4_nl_batch = try getF(rt, hmod, "moe_gemv_iq4_nl_batch"),
            .rmsnorm_f32 = try getF(rt, hmod, "rmsnorm_f32"),
            .rmsnorm_q8_1_f32 = try getF(rt, hmod, "rmsnorm_q8_1_f32"),
            .rmsnorm3_f32 = try getF(rt, hmod, "rmsnorm3_f32"),
            .rmsnorm3_q8_1_f32 = try getF(rt, hmod, "rmsnorm3_q8_1_f32"),
            .rmsnorm3_m4_f32 = try getF(rt, hmod, "rmsnorm3_m4_f32"),
            .rmsnorm3_q8_1_m8_f32 = try getF(rt, hmod, "rmsnorm3_q8_1_m8_f32"),
            .clip_l2_f32 = try getF(rt, hmod, "clip_l2_f32"),
            .mix_attn_f32 = try getF(rt, hmod, "mix_attn_f32"),
            .mix_attn_fused_f32 = try getF(rt, hmod, "mix_attn_fused_f32"),
            .mix_attn_rmsnorm_f32 = try getF(rt, hmod, "mix_attn_rmsnorm_f32"),
            .shortconv_decode_f32 = try getF(rt, hmod, "shortconv_decode_f32"),
            .shortconv_kv_decode_f32 = try getF(rt, hmod, "shortconv_kv_decode_f32"),
            .moe_router_topk_f32 = try getF(rt, hmod, "moe_router_topk_f32"),
            .moe_router_fused32_f32 = try getF(rt, hmod, "moe_router_fused32_f32"),
            .qkv_r_post_f32 = try getF(rt, hmod, "qkv_r_post_f32"),
            .qkv_r_post_m4_f32 = try getF(rt, hmod, "qkv_r_post_m4_f32"),
            .situ_mul_f32 = try getF(rt, hmod, "situ_mul_f32"),
            .moe_reduce_f32 = try getF(rt, hmod, "moe_reduce_f32"),
            .moe_reduce_shortconv_f32 = try getF(rt, hmod, "moe_reduce_shortconv_f32"),
            .vec_add_f32 = try getF(rt, hmod, "vec_add_f32"),
            .vec_mul_sigmoid_f32 = try getF(rt, hmod, "vec_mul_sigmoid_f32"),
            .loop_control_f32 = try getF(rt, hmod, "loop_control_f32"),
            .ctrl_down_norm_f32 = try getF(rt, hmod, "ctrl_down_norm_f32"),
            .loop_control_apply_f32 = try getF(rt, hmod, "loop_control_apply_f32"),
            .ctrl_down_norm3_f32 = try getF(rt, hmod, "ctrl_down_norm3_f32"),
            .loop_control_apply3_f32 = try getF(rt, hmod, "loop_control_apply3_f32"),
            .ctrl_down_norm_m4_f32 = try getF(rt, hmod, "ctrl_down_norm_m4_f32"),
            .loop_control_apply_m4_f32 = try getF(rt, hmod, "loop_control_apply_m4_f32"),
            .logit_softcap_f32 = try getF(rt, hmod, "logit_softcap_f32"),
            .kv_store_f16 = try getF(rt, hmod, "kv_store_f16"),
            .attn_rel_decode_f32 = try getF(rt, hmod, "attn_rel_decode_f32"),
            .attn_rel_split_f32 = try getF(rt, hmod, "attn_rel_split_f32"),
            .kv_store_q4_0 = try getF(rt, hmod, "kv_store_q4_0"),
            .attn_rel_decode_q4_0 = try getF(rt, hmod, "attn_rel_decode_q4_0"),
            .attn_rel_split_q4_0 = try getF(rt, hmod, "attn_rel_split_q4_0"),
            .attn_rel_combine_f32 = try getF(rt, hmod, "attn_rel_combine_f32"),
            .argmax_f32 = try getF(rt, hmod, "argmax_f32"),
            .embed_lookup_q4_k = try getF(rt, hmod, "embed_lookup_q4_k"),
            .compute_tau_f32 = try getF(rt, hmod, "compute_tau_f32"),
            .inc_pos_u32 = try getF(rt, hmod, "inc_pos_u32"),
            .vec_scale_dev_f32 = try getF(rt, hmod, "vec_scale_dev_f32"),
            .gemm_m4_q4_k = try getF(rt, hmod, "gemm_m4_q4_k"),
            .gemm_m4_q4_k_qkvr = try getF(rt, hmod, "gemm_m4_q4_k_qkvr"),
            .gemm_m4_q6_k = try getF(rt, hmod, "gemm_m4_q6_k"),
            .gemm_m4_q8_0 = try getF(rt, hmod, "gemm_m4_q8_0"),
            .gemm_m4_q8_0_gate_sink = try getF(rt, hmod, "gemm_m4_q8_0_gate_sink"),
            .moe_grouped_m4_iq3_s = try getF(rt, hmod, "moe_grouped_m4_iq3_s"),
            .moe_grouped_m4_iq3_xxs = try getF(rt, hmod, "moe_grouped_m4_iq3_xxs"),
            .moe_grouped_m4_q5_0 = try getF(rt, hmod, "moe_grouped_m4_q5_0"),
            .moe_grouped_m4_iq4_nl = try getF(rt, hmod, "moe_grouped_m4_iq4_nl"),
            .fwht128_f32 = try getF(rt, hmod, "fwht128_f32"),
            .quantize_q8_1_f32 = try getF(rt, hmod, "quantize_q8_1_f32"),
            .moe_grouped_m8_iq3_s_q8_1 = try getF(rt, hmod, "moe_grouped_m8_iq3_s_q8_1"),
            .moe_grouped_m8_iq3_xxs_q8_1 = try getF(rt, hmod, "moe_grouped_m8_iq3_xxs_q8_1"),
            .moe_grouped_m8_q5_0_q8_1 = try getF(rt, hmod, "moe_grouped_m8_q5_0_q8_1"),
            .moe_grouped_m8_iq4_nl_q8_1 = try getF(rt, hmod, "moe_grouped_m8_iq4_nl_q8_1"),
            .gemm_m8_q4_k_q8_1 = try getF(rt, hmod, "gemm_m8_q4_k_q8_1"),
            .gemm_m8_q4_k_qkvr_q8_1 = try getF(rt, hmod, "gemm_m8_q4_k_qkvr_q8_1"),
            .gemm_m8_q8_0_q8_1 = try getF(rt, hmod, "gemm_m8_q8_0_q8_1"),
            .gemm_m8_q8_0_gate_sink_q8_1 = try getF(rt, hmod, "gemm_m8_q8_0_gate_sink_q8_1"),
            .gemm_m8_q6_k_q8_1 = try getF(rt, hmod, "gemm_m8_q6_k_q8_1"),
            .situ_mul_q8_1_f32 = try getF(rt, hmod, "situ_mul_q8_1_f32"),
            .rmsnorm_q8_1_m8_f32 = try getF(rt, hmod, "rmsnorm_q8_1_m8_f32"),
            .topk64_softcap_f32 = try getF(rt, hmod, "topk64_softcap_f32"),
            .sample_max_pass1_f32 = try getF(rt, hmod, "sample_max_pass1_f32"),
            .sample_filter_pass2_f32 = try getF(rt, hmod, "sample_filter_pass2_f32"),
            .sample_reduce_pass3_f32 = try getF(rt, hmod, "sample_reduce_pass3_f32"),
            .attn_rel_split_m_q4_0 = try getF(rt, hmod, "attn_rel_split_m_q4_0"),
            .attn_rel_split_m_f16 = try getF(rt, hmod, "attn_rel_split_m_f16"),
            .attn_rel_combine_m_f32 = try getF(rt, hmod, "attn_rel_combine_m_f32"),
        };
    }

    pub fn getF(rt: *const hip.HipRuntime, hmod: hip.hipModule_t, name: [*:0]const u8) !hip.hipFunction_t {
        var f: hip.hipFunction_t = null;
        try hip.check(rt.hipModuleGetFunction(&f, hmod, name));
        return f;
    }

    pub fn gemvForType(self: *const Kernels, t: gguf.GgmlType) !hip.hipFunction_t {
        return switch (t) {
            .F32 => self.gemv_f32,
            .Q8_0 => self.gemv_q8_0,
            .Q5_0 => self.gemv_q5_0,
            .Q4_K => self.gemv_q4_k,
            .Q6_K => self.gemv_q6_k,
            .IQ4_NL => self.gemv_iq4_nl,
            else => error.UnsupportedGemvType,
        };
    }
};

pub const PrefillKernels = struct {
    hmod: hip.hipModule_t,
    f32_to_f16_pad: hip.hipFunction_t,
    dequant_q4_k_f16: hip.hipFunction_t,
    dequant_q8_0_f16: hip.hipFunction_t,
    dequant_q6_k_f16: hip.hipFunction_t,
    gemm_f16_wmma_prefill: hip.hipFunction_t,
    gemm_f32_prefill: hip.hipFunction_t,
    gemm_bf16_wmma_prefill: hip.hipFunction_t,
    shortconv_prefill_f32: hip.hipFunction_t,
    kv_store_prefill_f16: hip.hipFunction_t,
    kv_store_prefill_q4_0: hip.hipFunction_t,
    attn_rel_prefill_f16: hip.hipFunction_t,
    attn_rel_prefill_q4_0: hip.hipFunction_t,
    attn_rel_prefill_wmma_f16: hip.hipFunction_t,
    attn_rel_prefill_wmma_q4_0: hip.hipFunction_t,
    attn_rel_split_m_wmma_f16: hip.hipFunction_t,
    attn_rel_split_m_wmma_q4_0: hip.hipFunction_t,
    embed_lookup_prefill_q4_k: hip.hipFunction_t,
    clip_l2_prefill_f32: hip.hipFunction_t,
    mix_attn_prefill_f32: hip.hipFunction_t,
    moe_router_topk_prefill_f32: hip.hipFunction_t,
    moe_reduce_prefill_f32: hip.hipFunction_t,
    moe_group_experts_prefill: hip.hipFunction_t,
    moe_grouped_iq3_s_prefill: hip.hipFunction_t,
    moe_grouped_iq3_xxs_prefill: hip.hipFunction_t,
    moe_grouped_q5_0_prefill: hip.hipFunction_t,
    moe_grouped_iq4_nl_prefill: hip.hipFunction_t,
    moe_grouped_wmma_iq3_s: hip.hipFunction_t,
    moe_grouped_wmma_iq3_xxs: hip.hipFunction_t,
    moe_grouped_wmma_q5_0: hip.hipFunction_t,
    moe_grouped_wmma_iq4_nl: hip.hipFunction_t,
    ctrl_prep_prefill_f32: hip.hipFunction_t,
    loop_control_prefill_f32: hip.hipFunction_t,
    deinterleave3_prefill_f32: hip.hipFunction_t,
    f32_to_fp8_pad: hip.hipFunction_t,
    dequant_q4_k_fp8: hip.hipFunction_t,
    dequant_q8_0_fp8: hip.hipFunction_t,
    dequant_q6_k_fp8: hip.hipFunction_t,
    gemm_fp8_wmma_prefill: hip.hipFunction_t,
    gemm_bf16_fp8_wmma_prefill: hip.hipFunction_t,
    moe_grouped_fp8_iq3_s: hip.hipFunction_t,
    moe_grouped_fp8_iq3_xxs: hip.hipFunction_t,
    moe_grouped_fp8_q5_0: hip.hipFunction_t,
    moe_grouped_fp8_iq4_nl: hip.hipFunction_t,
    fwht128_f32: hip.hipFunction_t,
    gemm_f16_q4_k_wmma_prefill: hip.hipFunction_t,
    gemm_f16_q8_0_wmma_prefill: hip.hipFunction_t,
    gemm_f16_q6_k_wmma_prefill: hip.hipFunction_t,
    f32_to_fp8_1x128_pad: hip.hipFunction_t,
    gemm_fp8_1x128_q4_k_wmma: hip.hipFunction_t,
    gemm_fp8_1x128_q8_0_wmma: hip.hipFunction_t,
    gemm_fp8_1x128_q6_k_wmma: hip.hipFunction_t,
    moe_grouped_fp8_1x128_iq3_s: hip.hipFunction_t,
    moe_grouped_fp8_1x128_iq3_xxs: hip.hipFunction_t,
    moe_grouped_fp8_1x128_q5_0: hip.hipFunction_t,
    moe_grouped_fp8_1x128_iq4_nl: hip.hipFunction_t,

    pub fn load(rt: *const hip.HipRuntime, path: [*:0]const u8) !PrefillKernels {
        var hmod: hip.hipModule_t = null;
        try hip.check(rt.hipModuleLoad(&hmod, path));
        return .{
            .hmod = hmod,
            .f32_to_f16_pad = try Kernels.getF(rt, hmod, "f32_to_f16_pad"),
            .dequant_q4_k_f16 = try Kernels.getF(rt, hmod, "dequant_q4_k_f16"),
            .dequant_q8_0_f16 = try Kernels.getF(rt, hmod, "dequant_q8_0_f16"),
            .dequant_q6_k_f16 = try Kernels.getF(rt, hmod, "dequant_q6_k_f16"),
            .gemm_f16_wmma_prefill = try Kernels.getF(rt, hmod, "gemm_f16_wmma_prefill"),
            .gemm_f32_prefill = try Kernels.getF(rt, hmod, "gemm_f32_prefill"),
            .gemm_bf16_wmma_prefill = try Kernels.getF(rt, hmod, "gemm_bf16_wmma_prefill"),
            .shortconv_prefill_f32 = try Kernels.getF(rt, hmod, "shortconv_prefill_f32"),
            .kv_store_prefill_f16 = try Kernels.getF(rt, hmod, "kv_store_prefill_f16"),
            .kv_store_prefill_q4_0 = try Kernels.getF(rt, hmod, "kv_store_prefill_q4_0"),
            .attn_rel_prefill_f16 = try Kernels.getF(rt, hmod, "attn_rel_prefill_f16"),
            .attn_rel_prefill_q4_0 = try Kernels.getF(rt, hmod, "attn_rel_prefill_q4_0"),
            .attn_rel_prefill_wmma_f16 = try Kernels.getF(rt, hmod, "attn_rel_prefill_wmma_f16"),
            .attn_rel_prefill_wmma_q4_0 = try Kernels.getF(rt, hmod, "attn_rel_prefill_wmma_q4_0"),
            .attn_rel_split_m_wmma_f16 = try Kernels.getF(rt, hmod, "attn_rel_split_m_wmma_f16"),
            .attn_rel_split_m_wmma_q4_0 = try Kernels.getF(rt, hmod, "attn_rel_split_m_wmma_q4_0"),
            .embed_lookup_prefill_q4_k = try Kernels.getF(rt, hmod, "embed_lookup_prefill_q4_k"),
            .clip_l2_prefill_f32 = try Kernels.getF(rt, hmod, "clip_l2_prefill_f32"),
            .mix_attn_prefill_f32 = try Kernels.getF(rt, hmod, "mix_attn_prefill_f32"),
            .moe_router_topk_prefill_f32 = try Kernels.getF(rt, hmod, "moe_router_topk_prefill_f32"),
            .moe_reduce_prefill_f32 = try Kernels.getF(rt, hmod, "moe_reduce_prefill_f32"),
            .moe_group_experts_prefill = try Kernels.getF(rt, hmod, "moe_group_experts_prefill"),
            .moe_grouped_iq3_s_prefill = try Kernels.getF(rt, hmod, "moe_grouped_iq3_s_prefill"),
            .moe_grouped_iq3_xxs_prefill = try Kernels.getF(rt, hmod, "moe_grouped_iq3_xxs_prefill"),
            .moe_grouped_q5_0_prefill = try Kernels.getF(rt, hmod, "moe_grouped_q5_0_prefill"),
            .moe_grouped_iq4_nl_prefill = try Kernels.getF(rt, hmod, "moe_grouped_iq4_nl_prefill"),
            .moe_grouped_wmma_iq3_s = try Kernels.getF(rt, hmod, "moe_grouped_wmma_iq3_s"),
            .moe_grouped_wmma_iq3_xxs = try Kernels.getF(rt, hmod, "moe_grouped_wmma_iq3_xxs"),
            .moe_grouped_wmma_q5_0 = try Kernels.getF(rt, hmod, "moe_grouped_wmma_q5_0"),
            .moe_grouped_wmma_iq4_nl = try Kernels.getF(rt, hmod, "moe_grouped_wmma_iq4_nl"),
            .ctrl_prep_prefill_f32 = try Kernels.getF(rt, hmod, "ctrl_prep_prefill_f32"),
            .loop_control_prefill_f32 = try Kernels.getF(rt, hmod, "loop_control_prefill_f32"),
            .deinterleave3_prefill_f32 = try Kernels.getF(rt, hmod, "deinterleave3_prefill_f32"),
            .f32_to_fp8_pad = try Kernels.getF(rt, hmod, "f32_to_fp8_pad"),
            .dequant_q4_k_fp8 = try Kernels.getF(rt, hmod, "dequant_q4_k_fp8"),
            .dequant_q8_0_fp8 = try Kernels.getF(rt, hmod, "dequant_q8_0_fp8"),
            .dequant_q6_k_fp8 = try Kernels.getF(rt, hmod, "dequant_q6_k_fp8"),
            .gemm_fp8_wmma_prefill = try Kernels.getF(rt, hmod, "gemm_fp8_wmma_prefill"),
            .gemm_bf16_fp8_wmma_prefill = try Kernels.getF(rt, hmod, "gemm_bf16_fp8_wmma_prefill"),
            .moe_grouped_fp8_iq3_s = try Kernels.getF(rt, hmod, "moe_grouped_fp8_iq3_s"),
            .moe_grouped_fp8_iq3_xxs = try Kernels.getF(rt, hmod, "moe_grouped_fp8_iq3_xxs"),
            .moe_grouped_fp8_q5_0 = try Kernels.getF(rt, hmod, "moe_grouped_fp8_q5_0"),
            .moe_grouped_fp8_iq4_nl = try Kernels.getF(rt, hmod, "moe_grouped_fp8_iq4_nl"),
            .fwht128_f32 = try Kernels.getF(rt, hmod, "fwht128_f32"),
            .gemm_f16_q4_k_wmma_prefill = try Kernels.getF(rt, hmod, "gemm_f16_q4_k_wmma_prefill"),
            .gemm_f16_q8_0_wmma_prefill = try Kernels.getF(rt, hmod, "gemm_f16_q8_0_wmma_prefill"),
            .gemm_f16_q6_k_wmma_prefill = try Kernels.getF(rt, hmod, "gemm_f16_q6_k_wmma_prefill"),
            .f32_to_fp8_1x128_pad = try Kernels.getF(rt, hmod, "f32_to_fp8_1x128_pad"),
            .gemm_fp8_1x128_q4_k_wmma = try Kernels.getF(rt, hmod, "gemm_fp8_1x128_q4_k_wmma"),
            .gemm_fp8_1x128_q8_0_wmma = try Kernels.getF(rt, hmod, "gemm_fp8_1x128_q8_0_wmma"),
            .gemm_fp8_1x128_q6_k_wmma = try Kernels.getF(rt, hmod, "gemm_fp8_1x128_q6_k_wmma"),
            .moe_grouped_fp8_1x128_iq3_s = try Kernels.getF(rt, hmod, "moe_grouped_fp8_1x128_iq3_s"),
            .moe_grouped_fp8_1x128_iq3_xxs = try Kernels.getF(rt, hmod, "moe_grouped_fp8_1x128_iq3_xxs"),
            .moe_grouped_fp8_1x128_q5_0 = try Kernels.getF(rt, hmod, "moe_grouped_fp8_1x128_q5_0"),
            .moe_grouped_fp8_1x128_iq4_nl = try Kernels.getF(rt, hmod, "moe_grouped_fp8_1x128_iq4_nl"),
        };
    }
};

pub const Engine = struct {
    rt: hip.HipRuntime,
    k: Kernels,
    pk: ?PrefillKernels = null,
    fp8_prefill: bool = false,
    kv_q4rot: bool = false,
    stream: hip.hipStream_t,
    alloc: std.mem.Allocator,

    // Hyperparameters
    n_embd: u32 = 2304,
    n_head: u32 = 24,
    n_head_kv: u32 = 8,
    head_dim: u32 = 128,
    n_ff_exp: u32 = 1152,
    n_rel: u32 = 16,
    n_rel_extent: u32 = 1024,
    n_swa: u32 = 1024,
    swa_cap: u32 = 2048,
    n_vocab_padded: u32 = 201024,
    n_vocab_unpadded: u32 = 200058,
    n_phys: u32 = 24,
    core_start: u32 = 6,
    core_end: u32 = 18,
    n_passes: u32 = 3,
    loop_rank: u32 = 64,
    attn_res_block_size: u32 = 6,
    rms_eps: f32 = 1e-6,
    qk_clip: f32 = 22.627417,
    rel_clip: f32 = 8.0,
    situ_beta: f32 = 4.0,
    situ_linear_beta: f32 = 25.0,
    expert_weights_scale: f32 = 8.0,
    final_logit_softcap: f32 = 30.0,
    log_scale_floor: f32 = 8192.0,
    log_scale_alpha: f32 = 0.1,
    is_swa: [MAX_PHYS_LAYERS]bool = undefined,

    // Weights on GPU
    tok_embd: ?*anyopaque = null,
    tok_norm: ?*anyopaque = null,
    output: ?*anyopaque = null,
    output_type: gguf.GgmlType = .Q6_K,
    output_norm: ?*anyopaque = null,
    output_res_query: ?*anyopaque = null,
    layers: [MAX_PHYS_LAYERS]LayerWeights = @splat(.{}),
    loop_layers: [12]LoopWeights = @splat(.{}),

    // State & KV cache on GPU
    full_ctx_cap: u32 = 8192,
    k_caches: [MAX_LOGICAL_LAYERS]?*anyopaque = @splat(null),
    v_caches: [MAX_LOGICAL_LAYERS]?*anyopaque = @splat(null),
    conv_hist: [MAX_LOGICAL_LAYERS]?*anyopaque = @splat(null),

    // Scratchpad buffers on GPU
    d_tok_id: ?*anyopaque = null,
    d_pos: ?*anyopaque = null,
    d_tau: ?*anyopaque = null,
    d_out_id: ?*anyopaque = null,
    d_cur: ?*anyopaque = null,
    d_prelude: ?*anyopaque = null,
    d_normed_blocks: [8]?*anyopaque = @splat(null),
    d_prelude_blocks_count: usize = 0,
    d_mix_states: ?*anyopaque = null, // up to 16 * n_embd
    d_mixed: ?*anyopaque = null, // up to 4 * n_embd
    d_msg: ?*anyopaque = null, // 4 * n_embd (dedicated loop msg buffer)
    d_inp_q: ?*anyopaque = null,
    d_inp_k: ?*anyopaque = null,
    d_inp_v: ?*anyopaque = null,
    d_ctrl_cat: ?*anyopaque = null, // 2 * n_embd
    d_ctrl_gate: ?*anyopaque = null, // 64
    d_ctrl_gain: ?*anyopaque = null, // n_embd
    d_ctrl_forget: ?*anyopaque = null, // n_embd
    d_q: ?*anyopaque = null, // 3072
    d_k: ?*anyopaque = null, // 1024
    d_v: ?*anyopaque = null, // 1024
    d_k_conv: ?*anyopaque = null, // 1024
    d_v_conv: ?*anyopaque = null, // 1024
    d_k_dyn: ?*anyopaque = null, // 32
    d_v_dyn: ?*anyopaque = null, // 32
    d_r: ?*anyopaque = null, // 384
    d_sinks: ?*anyopaque = null, // 24
    d_attn_out: ?*anyopaque = null,
    d_attn_split: ?*anyopaque = null, // 32 * n_head * (head_dim + 2)
    d_q8_q: ?*anyopaque = null,
    d_q8_k: ?*anyopaque = null,
    d_q8_v: ?*anyopaque = null,
    d_q8_attn_out: ?*anyopaque = null, // 3072
    d_attn_gate: ?*anyopaque = null, // 3072
    d_attn_proj: ?*anyopaque = null, // 2304
    d_attn_post: ?*anyopaque = null, // 2304
    d_ffn_inp: ?*anyopaque = null, // 2304
    d_router_logits: ?*anyopaque = null, // 128
    d_router_done_cnt: ?*anyopaque = null, // 1 u32 atomic counter
    d_exp_ids: ?*anyopaque = null, // 8 * i32
    d_exp_weights: ?*anyopaque = null, // 8 * f32
    d_exp_gate_up: ?*anyopaque = null, // 8 * 2304
    d_exp_act: ?*anyopaque = null, // 8 * 1152
    d_exp_down: ?*anyopaque = null, // 8 * 2304
    d_ffn_proj: ?*anyopaque = null, // 2304
    d_ffn_post: ?*anyopaque = null, // 2304
    d_logits: ?*anyopaque = null, // 201024

    // Prefill scratchpads (chunk <= 64)
    d_w_f16: ?*anyopaque = null, // 3072 * 2304 * 2 B
    d_a_f16: ?*anyopaque = null,
    d_a_fp8_scales: ?*anyopaque = null,
    d_exp_a_fp8: ?*anyopaque = null,
    d_exp_a_fp8_scales: ?*anyopaque = null,
    last_a_src: ?*anyopaque = null,
    last_a_m: u32 = 0,
    last_a_k: u32 = 0,
    last_a_fp8: bool = false,
    d_p_tok_ids: ?*anyopaque = null,
    d_p_cur: ?*anyopaque = null, // 64 * 2304 * f32
    d_p_prelude: ?*anyopaque = null, // 64 * 2304 * f32
    d_p_normed_blocks: [8]?*anyopaque = @splat(null), // 64 * 2304 * f32 each
    d_p_mixed: ?*anyopaque = null, // 64 * 4 * 2304 * f32
    d_p_msg: ?*anyopaque = null, // 64 * 4 * 2304 * f32 (dedicated loop msg buffer)
    d_p_inp_q: ?*anyopaque = null,
    d_p_inp_k: ?*anyopaque = null,
    d_p_inp_v: ?*anyopaque = null,
    d_p_ctrl_cat: ?*anyopaque = null, // 64 * 2 * 2304 * f32
    d_p_ctrl_gate: ?*anyopaque = null, // 64 * 64 * f32
    d_p_ctrl_gain: ?*anyopaque = null, // 64 * 2304 * f32
    d_p_ctrl_forget: ?*anyopaque = null, // 64 * 2304 * f32
    d_p_q: ?*anyopaque = null, // 64 * 3072 * f32
    d_p_k: ?*anyopaque = null, // 64 * 1024 * f32
    d_p_v: ?*anyopaque = null, // 64 * 1024 * f32
    d_p_k_conv: ?*anyopaque = null, // 64 * 1024 * f32
    d_p_v_conv: ?*anyopaque = null, // 64 * 1024 * f32
    d_p_k_dyn: ?*anyopaque = null, // 64 * 32 * f32
    d_p_v_dyn: ?*anyopaque = null, // 64 * 32 * f32
    d_p_r: ?*anyopaque = null, // 64 * 384 * f32
    d_p_sinks: ?*anyopaque = null, // 64 * 24 * f32
    d_p_attn_out: ?*anyopaque = null, // 64 * 3072 * f32
    d_p_attn_gate: ?*anyopaque = null, // 64 * 3072 * f32
    d_p_attn_proj: ?*anyopaque = null, // 64 * 2304 * f32
    d_p_ffn_inp: ?*anyopaque = null, // 64 * 2304 * f32
    d_p_router_logits: ?*anyopaque = null, // 64 * 128 * f32
    d_p_exp_ids: ?*anyopaque = null, // 64 * 8 * i32
    d_p_exp_counts: ?*anyopaque = null, // 128 * u32
    d_p_exp_offsets: ?*anyopaque = null, // 128 * u32
    d_p_pair_tok: ?*anyopaque = null, // 64 * 8 * u32
    d_p_pair_slot: ?*anyopaque = null, // 64 * 8 * u32
    d_p_exp_weights: ?*anyopaque = null, // 64 * 8 * f32
    d_p_exp_gate_up: ?*anyopaque = null, // 64 * 8 * 2304 * f32
    d_p_exp_act: ?*anyopaque = null, // 64 * 8 * 1152 * f32
    d_p_exp_down: ?*anyopaque = null, // 64 * 8 * 2304 * f32
    d_p_ffn_proj: ?*anyopaque = null, // 64 * 2304 * f32
    d_p_taps: ?*anyopaque = null, // 4 * 8 * 2304 * f32 (target_layers {5,23,41,48})
    d_p_logits: ?*anyopaque = null, // 8 * n_vocab_unpadded * f32
    d_conv_hist_snap: ?*anyopaque = null, // 48 * conv_hist_bytes
    d_conv_hist_ckpts: ?*anyopaque = null, // 8 * 48 * conv_hist_bytes
    conv_hist_bytes: usize = 0,
    save_conv_ckpts: bool = false,

    decode_graph: hip.hipGraph_t = null,
    decode_graph_exec: hip.hipGraphExec_t = null,
    decode_graph_sampled: hip.hipGraph_t = null,
    decode_graph_exec_sampled: hip.hipGraphExec_t = null,
    verify_graphs: [9]hip.hipGraph_t = @splat(null),
    verify_graph_execs: [9]hip.hipGraphExec_t = @splat(null),
    verify_graphs_sampled: [9]hip.hipGraph_t = @splat(null),
    verify_graph_execs_sampled: [9]hip.hipGraphExec_t = @splat(null),
    swa_n_splits: u32 = 4,
    d_verify_out_ids: ?*anyopaque = null,
    d_p_q8_cur: ?*anyopaque = null,
    d_p_q8_exp_act: ?*anyopaque = null,
    d_p_q8_q: ?*anyopaque = null,
    d_p_q8_k: ?*anyopaque = null,
    d_p_q8_v: ?*anyopaque = null,
    d_p_q8_attn_out: ?*anyopaque = null,
    d_tk_ids: ?*anyopaque = null,
    d_tk_vals: ?*anyopaque = null,
    d_tk_sum_exp: ?*anyopaque = null,
    d_p_attn_split: ?*anyopaque = null,
    d_sample_wg_max: ?*anyopaque = null,
    d_sample_cand_ids: ?*anyopaque = null,
    d_sample_cand_vals: ?*anyopaque = null,
    d_sample_cand_cnt: ?*anyopaque = null,
    d_sample_cfg: ?*anyopaque = null,
    d_sample_out: ?*anyopaque = null,
    rng_counter: u64 = 0,

    h_stage: *HostStaging = undefined,
    kv_slots: [2]KvSlot = .{ .{}, .{} },
    active_slot: u8 = 0,
    aux_slot_allocated: bool = false,

    pub const SampleCfg = extern struct {
        temp: f32 = 0.7,
        inv_temp: f32 = 1.0 / 0.7,
        min_p: f32 = 0.05,
        top_p: f32 = 0.95,
        top_k: u32 = 64,
        repeat_penalty: f32 = 1.0,
        repeat_last_n: u32 = 64,
        n_recent: u32 = 0,
        rng_seed: u64 = 0,
        rng_counter: u64 = 0,
        n_drafts: u32 = 0,
        apply_softcap: u32 = 1,
        softcap: f32 = 30.0,
        _pad0: u32 = 0,
        drafts: [8]u32 = @splat(0),
        draft_probs: [8]f32 = @splat(1.0),
        recent_tokens: [64]u32 = @splat(0),
    };

    pub const SampleOut = extern struct {
        n_accept: u32 = 0,
        tokens: [8]u32 = @splat(0),
    };

    pub const HostStaging = struct {
        pos: u32 = 0,
        tok_id: u32 = 0,
        out_id: u32 = 0,
        sum_exp: [8]f32 = @splat(0),
        p_tok_ids: [1024]u32 = @splat(0),
        verify_out_ids: [8]u32 = @splat(0),
        tk_ids: [8 * 64]u32 = @splat(0),
        tk_vals: [8 * 64]f32 = @splat(0),
        sample_cfg: SampleCfg = .{},
        sample_out: SampleOut = .{},
    };

    pub const KvSlot = struct {
        k_caches: [MAX_LOGICAL_LAYERS]?*anyopaque = @splat(null),
        v_caches: [MAX_LOGICAL_LAYERS]?*anyopaque = @splat(null),
        conv_hist: [MAX_LOGICAL_LAYERS]?*anyopaque = @splat(null),
        full_ctx_cap: u32 = 0,
        swa_cap: u32 = 1024,
        decode_graph: hip.hipGraph_t = null,
        decode_graph_exec: hip.hipGraphExec_t = null,
        decode_graph_sampled: hip.hipGraph_t = null,
        decode_graph_exec_sampled: hip.hipGraphExec_t = null,
        verify_graphs: [9]hip.hipGraph_t = @splat(null),
        verify_graph_execs: [9]hip.hipGraphExec_t = @splat(null),
        verify_graphs_sampled: [9]hip.hipGraph_t = @splat(null),
        verify_graph_execs_sampled: [9]hip.hipGraphExec_t = @splat(null),
    };

    pub fn init(alloc: std.mem.Allocator, model_path: [*:0]const u8, hsaco_path: [*:0]const u8, full_ctx_cap: u32) !Engine {
        var rt = try hip.HipRuntime.init();
        errdefer rt.deinit();
        try hip.check(rt.hipSetDevice(0));

        const k = try Kernels.load(&rt, hsaco_path);
        var stream: hip.hipStream_t = null;
        try hip.check(rt.hipStreamCreate(&stream));

        var eng = Engine{
            .rt = rt,
            .k = k,
            .stream = stream,
            .alloc = alloc,
            .full_ctx_cap = full_ctx_cap,
        };

        var gf = try gguf.GgufFile.open(alloc, model_path);
        defer gf.close();

        // Read sliding window pattern
        if (gf.kv_map.get("inkling2_loop.attention.sliding_window_pattern")) |v| {
            switch (v) {
                .array_bool => |arr| {
                    for (0..24) |i| eng.is_swa[i] = arr[i];
                },
                else => return error.InvalidSwaPattern,
            }
        }

        // Upload all model tensors to VRAM
        try eng.uploadWeights(&gf);

        // Allocate KV caches & recurrent shortconv states
        const kv_dim = eng.n_head_kv * eng.head_dim; // 1024
        for (0..MAX_LOGICAL_LAYERS) |slot| {
            const phys = if (slot < eng.n_phys) slot else eng.core_start + (slot - eng.n_phys) % (eng.core_end - eng.core_start);
            const is_swa = eng.is_swa[phys];
            const cap = if (is_swa) eng.swa_cap else eng.full_ctx_cap;
            // SWA uses FP16 (2 B/elem), Full-Attention uses Q4_0 (18 B per 32 elems = 0.5625 B/elem)
            const kv_bytes = if (is_swa) @as(usize, cap) * kv_dim * 2 else @as(usize, cap) * (kv_dim / 32) * 18;
            eng.k_caches[slot] = try eng.rt.alloc(kv_bytes);
            eng.v_caches[slot] = try eng.rt.alloc(kv_bytes);
            try hip.check(eng.rt.hipMemset(eng.k_caches[slot], 0, kv_bytes));
            try hip.check(eng.rt.hipMemset(eng.v_caches[slot], 0, kv_bytes));

            // Shortconv state: (2*kv_dim + 2*n_embd) * 3 floats = 6656 * 3 * 4 B
            const conv_bytes: usize = (2 * kv_dim + 2 * eng.n_embd) * 3 * 4;
            eng.conv_hist[slot] = try eng.rt.alloc(conv_bytes);
            try hip.check(eng.rt.hipMemset(eng.conv_hist[slot], 0, conv_bytes));
        }

        // Allocate scratchpads
        eng.d_tok_id = try eng.rt.alloc(4);
        eng.d_pos = try eng.rt.alloc(4);
        eng.d_tau = try eng.rt.alloc(4);
        eng.d_out_id = try eng.rt.alloc(4);
        eng.d_cur = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_prelude = try eng.rt.alloc(eng.n_embd * 4);
        for (0..8) |i| {
            eng.d_normed_blocks[i] = try eng.rt.alloc(eng.n_embd * 4);
        }
        eng.d_mix_states = try eng.rt.alloc(16 * eng.n_embd * 4);
        eng.d_mixed = try eng.rt.alloc(4 * eng.n_embd * 4);
        eng.d_msg = try eng.rt.alloc(4 * eng.n_embd * 4);
        eng.d_inp_q = try eng.rt.alloc(3 * eng.n_embd * 4);
        eng.d_inp_k = @ptrFromInt(@intFromPtr(eng.d_inp_q.?) + eng.n_embd * 4);
        eng.d_inp_v = @ptrFromInt(@intFromPtr(eng.d_inp_q.?) + 2 * eng.n_embd * 4);
        eng.d_ctrl_cat = try eng.rt.alloc(2 * eng.n_embd * 4);
        eng.d_ctrl_gate = try eng.rt.alloc(4 * eng.loop_rank * 4);
        eng.d_ctrl_gain = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_ctrl_forget = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_q = try eng.rt.alloc(eng.n_head * eng.head_dim * 4);
        eng.d_k = try eng.rt.alloc(kv_dim * 4);
        eng.d_v = try eng.rt.alloc(kv_dim * 4);
        eng.d_k_conv = try eng.rt.alloc(kv_dim * 4);
        eng.d_v_conv = try eng.rt.alloc(kv_dim * 4);
        eng.d_k_dyn = try eng.rt.alloc(4 * eng.n_head_kv * 4);
        eng.d_v_dyn = try eng.rt.alloc(4 * eng.n_head_kv * 4);
        eng.d_r = try eng.rt.alloc(eng.n_head * eng.n_rel * 4);
        eng.d_sinks = try eng.rt.alloc(eng.n_head * 4);
        eng.d_attn_out = try eng.rt.alloc(eng.n_head * eng.head_dim * 4);
        eng.d_attn_split = try eng.rt.alloc(32 * eng.n_head * (eng.head_dim + 2) * 4);
        const q8_bytes = (eng.n_embd / 32) * 40;
        eng.d_q8_q = try eng.rt.alloc(3 * q8_bytes);
        eng.d_q8_k = @ptrFromInt(@intFromPtr(eng.d_q8_q.?) + q8_bytes);
        eng.d_q8_v = @ptrFromInt(@intFromPtr(eng.d_q8_q.?) + 2 * q8_bytes);
        eng.d_q8_attn_out = try eng.rt.alloc(((eng.n_head * eng.head_dim) / 32) * 40);
        eng.d_attn_gate = try eng.rt.alloc(eng.n_head * eng.head_dim * 4);
        eng.d_attn_proj = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_attn_post = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_ffn_inp = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_router_logits = try eng.rt.alloc(N_EXPERT * 4);
        eng.d_router_done_cnt = try eng.rt.alloc(4);
        try hip.check(eng.rt.hipMemset(eng.d_router_done_cnt, 0, 4));
        eng.d_exp_ids = try eng.rt.alloc(TOP_K * 4);
        eng.d_exp_weights = try eng.rt.alloc(TOP_K * 4);
        eng.d_exp_gate_up = try eng.rt.alloc(TOP_K * 2 * eng.n_ff_exp * 4);
        eng.d_exp_act = try eng.rt.alloc(TOP_K * eng.n_ff_exp * 4);
        eng.d_exp_down = try eng.rt.alloc(TOP_K * eng.n_embd * 4);
        eng.d_ffn_proj = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_ffn_post = try eng.rt.alloc(eng.n_embd * 4);
        eng.d_logits = try eng.rt.alloc(eng.n_vocab_padded * 4);

        var h_stage_ptr: ?*anyopaque = null;
        try hip.check(eng.rt.hipHostMalloc(&h_stage_ptr, @sizeOf(HostStaging), hip.hipHostMallocPortable | hip.hipHostMallocMapped));
        eng.h_stage = @ptrCast(@alignCast(h_stage_ptr.?));
        eng.h_stage.* = .{};

        try eng.captureDecodeGraph();
        return eng;
    }

    pub fn hasAuxSlot(self: *const Engine) bool {
        return self.aux_slot_allocated;
    }

    pub fn initAuxSlot(self: *Engine) !void {
        if (self.aux_slot_allocated) return;
        const kv_dim = self.n_head_kv * self.head_dim;
        const conv_bytes: usize = (2 * kv_dim + 2 * self.n_embd) * 3 * 4;
        var s = &self.kv_slots[1];
        s.full_ctx_cap = 2048;
        s.swa_cap = 1024;
        for (0..MAX_LOGICAL_LAYERS) |slot| {
            const phys = if (slot < self.n_phys) slot else self.core_start + (slot - self.n_phys) % (self.core_end - self.core_start);
            const is_swa = self.is_swa[phys];
            const cap = if (is_swa) s.swa_cap else s.full_ctx_cap;
            const kv_bytes = if (is_swa) @as(usize, cap) * kv_dim * 2 else @as(usize, cap) * (kv_dim / 32) * 18;
            s.k_caches[slot] = try self.rt.alloc(kv_bytes);
            s.v_caches[slot] = try self.rt.alloc(kv_bytes);
            try hip.check(self.rt.hipMemset(s.k_caches[slot], 0, kv_bytes));
            try hip.check(self.rt.hipMemset(s.v_caches[slot], 0, kv_bytes));
            s.conv_hist[slot] = try self.rt.alloc(conv_bytes);
            try hip.check(self.rt.hipMemset(s.conv_hist[slot], 0, conv_bytes));
        }
        self.aux_slot_allocated = true;
    }

    pub fn switchSlot(self: *Engine, slot_idx: u8) !void {
        if (slot_idx >= 2) return error.InvalidSlot;
        if (slot_idx == 1 and !self.aux_slot_allocated) return error.AuxSlotNotAllocated;
        if (slot_idx == self.active_slot) return;

        var cur = &self.kv_slots[self.active_slot];
        cur.k_caches = self.k_caches;
        cur.v_caches = self.v_caches;
        cur.conv_hist = self.conv_hist;
        cur.full_ctx_cap = self.full_ctx_cap;
        cur.swa_cap = self.swa_cap;
        cur.decode_graph = self.decode_graph;
        cur.decode_graph_exec = self.decode_graph_exec;
        cur.decode_graph_sampled = self.decode_graph_sampled;
        cur.decode_graph_exec_sampled = self.decode_graph_exec_sampled;
        cur.verify_graphs = self.verify_graphs;
        cur.verify_graph_execs = self.verify_graph_execs;
        cur.verify_graphs_sampled = self.verify_graphs_sampled;
        cur.verify_graph_execs_sampled = self.verify_graph_execs_sampled;

        const next = &self.kv_slots[slot_idx];
        self.k_caches = next.k_caches;
        self.v_caches = next.v_caches;
        self.conv_hist = next.conv_hist;
        self.full_ctx_cap = next.full_ctx_cap;
        self.swa_cap = next.swa_cap;
        self.decode_graph = next.decode_graph;
        self.decode_graph_exec = next.decode_graph_exec;
        self.decode_graph_sampled = next.decode_graph_sampled;
        self.decode_graph_exec_sampled = next.decode_graph_exec_sampled;
        self.verify_graphs = next.verify_graphs;
        self.verify_graph_execs = next.verify_graph_execs;
        self.verify_graphs_sampled = next.verify_graphs_sampled;
        self.verify_graph_execs_sampled = next.verify_graph_execs_sampled;
        self.active_slot = slot_idx;
    }

    fn uploadTensor(self: *Engine, gf: *const gguf.GgufFile, name: []const u8, out_type: ?*gguf.GgmlType) !?*anyopaque {
        const idx = gf.tensor_map.get(name) orelse return error.MissingTensor;
        const t = gf.tensors[idx];
        if (out_type) |pt| pt.* = t.ggml_type;
        var bytes = gf.tensorData(t);
        if (std.mem.eql(u8, name, "output.weight") and t.ggml_type == .Q6_K) {
            const unpadded_bytes = @as(usize, self.n_vocab_unpadded) * (self.n_embd / 256) * 210;
            if (unpadded_bytes <= bytes.len) bytes = bytes[0..unpadded_bytes];
        }
        const ptr = try self.rt.alloc(bytes.len);
        try self.rt.upload(ptr, bytes);
        return ptr;
    }

    fn uploadPinnedMappedTensor(self: *Engine, gf: *const gguf.GgufFile, name: []const u8) !?*anyopaque {
        const idx = gf.tensor_map.get(name) orelse return error.MissingTensor;
        const t = gf.tensors[idx];
        var bytes = gf.tensorData(t);
        if (std.mem.eql(u8, name, "output.weight") and t.ggml_type == .Q6_K) {
            const unpadded_bytes = @as(usize, self.n_vocab_unpadded) * (self.n_embd / 256) * 210;
            if (unpadded_bytes <= bytes.len) bytes = bytes[0..unpadded_bytes];
        }
        var host_ptr: ?*anyopaque = null;
        try hip.check(self.rt.hipHostMalloc(&host_ptr, bytes.len, hip.hipHostMallocPortable | hip.hipHostMallocMapped));
        @memcpy(@as([*]u8, @ptrCast(host_ptr.?))[0..bytes.len], bytes);
        var dev_ptr: ?*anyopaque = null;
        try hip.check(self.rt.hipHostGetDevicePointer(&dev_ptr, host_ptr, 0));
        return dev_ptr;
    }

    fn uploadTensorBf16(self: *Engine, gf: *const gguf.GgufFile, name: []const u8, out_type: ?*gguf.GgmlType) !?*anyopaque {
        const idx = gf.tensor_map.get(name) orelse return error.MissingTensor;
        const t = gf.tensors[idx];
        if (out_type) |pt| pt.* = t.ggml_type;
        var bytes = gf.tensorData(t);
        if (std.mem.eql(u8, name, "output.weight") and t.ggml_type == .Q6_K) {
            const unpadded_bytes = @as(usize, self.n_vocab_unpadded) * (self.n_embd / 256) * 210;
            if (unpadded_bytes <= bytes.len) bytes = bytes[0..unpadded_bytes];
        }
        if (t.ggml_type != .F32) {
            const ptr = try self.rt.alloc(bytes.len);
            try self.rt.upload(ptr, bytes);
            return ptr;
        }
        const n = bytes.len / 4;
        const src: [*]const u32 = @ptrCast(@alignCast(bytes.ptr));
        const tmp = try self.alloc.alloc(u16, n);
        defer self.alloc.free(tmp);
        for (0..n) |i| {
            const u = src[i];
            const rounded = u + 0x7FFF + ((u >> 16) & 1);
            tmp[i] = @truncate(rounded >> 16);
        }
        const out_bytes = std.mem.sliceAsBytes(tmp);
        const ptr = try self.rt.alloc(out_bytes.len);
        try self.rt.upload(ptr, out_bytes);
        return ptr;
    }

    fn uploadTensorSoA(self: *Engine, gf: *const gguf.GgufFile, name: []const u8, out_type: ?*gguf.GgmlType) !?*anyopaque {
        const idx = gf.tensor_map.get(name) orelse return error.MissingTensor;
        const t = gf.tensors[idx];
        if (out_type) |pt| pt.* = t.ggml_type;
        var bytes = gf.tensorData(t);
        if (std.mem.eql(u8, name, "output.weight") and t.ggml_type == .Q6_K) {
            const unpadded_bytes = @as(usize, self.n_vocab_unpadded) * (self.n_embd / 256) * 210;
            if (unpadded_bytes <= bytes.len) bytes = bytes[0..unpadded_bytes];
        }
        const q_m: ?[2]usize = switch (t.ggml_type) {
            .IQ3_XXS => .{ 96, 2 },
            .IQ4_NL => .{ 16, 2 },
            .Q5_0 => .{ 16, 6 },
            .IQ3_S => .{ 96, 14 },
            .Q4_K => .{ 128, 16 },
            .Q6_K => .{ 208, 2 },
            else => null,
        };
        if (q_m == null) {
            const ptr = try self.rt.alloc(bytes.len);
            try self.rt.upload(ptr, bytes);
            return ptr;
        }
        const qb = q_m.?[0];
        const mb = q_m.?[1];
        const bsize = qb + mb;
        const n_blk = bytes.len / bsize;
        const tmp = try self.alloc.alloc(u8, bytes.len);
        defer self.alloc.free(tmp);
        const q_plane = tmp[0 .. n_blk * qb];
        const m_plane = tmp[n_blk * qb ..];
        for (0..n_blk) |b| {
            const src = bytes[b * bsize ..][0..bsize];
            const qd = q_plane[b * qb ..][0..qb];
            const md = m_plane[b * mb ..][0..mb];
            switch (t.ggml_type) {
                .IQ3_XXS => {
                    @memcpy(md, src[0..2]);
                    @memcpy(qd, src[2..98]);
                },
                .IQ4_NL => {
                    @memcpy(md, src[0..2]);
                    @memcpy(qd, src[2..18]);
                },
                .Q5_0 => {
                    @memcpy(md, src[0..6]);
                    @memcpy(qd, src[6..22]);
                },
                .IQ3_S => {
                    @memcpy(md[0..2], src[0..2]);
                    @memcpy(qd[0..64], src[2..66]);
                    @memcpy(md[2..10], src[66..74]);
                    @memcpy(qd[64..96], src[74..106]);
                    @memcpy(md[10..14], src[106..110]);
                },
                .Q4_K => {
                    @memcpy(md, src[0..16]);
                    @memcpy(qd, src[16..144]);
                },
                .Q6_K => {
                    @memcpy(qd, src[0..208]);
                    @memcpy(md, src[208..210]);
                },
                else => unreachable,
            }
        }
        const ptr = try self.rt.alloc(bytes.len);
        try self.rt.upload(ptr, tmp);
        return ptr;
    }

    fn uploadWeights(self: *Engine, gf: *const gguf.GgufFile) !void {
        self.tok_embd = try self.uploadPinnedMappedTensor(gf, "token_embd.weight");
        self.tok_norm = try self.uploadTensor(gf, "token_embd_norm.weight", null);
        self.output = try self.uploadTensorSoA(gf, "output.weight", &self.output_type);
        self.output_norm = try self.uploadTensor(gf, "output_norm.weight", null);
        self.output_res_query = try self.uploadTensor(gf, "output_res_query.weight", null);

        var buf: [128]u8 = undefined;
        for (0..self.n_phys) |i| {
            var lw = &self.layers[i];
            lw.wq = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{i}), &lw.wq_type);
            lw.wk = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{i}), &lw.wk_type);
            lw.wv = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{i}), &lw.wv_type);
            lw.wo = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{i}), &lw.wo_type);
            lw.wqkv_gate = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_gate.weight", .{i}), &lw.wqkv_gate_type);
            lw.attn_q_clip = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q_clip.weight", .{i}), null);
            lw.attn_sink_proj = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_sink_proj.weight", .{i}), &lw.attn_sink_proj_type);
            lw.attn_rel = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_rel.weight", .{i}), &lw.attn_rel_type);
            lw.attn_rel_bias = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_rel_bias.weight", .{i}), null);
            lw.attn_rel_clip = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_rel_clip.weight", .{i}), null);
            lw.attn_k_conv = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_conv.weight", .{i}), null);
            lw.attn_v_conv = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v_conv.weight", .{i}), null);
            lw.attn_post_conv = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_post_conv.weight", .{i}), null);
            lw.ffn_post_conv = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_post_conv.weight", .{i}), null);

            if (self.is_swa[i]) {
                lw.attn_norm = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{i}), null);
            } else {
                lw.attn_q_inp_norm = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_q_inp_norm.weight", .{i}), null);
                lw.attn_k_inp_norm = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_inp_norm.weight", .{i}), null);
                lw.attn_v_inp_norm = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v_inp_norm.weight", .{i}), null);
                lw.attn_k_conv_proj = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_k_conv_proj.weight", .{i}), &lw.attn_k_conv_proj_type);
                lw.attn_v_conv_proj = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_v_conv_proj.weight", .{i}), &lw.attn_v_conv_proj_type);
            }
            if (i > 0) {
                lw.attn_res_query = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.attn_res_query.weight", .{i}), null);
            }
            lw.ffn_res_query = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_res_query.weight", .{i}), null);
            lw.ffn_norm = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_norm.weight", .{i}), null);
            lw.ffn_gate_inp = try self.uploadTensorBf16(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate_inp.weight", .{i}), null);
            lw.ffn_exp_probs_b = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.exp_probs_b.bias", .{i}), null);
            lw.ffn_gate_up_exps = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate_up_exps.weight", .{i}), &lw.ffn_gate_up_type);
            lw.ffn_down_exps = try self.uploadTensorSoA(gf, try std.fmt.bufPrint(&buf, "blk.{d}.ffn_down_exps.weight", .{i}), &lw.ffn_down_type);

            if (i >= self.core_start and i < self.core_end) {
                var lp = &self.loop_layers[i - self.core_start];
                lp.msg_query = try self.uploadTensor(gf, try std.fmt.bufPrint(&buf, "blk.{d}.loop_msg_query.weight", .{i}), null);
                const ctrl_names = [4][]const u8{ "q", "k", "v", "ffn" };
                for (0..4) |c| {
                    lp.ctrl_down[c] = try self.uploadTensorBf16(gf, try std.fmt.bufPrint(&buf, "blk.{d}.loop_{s}_ctrl_down.weight", .{ i, ctrl_names[c] }), &lp.ctrl_down_type[c]);
                    lp.ctrl_gain[c] = try self.uploadTensorBf16(gf, try std.fmt.bufPrint(&buf, "blk.{d}.loop_{s}_ctrl_gain.weight", .{ i, ctrl_names[c] }), &lp.ctrl_gain_type[c]);
                    lp.ctrl_forget[c] = try self.uploadTensorBf16(gf, try std.fmt.bufPrint(&buf, "blk.{d}.loop_{s}_ctrl_forget.weight", .{ i, ctrl_names[c] }), &lp.ctrl_forget_type[c]);
                }
            }
        }
    }

    pub fn launchGemv(self: *Engine, w: ?*anyopaque, wtype: gguf.GgmlType, x: ?*anyopaque, y: ?*anyopaque, out_dim: u32, in_dim: u32) !void {
        const func = try self.k.gemvForType(wtype);
        var w_arg = w;
        var x_arg = x;
        var y_arg = y;
        var o_arg = out_dim;
        var i_arg = in_dim;
        var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
        const rows_per_wg: u32 = if (wtype == .Q4_K or wtype == .Q6_K or wtype == .Q8_0) 32 else 4;
        const block_x: u32 = if (wtype == .F32) 64 else 256;
        const gx = (out_dim + rows_per_wg - 1) / rows_per_wg;
        try self.rt.launch(func, gx, 1, 1, block_x, 1, 1, 0, self.stream, &args);
    }

    pub fn launchRmsNorm(self: *Engine, x: ?*anyopaque, w: ?*anyopaque, y: ?*anyopaque, n_rows: u32, dim: u32) !void {
        var x_arg = x;
        var w_arg = w;
        var y_arg = y;
        var d_arg = dim;
        var eps_arg = self.rms_eps;
        var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&w_arg), @ptrCast(&y_arg), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
        try self.rt.launch(self.k.rmsnorm_f32, n_rows, 1, 1, 256, 1, 1, 0, self.stream, &args);
    }

    fn launchMix(self: *Engine, blocks: []const ?*anyopaque, cur: ?*anyopaque, query: ?*anyopaque, out: ?*anyopaque, n_queries: u32) !void {
        var c_arg = cur;
        var b0: ?*anyopaque = if (blocks.len > 0) blocks[0] else null;
        var b1: ?*anyopaque = if (blocks.len > 1) blocks[1] else null;
        var b2: ?*anyopaque = if (blocks.len > 2) blocks[2] else null;
        var b3: ?*anyopaque = if (blocks.len > 3) blocks[3] else null;
        var nb_arg: u32 = @intCast(blocks.len);
        var q_arg = query;
        var o_arg = out;
        var d_arg = self.n_embd;
        var eps_arg = self.rms_eps;
        var args = [_]?*anyopaque{
            @ptrCast(&c_arg), @ptrCast(&b0),     @ptrCast(&b1),  @ptrCast(&b2),  @ptrCast(&b3),
            @ptrCast(&nb_arg), @ptrCast(&q_arg), @ptrCast(&o_arg), @ptrCast(&d_arg), @ptrCast(&eps_arg),
        };
        try self.rt.launch(self.k.mix_attn_fused_f32, n_queries, 1, 1, 256, 1, 1, 0, self.stream, &args);
    }

    fn launchMixRmsNorm(self: *Engine, blocks: []const ?*anyopaque, cur: ?*anyopaque, query: ?*anyopaque, nw0: ?*anyopaque, nw1: ?*anyopaque, nw2: ?*anyopaque, out: ?*anyopaque, out_q8: ?*anyopaque, n_queries: u32) !void {
        var c_arg = cur;
        var b0: ?*anyopaque = if (blocks.len > 0) blocks[0] else null;
        var b1: ?*anyopaque = if (blocks.len > 1) blocks[1] else null;
        var b2: ?*anyopaque = if (blocks.len > 2) blocks[2] else null;
        var b3: ?*anyopaque = if (blocks.len > 3) blocks[3] else null;
        var nb_arg: u32 = @intCast(blocks.len);
        var q_arg = query;
        var nw0_a = nw0;
        var nw1_a = nw1;
        var nw2_a = nw2;
        var o_arg = out;
        var oq_arg = out_q8;
        var d_arg = self.n_embd;
        var eps_arg = self.rms_eps;
        var args = [_]?*anyopaque{
            @ptrCast(&c_arg), @ptrCast(&b0), @ptrCast(&b1), @ptrCast(&b2), @ptrCast(&b3),
            @ptrCast(&nb_arg), @ptrCast(&q_arg), @ptrCast(&nw0_a), @ptrCast(&nw1_a), @ptrCast(&nw2_a),
            @ptrCast(&o_arg), @ptrCast(&oq_arg), @ptrCast(&d_arg), @ptrCast(&eps_arg),
        };
        try self.rt.launch(self.k.mix_attn_rmsnorm_f32, n_queries, 1, 1, 256, 1, 1, 0, self.stream, &args);
    }

    fn launchControl(self: *Engine, cur: ?*anyopaque, msg: ?*anyopaque, lp: *const LoopWeights, ctrl: usize, out: ?*anyopaque) !void {
        const dim = self.n_embd;
        // Fused rmsnorm(cur) + rmsnorm(msg) + ctrl_down (64 x 4608) -> d_ctrl_gate[64]
        {
            var w_arg = lp.ctrl_down[ctrl];
            var c_arg = cur;
            var m_arg = msg;
            var g_arg = self.d_ctrl_gate;
            var d_arg = dim;
            var eps_arg = self.rms_eps;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&g_arg), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
            try self.rt.launch(self.k.ctrl_down_norm_f32, self.loop_rank, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        // Fused ctrl_gain + ctrl_forget + loop_control_f32 -> out
        {
            var wg_arg = lp.ctrl_gain[ctrl];
            var wf_arg = lp.ctrl_forget[ctrl];
            var g_arg = self.d_ctrl_gate;
            var c_arg = cur;
            var m_arg = msg;
            var o_arg = out;
            var d_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&wg_arg), @ptrCast(&wf_arg), @ptrCast(&g_arg), @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try self.rt.launch(self.k.loop_control_apply_f32, (dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
    }

    fn launchShortConv(self: *Engine, cur: ?*anyopaque, weight: ?*anyopaque, dyn: ?*anyopaque, hist: ?*anyopaque, res_add: ?*anyopaque, out: ?*anyopaque, n_channels: u32, n_heads: u32) !void {
        var c_arg = cur;
        var w_arg = weight;
        var d_arg = dyn;
        var h_arg = hist;
        var r_arg = res_add;
        var o_arg = out;
        var nc_arg = n_channels;
        var nh_arg = n_heads;
        var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&w_arg), @ptrCast(&d_arg), @ptrCast(&h_arg), @ptrCast(&r_arg), @ptrCast(&o_arg), @ptrCast(&nc_arg), @ptrCast(&nh_arg) };
        try self.rt.launch(self.k.shortconv_decode_f32, (n_channels + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
    }

    fn buildLayer(
        self: *Engine,
        slot: usize,
        ip: usize,
        blocks: *std.ArrayList(?*anyopaque),
        d_msg: ?*anyopaque,
        lp: ?*const LoopWeights,
        in_cur: ?*anyopaque,
        out_cur: ?*anyopaque,
    ) !void {
        const lw = &self.layers[ip];
        const swa = self.is_swa[ip];
        const dim = self.n_embd;
        const kv_dim = self.n_head_kv * self.head_dim; // 1024
        const q_dim = self.n_head * self.head_dim; // 3072

        var inp_q: ?*anyopaque = in_cur;
        var inp_k: ?*anyopaque = in_cur;
        var inp_v: ?*anyopaque = in_cur;

        const r_dim = self.n_head * self.n_rel;
        const did_qkvr = (lw.wq_type == .Q4_K and lw.wk_type == .Q4_K and lw.wv_type == .Q4_K and lw.attn_rel_type == .Q4_K);
        const q8_q: ?*anyopaque = self.d_q8_q;
        var q8_k: ?*anyopaque = self.d_q8_k;
        var q8_v: ?*anyopaque = self.d_q8_v;

        if (lw.attn_res_query != null and lp == null) {
            // Fused attn_res_query mix + attn_norm (+ Q8_1)!
            if (swa) {
                try self.launchMixRmsNorm(blocks.items, in_cur, lw.attn_res_query.?, lw.attn_norm, null, null, self.d_inp_q, self.d_q8_q, 1);
                inp_q = self.d_inp_q;
                inp_k = self.d_inp_q;
                inp_v = self.d_inp_q;
                q8_k = self.d_q8_q;
                q8_v = self.d_q8_q;
            } else {
                try self.launchMixRmsNorm(blocks.items, in_cur, lw.attn_res_query.?, lw.attn_q_inp_norm, lw.attn_k_inp_norm, lw.attn_v_inp_norm, self.d_inp_q, self.d_q8_q, 3);
                inp_q = self.d_inp_q;
                inp_k = self.d_inp_k;
                inp_v = self.d_inp_v;
            }
        } else {
            if (lw.attn_res_query) |arq| {
                const nq: u32 = if (swa) 1 else 3;
                try self.launchMix(blocks.items, in_cur, arq, self.d_mixed, nq);
                inp_q = self.d_mixed;
                if (swa) {
                    inp_k = self.d_mixed;
                    inp_v = self.d_mixed;
                } else {
                    inp_k = @ptrFromInt(@intFromPtr(self.d_mixed.?) + dim * 4);
                    inp_v = @ptrFromInt(@intFromPtr(self.d_mixed.?) + 2 * dim * 4);
                }
            }

            if (lp) |loop_w| {
                {
                    var w0 = loop_w.ctrl_down[0]; var w1 = loop_w.ctrl_down[1]; var w2 = loop_w.ctrl_down[2];
                    var c0 = inp_q; var c1 = inp_k; var c2 = inp_v;
                    var m_a = d_msg; var g_a = self.d_ctrl_gate;
                    var d_a = dim; var e_a = self.rms_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&w0), @ptrCast(&w1), @ptrCast(&w2), @ptrCast(&c0), @ptrCast(&c1), @ptrCast(&c2), @ptrCast(&m_a), @ptrCast(&g_a), @ptrCast(&d_a), @ptrCast(&e_a) };
                    try self.rt.launch(self.k.ctrl_down_norm3_f32, self.loop_rank, 3, 1, 256, 1, 1, 0, self.stream, &args);
                }
                {
                    var wg0 = loop_w.ctrl_gain[0]; var wg1 = loop_w.ctrl_gain[1]; var wg2 = loop_w.ctrl_gain[2];
                    var wf0 = loop_w.ctrl_forget[0]; var wf1 = loop_w.ctrl_forget[1]; var wf2 = loop_w.ctrl_forget[2];
                    var g_a = self.d_ctrl_gate;
                    var c0 = inp_q; var c1 = inp_k; var c2 = inp_v;
                    var m_a = d_msg;
                    var o0 = self.d_inp_q; var o1 = self.d_inp_k; var o2 = self.d_inp_v;
                    var d_a = dim;
                    var args = [_]?*anyopaque{ @ptrCast(&wg0), @ptrCast(&wg1), @ptrCast(&wg2), @ptrCast(&wf0), @ptrCast(&wf1), @ptrCast(&wf2), @ptrCast(&g_a), @ptrCast(&c0), @ptrCast(&c1), @ptrCast(&c2), @ptrCast(&m_a), @ptrCast(&o0), @ptrCast(&o1), @ptrCast(&o2), @ptrCast(&d_a) };
                    try self.rt.launch(self.k.loop_control_apply3_f32, (dim + 31) / 32, 3, 1, 256, 1, 1, 0, self.stream, &args);
                }
                inp_q = self.d_inp_q;
                inp_k = self.d_inp_k;
                inp_v = self.d_inp_v;
            }

            if (swa) {
                if (lp != null) {
                    var x0 = inp_q; var w0 = lw.attn_norm; var y0 = self.d_inp_q; var yq0 = self.d_q8_q;
                    var x1 = inp_k; var w1 = lw.attn_norm; var y1 = self.d_inp_k; var yq1 = self.d_q8_k;
                    var x2 = inp_v; var w2 = lw.attn_norm; var y2 = self.d_inp_v; var yq2 = self.d_q8_v;
                    var d_arg = dim; var eps_arg = self.rms_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&x0), @ptrCast(&w0), @ptrCast(&y0), @ptrCast(&yq0), @ptrCast(&x1), @ptrCast(&w1), @ptrCast(&y1), @ptrCast(&yq1), @ptrCast(&x2), @ptrCast(&w2), @ptrCast(&y2), @ptrCast(&yq2), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
                    try self.rt.launch(self.k.rmsnorm3_q8_1_f32, 3, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    inp_q = self.d_inp_q;
                    inp_k = self.d_inp_k;
                    inp_v = self.d_inp_v;
                } else {
                    var x_arg = inp_q; var w_arg = lw.attn_norm; var y_arg = self.d_inp_q; var yq_arg = self.d_q8_q;
                    var d_arg = dim; var eps_arg = self.rms_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&w_arg), @ptrCast(&y_arg), @ptrCast(&yq_arg), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
                    try self.rt.launch(self.k.rmsnorm_q8_1_f32, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    inp_q = self.d_inp_q;
                    inp_k = self.d_inp_q;
                    inp_v = self.d_inp_q;
                    q8_k = self.d_q8_q;
                    q8_v = self.d_q8_q;
                }
            } else {
                var x0 = inp_q; var w0 = lw.attn_q_inp_norm; var y0 = self.d_inp_q; var yq0 = self.d_q8_q;
                var x1 = inp_k; var w1 = lw.attn_k_inp_norm; var y1 = self.d_inp_k; var yq1 = self.d_q8_k;
                var x2 = inp_v; var w2 = lw.attn_v_inp_norm; var y2 = self.d_inp_v; var yq2 = self.d_q8_v;
                var d_arg = dim; var eps_arg = self.rms_eps;
                var args = [_]?*anyopaque{ @ptrCast(&x0), @ptrCast(&w0), @ptrCast(&y0), @ptrCast(&yq0), @ptrCast(&x1), @ptrCast(&w1), @ptrCast(&y1), @ptrCast(&yq1), @ptrCast(&x2), @ptrCast(&w2), @ptrCast(&y2), @ptrCast(&yq2), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
                try self.rt.launch(self.k.rmsnorm3_q8_1_f32, 3, 1, 1, 256, 1, 1, 0, self.stream, &args);
                inp_q = self.d_inp_q;
                inp_k = self.d_inp_k;
                inp_v = self.d_inp_v;
            }
        }

        // Q, K, V, R projections (horizontal Q4_K + Q8_1 sudot4 fusion when all 4 are Q4_K)
        if (did_qkvr) {
            var wq_a = lw.wq; var wk_a = lw.wk; var wv_a = lw.wv; var wr_a = lw.attn_rel;
            var xq_a = q8_q; var xk_a = q8_k; var xv_a = q8_v;
            var yq_a = self.d_q; var yk_a = self.d_k; var yv_a = self.d_v; var yr_a = self.d_r;
            var qd_a = q_dim; var kvd_a = kv_dim; var rd_a = r_dim; var id_a = dim;
            var args = [_]?*anyopaque{
                @ptrCast(&wq_a), @ptrCast(&wk_a), @ptrCast(&wv_a), @ptrCast(&wr_a),
                @ptrCast(&xq_a), @ptrCast(&xk_a), @ptrCast(&xv_a),
                @ptrCast(&yq_a), @ptrCast(&yk_a), @ptrCast(&yv_a), @ptrCast(&yr_a),
                @ptrCast(&qd_a), @ptrCast(&kvd_a), @ptrCast(&rd_a), @ptrCast(&id_a),
            };
            const tot_rows = q_dim + 2 * kv_dim + r_dim;
            try self.rt.launch(self.k.gemv_q4_k_qkvr_q8_1, (tot_rows + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            try self.launchGemv(lw.wq, lw.wq_type, inp_q, self.d_q, q_dim, dim);
            try self.launchGemv(lw.wk, lw.wk_type, inp_k, self.d_k, kv_dim, dim);
            try self.launchGemv(lw.wv, lw.wv_type, inp_v, self.d_v, kv_dim, dim);
        }
        if (!swa) {
            try self.launchGemv(lw.attn_k_conv_proj, lw.attn_k_conv_proj_type, inp_k, self.d_k_dyn, 4 * self.n_head_kv, dim);
            try self.launchGemv(lw.attn_v_conv_proj, lw.attn_v_conv_proj_type, inp_v, self.d_v_dyn, 4 * self.n_head_kv, dim);
        }

        const hist_k = self.conv_hist[slot];
        const hist_v: ?*anyopaque = @ptrFromInt(@intFromPtr(hist_k.?) + kv_dim * 3 * 4);
        const hist_ao: ?*anyopaque = @ptrFromInt(@intFromPtr(hist_k.?) + 2 * kv_dim * 3 * 4);
        const hist_fo: ?*anyopaque = @ptrFromInt(@intFromPtr(hist_k.?) + (2 * kv_dim + dim) * 3 * 4);

        {
            var ck_arg = self.d_k; var wk_arg = lw.attn_k_conv; var dk_arg: ?*anyopaque = if (swa) null else self.d_k_dyn; var hk_arg = hist_k; var ok_arg = self.d_k_conv;
            var cv_arg = self.d_v; var wv_arg = lw.attn_v_conv; var dv_arg: ?*anyopaque = if (swa) null else self.d_v_dyn; var hv_arg = hist_v; var ov_arg = self.d_v_conv;
            var kv_arg = kv_dim; var nh_arg = self.n_head_kv;
            var args = [_]?*anyopaque{ @ptrCast(&ck_arg), @ptrCast(&wk_arg), @ptrCast(&dk_arg), @ptrCast(&hk_arg), @ptrCast(&ok_arg), @ptrCast(&cv_arg), @ptrCast(&wv_arg), @ptrCast(&dv_arg), @ptrCast(&hv_arg), @ptrCast(&ov_arg), @ptrCast(&kv_arg), @ptrCast(&nh_arg) };
            try self.rt.launch(self.k.shortconv_kv_decode_f32, 2 * ((kv_dim + 255) / 256), 1, 1, 256, 1, 1, 0, self.stream, &args);
        }

        if (!did_qkvr) {
            try self.launchGemv(lw.attn_rel, lw.attn_rel_type, inp_q, self.d_r, r_dim, dim);
        }
        const did_gate_sink = (lw.wqkv_gate_type == .Q8_0 and lw.attn_sink_proj_type == .Q8_0);
        if (did_gate_sink) {
            var wg_a = lw.wqkv_gate; var ws_a = lw.attn_sink_proj;
            var x_a = self.d_inp_q; var yg_a = self.d_attn_gate; var ys_a = self.d_sinks;
            var gd_a = q_dim; var sd_a = self.n_head; var id_a = dim;
            var args = [_]?*anyopaque{ @ptrCast(&wg_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&yg_a), @ptrCast(&ys_a), @ptrCast(&gd_a), @ptrCast(&sd_a), @ptrCast(&id_a) };
            try self.rt.launch(self.k.gemv_q8_0_gate_sink, (q_dim + self.n_head + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            try self.launchGemv(lw.attn_sink_proj, lw.attn_sink_proj_type, inp_q, self.d_sinks, self.n_head, dim);
        }

        // Fused Clip Q, K, R (with tau_ptr for full-attn), RMSNorm V, and FP16 KV store (when SWA)
        const cap: u32 = if (swa) self.swa_cap else self.full_ctx_cap;
        const tau_ptr: ?*anyopaque = if (swa) null else self.d_tau;
        {
            var q_arg = self.d_q;
            var qc_arg = lw.attn_q_clip;
            var k_arg = self.d_k_conv;
            var v_arg = self.d_v_conv;
            var r_arg = self.d_r;
            var rc_arg = lw.attn_rel_clip;
            var tp_arg = tau_ptr;
            var kc_arg: ?*anyopaque = if (swa) self.k_caches[slot] else null;
            var vc_arg: ?*anyopaque = if (swa) self.v_caches[slot] else null;
            var p_arg = self.d_pos;
            var c_arg = cap;
            var nh_arg = self.n_head;
            var nhkv_arg = self.n_head_kv;
            var hd_arg = self.head_dim;
            var nr_arg = self.n_rel;
            var qkc_arg = self.qk_clip;
            var rc_thr_arg = self.rel_clip;
            var eps_arg = self.rms_eps;
            var args = [_]?*anyopaque{
                @ptrCast(&q_arg), @ptrCast(&qc_arg), @ptrCast(&k_arg), @ptrCast(&v_arg),
                @ptrCast(&r_arg), @ptrCast(&rc_arg), @ptrCast(&tp_arg),
                @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&p_arg), @ptrCast(&c_arg),
                @ptrCast(&nh_arg), @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&nr_arg),
                @ptrCast(&qkc_arg), @ptrCast(&rc_thr_arg), @ptrCast(&eps_arg),
            };
            try self.rt.launch(self.k.qkv_r_post_f32, 2 * self.n_head + 2 * self.n_head_kv, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }

        if (!swa) {
            if (self.kv_q4rot) {
                var q_arg = self.d_q;
                var nq_arg = self.n_head;
                var q_args = [_]?*anyopaque{ @ptrCast(&q_arg), @ptrCast(&nq_arg) };
                try self.rt.launch(self.k.fwht128_f32, (self.n_head + 1) / 2, 1, 1, 64, 1, 1, 0, self.stream, &q_args);
                var k_rot = self.d_k_conv;
                var nk_arg = self.n_head_kv;
                var k_args = [_]?*anyopaque{ @ptrCast(&k_rot), @ptrCast(&nk_arg) };
                try self.rt.launch(self.k.fwht128_f32, (self.n_head_kv + 1) / 2, 1, 1, 64, 1, 1, 0, self.stream, &k_args);
            }
            var k_arg = self.d_k_conv;
            var v_arg = self.d_v_conv;
            var kc_arg = self.k_caches[slot];
            var vc_arg = self.v_caches[slot];
            var p_arg = self.d_pos;
            var c_arg = cap;
            var kvd_arg = kv_dim;
            var args = [_]?*anyopaque{ @ptrCast(&k_arg), @ptrCast(&v_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&p_arg), @ptrCast(&c_arg), @ptrCast(&kvd_arg) };
            try self.rt.launch(self.k.kv_store_q4_0, kv_dim / 32, 1, 1, 32, 1, 1, 0, self.stream, &args);
        }

        // GQA-Grouped Split-KV FlashDecoding + Fused Combine (with sigmoid gate when did_gate_sink)
        {
            const n_splits: u32 = if (swa) self.swa_n_splits else 16;
            var q_arg = self.d_q;
            var kc_arg = self.k_caches[slot];
            var vc_arg = self.v_caches[slot];
            var r_arg = self.d_r;
            var rb_arg = lw.attn_rel_bias;
            var sp_arg = self.d_attn_split;
            var p_arg = self.d_pos;
            var nh_arg = self.n_head;
            var nhkv_arg = self.n_head_kv;
            var hd_arg = self.head_dim;
            var c_arg = cap;
            var w_arg: u32 = if (swa) self.n_swa else self.full_ctx_cap;
            var nr_arg = self.n_rel;
            var ne_arg: u32 = if (swa) self.n_swa else self.n_rel_extent;
            var sc_arg: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
            var ns_arg = n_splits;
            var args = [_]?*anyopaque{
                @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                @ptrCast(&rb_arg),  @ptrCast(&sp_arg), @ptrCast(&p_arg),
                @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg), @ptrCast(&ns_arg),
            };
            const split_func = if (swa) self.k.attn_rel_split_f32 else self.k.attn_rel_split_q4_0;
            try self.rt.launch(split_func, self.n_head_kv, n_splits, 1, 64, 1, 1, 0, self.stream, &args);

            const use_q8_wo = (did_gate_sink and lw.wo_type == .Q4_K);
            var c_sp = self.d_attn_split;
            var c_sk = self.d_sinks;
            var c_gt: ?*anyopaque = if (did_gate_sink) self.d_attn_gate else null;
            var c_out = self.d_attn_out;
            var c_oq8: ?*anyopaque = if (use_q8_wo) self.d_q8_attn_out else null;
            var c_nh = self.n_head;
            var c_hd = self.head_dim;
            var c_ns = n_splits;
            var c_args = [_]?*anyopaque{
                @ptrCast(&c_sp), @ptrCast(&c_sk), @ptrCast(&c_gt), @ptrCast(&c_out), @ptrCast(&c_oq8),
                @ptrCast(&c_nh), @ptrCast(&c_hd), @ptrCast(&c_ns),
            };
            try self.rt.launch(self.k.attn_rel_combine_f32, self.n_head, 1, 1, 64, 1, 1, 0, self.stream, &c_args);
        }

        // Gate (if not already fused) + WO + Post-Conv
        if (!did_gate_sink) {
            try self.launchGemv(lw.wqkv_gate, lw.wqkv_gate_type, self.d_inp_q, self.d_attn_gate, q_dim, dim);
            var a_arg = self.d_attn_out;
            var g_arg = self.d_attn_gate;
            var n_arg = q_dim;
            var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&g_arg), @ptrCast(&n_arg) };
            try self.rt.launch(self.k.vec_mul_sigmoid_f32, (q_dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        if (did_gate_sink and lw.wo_type == .Q4_K) {
            var w_arg = lw.wo;
            var x_arg = self.d_q8_attn_out;
            var y_arg = self.d_attn_proj;
            var o_arg = dim;
            var i_arg = q_dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try self.rt.launch(self.k.gemv_q4_k_q8_1_sudot4, (dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            try self.launchGemv(lw.wo, lw.wo_type, self.d_attn_out, self.d_attn_proj, dim, q_dim);
        }

        // Residual stream or push block (fuse residual add into shortconv_decode_f32!)
        // Write directly into d_ffn_inp so in_cur is preserved as residual and no D2D copy is needed.
        if (ip % self.attn_res_block_size == 0) {
            const pass_idx: usize = if (slot < self.n_phys) 0 else 1 + (slot - self.n_phys) / (self.core_end - self.core_start);
            const b_slot: usize = if (ip == 12) (if (pass_idx % 2 == 0) 2 else 3) else blocks.items.len;
            try self.launchRmsNorm(in_cur, null, self.d_normed_blocks[b_slot], 1, dim);
            try blocks.append(self.alloc, self.d_normed_blocks[b_slot]);
            try self.launchShortConv(self.d_attn_proj, lw.attn_post_conv, null, hist_ao, null, self.d_ffn_inp, dim, 1);
        } else {
            try self.launchShortConv(self.d_attn_proj, lw.attn_post_conv, null, hist_ao, in_cur, self.d_ffn_inp, dim, 1);
        }

        // MoE mix + control + norm (read d_ffn_inp, write scratch to d_cur; d_ffn_inp stays intact for residual)
        if (lp) |loop_w| {
            try self.launchMix(blocks.items, self.d_ffn_inp, lw.ffn_res_query, self.d_cur, 1);
            const m3: ?*anyopaque = @ptrFromInt(@intFromPtr(d_msg.?) + 3 * dim * 4);
            try self.launchControl(self.d_cur, m3, loop_w, 3, self.d_cur);
            try self.launchRmsNorm(self.d_cur, lw.ffn_norm, self.d_cur, 1, dim);
        } else {
            try self.launchMixRmsNorm(blocks.items, self.d_ffn_inp, lw.ffn_res_query, lw.ffn_norm, null, null, self.d_cur, null, 1);
        }

        // MoE Router + Top-8 (32-WG float4 + atomic-counter last-WG top-8)
        {
            var w_arg = lw.ffn_gate_inp;
            var x_arg = self.d_cur;
            var b_arg = lw.ffn_exp_probs_b;
            var l_arg = self.d_router_logits;
            var id_arg = self.d_exp_ids;
            var ew_arg = self.d_exp_weights;
            var dc_arg = self.d_router_done_cnt;
            var o_arg: u32 = N_EXPERT;
            var i_arg = dim;
            var sc_arg = self.expert_weights_scale;
            var args = [_]?*anyopaque{
                @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&b_arg), @ptrCast(&l_arg),
                @ptrCast(&id_arg), @ptrCast(&ew_arg), @ptrCast(&dc_arg),
                @ptrCast(&o_arg), @ptrCast(&i_arg), @ptrCast(&sc_arg),
            };
            try self.rt.launch(self.k.moe_router_fused32_f32, 32, 1, 1, 64, 1, 1, 0, self.stream, &args);
        }

        // MoE Gate+Up (2*1152 = 2304) -> 32 rows per block (8 lanes/row)
        {
            const ffn_gu_func = if (lw.ffn_gate_up_type == .IQ3_S) self.k.moe_gemv_iq3_s else self.k.moe_gemv_iq3_xxs;
            var w_arg = lw.ffn_gate_up_exps;
            var x_arg = self.d_cur;
            var id_arg = self.d_exp_ids;
            var y_arg = self.d_exp_gate_up;
            var o_arg: u32 = 2 * self.n_ff_exp;
            var i_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&id_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try self.rt.launch(ffn_gu_func, (o_arg + 31) / 32, TOP_K, 1, 256, 1, 1, 0, self.stream, &args);
        }

        // Situ activation
        {
            var gu_arg = self.d_exp_gate_up;
            var o_arg = self.d_exp_act;
            var ffn_arg = self.n_ff_exp;
            var b_arg = self.situ_beta;
            var lb_arg = self.situ_linear_beta;
            var args = [_]?*anyopaque{ @ptrCast(&gu_arg), @ptrCast(&o_arg), @ptrCast(&ffn_arg), @ptrCast(&b_arg), @ptrCast(&lb_arg) };
            try self.rt.launch(self.k.situ_mul_f32, (self.n_ff_exp + 255) / 256, TOP_K, 1, 256, 1, 1, 0, self.stream, &args);
        }

        // MoE Down
        {
            const ffn_dn_func = if (lw.ffn_down_type == .Q5_0) self.k.moe_gemv_q5_0 else self.k.moe_gemv_iq4_nl;
            var w_arg = lw.ffn_down_exps;
            var x_arg = self.d_exp_act;
            var id_arg = self.d_exp_ids;
            var y_arg = self.d_exp_down;
            var o_arg = dim;
            var i_arg = self.n_ff_exp;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&id_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try self.rt.launch(ffn_dn_func, (dim + 63) / 64, TOP_K, 1, 256, 1, 1, 0, self.stream, &args);
        }

        // Fused MoE Reduce + Post-Conv + Residual
        {
            var eo_arg = self.d_exp_down;
            var ew_arg = self.d_exp_weights;
            var w_arg = lw.ffn_post_conv;
            var h_arg = hist_fo;
            var r_arg = self.d_ffn_inp;
            var o_arg = out_cur;
            var d_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&eo_arg), @ptrCast(&ew_arg), @ptrCast(&w_arg), @ptrCast(&h_arg), @ptrCast(&r_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try self.rt.launch(self.k.moe_reduce_shortconv_f32, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
    }

    fn captureDecodeGraphTo(self: *Engine, out_graph: *hip.hipGraph_t, out_exec: *hip.hipGraphExec_t, sampled: bool) !void {
        const dim = self.n_embd;
        if (sampled) try self.ensureSampleScratch();
        try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));

        // 1. Embedding lookup + tok_norm + compute tau
        {
            var e_arg = self.tok_embd;
            var id_arg = self.d_tok_id;
            var o_arg = self.d_cur;
            var d_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try self.rt.launch(self.k.embed_lookup_q4_k, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        try self.launchRmsNorm(self.d_cur, self.tok_norm, self.d_cur, 1, dim);
        {
            var p_arg = self.d_pos;
            var t_arg = self.d_tau;
            var inv_f: f32 = 1.0 / self.log_scale_floor;
            var alpha = self.log_scale_alpha;
            var args = [_]?*anyopaque{ @ptrCast(&p_arg), @ptrCast(&t_arg), @ptrCast(&inv_f), @ptrCast(&alpha) };
            try self.rt.launch(self.k.compute_tau_f32, 1, 1, 1, 64, 1, 1, 0, self.stream, &args);
        }

        var blocks: std.ArrayList(?*anyopaque) = .empty;
        defer blocks.deinit(self.alloc);

        // Prelude (0..5) -> last prelude layer writes directly to d_prelude
        for (0..self.core_start) |il| {
            const out_ptr = if (il + 1 == self.core_start) self.d_prelude else self.d_cur;
            try self.buildLayer(il, il, &blocks, null, null, self.d_cur, out_ptr);
        }

        const prelude_blocks_len = blocks.items.len;

        // Loop passes 0..2 on layers 6..17
        for (0..self.n_passes) |pass| {
            var bank: std.ArrayList(?*anyopaque) = .empty;
            defer bank.deinit(self.alloc);
            if (pass > 0) {
                for (prelude_blocks_len + 1..blocks.items.len) |bi| {
                    try bank.append(self.alloc, blocks.items[bi]);
                }
                blocks.shrinkRetainingCapacity(prelude_blocks_len);
            }
            for (self.core_start..self.core_end) |ip| {
                const slot = if (pass == 0) ip else self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start);
                const in_ptr = if (ip == self.core_start) self.d_prelude else self.d_cur;
                const out_ptr = if (pass + 1 < self.n_passes and ip + 1 == self.core_end) self.d_normed_blocks[7] else self.d_cur;
                if (pass == 0) {
                    try self.buildLayer(slot, ip, &blocks, null, null, in_ptr, out_ptr);
                } else {
                    const lp = &self.loop_layers[ip - self.core_start];
                    try self.launchMix(bank.items, self.d_normed_blocks[7], lp.msg_query, self.d_msg, 4);
                    try self.buildLayer(slot, ip, &blocks, self.d_msg, lp, in_ptr, out_ptr);
                }
            }
        }

        // Epilogue (18..23)
        for (self.core_end..self.n_phys) |il| {
            try self.buildLayer(il, il, &blocks, null, null, self.d_cur, self.d_cur);
        }

        // Output
        try self.launchMixRmsNorm(blocks.items, self.d_cur, self.output_res_query, self.output_norm, null, null, self.d_cur, null, 1);
        try self.launchGemv(self.output, self.output_type, self.d_cur, self.d_logits, self.n_vocab_unpadded, dim);
        if (sampled) {
            try self.launchGpuSample(self.d_logits, 1);
        } else {
            // Greedy decode: monotonic cap * tanh(x / cap) preserves argmax identically.
            var l_arg = self.d_logits;
            var o_arg = self.d_out_id;
            var n_arg = self.n_vocab_unpadded;
            var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
            try self.rt.launch(self.k.argmax_f32, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        {
            var p_arg = self.d_pos;
            var args = [_]?*anyopaque{@ptrCast(&p_arg)};
            try self.rt.launch(self.k.inc_pos_u32, 1, 1, 1, 64, 1, 1, 0, self.stream, &args);
        }

        try hip.check(self.rt.hipStreamEndCapture(self.stream, out_graph));
        try hip.check(self.rt.hipGraphInstantiate(out_exec, out_graph.*, null, null, 0));
    }

    fn captureDecodeGraph(self: *Engine) !void {
        try self.captureDecodeGraphTo(&self.decode_graph, &self.decode_graph_exec, false);
    }

    pub fn resetState(self: *Engine) !void {
        const kv_dim = self.n_head_kv * self.head_dim;
        const conv_bytes: usize = (2 * kv_dim + 2 * self.n_embd) * 3 * 4;
        for (0..MAX_LOGICAL_LAYERS) |slot| {
            try hip.check(self.rt.hipMemsetAsync(self.conv_hist[slot], 0, conv_bytes, self.stream));
        }
        self.h_stage.pos = 0;
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    pub fn setPos(self: *Engine, pos: u32) !void {
        self.h_stage.pos = pos;
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    pub fn stepToken(self: *Engine, tok_id: u32) !u32 {
        if (self.decode_graph_exec == null) try self.captureDecodeGraph();
        self.h_stage.tok_id = tok_id;
        try hip.check(self.rt.hipMemcpyAsync(self.d_tok_id, &self.h_stage.tok_id, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipGraphLaunch(self.decode_graph_exec, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.out_id, self.d_out_id, 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        return self.h_stage.out_id;
    }

    fn ensureTopKScratch(self: *Engine) !void {
        if (self.d_tk_ids != null) return;
        self.d_tk_ids = try self.rt.alloc(8 * 64 * 4);
        self.d_tk_vals = try self.rt.alloc(8 * 64 * 4);
        self.d_tk_sum_exp = try self.rt.alloc(8 * 4);
    }

    fn runTopK64(self: *Engine, logits_ptr: ?*anyopaque, m_rows: u32, temp: f32, apply_softcap: u32) !void {
        try self.ensureTopKScratch();
        var l_arg = logits_ptr;
        var oi_arg = self.d_tk_ids;
        var ov_arg = self.d_tk_vals;
        var os_arg = self.d_tk_sum_exp;
        var null_ptr: ?*anyopaque = null;
        var nv_arg = self.n_vocab_unpadded;
        var cap_arg = self.final_logit_softcap;
        var inv_t: f32 = if (temp > 0.0) 1.0 / @max(temp, 1e-6) else 0.0;
        var sc_arg = apply_softcap;
        var args = [_]?*anyopaque{
            @ptrCast(&l_arg),
            @ptrCast(&oi_arg),
            @ptrCast(&ov_arg),
            @ptrCast(&os_arg),
            @ptrCast(&null_ptr),
            @ptrCast(&null_ptr),
            @ptrCast(&nv_arg),
            @ptrCast(&cap_arg),
            @ptrCast(&inv_t),
            @ptrCast(&sc_arg),
        };
        try self.rt.launch(self.k.topk64_softcap_f32, m_rows, 1, 1, 256, 1, 1, 0, self.stream, &args);
    }

    fn ensureSampleScratch(self: *Engine) !void {
        if (self.d_sample_cfg != null) return;
        self.d_sample_wg_max = try self.rt.alloc(8 * 32 * 4);
        self.d_sample_cand_ids = try self.rt.alloc(8 * 512 * 4);
        self.d_sample_cand_vals = try self.rt.alloc(8 * 512 * 4);
        self.d_sample_cand_cnt = try self.rt.alloc(8 * 4);
        self.d_sample_cfg = try self.rt.alloc(@sizeOf(SampleCfg));
        self.d_sample_out = try self.rt.alloc(@sizeOf(SampleOut));
    }

    fn launchGpuSample(self: *Engine, logits_ptr: ?*anyopaque, m_rows: u32) !void {
        try self.ensureSampleScratch();
        var l_arg = logits_ptr;
        var wg_arg = self.d_sample_wg_max;
        var cnt_arg = self.d_sample_cand_cnt;
        var nv_arg = self.n_vocab_unpadded;
        var p1_args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&wg_arg), @ptrCast(&cnt_arg), @ptrCast(&nv_arg) };
        try self.rt.launch(self.k.sample_max_pass1_f32, 32, m_rows, 1, 256, 1, 1, 0, self.stream, &p1_args);

        var ids_arg = self.d_sample_cand_ids;
        var vals_arg = self.d_sample_cand_vals;
        var cfg_arg = self.d_sample_cfg;
        var p2_args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&wg_arg), @ptrCast(&ids_arg), @ptrCast(&vals_arg), @ptrCast(&cnt_arg), @ptrCast(&cfg_arg), @ptrCast(&nv_arg) };
        try self.rt.launch(self.k.sample_filter_pass2_f32, 32, m_rows, 1, 256, 1, 1, 0, self.stream, &p2_args);

        var out_arg = self.d_sample_out;
        var p3_args = [_]?*anyopaque{ @ptrCast(&ids_arg), @ptrCast(&vals_arg), @ptrCast(&cnt_arg), @ptrCast(&cfg_arg), @ptrCast(&out_arg) };
        try self.rt.launch(self.k.sample_reduce_pass3_f32, 1, 1, 1, 256, 1, 1, 0, self.stream, &p3_args);
    }

    pub fn prepareSampleCfg(
        self: *Engine,
        params: sampler.SamplerParams,
        recent_tokens: []const u32,
        drafts: []const u32,
        draft_probs: []const f32,
        apply_softcap: u32,
        rng_step_stride: u64,
    ) void {
        var cfg = &self.h_stage.sample_cfg;
        cfg.temp = params.temperature;
        cfg.inv_temp = if (params.temperature > 0.0) 1.0 / @max(params.temperature, 1e-6) else 0.0;
        cfg.min_p = params.min_p;
        cfg.top_p = params.top_p;
        cfg.top_k = params.top_k;
        cfg.repeat_penalty = params.repeat_penalty;
        cfg.repeat_last_n = params.repeat_last_n;
        const win = @min(recent_tokens.len, @min(@as(usize, params.repeat_last_n), 64));
        cfg.n_recent = @intCast(win);
        if (win > 0) {
            @memcpy(cfg.recent_tokens[0..win], recent_tokens[recent_tokens.len - win ..]);
        }
        cfg.rng_seed = if (params.seed != 0) params.seed else 0x5EED_CAFE_BABE_1234;
        cfg.rng_counter = self.rng_counter;
        self.rng_counter +%= rng_step_stride;
        cfg.n_drafts = @intCast(@min(drafts.len, 7));
        cfg.apply_softcap = apply_softcap;
        cfg.softcap = self.final_logit_softcap;
        for (0..cfg.n_drafts) |i| {
            cfg.drafts[i] = drafts[i];
            cfg.draft_probs[i] = if (i < draft_probs.len) draft_probs[i] else 1.0;
        }
    }

    /// Sampled c1 step using n_splits=16 SWA + 3-pass multi-WG GPU sampler inside HIP Graph (8 B D2H).
    pub fn stepTokenSampled(
        self: *Engine,
        tok_id: u32,
        samp: *sampler.Sampler,
        recent_tokens: []const u32,
        params: sampler.SamplerParams,
    ) !u32 {
        _ = samp;
        if (params.temperature <= 0.0 and params.repeat_penalty == 1.0) {
            return self.stepToken(tok_id);
        }
        if (self.decode_graph_exec_sampled == null) {
            self.swa_n_splits = 16;
            defer self.swa_n_splits = 4;
            try self.captureDecodeGraphTo(&self.decode_graph_sampled, &self.decode_graph_exec_sampled, true);
        }
        self.prepareSampleCfg(params, recent_tokens, &.{}, &.{}, 1, 6);
        self.h_stage.tok_id = tok_id;
        try hip.check(self.rt.hipMemcpyAsync(self.d_sample_cfg, &self.h_stage.sample_cfg, @sizeOf(SampleCfg), hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_tok_id, &self.h_stage.tok_id, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipGraphLaunch(self.decode_graph_exec_sampled, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.sample_out, self.d_sample_out, 8, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        return self.h_stage.sample_out.tokens[0];
    }

    /// Graphed M=1 step that also captures d_p_taps for DFlash2 re-seeding.
    pub fn stepTokenCaptureTaps(
        self: *Engine,
        tok_id: u32,
        pos: u32,
        samp: *sampler.Sampler,
        recent_tokens: []const u32,
        params: sampler.SamplerParams,
    ) !u32 {
        _ = samp;
        const use_samp = (params.temperature > 0.0 or params.repeat_penalty != 1.0);
        const exec_ptr = if (use_samp) &self.verify_graph_execs_sampled[1] else &self.verify_graph_execs[1];
        const graph_ptr = if (use_samp) &self.verify_graphs_sampled[1] else &self.verify_graphs[1];
        if (exec_ptr.* == null) {
            if (use_samp) try self.ensureSampleScratch();
            self.swa_n_splits = if (use_samp) 16 else 4;
            self.save_conv_ckpts = true;
            defer {
                self.swa_n_splits = 4;
                self.save_conv_ckpts = false;
            }
            try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
            try self.runBlockBody(1, self.k.gemm_m4_q6_k, use_samp);
            try hip.check(self.rt.hipStreamEndCapture(self.stream, graph_ptr));
            try hip.check(self.rt.hipGraphInstantiate(exec_ptr, graph_ptr.*, null, null, 0));
        }
        self.h_stage.pos = pos;
        self.h_stage.p_tok_ids[0] = tok_id;
        if (use_samp) {
            self.prepareSampleCfg(params, recent_tokens, &.{}, &.{}, 1, 6);
            try hip.check(self.rt.hipMemcpyAsync(self.d_sample_cfg, &self.h_stage.sample_cfg, @sizeOf(SampleCfg), hip.hipMemcpyHostToDevice, self.stream));
        }
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_p_tok_ids, &self.h_stage.p_tok_ids, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipGraphLaunch(exec_ptr.*, self.stream));
        if (use_samp) {
            try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.sample_out, self.d_sample_out, 8, hip.hipMemcpyDeviceToHost, self.stream));
            try hip.check(self.rt.hipStreamSynchronize(self.stream));
            return self.h_stage.sample_out.tokens[0];
        } else {
            try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.out_id, self.d_verify_out_ids, 4, hip.hipMemcpyDeviceToHost, self.stream));
            try hip.check(self.rt.hipStreamSynchronize(self.stream));
            return self.h_stage.out_id;
        }
    }

    pub fn sampleLastPrefillLogits(
        self: *Engine,
        samp: *sampler.Sampler,
        recent_tokens: []const u32,
        params: sampler.SamplerParams,
    ) !u32 {
        try self.runTopK64(self.d_logits, 1, params.temperature, 0);
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.tk_ids, self.d_tk_ids, 64 * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.tk_vals, self.d_tk_vals, 64 * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.sum_exp[0], self.d_tk_sum_exp, 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        return samp.sampleTop64(self.h_stage.tk_ids[0..64], self.h_stage.tk_vals[0..64], self.h_stage.sum_exp[0], recent_tokens, params);
    }

    pub fn samplePrefillRowTop64(
        self: *Engine,
        row_idx: usize,
        samp: *sampler.Sampler,
        recent_tokens: []const u32,
        params: sampler.SamplerParams,
    ) !u32 {
        const row_ptr: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_logits.?) + row_idx * self.n_vocab_unpadded * 4);
        try self.runTopK64(row_ptr, 1, params.temperature, 0);
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.tk_ids, self.d_tk_ids, 64 * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.tk_vals, self.d_tk_vals, 64 * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.sum_exp[0], self.d_tk_sum_exp, 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        return samp.sampleTop64(self.h_stage.tk_ids[0..64], self.h_stage.tk_vals[0..64], self.h_stage.sum_exp[0], recent_tokens, params);
    }

    pub fn copyPrefillLogitsRow(self: *Engine, row_idx: usize, dst: []f32) !void {
        const row_ptr: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_logits.?) + row_idx * self.n_vocab_unpadded * 4);
        try hip.check(self.rt.hipMemcpyAsync(dst.ptr, row_ptr, self.n_vocab_unpadded * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    pub fn totalConvHistBytes(self: *const Engine) usize {
        return MAX_LOGICAL_LAYERS * self.conv_hist_bytes;
    }

    pub fn saveConvHistHost(self: *Engine, dst_host: []u8) !void {
        std.debug.assert(dst_host.len >= self.totalConvHistBytes());
        for (0..MAX_LOGICAL_LAYERS) |s| {
            const off = s * self.conv_hist_bytes;
            try hip.check(self.rt.hipMemcpyAsync(dst_host.ptr + off, self.conv_hist[s], self.conv_hist_bytes, hip.hipMemcpyDeviceToHost, self.stream));
        }
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    pub fn restoreConvHistHost(self: *Engine, src_host: []const u8) !void {
        std.debug.assert(src_host.len >= self.totalConvHistBytes());
        for (0..MAX_LOGICAL_LAYERS) |s| {
            const off = s * self.conv_hist_bytes;
            try hip.check(self.rt.hipMemcpyAsync(self.conv_hist[s], src_host.ptr + off, self.conv_hist_bytes, hip.hipMemcpyHostToDevice, self.stream));
        }
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    pub fn vramUsedMiB(self: *const Engine) !usize {
        var free_b: usize = 0;
        var total_b: usize = 0;
        try hip.check(self.rt.hipMemGetInfo(&free_b, &total_b));
        return (total_b - free_b) / (1024 * 1024);
    }

    pub fn initPrefill(self: *Engine, prefill_hsaco_path: [*:0]const u8) !void {
        if (self.pk != null) return;
        self.pk = try PrefillKernels.load(&self.rt, prefill_hsaco_path);
        const dim = self.n_embd;
        const kv_dim = self.n_head_kv * self.head_dim;
        const q_dim = self.n_head * self.head_dim;
        const C: usize = 1024;

        self.d_p_tok_ids = try self.rt.alloc(C * 4);
        self.d_p_cur = try self.rt.alloc(C * dim * 4);
        self.d_p_prelude = try self.rt.alloc(C * dim * 4);
        for (0..8) |i| self.d_p_normed_blocks[i] = try self.rt.alloc(C * dim * 4);
        self.d_p_msg = try self.rt.alloc(C * 4 * dim * 4);
        self.d_p_inp_q = try self.rt.alloc(C * dim * 4);
        self.d_p_inp_k = try self.rt.alloc(C * dim * 4);
        self.d_p_inp_v = try self.rt.alloc(C * dim * 4);
        self.d_p_q = try self.rt.alloc(C * q_dim * 4);
        self.d_p_k = try self.rt.alloc(C * kv_dim * 4);
        self.d_p_v = try self.rt.alloc(C * kv_dim * 4);
        self.d_p_k_conv = try self.rt.alloc(C * kv_dim * 4);
        self.d_p_v_conv = try self.rt.alloc(C * kv_dim * 4);
        self.d_p_k_dyn = try self.rt.alloc(C * 4 * self.n_head_kv * 4);
        self.d_p_v_dyn = try self.rt.alloc(C * 4 * self.n_head_kv * 4);
        self.d_p_r = try self.rt.alloc(C * self.n_head * self.n_rel * 4);
        self.d_p_sinks = try self.rt.alloc(C * self.n_head * 4);
        self.d_p_attn_out = try self.rt.alloc(C * q_dim * 4);
        self.d_p_attn_gate = try self.rt.alloc(C * q_dim * 4);
        self.d_p_attn_proj = try self.rt.alloc(C * dim * 4);
        self.d_p_ffn_inp = try self.rt.alloc(C * dim * 4);
        self.d_p_router_logits = try self.rt.alloc(C * N_EXPERT * 4);
        self.d_p_exp_ids = try self.rt.alloc(C * TOP_K * 4);
        self.d_p_exp_counts = try self.rt.alloc(N_EXPERT * 4);
        self.d_p_exp_offsets = try self.rt.alloc(N_EXPERT * 4);
        self.d_p_pair_tok = try self.rt.alloc(C * TOP_K * 4);
        self.d_p_pair_slot = try self.rt.alloc(C * TOP_K * 4);
        self.d_p_exp_weights = try self.rt.alloc(C * TOP_K * 4);
        self.d_p_exp_gate_up = try self.rt.alloc(C * TOP_K * 2 * self.n_ff_exp * 4);
        self.d_p_exp_act = try self.rt.alloc(C * TOP_K * self.n_ff_exp * 4);
        self.d_p_exp_down = self.d_p_exp_gate_up;
        self.d_p_mixed = self.d_p_exp_gate_up;
        self.d_w_f16 = self.d_p_exp_act;
        self.d_p_ctrl_cat = @ptrFromInt(@intFromPtr(self.d_p_exp_gate_up.?) + C * dim * 4);
        self.d_p_ctrl_gate = @ptrFromInt(@intFromPtr(self.d_p_exp_gate_up.?) + C * 3 * dim * 4);
        self.d_p_ctrl_gain = @ptrFromInt(@intFromPtr(self.d_p_exp_gate_up.?) + C * 3 * dim * 4 + C * self.loop_rank * 4);
        self.d_p_ctrl_forget = @ptrFromInt(@intFromPtr(self.d_p_exp_gate_up.?) + C * 4 * dim * 4 + C * self.loop_rank * 4);
        self.d_a_f16 = try self.rt.alloc(C * 2 * dim * 2);
        self.d_a_fp8_scales = try self.rt.alloc(C * ((2 * dim) / 128) * 4);
        self.d_exp_a_fp8 = try self.rt.alloc(C * TOP_K * self.n_ff_exp);
        self.d_exp_a_fp8_scales = try self.rt.alloc(C * TOP_K * (self.n_ff_exp / 128) * 4);
        self.d_p_ffn_proj = try self.rt.alloc(C * dim * 4);
        self.d_p_taps = try self.rt.alloc(4 * 8 * dim * 4);
        self.d_p_logits = try self.rt.alloc(8 * self.n_vocab_unpadded * 4);
        self.conv_hist_bytes = (2 * kv_dim + 2 * dim) * 3 * 4;
        self.d_conv_hist_snap = try self.rt.alloc(self.conv_hist.len * self.conv_hist_bytes);
        self.d_conv_hist_ckpts = try self.rt.alloc(8 * self.conv_hist.len * self.conv_hist_bytes);
        self.d_verify_out_ids = try self.rt.alloc(8 * 4);
        self.d_p_q8_cur = try self.rt.alloc(8 * (dim / 32) * 40);
        self.d_p_q8_exp_act = try self.rt.alloc(8 * TOP_K * (self.n_ff_exp / 32) * 40);
        self.d_p_q8_q = try self.rt.alloc(8 * (dim / 32) * 40);
        self.d_p_q8_k = try self.rt.alloc(8 * (dim / 32) * 40);
        self.d_p_q8_v = try self.rt.alloc(8 * (dim / 32) * 40);
        self.d_p_q8_attn_out = try self.rt.alloc(8 * (q_dim / 32) * 40);
        self.d_p_attn_split = try self.rt.alloc(8 * 32 * self.n_head * (self.head_dim + 2) * 4);
    }

    fn launchGemmPrefill(self: *Engine, w: ?*anyopaque, wtype: gguf.GgmlType, x: ?*anyopaque, y: ?*anyopaque, M: u32, out_dim: u32, in_dim: u32) !void {
        const pk = &self.pk.?;
        if (M <= 8 and (wtype == .Q4_K or wtype == .Q6_K or wtype == .Q8_0)) {
            const f = switch (wtype) {
                .Q4_K => self.k.gemm_m4_q4_k,
                .Q6_K => self.k.gemm_m4_q6_k,
                .Q8_0 => self.k.gemm_m4_q8_0,
                else => unreachable,
            };
            var w_arg = w;
            var x_arg = x;
            var y_arg = y;
            var m_arg = M;
            var o_arg = out_dim;
            var i_arg = in_dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try self.rt.launch(f, (out_dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
            return;
        }
        if (wtype == .F32) {
            var a_arg = x;
            var b_arg = w;
            var c_arg = y;
            var m_arg = M;
            var n_arg = out_dim;
            var k_arg = in_dim;
            var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&n_arg), @ptrCast(&k_arg) };
            if (M >= 16) {
                const f = if (self.fp8_prefill) pk.gemm_bf16_fp8_wmma_prefill else pk.gemm_bf16_wmma_prefill;
                try self.rt.launch(f, (out_dim + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, self.stream, &args);
            } else {
                try self.rt.launch(pk.gemm_f32_prefill, out_dim, M, 1, 64, 1, 1, 0, self.stream, &args);
            }
            return;
        }
        const use_fp8 = self.fp8_prefill and M >= 16;
        const M_pad: u32 = ((M + 63) / 64) * 64;
        const reuse_a = (self.last_a_src == x and self.last_a_m == M and self.last_a_k == in_dim and self.last_a_fp8 == use_fp8);
        if (!reuse_a) {
            if (use_fp8) {
                var s_arg = x;
                var d_arg = self.d_a_f16;
                var sc_arg = self.d_a_fp8_scales;
                var m_arg = M;
                var mp_arg = M_pad;
                var k_arg = in_dim;
                var args = [_]?*anyopaque{ @ptrCast(&s_arg), @ptrCast(&d_arg), @ptrCast(&sc_arg), @ptrCast(&m_arg), @ptrCast(&mp_arg), @ptrCast(&k_arg) };
                try self.rt.launch(pk.f32_to_fp8_1x128_pad, in_dim / 128, M_pad, 1, 128, 1, 1, 0, self.stream, &args);
            } else {
                var s_arg = x;
                var d_arg = self.d_a_f16;
                var m_arg = M;
                var mp_arg = M_pad;
                var k_arg = in_dim;
                var args = [_]?*anyopaque{ @ptrCast(&s_arg), @ptrCast(&d_arg), @ptrCast(&m_arg), @ptrCast(&mp_arg), @ptrCast(&k_arg) };
                try self.rt.launch(pk.f32_to_f16_pad, (M_pad * in_dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            self.last_a_src = x;
            self.last_a_m = M;
            self.last_a_k = in_dim;
            self.last_a_fp8 = use_fp8;
        }
        // Wave32 Fused Dequant-WMMA GEMM
        if (use_fp8) {
            const f = switch (wtype) {
                .Q4_K => pk.gemm_fp8_1x128_q4_k_wmma,
                .Q6_K => pk.gemm_fp8_1x128_q6_k_wmma,
                .Q8_0 => pk.gemm_fp8_1x128_q8_0_wmma,
                else => return error.UnsupportedPrefillGemmType,
            };
            var a_arg = self.d_a_f16;
            var sc_arg = self.d_a_fp8_scales;
            var b_arg = w;
            var c_arg = y;
            var m_arg = M;
            var n_arg = out_dim;
            var k_arg = in_dim;
            var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&sc_arg), @ptrCast(&b_arg), @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&n_arg), @ptrCast(&k_arg) };
            try self.rt.launch(f, (out_dim + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, self.stream, &args);
        } else {
            const f = switch (wtype) {
                .Q4_K => pk.gemm_f16_q4_k_wmma_prefill,
                .Q6_K => pk.gemm_f16_q6_k_wmma_prefill,
                .Q8_0 => pk.gemm_f16_q8_0_wmma_prefill,
                else => return error.UnsupportedPrefillGemmType,
            };
            var a_arg = self.d_a_f16;
            var b_arg = w;
            var c_arg = y;
            var m_arg = M;
            var n_arg = out_dim;
            var k_arg = in_dim;
            var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&n_arg), @ptrCast(&k_arg) };
            try self.rt.launch(f, (out_dim + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, self.stream, &args);
        }
    }

    fn launchMixPrefill(self: *Engine, blocks: []const ?*anyopaque, cur: ?*anyopaque, query: ?*anyopaque, out: ?*anyopaque, M: u32, n_queries: u32) !void {
        const pk = &self.pk.?;
        var c_arg = cur;
        var b0: ?*anyopaque = if (blocks.len > 0) blocks[0] else null;
        var b1: ?*anyopaque = if (blocks.len > 1) blocks[1] else null;
        var b2: ?*anyopaque = if (blocks.len > 2) blocks[2] else null;
        var b3: ?*anyopaque = if (blocks.len > 3) blocks[3] else null;
        var nb_arg: u32 = @intCast(blocks.len);
        var q_arg = query;
        var o_arg = out;
        var nq_arg = n_queries;
        var d_arg = self.n_embd;
        var eps_arg = self.rms_eps;
        var args = [_]?*anyopaque{
            @ptrCast(&c_arg),  @ptrCast(&b0),     @ptrCast(&b1),  @ptrCast(&b2),  @ptrCast(&b3),
            @ptrCast(&nb_arg), @ptrCast(&q_arg),  @ptrCast(&o_arg), @ptrCast(&nq_arg), @ptrCast(&d_arg), @ptrCast(&eps_arg),
        };
        try self.rt.launch(pk.mix_attn_prefill_f32, n_queries, M, 1, 256, 1, 1, 0, self.stream, &args);
    }

    fn launchControlPrefill(self: *Engine, cur: ?*anyopaque, msg: ?*anyopaque, msg_stride: u32, lp: *const LoopWeights, ctrl: usize, out: ?*anyopaque, M: u32) !void {
        const pk = &self.pk.?;
        const dim = self.n_embd;
        const c_u32: u32 = @intCast(ctrl);
        if (M <= 8 and lp.ctrl_down_type[ctrl] == .F32 and lp.ctrl_gain_type[ctrl] == .F32 and lp.ctrl_forget_type[ctrl] == .F32) {
            {
                var w_arg = lp.ctrl_down[ctrl];
                var c_arg = cur;
                var m_arg = msg;
                var g_arg = self.d_p_ctrl_gate;
                var ms_arg = msg_stride;
                var ctrl_arg = c_u32;
                var d_arg = dim;
                var eps_arg = self.rms_eps;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&g_arg), @ptrCast(&ms_arg), @ptrCast(&ctrl_arg), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
                try self.rt.launch(self.k.ctrl_down_norm_m4_f32, self.loop_rank, M, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var wg_arg = lp.ctrl_gain[ctrl];
                var wf_arg = lp.ctrl_forget[ctrl];
                var g_arg = self.d_p_ctrl_gate;
                var c_arg = cur;
                var m_arg = msg;
                var o_arg = out;
                var ms_arg = msg_stride;
                var ctrl_arg = c_u32;
                var d_arg = dim;
                var args = [_]?*anyopaque{ @ptrCast(&wg_arg), @ptrCast(&wf_arg), @ptrCast(&g_arg), @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&ms_arg), @ptrCast(&ctrl_arg), @ptrCast(&d_arg) };
                try self.rt.launch(self.k.loop_control_apply_m4_f32, (dim + 31) / 32, M, 1, 256, 1, 1, 0, self.stream, &args);
            }
            return;
        }
        {
            var c_arg = cur;
            var m_arg = msg;
            var cat_arg = self.d_p_ctrl_cat;
            var ms_arg = msg_stride;
            var ctrl_arg = c_u32;
            var dim_arg = dim;
            var eps_arg = self.rms_eps;
            var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&cat_arg), @ptrCast(&ms_arg), @ptrCast(&ctrl_arg), @ptrCast(&dim_arg), @ptrCast(&eps_arg) };
            try self.rt.launch(pk.ctrl_prep_prefill_f32, M, 2, 1, 256, 1, 1, 0, self.stream, &args);
        }
        self.last_a_src = null;
        try self.launchGemmPrefill(lp.ctrl_down[ctrl], lp.ctrl_down_type[ctrl], self.d_p_ctrl_cat, self.d_p_ctrl_gate, M, self.loop_rank, 2 * dim);
        try self.launchGemmPrefill(lp.ctrl_gain[ctrl], lp.ctrl_gain_type[ctrl], self.d_p_ctrl_gate, self.d_p_ctrl_gain, M, dim, self.loop_rank);
        try self.launchGemmPrefill(lp.ctrl_forget[ctrl], lp.ctrl_forget_type[ctrl], self.d_p_ctrl_gate, self.d_p_ctrl_forget, M, dim, self.loop_rank);
        {
            var c_arg = cur;
            var m_arg = msg;
            var g_arg = self.d_p_ctrl_gain;
            var f_arg = self.d_p_ctrl_forget;
            var o_arg = out;
            var ms_arg = msg_stride;
            var ctrl_arg = c_u32;
            var dim_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&m_arg), @ptrCast(&g_arg), @ptrCast(&f_arg), @ptrCast(&o_arg), @ptrCast(&ms_arg), @ptrCast(&ctrl_arg), @ptrCast(&dim_arg) };
            try self.rt.launch(pk.loop_control_prefill_f32, (dim + 255) / 256, M, 1, 256, 1, 1, 0, self.stream, &args);
        }
    }

    pub fn buildLayerPrefill(
        self: *Engine,
        slot: usize,
        ip: usize,
        M: u32,
        pos_start: u32,
        blocks: *std.ArrayList(?*anyopaque),
        d_msg: ?*anyopaque,
        lp: ?*const LoopWeights,
    ) !void {
        try self.buildLayerPrefillIO(slot, ip, M, pos_start, blocks, d_msg, lp, self.d_p_cur, self.d_p_cur);
    }

    pub fn buildLayerPrefillIO(
        self: *Engine,
        slot: usize,
        ip: usize,
        M: u32,
        pos_start: u32,
        blocks: *std.ArrayList(?*anyopaque),
        d_msg: ?*anyopaque,
        lp: ?*const LoopWeights,
        in_cur: ?*anyopaque,
        out_cur: ?*anyopaque,
    ) !void {
        _ = pos_start;
        const pk = &self.pk.?;
        const lw = &self.layers[ip];
        const swa = self.is_swa[ip];
        const dim = self.n_embd;
        const kv_dim = self.n_head_kv * self.head_dim;
        const q_dim = self.n_head * self.head_dim;

        var inp_q: ?*anyopaque = in_cur;
        var inp_k: ?*anyopaque = in_cur;
        var inp_v: ?*anyopaque = in_cur;

        if (lw.attn_res_query) |arq| {
            const nq: u32 = if (swa) 1 else 3;
            try self.launchMixPrefill(blocks.items, in_cur, arq, self.d_p_mixed, M, nq);
            // d_p_mixed layout is [M, nq, dim]; for nq == 1 it is contiguous [M, dim]!
            if (swa) {
                inp_q = self.d_p_mixed;
                inp_k = self.d_p_mixed;
                inp_v = self.d_p_mixed;
            } else {
                // De-interleave [M, 3, dim] into d_p_inp_q, d_p_inp_k, d_p_inp_v [M, dim]
                var m_arg = self.d_p_mixed;
                var q_arg = self.d_p_inp_q;
                var k_arg = self.d_p_inp_k;
                var v_arg = self.d_p_inp_v;
                var d_arg = dim;
                var args = [_]?*anyopaque{ @ptrCast(&m_arg), @ptrCast(&q_arg), @ptrCast(&k_arg), @ptrCast(&v_arg), @ptrCast(&d_arg) };
                try self.rt.launch(pk.deinterleave3_prefill_f32, (dim + 255) / 256, M, 1, 256, 1, 1, 0, self.stream, &args);
                inp_q = self.d_p_inp_q;
                inp_k = self.d_p_inp_k;
                inp_v = self.d_p_inp_v;
            }
        }

        if (lp) |loop_w| {
            try self.launchControlPrefill(inp_q, d_msg, 4, loop_w, 0, self.d_p_inp_q, M);
            try self.launchControlPrefill(inp_k, d_msg, 4, loop_w, 1, self.d_p_inp_k, M);
            try self.launchControlPrefill(inp_v, d_msg, 4, loop_w, 2, self.d_p_inp_v, M);
            inp_q = self.d_p_inp_q;
            inp_k = self.d_p_inp_k;
            inp_v = self.d_p_inp_v;
        }

        const use_m8_q8_1 = (M > 4 and M <= 8);
        if (swa) {
            if (use_m8_q8_1) {
                if (lp != null) {
                    var x0 = inp_q; var w0 = lw.attn_norm; var y0 = self.d_p_inp_q; var yq0 = self.d_p_q8_q;
                    var x1 = inp_k; var w1 = lw.attn_norm; var y1 = self.d_p_inp_k; var yq1 = self.d_p_q8_k;
                    var x2 = inp_v; var w2 = lw.attn_norm; var y2 = self.d_p_inp_v; var yq2 = self.d_p_q8_v;
                    var d_arg = dim; var eps_arg = self.rms_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&x0), @ptrCast(&w0), @ptrCast(&y0), @ptrCast(&yq0), @ptrCast(&x1), @ptrCast(&w1), @ptrCast(&y1), @ptrCast(&yq1), @ptrCast(&x2), @ptrCast(&w2), @ptrCast(&y2), @ptrCast(&yq2), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
                    try self.rt.launch(self.k.rmsnorm3_q8_1_m8_f32, 3, M, 1, 256, 1, 1, 0, self.stream, &args);
                    inp_q = self.d_p_inp_q;
                    inp_k = self.d_p_inp_k;
                    inp_v = self.d_p_inp_v;
                } else {
                    var x_a = inp_q; var w_a = lw.attn_norm; var y_a = self.d_p_inp_q; var yq_a = self.d_p_q8_q;
                    var d_a = dim; var eps_a = self.rms_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&x_a), @ptrCast(&w_a), @ptrCast(&y_a), @ptrCast(&yq_a), @ptrCast(&d_a), @ptrCast(&eps_a) };
                    try self.rt.launch(self.k.rmsnorm_q8_1_m8_f32, M, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    inp_q = self.d_p_inp_q;
                    inp_k = self.d_p_inp_q;
                    inp_v = self.d_p_inp_q;
                }
            } else {
                try self.launchRmsNorm(inp_q, lw.attn_norm, self.d_p_inp_q, M, dim);
                inp_q = self.d_p_inp_q;
                if (lp != null) {
                    try self.launchRmsNorm(inp_k, lw.attn_norm, self.d_p_inp_k, M, dim);
                    try self.launchRmsNorm(inp_v, lw.attn_norm, self.d_p_inp_v, M, dim);
                    inp_k = self.d_p_inp_k;
                    inp_v = self.d_p_inp_v;
                } else {
                    inp_k = self.d_p_inp_q;
                    inp_v = self.d_p_inp_q;
                }
            }
        } else if (M <= 8) {
            var x0 = inp_q; var w0 = lw.attn_q_inp_norm; var y0 = self.d_p_inp_q;
            var x1 = inp_k; var w1 = lw.attn_k_inp_norm; var y1 = self.d_p_inp_k;
            var x2 = inp_v; var w2 = lw.attn_v_inp_norm; var y2 = self.d_p_inp_v;
            var d_arg = dim; var eps_arg = self.rms_eps;
            if (use_m8_q8_1) {
                var yq0 = self.d_p_q8_q; var yq1 = self.d_p_q8_k; var yq2 = self.d_p_q8_v;
                var args = [_]?*anyopaque{ @ptrCast(&x0), @ptrCast(&w0), @ptrCast(&y0), @ptrCast(&yq0), @ptrCast(&x1), @ptrCast(&w1), @ptrCast(&y1), @ptrCast(&yq1), @ptrCast(&x2), @ptrCast(&w2), @ptrCast(&y2), @ptrCast(&yq2), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
                try self.rt.launch(self.k.rmsnorm3_q8_1_m8_f32, 3, M, 1, 256, 1, 1, 0, self.stream, &args);
            } else {
                var args = [_]?*anyopaque{ @ptrCast(&x0), @ptrCast(&w0), @ptrCast(&y0), @ptrCast(&x1), @ptrCast(&w1), @ptrCast(&y1), @ptrCast(&x2), @ptrCast(&w2), @ptrCast(&y2), @ptrCast(&d_arg), @ptrCast(&eps_arg) };
                try self.rt.launch(self.k.rmsnorm3_m4_f32, 3, M, 1, 256, 1, 1, 0, self.stream, &args);
            }
            inp_q = self.d_p_inp_q;
            inp_k = self.d_p_inp_k;
            inp_v = self.d_p_inp_v;
        } else {
            try self.launchRmsNorm(inp_q, lw.attn_q_inp_norm, self.d_p_inp_q, M, dim);
            try self.launchRmsNorm(inp_k, lw.attn_k_inp_norm, self.d_p_inp_k, M, dim);
            try self.launchRmsNorm(inp_v, lw.attn_v_inp_norm, self.d_p_inp_v, M, dim);
            inp_q = self.d_p_inp_q;
            inp_k = self.d_p_inp_k;
            inp_v = self.d_p_inp_v;
        }

        // Wave32 WMMA GEMMs (or horizontal M<=4 GEMVs) for Q, K, V, R, sinks, gate
        const r_dim = self.n_head * self.n_rel;
        const did_qkvr = (M <= 8 and lw.wq_type == .Q4_K and lw.wk_type == .Q4_K and lw.wv_type == .Q4_K and lw.attn_rel_type == .Q4_K);
        if (did_qkvr) {
            var wq_a = lw.wq; var wk_a = lw.wk; var wv_a = lw.wv; var wr_a = lw.attn_rel;
            var yq_a = self.d_p_q; var yk_a = self.d_p_k; var yv_a = self.d_p_v; var yr_a = self.d_p_r;
            var m_a = M; var qd_a = q_dim; var kvd_a = kv_dim; var rd_a = r_dim; var id_a = dim;
            const tot_rows = q_dim + 2 * kv_dim + r_dim;
            if (use_m8_q8_1) {
                var xq_a = self.d_p_q8_q;
                var xk_a = if (swa and lp == null) self.d_p_q8_q else self.d_p_q8_k;
                var xv_a = if (swa and lp == null) self.d_p_q8_q else self.d_p_q8_v;
                var args = [_]?*anyopaque{
                    @ptrCast(&wq_a), @ptrCast(&wk_a), @ptrCast(&wv_a), @ptrCast(&wr_a),
                    @ptrCast(&xq_a), @ptrCast(&xk_a), @ptrCast(&xv_a),
                    @ptrCast(&yq_a), @ptrCast(&yk_a), @ptrCast(&yv_a), @ptrCast(&yr_a),
                    @ptrCast(&m_a), @ptrCast(&qd_a), @ptrCast(&kvd_a), @ptrCast(&rd_a), @ptrCast(&id_a),
                };
                try self.rt.launch(self.k.gemm_m8_q4_k_qkvr_q8_1, (tot_rows + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
            } else {
                var xq_a = inp_q; var xk_a = inp_k; var xv_a = inp_v;
                var args = [_]?*anyopaque{
                    @ptrCast(&wq_a), @ptrCast(&wk_a), @ptrCast(&wv_a), @ptrCast(&wr_a),
                    @ptrCast(&xq_a), @ptrCast(&xk_a), @ptrCast(&xv_a),
                    @ptrCast(&yq_a), @ptrCast(&yk_a), @ptrCast(&yv_a), @ptrCast(&yr_a),
                    @ptrCast(&m_a), @ptrCast(&qd_a), @ptrCast(&kvd_a), @ptrCast(&rd_a), @ptrCast(&id_a),
                };
                try self.rt.launch(self.k.gemm_m4_q4_k_qkvr, (tot_rows + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }
        const did_gate_sink = (M <= 8 and lw.wqkv_gate_type == .Q8_0 and lw.attn_sink_proj_type == .Q8_0);
        self.last_a_src = null;
        if (!did_qkvr) {
            try self.launchGemmPrefill(lw.wq, lw.wq_type, inp_q, self.d_p_q, M, q_dim, dim);
            try self.launchGemmPrefill(lw.attn_rel, lw.attn_rel_type, inp_q, self.d_p_r, M, r_dim, dim);
            if (!did_gate_sink) {
                try self.launchGemmPrefill(lw.attn_sink_proj, lw.attn_sink_proj_type, inp_q, self.d_p_sinks, M, self.n_head, dim);
            }
            try self.launchGemmPrefill(lw.wk, lw.wk_type, inp_k, self.d_p_k, M, kv_dim, dim);
            if (!swa) {
                try self.launchGemmPrefill(lw.attn_k_conv_proj, lw.attn_k_conv_proj_type, inp_k, self.d_p_k_dyn, M, 4 * self.n_head_kv, dim);
            }
            try self.launchGemmPrefill(lw.wv, lw.wv_type, inp_v, self.d_p_v, M, kv_dim, dim);
            if (!swa) {
                try self.launchGemmPrefill(lw.attn_v_conv_proj, lw.attn_v_conv_proj_type, inp_v, self.d_p_v_dyn, M, 4 * self.n_head_kv, dim);
            }
        } else if (!swa) {
            try self.launchGemmPrefill(lw.attn_k_conv_proj, lw.attn_k_conv_proj_type, inp_k, self.d_p_k_dyn, M, 4 * self.n_head_kv, dim);
            try self.launchGemmPrefill(lw.attn_v_conv_proj, lw.attn_v_conv_proj_type, inp_v, self.d_p_v_dyn, M, 4 * self.n_head_kv, dim);
        }

        const hist_k = self.conv_hist[slot];
        const hist_v: ?*anyopaque = @ptrFromInt(@intFromPtr(hist_k.?) + kv_dim * 3 * 4);
        const hist_ao: ?*anyopaque = @ptrFromInt(@intFromPtr(hist_k.?) + 2 * kv_dim * 3 * 4);
        const hist_fo: ?*anyopaque = @ptrFromInt(@intFromPtr(hist_k.?) + (2 * kv_dim + dim) * 3 * 4);
        const do_ckpt = self.save_conv_ckpts and (M <= 8);
        const ckpt_stride: u32 = if (do_ckpt) @intCast((self.conv_hist.len * self.conv_hist_bytes) / 4) else 0;
        const ckpt_slot_base: usize = if (do_ckpt) @intFromPtr(self.d_conv_hist_ckpts.?) + slot * self.conv_hist_bytes else 0;
        const ckpt_k: ?*anyopaque = if (do_ckpt) @ptrFromInt(ckpt_slot_base) else null;
        const ckpt_v: ?*anyopaque = if (do_ckpt) @ptrFromInt(ckpt_slot_base + kv_dim * 3 * 4) else null;
        const ckpt_ao: ?*anyopaque = if (do_ckpt) @ptrFromInt(ckpt_slot_base + 2 * kv_dim * 3 * 4) else null;
        const ckpt_fo: ?*anyopaque = if (do_ckpt) @ptrFromInt(ckpt_slot_base + (2 * kv_dim + dim) * 3 * 4) else null;

        {
            var c_arg = self.d_p_k;
            var w_arg = lw.attn_k_conv;
            var d_arg: ?*anyopaque = if (swa) null else self.d_p_k_dyn;
            var h_arg = hist_k;
            var r_arg: ?*anyopaque = null;
            var o_arg = self.d_p_k_conv;
            var m_arg = M;
            var nc_arg = kv_dim;
            var nh_arg = self.n_head_kv;
            var hc_arg = ckpt_k;
            var cs_arg = ckpt_stride;
            var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&w_arg), @ptrCast(&d_arg), @ptrCast(&h_arg), @ptrCast(&r_arg), @ptrCast(&o_arg), @ptrCast(&m_arg), @ptrCast(&nc_arg), @ptrCast(&nh_arg), @ptrCast(&hc_arg), @ptrCast(&cs_arg) };
            try self.rt.launch(pk.shortconv_prefill_f32, (kv_dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        {
            var c_arg = self.d_p_v;
            var w_arg = lw.attn_v_conv;
            var d_arg: ?*anyopaque = if (swa) null else self.d_p_v_dyn;
            var h_arg = hist_v;
            var r_arg: ?*anyopaque = null;
            var o_arg = self.d_p_v_conv;
            var m_arg = M;
            var nc_arg = kv_dim;
            var nh_arg = self.n_head_kv;
            var hc_arg = ckpt_v;
            var cs_arg = ckpt_stride;
            var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&w_arg), @ptrCast(&d_arg), @ptrCast(&h_arg), @ptrCast(&r_arg), @ptrCast(&o_arg), @ptrCast(&m_arg), @ptrCast(&nc_arg), @ptrCast(&nh_arg), @ptrCast(&hc_arg), @ptrCast(&cs_arg) };
            try self.rt.launch(pk.shortconv_prefill_f32, (kv_dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }

        if (did_gate_sink) {
            var wg_a = lw.wqkv_gate; var ws_a = lw.attn_sink_proj;
            var x_a = if (use_m8_q8_1) self.d_p_q8_q else inp_q;
            var yg_a = self.d_p_attn_gate; var ys_a = self.d_p_sinks;
            var m_a = M; var gd_a = q_dim; var sd_a = self.n_head; var id_a = dim;
            var args = [_]?*anyopaque{ @ptrCast(&wg_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&yg_a), @ptrCast(&ys_a), @ptrCast(&m_a), @ptrCast(&gd_a), @ptrCast(&sd_a), @ptrCast(&id_a) };
            const f_gs = if (use_m8_q8_1) self.k.gemm_m8_q8_0_gate_sink_q8_1 else self.k.gemm_m4_q8_0_gate_sink;
            try self.rt.launch(f_gs, (q_dim + self.n_head + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }

        // Clip Q, K, R + RMSNorm V
        const apply_tau: u32 = if (swa) 0 else 1;
        const inv_f: f32 = 1.0 / self.log_scale_floor;
        if (M <= 8) {
            var q_arg = self.d_p_q;
            var qc_arg = lw.attn_q_clip;
            var k_arg = self.d_p_k_conv;
            var v_arg = self.d_p_v_conv;
            var r_arg = self.d_p_r;
            var rc_arg = lw.attn_rel_clip;
            var at_arg = apply_tau;
            var ps_arg = self.d_pos;
            var if_arg = inv_f;
            var al_arg = self.log_scale_alpha;
            var nh_arg = self.n_head;
            var nhkv_arg = self.n_head_kv;
            var hd_arg = self.head_dim;
            var nr_arg = self.n_rel;
            var qkc_arg = self.qk_clip;
            var rc_thr_arg = self.rel_clip;
            var eps_arg = self.rms_eps;
            var args = [_]?*anyopaque{
                @ptrCast(&q_arg), @ptrCast(&qc_arg), @ptrCast(&k_arg), @ptrCast(&v_arg),
                @ptrCast(&r_arg), @ptrCast(&rc_arg), @ptrCast(&at_arg), @ptrCast(&ps_arg),
                @ptrCast(&if_arg), @ptrCast(&al_arg), @ptrCast(&nh_arg), @ptrCast(&nhkv_arg),
                @ptrCast(&hd_arg), @ptrCast(&nr_arg), @ptrCast(&qkc_arg), @ptrCast(&rc_thr_arg), @ptrCast(&eps_arg),
            };
            try self.rt.launch(self.k.qkv_r_post_m4_f32, 2 * self.n_head + 2 * self.n_head_kv, M, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            {
                var x_arg = self.d_p_q;
                var s_arg = lw.attn_q_clip;
                var nh_arg = self.n_head;
                var d_arg = self.head_dim;
                var th_arg = self.qk_clip;
                var at_arg = apply_tau;
                var ps_arg = self.d_pos;
                var if_arg = inv_f;
                var al_arg = self.log_scale_alpha;
                var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&s_arg), @ptrCast(&nh_arg), @ptrCast(&d_arg), @ptrCast(&th_arg), @ptrCast(&at_arg), @ptrCast(&ps_arg), @ptrCast(&if_arg), @ptrCast(&al_arg) };
                try self.rt.launch(pk.clip_l2_prefill_f32, self.n_head, M, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var x_arg = self.d_p_k_conv;
                var s_arg: ?*anyopaque = null;
                var nh_arg = self.n_head_kv;
                var d_arg = self.head_dim;
                var th_arg = self.qk_clip;
                var at_arg: u32 = 0;
                var ps_arg = self.d_pos;
                var if_arg = inv_f;
                var al_arg = self.log_scale_alpha;
                var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&s_arg), @ptrCast(&nh_arg), @ptrCast(&d_arg), @ptrCast(&th_arg), @ptrCast(&at_arg), @ptrCast(&ps_arg), @ptrCast(&if_arg), @ptrCast(&al_arg) };
                try self.rt.launch(pk.clip_l2_prefill_f32, self.n_head_kv, M, 1, 256, 1, 1, 0, self.stream, &args);
            }
            try self.launchRmsNorm(self.d_p_v_conv, null, self.d_p_v_conv, M * self.n_head_kv, self.head_dim);
            {
                var x_arg = self.d_p_r;
                var s_arg = lw.attn_rel_clip;
                var nh_arg = self.n_head;
                var d_arg = self.n_rel;
                var th_arg = self.rel_clip;
                var at_arg = apply_tau;
                var ps_arg = self.d_pos;
                var if_arg = inv_f;
                var al_arg = self.log_scale_alpha;
                var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&s_arg), @ptrCast(&nh_arg), @ptrCast(&d_arg), @ptrCast(&th_arg), @ptrCast(&at_arg), @ptrCast(&ps_arg), @ptrCast(&if_arg), @ptrCast(&al_arg) };
                try self.rt.launch(pk.clip_l2_prefill_f32, self.n_head, M, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }

        // Batched KV Store
        const cap: u32 = if (swa) self.swa_cap else self.full_ctx_cap;
        if (!swa and self.kv_q4rot) {
            var q_arg = self.d_p_q;
            var nq_arg = M * self.n_head;
            var q_args = [_]?*anyopaque{ @ptrCast(&q_arg), @ptrCast(&nq_arg) };
            try self.rt.launch(pk.fwht128_f32, nq_arg, 1, 1, 32, 1, 1, 0, self.stream, &q_args);
            var k_rot = self.d_p_k_conv;
            var nk_arg = M * self.n_head_kv;
            var k_args = [_]?*anyopaque{ @ptrCast(&k_rot), @ptrCast(&nk_arg) };
            try self.rt.launch(pk.fwht128_f32, nk_arg, 1, 1, 32, 1, 1, 0, self.stream, &k_args);
        }
        {
            var k_arg = self.d_p_k_conv;
            var v_arg = self.d_p_v_conv;
            var kc_arg = self.k_caches[slot];
            var vc_arg = self.v_caches[slot];
            var ps_arg = self.d_pos;
            var m_arg = M;
            var c_arg = cap;
            var kvd_arg = kv_dim;
            var args = [_]?*anyopaque{ @ptrCast(&k_arg), @ptrCast(&v_arg), @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&ps_arg), @ptrCast(&m_arg), @ptrCast(&c_arg), @ptrCast(&kvd_arg) };
            if (swa) {
                try self.rt.launch(pk.kv_store_prefill_f16, (kv_dim + 255) / 256, M, 1, 256, 1, 1, 0, self.stream, &args);
            } else {
                try self.rt.launch(pk.kv_store_prefill_q4_0, kv_dim / 32, M, 1, 32, 1, 1, 0, self.stream, &args);
            }
        }

        // Wave32 Causal FlashAttention Prefill
        {
            var q_arg = self.d_p_q;
            var kc_arg = self.k_caches[slot];
            var vc_arg = self.v_caches[slot];
            var r_arg = self.d_p_r;
            var rb_arg = lw.attn_rel_bias;
            var s_arg = self.d_p_sinks;
            var o_arg = self.d_p_attn_out;
            var ps_arg = self.d_pos;
            var nh_arg = self.n_head;
            var nhkv_arg = self.n_head_kv;
            var hd_arg = self.head_dim;
            var c_arg = cap;
            var w_arg: u32 = if (swa) self.n_swa else self.full_ctx_cap;
            var nr_arg = self.n_rel;
            var ne_arg: u32 = if (swa) self.n_swa else self.n_rel_extent;
            var sc_arg: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
            var m_arg = M;
            if (M >= 16) {
                var args = [_]?*anyopaque{
                    @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                    @ptrCast(&rb_arg),  @ptrCast(&s_arg),  @ptrCast(&o_arg),  @ptrCast(&ps_arg),
                    @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                    @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg),
                    @ptrCast(&m_arg),
                };
                const fn_wmma = if (swa) pk.attn_rel_prefill_wmma_f16 else pk.attn_rel_prefill_wmma_q4_0;
                try self.rt.launch(fn_wmma, self.n_head_kv, (M + 15) / 16, 1, 96, 1, 1, 0, self.stream, &args);
            } else if (swa and M >= 2 and M <= 8) {
                var n_splits: u32 = self.swa_n_splits;
                var sp_arg = self.d_p_attn_split;
                var sp_args = [_]?*anyopaque{
                    @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                    @ptrCast(&rb_arg),  @ptrCast(&sp_arg), @ptrCast(&ps_arg),
                    @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                    @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg),
                    @ptrCast(&n_splits), @ptrCast(&m_arg),
                };
                try self.rt.launch(pk.attn_rel_split_m_wmma_f16, self.n_head_kv, n_splits, 1, 64, 1, 1, 0, self.stream, &sp_args);
                var cb_args = [_]?*anyopaque{
                    @ptrCast(&sp_arg), @ptrCast(&s_arg), @ptrCast(&o_arg),
                    @ptrCast(&nh_arg), @ptrCast(&hd_arg), @ptrCast(&n_splits),
                };
                try self.rt.launch(self.k.attn_rel_combine_m_f32, self.n_head, M, 1, 64, 1, 1, 0, self.stream, &cb_args);
            } else if (swa and M <= 8) {
                var n_splits: u32 = self.swa_n_splits;
                var sp_arg = self.d_p_attn_split;
                var sp_args = [_]?*anyopaque{
                    @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                    @ptrCast(&rb_arg),  @ptrCast(&sp_arg), @ptrCast(&ps_arg),
                    @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                    @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg),
                    @ptrCast(&n_splits),
                };
                try self.rt.launch(self.k.attn_rel_split_m_f16, self.n_head_kv, n_splits, M, 64, 1, 1, 0, self.stream, &sp_args);
                var cb_args = [_]?*anyopaque{
                    @ptrCast(&sp_arg), @ptrCast(&s_arg), @ptrCast(&o_arg),
                    @ptrCast(&nh_arg), @ptrCast(&hd_arg), @ptrCast(&n_splits),
                };
                try self.rt.launch(self.k.attn_rel_combine_m_f32, self.n_head, M, 1, 64, 1, 1, 0, self.stream, &cb_args);
            } else if (swa) {
                var args = [_]?*anyopaque{
                    @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                    @ptrCast(&rb_arg),  @ptrCast(&s_arg),  @ptrCast(&o_arg),  @ptrCast(&ps_arg),
                    @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                    @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg),
                };
                try self.rt.launch(pk.attn_rel_prefill_f16, self.n_head, M, 1, 32, 1, 1, 0, self.stream, &args);
            } else if (M >= 2 and M <= 8) {
                var n_splits: u32 = 32;
                var sp_arg = self.d_p_attn_split;
                var sp_args = [_]?*anyopaque{
                    @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                    @ptrCast(&rb_arg),  @ptrCast(&sp_arg), @ptrCast(&ps_arg),
                    @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                    @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg),
                    @ptrCast(&n_splits), @ptrCast(&m_arg),
                };
                try self.rt.launch(pk.attn_rel_split_m_wmma_q4_0, self.n_head_kv, n_splits, 1, 64, 1, 1, 0, self.stream, &sp_args);
                var cb_args = [_]?*anyopaque{
                    @ptrCast(&sp_arg), @ptrCast(&s_arg), @ptrCast(&o_arg),
                    @ptrCast(&nh_arg), @ptrCast(&hd_arg), @ptrCast(&n_splits),
                };
                try self.rt.launch(self.k.attn_rel_combine_m_f32, self.n_head, M, 1, 64, 1, 1, 0, self.stream, &cb_args);
            } else if (M <= 8) {
                var n_splits: u32 = 32;
                var sp_arg = self.d_p_attn_split;
                var sp_args = [_]?*anyopaque{
                    @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                    @ptrCast(&rb_arg),  @ptrCast(&sp_arg), @ptrCast(&ps_arg),
                    @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                    @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg),
                    @ptrCast(&n_splits),
                };
                try self.rt.launch(self.k.attn_rel_split_m_q4_0, self.n_head_kv, n_splits, M, 64, 1, 1, 0, self.stream, &sp_args);
                var cb_args = [_]?*anyopaque{
                    @ptrCast(&sp_arg), @ptrCast(&s_arg), @ptrCast(&o_arg),
                    @ptrCast(&nh_arg), @ptrCast(&hd_arg), @ptrCast(&n_splits),
                };
                try self.rt.launch(self.k.attn_rel_combine_m_f32, self.n_head, M, 1, 64, 1, 1, 0, self.stream, &cb_args);
            } else {
                var args = [_]?*anyopaque{
                    @ptrCast(&q_arg),   @ptrCast(&kc_arg), @ptrCast(&vc_arg), @ptrCast(&r_arg),
                    @ptrCast(&rb_arg),  @ptrCast(&s_arg),  @ptrCast(&o_arg),  @ptrCast(&ps_arg),
                    @ptrCast(&nh_arg),  @ptrCast(&nhkv_arg), @ptrCast(&hd_arg), @ptrCast(&c_arg),
                    @ptrCast(&w_arg),   @ptrCast(&nr_arg), @ptrCast(&ne_arg), @ptrCast(&sc_arg),
                    @ptrCast(&m_arg),
                };
                try self.rt.launch(pk.attn_rel_prefill_q4_0, self.n_head_kv, (M + 7) / 8, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }

        // Gate + WO + Post-Conv
        if (!did_gate_sink) {
            try self.launchGemmPrefill(lw.wqkv_gate, lw.wqkv_gate_type, inp_q, self.d_p_attn_gate, M, q_dim, dim);
        }
        {
            var a_arg = self.d_p_attn_out;
            var g_arg = self.d_p_attn_gate;
            var n_arg = M * q_dim;
            var args = [_]?*anyopaque{ @ptrCast(&a_arg), @ptrCast(&g_arg), @ptrCast(&n_arg) };
            try self.rt.launch(self.k.vec_mul_sigmoid_f32, (n_arg + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        if (use_m8_q8_1 and lw.wo_type == .Q4_K) {
            {
                var x_arg = self.d_p_attn_out;
                var y_arg = self.d_p_q8_attn_out;
                var n_arg: u32 = M * q_dim;
                var args = [_]?*anyopaque{ @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&n_arg) };
                try self.rt.launch(self.k.quantize_q8_1_f32, (n_arg / 32 + 7) / 8, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            var w_arg = lw.wo;
            var x_arg = self.d_p_q8_attn_out;
            var y_arg = self.d_p_attn_proj;
            var m_arg = M;
            var o_arg = dim;
            var i_arg = q_dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try self.rt.launch(self.k.gemm_m8_q4_k_q8_1, (dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            try self.launchGemmPrefill(lw.wo, lw.wo_type, self.d_p_attn_out, self.d_p_attn_proj, M, dim, q_dim);
        }

        if (ip % self.attn_res_block_size == 0) {
            const pass_idx: usize = if (slot < self.n_phys) 0 else 1 + (slot - self.n_phys) / (self.core_end - self.core_start);
            const b_slot: usize = if (ip == 12) (if (pass_idx % 2 == 0) 2 else 3) else blocks.items.len;
            try self.launchRmsNorm(in_cur, null, self.d_p_normed_blocks[b_slot], M, dim);
            try blocks.append(self.alloc, self.d_p_normed_blocks[b_slot]);
            var c_arg = self.d_p_attn_proj;
            var w_arg = lw.attn_post_conv;
            var d_arg: ?*anyopaque = null;
            var h_arg = hist_ao;
            var r_arg: ?*anyopaque = null;
            var o_arg = self.d_p_ffn_inp;
            var m_arg = M;
            var nc_arg = dim;
            var nh_arg: u32 = 1;
            var hc_arg = ckpt_ao;
            var cs_arg = ckpt_stride;
            var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&w_arg), @ptrCast(&d_arg), @ptrCast(&h_arg), @ptrCast(&r_arg), @ptrCast(&o_arg), @ptrCast(&m_arg), @ptrCast(&nc_arg), @ptrCast(&nh_arg), @ptrCast(&hc_arg), @ptrCast(&cs_arg) };
            try self.rt.launch(pk.shortconv_prefill_f32, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            var c_arg = self.d_p_attn_proj;
            var w_arg = lw.attn_post_conv;
            var d_arg: ?*anyopaque = null;
            var h_arg = hist_ao;
            var r_arg = in_cur;
            var o_arg = self.d_p_ffn_inp;
            var m_arg = M;
            var nc_arg = dim;
            var nh_arg: u32 = 1;
            var hc_arg = ckpt_ao;
            var cs_arg = ckpt_stride;
            var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&w_arg), @ptrCast(&d_arg), @ptrCast(&h_arg), @ptrCast(&r_arg), @ptrCast(&o_arg), @ptrCast(&m_arg), @ptrCast(&nc_arg), @ptrCast(&nh_arg), @ptrCast(&hc_arg), @ptrCast(&cs_arg) };
            try self.rt.launch(pk.shortconv_prefill_f32, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }

        try self.launchMixPrefill(blocks.items, self.d_p_ffn_inp, lw.ffn_res_query, self.d_p_cur, M, 1);
        if (lp) |loop_w| {
            try self.launchControlPrefill(self.d_p_cur, d_msg, 4, loop_w, 3, self.d_p_cur, M);
        }
        if (use_m8_q8_1) {
            var x_a = self.d_p_cur; var w_a = lw.ffn_norm; var y_a = self.d_p_cur; var yq_a = self.d_p_q8_cur;
            var d_a = dim; var eps_a = self.rms_eps;
            var args = [_]?*anyopaque{ @ptrCast(&x_a), @ptrCast(&w_a), @ptrCast(&y_a), @ptrCast(&yq_a), @ptrCast(&d_a), @ptrCast(&eps_a) };
            try self.rt.launch(self.k.rmsnorm_q8_1_m8_f32, M, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            try self.launchRmsNorm(self.d_p_cur, lw.ffn_norm, self.d_p_cur, M, dim);
        }

        // MoE Router + Top-8
        try self.launchGemmPrefill(lw.ffn_gate_inp, .F32, self.d_p_cur, self.d_p_router_logits, M, N_EXPERT, dim);
        {
            var l_arg = self.d_p_router_logits;
            var b_arg = lw.ffn_exp_probs_b;
            var id_arg = self.d_p_exp_ids;
            var w_arg = self.d_p_exp_weights;
            var sc_arg = self.expert_weights_scale;
            var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&b_arg), @ptrCast(&id_arg), @ptrCast(&w_arg), @ptrCast(&sc_arg) };
            try self.rt.launch(pk.moe_router_topk_prefill_f32, M, 1, 1, 64, 1, 1, 0, self.stream, &args);
        }

        // Group (tok, slot) pairs by expert_id
        {
            var id_arg = self.d_p_exp_ids;
            var cnt_arg = self.d_p_exp_counts;
            var off_arg = self.d_p_exp_offsets;
            var pt_arg = self.d_p_pair_tok;
            var ps_arg = self.d_p_pair_slot;
            var m_arg = M;
            var tk_arg: u32 = TOP_K;
            var args = [_]?*anyopaque{ @ptrCast(&id_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&m_arg), @ptrCast(&tk_arg) };
            try self.rt.launch(pk.moe_group_experts_prefill, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }

        // Grouped MoE Gate+Up, Situ, Down, Reduce (Wave32 WMMA for M>=16, Wave64 Q8_1 sudot4 for 5<=M<=8, m4 for M<=4)
        if (M > 4 and M <= 8) {
            {
                var w_arg = lw.ffn_gate_up_exps;
                var x_arg = self.d_p_q8_cur;
                var cnt_arg = self.d_p_exp_counts;
                var off_arg = self.d_p_exp_offsets;
                var pt_arg = self.d_p_pair_tok;
                var ps_arg = self.d_p_pair_slot;
                var y_arg = self.d_p_exp_gate_up;
                var o_arg: u32 = 2 * self.n_ff_exp;
                var i_arg = dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                const ffn_gu_func = if (lw.ffn_gate_up_type == .IQ3_S) self.k.moe_grouped_m8_iq3_s_q8_1 else self.k.moe_grouped_m8_iq3_xxs_q8_1;
                try self.rt.launch(ffn_gu_func, (o_arg + 31) / 32, N_EXPERT, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var gu_arg = self.d_p_exp_gate_up;
                var yq_arg = self.d_p_q8_exp_act;
                var ffn_arg = self.n_ff_exp;
                var b_arg = self.situ_beta;
                var lb_arg = self.situ_linear_beta;
                var args = [_]?*anyopaque{ @ptrCast(&gu_arg), @ptrCast(&yq_arg), @ptrCast(&ffn_arg), @ptrCast(&b_arg), @ptrCast(&lb_arg) };
                try self.rt.launch(self.k.situ_mul_q8_1_f32, (self.n_ff_exp + 255) / 256, M * TOP_K, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var w_arg = lw.ffn_down_exps;
                var x_arg = self.d_p_q8_exp_act;
                var cnt_arg = self.d_p_exp_counts;
                var off_arg = self.d_p_exp_offsets;
                var pt_arg = self.d_p_pair_tok;
                var ps_arg = self.d_p_pair_slot;
                var y_arg = self.d_p_exp_down;
                var o_arg = dim;
                var i_arg = self.n_ff_exp;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                const ffn_dn_func = if (lw.ffn_down_type == .Q5_0) self.k.moe_grouped_m8_q5_0_q8_1 else self.k.moe_grouped_m8_iq4_nl_q8_1;
                try self.rt.launch(ffn_dn_func, (dim + 63) / 64, N_EXPERT, 1, 256, 1, 1, 0, self.stream, &args);
            }
        } else {
        {
            var w_arg = lw.ffn_gate_up_exps;
            var x_arg = self.d_p_cur;
            var cnt_arg = self.d_p_exp_counts;
            var off_arg = self.d_p_exp_offsets;
            var pt_arg = self.d_p_pair_tok;
            var ps_arg = self.d_p_pair_slot;
            var y_arg = self.d_p_exp_gate_up;
            var o_arg: u32 = 2 * self.n_ff_exp;
            var i_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            if (M >= 16) {
                if (self.fp8_prefill) {
                    {
                        var s_arg = self.d_p_cur;
                        var d_arg = self.d_a_f16;
                        var sc_arg = self.d_a_fp8_scales;
                        var m_arg = M;
                        var mp_arg = M;
                        var k_arg = dim;
                        var args_q = [_]?*anyopaque{ @ptrCast(&s_arg), @ptrCast(&d_arg), @ptrCast(&sc_arg), @ptrCast(&m_arg), @ptrCast(&mp_arg), @ptrCast(&k_arg) };
                        try self.rt.launch(pk.f32_to_fp8_1x128_pad, dim / 128, M, 1, 128, 1, 1, 0, self.stream, &args_q);
                    }
                    var xf_arg = self.d_a_f16;
                    var scf_arg = self.d_a_fp8_scales;
                    var args_gu = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&xf_arg), @ptrCast(&scf_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                    const ffn_gu_func = if (lw.ffn_gate_up_type == .IQ3_S) pk.moe_grouped_fp8_1x128_iq3_s else pk.moe_grouped_fp8_1x128_iq3_xxs;
                    try self.rt.launch(ffn_gu_func, (o_arg + 63) / 64, N_EXPERT, 1, 128, 1, 1, 0, self.stream, &args_gu);
                    self.last_a_src = null;
                } else {
                    const ffn_gu_func = if (lw.ffn_gate_up_type == .IQ3_S) pk.moe_grouped_wmma_iq3_s else pk.moe_grouped_wmma_iq3_xxs;
                    try self.rt.launch(ffn_gu_func, (o_arg + 63) / 64, N_EXPERT, 1, 128, 1, 1, 0, self.stream, &args);
                }
            } else {
                const ffn_gu_func = if (lw.ffn_gate_up_type == .IQ3_S) self.k.moe_grouped_m4_iq3_s else self.k.moe_grouped_m4_iq3_xxs;
                try self.rt.launch(ffn_gu_func, (o_arg + 31) / 32, N_EXPERT, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }
        {
            var gu_arg = self.d_p_exp_gate_up;
            var o_arg = self.d_p_exp_act;
            var ffn_arg = self.n_ff_exp;
            var b_arg = self.situ_beta;
            var lb_arg = self.situ_linear_beta;
            var args = [_]?*anyopaque{ @ptrCast(&gu_arg), @ptrCast(&o_arg), @ptrCast(&ffn_arg), @ptrCast(&b_arg), @ptrCast(&lb_arg) };
            try self.rt.launch(self.k.situ_mul_f32, (self.n_ff_exp + 255) / 256, M * TOP_K, 1, 256, 1, 1, 0, self.stream, &args);
        }
        {
            var w_arg = lw.ffn_down_exps;
            var x_arg = self.d_p_exp_act;
            var cnt_arg = self.d_p_exp_counts;
            var off_arg = self.d_p_exp_offsets;
            var pt_arg = self.d_p_pair_tok;
            var ps_arg = self.d_p_pair_slot;
            var y_arg = self.d_p_exp_down;
            var o_arg = dim;
            var i_arg = self.n_ff_exp;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            if (M >= 16) {
                if (self.fp8_prefill) {
                    {
                        var s_arg = self.d_p_exp_act;
                        var d_arg = self.d_exp_a_fp8;
                        var sc_arg = self.d_exp_a_fp8_scales;
                        var m_arg: u32 = M * TOP_K;
                        var mp_arg: u32 = M * TOP_K;
                        var k_arg = self.n_ff_exp;
                        var args_q = [_]?*anyopaque{ @ptrCast(&s_arg), @ptrCast(&d_arg), @ptrCast(&sc_arg), @ptrCast(&m_arg), @ptrCast(&mp_arg), @ptrCast(&k_arg) };
                        try self.rt.launch(pk.f32_to_fp8_1x128_pad, self.n_ff_exp / 128, M * TOP_K, 1, 128, 1, 1, 0, self.stream, &args_q);
                    }
                    var xf_arg = self.d_exp_a_fp8;
                    var scf_arg = self.d_exp_a_fp8_scales;
                    var args_dn = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&xf_arg), @ptrCast(&scf_arg), @ptrCast(&cnt_arg), @ptrCast(&off_arg), @ptrCast(&pt_arg), @ptrCast(&ps_arg), @ptrCast(&y_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                    const ffn_dn_func = if (lw.ffn_down_type == .Q5_0) pk.moe_grouped_fp8_1x128_q5_0 else pk.moe_grouped_fp8_1x128_iq4_nl;
                    try self.rt.launch(ffn_dn_func, (dim + 63) / 64, N_EXPERT, 1, 128, 1, 1, 0, self.stream, &args_dn);
                } else {
                    const ffn_dn_func = if (lw.ffn_down_type == .Q5_0) pk.moe_grouped_wmma_q5_0 else pk.moe_grouped_wmma_iq4_nl;
                    try self.rt.launch(ffn_dn_func, (dim + 63) / 64, N_EXPERT, 1, 128, 1, 1, 0, self.stream, &args);
                }
            } else {
                const ffn_dn_func = if (lw.ffn_down_type == .Q5_0) self.k.moe_grouped_m4_q5_0 else self.k.moe_grouped_m4_iq4_nl;
                try self.rt.launch(ffn_dn_func, (dim + 63) / 64, N_EXPERT, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }
        }
        {
            var eo_arg = self.d_p_exp_down;
            var ew_arg = self.d_p_exp_weights;
            var o_arg = self.d_p_ffn_proj;
            var d_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&eo_arg), @ptrCast(&ew_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try self.rt.launch(pk.moe_reduce_prefill_f32, (dim + 255) / 256, M, 1, 256, 1, 1, 0, self.stream, &args);
        }
        {
            var c_arg = self.d_p_ffn_proj;
            var w_arg = lw.ffn_post_conv;
            var d_arg: ?*anyopaque = null;
            var h_arg = hist_fo;
            var r_arg = self.d_p_ffn_inp;
            var o_arg = out_cur;
            var m_arg = M;
            var nc_arg = dim;
            var nh_arg: u32 = 1;
            var hc_arg = ckpt_fo;
            var cs_arg = ckpt_stride;
            var args = [_]?*anyopaque{ @ptrCast(&c_arg), @ptrCast(&w_arg), @ptrCast(&d_arg), @ptrCast(&h_arg), @ptrCast(&r_arg), @ptrCast(&o_arg), @ptrCast(&m_arg), @ptrCast(&nc_arg), @ptrCast(&nh_arg), @ptrCast(&hc_arg), @ptrCast(&cs_arg) };
            try self.rt.launch(pk.shortconv_prefill_f32, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
    }

    pub fn prefill(self: *Engine, tokens: []const u32) !u32 {
        return self.prefillFrom(tokens, 0);
    }

    pub fn prefillFrom(self: *Engine, tokens: []const u32, start_pos: u32) !u32 {
        const pk = &self.pk.?;
        const dim = self.n_embd;
        var pos: u32 = 0;
        var last_next_tok: u32 = 0;

        while (pos < tokens.len) {
            const M: u32 = @intCast(@min(1024, tokens.len - pos));
            const chunk = tokens[pos .. pos + M];
            if (pos > 0) try hip.check(self.rt.hipStreamSynchronize(self.stream));
            const abs_pos: u32 = start_pos + pos;
            self.h_stage.pos = abs_pos;
            @memcpy(self.h_stage.p_tok_ids[0..M], chunk);
            try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
            try hip.check(self.rt.hipMemcpyAsync(self.d_p_tok_ids, &self.h_stage.p_tok_ids, M * 4, hip.hipMemcpyHostToDevice, self.stream));

            {
                var e_arg = self.tok_embd;
                var id_arg = self.d_p_tok_ids;
                var o_arg = self.d_p_cur;
                var d_arg = dim;
                var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
                try self.rt.launch(pk.embed_lookup_prefill_q4_k, (dim + 255) / 256, M, 1, 256, 1, 1, 0, self.stream, &args);
            }
            try self.launchRmsNorm(self.d_p_cur, self.tok_norm, self.d_p_cur, M, dim);

            var blocks: std.ArrayList(?*anyopaque) = .empty;
            defer blocks.deinit(self.alloc);

            for (0..self.core_start) |il| {
                try self.buildLayerPrefill(il, il, M, abs_pos, &blocks, null, null);
            }

            try hip.check(self.rt.hipMemcpyAsync(self.d_p_prelude, self.d_p_cur, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
            const prelude_blocks_len = blocks.items.len;

            for (0..self.n_passes) |pass| {
                var bank: std.ArrayList(?*anyopaque) = .empty;
                defer bank.deinit(self.alloc);
                if (pass > 0) {
                    for (prelude_blocks_len + 1..blocks.items.len) |bi| {
                        try bank.append(self.alloc, blocks.items[bi]);
                    }
                    try hip.check(self.rt.hipMemcpyAsync(self.d_p_normed_blocks[7], self.d_p_cur, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
                    try hip.check(self.rt.hipMemcpyAsync(self.d_p_cur, self.d_p_prelude, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
                    blocks.shrinkRetainingCapacity(prelude_blocks_len);
                }
                for (self.core_start..self.core_end) |ip| {
                    const slot = if (pass == 0) ip else self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start);
                    if (pass == 0) {
                        try self.buildLayerPrefill(slot, ip, M, abs_pos, &blocks, null, null);
                    } else {
                        const lp = &self.loop_layers[ip - self.core_start];
                        try self.launchMixPrefill(bank.items, self.d_p_normed_blocks[7], lp.msg_query, self.d_p_msg, M, 4);
                        try self.buildLayerPrefill(slot, ip, M, abs_pos, &blocks, self.d_p_msg, lp);
                    }
                }
            }

            for (self.core_end..self.n_phys) |il| {
                try self.buildLayerPrefill(il, il, M, abs_pos, &blocks, null, null);
            }

            pos += M;

            // Compute logits only on the very last token of the entire prompt!
            if (pos == tokens.len) {
                const last_off = (M - 1) * dim * 4;
                const cur_last: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_cur.?) + last_off);
                var last_blocks: [8]?*anyopaque = @splat(null);
                for (blocks.items, 0..) |b_ptr, bi| {
                    last_blocks[bi] = @ptrFromInt(@intFromPtr(b_ptr.?) + last_off);
                }
                try self.launchMix(last_blocks[0..blocks.items.len], cur_last, self.output_res_query, self.d_cur, 1);
                try self.launchRmsNorm(self.d_cur, self.output_norm, self.d_cur, 1, dim);
                try self.launchGemv(self.output, self.output_type, self.d_cur, self.d_logits, self.n_vocab_unpadded, dim);
                {
                    var l_arg = self.d_logits;
                    var n_arg = self.n_vocab_unpadded;
                    var cap = self.final_logit_softcap;
                    var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&n_arg), @ptrCast(&cap) };
                    try self.rt.launch(self.k.logit_softcap_f32, (self.n_vocab_unpadded + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                {
                    var l_arg = self.d_logits;
                    var o_arg = self.d_out_id;
                    var n_arg = self.n_vocab_unpadded;
                    var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                    try self.rt.launch(self.k.argmax_f32, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.out_id, self.d_out_id, 4, hip.hipMemcpyDeviceToHost, self.stream));
            }
        }

        // Update d_pos = start_pos + tokens.len for subsequent decode steps
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        if (tokens.len > 0) last_next_tok = self.h_stage.out_id;
        self.h_stage.pos = start_pos + @as(u32, @intCast(tokens.len));
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        return last_next_tok;
    }

    pub fn snapshotConvHist(self: *Engine) !void {
        for (0..self.conv_hist.len) |s| {
            const dst: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_conv_hist_snap.?) + s * self.conv_hist_bytes);
            try hip.check(self.rt.hipMemcpyAsync(dst, self.conv_hist[s], self.conv_hist_bytes, hip.hipMemcpyDeviceToDevice, self.stream));
        }
    }

    pub fn restoreConvHistCheckpoint(self: *Engine, step_idx: usize) !void {
        const ckpt_bytes = self.conv_hist.len * self.conv_hist_bytes;
        const base = @intFromPtr(self.d_conv_hist_ckpts.?) + step_idx * ckpt_bytes;
        for (0..self.conv_hist.len) |s| {
            const src: ?*anyopaque = @ptrFromInt(base + s * self.conv_hist_bytes);
            try hip.check(self.rt.hipMemcpyAsync(self.conv_hist[s], src, self.conv_hist_bytes, hip.hipMemcpyDeviceToDevice, self.stream));
        }
    }

    pub fn restoreConvHist(self: *Engine) !void {
        for (0..self.conv_hist.len) |s| {
            const src: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_conv_hist_snap.?) + s * self.conv_hist_bytes);
            try hip.check(self.rt.hipMemcpyAsync(self.conv_hist[s], src, self.conv_hist_bytes, hip.hipMemcpyDeviceToDevice, self.stream));
        }
    }

    /// Run prefill layers for M <= 8 tokens at `start_pos`, optionally capturing taps [4, M, dim]
    /// and optionally computing LM head logits for all M tokens via `gemm_q6_k_m8_fn`.
    pub fn runBlock(
        self: *Engine,
        start_pos: u32,
        tokens: []const u32,
        capture_taps: bool,
        gemm_q6_k_m8_fn: ?hip.hipFunction_t,
        out_next_toks: ?[]u32,
    ) !void {
        const pk = &self.pk.?;
        const dim = self.n_embd;
        const M: u32 = @intCast(tokens.len);
        std.debug.assert(M >= 1 and M <= 8);

        self.h_stage.pos = start_pos;
        @memcpy(self.h_stage.p_tok_ids[0..M], tokens);
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_p_tok_ids, &self.h_stage.p_tok_ids, M * 4, hip.hipMemcpyHostToDevice, self.stream));
        {
            var e_arg = self.tok_embd;
            var id_arg = self.d_p_tok_ids;
            var o_arg = self.d_p_cur;
            var d_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try self.rt.launch(pk.embed_lookup_prefill_q4_k, (dim + 255) / 256, M, 1, 256, 1, 1, 0, self.stream, &args);
        }
        try self.launchRmsNorm(self.d_p_cur, self.tok_norm, self.d_p_cur, M, dim);

        var blocks: std.ArrayList(?*anyopaque) = .empty;
        defer blocks.deinit(self.alloc);
        var logical_idx: usize = 0;

        for (0..self.core_start) |il| {
            if (capture_taps and logical_idx == 5) {
                try hip.check(self.rt.hipMemcpyAsync(self.d_p_taps, self.d_p_cur, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
            }
            try self.buildLayerPrefill(il, il, M, start_pos, &blocks, null, null);
            logical_idx += 1;
        }

        try hip.check(self.rt.hipMemcpyAsync(self.d_p_prelude, self.d_p_cur, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
        const prelude_blocks_len = blocks.items.len;

        for (0..self.n_passes) |pass| {
            var bank: std.ArrayList(?*anyopaque) = .empty;
            defer bank.deinit(self.alloc);
            if (pass > 0) {
                for (prelude_blocks_len + 1..blocks.items.len) |bi| {
                    try bank.append(self.alloc, blocks.items[bi]);
                }
                try hip.check(self.rt.hipMemcpyAsync(self.d_p_normed_blocks[7], self.d_p_cur, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
                try hip.check(self.rt.hipMemcpyAsync(self.d_p_cur, self.d_p_prelude, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
                blocks.shrinkRetainingCapacity(prelude_blocks_len);
            }
            for (self.core_start..self.core_end) |ip| {
                if (capture_taps and (logical_idx == 23 or logical_idx == 41)) {
                    const tap_i: usize = if (logical_idx == 23) 1 else 2;
                    const dst: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_taps.?) + tap_i * M * dim * 4);
                    try hip.check(self.rt.hipMemcpyAsync(dst, self.d_p_cur, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
                }
                const slot = if (pass == 0) ip else self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start);
                if (pass == 0) {
                    try self.buildLayerPrefill(slot, ip, M, start_pos, &blocks, null, null);
                } else {
                    const lp = &self.loop_layers[ip - self.core_start];
                    try self.launchMixPrefill(bank.items, self.d_p_normed_blocks[7], lp.msg_query, self.d_p_msg, M, 4);
                    try self.buildLayerPrefill(slot, ip, M, start_pos, &blocks, self.d_p_msg, lp);
                }
                logical_idx += 1;
            }
        }

        for (self.core_end..self.n_phys) |il| {
            try self.buildLayerPrefill(il, il, M, start_pos, &blocks, null, null);
            logical_idx += 1;
        }

        if (capture_taps or gemm_q6_k_m8_fn != null) {
            try self.launchMixPrefill(blocks.items, self.d_p_cur, self.output_res_query, self.d_p_cur, M, 1);
            try self.launchRmsNorm(self.d_p_cur, self.output_norm, self.d_p_cur, M, dim);
            if (capture_taps) {
                const dst: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_taps.?) + 3 * M * dim * 4);
                try hip.check(self.rt.hipMemcpyAsync(dst, self.d_p_cur, M * dim * 4, hip.hipMemcpyDeviceToDevice, self.stream));
            }
        }

        if (gemm_q6_k_m8_fn) |q6_fn| {
            {
                var w_arg = self.output;
                var x_arg = self.d_p_cur;
                var y_arg = self.d_p_logits;
                var m_arg = M;
                var o_arg = self.n_vocab_unpadded;
                var i_arg = dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
                try self.rt.launch(q6_fn, (self.n_vocab_unpadded + 3) / 4, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            if (out_next_toks) |next_toks| {
                for (0..M) |m| {
                    const row_ptr: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_logits.?) + m * self.n_vocab_unpadded * 4);
                    {
                        var l_arg = row_ptr;
                        var n_arg = self.n_vocab_unpadded;
                        var cap = self.final_logit_softcap;
                        var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&n_arg), @ptrCast(&cap) };
                        try self.rt.launch(self.k.logit_softcap_f32, (self.n_vocab_unpadded + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    }
                    {
                        var l_arg = row_ptr;
                        var o_arg = self.d_out_id;
                        var n_arg = self.n_vocab_unpadded;
                        var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                        try self.rt.launch(self.k.argmax_f32, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    }
                    try hip.check(self.rt.hipMemcpyAsync(&next_toks[m], self.d_out_id, 4, hip.hipMemcpyDeviceToHost, self.stream));
                }
            }
        }
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    fn runBlockBody(self: *Engine, M: u32, gemm_q6_k_m8_fn: hip.hipFunction_t, sampled: bool) !void {
        const pk = &self.pk.?;
        const dim = self.n_embd;
        {
            var e_arg = self.tok_embd;
            var id_arg = self.d_p_tok_ids;
            var o_arg = self.d_p_cur;
            var d_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&e_arg), @ptrCast(&id_arg), @ptrCast(&o_arg), @ptrCast(&d_arg) };
            try self.rt.launch(pk.embed_lookup_prefill_q4_k, (dim + 255) / 256, M, 1, 256, 1, 1, 0, self.stream, &args);
        }
        try self.launchRmsNorm(self.d_p_cur, self.tok_norm, self.d_p_cur, M, dim);

        var blocks: std.ArrayList(?*anyopaque) = .empty;
        defer blocks.deinit(self.alloc);
        var logical_idx: usize = 0;

        const tap1: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_taps.?) + 1 * M * dim * 4);
        const tap2: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_taps.?) + 2 * M * dim * 4);
        for (0..self.core_start) |il| {
            const in_ptr = if (logical_idx == 5) self.d_p_taps else self.d_p_cur;
            const out_ptr = if (logical_idx == 4) self.d_p_taps else if (il + 1 == self.core_start) self.d_p_prelude else self.d_p_cur;
            try self.buildLayerPrefillIO(il, il, M, 0, &blocks, null, null, in_ptr, out_ptr);
            logical_idx += 1;
        }
        const prelude_blocks_len = blocks.items.len;

        for (0..self.n_passes) |pass| {
            var bank: std.ArrayList(?*anyopaque) = .empty;
            defer bank.deinit(self.alloc);
            if (pass > 0) {
                for (prelude_blocks_len + 1..blocks.items.len) |bi| {
                    try bank.append(self.alloc, blocks.items[bi]);
                }
                blocks.shrinkRetainingCapacity(prelude_blocks_len);
            }
            for (self.core_start..self.core_end) |ip| {
                const in_ptr = if (ip == self.core_start) self.d_p_prelude else if (logical_idx == 23) tap1 else if (logical_idx == 41) tap2 else self.d_p_cur;
                const out_ptr = if (logical_idx == 22) tap1 else if (logical_idx == 40) tap2 else if (pass + 1 < self.n_passes and ip + 1 == self.core_end) self.d_p_normed_blocks[7] else self.d_p_cur;
                const slot = if (pass == 0) ip else self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start);
                if (pass == 0) {
                    try self.buildLayerPrefillIO(slot, ip, M, 0, &blocks, null, null, in_ptr, out_ptr);
                } else {
                    const lp = &self.loop_layers[ip - self.core_start];
                    try self.launchMixPrefill(bank.items, self.d_p_normed_blocks[7], lp.msg_query, self.d_p_msg, M, 4);
                    try self.buildLayerPrefillIO(slot, ip, M, 0, &blocks, self.d_p_msg, lp, in_ptr, out_ptr);
                }
                logical_idx += 1;
            }
        }
        for (self.core_end..self.n_phys) |il| {
            try self.buildLayerPrefillIO(il, il, M, 0, &blocks, null, null, self.d_p_cur, self.d_p_cur);
            logical_idx += 1;
        }
        try self.launchMixPrefill(blocks.items, self.d_p_cur, self.output_res_query, self.d_p_cur, M, 1);
        const dst3: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_taps.?) + 3 * M * dim * 4);
        if (M > 4 and M <= 8) {
            {
                var x_a = self.d_p_cur; var w_a = self.output_norm; var y_a = dst3; var yq_a = self.d_p_q8_cur;
                var d_a = dim; var eps_a = self.rms_eps;
                var args = [_]?*anyopaque{ @ptrCast(&x_a), @ptrCast(&w_a), @ptrCast(&y_a), @ptrCast(&yq_a), @ptrCast(&d_a), @ptrCast(&eps_a) };
                try self.rt.launch(self.k.rmsnorm_q8_1_m8_f32, M, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            var w_arg = self.output;
            var x_arg = self.d_p_q8_cur;
            var y_arg = self.d_p_logits;
            var m_arg = M;
            var o_arg = self.n_vocab_unpadded;
            var i_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try self.rt.launch(self.k.gemm_m8_q6_k_q8_1, (self.n_vocab_unpadded + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            try self.launchRmsNorm(self.d_p_cur, self.output_norm, dst3, M, dim);
            var w_arg = self.output;
            var x_arg = dst3;
            var y_arg = self.d_p_logits;
            var m_arg = M;
            var o_arg = self.n_vocab_unpadded;
            var i_arg = dim;
            var args = [_]?*anyopaque{ @ptrCast(&w_arg), @ptrCast(&x_arg), @ptrCast(&y_arg), @ptrCast(&m_arg), @ptrCast(&o_arg), @ptrCast(&i_arg) };
            try self.rt.launch(gemm_q6_k_m8_fn, (self.n_vocab_unpadded + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        if (sampled) {
            try self.launchGpuSample(self.d_p_logits, M);
        } else {
            for (0..M) |m| {
                const row_ptr: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_logits.?) + m * self.n_vocab_unpadded * 4);
                var l_arg = row_ptr;
                var o_arg: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_verify_out_ids.?) + m * 4);
                var n_arg = self.n_vocab_unpadded;
                var args = [_]?*anyopaque{ @ptrCast(&l_arg), @ptrCast(&o_arg), @ptrCast(&n_arg) };
                try self.rt.launch(self.k.argmax_f32, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }
    }

    pub fn verifyBlockNGraph(self: *Engine, comptime M: u32, start_pos: u32, tokens: *const [M]u32, gemm_q6_k_m8_fn: hip.hipFunction_t, out_next_toks: *[M]u32) !void {
        comptime std.debug.assert(M >= 1 and M <= 8);
        if (self.verify_graph_execs[M] == null) {
            self.save_conv_ckpts = true;
            try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
            try self.runBlockBody(M, gemm_q6_k_m8_fn, false);
            try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.verify_graphs[M]));
            try hip.check(self.rt.hipGraphInstantiate(&self.verify_graph_execs[M], self.verify_graphs[M], null, null, 0));
            self.save_conv_ckpts = false;
        }
        self.h_stage.pos = start_pos;
        @memcpy(self.h_stage.p_tok_ids[0..M], tokens);
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_p_tok_ids, &self.h_stage.p_tok_ids, M * 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipGraphLaunch(self.verify_graph_execs[M], self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.verify_out_ids, self.d_verify_out_ids, M * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        @memcpy(out_next_toks, self.h_stage.verify_out_ids[0..M]);
    }

    /// Verify M tokens via HIP Graph and return softcapped logits [M * n_vocab_unpadded] for rejection sampling.
    pub fn verifyBlockNGraphLogits(self: *Engine, comptime M: u32, start_pos: u32, tokens: *const [M]u32, gemm_q6_k_m8_fn: hip.hipFunction_t, out_logits: []f32) !void {
        comptime std.debug.assert(M >= 1 and M <= 8);
        std.debug.assert(out_logits.len >= @as(usize, M) * self.n_vocab_unpadded);
        if (self.verify_graph_execs[M] == null) {
            self.save_conv_ckpts = true;
            try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
            try self.runBlockBody(M, gemm_q6_k_m8_fn, false);
            try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.verify_graphs[M]));
            try hip.check(self.rt.hipGraphInstantiate(&self.verify_graph_execs[M], self.verify_graphs[M], null, null, 0));
            self.save_conv_ckpts = false;
        }
        self.h_stage.pos = start_pos;
        @memcpy(self.h_stage.p_tok_ids[0..M], tokens);
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_p_tok_ids, &self.h_stage.p_tok_ids, M * 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipGraphLaunch(self.verify_graph_execs[M], self.stream));
        for (0..M) |m| {
            var row_ptr: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_p_logits.?) + m * self.n_vocab_unpadded * 4);
            var n_arg = self.n_vocab_unpadded;
            var cap = self.final_logit_softcap;
            var args = [_]?*anyopaque{ @ptrCast(&row_ptr), @ptrCast(&n_arg), @ptrCast(&cap) };
            try self.rt.launch(self.k.logit_softcap_f32, (self.n_vocab_unpadded + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        try hip.check(self.rt.hipMemcpyAsync(out_logits.ptr, self.d_p_logits, @as(usize, M) * self.n_vocab_unpadded * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    /// Verify M tokens + 3-pass multi-WG GPU sampler + rejection sampling inside HIP Graph (8 B D2H).
    pub fn verifyBlockNGraphSampled(
        self: *Engine,
        comptime M: u32,
        start_pos: u32,
        tokens: *const [M]u32,
        gemm_q6_k_m8_fn: hip.hipFunction_t,
        params: sampler.SamplerParams,
        recent_tokens: []const u32,
        drafts: []const u32,
        draft_probs: []const f32,
    ) !sampler.SpecVerifyResult {
        comptime std.debug.assert(M >= 1 and M <= 8);
        if (self.verify_graph_execs_sampled[M] == null) {
            try self.ensureSampleScratch();
            self.swa_n_splits = 16;
            self.save_conv_ckpts = true;
            defer {
                self.swa_n_splits = 4;
                self.save_conv_ckpts = false;
            }
            try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
            try self.runBlockBody(M, gemm_q6_k_m8_fn, true);
            try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.verify_graphs_sampled[M]));
            try hip.check(self.rt.hipGraphInstantiate(&self.verify_graph_execs_sampled[M], self.verify_graphs_sampled[M], null, null, 0));
        }
        self.prepareSampleCfg(params, recent_tokens, drafts, draft_probs, 1, @as(u64, drafts.len) + 2);
        self.h_stage.pos = start_pos;
        @memcpy(self.h_stage.p_tok_ids[0..M], tokens);
        try hip.check(self.rt.hipMemcpyAsync(self.d_sample_cfg, &self.h_stage.sample_cfg, @sizeOf(SampleCfg), hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_p_tok_ids, &self.h_stage.p_tok_ids, M * 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipGraphLaunch(self.verify_graph_execs_sampled[M], self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.sample_out, self.d_sample_out, 8, hip.hipMemcpyDeviceToHost, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        return .{
            .n_accept = self.h_stage.sample_out.n_accept,
            .next_tok = self.h_stage.sample_out.tokens[0],
        };
    }

    pub fn verifyBlock4Graph(self: *Engine, start_pos: u32, tokens: *const [4]u32, gemm_q6_k_m8_fn: hip.hipFunction_t, out_next_toks: *[4]u32) !void {
        return self.verifyBlockNGraph(4, start_pos, tokens, gemm_q6_k_m8_fn, out_next_toks);
    }

    pub fn verifyBlock8Graph(self: *Engine, start_pos: u32, tokens: *const [8]u32, gemm_q6_k_m8_fn: hip.hipFunction_t, out_next_toks: *[8]u32) !void {
        return self.verifyBlockNGraph(8, start_pos, tokens, gemm_q6_k_m8_fn, out_next_toks);
    }
};
