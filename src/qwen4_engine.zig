const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const quant_repack = @import("quant_repack.zig");
const sampler = @import("sampler.zig");

pub const Qwen4InitOptions = struct {
    full_ctx_cap: u32 = 65536,
    ple_path: ?[*:0]const u8 = null,
    mtp_path: ?[*:0]const u8 = null,
    mtp_quant_iq2_xs: bool = false,
    mtp_shortlist: u32 = 0,
    kv_kvarn: bool = false,
    fp8_prefill: bool = false,
    spin_wait: bool = (builtin.os.tag == .windows),
};

pub const WeightBuf = struct {
    ptr: ?*anyopaque = null,
    gtype: gguf.GgmlType = .Q4_K,
    rows: u32 = 0,
    cols: u32 = 0,
};

pub const Qwen4DecodeKernels = struct {
    hmod: hip.hipModule_t,
    embed_init_hc: hip.hipFunction_t,
    hc_norm_q8_1: hip.hipFunction_t,
    hc_down_act_q8_1: hip.hipFunction_t,
    hc_up_mix_q8_1: hip.hipFunction_t,
    hc_up_mix_gemv_q8_0_q8_1: hip.hipFunction_t,
    hc_post_write: hip.hipFunction_t,
    ple_dequant_q8_1: hip.hipFunction_t,
    ple_gate_conv_fuse: hip.hipFunction_t,
    gdn_conv_silu: hip.hipFunction_t,
    gdn_qk_l2norm: hip.hipFunction_t,
    gdn_recurrence_decode: hip.hipFunction_t,
    gdn_gated_rmsnorm_q8_1: hip.hipFunction_t,
    qsa_qkv_rope_store_q4_0: hip.hipFunction_t,
    qsa_qkv_rope_store_kvarn: hip.hipFunction_t,
    qsa_idx_pool_fp8: hip.hipFunction_t,
    qsa_idx_score: hip.hipFunction_t,
    qsa_idx_topk512: hip.hipFunction_t,
    qsa_sparse_flashdecode_q4_0: hip.hipFunction_t,
    qsa_sparse_flashdecode_kvarn: hip.hipFunction_t,
    qsa_sparse_combine_q8_1: hip.hipFunction_t,
    moe_router: hip.hipFunction_t,
    moe_topk: hip.hipFunction_t,
    swiglu_q8_1: hip.hipFunction_t,
    moe_reduce: hip.hipFunction_t,
    gemv_q8_0_q8_1: hip.hipFunction_t,
    gemv_q8_0_q8_1_wide: hip.hipFunction_t,
    gemv_bf16_f32: hip.hipFunction_t,
    gemv_bf16_f32_wide: hip.hipFunction_t,
    gemv_q4_k_q8_1: hip.hipFunction_t,
    gemv_q6_k_q8_1: hip.hipFunction_t,
    gemv_q5_k_q8_1: hip.hipFunction_t,
    gemv_iq4_nl_q8_1: hip.hipFunction_t,
    gemv_q4_0_q8_1: hip.hipFunction_t,
    moe_gemv_iq2_q8_1: hip.hipFunction_t,
    moe_gemv_q34_q8_1: hip.hipFunction_t,
    moe_gate_up_swiglu_q34_q8_1: hip.hipFunction_t,
    moe_down_reduce_q34_q8_1: hip.hipFunction_t,
    moe_group_sort: hip.hipFunction_t,
    moe_grouped_q34_q8_1: hip.hipFunction_t,
    scatter_shexp: hip.hipFunction_t,
    shexp_swiglu: hip.hipFunction_t,
    mtp_eh_concat_q8_1: hip.hipFunction_t,
    inc_pos: hip.hipFunction_t,
    argmax: hip.hipFunction_t,
    copy_f32: hip.hipFunction_t,
    sample_max_pass1: hip.hipFunction_t,
    sample_filter_pass2: hip.hipFunction_t,
    sample_reduce_pass3: hip.hipFunction_t,

    fn getF(rt: *const hip.HipRuntime, hmod: hip.hipModule_t, name: [*:0]const u8) !hip.hipFunction_t {
        var f: hip.hipFunction_t = null;
        try hip.check(rt.hipModuleGetFunction(&f, hmod, name));
        return f;
    }

    pub fn load(rt: *const hip.HipRuntime, path: [*:0]const u8) !Qwen4DecodeKernels {
        var hmod: hip.hipModule_t = null;
        try hip.check(rt.hipModuleLoad(&hmod, path));
        return .{
            .hmod = hmod,
            .embed_init_hc = try getF(rt, hmod, "qwen4_embed_init_hc_f32"),
            .hc_norm_q8_1 = try getF(rt, hmod, "hc_norm_q8_1_f32"),
            .hc_down_act_q8_1 = try getF(rt, hmod, "hc_down_act_q8_1_f32"),
            .hc_up_mix_q8_1 = try getF(rt, hmod, "hc_up_mix_q8_1_f32"),
            .hc_up_mix_gemv_q8_0_q8_1 = try getF(rt, hmod, "hc_up_mix_gemv_q8_0_q8_1"),
            .hc_post_write = try getF(rt, hmod, "hc_post_write_f32"),
            .ple_dequant_q8_1 = try getF(rt, hmod, "ple_dequant_16x128_q8_1_f32"),
            .ple_gate_conv_fuse = try getF(rt, hmod, "ple_gate_conv_fuse_f32"),
            .gdn_conv_silu = try getF(rt, hmod, "gdn_conv_silu_f32"),
            .gdn_qk_l2norm = try getF(rt, hmod, "gdn_qk_l2norm_f32"),
            .gdn_recurrence_decode = try getF(rt, hmod, "gdn_recurrence_decode_f32"),
            .gdn_gated_rmsnorm_q8_1 = try getF(rt, hmod, "gdn_gated_rmsnorm_q8_1_f32"),
            .qsa_qkv_rope_store_q4_0 = try getF(rt, hmod, "qsa_qkv_rope_store_q4_0"),
            .qsa_qkv_rope_store_kvarn = try getF(rt, hmod, "qsa_qkv_rope_store_kvarn"),
            .qsa_idx_pool_fp8 = try getF(rt, hmod, "qsa_idx_pool_fp8_f32"),
            .qsa_idx_score = try getF(rt, hmod, "qsa_idx_score_f32"),
            .qsa_idx_topk512 = try getF(rt, hmod, "qsa_idx_topk512_u32"),
            .qsa_sparse_flashdecode_q4_0 = try getF(rt, hmod, "qsa_sparse_flashdecode_q4_0"),
            .qsa_sparse_flashdecode_kvarn = try getF(rt, hmod, "qsa_sparse_flashdecode_kvarn"),
            .qsa_sparse_combine_q8_1 = try getF(rt, hmod, "qsa_sparse_combine_q8_1_f32"),
            .moe_router = try getF(rt, hmod, "qwen4_moe_router_f32"),
            .moe_topk = try getF(rt, hmod, "qwen4_moe_topk_f32"),
            .swiglu_q8_1 = try getF(rt, hmod, "qwen4_swiglu_q8_1_f32"),
            .moe_reduce = try getF(rt, hmod, "qwen4_moe_reduce_f32"),
            .gemv_q8_0_q8_1 = try getF(rt, hmod, "qwen4_gemv_q8_0_q8_1"),
            .gemv_q8_0_q8_1_wide = try getF(rt, hmod, "qwen4_gemv_q8_0_q8_1_wide"),
            .gemv_bf16_f32 = try getF(rt, hmod, "qwen4_gemv_bf16_f32"),
            .gemv_bf16_f32_wide = try getF(rt, hmod, "qwen4_gemv_bf16_f32_wide"),
            .gemv_q4_k_q8_1 = try getF(rt, hmod, "qwen4_gemv_q4_k_q8_1"),
            .gemv_q6_k_q8_1 = try getF(rt, hmod, "qwen4_gemv_q6_k_q8_1"),
            .gemv_q5_k_q8_1 = try getF(rt, hmod, "qwen4_gemv_q5_k_q8_1"),
            .gemv_iq4_nl_q8_1 = try getF(rt, hmod, "qwen4_gemv_iq4_nl_q8_1"),
            .gemv_q4_0_q8_1 = try getF(rt, hmod, "qwen4_gemv_q4_0_q8_1"),
            .moe_gemv_iq2_q8_1 = try getF(rt, hmod, "qwen4_moe_gemv_iq2_q8_1"),
            .moe_gemv_q34_q8_1 = try getF(rt, hmod, "qwen4_moe_gemv_q34_q8_1"),
            .moe_gate_up_swiglu_q34_q8_1 = try getF(rt, hmod, "qwen4_moe_gate_up_swiglu_q34_q8_1"),
            .moe_down_reduce_q34_q8_1 = try getF(rt, hmod, "qwen4_moe_down_reduce_q34_q8_1"),
            .moe_group_sort = try getF(rt, hmod, "qwen4_moe_group_sort_u32"),
            .moe_grouped_q34_q8_1 = try getF(rt, hmod, "qwen4_moe_grouped_q34_q8_1"),
            .scatter_shexp = try getF(rt, hmod, "qwen4_scatter_shexp_f32"),
            .shexp_swiglu = try getF(rt, hmod, "qwen4_shexp_swiglu_f32"),
            .mtp_eh_concat_q8_1 = try getF(rt, hmod, "mtp_eh_concat_q8_1_f32"),
            .inc_pos = try getF(rt, hmod, "qwen4_inc_pos_u32"),
            .argmax = try getF(rt, hmod, "qwen4_argmax_f32"),
            .copy_f32 = try getF(rt, hmod, "qwen4_copy_f32"),
            .sample_max_pass1 = try getF(rt, hmod, "qwen4_sample_max_pass1_f32"),
            .sample_filter_pass2 = try getF(rt, hmod, "qwen4_sample_filter_pass2_f32"),
            .sample_reduce_pass3 = try getF(rt, hmod, "qwen4_sample_reduce_pass3_f32"),
        };
    }
};

pub const Qwen4PrefillKernels = struct {
    hmod: hip.hipModule_t,
    gdn_wy_chunk64_wmma: hip.hipFunction_t,
    qsa_block_sparse_wmma: hip.hipFunction_t,
    gemm_f16_wmma: hip.hipFunction_t,
    gemm_f16_wmma_sm: hip.hipFunction_t,
    gemm_fp8_1x128_wmma: hip.hipFunction_t,
    moe_grouped_wmma: hip.hipFunction_t,
    moe_grouped_iq3_wmma: hip.hipFunction_t,
    f32_to_f16: hip.hipFunction_t,
    swiglu_to_f16: hip.hipFunction_t,
    dequant_soa_to_f16: hip.hipFunction_t,

    pub fn load(rt: *const hip.HipRuntime, path: [*:0]const u8) !Qwen4PrefillKernels {
        var hmod: hip.hipModule_t = null;
        try hip.check(rt.hipModuleLoad(&hmod, path));
        return .{
            .hmod = hmod,
            .gdn_wy_chunk64_wmma = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_gdn_wy_chunk64_wmma"),
            .qsa_block_sparse_wmma = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_qsa_block_sparse_wmma"),
            .gemm_f16_wmma = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_gemm_f16_wmma"),
            .gemm_f16_wmma_sm = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_gemm_f16_wmma_sm"),
            .gemm_fp8_1x128_wmma = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_gemm_fp8_1x128_wmma"),
            .moe_grouped_wmma = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_moe_grouped_wmma"),
            .moe_grouped_iq3_wmma = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_moe_grouped_iq3_wmma"),
            .f32_to_f16 = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_f32_to_f16"),
            .swiglu_to_f16 = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_swiglu_to_f16"),
            .dequant_soa_to_f16 = try Qwen4DecodeKernels.getF(rt, hmod, "qwen4_dequant_soa_to_f16"),
        };
    }
};

pub const HcWeights = struct {
    norm: ?*anyopaque = null,
    down_inject: WeightBuf = .{}, // fused [8192, 260] (or split down [8192, 256] + inject [8192, 4])
    inject_split: WeightBuf = .{},
    up: WeightBuf = .{},
    is_fused_down_inject: bool = true,
};

pub const PleWeights = struct {
    key_proj: WeightBuf = .{},
    val_proj: WeightBuf = .{},
    norm_key: ?*anyopaque = null,
    norm_query: ?*anyopaque = null,
    norm_conv: ?*anyopaque = null,
    conv_w: ?*anyopaque = null,
};

pub const Qwen4LayerWeights = struct {
    is_qsa: bool = false,
    hc_attn: HcWeights = .{},
    hc_ffn: HcWeights = .{},

    // GDN weights (30 layers)
    gdn_qkv_gate: WeightBuf = .{}, // fused [2048, 12288]
    gdn_beta_alpha: WeightBuf = .{}, // fused [2048, 64]
    gdn_conv1d: ?*anyopaque = null,
    gdn_ssm_a_neg: ?*anyopaque = null, // [32] pre-negated -exp(A_log)
    gdn_dt_bias: ?*anyopaque = null,
    gdn_ssm_norm: ?*anyopaque = null, // [128] plain w
    gdn_ssm_out: WeightBuf = .{},

    // QSA weights (10 trunk layers + blk.40 MTP)
    qsa_wq: WeightBuf = .{}, // [2048, 8192] interleaved [q_h, gate_h]
    qsa_wk: WeightBuf = .{}, // [2048, 512]
    qsa_wv: WeightBuf = .{}, // [2048, 512]
    qsa_wo: WeightBuf = .{}, // [4096, 2048]
    qsa_q_norm: ?*anyopaque = null,
    qsa_k_norm: ?*anyopaque = null,
    // QSA Block Indexer (null for blk.40 MTP)
    qsa_idx_q: WeightBuf = .{},
    qsa_idx_k: WeightBuf = .{},
    qsa_idx_q_norm: ?*anyopaque = null,
    qsa_idx_k_norm: ?*anyopaque = null,

    // MoE (256 routed + 1 shared)
    router_bf16: ?*anyopaque = null,
    shexp_gate_inp_bf16: ?*anyopaque = null,
    ffn_gate_exps: WeightBuf = .{},
    ffn_up_exps: WeightBuf = .{},
    ffn_down_exps: WeightBuf = .{},
    ffn_gate_shexp: WeightBuf = .{},
    ffn_up_shexp: WeightBuf = .{},
    ffn_down_shexp: WeightBuf = .{},
};

pub const MtpWeights = struct {
    enabled: bool = false,
    enorm: ?*anyopaque = null,
    hnorm: ?*anyopaque = null,
    eh_proj: WeightBuf = .{},
    layer: Qwen4LayerWeights = .{},
    hc_head: HcWeights = .{},
};

pub const HostStaging = struct {
    tok_ids: [256]u32 = @splat(0),
    pos: u32 = 0,
    out_ids: [4]u32 = @splat(0),
    // 288 KiB pinned staging for CPU-gathered PLE IQ4_NL rows (up to 256 tokens x 1,152 B/tok)
    ple_rows: [294912]u8 align(64) = @splat(0),
};

pub const PrefillScratch = struct {
    ready: bool = false,
    tok_ids: ?*anyopaque = null,
    R: ?*anyopaque = null,
    hc_f: ?*anyopaque = null,
    hc_fq8: ?*anyopaque = null,
    hc_down: ?*anyopaque = null,
    hc_a: ?*anyopaque = null,
    hc_aq8: ?*anyopaque = null,
    hc_inj: ?*anyopaque = null,
    hc_up: ?*anyopaque = null,
    x: ?*anyopaque = null,
    xq8: ?*anyopaque = null,
    y: ?*anyopaque = null,
    ple_e: ?*anyopaque = null,
    ple_eq8: ?*anyopaque = null,
    ple_k: ?*anyopaque = null,
    ple_v: ?*anyopaque = null,
    qkvz: ?*anyopaque = null,
    ba: ?*anyopaque = null,
    attn_o: ?*anyopaque = null,
    attn_oq8: ?*anyopaque = null,
    qsa_q: ?*anyopaque = null,
    qsa_gate: ?*anyopaque = null,
    qsa_k: ?*anyopaque = null,
    qsa_v: ?*anyopaque = null,
    qsa_ik: ?*anyopaque = null,
    topk_idx: ?*anyopaque = null,
    topk_w: ?*anyopaque = null,
    moe_gate: ?*anyopaque = null,
    moe_up: ?*anyopaque = null,
    moe_act_q8: ?*anyopaque = null,
    moe_down: ?*anyopaque = null,
    exp_off: ?*anyopaque = null,
    exp_cnt: ?*anyopaque = null,
    pair_tok: ?*anyopaque = null,
    pair_slot: ?*anyopaque = null,
    shexp_tmp: ?*anyopaque = null,
    a_f16: ?*anyopaque = null,
    w_f16: ?*anyopaque = null,
};

pub const Qwen4Engine = struct {
    rt: hip.HipRuntime,
    dk: Qwen4DecodeKernels,
    pk: ?Qwen4PrefillKernels = null,
    ps: PrefillScratch = .{},
    alloc: std.mem.Allocator,
    bundle: gguf.GgufBundle,
    cfg: gguf.Qwen4Config,
    stream: hip.hipStream_t,
    sync_event: hip.hipEvent_t = null,

    fp8_prefill: bool = false,
    spin_wait: bool = (builtin.os.tag == .windows),
    kv_kvarn: bool = false,
    zero_centered_norm: bool = true,
    full_ctx_cap: u32 = 65536,
    n_vocab: u32 = 248320,
    pos: u32 = 0,

    // PLE pageable host mmap slice (10.73 GiB in 32 GB RAM, NEVER uploaded to VRAM!)
    ple_table_host: ?[]const u8 = null,
    ple_row_bytes: usize = 72, // 128 elems IQ4_NL = 4 * 18B
    ple_prev1: u32 = 248044,
    ple_prev2: u32 = 248044,

    // Pinned mapped host token_embd.weight (~300 MiB) + GPU weights
    tok_embd: WeightBuf = .{},
    output: WeightBuf = .{},
    output_hc: HcWeights = .{},
    ple_w: PleWeights = .{},
    layers: [40]Qwen4LayerWeights = @splat(.{}),
    mtp: MtpWeights = .{},
    mtp_shortlist: u32 = 0,

    // Recurrent & KV states on GPU (30 GDN + 10 QSA + 1 PLE conv)
    gdn_states: [30]?*anyopaque = @splat(null), // [32, 128, 128] FP32 = 2 MiB each = 60 MiB
    gdn_convs: [30]?*anyopaque = @splat(null), // [3, 8192] FP32 = 96 KiB each = 2.88 MiB
    gdn_states_snap: [30]?*anyopaque = @splat(null), // Allocated on demand for MTP M=2..4 rollback
    gdn_convs_snap: [30]?*anyopaque = @splat(null),
    ple_conv_hist: ?*anyopaque = null, // [16, 4, 2048] FP32 = 512 KiB
    ple_conv_snap: ?*anyopaque = null,
    mtp_k_cache: ?*anyopaque = null, // Dense QSA KV cache for blk.40 MTP (no indexer)
    mtp_v_cache: ?*anyopaque = null,
    d_mtp_eh: ?*anyopaque = null, // [4, 4096] FP32
    d_mtp_eh_q8: ?*anyopaque = null, // [4, 128] block_q8_1_exact
    d_mtp_R: ?*anyopaque = null, // [4, 2048] FP32
    mtp_snap_ready: bool = false,
    qsa_k_caches: [10]?*anyopaque = @splat(null),
    qsa_v_caches: [10]?*anyopaque = @splat(null),
    qsa_idx_fp8: [10]?*anyopaque = @splat(null), // [ceil(ctx/4), 128] packed FP8 E4M3
    qsa_idx_pool: [10]?*anyopaque = @splat(null), // [4, 128] rolling raw ik pool

    // Aux Slot 1 (2K QSA Q4_0 KV = 11.25 MiB + 63 MiB GDN = ~74 MiB total)
    aux_initialized: bool = false,
    aux_qsa_k: [10]?*anyopaque = @splat(null),
    aux_qsa_v: [10]?*anyopaque = @splat(null),
    aux_gdn_states: [30]?*anyopaque = @splat(null),
    aux_gdn_convs: [30]?*anyopaque = @splat(null),

    // Shared scratch buffers
    d_tok_ids: ?*anyopaque = null,
    d_pos: ?*anyopaque = null,
    d_out_ids: ?*anyopaque = null,
    d_R: ?*anyopaque = null, // [4, 4, 2048] FP32
    d_hc_f: ?*anyopaque = null, // [4, 8192] FP32
    d_hc_fq8: ?*anyopaque = null, // [4, 256] block_q8_1_exact
    d_hc_down: ?*anyopaque = null, // [4, 260] FP32
    d_hc_a: ?*anyopaque = null, // [4, 256] FP32
    d_hc_aq8: ?*anyopaque = null, // [4, 8] block_q8_1_exact
    d_hc_inj: ?*anyopaque = null, // [4, 4] FP32
    d_hc_up: ?*anyopaque = null, // [4, 8192] FP32
    d_x: ?*anyopaque = null, // [4, 2048] FP32
    d_xq8: ?*anyopaque = null, // [4, 64] block_q8_1_exact
    d_y: ?*anyopaque = null, // [4, 2048] FP32
    d_ple_staged: ?*anyopaque = null, // 64 KiB device copy
    d_ple_e: ?*anyopaque = null,
    d_ple_eq8: ?*anyopaque = null,
    d_ple_k: ?*anyopaque = null,
    d_ple_v: ?*anyopaque = null,
    d_qkvz: ?*anyopaque = null, // [4, 12288] FP32
    d_ba: ?*anyopaque = null, // [4, 64] FP32
    d_attn_o: ?*anyopaque = null, // [4, 4096] FP32
    d_attn_oq8: ?*anyopaque = null, // [4, 128] block_q8_1_exact
    d_qsa_q: ?*anyopaque = null, // [4, 4096]
    d_qsa_gate: ?*anyopaque = null, // [4, 4096]
    d_qsa_k: ?*anyopaque = null, // [4, 512]
    d_qsa_v: ?*anyopaque = null, // [4, 512]
    d_qsa_iq: ?*anyopaque = null, // [4, 512]
    d_qsa_ik: ?*anyopaque = null, // [4, 128]
    d_qsa_scores: ?*anyopaque = null, // [max_blocks] FP32
    d_qsa_sel_blks: ?*anyopaque = null, // [512] u32
    d_qsa_sel_cnt: ?*anyopaque = null, // [1] u32
    d_qsa_part_o: ?*anyopaque = null, // [16, 16, 256] FP32
    d_qsa_part_m: ?*anyopaque = null, // [16, 16] FP32
    d_qsa_part_l: ?*anyopaque = null, // [16, 16] FP32
    d_topk_idx: ?*anyopaque = null, // [4, 8] u32
    d_topk_w: ?*anyopaque = null, // [4, 9] f32
    d_moe_gate: ?*anyopaque = null, // [4, 9, 512] f32
    d_moe_up: ?*anyopaque = null, // [4, 9, 512] f32
    d_moe_act_q8: ?*anyopaque = null, // [4, 9, 16] block_q8_1_exact
    d_moe_down: ?*anyopaque = null, // [4, 9, 2048] f32
    d_logits: ?*anyopaque = null, // [4, 248320] f32
    d_samp_max: ?*anyopaque = null, // [4, 32] f32
    d_samp_cval: ?*anyopaque = null, // [4, 32] f32
    d_samp_cid: ?*anyopaque = null, // [4, 32] u32

    // Unified HIP Graph (c1 decode + M=2..4 MTP verify)
    h_stage: *HostStaging = undefined,
    decode_graph: hip.hipGraph_t = null,
    decode_graph_exec: hip.hipGraphExec_t = null,
    prefill_graph_m4: hip.hipGraph_t = null,
    prefill_graph_exec_m4: hip.hipGraphExec_t = null,
    prefill_graph_wmma_128: hip.hipGraph_t = null,
    prefill_graph_exec_wmma_128: hip.hipGraphExec_t = null,
    verify_graphs: [5]hip.hipGraph_t = @splat(null),
    verify_graph_execs: [5]hip.hipGraphExec_t = @splat(null),
    mtp_draft_graphs: [2]hip.hipGraph_t = @splat(null),
    mtp_draft_graph_execs: [2]hip.hipGraphExec_t = @splat(null),
    mtp_kv_graph: hip.hipGraph_t = null,
    mtp_kv_graph_exec: hip.hipGraphExec_t = null,

    /// Audit RMSNorm mean(w) to detect zero-centred (mean ~ 0.0 -> 1 + w) vs pre-shifted (mean ~ 1.0 -> w).
    fn auditNormMean(ref: gguf.TensorRef) f32 {
        if (ref.info.ggml_type != .F32) return 1.0;
        const bytes = ref.data();
        const n = @min(bytes.len / 4, 2048);
        if (n == 0) return 1.0;
        var sum: f64 = 0.0;
        for (0..n) |i| {
            const u = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
            const f: f32 = @bitCast(u);
            sum += f;
        }
        return @floatCast(sum / @as(f64, @floatFromInt(n)));
    }

    fn uploadRaw(self: *Qwen4Engine, name: []const u8) !?*anyopaque {
        const ref = self.bundle.findTensor(name) orelse return error.MissingTensor;
        const bytes = ref.data();
        const ptr = try self.rt.alloc(bytes.len);
        try self.rt.upload(ptr, bytes);
        return ptr;
    }

    fn uploadRawOpt(self: *Qwen4Engine, name: []const u8) !?*anyopaque {
        const ref = self.bundle.findTensor(name) orelse return null;
        const bytes = ref.data();
        const ptr = try self.rt.alloc(bytes.len);
        try self.rt.upload(ptr, bytes);
        return ptr;
    }

    fn uploadF32Opt(self: *Qwen4Engine, name: []const u8) !?*anyopaque {
        const ref = self.bundle.findTensor(name) orelse return null;
        const bytes = ref.data();
        if (ref.info.ggml_type == .F32) {
            const ptr = try self.rt.alloc(bytes.len);
            try self.rt.upload(ptr, bytes);
            return ptr;
        } else if (ref.info.ggml_type == .BF16) {
            const n = bytes.len / 2;
            const f32_buf = try self.alloc.alloc(f32, n);
            defer self.alloc.free(f32_buf);
            for (0..n) |i| {
                const bf = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                f32_buf[i] = @bitCast(@as(u32, bf) << 16);
            }
            const ptr = try self.rt.alloc(n * 4);
            try self.rt.upload(ptr, std.mem.sliceAsBytes(f32_buf));
            return ptr;
        }
        const ptr = try self.rt.alloc(bytes.len);
        try self.rt.upload(ptr, bytes);
        return ptr;
    }

    fn uploadBf16Opt(self: *Qwen4Engine, name: []const u8) !?*anyopaque {
        const ref = self.bundle.findTensor(name) orelse return null;
        const bytes = ref.data();
        if (ref.info.ggml_type == .F32) {
            const bf = try quant_repack.f32SliceToBf16(self.alloc, bytes);
            defer self.alloc.free(bf);
            const ptr = try self.rt.alloc(bf.len);
            try self.rt.upload(ptr, bf);
            return ptr;
        }
        const ptr = try self.rt.alloc(bytes.len);
        try self.rt.upload(ptr, bytes);
        return ptr;
    }

    fn uploadSoA(self: *Qwen4Engine, name: []const u8) !WeightBuf {
        const ref = self.bundle.findTensor(name) orelse return error.MissingTensor;
        const bytes = ref.data();
        const soa = try quant_repack.repackToSoA(self.alloc, ref.info.ggml_type, bytes);
        defer self.alloc.free(soa);
        const ptr = try self.rt.alloc(soa.len);
        try self.rt.upload(ptr, soa);
        return .{
            .ptr = ptr,
            .gtype = ref.info.ggml_type,
            .cols = @intCast(ref.info.dims[0]),
            .rows = @intCast(ref.info.dims[1]),
        };
    }

    fn uploadSoAOpt(self: *Qwen4Engine, name: []const u8) !WeightBuf {
        if (self.bundle.findTensor(name) == null) return .{};
        return try self.uploadSoA(name);
    }

    /// Audit ssm_a sign: if positive (raw A_log), pre-compute -exp(A_log); if already negative, keep as-is.
    fn uploadSsmANeg(self: *Qwen4Engine, name: []const u8, layer_idx: usize) !?*anyopaque {
        const ref = self.bundle.findTensor(name) orelse return error.MissingTensor;
        const bytes = ref.data();
        const n = bytes.len / 4;
        const tmp = try self.alloc.alloc(f32, n);
        defer self.alloc.free(tmp);
        var pos_cnt: usize = 0;
        var sum: f64 = 0.0;
        for (0..n) |i| {
            const f: f32 = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
            tmp[i] = f;
            if (f > 0.0) pos_cnt += 1;
            sum += f;
        }
        if (pos_cnt > n / 2) {
            if (layer_idx == 0) {
                std.debug.print("[qwen4-audit] blk.0.ssm_a mean={d:.4} (>0, raw A_log) -> pre-converting to -exp(A_log)\n", .{sum / @as(f64, @floatFromInt(n))});
            }
            for (tmp) |*v| v.* = -@exp(v.*);
        } else if (layer_idx == 0) {
            std.debug.print("[qwen4-audit] blk.0.ssm_a mean={d:.4} (<=0, already -exp(A_log)) -> keeping sign\n", .{sum / @as(f64, @floatFromInt(n))});
        }
        const ptr = try self.rt.alloc(bytes.len);
        try self.rt.upload(ptr, std.mem.sliceAsBytes(tmp));
        return ptr;
    }

    fn uploadPinnedMapped(self: *Qwen4Engine, name: []const u8) !WeightBuf {
        const ref = self.bundle.findTensor(name) orelse return error.MissingTensor;
        const bytes = ref.data();
        var host_ptr: ?*anyopaque = null;
        try hip.check(self.rt.hipHostMalloc(&host_ptr, bytes.len, hip.hipHostMallocPortable | hip.hipHostMallocMapped));
        @memcpy(@as([*]u8, @ptrCast(host_ptr.?))[0..bytes.len], bytes);
        var dev_ptr: ?*anyopaque = null;
        try hip.check(self.rt.hipHostGetDevicePointer(&dev_ptr, host_ptr, 0));
        return .{
            .ptr = dev_ptr,
            .gtype = ref.info.ggml_type,
            .cols = @intCast(ref.info.dims[0]),
            .rows = @intCast(ref.info.dims[1]),
        };
    }

    pub fn init(
        alloc: std.mem.Allocator,
        model_path: [*:0]const u8,
        decode_hsaco_path: [*:0]const u8,
        opts: Qwen4InitOptions,
    ) !Qwen4Engine {
        var rt = try hip.HipRuntime.init();
        errdefer rt.deinit();
        try hip.check(rt.hipSetDevice(0));

        const dk = try Qwen4DecodeKernels.load(&rt, decode_hsaco_path);
        var stream: hip.hipStream_t = null;
        try hip.check(rt.hipStreamCreate(&stream));
        var sync_event: hip.hipEvent_t = null;
        try hip.check(rt.hipEventCreateWithFlags(&sync_event, hip.hipEventDisableTiming));

        var bundle = try gguf.GgufBundle.open(alloc, model_path, opts.ple_path, opts.mtp_path);
        errdefer bundle.close();
        const cfg = bundle.primary().parseQwen4Config();

        var h_stage_ptr: ?*anyopaque = null;
        try hip.check(rt.hipHostMalloc(&h_stage_ptr, @sizeOf(HostStaging), 0));
        const h_stage: *HostStaging = @ptrCast(@alignCast(h_stage_ptr.?));
        h_stage.* = .{};

        var eng = Qwen4Engine{
            .rt = rt,
            .dk = dk,
            .alloc = alloc,
            .bundle = bundle,
            .cfg = cfg,
            .stream = stream,
            .sync_event = sync_event,
            .fp8_prefill = opts.fp8_prefill,
            .spin_wait = opts.spin_wait,
            .kv_kvarn = opts.kv_kvarn,
            .full_ctx_cap = opts.full_ctx_cap,
            .n_vocab = cfg.vocab_size,
            .mtp_shortlist = opts.mtp_shortlist,
            .ple_prev1 = cfg.ple_eos_token_id,
            .ple_prev2 = cfg.ple_eos_token_id,
            .h_stage = h_stage,
        };

        // Audit RMSNorm zero-centring on blk.0.hc_attn_norm.weight
        if (eng.bundle.findTensor("blk.0.hc_attn_norm.weight")) |nref| {
            const mean_w = auditNormMean(nref);
            eng.zero_centered_norm = (mean_w < 0.5);
            std.debug.print("[qwen4-audit] blk.0.hc_attn_norm.weight mean={d:.4} -> zero_centered={}\n", .{ mean_w, eng.zero_centered_norm });
        }

        // Keep 10.73 GiB per_layer_token_embd.weight in pageable host mmap (ZERO GPU upload!)
        if (eng.bundle.findPleTensor("per_layer_token_embd.weight")) |pref| {
            eng.ple_table_host = pref.data();
            const cols: usize = @intCast(pref.info.dims[0]);
            eng.ple_row_bytes = (cols / pref.info.ggml_type.blockSize()) * pref.info.ggml_type.typeSize();
            std.debug.print("[qwen4] PLE table mapped in host RAM: {d} MiB ({d} B/row, type={})\n", .{
                eng.ple_table_host.?.len / (1024 * 1024), eng.ple_row_bytes, pref.info.ggml_type,
            });
        }

        // Upload pinned mapped token_embd.weight (~300 MiB) + GPU output.weight + output_hc
        eng.tok_embd = try eng.uploadPinnedMapped("token_embd.weight");
        eng.output = try eng.uploadSoA("output.weight");
        eng.output_hc = .{
            .norm = try eng.uploadRaw("output_hc_norm.weight"),
            .down_inject = try eng.uploadSoA("output_hc_down.weight"),
            .up = try eng.uploadSoA("output_hc_up.weight"),
            .is_fused_down_inject = false,
        };

        // Upload 40 trunk layers (30 GDN + 10 QSA) + Layer-2 PLE weights on blk.1
        try eng.uploadTrunkLayers();

        // Optional embedded or companion MTP (blk.40)
        if (eng.bundle.hasMtp()) {
            try eng.uploadMtpLayer(opts.mtp_quant_iq2_xs);
        }

        // Allocate recurrent states (30 GDN + 1 PLE) + 10 QSA KV/Indexer caches + scratch
        try eng.allocateStatesAndScratch();

        return eng;
    }

    fn loadHc(self: *Qwen4Engine, prefix: []const u8) !HcWeights {
        var b1: [96]u8 = undefined;
        var b2: [96]u8 = undefined;
        var b3: [96]u8 = undefined;
        var hc = HcWeights{
            .norm = try self.uploadRaw(try std.fmt.bufPrint(&b1, "{s}_norm.weight", .{prefix})),
            .up = try self.uploadSoA(try std.fmt.bufPrint(&b2, "{s}_up.weight", .{prefix})),
        };
        const fused_name = try std.fmt.bufPrint(&b3, "{s}_down_inject.weight", .{prefix});
        if (self.bundle.findTensor(fused_name) != null) {
            hc.down_inject = try self.uploadSoA(fused_name);
            hc.is_fused_down_inject = true;
        } else {
            hc.down_inject = try self.uploadSoA(try std.fmt.bufPrint(&b3, "{s}_down.weight", .{prefix}));
            hc.inject_split = try self.uploadSoAOpt(try std.fmt.bufPrint(&b2, "{s}_inject.weight", .{prefix}));
            hc.is_fused_down_inject = false;
        }
        return hc;
    }

    fn uploadTrunkLayers(self: *Qwen4Engine) !void {
        var b: [96]u8 = undefined;
        for (0..40) |l| {
            const is_qsa = self.cfg.isQsaLayer(@intCast(l));
            var lw = Qwen4LayerWeights{ .is_qsa = is_qsa };
            lw.hc_attn = try self.loadHc(try std.fmt.bufPrint(&b, "blk.{d}.hc_attn", .{l}));
            lw.hc_ffn = try self.loadHc(try std.fmt.bufPrint(&b, "blk.{d}.hc_ffn", .{l}));

            if (l == self.cfg.ple_layer) {
                self.ple_w = .{
                    .key_proj = try self.uploadSoAOpt(try std.fmt.bufPrint(&b, "blk.{d}.ple_key.weight", .{l})),
                    .val_proj = try self.uploadSoAOpt(try std.fmt.bufPrint(&b, "blk.{d}.ple_value.weight", .{l})),
                    .norm_key = try self.uploadRawOpt(try std.fmt.bufPrint(&b, "blk.{d}.ple_norm_key.weight", .{l})),
                    .norm_query = try self.uploadRawOpt(try std.fmt.bufPrint(&b, "blk.{d}.ple_norm_query.weight", .{l})),
                    .norm_conv = try self.uploadRawOpt(try std.fmt.bufPrint(&b, "blk.{d}.ple_norm_conv.weight", .{l})),
                    .conv_w = try self.uploadF32Opt(try std.fmt.bufPrint(&b, "blk.{d}.ple_conv1d.weight", .{l})),
                };
            }

            if (is_qsa) {
                lw.qsa_wq = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.attn_q.weight", .{l}));
                lw.qsa_wk = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.attn_k.weight", .{l}));
                lw.qsa_wv = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.attn_v.weight", .{l}));
                lw.qsa_wo = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.attn_output.weight", .{l}));
                lw.qsa_q_norm = try self.uploadRaw(try std.fmt.bufPrint(&b, "blk.{d}.attn_q_norm.weight", .{l}));
                lw.qsa_k_norm = try self.uploadRaw(try std.fmt.bufPrint(&b, "blk.{d}.attn_k_norm.weight", .{l}));
                lw.qsa_idx_q = try self.uploadSoAOpt(try std.fmt.bufPrint(&b, "blk.{d}.indexer.q_proj.weight", .{l}));
                lw.qsa_idx_k = try self.uploadSoAOpt(try std.fmt.bufPrint(&b, "blk.{d}.indexer.k_proj.weight", .{l}));
                lw.qsa_idx_q_norm = try self.uploadRawOpt(try std.fmt.bufPrint(&b, "blk.{d}.indexer.q_norm.weight", .{l}));
                lw.qsa_idx_k_norm = try self.uploadRawOpt(try std.fmt.bufPrint(&b, "blk.{d}.indexer.k_norm.weight", .{l}));
            } else {
                lw.gdn_qkv_gate = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.attn_qkv_gate.weight", .{l}));
                lw.gdn_beta_alpha = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ssm_beta_alpha.weight", .{l}));
                lw.gdn_conv1d = try self.uploadRaw(try std.fmt.bufPrint(&b, "blk.{d}.ssm_conv1d.weight", .{l}));
                lw.gdn_ssm_a_neg = try self.uploadSsmANeg(try std.fmt.bufPrint(&b, "blk.{d}.ssm_a", .{l}), l);
                lw.gdn_dt_bias = try self.uploadRawOpt(try std.fmt.bufPrint(&b, "blk.{d}.ssm_dt.bias", .{l}));
                lw.gdn_ssm_norm = try self.uploadRaw(try std.fmt.bufPrint(&b, "blk.{d}.ssm_norm.weight", .{l}));
                lw.gdn_ssm_out = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ssm_out.weight", .{l}));
            }

            lw.router_bf16 = try self.uploadBf16Opt(try std.fmt.bufPrint(&b, "blk.{d}.ffn_gate_inp.weight", .{l}));
            lw.shexp_gate_inp_bf16 = try self.uploadBf16Opt(try std.fmt.bufPrint(&b, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}));
            lw.ffn_gate_exps = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ffn_gate_exps.weight", .{l}));
            lw.ffn_up_exps = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ffn_up_exps.weight", .{l}));
            lw.ffn_down_exps = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ffn_down_exps.weight", .{l}));
            lw.ffn_gate_shexp = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ffn_gate_shexp.weight", .{l}));
            lw.ffn_up_shexp = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ffn_up_shexp.weight", .{l}));
            lw.ffn_down_shexp = try self.uploadSoA(try std.fmt.bufPrint(&b, "blk.{d}.ffn_down_shexp.weight", .{l}));

            self.layers[l] = lw;
        }
    }

    fn uploadSoAMaybeIq2Xs(self: *Qwen4Engine, name: []const u8, quant_iq2_xs: bool) !WeightBuf {
        if (!quant_iq2_xs) return try self.uploadSoA(name);
        const ref = self.bundle.findTensor(name) orelse return error.MissingTensor;
        const bytes = ref.data();
        const iq2 = try quant_repack.compressToIq2XsSoA(self.alloc, ref.info.ggml_type, bytes, @intCast(ref.info.numElements()));
        defer self.alloc.free(iq2);
        const ptr = try self.rt.alloc(iq2.len);
        try self.rt.upload(ptr, iq2);
        return .{
            .ptr = ptr,
            .gtype = .IQ2_XS,
            .cols = @intCast(ref.info.dims[0]),
            .rows = @intCast(ref.info.dims[1]),
        };
    }

    fn uploadMtpLayer(self: *Qwen4Engine, quant_iq2_xs: bool) !void {
        self.mtp.enabled = true;
        self.mtp.enorm = try self.uploadRawOpt("blk.40.nextn.enorm.weight") orelse try self.uploadRawOpt("nextn.enorm.weight");
        self.mtp.hnorm = try self.uploadRawOpt("blk.40.nextn.hnorm.weight") orelse try self.uploadRawOpt("nextn.hnorm.weight");
        self.mtp.eh_proj = try self.uploadSoAOpt("blk.40.nextn.eh_proj.weight");
        if (self.mtp.eh_proj.ptr == null) self.mtp.eh_proj = try self.uploadSoAOpt("nextn.eh_proj.weight");

        var lw = Qwen4LayerWeights{ .is_qsa = true };
        lw.hc_attn = try self.loadHc("blk.40.hc_attn");
        lw.hc_ffn = try self.loadHc("blk.40.hc_ffn");
        lw.qsa_wq = try self.uploadSoA("blk.40.attn_q.weight");
        lw.qsa_wk = try self.uploadSoA("blk.40.attn_k.weight");
        lw.qsa_wv = try self.uploadSoA("blk.40.attn_v.weight");
        lw.qsa_wo = try self.uploadSoA("blk.40.attn_output.weight");
        lw.qsa_q_norm = try self.uploadRaw("blk.40.attn_q_norm.weight");
        lw.qsa_k_norm = try self.uploadRaw("blk.40.attn_k_norm.weight");
        // No QSA indexer cache for blk.40 MTP (dense causal)
        lw.router_bf16 = try self.uploadBf16Opt("blk.40.ffn_gate_inp.weight");
        lw.shexp_gate_inp_bf16 = try self.uploadBf16Opt("blk.40.ffn_gate_inp_shexp.weight");
        lw.ffn_gate_exps = try self.uploadSoAMaybeIq2Xs("blk.40.ffn_gate_exps.weight", quant_iq2_xs);
        lw.ffn_up_exps = try self.uploadSoAMaybeIq2Xs("blk.40.ffn_up_exps.weight", quant_iq2_xs);
        lw.ffn_down_exps = try self.uploadSoAMaybeIq2Xs("blk.40.ffn_down_exps.weight", quant_iq2_xs);
        lw.ffn_gate_shexp = try self.uploadSoA("blk.40.ffn_gate_shexp.weight");
        lw.ffn_up_shexp = try self.uploadSoA("blk.40.ffn_up_shexp.weight");
        lw.ffn_down_shexp = try self.uploadSoA("blk.40.ffn_down_shexp.weight");
        self.mtp.layer = lw;
        self.mtp.hc_head = try self.loadHc("blk.40.nextn.hc_head");

        const kv_bytes: usize = @as(usize, self.full_ctx_cap) * 2 * 8 * 18;
        self.mtp_k_cache = try self.rt.alloc(kv_bytes);
        self.mtp_v_cache = try self.rt.alloc(kv_bytes);
        self.d_mtp_eh = try self.rt.alloc(4 * 4096 * 4);
        self.d_mtp_eh_q8 = try self.rt.alloc(4 * 128 * 40);
        self.d_mtp_R = try self.rt.alloc(4 * 2048 * 4);
        if (quant_iq2_xs) {
            std.debug.print("[qwen4] MTP blk.40 loaded with load-time IQ2_XS expert compression (~265 MiB)\n", .{});
        }
    }

    fn allocateStatesAndScratch(self: *Qwen4Engine) !void {
        const gdn_s_bytes: usize = 32 * 128 * 128 * 4; // 2 MiB per GDN layer
        const gdn_c_bytes: usize = 3 * 8192 * 4; // 96 KiB per GDN layer
        for (0..30) |i| {
            self.gdn_states[i] = try self.rt.alloc(gdn_s_bytes);
            self.gdn_convs[i] = try self.rt.alloc(gdn_c_bytes);
            try hip.check(self.rt.hipMemset(self.gdn_states[i], 0, gdn_s_bytes));
            try hip.check(self.rt.hipMemset(self.gdn_convs[i], 0, gdn_c_bytes));
        }
        self.ple_conv_hist = try self.rt.alloc(16 * 4 * 2048 * 4);
        try hip.check(self.rt.hipMemset(self.ple_conv_hist, 0, 16 * 4 * 2048 * 4));

        // 10 QSA KV caches: Q4_0 = 18B/32 elems = 288B/tok/layer; KVarN = 10B/32 elems = 160B/tok/layer
        const blk_bytes: usize = if (self.kv_kvarn) 10 else 18;
        const kv_bytes: usize = @as(usize, self.full_ctx_cap) * 2 * 8 * blk_bytes;
        const max_idx_blocks: usize = (@as(usize, self.full_ctx_cap) + 3) / 4;
        for (0..10) |i| {
            self.qsa_k_caches[i] = try self.rt.alloc(kv_bytes);
            self.qsa_v_caches[i] = try self.rt.alloc(kv_bytes);
            self.qsa_idx_fp8[i] = try self.rt.alloc(max_idx_blocks * 128);
            self.qsa_idx_pool[i] = try self.rt.alloc(4 * 128 * 4);
            try hip.check(self.rt.hipMemset(self.qsa_idx_pool[i], 0, 4 * 128 * 4));
        }

        // Scratch buffers (sized for M <= 4 verify/decode)
        self.d_tok_ids = try self.rt.alloc(4 * 4);
        self.d_pos = try self.rt.alloc(4);
        self.d_out_ids = try self.rt.alloc(4 * 4);
        self.d_R = try self.rt.alloc(4 * 4 * 2048 * 4);
        self.d_hc_f = try self.rt.alloc(4 * 8192 * 4);
        self.d_hc_fq8 = try self.rt.alloc(4 * 256 * 40);
        self.d_hc_down = try self.rt.alloc(4 * 260 * 4);
        self.d_hc_a = try self.rt.alloc(4 * 256 * 4);
        self.d_hc_aq8 = try self.rt.alloc(4 * 8 * 40);
        self.d_hc_inj = try self.rt.alloc(4 * 4 * 4);
        self.d_hc_up = try self.rt.alloc(4 * 8192 * 4);
        self.d_x = try self.rt.alloc(4 * 2048 * 4);
        self.d_xq8 = try self.rt.alloc(4 * 64 * 40);
        self.d_y = try self.rt.alloc(4 * 2048 * 4);
        self.d_ple_staged = try self.rt.alloc(294912);
        self.d_ple_e = try self.rt.alloc(4 * 2048 * 4);
        self.d_ple_eq8 = try self.rt.alloc(4 * 64 * 40);
        self.d_ple_k = try self.rt.alloc(4 * 8192 * 4);
        self.d_ple_v = try self.rt.alloc(4 * 8192 * 4);
        self.d_qkvz = try self.rt.alloc(4 * 12288 * 4);
        self.d_ba = try self.rt.alloc(4 * 64 * 4);
        self.d_attn_o = try self.rt.alloc(4 * 4096 * 4);
        self.d_attn_oq8 = try self.rt.alloc(4 * 128 * 40);
        self.d_qsa_q = try self.rt.alloc(4 * 4096 * 4);
        self.d_qsa_gate = try self.rt.alloc(4 * 4096 * 4);
        self.d_qsa_k = try self.rt.alloc(4 * 512 * 4);
        self.d_qsa_v = try self.rt.alloc(4 * 512 * 4);
        self.d_qsa_iq = try self.rt.alloc(4 * 512 * 4);
        self.d_qsa_ik = try self.rt.alloc(4 * 128 * 4);
        self.d_qsa_scores = try self.rt.alloc(max_idx_blocks * 4);
        self.d_qsa_sel_blks = try self.rt.alloc(512 * 4);
        self.d_qsa_sel_cnt = try self.rt.alloc(4);
        self.d_qsa_part_o = try self.rt.alloc(4 * 16 * 16 * 256 * 4);
        self.d_qsa_part_m = try self.rt.alloc(4 * 16 * 16 * 4);
        self.d_qsa_part_l = try self.rt.alloc(4 * 16 * 16 * 4);
        self.d_topk_idx = try self.rt.alloc(4 * 8 * 4);
        self.d_topk_w = try self.rt.alloc(4 * 9 * 4);
        self.d_moe_gate = try self.rt.alloc(4 * 9 * 512 * 4);
        self.d_moe_up = try self.rt.alloc(4 * 9 * 512 * 4);
        self.d_moe_act_q8 = try self.rt.alloc(4 * 9 * 16 * 40);
        self.d_moe_down = try self.rt.alloc(4 * 9 * 2048 * 4);
        self.d_logits = try self.rt.alloc(4 * @as(usize, self.n_vocab) * 4);
        self.d_samp_max = try self.rt.alloc(4 * 32 * 4);
        self.d_samp_cval = try self.rt.alloc(4 * 32 * 4);
        self.d_samp_cid = try self.rt.alloc(4 * 32 * 4);
    }

    pub fn initPrefill(self: *Qwen4Engine, prefill_hsaco_path: [*:0]const u8) !void {
        self.pk = try Qwen4PrefillKernels.load(&self.rt, prefill_hsaco_path);
        const C: usize = 256;
        self.ps = .{
            .ready = true,
            .tok_ids = try self.rt.alloc(C * 4),
            .R = try self.rt.alloc(C * 4 * 2048 * 4),
            .hc_f = try self.rt.alloc(C * 8192 * 4),
            .hc_fq8 = try self.rt.alloc(C * 256 * 40),
            .hc_down = try self.rt.alloc(C * 260 * 4),
            .hc_a = try self.rt.alloc(C * 256 * 4),
            .hc_aq8 = try self.rt.alloc(C * 8 * 40),
            .hc_inj = try self.rt.alloc(C * 4 * 4),
            .hc_up = try self.rt.alloc(C * 8192 * 4),
            .x = try self.rt.alloc(C * 2048 * 4),
            .xq8 = try self.rt.alloc(C * 64 * 40),
            .y = try self.rt.alloc(C * 2048 * 4),
            .ple_e = try self.rt.alloc(C * 2048 * 4),
            .ple_eq8 = try self.rt.alloc(C * 64 * 40),
            .ple_k = try self.rt.alloc(C * 8192 * 4),
            .ple_v = try self.rt.alloc(C * 2048 * 4),
            .qkvz = try self.rt.alloc(C * 12288 * 4),
            .ba = try self.rt.alloc(C * 64 * 4),
            .attn_o = try self.rt.alloc(C * 4096 * 4),
            .attn_oq8 = try self.rt.alloc(C * 128 * 40),
            .qsa_q = try self.rt.alloc(C * 4096 * 4),
            .qsa_gate = try self.rt.alloc(C * 4096 * 4),
            .qsa_k = try self.rt.alloc(C * 512 * 4),
            .qsa_v = try self.rt.alloc(C * 512 * 4),
            .qsa_ik = try self.rt.alloc(C * 128 * 4),
            .topk_idx = try self.rt.alloc(C * 8 * 4),
            .topk_w = try self.rt.alloc(C * 9 * 4),
            .moe_gate = try self.rt.alloc(C * 9 * 512 * 4),
            .moe_up = try self.rt.alloc(C * 9 * 512 * 4),
            .moe_act_q8 = try self.rt.alloc(C * 9 * 16 * 40),
            .moe_down = try self.rt.alloc(C * 9 * 2048 * 4),
            .exp_off = try self.rt.alloc(256 * 4),
            .exp_cnt = try self.rt.alloc(256 * 4),
            .pair_tok = try self.rt.alloc(C * 8 * 4),
            .pair_slot = try self.rt.alloc(C * 8 * 4),
            .shexp_tmp = try self.rt.alloc(C * 2048 * 4),
            .a_f16 = try self.rt.alloc(C * 8192 * 2),
            .w_f16 = try self.rt.alloc(12288 * 2048 * 2),
        };
    }

    /// Initialize isolated Aux Slot 1 (2K QSA Q4_0 KV = 11.25 MiB + 63 MiB GDN = ~74 MiB).
    pub fn initAuxSlot(self: *Qwen4Engine) !void {
        if (self.aux_initialized) return;
        const gdn_s_bytes: usize = 32 * 128 * 128 * 4;
        const gdn_c_bytes: usize = 3 * 8192 * 4;
        for (0..30) |i| {
            self.aux_gdn_states[i] = try self.rt.alloc(gdn_s_bytes);
            self.aux_gdn_convs[i] = try self.rt.alloc(gdn_c_bytes);
            try hip.check(self.rt.hipMemset(self.aux_gdn_states[i], 0, gdn_s_bytes));
            try hip.check(self.rt.hipMemset(self.aux_gdn_convs[i], 0, gdn_c_bytes));
        }
        const blk_bytes: usize = if (self.kv_kvarn) 10 else 18;
        const kv_bytes: usize = 2048 * 2 * 8 * blk_bytes;
        for (0..10) |i| {
            self.aux_qsa_k[i] = try self.rt.alloc(kv_bytes);
            self.aux_qsa_v[i] = try self.rt.alloc(kv_bytes);
        }
        self.aux_initialized = true;
    }

    pub fn vramUsedMiB(self: *const Qwen4Engine) !usize {
        var free_b: usize = 0;
        var total_b: usize = 0;
        try hip.check(self.rt.hipMemGetInfo(&free_b, &total_b));
        return (total_b - free_b) / (1024 * 1024);
    }

    pub fn resetState(self: *Qwen4Engine) !void {
        self.pos = 0;
        self.ple_prev1 = self.cfg.ple_eos_token_id;
        self.ple_prev2 = self.cfg.ple_eos_token_id;
        const gdn_s_bytes: usize = 32 * 128 * 128 * 4;
        const gdn_c_bytes: usize = 3 * 8192 * 4;
        for (0..30) |i| {
            try hip.check(self.rt.hipMemsetAsync(self.gdn_states[i], 0, gdn_s_bytes, self.stream));
            try hip.check(self.rt.hipMemsetAsync(self.gdn_convs[i], 0, gdn_c_bytes, self.stream));
        }
        try hip.check(self.rt.hipMemsetAsync(self.ple_conv_hist, 0, 16 * 4 * 2048 * 4, self.stream));
        for (0..10) |i| {
            try hip.check(self.rt.hipMemsetAsync(self.qsa_idx_pool[i], 0, 4 * 128 * 4, self.stream));
        }
        self.h_stage.pos = 0;
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    pub fn setPos(self: *Qwen4Engine, new_pos: u32) !void {
        self.pos = new_pos;
        self.h_stage.pos = new_pos;
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    /// Total host checkpoint size for GDN (62.88 MiB) + PLE conv (0.5 MiB) + 2-tok PLE history.
    pub fn totalStateBytes(self: *const Qwen4Engine) usize {
        _ = self;
        return 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 4) + 16 * 4 * 2048 * 4 + 8;
    }

    pub fn saveStateHost(self: *Qwen4Engine, dst: []u8) !void {
        var off: usize = 0;
        const gdn_s_bytes: usize = 32 * 128 * 128 * 4;
        const gdn_c_bytes: usize = 3 * 8192 * 4;
        for (0..30) |i| {
            try hip.check(self.rt.hipMemcpyAsync(dst.ptr + off, self.gdn_states[i], gdn_s_bytes, hip.hipMemcpyDeviceToHost, self.stream));
            off += gdn_s_bytes;
            try hip.check(self.rt.hipMemcpyAsync(dst.ptr + off, self.gdn_convs[i], gdn_c_bytes, hip.hipMemcpyDeviceToHost, self.stream));
            off += gdn_c_bytes;
        }
        const ple_bytes: usize = 16 * 4 * 2048 * 4;
        try hip.check(self.rt.hipMemcpyAsync(dst.ptr + off, self.ple_conv_hist, ple_bytes, hip.hipMemcpyDeviceToHost, self.stream));
        off += ple_bytes;
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        std.mem.writeInt(u32, dst[off..][0..4], self.ple_prev1, .little);
        std.mem.writeInt(u32, dst[off + 4 ..][0..4], self.ple_prev2, .little);
    }

    pub fn restoreStateHost(self: *Qwen4Engine, src: []const u8) !void {
        var off: usize = 0;
        const gdn_s_bytes: usize = 32 * 128 * 128 * 4;
        const gdn_c_bytes: usize = 3 * 8192 * 4;
        for (0..30) |i| {
            try hip.check(self.rt.hipMemcpyAsync(self.gdn_states[i], src.ptr + off, gdn_s_bytes, hip.hipMemcpyHostToDevice, self.stream));
            off += gdn_s_bytes;
            try hip.check(self.rt.hipMemcpyAsync(self.gdn_convs[i], src.ptr + off, gdn_c_bytes, hip.hipMemcpyHostToDevice, self.stream));
            off += gdn_c_bytes;
        }
        const ple_bytes: usize = 16 * 4 * 2048 * 4;
        try hip.check(self.rt.hipMemcpyAsync(self.ple_conv_hist, src.ptr + off, ple_bytes, hip.hipMemcpyHostToDevice, self.stream));
        off += ple_bytes;
        self.ple_prev1 = std.mem.readInt(u32, src[off..][0..4], .little);
        self.ple_prev2 = std.mem.readInt(u32, src[off + 4 ..][0..4], .little);
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
    }

    /// CPU-gather 16 PLE IQ4_NL rows (1,152 B/tok) from pageable host mmap into 64 KiB pinned staging.
    fn gatherPleRowsHost(self: *Qwen4Engine, tokens: []const u32) usize {
        const ple_table = self.ple_table_host orelse return 0;
        const row_b = self.ple_row_bytes;
        var p1 = self.ple_prev1;
        var p2 = self.ple_prev2;
        var dst_off: usize = 0;
        for (tokens, 0..) |tok, idx| {
            const rows = quant_repack.computePleRows(
                tok,
                p1,
                p2,
                self.pos + idx,
                self.cfg.ple_eos_token_id,
                self.cfg.ple_layer_multipliers,
                self.cfg.ple_head_vocab_sizes,
                self.cfg.ple_head_offsets,
            );
            for (rows) |r| {
                const byte_off: usize = @intCast(r * row_b);
                if (byte_off + row_b <= ple_table.len and dst_off + row_b <= self.h_stage.ple_rows.len) {
                    @memcpy(self.h_stage.ple_rows[dst_off .. dst_off + row_b], ple_table[byte_off .. byte_off + row_b]);
                } else if (dst_off + row_b <= self.h_stage.ple_rows.len) {
                    @memset(self.h_stage.ple_rows[dst_off .. dst_off + row_b], 0);
                }
                dst_off += row_b;
            }
            p2 = p1;
            p1 = tok;
        }
        return dst_off;
    }

    fn launchDenseGemv(self: *Qwen4Engine, w: WeightBuf, x_q8: ?*anyopaque, x_f32: ?*anyopaque, y: ?*anyopaque, m: u32, out_dim: u32, in_dim: u32) !void {
        var w_a = w.ptr;
        var y_a = y;
        var m_a = m;
        var o_a = out_dim;
        var i_a = in_dim;
        switch (w.gtype) {
            .BF16 => {
                var x_a = x_f32;
                var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&x_a), @ptrCast(&y_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
                if (out_dim <= 512 and in_dim >= 1024) {
                    try self.rt.launch(self.dk.gemv_bf16_f32_wide, (out_dim + 7) / 8, 1, 1, 256, 1, 1, 0, self.stream, &args);
                } else {
                    try self.rt.launch(self.dk.gemv_bf16_f32, (out_dim + 63) / 64, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
            },
            .Q8_0 => {
                var x_a = x_q8;
                var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&x_a), @ptrCast(&y_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
                if (out_dim <= 512 and in_dim >= 2048) {
                    try self.rt.launch(self.dk.gemv_q8_0_q8_1_wide, (out_dim + 7) / 8, 1, 1, 256, 1, 1, 0, self.stream, &args);
                } else {
                    try self.rt.launch(self.dk.gemv_q8_0_q8_1, (out_dim + 63) / 64, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
            },
            .IQ4_NL => {
                var x_a = x_q8;
                var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&x_a), @ptrCast(&y_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
                try self.rt.launch(self.dk.gemv_iq4_nl_q8_1, (out_dim + 63) / 64, 1, 1, 256, 1, 1, 0, self.stream, &args);
            },
            .Q4_0 => {
                var x_a = x_q8;
                var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&x_a), @ptrCast(&y_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
                try self.rt.launch(self.dk.gemv_q4_0_q8_1, (out_dim + 63) / 64, 1, 1, 256, 1, 1, 0, self.stream, &args);
            },
            .Q6_K => {
                var x_a = x_q8;
                var tr_a: u32 = if (w.rows > 0) w.rows else out_dim;
                var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&x_a), @ptrCast(&y_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&tr_a) };
                try self.rt.launch(self.dk.gemv_q6_k_q8_1, (out_dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
            },
            .Q5_K => {
                var x_a = x_q8;
                var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&x_a), @ptrCast(&y_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
                try self.rt.launch(self.dk.gemv_q5_k_q8_1, (out_dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
            },
            else => {
                var x_a = x_q8;
                var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&x_a), @ptrCast(&y_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
                try self.rt.launch(self.dk.gemv_q4_k_q8_1, (out_dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
            },
        }
    }

    fn launchHcPre(self: *Qwen4Engine, hc: HcWeights, m: u32) !void {
        const dim: u32 = self.cfg.hidden_size;
        const hc_c: u32 = self.cfg.hc_count;
        const lr: u32 = self.cfg.hc_lowrank;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;
        {
            var r_a = self.d_R; var w_a = hc.norm; var f_a = self.d_hc_f; var q_a = self.d_hc_fq8;
            var d_a = dim; var h_a = hc_c; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
            var args = [_]?*anyopaque{ @ptrCast(&r_a), @ptrCast(&w_a), @ptrCast(&f_a), @ptrCast(&q_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&e_a), @ptrCast(&z_a) };
            try self.rt.launch(self.dk.hc_norm_q8_1, hc_c, m, 1, 256, 1, 1, 0, self.stream, &args);
        }
        const out_down: u32 = if (hc.is_fused_down_inject) (lr + hc_c) else lr;
        try self.launchDenseGemv(hc.down_inject, self.d_hc_fq8, self.d_hc_f, self.d_hc_down, m, out_down, hc_c * dim);
        if (!hc.is_fused_down_inject and hc.inject_split.ptr != null) {
            const inj_dst: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_hc_down.?) + @as(usize, lr) * 4);
            try self.launchDenseGemv(hc.inject_split, self.d_hc_fq8, self.d_hc_f, inj_dst, m, hc_c, hc_c * dim);
        }
        {
            var di_a = self.d_hc_down; var a_a = self.d_hc_a; var aq_a = self.d_hc_aq8; var inj_a = self.d_hc_inj;
            var lr_a = lr; var hc_a = hc_c; var st_a: u32 = out_down;
            var args = [_]?*anyopaque{ @ptrCast(&di_a), @ptrCast(&a_a), @ptrCast(&aq_a), @ptrCast(&inj_a), @ptrCast(&lr_a), @ptrCast(&hc_a), @ptrCast(&st_a) };
            try self.rt.launch(self.dk.hc_down_act_q8_1, 1, m, 1, 256, 1, 1, 0, self.stream, &args);
        }
        if (hc.up.gtype == .Q8_0) {
            var w_a = hc.up.ptr; var a_a = self.d_hc_aq8; var f_a = self.d_hc_f;
            var x_a = self.d_x; var xq_a = self.d_xq8;
            var m_a = m; var d_a = dim; var h_a = hc_c; var lr_a = lr;
            var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&a_a), @ptrCast(&f_a), @ptrCast(&x_a), @ptrCast(&xq_a), @ptrCast(&m_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&lr_a) };
            try self.rt.launch(self.dk.hc_up_mix_gemv_q8_0_q8_1, (dim + 31) / 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            try self.launchDenseGemv(hc.up, self.d_hc_aq8, self.d_hc_a, self.d_hc_up, m, hc_c * dim, lr);
            {
                var u_a = self.d_hc_up; var f_a = self.d_hc_f; var x_a = self.d_x; var xq_a = self.d_xq8;
                var d_a = dim; var h_a = hc_c;
                var args = [_]?*anyopaque{ @ptrCast(&u_a), @ptrCast(&f_a), @ptrCast(&x_a), @ptrCast(&xq_a), @ptrCast(&d_a), @ptrCast(&h_a) };
                try self.rt.launch(self.dk.hc_up_mix_q8_1, (dim + 255) / 256, m, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }
    }

    fn launchHcPost(self: *Qwen4Engine, m: u32) !void {
        var r_a = self.d_R; var y_a = self.d_y; var inj_a = self.d_hc_inj;
        var d_a = self.cfg.hidden_size; var h_a = self.cfg.hc_count;
        var args = [_]?*anyopaque{ @ptrCast(&r_a), @ptrCast(&y_a), @ptrCast(&inj_a), @ptrCast(&d_a), @ptrCast(&h_a) };
        try self.rt.launch(self.dk.hc_post_write, (self.cfg.hidden_size + 255) / 256, self.cfg.hc_count, m, 256, 1, 1, 0, self.stream, &args);
    }

    fn launchMoeBlock(self: *Qwen4Engine, lw: *const Qwen4LayerWeights, m: u32) !void {
        const dim = self.cfg.hidden_size;
        const ffn = self.cfg.expert_ffn_dim;
        {
            var wr_a = lw.router_bf16; var x_a = self.d_x; var rl_a = self.d_hc_down;
            var m_a = m; var o_a: u32 = self.cfg.n_expert; var i_a = dim;
            var gargs = [_]?*anyopaque{ @ptrCast(&wr_a), @ptrCast(&x_a), @ptrCast(&rl_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
            try self.rt.launch(self.dk.gemv_bf16_f32_wide, (self.cfg.n_expert + 7) / 8, 1, 1, 256, 1, 1, 0, self.stream, &gargs);

            var ws_a = lw.shexp_gate_inp_bf16;
            var ti_a = self.d_topk_idx; var tw_a = self.d_topk_w;
            var d_a = dim; var np_a: u32 = if (self.cfg.norm_topk_prob) 1 else 0;
            var args = [_]?*anyopaque{ @ptrCast(&rl_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&tw_a), @ptrCast(&d_a), @ptrCast(&np_a) };
            try self.rt.launch(self.dk.moe_topk, 1, m, 1, 256, 1, 1, 0, self.stream, &args);
        }
        const can_fuse_gu = (lw.ffn_gate_exps.gtype == lw.ffn_up_exps.gtype and
            lw.ffn_gate_shexp.gtype == lw.ffn_up_shexp.gtype and
            (lw.ffn_gate_exps.gtype == .IQ3_S or lw.ffn_gate_exps.gtype == .IQ3_XXS) and
            lw.ffn_gate_shexp.gtype == .Q5_K);
        if (can_fuse_gu) {
            var wge_a = lw.ffn_gate_exps.ptr; var wgs_a = lw.ffn_gate_shexp.ptr;
            var wue_a = lw.ffn_up_exps.ptr; var wus_a = lw.ffn_up_shexp.ptr;
            var x_a = self.d_xq8; var ti_a = self.d_topk_idx; var yq_a = self.d_moe_act_q8;
            var f_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
            var ge_a: u32 = @intFromEnum(lw.ffn_gate_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_gate_shexp.gtype);
            var args = [_]?*anyopaque{ @ptrCast(&wge_a), @ptrCast(&wgs_a), @ptrCast(&wue_a), @ptrCast(&wus_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&yq_a), @ptrCast(&f_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a) };
            try self.rt.launch(self.dk.moe_gate_up_swiglu_q34_q8_1, (ffn + 31) / 32, 9, m, 256, 1, 1, 0, self.stream, &args);
        } else {
            const use_iq2_g = (lw.ffn_gate_exps.gtype == .IQ2_XXS or lw.ffn_gate_exps.gtype == .IQ2_XS or lw.ffn_gate_exps.gtype == .IQ2_S or lw.ffn_gate_exps.gtype == .Q2_K);
            const fn_gu = if (use_iq2_g) self.dk.moe_gemv_iq2_q8_1 else self.dk.moe_gemv_q34_q8_1;
            {
                var we_a = lw.ffn_gate_exps.ptr; var ws_a = lw.ffn_gate_shexp.ptr; var x_a = self.d_xq8;
                var ti_a = self.d_topk_idx; var y_a = self.d_moe_gate;
                var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_gate_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_gate_shexp.gtype);
                var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a), @ptrCast(&xps_a) };
                try self.rt.launch(fn_gu, (ffn + 31) / 32, 9, m, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_up_exps.ptr; var ws_a = lw.ffn_up_shexp.ptr; var x_a = self.d_xq8;
                var ti_a = self.d_topk_idx; var y_a = self.d_moe_up;
                var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_up_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_up_shexp.gtype);
                var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a), @ptrCast(&xps_a) };
                try self.rt.launch(fn_gu, (ffn + 31) / 32, 9, m, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var g_a = self.d_moe_gate; var u_a = self.d_moe_up; var q_a = self.d_moe_act_q8; var f_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&g_a), @ptrCast(&u_a), @ptrCast(&q_a), @ptrCast(&f_a) };
                try self.rt.launch(self.dk.swiglu_q8_1, (ffn + 255) / 256, 9, m, 256, 1, 1, 0, self.stream, &args);
            }
        }
        const can_fuse_dn = ((lw.ffn_down_exps.gtype == .IQ3_S or lw.ffn_down_exps.gtype == .IQ3_XXS) and lw.ffn_down_shexp.gtype == .Q5_K);
        if (can_fuse_dn) {
            var we_a = lw.ffn_down_exps.ptr; var ws_a = lw.ffn_down_shexp.ptr; var x_a = self.d_moe_act_q8;
            var ti_a = self.d_topk_idx; var tw_a = self.d_topk_w; var y_a = self.d_y;
            var o_a = dim; var i_a = ffn; var ne_a = self.cfg.n_expert;
            var ge_a: u32 = @intFromEnum(lw.ffn_down_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_down_shexp.gtype);
            var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&tw_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a) };
            try self.rt.launch(self.dk.moe_down_reduce_q34_q8_1, (dim + 15) / 16, m, 1, 256, 1, 1, 0, self.stream, &args);
        } else {
            const use_iq2_d = (lw.ffn_down_exps.gtype == .IQ2_XXS or lw.ffn_down_exps.gtype == .IQ2_XS or lw.ffn_down_exps.gtype == .IQ2_S or lw.ffn_down_exps.gtype == .Q2_K);
            const fn_dn = if (use_iq2_d) self.dk.moe_gemv_iq2_q8_1 else self.dk.moe_gemv_q34_q8_1;
            {
                var we_a = lw.ffn_down_exps.ptr; var ws_a = lw.ffn_down_shexp.ptr; var x_a = self.d_moe_act_q8;
                var ti_a = self.d_topk_idx; var y_a = self.d_moe_down;
                var o_a = dim; var i_a = ffn; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_down_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_down_shexp.gtype);
                var xps_a: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a), @ptrCast(&xps_a) };
                try self.rt.launch(fn_dn, (dim + 31) / 32, 9, m, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var e_a = self.d_moe_down; var tw_a = self.d_topk_w; var y_a = self.d_y; var d_a = dim;
                var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&tw_a), @ptrCast(&y_a), @ptrCast(&d_a) };
                try self.rt.launch(self.dk.moe_reduce, (dim + 255) / 256, m, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }
    }

    fn buildTrunkForward(self: *Qwen4Engine, m: u32, compute_logits: bool) !void {
        const dim = self.cfg.hidden_size;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;
        {
            var e_a = self.tok_embd.ptr; var t_a = self.d_tok_ids; var r_a = self.d_R;
            var d_a = dim; var h_a = self.cfg.hc_count; var g_a: u32 = @intFromEnum(self.tok_embd.gtype);
            var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&t_a), @ptrCast(&r_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&g_a) };
            try self.rt.launch(self.dk.embed_init_hc, (dim + 255) / 256, m, 1, 256, 1, 1, 0, self.stream, &args);
        }

        var gdn_i: usize = 0;
        var qsa_i: usize = 0;
        for (0..40) |l| {
            const lw = &self.layers[l];

            // Layer-2 N-gram PLE (blk.1, before hc_attn)
            if (l == self.cfg.ple_layer and self.ple_table_host != null and self.ple_w.key_proj.ptr != null) {
                {
                    var st_a = self.d_ple_staged; var eo_a = self.d_ple_e; var eq_a = self.d_ple_eq8; var d_a = dim;
                    var args = [_]?*anyopaque{ @ptrCast(&st_a), @ptrCast(&eo_a), @ptrCast(&eq_a), @ptrCast(&d_a) };
                    try self.rt.launch(self.dk.ple_dequant_q8_1, (dim + 255) / 256, m, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try self.launchDenseGemv(self.ple_w.key_proj, self.d_ple_eq8, self.d_ple_e, self.d_ple_k, m, 4 * dim, dim);
                try self.launchDenseGemv(self.ple_w.val_proj, self.d_ple_eq8, self.d_ple_e, self.d_ple_v, m, self.ple_w.val_proj.rows, dim);
                {
                    var r_a = self.d_R; var k_a = self.d_ple_k; var v_a = self.d_ple_v;
                    var nk_a = self.ple_w.norm_key; var nq_a = self.ple_w.norm_query; var nc_a = self.ple_w.norm_conv;
                    var cw_a = self.ple_w.conv_w; var ch_a = self.ple_conv_hist; var p_a = self.d_pos;
                    var m_a = m; var d_a = dim; var h_a = self.cfg.hc_count; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&r_a), @ptrCast(&k_a), @ptrCast(&v_a), @ptrCast(&nk_a), @ptrCast(&nq_a), @ptrCast(&nc_a), @ptrCast(&cw_a), @ptrCast(&ch_a), @ptrCast(&p_a), @ptrCast(&m_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                    try self.rt.launch(self.dk.ple_gate_conv_fuse, self.cfg.hc_count, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
            }

            try self.launchHcPre(lw.hc_attn, m);

            if (!lw.is_qsa) {
                try self.launchDenseGemv(lw.gdn_qkv_gate, self.d_xq8, self.d_x, self.d_qkvz, m, 12288, dim);
                try self.launchDenseGemv(lw.gdn_beta_alpha, self.d_xq8, self.d_x, self.d_ba, m, 64, dim);
                {
                    var q_a = self.d_qkvz; var cw_a = lw.gdn_conv1d; var cs_a = self.gdn_convs[gdn_i];
                    var cm0_a: ?*anyopaque = if (m == 2) self.gdn_convs_snap[gdn_i] else null;
                    var m_a = m; var qd_a: u32 = 8192; var st_a: u32 = 12288; var lc_a: u32 = 0;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&cw_a), @ptrCast(&cs_a), @ptrCast(&cm0_a), @ptrCast(&m_a), @ptrCast(&qd_a), @ptrCast(&st_a), @ptrCast(&lc_a) };
                    try self.rt.launch(self.dk.gdn_conv_silu, 8192 / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                {
                    var q_a = self.d_qkvz; var st_a: u32 = 12288; var e_a = self.cfg.rms_norm_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&st_a), @ptrCast(&e_a) };
                    try self.rt.launch(self.dk.gdn_qk_l2norm, 32, m, 1, 64, 1, 1, 0, self.stream, &args);
                }
                {
                    var q_a = self.d_qkvz; var ba_a = self.d_ba; var sa_a = lw.gdn_ssm_a_neg; var dt_a = lw.gdn_dt_bias;
                    var s_a = self.gdn_states[gdn_i];
                    var sm0_a: ?*anyopaque = if (m == 2) self.gdn_states_snap[gdn_i] else null;
                    var o_a = self.d_attn_o; var m_a = m; var st_a: u32 = 12288;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&ba_a), @ptrCast(&sa_a), @ptrCast(&dt_a), @ptrCast(&s_a), @ptrCast(&sm0_a), @ptrCast(&o_a), @ptrCast(&m_a), @ptrCast(&st_a) };
                    try self.rt.launch(self.dk.gdn_recurrence_decode, 32, 8, 1, 64, 1, 1, 0, self.stream, &args);
                }
                {
                    var o_a = self.d_attn_o; var q_a = self.d_qkvz; var wn_a = lw.gdn_ssm_norm;
                    var yo_a = self.d_attn_o; var yq_a = self.d_attn_oq8; var st_a: u32 = 12288; var e_a = self.cfg.rms_norm_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&o_a), @ptrCast(&q_a), @ptrCast(&wn_a), @ptrCast(&yo_a), @ptrCast(&yq_a), @ptrCast(&st_a), @ptrCast(&e_a) };
                    try self.rt.launch(self.dk.gdn_gated_rmsnorm_q8_1, 32, m, 1, 64, 1, 1, 0, self.stream, &args);
                }
                try self.launchDenseGemv(lw.gdn_ssm_out, self.d_attn_oq8, self.d_attn_o, self.d_y, m, dim, 4096);
                gdn_i += 1;
            } else {
                try self.launchDenseGemv(lw.qsa_wq, self.d_xq8, self.d_x, self.d_qkvz, m, 8192, dim);
                try self.launchDenseGemv(lw.qsa_wk, self.d_xq8, self.d_x, self.d_qsa_k, m, 512, dim);
                try self.launchDenseGemv(lw.qsa_wv, self.d_xq8, self.d_x, self.d_qsa_v, m, 512, dim);
                {
                    var qi_a = self.d_qkvz; var ki_a = self.d_qsa_k; var vi_a = self.d_qsa_v;
                    var qn_a = lw.qsa_q_norm; var kn_a = lw.qsa_k_norm;
                    var qo_a = self.d_qsa_q; var go_a = self.d_qsa_gate;
                    var kc_a = self.qsa_k_caches[qsa_i]; var vc_a = self.qsa_v_caches[qsa_i];
                    var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&qi_a), @ptrCast(&ki_a), @ptrCast(&vi_a), @ptrCast(&qn_a), @ptrCast(&kn_a), @ptrCast(&qo_a), @ptrCast(&go_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                    const fn_store = if (self.kv_kvarn) self.dk.qsa_qkv_rope_store_kvarn else self.dk.qsa_qkv_rope_store_q4_0;
                    try self.rt.launch(fn_store, 18, m, 1, 64, 1, 1, 0, self.stream, &args);
                }
                if (lw.qsa_idx_q.ptr != null and lw.qsa_idx_k.ptr != null) {
                    try self.launchDenseGemv(lw.qsa_idx_q, self.d_xq8, self.d_x, self.d_qsa_iq, m, 512, dim);
                    try self.launchDenseGemv(lw.qsa_idx_k, self.d_xq8, self.d_x, self.d_qsa_ik, m, 128, dim);
                    {
                        var ik_a = self.d_qsa_ik; var kn_a = lw.qsa_idx_k_norm; var pa_a = self.qsa_idx_pool[qsa_i];
                        var fp_a = self.qsa_idx_fp8[qsa_i]; var p_a = self.d_pos; var m_a = m;
                        var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                        var args = [_]?*anyopaque{ @ptrCast(&ik_a), @ptrCast(&kn_a), @ptrCast(&pa_a), @ptrCast(&fp_a), @ptrCast(&p_a), @ptrCast(&m_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                        try self.rt.launch(self.dk.qsa_idx_pool_fp8, 1, 1, 1, 64, 1, 1, 0, self.stream, &args);
                    }
                    const max_blks: u32 = (self.full_ctx_cap + 3) / 4;
                    {
                        var iq_a = self.d_qsa_iq; var qn_a = lw.qsa_idx_q_norm; var fp_a = self.qsa_idx_fp8[qsa_i];
                        var sc_a = self.d_qsa_scores; var p_a = self.d_pos;
                        var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                        var args = [_]?*anyopaque{ @ptrCast(&iq_a), @ptrCast(&qn_a), @ptrCast(&fp_a), @ptrCast(&sc_a), @ptrCast(&p_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                        try self.rt.launch(self.dk.qsa_idx_score, (max_blks + 3) / 4, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    }
                    {
                        var sc_a = self.d_qsa_scores; var sb_a = self.d_qsa_sel_blks; var scnt_a = self.d_qsa_sel_cnt;
                        var p_a = self.d_pos; var kb_a: u32 = self.cfg.qsa_budget / self.cfg.qsa_compress_ratio;
                        var args = [_]?*anyopaque{ @ptrCast(&sc_a), @ptrCast(&sb_a), @ptrCast(&scnt_a), @ptrCast(&p_a), @ptrCast(&kb_a) };
                        try self.rt.launch(self.dk.qsa_idx_topk512, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    }
                }
                {
                    const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
                    var q_a = self.d_qsa_q; var kc_a = self.qsa_k_caches[qsa_i]; var vc_a = self.qsa_v_caches[qsa_i];
                    var sb_a = self.d_qsa_sel_blks; var scnt_a = self.d_qsa_sel_cnt;
                    var po_a = self.d_qsa_part_o; var pm_a = self.d_qsa_part_m; var pl_a = self.d_qsa_part_l;
                    var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var ns_a: u32 = 16; var qks_a = qk_scale;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&sb_a), @ptrCast(&scnt_a), @ptrCast(&po_a), @ptrCast(&pm_a), @ptrCast(&pl_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&ns_a), @ptrCast(&qks_a) };
                    const fn_fa = if (self.kv_kvarn) self.dk.qsa_sparse_flashdecode_kvarn else self.dk.qsa_sparse_flashdecode_q4_0;
                    try self.rt.launch(fn_fa, 2, 16, m, 256, 1, 1, 0, self.stream, &args);
                }
                {
                    var po_a = self.d_qsa_part_o; var pm_a = self.d_qsa_part_m; var pl_a = self.d_qsa_part_l;
                    var g_a = self.d_qsa_gate; var yo_a = self.d_attn_o; var yq_a = self.d_attn_oq8; var ns_a: u32 = 16;
                    var args = [_]?*anyopaque{ @ptrCast(&po_a), @ptrCast(&pm_a), @ptrCast(&pl_a), @ptrCast(&g_a), @ptrCast(&yo_a), @ptrCast(&yq_a), @ptrCast(&ns_a) };
                    try self.rt.launch(self.dk.qsa_sparse_combine_q8_1, 16, m, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try self.launchDenseGemv(lw.qsa_wo, self.d_attn_oq8, self.d_attn_o, self.d_y, m, dim, 4096);
                qsa_i += 1;
            }

            try self.launchHcPost(m);
            try self.launchHcPre(lw.hc_ffn, m);
            try self.launchMoeBlock(lw, m);
            try self.launchHcPost(m);
        }

        if (compute_logits) {
            // Final output_hc collapses 4 streams straight into output.weight (NO output_norm.weight!)
            try self.launchHcPre(self.output_hc, m);
            try self.launchDenseGemv(self.output, self.d_xq8, self.d_x, self.d_logits, m, self.n_vocab, dim);

            // Argmax
            {
                var l_a = self.d_logits; var o_a = self.d_out_ids; var v_a = self.n_vocab;
                var args = [_]?*anyopaque{ @ptrCast(&l_a), @ptrCast(&o_a), @ptrCast(&v_a) };
                try self.rt.launch(self.dk.argmax, 1, m, 1, 256, 1, 1, 0, self.stream, &args);
            }
        }
        {
            var p_a = self.d_pos; var d_a = m;
            var args = [_]?*anyopaque{ @ptrCast(&p_a), @ptrCast(&d_a) };
            try self.rt.launch(self.dk.inc_pos, 1, 1, 1, 64, 1, 1, 0, self.stream, &args);
        }
    }

    /// Single-token c1 decode using a single unified HIP Graph (blk.0..39 + output_hc + lm_head + argmax).
    pub fn stepToken(self: *Qwen4Engine, tok_id: u32) !u32 {
        const ple_bytes = self.gatherPleRowsHost(&.{tok_id});
        self.h_stage.tok_ids[0] = tok_id;
        try hip.check(self.rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, 4, hip.hipMemcpyHostToDevice, self.stream));
        if (ple_bytes > 0) {
            try hip.check(self.rt.hipMemcpyAsync(self.d_ple_staged, &self.h_stage.ple_rows, ple_bytes, hip.hipMemcpyHostToDevice, self.stream));
        }

        if (self.decode_graph_exec == null) {
            try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
            try self.buildTrunkForward(1, true);
            try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.decode_graph));
            try hip.check(self.rt.hipGraphInstantiate(&self.decode_graph_exec, self.decode_graph, null, null, 0));
        }
        try hip.check(self.rt.hipGraphLaunch(self.decode_graph_exec, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.out_ids, self.d_out_ids, 4, hip.hipMemcpyDeviceToHost, self.stream));
        try self.rt.syncStreamFast(self.stream, self.sync_event, self.spin_wait);

        self.ple_prev2 = self.ple_prev1;
        self.ple_prev1 = tok_id;
        self.pos += 1;
        return self.h_stage.out_ids[0];
    }

    /// Sampled c1 decode (runs 3-pass multi-WG GPU sampler when T > 0, greedy fast-path when T == 0).
    pub fn stepTokenSampled(
        self: *Qwen4Engine,
        tok_id: u32,
        params: sampler.SamplerParams,
        recent: []const u32,
        rng_counter: u64,
    ) !u32 {
        _ = recent;
        if (params.temperature <= 0.0) return try self.stepToken(tok_id);

        const ple_bytes = self.gatherPleRowsHost(&.{tok_id});
        self.h_stage.tok_ids[0] = tok_id;
        try hip.check(self.rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, 4, hip.hipMemcpyHostToDevice, self.stream));
        if (ple_bytes > 0) {
            try hip.check(self.rt.hipMemcpyAsync(self.d_ple_staged, &self.h_stage.ple_rows, ple_bytes, hip.hipMemcpyHostToDevice, self.stream));
        }
        if (self.decode_graph_exec == null) {
            try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
            try self.buildTrunkForward(1, true);
            try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.decode_graph));
            try hip.check(self.rt.hipGraphInstantiate(&self.decode_graph_exec, self.decode_graph, null, null, 0));
        }
        try hip.check(self.rt.hipGraphLaunch(self.decode_graph_exec, self.stream));

        {
            var l_a = self.d_logits; var wm_a = self.d_samp_max; var v_a = self.n_vocab;
            var args = [_]?*anyopaque{ @ptrCast(&l_a), @ptrCast(&wm_a), @ptrCast(&v_a) };
            try self.rt.launch(self.dk.sample_max_pass1, 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        {
            var l_a = self.d_logits; var wm_a = self.d_samp_max; var cv_a = self.d_samp_cval; var ci_a = self.d_samp_cid; var v_a = self.n_vocab;
            var args = [_]?*anyopaque{ @ptrCast(&l_a), @ptrCast(&wm_a), @ptrCast(&cv_a), @ptrCast(&ci_a), @ptrCast(&v_a) };
            try self.rt.launch(self.dk.sample_filter_pass2, 32, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        {
            var cv_a = self.d_samp_cval; var ci_a = self.d_samp_cid; var o_a = self.d_out_ids;
            var it_a: f32 = 1.0 / params.temperature; var mp_a = params.min_p; var tp_a = params.top_p;
            var sd_a = params.seed; var ct_a = rng_counter;
            var args = [_]?*anyopaque{ @ptrCast(&cv_a), @ptrCast(&ci_a), @ptrCast(&o_a), @ptrCast(&it_a), @ptrCast(&mp_a), @ptrCast(&tp_a), @ptrCast(&sd_a), @ptrCast(&ct_a) };
            try self.rt.launch(self.dk.sample_reduce_pass3, 1, 1, 1, 64, 1, 1, 0, self.stream, &args);
        }
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.out_ids, self.d_out_ids, 4, hip.hipMemcpyDeviceToHost, self.stream));
        try self.rt.syncStreamFast(self.stream, self.sync_event, self.spin_wait);

        self.ple_prev2 = self.ple_prev1;
        self.ple_prev1 = tok_id;
        self.pos += 1;
        return self.h_stage.out_ids[0];
    }

    /// Populate blk.40 MTP KV cache at `mtp_pos` using `h_ptr` (trunk h_{mtp_pos}) and `next_tok`.
    fn updateMtpKvFromR(self: *Qwen4Engine, next_tok: u32, mtp_pos: u32, h_ptr: ?*anyopaque) !void {
        if (!self.mtp.enabled) return;
        const dim = self.cfg.hidden_size;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;
        const saved_R = self.d_R;
        defer self.d_R = saved_R;

        self.h_stage.tok_ids[0] = next_tok;
        self.h_stage.pos = mtp_pos;
        try hip.check(self.rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, 4, hip.hipMemcpyHostToDevice, self.stream));
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        if (h_ptr == saved_R) {
            if (self.mtp_kv_graph_exec == null) {
                try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
                {
                    var e_a = self.tok_embd.ptr; var t_a = self.d_tok_ids; var r_a = self.d_x;
                    var d_a = dim; var h_a: u32 = 1; var g_a: u32 = @intFromEnum(self.tok_embd.gtype);
                    var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&t_a), @ptrCast(&r_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&g_a) };
                    try self.rt.launch(self.dk.embed_init_hc, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                {
                    var e_a = self.d_x; var rf_a = saved_R; var we_a = self.mtp.enorm; var wh_a = self.mtp.hnorm;
                    var eo_a = self.d_mtp_eh; var eq_a = self.d_mtp_eh_q8; var d_a = dim; var eps_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&rf_a), @ptrCast(&we_a), @ptrCast(&wh_a), @ptrCast(&eo_a), @ptrCast(&eq_a), @ptrCast(&d_a), @ptrCast(&eps_a), @ptrCast(&z_a) };
                    try self.rt.launch(self.dk.mtp_eh_concat_q8_1, 4, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try self.launchDenseGemv(self.mtp.eh_proj, self.d_mtp_eh_q8, self.d_mtp_eh, self.d_mtp_R, 4, dim, 2 * dim);
                self.d_R = self.d_mtp_R;
                const lw = &self.mtp.layer;
                try self.launchHcPre(lw.hc_attn, 1);
                try self.launchDenseGemv(lw.qsa_wk, self.d_xq8, self.d_x, self.d_qsa_k, 1, 512, dim);
                try self.launchDenseGemv(lw.qsa_wv, self.d_xq8, self.d_x, self.d_qsa_v, 1, 512, dim);
                {
                    var qi_a = self.d_qkvz; var ki_a = self.d_qsa_k; var vi_a = self.d_qsa_v;
                    var qn_a = lw.qsa_q_norm; var kn_a = lw.qsa_k_norm;
                    var qo_a = self.d_qsa_q; var go_a = self.d_qsa_gate;
                    var kc_a = self.mtp_k_cache; var vc_a = self.mtp_v_cache;
                    var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&qi_a), @ptrCast(&ki_a), @ptrCast(&vi_a), @ptrCast(&qn_a), @ptrCast(&kn_a), @ptrCast(&qo_a), @ptrCast(&go_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                    try self.rt.launch(self.dk.qsa_qkv_rope_store_q4_0, 18, 1, 1, 64, 1, 1, 0, self.stream, &args);
                }
                try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.mtp_kv_graph));
                try hip.check(self.rt.hipGraphInstantiate(&self.mtp_kv_graph_exec, self.mtp_kv_graph, null, null, 0));
                self.d_R = saved_R;
            }
            try hip.check(self.rt.hipGraphLaunch(self.mtp_kv_graph_exec, self.stream));
        } else {
            {
                var e_a = self.tok_embd.ptr; var t_a = self.d_tok_ids; var r_a = self.d_x;
                var d_a = dim; var h_a: u32 = 1; var g_a: u32 = @intFromEnum(self.tok_embd.gtype);
                var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&t_a), @ptrCast(&r_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&g_a) };
                try self.rt.launch(self.dk.embed_init_hc, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var e_a = self.d_x; var rf_a = h_ptr; var we_a = self.mtp.enorm; var wh_a = self.mtp.hnorm;
                var eo_a = self.d_mtp_eh; var eq_a = self.d_mtp_eh_q8; var d_a = dim; var eps_a = self.cfg.rms_norm_eps; var z_a = zc;
                var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&rf_a), @ptrCast(&we_a), @ptrCast(&wh_a), @ptrCast(&eo_a), @ptrCast(&eq_a), @ptrCast(&d_a), @ptrCast(&eps_a), @ptrCast(&z_a) };
                try self.rt.launch(self.dk.mtp_eh_concat_q8_1, 4, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            try self.launchDenseGemv(self.mtp.eh_proj, self.d_mtp_eh_q8, self.d_mtp_eh, self.d_mtp_R, 4, dim, 2 * dim);
            self.d_R = self.d_mtp_R;
            const lw = &self.mtp.layer;
            try self.launchHcPre(lw.hc_attn, 1);
            try self.launchDenseGemv(lw.qsa_wk, self.d_xq8, self.d_x, self.d_qsa_k, 1, 512, dim);
            try self.launchDenseGemv(lw.qsa_wv, self.d_xq8, self.d_x, self.d_qsa_v, 1, 512, dim);
            {
                var qi_a = self.d_qkvz; var ki_a = self.d_qsa_k; var vi_a = self.d_qsa_v;
                var qn_a = lw.qsa_q_norm; var kn_a = lw.qsa_k_norm;
                var qo_a = self.d_qsa_q; var go_a = self.d_qsa_gate;
                var kc_a = self.mtp_k_cache; var vc_a = self.mtp_v_cache;
                var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                var args = [_]?*anyopaque{ @ptrCast(&qi_a), @ptrCast(&ki_a), @ptrCast(&vi_a), @ptrCast(&qn_a), @ptrCast(&kn_a), @ptrCast(&qo_a), @ptrCast(&go_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                try self.rt.launch(self.dk.qsa_qkv_rope_store_q4_0, 18, 1, 1, 64, 1, 1, 0, self.stream, &args);
            }
        }
        self.h_stage.pos = self.pos;
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
    }

    fn launchPrefillGemm(self: *Qwen4Engine, w: WeightBuf, x_f32: ?*anyopaque, y_f32: ?*anyopaque, clen: u32, out_dim: u32, in_dim: u32) !void {
        const pk = self.pk orelse return error.PrefillNotInitialized;
        // 1. Cast activation x_f32 [clen, in_dim] -> a_f16 (4 elems/thread)
        {
            var s_a = x_f32; var d_a = self.ps.a_f16; var n_a: u32 = clen * in_dim;
            var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&d_a), @ptrCast(&n_a) };
            try self.rt.launch(pk.f32_to_f16, ((n_a + 3) / 4 + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        // 2. Dequantize SoA weight [out_dim, in_dim] -> w_f16 (8 elems/thread, 16B coalesced writes)
        {
            var w_a = w.ptr; var d_a = self.ps.w_f16; var o_a = out_dim; var i_a = in_dim; var g_a: u32 = @intFromEnum(w.gtype);
            var args = [_]?*anyopaque{ @ptrCast(&w_a), @ptrCast(&d_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&g_a) };
            const n_grp8: u32 = @intCast((@as(u64, out_dim) * (in_dim >> 3) + 255) / 256);
            try self.rt.launch(pk.dequant_soa_to_f16, n_grp8, 1, 1, 256, 1, 1, 0, self.stream, &args);
        }
        // 3. Wave32 FP16 WMMA GEMM: C[clen, out_dim] = A[clen, in_dim] @ B[out_dim, in_dim]^T
        {
            var a_a = self.ps.a_f16; var b_a = self.ps.w_f16; var c_a = y_f32;
            var m_a = clen; var n_a = out_dim; var k_a = in_dim;
            var args = [_]?*anyopaque{ @ptrCast(&a_a), @ptrCast(&b_a), @ptrCast(&c_a), @ptrCast(&m_a), @ptrCast(&n_a), @ptrCast(&k_a) };
            if (out_dim <= 512) {
                try self.rt.launch(pk.gemm_f16_wmma_sm, (out_dim + 31) / 32, (clen + 31) / 32, 1, 128, 1, 1, 0, self.stream, &args);
            } else {
                try self.rt.launch(pk.gemm_f16_wmma, (out_dim + 63) / 64, (clen + 63) / 64, 1, 128, 1, 1, 0, self.stream, &args);
            }
        }
    }

    fn launchPrefillHcPre(self: *Qwen4Engine, hc: HcWeights, clen: u32) !void {
        const dim = self.cfg.hidden_size;
        const hc_c = self.cfg.hc_count;
        const lr = self.cfg.hc_lowrank;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;
        {
            var r_a = self.ps.R; var w_a = hc.norm; var f_a = self.ps.hc_f; var q_a = self.ps.hc_fq8;
            var d_a = dim; var h_a = hc_c; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
            var args = [_]?*anyopaque{ @ptrCast(&r_a), @ptrCast(&w_a), @ptrCast(&f_a), @ptrCast(&q_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&e_a), @ptrCast(&z_a) };
            try self.rt.launch(self.dk.hc_norm_q8_1, hc_c, clen, 1, 256, 1, 1, 0, self.stream, &args);
        }
        const out_down: u32 = if (hc.is_fused_down_inject) (lr + hc_c) else lr;
        try self.launchPrefillGemm(hc.down_inject, self.ps.hc_f, self.ps.hc_down, clen, out_down, hc_c * dim);
        {
            var di_a = self.ps.hc_down; var a_a = self.ps.hc_a; var aq_a = self.ps.hc_aq8; var inj_a = self.ps.hc_inj;
            var lr_a = lr; var hc_a = hc_c; var st_a: u32 = out_down;
            var args = [_]?*anyopaque{ @ptrCast(&di_a), @ptrCast(&a_a), @ptrCast(&aq_a), @ptrCast(&inj_a), @ptrCast(&lr_a), @ptrCast(&hc_a), @ptrCast(&st_a) };
            try self.rt.launch(self.dk.hc_down_act_q8_1, 1, clen, 1, 256, 1, 1, 0, self.stream, &args);
        }
        try self.launchPrefillGemm(hc.up, self.ps.hc_a, self.ps.hc_up, clen, hc_c * dim, lr);
        {
            var u_a = self.ps.hc_up; var f_a = self.ps.hc_f; var x_a = self.ps.x; var xq_a = self.ps.xq8;
            var d_a = dim; var h_a = hc_c;
            var args = [_]?*anyopaque{ @ptrCast(&u_a), @ptrCast(&f_a), @ptrCast(&x_a), @ptrCast(&xq_a), @ptrCast(&d_a), @ptrCast(&h_a) };
            try self.rt.launch(self.dk.hc_up_mix_q8_1, (dim + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
        }
    }

    fn launchPrefillHcPost(self: *Qwen4Engine, clen: u32) !void {
        var r_a = self.ps.R; var y_a = self.ps.y; var inj_a = self.ps.hc_inj;
        var d_a = self.cfg.hidden_size; var h_a = self.cfg.hc_count;
        var args = [_]?*anyopaque{ @ptrCast(&r_a), @ptrCast(&y_a), @ptrCast(&inj_a), @ptrCast(&d_a), @ptrCast(&h_a) };
        try self.rt.launch(self.dk.hc_post_write, (self.cfg.hidden_size + 255) / 256, self.cfg.hc_count, clen, 256, 1, 1, 0, self.stream, &args);
    }

    fn launchPrefillMoe(self: *Qwen4Engine, lw: *const Qwen4LayerWeights, clen: u32) !void {
        const dim = self.cfg.hidden_size;
        const ffn = self.cfg.expert_ffn_dim;
        {
            const w_rt = WeightBuf{ .ptr = lw.router_bf16, .gtype = .BF16, .rows = self.cfg.n_expert, .cols = dim };
            try self.launchPrefillGemm(w_rt, self.ps.x, self.ps.hc_down, clen, self.cfg.n_expert, dim);
            var rl_a = self.ps.hc_down; var ws_a = lw.shexp_gate_inp_bf16; var x_a = self.ps.x;
            var ti_a = self.ps.topk_idx; var tw_a = self.ps.topk_w;
            var d_a = dim; var np_a: u32 = if (self.cfg.norm_topk_prob) 1 else 0;
            var args = [_]?*anyopaque{ @ptrCast(&rl_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&tw_a), @ptrCast(&d_a), @ptrCast(&np_a) };
            try self.rt.launch(self.dk.moe_topk, 1, clen, 1, 256, 1, 1, 0, self.stream, &args);
        }
        const use_wmma_iq3 = (lw.ffn_gate_exps.gtype == .IQ3_S or lw.ffn_gate_exps.gtype == .IQ3_XXS) and self.pk != null;
        const use_iq2_g = (lw.ffn_gate_exps.gtype == .IQ2_XXS or lw.ffn_gate_exps.gtype == .IQ2_XS or lw.ffn_gate_exps.gtype == .IQ2_S or lw.ffn_gate_exps.gtype == .Q2_K);
        if (use_wmma_iq3) {
            const pk = self.pk.?;
            // 1. Bucket all clen*8 (tok, slot) pairs by expert_id [0..255] on GPU
            {
                var ti_a = self.ps.topk_idx; var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt;
                var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot; var t_a = clen;
                var args = [_]?*anyopaque{ @ptrCast(&ti_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&t_a) };
                try self.rt.launch(self.dk.moe_group_sort, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            // 2. Cast x_f32 [clen, dim] -> a_f16 ONCE, then Wave32 FP16 WMMA grouped gate & up!
            {
                var s_a = self.ps.x; var d_a = self.ps.a_f16; var n_a: u32 = clen * dim;
                var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&d_a), @ptrCast(&n_a) };
                try self.rt.launch(pk.f32_to_f16, ((n_a + 3) / 4 + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_gate_exps.ptr; var a_a = self.ps.a_f16;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_gate; var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_gate_exps.gtype); var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&a_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(pk.moe_grouped_iq3_wmma, (ffn + 63) / 64, 256, 1, 128, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_up_exps.ptr; var a_a = self.ps.a_f16;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_up; var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_up_exps.gtype); var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&a_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(pk.moe_grouped_iq3_wmma, (ffn + 63) / 64, 256, 1, 128, 1, 1, 0, self.stream, &args);
            }
            // 3. Shared expert gate & up via Wave32 WMMA -> scatter into slot 8
            try self.launchPrefillGemm(lw.ffn_gate_shexp, self.ps.x, self.ps.shexp_tmp, clen, ffn, dim);
            {
                var s_a = self.ps.shexp_tmp; var y_a = self.ps.moe_gate; var o_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&y_a), @ptrCast(&o_a) };
                try self.rt.launch(self.dk.scatter_shexp, (ffn + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
            try self.launchPrefillGemm(lw.ffn_up_shexp, self.ps.x, self.ps.shexp_tmp, clen, ffn, dim);
            {
                var s_a = self.ps.shexp_tmp; var y_a = self.ps.moe_up; var o_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&y_a), @ptrCast(&o_a) };
                try self.rt.launch(self.dk.scatter_shexp, (ffn + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
            // 4. Fused SwiGLU -> FP16 [clen, 9, ffn] into ps.a_f16 + FP32 SwiGLU for WMMA shared down
            {
                var g_a = self.ps.moe_gate; var u_a = self.ps.moe_up; var d_a = self.ps.a_f16; var n_a: u32 = clen * 9 * ffn;
                var args = [_]?*anyopaque{ @ptrCast(&g_a), @ptrCast(&u_a), @ptrCast(&d_a), @ptrCast(&n_a) };
                try self.rt.launch(pk.swiglu_to_f16, (n_a + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var g_a = self.ps.moe_gate; var u_a = self.ps.moe_up; var o_a = self.ps.shexp_tmp; var f_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&g_a), @ptrCast(&u_a), @ptrCast(&o_a), @ptrCast(&f_a) };
                try self.rt.launch(self.dk.shexp_swiglu, (ffn + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
            // 5. Wave32 FP16 WMMA grouped routed down (reads ps.a_f16 BEFORE shared down overwrites ps.a_f16!)
            {
                var we_a = lw.ffn_down_exps.ptr; var a_a = self.ps.a_f16;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_down; var o_a = dim; var i_a = ffn; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_down_exps.gtype); var xps_a: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&a_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(pk.moe_grouped_iq3_wmma, (dim + 63) / 64, 256, 1, 128, 1, 1, 0, self.stream, &args);
            }
            try self.launchPrefillGemm(lw.ffn_down_shexp, self.ps.shexp_tmp, self.ps.y, clen, dim, ffn);
            {
                var s_a = self.ps.y; var y_a = self.ps.moe_down; var o_a = dim;
                var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&y_a), @ptrCast(&o_a) };
                try self.rt.launch(self.dk.scatter_shexp, (dim + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
        } else if (!use_iq2_g) {
            // 1. Bucket all clen*8 (tok, slot) pairs by expert_id [0..255] on GPU
            {
                var ti_a = self.ps.topk_idx; var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt;
                var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot; var t_a = clen;
                var args = [_]?*anyopaque{ @ptrCast(&ti_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&t_a) };
                try self.rt.launch(self.dk.moe_group_sort, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            // 2. Grouped routed gate & up (1 expert per WG_y, up to 4x weight reuse!)
            {
                var we_a = lw.ffn_gate_exps.ptr; var x_a = self.ps.xq8;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_gate; var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_gate_exps.gtype); var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&x_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(self.dk.moe_grouped_q34_q8_1, (ffn + 31) / 32, 256, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_up_exps.ptr; var x_a = self.ps.xq8;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_up; var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_up_exps.gtype); var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&x_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(self.dk.moe_grouped_q34_q8_1, (ffn + 31) / 32, 256, 1, 256, 1, 1, 0, self.stream, &args);
            }
            // 3. Shared expert gate & up via Wave32 WMMA -> scatter into slot 8
            try self.launchPrefillGemm(lw.ffn_gate_shexp, self.ps.x, self.ps.shexp_tmp, clen, ffn, dim);
            {
                var s_a = self.ps.shexp_tmp; var y_a = self.ps.moe_gate; var o_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&y_a), @ptrCast(&o_a) };
                try self.rt.launch(self.dk.scatter_shexp, (ffn + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
            try self.launchPrefillGemm(lw.ffn_up_shexp, self.ps.x, self.ps.shexp_tmp, clen, ffn, dim);
            {
                var s_a = self.ps.shexp_tmp; var y_a = self.ps.moe_up; var o_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&y_a), @ptrCast(&o_a) };
                try self.rt.launch(self.dk.scatter_shexp, (ffn + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
            // 4. SwiGLU for routed slots + FP32 SwiGLU for WMMA shared down
            {
                var g_a = self.ps.moe_gate; var u_a = self.ps.moe_up; var q_a = self.ps.moe_act_q8; var f_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&g_a), @ptrCast(&u_a), @ptrCast(&q_a), @ptrCast(&f_a) };
                try self.rt.launch(self.dk.swiglu_q8_1, (ffn + 255) / 256, 9, clen, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var g_a = self.ps.moe_gate; var u_a = self.ps.moe_up; var o_a = self.ps.shexp_tmp; var f_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&g_a), @ptrCast(&u_a), @ptrCast(&o_a), @ptrCast(&f_a) };
                try self.rt.launch(self.dk.shexp_swiglu, (ffn + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
            // 5. Grouped routed down + WMMA shared down -> scatter into slot 8
            {
                var we_a = lw.ffn_down_exps.ptr; var x_a = self.ps.moe_act_q8;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_down; var o_a = dim; var i_a = ffn; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_down_exps.gtype); var xps_a: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&x_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(self.dk.moe_grouped_q34_q8_1, (dim + 31) / 32, 256, 1, 256, 1, 1, 0, self.stream, &args);
            }
            try self.launchPrefillGemm(lw.ffn_down_shexp, self.ps.shexp_tmp, self.ps.y, clen, dim, ffn);
            {
                var s_a = self.ps.y; var y_a = self.ps.moe_down; var o_a = dim;
                var args = [_]?*anyopaque{ @ptrCast(&s_a), @ptrCast(&y_a), @ptrCast(&o_a) };
                try self.rt.launch(self.dk.scatter_shexp, (dim + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
        } else {
            const fn_gu = self.dk.moe_gemv_iq2_q8_1;
            {
                var we_a = lw.ffn_gate_exps.ptr; var ws_a = lw.ffn_gate_shexp.ptr; var x_a = self.ps.xq8;
                var ti_a = self.ps.topk_idx; var y_a = self.ps.moe_gate;
                var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_gate_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_gate_shexp.gtype);
                var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a), @ptrCast(&xps_a) };
                try self.rt.launch(fn_gu, (ffn + 31) / 32, 9, clen, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_up_exps.ptr; var ws_a = lw.ffn_up_shexp.ptr; var x_a = self.ps.xq8;
                var ti_a = self.ps.topk_idx; var y_a = self.ps.moe_up;
                var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_up_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_up_shexp.gtype);
                var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a), @ptrCast(&xps_a) };
                try self.rt.launch(fn_gu, (ffn + 31) / 32, 9, clen, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var g_a = self.ps.moe_gate; var u_a = self.ps.moe_up; var q_a = self.ps.moe_act_q8; var f_a = ffn;
                var args = [_]?*anyopaque{ @ptrCast(&g_a), @ptrCast(&u_a), @ptrCast(&q_a), @ptrCast(&f_a) };
                try self.rt.launch(self.dk.swiglu_q8_1, (ffn + 255) / 256, 9, clen, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_down_exps.ptr; var ws_a = lw.ffn_down_shexp.ptr; var x_a = self.ps.moe_act_q8;
                var ti_a = self.ps.topk_idx; var y_a = self.ps.moe_down;
                var o_a = dim; var i_a = ffn; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_down_exps.gtype); var gs_a: u32 = @intFromEnum(lw.ffn_down_shexp.gtype);
                var xps_a: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&gs_a), @ptrCast(&xps_a) };
                try self.rt.launch(fn_gu, (dim + 31) / 32, 9, clen, 256, 1, 1, 0, self.stream, &args);
            }
        }
        {
            var md_a = self.ps.moe_down; var tw_a = self.ps.topk_w; var y_a = self.ps.y; var d_a = dim;
            var args = [_]?*anyopaque{ @ptrCast(&md_a), @ptrCast(&tw_a), @ptrCast(&y_a), @ptrCast(&d_a) };
            try self.rt.launch(self.dk.moe_reduce, (dim + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
        }
    }

    fn buildPrefillWmmaGraphBody(self: *Qwen4Engine, clen: u32) !void {
        const pk = self.pk orelse return error.PrefillNotInitialized;
        const dim = self.cfg.hidden_size;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;

        // Embed tokens -> ps.R [clen, 4, 2048]
        {
            var e_a = self.tok_embd.ptr; var t_a = self.ps.tok_ids; var r_a = self.ps.R;
            var d_a = dim; var h_a = self.cfg.hc_count; var g_a: u32 = @intFromEnum(self.tok_embd.gtype);
            var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&t_a), @ptrCast(&r_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&g_a) };
            try self.rt.launch(self.dk.embed_init_hc, (dim + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
        }

        var gdn_i: usize = 0;
        var qsa_i: usize = 0;
        for (0..40) |l| {
            const lw = &self.layers[l];

            if (l == self.cfg.ple_layer and self.ple_table_host != null and self.ple_w.key_proj.ptr != null) {
                {
                    var st_a = self.d_ple_staged; var eo_a = self.ps.ple_e; var eq_a = self.ps.ple_eq8; var d_a = dim;
                    var args = [_]?*anyopaque{ @ptrCast(&st_a), @ptrCast(&eo_a), @ptrCast(&eq_a), @ptrCast(&d_a) };
                    try self.rt.launch(self.dk.ple_dequant_q8_1, (dim + 255) / 256, clen, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try self.launchPrefillGemm(self.ple_w.key_proj, self.ps.ple_e, self.ps.ple_k, clen, 4 * dim, dim);
                try self.launchPrefillGemm(self.ple_w.val_proj, self.ps.ple_e, self.ps.ple_v, clen, self.ple_w.val_proj.rows, dim);
                {
                    var r_a = self.ps.R; var k_a = self.ps.ple_k; var v_a = self.ps.ple_v;
                    var nk_a = self.ple_w.norm_key; var nq_a = self.ple_w.norm_query; var nc_a = self.ple_w.norm_conv;
                    var cw_a = self.ple_w.conv_w; var ch_a = self.ple_conv_hist; var p_a = self.d_pos;
                    var m_a = clen; var d_a = dim; var h_a = self.cfg.hc_count; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&r_a), @ptrCast(&k_a), @ptrCast(&v_a), @ptrCast(&nk_a), @ptrCast(&nq_a), @ptrCast(&nc_a), @ptrCast(&cw_a), @ptrCast(&ch_a), @ptrCast(&p_a), @ptrCast(&m_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                    try self.rt.launch(self.dk.ple_gate_conv_fuse, self.cfg.hc_count, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
            }

            try self.launchPrefillHcPre(lw.hc_attn, clen);

            if (!lw.is_qsa) {
                try self.launchPrefillGemm(lw.gdn_qkv_gate, self.ps.x, self.ps.qkvz, clen, 12288, dim);
                try self.launchPrefillGemm(lw.gdn_beta_alpha, self.ps.x, self.ps.ba, clen, 64, dim);
                {
                    var q_a = self.ps.qkvz; var cw_a = lw.gdn_conv1d; var cs_a = self.gdn_convs[gdn_i];
                    var cm0_a: ?*anyopaque = null;
                    var m_a = clen; var qd_a: u32 = 8192; var st_a: u32 = 12288; var lc_a: u32 = 0;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&cw_a), @ptrCast(&cs_a), @ptrCast(&cm0_a), @ptrCast(&m_a), @ptrCast(&qd_a), @ptrCast(&st_a), @ptrCast(&lc_a) };
                    try self.rt.launch(self.dk.gdn_conv_silu, 8192 / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                {
                    var q_a = self.ps.qkvz; var st_a: u32 = 12288; var e_a = self.cfg.rms_norm_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&st_a), @ptrCast(&e_a) };
                    try self.rt.launch(self.dk.gdn_qk_l2norm, 32, clen, 1, 64, 1, 1, 0, self.stream, &args);
                }
                {
                    var q_a = self.ps.qkvz; var ba_a = self.ps.ba; var sa_a = lw.gdn_ssm_a_neg; var dt_a = lw.gdn_dt_bias;
                    var s_a = self.gdn_states[gdn_i]; var o_a = self.ps.attn_o; var t_a = clen; var st_a: u32 = 12288;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&ba_a), @ptrCast(&sa_a), @ptrCast(&dt_a), @ptrCast(&s_a), @ptrCast(&o_a), @ptrCast(&t_a), @ptrCast(&st_a) };
                    try self.rt.launch(pk.gdn_wy_chunk64_wmma, 32, 4, 1, 128, 1, 1, 0, self.stream, &args);
                }
                {
                    var o_a = self.ps.attn_o; var q_a = self.ps.qkvz; var wn_a = lw.gdn_ssm_norm;
                    var yo_a = self.ps.attn_o; var yq_a = self.ps.attn_oq8; var st_a: u32 = 12288; var e_a = self.cfg.rms_norm_eps;
                    var args = [_]?*anyopaque{ @ptrCast(&o_a), @ptrCast(&q_a), @ptrCast(&wn_a), @ptrCast(&yo_a), @ptrCast(&yq_a), @ptrCast(&st_a), @ptrCast(&e_a) };
                    try self.rt.launch(self.dk.gdn_gated_rmsnorm_q8_1, 32, clen, 1, 64, 1, 1, 0, self.stream, &args);
                }
                try self.launchPrefillGemm(lw.gdn_ssm_out, self.ps.attn_o, self.ps.y, clen, dim, 4096);
                gdn_i += 1;
            } else {
                try self.launchPrefillGemm(lw.qsa_wq, self.ps.x, self.ps.qkvz, clen, 8192, dim);
                try self.launchPrefillGemm(lw.qsa_wk, self.ps.x, self.ps.qsa_k, clen, 512, dim);
                try self.launchPrefillGemm(lw.qsa_wv, self.ps.x, self.ps.qsa_v, clen, 512, dim);
                {
                    var qi_a = self.ps.qkvz; var ki_a = self.ps.qsa_k; var vi_a = self.ps.qsa_v;
                    var qn_a = lw.qsa_q_norm; var kn_a = lw.qsa_k_norm;
                    var qo_a = self.ps.qsa_q; var go_a = self.ps.qsa_gate;
                    var kc_a = self.qsa_k_caches[qsa_i]; var vc_a = self.qsa_v_caches[qsa_i];
                    var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&qi_a), @ptrCast(&ki_a), @ptrCast(&vi_a), @ptrCast(&qn_a), @ptrCast(&kn_a), @ptrCast(&qo_a), @ptrCast(&go_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                    const fn_store = if (self.kv_kvarn) self.dk.qsa_qkv_rope_store_kvarn else self.dk.qsa_qkv_rope_store_q4_0;
                    try self.rt.launch(fn_store, 18, clen, 1, 64, 1, 1, 0, self.stream, &args);
                }
                if (lw.qsa_idx_k.ptr != null) {
                    try self.launchPrefillGemm(lw.qsa_idx_k, self.ps.x, self.ps.qsa_ik, clen, 128, dim);
                    var ik_a = self.ps.qsa_ik; var kn_a = lw.qsa_idx_k_norm; var pa_a = self.qsa_idx_pool[qsa_i];
                    var fp_a = self.qsa_idx_fp8[qsa_i]; var p_a = self.d_pos; var m_a = clen;
                    var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&ik_a), @ptrCast(&kn_a), @ptrCast(&pa_a), @ptrCast(&fp_a), @ptrCast(&p_a), @ptrCast(&m_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                    try self.rt.launch(self.dk.qsa_idx_pool_fp8, 1, 1, 1, 64, 1, 1, 0, self.stream, &args);
                }
                {
                    const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
                    var q_a = self.ps.qsa_q; var g_a = self.ps.qsa_gate;
                    var kc_a = self.qsa_k_caches[qsa_i]; var vc_a = self.qsa_v_caches[qsa_i];
                    var sb_a: ?*anyopaque = null; var o_a = self.ps.attn_o;
                    var qp_a = self.d_pos; var tq_a = clen; var ns_a: u32 = 0; var cap_a = self.full_ctx_cap;
                    var qks_a = qk_scale; var kv_a: u32 = if (self.kv_kvarn) 1 else 0;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&g_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&sb_a), @ptrCast(&o_a), @ptrCast(&qp_a), @ptrCast(&tq_a), @ptrCast(&ns_a), @ptrCast(&cap_a), @ptrCast(&qks_a), @ptrCast(&kv_a) };
                    try self.rt.launch(pk.qsa_block_sparse_wmma, (clen + 15) / 16, 2, 4, 256, 1, 1, 0, self.stream, &args);
                }
                try self.launchPrefillGemm(lw.qsa_wo, self.ps.attn_o, self.ps.y, clen, dim, 4096);
                qsa_i += 1;
            }

            try self.launchPrefillHcPost(clen);
            try self.launchPrefillHcPre(lw.hc_ffn, clen);
            try self.launchPrefillMoe(lw, clen);
            try self.launchPrefillHcPost(clen);
        }

        // Advance GPU d_pos by clen
        {
            var p_a = self.d_pos; var d_a = clen;
            var args = [_]?*anyopaque{ @ptrCast(&p_a), @ptrCast(&d_a) };
            try self.rt.launch(self.dk.inc_pos, 1, 1, 1, 64, 1, 1, 0, self.stream, &args);
        }
    }

    /// Wave32 WMMA chunked prefill (clen <= 128): uses captured HIP Graph for full C=128 chunks!
    fn prefillChunkWmma(self: *Qwen4Engine, chunk: []const u32) !void {
        const clen: u32 = @intCast(chunk.len);
        const ple_bytes = self.gatherPleRowsHost(chunk);
        @memcpy(self.h_stage.tok_ids[0..chunk.len], chunk);
        try hip.check(self.rt.hipMemcpyAsync(self.ps.tok_ids, &self.h_stage.tok_ids, chunk.len * 4, hip.hipMemcpyHostToDevice, self.stream));
        if (ple_bytes > 0) {
            try hip.check(self.rt.hipMemcpyAsync(self.d_ple_staged, &self.h_stage.ple_rows, ple_bytes, hip.hipMemcpyHostToDevice, self.stream));
        }

        if (clen == 256) {
            if (self.prefill_graph_exec_wmma_128 == null) {
                try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
                try self.buildPrefillWmmaGraphBody(256);
                try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.prefill_graph_wmma_128));
                try hip.check(self.rt.hipGraphInstantiate(&self.prefill_graph_exec_wmma_128, self.prefill_graph_wmma_128, null, null, 0));
            }
            try hip.check(self.rt.hipGraphLaunch(self.prefill_graph_exec_wmma_128, self.stream));
        } else {
            try self.buildPrefillWmmaGraphBody(clen);
        }
        try self.rt.syncStreamFast(self.stream, self.sync_event, self.spin_wait);
        for (chunk) |t| {
            self.ple_prev2 = self.ple_prev1;
            self.ple_prev1 = t;
        }
        self.pos += clen;
    }

    /// Prefill prompt tokens using Wave32 WMMA chunk-64 prefill (when initialized),
    /// falling back to M=4 no-LM-head HIP Graph for small tails, and c1 stepToken for the final token.
    pub fn prefill(self: *Qwen4Engine, tokens: []const u32) !u32 {
        if (tokens.len == 0) return 0;
        var last_tok: u32 = 0;
        var i: usize = 0;
        if (!self.mtp.enabled) {
            if (self.pk != null and self.ps.ready) {
                while (i + 16 < tokens.len) {
                    const clen = @min(@as(usize, 256), tokens.len - 1 - i);
                    try self.prefillChunkWmma(tokens[i .. i + clen]);
                    i += clen;
                }
            }
            // Process remaining 4-token chunks (leaving at least 1 token for final logits/argmax)
            while (i + 4 < tokens.len) : (i += 4) {
                const chunk = tokens[i .. i + 4];
                const ple_bytes = self.gatherPleRowsHost(chunk);
                @memcpy(self.h_stage.tok_ids[0..4], chunk);
                try hip.check(self.rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, 16, hip.hipMemcpyHostToDevice, self.stream));
                if (ple_bytes > 0) {
                    try hip.check(self.rt.hipMemcpyAsync(self.d_ple_staged, &self.h_stage.ple_rows, ple_bytes, hip.hipMemcpyHostToDevice, self.stream));
                }
                if (self.prefill_graph_exec_m4 == null) {
                    try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
                    try self.buildTrunkForward(4, false);
                    try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.prefill_graph_m4));
                    try hip.check(self.rt.hipGraphInstantiate(&self.prefill_graph_exec_m4, self.prefill_graph_m4, null, null, 0));
                }
                try hip.check(self.rt.hipGraphLaunch(self.prefill_graph_exec_m4, self.stream));
                try self.rt.syncStreamFast(self.stream, self.sync_event, self.spin_wait);
                for (chunk) |t| {
                    self.ple_prev2 = self.ple_prev1;
                    self.ple_prev1 = t;
                }
                self.pos += 4;
            }
        }
        while (i < tokens.len) : (i += 1) {
            const t = tokens[i];
            if (self.mtp.enabled and self.pos > 0) {
                try self.updateMtpKvFromR(t, self.pos - 1, self.d_R);
            }
            last_tok = try self.stepToken(t);
        }
        return last_tok;
    }

    fn ensureMtpSnapshots(self: *Qwen4Engine) !void {
        if (self.mtp_snap_ready) return;
        const gdn_s_bytes: usize = 32 * 128 * 128 * 4;
        const gdn_c_bytes: usize = 3 * 8192 * 4;
        for (0..30) |i| {
            self.gdn_states_snap[i] = try self.rt.alloc(gdn_s_bytes);
            self.gdn_convs_snap[i] = try self.rt.alloc(gdn_c_bytes);
        }
        self.ple_conv_snap = try self.rt.alloc(16 * 4 * 2048 * 4);
        self.mtp_snap_ready = true;
    }

    /// Snapshot GDN FP32 states + GDN conv1d + PLE conv1d on GPU before M=2..4 verify.
    fn snapshotStatesForMtp(self: *Qwen4Engine) !void {
        try self.ensureMtpSnapshots();
        const s_floats: u32 = 32 * 128 * 128;
        const c_floats: u32 = 3 * 8192;
        const p_floats: u32 = 16 * 4 * 2048;
        for (0..30) |i| {
            var src_s = self.gdn_states[i]; var dst_s = self.gdn_states_snap[i]; var ns = s_floats;
            var args_s = [_]?*anyopaque{ @ptrCast(&src_s), @ptrCast(&dst_s), @ptrCast(&ns) };
            try self.rt.launch(self.dk.copy_f32, ((s_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_s);

            var src_c = self.gdn_convs[i]; var dst_c = self.gdn_convs_snap[i]; var nc = c_floats;
            var args_c = [_]?*anyopaque{ @ptrCast(&src_c), @ptrCast(&dst_c), @ptrCast(&nc) };
            try self.rt.launch(self.dk.copy_f32, ((c_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_c);
        }
        var src_p = self.ple_conv_hist; var dst_p = self.ple_conv_snap; var np = p_floats;
        var args_p = [_]?*anyopaque{ @ptrCast(&src_p), @ptrCast(&dst_p), @ptrCast(&np) };
        try self.rt.launch(self.dk.copy_f32, ((p_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_p);
    }

    /// Exact atomic rollback of GDN states, GDN conv1d, PLE conv1d, PLE 2-token history, and pos.
    pub fn rollbackMtpState(self: *Qwen4Engine, pos_before: u32, prev1_before: u32, prev2_before: u32, accepted_tokens: []const u32) !void {
        const s_floats: u32 = 32 * 128 * 128;
        const c_floats: u32 = 3 * 8192;
        const p_floats: u32 = 16 * 4 * 2048;
        for (0..30) |i| {
            var src_s = self.gdn_states_snap[i]; var dst_s = self.gdn_states[i]; var ns = s_floats;
            var args_s = [_]?*anyopaque{ @ptrCast(&src_s), @ptrCast(&dst_s), @ptrCast(&ns) };
            try self.rt.launch(self.dk.copy_f32, ((s_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_s);

            var src_c = self.gdn_convs_snap[i]; var dst_c = self.gdn_convs[i]; var nc = c_floats;
            var args_c = [_]?*anyopaque{ @ptrCast(&src_c), @ptrCast(&dst_c), @ptrCast(&nc) };
            try self.rt.launch(self.dk.copy_f32, ((c_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_c);
        }
        var src_p = self.ple_conv_snap; var dst_p = self.ple_conv_hist; var np = p_floats;
        var args_p = [_]?*anyopaque{ @ptrCast(&src_p), @ptrCast(&dst_p), @ptrCast(&np) };
        try self.rt.launch(self.dk.copy_f32, ((p_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_p);

        self.pos = pos_before;
        self.ple_prev1 = prev1_before;
        self.ple_prev2 = prev2_before;
        self.h_stage.pos = pos_before;
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));

        // Replay only accepted tokens to leave GDN states, PLE conv, and QSA KV + indexer cell count exact
        for (accepted_tokens) |tok| {
            _ = try self.stepToken(tok);
        }
    }

    /// Draft 1..3 speculative tokens using 1-layer MTP (`blk.40` dense QSA + MoE + shared output.weight).
    pub fn draftMtpTokens(self: *Qwen4Engine, anchor_tok: u32, out_drafts: []u32) !usize {
        if (!self.mtp.enabled or out_drafts.len == 0) return 0;
        const dim = self.cfg.hidden_size;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;
        const lm_rows: u32 = if (self.mtp_shortlist > 0 and self.mtp_shortlist < self.n_vocab) self.mtp_shortlist else self.n_vocab;
        var cur_tok = anchor_tok;
        const depth = @min(out_drafts.len, 3);

        const saved_R = self.d_R;
        defer self.d_R = saved_R;
        const pos_before = self.pos;
        const mtp_base_pos = if (pos_before > 0) pos_before - 1 else 0;

        for (0..depth) |step| {
            // On step 0 read trunk R_final (h_{pos-1}); on step > 0 chain blk.40's updated residual d_mtp_R
            const h_in = if (step == 0) saved_R else self.d_mtp_R;
            self.h_stage.tok_ids[0] = cur_tok;
            self.h_stage.pos = mtp_base_pos + @as(u32, @intCast(step));
            try hip.check(self.rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, 4, hip.hipMemcpyHostToDevice, self.stream));
            try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
            const gidx: usize = if (step == 0) 0 else 1;
            if (self.mtp_draft_graph_execs[gidx] == null) {
                try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
                // Embed cur_tok into d_x (1 stream)
                {
                    var e_a = self.tok_embd.ptr; var t_a = self.d_tok_ids; var r_a = self.d_x;
                    var d_a = dim; var h_a: u32 = 1; var g_a: u32 = @intFromEnum(self.tok_embd.gtype);
                    var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&t_a), @ptrCast(&r_a), @ptrCast(&d_a), @ptrCast(&h_a), @ptrCast(&g_a) };
                    try self.rt.launch(self.dk.embed_init_hc, (dim + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                // Concat [RMSNorm(emb, enorm); RMSNorm_8192(h_in, hnorm)] -> eh_proj -> d_mtp_R
                {
                    var e_a = self.d_x; var rf_a = h_in; var we_a = self.mtp.enorm; var wh_a = self.mtp.hnorm;
                    var eo_a = self.d_mtp_eh; var eq_a = self.d_mtp_eh_q8; var d_a = dim; var eps_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&e_a), @ptrCast(&rf_a), @ptrCast(&we_a), @ptrCast(&wh_a), @ptrCast(&eo_a), @ptrCast(&eq_a), @ptrCast(&d_a), @ptrCast(&eps_a), @ptrCast(&z_a) };
                    try self.rt.launch(self.dk.mtp_eh_concat_q8_1, 4, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try self.launchDenseGemv(self.mtp.eh_proj, self.d_mtp_eh_q8, self.d_mtp_eh, self.d_mtp_R, 4, dim, 2 * dim);

                // Run 1-layer blk.40 (dense QSA, no indexer) + MoE + nextn.hc_head -> shared output.weight
                self.d_R = self.d_mtp_R;

                const lw = &self.mtp.layer;
                try self.launchHcPre(lw.hc_attn, 1);
                try self.launchDenseGemv(lw.qsa_wq, self.d_xq8, self.d_x, self.d_qkvz, 1, 8192, dim);
                try self.launchDenseGemv(lw.qsa_wk, self.d_xq8, self.d_x, self.d_qsa_k, 1, 512, dim);
                try self.launchDenseGemv(lw.qsa_wv, self.d_xq8, self.d_x, self.d_qsa_v, 1, 512, dim);
                {
                    var qi_a = self.d_qkvz; var ki_a = self.d_qsa_k; var vi_a = self.d_qsa_v;
                    var qn_a = lw.qsa_q_norm; var kn_a = lw.qsa_k_norm;
                    var qo_a = self.d_qsa_q; var go_a = self.d_qsa_gate;
                    var kc_a = self.mtp_k_cache; var vc_a = self.mtp_v_cache;
                    var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                    var args = [_]?*anyopaque{ @ptrCast(&qi_a), @ptrCast(&ki_a), @ptrCast(&vi_a), @ptrCast(&qn_a), @ptrCast(&kn_a), @ptrCast(&qo_a), @ptrCast(&go_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                    try self.rt.launch(self.dk.qsa_qkv_rope_store_q4_0, 18, 1, 1, 64, 1, 1, 0, self.stream, &args);
                }
                {
                    const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
                    var q_a = self.d_qsa_q; var kc_a = self.mtp_k_cache; var vc_a = self.mtp_v_cache;
                    var sb_a: ?*anyopaque = null; var scnt_a: ?*anyopaque = null;
                    var po_a = self.d_qsa_part_o; var pm_a = self.d_qsa_part_m; var pl_a = self.d_qsa_part_l;
                    var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var ns_a: u32 = 16; var qks_a = qk_scale;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&sb_a), @ptrCast(&scnt_a), @ptrCast(&po_a), @ptrCast(&pm_a), @ptrCast(&pl_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&ns_a), @ptrCast(&qks_a) };
                    try self.rt.launch(self.dk.qsa_sparse_flashdecode_q4_0, 2, 16, 1, 256, 1, 1, 0, self.stream, &args);
                }
                {
                    var po_a = self.d_qsa_part_o; var pm_a = self.d_qsa_part_m; var pl_a = self.d_qsa_part_l;
                    var g_a = self.d_qsa_gate; var yo_a = self.d_attn_o; var yq_a = self.d_attn_oq8; var ns_a: u32 = 16;
                    var args = [_]?*anyopaque{ @ptrCast(&po_a), @ptrCast(&pm_a), @ptrCast(&pl_a), @ptrCast(&g_a), @ptrCast(&yo_a), @ptrCast(&yq_a), @ptrCast(&ns_a) };
                    try self.rt.launch(self.dk.qsa_sparse_combine_q8_1, 16, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try self.launchDenseGemv(lw.qsa_wo, self.d_attn_oq8, self.d_attn_o, self.d_y, 1, dim, 4096);
                try self.launchHcPost(1);
                try self.launchHcPre(lw.hc_ffn, 1);
                try self.launchMoeBlock(lw, 1);
                try self.launchHcPost(1);
                try self.launchHcPre(self.mtp.hc_head, 1);
                try self.launchDenseGemv(self.output, self.d_xq8, self.d_x, self.d_logits, 1, lm_rows, dim);
                {
                    var l_a = self.d_logits; var o_a = self.d_out_ids; var v_a = lm_rows;
                    var args = [_]?*anyopaque{ @ptrCast(&l_a), @ptrCast(&o_a), @ptrCast(&v_a) };
                    try self.rt.launch(self.dk.argmax, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.mtp_draft_graphs[gidx]));
                try hip.check(self.rt.hipGraphInstantiate(&self.mtp_draft_graph_execs[gidx], self.mtp_draft_graphs[gidx], null, null, 0));
                self.d_R = saved_R;
            }
            try hip.check(self.rt.hipGraphLaunch(self.mtp_draft_graph_execs[gidx], self.stream));
            try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.out_ids, self.d_out_ids, 4, hip.hipMemcpyDeviceToHost, self.stream));
            try self.rt.syncStreamFast(self.stream, self.sync_event, self.spin_wait);
            cur_tok = self.h_stage.out_ids[0];
            out_drafts[step] = cur_tok;
        }
        // Restore d_pos to pos_before for trunk verify
        self.h_stage.pos = pos_before;
        try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        return depth;
    }

    pub const VerifyMtpResult = struct {
        n_accept: usize,
        bonus_tok: u32,
    };

    /// Verify M = 2..4 tokens via captured HIP Graph with exact atomic GDN+PLE+QSA rollback on mismatch.
    pub fn verifyBlockMtp(self: *Qwen4Engine, block_tokens: []const u32, params: sampler.SamplerParams, rng_counter: u64) !VerifyMtpResult {
        const M: usize = block_tokens.len;
        if (M < 2 or M > 4) return error.InvalidVerifySize;

        const pos_before = self.pos;
        const prev1_before = self.ple_prev1;
        const prev2_before = self.ple_prev2;
        if (M == 2) {
            try self.ensureMtpSnapshots(); // m=0 snapshots written inline inside GDN kernels (zero pre-copy, zero replay!)
        } else {
            try self.snapshotStatesForMtp();
        }

        const ple_bytes = self.gatherPleRowsHost(block_tokens);
        @memcpy(self.h_stage.tok_ids[0..M], block_tokens);
        try hip.check(self.rt.hipMemcpyAsync(self.d_tok_ids, &self.h_stage.tok_ids, M * 4, hip.hipMemcpyHostToDevice, self.stream));
        if (ple_bytes > 0) {
            try hip.check(self.rt.hipMemcpyAsync(self.d_ple_staged, &self.h_stage.ple_rows, ple_bytes, hip.hipMemcpyHostToDevice, self.stream));
        }

        if (self.verify_graph_execs[M] == null) {
            try hip.check(self.rt.hipStreamBeginCapture(self.stream, 0));
            try self.buildTrunkForward(@intCast(M), true);
            try hip.check(self.rt.hipStreamEndCapture(self.stream, &self.verify_graphs[M]));
            try hip.check(self.rt.hipGraphInstantiate(&self.verify_graph_execs[M], self.verify_graphs[M], null, null, 0));
        }
        try hip.check(self.rt.hipGraphLaunch(self.verify_graph_execs[M], self.stream));
        if (params.temperature > 0.0) {
            // Lossless GPU sampling across all M rows with fixed RNG advance (n_max + 2)
            {
                var l_a = self.d_logits; var wm_a = self.d_samp_max; var v_a = self.n_vocab;
                var args = [_]?*anyopaque{ @ptrCast(&l_a), @ptrCast(&wm_a), @ptrCast(&v_a) };
                try self.rt.launch(self.dk.sample_max_pass1, 32, @intCast(M), 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var l_a = self.d_logits; var wm_a = self.d_samp_max; var cv_a = self.d_samp_cval; var ci_a = self.d_samp_cid; var v_a = self.n_vocab;
                var args = [_]?*anyopaque{ @ptrCast(&l_a), @ptrCast(&wm_a), @ptrCast(&cv_a), @ptrCast(&ci_a), @ptrCast(&v_a) };
                try self.rt.launch(self.dk.sample_filter_pass2, 32, @intCast(M), 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var cv_a = self.d_samp_cval; var ci_a = self.d_samp_cid; var o_a = self.d_out_ids;
                var it_a: f32 = 1.0 / params.temperature; var mp_a = params.min_p; var tp_a = params.top_p;
                var sd_a = params.seed; var ct_a = rng_counter;
                var args = [_]?*anyopaque{ @ptrCast(&cv_a), @ptrCast(&ci_a), @ptrCast(&o_a), @ptrCast(&it_a), @ptrCast(&mp_a), @ptrCast(&tp_a), @ptrCast(&sd_a), @ptrCast(&ct_a) };
                try self.rt.launch(self.dk.sample_reduce_pass3, 1, @intCast(M), 1, 64, 1, 1, 0, self.stream, &args);
            }
        }
        try hip.check(self.rt.hipMemcpyAsync(&self.h_stage.out_ids, self.d_out_ids, M * 4, hip.hipMemcpyDeviceToHost, self.stream));
        try self.rt.syncStreamFast(self.stream, self.sync_event, self.spin_wait);

        var n_accept: usize = 0;
        while (n_accept + 1 < M and self.h_stage.out_ids[n_accept] == block_tokens[n_accept + 1]) : (n_accept += 1) {}
        const bonus_tok = self.h_stage.out_ids[n_accept];

        if (n_accept + 1 < M) {
            if (M == 2) {
                // Zero-replay rollback: gdn_states_snap & gdn_convs_snap already hold exact post-m0 state!
                const s_floats: u32 = 32 * 128 * 128;
                const c_floats: u32 = 3 * 8192;
                for (0..30) |i| {
                    var src_s = self.gdn_states_snap[i]; var dst_s = self.gdn_states[i]; var ns = s_floats;
                    var args_s = [_]?*anyopaque{ @ptrCast(&src_s), @ptrCast(&dst_s), @ptrCast(&ns) };
                    try self.rt.launch(self.dk.copy_f32, ((s_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_s);
                    var src_c = self.gdn_convs_snap[i]; var dst_c = self.gdn_convs[i]; var nc = c_floats;
                    var args_c = [_]?*anyopaque{ @ptrCast(&src_c), @ptrCast(&dst_c), @ptrCast(&nc) };
                    try self.rt.launch(self.dk.copy_f32, ((c_floats / 4) + 255) / 256, 1, 1, 256, 1, 1, 0, self.stream, &args_c);
                }
                self.ple_prev2 = prev1_before;
                self.ple_prev1 = block_tokens[0];
                self.pos = pos_before + 1;
                self.h_stage.pos = self.pos;
                try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
            } else {
                try self.rollbackMtpState(pos_before, prev1_before, prev2_before, block_tokens[0 .. n_accept + 1]);
            }
        } else {
            // All drafts accepted: plug mtp_k_cache for every accepted draft using exact trunk d_R[a],
            // advance PLE history & pos for all M tokens, and copy last row of d_R into slot 0.
            const r_row_bytes: usize = 4 * @as(usize, self.cfg.hidden_size) * 4;
            for (0..n_accept) |a| {
                const h_a: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_R.?) + a * r_row_bytes);
                try self.updateMtpKvFromR(block_tokens[a + 1], pos_before + @as(u32, @intCast(a)), h_a);
            }
            for (block_tokens) |tok| {
                self.ple_prev2 = self.ple_prev1;
                self.ple_prev1 = tok;
            }
            const src_last: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_R.?) + (M - 1) * r_row_bytes);
            try hip.check(self.rt.hipMemcpyAsync(self.d_R, src_last, r_row_bytes, hip.hipMemcpyDeviceToDevice, self.stream));
            self.pos = pos_before + @as(u32, @intCast(M));
            self.h_stage.pos = self.pos;
            try hip.check(self.rt.hipMemcpyAsync(self.d_pos, &self.h_stage.pos, 4, hip.hipMemcpyHostToDevice, self.stream));
        }

        return .{ .n_accept = n_accept, .bonus_tok = bonus_tok };
    }

    fn syncMs(self: *Qwen4Engine, t0: u64) !f64 {
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        const now: u64 = @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
        return @as(f64, @floatFromInt(now - t0)) / 1e6;
    }

    fn clockNs() u64 {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
    }

    /// Profile per-component GPU times of 1 c1 decode token (averaged over 5 runs).
    pub fn profileDecodeBreakdown(self: *Qwen4Engine) !void {
        const dim = self.cfg.hidden_size;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;
        var t_hc: f64 = 0;
        var t_gdn_proj: f64 = 0;
        var t_gdn_rec: f64 = 0;
        var t_qsa_proj: f64 = 0;
        var t_qsa_attn: f64 = 0;
        var t_moe_rt: f64 = 0;
        var t_moe_exps: f64 = 0;
        var t_lm: f64 = 0;
        const reps: usize = 5;
        for (0..reps) |_| {
            var gdn_i: usize = 0;
            var qsa_i: usize = 0;
            try hip.check(self.rt.hipStreamSynchronize(self.stream));
            for (0..40) |l| {
                const lw = &self.layers[l];
                var t0 = clockNs();
                try self.launchHcPre(lw.hc_attn, 1);
                t_hc += try self.syncMs(t0);

                if (!lw.is_qsa) {
                    t0 = clockNs();
                    try self.launchDenseGemv(lw.gdn_qkv_gate, self.d_xq8, self.d_x, self.d_qkvz, 1, 12288, dim);
                    try self.launchDenseGemv(lw.gdn_beta_alpha, self.d_xq8, self.d_x, self.d_ba, 1, 64, dim);
                    t_gdn_proj += try self.syncMs(t0);

                    t0 = clockNs();
                    {
                        var q_a = self.d_qkvz; var cw_a = lw.gdn_conv1d; var cs_a = self.gdn_convs[gdn_i]; var cm0_a: ?*anyopaque = null;
                        var m_a: u32 = 1; var qd_a: u32 = 8192; var st_a: u32 = 12288; var lc_a: u32 = 0;
                        var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&cw_a), @ptrCast(&cs_a), @ptrCast(&cm0_a), @ptrCast(&m_a), @ptrCast(&qd_a), @ptrCast(&st_a), @ptrCast(&lc_a) };
                        try self.rt.launch(self.dk.gdn_conv_silu, 8192 / 256, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    }
                    {
                        var q_a = self.d_qkvz; var st_a: u32 = 12288; var e_a = self.cfg.rms_norm_eps;
                        var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&st_a), @ptrCast(&e_a) };
                        try self.rt.launch(self.dk.gdn_qk_l2norm, 32, 1, 1, 64, 1, 1, 0, self.stream, &args);
                    }
                    {
                        var q_a = self.d_qkvz; var ba_a = self.d_ba; var sa_a = lw.gdn_ssm_a_neg; var dt_a = lw.gdn_dt_bias;
                        var s_a = self.gdn_states[gdn_i]; var sm0_a: ?*anyopaque = null; var o_a = self.d_attn_o; var m_a: u32 = 1; var st_a: u32 = 12288;
                        var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&ba_a), @ptrCast(&sa_a), @ptrCast(&dt_a), @ptrCast(&s_a), @ptrCast(&sm0_a), @ptrCast(&o_a), @ptrCast(&m_a), @ptrCast(&st_a) };
                        try self.rt.launch(self.dk.gdn_recurrence_decode, 32, 8, 1, 64, 1, 1, 0, self.stream, &args);
                    }
                    {
                        var o_a = self.d_attn_o; var q_a = self.d_qkvz; var wn_a = lw.gdn_ssm_norm;
                        var yo_a = self.d_attn_o; var yq_a = self.d_attn_oq8; var st_a: u32 = 12288; var e_a = self.cfg.rms_norm_eps;
                        var args = [_]?*anyopaque{ @ptrCast(&o_a), @ptrCast(&q_a), @ptrCast(&wn_a), @ptrCast(&yo_a), @ptrCast(&yq_a), @ptrCast(&st_a), @ptrCast(&e_a) };
                        try self.rt.launch(self.dk.gdn_gated_rmsnorm_q8_1, 32, 1, 1, 64, 1, 1, 0, self.stream, &args);
                    }
                    t_gdn_rec += try self.syncMs(t0);

                    t0 = clockNs();
                    try self.launchDenseGemv(lw.gdn_ssm_out, self.d_attn_oq8, self.d_attn_o, self.d_y, 1, dim, 4096);
                    t_gdn_proj += try self.syncMs(t0);
                    gdn_i += 1;
                } else {
                    t0 = clockNs();
                    try self.launchDenseGemv(lw.qsa_wq, self.d_xq8, self.d_x, self.d_qkvz, 1, 8192, dim);
                    try self.launchDenseGemv(lw.qsa_wk, self.d_xq8, self.d_x, self.d_qsa_k, 1, 512, dim);
                    try self.launchDenseGemv(lw.qsa_wv, self.d_xq8, self.d_x, self.d_qsa_v, 1, 512, dim);
                    t_qsa_proj += try self.syncMs(t0);

                    t0 = clockNs();
                    {
                        var qi_a = self.d_qkvz; var ki_a = self.d_qsa_k; var vi_a = self.d_qsa_v;
                        var qn_a = lw.qsa_q_norm; var kn_a = lw.qsa_k_norm; var qo_a = self.d_qsa_q; var go_a = self.d_qsa_gate;
                        var kc_a = self.qsa_k_caches[qsa_i]; var vc_a = self.qsa_v_caches[qsa_i];
                        var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var th_a = self.cfg.rope_theta; var e_a = self.cfg.rms_norm_eps; var z_a = zc;
                        var args = [_]?*anyopaque{ @ptrCast(&qi_a), @ptrCast(&ki_a), @ptrCast(&vi_a), @ptrCast(&qn_a), @ptrCast(&kn_a), @ptrCast(&qo_a), @ptrCast(&go_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&th_a), @ptrCast(&e_a), @ptrCast(&z_a) };
                        const fn_store = if (self.kv_kvarn) self.dk.qsa_qkv_rope_store_kvarn else self.dk.qsa_qkv_rope_store_q4_0;
                        try self.rt.launch(fn_store, 18, 1, 1, 64, 1, 1, 0, self.stream, &args);
                    }
                    {
                        const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
                        var q_a = self.d_qsa_q; var kc_a = self.qsa_k_caches[qsa_i]; var vc_a = self.qsa_v_caches[qsa_i];
                        var sb_a: ?*anyopaque = null; var scnt_a: ?*anyopaque = null;
                        var po_a = self.d_qsa_part_o; var pm_a = self.d_qsa_part_m; var pl_a = self.d_qsa_part_l;
                        var p_a = self.d_pos; var cap_a = self.full_ctx_cap; var ns_a: u32 = 16; var qks_a = qk_scale;
                        var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&sb_a), @ptrCast(&scnt_a), @ptrCast(&po_a), @ptrCast(&pm_a), @ptrCast(&pl_a), @ptrCast(&p_a), @ptrCast(&cap_a), @ptrCast(&ns_a), @ptrCast(&qks_a) };
                        const fn_fa = if (self.kv_kvarn) self.dk.qsa_sparse_flashdecode_kvarn else self.dk.qsa_sparse_flashdecode_q4_0;
                        try self.rt.launch(fn_fa, 2, 16, 1, 256, 1, 1, 0, self.stream, &args);
                    }
                    {
                        var po_a = self.d_qsa_part_o; var pm_a = self.d_qsa_part_m; var pl_a = self.d_qsa_part_l;
                        var g_a = self.d_qsa_gate; var yo_a = self.d_attn_o; var yq_a = self.d_attn_oq8; var ns_a: u32 = 16;
                        var args = [_]?*anyopaque{ @ptrCast(&po_a), @ptrCast(&pm_a), @ptrCast(&pl_a), @ptrCast(&g_a), @ptrCast(&yo_a), @ptrCast(&yq_a), @ptrCast(&ns_a) };
                        try self.rt.launch(self.dk.qsa_sparse_combine_q8_1, 16, 1, 1, 256, 1, 1, 0, self.stream, &args);
                    }
                    t_qsa_attn += try self.syncMs(t0);

                    t0 = clockNs();
                    try self.launchDenseGemv(lw.qsa_wo, self.d_attn_oq8, self.d_attn_o, self.d_y, 1, dim, 4096);
                    t_qsa_proj += try self.syncMs(t0);
                    qsa_i += 1;
                }

                t0 = clockNs();
                try self.launchHcPost(1);
                try self.launchHcPre(lw.hc_ffn, 1);
                t_hc += try self.syncMs(t0);

                t0 = clockNs();
                {
                    var wr_a = lw.router_bf16; var x_a = self.d_x; var rl_a = self.d_hc_down;
                    var m_a: u32 = 1; var o_a: u32 = self.cfg.n_expert; var i_a = dim;
                    var gargs = [_]?*anyopaque{ @ptrCast(&wr_a), @ptrCast(&x_a), @ptrCast(&rl_a), @ptrCast(&m_a), @ptrCast(&o_a), @ptrCast(&i_a) };
                    try self.rt.launch(self.dk.gemv_bf16_f32_wide, (self.cfg.n_expert + 7) / 8, 1, 1, 256, 1, 1, 0, self.stream, &gargs);
                    var ws_a = lw.shexp_gate_inp_bf16;
                    var ti_a = self.d_topk_idx; var tw_a = self.d_topk_w; var d_a = dim; var np_a: u32 = 1;
                    var args = [_]?*anyopaque{ @ptrCast(&rl_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&tw_a), @ptrCast(&d_a), @ptrCast(&np_a) };
                    try self.rt.launch(self.dk.moe_topk, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
                }
                t_moe_rt += try self.syncMs(t0);

                t0 = clockNs();
                try self.launchMoeBlock(lw, 1);
                t_moe_exps += try self.syncMs(t0);

                t0 = clockNs();
                try self.launchHcPost(1);
                t_hc += try self.syncMs(t0);
            }
            const t0 = clockNs();
            try self.launchHcPre(self.output_hc, 1);
            try self.launchDenseGemv(self.output, self.d_xq8, self.d_x, self.d_logits, 1, self.n_vocab, dim);
            t_lm += try self.syncMs(t0);
        }
        const f: f64 = @floatFromInt(reps);
        std.debug.print("\n=== c1 DECODE BREAKDOWN (avg ms/tok, uncaptured) ===\n", .{});
        std.debug.print("  HC (80x pre+post):  {d:6.2} ms\n", .{t_hc / f});
        std.debug.print("  GDN proj (30x):     {d:6.2} ms\n", .{t_gdn_proj / f});
        std.debug.print("  GDN rec+conv (30x): {d:6.2} ms\n", .{t_gdn_rec / f});
        std.debug.print("  QSA proj (10x):     {d:6.2} ms\n", .{t_qsa_proj / f});
        std.debug.print("  QSA attn (10x):     {d:6.2} ms\n", .{t_qsa_attn / f});
        std.debug.print("  MoE router (40x):   {d:6.2} ms\n", .{t_moe_rt / f});
        std.debug.print("  MoE exps (40x):     {d:6.2} ms\n", .{t_moe_exps / f});
        std.debug.print("  LM head (248K):     {d:6.2} ms\n", .{t_lm / f});
        std.debug.print("  SUM:                {d:6.2} ms\n", .{(t_hc + t_gdn_proj + t_gdn_rec + t_qsa_proj + t_qsa_attn + t_moe_rt + t_moe_exps + t_lm) / f});
    }

    /// Profile per-component GPU times of 1 C=128 prefill chunk.
    pub fn profilePrefillBreakdown(self: *Qwen4Engine) !void {
        const pk = self.pk orelse return;
        const clen: u32 = 128;
        const dim = self.cfg.hidden_size;
        const ffn = self.cfg.expert_ffn_dim;
        const zc: u32 = if (self.zero_centered_norm) 1 else 0;
        var t_hc: f64 = 0;
        var t_gdn_proj: f64 = 0;
        var t_gdn_wy: f64 = 0;
        var t_qsa_proj: f64 = 0;
        var t_qsa_wmma: f64 = 0;
        var t_moe_rt_sort: f64 = 0;
        var t_moe_routed: f64 = 0;
        var t_moe_shexp: f64 = 0;
        try hip.check(self.rt.hipStreamSynchronize(self.stream));
        var gdn_i: usize = 0;
        var qsa_i: usize = 0;
        for (0..40) |l| {
            const lw = &self.layers[l];
            var t0 = clockNs();
            try self.launchPrefillHcPre(lw.hc_attn, clen);
            t_hc += try self.syncMs(t0);

            if (!lw.is_qsa) {
                t0 = clockNs();
                try self.launchPrefillGemm(lw.gdn_qkv_gate, self.ps.x, self.ps.qkvz, clen, 12288, dim);
                try self.launchPrefillGemm(lw.gdn_beta_alpha, self.ps.x, self.ps.ba, clen, 64, dim);
                t_gdn_proj += try self.syncMs(t0);

                t0 = clockNs();
                {
                    var q_a = self.ps.qkvz; var ba_a = self.ps.ba; var sa_a = lw.gdn_ssm_a_neg; var dt_a = lw.gdn_dt_bias;
                    var s_a = self.gdn_states[gdn_i]; var o_a = self.ps.attn_o; var t_a = clen; var st_a: u32 = 12288;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&ba_a), @ptrCast(&sa_a), @ptrCast(&dt_a), @ptrCast(&s_a), @ptrCast(&o_a), @ptrCast(&t_a), @ptrCast(&st_a) };
                    try self.rt.launch(pk.gdn_wy_chunk64_wmma, 32, 4, 1, 128, 1, 1, 0, self.stream, &args);
                }
                t_gdn_wy += try self.syncMs(t0);

                t0 = clockNs();
                try self.launchPrefillGemm(lw.gdn_ssm_out, self.ps.attn_o, self.ps.y, clen, dim, 4096);
                t_gdn_proj += try self.syncMs(t0);
                gdn_i += 1;
            } else {
                t0 = clockNs();
                try self.launchPrefillGemm(lw.qsa_wq, self.ps.x, self.ps.qkvz, clen, 8192, dim);
                try self.launchPrefillGemm(lw.qsa_wk, self.ps.x, self.ps.qsa_k, clen, 512, dim);
                try self.launchPrefillGemm(lw.qsa_wv, self.ps.x, self.ps.qsa_v, clen, 512, dim);
                t_qsa_proj += try self.syncMs(t0);

                t0 = clockNs();
                {
                    const qk_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
                    var q_a = self.ps.qsa_q; var g_a = self.ps.qsa_gate;
                    var kc_a = self.qsa_k_caches[qsa_i]; var vc_a = self.qsa_v_caches[qsa_i];
                    var sb_a: ?*anyopaque = null; var o_a = self.ps.attn_o;
                    var qp_a = self.d_pos; var tq_a = clen; var ns_a: u32 = 0; var cap_a = self.full_ctx_cap;
                    var qks_a = qk_scale; var kv_a: u32 = if (self.kv_kvarn) 1 else 0;
                    var args = [_]?*anyopaque{ @ptrCast(&q_a), @ptrCast(&g_a), @ptrCast(&kc_a), @ptrCast(&vc_a), @ptrCast(&sb_a), @ptrCast(&o_a), @ptrCast(&qp_a), @ptrCast(&tq_a), @ptrCast(&ns_a), @ptrCast(&cap_a), @ptrCast(&qks_a), @ptrCast(&kv_a) };
                    try self.rt.launch(pk.qsa_block_sparse_wmma, (clen + 15) / 16, 2, 4, 256, 1, 1, 0, self.stream, &args);
                }
                t_qsa_wmma += try self.syncMs(t0);

                t0 = clockNs();
                try self.launchPrefillGemm(lw.qsa_wo, self.ps.attn_o, self.ps.y, clen, dim, 4096);
                t_qsa_proj += try self.syncMs(t0);
                qsa_i += 1;
            }

            t0 = clockNs();
            try self.launchPrefillHcPost(clen);
            try self.launchPrefillHcPre(lw.hc_ffn, clen);
            t_hc += try self.syncMs(t0);

            t0 = clockNs();
            {
                var wr_a = lw.router_bf16; var ws_a = lw.shexp_gate_inp_bf16; var x_a = self.ps.x;
                var ti_a = self.ps.topk_idx; var tw_a = self.ps.topk_w; var d_a = dim; var np_a: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&wr_a), @ptrCast(&ws_a), @ptrCast(&x_a), @ptrCast(&ti_a), @ptrCast(&tw_a), @ptrCast(&d_a), @ptrCast(&np_a) };
                try self.rt.launch(self.dk.moe_router, 1, clen, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var ti_a = self.ps.topk_idx; var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt;
                var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot; var t_a = clen;
                var args = [_]?*anyopaque{ @ptrCast(&ti_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&t_a) };
                try self.rt.launch(self.dk.moe_group_sort, 1, 1, 1, 256, 1, 1, 0, self.stream, &args);
            }
            t_moe_rt_sort += try self.syncMs(t0);

            t0 = clockNs();
            {
                var we_a = lw.ffn_gate_exps.ptr; var x_a = self.ps.xq8;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_gate; var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_gate_exps.gtype); var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&x_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(self.dk.moe_grouped_q34_q8_1, (ffn + 31) / 32, 256, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_up_exps.ptr; var x_a = self.ps.xq8;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_up; var o_a = ffn; var i_a = dim; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_up_exps.gtype); var xps_a: u32 = 0;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&x_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(self.dk.moe_grouped_q34_q8_1, (ffn + 31) / 32, 256, 1, 256, 1, 1, 0, self.stream, &args);
            }
            {
                var we_a = lw.ffn_down_exps.ptr; var x_a = self.ps.moe_act_q8;
                var eo_a = self.ps.exp_off; var ec_a = self.ps.exp_cnt; var pt_a = self.ps.pair_tok; var ps_a = self.ps.pair_slot;
                var y_a = self.ps.moe_down; var o_a = dim; var i_a = ffn; var ne_a = self.cfg.n_expert;
                var ge_a: u32 = @intFromEnum(lw.ffn_down_exps.gtype); var xps_a: u32 = 1;
                var args = [_]?*anyopaque{ @ptrCast(&we_a), @ptrCast(&x_a), @ptrCast(&eo_a), @ptrCast(&ec_a), @ptrCast(&pt_a), @ptrCast(&ps_a), @ptrCast(&y_a), @ptrCast(&o_a), @ptrCast(&i_a), @ptrCast(&ne_a), @ptrCast(&ge_a), @ptrCast(&xps_a) };
                try self.rt.launch(self.dk.moe_grouped_q34_q8_1, (dim + 31) / 32, 256, 1, 256, 1, 1, 0, self.stream, &args);
            }
            t_moe_routed += try self.syncMs(t0);

            t0 = clockNs();
            try self.launchPrefillGemm(lw.ffn_gate_shexp, self.ps.x, self.ps.shexp_tmp, clen, ffn, dim);
            try self.launchPrefillGemm(lw.ffn_up_shexp, self.ps.x, self.ps.shexp_tmp, clen, ffn, dim);
            try self.launchPrefillGemm(lw.ffn_down_shexp, self.ps.shexp_tmp, self.ps.y, clen, dim, ffn);
            t_moe_shexp += try self.syncMs(t0);
            _ = zc;
        }
        const sum = t_hc + t_gdn_proj + t_gdn_wy + t_qsa_proj + t_qsa_wmma + t_moe_rt_sort + t_moe_routed + t_moe_shexp;
        std.debug.print("\n=== C=128 PREFILL BREAKDOWN (ms per 128 tok = {d:.1} tok/s) ===\n", .{128.0 / (sum / 1000.0)});
        std.debug.print("  HC (80x WMMA):      {d:6.2} ms\n", .{t_hc});
        std.debug.print("  GDN proj (30x):     {d:6.2} ms\n", .{t_gdn_proj});
        std.debug.print("  GDN WY (30x):       {d:6.2} ms\n", .{t_gdn_wy});
        std.debug.print("  QSA proj (10x):     {d:6.2} ms\n", .{t_qsa_proj});
        std.debug.print("  QSA WMMA (10x):     {d:6.2} ms\n", .{t_qsa_wmma});
        std.debug.print("  MoE rt+sort (40x):  {d:6.2} ms\n", .{t_moe_rt_sort});
        std.debug.print("  MoE routed (40x):   {d:6.2} ms\n", .{t_moe_routed});
        std.debug.print("  MoE shexp (40x):    {d:6.2} ms\n", .{t_moe_shexp});
        std.debug.print("  SUM:                {d:6.2} ms\n", .{sum});
    }
};
