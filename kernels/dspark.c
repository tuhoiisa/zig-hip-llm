#define LDS_BARRIER() do { __asm__ __volatile__("s_wait_dscnt 0" ::: "memory"); __builtin_amdgcn_s_barrier(); } while(0)

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef _Float16 half;
typedef float float4 __attribute__((ext_vector_type(4)));

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; half f; } v;
    v.u = h;
    return (float)v.f;
}

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    union { uint16_t u; half h; } v;
    v.h = (half)f;
    return v.u;
}

static inline float bpermute_w64(unsigned int target_lane, float val) {
    union { float f; int i; } in_u, out_u;
    in_u.f = val;
    out_u.i = __builtin_amdgcn_ds_bpermute((int)(target_lane << 2), in_u.i);
    return out_u.f;
}

static inline float wave64_sum(float val) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 63;
    val += bpermute_w64(lane ^ 32, val);
    val += bpermute_w64(lane ^ 16, val);
    val += bpermute_w64(lane ^ 8, val);
    val += bpermute_w64(lane ^ 4, val);
    val += bpermute_w64(lane ^ 2, val);
    val += bpermute_w64(lane ^ 1, val);
    return val;
}

static inline float fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    float e = __builtin_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[16];
} block_q4_0;

// 1. Mix 4 target hidden taps -> RMSNorm * weight
// taps: [M, 4, dim], fuse: [4, 4] (row mix_idx, col 0..3), norm_w: [dim], out: [M, dim]
// Grid: (M, 1, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) float lds_d_red[4];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_mix_norm_f32(const float* __restrict__ taps,
                         const float* __restrict__ fuse,
                         const float* __restrict__ norm_w,
                         float* __restrict__ out,
                         uint32_t mix_idx, uint32_t tap_stride_m, uint32_t dim, float eps) {
    uint32_t t = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;

    const float* fm = fuse + mix_idx * 4;
    float f0 = fm[0], f1 = fm[1], f2 = fm[2], f3 = fm[3];
    uint64_t m_stride = (uint64_t)tap_stride_m * dim;
    const float* tp = taps + (uint64_t)t * dim;
    float* dst = out + (uint64_t)t * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = f0 * tp[i] + f1 * tp[m_stride + i] + f2 * tp[2 * m_stride + i] + f3 * tp[3 * m_stride + i];
        dst[i] = v;
        ss += v * v;
    }
    ss = wave64_sum(ss);
    if (lane == 0) lds_d_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        float tot = lds_d_red[0] + lds_d_red[1] + lds_d_red[2] + lds_d_red[3];
        lds_d_red[0] = 1.0f / __builtin_sqrtf(tot / (float)dim + eps);
    }
    LDS_BARRIER();
    float sc = lds_d_red[0];
    for (uint32_t i = tid; i < dim; i += 256) {
        dst[i] = dst[i] * sc * norm_w[i];
    }
}

// 2. Batched Q4_0 GEMM for M <= 8 tokens: y[M, out_dim] = x[M, in_dim] * W[out_dim, in_dim]^T
// Reads each Q4_0 weight block ONCE for all M tokens!
// Grid: (ceil(out_dim / 4), 1, 1), Block: (256, 1, 1) -> 4 Wave64 warps
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_gemm_q4_0_f32(const block_q4_0* __restrict__ W,
                          const float* __restrict__ x,
                          float* __restrict__ y,
                          uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4 + warp;
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 5;
    const block_q4_0* w_row = W + (uint64_t)row * nb;

    float acc[8];
    for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

    for (uint32_t b = lane; b < nb; b += 64) {
        float d = fp16_to_f32(w_row[b].d);
        float w[32];
        for (int j = 0; j < 4; j++) {
            uint32_t qw;
            __builtin_memcpy(&qw, w_row[b].qs + j * 4, 4);
            int j4 = j * 4;
            w[j4 + 0]      = d * (float)((int)(qw & 0x0F) - 8);
            w[j4 + 1]      = d * (float)((int)((qw >> 8) & 0x0F) - 8);
            w[j4 + 2]      = d * (float)((int)((qw >> 16) & 0x0F) - 8);
            w[j4 + 3]      = d * (float)((int)((qw >> 24) & 0x0F) - 8);
            w[16 + j4 + 0] = d * (float)((int)((qw >> 4) & 0x0F) - 8);
            w[16 + j4 + 1] = d * (float)((int)((qw >> 12) & 0x0F) - 8);
            w[16 + j4 + 2] = d * (float)((int)((qw >> 20) & 0x0F) - 8);
            w[16 + j4 + 3] = d * (float)((int)(qw >> 28) - 8);
        }
        for (uint32_t m = 0; m < M; m++) {
            const float4* x4 = (const float4*)(x + (uint64_t)m * in_dim + (b << 5));
            float bs = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 xv = x4[i];
                int k = i * 4;
                bs += w[k + 0] * xv.x + w[k + 1] * xv.y + w[k + 2] * xv.z + w[k + 3] * xv.w;
            }
            acc[m] += bs;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float s = wave64_sum(acc[m]);
        if (lane == 0) y[(uint64_t)m * out_dim + row] = s;
    }
}

// 3. Per-head RMSNorm + NeoX RoPE on [M, n_head, head_dim]
// Grid: (n_head, M, 1), Block: (64, 1, 1) -> 1 Wave64 per head
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void dspark_head_norm_rope_f32(float* __restrict__ X,
                               const float* __restrict__ norm_w,
                               const uint32_t* __restrict__ pos_ptr,
                               uint32_t n_head, uint32_t head_dim,
                               float eps, float freq_base, uint32_t do_rope) {
    uint32_t pos_start = pos_ptr[0];
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x(); // 0..63

    float* xh = X + ((uint64_t)t * n_head + h) * head_dim;
    float x0 = xh[lane];
    float x1 = xh[lane + 64]; // half_d = 64

    if (norm_w != 0) {
        float ss = wave64_sum(x0 * x0 + x1 * x1);
        float sc = 1.0f / __builtin_sqrtf(ss / (float)head_dim + eps);
        x0 *= sc * norm_w[lane];
        x1 *= sc * norm_w[lane + 64];
    } else {
        float ss = wave64_sum(x0 * x0 + x1 * x1);
        float sc = 1.0f / __builtin_sqrtf(ss / (float)head_dim + eps);
        x0 *= sc;
        x1 *= sc;
    }

    if (do_rope) {
        float pos = (float)(pos_start + t);
        float inv_freq = 1.0f / __builtin_powf(freq_base, (float)(2 * lane) / (float)head_dim);
        float theta = pos * inv_freq;
        float c = __builtin_cosf(theta);
        float s = __builtin_sinf(theta);
        float rx0 = x0 * c - x1 * s;
        float rx1 = x0 * s + x1 * c;
        xh[lane] = rx0;
        xh[lane + 64] = rx1;
    } else {
        xh[lane] = x0;
        xh[lane + 64] = x1;
    }
}

// 4. Store [M, n_head_kv, head_dim] F32 into FP16 KV ring cache [cap, n_head_kv, head_dim]
// Grid: (ceil(kv_dim / 256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_kv_store_f16(const float* __restrict__ K, const float* __restrict__ V,
                         uint16_t* __restrict__ Kc, uint16_t* __restrict__ Vc,
                         const uint32_t* __restrict__ pos_ptr, uint32_t cap, uint32_t kv_dim) {
    uint32_t pos_start = pos_ptr[0];
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i < kv_dim) {
        uint32_t slot = (pos_start + t) % cap;
        uint64_t src = (uint64_t)t * kv_dim + i;
        uint64_t dst = (uint64_t)slot * kv_dim + i;
        Kc[dst] = f32_to_fp16_bits(K[src]);
        Vc[dst] = f32_to_fp16_bits(V[src]);
    }
}

// 5. Non-causal GQA Attention over [ctx_start..ctx_end-1] in FP16 KV cache + current [M] K_self, V_self
// Note: if K_self/V_self were already stored in Kc/Vc at pos_start..pos_start+M-1, we just attend to [start .. pos_start + M - 1] non-causally!
// Grid: (n_head, M, 1), Block: (64, 1, 1) -> 1 Wave64 per (head, query)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void dspark_attn_noncausal_f16(const float* __restrict__ Q,
                               const uint16_t* __restrict__ Kc,
                               const uint16_t* __restrict__ Vc,
                               float* __restrict__ out,
                               const uint32_t* __restrict__ pos_ptr, uint32_t M,
                               uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                               uint32_t cap, float qk_scale) {
    uint32_t pos_anchor = pos_ptr[0];
    uint32_t end_pos = pos_anchor + M;
    uint32_t start_pos = (end_pos > cap) ? (end_pos - cap) : 0;
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t qt = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t kv_h = h / (n_head / n_head_kv);

    const float* qh = Q + ((uint64_t)qt * n_head + h) * head_dim;
    float q0 = qh[lane];
    float q1 = qh[lane + 64];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    uint32_t kv_stride = n_head_kv * head_dim;

    for (uint32_t t = start_pos; t < end_pos; t++) {
        uint32_t slot = t % cap;
        uint64_t off = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim;
        float k0 = fp16_to_f32(Kc[off + lane]);
        float k1 = fp16_to_f32(Kc[off + lane + 64]);
        float sc = wave64_sum(q0 * k0 + q1 * k1) * qk_scale;
        float mn = sc > m_i ? sc : m_i;
        float al = (l_i == 0.0f) ? 0.0f : __builtin_expf(m_i - mn);
        float p = __builtin_expf(sc - mn);
        l_i = l_i * al + p;
        float v0 = fp16_to_f32(Vc[off + lane]);
        float v1 = fp16_to_f32(Vc[off + lane + 64]);
        a0 = a0 * al + p * v0;
        a1 = a1 * al + p * v1;
        m_i = mn;
    }
    float inv_l = 1.0f / l_i;
    float* oh = out + ((uint64_t)qt * n_head + h) * head_dim;
    oh[lane] = a0 * inv_l;
    oh[lane + 64] = a1 * inv_l;
}

// 6. SwiGLU: out = silu(gate) * up
// Grid: (ceil(n / 256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_swiglu_f32(const float* __restrict__ gate, const float* __restrict__ up,
                       float* __restrict__ out, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i < n) {
        uint64_t idx = (uint64_t)t * n + i;
        float g = gate[idx];
        float s = g / (1.0f + __builtin_expf(-g));
        out[idx] = s * up[idx];
    }
}

// 7. Markov RNN step:
//   joint_in[5120] = [state[256], markov_w1[prev_tok, 256], hidden_i[2304], f_rnn[2304]]
//   joint_out[768] = joint_proj * joint_in + joint_bias
//   gate = sigmoid(joint_out[0..256]), cand = tanh(joint_out[256..512]), m_out = tanh(joint_out[512..768])
//   state = cand + gate * (state - cand)
//   Then out_hidden = hidden_i + (dspark_hidden_out * m_out + dspark_hidden_out_b)
// We split into: (a) bf16_matvec for joint_proj (768 x 5120) + dspark_hidden_out (2304 x 256), (b) tiny elementwise GRU update
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_markov_pack_f32(const float* __restrict__ state,
                            const uint16_t* __restrict__ w1_bf16,
                            const float* __restrict__ hidden_i,
                            const float* __restrict__ f_rnn,
                            float* __restrict__ joint_in,
                            uint32_t prev_tok, uint32_t rank, uint32_t dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t total = 2 * rank + 2 * dim;
    if (i < total) {
        if (i < rank) {
            joint_in[i] = state[i];
        } else if (i < 2 * rank) {
            joint_in[i] = bf16_to_f32(w1_bf16[i - rank]);
        } else if (i < 2 * rank + dim) {
            joint_in[i] = hidden_i[i - 2 * rank];
        } else {
            joint_in[i] = f_rnn[i - 2 * rank - dim];
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_bf16_gemv_bias(const uint16_t* __restrict__ W,
                          const float* __restrict__ bias,
                          const float* __restrict__ x,
                          float* __restrict__ y,
                          uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4 + warp;
    if (row >= out_dim) return;

    const uint16_t* wr = W + (uint64_t)row * in_dim;
    float sum = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 64) {
        sum += bf16_to_f32(wr[i]) * x[i];
    }
    sum = wave64_sum(sum);
    if (lane == 0) y[row] = sum + (bias ? bias[row] : 0.0f);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_gru_update_f32(const float* __restrict__ joint_out,
                           float* __restrict__ state,
                           float* __restrict__ m_out,
                           uint32_t rank) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < rank) {
        float g = 1.0f / (1.0f + __builtin_expf(-joint_out[i]));
        float c = fast_tanhf(joint_out[rank + i]);
        float s = state[i];
        state[i] = c + g * (s - c);
        m_out[i] = fast_tanhf(joint_out[2 * rank + i]);
    }
}

typedef signed char int8_t;

typedef struct __attribute__((packed)) {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} block_q6_K;

// Batched Q6_K GEMM for M <= 8 tokens (used for both draft LM head and target verify LM head!)
// Grid: (ceil(out_dim / 4), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_gemm_q6_k_m8(const uint8_t* __restrict__ W,
                         const float* __restrict__ x,
                         float* __restrict__ y,
                         uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4 + warp;
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 208;
    const uint16_t* dp_row = (const uint16_t*)(W + total_blocks * 208) + (uint64_t)row * nb;
    uint32_t total_sub = nb << 3;
    float acc[8];
    for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

    for (uint32_t s = lane; s < total_sub; s += 64) {
        uint32_t b = s >> 3;
        uint32_t sub = s & 7;
        uint32_t half_idx = sub >> 2;
        uint32_t qtr = sub & 3;
        float d = fp16_to_f32(dp_row[b]);
        const uint8_t* qp = qp_row + (uint64_t)b * 208;
        const uint8_t* ql = qp + half_idx * 64 + ((qtr & 1) * 32);
        const uint8_t* qh = qp + 128 + half_idx * 32;
        const int8_t* sc = (const int8_t*)(qp + 192 + half_idx * 8 + qtr * 2);
        uint32_t shift_qh = qtr * 2;
        uint32_t shift_ql = (qtr >> 1) * 4;
        float d0 = d * (float)sc[0];
        float d1 = d * (float)sc[1];

        float w[32];
        for (int l = 0; l < 16; l++) {
            int8_t q0 = (int8_t)(((ql[l] >> shift_ql) & 0xF) | (((qh[l] >> shift_qh) & 3) << 4)) - 32;
            w[l] = d0 * (float)q0;
        }
        for (int l = 16; l < 32; l++) {
            int8_t q1 = (int8_t)(((ql[l] >> shift_ql) & 0xF) | (((qh[l] >> shift_qh) & 3) << 4)) - 32;
            w[l] = d1 * (float)q1;
        }
        uint32_t x_off = (b << 8) + sub * 32;
        for (uint32_t m = 0; m < M; m++) {
            const float4* x4 = (const float4*)(x + (uint64_t)m * in_dim + x_off);
            float bs = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 xv = x4[i];
                int k = i * 4;
                bs += w[k+0] * xv.x + w[k+1] * xv.y + w[k+2] * xv.z + w[k+3] * xv.w;
            }
            acc[m] += bs;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = wave64_sum(acc[m]);
        if (lane == 0) y[(uint64_t)m * out_dim + row] = res;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_add_f32(float* __restrict__ a, const float* __restrict__ b, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) a[i] += b[i];
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_fill_mask_f32(float* __restrict__ dst, const float* __restrict__ mask_embd,
                          uint32_t M, uint32_t dim, uint32_t mask_count) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y() + 1;
    if (t < M && i < dim) {
        uint32_t m_idx = (mask_count > 1) ? (t - 1) : 0;
        dst[(uint64_t)t * dim + i] = mask_embd[(uint64_t)m_idx * dim + i];
    }
}

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[32];
} block_q8_0;

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_gemm_q8_0_f32(const block_q8_0* __restrict__ W,
                          const float* __restrict__ x,
                          float* __restrict__ y,
                          uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4 + warp;
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 5;
    const block_q8_0* w_row = W + (uint64_t)row * nb;
    float acc[8];
    for (uint32_t m = 0; m < M; m++) acc[m] = 0.0f;

    for (uint32_t b = lane; b < nb; b += 64) {
        float d = fp16_to_f32(w_row[b].d);
        float w[32];
        for (int j = 0; j < 32; j++) w[j] = d * (float)w_row[b].qs[j];
        for (uint32_t m = 0; m < M; m++) {
            const float4* x4 = (const float4*)(x + (uint64_t)m * in_dim + (b << 5));
            float bs = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 xv = x4[i];
                int k = i * 4;
                bs += w[k+0] * xv.x + w[k+1] * xv.y + w[k+2] * xv.z + w[k+3] * xv.w;
            }
            acc[m] += bs;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float s = wave64_sum(acc[m]);
        if (lane == 0) y[(uint64_t)m * out_dim + row] = s;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_add_copy_f32(const float* __restrict__ a, const float* __restrict__ b,
                       float* __restrict__ out, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) out[i] = a[i] + b[i];
}

// Pre-fold W_fold = W_lm_head (Q6_K [n_vocab, 2304]) @ W_hidden_out (BF16 [2304, 256]) -> Q8_0 [n_vocab, 256]
// Grid: (n_vocab, 1, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) float lds_fold_row[256];
static __attribute__((address_space(3), loader_uninitialized)) int8_t lds_fold_q8[256];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_fold_q6k_bf16_to_q8_0(const uint8_t* __restrict__ W_lm,
                                  const uint16_t* __restrict__ W_ho_bf16,
                                  block_q8_0* __restrict__ W_fold,
                                  uint32_t n_vocab, uint32_t dim, uint32_t rank) {
    uint32_t v = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    if (v >= n_vocab) return;

    uint32_t nb = dim >> 8;
    uint64_t total_blocks = (uint64_t)n_vocab * nb;
    const uint8_t* qp_row = W_lm + ((uint64_t)v * nb) * 208;
    const uint16_t* dp_row = (const uint16_t*)(W_lm + total_blocks * 208) + (uint64_t)v * nb;
    float acc = 0.0f;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t half_idx = tid >> 7;
        uint32_t sub_in_half = tid & 127;
        uint32_t qtr = sub_in_half >> 5;
        uint32_t l = sub_in_half & 31;
        uint32_t sc_idx = half_idx * 8 + qtr * 2 + (l >> 4);
        const uint8_t* qp = qp_row + (uint64_t)b * 208;
        const uint8_t* ql = qp + half_idx * 64 + ((qtr & 1) * 32);
        const uint8_t* qh = qp + 128 + half_idx * 32;
        const int8_t* scales = (const int8_t*)(qp + 192);
        uint32_t shift_qh = qtr * 2;
        uint32_t shift_ql = (qtr >> 1) * 4;
        int8_t q = (int8_t)(((ql[l] >> shift_ql) & 0xF) | (((qh[l] >> shift_qh) & 3) << 4)) - 32;
        lds_fold_row[tid] = fp16_to_f32(dp_row[b]) * (float)scales[sc_idx] * (float)q;
        LDS_BARRIER();

        uint32_t k_base = b << 8;
        for (uint32_t k = 0; k < 256; k++) {
            acc += lds_fold_row[k] * bf16_to_f32(W_ho_bf16[(uint64_t)(k_base + k) * rank + tid]);
        }
        LDS_BARRIER();
    }

    // Quantize acc[0..255] into 8 Q8_0 blocks of 32
    uint32_t lane = tid & 63;
    float max_v = acc < 0.0f ? -acc : acc;
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = bpermute_w64(lane ^ off, max_v);
        if (ov > max_v) max_v = ov;
    }
    float d = max_v / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    float scaled = acc * id;
    int qval = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
    if (qval < -127) qval = -127;
    if (qval > 127) qval = 127;
    lds_fold_q8[tid] = (int8_t)qval;
    LDS_BARRIER();

    uint32_t blk_i = tid >> 5;
    uint32_t in_b = tid & 31;
    block_q8_0* out_b = W_fold + (uint64_t)v * (rank >> 5) + blk_i;
    if (in_b == 0) out_b->d = f32_to_fp16_bits(d);
    out_b->qs[in_b] = lds_fold_q8[blk_i * 32 + in_b];
}

// Fast Markov correction: out_logits[v] = base_logits[v] + b_fold[v] + dot(W_fold_q8_0[v], u)
// Grid: (ceil(out_dim / 4), 1, 1), Block: (256, 1, 1) -> 1 Wave64 per row, 8 Q8_0 blocks/row
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dspark_gemv_q8_0_add_f32(const block_q8_0* __restrict__ W_fold,
                              const float* __restrict__ b_fold,
                              const float* __restrict__ base_logits,
                              const float* __restrict__ u,
                              float* __restrict__ out_logits,
                              uint32_t out_dim, uint32_t rank) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4 + warp;
    if (row >= out_dim) return;

    uint32_t nb = rank >> 5; // 8
    const block_q8_0* w_row = W_fold + (uint64_t)row * nb;
    float sum = 0.0f;
    if (lane < nb) {
        float d = fp16_to_f32(w_row[lane].d);
        const float4* x4 = (const float4*)(u + (lane << 5));
        const int8_t* qs = w_row[lane].qs;
        float bs = 0.0f;
        for (int i = 0; i < 8; i++) {
            float4 xv = x4[i];
            int k = i * 4;
            bs += (float)qs[k+0] * xv.x + (float)qs[k+1] * xv.y + (float)qs[k+2] * xv.z + (float)qs[k+3] * xv.w;
        }
        sum = d * bs;
    }
    sum = wave64_sum(sum);
    if (lane == 0) out_logits[row] = base_logits[row] + b_fold[row] + sum;
}
