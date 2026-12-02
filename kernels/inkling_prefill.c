#define LDS_BARRIER() do { __asm__ __volatile__("s_wait_dscnt 0" ::: "memory"); __builtin_amdgcn_s_barrier(); } while(0)
// Native RDNA 4 (gfx1200) Wave32 Prefill Kernels (WMMA 16x16x16 + FlashAttention)
// Compiled with: zig clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -mno-wavefrontsize64 -O3

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef _Float16 half;
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; half f; } v;
    v.u = h;
    return (float)v.f;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    union { uint16_t u; half h; } v;
    v.h = (half)f;
    return v.u;
}

static inline float bpermute_w32(unsigned int target_lane, float val) {
    union { float f; int i; } in_u, out_u;
    in_u.f = val;
    out_u.i = __builtin_amdgcn_ds_bpermute((int)(target_lane << 2), in_u.i);
    return out_u.f;
}

static inline float wave32_sum(float val) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31;
    val += bpermute_w32(lane ^ 16, val);
    val += bpermute_w32(lane ^ 8, val);
    val += bpermute_w32(lane ^ 4, val);
    val += bpermute_w32(lane ^ 2, val);
    val += bpermute_w32(lane ^ 1, val);
    return val;
}

static inline float wave32_max(float val) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31;
    float r;
    r = bpermute_w32(lane ^ 16, val); if (r > val) val = r;
    r = bpermute_w32(lane ^ 8, val);  if (r > val) val = r;
    r = bpermute_w32(lane ^ 4, val);  if (r > val) val = r;
    r = bpermute_w32(lane ^ 2, val);  if (r > val) val = r;
    r = bpermute_w32(lane ^ 1, val);  if (r > val) val = r;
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

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[32];
} block_q8_0;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} block_q4_K;

typedef struct __attribute__((packed)) {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} block_q6_K;

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// 1. Convert [M, K] f32 -> [M_pad, K] half (zero-padding rows >= M)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void f32_to_f16_pad(const float* __restrict__ src, half* __restrict__ dst,
                    uint32_t M, uint32_t M_pad, uint32_t K) {
    uint32_t idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t total = M_pad * K;
    if (idx >= total) return;
    uint32_t r = idx / K;
    dst[idx] = (r < M) ? (half)src[idx] : (half)0.0f;
}

// 2. Dequantize Q4_K [N, K] -> half [N, K] (1 Wave32 per 256-elem block)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dequant_q4_k_f16(const uint8_t* __restrict__ W, half* __restrict__ out,
                      uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t blk_id = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t lane = tid & 31;
    uint32_t nb = K >> 8;
    uint32_t total_blocks = N * nb;
    if (blk_id >= total_blocks) return;

    const uint8_t* qp = W + (uint64_t)blk_id * 128;
    const uint8_t* mp = W + (uint64_t)total_blocks * 128 + (uint64_t)blk_id * 16;
    uint16_t d_u16, dmin_u16;
    __builtin_memcpy(&d_u16, mp, 2);
    __builtin_memcpy(&dmin_u16, mp + 2, 2);
    float d = fp16_to_f32(d_u16);
    float dmin = fp16_to_f32(dmin_u16);
    const uint8_t* scales = mp + 4;
    half* ob = out + (uint64_t)blk_id * 256;

    for (int is = 0; is < 8; is += 2) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(is + 0, scales, &sc1, &m1);
        get_scale_min_k4(is + 1, scales, &sc2, &m2);
        float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
        float d2 = d * (float)sc2, dm2 = dmin * (float)m2;
        uint8_t byte = qp[(is >> 1) * 32 + lane];
        ob[is * 32 + lane]      = (half)(d1 * (float)(byte & 0xF) - dm1);
        ob[(is + 1) * 32 + lane] = (half)(d2 * (float)(byte >> 4)  - dm2);
    }
}

// Dequantize Q8_0 [N, K] -> half [N, K] (1 Wave32 per 32-elem block)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dequant_q8_0_f16(const block_q8_0* __restrict__ W, half* __restrict__ out,
                      uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t blk_id = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t lane = tid & 31;
    uint32_t nb = K >> 5;
    if (blk_id >= N * nb) return;

    float d = fp16_to_f32(W[blk_id].d);
    out[(uint64_t)blk_id * 32 + lane] = (half)(d * (float)W[blk_id].qs[lane]);
}

// Dequantize Q6_K [N, K] -> half [N, K] (1 Wave32 per 256-elem block)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dequant_q6_k_f16(const uint8_t* __restrict__ W, half* __restrict__ out,
                      uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t blk_id = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t lane = tid & 31;
    uint32_t nb = K >> 8;
    uint32_t total_blocks = N * nb;
    if (blk_id >= total_blocks) return;

    const uint8_t* qp = W + (uint64_t)blk_id * 208;
    const uint16_t* dp = (const uint16_t*)(W + (uint64_t)total_blocks * 208);
    float d = fp16_to_f32(dp[blk_id]);
    half* ob = out + (uint64_t)blk_id * 256;
    uint32_t is = lane >> 4;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t* ql = qp + (n >> 1);
        const uint8_t* qh = qp + 128 + (n >> 2);
        const int8_t* sc = (const int8_t*)(qp + 192 + (n >> 4));
        uint8_t ql0 = ql[lane];
        uint8_t ql32 = ql[lane + 32];
        uint8_t qhv = qh[lane];
        int8_t q1 = (int8_t)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
        int8_t q2 = (int8_t)((ql32 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
        int8_t q3 = (int8_t)((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32;
        int8_t q4 = (int8_t)((ql32 >> 4) | (((qhv >> 6) & 3) << 4)) - 32;
        ob[n + lane + 0]  = (half)(d * (float)sc[is + 0] * (float)q1);
        ob[n + lane + 32] = (half)(d * (float)sc[is + 2] * (float)q2);
        ob[n + lane + 64] = (half)(d * (float)sc[is + 4] * (float)q3);
        ob[n + lane + 96] = (half)(d * (float)sc[is + 6] * (float)q4);
    }
}

// 3. Wave32 16x16x16 WMMA GEMM: C[M, N] = A[M_pad, K] * B[N, K]^T
// Grid: (N / 64, M_pad / 64, 1) (supports M_pad multiple of 16; rows >= M are not written)
// Block: (128, 1, 1) = 4 Wave32 warps, each computing 32x32 output tile (K=32, +8 LDS pad)
// LDS = 10240 B <= 16 KB
static __attribute__((address_space(3), loader_uninitialized)) half As_w[64 * 40];
static __attribute__((address_space(3), loader_uninitialized)) half Bs_w[64 * 40];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_f16_wmma_prefill(const half* __restrict__ A,
                           const half* __restrict__ B,
                           float* __restrict__ C,
                           uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t wg_x = __builtin_amdgcn_workgroup_id_x();
    uint32_t wg_y = __builtin_amdgcn_workgroup_id_y();

    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t warp_m = (warp_id >> 1) * 32;
    uint32_t warp_n = (warp_id & 1) * 32;

    uint32_t row_base = wg_y * 64;
    uint32_t col_base = wg_x * 64;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t load_r = tid >> 2;      // 0..31
    uint32_t load_c = (tid & 3) * 8; // 0, 8, 16, 24

    for (uint32_t k = 0; k < K; k += 32) {
        half8 z = {0,0,0,0,0,0,0,0};
        for (uint32_t rp = 0; rp < 2; rp++) {
            uint32_t lr = load_r + rp * 32;
            if (row_base + lr < M) {
                *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40 + load_c]) = *(const half8*)(A + (uint64_t)(row_base + lr) * K + k + load_c);
            } else {
                *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40 + load_c]) = z;
            }
            if (col_base + lr < N) {
                *(__attribute__((address_space(3))) half8*)(&Bs_w[lr * 40 + load_c]) = *(const half8*)(B + (uint64_t)(col_base + lr) * K + k + load_c);
            } else {
                *(__attribute__((address_space(3))) half8*)(&Bs_w[lr * 40 + load_c]) = z;
            }
        }
        LDS_BARRIER();

        uint32_t lane_row = lane_id & 15;
        uint32_t lane_hi = (lane_id >> 4) * 8;

        for (uint32_t ks = 0; ks < 32; ks += 16) {
            half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + lane_row) * 40 + ks + lane_hi]);
            half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + 16 + lane_row) * 40 + ks + lane_hi]);
            half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + lane_row) * 40 + ks + lane_hi]);
            half8 b1 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + 16 + lane_row) * 40 + ks + lane_hi]);

            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
        }
        LDS_BARRIER();
    }

    uint32_t c_col = lane_id & 15;
    uint32_t c_row_off = (lane_id >> 4) * 8;
    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16 < N) C[(uint64_t)r0 * N + c0 + 16] = acc01[i];
        if (r0 + 16 < M && c0 < N) C[(uint64_t)(r0 + 16) * N + c0] = acc10[i];
        if (r0 + 16 < M && c0 + 16 < N) C[(uint64_t)(r0 + 16) * N + c0 + 16] = acc11[i];
    }
}

// 4. Batched ShortConv Prefill: cur[M, n_channels] -> out[M, n_channels]
// Grid: (ceil(n_channels / 256), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void shortconv_prefill_f32(const float* __restrict__ cur, const float* __restrict__ weight,
                           const float* __restrict__ dynamic, float* __restrict__ history,
                           const float* __restrict__ res_add,
                           float* __restrict__ out, uint32_t M, uint32_t n_channels, uint32_t n_heads,
                           float* __restrict__ hist_ckpts, uint32_t ckpt_stride) {
    uint32_t c = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (c >= n_channels) return;

    float h0 = history[c * 3 + 0];
    float h1 = history[c * 3 + 1];
    float h2 = history[c * 3 + 2];
    float w0 = weight[c * 4 + 0];
    float w1 = weight[c * 4 + 1];
    float w2 = weight[c * 4 + 2];
    float w3 = weight[c * 4 + 3];
    uint32_t head_dim = n_channels / n_heads;
    uint32_t h = c / head_dim;

    for (uint32_t t = 0; t < M; t++) {
        uint64_t off = (uint64_t)t * n_channels + c;
        float h3 = cur[off];
        float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
        float res;
        if (dynamic) {
            const float* dyn = dynamic + (uint64_t)t * (n_heads * 4) + h * 4;
            conv += dyn[0] * h3 + dyn[1] * h2 + dyn[2] * h1 + dyn[3] * h0;
            res = (h3 + conv) * (1.0f / 3.0f);
        } else {
            res = (h3 + conv) * 0.4472135955f;
        }
        out[off] = res_add ? (res_add[off] + res) : res;
        h0 = h1;
        h1 = h2;
        h2 = h3;
        if (hist_ckpts) {
            float* hc = hist_ckpts + (uint64_t)t * ckpt_stride + c * 3;
            hc[0] = h0;
            hc[1] = h1;
            hc[2] = h2;
        }
    }
    history[c * 3 + 0] = h0;
    history[c * 3 + 1] = h1;
    history[c * 3 + 2] = h2;
}

static __attribute__((address_space(3), loader_uninitialized)) half Ks_fa[16 * 136];
static __attribute__((address_space(3), loader_uninitialized)) half Vs_fa[16 * 136];
static __attribute__((address_space(3), loader_uninitialized)) float Rs_fa[3 * 16 * 16];

// Zero-Shuffle GFX12 Wave32 WMMA FlashAttention (FP16 SWA KV cache, 3-warp GQA-shared)
// Grid: (n_head_kv, ceil(M / 16), 1), Block: (96, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(96, 96)))
void attn_rel_prefill_wmma_f16(const float* __restrict__ Q,
                               const uint16_t* __restrict__ K_cache,
                               const uint16_t* __restrict__ V_cache,
                               const float* __restrict__ R,
                               const float* __restrict__ rel_bias,
                               const float* __restrict__ sinks,
                               float* __restrict__ out,
                               const uint32_t* __restrict__ pos_ptr,
                               uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                               uint32_t capacity, uint32_t window,
                               uint32_t n_rel, uint32_t n_extent, float qk_scale, uint32_t M) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t q_base = __builtin_amdgcn_workgroup_id_y() * 16;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t w = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lw = lane & 15;
    uint32_t lg = lane >> 4;
    uint32_t gqa = n_head / n_head_kv;
    uint32_t h = kv_h * gqa + w;
    uint32_t pos_start = *pos_ptr;
    uint32_t qi = q_base + lw;

    half8 q_frag[8];
    float8 o_frag[8];
    for (int dt = 0; dt < 8; dt++) {
        for (int j = 0; j < 8; j++) o_frag[dt][j] = 0.0f;
        if (w < gqa && qi < M) {
            const float* qp = Q + ((uint64_t)qi * n_head + h) * head_dim + dt * 16 + lg * 8;
            float4 q0 = *(const float4*)(qp);
            float4 q1 = *(const float4*)(qp + 4);
            q_frag[dt] = (half8){(half)q0.x, (half)q0.y, (half)q0.z, (half)q0.w, (half)q1.x, (half)q1.y, (half)q1.z, (half)q1.w};
        } else {
            q_frag[dt] = (half8){0,0,0,0,0,0,0,0};
        }
    }
    if (w < gqa && qi < M) {
        const float* rp = R + ((uint64_t)qi * n_head + h) * n_rel;
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = rp[lg * 8 + j];
    } else if (w < 3) {
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = 0.0f;
    }
    LDS_BARRIER();

    uint32_t max_qi = (q_base + 15 < M) ? (q_base + 15) : (M - 1);
    uint32_t min_q_pos = pos_start + q_base;
    uint32_t max_q_pos = pos_start + max_qi;
    uint32_t kv_start = (min_q_pos + 1 > window) ? (min_q_pos + 1 - window) : 0;
    uint32_t kv_end = max_q_pos;

    float m_i = -1e30f;
    float l_i = 0.0f;
    uint32_t kv_stride = n_head_kv * head_dim;

    for (uint32_t k_base = kv_start; k_base <= kv_end; k_base += 16) {
        for (uint32_t idx = tid; idx < 256; idx += 96) {
            uint32_t k_off = idx >> 4;
            uint32_t c8 = (idx & 15) * 8;
            uint32_t ki = k_base + k_off;
            if (ki <= kv_end) {
                uint32_t k_slot = ki & (capacity - 1);
                const uint16_t* kp = K_cache + (uint64_t)k_slot * kv_stride + (uint64_t)kv_h * head_dim + c8;
                const uint16_t* vp = V_cache + (uint64_t)k_slot * kv_stride + (uint64_t)kv_h * head_dim + c8;
                *(__attribute__((address_space(3))) half8*)(&Ks_fa[k_off * 136 + c8]) = *(const half8*)kp;
                *(__attribute__((address_space(3))) half8*)(&Vs_fa[k_off * 136 + c8]) = *(const half8*)vp;
            } else {
                half8 z = {0,0,0,0,0,0,0,0};
                *(__attribute__((address_space(3))) half8*)(&Ks_fa[k_off * 136 + c8]) = z;
                *(__attribute__((address_space(3))) half8*)(&Vs_fa[k_off * 136 + c8]) = z;
            }
        }
        LDS_BARRIER();

        if (w < gqa) {
            float8 st_frag = {0,0,0,0,0,0,0,0};
            for (int dt = 0; dt < 8; dt++) {
                half8 kf = *(const __attribute__((address_space(3))) half8*)(&Ks_fa[lw * 136 + dt * 16 + lg * 8]);
                st_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[dt], st_frag);
            }

        int min_dist = (int)min_q_pos - (int)(k_base + 15);
        int check_rel = (min_dist < (int)n_extent);
        uint32_t q_pos = pos_start + qi;
        uint32_t q_win_start = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;

        float s[8];
        float m_local = -1e30f;
        for (int j = 0; j < 8; j++) {
            uint32_t k_pos = k_base + lg * 8 + j;
            if (qi < M && k_pos <= q_pos && k_pos >= q_win_start) {
                float sc = st_frag[j] * qk_scale;
                if (check_rel) {
                    uint32_t dist = q_pos - k_pos;
                    if (dist < n_extent) {
                        const float* rbp = rel_bias + (uint64_t)dist * n_rel;
                        float rb = 0.0f;
                        for (int r = 0; r < 16; r++) rb += rbp[r] * Rs_fa[(w * 16 + lw) * 16 + r];
                        sc += rb;
                    }
                }
                s[j] = sc;
                if (sc > m_local) m_local = sc;
            } else {
                s[j] = -1e30f;
            }
        }

        union { float f; int i; } mu;
        mu.f = m_local;
        mu.i = __builtin_amdgcn_permlanex16(mu.i, mu.i, 0x76543210, 0xfedcba98, 0, 0);
        float m_block = (mu.f > m_local) ? mu.f : m_local;
        float m_new = (m_block > m_i) ? m_block : m_i;
        float alpha = (l_i > 0.0f) ? __builtin_expf(m_i - m_new) : 0.0f;

        float l_local = 0.0f;
        half8 pt_frag;
        for (int j = 0; j < 8; j++) {
            float pv = (s[j] > -1e20f) ? __builtin_expf(s[j] - m_new) : 0.0f;
            l_local += pv;
            pt_frag[j] = (half)pv;
        }
        union { float f; int i; } lu;
        lu.f = l_local;
        lu.i = __builtin_amdgcn_permlanex16(lu.i, lu.i, 0x76543210, 0xfedcba98, 0, 0);
        l_i = l_i * alpha + (l_local + lu.f);
        m_i = m_new;

        for (int dt = 0; dt < 8; dt++) {
            for (int j = 0; j < 8; j++) o_frag[dt][j] *= alpha;
            half8 vt_frag;
            for (int j = 0; j < 8; j++) vt_frag[j] = Vs_fa[(lg * 8 + j) * 136 + dt * 16 + lw];
            o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt_frag, pt_frag, o_frag[dt]);
        }
        }
        LDS_BARRIER();
    }

    if (w < gqa && qi < M) {
        float sink_t = sinks[(uint64_t)qi * n_head + h];
        float m_final = (sink_t > m_i) ? sink_t : m_i;
        float alpha_s = (l_i > 0.0f) ? __builtin_expf(m_i - m_final) : 0.0f;
        float l_final = l_i * alpha_s + __builtin_expf(sink_t - m_final);
        float scale_out = alpha_s / l_final;
        float* oh = out + ((uint64_t)qi * n_head + h) * head_dim;
        for (int dt = 0; dt < 8; dt++) {
            for (int j = 0; j < 8; j++) {
                oh[dt * 16 + lg * 8 + j] = o_frag[dt][j] * scale_out;
            }
        }
    }
}

// Zero-Shuffle GFX12 Wave32 WMMA FlashAttention (Q4_0 Full-Attention KV cache, 3-warp GQA-shared)
// Grid: (n_head_kv, ceil(M / 16), 1), Block: (96, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(96, 96)))
void attn_rel_prefill_wmma_q4_0(const float* __restrict__ Q,
                                const uint8_t* __restrict__ K_cache,
                                const uint8_t* __restrict__ V_cache,
                                const float* __restrict__ R,
                                const float* __restrict__ rel_bias,
                                const float* __restrict__ sinks,
                                float* __restrict__ out,
                                const uint32_t* __restrict__ pos_ptr,
                                uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                                uint32_t capacity, uint32_t window,
                                uint32_t n_rel, uint32_t n_extent, float qk_scale, uint32_t M) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t q_base = __builtin_amdgcn_workgroup_id_y() * 16;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t w = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lw = lane & 15;
    uint32_t lg = lane >> 4;
    uint32_t gqa = n_head / n_head_kv;
    uint32_t h = kv_h * gqa + w;
    uint32_t pos_start = *pos_ptr;
    uint32_t qi = q_base + lw;

    half8 q_frag[8];
    float8 o_frag[8];
    for (int dt = 0; dt < 8; dt++) {
        for (int j = 0; j < 8; j++) o_frag[dt][j] = 0.0f;
        if (w < gqa && qi < M) {
            const float* qp = Q + ((uint64_t)qi * n_head + h) * head_dim + dt * 16 + lg * 8;
            float4 q0 = *(const float4*)(qp);
            float4 q1 = *(const float4*)(qp + 4);
            q_frag[dt] = (half8){(half)q0.x, (half)q0.y, (half)q0.z, (half)q0.w, (half)q1.x, (half)q1.y, (half)q1.z, (half)q1.w};
        } else {
            q_frag[dt] = (half8){0,0,0,0,0,0,0,0};
        }
    }
    if (w < gqa && qi < M) {
        const float* rp = R + ((uint64_t)qi * n_head + h) * n_rel;
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = rp[lg * 8 + j];
    } else if (w < 3) {
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = 0.0f;
    }
    LDS_BARRIER();

    uint32_t max_qi = (q_base + 15 < M) ? (q_base + 15) : (M - 1);
    uint32_t min_q_pos = pos_start + q_base;
    uint32_t max_q_pos = pos_start + max_qi;
    uint32_t kv_start = (min_q_pos + 1 > window) ? (min_q_pos + 1 - window) : 0;
    uint32_t kv_end = max_q_pos;

    float m_i = -1e30f;
    float l_i = 0.0f;
    uint32_t nb_per_head = head_dim >> 5;
    uint32_t nb_row = n_head_kv * nb_per_head;
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;
    const uint16_t* k_d_base = (const uint16_t*)(K_cache + d_plane_off);
    const uint16_t* v_d_base = (const uint16_t*)(V_cache + d_plane_off);

    for (uint32_t k_base = kv_start; k_base <= kv_end; k_base += 16) {
        for (uint32_t idx = tid; idx < 128; idx += 96) {
            uint32_t is_v = idx >> 6;
            uint32_t b_idx = idx & 63;
            uint32_t k_off = b_idx >> 2;
            uint32_t blk = b_idx & 3;
            uint32_t ki = k_base + k_off;
            __attribute__((address_space(3))) half* dst = is_v ? Vs_fa : Ks_fa;
            if (ki <= kv_end) {
                uint32_t k_slot = ki & (capacity - 1);
                uint64_t kb_off = (uint64_t)k_slot * nb_row + (uint64_t)kv_h * nb_per_head + blk;
                float d = fp16_to_f32((is_v ? v_d_base : k_d_base)[kb_off]);
                const uint8_t* qs = (is_v ? V_cache : K_cache) + kb_off * 16;
                half8 lo0, lo1, hi0, hi1;
                for (int j = 0; j < 8; j++) {
                    uint8_t q0 = qs[j];
                    uint8_t q1 = qs[8 + j];
                    lo0[j] = (half)(d * (float)((int)(q0 & 0xF) - 8));
                    hi0[j] = (half)(d * (float)((int)(q0 >> 4) - 8));
                    lo1[j] = (half)(d * (float)((int)(q1 & 0xF) - 8));
                    hi1[j] = (half)(d * (float)((int)(q1 >> 4) - 8));
                }
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 0]) = lo0;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 8]) = lo1;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 16]) = hi0;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 24]) = hi1;
            } else {
                half8 z = {0,0,0,0,0,0,0,0};
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 0]) = z;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 8]) = z;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 16]) = z;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136 + blk * 32 + 24]) = z;
            }
        }
        LDS_BARRIER();

        if (w < gqa) {
            float8 st_frag = {0,0,0,0,0,0,0,0};
            for (int dt = 0; dt < 8; dt++) {
                half8 kf = *(const __attribute__((address_space(3))) half8*)(&Ks_fa[lw * 136 + dt * 16 + lg * 8]);
                st_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[dt], st_frag);
            }

        int min_dist = (int)min_q_pos - (int)(k_base + 15);
        int check_rel = (min_dist < (int)n_extent);
        uint32_t q_pos = pos_start + qi;
        uint32_t q_win_start = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;

        float s[8];
        float m_local = -1e30f;
        for (int j = 0; j < 8; j++) {
            uint32_t k_pos = k_base + lg * 8 + j;
            if (qi < M && k_pos <= q_pos && k_pos >= q_win_start) {
                float sc = st_frag[j] * qk_scale;
                if (check_rel) {
                    uint32_t dist = q_pos - k_pos;
                    if (dist < n_extent) {
                        const float* rbp = rel_bias + (uint64_t)dist * n_rel;
                        float rb = 0.0f;
                        for (int r = 0; r < 16; r++) rb += rbp[r] * Rs_fa[(w * 16 + lw) * 16 + r];
                        sc += rb;
                    }
                }
                s[j] = sc;
                if (sc > m_local) m_local = sc;
            } else {
                s[j] = -1e30f;
            }
        }

        union { float f; int i; } mu;
        mu.f = m_local;
        mu.i = __builtin_amdgcn_permlanex16(mu.i, mu.i, 0x76543210, 0xfedcba98, 0, 0);
        float m_block = (mu.f > m_local) ? mu.f : m_local;
        float m_new = (m_block > m_i) ? m_block : m_i;
        float alpha = (l_i > 0.0f) ? __builtin_expf(m_i - m_new) : 0.0f;

        float l_local = 0.0f;
        half8 pt_frag;
        for (int j = 0; j < 8; j++) {
            float pv = (s[j] > -1e20f) ? __builtin_expf(s[j] - m_new) : 0.0f;
            l_local += pv;
            pt_frag[j] = (half)pv;
        }
        union { float f; int i; } lu;
        lu.f = l_local;
        lu.i = __builtin_amdgcn_permlanex16(lu.i, lu.i, 0x76543210, 0xfedcba98, 0, 0);
        l_i = l_i * alpha + (l_local + lu.f);
        m_i = m_new;

        for (int dt = 0; dt < 8; dt++) {
            for (int j = 0; j < 8; j++) o_frag[dt][j] *= alpha;
            half8 vt_frag;
            for (int j = 0; j < 8; j++) vt_frag[j] = Vs_fa[(lg * 8 + j) * 136 + dt * 16 + lw];
            o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt_frag, pt_frag, o_frag[dt]);
        }
        }
        LDS_BARRIER();
    }

    if (w < gqa && qi < M) {
        float sink_t = sinks[(uint64_t)qi * n_head + h];
        float m_final = (sink_t > m_i) ? sink_t : m_i;
        float alpha_s = (l_i > 0.0f) ? __builtin_expf(m_i - m_final) : 0.0f;
        float l_final = l_i * alpha_s + __builtin_expf(sink_t - m_final);
        float scale_out = alpha_s / l_final;
        float* oh = out + ((uint64_t)qi * n_head + h) * head_dim;
        for (int dt = 0; dt < 8; dt++) {
            for (int j = 0; j < 8; j++) {
                oh[dt * 16 + lg * 8 + j] = o_frag[dt][j] * scale_out;
            }
        }
    }
}

// 5. Batched KV Store (FP16 for SWA, Q4_0 for Full-Attn)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void kv_store_prefill_f16(const float* __restrict__ K, const float* __restrict__ V,
                          uint16_t* __restrict__ K_cache, uint16_t* __restrict__ V_cache,
                          const uint32_t* __restrict__ pos_ptr, uint32_t M, uint32_t capacity, uint32_t kv_dim) {
    uint32_t pos_start = pos_ptr[0];
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i >= kv_dim) return;
    uint32_t slot = (pos_start + t) & (capacity - 1);
    uint64_t src_off = (uint64_t)t * kv_dim + i;
    uint64_t dst_off = (uint64_t)slot * kv_dim + i;
    K_cache[dst_off] = f32_to_fp16_bits(K[src_off]);
    V_cache[dst_off] = f32_to_fp16_bits(V[src_off]);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(32, 32)))
void kv_store_prefill_q4_0(const float* __restrict__ K, const float* __restrict__ V,
                           uint8_t* __restrict__ K_cache, uint8_t* __restrict__ V_cache,
                           const uint32_t* __restrict__ pos_ptr, uint32_t M, uint32_t capacity, uint32_t kv_dim) {
    uint32_t pos_start = pos_ptr[0];
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t blk = __builtin_amdgcn_workgroup_id_x();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t elem = blk * 32 + lane;
    uint32_t slot = (pos_start + t) & (capacity - 1);
    uint32_t nb_row = kv_dim >> 5;
    uint64_t src_off = (uint64_t)t * kv_dim + elem;
    uint64_t out_blk = (uint64_t)slot * nb_row + blk;
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;

    {
        float x = K[src_off];
        float ax = x < 0.0f ? -x : x;
        float max_v = ax;
        float o;
        o = bpermute_w32(lane ^ 16, max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 8,  max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 4,  max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 2,  max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 1,  max_v); max_v = o > max_v ? o : max_v;
        float d = max_v / 7.5f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        int q = (int)(x * id + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        int q_hi = __builtin_amdgcn_ds_bpermute((int)((lane + 16) << 2), q);
        if (lane < 16) K_cache[out_blk * 16 + lane] = (uint8_t)(q | (q_hi << 4));
        if (lane == 0) ((uint16_t*)(K_cache + d_plane_off))[out_blk] = f32_to_fp16_bits(d);
    }
    {
        float x = V[src_off];
        float ax = x < 0.0f ? -x : x;
        float max_v = ax;
        float o;
        o = bpermute_w32(lane ^ 16, max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 8,  max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 4,  max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 2,  max_v); max_v = o > max_v ? o : max_v;
        o = bpermute_w32(lane ^ 1,  max_v); max_v = o > max_v ? o : max_v;
        float d = max_v / 7.5f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        int q = (int)(x * id + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        int q_hi = __builtin_amdgcn_ds_bpermute((int)((lane + 16) << 2), q);
        if (lane < 16) V_cache[out_blk * 16 + lane] = (uint8_t)(q | (q_hi << 4));
        if (lane == 0) ((uint16_t*)(V_cache + d_plane_off))[out_blk] = f32_to_fp16_bits(d);
    }
}

// 6. Wave32 Causal FlashAttention Prefill (head_dim = 128 -> 4 elements per lane in Wave32!)
// Grid: (n_head, M, 1), Block: (32, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(32, 32)))
void attn_rel_prefill_f16(const float* __restrict__ Q,
                          const uint16_t* __restrict__ K_cache,
                          const uint16_t* __restrict__ V_cache,
                          const float* __restrict__ R,
                          const float* __restrict__ rel_bias,
                          const float* __restrict__ sinks,
                          float* __restrict__ out,
                          const uint32_t* __restrict__ pos_ptr,
                          uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                          uint32_t capacity, uint32_t window,
                          uint32_t n_rel, uint32_t n_extent, float qk_scale) {
    uint32_t pos_start = pos_ptr[0];
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t qt = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x();
    uint32_t kv_h = h / (n_head / n_head_kv);
    uint32_t pos = pos_start + qt;
    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;

    const float* qh = Q + ((uint64_t)qt * n_head + h) * head_dim;
    const float* rh = R + ((uint64_t)qt * n_head + h) * n_rel;
    float sink_t = sinks[(uint64_t)qt * n_head + h];

    float q0 = qh[lane + 0];
    float q1 = qh[lane + 32];
    float q2 = qh[lane + 64];
    float q3 = qh[lane + 96];

    float m_i = sink_t;
    float l_i = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    uint32_t kv_stride = n_head_kv * head_dim;
    for (uint32_t t = start; t <= pos; t++) {
        uint32_t slot = t & (capacity - 1);
        uint64_t k_off = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim;
        float k0 = fp16_to_f32(K_cache[k_off + lane + 0]);
        float k1 = fp16_to_f32(K_cache[k_off + lane + 32]);
        float k2 = fp16_to_f32(K_cache[k_off + lane + 64]);
        float k3 = fp16_to_f32(K_cache[k_off + lane + 96]);
        float qk = wave32_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * qk_scale;

        uint32_t dist = pos - t;
        float rel_b = 0.0f;
        if (dist < n_extent && lane < n_rel) {
            rel_b = rel_bias[(uint64_t)dist * n_rel + lane] * rh[lane];
        }
        rel_b = wave32_sum(rel_b);
        float score = qk + rel_b;

        float m_new = score > m_i ? score : m_i;
        float alpha = __builtin_expf(m_i - m_new);
        float p = __builtin_expf(score - m_new);
        l_i = l_i * alpha + p;

        float v0 = fp16_to_f32(V_cache[k_off + lane + 0]);
        float v1 = fp16_to_f32(V_cache[k_off + lane + 32]);
        float v2 = fp16_to_f32(V_cache[k_off + lane + 64]);
        float v3 = fp16_to_f32(V_cache[k_off + lane + 96]);
        acc0 = acc0 * alpha + p * v0;
        acc1 = acc1 * alpha + p * v1;
        acc2 = acc2 * alpha + p * v2;
        acc3 = acc3 * alpha + p * v3;
        m_i = m_new;
    }

    float inv_l = 1.0f / l_i;
    float* oh = out + ((uint64_t)qt * n_head + h) * head_dim;
    oh[lane + 0]  = acc0 * inv_l;
    oh[lane + 32] = acc1 * inv_l;
    oh[lane + 64] = acc2 * inv_l;
    oh[lane + 96] = acc3 * inv_l;
}

// 7. Batched Embedding Lookup Q4_K: tok_ids[M] -> out[M, n_embd]
// Grid: (ceil(n_embd / 256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void embed_lookup_prefill_q4_k(const block_q4_K* __restrict__ embd, const uint32_t* __restrict__ tok_ids,
                               float* __restrict__ out, uint32_t n_embd) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i >= n_embd) return;
    uint32_t id = tok_ids[t];
    uint32_t nb = n_embd >> 8;
    const block_q4_K* row = embd + (uint64_t)id * nb;

    uint32_t b = i >> 8;
    uint32_t rem = i & 255;
    float d = fp16_to_f32(row[b].d);
    float dmin = fp16_to_f32(row[b].dmin);
    uint32_t chunk = rem >> 6;
    uint32_t sub = (rem >> 5) & 1;
    uint32_t l = rem & 31;
    uint32_t is = chunk * 2 + sub;
    uint8_t sc, m;
    get_scale_min_k4((int)is, row[b].scales, &sc, &m);
    uint8_t byte = row[b].qs[chunk * 32 + l];
    uint8_t q = (sub == 0) ? (byte & 0xF) : (byte >> 4);
    out[(uint64_t)t * n_embd + i] = d * (float)sc * (float)q - dmin * (float)m;
}

// 8. Batched Clip + Optional Tau (per token t in 0..M-1)
// Grid: (n_heads, M, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) float lds_p_red[8];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void clip_l2_prefill_f32(float* __restrict__ x, const float* __restrict__ scale_vec,
                         uint32_t n_heads, uint32_t dim, float threshold,
                         uint32_t apply_tau, const uint32_t* __restrict__ pos_ptr, float inv_floor, float alpha) {
    uint32_t pos_start = pos_ptr[0];
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;

    float* xr = x + ((uint64_t)t * n_heads + h) * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        if (scale_vec) v *= scale_vec[(uint64_t)h * dim + i];
        xr[i] = v;
        ss += v * v;
    }
    ss = wave32_sum(ss);
    if (lane == 0) lds_p_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += lds_p_red[w];
        lds_p_red[0] = tot;
    }
    LDS_BARRIER();
    float norm = __builtin_sqrtf(lds_p_red[0]);
    float tau_mul = 1.0f;
    if (apply_tau) {
        float u = ((float)(pos_start + t) + 1.0f) * inv_floor;
        if (u < 1.0f) u = 1.0f;
        tau_mul = 1.0f + alpha * __builtin_logf(u);
    }
    float factor = (norm > threshold ? (threshold / norm) : 1.0f) * tau_mul;
    for (uint32_t i = tid; i < dim; i += 256) {
        xr[i] *= factor;
    }
}

// 9. Batched Mix Attn Fused: cur[M, dim], pre-normalized blocks b0..b3[M, dim] -> out[M, n_queries, dim]
// Grid: (n_queries, M, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) float lds_p_probs[8];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void mix_attn_prefill_f32(const float* __restrict__ cur,
                          const float* __restrict__ b0,
                          const float* __restrict__ b1,
                          const float* __restrict__ b2,
                          const float* __restrict__ b3,
                          uint32_t n_blocks,
                          const float* __restrict__ queries,
                          float* __restrict__ out,
                          uint32_t n_queries, uint32_t dim, float eps) {
    uint32_t q_idx = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;

    uint64_t tok_off = (uint64_t)t * dim;
    const float* cur_t = cur + tok_off;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = cur_t[i];
        ss += v * v;
    }
    ss = wave32_sum(ss);
    if (lane == 0) lds_p_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += lds_p_red[w];
        lds_p_red[0] = tot;
    }
    LDS_BARRIER();
    float cur_scale = 1.0f / __builtin_sqrtf(lds_p_red[0] / (float)dim + eps);

    const float* q = queries + (uint64_t)q_idx * dim;
    float inv_sqrt_d = 1.0f / __builtin_sqrtf((float)dim);
    const float* ptrs[4] = { b0, b1, b2, b3 };

    {
        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256) dot += (cur_t[i] * cur_scale) * q[i];
        dot = wave32_sum(dot);
        if (lane == 0) lds_p_red[warp] = dot;
        LDS_BARRIER();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += lds_p_red[w];
            lds_p_probs[0] = tot * inv_sqrt_d;
        }
        LDS_BARRIER();
    }
    for (uint32_t s = 0; s < n_blocks; s++) {
        const float* st = ptrs[s] + tok_off;
        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256) dot += st[i] * q[i];
        dot = wave32_sum(dot);
        if (lane == 0) lds_p_red[warp] = dot;
        LDS_BARRIER();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; w++) tot += lds_p_red[w];
            lds_p_probs[s + 1] = tot * inv_sqrt_d;
        }
        LDS_BARRIER();
    }

    if (tid == 0) {
        uint32_t n_tot = 1 + n_blocks;
        float max_s = lds_p_probs[0];
        for (uint32_t s = 1; s < n_tot; s++) if (lds_p_probs[s] > max_s) max_s = lds_p_probs[s];
        float sum_exp = 0.0f;
        for (uint32_t s = 0; s < n_tot; s++) {
            float e = __builtin_expf(lds_p_probs[s] - max_s);
            lds_p_probs[s] = e;
            sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        for (uint32_t s = 0; s < n_tot; s++) lds_p_probs[s] *= inv_sum;
    }
    LDS_BARRIER();

    float* o = out + ((uint64_t)t * n_queries + q_idx) * dim;
    float w0 = lds_p_probs[0] * cur_scale;
    for (uint32_t i = tid; i < dim; i += 256) {
        float acc = w0 * cur_t[i];
        if (n_blocks > 0) acc += lds_p_probs[1] * b0[tok_off + i];
        if (n_blocks > 1) acc += lds_p_probs[2] * b1[tok_off + i];
        if (n_blocks > 2) acc += lds_p_probs[3] * b2[tok_off + i];
        if (n_blocks > 3) acc += lds_p_probs[4] * b3[tok_off + i];
        o[i] = acc;
    }
}

// 10. Batched MoE Router Top-K (M tokens, 128 experts, top_k=8)
// Grid: (M, 1, 1), Block: (64, 1, 1) -> 2 Wave32 warps
static __attribute__((address_space(3), loader_uninitialized)) float lds_r_s[128];
static __attribute__((address_space(3), loader_uninitialized)) float lds_r_p[128];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void moe_router_topk_prefill_f32(const float* __restrict__ logits, const float* __restrict__ bias,
                                 int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
                                 float weights_scale) {
    uint32_t t = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const float* l = logits + (uint64_t)t * 128;
    float p0 = 1.0f / (1.0f + __builtin_expf(-l[tid]));
    float p1 = 1.0f / (1.0f + __builtin_expf(-l[tid + 64]));
    lds_r_s[tid] = p0 + (bias ? bias[tid] : 0.0f);
    lds_r_s[tid + 64] = p1 + (bias ? bias[tid + 64] : 0.0f);
    lds_r_p[tid] = p0;
    lds_r_p[tid + 64] = p1;
    LDS_BARRIER();

    if (tid == 0) {
        int32_t* ids = out_ids + (uint64_t)t * 8;
        float* ws = out_weights + (uint64_t)t * 8;
        float wsum = 0.0f;
        for (int k = 0; k < 8; k++) {
            float best_s = -1e30f;
            int best_i = 0;
            for (int e = 0; e < 128; e++) {
                if (lds_r_s[e] > best_s) { best_s = lds_r_s[e]; best_i = e; }
            }
            ids[k] = best_i;
            float w = lds_r_p[best_i];
            ws[k] = w;
            wsum += w;
            lds_r_s[best_i] = -1e30f;
        }
        float inv = weights_scale / (wsum > 1e-20f ? wsum : 1e-20f);
        for (int k = 0; k < 8; k++) ws[k] *= inv;
    }
}

// 11. Batched MoE Reduce (M tokens, top_k=8)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_reduce_prefill_f32(const float* __restrict__ exp_outs, const float* __restrict__ exp_weights,
                            float* __restrict__ out, uint32_t dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i >= dim) return;
    const float* ew = exp_weights + (uint64_t)t * 8;
    const float* eo = exp_outs + (uint64_t)t * (8 * dim);
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        acc += ew[k] * eo[(uint64_t)k * dim + i];
    }
    out[(uint64_t)t * dim + i] = acc;
}


// Tiled FlashAttention-2 Q4_0 Prefill: 8 query tokens x 3 GQA heads per WG, 32-pos K/V tiles in 16 KB LDS
// Grid: (n_head_kv, (M + 7) / 8, 1), Block: (256, 1, 1) -> 8 Wave32 warps
static __attribute__((address_space(3), loader_uninitialized)) half lds_K_fa[32 * 128];
static __attribute__((address_space(3), loader_uninitialized)) half lds_V_fa[32 * 128];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void attn_rel_prefill_q4_0(const float* __restrict__ Q,
                           const uint8_t* __restrict__ K_cache,
                           const uint8_t* __restrict__ V_cache,
                           const float* __restrict__ R,
                           const float* __restrict__ rel_bias,
                           const float* __restrict__ sinks,
                           float* __restrict__ out,
                           const uint32_t* __restrict__ pos_ptr,
                           uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                           uint32_t capacity, uint32_t window,
                           uint32_t n_rel, uint32_t n_extent, float qk_scale,
                           uint32_t M) {
    uint32_t pos_start = pos_ptr[0];
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t qt_base = __builtin_amdgcn_workgroup_id_y() * 8;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;

    uint32_t gqa = n_head / n_head_kv; // 3
    uint32_t qt = qt_base + warp;
    uint32_t valid_q = (qt < M);
    uint32_t pos = pos_start + qt;
    uint32_t start = (pos + 1 > window) ? (pos + 1 - window) : 0;

    uint32_t wg_pos_min = pos_start + qt_base;
    uint32_t wg_start = (wg_pos_min + 1 > window) ? (wg_pos_min + 1 - window) : 0;
    uint32_t qt_max = qt_base + 7;
    if (qt_max >= M) qt_max = M - 1;
    uint32_t wg_pos_max = pos_start + qt_max;

    // Load Q, R, sink for up to 3 GQA heads for this warp's query token qt
    float q0_0=0, q0_1=0, q0_2=0, q0_3=0;
    float q1_0=0, q1_1=0, q1_2=0, q1_3=0;
    float q2_0=0, q2_1=0, q2_2=0, q2_3=0;
    float r0=0, r1=0, r2=0;
    float m0=0, m1=0, m2=0;
    float l0=1.0f, l1=1.0f, l2=1.0f;
    float a0_0=0, a0_1=0, a0_2=0, a0_3=0;
    float a1_0=0, a1_1=0, a1_2=0, a1_3=0;
    float a2_0=0, a2_1=0, a2_2=0, a2_3=0;

    uint32_t h0 = kv_h * gqa;
    if (valid_q) {
        const float* qh0 = Q + ((uint64_t)qt * n_head + h0) * head_dim;
        const float* rh0 = R + ((uint64_t)qt * n_head + h0) * n_rel;
        q0_0 = qh0[lane]; q0_1 = qh0[lane+32]; q0_2 = qh0[lane+64]; q0_3 = qh0[lane+96];
        if (lane < n_rel) r0 = rh0[lane];
        m0 = sinks[(uint64_t)qt * n_head + h0];
        if (gqa > 1) {
            const float* qh1 = qh0 + head_dim;
            const float* rh1 = rh0 + n_rel;
            q1_0 = qh1[lane]; q1_1 = qh1[lane+32]; q1_2 = qh1[lane+64]; q1_3 = qh1[lane+96];
            if (lane < n_rel) r1 = rh1[lane];
            m1 = sinks[(uint64_t)qt * n_head + h0 + 1];
        }
        if (gqa > 2) {
            const float* qh2 = qh0 + 2 * head_dim;
            const float* rh2 = rh0 + 2 * n_rel;
            q2_0 = qh2[lane]; q2_1 = qh2[lane+32]; q2_2 = qh2[lane+64]; q2_3 = qh2[lane+96];
            if (lane < n_rel) r2 = rh2[lane];
            m2 = sinks[(uint64_t)qt * n_head + h0 + 2];
        }
    }

    uint32_t nb_per_head = head_dim >> 5;
    uint32_t nb_row = n_head_kv * nb_per_head;
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;
    const uint16_t* k_d_base = (const uint16_t*)(K_cache + d_plane_off);
    const uint16_t* v_d_base = (const uint16_t*)(V_cache + d_plane_off);
    uint32_t byte_idx = lane & 15;
    uint32_t shift = (lane >> 4) * 4;

    for (uint32_t tile_t = wg_start; tile_t <= wg_pos_max; tile_t += 32) {
        uint32_t n_tile = wg_pos_max - tile_t + 1;
        if (n_tile > 32) n_tile = 32;

        // Cooperatively load n_tile positions (4 per warp) of K and V into LDS
        for (uint32_t p = warp; p < n_tile; p += 8) {
            uint32_t t = tile_t + p;
            uint32_t slot = t & (capacity - 1);
            uint64_t kb_off = (uint64_t)slot * nb_row + (uint64_t)kv_h * nb_per_head;
            const uint8_t* kq = K_cache + kb_off * 16;
            const uint8_t* vq = V_cache + kb_off * 16;
            half* lk = &lds_K_fa[p * 128];
            half* lv = &lds_V_fa[p * 128];
            lk[lane + 0]  = (half)(fp16_to_f32(k_d_base[kb_off + 0]) * (float)((int)((kq[0 * 16 + byte_idx] >> shift) & 0xF) - 8));
            lk[lane + 32] = (half)(fp16_to_f32(k_d_base[kb_off + 1]) * (float)((int)((kq[1 * 16 + byte_idx] >> shift) & 0xF) - 8));
            lk[lane + 64] = (half)(fp16_to_f32(k_d_base[kb_off + 2]) * (float)((int)((kq[2 * 16 + byte_idx] >> shift) & 0xF) - 8));
            lk[lane + 96] = (half)(fp16_to_f32(k_d_base[kb_off + 3]) * (float)((int)((kq[3 * 16 + byte_idx] >> shift) & 0xF) - 8));
            lv[lane + 0]  = (half)(fp16_to_f32(v_d_base[kb_off + 0]) * (float)((int)((vq[0 * 16 + byte_idx] >> shift) & 0xF) - 8));
            lv[lane + 32] = (half)(fp16_to_f32(v_d_base[kb_off + 1]) * (float)((int)((vq[1 * 16 + byte_idx] >> shift) & 0xF) - 8));
            lv[lane + 64] = (half)(fp16_to_f32(v_d_base[kb_off + 2]) * (float)((int)((vq[2 * 16 + byte_idx] >> shift) & 0xF) - 8));
            lv[lane + 96] = (half)(fp16_to_f32(v_d_base[kb_off + 3]) * (float)((int)((vq[3 * 16 + byte_idx] >> shift) & 0xF) - 8));
        }
        LDS_BARRIER();

        if (valid_q) {
            uint32_t need_rel = (wg_pos_min < tile_t + n_tile - 1 + n_extent);
            for (uint32_t j = 0; j < n_tile; j++) {
                uint32_t t = tile_t + j;
                if (t < start || t > pos) continue;
                const half* lk = &lds_K_fa[j * 128];
                const half* lv = &lds_V_fa[j * 128];
                float k0 = (float)lk[lane + 0], k1 = (float)lk[lane + 32], k2 = (float)lk[lane + 64], k3 = (float)lk[lane + 96];
                float v0 = (float)lv[lane + 0], v1 = (float)lv[lane + 32], v2 = (float)lv[lane + 64], v3 = (float)lv[lane + 96];

                float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f;
                if (need_rel) {
                    uint32_t dist = pos - t;
                    float rb_w = (dist < n_extent && lane < n_rel) ? rel_bias[(uint64_t)dist * n_rel + lane] : 0.0f;
                    rb0 = wave32_sum(rb_w * r0);
                    if (gqa > 1) rb1 = wave32_sum(rb_w * r1);
                    if (gqa > 2) rb2 = wave32_sum(rb_w * r2);
                }

                // Head 0
                {
                    float qk = wave32_sum(q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3) * qk_scale;
                    float sc = qk + rb0;
                    float mn = sc > m0 ? sc : m0;
                    float al = __builtin_expf(m0 - mn);
                    float p = __builtin_expf(sc - mn);
                    l0 = l0 * al + p;
                    a0_0 = a0_0 * al + p * v0; a0_1 = a0_1 * al + p * v1; a0_2 = a0_2 * al + p * v2; a0_3 = a0_3 * al + p * v3;
                    m0 = mn;
                }
                // Head 1
                if (gqa > 1) {
                    float qk = wave32_sum(q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3) * qk_scale;
                    float sc = qk + rb1;
                    float mn = sc > m1 ? sc : m1;
                    float al = __builtin_expf(m1 - mn);
                    float p = __builtin_expf(sc - mn);
                    l1 = l1 * al + p;
                    a1_0 = a1_0 * al + p * v0; a1_1 = a1_1 * al + p * v1; a1_2 = a1_2 * al + p * v2; a1_3 = a1_3 * al + p * v3;
                    m1 = mn;
                }
                // Head 2
                if (gqa > 2) {
                    float qk = wave32_sum(q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3) * qk_scale;
                    float sc = qk + rb2;
                    float mn = sc > m2 ? sc : m2;
                    float al = __builtin_expf(m2 - mn);
                    float p = __builtin_expf(sc - mn);
                    l2 = l2 * al + p;
                    a2_0 = a2_0 * al + p * v0; a2_1 = a2_1 * al + p * v1; a2_2 = a2_2 * al + p * v2; a2_3 = a2_3 * al + p * v3;
                    m2 = mn;
                }
            }
        }
        LDS_BARRIER();
    }

    if (valid_q) {
        float* oh0 = out + ((uint64_t)qt * n_head + h0) * head_dim;
        float il0 = 1.0f / l0;
        oh0[lane] = a0_0 * il0; oh0[lane+32] = a0_1 * il0; oh0[lane+64] = a0_2 * il0; oh0[lane+96] = a0_3 * il0;
        if (gqa > 1) {
            float* oh1 = oh0 + head_dim;
            float il1 = 1.0f / l1;
            oh1[lane] = a1_0 * il1; oh1[lane+32] = a1_1 * il1; oh1[lane+64] = a1_2 * il1; oh1[lane+96] = a1_3 * il1;
        }
        if (gqa > 2) {
            float* oh2 = oh0 + 2 * head_dim;
            float il2 = 1.0f / l2;
            oh2[lane] = a2_0 * il2; oh2[lane+32] = a2_1 * il2; oh2[lane+64] = a2_2 * il2; oh2[lane+96] = a2_3 * il2;
        }
    }
}

// 12. Simple F32 GEMM for small matrices (e.g. ffn_gate_inp 128 x 2304): C[M, N] = A[M, K] * B[N, K]^T
// Grid: (N, M, 1), Block: (64, 1, 1) -> 2 Wave32 warps
static __attribute__((address_space(3), loader_uninitialized)) float lds_g[2];

static inline float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)h) << 16;
    return v.f;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void gemm_f32_prefill(const float* __restrict__ A, const uint16_t* __restrict__ B,
                      float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;

    const float* a = A + (uint64_t)t * K;
    const uint16_t* b = B + (uint64_t)row * K;
    float sum = 0.0f;
    for (uint32_t i = tid; i < K; i += 64) sum += a[i] * bf16_to_f32(b[i]);
    sum = wave32_sum(sum);
    if (lane == 0) lds_g[warp] = sum;
    LDS_BARRIER();
    if (tid == 0) C[(uint64_t)t * N + row] = lds_g[0] + lds_g[1];
}

// Wave32 WMMA BF16 GEMM: C[M, N] = A_f32[M, K] * B_bf16[N, K]^T
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: (128, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) half As_bf16[64 * 40];
static __attribute__((address_space(3), loader_uninitialized)) half Bs_bf16[64 * 40];
typedef float float4 __attribute__((ext_vector_type(4)));

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_bf16_wmma_prefill(const float* __restrict__ A, const uint16_t* __restrict__ B,
                            float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    // 128 threads load 64x32: each thread loads 2 rows x 8 cols (or 4 rows x 4 cols)
    uint32_t r0 = tid >> 2;         // 0..31
    uint32_t c0 = (tid & 3) * 8;    // 0, 8, 16, 24

    for (uint32_t k = 0; k < K; k += 32) {
        for (uint32_t rp = 0; rp < 2; rp++) {
            uint32_t lr = r0 + rp * 32;
            uint32_t gr = row_base + lr;
            uint32_t gc = col_base + lr;
            if (gr < M && k + c0 + 7 < K) {
                float4 a0 = *(const float4*)(A + (uint64_t)gr * K + k + c0);
                float4 a1 = *(const float4*)(A + (uint64_t)gr * K + k + c0 + 4);
                half8 ah = {(half)a0.x, (half)a0.y, (half)a0.z, (half)a0.w, (half)a1.x, (half)a1.y, (half)a1.z, (half)a1.w};
                *(__attribute__((address_space(3))) half8*)(&As_bf16[lr * 40 + c0]) = ah;
            } else {
                half8 ah = {0,0,0,0,0,0,0,0};
                if (gr < M) {
                    for (uint32_t j = 0; j < 8; j++) {
                        if (k + c0 + j < K) ah[j] = (half)A[(uint64_t)gr * K + k + c0 + j];
                    }
                }
                *(__attribute__((address_space(3))) half8*)(&As_bf16[lr * 40 + c0]) = ah;
            }
            if (gc < N && k + c0 + 7 < K) {
                const uint16_t* bp = B + (uint64_t)gc * K + k + c0;
                half8 bh = {
                    (half)bf16_to_f32(bp[0]), (half)bf16_to_f32(bp[1]), (half)bf16_to_f32(bp[2]), (half)bf16_to_f32(bp[3]),
                    (half)bf16_to_f32(bp[4]), (half)bf16_to_f32(bp[5]), (half)bf16_to_f32(bp[6]), (half)bf16_to_f32(bp[7])
                };
                *(__attribute__((address_space(3))) half8*)(&Bs_bf16[lr * 40 + c0]) = bh;
            } else {
                half8 bh = {0,0,0,0,0,0,0,0};
                if (gc < N) {
                    for (uint32_t j = 0; j < 8; j++) {
                        if (k + c0 + j < K) bh[j] = (half)bf16_to_f32(B[(uint64_t)gc * K + k + c0 + j]);
                    }
                }
                *(__attribute__((address_space(3))) half8*)(&Bs_bf16[lr * 40 + c0]) = bh;
            }
        }
        LDS_BARRIER();

        uint32_t wm = (warp_id >> 1) * 32;
        uint32_t wn = (warp_id & 1) * 32;
        for (uint32_t ks = 0; ks < 32; ks += 16) {
            half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_bf16[(wm + lane_row) * 40 + ks + lane_hi]);
            half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_bf16[(wm + 16 + lane_row) * 40 + ks + lane_hi]);
            half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_bf16[(wn + lane_row) * 40 + ks + lane_hi]);
            half8 b1 = *(const __attribute__((address_space(3))) half8*)(&Bs_bf16[(wn + 16 + lane_row) * 40 + ks + lane_hi]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
        }
        LDS_BARRIER();
    }

    uint32_t wm = (warp_id >> 1) * 32;
    uint32_t wn = (warp_id & 1) * 32;
    uint32_t t_base = (lane_id >> 4) * 8;
    for (int j = 0; j < 8; j++) {
        uint32_t mr0 = row_base + wm + t_base + j;
        uint32_t mr1 = mr0 + 16;
        uint32_t nc0 = col_base + wn + lane_row;
        uint32_t nc1 = nc0 + 16;
        if (mr0 < M && nc0 < N) C[(uint64_t)mr0 * N + nc0] = acc00[j];
        if (mr0 < M && nc1 < N) C[(uint64_t)mr0 * N + nc1] = acc01[j];
        if (mr1 < M && nc0 < N) C[(uint64_t)mr1 * N + nc0] = acc10[j];
        if (mr1 < M && nc1 < N) C[(uint64_t)mr1 * N + nc1] = acc11[j];
    }
}

// ============================================================================
// Grouped MoE Prefill Kernels (Wave32)
// ============================================================================
typedef float float4 __attribute__((ext_vector_type(4)));

__attribute__((address_space(4))) static const uint8_t kmask_iq2xs[8] = {
    1, 2, 4, 8, 16, 32, 64, 128
};

__attribute__((address_space(4))) static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

__attribute__((address_space(4))) static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__attribute__((address_space(4))) static const uint32_t iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04
};

__attribute__((address_space(4))) static const uint32_t iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101
};

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
} block_q5_0;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[16];
} block_iq4_nl;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[96];
} block_iq3_xxs;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
} block_iq3_s;

// Build CSR index lists for 128 experts from exp_ids[M * top_k]
// Grid: (1, 1, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_ecnt[128];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_eoff[128];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_ecur[128];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_group_experts_prefill(const int32_t* __restrict__ exp_ids,
                               uint32_t* __restrict__ exp_counts,
                               uint32_t* __restrict__ exp_offsets,
                               uint32_t* __restrict__ pair_tok,
                               uint32_t* __restrict__ pair_slot,
                               uint32_t M, uint32_t top_k) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    if (tid < 128) lds_ecnt[tid] = 0;
    LDS_BARRIER();

    uint32_t total = M * top_k;
    for (uint32_t p = tid; p < total; p += 256) {
        int32_t e = exp_ids[p];
        if (e >= 0 && e < 128) __atomic_fetch_add(&lds_ecnt[e], 1u, __ATOMIC_RELAXED);
    }
    LDS_BARRIER();

    if (tid == 0) {
        uint32_t run = 0;
        for (uint32_t e = 0; e < 128; e++) {
            lds_eoff[e] = run;
            run += lds_ecnt[e];
        }
    }
    if (tid < 128) lds_ecur[tid] = 0;
    LDS_BARRIER();

    if (tid < 128) {
        exp_counts[tid] = lds_ecnt[tid];
        exp_offsets[tid] = lds_eoff[tid];
    }

    for (uint32_t p = tid; p < total; p += 256) {
        int32_t e = exp_ids[p];
        if (e >= 0 && e < 128) {
            uint32_t pos = lds_eoff[e] + __atomic_fetch_add(&lds_ecur[e], 1u, __ATOMIC_RELAXED);
            pair_tok[pos] = p / top_k;
            pair_slot[pos] = p % top_k;
        }
    }
}

static inline float dot32_w_x(const float* w, const float* x) {
    const float4* x4 = (const float4*)x;
    float s = 0.0f;
    for (int i = 0; i < 8; i++) {
        float4 xv = x4[i];
        int j = i * 4;
        s += w[j + 0] * xv.x + w[j + 1] * xv.y + w[j + 2] * xv.z + w[j + 3] * xv.w;
    }
    return s;
}

// Grid: (ceil(out_dim / 8), 128, 1), Block: (256, 1, 1) -> 8 Wave32 warps/WG
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_iq3_s_prefill(const uint8_t* __restrict__ W,
                               const float* __restrict__ x_all,
                               const uint32_t* __restrict__ exp_counts,
                               const uint32_t* __restrict__ exp_offsets,
                               const uint32_t* __restrict__ pair_tok,
                               const uint32_t* __restrict__ pair_slot,
                               float* __restrict__ y_all,
                               uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 8 + warp;
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 96 + blk_base * 14;
    uint32_t total_sub = nb << 3;

    for (uint32_t base = 0; base < count; base += 8) {
        uint32_t n_tile = count - base;
        if (n_tile > 8) n_tile = 8;
        uint32_t toks[8], slots[8];
        float acc[8];
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
            acc[k] = 0.0f;
        }
        for (uint32_t s = lane; s < total_sub; s += 32) {
            uint32_t b = s >> 3;
            uint32_t ib32 = s & 7;
            const uint8_t* qp = q_base + (uint64_t)b * 96;
            const uint8_t* mp = m_base + (uint64_t)b * 14;
            uint16_t d_u16;
            __builtin_memcpy(&d_u16, mp, 2);
            float d = fp16_to_f32(d_u16);
            uint8_t sc_byte = mp[10 + (ib32 >> 1)];
            float db = d * (float)(1 + 2 * ((ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
            const uint8_t* qs = qp + ib32 * 8;
            const uint8_t qh = mp[2 + ib32];
            const uint8_t* signs = qp + 64 + ib32 * 4;
            float w[32];
            for (int l = 0; l < 4; l++) {
                uint32_t g1 = iq3s_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256)];
                uint32_t g2 = iq3s_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256)];
                uint8_t sg = signs[l];
                for (int j = 0; j < 4; j++) {
                    w[l * 8 + j + 0] = db * (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
                    w[l * 8 + j + 4] = db * (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
                }
            }
            for (uint32_t k = 0; k < n_tile; k++) {
                acc[k] += dot32_w_x(w, x_all + (uint64_t)toks[k] * in_dim + (s << 5));
            }
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = wave32_sum(acc[k]);
            if (lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}



__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_iq3_xxs_prefill(const uint8_t* __restrict__ W,
                                 const float* __restrict__ x_all,
                                 const uint32_t* __restrict__ exp_counts,
                                 const uint32_t* __restrict__ exp_offsets,
                                 const uint32_t* __restrict__ pair_tok,
                                 const uint32_t* __restrict__ pair_slot,
                                 float* __restrict__ y_all,
                                 uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 8 + warp;
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 96;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 96) + blk_base;
    uint32_t total_sub = nb << 3;

    for (uint32_t base = 0; base < count; base += 8) {
        uint32_t n_tile = count - base;
        if (n_tile > 8) n_tile = 8;
        uint32_t toks[8], slots[8];
        float acc[8];
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
            acc[k] = 0.0f;
        }
        for (uint32_t s = lane; s < total_sub; s += 32) {
            uint32_t b = s >> 3;
            uint32_t ib32 = s & 7;
            float d = fp16_to_f32(d_base[b]);
            const uint8_t* qp = q_base + (uint64_t)b * 96;
            const uint8_t* qs = qp + ib32 * 8;
            const uint8_t* ss = qp + 64 + ib32 * 4;
            uint32_t aux32 = (uint32_t)ss[0] | ((uint32_t)ss[1] << 8) | ((uint32_t)ss[2] << 16) | ((uint32_t)ss[3] << 24);
            float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            float w[32];
            for (int l = 0; l < 4; l++) {
                uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                uint32_t g1 = iq3xxs_grid[qs[2*l+0]];
                uint32_t g2 = iq3xxs_grid[qs[2*l+1]];
                for (int j = 0; j < 4; j++) {
                    w[l * 8 + j + 0] = db * (float)((g1 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+0]) ? -1.0f : 1.0f);
                    w[l * 8 + j + 4] = db * (float)((g2 >> (8*j)) & 0xFF) * ((sg & kmask_iq2xs[j+4]) ? -1.0f : 1.0f);
                }
            }
            for (uint32_t k = 0; k < n_tile; k++) {
                acc[k] += dot32_w_x(w, x_all + (uint64_t)toks[k] * in_dim + (s << 5));
            }
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = wave32_sum(acc[k]);
            if (lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}



__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_q5_0_prefill(const uint8_t* __restrict__ W,
                              const float* __restrict__ x_all,
                              const uint32_t* __restrict__ exp_counts,
                              const uint32_t* __restrict__ exp_offsets,
                              const uint32_t* __restrict__ pair_tok,
                              const uint32_t* __restrict__ pair_slot,
                              float* __restrict__ y_all,
                              uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 8 + warp;
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 16;
    const uint8_t* m_base = W + ((uint64_t)128 * out_dim * nb) * 16 + blk_base * 6;

    for (uint32_t base = 0; base < count; base += 8) {
        uint32_t n_tile = count - base;
        if (n_tile > 8) n_tile = 8;
        uint32_t toks[8], slots[8];
        float acc[8];
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
            acc[k] = 0.0f;
        }
        for (uint32_t b = lane; b < nb; b += 32) {
            const uint8_t* mp = m_base + (uint64_t)b * 6;
            uint16_t d_u16;
            __builtin_memcpy(&d_u16, mp, 2);
            float d = fp16_to_f32(d_u16);
            uint32_t qh;
            __builtin_memcpy(&qh, mp + 2, 4);
            const uint8_t* qp = q_base + (uint64_t)b * 16;
            float w[32];
            for (int j = 0; j < 4; j++) {
                uint32_t qw;
                __builtin_memcpy(&qw, qp + j * 4, 4);
                uint32_t j4 = j * 4;
                w[j4 + 0]  = d * (float)((int)((qw & 0x0F) | (((qh >> (j4 + 0)) & 1) << 4)) - 16);
                w[j4 + 1]  = d * (float)((int)(((qw >> 8) & 0x0F) | (((qh >> (j4 + 1)) & 1) << 4)) - 16);
                w[j4 + 2]  = d * (float)((int)(((qw >> 16) & 0x0F) | (((qh >> (j4 + 2)) & 1) << 4)) - 16);
                w[j4 + 3]  = d * (float)((int)(((qw >> 24) & 0x0F) | (((qh >> (j4 + 3)) & 1) << 4)) - 16);
                w[16 + j4 + 0] = d * (float)((int)(((qw >> 4) & 0x0F) | (((qh >> (j4 + 16)) & 1) << 4)) - 16);
                w[16 + j4 + 1] = d * (float)((int)(((qw >> 12) & 0x0F) | (((qh >> (j4 + 17)) & 1) << 4)) - 16);
                w[16 + j4 + 2] = d * (float)((int)(((qw >> 20) & 0x0F) | (((qh >> (j4 + 18)) & 1) << 4)) - 16);
                w[16 + j4 + 3] = d * (float)((int)((qw >> 28) | (((qh >> (j4 + 19)) & 1) << 4)) - 16);
            }
            for (uint32_t k = 0; k < n_tile; k++) {
                const float* x = x_all + ((uint64_t)toks[k] * 8 + slots[k]) * in_dim + (b << 5);
                acc[k] += dot32_w_x(w, x);
            }
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = wave32_sum(acc[k]);
            if (lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}



__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_grouped_iq4_nl_prefill(const uint8_t* __restrict__ W,
                                const float* __restrict__ x_all,
                                const uint32_t* __restrict__ exp_counts,
                                const uint32_t* __restrict__ exp_offsets,
                                const uint32_t* __restrict__ pair_tok,
                                const uint32_t* __restrict__ pair_slot,
                                float* __restrict__ y_all,
                                uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 8 + warp;
    if (row >= out_dim) return;

    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t blk_base = ((uint64_t)exp_id * out_dim + row) * nb;
    const uint8_t* q_base = W + blk_base * 16;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 16) + blk_base;

    for (uint32_t base = 0; base < count; base += 8) {
        uint32_t n_tile = count - base;
        if (n_tile > 8) n_tile = 8;
        uint32_t toks[8], slots[8];
        float acc[8];
        for (uint32_t k = 0; k < n_tile; k++) {
            toks[k] = pair_tok[off + base + k];
            slots[k] = pair_slot[off + base + k];
            acc[k] = 0.0f;
        }
        for (uint32_t b = lane; b < nb; b += 32) {
            float d = fp16_to_f32(d_base[b]);
            const uint8_t* qp = q_base + (uint64_t)b * 16;
            float w[32];
            for (int j = 0; j < 4; j++) {
                uint32_t qw;
                __builtin_memcpy(&qw, qp + j * 4, 4);
                uint32_t j4 = j * 4;
                w[j4 + 0]      = d * (float)kvalues_iq4nl[qw & 0x0F];
                w[j4 + 1]      = d * (float)kvalues_iq4nl[(qw >> 8) & 0x0F];
                w[j4 + 2]      = d * (float)kvalues_iq4nl[(qw >> 16) & 0x0F];
                w[j4 + 3]      = d * (float)kvalues_iq4nl[(qw >> 24) & 0x0F];
                w[16 + j4 + 0] = d * (float)kvalues_iq4nl[(qw >> 4) & 0x0F];
                w[16 + j4 + 1] = d * (float)kvalues_iq4nl[(qw >> 12) & 0x0F];
                w[16 + j4 + 2] = d * (float)kvalues_iq4nl[(qw >> 20) & 0x0F];
                w[16 + j4 + 3] = d * (float)kvalues_iq4nl[qw >> 28];
            }
            for (uint32_t k = 0; k < n_tile; k++) {
                const float* x = x_all + ((uint64_t)toks[k] * 8 + slots[k]) * in_dim + (b << 5);
                acc[k] += dot32_w_x(w, x);
            }
        }
        for (uint32_t k = 0; k < n_tile; k++) {
            float res = wave32_sum(acc[k]);
            if (lane == 0) y_all[((uint64_t)toks[k] * 8 + slots[k]) * out_dim + row] = res;
        }
    }
}

typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef uint32_t uint4 __attribute__((ext_vector_type(4)));
static __attribute__((address_space(3), loader_uninitialized)) half As_moe[64 * 72];
static __attribute__((address_space(3), loader_uninitialized)) half Bs_moe[64 * 72];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_moe_toks[64];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_moe_slots[64];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_iq3_grid[512];

// Wave32 WMMA Grouped MoE Prefill (32x64x32 tiles):
// Grid: (ceil(out_dim / 64), N_EXPERT, 1), Block: (128, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_wmma_iq3_s(const uint8_t* __restrict__ W,
                            const float* __restrict__ x_all,
                            const uint32_t* __restrict__ exp_counts,
                            const uint32_t* __restrict__ exp_offsets,
                            const uint32_t* __restrict__ pair_tok,
                            const uint32_t* __restrict__ pair_slot,
                            float* __restrict__ y_all,
                            uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    for (uint32_t i = tid; i < 512; i += 128) lds_iq3_grid[i] = iq3s_grid[i];

    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t m_plane_off = ((uint64_t)128 * out_dim * nb) * 96;

    uint32_t r_load = tid >> 1;      // 0..63
    uint32_t h_load = tid & 1;       // 0..1 (16 elems)
    uint32_t t_load = tid >> 3;      // 0..15
    uint32_t k_load = (tid & 7) * 4; // 0,4..28

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b++) {
            float d = 0.0f;
            uint32_t qh0 = 0, qh1 = 0, sc32 = 0;
            const uint8_t* qp = 0;
            if (valid_row) {
                uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + b;
                qp = W + blk_idx * 96;
                const uint8_t* mp = W + m_plane_off + blk_idx * 14;
                uint16_t d_u16;
                __builtin_memcpy(&d_u16, mp, 2);
                d = fp16_to_f32(d_u16);
                __builtin_memcpy(&qh0, mp + 2, 4);
                __builtin_memcpy(&qh1, mp + 6, 4);
                __builtin_memcpy(&sc32, mp + 10, 4);
            }
            for (uint32_t ib32 = 0; ib32 < 8; ib32 += 2) {
                for (uint32_t bk = 0; bk < 2; bk++) {
                    uint32_t ib = ib32 + bk;
                    uint32_t k_off = bk * 32;
                    uint32_t s_off = ((b << 3) + ib) << 5;
                    for (uint32_t tp = 0; tp < 4; tp++) {
                        uint32_t t_idx = t_load + tp * 16;
                        if (t_idx < n_tile) {
                            float4 xv = *(const float4*)(x_all + (uint64_t)lds_moe_toks[t_idx] * in_dim + s_off + k_load);
                            *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){(half)xv.x, (half)xv.y, (half)xv.z, (half)xv.w};
                        } else if (tp * 16 < n_tile || tp == 0) {
                            *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){0,0,0,0};
                        }
                    }

                    if (valid_row) {
                        uint32_t sc_byte = (sc32 >> ((ib >> 1) * 8)) & 0xFF;
                        float db = d * (float)(1 + 2 * ((ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
                        uint32_t qh = ((ib < 4 ? qh0 : qh1) >> ((ib & 3) * 8)) & 0xFF;
                        const uint8_t* qs = qp + ib * 8;
                        const uint8_t* signs = qp + 64 + ib * 4;
                        half8 hv[2];
                        for (int ll = 0; ll < 2; ll++) {
                            int l = h_load * 2 + ll;
                            uint32_t g1 = lds_iq3_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256)];
                            uint32_t g2 = lds_iq3_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256)];
                            uint8_t sg = signs[l];
                            hv[ll] = (half8){
                                (half)(db * (float)((g1 >>  0) & 0xFF) * ((sg &   1) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g1 >>  8) & 0xFF) * ((sg &   2) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g1 >> 16) & 0xFF) * ((sg &   4) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g1 >> 24) & 0xFF) * ((sg &   8) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >>  0) & 0xFF) * ((sg &  16) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >>  8) & 0xFF) * ((sg &  32) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >> 16) & 0xFF) * ((sg &  64) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >> 24) & 0xFF) * ((sg & 128) ? -1.0f : 1.0f))
                            };
                        }
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = hv[0];
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = hv[1];
                    } else {
                        half8 z = {0,0,0,0,0,0,0,0};
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = z;
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = z;
                    }
                }
                LDS_BARRIER();

                uint32_t warp_r = warp_id * 16;
                for (uint32_t ks = 0; ks < 64; ks += 16) {
                    half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_moe[(warp_r + lane_row) * 72 + ks + lane_hi]);
                    half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_moe[lane_row * 72 + ks + lane_hi]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc0);
                    if (n_tile > 16) {
                        half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(16 + lane_row) * 72 + ks + lane_hi]);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc1);
                    }
                    if (n_tile > 32) {
                        half8 a2 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(32 + lane_row) * 72 + ks + lane_hi]);
                        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b0, acc2);
                    }
                    if (n_tile > 48) {
                        half8 a3 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(48 + lane_row) * 72 + ks + lane_hi]);
                        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b0, acc3);
                    }
                }
                LDS_BARRIER();
            }
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                }
                if (t + 16 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
                }
                if (t + 32 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 32] * 8 + lds_moe_slots[t + 32]) * out_dim + c_row] = acc2[j];
                }
                if (t + 48 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 48] * 8 + lds_moe_slots[t + 48]) * out_dim + c_row] = acc3[j];
                }
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_wmma_iq3_xxs(const uint8_t* __restrict__ W,
                              const float* __restrict__ x_all,
                              const uint32_t* __restrict__ exp_counts,
                              const uint32_t* __restrict__ exp_offsets,
                              const uint32_t* __restrict__ pair_tok,
                              const uint32_t* __restrict__ pair_slot,
                              float* __restrict__ y_all,
                              uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    for (uint32_t i = tid; i < 256; i += 128) lds_iq3_grid[i] = iq3xxs_grid[i];

    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 96);

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 3;
    uint32_t k_load = (tid & 7) * 4;

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b++) {
            float d = 0.0f;
            const uint8_t* qp = 0;
            if (valid_row) {
                uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + b;
                d = fp16_to_f32(d_base[blk_idx]);
                qp = W + blk_idx * 96;
            }
            for (uint32_t ib32 = 0; ib32 < 8; ib32 += 2) {
                for (uint32_t bk = 0; bk < 2; bk++) {
                    uint32_t ib = ib32 + bk;
                    uint32_t k_off = bk * 32;
                    uint32_t s_off = ((b << 3) + ib) << 5;
                    for (uint32_t tp = 0; tp < 4; tp++) {
                        uint32_t t_idx = t_load + tp * 16;
                        if (t_idx < n_tile) {
                            float4 xv = *(const float4*)(x_all + (uint64_t)lds_moe_toks[t_idx] * in_dim + s_off + k_load);
                            *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){(half)xv.x, (half)xv.y, (half)xv.z, (half)xv.w};
                        } else if (tp * 16 < n_tile || tp == 0) {
                            *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){0,0,0,0};
                        }
                    }

                    if (valid_row) {
                        const uint8_t* qs = qp + ib * 8;
                        uint32_t aux32;
                        __builtin_memcpy(&aux32, qp + 64 + ib * 4, 4);
                        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                        half8 hv[2];
                        for (int ll = 0; ll < 2; ll++) {
                            int l = h_load * 2 + ll;
                            uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                            uint32_t g1 = lds_iq3_grid[qs[2*l+0]];
                            uint32_t g2 = lds_iq3_grid[qs[2*l+1]];
                            hv[ll] = (half8){
                                (half)(db * (float)((g1 >>  0) & 0xFF) * ((sg &   1) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g1 >>  8) & 0xFF) * ((sg &   2) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g1 >> 16) & 0xFF) * ((sg &   4) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g1 >> 24) & 0xFF) * ((sg &   8) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >>  0) & 0xFF) * ((sg &  16) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >>  8) & 0xFF) * ((sg &  32) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >> 16) & 0xFF) * ((sg &  64) ? -1.0f : 1.0f)),
                                (half)(db * (float)((g2 >> 24) & 0xFF) * ((sg & 128) ? -1.0f : 1.0f))
                            };
                        }
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = hv[0];
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = hv[1];
                    } else {
                        half8 z = {0,0,0,0,0,0,0,0};
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = z;
                        *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = z;
                    }
                }
                LDS_BARRIER();

                uint32_t warp_r = warp_id * 16;
                for (uint32_t ks = 0; ks < 64; ks += 16) {
                    half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_moe[(warp_r + lane_row) * 72 + ks + lane_hi]);
                    half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_moe[lane_row * 72 + ks + lane_hi]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc0);
                    if (n_tile > 16) {
                        half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(16 + lane_row) * 72 + ks + lane_hi]);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc1);
                    }
                    if (n_tile > 32) {
                        half8 a2 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(32 + lane_row) * 72 + ks + lane_hi]);
                        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b0, acc2);
                    }
                    if (n_tile > 48) {
                        half8 a3 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(48 + lane_row) * 72 + ks + lane_hi]);
                        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b0, acc3);
                    }
                }
                LDS_BARRIER();
            }
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                }
                if (t + 16 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
                }
                if (t + 32 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 32] * 8 + lds_moe_slots[t + 32]) * out_dim + c_row] = acc2[j];
                }
                if (t + 48 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 48] * 8 + lds_moe_slots[t + 48]) * out_dim + c_row] = acc3[j];
                }
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_wmma_q5_0(const uint8_t* __restrict__ W,
                           const float* __restrict__ x_all,
                           const uint32_t* __restrict__ exp_counts,
                           const uint32_t* __restrict__ exp_offsets,
                           const uint32_t* __restrict__ pair_tok,
                           const uint32_t* __restrict__ pair_slot,
                           float* __restrict__ y_all,
                           uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t m_plane_off = ((uint64_t)128 * out_dim * nb) * 16;

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 3;
    uint32_t k_load = (tid & 7) * 4;

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b += 2) {
            for (uint32_t bk = 0; bk < 2; bk++) {
                uint32_t bb = b + bk;
                uint32_t k_off = bk * 32;
                for (uint32_t tp = 0; tp < 4; tp++) {
                    uint32_t t_idx = t_load + tp * 16;
                    if (t_idx < n_tile) {
                        float4 xv = *(const float4*)(x_all + ((uint64_t)lds_moe_toks[t_idx] * 8 + lds_moe_slots[t_idx]) * in_dim + (bb << 5) + k_load);
                        *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){(half)xv.x, (half)xv.y, (half)xv.z, (half)xv.w};
                    } else if (tp * 16 < n_tile || tp == 0) {
                        *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){0,0,0,0};
                    }
                }

                if (valid_row) {
                    uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + bb;
                    const uint8_t* mp = W + m_plane_off + blk_idx * 6;
                    uint16_t d_u16;
                    __builtin_memcpy(&d_u16, mp, 2);
                    float d = fp16_to_f32(d_u16);
                    uint32_t qh;
                    __builtin_memcpy(&qh, mp + 2, 4);
                    uint4 qw4 = *(const uint4*)(W + blk_idx * 16);
                    uint32_t qwa[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
                    uint32_t shift_n = h_load * 4;
                    uint32_t shift_h = h_load * 16;
                    half8 hv[2];
                    for (int h = 0; h < 2; h++) {
                        uint32_t q0 = qwa[h * 2 + 0];
                        uint32_t q1 = qwa[h * 2 + 1];
                        uint32_t sh = shift_h + h * 8;
                        hv[h] = (half8){
                            (half)(d * (float)((int)(((q0 >> ( 0 + shift_n)) & 0xF) | (((qh >> (sh + 0)) & 1) << 4)) - 16)),
                            (half)(d * (float)((int)(((q0 >> ( 8 + shift_n)) & 0xF) | (((qh >> (sh + 1)) & 1) << 4)) - 16)),
                            (half)(d * (float)((int)(((q0 >> (16 + shift_n)) & 0xF) | (((qh >> (sh + 2)) & 1) << 4)) - 16)),
                            (half)(d * (float)((int)(((q0 >> (24 + shift_n)) & 0xF) | (((qh >> (sh + 3)) & 1) << 4)) - 16)),
                            (half)(d * (float)((int)(((q1 >> ( 0 + shift_n)) & 0xF) | (((qh >> (sh + 4)) & 1) << 4)) - 16)),
                            (half)(d * (float)((int)(((q1 >> ( 8 + shift_n)) & 0xF) | (((qh >> (sh + 5)) & 1) << 4)) - 16)),
                            (half)(d * (float)((int)(((q1 >> (16 + shift_n)) & 0xF) | (((qh >> (sh + 6)) & 1) << 4)) - 16)),
                            (half)(d * (float)((int)(((q1 >> (24 + shift_n)) & 0xF) | (((qh >> (sh + 7)) & 1) << 4)) - 16))
                        };
                    }
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = hv[0];
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = hv[1];
                } else {
                    half8 z = {0,0,0,0,0,0,0,0};
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = z;
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = z;
                }
            }
            LDS_BARRIER();

            uint32_t warp_r = warp_id * 16;
            for (uint32_t ks = 0; ks < 64; ks += 16) {
                half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_moe[(warp_r + lane_row) * 72 + ks + lane_hi]);
                half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_moe[lane_row * 72 + ks + lane_hi]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc0);
                if (n_tile > 16) {
                    half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(16 + lane_row) * 72 + ks + lane_hi]);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc1);
                }
                if (n_tile > 32) {
                    half8 a2 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(32 + lane_row) * 72 + ks + lane_hi]);
                    acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b0, acc2);
                }
                if (n_tile > 48) {
                    half8 a3 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(48 + lane_row) * 72 + ks + lane_hi]);
                    acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b0, acc3);
                }
            }
            LDS_BARRIER();
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                }
                if (t + 16 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
                }
                if (t + 32 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 32] * 8 + lds_moe_slots[t + 32]) * out_dim + c_row] = acc2[j];
                }
                if (t + 48 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 48] * 8 + lds_moe_slots[t + 48]) * out_dim + c_row] = acc3[j];
                }
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_wmma_iq4_nl(const uint8_t* __restrict__ W,
                             const float* __restrict__ x_all,
                             const uint32_t* __restrict__ exp_counts,
                             const uint32_t* __restrict__ exp_offsets,
                             const uint32_t* __restrict__ pair_tok,
                             const uint32_t* __restrict__ pair_slot,
                             float* __restrict__ y_all,
                             uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 16);

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 3;
    uint32_t k_load = (tid & 7) * 4;

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b += 2) {
            for (uint32_t bk = 0; bk < 2; bk++) {
                uint32_t bb = b + bk;
                uint32_t k_off = bk * 32;
                for (uint32_t tp = 0; tp < 4; tp++) {
                    uint32_t t_idx = t_load + tp * 16;
                    if (t_idx < n_tile) {
                        float4 xv = *(const float4*)(x_all + ((uint64_t)lds_moe_toks[t_idx] * 8 + lds_moe_slots[t_idx]) * in_dim + (bb << 5) + k_load);
                        *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){(half)xv.x, (half)xv.y, (half)xv.z, (half)xv.w};
                    } else if (tp * 16 < n_tile || tp == 0) {
                        *(half4*)(&As_moe[t_idx * 72 + k_off + k_load]) = (half4){0,0,0,0};
                    }
                }

                if (valid_row) {
                    uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + bb;
                    float d = fp16_to_f32(d_base[blk_idx]);
                    uint4 qw4 = *(const uint4*)(W + blk_idx * 16);
                    uint32_t qwa[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
                    uint32_t shift_n = h_load * 4;
                    half8 hv[2];
                    for (int h = 0; h < 2; h++) {
                        uint32_t q0 = qwa[h * 2 + 0];
                        uint32_t q1 = qwa[h * 2 + 1];
                        hv[h] = (half8){
                            (half)(d * (float)kvalues_iq4nl[(q0 >> ( 0 + shift_n)) & 0xF]),
                            (half)(d * (float)kvalues_iq4nl[(q0 >> ( 8 + shift_n)) & 0xF]),
                            (half)(d * (float)kvalues_iq4nl[(q0 >> (16 + shift_n)) & 0xF]),
                            (half)(d * (float)kvalues_iq4nl[(q0 >> (24 + shift_n)) & 0xF]),
                            (half)(d * (float)kvalues_iq4nl[(q1 >> ( 0 + shift_n)) & 0xF]),
                            (half)(d * (float)kvalues_iq4nl[(q1 >> ( 8 + shift_n)) & 0xF]),
                            (half)(d * (float)kvalues_iq4nl[(q1 >> (16 + shift_n)) & 0xF]),
                            (half)(d * (float)kvalues_iq4nl[(q1 >> (24 + shift_n)) & 0xF])
                        };
                    }
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = hv[0];
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = hv[1];
                } else {
                    half8 z = {0,0,0,0,0,0,0,0};
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16]) = z;
                    *(__attribute__((address_space(3))) half8*)(&Bs_moe[r_load * 72 + k_off + h_load * 16 + 8]) = z;
                }
            }
            LDS_BARRIER();

            uint32_t warp_r = warp_id * 16;
            for (uint32_t ks = 0; ks < 64; ks += 16) {
                half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_moe[(warp_r + lane_row) * 72 + ks + lane_hi]);
                half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_moe[lane_row * 72 + ks + lane_hi]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc0);
                if (n_tile > 16) {
                    half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(16 + lane_row) * 72 + ks + lane_hi]);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc1);
                }
                if (n_tile > 32) {
                    half8 a2 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(32 + lane_row) * 72 + ks + lane_hi]);
                    acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b0, acc2);
                }
                if (n_tile > 48) {
                    half8 a3 = *(const __attribute__((address_space(3))) half8*)(&As_moe[(48 + lane_row) * 72 + ks + lane_hi]);
                    acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b0, acc3);
                }
            }
            LDS_BARRIER();
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                }
                if (t + 16 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
                }
                if (t + 32 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 32] * 8 + lds_moe_slots[t + 32]) * out_dim + c_row] = acc2[j];
                }
                if (t + 48 < n_tile) {
                    y_all[((uint64_t)lds_moe_toks[t + 48] * 8 + lds_moe_slots[t + 48]) * out_dim + c_row] = acc3[j];
                }
            }
        }
    }
}

// Batched loop-control RMSNorm + concat: cur[M, dim], msg[M, msg_stride, dim] -> cat[M, 2*dim]
// Grid: (M, 2, 1), Block: (256, 1, 1) -> 8 Wave32 warps
static __attribute__((address_space(3), loader_uninitialized)) float lds_cp_red[8];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void ctrl_prep_prefill_f32(const float* __restrict__ cur,
                           const float* __restrict__ msg,
                           float* __restrict__ cat,
                           uint32_t msg_stride, uint32_t ctrl,
                           uint32_t dim, float eps) {
    uint32_t t = __builtin_amdgcn_workgroup_id_x();
    uint32_t side = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;

    const float* src = (side == 0) ? (cur + (uint64_t)t * dim) : (msg + ((uint64_t)t * msg_stride + ctrl) * dim);
    float* dst = cat + ((uint64_t)t * 2 + side) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = src[i];
        ss += v * v;
    }
    ss = wave32_sum(ss);
    if (lane == 0) lds_cp_red[warp] = ss;
    LDS_BARRIER();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += lds_cp_red[w];
        lds_cp_red[0] = 1.0f / __builtin_sqrtf(tot / (float)dim + eps);
    }
    LDS_BARRIER();
    float scale = lds_cp_red[0];
    for (uint32_t i = tid; i < dim; i += 256) {
        dst[i] = src[i] * scale;
    }
}

// Batched loop_control_f32: Grid (ceil(dim/256), M, 1), Block (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void loop_control_prefill_f32(const float* __restrict__ cur,
                              const float* __restrict__ msg,
                              const float* __restrict__ gain_in,
                              const float* __restrict__ forget_in,
                              float* __restrict__ out,
                              uint32_t msg_stride, uint32_t ctrl, uint32_t dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i < dim) {
        uint64_t idx = (uint64_t)t * dim + i;
        uint64_t midx = ((uint64_t)t * msg_stride + ctrl) * dim + i;
        float g = fast_tanhf(gain_in[idx]);
        float f = fast_tanhf(forget_in[idx]);
        float c = cur[idx];
        out[idx] = c - f * c + g * msg[midx];
    }
}

// De-interleave mixed[M, 3, dim] -> out_q, out_k, out_v [M, dim]
// Grid: (ceil(dim/256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void deinterleave3_prefill_f32(const float* __restrict__ mixed,
                               float* __restrict__ out_q,
                               float* __restrict__ out_k,
                               float* __restrict__ out_v,
                               uint32_t dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i < dim) {
        uint64_t base = (uint64_t)t * 3 * dim + i;
        uint64_t dst = (uint64_t)t * dim + i;
        out_q[dst] = mixed[base];
        out_k[dst] = mixed[base + dim];
        out_v[dst] = mixed[base + 2 * dim];
    }
}

// ============================================================================
// M3: Opt-in FP8 E4M3 WMMA Prefill Kernels (gfx1200, 205 TFLOPS)
// ============================================================================
typedef int int2 __attribute__((ext_vector_type(2)));

static inline uint32_t cvt_pk_fp8_f32_2(float a, float b) {
    return __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, 0) & 0xFFFFu;
}

static inline uint32_t cvt_pk_fp8_x4(float f0, float f1, float f2, float f3) {
    uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, 0);
    return __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, p, 1);
}

static inline int2 cvt_pk_fp8_x8(float f0, float f1, float f2, float f3,
                                 float f4, float f5, float f6, float f7) {
    return (int2){ (int)cvt_pk_fp8_x4(f0, f1, f2, f3), (int)cvt_pk_fp8_x4(f4, f5, f6, f7) };
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void f32_to_fp8_pad(const float* __restrict__ src, uint8_t* __restrict__ dst,
                    uint32_t M, uint32_t M_pad, uint32_t K) {
    uint32_t idx = (__builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x()) * 4;
    uint32_t total = M_pad * K;
    if (idx >= total) return;
    uint32_t r = idx / K;
    if (r < M) {
        float4 v = *(const float4*)(src + idx);
        *(uint32_t*)(dst + idx) = cvt_pk_fp8_x4(v.x, v.y, v.z, v.w);
    } else {
        *(uint32_t*)(dst + idx) = 0;
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dequant_q4_k_fp8(const uint8_t* __restrict__ W, uint8_t* __restrict__ out,
                      uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t blk_id = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t lane = tid & 31;
    uint32_t nb = K >> 8;
    uint32_t total_blocks = N * nb;
    if (blk_id >= total_blocks) return;

    const uint8_t* qp = W + (uint64_t)blk_id * 128;
    const uint8_t* mp = W + (uint64_t)total_blocks * 128 + (uint64_t)blk_id * 16;
    uint16_t d_u16, dmin_u16;
    __builtin_memcpy(&d_u16, mp, 2);
    __builtin_memcpy(&dmin_u16, mp + 2, 2);
    float d = fp16_to_f32(d_u16);
    float dmin = fp16_to_f32(dmin_u16);
    const uint8_t* scales = mp + 4;
    uint8_t* ob = out + (uint64_t)blk_id * 256;

    for (int is = 0; is < 8; is += 2) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(is + 0, scales, &sc1, &m1);
        get_scale_min_k4(is + 1, scales, &sc2, &m2);
        float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
        float d2 = d * (float)sc2, dm2 = dmin * (float)m2;
        uint8_t byte = qp[(is >> 1) * 32 + lane];
        float v1 = d1 * (float)(byte & 0xF) - dm1;
        float v2 = d2 * (float)(byte >> 4)  - dm2;
        ob[is * 32 + lane]       = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v1, v1, 0, 0) & 0xFFu);
        ob[(is + 1) * 32 + lane] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v2, v2, 0, 0) & 0xFFu);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dequant_q8_0_fp8(const block_q8_0* __restrict__ W, uint8_t* __restrict__ out,
                      uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t blk_id = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t lane = tid & 31;
    uint32_t nb = K >> 5;
    if (blk_id >= N * nb) return;

    float d = fp16_to_f32(W[blk_id].d);
    float v = d * (float)W[blk_id].qs[lane];
    out[(uint64_t)blk_id * 32 + lane] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v, v, 0, 0) & 0xFFu);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dequant_q6_k_fp8(const uint8_t* __restrict__ W, uint8_t* __restrict__ out,
                      uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t blk_id = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t lane = tid & 31;
    uint32_t nb = K >> 8;
    uint32_t total_blocks = N * nb;
    if (blk_id >= total_blocks) return;

    const uint8_t* qp = W + (uint64_t)blk_id * 208;
    const uint16_t* dp = (const uint16_t*)(W + (uint64_t)total_blocks * 208);
    float d = fp16_to_f32(dp[blk_id]);
    uint8_t* ob = out + (uint64_t)blk_id * 256;
    uint32_t is = lane >> 4;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t* ql = qp + (n >> 1);
        const uint8_t* qh = qp + 128 + (n >> 2);
        const int8_t* sc = (const int8_t*)(qp + 192 + (n >> 4));
        uint8_t ql0 = ql[lane];
        uint8_t ql32 = ql[lane + 32];
        uint8_t qhv = qh[lane];
        int8_t q1 = (int8_t)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
        int8_t q2 = (int8_t)((ql32 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
        int8_t q3 = (int8_t)((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32;
        int8_t q4 = (int8_t)((ql32 >> 4) | (((qhv >> 6) & 3) << 4)) - 32;
        float v1 = d * (float)sc[is + 0] * (float)q1;
        float v2 = d * (float)sc[is + 2] * (float)q2;
        float v3 = d * (float)sc[is + 4] * (float)q3;
        float v4 = d * (float)sc[is + 6] * (float)q4;
        ob[n + lane + 0]  = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v1, v1, 0, 0) & 0xFFu);
        ob[n + lane + 32] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v2, v2, 0, 0) & 0xFFu);
        ob[n + lane + 64] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v3, v3, 0, 0) & 0xFFu);
        ob[n + lane + 96] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v4, v4, 0, 0) & 0xFFu);
    }
}

static __attribute__((address_space(3), loader_uninitialized)) uint8_t As_fp8[64 * 80];
static __attribute__((address_space(3), loader_uninitialized)) uint8_t Bs_fp8[64 * 80];

// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_fp8_wmma_prefill(const uint8_t* __restrict__ A,
                           const uint8_t* __restrict__ B,
                           float* __restrict__ C,
                           uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t warp_m = (warp_id >> 1) * 32;
    uint32_t warp_n = (warp_id & 1) * 32;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t load_r = tid >> 2;       // 0..31
    uint32_t load_c = (tid & 3) * 16; // 0, 16, 32, 48

    for (uint32_t k = 0; k < K; k += 64) {
        uint4 z = {0,0,0,0};
        for (uint32_t rp = 0; rp < 2; rp++) {
            uint32_t lr = load_r + rp * 32;
            if (row_base + lr < M) {
                *(__attribute__((address_space(3))) uint4*)(&As_fp8[lr * 80 + load_c]) = *(const uint4*)(A + (uint64_t)(row_base + lr) * K + k + load_c);
            } else {
                *(__attribute__((address_space(3))) uint4*)(&As_fp8[lr * 80 + load_c]) = z;
            }
            if (col_base + lr < N) {
                *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[lr * 80 + load_c]) = *(const uint4*)(B + (uint64_t)(col_base + lr) * K + k + load_c);
            } else {
                *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[lr * 80 + load_c]) = z;
            }
        }
        LDS_BARRIER();

        uint32_t lane_row = lane_id & 15;
        uint32_t lane_hi = (lane_id >> 4) * 8;
        for (uint32_t ks = 0; ks < 64; ks += 16) {
            int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + lane_row) * 80 + ks + lane_hi]);
            int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + 16 + lane_row) * 80 + ks + lane_hi]);
            int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + lane_row) * 80 + ks + lane_hi]);
            int2 b1 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + 16 + lane_row) * 80 + ks + lane_hi]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, acc11);
        }
        LDS_BARRIER();
    }

    uint32_t c_col = lane_id & 15;
    uint32_t c_row_off = (lane_id >> 4) * 8;
    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16 < N) C[(uint64_t)r0 * N + c0 + 16] = acc01[i];
        if (r0 + 16 < M && c0 < N) C[(uint64_t)(r0 + 16) * N + c0] = acc10[i];
        if (r0 + 16 < M && c0 + 16 < N) C[(uint64_t)(r0 + 16) * N + c0 + 16] = acc11[i];
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_bf16_fp8_wmma_prefill(const float* __restrict__ A, const uint16_t* __restrict__ B,
                                float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t r0 = tid >> 2;
    uint32_t c0 = (tid & 3) * 16;

    for (uint32_t k = 0; k < K; k += 64) {
        for (uint32_t rp = 0; rp < 2; rp++) {
            uint32_t lr = r0 + rp * 32;
            uint32_t gr = row_base + lr;
            uint32_t gc = col_base + lr;
            for (uint32_t seg = 0; seg < 2; seg++) {
                uint32_t cc = c0 + seg * 8;
                int2 av = {0, 0};
                if (gr < M && k + cc + 7 < K) {
                    float4 a0 = *(const float4*)(A + (uint64_t)gr * K + k + cc);
                    float4 a1 = *(const float4*)(A + (uint64_t)gr * K + k + cc + 4);
                    av = cvt_pk_fp8_x8(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
                }
                *(__attribute__((address_space(3))) int2*)(&As_fp8[lr * 80 + cc]) = av;

                int2 bv = {0, 0};
                if (gc < N && k + cc + 7 < K) {
                    const uint16_t* bp = B + (uint64_t)gc * K + k + cc;
                    bv = cvt_pk_fp8_x8(bf16_to_f32(bp[0]), bf16_to_f32(bp[1]), bf16_to_f32(bp[2]), bf16_to_f32(bp[3]),
                                       bf16_to_f32(bp[4]), bf16_to_f32(bp[5]), bf16_to_f32(bp[6]), bf16_to_f32(bp[7]));
                }
                *(__attribute__((address_space(3))) int2*)(&Bs_fp8[lr * 80 + cc]) = bv;
            }
        }
        LDS_BARRIER();

        uint32_t wm = (warp_id >> 1) * 32;
        uint32_t wn = (warp_id & 1) * 32;
        for (uint32_t ks = 0; ks < 64; ks += 16) {
            int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(wm + lane_row) * 80 + ks + lane_hi]);
            int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(wm + 16 + lane_row) * 80 + ks + lane_hi]);
            int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(wn + lane_row) * 80 + ks + lane_hi]);
            int2 b1 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(wn + 16 + lane_row) * 80 + ks + lane_hi]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, acc11);
        }
        LDS_BARRIER();
    }

    uint32_t wm = (warp_id >> 1) * 32;
    uint32_t wn = (warp_id & 1) * 32;
    uint32_t t_base = (lane_id >> 4) * 8;
    for (int j = 0; j < 8; j++) {
        uint32_t mr0 = row_base + wm + t_base + j;
        uint32_t mr1 = mr0 + 16;
        uint32_t nc0 = col_base + wn + lane_row;
        uint32_t nc1 = nc0 + 16;
        if (mr0 < M && nc0 < N) C[(uint64_t)mr0 * N + nc0] = acc00[j];
        if (mr0 < M && nc1 < N) C[(uint64_t)mr0 * N + nc1] = acc01[j];
        if (mr1 < M && nc0 < N) C[(uint64_t)mr1 * N + nc0] = acc10[j];
        if (mr1 < M && nc1 < N) C[(uint64_t)mr1 * N + nc1] = acc11[j];
    }
}

static __attribute__((address_space(3), loader_uninitialized)) uint8_t As_moe_fp8[32 * 80];
static __attribute__((address_space(3), loader_uninitialized)) uint8_t Bs_moe_fp8[64 * 80];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_iq3_s(const uint8_t* __restrict__ W,
                           const float* __restrict__ x_all,
                           const uint32_t* __restrict__ exp_counts,
                           const uint32_t* __restrict__ exp_offsets,
                           const uint32_t* __restrict__ pair_tok,
                           const uint32_t* __restrict__ pair_slot,
                           float* __restrict__ y_all,
                           uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    for (uint32_t i = tid; i < 512; i += 128) lds_iq3_grid[i] = iq3s_grid[i];

    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint64_t m_plane_off = ((uint64_t)128 * out_dim * nb) * 96;

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 3;
    uint32_t k_load = (tid & 7) * 4;

    for (uint32_t base = 0; base < count; base += 32) {
        uint32_t n_tile = count - base;
        if (n_tile > 32) n_tile = 32;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b++) {
            float d = 0.0f;
            uint32_t qh0 = 0, qh1 = 0, sc32 = 0;
            const uint8_t* qp = 0;
            if (valid_row) {
                uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + b;
                qp = W + blk_idx * 96;
                const uint8_t* mp = W + m_plane_off + blk_idx * 14;
                uint16_t d_u16;
                __builtin_memcpy(&d_u16, mp, 2);
                d = fp16_to_f32(d_u16);
                __builtin_memcpy(&qh0, mp + 2, 4);
                __builtin_memcpy(&qh1, mp + 6, 4);
                __builtin_memcpy(&sc32, mp + 10, 4);
            }
            for (uint32_t ib32 = 0; ib32 < 8; ib32 += 2) {
                for (uint32_t bk = 0; bk < 2; bk++) {
                    uint32_t ib = ib32 + bk;
                    uint32_t k_off = bk * 32;
                    uint32_t s_off = ((b << 3) + ib) << 5;
                    if (t_load < n_tile) {
                        float4 xv = *(const float4*)(x_all + (uint64_t)lds_moe_toks[t_load] * in_dim + s_off + k_load);
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                    } else {
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = 0;
                    }
                    if (n_tile > 16) {
                        uint32_t t1 = t_load + 16;
                        if (t1 < n_tile) {
                            float4 xv = *(const float4*)(x_all + (uint64_t)lds_moe_toks[t1] * in_dim + s_off + k_load);
                            *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                        } else {
                            *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = 0;
                        }
                    }

                    if (valid_row) {
                        uint32_t sc_byte = (sc32 >> ((ib >> 1) * 8)) & 0xFF;
                        float db = d * (float)(1 + 2 * ((ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xF)));
                        uint32_t qh = ((ib < 4 ? qh0 : qh1) >> ((ib & 3) * 8)) & 0xFF;
                        const uint8_t* qs = qp + ib * 8;
                        const uint8_t* signs = qp + 64 + ib * 4;
                        for (int ll = 0; ll < 2; ll++) {
                            int l = h_load * 2 + ll;
                            uint32_t g1 = lds_iq3_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256)];
                            uint32_t g2 = lds_iq3_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256)];
                            uint8_t sg = signs[l];
                            int2 pv = cvt_pk_fp8_x8(
                                db * (float)((g1 >>  0) & 0xFF) * ((sg &   1) ? -1.0f : 1.0f),
                                db * (float)((g1 >>  8) & 0xFF) * ((sg &   2) ? -1.0f : 1.0f),
                                db * (float)((g1 >> 16) & 0xFF) * ((sg &   4) ? -1.0f : 1.0f),
                                db * (float)((g1 >> 24) & 0xFF) * ((sg &   8) ? -1.0f : 1.0f),
                                db * (float)((g2 >>  0) & 0xFF) * ((sg &  16) ? -1.0f : 1.0f),
                                db * (float)((g2 >>  8) & 0xFF) * ((sg &  32) ? -1.0f : 1.0f),
                                db * (float)((g2 >> 16) & 0xFF) * ((sg &  64) ? -1.0f : 1.0f),
                                db * (float)((g2 >> 24) & 0xFF) * ((sg & 128) ? -1.0f : 1.0f)
                            );
                            *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + ll * 8]) = pv;
                        }
                    } else {
                        int2 z = {0, 0};
                        *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16]) = z;
                        *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + 8]) = z;
                    }
                }
                LDS_BARRIER();

                uint32_t warp_r = warp_id * 16;
                for (uint32_t ks = 0; ks < 64; ks += 16) {
                    int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80 + ks + lane_hi]);
                    int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[lane_row * 80 + ks + lane_hi]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc0);
                    if (n_tile > 16) {
                        int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[(16 + lane_row) * 80 + ks + lane_hi]);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, acc1);
                    }
                }
                LDS_BARRIER();
            }
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16 < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_iq3_xxs(const uint8_t* __restrict__ W,
                             const float* __restrict__ x_all,
                             const uint32_t* __restrict__ exp_counts,
                             const uint32_t* __restrict__ exp_offsets,
                             const uint32_t* __restrict__ pair_tok,
                             const uint32_t* __restrict__ pair_slot,
                             float* __restrict__ y_all,
                             uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    for (uint32_t i = tid; i < 256; i += 128) lds_iq3_grid[i] = iq3xxs_grid[i];

    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 96);

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 3;
    uint32_t k_load = (tid & 7) * 4;

    for (uint32_t base = 0; base < count; base += 32) {
        uint32_t n_tile = count - base;
        if (n_tile > 32) n_tile = 32;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b++) {
            float d = 0.0f;
            const uint8_t* qp = 0;
            if (valid_row) {
                uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + b;
                d = fp16_to_f32(d_base[blk_idx]);
                qp = W + blk_idx * 96;
            }
            for (uint32_t ib32 = 0; ib32 < 8; ib32 += 2) {
                for (uint32_t bk = 0; bk < 2; bk++) {
                    uint32_t ib = ib32 + bk;
                    uint32_t k_off = bk * 32;
                    uint32_t s_off = ((b << 3) + ib) << 5;
                    if (t_load < n_tile) {
                        float4 xv = *(const float4*)(x_all + (uint64_t)lds_moe_toks[t_load] * in_dim + s_off + k_load);
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                    } else {
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = 0;
                    }
                    if (n_tile > 16) {
                        uint32_t t1 = t_load + 16;
                        if (t1 < n_tile) {
                            float4 xv = *(const float4*)(x_all + (uint64_t)lds_moe_toks[t1] * in_dim + s_off + k_load);
                            *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                        } else {
                            *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = 0;
                        }
                    }

                    if (valid_row) {
                        const uint8_t* qs = qp + ib * 8;
                        uint32_t aux32;
                        __builtin_memcpy(&aux32, qp + 64 + ib * 4, 4);
                        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                        for (int ll = 0; ll < 2; ll++) {
                            int l = h_load * 2 + ll;
                            uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127];
                            uint32_t g1 = lds_iq3_grid[qs[2*l+0]];
                            uint32_t g2 = lds_iq3_grid[qs[2*l+1]];
                            int2 pv = cvt_pk_fp8_x8(
                                db * (float)((g1 >>  0) & 0xFF) * ((sg &   1) ? -1.0f : 1.0f),
                                db * (float)((g1 >>  8) & 0xFF) * ((sg &   2) ? -1.0f : 1.0f),
                                db * (float)((g1 >> 16) & 0xFF) * ((sg &   4) ? -1.0f : 1.0f),
                                db * (float)((g1 >> 24) & 0xFF) * ((sg &   8) ? -1.0f : 1.0f),
                                db * (float)((g2 >>  0) & 0xFF) * ((sg &  16) ? -1.0f : 1.0f),
                                db * (float)((g2 >>  8) & 0xFF) * ((sg &  32) ? -1.0f : 1.0f),
                                db * (float)((g2 >> 16) & 0xFF) * ((sg &  64) ? -1.0f : 1.0f),
                                db * (float)((g2 >> 24) & 0xFF) * ((sg & 128) ? -1.0f : 1.0f)
                            );
                            *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + ll * 8]) = pv;
                        }
                    } else {
                        int2 z = {0, 0};
                        *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16]) = z;
                        *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + 8]) = z;
                    }
                }
                LDS_BARRIER();

                uint32_t warp_r = warp_id * 16;
                for (uint32_t ks = 0; ks < 64; ks += 16) {
                    int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80 + ks + lane_hi]);
                    int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[lane_row * 80 + ks + lane_hi]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc0);
                    if (n_tile > 16) {
                        int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[(16 + lane_row) * 80 + ks + lane_hi]);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, acc1);
                    }
                }
                LDS_BARRIER();
            }
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16 < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_q5_0(const uint8_t* __restrict__ W,
                          const float* __restrict__ x_all,
                          const uint32_t* __restrict__ exp_counts,
                          const uint32_t* __restrict__ exp_offsets,
                          const uint32_t* __restrict__ pair_tok,
                          const uint32_t* __restrict__ pair_slot,
                          float* __restrict__ y_all,
                          uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint64_t m_plane_off = ((uint64_t)128 * out_dim * nb) * 16;

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 3;
    uint32_t k_load = (tid & 7) * 4;

    for (uint32_t base = 0; base < count; base += 32) {
        uint32_t n_tile = count - base;
        if (n_tile > 32) n_tile = 32;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b += 2) {
            for (uint32_t bk = 0; bk < 2; bk++) {
                uint32_t bb = b + bk;
                uint32_t k_off = bk * 32;
                if (t_load < n_tile) {
                    float4 xv = *(const float4*)(x_all + ((uint64_t)lds_moe_toks[t_load] * 8 + lds_moe_slots[t_load]) * in_dim + (bb << 5) + k_load);
                    *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                } else {
                    *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = 0;
                }
                if (n_tile > 16) {
                    uint32_t t1 = t_load + 16;
                    if (t1 < n_tile) {
                        float4 xv = *(const float4*)(x_all + ((uint64_t)lds_moe_toks[t1] * 8 + lds_moe_slots[t1]) * in_dim + (bb << 5) + k_load);
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                    } else {
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = 0;
                    }
                }

                if (valid_row) {
                    uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + bb;
                    const uint8_t* mp = W + m_plane_off + blk_idx * 6;
                    uint16_t d_u16;
                    __builtin_memcpy(&d_u16, mp, 2);
                    float d = fp16_to_f32(d_u16);
                    uint32_t qh;
                    __builtin_memcpy(&qh, mp + 2, 4);
                    uint4 qw4 = *(const uint4*)(W + blk_idx * 16);
                    uint32_t qwa[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
                    uint32_t shift_n = h_load * 4;
                    uint32_t shift_h = h_load * 16;
                    for (int h = 0; h < 2; h++) {
                        uint32_t q0 = qwa[h * 2 + 0];
                        uint32_t q1 = qwa[h * 2 + 1];
                        uint32_t sh = shift_h + h * 8;
                        int2 pv = cvt_pk_fp8_x8(
                            d * (float)((int)(((q0 >> ( 0 + shift_n)) & 0xF) | (((qh >> (sh + 0)) & 1) << 4)) - 16),
                            d * (float)((int)(((q0 >> ( 8 + shift_n)) & 0xF) | (((qh >> (sh + 1)) & 1) << 4)) - 16),
                            d * (float)((int)(((q0 >> (16 + shift_n)) & 0xF) | (((qh >> (sh + 2)) & 1) << 4)) - 16),
                            d * (float)((int)(((q0 >> (24 + shift_n)) & 0xF) | (((qh >> (sh + 3)) & 1) << 4)) - 16),
                            d * (float)((int)(((q1 >> ( 0 + shift_n)) & 0xF) | (((qh >> (sh + 4)) & 1) << 4)) - 16),
                            d * (float)((int)(((q1 >> ( 8 + shift_n)) & 0xF) | (((qh >> (sh + 5)) & 1) << 4)) - 16),
                            d * (float)((int)(((q1 >> (16 + shift_n)) & 0xF) | (((qh >> (sh + 6)) & 1) << 4)) - 16),
                            d * (float)((int)(((q1 >> (24 + shift_n)) & 0xF) | (((qh >> (sh + 7)) & 1) << 4)) - 16)
                        );
                        *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + h * 8]) = pv;
                    }
                } else {
                    int2 z = {0, 0};
                    *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16]) = z;
                    *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + 8]) = z;
                }
            }
            LDS_BARRIER();

            uint32_t warp_r = warp_id * 16;
            for (uint32_t ks = 0; ks < 64; ks += 16) {
                int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80 + ks + lane_hi]);
                int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[lane_row * 80 + ks + lane_hi]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc0);
                if (n_tile > 16) {
                    int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[(16 + lane_row) * 80 + ks + lane_hi]);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, acc1);
                }
            }
            LDS_BARRIER();
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16 < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_iq4_nl(const uint8_t* __restrict__ W,
                            const float* __restrict__ x_all,
                            const uint32_t* __restrict__ exp_counts,
                            const uint32_t* __restrict__ exp_offsets,
                            const uint32_t* __restrict__ pair_tok,
                            const uint32_t* __restrict__ pair_slot,
                            float* __restrict__ y_all,
                            uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 16);

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 3;
    uint32_t k_load = (tid & 7) * 4;

    for (uint32_t base = 0; base < count; base += 32) {
        uint32_t n_tile = count - base;
        if (n_tile > 32) n_tile = 32;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b += 2) {
            for (uint32_t bk = 0; bk < 2; bk++) {
                uint32_t bb = b + bk;
                uint32_t k_off = bk * 32;
                if (t_load < n_tile) {
                    float4 xv = *(const float4*)(x_all + ((uint64_t)lds_moe_toks[t_load] * 8 + lds_moe_slots[t_load]) * in_dim + (bb << 5) + k_load);
                    *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                } else {
                    *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t_load * 80 + k_off + k_load]) = 0;
                }
                if (n_tile > 16) {
                    uint32_t t1 = t_load + 16;
                    if (t1 < n_tile) {
                        float4 xv = *(const float4*)(x_all + ((uint64_t)lds_moe_toks[t1] * 8 + lds_moe_slots[t1]) * in_dim + (bb << 5) + k_load);
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = cvt_pk_fp8_x4(xv.x, xv.y, xv.z, xv.w);
                    } else {
                        *(__attribute__((address_space(3))) uint32_t*)(&As_moe_fp8[t1 * 80 + k_off + k_load]) = 0;
                    }
                }

                if (valid_row) {
                    uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + bb;
                    float d = fp16_to_f32(d_base[blk_idx]);
                    uint4 qw4 = *(const uint4*)(W + blk_idx * 16);
                    uint32_t qwa[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
                    uint32_t shift_n = h_load * 4;
                    for (int h = 0; h < 2; h++) {
                        uint32_t q0 = qwa[h * 2 + 0];
                        uint32_t q1 = qwa[h * 2 + 1];
                        int2 pv = cvt_pk_fp8_x8(
                            d * (float)kvalues_iq4nl[(q0 >> ( 0 + shift_n)) & 0xF],
                            d * (float)kvalues_iq4nl[(q0 >> ( 8 + shift_n)) & 0xF],
                            d * (float)kvalues_iq4nl[(q0 >> (16 + shift_n)) & 0xF],
                            d * (float)kvalues_iq4nl[(q0 >> (24 + shift_n)) & 0xF],
                            d * (float)kvalues_iq4nl[(q1 >> ( 0 + shift_n)) & 0xF],
                            d * (float)kvalues_iq4nl[(q1 >> ( 8 + shift_n)) & 0xF],
                            d * (float)kvalues_iq4nl[(q1 >> (16 + shift_n)) & 0xF],
                            d * (float)kvalues_iq4nl[(q1 >> (24 + shift_n)) & 0xF]
                        );
                        *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + h * 8]) = pv;
                    }
                } else {
                    int2 z = {0, 0};
                    *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16]) = z;
                    *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80 + k_off + h_load * 16 + 8]) = z;
                }
            }
            LDS_BARRIER();

            uint32_t warp_r = warp_id * 16;
            for (uint32_t ks = 0; ks < 64; ks += 16) {
                int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80 + ks + lane_hi]);
                int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[lane_row * 80 + ks + lane_hi]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc0);
                if (n_tile > 16) {
                    int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe_fp8[(16 + lane_row) * 80 + ks + lane_hi]);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, acc1);
                }
            }
            LDS_BARRIER();
        }

        uint32_t c_row = row_base + warp_id * 16 + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8 + j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8 + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16 < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16] * 8 + lds_moe_slots[t + 16]) * out_dim + c_row] = acc1[j];
            }
        }
    }
}

// M4.1: Wave32 In-place FWHT-128 Rotation for q4rot KV cache
// Grid: (n_vecs, 1, 1), Block: (32, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(32, 32)))
void fwht128_f32(float* __restrict__ X, uint32_t n_vecs) {
    uint32_t vid = __builtin_amdgcn_workgroup_id_x();
    if (vid >= n_vecs) return;
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31;
    float* xp = X + (uint64_t)vid * 128 + lane * 4;
    float4 v = *(const float4*)xp;
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    for (uint32_t s = 1; s <= 16; s <<= 1) {
        float p0 = bpermute_w32(lane ^ s, b0);
        float p1 = bpermute_w32(lane ^ s, b1);
        float p2 = bpermute_w32(lane ^ s, b2);
        float p3 = bpermute_w32(lane ^ s, b3);
        if (lane & s) {
            b0 = p0 - b0; b1 = p1 - b1; b2 = p2 - b2; b3 = p3 - b3;
        } else {
            b0 = b0 + p0; b1 = b1 + p1; b2 = b2 + p2; b3 = b3 + p3;
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f;
    *(float4*)xp = (float4){ b0 * inv_sqrt128, b1 * inv_sqrt128, b2 * inv_sqrt128, b3 * inv_sqrt128 };
}

// ============================================================================
// P2.2: M-Shared Single-Tile GFX12 Wave32 WMMA FlashDecoding (M = 2..8)
// Grid: (n_head_kv, n_splits, 1), Block: (64, 1, 1) -> 1x KV read for all M*3 queries
// ============================================================================

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_split_m_wmma_f16(const float* __restrict__ Q,
                               const uint16_t* __restrict__ K_cache,
                               const uint16_t* __restrict__ V_cache,
                               const float* __restrict__ R,
                               const float* __restrict__ rel_bias,
                               float* __restrict__ split_out,
                               const uint32_t* __restrict__ pos_ptr,
                               uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                               uint32_t capacity, uint32_t window,
                               uint32_t n_rel, uint32_t n_extent, float qk_scale,
                               uint32_t n_splits, uint32_t M) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t split_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t w = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lw = lane & 15;
    uint32_t lg = lane >> 4;
    uint32_t gqa = n_head / n_head_kv; // 3

    uint32_t pos_start = *pos_ptr;
    uint32_t kv_start = (pos_start + 1 > window) ? (pos_start + 1 - window) : 0;
    uint32_t kv_end = pos_start + M;
    uint32_t total_len = kv_end - kv_start;
    uint32_t chunk = (total_len + n_splits - 1) / n_splits;
    uint32_t t_beg = kv_start + split_id * chunk;
    uint32_t t_end = t_beg + chunk;
    if (t_end > kv_end) t_end = kv_end;

    uint32_t q_slot = w * 15u + lw;
    uint32_t max_in_wave = (w == 0u) ? 15u : 9u;
    uint32_t m_idx = q_slot / 3u;
    uint32_t g_idx = q_slot - m_idx * 3u;
    uint32_t h = kv_h * gqa + g_idx;
    int valid_q = (lw < max_in_wave) && (m_idx < M);
    uint32_t out_stride = head_dim + 2u;

    if (t_beg >= t_end) {
        if (valid_q) {
            uint64_t split_m_base = (uint64_t)m_idx * n_splits * n_head * out_stride;
            float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h) * out_stride;
            for (uint32_t i = lg * 8u; i < head_dim; i += 16u) {
                // write 8 floats per dt
            }
            for (int dt = 0; dt < 8; dt++) {
                for (int j = 0; j < 8; j++) so[dt * 16 + lg * 8 + j] = 0.0f;
            }
            if (lg == 0u) {
                so[head_dim] = -1e30f;
                so[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    int wave_active = (w == 0u) || (M > 5u);
    half8 q_frag[8];
    float8 o_frag[8];
    for (int dt = 0; dt < 8; dt++) {
        for (int j = 0; j < 8; j++) o_frag[dt][j] = 0.0f;
        if (valid_q) {
            const float* qp = Q + ((uint64_t)m_idx * n_head + h) * head_dim + dt * 16 + lg * 8;
            float4 q0 = *(const float4*)(qp);
            float4 q1 = *(const float4*)(qp + 4);
            q_frag[dt] = (half8){(half)q0.x, (half)q0.y, (half)q0.z, (half)q0.w, (half)q1.x, (half)q1.y, (half)q1.z, (half)q1.w};
        } else {
            q_frag[dt] = (half8){0,0,0,0,0,0,0,0};
        }
    }
    if (valid_q) {
        const float* rp = R + ((uint64_t)m_idx * n_head + h) * n_rel;
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = rp[lg * 8 + j];
    } else if (w < 2u) {
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = 0.0f;
    }
    LDS_BARRIER();

    float m_i = -1e30f;
    float l_i = 0.0f;
    uint32_t cap_mask = capacity - 1u;
    uint64_t kv_stride = (uint64_t)n_head_kv * head_dim;
    uint32_t q_pos = pos_start + m_idx;
    uint32_t q_win_start = (q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;

    for (uint32_t k_base = t_beg; k_base < t_end; k_base += 16u) {
        // 64 threads load 16 K rows + 16 V rows (4 threads/row, 2*uint4 = 16 halfs/thread)
        for (uint32_t idx = tid; idx < 256u; idx += 64u) {
            uint32_t is_v = idx >> 7;
            uint32_t b_idx = idx & 127u;
            uint32_t k_off = b_idx >> 3;
            uint32_t seg = b_idx & 7u;
            uint32_t ki = k_base + k_off;
            __attribute__((address_space(3))) half* dst = is_v ? Vs_fa : Ks_fa;
            if (ki < t_end) {
                uint32_t k_slot = ki & cap_mask;
                const uint16_t* src = (is_v ? V_cache : K_cache) + (uint64_t)k_slot * kv_stride + (uint64_t)kv_h * head_dim + seg * 16u;
                uint4 v0 = *(const uint4*)(src);
                uint4 v1 = *(const uint4*)(src + 8);
                *(__attribute__((address_space(3))) uint4*)(&dst[k_off * 136u + seg * 16u]) = v0;
                *(__attribute__((address_space(3))) uint4*)(&dst[k_off * 136u + seg * 16u + 8u]) = v1;
            } else {
                uint4 z = {0,0,0,0};
                *(__attribute__((address_space(3))) uint4*)(&dst[k_off * 136u + seg * 16u]) = z;
                *(__attribute__((address_space(3))) uint4*)(&dst[k_off * 136u + seg * 16u + 8u]) = z;
            }
        }
        LDS_BARRIER();

        if (wave_active) {
            float8 st_frag = {0,0,0,0,0,0,0,0};
            for (int dt = 0; dt < 8; dt++) {
                half8 kf = *(const __attribute__((address_space(3))) half8*)(&Ks_fa[lw * 136u + dt * 16u + lg * 8u]);
                st_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[dt], st_frag);
            }

            int check_rel = ((int)pos_start - (int)(k_base + 15u) < (int)n_extent);
            float s[8];
            float m_local = -1e30f;
            for (int j = 0; j < 8; j++) {
                uint32_t k_pos = k_base + lg * 8u + (uint32_t)j;
                if (valid_q && k_pos < t_end && k_pos <= q_pos && k_pos >= q_win_start) {
                    float sc = st_frag[j] * qk_scale;
                    if (check_rel) {
                        uint32_t dist = q_pos - k_pos;
                        if (dist < n_extent) {
                            const float* rbp = rel_bias + (uint64_t)dist * n_rel;
                            float rb = 0.0f;
                            for (int r = 0; r < 16; r++) rb += rbp[r] * Rs_fa[(w * 16 + lw) * 16 + r];
                            sc += rb;
                        }
                    }
                    s[j] = sc;
                    if (sc > m_local) m_local = sc;
                } else {
                    s[j] = -1e30f;
                }
            }

            union { float f; int i; } mu;
            mu.f = m_local;
            mu.i = __builtin_amdgcn_permlanex16(mu.i, mu.i, 0x76543210, 0xfedcba98, 0, 0);
            float m_block = (mu.f > m_local) ? mu.f : m_local;
            float m_new = (m_block > m_i) ? m_block : m_i;
            float alpha = (l_i > 0.0f) ? __builtin_expf(m_i - m_new) : 0.0f;

            float l_local = 0.0f;
            half8 pt_frag;
            for (int j = 0; j < 8; j++) {
                float pv = (s[j] > -1e20f) ? __builtin_expf(s[j] - m_new) : 0.0f;
                l_local += pv;
                pt_frag[j] = (half)pv;
            }
            union { float f; int i; } lu;
            lu.f = l_local;
            lu.i = __builtin_amdgcn_permlanex16(lu.i, lu.i, 0x76543210, 0xfedcba98, 0, 0);
            l_i = l_i * alpha + (l_local + lu.f);
            m_i = m_new;

            for (int dt = 0; dt < 8; dt++) {
                for (int j = 0; j < 8; j++) o_frag[dt][j] *= alpha;
                half8 vt_frag;
                for (int j = 0; j < 8; j++) vt_frag[j] = Vs_fa[(lg * 8u + (uint32_t)j) * 136u + dt * 16u + lw];
                o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt_frag, pt_frag, o_frag[dt]);
            }
        }
        LDS_BARRIER();
    }

    if (valid_q) {
        uint64_t split_m_base = (uint64_t)m_idx * n_splits * n_head * out_stride;
        float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h) * out_stride;
        for (int dt = 0; dt < 8; dt++) {
            for (int j = 0; j < 8; j++) {
                so[dt * 16 + lg * 8 + j] = o_frag[dt][j];
            }
        }
        if (lg == 0u) {
            so[head_dim] = m_i;
            so[head_dim + 1] = l_i;
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void attn_rel_split_m_wmma_q4_0(const float* __restrict__ Q,
                                const uint8_t* __restrict__ K_cache,
                                const uint8_t* __restrict__ V_cache,
                                const float* __restrict__ R,
                                const float* __restrict__ rel_bias,
                                float* __restrict__ split_out,
                                const uint32_t* __restrict__ pos_ptr,
                                uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                                uint32_t capacity, uint32_t window,
                                uint32_t n_rel, uint32_t n_extent, float qk_scale,
                                uint32_t n_splits, uint32_t M) {
    uint32_t kv_h = __builtin_amdgcn_workgroup_id_x();
    uint32_t split_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t w = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t lw = lane & 15;
    uint32_t lg = lane >> 4;
    uint32_t gqa = n_head / n_head_kv;

    uint32_t pos_start = *pos_ptr;
    uint32_t kv_start = (pos_start + 1 > window) ? (pos_start + 1 - window) : 0;
    uint32_t kv_end = pos_start + M;
    uint32_t total_len = kv_end - kv_start;
    uint32_t chunk = (total_len + n_splits - 1) / n_splits;
    uint32_t t_beg = kv_start + split_id * chunk;
    uint32_t t_end = t_beg + chunk;
    if (t_end > kv_end) t_end = kv_end;

    uint32_t q_slot = w * 15u + lw;
    uint32_t max_in_wave = (w == 0u) ? 15u : 9u;
    uint32_t m_idx = q_slot / 3u;
    uint32_t g_idx = q_slot - m_idx * 3u;
    uint32_t h = kv_h * gqa + g_idx;
    int valid_q = (lw < max_in_wave) && (m_idx < M);
    uint32_t out_stride = head_dim + 2u;

    if (t_beg >= t_end) {
        if (valid_q) {
            uint64_t split_m_base = (uint64_t)m_idx * n_splits * n_head * out_stride;
            float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h) * out_stride;
            for (int dt = 0; dt < 8; dt++) {
                for (int j = 0; j < 8; j++) so[dt * 16 + lg * 8 + j] = 0.0f;
            }
            if (lg == 0u) {
                so[head_dim] = -1e30f;
                so[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    int wave_active = (w == 0u) || (M > 5u);
    half8 q_frag[8];
    float8 o_frag[8];
    for (int dt = 0; dt < 8; dt++) {
        for (int j = 0; j < 8; j++) o_frag[dt][j] = 0.0f;
        if (valid_q) {
            const float* qp = Q + ((uint64_t)m_idx * n_head + h) * head_dim + dt * 16 + lg * 8;
            float4 q0 = *(const float4*)(qp);
            float4 q1 = *(const float4*)(qp + 4);
            q_frag[dt] = (half8){(half)q0.x, (half)q0.y, (half)q0.z, (half)q0.w, (half)q1.x, (half)q1.y, (half)q1.z, (half)q1.w};
        } else {
            q_frag[dt] = (half8){0,0,0,0,0,0,0,0};
        }
    }
    if (valid_q) {
        const float* rp = R + ((uint64_t)m_idx * n_head + h) * n_rel;
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = rp[lg * 8 + j];
    } else if (w < 2u) {
        for (int j = 0; j < 8; j++) Rs_fa[(w * 16 + lw) * 16 + lg * 8 + j] = 0.0f;
    }
    LDS_BARRIER();

    float m_i = -1e30f;
    float l_i = 0.0f;
    uint32_t cap_mask = capacity - 1u;
    uint32_t nb_per_head = head_dim >> 5;
    uint32_t nb_row = n_head_kv * nb_per_head;
    uint64_t d_plane_off = (uint64_t)capacity * nb_row * 16;
    const uint16_t* k_d_base = (const uint16_t*)(K_cache + d_plane_off);
    const uint16_t* v_d_base = (const uint16_t*)(V_cache + d_plane_off);
    uint32_t q_pos = pos_start + m_idx;
    uint32_t q_win_start = (q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;

    for (uint32_t k_base = t_beg; k_base < t_end; k_base += 16u) {
        for (uint32_t idx = tid; idx < 128u; idx += 64u) {
            uint32_t is_v = idx >> 6;
            uint32_t b_idx = idx & 63u;
            uint32_t k_off = b_idx >> 2;
            uint32_t blk = b_idx & 3u;
            uint32_t ki = k_base + k_off;
            __attribute__((address_space(3))) half* dst = is_v ? Vs_fa : Ks_fa;
            if (ki < t_end) {
                uint32_t k_slot = ki & cap_mask;
                uint64_t kb_off = (uint64_t)k_slot * nb_row + (uint64_t)kv_h * nb_per_head + blk;
                float d = fp16_to_f32((is_v ? v_d_base : k_d_base)[kb_off]);
                uint4 qv = *(const uint4*)((is_v ? V_cache : K_cache) + kb_off * 16);
                const uint8_t* qs = (const uint8_t*)&qv;
                half8 lo0, lo1, hi0, hi1;
                for (int j = 0; j < 8; j++) {
                    uint8_t q0 = qs[j];
                    uint8_t q1 = qs[8 + j];
                    lo0[j] = (half)(d * (float)((int)(q0 & 0xF) - 8));
                    hi0[j] = (half)(d * (float)((int)(q0 >> 4) - 8));
                    lo1[j] = (half)(d * (float)((int)(q1 & 0xF) - 8));
                    hi1[j] = (half)(d * (float)((int)(q1 >> 4) - 8));
                }
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 0u]) = lo0;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 8u]) = lo1;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 16u]) = hi0;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 24u]) = hi1;
            } else {
                half8 z = {0,0,0,0,0,0,0,0};
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 0u]) = z;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 8u]) = z;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 16u]) = z;
                *(__attribute__((address_space(3))) half8*)(&dst[k_off * 136u + blk * 32u + 24u]) = z;
            }
        }
        LDS_BARRIER();

        if (wave_active) {
            float8 st_frag = {0,0,0,0,0,0,0,0};
            for (int dt = 0; dt < 8; dt++) {
                half8 kf = *(const __attribute__((address_space(3))) half8*)(&Ks_fa[lw * 136u + dt * 16u + lg * 8u]);
                st_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, q_frag[dt], st_frag);
            }

            int check_rel = ((int)pos_start - (int)(k_base + 15u) < (int)n_extent);
            float s[8];
            float m_local = -1e30f;
            for (int j = 0; j < 8; j++) {
                uint32_t k_pos = k_base + lg * 8u + (uint32_t)j;
                if (valid_q && k_pos < t_end && k_pos <= q_pos && k_pos >= q_win_start) {
                    float sc = st_frag[j] * qk_scale;
                    if (check_rel) {
                        uint32_t dist = q_pos - k_pos;
                        if (dist < n_extent) {
                            const float* rbp = rel_bias + (uint64_t)dist * n_rel;
                            float rb = 0.0f;
                            for (int r = 0; r < 16; r++) rb += rbp[r] * Rs_fa[(w * 16 + lw) * 16 + r];
                            sc += rb;
                        }
                    }
                    s[j] = sc;
                    if (sc > m_local) m_local = sc;
                } else {
                    s[j] = -1e30f;
                }
            }

            union { float f; int i; } mu;
            mu.f = m_local;
            mu.i = __builtin_amdgcn_permlanex16(mu.i, mu.i, 0x76543210, 0xfedcba98, 0, 0);
            float m_block = (mu.f > m_local) ? mu.f : m_local;
            float m_new = (m_block > m_i) ? m_block : m_i;
            float alpha = (l_i > 0.0f) ? __builtin_expf(m_i - m_new) : 0.0f;

            float l_local = 0.0f;
            half8 pt_frag;
            for (int j = 0; j < 8; j++) {
                float pv = (s[j] > -1e20f) ? __builtin_expf(s[j] - m_new) : 0.0f;
                l_local += pv;
                pt_frag[j] = (half)pv;
            }
            union { float f; int i; } lu;
            lu.f = l_local;
            lu.i = __builtin_amdgcn_permlanex16(lu.i, lu.i, 0x76543210, 0xfedcba98, 0, 0);
            l_i = l_i * alpha + (l_local + lu.f);
            m_i = m_new;

            for (int dt = 0; dt < 8; dt++) {
                for (int j = 0; j < 8; j++) o_frag[dt][j] *= alpha;
                half8 vt_frag;
                for (int j = 0; j < 8; j++) vt_frag[j] = Vs_fa[(lg * 8u + (uint32_t)j) * 136u + dt * 16u + lw];
                o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt_frag, pt_frag, o_frag[dt]);
            }
        }
        LDS_BARRIER();
    }

    if (valid_q) {
        uint64_t split_m_base = (uint64_t)m_idx * n_splits * n_head * out_stride;
        float* so = split_out + split_m_base + (uint64_t)(split_id * n_head + h) * out_stride;
        for (int dt = 0; dt < 8; dt++) {
            for (int j = 0; j < 8; j++) {
                so[dt * 16 + lg * 8 + j] = o_frag[dt][j];
            }
        }
        if (lg == 0u) {
            so[head_dim] = m_i;
            so[head_dim + 1] = l_i;
        }
    }
}

// ============================================================================
// P4.1: Fused Dequant-WMMA Prefill GEMMs (Zero Global d_w_f16 Roundtrip)
// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1)
// ============================================================================

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_f16_q4_k_wmma_prefill(const half* __restrict__ A,
                                const uint8_t* __restrict__ W,
                                float* __restrict__ C,
                                uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31u;
    uint32_t warp_m = (warp_id >> 1) * 32u;
    uint32_t warp_n = (warp_id & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t nb = K >> 8;
    uint64_t total_blocks = (uint64_t)N * nb;
    uint32_t load_r = tid >> 2;
    uint32_t load_c = (tid & 3u) * 8u;
    uint32_t w_row = tid >> 1;
    uint32_t w_half = tid & 1u;
    uint32_t lane_row = lane_id & 15u;
    uint32_t lane_hi = (lane_id >> 4) * 8u;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t row = col_base + w_row;
        float d = 0.0f, dmin = 0.0f;
        uint32_t sc_u0 = 0, sc_u1 = 0, sc_u2 = 0;
        const uint8_t* qp = 0;
        if (row < N) {
            uint64_t blk_id = (uint64_t)row * nb + b;
            qp = W + blk_id * 128u;
            const uint8_t* mp = W + total_blocks * 128u + blk_id * 16u;
            uint4 mv = *(const uint4*)mp;
            d = fp16_to_f32((uint16_t)(mv.x & 0xFFFFu));
            dmin = fp16_to_f32((uint16_t)(mv.x >> 16));
            sc_u0 = mv.y; sc_u1 = mv.z; sc_u2 = mv.w;
        }

        for (uint32_t ib = 0; ib < 8u; ib++) {
            uint32_t k = b * 256u + ib * 32u;
            half8 z = {0,0,0,0,0,0,0,0};
            for (uint32_t rp = 0; rp < 2u; rp++) {
                uint32_t lr = load_r + rp * 32u;
                if (row_base + lr < M) {
                    *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40u + load_c]) =
                        *(const half8*)(A + (uint64_t)(row_base + lr) * K + k + load_c);
                } else {
                    *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40u + load_c]) = z;
                }
            }
            if (row < N) {
                uint32_t sc, m_val;
                if (ib < 4u) {
                    sc = (sc_u0 >> (ib * 8u)) & 63u;
                    m_val = (sc_u1 >> (ib * 8u)) & 63u;
                } else {
                    uint32_t ib4 = ib - 4u;
                    uint32_t s8 = (sc_u2 >> (ib4 * 8u)) & 0xFFu;
                    uint32_t s0 = (sc_u0 >> (ib4 * 8u)) & 0xFFu;
                    uint32_t s1 = (sc_u1 >> (ib4 * 8u)) & 0xFFu;
                    sc = (s8 & 0xFu) | ((s0 >> 6) << 4);
                    m_val = (s8 >> 4) | ((s1 >> 6) << 4);
                }
                float ds = d * (float)sc;
                float dm = dmin * (float)m_val;
                uint32_t chunk = ib >> 1;
                uint32_t shift = (ib & 1u) * 4u;
                uint4 qv = *(const uint4*)(qp + chunk * 32u + w_half * 16u);
                const uint8_t* qb = (const uint8_t*)&qv;
                half8 h0, h1;
                for (int j = 0; j < 8; j++) {
                    h0[j] = (half)(ds * (float)((qb[j] >> shift) & 0xFu) - dm);
                    h1[j] = (half)(ds * (float)((qb[8 + j] >> shift) & 0xFu) - dm);
                }
                *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u]) = h0;
                *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u + 8u]) = h1;
            } else {
                *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u]) = z;
                *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u + 8u]) = z;
            }
            LDS_BARRIER();

            for (uint32_t ks = 0; ks < 32u; ks += 16u) {
                half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + lane_row) * 40u + ks + lane_hi]);
                half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + 16u + lane_row) * 40u + ks + lane_hi]);
                half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + lane_row) * 40u + ks + lane_hi]);
                half8 b1 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + 16u + lane_row) * 40u + ks + lane_hi]);
                acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
                acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
                acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
                acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
            }
            LDS_BARRIER();
        }
    }

    uint32_t c_col = lane_id & 15u;
    uint32_t c_row_off = (lane_id >> 4) * 8u;
    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16u < N) C[(uint64_t)r0 * N + c0 + 16u] = acc01[i];
        if (r0 + 16u < M && c0 < N) C[(uint64_t)(r0 + 16u) * N + c0] = acc10[i];
        if (r0 + 16u < M && c0 + 16u < N) C[(uint64_t)(r0 + 16u) * N + c0 + 16u] = acc11[i];
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_f16_q8_0_wmma_prefill(const half* __restrict__ A,
                                const block_q8_0* __restrict__ W,
                                float* __restrict__ C,
                                uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31u;
    uint32_t warp_m = (warp_id >> 1) * 32u;
    uint32_t warp_n = (warp_id & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t nb = K >> 5;
    uint32_t load_r = tid >> 2;
    uint32_t load_c = (tid & 3u) * 8u;
    uint32_t w_row = tid >> 1;
    uint32_t w_half = tid & 1u;
    uint32_t lane_row = lane_id & 15u;
    uint32_t lane_hi = (lane_id >> 4) * 8u;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t k = b * 32u;
        half8 z = {0,0,0,0,0,0,0,0};
        for (uint32_t rp = 0; rp < 2u; rp++) {
            uint32_t lr = load_r + rp * 32u;
            if (row_base + lr < M) {
                *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40u + load_c]) =
                    *(const half8*)(A + (uint64_t)(row_base + lr) * K + k + load_c);
            } else {
                *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40u + load_c]) = z;
            }
        }
        uint32_t row = col_base + w_row;
        if (row < N) {
            const block_q8_0* wb = W + (uint64_t)row * nb + b;
            float d = fp16_to_f32(wb->d);
            half8 h0, h1;
            for (int j = 0; j < 8; j++) {
                h0[j] = (half)(d * (float)wb->qs[w_half * 16u + (uint32_t)j]);
                h1[j] = (half)(d * (float)wb->qs[w_half * 16u + 8u + (uint32_t)j]);
            }
            *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u]) = h0;
            *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u + 8u]) = h1;
        } else {
            *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u]) = z;
            *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u + 8u]) = z;
        }
        LDS_BARRIER();

        for (uint32_t ks = 0; ks < 32u; ks += 16u) {
            half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + lane_row) * 40u + ks + lane_hi]);
            half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + 16u + lane_row) * 40u + ks + lane_hi]);
            half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + lane_row) * 40u + ks + lane_hi]);
            half8 b1 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + 16u + lane_row) * 40u + ks + lane_hi]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
        }
        LDS_BARRIER();
    }

    uint32_t c_col = lane_id & 15u;
    uint32_t c_row_off = (lane_id >> 4) * 8u;
    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16u < N) C[(uint64_t)r0 * N + c0 + 16u] = acc01[i];
        if (r0 + 16u < M && c0 < N) C[(uint64_t)(r0 + 16u) * N + c0] = acc10[i];
        if (r0 + 16u < M && c0 + 16u < N) C[(uint64_t)(r0 + 16u) * N + c0 + 16u] = acc11[i];
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_f16_q6_k_wmma_prefill(const half* __restrict__ A,
                                const uint8_t* __restrict__ W,
                                float* __restrict__ C,
                                uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31u;
    uint32_t warp_m = (warp_id >> 1) * 32u;
    uint32_t warp_n = (warp_id & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t nb = K >> 8;
    uint64_t total_blocks = (uint64_t)N * nb;
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 208u);
    uint32_t load_r = tid >> 2;
    uint32_t load_c = (tid & 3u) * 8u;
    uint32_t w_row = tid >> 1;
    uint32_t w_half = tid & 1u;
    uint32_t lane_row = lane_id & 15u;
    uint32_t lane_hi = (lane_id >> 4) * 8u;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t row = col_base + w_row;
        float d = 0.0f;
        const uint8_t* qp = 0;
        if (row < N) {
            uint64_t blk_id = (uint64_t)row * nb + b;
            qp = W + blk_id * 208u;
            d = fp16_to_f32(dp[blk_id]);
        }
        for (uint32_t n128 = 0; n128 < 256u; n128 += 128u) {
            const uint8_t* ql = qp + (n128 >> 1);
            const uint8_t* qh = qp + 128u + (n128 >> 2);
            const int8_t* sc_ptr = (const int8_t*)(qp + 192u + (n128 >> 4));
            for (uint32_t ib = 0; ib < 4u; ib++) {
                uint32_t k = b * 256u + n128 + ib * 32u;
                half8 z = {0,0,0,0,0,0,0,0};
                for (uint32_t rp = 0; rp < 2u; rp++) {
                    uint32_t lr = load_r + rp * 32u;
                    if (row_base + lr < M) {
                        *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40u + load_c]) =
                            *(const half8*)(A + (uint64_t)(row_base + lr) * K + k + load_c);
                    } else {
                        *(__attribute__((address_space(3))) half8*)(&As_w[lr * 40u + load_c]) = z;
                    }
                }
                if (row < N) {
                    uint32_t ql_off = (ib & 1u) * 32u + w_half * 16u;
                    uint32_t ql_shift = (ib >> 1) * 4u;
                    uint32_t qh_shift = ib * 2u;
                    float ds = d * (float)sc_ptr[ib * 2u + w_half];
                    half8 h0, h1;
                    for (int j = 0; j < 8; j++) {
                        uint8_t qlv0 = ql[ql_off + (uint32_t)j];
                        uint8_t qhv0 = qh[w_half * 16u + (uint32_t)j];
                        int8_t q0 = (int8_t)(((qlv0 >> ql_shift) & 0xFu) | (((qhv0 >> qh_shift) & 3u) << 4)) - 32;
                        h0[j] = (half)(ds * (float)q0);
                        uint8_t qlv1 = ql[ql_off + 8u + (uint32_t)j];
                        uint8_t qhv1 = qh[w_half * 16u + 8u + (uint32_t)j];
                        int8_t q1 = (int8_t)(((qlv1 >> ql_shift) & 0xFu) | (((qhv1 >> qh_shift) & 3u) << 4)) - 32;
                        h1[j] = (half)(ds * (float)q1);
                    }
                    *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u]) = h0;
                    *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u + 8u]) = h1;
                } else {
                    *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u]) = z;
                    *(__attribute__((address_space(3))) half8*)(&Bs_w[w_row * 40u + w_half * 16u + 8u]) = z;
                }
                LDS_BARRIER();

                for (uint32_t ks = 0; ks < 32u; ks += 16u) {
                    half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + lane_row) * 40u + ks + lane_hi]);
                    half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As_w[(warp_m + 16u + lane_row) * 40u + ks + lane_hi]);
                    half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + lane_row) * 40u + ks + lane_hi]);
                    half8 b1 = *(const __attribute__((address_space(3))) half8*)(&Bs_w[(warp_n + 16u + lane_row) * 40u + ks + lane_hi]);
                    acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
                    acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
                    acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
                    acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
                }
                LDS_BARRIER();
            }
        }
    }

    uint32_t c_col = lane_id & 15u;
    uint32_t c_row_off = (lane_id >> 4) * 8u;
    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16u < N) C[(uint64_t)r0 * N + c0 + 16u] = acc01[i];
        if (r0 + 16u < M && c0 < N) C[(uint64_t)(r0 + 16u) * N + c0] = acc10[i];
        if (r0 + 16u < M && c0 + 16u < N) C[(uint64_t)(r0 + 16u) * N + c0 + 16u] = acc11[i];
    }
}

// ============================================================================
// P4.3: 1x128 Block-Scaled Double-K (K=32) FP8 Prefill
// ============================================================================

static __attribute__((address_space(3), loader_uninitialized)) float lds_fp8_red[4];
static __attribute__((address_space(3), loader_uninitialized)) float lds_b_scale[64];

// Grid: (K / 128, M_pad, 1), Block: (128, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void f32_to_fp8_1x128_pad(const float* __restrict__ src,
                          uint8_t* __restrict__ dst,
                          float* __restrict__ scales_out,
                          uint32_t M, uint32_t M_pad, uint32_t K) {
    uint32_t blk = __builtin_amdgcn_workgroup_id_x();
    uint32_t r = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t n_blk = K >> 7;
    if (r >= M) {
        dst[(uint64_t)r * K + blk * 128u + tid] = 0u;
        if (tid == 0u) scales_out[(uint64_t)r * n_blk + blk] = 1.0f;
        return;
    }
    float v = src[(uint64_t)r * K + blk * 128u + tid];
    float av = v < 0.0f ? -v : v;
    float mx = wave32_max(av);
    if ((tid & 31u) == 0u) lds_fp8_red[tid >> 5] = mx;
    LDS_BARRIER();
    if (tid == 0u) {
        float m = lds_fp8_red[0];
        if (lds_fp8_red[1] > m) m = lds_fp8_red[1];
        if (lds_fp8_red[2] > m) m = lds_fp8_red[2];
        if (lds_fp8_red[3] > m) m = lds_fp8_red[3];
        float sc = (m > 1e-12f) ? (m / 448.0f) : 1.0f;
        lds_fp8_red[0] = sc;
        lds_fp8_red[1] = 1.0f / sc;
        scales_out[(uint64_t)r * n_blk + blk] = sc;
    }
    LDS_BARRIER();
    float scaled = v * lds_fp8_red[1];
    dst[(uint64_t)r * K + blk * 128u + tid] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(scaled, scaled, 0, 0) & 0xFFu);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_fp8_1x128_q4_k_wmma(const uint8_t* __restrict__ A,
                              const float* __restrict__ a_scales,
                              const uint8_t* __restrict__ W,
                              float* __restrict__ C,
                              uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31u;
    uint32_t warp_m = (warp_id >> 1) * 32u;
    uint32_t warp_n = (warp_id & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t nb = K >> 8;
    uint32_t n_blk128 = K >> 7;
    uint64_t total_blocks = (uint64_t)N * nb;
    uint32_t load_r = tid >> 1;
    uint32_t load_c = (tid & 1u) * 16u;
    uint32_t w_row = tid >> 1;
    uint32_t w_half = tid & 1u;
    uint32_t lane_row = lane_id & 15u;
    uint32_t lane_hi = (lane_id >> 4) * 8u;
    uint32_t c_col = lane_id & 15u;
    uint32_t c_row_off = (lane_id >> 4) * 8u;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t row = col_base + w_row;
        float d = 0.0f, dmin = 0.0f;
        uint32_t sc_u0 = 0, sc_u1 = 0, sc_u2 = 0;
        const uint8_t* qp = 0;
        if (row < N) {
            uint64_t blk_id = (uint64_t)row * nb + b;
            qp = W + blk_id * 128u;
            const uint8_t* mp = W + total_blocks * 128u + blk_id * 16u;
            uint4 mv = *(const uint4*)mp;
            d = fp16_to_f32((uint16_t)(mv.x & 0xFFFFu));
            dmin = fp16_to_f32((uint16_t)(mv.x >> 16));
            sc_u0 = mv.y; sc_u1 = mv.z; sc_u2 = mv.w;
        }

        for (uint32_t n128 = 0; n128 < 2u; n128++) {
            float max_w = 0.0f;
            if (row < N) {
                for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
                    uint32_t ib = n128 * 4u + ib_l;
                    uint32_t sc, m_val;
                    if (ib < 4u) {
                        sc = (sc_u0 >> (ib * 8u)) & 63u;
                        m_val = (sc_u1 >> (ib * 8u)) & 63u;
                    } else {
                        uint32_t s8 = (sc_u2 >> (ib_l * 8u)) & 0xFFu;
                        uint32_t s0 = (sc_u0 >> (ib_l * 8u)) & 0xFFu;
                        uint32_t s1 = (sc_u1 >> (ib_l * 8u)) & 0xFFu;
                        sc = (s8 & 0xFu) | ((s0 >> 6) << 4);
                        m_val = (s8 >> 4) | ((s1 >> 6) << 4);
                    }
                    float ds = d * (float)sc;
                    float dm = dmin * (float)m_val;
                    float w0 = dm < 0.0f ? -dm : dm;
                    float w15 = 15.0f * ds - dm;
                    if (w15 < 0.0f) w15 = -w15;
                    if (w0 > max_w) max_w = w0;
                    if (w15 > max_w) max_w = w15;
                }
            }
            float b_sc = (max_w > 1e-12f) ? (max_w / 448.0f) : 1.0f;
            float inv_b_sc = (max_w > 1e-12f) ? (448.0f / max_w) : 0.0f;
            if (w_half == 0u) lds_b_scale[w_row] = b_sc;

            float8 k_acc00 = {0,0,0,0,0,0,0,0};
            float8 k_acc01 = {0,0,0,0,0,0,0,0};
            float8 k_acc10 = {0,0,0,0,0,0,0,0};
            float8 k_acc11 = {0,0,0,0,0,0,0,0};

            for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
                uint32_t ib = n128 * 4u + ib_l;
                uint32_t k = b * 256u + ib * 32u;
                uint4 z = {0,0,0,0};
                if (row_base + load_r < M) {
                    *(__attribute__((address_space(3))) uint4*)(&As_fp8[load_r * 80u + load_c]) =
                        *(const uint4*)(A + (uint64_t)(row_base + load_r) * K + k + load_c);
                } else {
                    *(__attribute__((address_space(3))) uint4*)(&As_fp8[load_r * 80u + load_c]) = z;
                }
                if (row < N) {
                    uint32_t sc, m_val;
                    if (ib < 4u) {
                        sc = (sc_u0 >> (ib * 8u)) & 63u;
                        m_val = (sc_u1 >> (ib * 8u)) & 63u;
                    } else {
                        uint32_t s8 = (sc_u2 >> (ib_l * 8u)) & 0xFFu;
                        uint32_t s0 = (sc_u0 >> (ib_l * 8u)) & 0xFFu;
                        uint32_t s1 = (sc_u1 >> (ib_l * 8u)) & 0xFFu;
                        sc = (s8 & 0xFu) | ((s0 >> 6) << 4);
                        m_val = (s8 >> 4) | ((s1 >> 6) << 4);
                    }
                    float ds = (d * (float)sc) * inv_b_sc;
                    float dm = (dmin * (float)m_val) * inv_b_sc;
                    uint32_t chunk = ib >> 1;
                    uint32_t shift = (ib & 1u) * 4u;
                    uint4 qv = *(const uint4*)(qp + chunk * 32u + w_half * 16u);
                    const uint8_t* qb = (const uint8_t*)&qv;
                    uint4 pv;
                    pv.x = (uint32_t)cvt_pk_fp8_x4(ds * (float)((qb[0] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[1] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[2] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[3] >> shift) & 0xFu) - dm);
                    pv.y = (uint32_t)cvt_pk_fp8_x4(ds * (float)((qb[4] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[5] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[6] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[7] >> shift) & 0xFu) - dm);
                    pv.z = (uint32_t)cvt_pk_fp8_x4(ds * (float)((qb[8] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[9] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[10] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[11] >> shift) & 0xFu) - dm);
                    pv.w = (uint32_t)cvt_pk_fp8_x4(ds * (float)((qb[12] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[13] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[14] >> shift) & 0xFu) - dm,
                                                    ds * (float)((qb[15] >> shift) & 0xFu) - dm);
                    *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[w_row * 80u + w_half * 16u]) = pv;
                } else {
                    *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[w_row * 80u + w_half * 16u]) = z;
                }
                LDS_BARRIER();

                for (uint32_t ks = 0; ks < 32u; ks += 16u) {
                    int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + lane_row) * 80u + ks + lane_hi]);
                    int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + 16u + lane_row) * 80u + ks + lane_hi]);
                    int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + lane_row) * 80u + ks + lane_hi]);
                    int2 b1 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + 16u + lane_row) * 80u + ks + lane_hi]);
                    k_acc00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, k_acc00);
                    k_acc01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, k_acc01);
                    k_acc10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, k_acc10);
                    k_acc11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, k_acc11);
                }
                LDS_BARRIER();
            }

            uint32_t kb = b * 2u + n128;
            float bs0 = lds_b_scale[warp_n + c_col];
            float bs1 = lds_b_scale[warp_n + 16u + c_col];
            for (int i = 0; i < 8; i++) {
                uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
                float as0 = (r0 < M) ? a_scales[(uint64_t)r0 * n_blk128 + kb] : 0.0f;
                float as1 = (r0 + 16u < M) ? a_scales[(uint64_t)(r0 + 16u) * n_blk128 + kb] : 0.0f;
                acc00[i] += k_acc00[i] * (as0 * bs0);
                acc01[i] += k_acc01[i] * (as0 * bs1);
                acc10[i] += k_acc10[i] * (as1 * bs0);
                acc11[i] += k_acc11[i] * (as1 * bs1);
            }
        }
    }

    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16u < N) C[(uint64_t)r0 * N + c0 + 16u] = acc01[i];
        if (r0 + 16u < M && c0 < N) C[(uint64_t)(r0 + 16u) * N + c0] = acc10[i];
        if (r0 + 16u < M && c0 + 16u < N) C[(uint64_t)(r0 + 16u) * N + c0 + 16u] = acc11[i];
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_fp8_1x128_q8_0_wmma(const uint8_t* __restrict__ A,
                              const float* __restrict__ a_scales,
                              const block_q8_0* __restrict__ W,
                              float* __restrict__ C,
                              uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31u;
    uint32_t warp_m = (warp_id >> 1) * 32u;
    uint32_t warp_n = (warp_id & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t nb = K >> 5;
    uint32_t n_blk128 = K >> 7;
    uint32_t load_r = tid >> 1;
    uint32_t load_c = (tid & 1u) * 16u;
    uint32_t w_row = tid >> 1;
    uint32_t w_half = tid & 1u;
    uint32_t lane_row = lane_id & 15u;
    uint32_t lane_hi = (lane_id >> 4) * 8u;
    uint32_t c_col = lane_id & 15u;
    uint32_t c_row_off = (lane_id >> 4) * 8u;

    for (uint32_t kb = 0; kb < n_blk128; kb++) {
        uint32_t row = col_base + w_row;
        float max_d = 0.0f;
        if (row < N) {
            const block_q8_0* wb_base = W + (uint64_t)row * nb + kb * 4u;
            for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
                float d = fp16_to_f32(wb_base[ib_l].d);
                if (d < 0.0f) d = -d;
                if (d > max_d) max_d = d;
            }
        }
        float max_w = 128.0f * max_d;
        float b_sc = (max_w > 1e-12f) ? (max_w / 448.0f) : 1.0f;
        float inv_b_sc = (max_w > 1e-12f) ? (448.0f / max_w) : 0.0f;
        if (w_half == 0u) lds_b_scale[w_row] = b_sc;

        float8 k_acc00 = {0,0,0,0,0,0,0,0};
        float8 k_acc01 = {0,0,0,0,0,0,0,0};
        float8 k_acc10 = {0,0,0,0,0,0,0,0};
        float8 k_acc11 = {0,0,0,0,0,0,0,0};

        for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
            uint32_t b = kb * 4u + ib_l;
            uint32_t k = b * 32u;
            uint4 z = {0,0,0,0};
            if (row_base + load_r < M) {
                *(__attribute__((address_space(3))) uint4*)(&As_fp8[load_r * 80u + load_c]) =
                    *(const uint4*)(A + (uint64_t)(row_base + load_r) * K + k + load_c);
            } else {
                *(__attribute__((address_space(3))) uint4*)(&As_fp8[load_r * 80u + load_c]) = z;
            }
            if (row < N) {
                const block_q8_0* wb = W + (uint64_t)row * nb + b;
                float ds = fp16_to_f32(wb->d) * inv_b_sc;
                const int8_t* qp = wb->qs + w_half * 16u;
                uint4 pv;
                pv.x = (uint32_t)cvt_pk_fp8_x4(ds * (float)qp[0], ds * (float)qp[1], ds * (float)qp[2], ds * (float)qp[3]);
                pv.y = (uint32_t)cvt_pk_fp8_x4(ds * (float)qp[4], ds * (float)qp[5], ds * (float)qp[6], ds * (float)qp[7]);
                pv.z = (uint32_t)cvt_pk_fp8_x4(ds * (float)qp[8], ds * (float)qp[9], ds * (float)qp[10], ds * (float)qp[11]);
                pv.w = (uint32_t)cvt_pk_fp8_x4(ds * (float)qp[12], ds * (float)qp[13], ds * (float)qp[14], ds * (float)qp[15]);
                *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[w_row * 80u + w_half * 16u]) = pv;
            } else {
                *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[w_row * 80u + w_half * 16u]) = z;
            }
            LDS_BARRIER();

            for (uint32_t ks = 0; ks < 32u; ks += 16u) {
                int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + lane_row) * 80u + ks + lane_hi]);
                int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + 16u + lane_row) * 80u + ks + lane_hi]);
                int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + lane_row) * 80u + ks + lane_hi]);
                int2 b1 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + 16u + lane_row) * 80u + ks + lane_hi]);
                k_acc00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, k_acc00);
                k_acc01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, k_acc01);
                k_acc10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, k_acc10);
                k_acc11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, k_acc11);
            }
            LDS_BARRIER();
        }

        float bs0 = lds_b_scale[warp_n + c_col];
        float bs1 = lds_b_scale[warp_n + 16u + c_col];
        for (int i = 0; i < 8; i++) {
            uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
            float as0 = (r0 < M) ? a_scales[(uint64_t)r0 * n_blk128 + kb] : 0.0f;
            float as1 = (r0 + 16u < M) ? a_scales[(uint64_t)(r0 + 16u) * n_blk128 + kb] : 0.0f;
            acc00[i] += k_acc00[i] * (as0 * bs0);
            acc01[i] += k_acc01[i] * (as0 * bs1);
            acc10[i] += k_acc10[i] * (as1 * bs0);
            acc11[i] += k_acc11[i] * (as1 * bs1);
        }
    }

    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16u < N) C[(uint64_t)r0 * N + c0 + 16u] = acc01[i];
        if (r0 + 16u < M && c0 < N) C[(uint64_t)(r0 + 16u) * N + c0] = acc10[i];
        if (r0 + 16u < M && c0 + 16u < N) C[(uint64_t)(r0 + 16u) * N + c0 + 16u] = acc11[i];
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_fp8_1x128_q6_k_wmma(const uint8_t* __restrict__ A,
                              const float* __restrict__ a_scales,
                              const uint8_t* __restrict__ W,
                              float* __restrict__ C,
                              uint32_t M, uint32_t N, uint32_t K) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t col_base = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31u;
    uint32_t warp_m = (warp_id >> 1) * 32u;
    uint32_t warp_n = (warp_id & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    uint32_t nb = K >> 8;
    uint32_t n_blk128 = K >> 7;
    uint64_t total_blocks = (uint64_t)N * nb;
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 208u);
    uint32_t load_r = tid >> 1;
    uint32_t load_c = (tid & 1u) * 16u;
    uint32_t w_row = tid >> 1;
    uint32_t w_half = tid & 1u;
    uint32_t lane_row = lane_id & 15u;
    uint32_t lane_hi = (lane_id >> 4) * 8u;
    uint32_t c_col = lane_id & 15u;
    uint32_t c_row_off = (lane_id >> 4) * 8u;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t row = col_base + w_row;
        float d = 0.0f;
        const uint8_t* qp = 0;
        if (row < N) {
            uint64_t blk_id = (uint64_t)row * nb + b;
            qp = W + blk_id * 208u;
            d = fp16_to_f32(dp[blk_id]);
        }
        for (uint32_t n128 = 0; n128 < 2u; n128++) {
            const uint8_t* ql = qp + n128 * 64u;
            const uint8_t* qh = qp + 128u + n128 * 32u;
            const int8_t* sc_ptr = (const int8_t*)(qp + 192u + n128 * 8u);
            float max_ds = 0.0f;
            if (row < N) {
                for (int s = 0; s < 8; s++) {
                    float ds = d * (float)sc_ptr[s];
                    if (ds < 0.0f) ds = -ds;
                    if (ds > max_ds) max_ds = ds;
                }
            }
            float max_w = 32.0f * max_ds;
            float b_sc = (max_w > 1e-12f) ? (max_w / 448.0f) : 1.0f;
            float inv_b_sc = (max_w > 1e-12f) ? (448.0f / max_w) : 0.0f;
            if (w_half == 0u) lds_b_scale[w_row] = b_sc;

            float8 k_acc00 = {0,0,0,0,0,0,0,0};
            float8 k_acc01 = {0,0,0,0,0,0,0,0};
            float8 k_acc10 = {0,0,0,0,0,0,0,0};
            float8 k_acc11 = {0,0,0,0,0,0,0,0};

            for (uint32_t ib = 0; ib < 4u; ib++) {
                uint32_t k = b * 256u + n128 * 128u + ib * 32u;
                uint4 z = {0,0,0,0};
                if (row_base + load_r < M) {
                    *(__attribute__((address_space(3))) uint4*)(&As_fp8[load_r * 80u + load_c]) =
                        *(const uint4*)(A + (uint64_t)(row_base + load_r) * K + k + load_c);
                } else {
                    *(__attribute__((address_space(3))) uint4*)(&As_fp8[load_r * 80u + load_c]) = z;
                }
                if (row < N) {
                    uint32_t ql_off = (ib & 1u) * 32u + w_half * 16u;
                    uint32_t ql_shift = (ib >> 1) * 4u;
                    uint32_t qh_shift = ib * 2u;
                    float ds = (d * (float)sc_ptr[ib * 2u + w_half]) * inv_b_sc;
                    float fv[16];
                    for (int j = 0; j < 16; j++) {
                        uint8_t qlv = ql[ql_off + (uint32_t)j];
                        uint8_t qhv = qh[w_half * 16u + (uint32_t)j];
                        int8_t q = (int8_t)(((qlv >> ql_shift) & 0xFu) | (((qhv >> qh_shift) & 3u) << 4)) - 32;
                        fv[j] = ds * (float)q;
                    }
                    uint4 pv;
                    pv.x = (uint32_t)cvt_pk_fp8_x4(fv[0], fv[1], fv[2], fv[3]);
                    pv.y = (uint32_t)cvt_pk_fp8_x4(fv[4], fv[5], fv[6], fv[7]);
                    pv.z = (uint32_t)cvt_pk_fp8_x4(fv[8], fv[9], fv[10], fv[11]);
                    pv.w = (uint32_t)cvt_pk_fp8_x4(fv[12], fv[13], fv[14], fv[15]);
                    *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[w_row * 80u + w_half * 16u]) = pv;
                } else {
                    *(__attribute__((address_space(3))) uint4*)(&Bs_fp8[w_row * 80u + w_half * 16u]) = z;
                }
                LDS_BARRIER();

                for (uint32_t ks = 0; ks < 32u; ks += 16u) {
                    int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + lane_row) * 80u + ks + lane_hi]);
                    int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_fp8[(warp_m + 16u + lane_row) * 80u + ks + lane_hi]);
                    int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + lane_row) * 80u + ks + lane_hi]);
                    int2 b1 = *(const __attribute__((address_space(3))) int2*)(&Bs_fp8[(warp_n + 16u + lane_row) * 80u + ks + lane_hi]);
                    k_acc00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, k_acc00);
                    k_acc01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, k_acc01);
                    k_acc10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, k_acc10);
                    k_acc11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, k_acc11);
                }
                LDS_BARRIER();
            }

            uint32_t kb = b * 2u + n128;
            float bs0 = lds_b_scale[warp_n + c_col];
            float bs1 = lds_b_scale[warp_n + 16u + c_col];
            for (int i = 0; i < 8; i++) {
                uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
                float as0 = (r0 < M) ? a_scales[(uint64_t)r0 * n_blk128 + kb] : 0.0f;
                float as1 = (r0 + 16u < M) ? a_scales[(uint64_t)(r0 + 16u) * n_blk128 + kb] : 0.0f;
                acc00[i] += k_acc00[i] * (as0 * bs0);
                acc01[i] += k_acc01[i] * (as0 * bs1);
                acc10[i] += k_acc10[i] * (as1 * bs0);
                acc11[i] += k_acc11[i] * (as1 * bs1);
            }
        }
    }

    for (int i = 0; i < 8; i++) {
        uint32_t r0 = row_base + warp_m + c_row_off + (uint32_t)i;
        uint32_t c0 = col_base + warp_n + c_col;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[i];
        if (r0 < M && c0 + 16u < N) C[(uint64_t)r0 * N + c0 + 16u] = acc01[i];
        if (r0 + 16u < M && c0 < N) C[(uint64_t)(r0 + 16u) * N + c0] = acc10[i];
        if (r0 + 16u < M && c0 + 16u < N) C[(uint64_t)(r0 + 16u) * N + c0 + 16u] = acc11[i];
    }
}

static __attribute__((address_space(3), loader_uninitialized)) uint8_t As_moe64_fp8[64 * 80];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_1x128_iq3_s(const uint8_t* __restrict__ W,
                                 const uint8_t* __restrict__ x_fp8,
                                 const float* __restrict__ a_scales,
                                 const uint32_t* __restrict__ exp_counts,
                                 const uint32_t* __restrict__ exp_offsets,
                                 const uint32_t* __restrict__ pair_tok,
                                 const uint32_t* __restrict__ pair_slot,
                                 float* __restrict__ y_all,
                                 uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    for (uint32_t i = tid; i < 512; i += 128) lds_iq3_grid[i] = iq3s_grid[i];

    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint32_t n_blk128 = in_dim >> 7;
    uint64_t m_plane_off = ((uint64_t)128 * out_dim * nb) * 96;

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 1; // 0..63
    uint32_t k_load = (tid & 1) * 16; // 0 or 16

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b++) {
            float d = 0.0f;
            uint32_t qh0 = 0, qh1 = 0, sc32 = 0;
            const uint8_t* qp = 0;
            if (valid_row) {
                uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + b;
                qp = W + blk_idx * 96;
                const uint8_t* mp = W + m_plane_off + blk_idx * 14;
                uint16_t d_u16;
                __builtin_memcpy(&d_u16, mp, 2);
                d = fp16_to_f32(d_u16);
                __builtin_memcpy(&qh0, mp + 2, 4);
                __builtin_memcpy(&qh1, mp + 6, 4);
                __builtin_memcpy(&sc32, mp + 10, 4);
            }
            for (uint32_t n128 = 0; n128 < 2u; n128++) {
                float max_db = 0.0f;
                if (valid_row) {
                    for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
                        uint32_t ib = n128 * 4u + ib_l;
                        uint32_t sc_byte = (sc32 >> ((ib >> 1) * 8u)) & 0xFFu;
                        float db = d * (float)(1u + 2u * ((ib & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
                        if (db < 0.0f) db = -db;
                        if (db > max_db) max_db = db;
                    }
                }
                float max_w = 64.0f * max_db;
                float b_sc = (max_w > 1e-12f) ? (max_w / 448.0f) : 1.0f;
                float inv_b_sc = (max_w > 1e-12f) ? (448.0f / max_w) : 0.0f;
                if (h_load == 0u) lds_b_scale[r_load] = b_sc;

                float8 k_acc0 = {0,0,0,0,0,0,0,0};
                float8 k_acc1 = {0,0,0,0,0,0,0,0};
                float8 k_acc2 = {0,0,0,0,0,0,0,0};
                float8 k_acc3 = {0,0,0,0,0,0,0,0};

                for (uint32_t ib32 = 0; ib32 < 4u; ib32 += 2u) {
                    for (uint32_t bk = 0; bk < 2u; bk++) {
                        uint32_t ib = n128 * 4u + ib32 + bk;
                        uint32_t k_off = bk * 32u;
                        uint32_t s_off = ((b << 3) + ib) << 5;
                        uint4 z = {0,0,0,0};
                        if (t_load < n_tile) {
                            *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) =
                                *(const uint4*)(x_fp8 + (uint64_t)lds_moe_toks[t_load] * in_dim + s_off + k_load);
                        } else {
                            *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) = z;
                        }
                        if (valid_row) {
                            uint32_t sc_byte = (sc32 >> ((ib >> 1) * 8u)) & 0xFFu;
                            float db = (d * (float)(1u + 2u * ((ib & 1u) ? (sc_byte >> 4) : (sc_byte & 0xFu)))) * inv_b_sc;
                            uint32_t qh = ((ib < 4u ? qh0 : qh1) >> ((ib & 3u) * 8u)) & 0xFFu;
                            const uint8_t* qs = qp + ib * 8u;
                            const uint8_t* signs = qp + 64u + ib * 4u;
                            for (int ll = 0; ll < 2; ll++) {
                                int l = (int)h_load * 2 + ll;
                                uint32_t g1 = lds_iq3_grid[qs[2*l+0] | (((uint32_t)qh << (8 - 2*l)) & 256u)];
                                uint32_t g2 = lds_iq3_grid[qs[2*l+1] | (((uint32_t)qh << (7 - 2*l)) & 256u)];
                                uint8_t sg = signs[l];
                                int2 pv = cvt_pk_fp8_x8(
                                    db * (float)((g1 >>  0) & 0xFFu) * ((sg &   1u) ? -1.0f : 1.0f),
                                    db * (float)((g1 >>  8) & 0xFFu) * ((sg &   2u) ? -1.0f : 1.0f),
                                    db * (float)((g1 >> 16) & 0xFFu) * ((sg &   4u) ? -1.0f : 1.0f),
                                    db * (float)((g1 >> 24) & 0xFFu) * ((sg &   8u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >>  0) & 0xFFu) * ((sg &  16u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >>  8) & 0xFFu) * ((sg &  32u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >> 16) & 0xFFu) * ((sg &  64u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >> 24) & 0xFFu) * ((sg & 128u) ? -1.0f : 1.0f)
                                );
                                *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u + (uint32_t)ll * 8u]) = pv;
                            }
                        } else {
                            *(__attribute__((address_space(3))) uint4*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u]) = z;
                        }
                    }
                    LDS_BARRIER();

                    uint32_t warp_r = warp_id * 16u;
                    for (uint32_t ks = 0; ks < 64u; ks += 16u) {
                        int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80u + ks + lane_hi]);
                        int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[lane_row * 80u + ks + lane_hi]);
                        k_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, k_acc0);
                        if (n_tile > 16u) {
                            int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(16u + lane_row) * 80u + ks + lane_hi]);
                            k_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, k_acc1);
                        }
                        if (n_tile > 32u) {
                            int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(32u + lane_row) * 80u + ks + lane_hi]);
                            k_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, k_acc2);
                        }
                        if (n_tile > 48u) {
                            int2 a3 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(48u + lane_row) * 80u + ks + lane_hi]);
                            k_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b0, k_acc3);
                        }
                    }
                    LDS_BARRIER();
                }

                uint32_t kb = b * 2u + n128;
                float bs = lds_b_scale[warp_id * 16u + lane_row];
                for (int j = 0; j < 8; j++) {
                    uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                    if (t < n_tile) acc0[j] += k_acc0[j] * (a_scales[(uint64_t)lds_moe_toks[t] * n_blk128 + kb] * bs);
                    if (t + 16u < n_tile) acc1[j] += k_acc1[j] * (a_scales[(uint64_t)lds_moe_toks[t + 16u] * n_blk128 + kb] * bs);
                    if (t + 32u < n_tile) acc2[j] += k_acc2[j] * (a_scales[(uint64_t)lds_moe_toks[t + 32u] * n_blk128 + kb] * bs);
                    if (t + 48u < n_tile) acc3[j] += k_acc3[j] * (a_scales[(uint64_t)lds_moe_toks[t + 48u] * n_blk128 + kb] * bs);
                }
            }
        }

        uint32_t c_row = row_base + warp_id * 16u + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8u + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16u] * 8u + lds_moe_slots[t + 16u]) * out_dim + c_row] = acc1[j];
                if (t + 32u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 32u] * 8u + lds_moe_slots[t + 32u]) * out_dim + c_row] = acc2[j];
                if (t + 48u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 48u] * 8u + lds_moe_slots[t + 48u]) * out_dim + c_row] = acc3[j];
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_1x128_iq3_xxs(const uint8_t* __restrict__ W,
                                   const uint8_t* __restrict__ x_fp8,
                                   const float* __restrict__ a_scales,
                                   const uint32_t* __restrict__ exp_counts,
                                   const uint32_t* __restrict__ exp_offsets,
                                   const uint32_t* __restrict__ pair_tok,
                                   const uint32_t* __restrict__ pair_slot,
                                   float* __restrict__ y_all,
                                   uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    for (uint32_t i = tid; i < 256; i += 128) lds_iq3_grid[i] = iq3xxs_grid[i];

    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 8;
    uint32_t n_blk128 = in_dim >> 7;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 96);

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 1;
    uint32_t k_load = (tid & 1) * 16;

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t b = 0; b < nb; b++) {
            float d = 0.0f;
            const uint8_t* qp = 0;
            if (valid_row) {
                uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + b;
                d = fp16_to_f32(d_base[blk_idx]);
                qp = W + blk_idx * 96;
            }
            for (uint32_t n128 = 0; n128 < 2u; n128++) {
                float max_db = 0.0f;
                if (valid_row) {
                    for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
                        uint32_t ib = n128 * 4u + ib_l;
                        uint32_t aux32;
                        __builtin_memcpy(&aux32, qp + 64u + ib * 4u, 4);
                        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                        if (db < 0.0f) db = -db;
                        if (db > max_db) max_db = db;
                    }
                }
                float max_w = 64.0f * max_db;
                float b_sc = (max_w > 1e-12f) ? (max_w / 448.0f) : 1.0f;
                float inv_b_sc = (max_w > 1e-12f) ? (448.0f / max_w) : 0.0f;
                if (h_load == 0u) lds_b_scale[r_load] = b_sc;

                float8 k_acc0 = {0,0,0,0,0,0,0,0};
                float8 k_acc1 = {0,0,0,0,0,0,0,0};
                float8 k_acc2 = {0,0,0,0,0,0,0,0};
                float8 k_acc3 = {0,0,0,0,0,0,0,0};

                for (uint32_t ib32 = 0; ib32 < 4u; ib32 += 2u) {
                    for (uint32_t bk = 0; bk < 2u; bk++) {
                        uint32_t ib = n128 * 4u + ib32 + bk;
                        uint32_t k_off = bk * 32u;
                        uint32_t s_off = ((b << 3) + ib) << 5;
                        uint4 z = {0,0,0,0};
                        if (t_load < n_tile) {
                            *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) =
                                *(const uint4*)(x_fp8 + (uint64_t)lds_moe_toks[t_load] * in_dim + s_off + k_load);
                        } else {
                            *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) = z;
                        }
                        if (valid_row) {
                            const uint8_t* qs = qp + ib * 8u;
                            uint32_t aux32;
                            __builtin_memcpy(&aux32, qp + 64u + ib * 4u, 4);
                            float db = (d * (0.5f + (float)(aux32 >> 28)) * 0.5f) * inv_b_sc;
                            for (int ll = 0; ll < 2; ll++) {
                                int l = (int)h_load * 2 + ll;
                                uint8_t sg = ksigns_iq2xs[(aux32 >> (7*l)) & 127u];
                                uint32_t g1 = lds_iq3_grid[qs[2*l+0]];
                                uint32_t g2 = lds_iq3_grid[qs[2*l+1]];
                                int2 pv = cvt_pk_fp8_x8(
                                    db * (float)((g1 >>  0) & 0xFFu) * ((sg &   1u) ? -1.0f : 1.0f),
                                    db * (float)((g1 >>  8) & 0xFFu) * ((sg &   2u) ? -1.0f : 1.0f),
                                    db * (float)((g1 >> 16) & 0xFFu) * ((sg &   4u) ? -1.0f : 1.0f),
                                    db * (float)((g1 >> 24) & 0xFFu) * ((sg &   8u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >>  0) & 0xFFu) * ((sg &  16u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >>  8) & 0xFFu) * ((sg &  32u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >> 16) & 0xFFu) * ((sg &  64u) ? -1.0f : 1.0f),
                                    db * (float)((g2 >> 24) & 0xFFu) * ((sg & 128u) ? -1.0f : 1.0f)
                                );
                                *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u + (uint32_t)ll * 8u]) = pv;
                            }
                        } else {
                            *(__attribute__((address_space(3))) uint4*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u]) = z;
                        }
                    }
                    LDS_BARRIER();

                    uint32_t warp_r = warp_id * 16u;
                    for (uint32_t ks = 0; ks < 64u; ks += 16u) {
                        int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80u + ks + lane_hi]);
                        int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[lane_row * 80u + ks + lane_hi]);
                        k_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, k_acc0);
                        if (n_tile > 16u) {
                            int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(16u + lane_row) * 80u + ks + lane_hi]);
                            k_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, k_acc1);
                        }
                        if (n_tile > 32u) {
                            int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(32u + lane_row) * 80u + ks + lane_hi]);
                            k_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, k_acc2);
                        }
                        if (n_tile > 48u) {
                            int2 a3 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(48u + lane_row) * 80u + ks + lane_hi]);
                            k_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b0, k_acc3);
                        }
                    }
                    LDS_BARRIER();
                }

                uint32_t kb = b * 2u + n128;
                float bs = lds_b_scale[warp_id * 16u + lane_row];
                for (int j = 0; j < 8; j++) {
                    uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                    if (t < n_tile) acc0[j] += k_acc0[j] * (a_scales[(uint64_t)lds_moe_toks[t] * n_blk128 + kb] * bs);
                    if (t + 16u < n_tile) acc1[j] += k_acc1[j] * (a_scales[(uint64_t)lds_moe_toks[t + 16u] * n_blk128 + kb] * bs);
                    if (t + 32u < n_tile) acc2[j] += k_acc2[j] * (a_scales[(uint64_t)lds_moe_toks[t + 32u] * n_blk128 + kb] * bs);
                    if (t + 48u < n_tile) acc3[j] += k_acc3[j] * (a_scales[(uint64_t)lds_moe_toks[t + 48u] * n_blk128 + kb] * bs);
                }
            }
        }

        uint32_t c_row = row_base + warp_id * 16u + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8u + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16u] * 8u + lds_moe_slots[t + 16u]) * out_dim + c_row] = acc1[j];
                if (t + 32u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 32u] * 8u + lds_moe_slots[t + 32u]) * out_dim + c_row] = acc2[j];
                if (t + 48u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 48u] * 8u + lds_moe_slots[t + 48u]) * out_dim + c_row] = acc3[j];
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_1x128_q5_0(const uint8_t* __restrict__ W,
                                const uint8_t* __restrict__ x_fp8,
                                const float* __restrict__ a_scales,
                                const uint32_t* __restrict__ exp_counts,
                                const uint32_t* __restrict__ exp_offsets,
                                const uint32_t* __restrict__ pair_tok,
                                const uint32_t* __restrict__ pair_slot,
                                float* __restrict__ y_all,
                                uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint32_t n_blk128 = in_dim >> 7;
    uint64_t m_plane_off = ((uint64_t)128 * out_dim * nb) * 16;

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 1;
    uint32_t k_load = (tid & 1) * 16;

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t kb = 0; kb < n_blk128; kb++) {
            float max_d = 0.0f;
            if (valid_row) {
                for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
                    uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + kb * 4u + ib_l;
                    uint16_t d_u16;
                    __builtin_memcpy(&d_u16, W + m_plane_off + blk_idx * 6u, 2);
                    float d = fp16_to_f32(d_u16);
                    if (d < 0.0f) d = -d;
                    if (d > max_d) max_d = d;
                }
            }
            float max_w = 16.0f * max_d;
            float b_sc = (max_w > 1e-12f) ? (max_w / 448.0f) : 1.0f;
            float inv_b_sc = (max_w > 1e-12f) ? (448.0f / max_w) : 0.0f;
            if (h_load == 0u) lds_b_scale[r_load] = b_sc;

            float8 k_acc0 = {0,0,0,0,0,0,0,0};
            float8 k_acc1 = {0,0,0,0,0,0,0,0};
            float8 k_acc2 = {0,0,0,0,0,0,0,0};
            float8 k_acc3 = {0,0,0,0,0,0,0,0};

            for (uint32_t b2 = 0; b2 < 4u; b2 += 2u) {
                for (uint32_t bk = 0; bk < 2u; bk++) {
                    uint32_t bb = kb * 4u + b2 + bk;
                    uint32_t k_off = bk * 32u;
                    uint4 z = {0,0,0,0};
                    if (t_load < n_tile) {
                        *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) =
                            *(const uint4*)(x_fp8 + ((uint64_t)lds_moe_toks[t_load] * 8u + lds_moe_slots[t_load]) * in_dim + (bb << 5) + k_load);
                    } else {
                        *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) = z;
                    }
                    if (valid_row) {
                        uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + bb;
                        const uint8_t* mp = W + m_plane_off + blk_idx * 6u;
                        uint16_t d_u16;
                        __builtin_memcpy(&d_u16, mp, 2);
                        float d = fp16_to_f32(d_u16) * inv_b_sc;
                        uint32_t qh;
                        __builtin_memcpy(&qh, mp + 2, 4);
                        uint4 qw4 = *(const uint4*)(W + blk_idx * 16u);
                        uint32_t qwa[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
                        uint32_t shift_n = h_load * 4u;
                        uint32_t shift_h = h_load * 16u;
                        for (int h = 0; h < 2; h++) {
                            uint32_t q0 = qwa[h * 2 + 0];
                            uint32_t q1 = qwa[h * 2 + 1];
                            uint32_t sh = shift_h + (uint32_t)h * 8u;
                            int2 pv = cvt_pk_fp8_x8(
                                d * (float)((int)(((q0 >> ( 0u + shift_n)) & 0xFu) | (((qh >> (sh + 0u)) & 1u) << 4)) - 16),
                                d * (float)((int)(((q0 >> ( 8u + shift_n)) & 0xFu) | (((qh >> (sh + 1u)) & 1u) << 4)) - 16),
                                d * (float)((int)(((q0 >> (16u + shift_n)) & 0xFu) | (((qh >> (sh + 2u)) & 1u) << 4)) - 16),
                                d * (float)((int)(((q0 >> (24u + shift_n)) & 0xFu) | (((qh >> (sh + 3u)) & 1u) << 4)) - 16),
                                d * (float)((int)(((q1 >> ( 0u + shift_n)) & 0xFu) | (((qh >> (sh + 4u)) & 1u) << 4)) - 16),
                                d * (float)((int)(((q1 >> ( 8u + shift_n)) & 0xFu) | (((qh >> (sh + 5u)) & 1u) << 4)) - 16),
                                d * (float)((int)(((q1 >> (16u + shift_n)) & 0xFu) | (((qh >> (sh + 6u)) & 1u) << 4)) - 16),
                                d * (float)((int)(((q1 >> (24u + shift_n)) & 0xFu) | (((qh >> (sh + 7u)) & 1u) << 4)) - 16)
                            );
                            *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u + (uint32_t)h * 8u]) = pv;
                        }
                    } else {
                        *(__attribute__((address_space(3))) uint4*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u]) = z;
                    }
                }
                LDS_BARRIER();

                uint32_t warp_r = warp_id * 16u;
                for (uint32_t ks = 0; ks < 64u; ks += 16u) {
                    int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80u + ks + lane_hi]);
                    int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[lane_row * 80u + ks + lane_hi]);
                    k_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, k_acc0);
                    if (n_tile > 16u) {
                        int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(16u + lane_row) * 80u + ks + lane_hi]);
                        k_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, k_acc1);
                    }
                    if (n_tile > 32u) {
                        int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(32u + lane_row) * 80u + ks + lane_hi]);
                        k_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, k_acc2);
                    }
                    if (n_tile > 48u) {
                        int2 a3 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(48u + lane_row) * 80u + ks + lane_hi]);
                        k_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b0, k_acc3);
                    }
                }
                LDS_BARRIER();
            }

            float bs = lds_b_scale[warp_id * 16u + lane_row];
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                if (t < n_tile) acc0[j] += k_acc0[j] * (a_scales[((uint64_t)lds_moe_toks[t] * 8u + lds_moe_slots[t]) * n_blk128 + kb] * bs);
                if (t + 16u < n_tile) acc1[j] += k_acc1[j] * (a_scales[((uint64_t)lds_moe_toks[t + 16u] * 8u + lds_moe_slots[t + 16u]) * n_blk128 + kb] * bs);
                if (t + 32u < n_tile) acc2[j] += k_acc2[j] * (a_scales[((uint64_t)lds_moe_toks[t + 32u] * 8u + lds_moe_slots[t + 32u]) * n_blk128 + kb] * bs);
                if (t + 48u < n_tile) acc3[j] += k_acc3[j] * (a_scales[((uint64_t)lds_moe_toks[t + 48u] * 8u + lds_moe_slots[t + 48u]) * n_blk128 + kb] * bs);
            }
        }

        uint32_t c_row = row_base + warp_id * 16u + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8u + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16u] * 8u + lds_moe_slots[t + 16u]) * out_dim + c_row] = acc1[j];
                if (t + 32u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 32u] * 8u + lds_moe_slots[t + 32u]) * out_dim + c_row] = acc2[j];
                if (t + 48u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 48u] * 8u + lds_moe_slots[t + 48u]) * out_dim + c_row] = acc3[j];
            }
        }
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_grouped_fp8_1x128_iq4_nl(const uint8_t* __restrict__ W,
                                  const uint8_t* __restrict__ x_fp8,
                                  const float* __restrict__ a_scales,
                                  const uint32_t* __restrict__ exp_counts,
                                  const uint32_t* __restrict__ exp_offsets,
                                  const uint32_t* __restrict__ pair_tok,
                                  const uint32_t* __restrict__ pair_slot,
                                  float* __restrict__ y_all,
                                  uint32_t out_dim, uint32_t in_dim) {
    uint32_t exp_id = __builtin_amdgcn_workgroup_id_y();
    uint32_t count = exp_counts[exp_id];
    if (count == 0) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31;
    uint32_t lane_row = lane_id & 15;
    uint32_t lane_hi = (lane_id >> 4) * 8;
    uint32_t row_base = __builtin_amdgcn_workgroup_id_x() * 64;
    uint32_t off = exp_offsets[exp_id];
    uint32_t nb = in_dim >> 5;
    uint32_t n_blk128 = in_dim >> 7;
    const uint16_t* d_base = (const uint16_t*)(W + ((uint64_t)128 * out_dim * nb) * 16);

    uint32_t r_load = tid >> 1;
    uint32_t h_load = tid & 1;
    uint32_t t_load = tid >> 1;
    uint32_t k_load = (tid & 1) * 16;

    for (uint32_t base = 0; base < count; base += 64) {
        uint32_t n_tile = count - base;
        if (n_tile > 64) n_tile = 64;
        if (tid < n_tile) {
            lds_moe_toks[tid] = pair_tok[off + base + tid];
            lds_moe_slots[tid] = pair_slot[off + base + tid];
        }
        LDS_BARRIER();

        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        float8 acc2 = {0,0,0,0,0,0,0,0};
        float8 acc3 = {0,0,0,0,0,0,0,0};
        uint32_t row = row_base + r_load;
        int valid_row = (row < out_dim);

        for (uint32_t kb = 0; kb < n_blk128; kb++) {
            float max_d = 0.0f;
            if (valid_row) {
                for (uint32_t ib_l = 0; ib_l < 4u; ib_l++) {
                    uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + kb * 4u + ib_l;
                    float d = fp16_to_f32(d_base[blk_idx]);
                    if (d < 0.0f) d = -d;
                    if (d > max_d) max_d = d;
                }
            }
            float max_w = 128.0f * max_d;
            float b_sc = (max_w > 1e-12f) ? (max_w / 448.0f) : 1.0f;
            float inv_b_sc = (max_w > 1e-12f) ? (448.0f / max_w) : 0.0f;
            if (h_load == 0u) lds_b_scale[r_load] = b_sc;

            float8 k_acc0 = {0,0,0,0,0,0,0,0};
            float8 k_acc1 = {0,0,0,0,0,0,0,0};
            float8 k_acc2 = {0,0,0,0,0,0,0,0};
            float8 k_acc3 = {0,0,0,0,0,0,0,0};

            for (uint32_t b2 = 0; b2 < 4u; b2 += 2u) {
                for (uint32_t bk = 0; bk < 2u; bk++) {
                    uint32_t bb = kb * 4u + b2 + bk;
                    uint32_t k_off = bk * 32u;
                    uint4 z = {0,0,0,0};
                    if (t_load < n_tile) {
                        *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) =
                            *(const uint4*)(x_fp8 + ((uint64_t)lds_moe_toks[t_load] * 8u + lds_moe_slots[t_load]) * in_dim + (bb << 5) + k_load);
                    } else {
                        *(__attribute__((address_space(3))) uint4*)(&As_moe64_fp8[t_load * 80u + k_off + k_load]) = z;
                    }
                    if (valid_row) {
                        uint64_t blk_idx = ((uint64_t)exp_id * out_dim + row) * nb + bb;
                        float d = fp16_to_f32(d_base[blk_idx]) * inv_b_sc;
                        uint4 qw4 = *(const uint4*)(W + blk_idx * 16u);
                        uint32_t qwa[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
                        uint32_t shift_n = h_load * 4u;
                        for (int h = 0; h < 2; h++) {
                            uint32_t q0 = qwa[h * 2 + 0];
                            uint32_t q1 = qwa[h * 2 + 1];
                            int2 pv = cvt_pk_fp8_x8(
                                d * (float)kvalues_iq4nl[(q0 >> ( 0u + shift_n)) & 0xFu],
                                d * (float)kvalues_iq4nl[(q0 >> ( 8u + shift_n)) & 0xFu],
                                d * (float)kvalues_iq4nl[(q0 >> (16u + shift_n)) & 0xFu],
                                d * (float)kvalues_iq4nl[(q0 >> (24u + shift_n)) & 0xFu],
                                d * (float)kvalues_iq4nl[(q1 >> ( 0u + shift_n)) & 0xFu],
                                d * (float)kvalues_iq4nl[(q1 >> ( 8u + shift_n)) & 0xFu],
                                d * (float)kvalues_iq4nl[(q1 >> (16u + shift_n)) & 0xFu],
                                d * (float)kvalues_iq4nl[(q1 >> (24u + shift_n)) & 0xFu]
                            );
                            *(__attribute__((address_space(3))) int2*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u + (uint32_t)h * 8u]) = pv;
                        }
                    } else {
                        *(__attribute__((address_space(3))) uint4*)(&Bs_moe_fp8[r_load * 80u + k_off + h_load * 16u]) = z;
                    }
                }
                LDS_BARRIER();

                uint32_t warp_r = warp_id * 16u;
                for (uint32_t ks = 0; ks < 64u; ks += 16u) {
                    int2 b0 = *(const __attribute__((address_space(3))) int2*)(&Bs_moe_fp8[(warp_r + lane_row) * 80u + ks + lane_hi]);
                    int2 a0 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[lane_row * 80u + ks + lane_hi]);
                    k_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, k_acc0);
                    if (n_tile > 16u) {
                        int2 a1 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(16u + lane_row) * 80u + ks + lane_hi]);
                        k_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, k_acc1);
                    }
                    if (n_tile > 32u) {
                        int2 a2 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(32u + lane_row) * 80u + ks + lane_hi]);
                        k_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b0, k_acc2);
                    }
                    if (n_tile > 48u) {
                        int2 a3 = *(const __attribute__((address_space(3))) int2*)(&As_moe64_fp8[(48u + lane_row) * 80u + ks + lane_hi]);
                        k_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b0, k_acc3);
                    }
                }
                LDS_BARRIER();
            }

            float bs = lds_b_scale[warp_id * 16u + lane_row];
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                if (t < n_tile) acc0[j] += k_acc0[j] * (a_scales[((uint64_t)lds_moe_toks[t] * 8u + lds_moe_slots[t]) * n_blk128 + kb] * bs);
                if (t + 16u < n_tile) acc1[j] += k_acc1[j] * (a_scales[((uint64_t)lds_moe_toks[t + 16u] * 8u + lds_moe_slots[t + 16u]) * n_blk128 + kb] * bs);
                if (t + 32u < n_tile) acc2[j] += k_acc2[j] * (a_scales[((uint64_t)lds_moe_toks[t + 32u] * 8u + lds_moe_slots[t + 32u]) * n_blk128 + kb] * bs);
                if (t + 48u < n_tile) acc3[j] += k_acc3[j] * (a_scales[((uint64_t)lds_moe_toks[t + 48u] * 8u + lds_moe_slots[t + 48u]) * n_blk128 + kb] * bs);
            }
        }

        uint32_t c_row = row_base + warp_id * 16u + lane_row;
        if (c_row < out_dim) {
            for (int j = 0; j < 8; j++) {
                uint32_t t = (lane_id >> 4) * 8u + (uint32_t)j;
                if (t < n_tile) y_all[((uint64_t)lds_moe_toks[t] * 8u + lds_moe_slots[t]) * out_dim + c_row] = acc0[j];
                if (t + 16u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 16u] * 8u + lds_moe_slots[t + 16u]) * out_dim + c_row] = acc1[j];
                if (t + 32u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 32u] * 8u + lds_moe_slots[t + 32u]) * out_dim + c_row] = acc2[j];
                if (t + 48u < n_tile) y_all[((uint64_t)lds_moe_toks[t + 48u] * 8u + lds_moe_slots[t + 48u]) * out_dim + c_row] = acc3[j];
            }
        }
    }
}
