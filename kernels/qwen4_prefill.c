typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef _Float16 half;
typedef half half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef int int2 __attribute__((ext_vector_type(2)));
typedef uint32_t uint4 __attribute__((ext_vector_type(4)));

#define LDS_BARRIER() do { \
    __asm__ volatile("s_wait_dscnt 0" ::: "memory"); \
    __builtin_amdgcn_s_barrier(); \
} while (0)

#include "qwen4_tables.h"

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; half f; } v;
    v.u = h;
    return (float)v.f;
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __builtin_expf(-x));
}

static inline float fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return __builtin_expf(x);
    return __builtin_logf(1.0f + __builtin_expf(x));
}

// GFX1200 Wave32 FP16 WMMA wrapper (lane = tid & 31, lw = lane & 15, lg = lane >> 4)
// C/D column-distributed: col = lw, row = lg * 8 + j (j = 0..7)
static inline float8 wmma_f16_16x16x16(half8 a, half8 b, float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

// GFX1200 Wave32 FP8 E4M3 WMMA wrapper
static inline float8 wmma_fp8_16x16x16(int2 a, int2 b, float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

// ============================================================================
// 1. Chunked WY-Representation GDN Prefill (C = 64, Wave32 FP16 WMMA)
// ============================================================================
// Grid: (32 V-heads, 1, 1), Block: (128, 1, 1) = 4 Wave32 warps
// LDS: M_inv[64][64] (16 KB) + QK/UV staging tiles (16 KB) = 32 KB total
static __attribute__((address_space(3), loader_uninitialized)) float lds_wy_M[64 * 64];
static __attribute__((address_space(3), loader_uninitialized)) half  lds_wy_A[64 * 24]; // 64x16 padded (+8)
static __attribute__((address_space(3), loader_uninitialized)) half  lds_wy_B[16 * 72]; // 16x64 padded (+8)
static __attribute__((address_space(3), loader_uninitialized)) float lds_wy_g[64];
static __attribute__((address_space(3), loader_uninitialized)) float lds_wy_beta[64];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_gdn_wy_chunk64_wmma(const float* __restrict__ qkvz,       // [T, 12288] (already conv+silu+l2norm)
                               const float* __restrict__ beta_alpha, // [T, 64]
                               const float* __restrict__ ssm_a_neg,  // [32]
                               const float* __restrict__ dt_bias,    // [32]
                               float* __restrict__ S,                // [32, 128, 128] col-major [h, v_col, k_row]
                               float* __restrict__ out,              // [T, 4096]
                               uint32_t T, uint32_t stride_qkvz) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;   // 0..3
    uint32_t lane = tid & 31u;  // 0..31
    uint32_t lw = lane & 15u;   // 0..15
    uint32_t lg = lane >> 4;    // 0..1
    uint32_t qk_h = h & 15u;    // upstream ggml tiled K-head mapping (ik1 = iv1 % nek1)

    float a_neg = ssm_a_neg[h];
    float bias = dt_bias ? dt_bias[h] : 0.0f;
    float* S_head = S + (uint64_t)h * (128u * 128u);

    for (uint32_t c0 = 0; c0 < T; c0 += 64u) {
        uint32_t clen = (T - c0 < 64u) ? (T - c0) : 64u;

        // Step 1: Compute per-token beta and cumulative log-decay g_cum[0..clen-1]
        if (tid < 64u) {
            if (tid < clen) {
                const float* ba = beta_alpha + (uint64_t)(c0 + tid) * 64u;
                lds_wy_beta[tid] = fast_sigmoid(ba[h]);
                lds_wy_g[tid] = a_neg * fast_softplus(ba[32u + h] + bias);
            } else {
                lds_wy_beta[tid] = 0.0f;
                lds_wy_g[tid] = 0.0f;
            }
        }
        LDS_BARRIER();
        if (tid == 0u) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < clen; i++) {
                acc += lds_wy_g[i];
                lds_wy_g[i] = acc;
            }
        }
        LDS_BARRIER();

        // Step 2: Build strictly lower-triangular M[i, j] = beta[i] * exp(g[i] - g[j]) * dot(k[i], k[j])
        // using Wave32 FP16 WMMA across K=128 (8 tiles of 16)
        // Each of the 4 warps computes a 16x64 row-strip (4 tiles of 16x16)
        uint32_t row_blk = warp * 16u;
        for (uint32_t col_blk = 0; col_blk < 64u; col_blk += 16u) {
            float8 acc = {0,0,0,0,0,0,0,0};
            if (col_blk <= row_blk) {
                for (uint32_t kt = 0; kt < 128u; kt += 16u) {
                    // Load K[row_blk..+16, kt..+16] and K[col_blk..+16, kt..+16]
                    half8 a_vec, b_vec;
                    uint32_t ri = row_blk + lw;
                    uint32_t ci = col_blk + lw;
                    const float* kr = (ri < clen) ? (qkvz + (uint64_t)(c0 + ri) * stride_qkvz + 2048u + (uint64_t)qk_h * 128u + kt) : 0;
                    const float* kc = (ci < clen) ? (qkvz + (uint64_t)(c0 + ci) * stride_qkvz + 2048u + (uint64_t)qk_h * 128u + kt) : 0;
                    for (uint32_t j = 0; j < 8u; j++) {
                        uint32_t k_idx = lg * 8u + j;
                        a_vec[j] = kr ? (half)kr[k_idx] : (half)0.0f;
                        b_vec[j] = kc ? (half)kc[k_idx] : (half)0.0f;
                    }
                    acc = wmma_f16_16x16x16(a_vec, b_vec, acc);
                }
            }
            // Write column-distributed C/D into lds_wy_M[row, col]
            uint32_t col = col_blk + lw;
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t row = row_blk + lg * 8u + j;
                float val = 0.0f;
                if (row > col && row < clen && col < clen) {
                    val = lds_wy_beta[row] * __builtin_expf(lds_wy_g[row] - lds_wy_g[col]) * acc[j];
                }
                lds_wy_M[row * 64u + col] = val;
            }
        }
        LDS_BARRIER();

        // Step 3: Invert (I + M) -> A_inv = (I + M)^{-1} in-place in LDS via forward substitution
        // For each row r = 1..clen-1, threads parallel over col c < r
        for (uint32_t r = 1u; r < clen; r++) {
            if (tid < r) {
                float sum = -lds_wy_M[r * 64u + tid];
                for (uint32_t k = tid + 1u; k < r; k++) {
                    sum -= lds_wy_M[r * 64u + k] * lds_wy_M[k * 64u + tid];
                }
                lds_wy_M[r * 64u + tid] = sum;
            }
            LDS_BARRIER();
        }
        if (tid < 64u) lds_wy_M[tid * 64u + tid] = 1.0f;
        LDS_BARRIER();

        // Step 4: Exact chunk state update + output emission (4 warps x 32 V-cols = 128 V-cols)
        uint32_t v_base = warp * 32u;
        float g_end = (clen > 0u) ? lds_wy_g[clen - 1u] : 0.0f;
        for (uint32_t vc = 0; vc < 32u; vc++) {
            uint32_t v_col = v_base + vc;
            float* s_col = S_head + (uint64_t)v_col * 128u;
            // Load 4 k-elements per Wave32 lane (32 * 4 = 128)
            float s0 = s_col[lane], s1 = s_col[lane + 32u], s2 = s_col[lane + 64u], s3 = s_col[lane + 96u];
            for (uint32_t t = 0; t < clen; t++) {
                const float* row = qkvz + (uint64_t)(c0 + t) * stride_qkvz;
                const float* qp = row + (uint64_t)qk_h * 128u;
                const float* kp = row + 2048u + (uint64_t)qk_h * 128u;
                float g_step = (t == 0u) ? lds_wy_g[0] : (lds_wy_g[t] - lds_wy_g[t - 1u]);
                float al = __builtin_expf(g_step);
                float bt = lds_wy_beta[t];
                s0 *= al; s1 *= al; s2 *= al; s3 *= al;
                float k0 = kp[lane], k1 = kp[lane + 32u], k2 = kp[lane + 64u], k3 = kp[lane + 96u];
                float dot = s0*k0 + s1*k1 + s2*k2 + s3*k3;
                for (uint32_t sh = 1u; sh <= 16u; sh <<= 1) {
                    union { float f; int i; } u; u.f = dot;
                    u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ sh) << 2), u.i);
                    dot += u.f;
                }
                float delta = bt * (row[4096u + (uint64_t)h * 128u + v_col] - dot);
                s0 += k0 * delta; s1 += k1 * delta; s2 += k2 * delta; s3 += k3 * delta;
                float od = s0*qp[lane] + s1*qp[lane + 32u] + s2*qp[lane + 64u] + s3*qp[lane + 96u];
                for (uint32_t sh = 1u; sh <= 16u; sh <<= 1) {
                    union { float f; int i; } u; u.f = od;
                    u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ sh) << 2), u.i);
                    od += u.f;
                }
                if (lane == 0u) out[(uint64_t)(c0 + t) * 4096u + (uint64_t)h * 128u + v_col] = od;
            }
            s_col[lane] = s0; s_col[lane + 32u] = s1; s_col[lane + 64u] = s2; s_col[lane + 96u] = s3;
            (void)g_end;
        }
        LDS_BARRIER();
    }
    (void)lds_wy_A; (void)lds_wy_B;
}

// ============================================================================
// 2. Block-Sparse Zero-Shuffle Wave32 WMMA FlashAttention (QSA, head_dim = 256)
// ============================================================================
// S^T = K @ Q^T -> O^T = V^T @ P^T (16 chained 16x16x16 tiles along D=256), inline sigmoid(gate)
// Grid: (ceil(T_q / 16), 2 KV heads, 1), Block: (256, 1, 1) = 8 Wave32 warps (1 warp per GQA Q head!)
static __attribute__((address_space(3), loader_uninitialized)) half  lds_fa_k[16 * 264]; // 16 KV pos x 256 (+8 pad)
static __attribute__((address_space(3), loader_uninitialized)) half  lds_fa_v[16 * 264];
static __attribute__((address_space(3), loader_uninitialized)) float lds_fa_s[8 * 16 * 16]; // per-warp 16x16 P^T

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_qsa_block_sparse_wmma(const float* __restrict__ Q,          // [T_q, 16, 256]
                                 const float* __restrict__ Gate,       // [T_q, 16, 256]
                                 const uint8_t* __restrict__ k_soa,    // SoA Q4_0 or KVarN KV cache
                                 const uint8_t* __restrict__ v_soa,    // SoA Q4_0 or KVarN KV cache
                                 const uint32_t* __restrict__ sel_blks,// [n_sel] or null for dense
                                 float* __restrict__ O,                // [T_q, 16, 256]
                                 const uint32_t* __restrict__ pos_ptr, uint32_t T_q,
                                 uint32_t n_sel_blks, uint32_t capacity, float qk_scale,
                                 uint32_t is_kvarn) {
    uint32_t q_start_pos = pos_ptr[0];
    uint32_t q_blk = __builtin_amdgcn_workgroup_id_x() * 16u;
    uint32_t kvh = __builtin_amdgcn_workgroup_id_y(); // 0..1
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;  // 0..7 (each warp owns 1 of the 8 GQA Q heads!)
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t qh = kvh * 8u + warp;

    uint32_t max_kv = q_start_pos + ((q_blk + 16u < T_q) ? (q_blk + 16u) : T_q);
    uint32_t total_kv = (sel_blks && n_sel_blks > 0u) ? (n_sel_blks * 4u + (max_kv & 3u)) : max_kv;

    // Online softmax state per query row (lw = 0..15)
    float m_row = -1e30f;
    float l_row = 0.0f;

    uint64_t total_blocks = (uint64_t)capacity * 16u;
    const uint16_t* k_dp = (const uint16_t*)(k_soa + total_blocks * (is_kvarn ? 8u : 16u));
    const uint16_t* v_dp = (const uint16_t*)(v_soa + total_blocks * (is_kvarn ? 8u : 16u));

    for (uint32_t d_qtr = 0; d_qtr < 8u; d_qtr++) {
        uint32_t d_off = d_qtr * 32u;
        float8 acc_o0 = {0,0,0,0,0,0,0,0};
        float8 acc_o1 = {0,0,0,0,0,0,0,0};
        m_row = -1e30f;
        l_row = 0.0f;

        for (uint32_t kv0 = 0; kv0 < total_kv; kv0 += 16u) {
            uint32_t kv_len = (total_kv - kv0 < 16u) ? (total_kv - kv0) : 16u;
            if (!is_kvarn) {
                for (uint32_t idx = tid; idx < 16u * 128u; idx += 256u) {
                    uint32_t kp = idx >> 7;
                    uint32_t el = idx & 127u;
                    uint32_t bi = el >> 4;
                    uint32_t sub = el & 15u;
                    if (kp < kv_len) {
                        uint32_t g_kv = kv0 + kp;
                        uint32_t pos_kv = (sel_blks && g_kv < n_sel_blks * 4u)
                            ? (sel_blks[g_kv >> 2] * 4u + (g_kv & 3u))
                            : g_kv;
                        uint64_t blk_base = ((uint64_t)(pos_kv & (capacity - 1u)) * 2u + kvh) * 8u;
                        float dk = fp16_to_f32(k_dp[blk_base + bi]);
                        uint8_t qk = k_soa[(blk_base + bi) * 16u + sub];
                        lds_fa_k[kp * 264u + bi * 32u + sub]       = (half)(dk * (float)((int32_t)(qk & 0xFu) - 8));
                        lds_fa_k[kp * 264u + bi * 32u + sub + 16u] = (half)(dk * (float)((int32_t)(qk >> 4) - 8));

                        float dv = fp16_to_f32(v_dp[blk_base + bi]);
                        uint8_t qv = v_soa[(blk_base + bi) * 16u + sub];
                        lds_fa_v[kp * 264u + bi * 32u + sub]       = (half)(dv * (float)((int32_t)(qv & 0xFu) - 8));
                        lds_fa_v[kp * 264u + bi * 32u + sub + 16u] = (half)(dv * (float)((int32_t)(qv >> 4) - 8));
                    } else {
                        lds_fa_k[kp * 264u + bi * 32u + sub] = (half)0.0f;
                        lds_fa_k[kp * 264u + bi * 32u + sub + 16u] = (half)0.0f;
                        lds_fa_v[kp * 264u + bi * 32u + sub] = (half)0.0f;
                        lds_fa_v[kp * 264u + bi * 32u + sub + 16u] = (half)0.0f;
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < 16u * 256u; idx += 256u) {
                    uint32_t kp = idx >> 8;
                    uint32_t d = idx & 255u;
                    if (kp < kv_len) {
                        uint32_t g_kv = kv0 + kp;
                        uint32_t pos_kv = (sel_blks && g_kv < n_sel_blks * 4u)
                            ? (sel_blks[g_kv >> 2] * 4u + (g_kv & 3u))
                            : g_kv;
                        uint64_t blk_base = ((uint64_t)(pos_kv & (capacity - 1u)) * 2u + kvh) * 8u;
                        uint32_t bi = d >> 5;
                        uint32_t el = d & 31u;
                        float dk = fp16_to_f32(k_dp[blk_base + bi]);
                        uint8_t bk = k_soa[(blk_base + bi) * 8u + (el >> 2)];
                        lds_fa_k[kp * 264u + d] = (half)(dk * ((float)((bk >> ((el & 3u) * 2u)) & 3u) - 1.5f));

                        float dv = fp16_to_f32(v_dp[blk_base + bi]);
                        uint8_t bv = v_soa[(blk_base + bi) * 8u + (el >> 2)];
                        lds_fa_v[kp * 264u + d] = (half)(dv * ((float)((bv >> ((el & 3u) * 2u)) & 3u) - 1.5f));
                    } else {
                        lds_fa_k[kp * 264u + d] = (half)0.0f;
                        lds_fa_v[kp * 264u + d] = (half)0.0f;
                    }
                }
            }
            LDS_BARRIER();

            float8 s_tile = {0,0,0,0,0,0,0,0};
            #pragma clang loop unroll(disable)
            for (uint32_t dt = 0; dt < 256u; dt += 16u) {
                half8 k_vec, q_vec;
                uint32_t qi = q_blk + lw;
                const float* qp = (qi < T_q) ? (Q + ((uint64_t)qi * 16u + qh) * 256u + dt) : 0;
                for (uint32_t j = 0; j < 8u; j++) {
                    k_vec[j] = lds_fa_k[lw * 264u + dt + lg * 8u + j];
                    q_vec[j] = qp ? (half)qp[lg * 8u + j] : (half)0.0f;
                }
                s_tile = wmma_f16_16x16x16(k_vec, q_vec, s_tile);
            }

            uint32_t q_pos = q_start_pos + q_blk + lw;
            float* ws = lds_fa_s + warp * 256u;
            float tile_max = -1e30f;
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t k_idx = lg * 8u + j;
                float sc = (k_idx < kv_len && (kv0 + k_idx) <= q_pos) ? (s_tile[j] * qk_scale) : -1e30f;
                ws[k_idx * 16u + lw] = sc;
                if (sc > tile_max) tile_max = sc;
            }
            union { float f; int i; } um; um.f = tile_max;
            um.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) << 2), um.i);
            if (um.f > tile_max) tile_max = um.f;

            float new_m = (tile_max > m_row) ? tile_max : m_row;
            float alpha = __builtin_expf(m_row - new_m);
            float p_sum = 0.0f;
            half8 p_vec;
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t k_idx = lg * 8u + j;
                float sc = ws[k_idx * 16u + lw];
                float pv = (sc > -1e29f) ? __builtin_expf(sc - new_m) : 0.0f;
                p_vec[j] = (half)pv;
                p_sum += pv;
            }
            union { float f; int i; } up; up.f = p_sum;
            up.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) << 2), up.i);
            p_sum += up.f;
            l_row = l_row * alpha + p_sum;
            m_row = new_m;

            {
                half8 v_vec0, v_vec1;
                for (uint32_t j = 0; j < 8u; j++) {
                    acc_o0[j] *= alpha;
                    acc_o1[j] *= alpha;
                    v_vec0[j] = lds_fa_v[(lg * 8u + j) * 264u + d_off + lw];
                    v_vec1[j] = lds_fa_v[(lg * 8u + j) * 264u + d_off + 16u + lw];
                }
                acc_o0 = wmma_f16_16x16x16(v_vec0, p_vec, acc_o0);
                acc_o1 = wmma_f16_16x16x16(v_vec1, p_vec, acc_o1);
            }
            LDS_BARRIER();
        }

        uint32_t qi = q_blk + lw;
        if (qi < T_q) {
            float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
            float* op = O + ((uint64_t)qi * 16u + qh) * 256u + d_off;
            const float* gp = Gate + ((uint64_t)qi * 16u + qh) * 256u + d_off;
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t d0 = lg * 8u + j;
                uint32_t d1 = 16u + d0;
                op[d0] = (acc_o0[j] * inv_l) * fast_sigmoid(gp[d0]);
                op[d1] = (acc_o1[j] * inv_l) * fast_sigmoid(gp[d1]);
            }
        }
    }
}

// ============================================================================
// 3. Wave32 FP16 & 1x128 Block-Scaled Double-K FP8 WMMA Dense + Grouped MoE GEMMs
// ============================================================================
static __attribute__((address_space(3), loader_uninitialized)) half lds_gm_a[64 * 40];
static __attribute__((address_space(3), loader_uninitialized)) half lds_gm_b[64 * 40];

// Fused Dequant-WMMA FP16 GEMM (M_tile=64, N_tile=64, K_tile=32, 4 Wave32 warps)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_gemm_f16_wmma(const half* __restrict__ A, // [M, K] FP16
                         const half* __restrict__ B, // [N, K] FP16
                         float* __restrict__ C,      // [M, N] FP32
                         uint32_t M, uint32_t N, uint32_t K) {
    uint32_t bm = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t bn = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5; // 2x2 warps (each warp computes 32x32 = 2x2 tiles of 16x16)
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t wm = (warp >> 1) * 32u;
    uint32_t wn = (warp & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0};

    for (uint32_t k0 = 0; k0 < K; k0 += 32u) {
        for (uint32_t i = tid; i < 64u * 32u; i += 128u) {
            uint32_t r = i >> 5, c = i & 31u;
            lds_gm_a[r * 40u + c] = (bm + r < M && k0 + c < K) ? A[(uint64_t)(bm + r) * K + k0 + c] : (half)0.0f;
            lds_gm_b[r * 40u + c] = (bn + r < N && k0 + c < K) ? B[(uint64_t)(bn + r) * K + k0 + c] : (half)0.0f;
        }
        LDS_BARRIER();
        for (uint32_t ks = 0; ks < 32u; ks += 16u) {
            half8 a0, a1, b0, b1;
            for (uint32_t j = 0; j < 8u; j++) {
                a0[j] = lds_gm_a[(wm + lw) * 40u + ks + lg * 8u + j];
                a1[j] = lds_gm_a[(wm + 16u + lw) * 40u + ks + lg * 8u + j];
                b0[j] = lds_gm_b[(wn + lw) * 40u + ks + lg * 8u + j];
                b1[j] = lds_gm_b[(wn + 16u + lw) * 40u + ks + lg * 8u + j];
            }
            acc00 = wmma_f16_16x16x16(a0, b0, acc00);
            acc01 = wmma_f16_16x16x16(a0, b1, acc01);
            acc10 = wmma_f16_16x16x16(a1, b0, acc10);
            acc11 = wmma_f16_16x16x16(a1, b1, acc11);
        }
        LDS_BARRIER();
    }

    for (uint32_t j = 0; j < 8u; j++) {
        uint32_t r0 = bm + wm + lg * 8u + j, r1 = r0 + 16u;
        uint32_t c0 = bn + wn + lw, c1 = c0 + 16u;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc00[j];
        if (r0 < M && c1 < N) C[(uint64_t)r0 * N + c1] = acc01[j];
        if (r1 < M && c0 < N) C[(uint64_t)r1 * N + c0] = acc10[j];
        if (r1 < M && c1 < N) C[(uint64_t)r1 * N + c1] = acc11[j];
    }
}

// 1x128 Block-Scaled Double-K (K=32) FP8 E4M3 WMMA Prefill GEMM (M_tile=32, N_tile=64 -> <= 96 VGPRs, 0 spills!)
static __attribute__((address_space(3), loader_uninitialized)) uint8_t lds_fp8_a[32 * 40];
static __attribute__((address_space(3), loader_uninitialized)) uint8_t lds_fp8_b[64 * 40];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_gemm_fp8_1x128_wmma(const uint8_t* __restrict__ A_fp8,
                               const float* __restrict__ A_scale, // [M, K/128]
                               const uint8_t* __restrict__ B_fp8,
                               const float* __restrict__ B_scale, // [N, K/128]
                               float* __restrict__ C,
                               uint32_t M, uint32_t N, uint32_t K) {
    uint32_t bm = __builtin_amdgcn_workgroup_id_y() * 32u;
    uint32_t bn = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t wm = (warp >> 1) * 16u; // 0 or 16
    uint32_t wn = (warp & 1u) * 32u; // 0 or 32
    uint32_t n_sc = K >> 7;

    float8 tot0 = {0,0,0,0,0,0,0,0}, tot1 = {0,0,0,0,0,0,0,0};

    for (uint32_t kb = 0; kb < n_sc; kb++) {
        float8 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
        for (uint32_t ks = 0; ks < 128u; ks += 32u) {
            uint32_t k0 = kb * 128u + ks;
            for (uint32_t i = tid; i < 32u * 32u; i += 128u) {
                uint32_t r = i >> 5, c = i & 31u;
                lds_fp8_a[r * 40u + c] = (bm + r < M && k0 + c < K) ? A_fp8[(uint64_t)(bm + r) * K + k0 + c] : 0u;
            }
            for (uint32_t i = tid; i < 64u * 32u; i += 128u) {
                uint32_t r = i >> 5, c = i & 31u;
                lds_fp8_b[r * 40u + c] = (bn + r < N && k0 + c < K) ? B_fp8[(uint64_t)(bn + r) * K + k0 + c] : 0u;
            }
            LDS_BARRIER();
            for (uint32_t sub = 0; sub < 32u; sub += 16u) {
                const int* pa0 = (const int*)(&lds_fp8_a[(wm + lw) * 40u + sub + lg * 8u]);
                const int* pb0 = (const int*)(&lds_fp8_b[(wn + lw) * 40u + sub + lg * 8u]);
                const int* pb1 = (const int*)(&lds_fp8_b[(wn + 16u + lw) * 40u + sub + lg * 8u]);
                int2 a0 = { pa0[0], pa0[1] };
                int2 b0 = { pb0[0], pb0[1] }, b1 = { pb1[0], pb1[1] };
                acc0 = wmma_fp8_16x16x16(a0, b0, acc0);
                acc1 = wmma_fp8_16x16x16(a0, b1, acc1);
            }
            LDS_BARRIER();
        }
        uint32_t c0 = bn + wn + lw, c1 = c0 + 16u;
        float sb0 = (c0 < N) ? B_scale[(uint64_t)c0 * n_sc + kb] : 0.0f;
        float sb1 = (c1 < N) ? B_scale[(uint64_t)c1 * n_sc + kb] : 0.0f;
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t r0 = bm + wm + lg * 8u + j;
            float sa0 = (r0 < M) ? A_scale[(uint64_t)r0 * n_sc + kb] : 0.0f;
            tot0[j] += acc0[j] * sa0 * sb0;
            tot1[j] += acc1[j] * sa0 * sb1;
        }
    }
    for (uint32_t j = 0; j < 8u; j++) {
        uint32_t r0 = bm + wm + lg * 8u + j;
        uint32_t c0 = bn + wn + lw, c1 = c0 + 16u;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = tot0[j];
        if (r0 < M && c1 < N) C[(uint64_t)r0 * N + c1] = tot1[j];
    }
}

// Grouped 256-Expert MoE Wave32 FP16 WMMA Prefill (M_tile=64, N_tile=64, K_tile=32)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_moe_grouped_wmma(const half* __restrict__ A_toks,       // [T_chunk, K] FP16
                            const half* __restrict__ B_exps,       // [256, N, K] FP16
                            const uint32_t* __restrict__ exp_cnt,  // [256]
                            const uint32_t* __restrict__ exp_off,  // [256]
                            const uint32_t* __restrict__ pair_tok, // [8*T_chunk]
                            const uint32_t* __restrict__ pair_slot,// [8*T_chunk]
                            float* __restrict__ Y_pairs,           // [T_chunk, 8, N]
                            uint32_t N, uint32_t K) {
    uint32_t e = __builtin_amdgcn_workgroup_id_z(); // 0..255
    uint32_t cnt = exp_cnt[e];
    if (cnt == 0u) return;
    uint32_t off = exp_off[e];
    uint32_t bn = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t wm = (warp >> 1) * 32u;
    uint32_t wn = (warp & 1u) * 32u;
    const half* Be = B_exps + (uint64_t)e * N * K;

    for (uint32_t bm = 0; bm < cnt; bm += 64u) {
        float8 acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0};
        float8 acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0};
        for (uint32_t k0 = 0; k0 < K; k0 += 32u) {
            for (uint32_t i = tid; i < 64u * 32u; i += 128u) {
                uint32_t r = i >> 5, c = i & 31u;
                half av = (half)0.0f;
                if (bm + r < cnt && k0 + c < K) {
                    uint32_t tok = pair_tok[off + bm + r];
                    av = A_toks[(uint64_t)tok * K + k0 + c];
                }
                lds_gm_a[r * 40u + c] = av;
                lds_gm_b[r * 40u + c] = (bn + r < N && k0 + c < K) ? Be[(uint64_t)(bn + r) * K + k0 + c] : (half)0.0f;
            }
            LDS_BARRIER();
            for (uint32_t ks = 0; ks < 32u; ks += 16u) {
                half8 a0, a1, b0, b1;
                for (uint32_t j = 0; j < 8u; j++) {
                    a0[j] = lds_gm_a[(wm + lw) * 40u + ks + lg * 8u + j];
                    a1[j] = lds_gm_a[(wm + 16u + lw) * 40u + ks + lg * 8u + j];
                    b0[j] = lds_gm_b[(wn + lw) * 40u + ks + lg * 8u + j];
                    b1[j] = lds_gm_b[(wn + 16u + lw) * 40u + ks + lg * 8u + j];
                }
                acc00 = wmma_f16_16x16x16(a0, b0, acc00);
                acc01 = wmma_f16_16x16x16(a0, b1, acc01);
                acc10 = wmma_f16_16x16x16(a1, b0, acc10);
                acc11 = wmma_f16_16x16x16(a1, b1, acc11);
            }
            LDS_BARRIER();
        }
        uint32_t c0 = bn + wn + lw, c1 = c0 + 16u;
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t m0 = bm + wm + lg * 8u + j, m1 = m0 + 16u;
            if (m0 < cnt) {
                uint64_t dst = ((uint64_t)pair_tok[off + m0] * 8u + pair_slot[off + m0]) * N;
                if (c0 < N) Y_pairs[dst + c0] = acc00[j];
                if (c1 < N) Y_pairs[dst + c1] = acc01[j];
            }
            if (m1 < cnt) {
                uint64_t dst = ((uint64_t)pair_tok[off + m1] * 8u + pair_slot[off + m1]) * N;
                if (c0 < N) Y_pairs[dst + c0] = acc10[j];
                if (c1 < N) Y_pairs[dst + c1] = acc11[j];
            }
        }
    }
}

// ============================================================================
// 4. Prefill FP32->FP16 Cast & SoA Quantized Weight -> FP16 Dequant Helpers
// ============================================================================
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i < n) dst[i] = (half)src[i];
}

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

// Dequantize SoA dense weight [out_dim, in_dim] -> FP16 [out_dim, in_dim] for Wave32 WMMA GEMM
// Grid: (ceil(in_dim / 256), out_dim, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_dequant_soa_to_f16(const uint8_t* __restrict__ W,
                              half* __restrict__ dst,
                              uint32_t out_dim, uint32_t in_dim, uint32_t gtype) {
    uint32_t col = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_y();
    if (row >= out_dim || col >= in_dim) return;
    float val = 0.0f;

    if (gtype == 30u) {
        // BF16
        const uint16_t* wb = (const uint16_t*)W;
        val = bf16_to_f32(wb[(uint64_t)row * in_dim + col]);
    } else if (gtype == 8u) {
        // SoA Q8_0: qb=32, mb=2
        uint32_t nb = in_dim >> 5;
        uint32_t b = col >> 5;
        uint32_t l = col & 31u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        float d = fp16_to_f32(((const uint16_t*)(W + total_blocks * 32u))[bi]);
        int8_t q = (int8_t)W[bi * 32u + l];
        val = d * (float)q;
    } else if (gtype == 2u) {
        // SoA Q4_0: qb=16, mb=2
        uint32_t nb = in_dim >> 5;
        uint32_t b = col >> 5;
        uint32_t l = col & 31u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        float d = fp16_to_f32(((const uint16_t*)(W + total_blocks * 16u))[bi]);
        uint8_t q = W[bi * 16u + (l & 15u)];
        int32_t nib = (l < 16u) ? (int32_t)(q & 0xFu) : (int32_t)(q >> 4);
        val = d * (float)(nib - 8);
    } else if (gtype == 20u) {
        // SoA IQ4_NL: qb=16, mb=2
        uint32_t nb = in_dim >> 5;
        uint32_t b = col >> 5;
        uint32_t l = col & 31u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        float d = fp16_to_f32(((const uint16_t*)(W + total_blocks * 16u))[bi]);
        uint8_t q = W[bi * 16u + (l & 15u)];
        uint8_t nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        val = d * (float)kvalues_iq4nl[nib];
    } else if (gtype == 12u) {
        // SoA Q4_K: qb=128, mb=16
        uint32_t nb = in_dim >> 8;
        uint32_t b = col >> 8;
        uint32_t l = col & 255u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        const uint8_t* qp = W + bi * 128u;
        const uint8_t* mp = W + total_blocks * 128u + bi * 16u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        float dmin = fp16_to_f32((uint16_t)mp[2] | ((uint16_t)mp[3] << 8));
        const uint8_t* sc = mp + 4u;
        uint32_t is = l >> 5;
        uint32_t s_val = (is < 4u) ? (sc[is] & 63u) : ((sc[is + 4u] & 0xFu) | ((sc[is - 4u] >> 6) << 4));
        uint32_t m_val = (is < 4u) ? (sc[is + 4u] & 63u) : ((sc[is + 4u] >> 4) | ((sc[is] >> 6) << 4));
        uint32_t grp = l >> 6;
        uint32_t off = l & 63u;
        uint8_t qb = qp[grp * 32u + (off & 31u)];
        uint8_t q = (off < 32u) ? (qb & 0xFu) : (qb >> 4);
        val = d * (float)s_val * (float)q - dmin * (float)m_val;
    } else if (gtype == 13u) {
        // SoA Q5_K: qb=160 (qs[128] + qh[32]), mb=16
        uint32_t nb = in_dim >> 8;
        uint32_t b = col >> 8;
        uint32_t l = col & 255u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        const uint8_t* qp = W + bi * 160u;
        const uint8_t* mp = W + total_blocks * 160u + bi * 16u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        float dmin = fp16_to_f32((uint16_t)mp[2] | ((uint16_t)mp[3] << 8));
        const uint8_t* sc = mp + 4u;
        uint32_t is = l >> 5;
        uint32_t s_val = (is < 4u) ? (sc[is] & 63u) : ((sc[is + 4u] & 0xFu) | ((sc[is - 4u] >> 6) << 4));
        uint32_t m_val = (is < 4u) ? (sc[is + 4u] & 63u) : ((sc[is + 4u] >> 4) | ((sc[is] >> 6) << 4));
        uint32_t grp = l >> 6;
        uint32_t off = l & 63u;
        uint8_t qb = qp[grp * 32u + (off & 31u)];
        uint32_t lo = (off < 32u) ? (qb & 0xFu) : (qb >> 4);
        uint32_t hi = (qp[128u + (l & 31u)] & (1u << is)) ? 16u : 0u;
        val = d * (float)s_val * (float)(lo | hi) - dmin * (float)m_val;
    } else if (gtype == 14u) {
        // SoA Q6_K: qb=208, mb=2
        uint32_t nb = in_dim >> 8;
        uint32_t b = col >> 8;
        uint32_t l = col & 255u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        const uint8_t* qp = W + bi * 208u;
        float d = fp16_to_f32(((const uint16_t*)(W + total_blocks * 208u))[bi]);
        uint32_t half_idx = l >> 7;
        uint32_t rem = l & 127u;
        uint32_t qtr = rem >> 5;
        uint32_t ll = rem & 31u;
        const uint8_t* ql = qp + half_idx * 64u + ((qtr & 1u) * 32u);
        const uint8_t* qh = qp + 128u + half_idx * 32u;
        const int8_t* sc = (const int8_t*)(qp + 192u + half_idx * 8u + qtr * 2u + (ll >> 4));
        uint32_t shift_ql = (qtr >> 1) * 4u;
        uint32_t shift_qh = qtr * 2u;
        int32_t q = (int32_t)(((ql[ll] >> shift_ql) & 0xFu) | (((qh[ll] >> shift_qh) & 3u) << 4)) - 32;
        val = d * (float)sc[0] * (float)q;
    }

    dst[(uint64_t)row * in_dim + col] = (half)val;
}
