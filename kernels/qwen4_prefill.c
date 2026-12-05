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
// 1. Exact FP32 LDS-Cached Parallel GDN Prefill (sub-chunk=16, 4x WGs = 128 WGs!)
// ============================================================================
// Grid: (32 V-heads, 4 v_tiles, 1) = 128 WGs (32 V-cols/WG = 8 V-cols/warp), Block: (128, 1, 1)
// LDS: Q[16, 128] (8 KB) + K[16, 128] (8 KB) + g[16] + beta[16] = 16.2 KB total
static __attribute__((address_space(3), loader_uninitialized)) float lds_gdn_q[16 * 128];
static __attribute__((address_space(3), loader_uninitialized)) float lds_gdn_k[16 * 128];
static __attribute__((address_space(3), loader_uninitialized)) float lds_wy_g[16];
static __attribute__((address_space(3), loader_uninitialized)) float lds_wy_beta[16];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_gdn_wy_chunk64_wmma(const float* __restrict__ qkvz,       // [T, 12288] (already conv+silu+l2norm)
                               const float* __restrict__ beta_alpha, // [T, 64]
                               const float* __restrict__ ssm_a_neg,  // [32]
                               const float* __restrict__ dt_bias,    // [32]
                               float* __restrict__ S,                // [32, 128, 128] col-major [h, v_col, k_row]
                               float* __restrict__ out,              // [T, 4096]
                               uint32_t T, uint32_t stride_qkvz) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();      // 0..31
    uint32_t v_tile = __builtin_amdgcn_workgroup_id_y(); // 0..3 (32 V-cols/WG)
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;   // 0..3 (8 V-cols/warp!)
    uint32_t lane = tid & 31u;  // 0..31 (4 k-elems/lane = 128)
    uint32_t qk_h = h & 15u;
    uint32_t v_base = v_tile * 32u + warp * 8u;

    float a_neg = ssm_a_neg[h];
    float bias = dt_bias ? dt_bias[h] : 0.0f;
    float* S_head = S + (uint64_t)h * (128u * 128u);

    // Keep all 8 V-columns of S in registers across the ENTIRE T-token chunk (read S ONCE, write S ONCE!)
    float s0[8], s1[8], s2[8], s3[8];
    for (uint32_t vc = 0; vc < 8u; vc++) {
        float* s_col = S_head + (uint64_t)(v_base + vc) * 128u;
        s0[vc] = s_col[lane];
        s1[vc] = s_col[lane + 32u];
        s2[vc] = s_col[lane + 64u];
        s3[vc] = s_col[lane + 96u];
    }

    for (uint32_t c0 = 0; c0 < T; c0 += 16u) {
        uint32_t clen = (T - c0 < 16u) ? (T - c0) : 16u;
        // Collaboratively preload Q[clen, 128] and K[clen, 128] into LDS (16 floats/thread!)
        for (uint32_t t = 0; t < clen; t++) {
            const float* row = qkvz + (uint64_t)(c0 + t) * stride_qkvz;
            lds_gdn_q[t * 128u + tid] = row[(uint64_t)qk_h * 128u + tid];
            lds_gdn_k[t * 128u + tid] = row[2048u + (uint64_t)qk_h * 128u + tid];
        }
        if (tid < clen) {
            const float* ba = beta_alpha + (uint64_t)(c0 + tid) * 64u;
            lds_wy_beta[tid] = fast_sigmoid(ba[h]);
            lds_wy_g[tid] = __builtin_expf(a_neg * fast_softplus(ba[32u + h] + bias));
        }
        LDS_BARRIER();

        for (uint32_t t = 0; t < clen; t++) {
            float al = lds_wy_g[t];
            float bt = lds_wy_beta[t];
            const float* qp = &lds_gdn_q[t * 128u];
            const float* kp = &lds_gdn_k[t * 128u];
            float q0 = qp[lane], q1 = qp[lane + 32u], q2 = qp[lane + 64u], q3 = qp[lane + 96u];
            float k0 = kp[lane], k1 = kp[lane + 32u], k2 = kp[lane + 64u], k3 = kp[lane + 96u];
            const float* vp = qkvz + (uint64_t)(c0 + t) * stride_qkvz + 4096u + (uint64_t)h * 128u + v_base;
            float* op = out + (uint64_t)(c0 + t) * 4096u + (uint64_t)h * 128u + v_base;

            for (uint32_t vc = 0; vc < 8u; vc++) {
                float r0 = s0[vc] * al, r1 = s1[vc] * al, r2 = s2[vc] * al, r3 = s3[vc] * al;
                float dot = r0 * k0 + r1 * k1 + r2 * k2 + r3 * k3;
                dot += __builtin_amdgcn_mov_dpp(dot, 0xB1, 0xf, 0xf, 1);
                dot += __builtin_amdgcn_mov_dpp(dot, 0x4E, 0xf, 0xf, 1);
                for (uint32_t sh = 4u; sh <= 16u; sh <<= 1) {
                    union { float f; int i; } u; u.f = dot;
                    u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ sh) << 2), u.i);
                    dot += u.f;
                }
                float delta = bt * (vp[vc] - dot);
                r0 += k0 * delta; r1 += k1 * delta; r2 += k2 * delta; r3 += k3 * delta;
                s0[vc] = r0; s1[vc] = r1; s2[vc] = r2; s3[vc] = r3;
                float od = r0 * q0 + r1 * q1 + r2 * q2 + r3 * q3;
                od += __builtin_amdgcn_mov_dpp(od, 0xB1, 0xf, 0xf, 1);
                od += __builtin_amdgcn_mov_dpp(od, 0x4E, 0xf, 0xf, 1);
                for (uint32_t sh = 4u; sh <= 16u; sh <<= 1) {
                    union { float f; int i; } u; u.f = od;
                    u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ sh) << 2), u.i);
                    od += u.f;
                }
                if (lane == 0u) op[vc] = od;
            }
        }
        LDS_BARRIER();
    }

    for (uint32_t vc = 0; vc < 8u; vc++) {
        float* s_col = S_head + (uint64_t)(v_base + vc) * 128u;
        s_col[lane] = s0[vc];
        s_col[lane + 32u] = s1[vc];
        s_col[lane + 64u] = s2[vc];
        s_col[lane + 96u] = s3[vc];
    }
}

// ============================================================================
// 2. Block-Sparse Zero-Shuffle Wave32 WMMA FlashAttention (QSA, head_dim = 256)
// ============================================================================
// Single-pass over KV! Grid: (ceil(T_q / 16), 2 KV heads, 4 d_qtrs) -> 64 WGs on C=128!
// Each WG computes 64 dims (4 chained 16x16x16 tiles) in 1 single pass (<= 72 VGPRs, 0 spills!)
static __attribute__((address_space(3), loader_uninitialized)) half  lds_fa_k[16 * 264]; // 16 KV pos x 256 (+8 pad)
static __attribute__((address_space(3), loader_uninitialized)) half  lds_fa_v[16 * 72];  // 16 KV pos x 64 (+8 pad)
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
    uint32_t kvh = __builtin_amdgcn_workgroup_id_y();  // 0..1
    uint32_t d_qtr = __builtin_amdgcn_workgroup_id_z(); // 0..3 (64 dims each)
    uint32_t d_base = d_qtr * 64u;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;  // 0..7 (each warp owns 1 of the 8 GQA Q heads!)
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t qh = kvh * 8u + warp;

    uint32_t max_kv = q_start_pos + ((q_blk + 16u < T_q) ? (q_blk + 16u) : T_q);
    uint32_t total_kv = (sel_blks && n_sel_blks > 0u) ? (n_sel_blks * 4u + (max_kv & 3u)) : max_kv;

    float m_row = -1e30f;
    float l_row = 0.0f;
    float8 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
    float8 acc2 = {0,0,0,0,0,0,0,0}, acc3 = {0,0,0,0,0,0,0,0};

    uint64_t total_blocks = (uint64_t)capacity * 16u;
    const uint16_t* k_dp = (const uint16_t*)(k_soa + total_blocks * (is_kvarn ? 8u : 16u));
    const uint16_t* v_dp = (const uint16_t*)(v_soa + total_blocks * (is_kvarn ? 8u : 16u));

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

                    if ((bi >> 1) == d_qtr) {
                        uint32_t bi_loc = bi & 1u;
                        float dv = fp16_to_f32(v_dp[blk_base + bi]);
                        uint8_t qv = v_soa[(blk_base + bi) * 16u + sub];
                        lds_fa_v[kp * 72u + bi_loc * 32u + sub]       = (half)(dv * (float)((int32_t)(qv & 0xFu) - 8));
                        lds_fa_v[kp * 72u + bi_loc * 32u + sub + 16u] = (half)(dv * (float)((int32_t)(qv >> 4) - 8));
                    }
                } else {
                    lds_fa_k[kp * 264u + bi * 32u + sub] = (half)0.0f;
                    lds_fa_k[kp * 264u + bi * 32u + sub + 16u] = (half)0.0f;
                    if ((bi >> 1) == d_qtr) {
                        uint32_t bi_loc = bi & 1u;
                        lds_fa_v[kp * 72u + bi_loc * 32u + sub] = (half)0.0f;
                        lds_fa_v[kp * 72u + bi_loc * 32u + sub + 16u] = (half)0.0f;
                    }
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

                    if ((d >> 6) == d_qtr) {
                        float dv = fp16_to_f32(v_dp[blk_base + bi]);
                        uint8_t bv = v_soa[(blk_base + bi) * 8u + (el >> 2)];
                        lds_fa_v[kp * 72u + (d & 63u)] = (half)(dv * ((float)((bv >> ((el & 3u) * 2u)) & 3u) - 1.5f));
                    }
                } else {
                    lds_fa_k[kp * 264u + d] = (half)0.0f;
                    if ((d >> 6) == d_qtr) lds_fa_v[kp * 72u + (d & 63u)] = (half)0.0f;
                }
            }
        }
        LDS_BARRIER();

        float8 s_tile = {0,0,0,0,0,0,0,0};
        #pragma clang loop unroll(disable)
        for (uint32_t dt = 0; dt < 256u; dt += 16u) {
            half8 k_vec = *(const half8*)(&lds_fa_k[lw * 264u + dt + lg * 8u]);
            half8 q_vec;
            uint32_t qi = q_blk + lw;
            const float* qp = (qi < T_q) ? (Q + ((uint64_t)qi * 16u + qh) * 256u + dt + lg * 8u) : 0;
            for (uint32_t j = 0; j < 8u; j++) {
                q_vec[j] = qp ? (half)qp[j] : (half)0.0f;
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

        half8 v0, v1, v2, v3;
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t r = (lg * 8u + j) * 72u;
            acc0[j] *= alpha; acc1[j] *= alpha; acc2[j] *= alpha; acc3[j] *= alpha;
            v0[j] = lds_fa_v[r + lw];
            v1[j] = lds_fa_v[r + 16u + lw];
            v2[j] = lds_fa_v[r + 32u + lw];
            v3[j] = lds_fa_v[r + 48u + lw];
        }
        acc0 = wmma_f16_16x16x16(v0, p_vec, acc0);
        acc1 = wmma_f16_16x16x16(v1, p_vec, acc1);
        acc2 = wmma_f16_16x16x16(v2, p_vec, acc2);
        acc3 = wmma_f16_16x16x16(v3, p_vec, acc3);
        LDS_BARRIER();
    }

    uint32_t qi = q_blk + lw;
    if (qi < T_q) {
        float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
        float* op = O + ((uint64_t)qi * 16u + qh) * 256u + d_base;
        const float* gp = Gate + ((uint64_t)qi * 16u + qh) * 256u + d_base;
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t d0 = lg * 8u + j;
            op[d0]       = (acc0[j] * inv_l) * fast_sigmoid(gp[d0]);
            op[d0 + 16u] = (acc1[j] * inv_l) * fast_sigmoid(gp[d0 + 16u]);
            op[d0 + 32u] = (acc2[j] * inv_l) * fast_sigmoid(gp[d0 + 32u]);
            op[d0 + 48u] = (acc3[j] * inv_l) * fast_sigmoid(gp[d0 + 48u]);
        }
    }
}

// ============================================================================
// 3. Wave32 FP16 & 1x128 Block-Scaled Double-K FP8 WMMA Dense + Grouped MoE GEMMs
// ============================================================================
static __attribute__((address_space(3), loader_uninitialized)) half lds_gm_a[64 * 40];
static __attribute__((address_space(3), loader_uninitialized)) half lds_gm_b[64 * 40];

// Vectorized uint4 Wave32 FP16 WMMA GEMM (M_tile=64, N_tile=64, K_tile=32, 4 Wave32 warps)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_gemm_f16_wmma(const half* __restrict__ A, // [M, K] FP16 (K multiple of 32)
                         const half* __restrict__ B, // [N, K] FP16 (K multiple of 32)
                         float* __restrict__ C,      // [M, N] FP32
                         uint32_t M, uint32_t N, uint32_t K) {
    uint32_t bm = __builtin_amdgcn_workgroup_id_y() * 64u;
    uint32_t bn = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t wm = (warp >> 1) * 32u;
    uint32_t wn = (warp & 1u) * 32u;

    float8 acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0};
    uint4 zero4 = {0,0,0,0};

    uint32_t r0_ld = tid >> 2;         // 0..31
    uint32_t r1_ld = r0_ld + 32u;      // 32..63
    uint32_t c_ld = (tid & 3u) << 3;   // 0, 8, 16, 24

    for (uint32_t k0 = 0; k0 < K; k0 += 32u) {
        *(uint4*)(&lds_gm_a[r0_ld * 40u + c_ld]) = (bm + r0_ld < M) ? *(const uint4*)(&A[(uint64_t)(bm + r0_ld) * K + k0 + c_ld]) : zero4;
        *(uint4*)(&lds_gm_a[r1_ld * 40u + c_ld]) = (bm + r1_ld < M) ? *(const uint4*)(&A[(uint64_t)(bm + r1_ld) * K + k0 + c_ld]) : zero4;
        *(uint4*)(&lds_gm_b[r0_ld * 40u + c_ld]) = (bn + r0_ld < N) ? *(const uint4*)(&B[(uint64_t)(bn + r0_ld) * K + k0 + c_ld]) : zero4;
        *(uint4*)(&lds_gm_b[r1_ld * 40u + c_ld]) = (bn + r1_ld < N) ? *(const uint4*)(&B[(uint64_t)(bn + r1_ld) * K + k0 + c_ld]) : zero4;
        LDS_BARRIER();
        for (uint32_t ks = 0; ks < 32u; ks += 16u) {
            half8 a0 = *(const half8*)(&lds_gm_a[(wm + lw) * 40u + ks + lg * 8u]);
            half8 a1 = *(const half8*)(&lds_gm_a[(wm + 16u + lw) * 40u + ks + lg * 8u]);
            half8 b0 = *(const half8*)(&lds_gm_b[(wn + lw) * 40u + ks + lg * 8u]);
            half8 b1 = *(const half8*)(&lds_gm_b[(wn + 16u + lw) * 40u + ks + lg * 8u]);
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

// Small-N Wave32 FP16 WMMA GEMM (M_tile=32, N_tile=32, K_tile=32, 4 warps = 16x16/warp)
// Fills all 32 CUs for small N (e.g. hc_down N=260 -> 36 WGs, router N=256 -> 32 WGs, shexp N=512 -> 64 WGs!)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_gemm_f16_wmma_sm(const half* __restrict__ A,
                            const half* __restrict__ B,
                            float* __restrict__ C,
                            uint32_t M, uint32_t N, uint32_t K) {
    uint32_t bm = __builtin_amdgcn_workgroup_id_y() * 32u;
    uint32_t bn = __builtin_amdgcn_workgroup_id_x() * 32u;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t wm = (warp >> 1) * 16u;
    uint32_t wn = (warp & 1u) * 16u;

    float8 acc = {0,0,0,0,0,0,0,0};
    uint4 zero4 = {0,0,0,0};
    uint32_t r_ld = tid >> 2;        // 0..31
    uint32_t c_ld = (tid & 3u) << 3; // 0, 8, 16, 24

    for (uint32_t k0 = 0; k0 < K; k0 += 32u) {
        *(uint4*)(&lds_gm_a[r_ld * 40u + c_ld]) = (bm + r_ld < M) ? *(const uint4*)(&A[(uint64_t)(bm + r_ld) * K + k0 + c_ld]) : zero4;
        *(uint4*)(&lds_gm_b[r_ld * 40u + c_ld]) = (bn + r_ld < N) ? *(const uint4*)(&B[(uint64_t)(bn + r_ld) * K + k0 + c_ld]) : zero4;
        LDS_BARRIER();
        for (uint32_t ks = 0; ks < 32u; ks += 16u) {
            half8 a0 = *(const half8*)(&lds_gm_a[(wm + lw) * 40u + ks + lg * 8u]);
            half8 b0 = *(const half8*)(&lds_gm_b[(wn + lw) * 40u + ks + lg * 8u]);
            acc = wmma_f16_16x16x16(a0, b0, acc);
        }
        LDS_BARRIER();
    }

    uint32_t c0 = bn + wn + lw;
    for (uint32_t j = 0; j < 8u; j++) {
        uint32_t r0 = bm + wm + lg * 8u + j;
        if (r0 < M && c0 < N) C[(uint64_t)r0 * N + c0] = acc[j];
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
// Vectorized FP32 -> FP16 cast (4 elems/thread)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, uint32_t n) {
    uint32_t i4 = (__builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x()) << 2;
    if (i4 + 3u < n) {
        dst[i4 + 0u] = (half)src[i4 + 0u];
        dst[i4 + 1u] = (half)src[i4 + 1u];
        dst[i4 + 2u] = (half)src[i4 + 2u];
        dst[i4 + 3u] = (half)src[i4 + 3u];
    } else {
        for (uint32_t j = 0; j < 4u && i4 + j < n; j++) dst[i4 + j] = (half)src[i4 + j];
    }
}

// Fused SwiGLU FP32 [T, 9, ffn] -> FP16 [T, 9, ffn] for Wave32 WMMA MoE down projection
// Grid: (ceil(T * 9 * ffn / 256), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_swiglu_to_f16(const float* __restrict__ gate,
                         const float* __restrict__ up,
                         half* __restrict__ dst, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i < n) {
        float g = gate[i];
        dst[i] = (half)((g / (1.0f + __builtin_expf(-g))) * up[i]);
    }
}

// Grouped 256-Expert MoE Wave32 FP16 WMMA with Inline LDS IQ3_S / IQ3_XXS Dequant (0 extra VRAM!)
// Tile: M_tile=32, N_tile=64, K_tile=32 (4 Wave32 warps = 32x16/warp -> <= 88 VGPRs, 0 spills!)
// Grid: (N / 64, 256, 1), Block: (128, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_moe_grid[512];

static inline half8 unpack_iq3_8(uint32_t g0, uint32_t s0, uint32_t g1, uint32_t s1, float dl) {
    half8 v;
    v[0] = (half)((s0 & 1u) ? -(dl * (float)(g0 & 0xFFu)) : (dl * (float)(g0 & 0xFFu)));
    v[1] = (half)((s0 & 2u) ? -(dl * (float)((g0 >> 8) & 0xFFu)) : (dl * (float)((g0 >> 8) & 0xFFu)));
    v[2] = (half)((s0 & 4u) ? -(dl * (float)((g0 >> 16) & 0xFFu)) : (dl * (float)((g0 >> 16) & 0xFFu)));
    v[3] = (half)((s0 & 8u) ? -(dl * (float)((g0 >> 24) & 0xFFu)) : (dl * (float)((g0 >> 24) & 0xFFu)));
    v[4] = (half)((s1 & 1u) ? -(dl * (float)(g1 & 0xFFu)) : (dl * (float)(g1 & 0xFFu)));
    v[5] = (half)((s1 & 2u) ? -(dl * (float)((g1 >> 8) & 0xFFu)) : (dl * (float)((g1 >> 8) & 0xFFu)));
    v[6] = (half)((s1 & 4u) ? -(dl * (float)((g1 >> 16) & 0xFFu)) : (dl * (float)((g1 >> 16) & 0xFFu)));
    v[7] = (half)((s1 & 8u) ? -(dl * (float)((g1 >> 24) & 0xFFu)) : (dl * (float)((g1 >> 24) & 0xFFu)));
    return v;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void qwen4_moe_grouped_iq3_wmma(const uint8_t* __restrict__ W_exps,    // SoA IQ3_S (21) or IQ3_XXS (18)
                                const half* __restrict__ A_f16,        // [T, K] or [T, 9, K] FP16
                                const uint32_t* __restrict__ exp_off,  // [256]
                                const uint32_t* __restrict__ exp_cnt,  // [256]
                                const uint32_t* __restrict__ pair_tok, // [8*T]
                                const uint32_t* __restrict__ pair_slot,// [8*T]
                                float* __restrict__ Y,                 // [T, 9, N] FP32
                                uint32_t N, uint32_t K, uint32_t n_experts,
                                uint32_t gtype_exp, uint32_t x_per_slot) {
    uint32_t e = __builtin_amdgcn_workgroup_id_y(); // 0..255
    uint32_t cnt = exp_cnt[e];
    if (cnt == 0u) return;

    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    if (gtype_exp == 21u) {
        lds_moe_grid[tid] = iq3s_grid[tid];
        lds_moe_grid[tid + 128u] = iq3s_grid[tid + 128u];
        lds_moe_grid[tid + 256u] = iq3s_grid[tid + 256u];
        lds_moe_grid[tid + 384u] = iq3s_grid[tid + 384u];
    } else {
        lds_moe_grid[tid] = iq3xxs_grid[tid];
        lds_moe_grid[tid + 128u] = iq3xxs_grid[tid + 128u];
    }
    LDS_BARRIER();

    uint32_t off = exp_off[e];
    uint32_t bn = __builtin_amdgcn_workgroup_id_x() * 64u;
    uint32_t warp = tid >> 5;  // 0..3 -> wn = warp * 16
    uint32_t lane = tid & 31u;
    uint32_t lw = lane & 15u;
    uint32_t lg = lane >> 4;
    uint32_t wn = warp * 16u;

    uint32_t nb = K >> 8;
    uint32_t mb = (gtype_exp == 21u) ? 14u : 2u;
    uint64_t total_blocks = (uint64_t)n_experts * N * nb;
    const uint8_t* mp_base = W_exps + total_blocks * 96u;

    uint32_t r_b = tid >> 1;      // 0..63 (row within N_tile=64)
    uint32_t h_sub = tid & 1u;    // 0: elems 0..15, 1: elems 16..31
    uint32_t n_row = bn + r_b;
    uint64_t grow = (uint64_t)e * N + n_row;
    const uint8_t* qp_row = W_exps + (grow * nb) * 96u;
    const uint8_t* mp_row = mp_base + (grow * nb) * mb;

    uint32_t ra = tid >> 2;        // 0..31 (32 rows of A!)
    uint32_t ca = (tid & 3u) << 3; // 0, 8, 16, 24
    uint4 zero4 = {0,0,0,0};

    for (uint32_t bm = 0; bm < cnt; bm += 32u) {
        float8 acc0 = {0,0,0,0,0,0,0,0};
        float8 acc1 = {0,0,0,0,0,0,0,0};
        for (uint32_t k0 = 0; k0 < K; k0 += 32u) {
            // 1. Load A_f16[32, 32] into lds_gm_a[32 * 40] (all 128 threads: 1 uint4/thread!)
            if (bm + ra < cnt) {
                uint32_t tok = pair_tok[off + bm + ra];
                uint64_t a_off = x_per_slot
                    ? (((uint64_t)tok * 9u + pair_slot[off + bm + ra]) * K + k0 + ca)
                    : ((uint64_t)tok * K + k0 + ca);
                *(uint4*)(&lds_gm_a[ra * 40u + ca]) = *(const uint4*)(&A_f16[a_off]);
            } else {
                *(uint4*)(&lds_gm_a[ra * 40u + ca]) = zero4;
            }

            // 2. Dequantize 1 sub-block (32 elems) of B[64, 32] -> 2 vectorized half8 LDS stores!
            half* b_dst = &lds_gm_b[r_b * 40u + h_sub * 16u];
            if (n_row < N) {
                uint32_t b = k0 >> 8;
                uint32_t sub = (k0 >> 5) & 7u;
                const uint8_t* qp = qp_row + (uint64_t)b * 96u;
                uint32_t q4 = *(const uint32_t*)(qp + sub * 8u + h_sub * 4u);
                if (gtype_exp == 21u) {
                    const uint8_t* mp = mp_row + (uint64_t)b * 14u;
                    float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
                    uint32_t qh = mp[2u + sub];
                    uint32_t scb = mp[10u + (sub >> 1)];
                    float dl = d * (1.0f + 2.0f * (float)((sub & 1u) ? (scb >> 4) : (scb & 0xFu)));
                    uint32_t sgn = *(const uint16_t*)(qp + 64u + sub * 4u + h_sub * 2u);
                    uint32_t sh = h_sub ? 4u : 8u;
                    *(half8*)(b_dst + 0u) = unpack_iq3_8(
                        lds_moe_grid[(q4 & 0xFFu) | ((qh << sh) & 256u)], sgn & 15u,
                        lds_moe_grid[((q4 >> 8) & 0xFFu) | ((qh << (sh-1u)) & 256u)], (sgn >> 4) & 15u, dl);
                    *(half8*)(b_dst + 8u) = unpack_iq3_8(
                        lds_moe_grid[((q4 >> 16) & 0xFFu) | ((qh << (sh-2u)) & 256u)], (sgn >> 8) & 15u,
                        lds_moe_grid[((q4 >> 24) & 0xFFu) | ((qh << (sh-3u)) & 256u)], (sgn >> 12) & 15u, dl);
                } else {
                    float d = fp16_to_f32(((const uint16_t*)mp_row)[b]);
                    uint32_t aux = *(const uint32_t*)(qp + 64u + sub * 4u);
                    float dl = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                    uint32_t sh = h_sub ? 14u : 0u;
                    uint8_t sa = ksigns_iq2xs[(aux >> sh) & 127u];
                    uint8_t sb = ksigns_iq2xs[(aux >> (sh + 7u)) & 127u];
                    *(half8*)(b_dst + 0u) = unpack_iq3_8(
                        lds_moe_grid[q4 & 0xFFu], sa & 15u,
                        lds_moe_grid[(q4 >> 8) & 0xFFu], sa >> 4, dl);
                    *(half8*)(b_dst + 8u) = unpack_iq3_8(
                        lds_moe_grid[(q4 >> 16) & 0xFFu], sb & 15u,
                        lds_moe_grid[(q4 >> 24) & 0xFFu], sb >> 4, dl);
                }
            } else {
                *(uint4*)(b_dst + 0u) = zero4;
                *(uint4*)(b_dst + 8u) = zero4;
            }
            LDS_BARRIER();

            // 3. Wave32 FP16 WMMA (2 K-steps of 16, 2 M-tiles of 16)
            for (uint32_t ks = 0; ks < 32u; ks += 16u) {
                half8 a0 = *(const half8*)(&lds_gm_a[lw * 40u + ks + lg * 8u]);
                half8 a1 = *(const half8*)(&lds_gm_a[(16u + lw) * 40u + ks + lg * 8u]);
                half8 b0 = *(const half8*)(&lds_gm_b[(wn + lw) * 40u + ks + lg * 8u]);
                acc0 = wmma_f16_16x16x16(a0, b0, acc0);
                acc1 = wmma_f16_16x16x16(a1, b0, acc1);
            }
            LDS_BARRIER();
        }

        uint32_t col = bn + wn + lw;
        if (col < N) {
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t m0 = bm + lg * 8u + j;
                if (m0 < cnt) {
                    Y[((uint64_t)pair_tok[off + m0] * 9u + pair_slot[off + m0]) * N + col] = acc0[j];
                }
                uint32_t m1 = m0 + 16u;
                if (m1 < cnt) {
                    Y[((uint64_t)pair_tok[off + m1] * 9u + pair_slot[off + m1]) * N + col] = acc1[j];
                }
            }
        }
    }
}

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

// Vectorized 8-elem/thread SoA dense weight [out_dim, in_dim] -> FP16 [out_dim, in_dim] (16-byte coalesced writes!)
// Grid: (ceil(out_dim * (in_dim / 8) / 256), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_dequant_soa_to_f16(const uint8_t* __restrict__ W,
                              half* __restrict__ dst,
                              uint32_t out_dim, uint32_t in_dim, uint32_t gtype) {
    uint32_t gpr = in_dim >> 3;
    uint64_t gid = (uint64_t)__builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint64_t total_g = (uint64_t)out_dim * gpr;
    if (gid >= total_g) return;
    uint32_t row = (uint32_t)(gid / gpr);
    uint32_t col = (uint32_t)(gid - (uint64_t)row * gpr) << 3;
    half8 out_v;

    if (gtype == 30u) {
        uint4 wv = *(const uint4*)(W + ((uint64_t)row * in_dim + col) * 2u);
        out_v[0] = (half)bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
        out_v[1] = (half)bf16_to_f32((uint16_t)(wv.x >> 16));
        out_v[2] = (half)bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
        out_v[3] = (half)bf16_to_f32((uint16_t)(wv.y >> 16));
        out_v[4] = (half)bf16_to_f32((uint16_t)(wv.z & 0xFFFFu));
        out_v[5] = (half)bf16_to_f32((uint16_t)(wv.z >> 16));
        out_v[6] = (half)bf16_to_f32((uint16_t)(wv.w & 0xFFFFu));
        out_v[7] = (half)bf16_to_f32((uint16_t)(wv.w >> 16));
    } else if (gtype == 8u) {
        uint32_t nb = in_dim >> 5;
        uint32_t b = col >> 5;
        uint32_t l = col & 31u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        float d = fp16_to_f32(((const uint16_t*)(W + total_blocks * 32u))[bi]);
        const int8_t* qp = (const int8_t*)(W + bi * 32u + l);
        for (uint32_t k = 0; k < 8u; k++) out_v[k] = (half)(d * (float)qp[k]);
    } else if (gtype == 2u) {
        uint32_t nb = in_dim >> 5;
        uint32_t b = col >> 5;
        uint32_t l = col & 31u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        float d = fp16_to_f32(((const uint16_t*)(W + total_blocks * 16u))[bi]);
        const uint8_t* qp = W + bi * 16u + (l & 15u);
        uint32_t hi = (l >= 16u) ? 4u : 0u;
        for (uint32_t k = 0; k < 8u; k++) out_v[k] = (half)(d * (float)((int32_t)((qp[k] >> hi) & 0xFu) - 8));
    } else if (gtype == 20u) {
        uint32_t nb = in_dim >> 5;
        uint32_t b = col >> 5;
        uint32_t l = col & 31u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        float d = fp16_to_f32(((const uint16_t*)(W + total_blocks * 16u))[bi]);
        const uint8_t* qp = W + bi * 16u + (l & 15u);
        uint32_t hi = (l >= 16u) ? 4u : 0u;
        for (uint32_t k = 0; k < 8u; k++) out_v[k] = (half)(d * (float)kvalues_iq4nl[(qp[k] >> hi) & 0xFu]);
    } else if (gtype == 12u) {
        uint32_t nb = in_dim >> 8;
        uint32_t b = col >> 8;
        uint32_t l = col & 255u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        const uint8_t* qp = W + bi * 128u;
        uint4 m4 = *(const uint4*)(W + total_blocks * 128u + bi * 16u);
        float d = fp16_to_f32((uint16_t)(m4.x & 0xFFFFu));
        float dmin = fp16_to_f32((uint16_t)(m4.x >> 16));
        uint32_t is = l >> 5;
        uint32_t s_val, m_val;
        if (is < 4u) {
            s_val = (m4.y >> (is * 8u)) & 63u;
            m_val = (m4.z >> (is * 8u)) & 63u;
        } else {
            uint32_t s4 = is - 4u;
            uint32_t sc8 = (m4.w >> (s4 * 8u)) & 0xFFu;
            s_val = (sc8 & 0xFu) | ((((m4.y >> (s4 * 8u)) & 0xFFu) >> 6) << 4);
            m_val = (sc8 >> 4) | ((((m4.z >> (s4 * 8u)) & 0xFFu) >> 6) << 4);
        }
        float ds = d * (float)s_val;
        float dm = dmin * (float)m_val;
        uint32_t grp = l >> 6;
        uint32_t off = l & 63u;
        uint32_t hi = (off >= 32u) ? 4u : 0u;
        const uint8_t* qb = qp + grp * 32u + (off & 31u);
        for (uint32_t k = 0; k < 8u; k++) out_v[k] = (half)(ds * (float)((qb[k] >> hi) & 0xFu) - dm);
    } else if (gtype == 13u) {
        uint32_t nb = in_dim >> 8;
        uint32_t b = col >> 8;
        uint32_t l = col & 255u;
        uint64_t total_blocks = (uint64_t)out_dim * nb;
        uint64_t bi = (uint64_t)row * nb + b;
        const uint8_t* qp = W + bi * 160u;
        uint4 m4 = *(const uint4*)(W + total_blocks * 160u + bi * 16u);
        float d = fp16_to_f32((uint16_t)(m4.x & 0xFFFFu));
        float dmin = fp16_to_f32((uint16_t)(m4.x >> 16));
        uint32_t is = l >> 5;
        uint32_t s_val, m_val;
        if (is < 4u) {
            s_val = (m4.y >> (is * 8u)) & 63u;
            m_val = (m4.z >> (is * 8u)) & 63u;
        } else {
            uint32_t s4 = is - 4u;
            uint32_t sc8 = (m4.w >> (s4 * 8u)) & 0xFFu;
            s_val = (sc8 & 0xFu) | ((((m4.y >> (s4 * 8u)) & 0xFFu) >> 6) << 4);
            m_val = (sc8 >> 4) | ((((m4.z >> (s4 * 8u)) & 0xFFu) >> 6) << 4);
        }
        float ds = d * (float)s_val;
        float dm = dmin * (float)m_val;
        uint32_t grp = l >> 6;
        uint32_t off = l & 63u;
        uint32_t hi = (off >= 32u) ? 4u : 0u;
        const uint8_t* qb = qp + grp * 32u + (off & 31u);
        const uint8_t* qh = qp + 128u + (l & 31u);
        uint32_t hmask = 1u << is;
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t q = ((qb[k] >> hi) & 0xFu) | ((qh[k] & hmask) ? 16u : 0u);
            out_v[k] = (half)(ds * (float)q - dm);
        }
    } else if (gtype == 14u) {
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
        const uint8_t* ql = qp + half_idx * 64u + ((qtr & 1u) * 32u) + ll;
        const uint8_t* qh = qp + 128u + half_idx * 32u + ll;
        float ds = d * (float)((const int8_t*)(qp + 192u + half_idx * 8u + qtr * 2u + (ll >> 4)))[0];
        uint32_t shift_ql = (qtr >> 1) * 4u;
        uint32_t shift_qh = qtr * 2u;
        for (uint32_t k = 0; k < 8u; k++) {
            int32_t q = (int32_t)(((ql[k] >> shift_ql) & 0xFu) | (((qh[k] >> shift_qh) & 3u) << 4)) - 32;
            out_v[k] = (half)(ds * (float)q);
        }
    } else {
        for (uint32_t k = 0; k < 8u; k++) out_v[k] = (half)0.0f;
    }

    *(half8*)(&dst[(uint64_t)row * in_dim + col]) = out_v;
}
