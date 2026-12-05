typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef _Float16 half;
typedef float float4 __attribute__((ext_vector_type(4)));
typedef uint32_t uint4 __attribute__((ext_vector_type(4)));

#define LDS_BARRIER() do { \
    __asm__ volatile("s_wait_dscnt 0" ::: "memory"); \
    __builtin_amdgcn_s_barrier(); \
} while (0)

#include "qwen4_tables.h"

typedef struct {
    float d;
    float s;
    int8_t qs[32];
} block_q8_1_exact; // 40 bytes

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; half f; } v;
    v.u = h;
    return (float)v.f;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    union { uint16_t u; half f; } v;
    v.f = (half)f;
    return v.u;
}

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

// IEEE-like FP8 E4M3FN (bias=7, max=448.0) software pack/unpack for QSA indexer cache
static inline uint8_t f32_to_fp8_e4m3(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t sign = (v.u >> 24) & 0x80u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.001953125f) return (uint8_t)sign;
    union { float f; uint32_t u; } a;
    a.f = ax;
    int32_t exp = (int32_t)((a.u >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = (a.u >> 20) & 0x7u;
    if (exp <= 0) {
        uint32_t sub = (uint32_t)(ax * 512.0f + 0.5f);
        if (sub > 7u) sub = 7u;
        return (uint8_t)(sign | sub);
    }
    if (exp >= 15) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint32_t)exp << 3) | mant);
}

static inline float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    if (exp == 0) {
        float val = (float)mant * 0.001953125f;
        return sign ? -val : val;
    }
    uint32_t fexp = (exp + 120u) << 23;
    uint32_t fmant = mant << 20;
    union { uint32_t u; float f; } v;
    v.u = sign | fexp | fmant;
    return v.f;
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __builtin_expf(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + __builtin_expf(-x));
}

static inline float fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return __builtin_expf(x);
    return __builtin_logf(1.0f + __builtin_expf(x));
}

static inline float w64_sum(float v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, 1);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, 1);
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    for (uint32_t s = 4; s <= 32; s <<= 1) {
        union { float f; int i; } u;
        u.f = v;
        u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ s) << 2), u.i);
        v += u.f;
    }
    return v;
}

static inline float subwave8_sum(float v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, 1);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, 1);
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    union { float f; int i; } u;
    u.f = v;
    u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) << 2), u.i);
    return v + u.f;
}

static inline float subwave4_sum(float v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, 1);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, 1);
    return v;
}

static inline float subwave32_max(float v) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    for (uint32_t s = 1; s <= 16; s <<= 1) {
        union { float f; int i; } u;
        u.f = v;
        u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ s) << 2), u.i);
        if (u.f > v) v = u.f;
    }
    return v;
}

static inline float subwave32_sum(float v) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    for (uint32_t s = 1; s <= 16; s <<= 1) {
        union { float f; int i; } u;
        u.f = v;
        u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ s) << 2), u.i);
        v += u.f;
    }
    return v;
}

static inline void q8_1_store_sub32(float val, uint32_t tid, block_q8_1_exact* dst) {
    float aval = (val < 0.0f) ? -val : val;
    float amax = subwave32_max(aval);
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    float qf = val * id;
    int32_t qi = (int32_t)(qf + (qf >= 0.0f ? 0.5f : -0.5f));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    float s = subwave32_sum((float)qi) * d;
    uint32_t sub = tid & 31u;
    dst->qs[sub] = (int8_t)qi;
    if (sub == 0) {
        dst->d = d;
        dst->s = s;
    }
}

// ============================================================================
// 1. Embedding Lookup & Broadcast into 4-Stream Hyper-Connections R[4, 2048]
// ============================================================================
// gtype: 0=F32, 1=F16, 30=BF16, 8=Q8_0, 12=Q4_K, 14=Q6_K, 20=IQ4_NL
// Grid: (ceil(dim / 256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_embed_init_hc_f32(const uint8_t* __restrict__ embd,
                             const uint32_t* __restrict__ tok_ids,
                             float* __restrict__ R_out, // [M, hc_count, dim]
                             uint32_t dim, uint32_t hc_count, uint32_t gtype) {
    uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (d >= dim) return;
    uint64_t row = (uint64_t)tok_ids[m];
    float val = 0.0f;

    if (gtype == 0u) {
        val = ((const float*)embd)[row * dim + d];
    } else if (gtype == 1u) {
        val = fp16_to_f32(((const uint16_t*)embd)[row * dim + d]);
    } else if (gtype == 30u) {
        val = bf16_to_f32(((const uint16_t*)embd)[row * dim + d]);
    } else if (gtype == 8u) {
        uint32_t nb = dim >> 5;
        uint32_t b = d >> 5;
        uint32_t l = d & 31u;
        const uint8_t* blk = embd + (row * nb + b) * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        val = fp16_to_f32(dh) * (float)((int8_t)blk[2u + l]);
    } else if (gtype == 20u) {
        uint32_t nb = dim >> 5;
        uint32_t b = d >> 5;
        uint32_t l = d & 31u;
        const uint8_t* blk = embd + (row * nb + b) * 18u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint8_t q = blk[2u + (l & 15u)];
        uint8_t nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
        val = fp16_to_f32(dh) * (float)kvalues_iq4nl[nib];
    } else if (gtype == 12u) {
        uint32_t nb = dim >> 8;
        uint32_t b = d >> 8;
        uint32_t l = d & 255u;
        const uint8_t* blk = embd + (row * nb + b) * 144u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint16_t dmh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        const uint8_t* sc = blk + 4u;
        const uint8_t* qs = blk + 16u;
        uint32_t is = l >> 5; // 0..7
        uint32_t s_val, m_val;
        if (is < 4u) {
            s_val = sc[is] & 63u;
            m_val = sc[is + 4u] & 63u;
        } else {
            s_val = (sc[is + 4u] & 0xFu) | ((sc[is - 4u] >> 6) << 4);
            m_val = (sc[is + 4u] >> 4) | ((sc[is] >> 6) << 4);
        }
        uint32_t grp = l >> 6; // 0..3
        uint32_t off = l & 63u;
        uint8_t qb = qs[grp * 32u + (off & 31u)];
        uint8_t q = (off < 32u) ? (qb & 0xFu) : (qb >> 4);
        val = fp16_to_f32(dh) * (float)s_val * (float)q - fp16_to_f32(dmh) * (float)m_val;
    } else if (gtype == 14u) {
        uint32_t nb = dim >> 8;
        uint32_t b = d >> 8;
        uint32_t l = d & 255u;
        const uint8_t* blk = embd + (row * nb + b) * 210u;
        uint32_t half_idx = l >> 7;
        uint32_t rem = l & 127u;
        uint32_t qtr = rem >> 5;
        uint32_t ll = rem & 31u;
        const uint8_t* ql = blk + half_idx * 64u + ((qtr & 1u) * 32u);
        const uint8_t* qh = blk + 128u + half_idx * 32u;
        const int8_t* sc = (const int8_t*)(blk + 192u + half_idx * 8u + qtr * 2u + (ll >> 4));
        uint16_t dh = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
        uint32_t shift_ql = (qtr >> 1) * 4u;
        uint32_t shift_qh = qtr * 2u;
        int32_t q = (int32_t)(((ql[ll] >> shift_ql) & 0xFu) | (((qh[ll] >> shift_qh) & 3u) << 4)) - 32;
        val = fp16_to_f32(dh) * (float)sc[0] * (float)q;
    }

    for (uint32_t s = 0; s < hc_count; s++) {
        R_out[((uint64_t)m * hc_count + s) * dim + d] = val;
    }
}

// ============================================================================
// 2. 4-Stream Gated Residual / Hyper-Connections (HC)
// ============================================================================
static __attribute__((address_space(3), loader_uninitialized)) float lds_hc_rn[4];

// Fused HC RMSNorm across 4 streams -> flattened f[M, 4*dim] + Q8_1 f_q8[M, 4*dim/32]
// Grid: (hc_count, M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void hc_norm_q8_1_f32(const float* __restrict__ R,
                      const float* __restrict__ w_norm, // [hc_count, dim]
                      float* __restrict__ f_out,        // [M, hc_count * dim]
                      block_q8_1_exact* __restrict__ f_q8,
                      uint32_t dim, uint32_t hc_count, float eps, uint32_t zero_centered) {
    uint32_t s = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const float* xr = R + ((uint64_t)m * hc_count + s) * dim;
    const float* wr = w_norm + (uint64_t)s * dim;
    float* fr = f_out + ((uint64_t)m * hc_count + s) * dim;
    uint32_t nb = dim >> 5;
    block_q8_1_exact* qr = f_q8 + ((uint64_t)m * hc_count + s) * nb;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = w64_sum(ss);
    if ((tid & 63u) == 0u) lds_hc_rn[tid >> 6] = ss;
    LDS_BARRIER();
    float tot = lds_hc_rn[0] + lds_hc_rn[1] + lds_hc_rn[2] + lds_hc_rn[3];
    float inv = __builtin_amdgcn_rsqf(tot / (float)dim + eps);

    for (uint32_t b = (tid >> 5); b < nb; b += 8u) {
        uint32_t idx = (b << 5) + (tid & 31u);
        float w = wr[idx] + (zero_centered ? 1.0f : 0.0f);
        float val = xr[idx] * inv * w;
        fr[idx] = val;
        q8_1_store_sub32(val, tid, &qr[b]);
    }
}

// HC down activation + inject sigmoid:
//   a[i] = SiLU(down_inj[i] / 4.0) for i in 0..lowrank-1 -> quantized to Q8_1
//   inj[s] = 2.0 * sigmoid(down_inj[lowrank + s] / 4.0) for s in 0..hc_count-1
// Grid: (1, M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void hc_down_act_q8_1_f32(const float* __restrict__ down_inj,
                          float* __restrict__ a_out,
                          block_q8_1_exact* __restrict__ a_q8,
                          float* __restrict__ inj_out,
                          uint32_t lowrank, uint32_t hc_count, uint32_t stride_in) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    const float* src = down_inj + (uint64_t)m * stride_in;
    float* ao = a_out + (uint64_t)m * lowrank;
    block_q8_1_exact* aq = a_q8 + (uint64_t)m * (lowrank >> 5);
    float* io = inj_out + (uint64_t)m * hc_count;

    if (tid < lowrank) {
        float v = fast_silu(src[tid] * 0.25f);
        ao[tid] = v;
        q8_1_store_sub32(v, tid, &aq[tid >> 5]);
    }
    if (tid < hc_count && stride_in >= lowrank + hc_count) {
        io[tid] = 2.0f * fast_sigmoid(src[lowrank + tid] * 0.25f);
    }
}

// HC up mix: x[d] = 0.25 * sum_{s=0..3} sigmoid(up[s, d]) * N[s, d] -> FP32 + Q8_1
// Grid: (ceil(dim / 256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void hc_up_mix_q8_1_f32(const float* __restrict__ up_logits, // [M, hc_count, dim]
                        const float* __restrict__ f_norm,    // [M, hc_count, dim]
                        float* __restrict__ x_out,           // [M, dim]
                        block_q8_1_exact* __restrict__ x_q8,
                        uint32_t dim, uint32_t hc_count) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + tid;
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (d >= dim) return;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; s++) {
        uint64_t idx = ((uint64_t)m * hc_count + s) * dim + d;
        acc += fast_sigmoid(up_logits[idx]) * f_norm[idx];
    }
    float val = acc * (1.0f / (float)hc_count);
    x_out[(uint64_t)m * dim + d] = val;
    if (x_q8) {
        q8_1_store_sub32(val, tid, &x_q8[(uint64_t)m * (dim >> 5) + (d >> 5)]);
    }
}

// Fused HC up Q8_0 GEMV + sigmoid mix + Q8_1 quantize (hoisted across M <= 4 so W_up is read ONCE!)
// Grid: (dim / 32, 1, 1), Block: (256, 1, 1) — 32 output cols/WG = 1 exact Q8_1 block!
static __attribute__((address_space(3), loader_uninitialized)) float lds_hc_up_out[4 * 32];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void hc_up_mix_gemv_q8_0_q8_1(const uint8_t* __restrict__ W_up,       // SoA Q8_0 [4*dim, 256]
                              const block_q8_1_exact* __restrict__ A, // [M, 8] Q8_1
                              const float* __restrict__ f_norm,       // [M, 4, dim]
                              float* __restrict__ x_out,              // [M, dim]
                              block_q8_1_exact* __restrict__ x_q8,    // [M, dim/32]
                              uint32_t M, uint32_t dim, uint32_t hc_count, uint32_t lowrank) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub = tid & 7u;       // 0..7 -> block b (when lowrank == 256, nb == 8)
    uint32_t col_in_wg = tid >> 3; // 0..31
    uint32_t wg_x = __builtin_amdgcn_workgroup_id_x();
    uint32_t d = wg_x * 32u + col_in_wg;
    if (d >= dim) return;

    uint32_t nb = lowrank >> 5;
    uint64_t total_blocks = (uint64_t)hc_count * dim * nb;
    const uint4* qp_base = (const uint4*)W_up;
    const uint16_t* dp_base = (const uint16_t*)(W_up + total_blocks * 32u);

    float mix_acc[4] = {0,0,0,0};
    for (uint32_t s = 0; s < hc_count; s++) {
        uint64_t row = (uint64_t)s * dim + d;
        float dot[4] = {0,0,0,0};
        for (uint32_t b = sub; b < nb; b += 8u) {
            uint64_t bi = row * nb + b;
            float wd = fp16_to_f32(dp_base[bi]);
            uint4 w0 = qp_base[bi * 2u + 0u];
            uint4 w1 = qp_base[bi * 2u + 1u];
            for (uint32_t m = 0; m < M; m++) {
                const block_q8_1_exact* xb = A + (uint64_t)m * nb + b;
                const int32_t* x4 = (const int32_t*)xb->qs;
                int32_t idot = 0;
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.x, 1, x4[0], idot, 0);
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.y, 1, x4[1], idot, 0);
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.z, 1, x4[2], idot, 0);
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.w, 1, x4[3], idot, 0);
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.x, 1, x4[4], idot, 0);
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.y, 1, x4[5], idot, 0);
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.z, 1, x4[6], idot, 0);
                idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.w, 1, x4[7], idot, 0);
                dot[m] += (wd * xb->d) * (float)idot;
            }
        }
        for (uint32_t m = 0; m < M; m++) {
            float up_logit = subwave8_sum(dot[m]);
            if (sub == 0u) {
                mix_acc[m] += fast_sigmoid(up_logit) * f_norm[((uint64_t)m * hc_count + s) * dim + d];
            }
        }
    }
    float inv_hc = 1.0f / (float)hc_count;
    if (sub == 0u) {
        for (uint32_t m = 0; m < M; m++) {
            float val = mix_acc[m] * inv_hc;
            x_out[(uint64_t)m * dim + d] = val;
            lds_hc_up_out[m * 32u + col_in_wg] = val;
        }
    }
    LDS_BARRIER();
    if (x_q8) {
        uint32_t m_q = tid >> 5;
        if (m_q < M) {
            q8_1_store_sub32(lds_hc_up_out[tid], tid, &x_q8[(uint64_t)m_q * (dim >> 5) + wg_x]);
        }
    }
}

// HC epilogue write: R[m, s, d] += inj[m, s] * y[m, d]
// Grid: (ceil(dim / 256), hc_count, M), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void hc_post_write_f32(float* __restrict__ R,
                       const float* __restrict__ y,
                       const float* __restrict__ inj,
                       uint32_t dim, uint32_t hc_count) {
    uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint32_t s = __builtin_amdgcn_workgroup_id_y();
    uint32_t m = __builtin_amdgcn_workgroup_id_z();
    if (d >= dim) return;
    float scale = inj[(uint64_t)m * hc_count + s];
    uint64_t r_idx = ((uint64_t)m * hc_count + s) * dim + d;
    R[r_idx] += scale * y[(uint64_t)m * dim + d];
}

// ============================================================================
// 3. Layer-2 N-gram PLE (blk.1, before hc_attn)
// ============================================================================
// Dequantize 16 IQ4_NL rows (16 * 128 = 2048 elems, 1152 B/tok) from pinned staging -> E_ple[M, 2048] + Q8_1
// Grid: (8, M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void ple_dequant_16x128_q8_1_f32(const uint8_t* __restrict__ staged_iq4nl,
                                 float* __restrict__ e_out,
                                 block_q8_1_exact* __restrict__ e_q8,
                                 uint32_t dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + tid;
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (d >= dim) return;
    uint32_t nb = dim >> 5;
    uint32_t b = d >> 5;
    uint32_t l = d & 31u;
    const uint8_t* blk = staged_iq4nl + ((uint64_t)m * nb + b) * 18u;
    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    uint8_t q = blk[2u + (l & 15u)];
    uint8_t nib = (l < 16u) ? (q & 0xFu) : (q >> 4);
    float val = fp16_to_f32(dh) * (float)kvalues_iq4nl[nib];
    e_out[(uint64_t)m * dim + d] = val;
    q8_1_store_sub32(val, tid, &e_q8[(uint64_t)m * nb + b]);
}

static __attribute__((address_space(3), loader_uninitialized)) float lds_ple_a[4];
static __attribute__((address_space(3), loader_uninitialized)) float lds_ple_b[4];
static __attribute__((address_space(3), loader_uninitialized)) float lds_ple_c[4];

// Fused PLE gate + RMSNorm_0 + causal conv1d (kernel=4, dilation=3) + R += U + SiLU(conv)
// Grid: (hc_count, 1, 1), Block: (256, 1, 1) — processes M tokens sequentially in-kernel to maintain exact conv ring
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void ple_gate_conv_fuse_f32(float* __restrict__ R,              // [M, hc_count, dim]
                            const float* __restrict__ key_in,   // [M, hc_count, dim]
                            const float* __restrict__ val_in,   // [M, dim] (shared across hc_count)
                            const float* __restrict__ w_nkey,   // [hc_count, dim]
                            const float* __restrict__ w_nquery, // [hc_count, dim]
                            const float* __restrict__ w_nconv,  // [hc_count, dim]
                            const float* __restrict__ conv_w,   // [hc_count, dim, 4] (GGML 4x8192)
                            float* __restrict__ conv_hist,      // [16, hc_count, dim] ring buffer
                            const uint32_t* __restrict__ pos_ptr,
                            uint32_t M, uint32_t dim, uint32_t hc_count,
                            float eps, uint32_t zero_centered) {
    uint32_t s = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63u;
    uint32_t base_pos = pos_ptr[0];
    float zc = zero_centered ? 1.0f : 0.0f;
    const float* wn_k = w_nkey + (uint64_t)s * dim;
    const float* wn_q = w_nquery + (uint64_t)s * dim;
    const float* wn_c = w_nconv + (uint64_t)s * dim;

    for (uint32_t m = 0; m < M; m++) {
        uint32_t pos = base_pos + m;
        float* rr = R + ((uint64_t)m * hc_count + s) * dim;
        const float* kr = key_in + ((uint64_t)m * hc_count + s) * dim;
        const float* vr = val_in + (uint64_t)m * dim;

        float ss_k = 0.0f, ss_q = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256u) {
            float kv = kr[i];
            float qv = rr[i];
            ss_k += kv * kv;
            ss_q += qv * qv;
        }
        ss_k = w64_sum(ss_k);
        ss_q = w64_sum(ss_q);
        if (lane == 0u) { lds_ple_a[warp] = ss_k; lds_ple_b[warp] = ss_q; }
        LDS_BARRIER();
        float inv_k = __builtin_amdgcn_rsqf((lds_ple_a[0] + lds_ple_a[1] + lds_ple_a[2] + lds_ple_a[3]) / (float)dim + eps);
        float inv_q = __builtin_amdgcn_rsqf((lds_ple_b[0] + lds_ple_b[1] + lds_ple_b[2] + lds_ple_b[3]) / (float)dim + eps);

        float dot = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256u) {
            float K = kr[i] * inv_k * (wn_k[i] + zc);
            float Q = rr[i] * inv_q * (wn_q[i] + zc);
            dot += K * Q;
        }
        dot = w64_sum(dot);
        if (lane == 0u) lds_ple_c[warp] = dot;
        LDS_BARRIER();
        float sv = (lds_ple_c[0] + lds_ple_c[1] + lds_ple_c[2] + lds_ple_c[3]) * __builtin_amdgcn_rsqf((float)dim);
        float asv = (sv < 0.0f) ? -sv : sv;
        float sp = __builtin_sqrtf(asv > 1e-6f ? asv : 1e-6f);
        if (sv < 0.0f) sp = -sp;
        float g_ple = fast_sigmoid(sp);

        float ss_u = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256u) {
            float u = g_ple * vr[i];
            ss_u += u * u;
        }
        ss_u = w64_sum(ss_u);
        if (lane == 0u) lds_ple_a[warp] = ss_u;
        LDS_BARRIER();
        float inv_u = __builtin_amdgcn_rsqf((lds_ple_a[0] + lds_ple_a[1] + lds_ple_a[2] + lds_ple_a[3]) / (float)dim + eps);

        uint32_t slot0 = pos & 15u;
        for (uint32_t i = tid; i < dim; i += 256u) {
            float u = g_ple * vr[i];
            float n_val = u * inv_u * (wn_c[i] + zc);
            conv_hist[((uint64_t)slot0 * hc_count + s) * dim + i] = n_val;
            const float* cw_c = conv_w + ((uint64_t)s * dim + i) * 4u;
            float csum = cw_c[3u] * n_val;
            for (uint32_t k = 1u; k < 4u; k++) {
                uint32_t off = k * 3u; // dilation = 3
                if (pos >= off) {
                    uint32_t sl = (pos - off) & 15u;
                    csum += cw_c[3u - k] * conv_hist[((uint64_t)sl * hc_count + s) * dim + i];
                }
            }
            rr[i] += u + fast_silu(csum);
        }
        LDS_BARRIER();
    }
}

// ============================================================================
// 4. Gated DeltaNet (30 layers: N % 4 != 3)
// ============================================================================
// Causal conv1d (kernel=4) on Q(2048)|K(2048)|V(4096) + SiLU + per-head L2Norm on Q and K
// Grid: (ceil(8192 / 256), 1, 1), Block: (256, 1, 1) — conv + SiLU
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gdn_conv_silu_f32(float* __restrict__ qkvz,       // [M, 12288] (Q|K|V|Z)
                       const float* __restrict__ cw,   // [8192, 4] or [4, 8192] (layout_cw=0: [c,4], 1: [4,c])
                       float* __restrict__ conv_state, // [3, 8192]
                       float* __restrict__ conv_m0,    // optional [3, 8192] snapshot after m=0
                       uint32_t M, uint32_t qkv_dim, uint32_t stride_qkvz, uint32_t layout_cw) {
    uint32_t c = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (c >= qkv_dim) return;
    float s0 = conv_state[0u * qkv_dim + c];
    float s1 = conv_state[1u * qkv_dim + c];
    float s2 = conv_state[2u * qkv_dim + c];
    float w0, w1, w2, w3;
    if (layout_cw == 0u) {
        w0 = cw[(uint64_t)c * 4u + 0u];
        w1 = cw[(uint64_t)c * 4u + 1u];
        w2 = cw[(uint64_t)c * 4u + 2u];
        w3 = cw[(uint64_t)c * 4u + 3u];
    } else {
        w0 = cw[0u * qkv_dim + c];
        w1 = cw[1u * qkv_dim + c];
        w2 = cw[2u * qkv_dim + c];
        w3 = cw[3u * qkv_dim + c];
    }
    for (uint32_t m = 0; m < M; m++) {
        float x = qkvz[(uint64_t)m * stride_qkvz + c];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        qkvz[(uint64_t)m * stride_qkvz + c] = fast_silu(y);
        if (m == 0u && conv_m0) {
            conv_m0[0u * qkv_dim + c] = s0;
            conv_m0[1u * qkv_dim + c] = s1;
            conv_m0[2u * qkv_dim + c] = s2;
        }
    }
    conv_state[0u * qkv_dim + c] = s0;
    conv_state[1u * qkv_dim + c] = s1;
    conv_state[2u * qkv_dim + c] = s2;
}

// Per-head L2Norm on Q (scaled by 1/sqrt(128)) and K (unscaled)
// Grid: (32, M, 1), Block: (64, 1, 1) — wg_x 0..15 = Q heads, 16..31 = K heads
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void gdn_qk_l2norm_f32(float* __restrict__ qkvz, uint32_t stride_qkvz, float eps) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    float* p = qkvz + (uint64_t)m * stride_qkvz + (uint64_t)h * 128u;
    float x0 = p[lane];
    float x1 = p[lane + 64u];
    float ss = w64_sum(x0 * x0 + x1 * x1);
    float inv = __builtin_amdgcn_rsqf(ss + eps);
    if (h < 16u) inv *= 0.08838834764831845f; // 1 / sqrt(128)
    p[lane] = x0 * inv;
    p[lane + 64u] = x1 * inv;
}

// Single-pass column-major GDN decode recurrence (also supports M <= 4 verify in-place!)
// State S layout: [32, 128, 128] column-major = [h, v_col, k_row] (contiguous in k_row!)
// Grid: (32, 8, 1) = 256 WGs (16 V-cols/WG = 8 waves/CU), Block: (64, 1, 1) -> <= 36 VGPRs, 0 spills!
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void gdn_recurrence_decode_f32(const float* __restrict__ qkvz,       // [M, 12288]
                               const float* __restrict__ beta_alpha, // [M, 64] ([beta(32)|alpha(32)])
                               const float* __restrict__ ssm_a_neg,  // [32] (pre-negated -exp(A_log))
                               const float* __restrict__ dt_bias,    // [32]
                               float* __restrict__ S,                // [32, 128, 128]
                               float* __restrict__ S_m0,             // optional [32, 128, 128] snapshot after m=0
                               float* __restrict__ out,              // [M, 4096]
                               uint32_t M, uint32_t stride_qkvz) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();      // 0..31 (V head)
    uint32_t v_tile = __builtin_amdgcn_workgroup_id_y(); // 0..7 (16 V-cols per WG)
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    uint32_t qk_h = h & 15u; // upstream ggml gated_delta_net tiles K heads: ik1 = iv1 % nek1
    uint32_t v_base = v_tile * 16u;

    float a_neg = ssm_a_neg[h];
    float bias = dt_bias ? dt_bias[h] : 0.0f;
    float* S_head = S + (uint64_t)h * (128u * 128u);
    float* Sm0_head = S_m0 ? (S_m0 + (uint64_t)h * (128u * 128u)) : 0;

    // Preload Q, K, beta, alpha for M <= 4 tokens into registers so S is read/written ONCE!
    float q0[4], q1[4], k0[4], k1[4], bt[4], al[4];
    for (uint32_t m = 0; m < M; m++) {
        const float* row = qkvz + (uint64_t)m * stride_qkvz;
        const float* q_ptr = row + (uint64_t)qk_h * 128u;
        const float* k_ptr = row + 2048u + (uint64_t)qk_h * 128u;
        q0[m] = q_ptr[lane];
        q1[m] = q_ptr[lane + 64u];
        k0[m] = k_ptr[lane];
        k1[m] = k_ptr[lane + 64u];
        const float* ba = beta_alpha + (uint64_t)m * 64u;
        bt[m] = fast_sigmoid(ba[h]);
        al[m] = __builtin_expf(a_neg * fast_softplus(ba[32u + h] + bias));
    }

    for (uint32_t vc = 0; vc < 16u; vc++) {
        uint32_t v_col = v_base + vc;
        float* col_ptr = S_head + (uint64_t)v_col * 128u;
        float s0 = col_ptr[lane];
        float s1 = col_ptr[lane + 64u];
        for (uint32_t m = 0; m < M; m++) {
            float sd0 = al[m] * s0;
            float sd1 = al[m] * s1;
            float mem = w64_sum(sd0 * k0[m] + sd1 * k1[m]);
            float v_val = qkvz[(uint64_t)m * stride_qkvz + 4096u + (uint64_t)h * 128u + v_col];
            float delta = bt[m] * (v_val - mem);
            s0 = sd0 + k0[m] * delta;
            s1 = sd1 + k1[m] * delta;
            if (m == 0u && Sm0_head) {
                float* m0_col = Sm0_head + (uint64_t)v_col * 128u;
                m0_col[lane] = s0;
                m0_col[lane + 64u] = s1;
            }
            float o_v = w64_sum(s0 * q0[m] + s1 * q1[m]);
            if (lane == 0u) out[(uint64_t)m * 4096u + (uint64_t)h * 128u + v_col] = o_v;
        }
        col_ptr[lane] = s0;
        col_ptr[lane + 64u] = s1;
    }
}

// Per-head plain RMSNorm(o, ssm_norm) * sigmoid(z) -> y[M, 4096] + Q8_1 y_q8
// Grid: (32, M, 1), Block: (64, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void gdn_gated_rmsnorm_q8_1_f32(const float* __restrict__ o_in,    // [M, 4096]
                                const float* __restrict__ qkvz,    // [M, 12288] (Z at +8192)
                                const float* __restrict__ w_norm,  // [128] (plain w)
                                float* __restrict__ y_out,         // [M, 4096]
                                block_q8_1_exact* __restrict__ y_q8,
                                uint32_t stride_qkvz, float eps) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    const float* op = o_in + (uint64_t)m * 4096u + (uint64_t)h * 128u;
    const float* zp = qkvz + (uint64_t)m * stride_qkvz + 8192u + (uint64_t)h * 128u;
    float* yp = y_out + (uint64_t)m * 4096u + (uint64_t)h * 128u;
    block_q8_1_exact* qp = y_q8 + ((uint64_t)m * 32u + h) * 4u;

    float o0 = op[lane];
    float o1 = op[lane + 64u];
    float ss = w64_sum(o0 * o0 + o1 * o1);
    float inv = __builtin_amdgcn_rsqf(ss / 128.0f + eps);

    float y0 = (o0 * inv * w_norm[lane]) * fast_sigmoid(zp[lane]);
    float y1 = (o1 * inv * w_norm[lane + 64u]) * fast_sigmoid(zp[lane + 64u]);
    yp[lane] = y0;
    yp[lane + 64u] = y1;
    q8_1_store_sub32(y0, lane, &qp[lane >> 5]);
    q8_1_store_sub32(y1, lane, &qp[2u + (lane >> 5)]);
}

// ============================================================================
// 5. Qwen Sparse Attention (10 layers: N = 3, 7, ..., 39) & Block Indexer
// ============================================================================
// Deinterleave Q/Gate [16 x 512], apply RMSNorm_0 + interleaved M-RoPE (rope_dim=64, theta=1e7),
// store K, V [2, 256] into SoA Q4_0 KV cache (qs_plane 16B uint4 + d_plane uint16_t)
// Grid: (18, M, 1), Block: (64, 1, 1): wg_x 0..15 = Q heads, 16..17 = K/V heads
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void qsa_qkv_rope_store_q4_0(const float* __restrict__ q_interleaved, // [M, 8192] ([q_h(256), gate_h(256)])
                             const float* __restrict__ k_in,          // [M, 512]
                             const float* __restrict__ v_in,          // [M, 512]
                             const float* __restrict__ q_norm,        // [256]
                             const float* __restrict__ k_norm,        // [256]
                             float* __restrict__ q_out,               // [M, 4096]
                             float* __restrict__ gate_out,            // [M, 4096]
                             uint8_t* __restrict__ k_cache_soa,       // [cap, 2, 8 blocks] SoA Q4_0
                             uint8_t* __restrict__ v_cache_soa,       // [cap, 2, 8 blocks] SoA Q4_0
                             const uint32_t* __restrict__ pos_ptr,
                             uint32_t capacity, float theta, float eps, uint32_t zero_centered) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    uint32_t pos = pos_ptr[0] + m;
    float zc = zero_centered ? 1.0f : 0.0f;

    if (wg < 16u) {
        // Q head: 4 elements/lane across 256 head_dim
        const float* src = q_interleaved + ((uint64_t)m * 16u + wg) * 512u;
        float* qo = q_out + ((uint64_t)m * 16u + wg) * 256u;
        float* go = gate_out + ((uint64_t)m * 16u + wg) * 256u;

        float q0 = src[lane];
        float q1 = src[lane + 64u];
        float q2 = src[lane + 128u];
        float q3 = src[lane + 192u];
        go[lane] = src[256u + lane];
        go[lane + 64u] = src[256u + lane + 64u];
        go[lane + 128u] = src[256u + lane + 128u];
        go[lane + 192u] = src[256u + lane + 192u];

        float ss = w64_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
        float inv = __builtin_amdgcn_rsqf(ss / 256.0f + eps);
        q0 *= inv * (q_norm[lane] + zc);
        q1 *= inv * (q_norm[lane + 64u] + zc);
        q2 *= inv * (q_norm[lane + 128u] + zc);
        q3 *= inv * (q_norm[lane + 192u] + zc);

        // Partial RoPE on first 64 dims, rotate_half (NeoX) pairing: (i, i+32), i=0..31.
        {
            union { float f; int i; } pq;
            pq.f = q0;
            pq.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 32u) << 2), pq.i);
            float freq = (float)pos * __builtin_powf(theta, -((float)(2u * (lane & 31u))) / 64.0f);
            float c = __builtin_cosf(freq);
            float s = __builtin_sinf(freq);
            q0 = (lane < 32u) ? (q0 * c - pq.f * s) : (pq.f * s + q0 * c);
        }
        qo[lane] = q0;
        qo[lane + 64u] = q1;
        qo[lane + 128u] = q2;
        qo[lane + 192u] = q3;
    } else {
        // K/V head (0 or 1): normalize + partial RoPE K, then quantize K & V into SoA Q4_0
        uint32_t kvh = wg - 16u;
        const float* ks = k_in + ((uint64_t)m * 2u + kvh) * 256u;
        const float* vs = v_in + ((uint64_t)m * 2u + kvh) * 256u;

        float k0 = ks[lane];
        float k1 = ks[lane + 64u];
        float k2 = ks[lane + 128u];
        float k3 = ks[lane + 192u];
        float ss = w64_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3);
        float inv = __builtin_amdgcn_rsqf(ss / 256.0f + eps);
        k0 *= inv * (k_norm[lane] + zc);
        k1 *= inv * (k_norm[lane + 64u] + zc);
        k2 *= inv * (k_norm[lane + 128u] + zc);
        k3 *= inv * (k_norm[lane + 192u] + zc);

        // Rotate first 64 dims in-place via bpermute
        union { float f; int i; } partner;
        partner.f = k0;
        partner.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 32u) << 2), partner.i);
        float freq = (float)pos * __builtin_powf(theta, -((float)(2u * (lane & 31u))) / 64.0f);
        float c = __builtin_cosf(freq);
        float s = __builtin_sinf(freq);
        k0 = (lane < 32u) ? (k0 * c - partner.f * s) : (partner.f * s + k0 * c);

        // Store 8 Q4_0 blocks (32 elems each) into SoA KV cache:
        // total_blocks = capacity * 16 (2 heads * 8 blocks/head)
        uint64_t total_blocks = (uint64_t)capacity * 16u;
        uint64_t blk_base = ((uint64_t)(pos & (capacity - 1u)) * 2u + kvh) * 8u;
        uint8_t* k_qp = k_cache_soa;
        uint16_t* k_dp = (uint16_t*)(k_cache_soa + total_blocks * 16u);
        uint8_t* v_qp = v_cache_soa;
        uint16_t* v_dp = (uint16_t*)(v_cache_soa + total_blocks * 16u);

        float kv_vals[4] = { k0, k1, k2, k3 };
        float vv_vals[4] = { vs[lane], vs[lane + 64u], vs[lane + 128u], vs[lane + 192u] };
        uint32_t half_lane = lane >> 5; // 0 or 1
        uint32_t sub = lane & 31u;

        for (uint32_t g = 0; g < 4u; g++) {
            uint64_t bi = blk_base + g * 2u + half_lane;
            // K block
            float fk = kv_vals[g];
            float ak = (fk < 0.0f) ? -fk : fk;
            float amk = subwave32_max(ak);
            float dk = amk / 7.0f;
            float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
            int32_t qk = (int32_t)(fk * idk + 8.5f);
            if (qk < 0) qk = 0;
            if (qk > 15) qk = 15;
            int32_t qk_hi = __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) << 2), qk);
            if (sub < 16u) k_qp[bi * 16u + sub] = (uint8_t)((qk & 0xFu) | ((qk_hi & 0xFu) << 4));
            if (sub == 0u) k_dp[bi] = f32_to_fp16_bits(dk);

            // V block
            float fv = vv_vals[g];
            float av = (fv < 0.0f) ? -fv : fv;
            float amv = subwave32_max(av);
            float dv = amv / 7.0f;
            float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
            int32_t qv = (int32_t)(fv * idv + 8.5f);
            if (qv < 0) qv = 0;
            if (qv > 15) qv = 15;
            int32_t qv_hi = __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) << 2), qv);
            if (sub < 16u) v_qp[bi * 16u + sub] = (uint8_t)((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
            if (sub == 0u) v_dp[bi] = f32_to_fp16_bits(dv);
        }
    }
}

// Matching 2-bit symmetric KVarN KV store (10 B / 32 elems = 8B packed 2-bit qs + 2B FP16 scale)
// Grid: (18, M, 1), Block: (64, 1, 1): wg_x 0..15 = Q heads, 16..17 = K/V heads
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void qsa_qkv_rope_store_kvarn(const float* __restrict__ q_interleaved,
                              const float* __restrict__ k_in,
                              const float* __restrict__ v_in,
                              const float* __restrict__ q_norm,
                              const float* __restrict__ k_norm,
                              float* __restrict__ q_out,
                              float* __restrict__ gate_out,
                              uint8_t* __restrict__ k_cache_kv2,
                              uint8_t* __restrict__ v_cache_kv2,
                              const uint32_t* __restrict__ pos_ptr,
                              uint32_t capacity, float theta, float eps, uint32_t zero_centered) {
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    uint32_t pos = pos_ptr[0] + m;
    float zc = zero_centered ? 1.0f : 0.0f;

    if (wg < 16u) {
        const float* src = q_interleaved + ((uint64_t)m * 16u + wg) * 512u;
        float* qo = q_out + ((uint64_t)m * 16u + wg) * 256u;
        float* go = gate_out + ((uint64_t)m * 16u + wg) * 256u;

        float q0 = src[lane], q1 = src[lane + 64u], q2 = src[lane + 128u], q3 = src[lane + 192u];
        go[lane] = src[256u + lane]; go[lane + 64u] = src[256u + lane + 64u];
        go[lane + 128u] = src[256u + lane + 128u]; go[lane + 192u] = src[256u + lane + 192u];

        float ss = w64_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
        float inv = __builtin_amdgcn_rsqf(ss / 256.0f + eps);
        q0 *= inv * (q_norm[lane] + zc);
        q1 *= inv * (q_norm[lane + 64u] + zc);
        q2 *= inv * (q_norm[lane + 128u] + zc);
        q3 *= inv * (q_norm[lane + 192u] + zc);

        union { float f; int i; } pq;
        pq.f = q0;
        pq.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 32u) << 2), pq.i);
        float freq = (float)pos * __builtin_powf(theta, -((float)(2u * (lane & 31u))) / 64.0f);
        float c = __builtin_cosf(freq);
        float s = __builtin_sinf(freq);
        q0 = (lane < 32u) ? (q0 * c - pq.f * s) : (pq.f * s + q0 * c);
        qo[lane] = q0; qo[lane + 64u] = q1; qo[lane + 128u] = q2; qo[lane + 192u] = q3;
    } else {
        uint32_t kvh = wg - 16u;
        const float* ks = k_in + ((uint64_t)m * 2u + kvh) * 256u;
        const float* vs = v_in + ((uint64_t)m * 2u + kvh) * 256u;

        float k0 = ks[lane], k1 = ks[lane + 64u], k2 = ks[lane + 128u], k3 = ks[lane + 192u];
        float ss = w64_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3);
        float inv = __builtin_amdgcn_rsqf(ss / 256.0f + eps);
        k0 *= inv * (k_norm[lane] + zc);
        k1 *= inv * (k_norm[lane + 64u] + zc);
        k2 *= inv * (k_norm[lane + 128u] + zc);
        k3 *= inv * (k_norm[lane + 192u] + zc);

        union { float f; int i; } partner;
        partner.f = k0;
        partner.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 32u) << 2), partner.i);
        float freq = (float)pos * __builtin_powf(theta, -((float)(2u * (lane & 31u))) / 64.0f);
        float c = __builtin_cosf(freq);
        float s = __builtin_sinf(freq);
        k0 = (lane < 32u) ? (k0 * c - partner.f * s) : (partner.f * s + k0 * c);

        uint64_t total_blocks = (uint64_t)capacity * 16u;
        uint64_t blk_base = ((uint64_t)(pos & (capacity - 1u)) * 2u + kvh) * 8u;
        uint8_t* k_qp = k_cache_kv2;
        uint16_t* k_dp = (uint16_t*)(k_cache_kv2 + total_blocks * 8u);
        uint8_t* v_qp = v_cache_kv2;
        uint16_t* v_dp = (uint16_t*)(v_cache_kv2 + total_blocks * 8u);

        float kv_vals[4] = { k0, k1, k2, k3 };
        float vv_vals[4] = { vs[lane], vs[lane + 64u], vs[lane + 128u], vs[lane + 192u] };
        uint32_t half_lane = lane >> 5;
        uint32_t sub = lane & 31u;

        for (uint32_t g = 0; g < 4u; g++) {
            uint64_t bi = blk_base + g * 2u + half_lane;
            float fk = kv_vals[g];
            float amk = subwave32_max((fk < 0.0f) ? -fk : fk);
            float dk = amk * (2.0f / 3.0f);
            float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
            int32_t qk = (int32_t)__builtin_rintf(fk * idk + 1.5f);
            if (qk < 0) qk = 0;
            if (qk > 3) qk = 3;
            int32_t qk1 = __builtin_amdgcn_ds_bpermute((int)((lane + 1u) << 2), qk);
            int32_t qk2 = __builtin_amdgcn_ds_bpermute((int)((lane + 2u) << 2), qk);
            int32_t qk3 = __builtin_amdgcn_ds_bpermute((int)((lane + 3u) << 2), qk);
            if ((sub & 3u) == 0u) k_qp[bi * 8u + (sub >> 2)] = (uint8_t)(qk | (qk1 << 2) | (qk2 << 4) | (qk3 << 6));
            if (sub == 0u) k_dp[bi] = f32_to_fp16_bits(dk);

            float fv = vv_vals[g];
            float amv = subwave32_max((fv < 0.0f) ? -fv : fv);
            float dv = amv * (2.0f / 3.0f);
            float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
            int32_t qv = (int32_t)__builtin_rintf(fv * idv + 1.5f);
            if (qv < 0) qv = 0;
            if (qv > 3) qv = 3;
            int32_t qv1 = __builtin_amdgcn_ds_bpermute((int)((lane + 1u) << 2), qv);
            int32_t qv2 = __builtin_amdgcn_ds_bpermute((int)((lane + 2u) << 2), qv);
            int32_t qv3 = __builtin_amdgcn_ds_bpermute((int)((lane + 3u) << 2), qv);
            if ((sub & 3u) == 0u) v_qp[bi * 8u + (sub >> 2)] = (uint8_t)(qv | (qv1 << 2) | (qv2 << 4) | (qv3 << 6));
            if (sub == 0u) v_dp[bi] = f32_to_fp16_bits(dv);
        }
    }
}

// QSA Block Indexer: accumulate raw ik[128] into 4-slot rolling buffer; every 4th token
// mean-pool 4 keys -> RMSNorm_0(k_norm) -> rope64(pos = 4*b) -> packed FP8 E4M3 K_idx_fp8[b, 128]
// Grid: (1, 1, 1), Block: (64, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void qsa_idx_pool_fp8_f32(const float* __restrict__ ik_in,    // [M, 128]
                          const float* __restrict__ k_norm,   // [128]
                          float* __restrict__ pool_accum,     // [4, 128] rolling
                          uint8_t* __restrict__ k_idx_fp8,    // [max_blocks, 128]
                          const uint32_t* __restrict__ pos_ptr,
                          uint32_t M, float theta, float eps, uint32_t zero_centered) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    uint32_t base_pos = pos_ptr[0];
    float zc = zero_centered ? 1.0f : 0.0f;

    for (uint32_t m = 0; m < M; m++) {
        uint32_t pos = base_pos + m;
        uint32_t slot = pos & 3u;
        const float* ik = ik_in + (uint64_t)m * 128u;
        pool_accum[slot * 128u + lane] = ik[lane];
        pool_accum[slot * 128u + lane + 64u] = ik[lane + 64u];

        if (slot == 3u) {
            float m0 = 0.25f * (pool_accum[0*128 + lane] + pool_accum[1*128 + lane] + pool_accum[2*128 + lane] + pool_accum[3*128 + lane]);
            float m1 = 0.25f * (pool_accum[0*128 + lane + 64] + pool_accum[1*128 + lane + 64] + pool_accum[2*128 + lane + 64] + pool_accum[3*128 + lane + 64]);
            float ss = w64_sum(m0 * m0 + m1 * m1);
            float inv = __builtin_amdgcn_rsqf(ss / 128.0f + eps);
            m0 *= inv * (k_norm[lane] + zc);
            m1 *= inv * (k_norm[lane + 64u] + zc);

            uint32_t b = pos >> 2;
            union { float f; int i; } partner;
            partner.f = m0;
            partner.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 32u) << 2), partner.i);
            float freq = (float)(b * 4u) * __builtin_powf(theta, -((float)(2u * (lane & 31u))) / 64.0f);
            float c = __builtin_cosf(freq);
            float s = __builtin_sinf(freq);
            m0 = (lane < 32u) ? (m0 * c - partner.f * s) : (partner.f * s + m0 * c);

            uint8_t* dst = k_idx_fp8 + (uint64_t)b * 128u;
            dst[lane] = f32_to_fp8_e4m3(m0);
            dst[lane + 64u] = f32_to_fp8_e4m3(m1);
        }
    }
}

// QSA Indexer query norm + RoPE (4 heads x 128) + block scoring:
// score_b = (1/sqrt(128)) * sum_{h=0..3} max(0.0f, dot(iq_h, K_b))
// Grid: (ceil(max_blocks / 64), 1, 1), Block: (64, 1, 1) -> 1 block per lane (or 1 WG per 4 blocks)
// Here: Grid: (ceil(n_blocks_cap / 4), 1, 1), Block: (256, 1, 1) -> 4 blocks/WG (1 Wave64 per block)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qsa_idx_score_f32(const float* __restrict__ iq_raw,   // [4, 128]
                       const float* __restrict__ q_norm,   // [128]
                       const uint8_t* __restrict__ k_fp8,  // [n_blocks, 128]
                       float* __restrict__ scores,         // [n_blocks]
                       const uint32_t* __restrict__ pos_ptr,
                       float theta, float eps, uint32_t zero_centered) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63u;
    uint32_t pos = pos_ptr[0];
    uint32_t n_blocks = pos >> 2;
    uint32_t b = __builtin_amdgcn_workgroup_id_x() * 4u + warp;
    if (b >= n_blocks) return;

    const uint8_t* kb = k_fp8 + (uint64_t)b * 128u;
    float k0 = fp8_e4m3_to_f32(kb[lane]);
    float k1 = fp8_e4m3_to_f32(kb[lane + 64u]);
    float zc = zero_centered ? 1.0f : 0.0f;

    float freq = (float)pos * __builtin_powf(theta, -((float)(2u * (lane & 31u))) / 64.0f);
    float c = __builtin_cosf(freq);
    float s = __builtin_sinf(freq);

    float total = 0.0f;
    for (uint32_t h = 0; h < 4u; h++) {
        const float* qp = iq_raw + (uint64_t)h * 128u;
        float q0 = qp[lane];
        float q1 = qp[lane + 64u];
        float ss = w64_sum(q0 * q0 + q1 * q1);
        float inv = __builtin_amdgcn_rsqf(ss / 128.0f + eps);
        q0 *= inv * (q_norm[lane] + zc);
        q1 *= inv * (q_norm[lane + 64u] + zc);
        union { float f; int i; } partner;
        partner.f = q0;
        partner.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 32u) << 2), partner.i);
        q0 = (lane < 32u) ? (q0 * c - partner.f * s) : (partner.f * s + q0 * c);

        float d = w64_sum(q0 * k0 + q1 * k1);
        if (d > 0.0f) total += d;
    }
    if (lane == 0u) scores[b] = total * 0.08838834764831845f;
}

// 100% GPU 2-pass 8-bit LDS radix select -> top-512 block indices (zero CPU sync!)
// Grid: (1, 1, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_hist[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_out_cnt[1];

static inline uint32_t float_to_sortable_desc(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t mask = -((int32_t)(v.u >> 31)) | 0x80000000u;
    return ~(v.u ^ mask); // smaller key = larger float
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qsa_idx_topk512_u32(const float* __restrict__ scores,
                         uint32_t* __restrict__ sel_blocks, // [512]
                         uint32_t* __restrict__ sel_count,  // [1]
                         const uint32_t* __restrict__ pos_ptr,
                         uint32_t k_budget) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t n_blocks = pos_ptr[0] >> 2;

    if (n_blocks <= k_budget) {
        for (uint32_t i = tid; i < n_blocks; i += 256u) sel_blocks[i] = i;
        if (tid == 0u) sel_count[0] = n_blocks;
        return;
    }

    // Pass 1: 8-bit MSB radix histogram [31:24]
    lds_hist[tid] = 0u;
    LDS_BARRIER();
    for (uint32_t b = tid; b < n_blocks; b += 256u) {
        uint32_t key = float_to_sortable_desc(scores[b]);
        __atomic_fetch_add(&lds_hist[key >> 24], 1u, __ATOMIC_RELAXED);
    }
    LDS_BARRIER();

    // Find threshold bucket b0 where cumulative count reaches k_budget
    uint32_t thr_b0 = 255u;
    uint32_t cum = 0u;
    if (tid == 0u) {
        for (uint32_t i = 0; i < 256u; i++) {
            uint32_t c = lds_hist[i];
            if (cum + c >= k_budget) { thr_b0 = i; break; }
            cum += c;
        }
        lds_hist[0] = thr_b0;
        lds_hist[1] = cum;
    }
    LDS_BARRIER();
    thr_b0 = lds_hist[0];
    uint32_t rem_k = k_budget - lds_hist[1];

    // Pass 2: 8-bit secondary radix histogram [23:16] within thr_b0
    LDS_BARRIER();
    lds_hist[tid] = 0u;
    LDS_BARRIER();
    for (uint32_t b = tid; b < n_blocks; b += 256u) {
        uint32_t key = float_to_sortable_desc(scores[b]);
        if ((key >> 24) == thr_b0) {
            __atomic_fetch_add(&lds_hist[(key >> 16) & 0xFFu], 1u, __ATOMIC_RELAXED);
        }
    }
    LDS_BARRIER();

    uint32_t thr_b1 = 255u;
    if (tid == 0u) {
        uint32_t c2 = 0u;
        for (uint32_t i = 0; i < 256u; i++) {
            uint32_t c = lds_hist[i];
            if (c2 + c >= rem_k) { thr_b1 = i; break; }
            c2 += c;
        }
        lds_hist[0] = (thr_b0 << 8) | thr_b1;
        lds_out_cnt[0] = 0u;
    }
    LDS_BARRIER();
    uint32_t thr16 = lds_hist[0];

    // Emit strictly-better blocks first, then tie-break within thr16 up to k_budget
    for (uint32_t b = tid; b < n_blocks; b += 256u) {
        uint32_t key16 = float_to_sortable_desc(scores[b]) >> 16;
        if (key16 < thr16) {
            uint32_t idx = __atomic_fetch_add(&lds_out_cnt[0], 1u, __ATOMIC_RELAXED);
            if (idx < k_budget) sel_blocks[idx] = b;
        }
    }
    LDS_BARRIER();
    for (uint32_t b = tid; b < n_blocks; b += 256u) {
        uint32_t key16 = float_to_sortable_desc(scores[b]) >> 16;
        if (key16 == thr16) {
            uint32_t idx = __atomic_fetch_add(&lds_out_cnt[0], 1u, __ATOMIC_RELAXED);
            if (idx < k_budget) sel_blocks[idx] = b;
        }
    }
    LDS_BARRIER();
    if (tid == 0u) {
        uint32_t cnt = lds_out_cnt[0];
        sel_count[0] = (cnt < k_budget) ? cnt : k_budget;
    }
}

// QSA Sparse FlashDecoding (SoA Q4_0 KV):
// Grid: (2 KV heads, 16 splits, 1) = 32 WGs, Block: (256, 1, 1) = 4 Wave64 warps
// Shares LDS K[256], V[256] across all 8 GQA Q heads (2 Q heads per warp -> ~42 VGPRs, 0 spills!)
static __attribute__((address_space(3), loader_uninitialized)) float lds_qsa_k[256];
static __attribute__((address_space(3), loader_uninitialized)) float lds_qsa_v[256];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qsa_sparse_flashdecode_q4_0(const float* __restrict__ Q,           // [16, 256]
                                 const uint8_t* __restrict__ k_soa,     // SoA Q4_0
                                 const uint8_t* __restrict__ v_soa,     // SoA Q4_0
                                 const uint32_t* __restrict__ sel_blks, // [512]
                                 const uint32_t* __restrict__ sel_cnt,  // [1]
                                 float* __restrict__ partial_o,         // [16, 16, 256]
                                 float* __restrict__ partial_m,         // [16, 16]
                                 float* __restrict__ partial_l,         // [16, 16]
                                 const uint32_t* __restrict__ pos_ptr,
                                 uint32_t capacity, uint32_t n_splits, float qk_scale) {
    uint32_t kvh = __builtin_amdgcn_workgroup_id_x();   // 0..1
    uint32_t sp = __builtin_amdgcn_workgroup_id_y();    // 0..15
    uint32_t m_idx = __builtin_amdgcn_workgroup_id_z(); // 0..M-1
    uint32_t tid = __builtin_amdgcn_workitem_id_x();    // 0..255
    uint32_t warp = tid >> 6;                           // 0..3
    uint32_t lane = tid & 63u;                          // 0..63

    uint32_t pos = pos_ptr[0] + m_idx;
    const float* Q_m = Q + (uint64_t)m_idx * 4096u;
    float* po_base = partial_o + (uint64_t)m_idx * (16u * n_splits * 256u);
    float* pm_base = partial_m + (uint64_t)m_idx * (16u * n_splits);
    float* pl_base = partial_l + (uint64_t)m_idx * (16u * n_splits);
    uint32_t n_sel = sel_cnt ? sel_cnt[0] : (pos >> 2);
    uint32_t tail_start = (pos >> 2) << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t total_kv = n_sel * 4u + tail_len;

    // 2 Q heads assigned to each Wave64 warp (8 GQA heads per KV head)
    uint32_t qh_base = kvh * 8u + warp * 2u;
    float m_i[2] = { -1e30f, -1e30f };
    float l_i[2] = { 0.0f, 0.0f };
    float o0[2] = {0,0}, o1[2] = {0,0}, o2[2] = {0,0}, o3[2] = {0,0};

    uint64_t total_blocks = (uint64_t)capacity * 16u;
    const uint16_t* k_dp = (const uint16_t*)(k_soa + total_blocks * 16u);
    const uint16_t* v_dp = (const uint16_t*)(v_soa + total_blocks * 16u);

    for (uint32_t idx = sp; idx < total_kv; idx += n_splits) {
        uint32_t kv_pos = (idx < n_sel * 4u)
            ? ((sel_blks ? sel_blks[idx >> 2] : (idx >> 2)) * 4u + (idx & 3u))
            : (tail_start + (idx - n_sel * 4u));
        uint64_t blk_base = ((uint64_t)(kv_pos & (capacity - 1u)) * 2u + kvh) * 8u;

        // Cooperatively dequantize 256 K & V elements into LDS (first 128 threads x 2 elems each)
        if (tid < 128u) {
            uint32_t bi = tid >> 4;
            uint32_t sub = tid & 15u;
            float dk = fp16_to_f32(k_dp[blk_base + bi]);
            uint8_t qk = k_soa[(blk_base + bi) * 16u + sub];
            lds_qsa_k[bi * 32u + sub]       = dk * (float)((int32_t)(qk & 0xFu) - 8);
            lds_qsa_k[bi * 32u + sub + 16u] = dk * (float)((int32_t)(qk >> 4) - 8);

            float dv = fp16_to_f32(v_dp[blk_base + bi]);
            uint8_t qv = v_soa[(blk_base + bi) * 16u + sub];
            lds_qsa_v[bi * 32u + sub]       = dv * (float)((int32_t)(qv & 0xFu) - 8);
            lds_qsa_v[bi * 32u + sub + 16u] = dv * (float)((int32_t)(qv >> 4) - 8);
        }
        LDS_BARRIER();

        float k0 = lds_qsa_k[lane];
        float k1 = lds_qsa_k[lane + 64u];
        float k2 = lds_qsa_k[lane + 128u];
        float k3 = lds_qsa_k[lane + 192u];
        float v0 = lds_qsa_v[lane];
        float v1 = lds_qsa_v[lane + 64u];
        float v2 = lds_qsa_v[lane + 128u];
        float v3 = lds_qsa_v[lane + 192u];

        for (uint32_t j = 0; j < 2u; j++) {
            const float* qp = Q_m + (uint64_t)(qh_base + j) * 256u;
            float sc = w64_sum(qp[lane]*k0 + qp[lane+64u]*k1 + qp[lane+128u]*k2 + qp[lane+192u]*k3) * qk_scale;
            float mn = (sc > m_i[j]) ? sc : m_i[j];
            float al = __builtin_expf(m_i[j] - mn);
            float pv = __builtin_expf(sc - mn);
            l_i[j] = l_i[j] * al + pv;
            o0[j] = o0[j] * al + pv * v0;
            o1[j] = o1[j] * al + pv * v1;
            o2[j] = o2[j] * al + pv * v2;
            o3[j] = o3[j] * al + pv * v3;
            m_i[j] = mn;
        }
        LDS_BARRIER();
    }

    for (uint32_t j = 0; j < 2u; j++) {
        uint32_t qh = qh_base + j;
        float* po = po_base + ((uint64_t)qh * n_splits + sp) * 256u;
        po[lane] = o0[j];
        po[lane + 64u] = o1[j];
        po[lane + 128u] = o2[j];
        po[lane + 192u] = o3[j];
        if (lane == 0u) {
            pm_base[(uint64_t)qh * n_splits + sp] = m_i[j];
            pl_base[(uint64_t)qh * n_splits + sp] = l_i[j];
        }
    }
}

// Optional --kv-kvarn (~2.3-bit block-scaled KV: 2-bit symmetric qs + FP16 scale per 32 elems = 10B/32)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qsa_sparse_flashdecode_kvarn(const float* __restrict__ Q,
                                  const uint8_t* __restrict__ k_kv2,    // [cap, 2, 8, 8B qs] + d_plane[2B]
                                  const uint8_t* __restrict__ v_kv2,
                                  const uint32_t* __restrict__ sel_blks,
                                  const uint32_t* __restrict__ sel_cnt,
                                  float* __restrict__ partial_o,
                                  float* __restrict__ partial_m,
                                  float* __restrict__ partial_l,
                                  const uint32_t* __restrict__ pos_ptr,
                                  uint32_t capacity, uint32_t n_splits, float qk_scale) {
    uint32_t kvh = __builtin_amdgcn_workgroup_id_x();
    uint32_t sp = __builtin_amdgcn_workgroup_id_y();
    uint32_t m_idx = __builtin_amdgcn_workgroup_id_z();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63u;

    uint32_t pos = pos_ptr[0] + m_idx;
    const float* Q_m = Q + (uint64_t)m_idx * 4096u;
    float* po_base = partial_o + (uint64_t)m_idx * (16u * n_splits * 256u);
    float* pm_base = partial_m + (uint64_t)m_idx * (16u * n_splits);
    float* pl_base = partial_l + (uint64_t)m_idx * (16u * n_splits);
    uint32_t n_sel = sel_cnt ? sel_cnt[0] : (pos >> 2);
    uint32_t tail_start = (pos >> 2) << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    uint32_t total_kv = n_sel * 4u + tail_len;

    uint32_t qh_base = kvh * 8u + warp * 2u;
    float m_i[2] = { -1e30f, -1e30f };
    float l_i[2] = { 0.0f, 0.0f };
    float o0[2] = {0,0}, o1[2] = {0,0}, o2[2] = {0,0}, o3[2] = {0,0};

    uint64_t total_blocks = (uint64_t)capacity * 16u;
    const uint16_t* k_dp = (const uint16_t*)(k_kv2 + total_blocks * 8u);
    const uint16_t* v_dp = (const uint16_t*)(v_kv2 + total_blocks * 8u);

    for (uint32_t idx = sp; idx < total_kv; idx += n_splits) {
        uint32_t kv_pos = (idx < n_sel * 4u)
            ? ((sel_blks ? sel_blks[idx >> 2] : (idx >> 2)) * 4u + (idx & 3u))
            : (tail_start + (idx - n_sel * 4u));
        uint64_t blk_base = ((uint64_t)(kv_pos & (capacity - 1u)) * 2u + kvh) * 8u;

        // 256 threads each dequantize 1 element from 2-bit packed qs (4 elems/byte)
        uint32_t bi = tid >> 5;
        uint32_t el = tid & 31u;
        float dk = fp16_to_f32(k_dp[blk_base + bi]);
        uint8_t bk = k_kv2[(blk_base + bi) * 8u + (el >> 2)];
        float qk = (float)((bk >> ((el & 3u) * 2u)) & 3u) - 1.5f;
        lds_qsa_k[tid] = dk * qk;

        float dv = fp16_to_f32(v_dp[blk_base + bi]);
        uint8_t bv = v_kv2[(blk_base + bi) * 8u + (el >> 2)];
        float qv = (float)((bv >> ((el & 3u) * 2u)) & 3u) - 1.5f;
        lds_qsa_v[tid] = dv * qv;
        LDS_BARRIER();

        float k0 = lds_qsa_k[lane], k1 = lds_qsa_k[lane + 64u], k2 = lds_qsa_k[lane + 128u], k3 = lds_qsa_k[lane + 192u];
        float v0 = lds_qsa_v[lane], v1 = lds_qsa_v[lane + 64u], v2 = lds_qsa_v[lane + 128u], v3 = lds_qsa_v[lane + 192u];
        for (uint32_t j = 0; j < 2u; j++) {
            const float* qp = Q_m + (uint64_t)(qh_base + j) * 256u;
            float sc = w64_sum(qp[lane]*k0 + qp[lane+64u]*k1 + qp[lane+128u]*k2 + qp[lane+192u]*k3) * qk_scale;
            float mn = (sc > m_i[j]) ? sc : m_i[j];
            float al = __builtin_expf(m_i[j] - mn);
            float pv = __builtin_expf(sc - mn);
            l_i[j] = l_i[j] * al + pv;
            o0[j] = o0[j] * al + pv * v0;
            o1[j] = o1[j] * al + pv * v1;
            o2[j] = o2[j] * al + pv * v2;
            o3[j] = o3[j] * al + pv * v3;
            m_i[j] = mn;
        }
        LDS_BARRIER();
    }
    for (uint32_t j = 0; j < 2u; j++) {
        uint32_t qh = qh_base + j;
        float* po = po_base + ((uint64_t)qh * n_splits + sp) * 256u;
        po[lane] = o0[j]; po[lane + 64u] = o1[j]; po[lane + 128u] = o2[j]; po[lane + 192u] = o3[j];
        if (lane == 0u) {
            pm_base[(uint64_t)qh * n_splits + sp] = m_i[j];
            pl_base[(uint64_t)qh * n_splits + sp] = l_i[j];
        }
    }
}

// Combine 16 QSA splits + inline sigmoid(gate_h) epilogue -> y[M, 4096] + Q8_1 y_q8
// Grid: (16, M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qsa_sparse_combine_q8_1_f32(const float* __restrict__ partial_o,
                                 const float* __restrict__ partial_m,
                                 const float* __restrict__ partial_l,
                                 const float* __restrict__ gate,
                                 float* __restrict__ y_out,
                                 block_q8_1_exact* __restrict__ y_q8,
                                 uint32_t n_splits) {
    uint32_t qh = __builtin_amdgcn_workgroup_id_x();
    uint32_t m_idx = __builtin_amdgcn_workgroup_id_y();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const float* po_base = partial_o + (uint64_t)m_idx * (16u * n_splits * 256u);
    const float* pm_base = partial_m + (uint64_t)m_idx * (16u * n_splits);
    const float* pl_base = partial_l + (uint64_t)m_idx * (16u * n_splits);
    const float* g_base = gate + (uint64_t)m_idx * 4096u;
    float* y_base = y_out + (uint64_t)m_idx * 4096u;
    block_q8_1_exact* yq_base = y_q8 + (uint64_t)m_idx * 128u;

    float g_max = -1e30f;
    for (uint32_t sp = 0; sp < n_splits; sp++) {
        float m = pm_base[(uint64_t)qh * n_splits + sp];
        if (m > g_max) g_max = m;
    }
    float acc = 0.0f;
    float l_sum = 0.0f;
    for (uint32_t sp = 0; sp < n_splits; sp++) {
        float l = pl_base[(uint64_t)qh * n_splits + sp];
        if (l > 0.0f) {
            float w = __builtin_expf(pm_base[(uint64_t)qh * n_splits + sp] - g_max);
            l_sum += l * w;
            acc += po_base[((uint64_t)qh * n_splits + sp) * 256u + tid] * w;
        }
    }
    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    val *= fast_sigmoid(g_base[(uint64_t)qh * 256u + tid]);
    y_base[(uint64_t)qh * 256u + tid] = val;
    q8_1_store_sub32(val, tid, &yq_base[(uint64_t)qh * 8u + (tid >> 5)]);
}

// ============================================================================
// 6. 256-Expert MoE Router + Folded Shared Expert Gate + SwiGLU + Reduce
// ============================================================================
// Fused 256-expert router + top-8 softmax (norm_topk_prob) + scalar shared gate
// Grid: (1, M, 1), Block: (256, 1, 1) -> 1 thread per expert (256 experts)
static __attribute__((address_space(3), loader_uninitialized)) float lds_rt_val[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_rt_idx[256];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_router_f32(const uint16_t* __restrict__ w_router_bf16, // [256, dim] BF16
                          const uint16_t* __restrict__ w_shexp_bf16,  // [dim] BF16 (or null)
                          const float* __restrict__ x,                // [M, dim]
                          uint32_t* __restrict__ topk_idx,            // [M, 8]
                          float* __restrict__ topk_w,                 // [M, 9] (0..7 routed, 8 shared)
                          uint32_t dim, uint32_t norm_topk_prob) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    const float* xr = x + (uint64_t)m * dim;
    const uint16_t* wr = w_router_bf16 + (uint64_t)tid * dim;

    float sum = 0.0f;
    for (uint32_t i = 0; i < dim; i += 4u) {
        float4 xv = *(const float4*)(xr + i);
        sum += bf16_to_f32(wr[i+0]) * xv.x + bf16_to_f32(wr[i+1]) * xv.y
             + bf16_to_f32(wr[i+2]) * xv.z + bf16_to_f32(wr[i+3]) * xv.w;
    }
    lds_rt_val[tid] = sum;
    lds_rt_idx[tid] = tid;
    LDS_BARRIER();

    // Softmax over 256 logits (stable max)
    float lmax = lds_rt_val[0];
    for (uint32_t i = 1; i < 256u; i++) if (lds_rt_val[i] > lmax) lmax = lds_rt_val[i];
    float ex = __builtin_expf(sum - lmax);
    lds_rt_val[tid] = ex;
    LDS_BARRIER();
    float ex_sum = 0.0f;
    for (uint32_t i = 0; i < 256u; i++) ex_sum += lds_rt_val[i];
    float prob = ex / ex_sum;
    lds_rt_val[tid] = prob;
    LDS_BARRIER();

    if (tid == 0u) {
        float wsum = 0.0f;
        uint32_t chosen[8];
        float cw[8];
        for (uint32_t k = 0; k < 8u; k++) {
            float bv = -1.0f;
            uint32_t bi = 0u;
            for (uint32_t e = 0; e < 256u; e++) {
                if (lds_rt_val[e] > bv) { bv = lds_rt_val[e]; bi = e; }
            }
            chosen[k] = bi;
            cw[k] = bv;
            wsum += bv;
            lds_rt_val[bi] = -2.0f;
        }
        float inv_w = (norm_topk_prob && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t k = 0; k < 8u; k++) {
            topk_idx[(uint64_t)m * 8u + k] = chosen[k];
            topk_w[(uint64_t)m * 9u + k] = cw[k] * inv_w;
        }
    }

    // Shared expert scalar gate w_sh = sigmoid(dot(w_shexp_bf16, x))
    if (w_shexp_bf16) {
        float sh_acc = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256u) {
            sh_acc += bf16_to_f32(w_shexp_bf16[i]) * xr[i];
        }
        sh_acc = w64_sum(sh_acc);
        if ((tid & 63u) == 0u) lds_hc_rn[tid >> 6] = sh_acc;
        LDS_BARRIER();
        if (tid == 0u) {
            float tot = lds_hc_rn[0] + lds_hc_rn[1] + lds_hc_rn[2] + lds_hc_rn[3];
            topk_w[(uint64_t)m * 9u + 8u] = fast_sigmoid(tot);
        }
    } else if (tid == 0u) {
        topk_w[(uint64_t)m * 9u + 8u] = 1.0f;
    }
}

// Fast parallel top-8 softmax + shared-expert scalar gate over precomputed router_logits[M, 256]
// Grid: (1, M, 1), Block: (256, 1, 1) — warp reductions + warp-parallel top-8!
static __attribute__((address_space(3), loader_uninitialized)) float lds_tk_v[32];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_tk_i[32];

static inline float w64_max(float v) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63u;
    for (uint32_t s = 1; s <= 32; s <<= 1) {
        union { float f; int i; } u; u.f = v;
        u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ s) << 2), u.i);
        if (u.f > v) v = u.f;
    }
    return v;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_topk_f32(const float* __restrict__ router_logits, // [M, 256]
                        const uint16_t* __restrict__ w_shexp_bf16,
                        const float* __restrict__ x,             // [M, dim]
                        uint32_t* __restrict__ topk_idx,         // [M, 8]
                        float* __restrict__ topk_w,              // [M, 9]
                        uint32_t dim, uint32_t norm_topk_prob) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63u;
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    float sum = router_logits[(uint64_t)m * 256u + tid];

    // Parallel max over 256
    float wm = w64_max(sum);
    if (lane == 0u) lds_hc_rn[warp] = wm;
    LDS_BARRIER();
    float lmax = lds_hc_rn[0];
    if (lds_hc_rn[1] > lmax) lmax = lds_hc_rn[1];
    if (lds_hc_rn[2] > lmax) lmax = lds_hc_rn[2];
    if (lds_hc_rn[3] > lmax) lmax = lds_hc_rn[3];

    // Parallel exp + sum over 256
    float ex = __builtin_expf(sum - lmax);
    float ws = w64_sum(ex);
    if (lane == 0u) lds_hc_rn[warp] = ws;
    LDS_BARRIER();
    float ex_sum = lds_hc_rn[0] + lds_hc_rn[1] + lds_hc_rn[2] + lds_hc_rn[3];
    float prob = ex / ex_sum;

    // Each of 4 warps extracts its top-8 from 64 experts into lds_tk_{v,i}[warp*8 + k]
    float cur = prob;
    for (uint32_t k = 0; k < 8u; k++) {
        float bm = w64_max(cur);
        uint64_t mask = __builtin_amdgcn_ballot_w64(cur == bm);
        uint32_t win_lane = (uint32_t)__builtin_ctzll(mask);
        if (lane == win_lane) {
            lds_tk_v[warp * 8u + k] = cur;
            lds_tk_i[warp * 8u + k] = tid;
            cur = -2.0f;
        }
    }
    LDS_BARRIER();

    // Thread 0 merges 32 candidates -> top-8 (only 8*32 = 256 ops instead of 2048!)
    if (tid == 0u) {
        float wsum = 0.0f;
        uint32_t chosen[8];
        float cw[8];
        for (uint32_t k = 0; k < 8u; k++) {
            float bv = -1.0f;
            uint32_t bi = 0u;
            for (uint32_t e = 0; e < 32u; e++) {
                if (lds_tk_v[e] > bv) { bv = lds_tk_v[e]; bi = e; }
            }
            chosen[k] = lds_tk_i[bi];
            cw[k] = bv;
            wsum += bv;
            lds_tk_v[bi] = -2.0f;
        }
        float inv_w = (norm_topk_prob && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t k = 0; k < 8u; k++) {
            topk_idx[(uint64_t)m * 8u + k] = chosen[k];
            topk_w[(uint64_t)m * 9u + k] = cw[k] * inv_w;
        }
    }
    if (w_shexp_bf16) {
        const float* xr = x + (uint64_t)m * dim;
        float sh_acc = 0.0f;
        for (uint32_t i = tid; i < dim; i += 256u) {
            sh_acc += bf16_to_f32(w_shexp_bf16[i]) * xr[i];
        }
        sh_acc = w64_sum(sh_acc);
        if (lane == 0u) lds_hc_rn[warp] = sh_acc;
        LDS_BARRIER();
        if (tid == 0u) {
            float tot = lds_hc_rn[0] + lds_hc_rn[1] + lds_hc_rn[2] + lds_hc_rn[3];
            topk_w[(uint64_t)m * 9u + 8u] = fast_sigmoid(tot);
        }
    } else if (tid == 0u) {
        topk_w[(uint64_t)m * 9u + 8u] = 1.0f;
    }
}

// SwiGLU + Q8_1 quantize across 9 expert slots (8 routed + 1 folded shared expert)
// Grid: (ceil(ffn_dim / 256), 9, M), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_swiglu_q8_1_f32(const float* __restrict__ gate, // [M, 9, ffn_dim]
                           const float* __restrict__ up,   // [M, 9, ffn_dim]
                           block_q8_1_exact* __restrict__ y_q8,
                           uint32_t ffn_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256u + tid;
    uint32_t slot = __builtin_amdgcn_workgroup_id_y();
    uint32_t m = __builtin_amdgcn_workgroup_id_z();
    if (i >= ffn_dim) return;
    uint64_t idx = ((uint64_t)m * 9u + slot) * ffn_dim + i;
    float val = fast_silu(gate[idx]) * up[idx];
    q8_1_store_sub32(val, tid, &y_q8[((uint64_t)m * 9u + slot) * (ffn_dim >> 5) + (i >> 5)]);
}

// Reduce 8 routed experts + folded shared expert (slot 8) -> y[M, dim]
// Grid: (ceil(dim / 256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_reduce_f32(const float* __restrict__ exp_out, // [M, 9, dim]
                          const float* __restrict__ topk_w,  // [M, 9]
                          float* __restrict__ y_out,         // [M, dim]
                          uint32_t dim) {
    uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (d >= dim) return;
    float acc = 0.0f;
    for (uint32_t s = 0; s < 9u; s++) {
        acc += topk_w[(uint64_t)m * 9u + s] * exp_out[((uint64_t)m * 9u + s) * dim + d];
    }
    y_out[(uint64_t)m * dim + d] = acc;
}

// ============================================================================
// 7. SoA uint4 Q8_1 / sudot4 GEMV & Folded-Shared MoE Kernels (<= 64 VGPRs, 0 spills)
// ============================================================================
static inline int32_t pack_iq4nl_lo(uint32_t u) {
    uint32_t b0 = (uint32_t)(uint8_t)kvalues_iq4nl[u & 0xFu];
    uint32_t b1 = (uint32_t)(uint8_t)kvalues_iq4nl[(u >> 8) & 0xFu];
    uint32_t b2 = (uint32_t)(uint8_t)kvalues_iq4nl[(u >> 16) & 0xFu];
    uint32_t b3 = (uint32_t)(uint8_t)kvalues_iq4nl[(u >> 24) & 0xFu];
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

static inline int32_t pack_iq4nl_hi(uint32_t u) {
    uint32_t b0 = (uint32_t)(uint8_t)kvalues_iq4nl[(u >> 4) & 0xFu];
    uint32_t b1 = (uint32_t)(uint8_t)kvalues_iq4nl[(u >> 12) & 0xFu];
    uint32_t b2 = (uint32_t)(uint8_t)kvalues_iq4nl[(u >> 20) & 0xFu];
    uint32_t b3 = (uint32_t)(uint8_t)kvalues_iq4nl[(u >> 28) & 0xFu];
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Generic helper macro for SoA Q8_0 (qb=32, mb=2) GEMV / MoE (subwave4: 64 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_q8_0_q8_1(const uint8_t* __restrict__ W,
                          const block_q8_1_exact* __restrict__ X,
                          float* __restrict__ Y,
                          uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64u + (tid >> 2);
    if (row >= out_dim) return;
    uint32_t sub = tid & 3u;
    uint32_t nb = in_dim >> 5;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint4* qp = (const uint4*)(W + ((uint64_t)row * nb) * 32u);
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 32u) + (uint64_t)row * nb;

    float acc[4] = {0,0,0,0};
    for (uint32_t b = sub; b < nb; b += 4u) {
        float wd = fp16_to_f32(dp[b]);
        uint4 w0 = qp[(uint64_t)b * 2u + 0u];
        uint4 w1 = qp[(uint64_t)b * 2u + 1u];
        for (uint32_t m = 0; m < M; m++) {
            const block_q8_1_exact* xb = X + (uint64_t)m * nb + b;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.x, 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.y, 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.z, 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.w, 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.x, 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.y, 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.z, 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.w, 1, x4[7], idot, 0);
            acc[m] += (wd * xb->d) * (float)idot;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave4_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// Wide SoA Q8_0 (subwave32: 8 rows/WG) for small out_dim x large in_dim (e.g. hc_down 260x8192 -> 33 WGs!)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_q8_0_q8_1_wide(const uint8_t* __restrict__ W,
                               const block_q8_1_exact* __restrict__ X,
                               float* __restrict__ Y,
                               uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 8u + (tid >> 5);
    if (row >= out_dim) return;
    uint32_t sub = tid & 31u;
    uint32_t nb = in_dim >> 5;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint4* qp = (const uint4*)(W + ((uint64_t)row * nb) * 32u);
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 32u) + (uint64_t)row * nb;

    float acc[4] = {0,0,0,0};
    for (uint32_t b = sub; b < nb; b += 32u) {
        float wd = fp16_to_f32(dp[b]);
        uint4 w0 = qp[(uint64_t)b * 2u + 0u];
        uint4 w1 = qp[(uint64_t)b * 2u + 1u];
        for (uint32_t m = 0; m < M; m++) {
            const block_q8_1_exact* xb = X + (uint64_t)m * nb + b;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.x, 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.y, 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.z, 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.w, 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.x, 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.y, 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.z, 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.w, 1, x4[7], idot, 0);
            acc[m] += (wd * xb->d) * (float)idot;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave32_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// Wide SoA BF16 GEMV (subwave32: 8 rows/WG, uint4 = 8 BF16s/load) for MoE router (256x2048 -> 32 WGs!) & beta_alpha (64x2048 -> 8 WGs!)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_bf16_f32_wide(const uint16_t* __restrict__ W,
                              const float* __restrict__ X,
                              float* __restrict__ Y,
                              uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 8u + (tid >> 5);
    if (row >= out_dim) return;
    uint32_t sub = tid & 31u;
    const uint4* wr4 = (const uint4*)(W + (uint64_t)row * in_dim);
    uint32_t n8 = in_dim >> 3;
    float acc[4] = {0,0,0,0};
    for (uint32_t k = sub; k < n8; k += 32u) {
        uint4 wv = wr4[k];
        float w0 = bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)), w1 = bf16_to_f32((uint16_t)(wv.x >> 16));
        float w2 = bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), w3 = bf16_to_f32((uint16_t)(wv.y >> 16));
        float w4 = bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), w5 = bf16_to_f32((uint16_t)(wv.z >> 16));
        float w6 = bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), w7 = bf16_to_f32((uint16_t)(wv.w >> 16));
        uint32_t i = k << 3;
        for (uint32_t m = 0; m < M; m++) {
            float4 x0 = *(const float4*)(X + (uint64_t)m * in_dim + i);
            float4 x1 = *(const float4*)(X + (uint64_t)m * in_dim + i + 4u);
            acc[m] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w
                    + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave32_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// SoA BF16 / F32 dense GEMV for HC projections & routers (subwave4: 64 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_bf16_f32(const uint16_t* __restrict__ W,
                         const float* __restrict__ X,
                         float* __restrict__ Y,
                         uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64u + (tid >> 2);
    if (row >= out_dim) return;
    uint32_t sub = tid & 3u;
    const uint16_t* wr = W + (uint64_t)row * in_dim;
    float acc[4] = {0,0,0,0};
    for (uint32_t i = sub * 4u; i < in_dim; i += 16u) {
        float w0 = bf16_to_f32(wr[i+0]), w1 = bf16_to_f32(wr[i+1]);
        float w2 = bf16_to_f32(wr[i+2]), w3 = bf16_to_f32(wr[i+3]);
        for (uint32_t m = 0; m < M; m++) {
            float4 xv = *(const float4*)(X + (uint64_t)m * in_dim + i);
            acc[m] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave4_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// SoA Q4_K (qb=128, mb=16) x Q8_1 sudot4 GEMV (subwave8: 32 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_q4_k_q8_1(const uint8_t* __restrict__ W,
                          const block_q8_1_exact* __restrict__ X,
                          float* __restrict__ Y,
                          uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub = tid & 7u;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32u + (tid >> 3);
    if (row >= out_dim) return;
    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 128u;
    const uint8_t* mp_row = W + total_blocks * 128u + ((uint64_t)row * nb) * 16u;

    float acc[4] = {0,0,0,0};
    for (uint32_t b = 0; b < nb; b++) {
        uint4 m4 = *(const uint4*)(mp_row + (uint64_t)b * 16u);
        float d = fp16_to_f32((uint16_t)(m4.x & 0xFFFFu));
        float dmin = fp16_to_f32((uint16_t)(m4.x >> 16));
        uint32_t s_val, m_val;
        if (sub < 4u) {
            s_val = (m4.y >> (sub * 8u)) & 63u;
            m_val = (m4.z >> (sub * 8u)) & 63u;
        } else {
            uint32_t s4 = sub - 4u;
            uint32_t sc8 = (m4.w >> (s4 * 8u)) & 0xFFu;
            s_val = (sc8 & 0xFu) | ((((m4.y >> (s4 * 8u)) & 0xFFu) >> 6) << 4);
            m_val = (sc8 >> 4) | ((((m4.z >> (s4 * 8u)) & 0xFFu) >> 6) << 4);
        }
        float ds = d * (float)s_val;
        float dm = dmin * (float)m_val;

        uint32_t grp = sub >> 1; // 0..3
        uint32_t hi = sub & 1u;
        const uint4* q4 = (const uint4*)(qp_row + (uint64_t)b * 128u + grp * 32u);
        uint4 v0 = q4[0], v1 = q4[1];
        uint32_t sh = hi * 4u;
        int32_t w0 = (int32_t)((v0.x >> sh) & 0x0F0F0F0Fu);
        int32_t w1 = (int32_t)((v0.y >> sh) & 0x0F0F0F0Fu);
        int32_t w2 = (int32_t)((v0.z >> sh) & 0x0F0F0F0Fu);
        int32_t w3 = (int32_t)((v0.w >> sh) & 0x0F0F0F0Fu);
        int32_t w4 = (int32_t)((v1.x >> sh) & 0x0F0F0F0Fu);
        int32_t w5 = (int32_t)((v1.y >> sh) & 0x0F0F0F0Fu);
        int32_t w6 = (int32_t)((v1.z >> sh) & 0x0F0F0F0Fu);
        int32_t w7 = (int32_t)((v1.w >> sh) & 0x0F0F0F0Fu);

        for (uint32_t m = 0; m < M; m++) {
            const block_q8_1_exact* xb = X + ((uint64_t)m * nb + b) * 8u + sub;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(0, w0, 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w1, 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w2, 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w3, 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w4, 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w5, 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w6, 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w7, 1, x4[7], idot, 0);
            acc[m] += ds * xb->d * (float)idot - dm * xb->s;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave8_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// Q5_K sub-block (32 weights) -> 8 packed unsigned-byte words; sub = 0..7
static inline float dot_soa_q5k_sub32(const uint8_t* qp_row, const uint8_t* mp_row,
                                      uint32_t b, uint32_t sub, const block_q8_1_exact* xb) {
    const uint8_t* mp = mp_row + (uint64_t)b * 16u;
    float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
    float dmin = fp16_to_f32((uint16_t)mp[2] | ((uint16_t)mp[3] << 8));
    const uint8_t* sc = mp + 4u;
    uint32_t s_val = (sub < 4u) ? (sc[sub] & 63u) : ((sc[sub + 4u] & 0xFu) | ((sc[sub - 4u] >> 6) << 4));
    uint32_t m_val = (sub < 4u) ? (sc[sub + 4u] & 63u) : ((sc[sub + 4u] >> 4) | ((sc[sub] >> 6) << 4));
    const uint32_t* qs4 = (const uint32_t*)(qp_row + (uint64_t)b * 160u + (sub >> 1) * 32u);
    const uint32_t* qh4 = (const uint32_t*)(qp_row + (uint64_t)b * 160u + 128u);
    uint32_t sh = (sub & 1u) * 4u;
    const int32_t* x4 = (const int32_t*)xb->qs;
    int32_t idot = 0;
    for (uint32_t k = 0; k < 8u; k++) {
        uint32_t lo = (qs4[k] >> sh) & 0x0F0F0F0Fu;
        uint32_t hb = ((qh4[k] >> sub) & 0x01010101u) << 4;
        idot = __builtin_amdgcn_sudot4(0, (int32_t)(lo | hb), 1, x4[k], idot, 0);
    }
    return d * (float)s_val * xb->d * (float)idot - dmin * (float)m_val * xb->s;
}

// SoA Q5_K (qb=160, mb=16) x Q8_1 sudot4 GEMV (dense, subwave8: 32 rows/WG, uint4 hoisted across M!)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_q5_k_q8_1(const uint8_t* __restrict__ W,
                          const block_q8_1_exact* __restrict__ X,
                          float* __restrict__ Y,
                          uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub = tid & 7u;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32u + (tid >> 3);
    if (row >= out_dim) return;
    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 160u;
    const uint8_t* mp_row = W + total_blocks * 160u + ((uint64_t)row * nb) * 16u;
    uint32_t sh = (sub & 1u) * 4u;
    float acc[4] = {0,0,0,0};
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t* mp = mp_row + (uint64_t)b * 16u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        float dmin = fp16_to_f32((uint16_t)mp[2] | ((uint16_t)mp[3] << 8));
        const uint8_t* sc = mp + 4u;
        uint32_t s_val = (sub < 4u) ? (sc[sub] & 63u) : ((sc[sub + 4u] & 0xFu) | ((sc[sub - 4u] >> 6) << 4));
        uint32_t m_val = (sub < 4u) ? (sc[sub + 4u] & 63u) : ((sc[sub + 4u] >> 4) | ((sc[sub] >> 6) << 4));
        float ds = d * (float)s_val;
        float dm = dmin * (float)m_val;
        const uint4* q4 = (const uint4*)(qp_row + (uint64_t)b * 160u + (sub >> 1) * 32u);
        const uint4* h4 = (const uint4*)(qp_row + (uint64_t)b * 160u + 128u);
        uint4 v0 = q4[0], v1 = q4[1];
        uint4 hv0 = h4[0], hv1 = h4[1];
        int32_t w0 = (int32_t)(((v0.x >> sh) & 0x0F0F0F0Fu) | (((hv0.x >> sub) & 0x01010101u) << 4));
        int32_t w1 = (int32_t)(((v0.y >> sh) & 0x0F0F0F0Fu) | (((hv0.y >> sub) & 0x01010101u) << 4));
        int32_t w2 = (int32_t)(((v0.z >> sh) & 0x0F0F0F0Fu) | (((hv0.z >> sub) & 0x01010101u) << 4));
        int32_t w3 = (int32_t)(((v0.w >> sh) & 0x0F0F0F0Fu) | (((hv0.w >> sub) & 0x01010101u) << 4));
        int32_t w4 = (int32_t)(((v1.x >> sh) & 0x0F0F0F0Fu) | (((hv1.x >> sub) & 0x01010101u) << 4));
        int32_t w5 = (int32_t)(((v1.y >> sh) & 0x0F0F0F0Fu) | (((hv1.y >> sub) & 0x01010101u) << 4));
        int32_t w6 = (int32_t)(((v1.z >> sh) & 0x0F0F0F0Fu) | (((hv1.z >> sub) & 0x01010101u) << 4));
        int32_t w7 = (int32_t)(((v1.w >> sh) & 0x0F0F0F0Fu) | (((hv1.w >> sub) & 0x01010101u) << 4));
        for (uint32_t m = 0; m < M; m++) {
            const block_q8_1_exact* xb = X + ((uint64_t)m * nb + b) * 8u + sub;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(0, w0, 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w1, 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w2, 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w3, 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w4, 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w5, 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w6, 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, w7, 1, x4[7], idot, 0);
            acc[m] += ds * xb->d * (float)idot - dm * xb->s;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave8_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// SoA Q6_K (qb=208, mb=2) x Q8_1 sudot4 GEMV (LM head & dense, subwave8: 32 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_q6_k_q8_1(const uint8_t* __restrict__ W,
                          const block_q8_1_exact* __restrict__ X,
                          float* __restrict__ Y,
                          uint32_t M, uint32_t out_dim, uint32_t in_dim, uint32_t total_rows) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub = tid & 7u;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32u + (tid >> 3);
    if (row >= out_dim) return;
    uint32_t nb = in_dim >> 8;
    uint64_t total_blocks = (uint64_t)total_rows * nb;
    const uint8_t* qp_row = W + ((uint64_t)row * nb) * 208u;
    const uint16_t* dp_row = (const uint16_t*)(W + total_blocks * 208u) + (uint64_t)row * nb;

    float acc[4] = {0,0,0,0};
    for (uint32_t b = 0; b < nb; b++) {
        float d = fp16_to_f32(dp_row[b]);
        const uint8_t* qp = qp_row + (uint64_t)b * 208u;
        uint32_t half_idx = sub >> 2;
        uint32_t qtr = sub & 3u;
        const uint8_t* ql = qp + half_idx * 64u + ((qtr & 1u) * 32u);
        const uint8_t* qh = qp + 128u + half_idx * 32u;
        const int8_t* sc = (const int8_t*)(qp + 192u + half_idx * 8u + qtr * 2u);
        uint32_t shift_qh = qtr * 2u;
        uint32_t shift_ql = (qtr >> 1) * 4u;
        float d0 = d * (float)sc[0];
        float d1 = d * (float)sc[1];

        int32_t w[8];
        for (int g = 0; g < 8; g++) {
            int l = g * 4;
            int32_t q0 = (int32_t)(((ql[l+0] >> shift_ql) & 0xFu) | (((qh[l+0] >> shift_qh) & 3u) << 4)) - 32;
            int32_t q1 = (int32_t)(((ql[l+1] >> shift_ql) & 0xFu) | (((qh[l+1] >> shift_qh) & 3u) << 4)) - 32;
            int32_t q2 = (int32_t)(((ql[l+2] >> shift_ql) & 0xFu) | (((qh[l+2] >> shift_qh) & 3u) << 4)) - 32;
            int32_t q3 = (int32_t)(((ql[l+3] >> shift_ql) & 0xFu) | (((qh[l+3] >> shift_qh) & 3u) << 4)) - 32;
            w[g] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | (q3 << 24);
        }
        for (uint32_t m = 0; m < M; m++) {
            const block_q8_1_exact* xb = X + ((uint64_t)m * nb + b) * 8u + sub;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot0 = 0, idot1 = 0;
            idot0 = __builtin_amdgcn_sudot4(1, w[0], 1, x4[0], idot0, 0);
            idot0 = __builtin_amdgcn_sudot4(1, w[1], 1, x4[1], idot0, 0);
            idot0 = __builtin_amdgcn_sudot4(1, w[2], 1, x4[2], idot0, 0);
            idot0 = __builtin_amdgcn_sudot4(1, w[3], 1, x4[3], idot0, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[4], 1, x4[4], idot1, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[5], 1, x4[5], idot1, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[6], 1, x4[6], idot1, 0);
            idot1 = __builtin_amdgcn_sudot4(1, w[7], 1, x4[7], idot1, 0);
            acc[m] += xb->d * (d0 * (float)idot0 + d1 * (float)idot1);
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave8_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// SoA Q4_0 (qb=16, mb=2) x Q8_1 sudot4 GEMV (MTP blk.40 & dense, subwave4: 64 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_q4_0_q8_1(const uint8_t* __restrict__ W,
                          const block_q8_1_exact* __restrict__ X,
                          float* __restrict__ Y,
                          uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64u + (tid >> 2);
    if (row >= out_dim) return;
    uint32_t sub = tid & 3u;
    uint32_t nb = in_dim >> 5;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint4* qp = (const uint4*)(W + ((uint64_t)row * nb) * 16u);
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 16u) + (uint64_t)row * nb;

    float acc[4] = {0,0,0,0};
    for (uint32_t b = sub; b < nb; b += 4u) {
        float wd = fp16_to_f32(dp[b]);
        uint4 wq = qp[b];
        int32_t wl0 = (int32_t)(wq.x & 0x0F0F0F0Fu), wl1 = (int32_t)(wq.y & 0x0F0F0F0Fu);
        int32_t wl2 = (int32_t)(wq.z & 0x0F0F0F0Fu), wl3 = (int32_t)(wq.w & 0x0F0F0F0Fu);
        int32_t wh0 = (int32_t)((wq.x >> 4) & 0x0F0F0F0Fu), wh1 = (int32_t)((wq.y >> 4) & 0x0F0F0F0Fu);
        int32_t wh2 = (int32_t)((wq.z >> 4) & 0x0F0F0F0Fu), wh3 = (int32_t)((wq.w >> 4) & 0x0F0F0F0Fu);
        for (uint32_t m = 0; m < M; m++) {
            const block_q8_1_exact* xb = X + (uint64_t)m * nb + b;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(0, wl0, 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, wl1, 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, wl2, 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, wl3, 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, wh0, 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, wh1, 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, wh2, 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(0, wh3, 1, x4[7], idot, 0);
            acc[m] += wd * (xb->d * (float)idot - 8.0f * xb->s);
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave4_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// SoA IQ4_NL (qb=16, mb=2) x Q8_1 sudot4 GEMV (subwave4: 64 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_gemv_iq4_nl_q8_1(const uint8_t* __restrict__ W,
                            const block_q8_1_exact* __restrict__ X,
                            float* __restrict__ Y,
                            uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64u + (tid >> 2);
    if (row >= out_dim) return;
    uint32_t sub = tid & 3u;
    uint32_t nb = in_dim >> 5;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint4* qp = (const uint4*)(W + ((uint64_t)row * nb) * 16u);
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 16u) + (uint64_t)row * nb;

    float acc[4] = {0,0,0,0};
    for (uint32_t b = sub; b < nb; b += 4u) {
        float wd = fp16_to_f32(dp[b]);
        uint4 wq = qp[b];
        int32_t wl0 = pack_iq4nl_lo(wq.x), wl1 = pack_iq4nl_lo(wq.y);
        int32_t wl2 = pack_iq4nl_lo(wq.z), wl3 = pack_iq4nl_lo(wq.w);
        int32_t wh0 = pack_iq4nl_hi(wq.x), wh1 = pack_iq4nl_hi(wq.y);
        int32_t wh2 = pack_iq4nl_hi(wq.z), wh3 = pack_iq4nl_hi(wq.w);
        for (uint32_t m = 0; m < M; m++) {
            const block_q8_1_exact* xb = X + (uint64_t)m * nb + b;
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(1, wl0, 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wl1, 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wl2, 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wl3, 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh0, 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh1, 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh2, 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh3, 1, x4[7], idot, 0);
            acc[m] += (wd * xb->d) * (float)idot;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave4_sum(acc[m]);
        if (sub == 0u) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// Split Folded-Shared MoE Kernels for low VGPRs (<= 56 VGPRs, 0 spills!):
//  (a) qwen4_moe_gemv_iq2_q8_1: IQ2_XXS(16), IQ2_XS(17), IQ2_S(22), Q2_K(10)
//  (b) qwen4_moe_gemv_q34_q8_1: IQ3_S(21), IQ4_XS(23), Q4_K(12)
static inline float dot_soa_q4_0_sub32(const uint8_t* qp_row, const uint8_t* mp_row,
                                       uint32_t b, uint32_t sub, const block_q8_1_exact* xb) {
    const int32_t* x4 = (const int32_t*)xb->qs;
    uint4 wq = *(const uint4*)(qp_row + (uint64_t)b * 128u + sub * 16u);
    float wd = fp16_to_f32(((const uint16_t*)(mp_row + (uint64_t)b * 16u))[sub]);
    int32_t idot = 0;
    idot = __builtin_amdgcn_sudot4(0, (int32_t)(wq.x & 0x0F0F0F0Fu), 1, x4[0], idot, 0);
    idot = __builtin_amdgcn_sudot4(0, (int32_t)(wq.y & 0x0F0F0F0Fu), 1, x4[1], idot, 0);
    idot = __builtin_amdgcn_sudot4(0, (int32_t)(wq.z & 0x0F0F0F0Fu), 1, x4[2], idot, 0);
    idot = __builtin_amdgcn_sudot4(0, (int32_t)(wq.w & 0x0F0F0F0Fu), 1, x4[3], idot, 0);
    idot = __builtin_amdgcn_sudot4(0, (int32_t)((wq.x >> 4) & 0x0F0F0F0Fu), 1, x4[4], idot, 0);
    idot = __builtin_amdgcn_sudot4(0, (int32_t)((wq.y >> 4) & 0x0F0F0F0Fu), 1, x4[5], idot, 0);
    idot = __builtin_amdgcn_sudot4(0, (int32_t)((wq.z >> 4) & 0x0F0F0F0Fu), 1, x4[6], idot, 0);
    idot = __builtin_amdgcn_sudot4(0, (int32_t)((wq.w >> 4) & 0x0F0F0F0Fu), 1, x4[7], idot, 0);
    return wd * (xb->d * (float)idot - 8.0f * xb->s);
}

static inline float dot_soa_iq2_sub32(const uint8_t* qp_row, const uint8_t* mp_row,
                                      uint32_t b, uint32_t sub,
                                      const block_q8_1_exact* xb, uint32_t gtype) {
    if (gtype == 2u) return dot_soa_q4_0_sub32(qp_row, mp_row, b, sub, xb);
    const int32_t* x4 = (const int32_t*)xb->qs;
    if (gtype == 17u) {
        const uint8_t* mp = mp_row + (uint64_t)b * 10u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        uint8_t scb = mp[2u + sub];
        float dl0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        float dl1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
        const uint16_t* qs = (const uint16_t*)(qp_row + (uint64_t)b * 64u) + sub * 4u;
        float total = 0.0f;
        for (uint32_t g = 0; g < 4u; g++) {
            uint16_t q = qs[g];
            uint64_t grid = iq2xs_grid[q & 511u];
            uint8_t signs = ksigns_iq2xs[q >> 9];
            int32_t w0 = 0, w1 = 0;
            for (uint32_t k = 0; k < 4u; k++) {
                int32_t v0 = (int32_t)((grid >> (8u * k)) & 0xFFu);
                if (signs & kmask_iq2xs[k]) v0 = -v0;
                w0 |= (v0 & 0xFF) << (8u * k);
                int32_t v1 = (int32_t)((grid >> (8u * (k + 4u))) & 0xFFu);
                if (signs & kmask_iq2xs[k + 4u]) v1 = -v1;
                w1 |= (v1 & 0xFF) << (8u * k);
            }
            int32_t idot = __builtin_amdgcn_sudot4(1, w0, 1, x4[g * 2u], 0, 0);
            idot = __builtin_amdgcn_sudot4(1, w1, 1, x4[g * 2u + 1u], idot, 0);
            total += ((g < 2u) ? dl0 : dl1) * (float)idot;
        }
        return total * xb->d;
    } else if (gtype == 16u) {
        float d = fp16_to_f32(((const uint16_t*)mp_row)[b]);
        const uint8_t* qs = qp_row + (uint64_t)b * 64u + sub * 8u;
        uint32_t aux = (uint32_t)qs[4] | ((uint32_t)qs[5] << 8) | ((uint32_t)qs[6] << 16) | ((uint32_t)qs[7] << 24);
        float dl = d * (0.5f + (float)(aux >> 28)) * 0.25f;
        int32_t idot = 0;
        for (uint32_t g = 0; g < 4u; g++) {
            uint64_t grid = iq2xxs_grid[qs[g]];
            uint8_t signs = ksigns_iq2xs[(aux >> (7u * g)) & 127u];
            int32_t w0 = 0, w1 = 0;
            for (uint32_t k = 0; k < 4u; k++) {
                int32_t v0 = (int32_t)((grid >> (8u * k)) & 0xFFu);
                if (signs & kmask_iq2xs[k]) v0 = -v0;
                w0 |= (v0 & 0xFF) << (8u * k);
                int32_t v1 = (int32_t)((grid >> (8u * (k + 4u))) & 0xFFu);
                if (signs & kmask_iq2xs[k + 4u]) v1 = -v1;
                w1 |= (v1 & 0xFF) << (8u * k);
            }
            idot = __builtin_amdgcn_sudot4(1, w0, 1, x4[g * 2u], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w1, 1, x4[g * 2u + 1u], idot, 0);
        }
        return dl * xb->d * (float)idot;
    } else if (gtype == 22u) {
        float d = fp16_to_f32(((const uint16_t*)mp_row)[b]);
        const uint8_t* qp = qp_row + (uint64_t)b * 80u;
        const uint8_t* qs = qp + sub * 4u;
        const uint8_t* signs_p = qp + 32u + sub * 4u;
        uint8_t qh = qp[64u + sub];
        uint8_t scb = qp[72u + sub];
        float dl0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        float dl1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
        float total = 0.0f;
        for (uint32_t g = 0; g < 4u; g++) {
            uint32_t idx = (uint32_t)qs[g] | (((uint32_t)(qh >> (2u * g)) & 3u) << 8);
            uint64_t grid = iq2s_grid[idx];
            uint8_t signs = signs_p[g];
            int32_t w0 = 0, w1 = 0;
            for (uint32_t k = 0; k < 4u; k++) {
                int32_t v0 = (int32_t)((grid >> (8u * k)) & 0xFFu);
                if (signs & kmask_iq2xs[k]) v0 = -v0;
                w0 |= (v0 & 0xFF) << (8u * k);
                int32_t v1 = (int32_t)((grid >> (8u * (k + 4u))) & 0xFFu);
                if (signs & kmask_iq2xs[k + 4u]) v1 = -v1;
                w1 |= (v1 & 0xFF) << (8u * k);
            }
            int32_t idot = __builtin_amdgcn_sudot4(1, w0, 1, x4[g * 2u], 0, 0);
            idot = __builtin_amdgcn_sudot4(1, w1, 1, x4[g * 2u + 1u], idot, 0);
            total += ((g < 2u) ? dl0 : dl1) * (float)idot;
        }
        return total * xb->d;
    } else {
        // Q2_K SoA: qb=80 (qs[64]+scales[16]), mb=4 (d[2]+dmin[2])
        const uint8_t* mp = mp_row + (uint64_t)b * 4u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        float dmin = fp16_to_f32((uint16_t)mp[2] | ((uint16_t)mp[3] << 8));
        const uint8_t* qp = qp_row + (uint64_t)b * 80u;
        const uint8_t* scales = qp + 64u;
        uint32_t sh = (sub & 3u) * 2u;
        const uint8_t* qs = qp + (sub >> 2) * 32u;
        uint8_t sc0 = scales[sub * 2u + 0u];
        uint8_t sc1 = scales[sub * 2u + 1u];
        int32_t idot0 = 0, idot1 = 0;
        for (uint32_t g = 0; g < 4u; g++) {
            uint32_t w0 = ((qs[g*4+0] >> sh) & 3u) | (((qs[g*4+1] >> sh) & 3u) << 8)
                        | (((qs[g*4+2] >> sh) & 3u) << 16) | (((qs[g*4+3] >> sh) & 3u) << 24);
            uint32_t w1 = ((qs[16+g*4+0] >> sh) & 3u) | (((qs[16+g*4+1] >> sh) & 3u) << 8)
                        | (((qs[16+g*4+2] >> sh) & 3u) << 16) | (((qs[16+g*4+3] >> sh) & 3u) << 24);
            idot0 = __builtin_amdgcn_sudot4(0, (int32_t)w0, 1, x4[g], idot0, 0);
            idot1 = __builtin_amdgcn_sudot4(0, (int32_t)w1, 1, x4[4u + g], idot1, 0);
        }
        return d * xb->d * ((float)(sc0 & 0xFu) * (float)idot0 + (float)(sc1 & 0xFu) * (float)idot1)
             - dmin * xb->s * 0.5f * (float)((sc0 >> 4) + (sc1 >> 4));
    }
}

__attribute__((address_space(4))) static const uint32_t sign_mask4[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu,
};

static inline int32_t swar_apply_signs4(uint32_t grid4, uint32_t s4) {
    uint32_t m = sign_mask4[s4];
    return (int32_t)((grid4 ^ m) + (m & 0x01010101u));
}

static inline float dot_soa_q34_sub32(const uint8_t* qp_row, const uint8_t* mp_row,
                                      uint32_t b, uint32_t sub,
                                      const block_q8_1_exact* xb, uint32_t gtype) {
    if (gtype == 2u) return dot_soa_q4_0_sub32(qp_row, mp_row, b, sub, xb);
    const int32_t* x4 = (const int32_t*)xb->qs;
    if (gtype == 21u) {
        const uint8_t* mp = mp_row + (uint64_t)b * 14u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        uint8_t qh = mp[2u + sub];
        uint8_t scb = mp[10u + (sub >> 1)];
        float dl = d * (1.0f + 2.0f * (float)((sub & 1u) ? (scb >> 4) : (scb & 0xFu)));
        const uint8_t* qp = qp_row + (uint64_t)b * 96u;
        const uint8_t* qs = qp + sub * 8u;
        const uint8_t* signs_p = qp + 64u + sub * 4u;
        int32_t idot = 0;
        for (uint32_t g = 0; g < 4u; g++) {
            uint32_t g1 = iq3s_grid[(uint32_t)qs[2u * g + 0u] | (((uint32_t)qh << (8u - 2u * g)) & 256u)];
            uint32_t g2 = iq3s_grid[(uint32_t)qs[2u * g + 1u] | (((uint32_t)qh << (7u - 2u * g)) & 256u)];
            uint8_t signs = signs_p[g];
            int32_t w0 = swar_apply_signs4(g1, signs & 15u);
            int32_t w1 = swar_apply_signs4(g2, signs >> 4);
            idot = __builtin_amdgcn_sudot4(1, w0, 1, x4[g * 2u], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w1, 1, x4[g * 2u + 1u], idot, 0);
        }
        return dl * xb->d * (float)idot;
    } else if (gtype == 13u) {
        return dot_soa_q5k_sub32(qp_row, mp_row, b, sub, xb);
    } else if (gtype == 18u) {
        // IQ3_XXS SoA: qb=96 (64 grid idx + 32 scales/signs), mb=2 (d)
        float d = fp16_to_f32(((const uint16_t*)mp_row)[b]);
        const uint8_t* qp = qp_row + (uint64_t)b * 96u;
        const uint8_t* qs = qp + sub * 8u;
        uint32_t aux = *(const uint32_t*)(qp + 64u + sub * 4u);
        float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        int32_t idot = 0;
        for (uint32_t g = 0; g < 4u; g++) {
            uint32_t g1 = iq3xxs_grid[qs[2u * g + 0u]];
            uint32_t g2 = iq3xxs_grid[qs[2u * g + 1u]];
            uint8_t signs = ksigns_iq2xs[(aux >> (7u * g)) & 127u];
            int32_t w0 = swar_apply_signs4(g1, signs & 15u);
            int32_t w1 = swar_apply_signs4(g2, signs >> 4);
            idot = __builtin_amdgcn_sudot4(1, w0, 1, x4[g * 2u], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, w1, 1, x4[g * 2u + 1u], idot, 0);
        }
        return db * xb->d * (float)idot;
    } else if (gtype == 23u) {
        const uint8_t* mp = mp_row + (uint64_t)b * 8u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        uint16_t sh = (uint16_t)mp[2] | ((uint16_t)mp[3] << 8);
        uint8_t sl = mp[4u + (sub >> 1)];
        int32_t ls = (int32_t)(((sub & 1u) ? (sl >> 4) : (sl & 0xFu)) | (((sh >> (2u * sub)) & 3u) << 4)) - 32;
        uint4 wq = *(const uint4*)(qp_row + (uint64_t)b * 128u + sub * 16u);
        int32_t idot = 0;
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_lo(wq.x), 1, x4[0], idot, 0);
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_lo(wq.y), 1, x4[1], idot, 0);
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_lo(wq.z), 1, x4[2], idot, 0);
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_lo(wq.w), 1, x4[3], idot, 0);
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_hi(wq.x), 1, x4[4], idot, 0);
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_hi(wq.y), 1, x4[5], idot, 0);
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_hi(wq.z), 1, x4[6], idot, 0);
        idot = __builtin_amdgcn_sudot4(1, pack_iq4nl_hi(wq.w), 1, x4[7], idot, 0);
        return (d * (float)ls) * xb->d * (float)idot;
    } else {
        // Q4_K SoA: qb=128, mb=16
        const uint8_t* mp = mp_row + (uint64_t)b * 16u;
        float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
        float dmin = fp16_to_f32((uint16_t)mp[2] | ((uint16_t)mp[3] << 8));
        const uint8_t* sc = mp + 4u;
        uint32_t s_val = (sub < 4u) ? (sc[sub] & 63u) : ((sc[sub + 4u] & 0xFu) | ((sc[sub - 4u] >> 6) << 4));
        uint32_t m_val = (sub < 4u) ? (sc[sub + 4u] & 63u) : ((sc[sub + 4u] >> 4) | ((sc[sub] >> 6) << 4));
        uint32_t sh = (sub & 1u) * 4u;
        const uint4* q4 = (const uint4*)(qp_row + (uint64_t)b * 128u + (sub >> 1) * 32u);
        uint4 v0 = q4[0], v1 = q4[1];
        int32_t idot = 0;
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v0.x >> sh) & 0x0F0F0F0Fu), 1, x4[0], idot, 0);
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v0.y >> sh) & 0x0F0F0F0Fu), 1, x4[1], idot, 0);
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v0.z >> sh) & 0x0F0F0F0Fu), 1, x4[2], idot, 0);
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v0.w >> sh) & 0x0F0F0F0Fu), 1, x4[3], idot, 0);
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v1.x >> sh) & 0x0F0F0F0Fu), 1, x4[4], idot, 0);
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v1.y >> sh) & 0x0F0F0F0Fu), 1, x4[5], idot, 0);
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v1.z >> sh) & 0x0F0F0F0Fu), 1, x4[6], idot, 0);
        idot = __builtin_amdgcn_sudot4(0, (int32_t)((v1.w >> sh) & 0x0F0F0F0Fu), 1, x4[7], idot, 0);
        return d * (float)s_val * xb->d * (float)idot - dmin * (float)m_val * xb->s;
    }
}

static inline uint32_t soa_qb_256(uint32_t gtype) {
    if (gtype == 17u || gtype == 16u) return 64u;
    if (gtype == 22u || gtype == 10u) return 80u;
    if (gtype == 21u || gtype == 18u) return 96u;
    if (gtype == 23u || gtype == 12u) return 128u;
    if (gtype == 13u) return 160u;
    if (gtype == 14u) return 208u;
    return 128u;
}

static inline uint32_t soa_mb_256(uint32_t gtype) {
    if (gtype == 17u) return 10u;
    if (gtype == 16u || gtype == 22u || gtype == 18u || gtype == 14u) return 2u;
    if (gtype == 10u) return 4u;
    if (gtype == 23u) return 8u;
    if (gtype == 21u) return 14u;
    return 16u;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_gemv_iq2_q8_1(const uint8_t* __restrict__ W_exps,
                             const uint8_t* __restrict__ W_shared,
                             const block_q8_1_exact* __restrict__ X,
                             const uint32_t* __restrict__ topk_idx,
                             float* __restrict__ Y,
                             uint32_t out_dim, uint32_t in_dim,
                             uint32_t n_experts, uint32_t gtype_exp, uint32_t gtype_sh,
                             uint32_t x_per_slot) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub = tid & 7u;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32u + (tid >> 3);
    uint32_t slot = __builtin_amdgcn_workgroup_id_y();
    uint32_t m = __builtin_amdgcn_workgroup_id_z();
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 8;
    const block_q8_1_exact* x_base = x_per_slot
        ? (X + ((uint64_t)m * 9u + slot) * (in_dim >> 5))
        : (X + (uint64_t)m * (in_dim >> 5));
    const uint8_t* W = (slot == 8u) ? W_shared : W_exps;
    uint32_t gt = (slot == 8u) ? gtype_sh : gtype_exp;
    uint64_t total_rows = (slot == 8u) ? (uint64_t)out_dim : (uint64_t)n_experts * out_dim;
    uint64_t global_row = (slot == 8u)
        ? (uint64_t)row
        : ((uint64_t)topk_idx[(uint64_t)m * 8u + slot] * out_dim + row);

    uint32_t qb = soa_qb_256(gt);
    uint32_t mb = soa_mb_256(gt);
    uint64_t total_blocks = total_rows * nb;
    const uint8_t* qp_row = W + (global_row * nb) * qb;
    const uint8_t* mp_row = W + total_blocks * qb + (global_row * nb) * mb;

    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        acc += dot_soa_iq2_sub32(qp_row, mp_row, b, sub, &x_base[b * 8u + sub], gt);
    }
    float res = subwave8_sum(acc);
    if (sub == 0u) Y[((uint64_t)m * 9u + slot) * out_dim + row] = res;
}

static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_iq3_grid[512];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_gemv_q34_q8_1(const uint8_t* __restrict__ W_exps,
                             const uint8_t* __restrict__ W_shared,
                             const block_q8_1_exact* __restrict__ X,
                             const uint32_t* __restrict__ topk_idx,
                             float* __restrict__ Y,
                             uint32_t out_dim, uint32_t in_dim,
                             uint32_t n_experts, uint32_t gtype_exp, uint32_t gtype_sh,
                             uint32_t x_per_slot) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t slot = __builtin_amdgcn_workgroup_id_y();
    uint32_t gt = (slot == 8u) ? gtype_sh : gtype_exp;
    if (gt == 21u) {
        lds_iq3_grid[tid] = iq3s_grid[tid];
        lds_iq3_grid[tid + 256u] = iq3s_grid[tid + 256u];
        LDS_BARRIER();
    } else if (gt == 18u) {
        lds_iq3_grid[tid] = iq3xxs_grid[tid];
        LDS_BARRIER();
    }
    uint32_t sub = tid & 7u;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32u + (tid >> 3);
    uint32_t m = __builtin_amdgcn_workgroup_id_z();
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 8;
    const block_q8_1_exact* x_base = x_per_slot
        ? (X + ((uint64_t)m * 9u + slot) * (in_dim >> 5))
        : (X + (uint64_t)m * (in_dim >> 5));
    const uint8_t* W = (slot == 8u) ? W_shared : W_exps;
    uint64_t total_rows = (slot == 8u) ? (uint64_t)out_dim : (uint64_t)n_experts * out_dim;
    uint64_t global_row = (slot == 8u)
        ? (uint64_t)row
        : ((uint64_t)topk_idx[(uint64_t)m * 8u + slot] * out_dim + row);

    uint32_t qb = soa_qb_256(gt);
    uint32_t mb = soa_mb_256(gt);
    uint64_t total_blocks = total_rows * nb;
    const uint8_t* qp_row = W + (global_row * nb) * qb;
    const uint8_t* mp_row = W + total_blocks * qb + (global_row * nb) * mb;

    float acc = 0.0f;
    if (gt == 21u) {
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t* mp = mp_row + (uint64_t)b * 14u;
            float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
            uint32_t qh = mp[2u + sub];
            uint32_t scb = mp[10u + (sub >> 1)];
            float dl = d * (1.0f + 2.0f * (float)((sub & 1u) ? (scb >> 4) : (scb & 0xFu)));
            const uint8_t* qp = qp_row + (uint64_t)b * 96u;
            uint32_t qlo = *(const uint32_t*)(qp + sub * 8u);
            uint32_t qhi = *(const uint32_t*)(qp + sub * 8u + 4u);
            uint32_t sgn = *(const uint32_t*)(qp + 64u + sub * 4u);
            const block_q8_1_exact* xb = &x_base[b * 8u + sub];
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            uint32_t g0 = lds_iq3_grid[(qlo & 0xFFu) | ((qh << 8) & 256u)];
            uint32_t g1 = lds_iq3_grid[((qlo >> 8) & 0xFFu) | ((qh << 7) & 256u)];
            uint32_t g2 = lds_iq3_grid[((qlo >> 16) & 0xFFu) | ((qh << 6) & 256u)];
            uint32_t g3 = lds_iq3_grid[((qlo >> 24) & 0xFFu) | ((qh << 5) & 256u)];
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g0, sgn & 15u), 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g1, (sgn >> 4) & 15u), 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g2, (sgn >> 8) & 15u), 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g3, (sgn >> 12) & 15u), 1, x4[3], idot, 0);
            uint32_t g4 = lds_iq3_grid[(qhi & 0xFFu) | ((qh << 4) & 256u)];
            uint32_t g5 = lds_iq3_grid[((qhi >> 8) & 0xFFu) | ((qh << 3) & 256u)];
            uint32_t g6 = lds_iq3_grid[((qhi >> 16) & 0xFFu) | ((qh << 2) & 256u)];
            uint32_t g7 = lds_iq3_grid[((qhi >> 24) & 0xFFu) | ((qh << 1) & 256u)];
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g4, (sgn >> 16) & 15u), 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g5, (sgn >> 20) & 15u), 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g6, (sgn >> 24) & 15u), 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(g7, (sgn >> 28) & 15u), 1, x4[7], idot, 0);
            acc += dl * xb->d * (float)idot;
        }
    } else if (gt == 18u) {
        for (uint32_t b = 0; b < nb; b++) {
            float d = fp16_to_f32(((const uint16_t*)mp_row)[b]);
            const uint8_t* qp = qp_row + (uint64_t)b * 96u;
            uint32_t qlo = *(const uint32_t*)(qp + sub * 8u);
            uint32_t qhi = *(const uint32_t*)(qp + sub * 8u + 4u);
            uint32_t aux = *(const uint32_t*)(qp + 64u + sub * 4u);
            float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            const block_q8_1_exact* xb = &x_base[b * 8u + sub];
            const int32_t* x4 = (const int32_t*)xb->qs;
            int32_t idot = 0;
            uint8_t s0 = ksigns_iq2xs[aux & 127u];
            uint8_t s1 = ksigns_iq2xs[(aux >> 7) & 127u];
            uint8_t s2 = ksigns_iq2xs[(aux >> 14) & 127u];
            uint8_t s3 = ksigns_iq2xs[(aux >> 21) & 127u];
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[qlo & 0xFFu], s0 & 15u), 1, x4[0], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qlo >> 8) & 0xFFu], s0 >> 4), 1, x4[1], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qlo >> 16) & 0xFFu], s1 & 15u), 1, x4[2], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qlo >> 24) & 0xFFu], s1 >> 4), 1, x4[3], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[qhi & 0xFFu], s2 & 15u), 1, x4[4], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qhi >> 8) & 0xFFu], s2 >> 4), 1, x4[5], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qhi >> 16) & 0xFFu], s3 & 15u), 1, x4[6], idot, 0);
            idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qhi >> 24) & 0xFFu], s3 >> 4), 1, x4[7], idot, 0);
            acc += db * xb->d * (float)idot;
        }
    } else {
        for (uint32_t b = 0; b < nb; b++) {
            acc += dot_soa_q34_sub32(qp_row, mp_row, b, sub, &x_base[b * 8u + sub], gt);
        }
    }
    float res = subwave8_sum(acc);
    if (sub == 0u) Y[((uint64_t)m * 9u + slot) * out_dim + row] = res;
}

// Fused MoE Gate + Up + SwiGLU + Q8_1 (IQ3_S/IQ3_XXS routed + Q5_K shared):
// Eliminates d_moe_gate & d_moe_up DRAM traffic + 80 kernel launches!
// Grid: (ffn_dim / 32, 9, M), Block: (256, 1, 1) — 32 rows/WG = 1 exact Q8_1 block!
static __attribute__((address_space(3), loader_uninitialized)) float lds_moe_sw[32];

static inline float dot_iq3s_lds_sub32(const uint8_t* qp_row, const uint8_t* mp_row,
                                       uint32_t b, uint32_t sub, const block_q8_1_exact* xb) {
    const uint8_t* mp = mp_row + (uint64_t)b * 14u;
    float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
    uint32_t qh = mp[2u + sub];
    uint32_t scb = mp[10u + (sub >> 1)];
    float dl = d * (1.0f + 2.0f * (float)((sub & 1u) ? (scb >> 4) : (scb & 0xFu)));
    const uint8_t* qp = qp_row + (uint64_t)b * 96u;
    uint32_t qlo = *(const uint32_t*)(qp + sub * 8u);
    uint32_t qhi = *(const uint32_t*)(qp + sub * 8u + 4u);
    uint32_t sgn = *(const uint32_t*)(qp + 64u + sub * 4u);
    const int32_t* x4 = (const int32_t*)xb->qs;
    int32_t idot = 0;
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qlo & 0xFFu) | ((qh << 8) & 256u)], sgn & 15u), 1, x4[0], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[((qlo >> 8) & 0xFFu) | ((qh << 7) & 256u)], (sgn >> 4) & 15u), 1, x4[1], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[((qlo >> 16) & 0xFFu) | ((qh << 6) & 256u)], (sgn >> 8) & 15u), 1, x4[2], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[((qlo >> 24) & 0xFFu) | ((qh << 5) & 256u)], (sgn >> 12) & 15u), 1, x4[3], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qhi & 0xFFu) | ((qh << 4) & 256u)], (sgn >> 16) & 15u), 1, x4[4], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[((qhi >> 8) & 0xFFu) | ((qh << 3) & 256u)], (sgn >> 20) & 15u), 1, x4[5], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[((qhi >> 16) & 0xFFu) | ((qh << 2) & 256u)], (sgn >> 24) & 15u), 1, x4[6], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[((qhi >> 24) & 0xFFu) | ((qh << 1) & 256u)], (sgn >> 28) & 15u), 1, x4[7], idot, 0);
    return dl * xb->d * (float)idot;
}

static inline float dot_iq3xxs_lds_sub32(const uint8_t* qp_row, const uint8_t* mp_row,
                                         uint32_t b, uint32_t sub, const block_q8_1_exact* xb) {
    float d = fp16_to_f32(((const uint16_t*)mp_row)[b]);
    const uint8_t* qp = qp_row + (uint64_t)b * 96u;
    uint32_t qlo = *(const uint32_t*)(qp + sub * 8u);
    uint32_t qhi = *(const uint32_t*)(qp + sub * 8u + 4u);
    uint32_t aux = *(const uint32_t*)(qp + 64u + sub * 4u);
    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const int32_t* x4 = (const int32_t*)xb->qs;
    int32_t idot = 0;
    uint8_t s0 = ksigns_iq2xs[aux & 127u];
    uint8_t s1 = ksigns_iq2xs[(aux >> 7) & 127u];
    uint8_t s2 = ksigns_iq2xs[(aux >> 14) & 127u];
    uint8_t s3 = ksigns_iq2xs[(aux >> 21) & 127u];
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[qlo & 0xFFu], s0 & 15u), 1, x4[0], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qlo >> 8) & 0xFFu], s0 >> 4), 1, x4[1], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qlo >> 16) & 0xFFu], s1 & 15u), 1, x4[2], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qlo >> 24) & 0xFFu], s1 >> 4), 1, x4[3], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[qhi & 0xFFu], s2 & 15u), 1, x4[4], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qhi >> 8) & 0xFFu], s2 >> 4), 1, x4[5], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qhi >> 16) & 0xFFu], s3 & 15u), 1, x4[6], idot, 0);
    idot = __builtin_amdgcn_sudot4(1, swar_apply_signs4(lds_iq3_grid[(qhi >> 24) & 0xFFu], s3 >> 4), 1, x4[7], idot, 0);
    return db * xb->d * (float)idot;
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_gate_up_swiglu_q34_q8_1(const uint8_t* __restrict__ W_gate_exps,
                                       const uint8_t* __restrict__ W_gate_sh,
                                       const uint8_t* __restrict__ W_up_exps,
                                       const uint8_t* __restrict__ W_up_sh,
                                       const block_q8_1_exact* __restrict__ X,
                                       const uint32_t* __restrict__ topk_idx,
                                       block_q8_1_exact* __restrict__ Y_q8,
                                       uint32_t ffn_dim, uint32_t in_dim,
                                       uint32_t n_experts, uint32_t gtype_exp, uint32_t gtype_sh) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t slot = __builtin_amdgcn_workgroup_id_y();
    uint32_t gt = (slot == 8u) ? gtype_sh : gtype_exp;
    if (gt == 21u) {
        lds_iq3_grid[tid] = iq3s_grid[tid];
        lds_iq3_grid[tid + 256u] = iq3s_grid[tid + 256u];
        LDS_BARRIER();
    } else if (gt == 18u) {
        lds_iq3_grid[tid] = iq3xxs_grid[tid];
        LDS_BARRIER();
    }
    uint32_t sub = tid & 7u;
    uint32_t row_in_wg = tid >> 3;
    uint32_t wg_x = __builtin_amdgcn_workgroup_id_x();
    uint32_t row = wg_x * 32u + row_in_wg;
    uint32_t m = __builtin_amdgcn_workgroup_id_z();
    if (row >= ffn_dim) return;

    uint32_t nb = in_dim >> 8;
    const block_q8_1_exact* x_base = X + (uint64_t)m * (in_dim >> 5);
    const uint8_t* Wg = (slot == 8u) ? W_gate_sh : W_gate_exps;
    const uint8_t* Wu = (slot == 8u) ? W_up_sh : W_up_exps;
    uint64_t total_rows = (slot == 8u) ? (uint64_t)ffn_dim : (uint64_t)n_experts * ffn_dim;
    uint64_t global_row = (slot == 8u)
        ? (uint64_t)row
        : ((uint64_t)topk_idx[(uint64_t)m * 8u + slot] * ffn_dim + row);

    uint32_t qb = soa_qb_256(gt);
    uint32_t mb = soa_mb_256(gt);
    uint64_t total_blocks = total_rows * nb;
    const uint8_t* qpg = Wg + (global_row * nb) * qb;
    const uint8_t* mpg = Wg + total_blocks * qb + (global_row * nb) * mb;
    const uint8_t* qpu = Wu + (global_row * nb) * qb;
    const uint8_t* mpu = Wu + total_blocks * qb + (global_row * nb) * mb;

    float acc_g = 0.0f, acc_u = 0.0f;
    if (gt == 21u) {
        for (uint32_t b = 0; b < nb; b++) {
            const block_q8_1_exact* xb = &x_base[b * 8u + sub];
            acc_g += dot_iq3s_lds_sub32(qpg, mpg, b, sub, xb);
            acc_u += dot_iq3s_lds_sub32(qpu, mpu, b, sub, xb);
        }
    } else if (gt == 18u) {
        for (uint32_t b = 0; b < nb; b++) {
            const block_q8_1_exact* xb = &x_base[b * 8u + sub];
            acc_g += dot_iq3xxs_lds_sub32(qpg, mpg, b, sub, xb);
            acc_u += dot_iq3xxs_lds_sub32(qpu, mpu, b, sub, xb);
        }
    } else {
        for (uint32_t b = 0; b < nb; b++) {
            const block_q8_1_exact* xb = &x_base[b * 8u + sub];
            acc_g += dot_soa_q5k_sub32(qpg, mpg, b, sub, xb);
            acc_u += dot_soa_q5k_sub32(qpu, mpu, b, sub, xb);
        }
    }
    float g = subwave8_sum(acc_g);
    float u = subwave8_sum(acc_u);
    if (sub == 0u) lds_moe_sw[row_in_wg] = fast_silu(g) * u;
    LDS_BARRIER();
    if (tid < 32u) {
        q8_1_store_sub32(lds_moe_sw[tid], tid, &Y_q8[((uint64_t)m * 9u + slot) * (ffn_dim >> 5) + wg_x]);
    }
}

// Fused MoE Down + Weighted Reduce across all 9 slots (8 routed + 1 shared) -> y[M, dim]
// Grid: (out_dim / 16, M, 1) = (128, M, 1), Block: (256, 1, 1) -> subwave16 (16 rows/WG, loads LUT ONCE!)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_down_reduce_q34_q8_1(const uint8_t* __restrict__ W_exps,
                                    const uint8_t* __restrict__ W_shared,
                                    const block_q8_1_exact* __restrict__ X_slots, // [M, 9, in_dim/32]
                                    const uint32_t* __restrict__ topk_idx,        // [M, 8]
                                    const float* __restrict__ topk_w,             // [M, 9]
                                    float* __restrict__ Y,                        // [M, out_dim]
                                    uint32_t out_dim, uint32_t in_dim,
                                    uint32_t n_experts, uint32_t gtype_exp, uint32_t gtype_sh) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    if (gtype_exp == 21u) {
        lds_iq3_grid[tid] = iq3s_grid[tid];
        lds_iq3_grid[tid + 256u] = iq3s_grid[tid + 256u];
        LDS_BARRIER();
    } else if (gtype_exp == 18u) {
        lds_iq3_grid[tid] = iq3xxs_grid[tid];
        LDS_BARRIER();
    }
    uint32_t sub16 = tid & 15u;
    uint32_t sub = tid & 7u;
    uint32_t b_init = (sub16 >> 3);
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 16u + (tid >> 4);
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (row >= out_dim) return;

    uint32_t nb = in_dim >> 8;
    uint32_t x_nb = in_dim >> 5;
    uint32_t qb_e = soa_qb_256(gtype_exp);
    uint32_t mb_e = soa_mb_256(gtype_exp);
    uint64_t tot_e = (uint64_t)n_experts * out_dim * nb;

    float acc = 0.0f;
    for (uint32_t slot = 0; slot < 8u; slot++) {
        uint32_t e = topk_idx[(uint64_t)m * 8u + slot];
        float w = topk_w[(uint64_t)m * 9u + slot];
        uint64_t grow = (uint64_t)e * out_dim + row;
        const uint8_t* qp_row = W_exps + (grow * nb) * qb_e;
        const uint8_t* mp_row = W_exps + tot_e * qb_e + (grow * nb) * mb_e;
        const block_q8_1_exact* x_base = X_slots + ((uint64_t)m * 9u + slot) * x_nb;
        float s_dot = 0.0f;
        for (uint32_t b = b_init; b < nb; b += 2u) {
            const block_q8_1_exact* xb = &x_base[b * 8u + sub];
            if (gtype_exp == 21u) s_dot += dot_iq3s_lds_sub32(qp_row, mp_row, b, sub, xb);
            else s_dot += dot_iq3xxs_lds_sub32(qp_row, mp_row, b, sub, xb);
        }
        acc += w * s_dot;
    }
    // Slot 8: shared expert (Q5_K)
    {
        float w = topk_w[(uint64_t)m * 9u + 8u];
        uint32_t qb_s = soa_qb_256(gtype_sh);
        uint32_t mb_s = soa_mb_256(gtype_sh);
        uint64_t tot_s = (uint64_t)out_dim * nb;
        const uint8_t* qp_row = W_shared + ((uint64_t)row * nb) * qb_s;
        const uint8_t* mp_row = W_shared + tot_s * qb_s + ((uint64_t)row * nb) * mb_s;
        const block_q8_1_exact* x_base = X_slots + ((uint64_t)m * 9u + 8u) * x_nb;
        float s_dot = 0.0f;
        for (uint32_t b = b_init; b < nb; b += 2u) {
            s_dot += dot_soa_q5k_sub32(qp_row, mp_row, b, sub, &x_base[b * 8u + sub]);
        }
        acc += w * s_dot;
    }
    // Subwave16 reduction (subwave8 + XOR 8)
    acc = subwave8_sum(acc);
    uint32_t lane = tid & 63u;
    union { float f; int i; } u; u.f = acc;
    u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ 8u) << 2), u.i);
    acc += u.f;
    if (sub16 == 0u) Y[(uint64_t)m * out_dim + row] = acc;
}

// GPU Expert Grouping for Prefill: bucket T*8 (tok, slot) pairs by expert_id [0..255]
// Grid: (1, 1, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_exp_cnt[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_exp_off[256];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_group_sort_u32(const uint32_t* __restrict__ topk_idx, // [T, 8]
                              uint32_t* __restrict__ exp_off,        // [256]
                              uint32_t* __restrict__ exp_cnt,        // [256]
                              uint32_t* __restrict__ pair_tok,       // [T * 8]
                              uint32_t* __restrict__ pair_slot,      // [T * 8]
                              uint32_t T) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    lds_exp_cnt[tid] = 0u;
    LDS_BARRIER();
    uint32_t total = T * 8u;
    for (uint32_t i = tid; i < total; i += 256u) {
        uint32_t e = topk_idx[i] & 255u;
        __atomic_fetch_add(&lds_exp_cnt[e], 1u, __ATOMIC_RELAXED);
    }
    LDS_BARRIER();
    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t e = 0; e < 256u; e++) {
            lds_exp_off[e] = acc;
            exp_off[e] = acc;
            exp_cnt[e] = lds_exp_cnt[e];
            acc += lds_exp_cnt[e];
        }
    }
    LDS_BARRIER();
    for (uint32_t i = tid; i < total; i += 256u) {
        uint32_t e = topk_idx[i] & 255u;
        uint32_t pos = __atomic_fetch_add(&lds_exp_off[e], 1u, __ATOMIC_RELAXED);
        pair_tok[pos] = i >> 3;
        pair_slot[pos] = i & 7u;
    }
}

// Grouped Routed MoE Prefill (IQ3_S, IQ3_XXS, IQ4_XS, Q4_K, Q5_K, Q4_0):
// Reads each expert's weights ONCE per 4 tokens assigned to that expert (up to 4x bandwidth savings, 0 extra VRAM!)
// Grid: (ceil(out_dim / 32), 256, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_moe_grouped_q34_q8_1(const uint8_t* __restrict__ W_exps,
                                const block_q8_1_exact* __restrict__ X,
                                const uint32_t* __restrict__ exp_off,
                                const uint32_t* __restrict__ exp_cnt,
                                const uint32_t* __restrict__ pair_tok,
                                const uint32_t* __restrict__ pair_slot,
                                float* __restrict__ Y,
                                uint32_t out_dim, uint32_t in_dim,
                                uint32_t n_experts, uint32_t gtype_exp, uint32_t x_per_slot) {
    uint32_t e = __builtin_amdgcn_workgroup_id_y();
    uint32_t cnt = exp_cnt[e];
    if (cnt == 0u) return;
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t sub = tid & 7u;
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 32u + (tid >> 3);
    if (row >= out_dim) return;

    uint32_t off = exp_off[e];
    uint32_t nb = in_dim >> 8;
    uint32_t qb = soa_qb_256(gtype_exp);
    uint32_t mb = soa_mb_256(gtype_exp);
    uint64_t total_blocks = (uint64_t)n_experts * out_dim * nb;
    uint64_t global_row = (uint64_t)e * out_dim + row;
    const uint8_t* qp_row = W_exps + (global_row * nb) * qb;
    const uint8_t* mp_row = W_exps + total_blocks * qb + (global_row * nb) * mb;
    uint32_t x_nb = in_dim >> 5;

    for (uint32_t c0 = 0; c0 < cnt; c0 += 4u) {
        uint32_t n_tok = (cnt - c0 < 4u) ? (cnt - c0) : 4u;
        uint32_t toks[4] = {0,0,0,0}, slots[4] = {0,0,0,0};
        for (uint32_t k = 0; k < n_tok; k++) {
            toks[k] = pair_tok[off + c0 + k];
            slots[k] = pair_slot[off + c0 + k];
        }
        float acc[4] = {0,0,0,0};
        if (gtype_exp == 21u || gtype_exp == 18u) {
            // Hoisted SWAR decode: unpack each IQ3_S/IQ3_XXS weight block ONCE and reuse across all n_tok tokens!
            for (uint32_t b = 0; b < nb; b++) {
                float dl;
                int32_t wv[8];
                if (gtype_exp == 21u) {
                    const uint8_t* mp = mp_row + (uint64_t)b * 14u;
                    float d = fp16_to_f32((uint16_t)mp[0] | ((uint16_t)mp[1] << 8));
                    uint8_t qh = mp[2u + sub];
                    uint8_t scb = mp[10u + (sub >> 1)];
                    dl = d * (1.0f + 2.0f * (float)((sub & 1u) ? (scb >> 4) : (scb & 0xFu)));
                    const uint8_t* qp = qp_row + (uint64_t)b * 96u;
                    const uint8_t* qs = qp + sub * 8u;
                    const uint8_t* signs_p = qp + 64u + sub * 4u;
                    for (uint32_t g = 0; g < 4u; g++) {
                        uint32_t g1 = iq3s_grid[(uint32_t)qs[2u * g + 0u] | (((uint32_t)qh << (8u - 2u * g)) & 256u)];
                        uint32_t g2 = iq3s_grid[(uint32_t)qs[2u * g + 1u] | (((uint32_t)qh << (7u - 2u * g)) & 256u)];
                        uint8_t signs = signs_p[g];
                        wv[g * 2u + 0u] = swar_apply_signs4(g1, signs & 15u);
                        wv[g * 2u + 1u] = swar_apply_signs4(g2, signs >> 4);
                    }
                } else {
                    float d = fp16_to_f32(((const uint16_t*)mp_row)[b]);
                    const uint8_t* qp = qp_row + (uint64_t)b * 96u;
                    const uint8_t* qs = qp + sub * 8u;
                    uint32_t aux = *(const uint32_t*)(qp + 64u + sub * 4u);
                    dl = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                    for (uint32_t g = 0; g < 4u; g++) {
                        uint32_t g1 = iq3xxs_grid[qs[2u * g + 0u]];
                        uint32_t g2 = iq3xxs_grid[qs[2u * g + 1u]];
                        uint8_t signs = ksigns_iq2xs[(aux >> (7u * g)) & 127u];
                        wv[g * 2u + 0u] = swar_apply_signs4(g1, signs & 15u);
                        wv[g * 2u + 1u] = swar_apply_signs4(g2, signs >> 4);
                    }
                }
                for (uint32_t k = 0; k < n_tok; k++) {
                    const block_q8_1_exact* xb = x_per_slot
                        ? (X + ((uint64_t)toks[k] * 9u + slots[k]) * x_nb + b * 8u + sub)
                        : (X + (uint64_t)toks[k] * x_nb + b * 8u + sub);
                    const int32_t* x4 = (const int32_t*)xb->qs;
                    int32_t idot = 0;
                    idot = __builtin_amdgcn_sudot4(1, wv[0], 1, x4[0], idot, 0);
                    idot = __builtin_amdgcn_sudot4(1, wv[1], 1, x4[1], idot, 0);
                    idot = __builtin_amdgcn_sudot4(1, wv[2], 1, x4[2], idot, 0);
                    idot = __builtin_amdgcn_sudot4(1, wv[3], 1, x4[3], idot, 0);
                    idot = __builtin_amdgcn_sudot4(1, wv[4], 1, x4[4], idot, 0);
                    idot = __builtin_amdgcn_sudot4(1, wv[5], 1, x4[5], idot, 0);
                    idot = __builtin_amdgcn_sudot4(1, wv[6], 1, x4[6], idot, 0);
                    idot = __builtin_amdgcn_sudot4(1, wv[7], 1, x4[7], idot, 0);
                    acc[k] += dl * xb->d * (float)idot;
                }
            }
        } else {
            for (uint32_t b = 0; b < nb; b++) {
                for (uint32_t k = 0; k < n_tok; k++) {
                    const block_q8_1_exact* xb = x_per_slot
                        ? (X + ((uint64_t)toks[k] * 9u + slots[k]) * x_nb + b * 8u + sub)
                        : (X + (uint64_t)toks[k] * x_nb + b * 8u + sub);
                    acc[k] += dot_soa_q34_sub32(qp_row, mp_row, b, sub, xb, gtype_exp);
                }
            }
        }
        for (uint32_t k = 0; k < n_tok; k++) {
            float res = subwave8_sum(acc[k]);
            if (sub == 0u) Y[((uint64_t)toks[k] * 9u + slots[k]) * out_dim + row] = res;
        }
    }
}

// Copy shared-expert WMMA output [T, out_dim] into slot 8 of Y[T, 9, out_dim]
// Grid: (ceil(out_dim / 256), T, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_scatter_shexp_f32(const float* __restrict__ src, float* __restrict__ Y, uint32_t out_dim) {
    uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (d < out_dim) Y[((uint64_t)m * 9u + 8u) * out_dim + d] = src[(uint64_t)m * out_dim + d];
}

// Extract slot 8 from Y[T, 9, ffn] + SwiGLU -> [T, ffn] FP32 for WMMA shared-expert down proj
// Grid: (ceil(ffn / 256), T, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_shexp_swiglu_f32(const float* __restrict__ gate, const float* __restrict__ up,
                            float* __restrict__ out_f32, uint32_t ffn) {
    uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (d < ffn) {
        uint64_t idx = ((uint64_t)m * 9u + 8u) * ffn + d;
        out_f32[(uint64_t)m * ffn + d] = fast_silu(gate[idx]) * up[idx];
    }
}

// ============================================================================
// 8. MTP (blk.40) Input Prep, Position Increment, Argmax & GDN Rollback Helpers
// ============================================================================
// Prepare MTP 4-stream input: e_n = RMSNorm_0(emb, enorm), h_n = RMSNorm_0(R_final[s], hnorm[s]),
// concat [e_n; h_n[s]] -> [4, 4096] FP32 + Q8_1 for nextn.eh_proj
// Grid: (4, 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void mtp_eh_concat_q8_1_f32(const float* __restrict__ emb,       // [dim]
                            const float* __restrict__ R_final,   // [4, dim]
                            const float* __restrict__ w_enorm,   // [dim]
                            const float* __restrict__ w_hnorm,   // [4, dim]
                            float* __restrict__ eh_out,          // [4, 2*dim]
                            block_q8_1_exact* __restrict__ eh_q8,
                            uint32_t dim, float eps, uint32_t zero_centered) {
    uint32_t s = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63u;
    float zc = zero_centered ? 1.0f : 0.0f;

    const float* hr = R_final + (uint64_t)s * dim;
    const float* wh = w_hnorm + (uint64_t)s * dim;
    float ss_e = 0.0f, ss_h = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float ev = emb[i];
        ss_e += ev * ev;
    }
    // Upstream qwen4exp MTP normalizes over the entire hc*dim (8192) trunk residual
    for (uint32_t i = tid; i < 4u * dim; i += 256u) {
        float hv = R_final[i];
        ss_h += hv * hv;
    }
    ss_e = w64_sum(ss_e);
    ss_h = w64_sum(ss_h);
    if (lane == 0u) { lds_ple_a[warp] = ss_e; lds_ple_b[warp] = ss_h; }
    LDS_BARRIER();
    float inv_e = __builtin_amdgcn_rsqf((lds_ple_a[0] + lds_ple_a[1] + lds_ple_a[2] + lds_ple_a[3]) / (float)dim + eps);
    float inv_h = __builtin_amdgcn_rsqf((lds_ple_b[0] + lds_ple_b[1] + lds_ple_b[2] + lds_ple_b[3]) / (float)(4u * dim) + eps);

    uint32_t nb = dim >> 5;
    float* eo = eh_out + (uint64_t)s * (2u * dim);
    block_q8_1_exact* eq = eh_q8 + (uint64_t)s * (2u * nb);
    for (uint32_t b = (tid >> 5); b < nb; b += 8u) {
        uint32_t idx = (b << 5) + (tid & 31u);
        float ev = emb[idx] * inv_e * (w_enorm[idx] + zc);
        float hv = hr[idx] * inv_h * (wh[idx] + zc);
        eo[idx] = ev;
        eo[dim + idx] = hv;
        q8_1_store_sub32(ev, tid, &eq[b]);
        q8_1_store_sub32(hv, tid, &eq[nb + b]);
    }
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void qwen4_inc_pos_u32(uint32_t* __restrict__ pos_ptr, uint32_t delta) {
    if (__builtin_amdgcn_workitem_id_x() == 0u) pos_ptr[0] += delta;
}

// Fast 1-WG argmax over vocab_size = 248320
static __attribute__((address_space(3), loader_uninitialized)) float lds_am_v[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_am_i[256];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_argmax_f32(const float* __restrict__ logits, uint32_t* __restrict__ out_id, uint32_t vocab_size) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    const float* lr = logits + (uint64_t)m * vocab_size;
    float bv = -1e30f;
    uint32_t bi = 0u;
    for (uint32_t i = tid; i < vocab_size; i += 256u) {
        float v = lr[i];
        if (v > bv) { bv = v; bi = i; }
    }
    lds_am_v[tid] = bv;
    lds_am_i[tid] = bi;
    LDS_BARRIER();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s && lds_am_v[tid + s] > lds_am_v[tid]) {
            lds_am_v[tid] = lds_am_v[tid + s];
            lds_am_i[tid] = lds_am_i[tid + s];
        }
        LDS_BARRIER();
    }
    if (tid == 0u) out_id[m] = lds_am_i[0];
}

// Fast GPU buffer copy for GDN state snapshot/rollback (float4 coalesced)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_copy_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t n_floats) {
    uint32_t idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    uint32_t n4 = n_floats >> 2;
    if (idx < n4) {
        ((float4*)dst)[idx] = ((const float4*)src)[idx];
    }
}

// 3-pass multi-WG GPU sampler for vocab_size = 248320 (lossless T > 0 + Philox RNG)
// Pass 1: 32 WGs/row find per-WG raw max
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_sample_max_pass1_f32(const float* __restrict__ logits,
                                float* __restrict__ wg_max, // [M, 32]
                                uint32_t vocab_size) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    const float* lr = logits + (uint64_t)m * vocab_size;
    float mx = -1e30f;
    for (uint32_t i = wg * 256u + tid; i < vocab_size; i += 32u * 256u) {
        float v = lr[i];
        if (v > mx) mx = v;
    }
    lds_am_v[tid] = mx;
    LDS_BARRIER();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s && lds_am_v[tid + s] > lds_am_v[tid]) lds_am_v[tid] = lds_am_v[tid + s];
        LDS_BARRIER();
    }
    if (tid == 0u) wg_max[m * 32u + wg] = lds_am_v[0];
}

// Pass 2: 32 WGs/row emit top-1 candidate per WG above min_p threshold (32 candidates -> pass 3)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void qwen4_sample_filter_pass2_f32(const float* __restrict__ logits,
                                   const float* __restrict__ wg_max,
                                   float* __restrict__ cand_val,   // [M, 32]
                                   uint32_t* __restrict__ cand_id, // [M, 32]
                                   uint32_t vocab_size) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    const float* lr = logits + (uint64_t)m * vocab_size;
    float bv = -1e30f;
    uint32_t bi = 0u;
    for (uint32_t i = wg * 256u + tid; i < vocab_size; i += 32u * 256u) {
        float v = lr[i];
        if (v > bv) { bv = v; bi = i; }
    }
    lds_am_v[tid] = bv;
    lds_am_i[tid] = bi;
    LDS_BARRIER();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s && lds_am_v[tid + s] > lds_am_v[tid]) {
            lds_am_v[tid] = lds_am_v[tid + s];
            lds_am_i[tid] = lds_am_i[tid + s];
        }
        LDS_BARRIER();
    }
    if (tid == 0u) {
        cand_val[m * 32u + wg] = lds_am_v[0];
        cand_id[m * 32u + wg] = lds_am_i[0];
    }
    (void)wg_max;
}

static inline float philox_u01(uint64_t seed, uint64_t ctr) {
    uint64_t x = seed ^ (ctr * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

// Pass 3: Softmax + temperature + min_p + top_p sampling over 32 WG candidates -> out_id[m]
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void qwen4_sample_reduce_pass3_f32(const float* __restrict__ cand_val,
                                   const uint32_t* __restrict__ cand_id,
                                   uint32_t* __restrict__ out_id,
                                   float inv_temp, float min_p, float top_p,
                                   uint64_t rng_seed, uint64_t rng_ctr) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    if (tid == 0u) {
        const float* cv = cand_val + m * 32u;
        const uint32_t* ci = cand_id + m * 32u;
        float mx = -1e30f;
        uint32_t best_id = 0u;
        for (uint32_t i = 0; i < 32u; i++) {
            if (cv[i] > mx) { mx = cv[i]; best_id = ci[i]; }
        }
        if (inv_temp <= 0.0f) {
            out_id[m] = best_id;
            return;
        }
        float probs[32];
        float sum = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            float p = __builtin_expf((cv[i] - mx) * inv_temp);
            probs[i] = p;
            sum += p;
        }
        float thresh = (min_p > 0.0f) ? (min_p * (1.0f / sum)) : 0.0f;
        float surv = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            float pn = probs[i] / sum;
            if (pn < thresh) probs[i] = 0.0f;
            else surv += probs[i];
        }
        float u = philox_u01(rng_seed, rng_ctr + m) * surv * (top_p > 0.0f && top_p < 1.0f ? top_p : 1.0f);
        float acc = 0.0f;
        uint32_t chosen = best_id;
        for (uint32_t i = 0; i < 32u; i++) {
            acc += probs[i];
            if (acc >= u && probs[i] > 0.0f) { chosen = ci[i]; break; }
        }
        out_id[m] = chosen;
    }
}
