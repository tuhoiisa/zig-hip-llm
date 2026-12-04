typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef _Float16 half;
typedef float float4 __attribute__((ext_vector_type(4)));
typedef uint32_t uint4 __attribute__((ext_vector_type(4)));

#define LDS_BARRIER() do { \
    __asm__ volatile("s_wait_dscnt 0" ::: "memory"); \
    __builtin_amdgcn_s_barrier(); \
} while (0)

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[32];
} block_q8_0;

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

static inline float w64_sum(float v) {
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63;
    for (uint32_t s = 1; s <= 32; s <<= 1) {
        union { float f; int i; } u;
        u.f = v;
        u.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ s) << 2), u.i);
        v += u.f;
    }
    return v;
}

static inline float subwave4_sum(float v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, 1);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, 1);
    return v;
}

static inline float w32_sum(float v, uint32_t tid_base, uint32_t lane) {
    v += __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, 1);
    v += __builtin_amdgcn_mov_dpp(v, 0x112, 0xf, 0xf, 1);
    v += __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, 1);
    v += __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, 1);
    union { float f; int i; } u;
    u.f = v;
    u.i = __builtin_amdgcn_ds_bpermute((int)((tid_base | (lane ^ 16)) << 2), u.i);
    return v + u.f;
}

// 1. Pack 4 target taps [4, tap_stride, dim] -> [n_tok, 4*dim]
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void pack_taps_f32(const float* __restrict__ taps, float* __restrict__ out,
                   uint32_t n_tok, uint32_t tap_stride, uint32_t dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (t >= n_tok || i >= dim) return;
    for (uint32_t l = 0; l < 4; l++) {
        out[(uint64_t)t * 4 * dim + l * dim + i] = taps[((uint64_t)l * tap_stride + t) * dim + i];
    }
}

// 2. RMSNorm [n_rows, dim] -> [n_rows, dim]
static __attribute__((address_space(3), loader_uninitialized)) float lds_rn[4];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void rmsnorm_rows_f32(const float* __restrict__ x, const float* __restrict__ w,
                      float* __restrict__ out, uint32_t dim, float eps) {
    uint32_t row = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const float* xr = x + (uint64_t)row * dim;
    float* orow = out + (uint64_t)row * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    uint32_t warp = tid >> 6;
    uint32_t lane = tid & 63;
    ss = w64_sum(ss);
    if (lane == 0) lds_rn[warp] = ss;
    LDS_BARRIER();
    float tot = lds_rn[0] + lds_rn[1] + lds_rn[2] + lds_rn[3];
    float inv = __builtin_amdgcn_rsqf(tot / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256) {
        float val = xr[i] * inv;
        orow[i] = w ? (val * w[i]) : val;
    }
}

// 3. Per-head RMSNorm + NeoX half-split RoPE: [n_tok, n_heads, 128]
// Grid: (n_heads, n_tok, 1), Block: (64, 1, 1) -> lane 0..63 handles pair (i, i+64)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void qk_norm_rope_f32(float* __restrict__ x, const float* __restrict__ w,
                      const uint32_t* __restrict__ pos_ptr, uint32_t n_heads,
                      float theta, float eps) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63;
    float* xp = x + ((uint64_t)t * n_heads + h) * 128;
    float x0 = xp[lane];
    float x1 = xp[lane + 64];
    float ss = w64_sum(x0 * x0 + x1 * x1);
    float inv = __builtin_amdgcn_rsqf(ss / 128.0f + eps);
    x0 = x0 * inv * w[lane];
    x1 = x1 * inv * w[lane + 64];
    float pos = (float)(pos_ptr[0] + t);
    float freq = pos * __builtin_powf(theta, -((float)(2 * lane)) / 128.0f);
    float c = __builtin_cosf(freq);
    float s = __builtin_sinf(freq);
    xp[lane]      = x0 * c - x1 * s;
    xp[lane + 64] = x0 * s + x1 * c;
}

// 4. Store K, V [n_tok, kv_dim] FP32 -> FP16 ring buffer (capacity 2048)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void kv_store_f16(const float* __restrict__ K, const float* __restrict__ V,
                  uint16_t* __restrict__ K_cache, uint16_t* __restrict__ V_cache,
                  const uint32_t* __restrict__ pos_ptr, uint32_t capacity, uint32_t kv_dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i >= kv_dim) return;
    uint32_t slot = (pos_ptr[0] + t) & (capacity - 1);
    uint64_t src = (uint64_t)t * kv_dim + i;
    uint64_t dst = (uint64_t)slot * kv_dim + i;
    K_cache[dst] = f32_to_fp16_bits(K[src]);
    V_cache[dst] = f32_to_fp16_bits(V[src]);
}

// 5. DFlash2 grouped dynamic convolution (kernel_size=2, group_size=16, block_size=8)
// Grid: (ceil(dim/256), M, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dflash2_conv_f32(const float* __restrict__ hidden,
                      const float* __restrict__ dynamic,
                      const float* __restrict__ base,
                      float* __restrict__ out,
                      uint32_t dim, uint32_t group_size, uint32_t side) {
    uint32_t c = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (c >= dim) return;
    uint32_t n_groups = dim / group_size;
    uint32_t g = c / group_size;
    uint32_t dyn_stride = n_groups * 4; // 2 * 2 * n_groups = 576
    const float* dp = dynamic + (uint64_t)t * dyn_stride + side * (n_groups * 2) + g;
    const float* bp = base + (uint64_t)side * (2 * dim) + c;
    float w0 = bp[0] + dp[0];
    float acc = w0 * hidden[(uint64_t)t * dim + c];
    if (t >= 1) {
        float w1 = bp[dim] + dp[n_groups];
        acc += w1 * hidden[(uint64_t)(t - 1) * dim + c];
    }
    out[(uint64_t)t * dim + c] = acc;
}

// 6. DFlash2 non-causal SWA-2048 attention
// Attends to k_cache[kv_start .. pos_anchor-1] + K_blk[0 .. M-1]
// Grid: (n_head, M, 1), Block: (64, 1, 1) -> 2 subwave32 warps? No, 1 subwave64 (2 elems/lane)!
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void dflash2_attn_f32(const float* __restrict__ Q,
                      const uint16_t* __restrict__ K_cache,
                      const uint16_t* __restrict__ V_cache,
                      const float* __restrict__ K_blk,
                      const float* __restrict__ V_blk,
                      float* __restrict__ out,
                      const uint32_t* __restrict__ pos_ptr,
                      uint32_t n_head, uint32_t n_head_kv, uint32_t window,
                      uint32_t M, float qk_scale) {
    uint32_t h = __builtin_amdgcn_workgroup_id_x();
    uint32_t qt = __builtin_amdgcn_workgroup_id_y();
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63;
    uint32_t kv_h = h / (n_head / n_head_kv);
    uint32_t kv_dim = n_head_kv * 128;
    uint32_t pos_anchor = pos_ptr[0];
    uint32_t min_valid = pos_ptr[1];
    uint32_t swa_start = (pos_anchor + M > window) ? (pos_anchor + M - window) : 0;
    uint32_t kv_start = (swa_start > min_valid) ? swa_start : min_valid;

    const float* qp = Q + ((uint64_t)qt * n_head + h) * 128;
    float q0 = qp[lane];
    float q1 = qp[lane + 64];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    // 1. Cached context [kv_start .. pos_anchor - 1]
    for (uint32_t p = kv_start; p < pos_anchor; p++) {
        uint32_t slot = p % window;
        const uint16_t* kp = K_cache + (uint64_t)slot * kv_dim + (uint64_t)kv_h * 128;
        const uint16_t* vp = V_cache + (uint64_t)slot * kv_dim + (uint64_t)kv_h * 128;
        float k0 = fp16_to_f32(kp[lane]);
        float k1 = fp16_to_f32(kp[lane + 64]);
        float sc = w64_sum(q0 * k0 + q1 * k1) * qk_scale;
        float mn = sc > m_i ? sc : m_i;
        float al = __builtin_expf(m_i - mn);
        float pv = __builtin_expf(sc - mn);
        l_i = l_i * al + pv;
        o0 = o0 * al + pv * fp16_to_f32(vp[lane]);
        o1 = o1 * al + pv * fp16_to_f32(vp[lane + 64]);
        m_i = mn;
    }

    // 2. Current block [0 .. M-1] (non-causal)
    for (uint32_t bt = 0; bt < M; bt++) {
        const float* kp = K_blk + ((uint64_t)bt * n_head_kv + kv_h) * 128;
        const float* vp = V_blk + ((uint64_t)bt * n_head_kv + kv_h) * 128;
        float sc = w64_sum(q0 * kp[lane] + q1 * kp[lane + 64]) * qk_scale;
        float mn = sc > m_i ? sc : m_i;
        float al = __builtin_expf(m_i - mn);
        float pv = __builtin_expf(sc - mn);
        l_i = l_i * al + pv;
        o0 = o0 * al + pv * vp[lane];
        o1 = o1 * al + pv * vp[lane + 64];
        m_i = mn;
    }

    float il = 1.0f / l_i;
    float* op = out + ((uint64_t)qt * n_head + h) * 128;
    op[lane]      = o0 * il;
    op[lane + 64] = o1 * il;
}

// 7. SwiGLU: out[t, i] = silu(gate[t, i]) * up[t, i]
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void swiglu_f32(const float* __restrict__ gate, const float* __restrict__ up,
                float* __restrict__ out, uint32_t dim) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    uint32_t t = __builtin_amdgcn_workgroup_id_y();
    if (i >= dim) return;
    uint64_t idx = (uint64_t)t * dim + i;
    float g = gate[idx];
    float sg = g / (1.0f + __builtin_expf(-g));
    out[idx] = sg * up[idx];
}

// 8. Residual add: out[i] = a[i] + b[i]
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void add_res_f32(const float* __restrict__ a, const float* __restrict__ b,
                 float* __restrict__ out, uint32_t n) {
    uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (i < n) out[i] = a[i] + b[i];
}

// 9. Q8_0 GEMM for M <= 8 (Wave64 subwave4: 16 rows/WG, 256 threads)
// Grid: (ceil(out_dim / 16), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_q8_0_m(const block_q8_0* __restrict__ W, const float* __restrict__ X,
                 float* __restrict__ Y, uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + (tid >> 2);
    if (row >= out_dim) return;
    uint32_t sub = tid & 3;
    uint32_t nb = in_dim >> 5;
    const block_q8_0* wr = W + (uint64_t)row * nb;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t b = sub; b < nb; b += 4) {
        float d = fp16_to_f32(wr[b].d);
        uint32_t q32[8];
        __builtin_memcpy(q32, wr[b].qs, 32);
        float wv[32];
        for (int k = 0; k < 8; k++) {
            uint32_t q = q32[k];
            wv[k*4+0] = (float)(int8_t)(q & 0xFF);
            wv[k*4+1] = (float)(int8_t)((q >> 8) & 0xFF);
            wv[k*4+2] = (float)(int8_t)((q >> 16) & 0xFF);
            wv[k*4+3] = (float)(int8_t)((q >> 24) & 0xFF);
        }
        for (uint32_t m = 0; m < M; m++) {
            const float4* x4 = (const float4*)(X + (uint64_t)m * in_dim + (b << 5));
            float ba = 0.0f;
            for (int j = 0; j < 8; j++) {
                float4 xv = x4[j];
                ba += wv[j*4+0]*xv.x + wv[j*4+1]*xv.y + wv[j*4+2]*xv.z + wv[j*4+3]*xv.w;
            }
            acc[m] += d * ba;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave4_sum(acc[m]);
        if (sub == 0) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// 9b. Quantize FP32 [M, in_dim] -> Q8_1 SoA (X_q: uint32_t[M*nb*8], X_d: float[M*nb])
// Grid: (ceil(nb / 8), M, 1), Block: (256, 1, 1) -> 8 blocks of 32 floats per WG
static __attribute__((address_space(3), loader_uninitialized)) int8_t lds_q8_buf[256];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void quantize_q8_1_m(const float* __restrict__ X,
                     uint32_t* __restrict__ X_q,
                     float* __restrict__ X_d,
                     uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t m = __builtin_amdgcn_workgroup_id_y();
    uint32_t nb = in_dim >> 5;
    uint32_t b = __builtin_amdgcn_workgroup_id_x() * 8 + (tid >> 5);
    uint32_t l = tid & 31;
    if (b >= nb) return;

    float v = X[(uint64_t)m * in_dim + (b << 5) + l];
    float av = v < 0.0f ? -v : v;
    // Wave32 max reduction via ds_bpermute within the 64-lane wave
    uint32_t base32 = tid & 32u;
    for (uint32_t s = 1; s <= 16; s <<= 1) {
        union { float f; int i; } u;
        u.f = av;
        u.i = __builtin_amdgcn_ds_bpermute((int)((base32 | (l ^ s)) << 2), u.i);
        if (u.f > av) av = u.f;
    }
    float d = av / 127.0f;
    float id = (av > 0.0f) ? (127.0f / av) : 0.0f;
    int32_t qi = (int32_t)__builtin_rintf(v * id);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    lds_q8_buf[tid] = (int8_t)qi;
    LDS_BARRIER();
    if (l < 8) {
        uint32_t off = (tid & ~31u) + l * 4;
        uint32_t p = ((uint32_t)(uint8_t)lds_q8_buf[off + 0])
                   | (((uint32_t)(uint8_t)lds_q8_buf[off + 1]) << 8)
                   | (((uint32_t)(uint8_t)lds_q8_buf[off + 2]) << 16)
                   | (((uint32_t)(uint8_t)lds_q8_buf[off + 3]) << 24);
        X_q[((uint64_t)m * nb + b) * 8 + l] = p;
    }
    if (l == 0) {
        X_d[(uint64_t)m * nb + b] = d;
    }
}

// 9c. SoA Q8_0 x Q8_1 GEMM using GFX12 v_dot4_i32_iu8 (sudot4) for M <= 8
// W layout: qp = W (total_blocks * 32B, uint4 aligned), dp = W + total_blocks * 32B (uint16_t)
// Grid: (ceil(out_dim / 64), 1, 1), Block: (256, 1, 1) -> subwave4 (64 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_q8_0_q8_1_m(const uint8_t* __restrict__ W,
                      const uint32_t* __restrict__ X_q,
                      const float* __restrict__ X_d,
                      float* __restrict__ Y,
                      uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + (tid >> 2);
    if (row >= out_dim) return;
    uint32_t sub = tid & 3;
    uint32_t nb = in_dim >> 5;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint4* qp = (const uint4*)(W + ((uint64_t)row * nb) * 32);
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 32) + (uint64_t)row * nb;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t b = sub; b < nb; b += 4) {
        float wd = fp16_to_f32(dp[b]);
        uint4 w0 = qp[(uint64_t)b * 2 + 0];
        uint4 w1 = qp[(uint64_t)b * 2 + 1];
        for (uint32_t m = 0; m < M; m++) {
            float xd = X_d[(uint64_t)m * nb + b];
            const uint4* xq4 = (const uint4*)(X_q + ((uint64_t)m * nb + b) * 8);
            uint4 x0 = xq4[0];
            uint4 x1 = xq4[1];
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.x, 1, (int32_t)x0.x, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.y, 1, (int32_t)x0.y, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.z, 1, (int32_t)x0.z, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w0.w, 1, (int32_t)x0.w, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.x, 1, (int32_t)x1.x, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.y, 1, (int32_t)x1.y, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.z, 1, (int32_t)x1.z, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, (int32_t)w1.w, 1, (int32_t)x1.w, idot, 0);
            acc[m] += (wd * xd) * (float)idot;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave4_sum(acc[m]);
        if (sub == 0) Y[(uint64_t)m * out_dim + row] = res;
    }
}

__attribute__((address_space(4))) static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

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

// 9d. SoA IQ4_NL x Q8_1 GEMM using GFX12 v_dot4_i32_iu8 (sudot4) for M <= 8
// W layout: qp = W (total_blocks * 16B, uint4 aligned), dp = W + total_blocks * 16B (uint16_t)
// Grid: (ceil(out_dim / 64), 1, 1), Block: (256, 1, 1) -> subwave4 (64 rows/WG)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_iq4_nl_q8_1_m(const uint8_t* __restrict__ W,
                        const uint32_t* __restrict__ X_q,
                        const float* __restrict__ X_d,
                        float* __restrict__ Y,
                        uint32_t M, uint32_t out_dim, uint32_t in_dim) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t row = __builtin_amdgcn_workgroup_id_x() * 64 + (tid >> 2);
    if (row >= out_dim) return;
    uint32_t sub = tid & 3;
    uint32_t nb = in_dim >> 5;
    uint64_t total_blocks = (uint64_t)out_dim * nb;
    const uint4* qp = (const uint4*)(W + ((uint64_t)row * nb) * 16);
    const uint16_t* dp = (const uint16_t*)(W + total_blocks * 16) + (uint64_t)row * nb;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint32_t b = sub; b < nb; b += 4) {
        float wd = fp16_to_f32(dp[b]);
        uint4 wq = qp[b];
        int32_t wl0 = pack_iq4nl_lo(wq.x);
        int32_t wl1 = pack_iq4nl_lo(wq.y);
        int32_t wl2 = pack_iq4nl_lo(wq.z);
        int32_t wl3 = pack_iq4nl_lo(wq.w);
        int32_t wh0 = pack_iq4nl_hi(wq.x);
        int32_t wh1 = pack_iq4nl_hi(wq.y);
        int32_t wh2 = pack_iq4nl_hi(wq.z);
        int32_t wh3 = pack_iq4nl_hi(wq.w);
        for (uint32_t m = 0; m < M; m++) {
            float xd = X_d[(uint64_t)m * nb + b];
            const uint4* xq4 = (const uint4*)(X_q + ((uint64_t)m * nb + b) * 8);
            uint4 x0 = xq4[0];
            uint4 x1 = xq4[1];
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(1, wl0, 1, (int32_t)x0.x, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wl1, 1, (int32_t)x0.y, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wl2, 1, (int32_t)x0.z, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wl3, 1, (int32_t)x0.w, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh0, 1, (int32_t)x1.x, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh1, 1, (int32_t)x1.y, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh2, 1, (int32_t)x1.z, idot, 0);
            idot = __builtin_amdgcn_sudot4(1, wh3, 1, (int32_t)x1.w, idot, 0);
            acc[m] += (wd * xd) * (float)idot;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        float res = subwave4_sum(acc[m]);
        if (sub == 0) Y[(uint64_t)m * out_dim + row] = res;
    }
}

// 10. Top-16 selector per row over vocab_size (200058)
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
static __attribute__((address_space(3), loader_uninitialized)) float lds_tk_val[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t lds_tk_id[256];

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void topk16_f32(const float* __restrict__ logits, uint32_t* __restrict__ out_ids,
                float* __restrict__ out_vals, uint32_t vocab_size) {
    uint32_t r = __builtin_amdgcn_workgroup_id_x();
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const float* lr = logits + (uint64_t)r * vocab_size;

    // 1-pass per-thread top-16 with threshold filter (float4 coalesced loads)
    float tv[16];
    uint32_t ti[16];
    for (int k = 0; k < 16; k++) { tv[k] = -1e30f; ti[k] = 0; }
    float thresh = -1e30f;
    uint32_t vec_n = vocab_size >> 2;
    const float4* lr4 = (const float4*)lr;
    for (uint32_t vi = tid; vi < vec_n; vi += 256) {
        float4 v4 = lr4[vi];
        float vals[4] = { v4.x, v4.y, v4.z, v4.w };
        for (int j = 0; j < 4; j++) {
            float v = vals[j];
            if (v > thresh) {
                uint32_t idx = (vi << 2) + (uint32_t)j;
                int pos = 15;
                while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && idx < ti[pos - 1]))) {
                    tv[pos] = tv[pos - 1];
                    ti[pos] = ti[pos - 1];
                    pos--;
                }
                tv[pos] = v;
                ti[pos] = idx;
                thresh = tv[15];
            }
        }
    }
    for (uint32_t i = (vec_n << 2) + tid; i < vocab_size; i += 256) {
        float v = lr[i];
        if (v > thresh) {
            int pos = 15;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                pos--;
            }
            tv[pos] = v;
            ti[pos] = i;
            thresh = tv[15];
        }
    }

    // 16 rounds of WG max-reduction over each thread's remaining head
    int head = 0;
    for (int k = 0; k < 16; k++) {
        lds_tk_val[tid] = (head < 16) ? tv[head] : -1e30f;
        lds_tk_id[tid] = (head < 16) ? ti[head] : 0;
        LDS_BARRIER();
        for (uint32_t s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = lds_tk_val[tid + s];
                uint32_t oi = lds_tk_id[tid + s];
                if (ov > lds_tk_val[tid] || (ov == lds_tk_val[tid] && oi < lds_tk_id[tid])) {
                    lds_tk_val[tid] = ov;
                    lds_tk_id[tid] = oi;
                }
            }
            LDS_BARRIER();
        }
        uint32_t win_id = lds_tk_id[0];
        if (tid == 0) {
            out_ids[r * 16 + k] = win_id;
            out_vals[r * 16 + k] = lds_tk_val[0];
        }
        if (head < 16 && ti[head] == win_id) head++;
        LDS_BARRIER();
    }
}

// 11. DFlash2 Bilinear Path Selector Scoring
// Computes score[p, pred_idx, succ_idx] for p = 0..6 (positions 1..7)
// For p == 0 (pos 1): pred_ids = [anchor_tok] (repeated 16 times or pred_idx=0)
// For p > 0 (pos 2..7): pred_ids = cand[(p-1)*16 + pred_idx]
// Grid: (7, 16, 1), Block: (64, 1, 1) -> x=pos_idx (0..6), y=succ_idx (0..15)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void selector_score_f32(const block_q8_0* __restrict__ pred_cb,
                        const block_q8_0* __restrict__ succ_cb,
                        const float* __restrict__ gate,      // [7, 256]
                        const uint32_t* __restrict__ cand,   // [7, 16]
                        const float* __restrict__ unary,     // [7, 16]
                        const uint32_t* __restrict__ tok_ids,
                        float* __restrict__ out_scores,      // [7, 16, 16] (pred_idx * 16 + succ_idx)
                        float softcap) {
    uint32_t anchor_tok = tok_ids[0];
    uint32_t p = __builtin_amdgcn_workgroup_id_x();      // 0..6
    uint32_t s_idx = __builtin_amdgcn_workgroup_id_y();  // 0..15
    uint32_t lane = __builtin_amdgcn_workitem_id_x() & 63;

    uint32_t nb = 8; // rank=256 / 32 = 8 Q8_0 blocks
    const float* gp = gate + (uint64_t)p * 256;
    uint32_t succ_tok = cand[p * 16 + s_idx];
    const block_q8_0* sw = succ_cb + (uint64_t)succ_tok * nb;

    // Each lane 0..63 holds 4 elements of s_vec * gate: blk = lane >> 3 (0..7), off = (lane & 7) * 4
    uint32_t b = lane >> 3;
    uint32_t off = (lane & 7) * 4;
    float sd = fp16_to_f32(sw[b].d);
    float sg0 = sd * (float)sw[b].qs[off + 0] * gp[b * 32 + off + 0];
    float sg1 = sd * (float)sw[b].qs[off + 1] * gp[b * 32 + off + 1];
    float sg2 = sd * (float)sw[b].qs[off + 2] * gp[b * 32 + off + 2];
    float sg3 = sd * (float)sw[b].qs[off + 3] * gp[b * 32 + off + 3];
    float u_val = unary[p * 16 + s_idx];

    uint32_t n_pred = (p == 0) ? 1 : 16;
    for (uint32_t pi = 0; pi < n_pred; pi++) {
        uint32_t pred_tok = (p == 0) ? anchor_tok : cand[(p - 1) * 16 + pi];
        const block_q8_0* pw = pred_cb + (uint64_t)pred_tok * nb;
        float pd = fp16_to_f32(pw[b].d);
        float dot = pd * (
            (float)pw[b].qs[off + 0] * sg0 +
            (float)pw[b].qs[off + 1] * sg1 +
            (float)pw[b].qs[off + 2] * sg2 +
            (float)pw[b].qs[off + 3] * sg3
        );
        float sc = w64_sum(dot) + u_val;
        if (softcap > 0.0f) {
            float z = sc / softcap;
            float az = z < 0.0f ? -z : z;
            float e2 = __builtin_expf(-2.0f * az);
            float t = (1.0f - e2) / (1.0f + e2);
            sc = softcap * (z < 0.0f ? -t : t);
        }
        if (lane == 0) {
            if (p == 0) {
                for (uint32_t k = 0; k < 16; k++) out_scores[(p * 16 + k) * 16 + s_idx] = sc;
            } else {
                out_scores[(p * 16 + pi) * 16 + s_idx] = sc;
            }
        }
    }
}

// 12. Batched Q6_K GEMM for M <= 8 tokens (target LM head)
// Grid: (ceil(out_dim / 4), 1, 1), Block: (256, 1, 1)
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void dflash2_gemm_q6_k_m8(const uint8_t* __restrict__ W,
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
        float res = w64_sum(acc[m]);
        if (lane == 0) y[(uint64_t)m * out_dim + row] = res;
    }
}
