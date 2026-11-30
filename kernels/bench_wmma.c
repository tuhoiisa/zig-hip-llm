typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

static __attribute__((address_space(3), loader_uninitialized)) _Float16 As[64 * 16];
static __attribute__((address_space(3), loader_uninitialized)) _Float16 Bs[64 * 16];

// 64x64 output tile per workgroup, 4 Wave32 warps (128 threads)
// Each warp computes a 32x32 tile (2x2 grid of 16x16 WMMA tiles)
// LDS: A_tile[64][16] (2048 B) + B_tile[64][16] (2048 B) = 4096 B <= 16 KB
__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void gemm_f16_wmma(const _Float16* __restrict__ A,
                   const _Float16* __restrict__ B,
                   float* __restrict__ C,
                   unsigned int M, unsigned int N, unsigned int K) {

    unsigned int tid = __builtin_amdgcn_workitem_id_x();
    unsigned int wg_x = __builtin_amdgcn_workgroup_id_x();
    unsigned int wg_y = __builtin_amdgcn_workgroup_id_y();

    unsigned int warp_id = tid >> 5;
    unsigned int lane_id = tid & 31;
    unsigned int warp_m = (warp_id >> 1) * 32;
    unsigned int warp_n = (warp_id & 1) * 32;

    unsigned int row_base = wg_y * 64;
    unsigned int col_base = wg_x * 64;

    float8 acc00 = {0,0,0,0,0,0,0,0};
    float8 acc01 = {0,0,0,0,0,0,0,0};
    float8 acc10 = {0,0,0,0,0,0,0,0};
    float8 acc11 = {0,0,0,0,0,0,0,0};

    // 128 threads load 64*16 = 1024 halfs = 8 halfs per thread
    unsigned int load_r = tid >> 1;      // 0..63
    unsigned int load_c = (tid & 1) * 8; // 0 or 8

    for (unsigned int k = 0; k < K; k += 16) {
        // Load A[row_base + load_r, k + load_c .. +7]
        *(half8*)(&As[load_r * 16 + load_c]) = *(const half8*)(A + (row_base + load_r) * K + k + load_c);
        // Load B_colmajor[col_base + load_r, k + load_c .. +7]
        *(half8*)(&Bs[load_r * 16 + load_c]) = *(const half8*)(B + (col_base + load_r) * K + k + load_c);
        __builtin_amdgcn_s_barrier();

        unsigned int lane_row = lane_id & 15;
        unsigned int lane_hi = (lane_id >> 4) * 8;

        half8 a0 = *(const __attribute__((address_space(3))) half8*)(&As[(warp_m + lane_row) * 16 + lane_hi]);
        half8 a1 = *(const __attribute__((address_space(3))) half8*)(&As[(warp_m + 16 + lane_row) * 16 + lane_hi]);
        half8 b0 = *(const __attribute__((address_space(3))) half8*)(&Bs[(warp_n + lane_row) * 16 + lane_hi]);
        half8 b1 = *(const __attribute__((address_space(3))) half8*)(&Bs[(warp_n + 16 + lane_row) * 16 + lane_hi]);

        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
        __builtin_amdgcn_s_barrier();
    }

    // Store C (just write out 8 floats per lane to avoid dead-code elimination)
    unsigned int c_col = lane_id & 15;
    unsigned int c_row_off = (lane_id >> 4);
    for (int i = 0; i < 8; i++) {
        unsigned int r0 = row_base + warp_m + i * 2 + c_row_off;
        unsigned int c0 = col_base + warp_n + c_col;
        C[r0 * N + c0] = acc00[i];
        C[r0 * N + c0 + 16] = acc01[i];
        C[(r0 + 16) * N + c0] = acc10[i];
        C[(r0 + 16) * N + c0 + 16] = acc11[i];
    }
}
