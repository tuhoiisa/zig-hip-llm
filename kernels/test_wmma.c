typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

__attribute__((amdgpu_kernel))
void wmma_test(const _Float16* A, const _Float16* B, float* C, unsigned int K) {
    unsigned int tid = __builtin_amdgcn_workitem_id_x();
    half8 a = *(const half8*)(A + (tid % 16) * 16);
    half8 b = *(const half8*)(B + (tid % 16) * 16);
    float8 c = {0,0,0,0,0,0,0,0};
    for (unsigned int k = 0; k < K; k += 16) {
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
    *(float8*)(C + tid * 8) = c;
}
