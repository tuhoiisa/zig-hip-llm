// Minimal OpenCL/HIP-style AMDGPU kernel compiled with clang/zig
__attribute__((amdgpu_kernel))
void vec_add(const float* a, const float* b, float* c, unsigned int n) {
    unsigned int tid = __builtin_amdgcn_workitem_id_x() + __builtin_amdgcn_workgroup_id_x() * 64;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}
