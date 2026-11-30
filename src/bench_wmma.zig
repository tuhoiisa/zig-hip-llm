const std = @import("std");
const win = std.os.windows;

extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?win.HMODULE;
extern "kernel32" fn GetProcAddress(hModule: win.HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(hLibModule: win.HMODULE) callconv(.winapi) win.BOOL;

const hipError_t = c_int;

fn getFn(comptime T: type, mod: win.HMODULE, name: [*:0]const u8) !T {
    const ptr = GetProcAddress(mod, name) orelse return error.MissingSymbol;
    return @ptrCast(@alignCast(ptr));
}

fn check(err: hipError_t, what: []const u8) !void {
    if (err != 0) {
        std.debug.print("HIP error {d} in {s}\n", .{ err, what });
        return error.HipError;
    }
}

pub fn main() !void {
    const mod = LoadLibraryA("C:\\Windows\\System32\\amdhip64_7.dll") orelse return error.LoadFailed;
    defer _ = FreeLibrary(mod);

    const hipSetDevice = try getFn(*const fn (c_int) callconv(.c) hipError_t, mod, "hipSetDevice");
    const hipMalloc = try getFn(*const fn (*?*anyopaque, usize) callconv(.c) hipError_t, mod, "hipMalloc");
    const hipFree = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipFree");
    const hipMemset = try getFn(*const fn (?*anyopaque, c_int, usize) callconv(.c) hipError_t, mod, "hipMemset");
    const hipModuleLoad = try getFn(*const fn (*?*anyopaque, [*:0]const u8) callconv(.c) hipError_t, mod, "hipModuleLoad");
    const hipModuleUnload = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipModuleUnload");
    const hipModuleGetFunction = try getFn(*const fn (*?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) hipError_t, mod, "hipModuleGetFunction");
    const hipModuleLaunchKernel = try getFn(*const fn (?*anyopaque, u32, u32, u32, u32, u32, u32, u32, ?*anyopaque, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) hipError_t, mod, "hipModuleLaunchKernel");
    const hipEventCreate = try getFn(*const fn (*?*anyopaque) callconv(.c) hipError_t, mod, "hipEventCreate");
    const hipEventDestroy = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipEventDestroy");
    const hipEventRecord = try getFn(*const fn (?*anyopaque, ?*anyopaque) callconv(.c) hipError_t, mod, "hipEventRecord");
    const hipEventSynchronize = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipEventSynchronize");
    const hipEventElapsedTime = try getFn(*const fn (*f32, ?*anyopaque, ?*anyopaque) callconv(.c) hipError_t, mod, "hipEventElapsedTime");
    const hipDeviceSynchronize = try getFn(*const fn () callconv(.c) hipError_t, mod, "hipDeviceSynchronize");

    try check(hipSetDevice(0), "hipSetDevice");

    var hmod: ?*anyopaque = null;
    try check(hipModuleLoad(&hmod, "kernels/bench_wmma.hsaco"), "hipModuleLoad");
    defer _ = hipModuleUnload(hmod);

    var hfunc: ?*anyopaque = null;
    try check(hipModuleGetFunction(&hfunc, hmod, "gemm_f16_wmma"), "hipModuleGetFunction");

    var ev_start: ?*anyopaque = null;
    var ev_stop: ?*anyopaque = null;
    try check(hipEventCreate(&ev_start), "ev_start");
    try check(hipEventCreate(&ev_stop), "ev_stop");
    defer _ = hipEventDestroy(ev_start);
    defer _ = hipEventDestroy(ev_stop);

    const dims = [_]u32{ 4096, 8192 };
    for (dims) |dim| {
        const ab_bytes: usize = @as(usize, dim) * @as(usize, dim) * 2;
        const c_bytes: usize = @as(usize, dim) * @as(usize, dim) * 4;
        var dA: ?*anyopaque = null;
        var dB: ?*anyopaque = null;
        var dC: ?*anyopaque = null;
        try check(hipMalloc(&dA, ab_bytes), "malloc A");
        defer _ = hipFree(dA);
        try check(hipMalloc(&dB, ab_bytes), "malloc B");
        defer _ = hipFree(dB);
        try check(hipMalloc(&dC, c_bytes), "malloc C");
        defer _ = hipFree(dC);

        try check(hipMemset(dA, 0x3C, ab_bytes), "memset A");
        try check(hipMemset(dB, 0x3C, ab_bytes), "memset B");
        try check(hipDeviceSynchronize(), "sync");

        var m_arg = dim;
        var n_arg = dim;
        var k_arg = dim;
        var args = [_]?*anyopaque{ @ptrCast(&dA), @ptrCast(&dB), @ptrCast(&dC), @ptrCast(&m_arg), @ptrCast(&n_arg), @ptrCast(&k_arg) };
        const gx = dim / 64;
        const gy = dim / 64;

        // Warmup
        for (0..3) |_| {
            try check(hipModuleLaunchKernel(hfunc, gx, gy, 1, 128, 1, 1, 0, null, &args, null), "warmup");
        }
        try check(hipDeviceSynchronize(), "sync");

        var samples: [7]f32 = undefined;
        for (0..samples.len) |s| {
            try check(hipEventRecord(ev_start, null), "start");
            try check(hipModuleLaunchKernel(hfunc, gx, gy, 1, 128, 1, 1, 0, null, &args, null), "gemm");
            try check(hipEventRecord(ev_stop, null), "stop");
            try check(hipEventSynchronize(ev_stop), "sync");
            var ms: f32 = 0;
            try check(hipEventElapsedTime(&ms, ev_start, ev_stop), "elapsed");
            samples[s] = ms;
        }
        std.mem.sort(f32, &samples, {}, std.sort.asc(f32));
        const med_ms = samples[samples.len / 2];
        const flops = 2.0 * @as(f64, @floatFromInt(dim)) * @as(f64, @floatFromInt(dim)) * @as(f64, @floatFromInt(dim));
        const tflops = (flops / (@as(f64, med_ms) / 1000.0)) / 1e12;
        std.debug.print("  WMMA FP16 {d}x{d}x{d}: median {d:.2} ms => {d:.2} TFLOPS\n", .{ dim, dim, dim, med_ms, tflops });
    }
}
