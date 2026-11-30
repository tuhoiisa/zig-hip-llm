const std = @import("std");
const win = std.os.windows;

extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?win.HMODULE;
extern "kernel32" fn GetProcAddress(hModule: win.HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(hLibModule: win.HMODULE) callconv(.winapi) win.BOOL;

const hipError_t = c_int;
const hipMemcpyDeviceToDevice: c_int = 3;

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
    const hipDeviceGetAttribute = try getFn(*const fn (*c_int, c_int, c_int) callconv(.c) hipError_t, mod, "hipDeviceGetAttribute");
    const hipMalloc = try getFn(*const fn (*?*anyopaque, usize) callconv(.c) hipError_t, mod, "hipMalloc");
    const hipFree = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipFree");
    const hipMemset = try getFn(*const fn (?*anyopaque, c_int, usize) callconv(.c) hipError_t, mod, "hipMemset");
    const hipMemcpyDtoD = try getFn(*const fn (?*anyopaque, ?*const anyopaque, usize) callconv(.c) hipError_t, mod, "hipMemcpyDtoD");
    const hipMemcpy = try getFn(*const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) hipError_t, mod, "hipMemcpy");
    const hipEventCreate = try getFn(*const fn (*?*anyopaque) callconv(.c) hipError_t, mod, "hipEventCreate");
    const hipEventDestroy = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipEventDestroy");
    const hipEventRecord = try getFn(*const fn (?*anyopaque, ?*anyopaque) callconv(.c) hipError_t, mod, "hipEventRecord");
    const hipEventSynchronize = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipEventSynchronize");
    const hipEventElapsedTime = try getFn(*const fn (*f32, ?*anyopaque, ?*anyopaque) callconv(.c) hipError_t, mod, "hipEventElapsedTime");
    const hipDeviceSynchronize = try getFn(*const fn () callconv(.c) hipError_t, mod, "hipDeviceSynchronize");
    _ = hipMemcpyDtoD;

    try check(hipSetDevice(0), "hipSetDevice");

    // Query key attributes (hipDeviceAttribute_t values)
    // 16: multiprocessorCount, 13: clockRate (kHz), 36: memoryClockRate (kHz), 37: memoryBusWidth (bits), 38: l2CacheSize
    const attrs = [_]struct { id: c_int, name: []const u8 }{
        .{ .id = 16, .name = "CU count" },
        .{ .id = 13, .name = "Core clock (kHz)" },
        .{ .id = 36, .name = "Mem clock (kHz)" },
        .{ .id = 37, .name = "Mem bus width (bits)" },
        .{ .id = 38, .name = "L2 cache (bytes)" },
    };
    for (attrs) |a| {
        var val: c_int = 0;
        _ = hipDeviceGetAttribute(&val, a.id, 0);
        std.debug.print("  {s}: {d}\n", .{ a.name, val });
    }

    var ev_start: ?*anyopaque = null;
    var ev_stop: ?*anyopaque = null;
    try check(hipEventCreate(&ev_start), "ev_start");
    try check(hipEventCreate(&ev_stop), "ev_stop");
    defer _ = hipEventDestroy(ev_start);
    defer _ = hipEventDestroy(ev_stop);

    const sizes_mb = [_]usize{ 64, 256, 512, 1024 };
    for (sizes_mb) |mb| {
        const bytes = mb * 1024 * 1024;
        var src: ?*anyopaque = null;
        var dst: ?*anyopaque = null;
        try check(hipMalloc(&src, bytes), "hipMalloc src");
        defer _ = hipFree(src);
        try check(hipMalloc(&dst, bytes), "hipMalloc dst");
        defer _ = hipFree(dst);

        try check(hipMemset(src, 0x5A, bytes), "hipMemset");
        try check(hipDeviceSynchronize(), "sync");

        // Warmup
        var w: usize = 0;
        while (w < 3) : (w += 1) {
            try check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice), "warmup");
        }
        try check(hipDeviceSynchronize(), "sync");

        var samples: [11]f32 = undefined;
        var s: usize = 0;
        while (s < samples.len) : (s += 1) {
            try check(hipEventRecord(ev_start, null), "record start");
            try check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice), "copy");
            try check(hipEventRecord(ev_stop, null), "record stop");
            try check(hipEventSynchronize(ev_stop), "sync stop");
            var ms: f32 = 0;
            try check(hipEventElapsedTime(&ms, ev_start, ev_stop), "elapsed");
            samples[s] = ms;
        }

        // Sort for median
        std.mem.sort(f32, &samples, {}, std.sort.asc(f32));
        const med_ms = samples[samples.len / 2];
        // D2D copy reads `bytes` and writes `bytes` => 2 * bytes transferred
        const total_gb = (@as(f64, @floatFromInt(bytes)) * 2.0) / 1e9;
        const bw_gbs = total_gb / (@as(f64, med_ms) / 1000.0);
        std.debug.print("  D2D {d:4} MiB: median {d:.3} ms => {d:.2} GB/s\n", .{ mb, med_ms, bw_gbs });
    }
}
