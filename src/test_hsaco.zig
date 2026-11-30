const std = @import("std");
const win = std.os.windows;

extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?win.HMODULE;
extern "kernel32" fn GetProcAddress(hModule: win.HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(hLibModule: win.HMODULE) callconv(.winapi) win.BOOL;

const hipError_t = c_int;
const hipMemcpyHostToDevice: c_int = 1;
const hipMemcpyDeviceToHost: c_int = 2;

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
    const hipMemcpy = try getFn(*const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) hipError_t, mod, "hipMemcpy");
    const hipModuleLoad = try getFn(*const fn (*?*anyopaque, [*:0]const u8) callconv(.c) hipError_t, mod, "hipModuleLoad");
    const hipModuleUnload = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipModuleUnload");
    const hipModuleGetFunction = try getFn(*const fn (*?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) hipError_t, mod, "hipModuleGetFunction");
    const hipModuleLaunchKernel = try getFn(*const fn (?*anyopaque, u32, u32, u32, u32, u32, u32, u32, ?*anyopaque, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) hipError_t, mod, "hipModuleLaunchKernel");
    const hipStreamCreate = try getFn(*const fn (*?*anyopaque) callconv(.c) hipError_t, mod, "hipStreamCreate");
    const hipStreamDestroy = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipStreamDestroy");
    const hipStreamSynchronize = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipStreamSynchronize");
    const hipStreamBeginCapture = try getFn(*const fn (?*anyopaque, c_int) callconv(.c) hipError_t, mod, "hipStreamBeginCapture");
    const hipStreamEndCapture = try getFn(*const fn (?*anyopaque, *?*anyopaque) callconv(.c) hipError_t, mod, "hipStreamEndCapture");
    const hipGraphInstantiate = try getFn(*const fn (*?*anyopaque, ?*anyopaque, ?*anyopaque, ?[*]u8, usize) callconv(.c) hipError_t, mod, "hipGraphInstantiate");
    const hipGraphLaunch = try getFn(*const fn (?*anyopaque, ?*anyopaque) callconv(.c) hipError_t, mod, "hipGraphLaunch");
    const hipGraphExecDestroy = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipGraphExecDestroy");
    const hipGraphDestroy = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipGraphDestroy");

    try check(hipSetDevice(0), "hipSetDevice");

    var hmod: ?*anyopaque = null;
    try check(hipModuleLoad(&hmod, "kernels/test_add.hsaco"), "hipModuleLoad");
    defer _ = hipModuleUnload(hmod);

    var hfunc: ?*anyopaque = null;
    try check(hipModuleGetFunction(&hfunc, hmod, "vec_add"), "hipModuleGetFunction");

    const n: u32 = 256;
    var ha: [256]f32 = undefined;
    var hb: [256]f32 = undefined;
    var hc: [256]f32 = std.mem.zeroes([256]f32);
    for (0..n) |i| {
        ha[i] = @floatFromInt(i);
        hb[i] = @floatFromInt(i * 2);
    }

    var da: ?*anyopaque = null;
    var db: ?*anyopaque = null;
    var dc: ?*anyopaque = null;
    try check(hipMalloc(&da, n * 4), "malloc a");
    defer _ = hipFree(da);
    try check(hipMalloc(&db, n * 4), "malloc b");
    defer _ = hipFree(db);
    try check(hipMalloc(&dc, n * 4), "malloc c");
    defer _ = hipFree(dc);

    try check(hipMemcpy(da, &ha, n * 4, hipMemcpyHostToDevice), "h2d a");
    try check(hipMemcpy(db, &hb, n * 4, hipMemcpyHostToDevice), "h2d b");

    var stream: ?*anyopaque = null;
    try check(hipStreamCreate(&stream), "streamCreate");
    defer _ = hipStreamDestroy(stream);

    var n_arg: u32 = n;
    var args = [_]?*anyopaque{ @ptrCast(&da), @ptrCast(&db), @ptrCast(&dc), @ptrCast(&n_arg) };

    // Capture into HIP Graph!
    try check(hipStreamBeginCapture(stream, 0), "beginCapture");
    try check(hipModuleLaunchKernel(hfunc, 4, 1, 1, 64, 1, 1, 0, stream, &args, null), "launchKernel");
    var graph: ?*anyopaque = null;
    try check(hipStreamEndCapture(stream, &graph), "endCapture");
    defer _ = hipGraphDestroy(graph);

    var graph_exec: ?*anyopaque = null;
    try check(hipGraphInstantiate(&graph_exec, graph, null, null, 0), "graphInstantiate");
    defer _ = hipGraphExecDestroy(graph_exec);

    try check(hipGraphLaunch(graph_exec, stream), "graphLaunch");
    try check(hipStreamSynchronize(stream), "streamSync");

    try check(hipMemcpy(&hc, dc, n * 4, hipMemcpyDeviceToHost), "d2h c");

    var ok = true;
    for (0..n) |i| {
        const expected: f32 = @floatFromInt(i * 3);
        if (hc[i] != expected) {
            std.debug.print("Mismatch at {d}: got {d}, expected {d}\n", .{ i, hc[i], expected });
            ok = false;
            break;
        }
    }
    std.debug.print("HSACO + HIP Graph Replay verification: {s} (hc[42]={d})\n", .{ if (ok) "PASS" else "FAIL", hc[42] });
}
