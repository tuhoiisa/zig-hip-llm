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

pub fn main() !void {
    const mod = LoadLibraryA("C:\\Windows\\System32\\amdhip64_7.dll") orelse return error.LoadFailed;
    defer _ = FreeLibrary(mod);

    const hipGetDeviceCount = try getFn(*const fn (*c_int) callconv(.c) hipError_t, mod, "hipGetDeviceCount");
    const hipDeviceGetName = try getFn(*const fn ([*]u8, c_int, c_int) callconv(.c) hipError_t, mod, "hipDeviceGetName");
    const hipDeviceTotalMem = try getFn(*const fn (*usize, c_int) callconv(.c) hipError_t, mod, "hipDeviceTotalMem");
    const hipDriverGetVersion = try getFn(*const fn (*c_int) callconv(.c) hipError_t, mod, "hipDriverGetVersion");
    const hipRuntimeGetVersion = try getFn(*const fn (*c_int) callconv(.c) hipError_t, mod, "hipRuntimeGetVersion");

    var drv: c_int = 0;
    var rt: c_int = 0;
    _ = hipDriverGetVersion(&drv);
    _ = hipRuntimeGetVersion(&rt);

    var count: c_int = 0;
    const err = hipGetDeviceCount(&count);
    std.debug.print("HIP driver={d} runtime={d} count_err={d} count={d}\n", .{ drv, rt, err, count });

    var i: c_int = 0;
    while (i < count) : (i += 1) {
        var name: [256]u8 = std.mem.zeroes([256]u8);
        _ = hipDeviceGetName(&name, 256, i);
        var mem: usize = 0;
        _ = hipDeviceTotalMem(&mem, i);
        const name_slice = std.mem.sliceTo(&name, 0);
        std.debug.print("  Device {d}: {s}, VRAM = {d} MiB\n", .{ i, name_slice, mem / (1024 * 1024) });
    }
}
