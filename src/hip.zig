const std = @import("std");
const win = std.os.windows;

extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?win.HMODULE;
extern "kernel32" fn GetProcAddress(hModule: win.HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(hLibModule: win.HMODULE) callconv(.winapi) win.BOOL;

pub const hipError_t = c_int;
pub const hipStream_t = ?*anyopaque;
pub const hipEvent_t = ?*anyopaque;
pub const hipModule_t = ?*anyopaque;
pub const hipFunction_t = ?*anyopaque;
pub const hipGraph_t = ?*anyopaque;
pub const hipGraphExec_t = ?*anyopaque;
pub const hipGraphNode_t = ?*anyopaque;
pub const hipGraphNodeType = c_uint;
pub const hipGraphNodeTypeKernel: hipGraphNodeType = 0;
pub const hipGraphNodeTypeMemcpy: hipGraphNodeType = 1;
pub const hipGraphNodeTypeMemset: hipGraphNodeType = 2;

pub const hipMemcpyHostToDevice: c_int = 1;
pub const hipMemcpyDeviceToHost: c_int = 2;
pub const hipMemcpyDeviceToDevice: c_int = 3;

pub const hipHostMallocPortable: c_uint = 1;
pub const hipHostMallocMapped: c_uint = 2;
pub const hipHostRegisterPortable: c_uint = 1;
pub const hipHostRegisterMapped: c_uint = 2;

fn getFn(comptime T: type, mod: win.HMODULE, name: [*:0]const u8) !T {
    const ptr = GetProcAddress(mod, name) orelse return error.MissingSymbol;
    return @ptrCast(@alignCast(ptr));
}

pub fn check(err: hipError_t) !void {
    if (err != 0) {
        std.debug.print("HIP error code: {d}\n", .{err});
        return error.HipError;
    }
}

pub const HipRuntime = struct {
    mod: win.HMODULE,
    hipSetDevice: *const fn (c_int) callconv(.c) hipError_t,
    hipDeviceSynchronize: *const fn () callconv(.c) hipError_t,
    hipMemGetInfo: *const fn (*usize, *usize) callconv(.c) hipError_t,
    hipMalloc: *const fn (*?*anyopaque, usize) callconv(.c) hipError_t,
    hipFree: *const fn (?*anyopaque) callconv(.c) hipError_t,
    hipHostMalloc: *const fn (*?*anyopaque, usize, c_uint) callconv(.c) hipError_t,
    hipHostFree: *const fn (?*anyopaque) callconv(.c) hipError_t,
    hipHostRegister: *const fn (?*anyopaque, usize, c_uint) callconv(.c) hipError_t,
    hipHostUnregister: *const fn (?*anyopaque) callconv(.c) hipError_t,
    hipHostGetDevicePointer: *const fn (*?*anyopaque, ?*anyopaque, c_uint) callconv(.c) hipError_t,
    hipMemset: *const fn (?*anyopaque, c_int, usize) callconv(.c) hipError_t,
    hipMemsetAsync: *const fn (?*anyopaque, c_int, usize, hipStream_t) callconv(.c) hipError_t,
    hipMemcpy: *const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) hipError_t,
    hipMemcpyAsync: *const fn (?*anyopaque, ?*const anyopaque, usize, c_int, hipStream_t) callconv(.c) hipError_t,
    hipModuleLoad: *const fn (*hipModule_t, [*:0]const u8) callconv(.c) hipError_t,
    hipModuleLoadData: *const fn (*hipModule_t, *const anyopaque) callconv(.c) hipError_t,
    hipModuleUnload: *const fn (hipModule_t) callconv(.c) hipError_t,
    hipModuleGetFunction: *const fn (*hipFunction_t, hipModule_t, [*:0]const u8) callconv(.c) hipError_t,
    hipModuleLaunchKernel: *const fn (hipFunction_t, u32, u32, u32, u32, u32, u32, u32, hipStream_t, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) hipError_t,
    hipStreamCreate: *const fn (*hipStream_t) callconv(.c) hipError_t,
    hipStreamDestroy: *const fn (hipStream_t) callconv(.c) hipError_t,
    hipStreamSynchronize: *const fn (hipStream_t) callconv(.c) hipError_t,
    hipStreamBeginCapture: *const fn (hipStream_t, c_int) callconv(.c) hipError_t,
    hipStreamEndCapture: *const fn (hipStream_t, *hipGraph_t) callconv(.c) hipError_t,
    hipGraphInstantiate: *const fn (*hipGraphExec_t, hipGraph_t, ?*anyopaque, ?[*]u8, usize) callconv(.c) hipError_t,
    hipGraphLaunch: *const fn (hipGraphExec_t, hipStream_t) callconv(.c) hipError_t,
    hipGraphExecDestroy: *const fn (hipGraphExec_t) callconv(.c) hipError_t,
    hipGraphDestroy: *const fn (hipGraph_t) callconv(.c) hipError_t,
    hipGraphGetNodes: *const fn (hipGraph_t, ?*anyopaque, *usize) callconv(.c) hipError_t,
    hipGraphNodeGetType: *const fn (hipGraphNode_t, *hipGraphNodeType) callconv(.c) hipError_t,
    hipEventCreate: *const fn (*hipEvent_t) callconv(.c) hipError_t,
    hipEventDestroy: *const fn (hipEvent_t) callconv(.c) hipError_t,
    hipEventRecord: *const fn (hipEvent_t, hipStream_t) callconv(.c) hipError_t,
    hipEventSynchronize: *const fn (hipEvent_t) callconv(.c) hipError_t,
    hipEventElapsedTime: *const fn (*f32, hipEvent_t, hipEvent_t) callconv(.c) hipError_t,

    pub fn init() !HipRuntime {
        const mod = LoadLibraryA("C:\\Windows\\System32\\amdhip64_7.dll") orelse return error.HipDllNotFound;
        errdefer _ = FreeLibrary(mod);

        return .{
            .mod = mod,
            .hipSetDevice = try getFn(*const fn (c_int) callconv(.c) hipError_t, mod, "hipSetDevice"),
            .hipDeviceSynchronize = try getFn(*const fn () callconv(.c) hipError_t, mod, "hipDeviceSynchronize"),
            .hipMemGetInfo = try getFn(*const fn (*usize, *usize) callconv(.c) hipError_t, mod, "hipMemGetInfo"),
            .hipMalloc = try getFn(*const fn (*?*anyopaque, usize) callconv(.c) hipError_t, mod, "hipMalloc"),
            .hipFree = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipFree"),
            .hipHostMalloc = try getFn(*const fn (*?*anyopaque, usize, c_uint) callconv(.c) hipError_t, mod, "hipHostMalloc"),
            .hipHostFree = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipHostFree"),
            .hipHostRegister = try getFn(*const fn (?*anyopaque, usize, c_uint) callconv(.c) hipError_t, mod, "hipHostRegister"),
            .hipHostUnregister = try getFn(*const fn (?*anyopaque) callconv(.c) hipError_t, mod, "hipHostUnregister"),
            .hipHostGetDevicePointer = try getFn(*const fn (*?*anyopaque, ?*anyopaque, c_uint) callconv(.c) hipError_t, mod, "hipHostGetDevicePointer"),
            .hipMemset = try getFn(*const fn (?*anyopaque, c_int, usize) callconv(.c) hipError_t, mod, "hipMemset"),
            .hipMemsetAsync = try getFn(*const fn (?*anyopaque, c_int, usize, hipStream_t) callconv(.c) hipError_t, mod, "hipMemsetAsync"),
            .hipMemcpy = try getFn(*const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) hipError_t, mod, "hipMemcpy"),
            .hipMemcpyAsync = try getFn(*const fn (?*anyopaque, ?*const anyopaque, usize, c_int, hipStream_t) callconv(.c) hipError_t, mod, "hipMemcpyAsync"),
            .hipModuleLoad = try getFn(*const fn (*hipModule_t, [*:0]const u8) callconv(.c) hipError_t, mod, "hipModuleLoad"),
            .hipModuleLoadData = try getFn(*const fn (*hipModule_t, *const anyopaque) callconv(.c) hipError_t, mod, "hipModuleLoadData"),
            .hipModuleUnload = try getFn(*const fn (hipModule_t) callconv(.c) hipError_t, mod, "hipModuleUnload"),
            .hipModuleGetFunction = try getFn(*const fn (*hipFunction_t, hipModule_t, [*:0]const u8) callconv(.c) hipError_t, mod, "hipModuleGetFunction"),
            .hipModuleLaunchKernel = try getFn(*const fn (hipFunction_t, u32, u32, u32, u32, u32, u32, u32, hipStream_t, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) hipError_t, mod, "hipModuleLaunchKernel"),
            .hipStreamCreate = try getFn(*const fn (*hipStream_t) callconv(.c) hipError_t, mod, "hipStreamCreate"),
            .hipStreamDestroy = try getFn(*const fn (hipStream_t) callconv(.c) hipError_t, mod, "hipStreamDestroy"),
            .hipStreamSynchronize = try getFn(*const fn (hipStream_t) callconv(.c) hipError_t, mod, "hipStreamSynchronize"),
            .hipStreamBeginCapture = try getFn(*const fn (hipStream_t, c_int) callconv(.c) hipError_t, mod, "hipStreamBeginCapture"),
            .hipStreamEndCapture = try getFn(*const fn (hipStream_t, *hipGraph_t) callconv(.c) hipError_t, mod, "hipStreamEndCapture"),
            .hipGraphInstantiate = try getFn(*const fn (*hipGraphExec_t, hipGraph_t, ?*anyopaque, ?[*]u8, usize) callconv(.c) hipError_t, mod, "hipGraphInstantiate"),
            .hipGraphLaunch = try getFn(*const fn (hipGraphExec_t, hipStream_t) callconv(.c) hipError_t, mod, "hipGraphLaunch"),
            .hipGraphExecDestroy = try getFn(*const fn (hipGraphExec_t) callconv(.c) hipError_t, mod, "hipGraphExecDestroy"),
            .hipGraphDestroy = try getFn(*const fn (hipGraph_t) callconv(.c) hipError_t, mod, "hipGraphDestroy"),
            .hipGraphGetNodes = try getFn(*const fn (hipGraph_t, ?*anyopaque, *usize) callconv(.c) hipError_t, mod, "hipGraphGetNodes"),
            .hipGraphNodeGetType = try getFn(*const fn (hipGraphNode_t, *hipGraphNodeType) callconv(.c) hipError_t, mod, "hipGraphNodeGetType"),
            .hipEventCreate = try getFn(*const fn (*hipEvent_t) callconv(.c) hipError_t, mod, "hipEventCreate"),
            .hipEventDestroy = try getFn(*const fn (hipEvent_t) callconv(.c) hipError_t, mod, "hipEventDestroy"),
            .hipEventRecord = try getFn(*const fn (hipEvent_t, hipStream_t) callconv(.c) hipError_t, mod, "hipEventRecord"),
            .hipEventSynchronize = try getFn(*const fn (hipEvent_t) callconv(.c) hipError_t, mod, "hipEventSynchronize"),
            .hipEventElapsedTime = try getFn(*const fn (*f32, hipEvent_t, hipEvent_t) callconv(.c) hipError_t, mod, "hipEventElapsedTime"),
        };
    }

    pub fn deinit(self: *HipRuntime) void {
        _ = FreeLibrary(self.mod);
    }

    pub fn alloc(self: *const HipRuntime, bytes: usize) !?*anyopaque {
        var ptr: ?*anyopaque = null;
        try check(self.hipMalloc(&ptr, bytes));
        return ptr;
    }

    pub fn upload(self: *const HipRuntime, dst: ?*anyopaque, src: []const u8) !void {
        try check(self.hipMemcpy(dst, src.ptr, src.len, hipMemcpyHostToDevice));
    }

    pub fn download(self: *const HipRuntime, dst: []u8, src: ?*const anyopaque) !void {
        try check(self.hipMemcpy(dst.ptr, src, dst.len, hipMemcpyDeviceToHost));
    }

    pub var audit_counts: ?*std.AutoHashMap(usize, usize) = null;

    pub fn launch(
        self: *const HipRuntime,
        func: hipFunction_t,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared_bytes: u32,
        stream: hipStream_t,
        args: []?*anyopaque,
    ) !void {
        if (audit_counts) |map| {
            const key = @intFromPtr(func);
            const gop = map.getOrPut(key) catch unreachable;
            if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
        }
        try check(self.hipModuleLaunchKernel(func, gx, gy, gz, bx, by, bz, shared_bytes, stream, args.ptr, null));
    }
};
