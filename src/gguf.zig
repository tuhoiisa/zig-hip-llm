const std = @import("std");
const builtin = @import("builtin");
const is_windows = (builtin.os.tag == .windows);
const win = std.os.windows;

extern "kernel32" fn CreateFileA(
    lpFileName: [*:0]const u8,
    dwDesiredAccess: u32,
    dwShareMode: u32,
    lpSecurityAttributes: ?*anyopaque,
    dwCreationDisposition: u32,
    dwFlagsAndAttributes: u32,
    hTemplateFile: ?win.HANDLE,
) callconv(.winapi) win.HANDLE;

extern "kernel32" fn GetFileSizeEx(hFile: win.HANDLE, lpFileSize: *i64) callconv(.winapi) win.BOOL;
extern "kernel32" fn CreateFileMappingA(hFile: win.HANDLE, lpFileMappingAttributes: ?*anyopaque, flProtect: u32, dwMaximumSizeHigh: u32, dwMaximumSizeLow: u32, lpName: ?[*:0]const u8) callconv(.winapi) ?win.HANDLE;
extern "kernel32" fn MapViewOfFile(hFileMappingObject: win.HANDLE, dwDesiredAccess: u32, dwFileOffsetHigh: u32, dwFileOffsetLow: u32, dwNumberOfBytesToMap: usize) callconv(.winapi) ?[*]const u8;
extern "kernel32" fn UnmapViewOfFile(lpBaseAddress: ?*const anyopaque) callconv(.winapi) win.BOOL;
extern "kernel32" fn CloseHandle(hObject: win.HANDLE) callconv(.winapi) win.BOOL;

pub const GgmlType = enum(u32) {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    _,

    pub fn blockSize(self: GgmlType) usize {
        return switch (self) {
            .F32, .F16, .BF16, .I8, .I16, .I32, .I64, .F64 => 1,
            .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_0, .Q8_1, .IQ4_NL => 32,
            .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .Q8_K, .IQ2_XXS, .IQ2_XS, .IQ3_XXS, .IQ1_S, .IQ3_S, .IQ2_S, .IQ4_XS, .IQ1_M => 256,
            _ => 1,
        };
    }

    pub fn typeSize(self: GgmlType) usize {
        return switch (self) {
            .F32, .I32 => 4,
            .F16, .BF16, .I16 => 2,
            .I8 => 1,
            .I64, .F64 => 8,
            .Q4_0 => 18,
            .Q4_1 => 20,
            .Q5_0 => 22,
            .Q5_1 => 24,
            .Q8_0 => 34,
            .Q8_1 => 36,
            .Q2_K => 84,
            .Q3_K => 110,
            .Q4_K => 144,
            .Q5_K => 176,
            .Q6_K => 210,
            .Q8_K => 292,
            .IQ2_XXS => 66,
            .IQ2_XS => 74,
            .IQ3_XXS => 98,
            .IQ1_S => 50,
            .IQ4_NL => 18,
            .IQ3_S => 110,
            .IQ2_S => 82,
            .IQ4_XS => 136,
            .IQ1_M => 56,
            _ => 0,
        };
    }
};

pub const ValueType = enum(u32) {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    offset: u64,

    pub fn numElements(self: TensorInfo) u64 {
        var n: u64 = 1;
        for (0..self.n_dims) |i| {
            n *= self.dims[i];
        }
        return n;
    }

    pub fn byteSize(self: TensorInfo) usize {
        const bs = self.ggml_type.blockSize();
        const ts = self.ggml_type.typeSize();
        return (@as(usize, self.numElements()) / bs) * ts;
    }
};

pub const MetadataValue = union(enum) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    b: bool,
    str: []const u8,
    u64: u64,
    i64: i64,
    f64: f64,
    array_u32: []const u32,
    array_i32: []const i32,
    array_f32: []const f32,
    array_bool: []const bool,
    array_str: []const []const u8,
    array_other: usize,
};

pub const GgufFile = struct {
    file_handle: if (is_windows) win.HANDLE else std.posix.fd_t,
    map_handle: if (is_windows) win.HANDLE else void,
    base: [*]const u8,
    size: usize,
    version: u32,
    alignment: u64,
    data_offset: u64,
    tensors: []TensorInfo,
    tensor_map: std.StringHashMap(usize),
    kv_map: std.StringHashMap(MetadataValue),
    allocator: std.mem.Allocator,

    pub fn open(allocator: std.mem.Allocator, path: [*:0]const u8) !GgufFile {
        var file_handle: if (is_windows) win.HANDLE else std.posix.fd_t = undefined;
        var map_handle: if (is_windows) win.HANDLE else void = undefined;
        var file_size: usize = 0;
        var base: [*]const u8 = undefined;

        if (is_windows) {
            const GENERIC_READ: u32 = 0x80000000;
            const FILE_SHARE_READ: u32 = 0x00000001;
            const OPEN_EXISTING: u32 = 3;
            const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;

            const fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, null, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, null);
            if (fh == win.INVALID_HANDLE_VALUE) return error.FileOpenFailed;
            errdefer _ = CloseHandle(fh);

            var file_size_i64: i64 = 0;
            if (GetFileSizeEx(fh, &file_size_i64) == .FALSE) return error.GetFileSizeFailed;
            file_size = @intCast(file_size_i64);

            const mh = CreateFileMappingA(fh, null, PAGE_READONLY, 0, 0, null) orelse return error.CreateMappingFailed;
            errdefer _ = CloseHandle(mh);

            base = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) orelse return error.MapViewFailed;
            file_handle = fh;
            map_handle = mh;
        } else {
            const rc = std.os.linux.open(path, .{ .ACCMODE = .RDONLY }, 0);
            if (@as(isize, @bitCast(rc)) < 0) return error.FileOpenFailed;
            const fd: std.posix.fd_t = @intCast(rc);
            errdefer _ = std.os.linux.close(fd);
            const sz_rc = std.os.linux.lseek(fd, 0, std.os.linux.SEEK.END);
            if (@as(isize, @bitCast(sz_rc)) < 0) return error.GetFileSizeFailed;
            file_size = @intCast(sz_rc);
            const mapped = std.posix.mmap(null, file_size, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0) catch return error.MapViewFailed;
            file_handle = fd;
            map_handle = {};
            base = mapped.ptr;
        }
        errdefer {
            if (is_windows) {
                _ = UnmapViewOfFile(base);
                _ = CloseHandle(map_handle);
                _ = CloseHandle(file_handle);
            } else {
                std.posix.munmap(@alignCast(base[0..file_size]));
                _ = std.os.linux.close(file_handle);
            }
        }

        const data = base[0..file_size];
        var pos: usize = 0;

        if (!std.mem.eql(u8, data[0..4], "GGUF")) return error.InvalidMagic;
        pos += 4;

        const version = readInt(u32, data, &pos);
        if (version < 2 or version > 3) return error.UnsupportedVersion;

        const tensor_count = readInt(u64, data, &pos);
        const kv_count = readInt(u64, data, &pos);

        var kv_map = std.StringHashMap(MetadataValue).init(allocator);
        var alignment: u64 = 32;

        var i: u64 = 0;
        while (i < kv_count) : (i += 1) {
            const key = readStr(data, &pos);
            const vtype: ValueType = @enumFromInt(readInt(u32, data, &pos));
            const val = try readValue(allocator, vtype, data, &pos);
            if (std.mem.eql(u8, key, "general.alignment")) {
                switch (val) {
                    .u32 => |v| alignment = v,
                    .u64 => |v| alignment = v,
                    else => {},
                }
            }
            try kv_map.put(key, val);
        }

        const tensors = try allocator.alloc(TensorInfo, @intCast(tensor_count));
        var tensor_map = std.StringHashMap(usize).init(allocator);
        var t: usize = 0;
        while (t < tensors.len) : (t += 1) {
            const name = readStr(data, &pos);
            const n_dims = readInt(u32, data, &pos);
            var dims = [4]u64{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                dims[d] = readInt(u64, data, &pos);
            }
            const gtype: GgmlType = @enumFromInt(readInt(u32, data, &pos));
            const offset = readInt(u64, data, &pos);
            tensors[t] = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = gtype,
                .offset = offset,
            };
            try tensor_map.put(name, t);
        }

        const rem = pos % alignment;
        const data_offset: u64 = if (rem == 0) pos else pos + (alignment - rem);

        return .{
            .file_handle = file_handle,
            .map_handle = map_handle,
            .base = base,
            .size = file_size,
            .version = version,
            .alignment = alignment,
            .data_offset = data_offset,
            .tensors = tensors,
            .tensor_map = tensor_map,
            .kv_map = kv_map,
            .allocator = allocator,
        };
    }

    pub fn close(self: *GgufFile) void {
        self.tensor_map.deinit();
        self.kv_map.deinit();
        self.allocator.free(self.tensors);
        if (is_windows) {
            _ = UnmapViewOfFile(self.base);
            _ = CloseHandle(self.map_handle);
            _ = CloseHandle(self.file_handle);
        } else {
            std.posix.munmap(@alignCast(self.base[0..self.size]));
            _ = std.os.linux.close(self.file_handle);
        }
    }

    pub fn tensorData(self: *const GgufFile, t: TensorInfo) []const u8 {
        const start: usize = @intCast(self.data_offset + t.offset);
        return self.base[start .. start + t.byteSize()];
    }
};

fn readInt(comptime T: type, data: []const u8, pos: *usize) T {
    const sz = @sizeOf(T);
    const val = std.mem.readInt(T, data[pos.*..][0..sz], .little);
    pos.* += sz;
    return val;
}

fn readStr(data: []const u8, pos: *usize) []const u8 {
    const len: usize = @intCast(readInt(u64, data, pos));
    const s = data[pos.* .. pos.* + len];
    pos.* += len;
    return s;
}

fn readValue(allocator: std.mem.Allocator, vtype: ValueType, data: []const u8, pos: *usize) !MetadataValue {
    return switch (vtype) {
        .UINT8 => .{ .u8 = readInt(u8, data, pos) },
        .INT8 => .{ .i8 = readInt(i8, data, pos) },
        .UINT16 => .{ .u16 = readInt(u16, data, pos) },
        .INT16 => .{ .i16 = readInt(i16, data, pos) },
        .UINT32 => .{ .u32 = readInt(u32, data, pos) },
        .INT32 => .{ .i32 = readInt(i32, data, pos) },
        .FLOAT32 => .{ .f32 = @bitCast(readInt(u32, data, pos)) },
        .BOOL => .{ .b = readInt(u8, data, pos) != 0 },
        .STRING => .{ .str = readStr(data, pos) },
        .UINT64 => .{ .u64 = readInt(u64, data, pos) },
        .INT64 => .{ .i64 = readInt(i64, data, pos) },
        .FLOAT64 => .{ .f64 = @bitCast(readInt(u64, data, pos)) },
        .ARRAY => {
            const etype: ValueType = @enumFromInt(readInt(u32, data, pos));
            const len: usize = @intCast(readInt(u64, data, pos));
            switch (etype) {
                .UINT32 => {
                    const arr = try allocator.alloc(u32, len);
                    for (0..len) |i| arr[i] = readInt(u32, data, pos);
                    return .{ .array_u32 = arr };
                },
                .INT32 => {
                    const arr = try allocator.alloc(i32, len);
                    for (0..len) |i| arr[i] = readInt(i32, data, pos);
                    return .{ .array_i32 = arr };
                },
                .FLOAT32 => {
                    const arr = try allocator.alloc(f32, len);
                    for (0..len) |i| arr[i] = @bitCast(readInt(u32, data, pos));
                    return .{ .array_f32 = arr };
                },
                .STRING => {
                    const arr = try allocator.alloc([]const u8, len);
                    for (0..len) |i| arr[i] = readStr(data, pos);
                    return .{ .array_str = arr };
                },
                .BOOL => {
                    const arr = try allocator.alloc(bool, len);
                    for (0..len) |i| arr[i] = readInt(u8, data, pos) != 0;
                    return .{ .array_bool = arr };
                },
                else => {
                    for (0..len) |_| {
                        _ = try readValue(allocator, etype, data, pos);
                    }
                    return .{ .array_other = len };
                },
            }
        },
    };
}
