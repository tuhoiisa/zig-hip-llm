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
    array_u64: []const u64,
    array_i64: []const i64,
    array_f32: []const f32,
    array_bool: []const bool,
    array_str: []const []const u8,
    array_other: usize,
};

pub const ModelArch = enum {
    inkling2_loop,
    qwen4exp,
    unknown,
};

pub const Qwen4Config = struct {
    block_count: u32 = 40,
    n_layers_trunk: u32 = 40,
    has_embedded_mtp: bool = false,
    hidden_size: u32 = 2048,
    vocab_size: u32 = 248320,
    rms_norm_eps: f32 = 1e-6,
    context_length: u32 = 1048576,

    full_attention_interval: u32 = 4,
    hc_count: u32 = 4,
    hc_lowrank: u32 = 256,

    // GDN (30 layers: N % 4 != 3)
    ssm_num_qk_heads: u32 = 16,
    ssm_num_v_heads: u32 = 32,
    ssm_head_dim: u32 = 128,
    ssm_conv_kernel: u32 = 4,

    // QSA (10 layers: N = 3, 7, 11, ..., 39)
    n_head: u32 = 16,
    n_head_kv: u32 = 2,
    head_dim: u32 = 256,
    rope_dim: u32 = 64,
    rope_theta: f32 = 10_000_000.0,
    mrope_section: [3]u32 = .{ 11, 11, 10 },
    qsa_idx_n_head: u32 = 4,
    qsa_idx_head_dim: u32 = 128,
    qsa_compress_ratio: u32 = 4,
    qsa_budget: u32 = 2048,

    // MoE (blk.0..40)
    n_expert: u32 = 256,
    n_expert_used: u32 = 8,
    expert_ffn_dim: u32 = 512,
    shared_ffn_dim: u32 = 512,
    norm_topk_prob: bool = true,

    // Layer-2 N-gram PLE (blk.1)
    ple_layer: u32 = 1,
    ple_ngram_size: u32 = 3,
    ple_heads_per_ngram: u32 = 8,
    ple_eos_token_id: u32 = 248044,
    ple_embd_dim: u32 = 128,
    ple_layer_multipliers: [3]u64 = .{ 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB },
    ple_head_vocab_sizes: [16]u64 = @splat(1),
    ple_head_offsets: [16]u64 = @splat(0),

    pub fn isQsaLayer(self: Qwen4Config, layer: u32) bool {
        if (layer >= self.n_layers_trunk) return true; // blk.40 MTP is dense QSA
        return (layer % self.full_attention_interval) == (self.full_attention_interval - 1);
    }

    pub fn isGdnLayer(self: Qwen4Config, layer: u32) bool {
        return layer < self.n_layers_trunk and !self.isQsaLayer(layer);
    }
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

    pub fn architecture(self: *const GgufFile) ModelArch {
        if (self.kv_map.get("general.architecture")) |v| {
            switch (v) {
                .str => |s| {
                    if (std.mem.eql(u8, s, "inkling2_loop")) return .inkling2_loop;
                    if (std.mem.eql(u8, s, "qwen4exp") or std.mem.eql(u8, s, "qwen4_moe")) return .qwen4exp;
                },
                else => {},
            }
        }
        return .unknown;
    }

    fn getU32(self: *const GgufFile, key: []const u8, default_val: u32) u32 {
        if (self.kv_map.get(key)) |v| {
            return switch (v) {
                .u32 => |x| x,
                .i32 => |x| if (x >= 0) @intCast(x) else default_val,
                .u64 => |x| @intCast(x),
                .i64 => |x| if (x >= 0) @intCast(x) else default_val,
                else => default_val,
            };
        }
        return default_val;
    }

    fn getF32(self: *const GgufFile, key: []const u8, default_val: f32) f32 {
        if (self.kv_map.get(key)) |v| {
            return switch (v) {
                .f32 => |x| x,
                .f64 => |x| @floatCast(x),
                else => default_val,
            };
        }
        return default_val;
    }

    fn getBool(self: *const GgufFile, key: []const u8, default_val: bool) bool {
        if (self.kv_map.get(key)) |v| {
            return switch (v) {
                .b => |x| x,
                .u32 => |x| x != 0,
                .i32 => |x| x != 0,
                else => default_val,
            };
        }
        return default_val;
    }

    fn readU64Array(self: *const GgufFile, key: []const u8, dst: []u64) void {
        if (self.kv_map.get(key)) |v| {
            switch (v) {
                .array_u64 => |arr| {
                    for (0..@min(dst.len, arr.len)) |i| dst[i] = arr[i];
                },
                .array_i64 => |arr| {
                    for (0..@min(dst.len, arr.len)) |i| dst[i] = @bitCast(arr[i]);
                },
                .array_u32 => |arr| {
                    for (0..@min(dst.len, arr.len)) |i| dst[i] = arr[i];
                },
                .array_i32 => |arr| {
                    for (0..@min(dst.len, arr.len)) |i| dst[i] = @intCast(@as(u32, @bitCast(arr[i])));
                },
                else => {},
            }
        }
    }

    pub fn parseQwen4Config(self: *const GgufFile) Qwen4Config {
        var cfg = Qwen4Config{};
        cfg.block_count = self.getU32("qwen4exp.block_count", 40);
        cfg.n_layers_trunk = if (cfg.block_count >= 41) 40 else cfg.block_count;
        cfg.has_embedded_mtp = (cfg.block_count >= 41);
        cfg.hidden_size = self.getU32("qwen4exp.embedding_length", 2048);
        cfg.context_length = self.getU32("qwen4exp.context_length", 1048576);
        cfg.rms_norm_eps = self.getF32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);

        if (self.kv_map.get("tokenizer.ggml.tokens")) |tv| {
            switch (tv) {
                .array_str => |arr| cfg.vocab_size = @intCast(arr.len),
                else => {},
            }
        }
        cfg.vocab_size = self.getU32("qwen4exp.vocab_size", cfg.vocab_size);

        cfg.full_attention_interval = self.getU32("qwen4exp.full_attention_interval", 4);
        cfg.hc_count = self.getU32("qwen4exp.hyper_connection.count", self.getU32("qwen4exp.hc_count", self.getU32("qwen4exp.hyper_connections.count", 4)));
        cfg.hc_lowrank = self.getU32("qwen4exp.hyper_connection.low_rank", self.getU32("qwen4exp.hc_lowrank", self.getU32("qwen4exp.hyper_connections.lowrank", 256)));

        cfg.ssm_num_qk_heads = self.getU32("qwen4exp.ssm.group_count", 16);
        cfg.ssm_num_v_heads = self.getU32("qwen4exp.ssm.time_step_rank", 32);
        cfg.ssm_head_dim = self.getU32("qwen4exp.ssm.state_size", 128);
        cfg.ssm_conv_kernel = self.getU32("qwen4exp.ssm.conv_kernel", 4);

        cfg.n_head = self.getU32("qwen4exp.attention.head_count", 16);
        cfg.n_head_kv = self.getU32("qwen4exp.attention.head_count_kv", 2);
        cfg.head_dim = self.getU32("qwen4exp.attention.key_length", 256);
        cfg.rope_dim = self.getU32("qwen4exp.rope.dimension_count", 64);
        cfg.rope_theta = self.getF32("qwen4exp.rope.freq_base", 10_000_000.0);
        if (self.kv_map.get("qwen4exp.rope.dimension_sections")) |mv| {
            switch (mv) {
                .array_u32 => |arr| {
                    for (0..@min(3, arr.len)) |i| cfg.mrope_section[i] = arr[i];
                },
                .array_i32 => |arr| {
                    for (0..@min(3, arr.len)) |i| cfg.mrope_section[i] = @intCast(arr[i]);
                },
                else => {},
            }
        }
        cfg.qsa_idx_n_head = self.getU32("qwen4exp.attention.indexer.head_count", self.getU32("qwen4exp.qsa.indexer_head_count", 4));
        cfg.qsa_idx_head_dim = self.getU32("qwen4exp.attention.indexer.key_length", self.getU32("qwen4exp.qsa.indexer_head_dim", 128));
        cfg.qsa_compress_ratio = self.getU32("qwen4exp.qsa.compress_ratio", 4);
        cfg.qsa_budget = self.getU32("qwen4exp.attention.indexer.top_k", self.getU32("qwen4exp.qsa.budget", 2048));

        cfg.n_expert = self.getU32("qwen4exp.expert_count", 256);
        cfg.n_expert_used = self.getU32("qwen4exp.expert_used_count", 8);
        cfg.expert_ffn_dim = self.getU32("qwen4exp.expert_feed_forward_length", 512);
        cfg.shared_ffn_dim = self.getU32("qwen4exp.expert_shared_feed_forward_length", 512);
        cfg.norm_topk_prob = self.getBool("qwen4exp.expert_weights_norm", true);

        if (self.kv_map.get("qwen4exp.ple.layers")) |pv| {
            switch (pv) {
                .array_u32 => |arr| if (arr.len > 0) { cfg.ple_layer = arr[0]; },
                .array_i32 => |arr| if (arr.len > 0 and arr[0] >= 0) { cfg.ple_layer = @intCast(arr[0]); },
                else => {},
            }
        }
        cfg.ple_ngram_size = self.getU32("qwen4exp.ple.ngram_size", 3);
        cfg.ple_heads_per_ngram = self.getU32("qwen4exp.ple.heads_per_ngram", 8);
        cfg.ple_eos_token_id = self.getU32("qwen4exp.ple.eos_token_id", 248044);
        self.readU64Array("qwen4exp.ple.layer_multipliers", &cfg.ple_layer_multipliers);
        self.readU64Array("qwen4exp.ple.head_vocab_sizes", &cfg.ple_head_vocab_sizes);
        self.readU64Array("qwen4exp.ple.head_offsets", &cfg.ple_head_offsets);

        return cfg;
    }
};

pub const ShardPattern = struct {
    prefix: []const u8,
    shard_idx: usize,
    shard_total: usize,
};

/// Detect llama.cpp multi-shard GGUF filename pattern: `<prefix>-00001-of-00002.gguf`.
pub fn detectShardPattern(path: []const u8) ?ShardPattern {
    const suffix = ".gguf";
    if (!std.mem.endsWith(u8, path, suffix)) return null;
    const stem = path[0 .. path.len - suffix.len];
    // Expect "-XXXXX-of-YYYYY" (15 bytes)
    if (stem.len < 16) return null;
    const tail = stem[stem.len - 15 ..];
    if (tail[0] != '-' or !std.mem.eql(u8, tail[6..10], "-of-")) return null;
    const idx = std.fmt.parseInt(usize, tail[1..6], 10) catch return null;
    const total = std.fmt.parseInt(usize, tail[10..15], 10) catch return null;
    if (idx == 0 or total < 2 or idx > total) return null;
    return .{
        .prefix = stem[0 .. stem.len - 15],
        .shard_idx = idx,
        .shard_total = total,
    };
}

pub const TensorRef = struct {
    file: *const GgufFile,
    info: TensorInfo,

    pub fn data(self: TensorRef) []const u8 {
        return self.file.tensorData(self.info);
    }
};

/// Multi-shard GGUF bundle supporting:
///  - Auto-discovered split shards (`-00001-of-0000N.gguf`)
///  - Separate pageable host-mmap `--ple <path>` GGUF (never uploaded to GPU)
///  - Companion `--mtp <path>` GGUF (32 `blk.40.*` / `nextn.*` tensors, deduplicating `output.weight`)
pub const GgufBundle = struct {
    alloc: std.mem.Allocator,
    shards: std.ArrayList(GgufFile) = .empty,
    ple_file: ?GgufFile = null,
    mtp_file: ?GgufFile = null,

    pub fn open(
        alloc: std.mem.Allocator,
        main_path: [*:0]const u8,
        ple_path: ?[*:0]const u8,
        mtp_path: ?[*:0]const u8,
    ) !GgufBundle {
        var self = GgufBundle{ .alloc = alloc };
        errdefer self.close();

        const path_slice = std.mem.span(main_path);
        if (detectShardPattern(path_slice)) |pat| {
            var buf: [1024]u8 = undefined;
            for (1..pat.shard_total + 1) |i| {
                const shard_slice = try std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ pat.prefix, i, pat.shard_total });
                buf[shard_slice.len] = 0;
                const shard_path: [:0]const u8 = buf[0..shard_slice.len :0];
                const gf = GgufFile.open(alloc, shard_path) catch |err| {
                    if (i == pat.shard_idx) return err;
                    // Optional missing tail shard (e.g. user only downloaded shard 1 + separate --ple)
                    continue;
                };
                try self.shards.append(alloc, gf);
            }
            if (self.shards.items.len == 0) return error.FileOpenFailed;
        } else {
            const gf = try GgufFile.open(alloc, main_path);
            try self.shards.append(alloc, gf);
        }

        if (ple_path) |pp| {
            self.ple_file = try GgufFile.open(alloc, pp);
        }
        if (mtp_path) |mp| {
            self.mtp_file = try GgufFile.open(alloc, mp);
        }
        return self;
    }

    pub fn close(self: *GgufBundle) void {
        if (self.mtp_file) |*mf| mf.close();
        if (self.ple_file) |*pf| pf.close();
        for (self.shards.items) |*s| s.close();
        self.shards.deinit(self.alloc);
        self.mtp_file = null;
        self.ple_file = null;
    }

    pub fn primary(self: *const GgufBundle) *const GgufFile {
        return &self.shards.items[0];
    }

    /// Find tensor across main shards first, then companion MTP file (deduplicating output.weight).
    pub fn findTensor(self: *const GgufBundle, name: []const u8) ?TensorRef {
        for (self.shards.items) |*s| {
            if (s.tensor_map.get(name)) |idx| {
                return .{ .file = s, .info = s.tensors[idx] };
            }
        }
        if (self.mtp_file) |*mf| {
            // Never shadow main backbone output.weight with duplicate from companion MTP GGUF
            if (!std.mem.eql(u8, name, "output.weight")) {
                if (mf.tensor_map.get(name)) |idx| {
                    return .{ .file = mf, .info = mf.tensors[idx] };
                }
            }
        }
        return null;
    }

    /// Find PLE embedding table in --ple file first, then main shards (e.g., Shard 2).
    pub fn findPleTensor(self: *const GgufBundle, name: []const u8) ?TensorRef {
        if (self.ple_file) |*pf| {
            if (pf.tensor_map.get(name)) |idx| {
                return .{ .file = pf, .info = pf.tensors[idx] };
            }
        }
        for (self.shards.items) |*s| {
            if (s.tensor_map.get(name)) |idx| {
                return .{ .file = s, .info = s.tensors[idx] };
            }
        }
        return null;
    }

    pub fn hasMtp(self: *const GgufBundle) bool {
        return self.findTensor("blk.40.attn_q.weight") != null or
            self.findTensor("blk.40.nextn.eh_proj.weight") != null or
            self.findTensor("nextn.eh_proj.weight") != null;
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
                .UINT64 => {
                    const arr = try allocator.alloc(u64, len);
                    for (0..len) |i| arr[i] = readInt(u64, data, pos);
                    return .{ .array_u64 = arr };
                },
                .INT64 => {
                    const arr = try allocator.alloc(i64, len);
                    for (0..len) |i| arr[i] = readInt(i64, data, pos);
                    return .{ .array_i64 = arr };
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

test "detectShardPattern and Qwen4Config layer schedule" {
    const p1 = detectShardPattern("models/Qwen4-35B-A3B-IQ2_XS-00001-of-00002.gguf").?;
    try std.testing.expectEqualStrings("models/Qwen4-35B-A3B-IQ2_XS", p1.prefix);
    try std.testing.expectEqual(@as(usize, 1), p1.shard_idx);
    try std.testing.expectEqual(@as(usize, 2), p1.shard_total);

    try std.testing.expect(detectShardPattern("models/Inkling-2-Mini.gguf") == null);

    const cfg = Qwen4Config{};
    var n_gdn: usize = 0;
    var n_qsa: usize = 0;
    for (0..40) |l| {
        if (cfg.isQsaLayer(@intCast(l))) n_qsa += 1;
        if (cfg.isGdnLayer(@intCast(l))) n_gdn += 1;
    }
    try std.testing.expectEqual(@as(usize, 30), n_gdn);
    try std.testing.expectEqual(@as(usize, 10), n_qsa);
    try std.testing.expect(cfg.isQsaLayer(3));
    try std.testing.expect(cfg.isQsaLayer(39));
    try std.testing.expect(cfg.isQsaLayer(40)); // MTP blk.40 is dense QSA
    try std.testing.expect(!cfg.isGdnLayer(40));
}
