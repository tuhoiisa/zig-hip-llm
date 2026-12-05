const std = @import("std");
const builtin = @import("builtin");

extern "kernel32" fn GetModuleFileNameA(hModule: ?*anyopaque, lpFilename: [*]u8, nSize: u32) callconv(.winapi) u32;
extern "kernel32" fn SetCurrentDirectoryA(lpPathName: [*:0]const u8) callconv(.winapi) std.os.windows.BOOL;

fn ensureRepoRootCwd(io: std.Io, alloc: std.mem.Allocator) void {
    if (std.Io.Dir.cwd().statFile(io, "src/server.zig", .{})) |_| {
        return;
    } else |_| {}

    if (builtin.os.tag == .windows) {
        var exe_buf: [4096]u8 = undefined;
        const n = GetModuleFileNameA(null, &exe_buf, exe_buf.len);
        if (n == 0 or n >= exe_buf.len) return;
        const exe_path = exe_buf[0..n];
        // Walk up up to 3 parent directories looking for src\server.zig
        var dir: []const u8 = exe_path;
        for (0..3) |_| {
            const sep = std.mem.lastIndexOfAny(u8, dir, "\\/") orelse break;
            dir = dir[0..sep];
            const probe = std.fmt.allocPrint(alloc, "{s}\\src\\server.zig", .{dir}) catch continue;
            if (std.Io.Dir.cwd().statFile(io, probe, .{})) |_| {
                exe_buf[dir.len] = 0;
                _ = SetCurrentDirectoryA(@ptrCast(exe_buf[0..dir.len :0].ptr));
                return;
            } else |_| {}
        }
    }
}

const MAX_LOG_LINES = 400;
const MAX_REQ_HISTORY = 20;

const BuildFreshness = enum {
    up_to_date,
    outdated,
    missing,

    fn asStr(self: BuildFreshness) []const u8 {
        return switch (self) {
            .up_to_date => "up_to_date",
            .outdated => "outdated",
            .missing => "missing",
        };
    }
};

const ServerStatus = enum {
    stopped,
    building,
    starting,
    running,

    fn asStr(self: ServerStatus) []const u8 {
        return switch (self) {
            .stopped => "stopped",
            .building => "building",
            .starting => "starting",
            .running => "running",
        };
    }
};

const ReqRecord = struct {
    prompt_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    prefill_tokens: u64 = 0,
    prefill_ms: f64 = 0,
    prefill_tps: f64 = 0,
    gen_tokens: u64 = 0,
    gen_ms: f64 = 0,
    decode_tps: f64 = 0,
    temp: f64 = 0,
    spec_acc: u64 = 0,
    spec_total: u64 = 0,
    spec_pct: f64 = 0,
};

const LauncherState = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    base_env: std.process.Environ.Map,
    mutex: std.Io.Mutex = .init,

    status: ServerStatus = .stopped,
    child: ?std.process.Child = null,
    build_in_progress: bool = false,

    // Parsed live metrics
    vram_mib: u64 = 0,
    load_ms: u64 = 0,
    active_ctx: u64 = 131072,
    active_spec: [32]u8 = @splat(0),
    active_spec_len: usize = 0,

    last_prefill_tps: f64 = 0,
    last_decode_tps: f64 = 0,
    last_spec_pct: f64 = 0,
    last_cache_hit: u64 = 0,
    last_prompt_tokens: u64 = 0,

    // Request history ring (newest at end)
    req_history: [MAX_REQ_HISTORY]ReqRecord = @splat(.{}),
    req_count: usize = 0,

    // Log ring buffer (fixed static storage, zero heap leaks)
    log_lines: [MAX_LOG_LINES][512]u8 = undefined,
    log_lens: [MAX_LOG_LINES]u16 = @splat(0),
    log_head: usize = 0,
    log_count: usize = 0,
    op_mutex: std.Io.Mutex = .init,
};

fn appendLog(state: *LauncherState, line_raw: []const u8) void {
    const trimmed = std.mem.trimEnd(u8, line_raw, "\r\n");
    if (trimmed.len == 0) return;

    state.mutex.lockUncancelable(state.io);
    defer state.mutex.unlock(state.io);

    const idx = (state.log_head + state.log_count) % MAX_LOG_LINES;
    if (state.log_count == MAX_LOG_LINES) {
        state.log_head = (state.log_head + 1) % MAX_LOG_LINES;
    } else {
        state.log_count += 1;
    }
    const copy_len = @min(trimmed.len, 512);
    @memcpy(state.log_lines[idx][0..copy_len], trimmed[0..copy_len]);
    state.log_lens[idx] = @intCast(copy_len);

    parseLogLineLocked(state, trimmed);
}

fn parseBetween(haystack: []const u8, prefix: []const u8, suffix: []const u8) ?[]const u8 {
    const start_idx = std.mem.indexOf(u8, haystack, prefix) orelse return null;
    const val_start = start_idx + prefix.len;
    const rest = haystack[val_start..];
    if (suffix.len == 0) return rest;
    const end_rel = std.mem.indexOf(u8, rest, suffix) orelse return null;
    return rest[0..end_rel];
}

fn parseLogLineLocked(state: *LauncherState, line: []const u8) void {
    // Startup line: Loaded Inkling-2-Mini in 5942 ms | VRAM: 14298 MiB | ctx=131072 | spec=auto (n_max=4)
    if (std.mem.indexOf(u8, line, "Loaded ") != null and std.mem.indexOf(u8, line, "VRAM:") != null) {
        if (parseBetween(line, " in ", " ms")) |s| {
            state.load_ms = std.fmt.parseInt(u64, std.mem.trim(u8, s, " "), 10) catch state.load_ms;
        }
        if (parseBetween(line, "VRAM: ", " MiB")) |s| {
            state.vram_mib = std.fmt.parseInt(u64, std.mem.trim(u8, s, " "), 10) catch state.vram_mib;
        }
        if (parseBetween(line, "ctx=", " |")) |s| {
            state.active_ctx = std.fmt.parseInt(u64, std.mem.trim(u8, s, " "), 10) catch state.active_ctx;
        }
        if (parseBetween(line, "spec=", "")) |s| {
            const n = @min(s.len, state.active_spec.len);
            @memcpy(state.active_spec[0..n], s[0..n]);
            state.active_spec_len = n;
        }
        return;
    }

    if (std.mem.indexOf(u8, line, "OpenAI-compatible server listening") != null) {
        if (state.status == .starting) state.status = .running;
        return;
    }

    // Per-request line:
    // [req] prompt=5750 (cached=0, prefill=5750 in 5693.2 ms = 1010.0 tok/s) | gen=64 in 2081.3 ms = 30.7 tok/s | temp=0.00 | spec_acc=29/56 (51.8%)
    if (std.mem.startsWith(u8, line, "[req] ")) {
        var rec = ReqRecord{};
        if (parseBetween(line, "prompt=", " ")) |s| rec.prompt_tokens = std.fmt.parseInt(u64, s, 10) catch 0;
        if (parseBetween(line, "cached=", ",")) |s| rec.cached_tokens = std.fmt.parseInt(u64, s, 10) catch 0;
        if (parseBetween(line, "prefill=", " in ")) |s| rec.prefill_tokens = std.fmt.parseInt(u64, s, 10) catch 0;
        if (parseBetween(line, " in ", " ms = ")) |s| rec.prefill_ms = std.fmt.parseFloat(f64, s) catch 0;
        if (parseBetween(line, " ms = ", " tok/s)")) |s| rec.prefill_tps = std.fmt.parseFloat(f64, s) catch 0;

        if (std.mem.indexOf(u8, line, "| gen=")) |gen_pos| {
            const gen_sub = line[gen_pos..];
            if (parseBetween(gen_sub, "gen=", " in ")) |s| rec.gen_tokens = std.fmt.parseInt(u64, s, 10) catch 0;
            if (parseBetween(gen_sub, " in ", " ms = ")) |s| rec.gen_ms = std.fmt.parseFloat(f64, s) catch 0;
            if (parseBetween(gen_sub, " ms = ", " tok/s")) |s| rec.decode_tps = std.fmt.parseFloat(f64, s) catch 0;
        }
        if (parseBetween(line, "temp=", " |")) |s| rec.temp = std.fmt.parseFloat(f64, s) catch 0;
        if (parseBetween(line, "spec_acc=", "/")) |s| rec.spec_acc = std.fmt.parseInt(u64, s, 10) catch 0;
        if (std.mem.indexOf(u8, line, "spec_acc=")) |sp_pos| {
            const sp_sub = line[sp_pos..];
            if (parseBetween(sp_sub, "/", " (")) |s| rec.spec_total = std.fmt.parseInt(u64, s, 10) catch 0;
            if (parseBetween(sp_sub, "(", "%)")) |s| rec.spec_pct = std.fmt.parseFloat(f64, s) catch 0;
        }

        state.last_prefill_tps = rec.prefill_tps;
        state.last_decode_tps = rec.decode_tps;
        state.last_spec_pct = rec.spec_pct;
        state.last_cache_hit = rec.cached_tokens;
        state.last_prompt_tokens = rec.prompt_tokens;

        if (state.req_count < MAX_REQ_HISTORY) {
            state.req_history[state.req_count] = rec;
            state.req_count += 1;
        } else {
            std.mem.copyForwards(ReqRecord, state.req_history[0 .. MAX_REQ_HISTORY - 1], state.req_history[1..]);
            state.req_history[MAX_REQ_HISTORY - 1] = rec;
        }
    }
}

const KernelTarget = struct {
    src: []const u8,
    obj: []const u8,
    hsaco: []const u8,
    wave_flag: []const u8,
};

const kernel_targets = [_]KernelTarget{
    .{ .src = "kernels/inkling_decode.c", .obj = "kernels/inkling_decode.o", .hsaco = "kernels/inkling_decode.hsaco", .wave_flag = "-mwavefrontsize64" },
    .{ .src = "kernels/inkling_prefill.c", .obj = "kernels/inkling_prefill.o", .hsaco = "kernels/inkling_prefill.hsaco", .wave_flag = "-mno-wavefrontsize64" },
    .{ .src = "kernels/dflash2.c", .obj = "kernels/dflash2.o", .hsaco = "kernels/dflash2.hsaco", .wave_flag = "-mwavefrontsize64" },
    .{ .src = "kernels/qwen4_decode.c", .obj = "kernels/qwen4_decode.o", .hsaco = "kernels/qwen4_decode.hsaco", .wave_flag = "-mwavefrontsize64" },
    .{ .src = "kernels/qwen4_prefill.c", .obj = "kernels/qwen4_prefill.o", .hsaco = "kernels/qwen4_prefill.hsaco", .wave_flag = "-mno-wavefrontsize64" },
};

fn isKernelStale(io: std.Io, kt: KernelTarget) bool {
    const cwd = std.Io.Dir.cwd();
    const h_stat = cwd.statFile(io, kt.hsaco, .{}) catch return true;
    const c_stat = cwd.statFile(io, kt.src, .{}) catch return false;
    return c_stat.mtime.toNanoseconds() > h_stat.mtime.toNanoseconds();
}

const server_bin = if (builtin.os.tag == .windows) "zig-out/server.exe" else "zig-out/server-linux";
const server_emit = if (builtin.os.tag == .windows) "-femit-bin=zig-out/server.exe" else "-femit-bin=zig-out/server-linux";

fn checkBuildFreshness(state: *LauncherState) BuildFreshness {
    const cwd = std.Io.Dir.cwd();
    const exe_stat = cwd.statFile(state.io, server_bin, .{}) catch return .missing;
    const exe_ns = exe_stat.mtime.toNanoseconds();

    for (kernel_targets) |kt| {
        if (isKernelStale(state.io, kt)) return .outdated;
    }

    var src_dir = cwd.openDir(state.io, "src", .{ .iterate = true }) catch return .up_to_date;
    defer src_dir.close(state.io);

    var it = src_dir.iterate();
    while (it.next(state.io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zig")) continue;
        const f_stat = src_dir.statFile(state.io, entry.name, .{}) catch continue;
        if (f_stat.mtime.toNanoseconds() > exe_ns) {
            return .outdated;
        }
    }
    return .up_to_date;
}

fn pipeReaderThread(state: *LauncherState, file: std.Io.File) void {
    var line_buf: [4096]u8 = undefined;
    var line_len: usize = 0;

    while (true) {
        var chunk: [512]u8 = undefined;
        var bufs = [_][]u8{&chunk};
        const n = file.readStreaming(state.io, &bufs) catch break;
        if (n == 0) break;
        for (chunk[0..n]) |b| {
            if (b == '\n') {
                appendLog(state, line_buf[0..line_len]);
                line_len = 0;
            } else if (line_len < line_buf.len) {
                line_buf[line_len] = b;
                line_len += 1;
            }
        }
    }
    if (line_len > 0) {
        appendLog(state, line_buf[0..line_len]);
    }
}

fn resolveZigExe(state: *LauncherState) []const u8 {
    // Check if WinGet zig link exists as fallback, otherwise "zig"
    if (builtin.os.tag == .windows) {
        if (state.base_env.get("LOCALAPPDATA")) |local_app| {
            const candidate = std.fmt.allocPrint(state.alloc, "{s}\\Microsoft\\WinGet\\Links\\zig.exe", .{local_app}) catch return "zig";
            if (std.Io.Dir.cwd().statFile(state.io, candidate, .{})) |_| {
                return candidate;
            } else |_| {}
        }
    }
    return "zig";
}

fn runCmdSync(state: *LauncherState, argv: []const []const u8) bool {
    var child = std.process.spawn(state.io, .{
        .argv = argv,
        .environ_map = &state.base_env,
        .stdout = .pipe,
        .stderr = .pipe,
        .create_no_window = true,
    }) catch |err| {
        var msg_buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&msg_buf, "[launcher] Spawn failed: {}", .{err}) catch "[launcher] Spawn failed";
        appendLog(state, msg);
        return false;
    };
    var t_out: ?std.Thread = null;
    var t_err: ?std.Thread = null;
    if (child.stdout) |f| t_out = std.Thread.spawn(.{}, pipeReaderThread, .{ state, f }) catch null;
    if (child.stderr) |f| t_err = std.Thread.spawn(.{}, pipeReaderThread, .{ state, f }) catch null;
    const term = child.wait(state.io) catch return false;
    if (t_out) |t| t.join();
    if (t_err) |t| t.join();
    return term.success();
}

fn runBuildSyncLocked(state: *LauncherState) bool {
    state.mutex.lockUncancelable(state.io);
    const prev_status = state.status;
    state.build_in_progress = true;
    if (state.status == .stopped) state.status = .building;
    state.mutex.unlock(state.io);

    const zig_exe = resolveZigExe(state);
    var kernels_ok = true;
    for (kernel_targets) |kt| {
        if (isKernelStale(state.io, kt)) {
            var msg_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&msg_buf, "[launcher] Rebuilding {s}...", .{kt.hsaco}) catch "[launcher] Rebuilding hsaco...";
            appendLog(state, msg);
            const clang_argv = [_][]const u8{ zig_exe, "clang", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1200", kt.wave_flag, "-O3", "-c", kt.src, "-o", kt.obj };
            const lld_argv = [_][]const u8{ zig_exe, "ld.lld", "-shared", kt.obj, "-o", kt.hsaco };
            if (!runCmdSync(state, &clang_argv) or !runCmdSync(state, &lld_argv)) {
                kernels_ok = false;
                break;
            }
        }
    }

    var ok = kernels_ok;
    if (ok) {
        appendLog(state, "[launcher] Building server binary (-O ReleaseFast)...");
        std.Io.Dir.cwd().createDir(state.io, "zig-out", .default_dir) catch {};
        if (builtin.os.tag == .windows) {
            const argv = [_][]const u8{ zig_exe, "build-exe", "-O", "ReleaseFast", "src/server.zig", server_emit };
            ok = runCmdSync(state, &argv);
        } else {
            const argv = [_][]const u8{ zig_exe, "build-exe", "-O", "ReleaseFast", "-lc", "src/server.zig", server_emit };
            ok = runCmdSync(state, &argv);
        }
    }

    appendLog(state, if (ok) "[launcher] Build succeeded." else "[launcher] Build failed!");

    state.mutex.lockUncancelable(state.io);
    state.build_in_progress = false;
    if (state.status == .building) state.status = prev_status;
    state.mutex.unlock(state.io);
    return ok;
}

fn runBuildSync(state: *LauncherState) bool {
    state.op_mutex.lockUncancelable(state.io);
    defer state.op_mutex.unlock(state.io);
    return runBuildSyncLocked(state);
}

fn stopServerLocked(state: *LauncherState) void {
    state.mutex.lockUncancelable(state.io);
    var child_opt = state.child;
    state.child = null;
    state.mutex.unlock(state.io);

    if (child_opt) |*c| {
        appendLog(state, "[launcher] Stopping server.exe...");
        c.kill(state.io);
    }

    state.mutex.lockUncancelable(state.io);
    state.status = .stopped;
    state.mutex.unlock(state.io);
}

fn stopServer(state: *LauncherState) void {
    state.op_mutex.lockUncancelable(state.io);
    defer state.op_mutex.unlock(state.io);
    stopServerLocked(state);
}

fn childWaiterThread(state: *LauncherState, child_val: std.process.Child) void {
    var child = child_val;
    _ = child.wait(state.io) catch {};
    state.mutex.lockUncancelable(state.io);
    if (state.child != null) {
        state.child = null;
        state.status = .stopped;
    }
    state.mutex.unlock(state.io);
    appendLog(state, "[launcher] server.exe exited.");
}

const StartConfig = struct {
    mode_buf: [16]u8 = undefined,
    mode_len: usize = 0,
    ctx_buf: [16]u8 = undefined,
    ctx_len: usize = 0,
    port_buf: [16]u8 = undefined,
    port_len: usize = 0,
    model_buf: [256]u8 = undefined,
    model_len: usize = 0,
    ple_buf: [256]u8 = undefined,
    ple_len: usize = 0,
    mtp_buf: [256]u8 = undefined,
    mtp_len: usize = 0,
    mtp_depth_buf: [8]u8 = undefined,
    mtp_depth_len: usize = 0,
    kv_kvarn: bool = false,
    fp8_prefill: bool = false,
    auto_build: bool = true,

    fn setStr(buf: []u8, len_out: *usize, s: []const u8) void {
        const n = @min(s.len, buf.len);
        @memcpy(buf[0..n], s[0..n]);
        len_out.* = n;
    }
    fn mode(self: *const StartConfig) []const u8 {
        return if (self.mode_len > 0) self.mode_buf[0..self.mode_len] else "auto";
    }
    fn ctx(self: *const StartConfig) []const u8 {
        return if (self.ctx_len > 0) self.ctx_buf[0..self.ctx_len] else "131072";
    }
    fn port(self: *const StartConfig) []const u8 {
        return if (self.port_len > 0) self.port_buf[0..self.port_len] else "8080";
    }
};

fn startServer(state: *LauncherState, cfg: StartConfig) void {
    state.op_mutex.lockUncancelable(state.io);
    defer state.op_mutex.unlock(state.io);

    stopServerLocked(state);

    if (cfg.auto_build and checkBuildFreshness(state) != .up_to_date) {
        if (!runBuildSyncLocked(state)) return;
    } else if (checkBuildFreshness(state) == .missing) {
        if (!runBuildSyncLocked(state)) return;
    }

    var arena = std.heap.ArenaAllocator.init(state.alloc);
    defer arena.deinit();
    const alloc = arena.allocator();

    var argv_list: std.ArrayList([]const u8) = .empty;
    argv_list.append(alloc, server_bin) catch return;
    argv_list.append(alloc, "--host") catch return;
    argv_list.append(alloc, "127.0.0.1") catch return;
    argv_list.append(alloc, "--port") catch return;
    argv_list.append(alloc, cfg.port()) catch return;
    argv_list.append(alloc, "--ctx") catch return;
    argv_list.append(alloc, cfg.ctx()) catch return;

    if (std.mem.eql(u8, cfg.mode(), "off")) {
        argv_list.append(alloc, "--no-draft") catch return;
    } else {
        argv_list.append(alloc, "--spec-mode") catch return;
        argv_list.append(alloc, cfg.mode()) catch return;
    }
    if (cfg.fp8_prefill) {
        argv_list.append(alloc, "--fp8-prefill") catch return;
    }
    if (cfg.model_len > 0) {
        argv_list.append(alloc, "--model") catch return;
        argv_list.append(alloc, cfg.model_buf[0..cfg.model_len]) catch return;
    }
    if (cfg.ple_len > 0) {
        argv_list.append(alloc, "--ple") catch return;
        argv_list.append(alloc, cfg.ple_buf[0..cfg.ple_len]) catch return;
    }
    if (cfg.mtp_len > 0) {
        argv_list.append(alloc, "--mtp") catch return;
        argv_list.append(alloc, cfg.mtp_buf[0..cfg.mtp_len]) catch return;
    }
    if (cfg.mtp_depth_len > 0) {
        argv_list.append(alloc, "--mtp-depth") catch return;
        argv_list.append(alloc, cfg.mtp_depth_buf[0..cfg.mtp_depth_len]) catch return;
    }
    if (cfg.kv_kvarn) {
        argv_list.append(alloc, "--kv-kvarn") catch return;
    }

    var env_map = state.base_env.clone(alloc) catch return;
    defer env_map.deinit();
    env_map.put("HIP_VISIBLE_DEVICES", "0") catch return;

    state.mutex.lockUncancelable(state.io);
    state.status = .starting;
    state.mutex.unlock(state.io);

    appendLog(state, "[launcher] Starting zig-out/server.exe (HIP_VISIBLE_DEVICES=0)...");

    const child = std.process.spawn(state.io, .{
        .argv = argv_list.items,
        .environ_map = &env_map,
        .stdout = .pipe,
        .stderr = .pipe,
        .create_no_window = true,
    }) catch |err| {
        var msg_buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&msg_buf, "[launcher] Failed to spawn server.exe: {}", .{err}) catch "[launcher] Spawn failed";
        appendLog(state, msg);
        state.mutex.lockUncancelable(state.io);
        state.status = .stopped;
        state.mutex.unlock(state.io);
        return;
    };

    state.mutex.lockUncancelable(state.io);
    state.child = child;
    state.mutex.unlock(state.io);

    if (child.stdout) |f| {
        if (std.Thread.spawn(.{}, pipeReaderThread, .{ state, f })) |t| t.detach() else |_| {}
    }
    if (child.stderr) |f| {
        if (std.Thread.spawn(.{}, pipeReaderThread, .{ state, f })) |t| t.detach() else |_| {}
    }
    if (std.Thread.spawn(.{}, childWaiterThread, .{ state, child })) |t| t.detach() else |_| {}
}

const BufWriter = struct {
    list: *std.ArrayList(u8),
    alloc: std.mem.Allocator,

    fn writeAll(self: *BufWriter, bytes: []const u8) !void {
        try self.list.appendSlice(self.alloc, bytes);
    }

    fn writeByte(self: *BufWriter, b: u8) !void {
        try self.list.append(self.alloc, b);
    }

    fn print(self: *BufWriter, comptime fmt: []const u8, args: anytype) !void {
        const s = try std.fmt.allocPrint(self.alloc, fmt, args);
        try self.list.appendSlice(self.alloc, s);
    }
};

fn writeJsonString(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

const json_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
    .{ .name = "cache-control", .value = "no-store" },
};

const html_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "text/html; charset=utf-8" },
};

fn handleApiStatus(state: *LauncherState, req: *std.http.Server.Request) !void {
    var arena = std.heap.ArenaAllocator.init(state.alloc);
    defer arena.deinit();
    const alloc = arena.allocator();

    const freshness = checkBuildFreshness(state);

    state.mutex.lockUncancelable(state.io);
    var buf: std.ArrayList(u8) = .empty;
    var w = BufWriter{ .list = &buf, .alloc = alloc };

    try w.print(
        "{{\"status\":\"{s}\",\"freshness\":\"{s}\",\"building\":{},\"vram_mib\":{d},\"load_ms\":{d},\"ctx\":{d},\"spec\":\"{s}\",\"last_prefill_tps\":{d:.2},\"last_decode_tps\":{d:.2},\"last_spec_pct\":{d:.1},\"last_cache_hit\":{d},\"last_prompt_tokens\":{d},\"history\":[",
        .{
            state.status.asStr(),
            freshness.asStr(),
            state.build_in_progress,
            state.vram_mib,
            state.load_ms,
            state.active_ctx,
            state.active_spec[0..state.active_spec_len],
            state.last_prefill_tps,
            state.last_decode_tps,
            state.last_spec_pct,
            state.last_cache_hit,
            state.last_prompt_tokens,
        },
    );

    for (0..state.req_count) |i| {
        const r = state.req_history[i];
        if (i > 0) try w.writeByte(',');
        try w.print(
            "{{\"prompt\":{d},\"cached\":{d},\"prefill_tps\":{d:.1},\"gen\":{d},\"decode_tps\":{d:.1},\"temp\":{d:.2},\"spec_acc\":{d},\"spec_total\":{d},\"spec_pct\":{d:.1}}}",
            .{ r.prompt_tokens, r.cached_tokens, r.prefill_tps, r.gen_tokens, r.decode_tps, r.temp, r.spec_acc, r.spec_total, r.spec_pct },
        );
    }
    try w.writeAll("],\"logs\":[");

    for (0..state.log_count) |i| {
        const idx = (state.log_head + i) % MAX_LOG_LINES;
        if (i > 0) try w.writeByte(',');
        try writeJsonString(&w, state.log_lines[idx][0..state.log_lens[idx]]);
    }
    try w.writeAll("]}");
    state.mutex.unlock(state.io);

    try req.respond(buf.items, .{ .status = .ok, .extra_headers = &json_headers });
}

fn parseStartConfig(alloc: std.mem.Allocator, body: []const u8) StartConfig {
    var cfg = StartConfig{};
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch return cfg;
    if (parsed.value != .object) return cfg;
    const obj = parsed.value.object;
    if (obj.get("mode")) |v| if (v == .string) StartConfig.setStr(&cfg.mode_buf, &cfg.mode_len, v.string);
    if (obj.get("ctx")) |v| if (v == .string) StartConfig.setStr(&cfg.ctx_buf, &cfg.ctx_len, v.string);
    if (obj.get("port")) |v| if (v == .string) StartConfig.setStr(&cfg.port_buf, &cfg.port_len, v.string);
    if (obj.get("fp8_prefill")) |v| if (v == .bool) {
        cfg.fp8_prefill = v.bool;
    };
    if (obj.get("auto_build")) |v| if (v == .bool) {
        cfg.auto_build = v.bool;
    };
    return cfg;
}

fn handleConnection(state: *LauncherState, stream: std.Io.net.Stream) void {
    defer stream.close(state.io);
    var read_buf: [8192]u8 = undefined;
    var write_buf: [16384]u8 = undefined;
    var net_reader = stream.reader(state.io, &read_buf);
    var net_writer = stream.writer(state.io, &write_buf);
    var http_srv = std.http.Server.init(&net_reader.interface, &net_writer.interface);

    while (true) {
        var req = http_srv.receiveHead() catch return;
        const target = req.head.target;
        const method = req.head.method;

        if (method == .GET and std.mem.eql(u8, target, "/")) {
            req.respond(dashboard_html, .{ .status = .ok, .extra_headers = &html_headers }) catch return;
            continue;
        }
        if (method == .GET and std.mem.eql(u8, target, "/api/status")) {
            handleApiStatus(state, &req) catch return;
            continue;
        }
        if (method == .POST and std.mem.eql(u8, target, "/api/build")) {
            if (std.Thread.spawn(.{}, struct {
                fn run(s: *LauncherState) void {
                    _ = runBuildSync(s);
                }
            }.run, .{state})) |t| t.detach() else |_| {}
            req.respond("{\"ok\":true}", .{ .status = .ok, .extra_headers = &json_headers }) catch return;
            continue;
        }
        if (method == .POST and (std.mem.eql(u8, target, "/api/start") or std.mem.eql(u8, target, "/api/restart"))) {
            var arena = std.heap.ArenaAllocator.init(state.alloc);
            defer arena.deinit();
            var bbuf: [2048]u8 = undefined;
            const br = req.readerExpectContinue(&bbuf) catch return;
            const body = br.allocRemaining(arena.allocator(), .limited(64 * 1024)) catch "";
            const cfg = parseStartConfig(arena.allocator(), body);
            if (std.Thread.spawn(.{}, struct {
                fn run(s: *LauncherState, c: StartConfig) void {
                    startServer(s, c);
                }
            }.run, .{ state, cfg })) |t| t.detach() else |_| {}
            req.respond("{\"ok\":true}", .{ .status = .ok, .extra_headers = &json_headers }) catch return;
            continue;
        }
        if (method == .POST and std.mem.eql(u8, target, "/api/stop")) {
            stopServer(state);
            req.respond("{\"ok\":true}", .{ .status = .ok, .extra_headers = &json_headers }) catch return;
            continue;
        }

        req.respond("{\"error\":\"not found\"}", .{ .status = .not_found, .extra_headers = &json_headers }) catch return;
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.page_allocator;
    const io = init.io;
    ensureRepoRootCwd(io, alloc);

    var open_browser = true;
    var port: u16 = 8081;
    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--no-browser")) {
            open_browser = false;
        } else if (std.mem.eql(u8, arg, "--port")) {
            if (args_it.next()) |v| port = try std.fmt.parseInt(u16, v, 10);
        }
    }

    const base_env = try init.minimal.environ.createMap(alloc);
    var state = LauncherState{
        .alloc = alloc,
        .io = io,
        .base_env = base_env,
    };
    defer stopServer(&state);

    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    var tcp_server = try addr.listen(io, .{ .reuse_address = true });
    defer tcp_server.deinit(io);

    std.debug.print("zig-hip-llm Launcher listening on http://127.0.0.1:{d}\n", .{port});

    if (open_browser and builtin.os.tag == .windows) {
        const url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}", .{port});
        if (std.process.spawn(io, .{
            .argv = &.{ "cmd", "/c", "start", url },
            .create_no_window = true,
        })) |_| {} else |_| {}
    }

    while (true) {
        const stream = tcp_server.accept(io) catch continue;
        const t = std.Thread.spawn(.{}, handleConnection, .{ &state, stream }) catch {
            handleConnection(&state, stream);
            continue;
        };
        t.detach();
    }
}

const dashboard_html =
    \\<!DOCTYPE html>
    \\<html lang="en">
    \\<head>
    \\<meta charset="utf-8">
    \\<title>zig-hip-llm Control Panel</title>
    \\<style>
    \\  :root { --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3; --dim: #8b949e; --accent: #58a6ff; --green: #3fb950; --yellow: #d29922; --red: #f85149; }
    \\  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; }
    \\  body { margin: 0; padding: 24px; background: var(--bg); color: var(--text); }
    \\  .wrap { max-width: 1180px; margin: 0 auto; display: grid; gap: 16px; }
    \\  .header { display: flex; justify-content: space-between; align-items: center; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; }
    \\  .title { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 12px; }
    \\  .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; font-weight: 600; border: 1px solid var(--border); }
    \\  .b-ok { color: var(--green); border-color: var(--green); }
    \\  .b-warn { color: var(--yellow); border-color: var(--yellow); }
    \\  .b-err { color: var(--red); border-color: var(--red); }
    \\  .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 20px; }
    \\  label { font-size: 12px; color: var(--dim); display: flex; flex-direction: column; gap: 4px; }
    \\  select, input[type="text"] { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }
    \\  .chk { flex-direction: row; align-items: center; gap: 6px; font-size: 13px; color: var(--text); cursor: pointer; }
    \\  .btns { margin-left: auto; display: flex; gap: 8px; }
    \\  button { border: 1px solid var(--border); background: #21262d; color: var(--text); padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }
    \\  button:hover { border-color: var(--accent); }
    \\  .btn-primary { background: #238636; border-color: #2ea043; }
    \\  .btn-danger { background: #da3633; border-color: #f85149; }
    \\  .grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; }
    \\  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    \\  .k { font-size: 11px; color: var(--dim); text-transform: uppercase; }
    \\  .v { font-size: 22px; font-weight: 700; margin-top: 6px; color: var(--accent); }
    \\  .panels { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    \\  table { width: 100%; border-collapse: collapse; font-size: 12px; }
    \\  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
    \\  th { color: var(--dim); font-weight: 600; }
    \\  .logbox { background: #010409; border: 1px solid var(--border); border-radius: 8px; padding: 12px; height: 320px; overflow-y: auto; font-size: 12px; line-height: 1.45; white-space: pre-wrap; }
    \\</style>
    \\</head>
    \\<body>
    \\<div class="wrap">
    \\  <div class="header">
    \\    <div class="title">
    \\      <span>zig-hip-llm Launcher</span>
    \\      <span id="statusBadge" class="badge b-err">stopped</span>
    \\      <span id="buildBadge" class="badge b-ok">up_to_date</span>
    \\    </div>
    \\    <div style="font-size:12px;color:var(--dim)">API: http://127.0.0.1:<span id="apiPort">8080</span>/v1</div>
    \\  </div>
    \\
    \\  <div class="controls">
    \\    <label>Mode
    \\      <select id="mode">
    \\        <option value="auto" selected>DFlash2 Auto</option>
    \\        <option value="dflash2">Force DFlash2</option>
    \\        <option value="off">Plain c1 (--no-draft)</option>
    \\      </select>
    \\    </label>
    \\    <label>Context (--ctx)
    \\      <select id="ctx">
    \\        <option value="131072" selected>131072 (128K)</option>
    \\        <option value="262144">262144 (256K)</option>
    \\        <option value="65536">65536 (64K)</option>
    \\      </select>
    \\    </label>
    \\    <label>Port
    \\      <input id="port" type="text" value="8080" style="width:76px">
    \\    </label>
    \\    <label class="chk"><input id="fp8" type="checkbox"> --fp8-prefill</label>
    \\    <label class="chk"><input id="autobuild" type="checkbox" checked> Auto-build if outdated</label>
    \\    <div class="btns">
    \\      <button onclick="doBuild()">Rebuild</button>
    \\      <button class="btn-primary" onclick="doAction('start')">Start</button>
    \\      <button onclick="doAction('restart')">Restart</button>
    \\      <button class="btn-danger" onclick="doStop()">Stop</button>
    \\    </div>
    \\  </div>
    \\
    \\  <div class="grid">
    \\    <div class="card"><div class="k">Server</div><div class="v" id="mStatus">stopped</div></div>
    \\    <div class="card"><div class="k">VRAM</div><div class="v" id="mVram">0 MiB</div></div>
    \\    <div class="card"><div class="k">Last Prefill</div><div class="v" id="mPrefill">0.0 tok/s</div></div>
    \\    <div class="card"><div class="k">Last Decode</div><div class="v" id="mDecode">0.0 tok/s</div></div>
    \\    <div class="card"><div class="k">Spec Accept</div><div class="v" id="mSpec">0.0%</div></div>
    \\    <div class="card"><div class="k">Prefix Hit</div><div class="v" id="mCache">0</div></div>
    \\  </div>
    \\
    \\  <div class="panels">
    \\    <div class="card">
    \\      <div class="k" style="margin-bottom:8px">Recent Requests (Last 20)</div>
    \\      <table>
    \\        <thead><tr><th>Prompt</th><th>Cache</th><th>Prefill</th><th>Gen</th><th>Decode</th><th>Spec%</th></tr></thead>
    \\        <tbody id="reqBody"></tbody>
    \\      </table>
    \\    </div>
    \\    <div class="card">
    \\      <div class="k" style="margin-bottom:8px">Live Console Log</div>
    \\      <div id="logBox" class="logbox"></div>
    \\    </div>
    \\  </div>
    \\</div>
    \\<script>
    \\function getCfg() {
    \\  return {
    \\    mode: document.getElementById('mode').value,
    \\    ctx: document.getElementById('ctx').value,
    \\    port: document.getElementById('port').value,
    \\    fp8_prefill: document.getElementById('fp8').checked,
    \\    auto_build: document.getElementById('autobuild').checked
    \\  };
    \\}
    \\async function doAction(ep) {
    \\  document.getElementById('apiPort').textContent = document.getElementById('port').value;
    \\  await fetch('/api/' + ep, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(getCfg()) });
    \\  poll();
    \\}
    \\async function doBuild() { await fetch('/api/build', { method: 'POST' }); poll(); }
    \\async function doStop() { await fetch('/api/stop', { method: 'POST' }); poll(); }
    \\async function poll() {
    \\  try {
    \\    const r = await fetch('/api/status');
    \\    const d = await r.json();
    \\    const sb = document.getElementById('statusBadge');
    \\    sb.textContent = d.status;
    \\    sb.className = 'badge ' + (d.status === 'running' ? 'b-ok' : (d.status === 'stopped' ? 'b-err' : 'b-warn'));
    \\    const bb = document.getElementById('buildBadge');
    \\    bb.textContent = d.freshness === 'up_to_date' ? 'Up to date' : (d.freshness === 'outdated' ? 'Outdated (rebuild needed)' : 'Missing');
    \\    bb.className = 'badge ' + (d.freshness === 'up_to_date' ? 'b-ok' : (d.freshness === 'outdated' ? 'b-warn' : 'b-err'));
    \\    document.getElementById('mStatus').textContent = d.status;
    \\    document.getElementById('mVram').textContent = d.vram_mib + ' MiB';
    \\    document.getElementById('mPrefill').textContent = d.last_prefill_tps.toFixed(1) + ' tok/s';
    \\    document.getElementById('mDecode').textContent = d.last_decode_tps.toFixed(1) + ' tok/s';
    \\    document.getElementById('mSpec').textContent = d.last_spec_pct.toFixed(1) + '%';
    \\    document.getElementById('mCache').textContent = d.last_cache_hit + '/' + d.last_prompt_tokens;
    \\    const tbody = document.getElementById('reqBody');
    \\    tbody.innerHTML = d.history.slice().reverse().map(x =>
    \\      `<tr><td>${x.prompt}</td><td>${x.cached}</td><td>${x.prefill_tps.toFixed(1)}</td><td>${x.gen}</td><td>${x.decode_tps.toFixed(1)}</td><td>${x.spec_pct.toFixed(1)}%</td></tr>`
    \\    ).join('');
    \\    const lb = document.getElementById('logBox');
    \\    const atBottom = lb.scrollTop + lb.clientHeight >= lb.scrollHeight - 20;
    \\    lb.textContent = d.logs.join('\n');
    \\    if (atBottom) lb.scrollTop = lb.scrollHeight;
    \\  } catch (e) {}
    \\}
    \\setInterval(poll, 1000);
    \\poll();
    \\</script>
    \\</body>
    \\</html>
;
