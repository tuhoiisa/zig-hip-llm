const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const tokenizer = @import("tokenizer.zig");
const engine = @import("engine.zig");
const qwen4_engine = @import("qwen4_engine.zig");
const engine_iface = @import("engine_iface.zig");
const dflash2 = @import("dflash2.zig");
const sampler = @import("sampler.zig");
const prefix_cache = @import("prefix_cache.zig");
const adaptive = @import("adaptive.zig");
const suffix = @import("suffix.zig");

extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *i64) callconv(.winapi) std.os.windows.BOOL;
extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *i64) callconv(.winapi) std.os.windows.BOOL;

fn nowNs() u64 {
    if (builtin.os.tag == .windows) {
        var cnt: i64 = 0;
        var freq: i64 = 0;
        _ = QueryPerformanceCounter(&cnt);
        _ = QueryPerformanceFrequency(&freq);
        return @intCast(@divTrunc(@as(i128, cnt) * 1_000_000_000, @as(i128, freq)));
    } else {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
    }
}

const ServerState = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    gpu_mutex: std.Io.Mutex = .init,
    arch: gguf.ModelArch = .inkling2_loop,
    eng: engine.Engine = undefined,
    qwen4: ?qwen4_engine.Qwen4Engine = null,
    tok: tokenizer.Tokenizer,
    draft: ?dflash2.DFlash2Draft = null,
    cache: prefix_cache.PrefixCache,
    samp: sampler.Sampler,
    verify_logits_buf: []f32,
    n_max: usize,
    mtp_depth: usize = 2,
    suffix_min_match: usize = 6,
    spec_mode: adaptive.SpecMode,
    model_name: []const u8,
    d_keepalive: ?*anyopaque = null,
    keepalive_stop: std.atomic.Value(bool) = .init(false),
};

fn keepAliveThread(state: *ServerState) void {
    if (state.arch == .qwen4exp) {
        if (state.qwen4) |*qeng| {
            _ = qeng.rt.hipSetDevice(0);
            while (!state.keepalive_stop.load(.acquire)) {
                state.io.sleep(.fromSeconds(8), .awake) catch {};
                if (state.keepalive_stop.load(.acquire)) break;
                if (state.gpu_mutex.tryLock()) {
                    defer state.gpu_mutex.unlock(state.io);
                    if (state.d_keepalive) |ptr| {
                        _ = qeng.rt.hipMemsetAsync(ptr, 0, 1, qeng.stream);
                        _ = qeng.rt.hipStreamSynchronize(qeng.stream);
                    }
                }
            }
        }
        return;
    }
    _ = state.eng.rt.hipSetDevice(0);
    while (!state.keepalive_stop.load(.acquire)) {
        state.io.sleep(.fromSeconds(8), .awake) catch {};
        if (state.keepalive_stop.load(.acquire)) break;
        if (state.gpu_mutex.tryLock()) {
            defer state.gpu_mutex.unlock(state.io);
            if (state.d_keepalive) |ptr| {
                _ = state.eng.rt.hipMemsetAsync(ptr, 0, 1, state.eng.stream);
                _ = state.eng.rt.hipStreamSynchronize(state.eng.stream);
            }
        }
    }
}

const cors_headers = [_]std.http.Header{
    .{ .name = "access-control-allow-origin", .value = "*" },
    .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
    .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization" },
};

const json_cors_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
    .{ .name = "access-control-allow-origin", .value = "*" },
    .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
    .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization" },
};

const sse_cors_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
    .{ .name = "connection", .value = "keep-alive" },
    .{ .name = "access-control-allow-origin", .value = "*" },
    .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
    .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization" },
};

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
            0x08 => try w.writeAll("\\b"),
            0x0C => try w.writeAll("\\f"),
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

fn jsonGetF32(obj: std.json.ObjectMap, key: []const u8, default_val: f32) f32 {
    const val = obj.get(key) orelse return default_val;
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default_val,
    };
}

fn jsonGetU32(obj: std.json.ObjectMap, key: []const u8, default_val: u32) u32 {
    const val = obj.get(key) orelse return default_val;
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else default_val,
        .float => |f| if (f >= 0) @intFromFloat(f) else default_val,
        else => default_val,
    };
}

fn jsonGetU64(obj: std.json.ObjectMap, key: []const u8, default_val: u64) u64 {
    const val = obj.get(key) orelse return default_val;
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else default_val,
        .float => |f| if (f >= 0) @intFromFloat(f) else default_val,
        else => default_val,
    };
}

fn jsonGetBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) bool {
    const val = obj.get(key) orelse return default_val;
    return switch (val) {
        .bool => |b| b,
        else => default_val,
    };
}

fn jsonGetStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .string => |s| s,
        else => null,
    };
}

fn extractContentText(alloc: std.mem.Allocator, val: std.json.Value) ![]const u8 {
    switch (val) {
        .string => |s| return s,
        .array => |arr| {
            var buf: std.ArrayList(u8) = .empty;
            for (arr.items) |part| {
                if (part == .string) {
                    try buf.appendSlice(alloc, part.string);
                } else if (part == .object) {
                    if (part.object.get("text")) |tv| {
                        if (tv == .string) try buf.appendSlice(alloc, tv.string);
                    }
                }
            }
            return try buf.toOwnedSlice(alloc);
        },
        else => return "",
    }
}

const TokenStreamRouter = struct {
    in_thinking: bool = false,
    started_content: bool = false,
    utf8_dec: tokenizer.Utf8StreamDecoder = .{},
    piece_buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *TokenStreamRouter, alloc: std.mem.Allocator) void {
        self.piece_buf.deinit(alloc);
    }

    const EmittedPiece = struct {
        text: []const u8,
        is_reasoning: bool,
    };

    fn processToken(
        self: *TokenStreamRouter,
        alloc: std.mem.Allocator,
        tok: *const tokenizer.Tokenizer,
        tid: u32,
    ) !?EmittedPiece {
        if (tok.content_thinking_id) |id| {
            if (tid == id) {
                self.in_thinking = true;
                return null;
            }
        }
        if (tok.think_start_id) |id| {
            if (tid == id) {
                self.in_thinking = true;
                return null;
            }
        }
        if (tok.content_text_id) |id| {
            if (tid == id) {
                self.in_thinking = false;
                self.started_content = true;
                return null;
            }
        }
        if (tok.think_end_id) |id| {
            if (tid == id) {
                self.in_thinking = false;
                self.started_content = true;
                return null;
            }
        }
        if (tok.end_message_id) |id| {
            if (tid == id) {
                self.in_thinking = false;
                return null;
            }
        }
        if (tok.isControlToken(tid)) {
            return null;
        }

        const raw_bytes = try tok.decodeToken(alloc, tid);
        defer alloc.free(raw_bytes);
        try self.utf8_dec.push(raw_bytes, &self.piece_buf, alloc);
        if (self.piece_buf.items.len == 0) return null;
        return .{
            .text = self.piece_buf.items,
            .is_reasoning = self.in_thinking,
        };
    }
};

fn sendSseDelta(
    bw: *std.http.BodyWriter,
    model_name: []const u8,
    text: []const u8,
    is_reasoning: bool,
) !void {
    const w = &bw.writer;
    try w.writeAll("data: {\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":");
    try writeJsonString(w, model_name);
    try w.writeAll(",\"choices\":[{\"index\":0,\"delta\":{");
    if (is_reasoning) {
        try w.writeAll("\"reasoning_content\":");
    } else {
        try w.writeAll("\"content\":");
    }
    try writeJsonString(w, text);
    try w.writeAll("},\"finish_reason\":null}]}\n\n");
    try bw.writer.flush();
}

fn sendSseToolCall(
    bw: *std.http.BodyWriter,
    model_name: []const u8,
    idx: usize,
    call_id: []const u8,
    fn_name: []const u8,
    fn_args: []const u8,
) !void {
    const w = &bw.writer;
    try w.writeAll("data: {\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":");
    try writeJsonString(w, model_name);
    try w.print(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":", .{idx});
    try writeJsonString(w, call_id);
    try w.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
    try writeJsonString(w, fn_name);
    try w.writeAll(",\"arguments\":");
    try writeJsonString(w, fn_args);
    try w.writeAll("}}]}},\"finish_reason\":null}]}\n\n");
    try bw.writer.flush();
}

fn sendSseFinish(bw: *std.http.BodyWriter, model_name: []const u8, reason: []const u8) !void {
    const w = &bw.writer;
    try w.writeAll("data: {\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":");
    try writeJsonString(w, model_name);
    try w.writeAll(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
    try writeJsonString(w, reason);
    try w.writeAll("}]}\n\ndata: [DONE]\n\n");
    try bw.end();
}

fn sendSseFinishUsage(bw: *std.http.BodyWriter, model_name: []const u8, reason: []const u8, prompt_toks: usize, comp_toks: usize) !void {
    const w = &bw.writer;
    try w.writeAll("data: {\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":");
    try writeJsonString(w, model_name);
    try w.writeAll(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
    try writeJsonString(w, reason);
    try w.print("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\ndata: [DONE]\n\n", .{
        prompt_toks, comp_toks, prompt_toks + comp_toks,
    });
    try bw.end();
}

const ParsedToolCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

fn isJsonLiteralOrContainer(s: []const u8) bool {
    if (s.len == 0) return false;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) return true;
    if ((s[0] == '{' and s[s.len - 1] == '}') or (s[0] == '[' and s[s.len - 1] == ']')) return true;
    // Check strict JSON number
    var i: usize = 0;
    if (s[i] == '-') i += 1;
    if (i >= s.len) return false;
    if (s[i] == '0') {
        i += 1;
        if (i < s.len and s[i] >= '0' and s[i] <= '9') return false; // leading zero -> string
    } else if (s[i] >= '1' and s[i] <= '9') {
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
    } else return false;
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
    }
    return i == s.len;
}

/// Parses Qwen4 XML (`<function=NAME><parameter=K>V</parameter></function>`) or JSON tool call payload.
fn parseQwen4ToolCall(alloc: std.mem.Allocator, raw: []const u8, idx: usize) !?ParsedToolCall {
    const body = std.mem.trim(u8, raw, " \t\r\n");
    if (body.len == 0) return null;
    const call_id = try std.fmt.allocPrint(alloc, "call_{d}", .{idx});

    // 1. Qwen4 native XML: <function=NAME>...<parameter=KEY>VAL</parameter>...</function>
    if (std.mem.indexOf(u8, body, "<function=")) |fn_pos| {
        const after_fn = body[fn_pos + 10 ..];
        const name_end = std.mem.indexOfScalar(u8, after_fn, '>') orelse return null;
        const fn_name = std.mem.trim(u8, after_fn[0..name_end], " \t\r\n");
        var args_buf: std.ArrayList(u8) = .empty;
        var aw = BufWriter{ .list = &args_buf, .alloc = alloc };
        try aw.writeAll("{");
        var rem = after_fn[name_end + 1 ..];
        var first = true;
        while (std.mem.indexOf(u8, rem, "<parameter=")) |p_pos| {
            const after_p = rem[p_pos + 11 ..];
            const k_end = std.mem.indexOfScalar(u8, after_p, '>') orelse break;
            const key = std.mem.trim(u8, after_p[0..k_end], " \t\r\n");
            const val_start = after_p[k_end + 1 ..];
            const v_end = std.mem.indexOf(u8, val_start, "</parameter>") orelse break;
            var val = val_start[0..v_end];
            // Strip single leading/trailing newline added by Qwen4 template
            if (val.len > 0 and val[0] == '\n') val = val[1..];
            if (val.len > 0 and val[val.len - 1] == '\n') val = val[0 .. val.len - 1];
            if (!first) try aw.writeAll(",");
            first = false;
            try writeJsonString(&aw, key);
            try aw.writeAll(":");
            if (isJsonLiteralOrContainer(val)) {
                // Verify valid JSON before emitting raw
                if (std.json.parseFromSlice(std.json.Value, alloc, val, .{})) |_| {
                    try aw.writeAll(val);
                } else |_| {
                    try writeJsonString(&aw, val);
                }
            } else {
                try writeJsonString(&aw, val);
            }
            rem = val_start[v_end + 12 ..];
        }
        try aw.writeAll("}");
        return .{ .id = call_id, .name = fn_name, .arguments = args_buf.items };
    }

    // 2. JSON fallback: {"name": "...", "arguments": {...}}
    if (body[0] == '{') {
        if (std.json.parseFromSlice(std.json.Value, alloc, body, .{})) |p| {
            if (p.value == .object) {
                const name = jsonGetStr(p.value.object, "name") orelse return null;
                var args_buf: std.ArrayList(u8) = .empty;
                if (p.value.object.get("arguments")) |av| {
                    if (av == .string) {
                        try args_buf.appendSlice(alloc, av.string);
                    } else {
                        var aw = BufWriter{ .list = &args_buf, .alloc = alloc };
                        try aw.print("{f}", .{std.json.fmt(av, .{})});
                    }
                } else {
                    try args_buf.appendSlice(alloc, "{}");
                }
                return .{ .id = call_id, .name = name, .arguments = args_buf.items };
            }
        } else |_| {}
    }
    return null;
}

const Qwen4ToolCallFilter = struct {
    in_tc: bool = false,
    pending: std.ArrayList(u8) = .empty,
    tc_buf: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(ParsedToolCall) = .empty,

    fn push(
        self: *Qwen4ToolCallFilter,
        alloc: std.mem.Allocator,
        text: []const u8,
        is_reasoning: bool,
        bw_opt: *?std.http.BodyWriter,
        model_name: []const u8,
        content_acc: *std.ArrayList(u8),
        reasoning_acc: *std.ArrayList(u8),
    ) !void {
        if (is_reasoning) {
            try reasoning_acc.appendSlice(alloc, text);
            if (bw_opt.*) |*bw| try sendSseDelta(bw, model_name, text, true);
            return;
        }
        try self.pending.appendSlice(alloc, text);
        while (true) {
            if (!self.in_tc) {
                if (std.mem.indexOf(u8, self.pending.items, "<tool_call>")) |idx| {
                    if (idx > 0) {
                        const emit = self.pending.items[0..idx];
                        try content_acc.appendSlice(alloc, emit);
                        if (bw_opt.*) |*bw| try sendSseDelta(bw, model_name, emit, false);
                    }
                    const rest = self.pending.items[idx + 11 ..];
                    self.tc_buf.clearRetainingCapacity();
                    try self.tc_buf.appendSlice(alloc, rest);
                    self.pending.clearRetainingCapacity();
                    self.in_tc = true;
                    continue;
                }
                // Hold back up to 10 bytes in case of split "<tool_call>" prefix
                if (self.pending.items.len > 10) {
                    const safe = self.pending.items.len - 10;
                    const emit = self.pending.items[0..safe];
                    try content_acc.appendSlice(alloc, emit);
                    if (bw_opt.*) |*bw| try sendSseDelta(bw, model_name, emit, false);
                    std.mem.copyForwards(u8, self.pending.items[0..10], self.pending.items[safe..]);
                    self.pending.items.len = 10;
                }
                break;
            } else {
                if (self.pending.items.len > 0) {
                    try self.tc_buf.appendSlice(alloc, self.pending.items);
                    self.pending.clearRetainingCapacity();
                }
                if (std.mem.indexOf(u8, self.tc_buf.items, "</tool_call>")) |end_idx| {
                    const raw_tc = self.tc_buf.items[0..end_idx];
                    if (try parseQwen4ToolCall(alloc, raw_tc, self.calls.items.len)) |tc| {
                        const call_idx = self.calls.items.len;
                        try self.calls.append(alloc, tc);
                        if (bw_opt.*) |*bw| try sendSseToolCall(bw, model_name, call_idx, tc.id, tc.name, tc.arguments);
                    }
                    const after = self.tc_buf.items[end_idx + 12 ..];
                    try self.pending.appendSlice(alloc, after);
                    self.tc_buf.clearRetainingCapacity();
                    self.in_tc = false;
                    continue;
                }
                break;
            }
        }
    }

    fn flush(
        self: *Qwen4ToolCallFilter,
        alloc: std.mem.Allocator,
        bw_opt: *?std.http.BodyWriter,
        model_name: []const u8,
        content_acc: *std.ArrayList(u8),
    ) !void {
        if (!self.in_tc and self.pending.items.len > 0) {
            try content_acc.appendSlice(alloc, self.pending.items);
            if (bw_opt.*) |*bw| try sendSseDelta(bw, model_name, self.pending.items, false);
            self.pending.clearRetainingCapacity();
        }
    }
};

fn formatQwen4ToolsPrompt(alloc: std.mem.Allocator, tools: []const std.json.Value) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    var w = BufWriter{ .list = &buf, .alloc = alloc };
    try w.writeAll("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (tools) |tool| {
        try w.print("{f}\n", .{std.json.fmt(tool, .{})});
    }
    try w.writeAll("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    return buf.items;
}

fn formatAssistantToolCallsXml(alloc: std.mem.Allocator, tool_calls: []const std.json.Value) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    var w = BufWriter{ .list = &buf, .alloc = alloc };
    for (tool_calls) |tc| {
        if (tc != .object) continue;
        const fn_obj = if (tc.object.get("function")) |fv| (if (fv == .object) fv.object else tc.object) else tc.object;
        const name = jsonGetStr(fn_obj, "name") orelse continue;
        try w.writeAll("<tool_call>\n<function=");
        try w.writeAll(name);
        try w.writeAll(">\n");
        if (fn_obj.get("arguments")) |av| {
            var arg_obj_opt: ?std.json.ObjectMap = null;
            if (av == .object) {
                arg_obj_opt = av.object;
            } else if (av == .string) {
                if (std.json.parseFromSlice(std.json.Value, alloc, av.string, .{})) |p| {
                    if (p.value == .object) arg_obj_opt = p.value.object;
                } else |_| {}
            }
            if (arg_obj_opt) |ao| {
                var it = ao.iterator();
                while (it.next()) |entry| {
                    try w.writeAll("<parameter=");
                    try w.writeAll(entry.key_ptr.*);
                    try w.writeAll(">\n");
                    if (entry.value_ptr.* == .string) {
                        try w.writeAll(entry.value_ptr.string);
                    } else {
                        try w.print("{f}", .{std.json.fmt(entry.value_ptr.*, .{})});
                    }
                    try w.writeAll("\n</parameter>\n");
                }
            }
        }
        try w.writeAll("</function>\n</tool_call>\n");
    }
    return buf.items;
}

const StopStringFilter = struct {
    stop_strings: []const []const u8,
    max_stop_len: usize = 0,
    holdback: std.ArrayList(u8) = .empty,

    fn init(stop_strings: []const []const u8) StopStringFilter {
        var m: usize = 0;
        for (stop_strings) |ss| {
            if (ss.len > m) m = ss.len;
        }
        return .{ .stop_strings = stop_strings, .max_stop_len = m };
    }

    fn deinit(self: *StopStringFilter, alloc: std.mem.Allocator) void {
        self.holdback.deinit(alloc);
    }

    fn emitBytes(
        bytes: []const u8,
        is_reasoning: bool,
        bw_opt: *?std.http.BodyWriter,
        model_name: []const u8,
        content_acc: *std.ArrayList(u8),
        reasoning_acc: *std.ArrayList(u8),
        alloc: std.mem.Allocator,
    ) !void {
        if (bytes.len == 0) return;
        if (bw_opt.*) |*bw| {
            try sendSseDelta(bw, model_name, bytes, is_reasoning);
        } else if (is_reasoning) {
            try reasoning_acc.appendSlice(alloc, bytes);
        } else {
            try content_acc.appendSlice(alloc, bytes);
        }
    }

    /// Push a decoded piece. Returns true if a stop string matched.
    fn push(
        self: *StopStringFilter,
        alloc: std.mem.Allocator,
        text: []const u8,
        is_reasoning: bool,
        bw_opt: *?std.http.BodyWriter,
        model_name: []const u8,
        content_acc: *std.ArrayList(u8),
        reasoning_acc: *std.ArrayList(u8),
    ) !bool {
        if (is_reasoning or self.max_stop_len == 0) {
            try emitBytes(text, is_reasoning, bw_opt, model_name, content_acc, reasoning_acc, alloc);
            return false;
        }
        try self.holdback.appendSlice(alloc, text);
        var earliest: ?usize = null;
        for (self.stop_strings) |ss| {
            if (ss.len == 0) continue;
            if (std.mem.indexOf(u8, self.holdback.items, ss)) |idx| {
                if (earliest == null or idx < earliest.?) earliest = idx;
            }
        }
        if (earliest) |match_idx| {
            try emitBytes(self.holdback.items[0..match_idx], false, bw_opt, model_name, content_acc, reasoning_acc, alloc);
            self.holdback.clearRetainingCapacity();
            return true;
        }
        const keep_tail = self.max_stop_len - 1;
        if (self.holdback.items.len > keep_tail) {
            const flush_len = self.holdback.items.len - keep_tail;
            try emitBytes(self.holdback.items[0..flush_len], false, bw_opt, model_name, content_acc, reasoning_acc, alloc);
            std.mem.copyForwards(u8, self.holdback.items[0..keep_tail], self.holdback.items[flush_len..]);
            self.holdback.shrinkRetainingCapacity(keep_tail);
        }
        return false;
    }

    fn flush(
        self: *StopStringFilter,
        alloc: std.mem.Allocator,
        bw_opt: *?std.http.BodyWriter,
        model_name: []const u8,
        content_acc: *std.ArrayList(u8),
        reasoning_acc: *std.ArrayList(u8),
    ) !void {
        if (self.holdback.items.len > 0) {
            try emitBytes(self.holdback.items, false, bw_opt, model_name, content_acc, reasoning_acc, alloc);
            self.holdback.clearRetainingCapacity();
        }
    }
};

fn verifyDispatchGreedy(
    eng: *engine.Engine,
    m_verify: usize,
    cur_pos: u32,
    block_in: *const [8]u32,
    verify_out: *[8]u32,
) !void {
    switch (m_verify) {
        8 => try eng.verifyBlockNGraph(8, cur_pos, block_in, eng.k.gemm_m4_q6_k, verify_out),
        6 => try eng.verifyBlockNGraph(6, cur_pos, block_in[0..6], eng.k.gemm_m4_q6_k, verify_out[0..6]),
        5 => try eng.verifyBlockNGraph(5, cur_pos, block_in[0..5], eng.k.gemm_m4_q6_k, verify_out[0..5]),
        4 => try eng.verifyBlockNGraph(4, cur_pos, block_in[0..4], eng.k.gemm_m4_q6_k, verify_out[0..4]),
        else => try eng.runBlock(cur_pos, block_in[0..m_verify], true, eng.k.gemm_m4_q6_k, verify_out[0..m_verify]),
    }
}

fn verifyDispatchSampled(
    eng: *engine.Engine,
    m_verify: usize,
    cur_pos: u32,
    block_in: *const [8]u32,
    params: sampler.SamplerParams,
    recent_tokens: []const u32,
    drafts: []const u32,
    draft_probs: []const f32,
) !sampler.SpecVerifyResult {
    return switch (m_verify) {
        8 => try eng.verifyBlockNGraphSampled(8, cur_pos, block_in, eng.k.gemm_m4_q6_k, params, recent_tokens, drafts, draft_probs),
        6 => try eng.verifyBlockNGraphSampled(6, cur_pos, block_in[0..6], eng.k.gemm_m4_q6_k, params, recent_tokens, drafts, draft_probs),
        5 => try eng.verifyBlockNGraphSampled(5, cur_pos, block_in[0..5], eng.k.gemm_m4_q6_k, params, recent_tokens, drafts, draft_probs),
        4 => try eng.verifyBlockNGraphSampled(4, cur_pos, block_in[0..4], eng.k.gemm_m4_q6_k, params, recent_tokens, drafts, draft_probs),
        else => unreachable,
    };
}

fn handleQwen4ChatCompletions(
    state: *ServerState,
    req: *std.http.Server.Request,
    alloc: std.mem.Allocator,
    chat_msgs: []const tokenizer.ChatMessage,
    stream: bool,
    max_tokens: usize,
    sparams: sampler.SamplerParams,
    chat_opts: tokenizer.Qwen4ChatOptions,
    stop_strings: []const []const u8,
) !void {
    const enc = try tokenizer.encodeQwen4ChatPrompt(alloc, &state.tok, chat_msgs, chat_opts);
    const prompt_ids = enc.tokens;
    if (prompt_ids.len == 0) {
        try req.respond("{\"error\":{\"message\":\"Empty prompt\"}}", .{ .status = .bad_request, .extra_headers = &json_cors_headers });
        return;
    }

    state.gpu_mutex.lockUncancelable(state.io);
    defer state.gpu_mutex.unlock(state.io);

    const qeng = &state.qwen4.?;
    const any_eng = engine_iface.AnyEngine{ .qwen4 = qeng };
    const t_pre0 = nowNs();
    const lookup = try state.cache.preparePrefillAny(any_eng, prompt_ids);
    const start_pos = lookup.start_pos;

    var committed: std.ArrayList(u32) = .empty;
    try committed.appendSlice(alloc, prompt_ids);

    var next_tok: u32 = 0;
    if (start_pos < prompt_ids.len) {
        if (enc.system_prefix_tok_len > start_pos and enc.system_prefix_tok_len < prompt_ids.len) {
            const t_sys = try qeng.prefill(prompt_ids[start_pos..enc.system_prefix_tok_len]);
            try state.cache.saveCheckpointAny(any_eng, 0, enc.system_prefix_tok_len, t_sys);
            next_tok = try qeng.prefill(prompt_ids[enc.system_prefix_tok_len..]);
        } else {
            next_tok = try qeng.prefill(prompt_ids[start_pos..]);
        }
    }
    const prefill_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;

    var sfx = suffix.SuffixMatcher.init(alloc, state.suffix_min_match);
    defer sfx.deinit();
    try sfx.pushSlice(prompt_ids);
    var adapt = adaptive.AdaptiveController.init(state.spec_mode, qeng.mtp.enabled and state.mtp_depth > 0);
    adapt.resetForTurn();

    var router = TokenStreamRouter{ .in_thinking = (tokenizer.Qwen4ReasoningEffort.parse(chat_opts.reasoning_effort, chat_opts.enable_thinking) != .off) };
    defer router.deinit(alloc);
    var tc_filter = Qwen4ToolCallFilter{};
    var content_acc: std.ArrayList(u8) = .empty;
    var reasoning_acc: std.ArrayList(u8) = .empty;

    var sse_buf: [4096]u8 = undefined;
    var bw_opt: ?std.http.BodyWriter = null;
    if (stream) {
        bw_opt = try req.respondStreaming(&sse_buf, .{ .respond_options = .{ .extra_headers = &sse_cors_headers } });
    }

    const t_gen0 = nowNs();
    var gen_count: usize = 0;
    var mtp_acc_tot: usize = 0;
    var mtp_draft_tot: usize = 0;
    var finish_reason: []const u8 = "length";
    var rng_ctr: u64 = 1;
    var cur_tok = next_tok;

    while (gen_count < max_tokens) {
        if (state.tok.isStopToken(cur_tok)) {
            finish_reason = "stop";
            break;
        }
        if (try router.processToken(alloc, &state.tok, cur_tok)) |piece| {
            try tc_filter.push(alloc, piece.text, piece.is_reasoning, &bw_opt, state.model_name, &content_acc, &reasoning_acc);
        }
        try committed.append(alloc, cur_tok);
        try sfx.push(cur_tok);
        gen_count += 1;
        if (gen_count >= max_tokens) break;

        if (adapt.mode == .dflash2 and qeng.mtp.enabled and state.mtp_depth > 0) {
            const n_d = @min(state.mtp_depth, @min(3, max_tokens - gen_count));
            var drafts: [3]u32 = undefined;
            var got_d = sfx.draftWithAnchor(cur_tok, drafts[0..n_d]);
            if (got_d == 0) {
                got_d = try qeng.draftMtpTokens(cur_tok, drafts[0..n_d]);
            }
            if (got_d > 0) {
                var block_in: [4]u32 = undefined;
                block_in[0] = cur_tok;
                for (0..got_d) |i| block_in[i + 1] = drafts[i];
                const vr = try qeng.verifyBlockMtp(block_in[0 .. got_d + 1], sparams, rng_ctr);
                rng_ctr += got_d + 2;
                mtp_acc_tot += vr.n_accept;
                mtp_draft_tot += got_d;
                adapt.recordVerifyStep(vr.n_accept, got_d);

                var stopped = false;
                for (0..vr.n_accept) |a| {
                    const atok = drafts[a];
                    if (state.tok.isStopToken(atok)) {
                        finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    if (try router.processToken(alloc, &state.tok, atok)) |piece| {
                        try tc_filter.push(alloc, piece.text, piece.is_reasoning, &bw_opt, state.model_name, &content_acc, &reasoning_acc);
                    }
                    try committed.append(alloc, atok);
                    try sfx.push(atok);
                    gen_count += 1;
                }
                if (stopped) break;
                cur_tok = vr.bonus_tok;
                continue;
            }
        }

        cur_tok = try qeng.stepTokenSampled(cur_tok, sparams, committed.items, rng_ctr);
        rng_ctr += 1;
    }

    try tc_filter.flush(alloc, &bw_opt, state.model_name, &content_acc);
    if (tc_filter.calls.items.len > 0) finish_reason = "tool_calls";
    _ = stop_strings;

    try state.cache.updateCachedTokens(committed.items, cur_tok);
    try state.cache.saveCheckpointAny(any_eng, 1, committed.items.len, cur_tok);

    const gen_ms = @as(f64, @floatFromInt(nowNs() - t_gen0)) / 1e6;
    const mtp_pct: f64 = if (mtp_draft_tot > 0) (100.0 * @as(f64, @floatFromInt(mtp_acc_tot)) / @as(f64, @floatFromInt(mtp_draft_tot))) else 0.0;
    std.debug.print("[qwen4-req] prompt={d} (cached={d}, prefill={d:.1}ms) | gen={d} in {d:.1}ms = {d:.1} tok/s | mtp_acc={d}/{d} ({d:.1}%) | tools={d}\n", .{
        prompt_ids.len, start_pos, prefill_ms, gen_count, gen_ms,
        if (gen_ms > 0.0) (@as(f64, @floatFromInt(gen_count)) / (gen_ms / 1000.0)) else 0.0,
        mtp_acc_tot, mtp_draft_tot, mtp_pct, tc_filter.calls.items.len,
    });

    if (bw_opt) |*bw| {
        try sendSseFinishUsage(bw, state.model_name, finish_reason, prompt_ids.len, gen_count);
    } else {
        var out_json: std.ArrayList(u8) = .empty;
        var jw = BufWriter{ .list = &out_json, .alloc = alloc };
        try jw.writeAll("{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion\",\"created\":1700000000,\"model\":");
        try writeJsonString(&jw, state.model_name);
        try jw.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try writeJsonString(&jw, content_acc.items);
        if (reasoning_acc.items.len > 0) {
            try jw.writeAll(",\"reasoning_content\":");
            try writeJsonString(&jw, reasoning_acc.items);
        }
        if (tc_filter.calls.items.len > 0) {
            try jw.writeAll(",\"tool_calls\":[");
            for (tc_filter.calls.items, 0..) |tc, ci| {
                if (ci > 0) try jw.writeAll(",");
                try jw.writeAll("{\"id\":");
                try writeJsonString(&jw, tc.id);
                try jw.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
                try writeJsonString(&jw, tc.name);
                try jw.writeAll(",\"arguments\":");
                try writeJsonString(&jw, tc.arguments);
                try jw.writeAll("}}");
            }
            try jw.writeAll("]");
        }
        try jw.writeAll("},\"finish_reason\":");
        try writeJsonString(&jw, finish_reason);
        const usage_tail = try std.fmt.allocPrint(alloc, "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{
            prompt_ids.len, gen_count, prompt_ids.len + gen_count,
        });
        try jw.writeAll(usage_tail);
        try req.respond(out_json.items, .{ .extra_headers = &json_cors_headers });
    }
}

fn handleChatCompletions(state: *ServerState, req: *std.http.Server.Request) !void {
    var arena = std.heap.ArenaAllocator.init(state.alloc);
    defer arena.deinit();
    const alloc = arena.allocator();

    var body_buf: [8192]u8 = undefined;
    const body_reader = try req.readerExpectContinue(&body_buf);
    const body = try body_reader.allocRemaining(alloc, .limited(8 * 1024 * 1024));

    const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch {
        try req.respond("{\"error\":{\"message\":\"Invalid JSON\"}}", .{ .status = .bad_request, .extra_headers = &json_cors_headers });
        return;
    };
    if (parsed.value != .object) {
        try req.respond("{\"error\":{\"message\":\"Expected JSON object\"}}", .{ .status = .bad_request, .extra_headers = &json_cors_headers });
        return;
    }
    const obj = parsed.value.object;

    const stream = jsonGetBool(obj, "stream", false);
    const max_tokens: usize = @intCast(jsonGetU32(obj, "max_tokens", jsonGetU32(obj, "max_completion_tokens", 2048)));
    const sparams = sampler.SamplerParams{
        .temperature = jsonGetF32(obj, "temperature", 0.7),
        .top_p = jsonGetF32(obj, "top_p", 0.95),
        .min_p = jsonGetF32(obj, "min_p", 0.05),
        .top_k = jsonGetU32(obj, "top_k", 0),
        .repeat_penalty = jsonGetF32(obj, "repeat_penalty", 1.0),
        .repeat_last_n = jsonGetU32(obj, "repeat_last_n", 64),
        .seed = jsonGetU64(obj, "seed", 0),
    };
    const reasoning_effort = jsonGetStr(obj, "reasoning_effort");
    const enable_thinking: ?bool = if (obj.get("enable_thinking")) |ev| switch (ev) {
        .bool => |b| b,
        else => null,
    } else null;
    const preserve_thinking = jsonGetBool(obj, "preserve_thinking", false);

    // Parse stop strings
    var stop_strings: std.ArrayList([]const u8) = .empty;
    if (obj.get("stop")) |sv| {
        if (sv == .string) {
            try stop_strings.append(alloc, sv.string);
        } else if (sv == .array) {
            for (sv.array.items) |item| {
                if (item == .string) try stop_strings.append(alloc, item.string);
            }
        }
    }

    // Parse messages
    const msgs_val = obj.get("messages") orelse {
        try req.respond("{\"error\":{\"message\":\"Missing messages\"}}", .{ .status = .bad_request, .extra_headers = &json_cors_headers });
        return;
    };
    if (msgs_val != .array) {
        try req.respond("{\"error\":{\"message\":\"messages must be an array\"}}", .{ .status = .bad_request, .extra_headers = &json_cors_headers });
        return;
    }

    var tools_prompt: ?[]const u8 = null;
    if (obj.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            tools_prompt = try formatQwen4ToolsPrompt(alloc, tv.array.items);
        }
    }

    var chat_msgs: std.ArrayList(tokenizer.ChatMessage) = .empty;
    for (msgs_val.array.items) |mv| {
        if (mv != .object) continue;
        const mobj = mv.object;
        const role = jsonGetStr(mobj, "role") orelse "user";
        const content_val = mobj.get("content") orelse std.json.Value{ .string = "" };
        const content = try extractContentText(alloc, content_val);
        var tc_xml: ?[]const u8 = null;
        if (mobj.get("tool_calls")) |tcv| {
            if (tcv == .array and tcv.array.items.len > 0) {
                tc_xml = try formatAssistantToolCallsXml(alloc, tcv.array.items);
            }
        }
        try chat_msgs.append(alloc, .{
            .role = role,
            .content = content,
            .name = jsonGetStr(mobj, "name"),
            .reasoning_content = jsonGetStr(mobj, "reasoning_content"),
            .tool_calls_xml = tc_xml,
        });
    }

    if (state.arch == .qwen4exp) {
        try handleQwen4ChatCompletions(state, req, alloc, chat_msgs.items, stream, max_tokens, .{
            .temperature = jsonGetF32(obj, "temperature", 0.6),
            .top_p = jsonGetF32(obj, "top_p", 0.95),
            .min_p = jsonGetF32(obj, "min_p", 0.0),
            .top_k = jsonGetU32(obj, "top_k", 20),
            .repeat_penalty = jsonGetF32(obj, "repeat_penalty", 1.05),
            .repeat_last_n = jsonGetU32(obj, "repeat_last_n", 64),
            .seed = jsonGetU64(obj, "seed", 0),
        }, .{
            .reasoning_effort = reasoning_effort,
            .enable_thinking = enable_thinking,
            .preserve_thinking = preserve_thinking,
            .tools_prompt = tools_prompt,
        }, stop_strings.items);
        return;
    }

    const formatted = try tokenizer.formatChatPrompt(alloc, chat_msgs.items, reasoning_effort);
    const prompt_ids = try state.tok.encode(alloc, formatted.text);
    if (prompt_ids.len == 0) {
        try req.respond("{\"error\":{\"message\":\"Empty prompt\"}}", .{ .status = .bad_request, .extra_headers = &json_cors_headers });
        return;
    }

    var sys_tok_len: usize = 0;
    if (formatted.system_prefix_char_len > 0 and formatted.system_prefix_char_len < formatted.text.len) {
        const sys_ids = try state.tok.encode(alloc, formatted.text[0..formatted.system_prefix_char_len]);
        if (sys_ids.len < prompt_ids.len and std.mem.eql(u32, sys_ids, prompt_ids[0..sys_ids.len])) {
            sys_tok_len = sys_ids.len;
        }
    }

    // Serialize GPU inference
    state.gpu_mutex.lockUncancelable(state.io);
    defer state.gpu_mutex.unlock(state.io);

    if (sparams.seed != 0) state.samp.reseed(sparams.seed);

    const use_aux_slot = state.eng.hasAuxSlot() and
        state.cache.cached_tokens.items.len >= 1024 and
        prompt_ids.len <= 2048 and
        state.cache.commonPrefixLen(prompt_ids) < 256;
    if (use_aux_slot) {
        try state.eng.switchSlot(1);
        std.debug.print("[aux-slot] routing {d}-tok request to isolated Slot 1\n", .{prompt_ids.len});
    }
    defer if (use_aux_slot) {
        state.eng.switchSlot(0) catch {};
    };

    var cache_clean = use_aux_slot;
    errdefer if (!cache_clean) state.cache.invalidate();

    const t_prefill0 = nowNs();
    const lookup: prefix_cache.LookupResult = if (use_aux_slot) blk: {
        try state.eng.resetState();
        break :blk .{ .start_pos = 0, .exact_hit = false, .cached_next_tok = 0 };
    } else try state.cache.preparePrefill(&state.eng, prompt_ids);
    const prefix_cache_hit = lookup.start_pos;

    var committed_tokens: std.ArrayList(u32) = .empty;
    try committed_tokens.appendSlice(alloc, prompt_ids);
    var recent_tokens: std.ArrayList(u32) = .empty;
    try recent_tokens.appendSlice(alloc, prompt_ids);
    var suffix_matcher = suffix.SuffixMatcher.init(alloc, state.suffix_min_match);
    defer suffix_matcher.deinit();
    if (state.suffix_min_match > 0) {
        try suffix_matcher.pushSlice(prompt_ids);
    }

    var first_tok: u32 = 0;
    const use_sampling = (sparams.temperature > 0.0 or sparams.repeat_penalty != 1.0);
    const use_draft = !use_aux_slot and state.draft != null;

    if (lookup.exact_hit) {
        if (use_draft) {
            try state.draft.?.resetAt(@intCast(prompt_ids.len));
        }
        first_tok = lookup.cached_next_tok;
        if (use_sampling) {
            first_tok = try state.eng.sampleLastPrefillLogits(&state.samp, recent_tokens.items, sparams);
        }
        try state.eng.setPos(@intCast(prompt_ids.len));
    } else {
        var cur_start: usize = lookup.start_pos;
        if (!use_aux_slot and cur_start == 0 and sys_tok_len > 0 and sys_tok_len < prompt_ids.len) {
            _ = try state.eng.prefillFrom(prompt_ids[0..sys_tok_len], 0);
            try state.cache.saveCheckpoint(&state.eng, 0, sys_tok_len, 0);
            cur_start = sys_tok_len;
        }

        if (use_draft) {
            var df = &state.draft.?;
            const rem = prompt_ids.len - cur_start;
            const tail: usize = @min(16, rem);
            if (rem > tail) {
                _ = try state.eng.prefillFrom(prompt_ids[cur_start .. prompt_ids.len - tail], @intCast(cur_start));
                cur_start = prompt_ids.len - tail;
            }
            try df.resetAt(@intCast(cur_start));
            var cp = cur_start;
            while (cp < prompt_ids.len) {
                const chunk_len = @min(8, prompt_ids.len - cp);
                const is_last = (cp + chunk_len == prompt_ids.len);
                var tmp_out: [8]u32 = undefined;
                try state.eng.runBlock(
                    @intCast(cp),
                    prompt_ids[cp .. cp + chunk_len],
                    true,
                    if (is_last) state.eng.k.gemm_m4_q6_k else null,
                    if (is_last) tmp_out[0..chunk_len] else null,
                );
                try df.injectContext(state.eng.d_p_taps, @intCast(chunk_len), @intCast(chunk_len), @intCast(cp));
                if (is_last) {
                    if (use_sampling) {
                        first_tok = try state.eng.samplePrefillRowTop64(chunk_len - 1, &state.samp, recent_tokens.items, sparams);
                    } else {
                        first_tok = tmp_out[chunk_len - 1];
                    }
                }
                cp += chunk_len;
            }
            try state.eng.setPos(@intCast(prompt_ids.len));
        } else {
            first_tok = try state.eng.prefillFrom(prompt_ids[cur_start..], @intCast(cur_start));
            if (use_sampling) {
                first_tok = try state.eng.sampleLastPrefillLogits(&state.samp, recent_tokens.items, sparams);
            }
        }
    }
    const prefill_ns = nowNs() - t_prefill0;
    const prefilled_new = prompt_ids.len - prefix_cache_hit;
    const prefill_tps: f64 = if (prefill_ns > 0 and prefilled_new > 0)
        @as(f64, @floatFromInt(prefilled_new)) / (@as(f64, @floatFromInt(prefill_ns)) / 1e9)
    else
        0.0;

    var bw_opt: ?std.http.BodyWriter = null;
    var sse_buf: [4096]u8 = undefined;
    if (stream) {
        bw_opt = try req.respondStreaming(&sse_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &sse_cors_headers,
            },
        });
    }

    var router = TokenStreamRouter{};
    defer router.deinit(alloc);
    var stop_filter = StopStringFilter.init(stop_strings.items);
    defer stop_filter.deinit(alloc);

    var content_acc: std.ArrayList(u8) = .empty;
    var reasoning_acc: std.ArrayList(u8) = .empty;

    var cur_pos: u32 = @intCast(prompt_ids.len);
    var anchor: u32 = first_tok;
    var completion_tokens: usize = 0;
    var finish_reason: []const u8 = "length";

    var ctrl = adaptive.AdaptiveController.init(state.spec_mode, use_draft);
    var total_spec_accepted: usize = 0;
    var total_spec_drafted: usize = 0;
    var total_suffix_hits: usize = 0;
    var reseed_warmup: usize = 0;

    const t_dec0 = nowNs();

    // Emit first_tok
    if (!state.tok.isStopToken(anchor)) {
        try recent_tokens.append(alloc, anchor);
        completion_tokens += 1;
        if (try router.processToken(alloc, &state.tok, anchor)) |ep| {
            if (try stop_filter.push(alloc, ep.text, ep.is_reasoning, &bw_opt, state.model_name, &content_acc, &reasoning_acc)) {
                finish_reason = "stop";
            }
        }
    } else {
        finish_reason = "stop";
    }

    const n_max = state.n_max;
    const m_verify = n_max + 1;
    const n_vocab = state.eng.n_vocab_unpadded;

    while (completion_tokens < max_tokens and !std.mem.eql(u8, finish_reason, "stop")) {
        if (reseed_warmup > 0 and use_draft) {
            var df = &state.draft.?;
            const next_tok = try state.eng.stepTokenCaptureTaps(anchor, cur_pos, &state.samp, recent_tokens.items, sparams);
            try committed_tokens.append(alloc, anchor);
            if (state.suffix_min_match > 0) try suffix_matcher.push(anchor);
            try df.injectContext(state.eng.d_p_taps, 1, 1, cur_pos);
            cur_pos += 1;
            try state.eng.setPos(cur_pos);
            reseed_warmup -= 1;
            if (state.tok.isStopToken(next_tok)) {
                finish_reason = "stop";
                break;
            }
            try recent_tokens.append(alloc, next_tok);
            completion_tokens += 1;
            if (try router.processToken(alloc, &state.tok, next_tok)) |ep| {
                if (try stop_filter.push(alloc, ep.text, ep.is_reasoning, &bw_opt, state.model_name, &content_acc, &reasoning_acc)) {
                    finish_reason = "stop";
                }
            }
            anchor = next_tok;
        } else if (ctrl.mode == .dflash2 and use_draft) {
            var df = &state.draft.?;
            var drafts: [7]u32 = undefined;
            var draft_probs: [7]f32 = @splat(1.0);
            const suffix_hit = if (state.suffix_min_match > 0) suffix_matcher.draftWithAnchor(anchor, drafts[0..n_max]) else 0;
            if (suffix_hit > 0) {
                total_suffix_hits += 1;
            } else if (use_sampling and sparams.temperature > 0.0) {
                try df.draftBlockSampled(anchor, cur_pos, sparams.temperature, state.samp.prng.random(), drafts[0..n_max], draft_probs[0..n_max]);
            } else {
                try df.draftBlock(anchor, cur_pos, drafts[0..n_max]);
            }

            var block_in: [8]u32 = undefined;
            block_in[0] = anchor;
            for (0..n_max) |i| block_in[i + 1] = drafts[i];

            var verify_out: [8]u32 = undefined;
            var n_accept: usize = 0;
            var next_tok: u32 = 0;
            if (use_sampling and (m_verify == 4 or m_verify == 5 or m_verify == 6 or m_verify == 8)) {
                const res = try verifyDispatchSampled(&state.eng, m_verify, cur_pos, &block_in, sparams, recent_tokens.items, drafts[0..n_max], draft_probs[0..n_max]);
                n_accept = res.n_accept;
                next_tok = res.next_tok;
                try recent_tokens.appendSlice(alloc, drafts[0..n_accept]);
                try recent_tokens.append(alloc, next_tok);
            } else if (use_sampling) {
                try state.eng.runBlock(cur_pos, block_in[0..m_verify], true, state.eng.k.gemm_m4_q6_k, verify_out[0..m_verify]);
                for (0..m_verify) |m| {
                    try state.eng.copyPrefillLogitsRow(m, state.verify_logits_buf[m * n_vocab .. (m + 1) * n_vocab]);
                }
                const res = try state.samp.verifyAndSampleDFlash2(
                    drafts[0..n_max],
                    state.verify_logits_buf[0 .. m_verify * n_vocab],
                    &recent_tokens,
                    alloc,
                    sparams,
                );
                n_accept = res.n_accept;
                next_tok = res.next_tok;
            } else {
                try verifyDispatchGreedy(&state.eng, m_verify, cur_pos, &block_in, &verify_out);
                while (n_accept < n_max and verify_out[n_accept] == drafts[n_accept]) : (n_accept += 1) {
                    try recent_tokens.append(alloc, drafts[n_accept]);
                }
                next_tok = verify_out[n_accept];
                try recent_tokens.append(alloc, next_tok);
            }

            total_spec_accepted += n_accept;
            total_spec_drafted += n_max;
            ctrl.recordVerifyStep(n_accept, n_max);

            // Rollback conv_hist to checkpoint `n_accept` and inject all n_accept + 1 committed target taps
            try state.eng.restoreConvHistCheckpoint(n_accept);
            try committed_tokens.append(alloc, anchor);
            try committed_tokens.appendSlice(alloc, drafts[0..n_accept]);
            if (state.suffix_min_match > 0) {
                try suffix_matcher.push(anchor);
                try suffix_matcher.pushSlice(drafts[0..n_accept]);
            }
            try df.injectContext(state.eng.d_p_taps, @intCast(n_accept + 1), @intCast(m_verify), cur_pos);
            cur_pos += @intCast(n_accept + 1);
            try state.eng.setPos(cur_pos);

            // Emit accepted draft tokens + next_tok
            for (0..n_accept) |i| {
                const dt = drafts[i];
                if (state.tok.isStopToken(dt)) {
                    finish_reason = "stop";
                    break;
                }
                if (completion_tokens >= max_tokens) break;
                completion_tokens += 1;
                if (try router.processToken(alloc, &state.tok, dt)) |ep| {
                    if (try stop_filter.push(alloc, ep.text, ep.is_reasoning, &bw_opt, state.model_name, &content_acc, &reasoning_acc)) {
                        finish_reason = "stop";
                        break;
                    }
                }
            }
            if (std.mem.eql(u8, finish_reason, "stop") or completion_tokens >= max_tokens) break;

            if (state.tok.isStopToken(next_tok)) {
                finish_reason = "stop";
                break;
            }
            completion_tokens += 1;
            if (try router.processToken(alloc, &state.tok, next_tok)) |ep| {
                if (try stop_filter.push(alloc, ep.text, ep.is_reasoning, &bw_opt, state.model_name, &content_acc, &reasoning_acc)) {
                    finish_reason = "stop";
                }
            }
            anchor = next_tok;
        } else {
            // c1 decode path
            const next_tok = try state.eng.stepTokenSampled(anchor, &state.samp, recent_tokens.items, sparams);
            try committed_tokens.append(alloc, anchor);
            if (state.suffix_min_match > 0) try suffix_matcher.push(anchor);
            cur_pos += 1;
            if (state.tok.isStopToken(next_tok)) {
                finish_reason = "stop";
                break;
            }
            try recent_tokens.append(alloc, next_tok);
            completion_tokens += 1;

            var piece_for_cue: []const u8 = "";
            if (try router.processToken(alloc, &state.tok, next_tok)) |ep| {
                piece_for_cue = ep.text;
                if (try stop_filter.push(alloc, ep.text, ep.is_reasoning, &bw_opt, state.model_name, &content_acc, &reasoning_acc)) {
                    finish_reason = "stop";
                }
            }
            anchor = next_tok;

            // Check adaptive promotion c1 -> dflash2 with clean 4-token graphed warm-up re-seed
            if (use_draft and !std.mem.eql(u8, finish_reason, "stop") and ctrl.onC1Token(piece_for_cue)) {
                var df = &state.draft.?;
                try df.resetAt(cur_pos);
                reseed_warmup = 4;
            }
        }
    }

    if (!std.mem.eql(u8, finish_reason, "stop")) {
        try stop_filter.flush(alloc, &bw_opt, state.model_name, &content_acc, &reasoning_acc);
    }

    const dec_ns = nowNs() - t_dec0;
    const decode_tps: f64 = if (dec_ns > 0 and completion_tokens > 0)
        @as(f64, @floatFromInt(completion_tokens)) / (@as(f64, @floatFromInt(dec_ns)) / 1e9)
    else
        0.0;
    const spec_accept_pct: f64 = if (total_spec_drafted > 0)
        (@as(f64, @floatFromInt(total_spec_accepted)) / @as(f64, @floatFromInt(total_spec_drafted))) * 100.0
    else
        0.0;

    std.debug.print(
        "[req] prompt={d} (cached={d}, prefill={d} in {d:.1} ms = {d:.1} tok/s) | gen={d} in {d:.1} ms = {d:.1} tok/s | temp={d:.2} | spec_acc={d}/{d} ({d:.1}%) | suffix_hits={d}\n",
        .{
            prompt_ids.len,
            prefix_cache_hit,
            prefilled_new,
            @as(f64, @floatFromInt(prefill_ns)) / 1e6,
            prefill_tps,
            completion_tokens,
            @as(f64, @floatFromInt(dec_ns)) / 1e6,
            decode_tps,
            sparams.temperature,
            total_spec_accepted,
            total_spec_drafted,
            spec_accept_pct,
            total_suffix_hits,
        },
    );

    // Update prefix cache for next turn (only on Main Slot 0)
    if (!use_aux_slot) {
        try state.cache.updateCachedTokens(committed_tokens.items, anchor);
        try state.cache.saveCheckpoint(&state.eng, 1, committed_tokens.items.len, anchor);
        cache_clean = true;
    }

    if (bw_opt) |*bw| {
        try sendSseFinish(bw, state.model_name, finish_reason);
    } else {
        var resp_buf: std.ArrayList(u8) = .empty;
        var w = BufWriter{ .list = &resp_buf, .alloc = alloc };
        try w.writeAll("{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion\",\"created\":1700000000,\"model\":");
        try writeJsonString(&w, state.model_name);
        try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try writeJsonString(&w, content_acc.items);
        if (reasoning_acc.items.len > 0) {
            try w.writeAll(",\"reasoning_content\":");
            try writeJsonString(&w, reasoning_acc.items);
        }
        try w.writeAll("},\"finish_reason\":");
        try writeJsonString(&w, finish_reason);
        try w.print(
            "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prefill_tps\":{d:.2},\"decode_tps\":{d:.2},\"prefix_cache_hit\":{d},\"spec_accept_pct\":{d:.1}}}}}",
            .{
                prompt_ids.len,
                completion_tokens,
                prompt_ids.len + completion_tokens,
                prefill_tps,
                decode_tps,
                prefix_cache_hit,
                spec_accept_pct,
            },
        );
        try req.respond(resp_buf.items, .{ .status = .ok, .extra_headers = &json_cors_headers });
    }
}

fn handleConnection(state: *ServerState, stream: std.Io.net.Stream) void {
    defer stream.close(state.io);
    if (state.qwen4) |*qeng| {
        _ = qeng.rt.hipSetDevice(0);
    } else {
        _ = state.eng.rt.hipSetDevice(0);
    }
    var read_buf: [16384]u8 = undefined;
    var write_buf: [16384]u8 = undefined;
    var net_reader = stream.reader(state.io, &read_buf);
    var net_writer = stream.writer(state.io, &write_buf);
    var http_srv = std.http.Server.init(&net_reader.interface, &net_writer.interface);

    while (true) {
        var req = http_srv.receiveHead() catch return;
        const target = req.head.target;
        const method = req.head.method;

        if (method == .OPTIONS) {
            req.respond("", .{ .status = .no_content, .extra_headers = &cors_headers }) catch return;
            continue;
        }

        if (method == .GET and std.mem.eql(u8, target, "/health")) {
            req.respond("{\"status\":\"ok\"}", .{ .status = .ok, .extra_headers = &json_cors_headers }) catch return;
            continue;
        }

        if (method == .GET and std.mem.eql(u8, target, "/v1/models")) {
            var buf: [512]u8 = undefined;
            const json = std.fmt.bufPrint(
                &buf,
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"local\"}}]}}",
                .{state.model_name},
            ) catch return;
            req.respond(json, .{ .status = .ok, .extra_headers = &json_cors_headers }) catch return;
            continue;
        }

        if (method == .POST and std.mem.eql(u8, target, "/v1/chat/completions")) {
            handleChatCompletions(state, &req) catch |err| {
                std.debug.print("[server] error handling /v1/chat/completions: {}\n", .{err});
                req.respond("{\"error\":{\"message\":\"Internal server error\"}}", .{ .status = .internal_server_error, .extra_headers = &json_cors_headers }) catch return;
            };
            continue;
        }

        req.respond("{\"error\":{\"message\":\"Not found\"}}", .{ .status = .not_found, .extra_headers = &json_cors_headers }) catch return;
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.page_allocator;
    const io = init.io;

    var model_path: [:0]const u8 = "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf";
    var draft_path: [:0]const u8 = if (std.Io.Dir.cwd().statFile(io, "models/dflash2-Inkling-2-Mini-IQ4_NL.gguf", .{})) |_|
        "models/dflash2-Inkling-2-Mini-IQ4_NL.gguf"
    else |_|
        "models/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf";
    var ple_path: ?[:0]const u8 = null;
    var mtp_path: ?[:0]const u8 = null;
    var mtp_quant_iq2_xs = false;
    var mtp_shortlist: u32 = 0;
    var mtp_depth: usize = 2;
    var kv_kvarn = false;
    var hsaco_path: [:0]const u8 = "kernels/inkling_decode.hsaco";
    var prefill_hsaco_path: [:0]const u8 = "kernels/inkling_prefill.hsaco";
    var qwen4_hsaco_path: [:0]const u8 = "kernels/qwen4_decode.hsaco";
    var qwen4_prefill_hsaco_path: [:0]const u8 = "kernels/qwen4_prefill.hsaco";
    var draft_hsaco_path: [:0]const u8 = "kernels/dflash2.hsaco";
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var n_max: usize = 4;
    var suffix_min_match: usize = 6;
    var no_draft = false;
    var ctx_override: ?u32 = null;
    var spec_mode: adaptive.SpecMode = .auto;
    var fp8_prefill = false;
    var kv_f16 = false;
    var spin_wait = (builtin.os.tag == .windows);

    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model")) {
            if (args_it.next()) |v| model_path = v;
        } else if (std.mem.eql(u8, arg, "--draft")) {
            if (args_it.next()) |v| draft_path = v;
        } else if (std.mem.eql(u8, arg, "--ple")) {
            if (args_it.next()) |v| ple_path = v;
        } else if (std.mem.eql(u8, arg, "--mtp")) {
            if (args_it.next()) |v| mtp_path = v;
        } else if (std.mem.eql(u8, arg, "--mtp-quant")) {
            if (args_it.next()) |v| mtp_quant_iq2_xs = std.mem.eql(u8, v, "iq2_xs");
        } else if (std.mem.eql(u8, arg, "--mtp-shortlist")) {
            if (args_it.next()) |v| mtp_shortlist = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--mtp-depth")) {
            if (args_it.next()) |v| mtp_depth = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--kv-kvarn")) {
            kv_kvarn = true;
        } else if (std.mem.eql(u8, arg, "--no-draft")) {
            no_draft = true;
        } else if (std.mem.eql(u8, arg, "--ctx")) {
            if (args_it.next()) |v| ctx_override = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--n-max")) {
            if (args_it.next()) |v| n_max = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--suffix-min-match")) {
            if (args_it.next()) |v| suffix_min_match = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--spec-mode")) {
            if (args_it.next()) |v| {
                if (std.mem.eql(u8, v, "auto")) spec_mode = .auto else if (std.mem.eql(u8, v, "dflash2")) spec_mode = .dflash2 else if (std.mem.eql(u8, v, "off")) spec_mode = .off;
            }
        } else if (std.mem.eql(u8, arg, "--host")) {
            if (args_it.next()) |v| host = try alloc.dupe(u8, v);
        } else if (std.mem.eql(u8, arg, "--port")) {
            if (args_it.next()) |v| port = try std.fmt.parseInt(u16, v, 10);
        } else if (std.mem.eql(u8, arg, "--fp8-prefill")) {
            fp8_prefill = true;
        } else if (std.mem.eql(u8, arg, "--kv-f16")) {
            kv_f16 = true;
        } else if (std.mem.eql(u8, arg, "--no-spin-wait")) {
            spin_wait = false;
        } else if (std.mem.eql(u8, arg, "--spin-wait")) {
            spin_wait = true;
        } else if (std.mem.eql(u8, arg, "--hsaco")) {
            if (args_it.next()) |v| hsaco_path = v;
        } else if (std.mem.eql(u8, arg, "--prefill-hsaco")) {
            if (args_it.next()) |v| prefill_hsaco_path = v;
        } else if (std.mem.eql(u8, arg, "--qwen4-hsaco")) {
            if (args_it.next()) |v| qwen4_hsaco_path = v;
        } else if (std.mem.eql(u8, arg, "--qwen4-prefill-hsaco")) {
            if (args_it.next()) |v| qwen4_prefill_hsaco_path = v;
        } else if (std.mem.eql(u8, arg, "--draft-hsaco")) {
            if (args_it.next()) |v| draft_hsaco_path = v;
        }
    }

    const t0 = nowNs();
    var gf = try gguf.GgufFile.open(alloc, model_path);
    defer gf.close();
    const arch = gf.architecture();
    const tok = try tokenizer.Tokenizer.init(alloc, &gf);

    const full_ctx_cap: u32 = ctx_override orelse if (arch == .qwen4exp) 65536 else if (no_draft) 262144 else 131072;

    var state: ServerState = undefined;
    if (arch == .qwen4exp) {
        var qeng = try qwen4_engine.Qwen4Engine.init(alloc, model_path, qwen4_hsaco_path, .{
            .full_ctx_cap = full_ctx_cap,
            .ple_path = if (ple_path) |p| p.ptr else null,
            .mtp_path = if (mtp_path) |p| p.ptr else null,
            .mtp_quant_iq2_xs = mtp_quant_iq2_xs,
            .mtp_shortlist = mtp_shortlist,
            .kv_kvarn = kv_kvarn,
            .fp8_prefill = fp8_prefill,
            .spin_wait = spin_wait,
        });
        qeng.initPrefill(qwen4_prefill_hsaco_path) catch |err| {
            std.debug.print("[server] Warning: Qwen4 prefill HSACO not loaded ({}): using decode fallback\n", .{err});
        };
        try qeng.initAuxSlot();
        const has_mtp = qeng.mtp.enabled and !no_draft and mtp_depth > 0 and spec_mode != .off;
        state = ServerState{
            .alloc = alloc,
            .io = io,
            .arch = .qwen4exp,
            .qwen4 = qeng,
            .tok = tok,
            .draft = null,
            .cache = try prefix_cache.PrefixCache.init(alloc, qeng.totalStateBytes(), 0),
            .samp = try sampler.Sampler.init(alloc, qeng.n_vocab, 0),
            .verify_logits_buf = &.{},
            .n_max = @min(@max(mtp_depth, 1), 3),
            .mtp_depth = if (has_mtp) @min(mtp_depth, 3) else 0,
            .suffix_min_match = suffix_min_match,
            .spec_mode = if (has_mtp) spec_mode else .off,
            .model_name = "Qwen4-35B-A3B",
            .d_keepalive = try qeng.rt.alloc(64),
        };
    } else {
        var eng = try engine.Engine.init(alloc, model_path, hsaco_path, full_ctx_cap);
        eng.fp8_prefill = fp8_prefill;
        eng.spin_wait = spin_wait;
        if (kv_f16) {
            std.debug.print("[server] Warning: --kv-f16 is not supported (full-attention KV uses Q4_0); ignoring --kv-f16\n", .{});
        }
        var draft_opt: ?dflash2.DFlash2Draft = null;
        if (!no_draft and spec_mode != .off) {
            draft_opt = dflash2.DFlash2Draft.init(alloc, &eng, draft_path, draft_hsaco_path) catch |err| blk: {
                std.debug.print("[server] Warning: could not load draft model ({}): falling back to c1\n", .{err});
                break :blk null;
            };
        }
        try eng.initPrefill(prefill_hsaco_path);
        try eng.initAuxSlot();

        const n_vocab = eng.n_vocab_unpadded;
        state = ServerState{
            .alloc = alloc,
            .io = io,
            .arch = .inkling2_loop,
            .eng = eng,
            .qwen4 = null,
            .tok = tok,
            .draft = draft_opt,
            .cache = try prefix_cache.PrefixCache.init(alloc, eng.totalConvHistBytes(), eng.swa_cap),
            .samp = try sampler.Sampler.init(alloc, n_vocab, 0),
            .verify_logits_buf = try alloc.alloc(f32, 8 * n_vocab),
            .n_max = @min(@max(n_max, 1), 7),
            .suffix_min_match = suffix_min_match,
            .spec_mode = if (draft_opt != null) spec_mode else .off,
            .model_name = "Inkling-2-Mini",
            .d_keepalive = try eng.rt.alloc(64),
        };
    }

    const load_ms = (nowNs() - t0) / 1_000_000;
    const vram_mib = if (state.qwen4) |*q| try q.vramUsedMiB() else try state.eng.vramUsedMiB();
    std.debug.print("Loaded {s} in {d} ms | VRAM: {d} MiB | ctx={d} | spec={s} (n_max={d})\n", .{
        state.model_name,
        load_ms,
        vram_mib,
        full_ctx_cap,
        @tagName(state.spec_mode),
        state.n_max,
    });

    var ka_thread: ?std.Thread = null;
    if (builtin.os.tag == .windows) {
        ka_thread = try std.Thread.spawn(.{}, keepAliveThread, .{&state});
        std.debug.print("[wddm] 8s VRAM keep-alive thread started\n", .{});
    }

    const addr = try std.Io.net.IpAddress.parse(host, port);
    var tcp_server = try addr.listen(io, .{ .reuse_address = true });
    defer tcp_server.deinit(io);
    std.debug.print("OpenAI-compatible server listening on http://{s}:{d}\n", .{ host, port });

    while (true) {
        const stream = tcp_server.accept(io) catch |err| {
            std.debug.print("[server] accept error: {}\n", .{err});
            continue;
        };
        const t = std.Thread.spawn(.{}, handleConnection, .{ &state, stream }) catch {
            handleConnection(&state, stream);
            continue;
        };
        t.detach();
    }
}
