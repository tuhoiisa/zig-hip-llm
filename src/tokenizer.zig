const std = @import("std");
const gguf = @import("gguf.zig");

pub const Tokenizer = struct {
    tokens: []const []const u8,
    token_to_id: std.StringHashMap(u32),
    merges: std.StringHashMap(u32), // "tokA tokB" -> rank
    eos_id: u32,
    pad_id: u32,
    allocator: std.mem.Allocator,
    byte_to_unicode: [256][]const u8,
    unicode_to_byte: std.StringHashMap(u8),

    pub fn init(allocator: std.mem.Allocator, gf: *const gguf.GgufFile) !Tokenizer {
        const tokens_val = gf.kv_map.get("tokenizer.ggml.tokens") orelse return error.MissingTokens;
        const tokens = switch (tokens_val) {
            .array_str => |arr| arr,
            else => return error.InvalidTokensType,
        };

        var token_to_id = std.StringHashMap(u32).init(allocator);
        try token_to_id.ensureTotalCapacity(@intCast(tokens.len));
        for (tokens, 0..) |tok, idx| {
            try token_to_id.put(tok, @intCast(idx));
        }

        var merges = std.StringHashMap(u32).init(allocator);
        if (gf.kv_map.get("tokenizer.ggml.merges")) |mval| {
            switch (mval) {
                .array_str => |arr| {
                    try merges.ensureTotalCapacity(@intCast(arr.len));
                    for (arr, 0..) |m, rank| {
                        try merges.put(m, @intCast(rank));
                    }
                },
                else => {},
            }
        }

        const eos_id: u32 = if (gf.kv_map.get("tokenizer.ggml.eos_token_id")) |v| switch (v) {
            .u32 => |x| x,
            .i32 => |x| @intCast(x),
            else => 200006,
        } else 200006;

        const pad_id: u32 = if (gf.kv_map.get("tokenizer.ggml.padding_token_id")) |v| switch (v) {
            .u32 => |x| x,
            .i32 => |x| @intCast(x),
            else => 199999,
        } else 199999;

        // Build GPT-2 byte-level BPE mapping
        var b2u: [256][]const u8 = undefined;
        var u2b = std.StringHashMap(u8).init(allocator);
        var extra: u21 = 256;
        for (0..256) |b| {
            const is_direct = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF);
            const cp: u21 = if (is_direct) @intCast(b) else blk: {
                const c = extra;
                extra += 1;
                break :blk c;
            };
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
            const s = try allocator.dupe(u8, buf[0..n]);
            b2u[b] = s;
            try u2b.put(s, @intCast(b));
        }

        return .{
            .tokens = tokens,
            .token_to_id = token_to_id,
            .merges = merges,
            .eos_id = eos_id,
            .pad_id = pad_id,
            .allocator = allocator,
            .byte_to_unicode = b2u,
            .unicode_to_byte = u2b,
        };
    }

    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        // Simple GPT-2 byte-level BPE encode (single chunk for short prompts; pre-tokenize on whitespace/newlines)
        var out: std.ArrayList(u32) = .empty;
        var i: usize = 0;
        while (i < text.len) {
            // Split into chunks: optional leading space + word/non-space, or single newline/punct
            var end = i + 1;
            if (text[i] == ' ' and end < text.len and text[end] != ' ' and text[end] != '\n') {
                end += 1;
                while (end < text.len and isWordChar(text[end])) : (end += 1) {}
            } else if (isWordChar(text[i])) {
                while (end < text.len and isWordChar(text[end])) : (end += 1) {}
            }
            try self.encodeChunk(allocator, text[i..end], &out);
            i = end;
        }
        return out.toOwnedSlice(allocator);
    }

    fn isWordChar(c: u8) bool {
        return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
    }

    fn encodeChunk(self: *const Tokenizer, allocator: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        var syms: std.ArrayList([]const u8) = .empty;
        defer syms.deinit(allocator);
        for (chunk) |b| {
            try syms.append(allocator, self.byte_to_unicode[b]);
        }

        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;
            for (0..syms.items.len - 1) |idx| {
                const pair = try std.fmt.allocPrint(allocator, "{s} {s}", .{ syms.items[idx], syms.items[idx + 1] });
                defer allocator.free(pair);
                if (self.merges.get(pair)) |r| {
                    if (r < best_rank) {
                        best_rank = r;
                        best_idx = idx;
                    }
                }
            }
            if (best_idx) |idx| {
                const merged = try std.fmt.allocPrint(allocator, "{s}{s}", .{ syms.items[idx], syms.items[idx + 1] });
                syms.items[idx] = merged;
                _ = syms.orderedRemove(idx + 1);
            } else {
                break;
            }
        }

        for (syms.items) |s| {
            if (self.token_to_id.get(s)) |id| {
                try out.append(allocator, id);
            }
        }
    }

    pub fn decodeToken(self: *const Tokenizer, allocator: std.mem.Allocator, id: u32) ![]u8 {
        if (id >= self.tokens.len) return try allocator.dupe(u8, "");
        const raw = self.tokens[id];
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < raw.len) {
            const len = std.unicode.utf8ByteSequenceLength(raw[i]) catch 1;
            const end = @min(i + len, raw.len);
            const slice = raw[i..end];
            if (self.unicode_to_byte.get(slice)) |b| {
                try out.append(allocator, b);
            } else {
                try out.appendSlice(allocator, slice);
            }
            i = end;
        }
        return out.toOwnedSlice(allocator);
    }
};
