const std = @import("std");

/// Zero-VRAM CPU Suffix / N-gram speculative drafter.
/// Indexes `min_match`-grams (default 6) across full token history (`0..pos`)
/// for <5us exact-match draft proposals on repetitive code, JSON, and edits;
/// falls back to DFlash2 when unmatched.
pub const SuffixMatcher = struct {
    alloc: std.mem.Allocator,
    min_match: usize = 6,
    history: std.ArrayList(u32),
    map: std.AutoHashMap(u64, u32),

    pub fn init(alloc: std.mem.Allocator, min_match: usize) SuffixMatcher {
        return .{
            .alloc = alloc,
            .min_match = @max(min_match, 3),
            .history = .empty,
            .map = std.AutoHashMap(u64, u32).init(alloc),
        };
    }

    pub fn deinit(self: *SuffixMatcher) void {
        self.history.deinit(self.alloc);
        self.map.deinit();
    }

    pub fn reset(self: *SuffixMatcher) void {
        self.history.clearRetainingCapacity();
        self.map.clearRetainingCapacity();
    }

    inline fn hashSlice(slice: []const u32) u64 {
        var h: u64 = 0x9e3779b97f4a7c15;
        for (slice) |tok| {
            h = (h ^ @as(u64, tok)) *% 0xbf58476d1ce4e5b9;
            h ^= h >> 29;
        }
        return h ^ (h >> 31);
    }

    inline fn hashWithAnchor(prefix: []const u32, anchor: u32) u64 {
        var h: u64 = 0x9e3779b97f4a7c15;
        for (prefix) |tok| {
            h = (h ^ @as(u64, tok)) *% 0xbf58476d1ce4e5b9;
            h ^= h >> 29;
        }
        h = (h ^ @as(u64, anchor)) *% 0xbf58476d1ce4e5b9;
        h ^= h >> 29;
        return h ^ (h >> 31);
    }

    pub fn push(self: *SuffixMatcher, tok: u32) !void {
        try self.history.append(self.alloc, tok);
        const n = self.history.items.len;
        if (n >= self.min_match) {
            const h = hashSlice(self.history.items[n - self.min_match .. n]);
            try self.map.put(h, @intCast(n));
        }
    }

    pub fn pushSlice(self: *SuffixMatcher, tokens: []const u32) !void {
        try self.history.ensureTotalCapacity(self.alloc, self.history.items.len + tokens.len);
        for (tokens) |tok| {
            try self.push(tok);
        }
    }

    pub fn draftWithAnchor(self: *const SuffixMatcher, anchor: u32, out_drafts: []u32) usize {
        const items = self.history.items;
        const n = items.len;
        const k = self.min_match;
        if (n + 1 < k) return 0;
        const tail_prefix = items[n - (k - 1) .. n];
        const h = hashWithAnchor(tail_prefix, anchor);
        if (self.map.get(h)) |pos| {
            if (pos >= k and pos + out_drafts.len <= n) {
                const cand = items[pos - k .. pos];
                if (cand[k - 1] == anchor and std.mem.eql(u32, cand[0 .. k - 1], tail_prefix)) {
                    @memcpy(out_drafts, items[pos .. pos + out_drafts.len]);
                    return out_drafts.len;
                }
            }
        }
        return 0;
    }

    pub fn draft(self: *const SuffixMatcher, out_drafts: []u32) usize {
        const items = self.history.items;
        const n = items.len;
        const k = self.min_match;
        if (n < k) return 0;
        const tail = items[n - k .. n];
        const h = hashSlice(tail);
        if (self.map.get(h)) |pos| {
            if (pos >= k and pos + out_drafts.len <= n) {
                if (std.mem.eql(u32, items[pos - k .. pos], tail)) {
                    @memcpy(out_drafts, items[pos .. pos + out_drafts.len]);
                    return out_drafts.len;
                }
            }
        }
        return 0;
    }
};
