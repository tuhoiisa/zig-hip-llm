const std = @import("std");

/// Zero-VRAM CPU Suffix / N-gram speculative drafter.
/// Indexes 4-grams and 3-grams in token history for <5us draft proposals
/// on repetitive code, JSON, and edits; falls back to DSpark when unmatched.
pub const SuffixMatcher = struct {
    alloc: std.mem.Allocator,
    history: std.ArrayList(u32),
    map4: std.AutoHashMap(u64, u32),
    map3: std.AutoHashMap(u64, u32),

    pub fn init(alloc: std.mem.Allocator) SuffixMatcher {
        return .{
            .alloc = alloc,
            .history = .empty,
            .map4 = std.AutoHashMap(u64, u32).init(alloc),
            .map3 = std.AutoHashMap(u64, u32).init(alloc),
        };
    }

    pub fn deinit(self: *SuffixMatcher) void {
        self.history.deinit(self.alloc);
        self.map4.deinit();
        self.map3.deinit();
    }

    pub fn reset(self: *SuffixMatcher) void {
        self.history.clearRetainingCapacity();
        self.map4.clearRetainingCapacity();
        self.map3.clearRetainingCapacity();
    }

    inline fn hash3(a: u32, b: u32, c: u32) u64 {
        var h: u64 = @as(u64, a) *% 0x9e3779b97f4a7c15;
        h = (h ^ @as(u64, b)) *% 0xbf58476d1ce4e5b9;
        h = (h ^ @as(u64, c)) *% 0x94d049bb133111eb;
        return h ^ (h >> 31);
    }

    inline fn hash4(a: u32, b: u32, c: u32, d: u32) u64 {
        var h = hash3(a, b, c);
        h = (h ^ @as(u64, d)) *% 0x9e3779b97f4a7c15;
        return h ^ (h >> 29);
    }

    pub fn push(self: *SuffixMatcher, tok: u32) !void {
        const n = self.history.items.len;
        if (n >= 3) {
            const h3 = hash3(self.history.items[n - 3], self.history.items[n - 2], self.history.items[n - 1]);
            try self.map3.put(h3, @intCast(n));
        }
        if (n >= 4) {
            const h4 = hash4(self.history.items[n - 4], self.history.items[n - 3], self.history.items[n - 2], self.history.items[n - 1]);
            try self.map4.put(h4, @intCast(n));
        }
        try self.history.append(self.alloc, tok);
    }

    pub fn draft(self: *const SuffixMatcher, out_drafts: []u32) usize {
        const items = self.history.items;
        const n = items.len;
        if (n >= 4) {
            const h4 = hash4(items[n - 4], items[n - 3], items[n - 2], items[n - 1]);
            if (self.map4.get(h4)) |pos| {
                const avail = n - pos;
                const take = @min(out_drafts.len, avail);
                if (take == out_drafts.len) {
                    @memcpy(out_drafts, items[pos .. pos + take]);
                    return take;
                }
            }
        }
        return 0;
    }
};
