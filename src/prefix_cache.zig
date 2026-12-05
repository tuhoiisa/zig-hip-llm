const std = @import("std");
const engine = @import("engine.zig");
const engine_iface = @import("engine_iface.zig");

pub const Checkpoint = struct {
    valid: bool = false,
    len: usize = 0,
    next_tok: u32 = 0,
    conv_hist_host: []u8 = &.{},
};

pub const LookupResult = struct {
    start_pos: usize,
    exact_hit: bool,
    cached_next_tok: u32,
};

pub const PrefixCache = struct {
    alloc: std.mem.Allocator,
    cached_tokens: std.ArrayList(u32) = .empty,
    cached_next_tok: u32 = 0,
    has_cached_next_tok: bool = false,
    slots: [2]Checkpoint = .{ .{}, .{} },
    conv_bytes: usize,
    swa_cap: usize = 2048,

    pub fn init(alloc: std.mem.Allocator, conv_bytes: usize, swa_cap: usize) !PrefixCache {
        var self = PrefixCache{
            .alloc = alloc,
            .conv_bytes = conv_bytes,
            .swa_cap = swa_cap,
        };
        for (&self.slots) |*s| {
            s.conv_hist_host = try alloc.alloc(u8, conv_bytes);
        }
        return self;
    }

    pub fn deinit(self: *PrefixCache) void {
        self.cached_tokens.deinit(self.alloc);
        for (&self.slots) |*s| {
            if (s.conv_hist_host.len > 0) self.alloc.free(s.conv_hist_host);
        }
    }

    pub fn invalidate(self: *PrefixCache) void {
        self.cached_tokens.clearRetainingCapacity();
        self.has_cached_next_tok = false;
        for (&self.slots) |*s| s.valid = false;
    }

    /// Save GPU conv_hist at `prefix_len` into checkpoint slot (0 = system/prompt boundary, 1 = turn end).
    pub fn saveCheckpoint(self: *PrefixCache, eng: *engine.Engine, slot_idx: usize, prefix_len: usize, next_tok: u32) !void {
        if (slot_idx >= self.slots.len) return;
        try eng.saveConvHistHost(self.slots[slot_idx].conv_hist_host);
        self.slots[slot_idx].len = prefix_len;
        self.slots[slot_idx].next_tok = next_tok;
        self.slots[slot_idx].valid = true;
    }

    pub fn commonPrefixLen(self: *const PrefixCache, new_tokens: []const u32) usize {
        const cached = self.cached_tokens.items;
        var lcp: usize = 0;
        const max_cmp = @min(cached.len, new_tokens.len);
        while (lcp < max_cmp and cached[lcp] == new_tokens[lcp]) : (lcp += 1) {}
        return lcp;
    }

    /// Check prefix cache and prepare GPU state (either pure continuation, checkpoint restore, or full reset).
    pub fn preparePrefill(self: *PrefixCache, eng: *engine.Engine, new_tokens: []const u32) !LookupResult {
        const cached = self.cached_tokens.items;
        const raw_lcp = self.commonPrefixLen(new_tokens);
        // Cap prefix reuse to min(lcp, new_tokens.len - 1) so at least the final prompt token
        // is freshly evaluated, guaranteeing fresh d_logits and d_p_taps for both T=0 and T>0.
        const lcp = if (new_tokens.len > 1) @min(raw_lcp, new_tokens.len - 1) else 0;

        // Pure continuation: new prompt starts with the entire cached_tokens sequence
        if (lcp == cached.len and cached.len > 0 and new_tokens.len > cached.len) {
            std.debug.print("[prefix-cache] hit {d}/{d} tokens (prefilling {d} new tokens)\n", .{
                lcp,
                new_tokens.len,
                new_tokens.len - lcp,
            });
            return .{
                .start_pos = lcp,
                .exact_hit = false,
                .cached_next_tok = 0,
            };
        }

        // Branching hit via checkpoint slots (valid iff (cached_len - s.len) <= (swa_cap - 1024) so SWA-1024 ring is intact)
        const swa_slack: usize = if (self.swa_cap > 1024) self.swa_cap - 1024 else 0;
        var best_slot: ?usize = null;
        var best_len: usize = 0;
        for (self.slots, 0..) |s, idx| {
            if (!s.valid or s.len == 0) continue;
            if (s.len <= lcp and s.len < new_tokens.len and (cached.len - s.len) <= swa_slack) {
                if (s.len > best_len) {
                    best_len = s.len;
                    best_slot = idx;
                }
            }
        }

        if (best_slot) |si| {
            try eng.restoreConvHistHost(self.slots[si].conv_hist_host);
            try eng.setPos(@intCast(best_len));
            std.debug.print("[prefix-cache] hit {d}/{d} tokens via slot {d} (prefilling {d} new tokens)\n", .{
                best_len,
                new_tokens.len,
                si,
                new_tokens.len - best_len,
            });
            return .{
                .start_pos = best_len,
                .exact_hit = false,
                .cached_next_tok = 0,
            };
        }

        // Miss: full reset
        try eng.resetState();
        self.invalidate();
        return .{
            .start_pos = 0,
            .exact_hit = false,
            .cached_next_tok = 0,
        };
    }

    pub fn updateCachedTokens(self: *PrefixCache, tokens: []const u32, next_tok: u32) !void {
        self.cached_tokens.clearRetainingCapacity();
        try self.cached_tokens.appendSlice(self.alloc, tokens);
        self.cached_next_tok = next_tok;
        self.has_cached_next_tok = true;
    }

    /// Save GPU recurrent state (Inkling conv_hist or Qwen4 63.09 MiB GDN+PLE) into host checkpoint slot.
    pub fn saveCheckpointAny(self: *PrefixCache, eng: engine_iface.AnyEngine, slot_idx: usize, prefix_len: usize, next_tok: u32) !void {
        if (slot_idx >= self.slots.len) return;
        try eng.saveStateHost(self.slots[slot_idx].conv_hist_host);
        self.slots[slot_idx].len = prefix_len;
        self.slots[slot_idx].next_tok = next_tok;
        self.slots[slot_idx].valid = true;
    }

    /// Architecture-agnostic prefix cache lookup & state restore (supports Qwen4 full QSA + 63.09 MiB GDN+PLE).
    pub fn preparePrefillAny(self: *PrefixCache, eng: engine_iface.AnyEngine, new_tokens: []const u32) !LookupResult {
        const cached = self.cached_tokens.items;
        const raw_lcp = self.commonPrefixLen(new_tokens);
        const lcp = if (new_tokens.len > 1) @min(raw_lcp, new_tokens.len - 1) else 0;

        if (lcp == cached.len and cached.len > 0 and new_tokens.len > cached.len) {
            std.debug.print("[prefix-cache] hit {d}/{d} tokens (prefilling {d} new tokens)\n", .{
                lcp, new_tokens.len, new_tokens.len - lcp,
            });
            return .{ .start_pos = lcp, .exact_hit = false, .cached_next_tok = 0 };
        }

        // For Qwen4 (swa_cap == 0, full QSA KV + host-pinned GDN+PLE checkpoint), any s.len <= lcp is valid.
        const unlimited_slack = (self.swa_cap == 0);
        const swa_slack: usize = if (self.swa_cap > 1024) self.swa_cap - 1024 else 0;
        var best_slot: ?usize = null;
        var best_len: usize = 0;
        for (self.slots, 0..) |s, idx| {
            if (!s.valid or s.len == 0) continue;
            const slack_ok = unlimited_slack or ((cached.len - s.len) <= swa_slack);
            if (s.len <= lcp and s.len < new_tokens.len and slack_ok) {
                if (s.len > best_len) {
                    best_len = s.len;
                    best_slot = idx;
                }
            }
        }

        if (best_slot) |si| {
            try eng.restoreStateHost(self.slots[si].conv_hist_host);
            try eng.setPos(@intCast(best_len));
            std.debug.print("[prefix-cache] hit {d}/{d} tokens via slot {d} (prefilling {d} new tokens)\n", .{
                best_len, new_tokens.len, si, new_tokens.len - best_len,
            });
            return .{ .start_pos = best_len, .exact_hit = false, .cached_next_tok = 0 };
        }

        try eng.resetState();
        self.invalidate();
        return .{ .start_pos = 0, .exact_hit = false, .cached_next_tok = 0 };
    }
};
