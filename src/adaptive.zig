const std = @import("std");

pub const SpecMode = enum {
    auto,
    dflash2,
    off,
};

pub const Mode = enum {
    dflash2,
    c1,
};

pub const AdaptiveController = struct {
    spec_mode: SpecMode,
    mode: Mode,
    accept_history: [6]u8 = @splat(0),
    hist_count: usize = 0,
    hist_idx: usize = 0,
    cooldown_remaining: usize = 0,
    current_backoff: usize = 32,
    zero_accept_demotions: usize = 0,
    disabled_for_turn: bool = false,
    tail_buf: [16]u8 = @splat(0),
    tail_len: usize = 0,

    pub fn init(spec_mode: SpecMode, has_draft: bool) AdaptiveController {
        const effective_mode: SpecMode = if (!has_draft) .off else spec_mode;
        return .{
            .spec_mode = effective_mode,
            .mode = if (effective_mode == .off) .c1 else .dflash2,
        };
    }

    pub fn resetForTurn(self: *AdaptiveController) void {
        self.mode = if (self.spec_mode == .off) .c1 else .dflash2;
        self.hist_count = 0;
        self.hist_idx = 0;
        self.cooldown_remaining = 0;
        self.current_backoff = 32;
        self.zero_accept_demotions = 0;
        self.disabled_for_turn = false;
        self.tail_len = 0;
    }

    pub fn recordVerifyStep(self: *AdaptiveController, accepted: usize, n_max: usize) void {
        self.accept_history[self.hist_idx] = @intCast(@min(accepted, 255));
        self.hist_idx = (self.hist_idx + 1) % self.accept_history.len;
        if (self.hist_count < self.accept_history.len) {
            self.hist_count += 1;
        }

        if (self.spec_mode != .auto or self.mode != .dflash2 or self.hist_count < self.accept_history.len) {
            return;
        }

        var sum: usize = 0;
        for (self.accept_history) |v| sum += v;
        const denom = self.accept_history.len * n_max;
        if (denom > 0 and sum * 100 >= 35 * denom) {
            self.current_backoff = 32;
        }
        if (denom > 0 and sum * 100 < 30 * denom) {
            const pct = (@as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(denom))) * 100.0;
            if (sum == 0) self.zero_accept_demotions += 1;
            if (self.zero_accept_demotions >= 2) {
                self.disabled_for_turn = true;
                std.debug.print("[adaptive] dflash2 -> c1 (mean_accept=0/{d} = 0.0%, latched for turn)\n", .{denom});
            } else {
                std.debug.print("[adaptive] dflash2 -> c1 (mean_accept={d}/{d} = {d:.1}%, cooldown={d})\n", .{
                    sum,
                    denom,
                    pct,
                    self.current_backoff,
                });
            }
            self.mode = .c1;
            self.cooldown_remaining = self.current_backoff;
            self.current_backoff = @min(self.current_backoff * 2, 128);
            self.hist_count = 0;
            self.hist_idx = 0;
        }
    }

    fn pushTailAndCheckCue(self: *AdaptiveController, piece: []const u8) bool {
        for (piece) |b| {
            if (self.tail_len < self.tail_buf.len) {
                self.tail_buf[self.tail_len] = b;
                self.tail_len += 1;
            } else {
                std.mem.copyForwards(u8, self.tail_buf[0 .. self.tail_buf.len - 1], self.tail_buf[1..]);
                self.tail_buf[self.tail_buf.len - 1] = b;
            }
        }
        const tail = self.tail_buf[0..self.tail_len];
        const cues = [_][]const u8{
            "```",
            "{",
            "[",
            "def ",
            "fn ",
            "const ",
            ";",
            "\n    ",
        };
        for (cues) |cue| {
            if (std.mem.indexOf(u8, tail, cue) != null) return true;
        }
        return false;
    }

    /// Called after each c1 token. Returns true if adaptive gate promotes c1 -> dflash2
    /// (caller must reset DFlash2 SWA-2048 KV cache and run 1 M=1 tap capture before drafting).
    pub fn onC1Token(self: *AdaptiveController, token_bytes: []const u8) bool {
        if (self.spec_mode != .auto or self.mode != .c1 or self.disabled_for_turn) return false;
        if (self.cooldown_remaining > 0) {
            self.cooldown_remaining -= 1;
        }
        const cue = self.pushTailAndCheckCue(token_bytes);
        if (self.cooldown_remaining == 0 or cue) {
            const reason: []const u8 = if (cue) "code cue" else "cooldown";
            std.debug.print("[adaptive] c1 -> dflash2 ({s})\n", .{reason});
            self.mode = .dflash2;
            self.hist_count = 0;
            self.hist_idx = 0;
            self.tail_len = 0;
            return true;
        }
        return false;
    }
};
