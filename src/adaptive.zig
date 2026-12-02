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
    ema_accept: f32 = 0.50,
    steps_in_mode: usize = 0,
    cooldown_remaining: usize = 0,
    current_backoff: usize = 48,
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
        self.ema_accept = 0.50;
        self.steps_in_mode = 0;
        self.cooldown_remaining = 0;
        self.current_backoff = 48;
        self.zero_accept_demotions = 0;
        self.disabled_for_turn = false;
        self.tail_len = 0;
    }

    pub fn recordVerifyStep(self: *AdaptiveController, accepted: usize, n_max: usize) void {
        if (n_max == 0) return;
        const rate: f32 = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(n_max));
        self.ema_accept = 0.25 * rate + 0.75 * self.ema_accept;
        self.steps_in_mode += 1;

        if (self.spec_mode != .auto or self.mode != .dflash2 or self.steps_in_mode < 6) {
            return;
        }

        if (self.ema_accept >= 0.35) {
            self.current_backoff = 48;
        }
        if (self.ema_accept < 0.28) {
            if (self.ema_accept < 0.05) self.zero_accept_demotions += 1;
            if (self.zero_accept_demotions >= 2) {
                self.disabled_for_turn = true;
                std.debug.print("[adaptive] dflash2 -> c1 (ema_accept={d:.1}%, latched for turn)\n", .{self.ema_accept * 100.0});
            } else {
                std.debug.print("[adaptive] dflash2 -> c1 (ema_accept={d:.1}%, cooldown={d})\n", .{
                    self.ema_accept * 100.0,
                    self.current_backoff,
                });
            }
            self.mode = .c1;
            self.cooldown_remaining = self.current_backoff;
            self.current_backoff = @min(self.current_backoff * 2, 192);
            self.steps_in_mode = 0;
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
            "fn ",
            "def ",
            "import ",
            "\"arguments\"",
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
            self.ema_accept = 0.40;
            self.steps_in_mode = 0;
            self.tail_len = 0;
            return true;
        }
        return false;
    }
};
