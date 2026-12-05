const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const hip = @import("hip.zig");
const sampler = @import("sampler.zig");

/// Phase Q0 scaffold for Qwen4-35B-A3B (`qwen4exp`) engine.
/// Full decode, Wave32 WMMA prefill, and MTP (`blk.40`) implementations are added in Phases Q1-Q3.
pub const Qwen4InitOptions = struct {
    full_ctx_cap: u32 = 65536,
    ple_path: ?[*:0]const u8 = null,
    mtp_path: ?[*:0]const u8 = null,
    mtp_quant_iq2_xs: bool = false,
    mtp_shortlist: u32 = 0,
    kv_kvarn: bool = false,
    fp8_prefill: bool = false,
    spin_wait: bool = (builtin.os.tag == .windows),
};

pub const Qwen4Engine = struct {
    alloc: std.mem.Allocator,
    cfg: gguf.Qwen4Config = .{},
    fp8_prefill: bool = false,
    spin_wait: bool = (builtin.os.tag == .windows),
    kv_kvarn: bool = false,
    n_vocab: u32 = 248320,
    pos: u32 = 0,

    pub fn vramUsedMiB(self: *const Qwen4Engine) !usize {
        _ = self;
        return 0;
    }

    pub fn resetState(self: *Qwen4Engine) !void {
        self.pos = 0;
    }

    pub fn setPos(self: *Qwen4Engine, new_pos: u32) !void {
        self.pos = new_pos;
    }

    pub fn totalStateBytes(self: *const Qwen4Engine) usize {
        _ = self;
        // 30 GDN layers * (32 * 128 * 128 * 4B state + 4 * 8192 * 4B conv) + PLE conv state ~= 63.09 MiB
        return 30 * (32 * 128 * 128 * 4 + 4 * 8192 * 4) + 12 * 2048 * 4;
    }

    pub fn saveStateHost(self: *Qwen4Engine, dst: []u8) !void {
        _ = self;
        @memset(dst, 0);
    }

    pub fn restoreStateHost(self: *Qwen4Engine, src: []const u8) !void {
        _ = self;
        _ = src;
    }

    pub fn stepToken(self: *Qwen4Engine, tok_id: u32) !u32 {
        _ = self;
        _ = tok_id;
        return error.NotImplementedYet;
    }

    pub fn stepTokenSampled(self: *Qwen4Engine, tok_id: u32, params: sampler.SamplerParams, recent: []const u32, rng_counter: u64) !u32 {
        _ = self;
        _ = tok_id;
        _ = params;
        _ = recent;
        _ = rng_counter;
        return error.NotImplementedYet;
    }

    pub fn prefill(self: *Qwen4Engine, tokens: []const u32) !u32 {
        _ = self;
        _ = tokens;
        return error.NotImplementedYet;
    }
};
