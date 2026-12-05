const std = @import("std");
const gguf = @import("gguf.zig");
const inkling = @import("engine.zig");
const qwen4 = @import("qwen4_engine.zig");
const sampler = @import("sampler.zig");

/// Zero-overhead tagged union wrapping both Inkling-2-Mini (`inkling2_loop`)
/// and Qwen4-35B-A3B (`qwen4exp`) engines without altering `InklingEngine`.
pub const AnyEngine = union(enum) {
    inkling: *inkling.Engine,
    qwen4: *qwen4.Qwen4Engine,

    pub fn arch(self: AnyEngine) gguf.ModelArch {
        return switch (self) {
            .inkling => .inkling2_loop,
            .qwen4 => .qwen4exp,
        };
    }

    pub fn nVocab(self: AnyEngine) u32 {
        return switch (self) {
            .inkling => |e| e.n_vocab_unpadded,
            .qwen4 => |e| e.n_vocab,
        };
    }

    pub fn vramUsedMiB(self: AnyEngine) !usize {
        return switch (self) {
            .inkling => |e| try e.vramUsedMiB(),
            .qwen4 => |e| try e.vramUsedMiB(),
        };
    }

    pub fn resetState(self: AnyEngine) !void {
        switch (self) {
            .inkling => |e| try e.resetState(),
            .qwen4 => |e| try e.resetState(),
        }
    }

    pub fn setPos(self: AnyEngine, new_pos: u32) !void {
        switch (self) {
            .inkling => |e| try e.setPos(new_pos),
            .qwen4 => |e| try e.setPos(new_pos),
        }
    }

    pub fn totalStateBytes(self: AnyEngine) usize {
        return switch (self) {
            .inkling => |e| e.totalConvHistBytes(),
            .qwen4 => |e| e.totalStateBytes(),
        };
    }

    pub fn saveStateHost(self: AnyEngine, dst: []u8) !void {
        switch (self) {
            .inkling => |e| try e.saveConvHistHost(dst),
            .qwen4 => |e| try e.saveStateHost(dst),
        }
    }

    pub fn restoreStateHost(self: AnyEngine, src: []const u8) !void {
        switch (self) {
            .inkling => |e| try e.restoreConvHistHost(src),
            .qwen4 => |e| try e.restoreStateHost(src),
        }
    }

    pub fn stepToken(self: AnyEngine, tok_id: u32) !u32 {
        return switch (self) {
            .inkling => |e| try e.stepToken(tok_id),
            .qwen4 => |e| try e.stepToken(tok_id),
        };
    }

    pub fn stepTokenSampled(
        self: AnyEngine,
        tok_id: u32,
        params: sampler.SamplerParams,
        recent: []const u32,
        rng_counter: u64,
    ) !u32 {
        return switch (self) {
            .inkling => |e| try e.stepTokenSampled(tok_id, params, recent, rng_counter),
            .qwen4 => |e| try e.stepTokenSampled(tok_id, params, recent, rng_counter),
        };
    }

    pub fn prefill(self: AnyEngine, tokens: []const u32) !u32 {
        return switch (self) {
            .inkling => |e| try e.prefill(tokens),
            .qwen4 => |e| try e.prefill(tokens),
        };
    }
};
