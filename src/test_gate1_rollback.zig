const std = @import("std");
const gguf = @import("gguf.zig");
const tokenizer = @import("tokenizer.zig");
const engine = @import("engine.zig");
const dspark = @import("dspark.zig");

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var gf = try gguf.GgufFile.open(alloc, "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf");
    defer gf.close();
    const tok = try tokenizer.Tokenizer.init(alloc, &gf);

    var eng = try engine.Engine.init(alloc, "models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf", "kernels/inkling_decode.hsaco", 262144);
    try eng.initPrefill("kernels/inkling_prefill.hsaco");
    const dk = try dspark.DsparkKernels.load(&eng.rt, "kernels/dspark.hsaco");

    const prompt_ids = try tok.encode(alloc, "Write a detailed technical explanation of how RDNA 4 Wave64 GEMV kernels achieve high GDDR6 memory bandwidth on AMD Radeon RX 9060 XT:");
    const gen_len: usize = 64;

    // 1. Plain single-token decode (stepToken)
    try eng.resetState();
    var ref_dec: [gen_len]u32 = undefined;
    ref_dec[0] = try eng.prefill(prompt_ids);
    for (1..gen_len) |i| ref_dec[i] = try eng.stepToken(ref_dec[i - 1]);

    // 2. Plain M=1 runBlock decode
    try eng.resetState();
    var ref_rb1: [gen_len]u32 = undefined;
    var pos1: u32 = 0;
    if (prompt_ids.len > 1) {
        _ = try eng.prefill(prompt_ids[0 .. prompt_ids.len - 1]);
        pos1 = @intCast(prompt_ids.len - 1);
    }
    var out1: [1]u32 = undefined;
    try eng.runBlock(pos1, prompt_ids[pos1..], false, dk.gemm_q6_k_m8, &out1);
    ref_rb1[0] = out1[0];
    pos1 += 1;
    for (1..gen_len) |i| {
        try eng.runBlock(pos1, &[_]u32{ref_rb1[i - 1]}, false, dk.gemm_q6_k_m8, &out1);
        ref_rb1[i] = out1[0];
        pos1 += 1;
    }

    // 3. Dummy/Oracle speculative verify with forced partial acceptances (0, 1, 3, 7)
    try eng.resetState();
    var spec_out: [gen_len]u32 = undefined;
    var cur_pos: u32 = 0;
    if (prompt_ids.len > 1) {
        _ = try eng.prefill(prompt_ids[0 .. prompt_ids.len - 1]);
        cur_pos = @intCast(prompt_ids.len - 1);
    }
    try eng.runBlock(cur_pos, prompt_ids[cur_pos..], false, dk.gemm_q6_k_m8, &out1);
    cur_pos += 1;
    var anchor: u32 = out1[0];
    var generated: usize = 0;
    spec_out[generated] = anchor;
    generated += 1;

    const pattern = [_]usize{ 0, 1, 3, 7 };
    var step_idx: usize = 0;
    while (generated < gen_len) : (step_idx += 1) {
        const want_accept = pattern[step_idx % pattern.len];
        var drafts: [7]u32 = undefined;
        for (0..7) |j| {
            if (j < want_accept and generated + j < gen_len) {
                drafts[j] = ref_rb1[generated + j];
            } else {
                drafts[j] = 99999; // guaranteed mismatch
            }
        }
        var block_in: [8]u32 = undefined;
        block_in[0] = anchor;
        for (0..7) |j| block_in[j + 1] = drafts[j];

        try eng.snapshotConvHist();
        var verify_out: [8]u32 = undefined;
        try eng.runBlock(cur_pos, &block_in, false, dk.gemm_q6_k_m8, &verify_out);

        var n_accept: usize = 0;
        while (n_accept < 7 and verify_out[n_accept] == drafts[n_accept]) : (n_accept += 1) {}
        for (0..n_accept) |j| {
            if (generated < gen_len) {
                spec_out[generated] = drafts[j];
                generated += 1;
            }
        }
        const bonus = verify_out[n_accept];
        if (generated < gen_len) {
            spec_out[generated] = bonus;
            generated += 1;
        }
        if (n_accept < 7) {
            try eng.restoreConvHist();
            try eng.runBlock(cur_pos, block_in[0 .. n_accept + 1], false, null, null);
        }
        cur_pos += @intCast(n_accept + 1);
        anchor = bonus;
    }

    var match_dec: usize = 0;
    var match_rb1: usize = 0;
    for (0..gen_len) |i| {
        if (spec_out[i] == ref_dec[i]) match_dec += 1;
        if (spec_out[i] == ref_rb1[i]) match_rb1 += 1;
    }
    std.debug.print("Gate 1 Parity: spec vs runBlock(M=1) = {d}/{d} | spec vs stepToken = {d}/{d}\n", .{
        match_rb1, gen_len, match_dec, gen_len,
    });
    if (match_rb1 != gen_len) std.process.exit(1);
}
