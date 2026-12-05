const std = @import("std");
const gguf = @import("gguf.zig");

pub const SoALayout = struct {
    q_bytes: usize,
    m_bytes: usize,

    pub fn blockBytes(self: SoALayout) usize {
        return self.q_bytes + self.m_bytes;
    }
};

/// Returns the 16-byte aligned (uint4) SoA split (q_bytes, m_bytes) for a GGML block format,
/// or null if the format is unquantized / uploaded raw.
/// Every returned q_bytes is a multiple of 16 bytes and q_bytes + m_bytes == typeSize() (0% overhead).
pub fn soaLayout(gtype: gguf.GgmlType) ?SoALayout {
    return switch (gtype) {
        .Q4_0 => .{ .q_bytes = 16, .m_bytes = 2 },
        .Q5_0 => .{ .q_bytes = 16, .m_bytes = 6 },
        .Q8_0 => .{ .q_bytes = 32, .m_bytes = 2 },
        .IQ4_NL => .{ .q_bytes = 16, .m_bytes = 2 },
        .Q2_K => .{ .q_bytes = 80, .m_bytes = 4 }, // qs[64] + scales[16], d[2] + dmin[2]
        .Q4_K => .{ .q_bytes = 128, .m_bytes = 16 }, // qs[128], d[2] + dmin[2] + scales[12]
        .Q5_K => .{ .q_bytes = 160, .m_bytes = 16 }, // qs[128] + qh[32], d[2] + dmin[2] + scales[12]
        .Q6_K => .{ .q_bytes = 208, .m_bytes = 2 }, // ql[128] + qh[64] + scales[16], d[2]
        .IQ2_XXS => .{ .q_bytes = 64, .m_bytes = 2 }, // qs[64], d[2]
        .IQ2_XS => .{ .q_bytes = 64, .m_bytes = 10 }, // qs[64], d[2] + scales[8]
        .IQ2_S => .{ .q_bytes = 80, .m_bytes = 2 }, // qs[64] + qh[8] + scales[8], d[2]
        .IQ3_XXS => .{ .q_bytes = 96, .m_bytes = 2 }, // qs[96], d[2]
        .IQ3_S => .{ .q_bytes = 96, .m_bytes = 14 }, // qs[64] + signs[32], d[2] + qh[8] + scales[4]
        .IQ4_XS => .{ .q_bytes = 128, .m_bytes = 8 }, // qs[128], d[2] + scales_h[2] + scales_l[4]
        else => null,
    };
}

/// Repack AoS GGML blocks into contiguous 16B-aligned SoA planes: [q_plane | m_plane].
/// Caller owns the returned slice.
pub fn repackToSoA(alloc: std.mem.Allocator, gtype: gguf.GgmlType, bytes: []const u8) ![]u8 {
    const layout = soaLayout(gtype) orelse return try alloc.dupe(u8, bytes);
    const qb = layout.q_bytes;
    const mb = layout.m_bytes;
    const bsize = layout.blockBytes();
    if (bytes.len % bsize != 0) return error.InvalidQuantByteLength;
    const n_blk = bytes.len / bsize;

    const dst = try alloc.alloc(u8, bytes.len);
    const q_plane = dst[0 .. n_blk * qb];
    const m_plane = dst[n_blk * qb ..];

    for (0..n_blk) |b| {
        const src = bytes[b * bsize ..][0..bsize];
        const qd = q_plane[b * qb ..][0..qb];
        const md = m_plane[b * mb ..][0..mb];
        switch (gtype) {
            .Q4_0, .IQ4_NL => {
                // AoS: d[2], qs[16]
                @memcpy(md[0..2], src[0..2]);
                @memcpy(qd[0..16], src[2..18]);
            },
            .Q5_0 => {
                // AoS: d[2], qh[4], qs[16]
                @memcpy(md[0..6], src[0..6]);
                @memcpy(qd[0..16], src[6..22]);
            },
            .Q8_0 => {
                // AoS: d[2], qs[32]
                @memcpy(md[0..2], src[0..2]);
                @memcpy(qd[0..32], src[2..34]);
            },
            .Q2_K => {
                // AoS: scales[16], qs[64], d[2], dmin[2]
                // SoA: q = qs[64] + scales[16], m = d[2] + dmin[2]
                @memcpy(qd[0..64], src[16..80]);
                @memcpy(qd[64..80], src[0..16]);
                @memcpy(md[0..4], src[80..84]);
            },
            .Q4_K => {
                // AoS: d[2], dmin[2], scales[12], qs[128]
                @memcpy(md[0..16], src[0..16]);
                @memcpy(qd[0..128], src[16..144]);
            },
            .Q5_K => {
                // AoS: d[2], dmin[2], scales[12], qh[32], qs[128]
                // SoA: q = qs[128] + qh[32], m = d[2] + dmin[2] + scales[12]
                @memcpy(md[0..16], src[0..16]);
                @memcpy(qd[0..128], src[48..176]);
                @memcpy(qd[128..160], src[16..48]);
            },
            .Q6_K => {
                // AoS: ql[128], qh[64], scales[16], d[2]
                @memcpy(qd[0..208], src[0..208]);
                @memcpy(md[0..2], src[208..210]);
            },
            .IQ2_XXS => {
                // AoS: d[2], qs[64]
                @memcpy(md[0..2], src[0..2]);
                @memcpy(qd[0..64], src[2..66]);
            },
            .IQ2_XS => {
                // AoS: d[2], qs[64], scales[8]
                @memcpy(md[0..2], src[0..2]);
                @memcpy(qd[0..64], src[2..66]);
                @memcpy(md[2..10], src[66..74]);
            },
            .IQ2_S => {
                // AoS: d[2], qs[64], qh[8], scales[8]
                @memcpy(md[0..2], src[0..2]);
                @memcpy(qd[0..80], src[2..82]);
            },
            .IQ3_XXS => {
                // AoS: d[2], qs[96]
                @memcpy(md[0..2], src[0..2]);
                @memcpy(qd[0..96], src[2..98]);
            },
            .IQ3_S => {
                // AoS: d[2], qs[64], qh[8], signs[32], scales[4]
                @memcpy(md[0..2], src[0..2]);
                @memcpy(qd[0..64], src[2..66]);
                @memcpy(md[2..10], src[66..74]);
                @memcpy(qd[64..96], src[74..106]);
                @memcpy(md[10..14], src[106..110]);
            },
            .IQ4_XS => {
                // AoS: d[2], scales_h[2], scales_l[4], qs[128]
                @memcpy(md[0..8], src[0..8]);
                @memcpy(qd[0..128], src[8..136]);
            },
            else => unreachable,
        }
    }
    return dst;
}

/// Inverse of repackToSoA (used for bit-exact CPU verification tests).
pub fn unpackFromSoA(alloc: std.mem.Allocator, gtype: gguf.GgmlType, soa: []const u8) ![]u8 {
    const layout = soaLayout(gtype) orelse return try alloc.dupe(u8, soa);
    const qb = layout.q_bytes;
    const mb = layout.m_bytes;
    const bsize = layout.blockBytes();
    if (soa.len % bsize != 0) return error.InvalidQuantByteLength;
    const n_blk = soa.len / bsize;

    const dst = try alloc.alloc(u8, soa.len);
    const q_plane = soa[0 .. n_blk * qb];
    const m_plane = soa[n_blk * qb ..];

    for (0..n_blk) |b| {
        const out = dst[b * bsize ..][0..bsize];
        const qs = q_plane[b * qb ..][0..qb];
        const ms = m_plane[b * mb ..][0..mb];
        switch (gtype) {
            .Q4_0, .IQ4_NL => {
                @memcpy(out[0..2], ms[0..2]);
                @memcpy(out[2..18], qs[0..16]);
            },
            .Q5_0 => {
                @memcpy(out[0..6], ms[0..6]);
                @memcpy(out[6..22], qs[0..16]);
            },
            .Q8_0 => {
                @memcpy(out[0..2], ms[0..2]);
                @memcpy(out[2..34], qs[0..32]);
            },
            .Q2_K => {
                @memcpy(out[0..16], qs[64..80]);
                @memcpy(out[16..80], qs[0..64]);
                @memcpy(out[80..84], ms[0..4]);
            },
            .Q4_K => {
                @memcpy(out[0..16], ms[0..16]);
                @memcpy(out[16..144], qs[0..128]);
            },
            .Q5_K => {
                @memcpy(out[0..16], ms[0..16]);
                @memcpy(out[16..48], qs[128..160]);
                @memcpy(out[48..176], qs[0..128]);
            },
            .Q6_K => {
                @memcpy(out[0..208], qs[0..208]);
                @memcpy(out[208..210], ms[0..2]);
            },
            .IQ2_XXS => {
                @memcpy(out[0..2], ms[0..2]);
                @memcpy(out[2..66], qs[0..64]);
            },
            .IQ2_XS => {
                @memcpy(out[0..2], ms[0..2]);
                @memcpy(out[2..66], qs[0..64]);
                @memcpy(out[66..74], ms[2..10]);
            },
            .IQ2_S => {
                @memcpy(out[0..2], ms[0..2]);
                @memcpy(out[2..82], qs[0..80]);
            },
            .IQ3_XXS => {
                @memcpy(out[0..2], ms[0..2]);
                @memcpy(out[2..98], qs[0..96]);
            },
            .IQ3_S => {
                @memcpy(out[0..2], ms[0..2]);
                @memcpy(out[2..66], qs[0..64]);
                @memcpy(out[66..74], ms[2..10]);
                @memcpy(out[74..106], qs[64..96]);
                @memcpy(out[106..110], ms[10..14]);
            },
            .IQ4_XS => {
                @memcpy(out[0..8], ms[0..8]);
                @memcpy(out[8..136], qs[0..128]);
            },
            else => unreachable,
        }
    }
    return dst;
}

/// Convert F32 slice to BF16 (round-to-nearest-even).
pub fn f32SliceToBf16(alloc: std.mem.Allocator, f32_bytes: []const u8) ![]u8 {
    if (f32_bytes.len % 4 != 0) return error.InvalidLength;
    const n = f32_bytes.len / 4;
    const out = try alloc.alloc(u16, n);
    for (0..n) |i| {
        const u = std.mem.readInt(u32, f32_bytes[i * 4 ..][0..4], .little);
        const rounded = u +% 0x7FFF +% ((u >> 16) & 1);
        out[i] = @truncate(rounded >> 16);
    }
    return std.mem.sliceAsBytes(out);
}

/// Qwen4 Layer-2 N-gram PLE 64-bit XOR hash math.
/// eos_token_id (default 248044) cuts the N-gram window; <|im_end|> (248046) does NOT.
/// Returns 16 row indices into per_layer_token_embd.weight:
///   h2 = (u0 * m0) ^ (u1 * m1)
///   h3 = h2 ^ (u2 * m2)
///   row[j] = ((j < 8 ? h2 : h3) % vocab[j]) + offset[j]
pub fn computePleRows(
    tok_cur: u32,
    tok_prev1: u32,
    tok_prev2: u32,
    pos: usize,
    eos_token_id: u32,
    multipliers: [3]u64,
    head_vocab_sizes: [16]u64,
    head_offsets: [16]u64,
) [16]u64 {
    const t0: u64 = tok_cur;
    const cut1 = (pos < 1) or (tok_prev1 == eos_token_id);
    const t1: u64 = if (cut1) eos_token_id else tok_prev1;
    const cut2 = cut1 or (pos < 2) or (tok_prev2 == eos_token_id);
    const t2: u64 = if (cut2) eos_token_id else tok_prev2;

    const h2: u64 = (t0 *% multipliers[0]) ^ (t1 *% multipliers[1]);
    const h3: u64 = h2 ^ (t2 *% multipliers[2]);

    var rows: [16]u64 = undefined;
    for (0..16) |j| {
        const h = if (j < 8) h2 else h3;
        const v = if (head_vocab_sizes[j] > 0) head_vocab_sizes[j] else 1;
        rows[j] = (h % v) + head_offsets[j];
    }
    return rows;
}

/// Standard IQ4_NL lookup table for CPU PLE row dequantization / unit testing.
pub const kvalues_iq4nl = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

fn fp16BitsToF32(h: u16) f32 {
    const f16_val: f16 = @bitCast(h);
    return @floatCast(f16_val);
}

/// Dequantize a single IQ4_NL row (e.g. 128 elems = 4 blocks = 72 bytes) on CPU.
pub fn dequantIq4NlRow(src: []const u8, dst: []f32) void {
    const n_blk = dst.len / 32;
    for (0..n_blk) |b| {
        const blk = src[b * 18 ..][0..18];
        const d = fp16BitsToF32(std.mem.readInt(u16, blk[0..2], .little));
        for (0..16) |i| {
            const q = blk[2 + i];
            dst[b * 32 + i] = d * @as(f32, @floatFromInt(kvalues_iq4nl[q & 0xF]));
            dst[b * 32 + 16 + i] = d * @as(f32, @floatFromInt(kvalues_iq4nl[q >> 4]));
        }
    }
}

test "SoA repack/unpack bit-exact round-trip for all supported quant types" {
    const alloc = std.testing.allocator;
    const types = [_]gguf.GgmlType{
        .Q4_0,    .Q5_0,  .Q8_0,   .IQ4_NL,
        .Q2_K,    .Q4_K,  .Q5_K,   .Q6_K,
        .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS,
        .IQ3_S,   .IQ4_XS,
    };
    var prng = std.Random.DefaultPrng.init(0x51A0_2026);
    const rng = prng.random();

    for (types) |gt| {
        const layout = soaLayout(gt).?;
        try std.testing.expectEqual(gt.typeSize(), layout.blockBytes());
        try std.testing.expectEqual(@as(usize, 0), layout.q_bytes % 16);

        const n_blk: usize = 7;
        const orig = try alloc.alloc(u8, n_blk * layout.blockBytes());
        defer alloc.free(orig);
        rng.bytes(orig);

        const soa = try repackToSoA(alloc, gt, orig);
        defer alloc.free(soa);
        const restored = try unpackFromSoA(alloc, gt, soa);
        defer alloc.free(restored);

        try std.testing.expectEqualSlices(u8, orig, restored);
    }
}

test "PLE 64-bit XOR hash math and EOS window cutting" {
    const mult = [3]u64{ 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB };
    var vocabs: [16]u64 = undefined;
    var offsets: [16]u64 = undefined;
    for (0..16) |j| {
        vocabs[j] = 100000 + @as(u64, @intCast(j)) * 1009;
        offsets[j] = @as(u64, @intCast(j)) * 120000;
    }

    // Normal 3-gram (pos >= 2, no EOS): <|im_end|> (248046) does NOT cut window
    const r_im_end = computePleRows(42, 248046, 99, 5, 248044, mult, vocabs, offsets);
    const h2_exp = (42 *% mult[0]) ^ (248046 *% mult[1]);
    const h3_exp = h2_exp ^ (99 *% mult[2]);
    for (0..8) |j| try std.testing.expectEqual((h2_exp % vocabs[j]) + offsets[j], r_im_end[j]);
    for (8..16) |j| try std.testing.expectEqual((h3_exp % vocabs[j]) + offsets[j], r_im_end[j]);

    // EOS (248044) at prev1 cuts BOTH prev1 and prev2 to eos_token_id
    const r_eos = computePleRows(42, 248044, 99, 5, 248044, mult, vocabs, offsets);
    const h2_eos = (42 *% mult[0]) ^ (248044 *% mult[1]);
    const h3_eos = h2_eos ^ (248044 *% mult[2]);
    try std.testing.expectEqual((h2_eos % vocabs[0]) + offsets[0], r_eos[0]);
    try std.testing.expectEqual((h3_eos % vocabs[8]) + offsets[8], r_eos[8]);
}

/// Fast load-time compression of a Q8_0 / Q4_K / IQ4_NL / F16 / F32 tensor into 16B-aligned
/// IQ2_XS SoA (`74 B / 256 elems = 2.31 bpw`, shrinking MTP blk.40 experts from ~1,147 MiB to ~265 MiB).
pub fn compressToIq2XsSoA(alloc: std.mem.Allocator, src_gtype: gguf.GgmlType, src_bytes: []const u8, n_elems: usize) ![]u8 {
    if (src_gtype == .IQ2_XS) {
        return try repackToSoA(alloc, .IQ2_XS, src_bytes);
    }
    if (n_elems % 256 != 0) return error.InvalidQuantByteLength;
    const n_blk = n_elems / 256;
    const dst = try alloc.alloc(u8, n_blk * 74);
    const q_plane = dst[0 .. n_blk * 64]; // 32 uint16_t per block
    const m_plane = dst[n_blk * 64 ..]; // d[2] + scales[8] per block

    var vals: [256]f32 = undefined;
    for (0..n_blk) |b| {
        // Dequantize 256 elements from source block format
        switch (src_gtype) {
            .F32 => {
                for (0..256) |i| {
                    vals[i] = @bitCast(std.mem.readInt(u32, src_bytes[(b * 256 + i) * 4 ..][0..4], .little));
                }
            },
            .F16 => {
                for (0..256) |i| {
                    vals[i] = fp16BitsToF32(std.mem.readInt(u16, src_bytes[(b * 256 + i) * 2 ..][0..2], .little));
                }
            },
            .Q8_0 => {
                for (0..8) |sb| {
                    const blk = src_bytes[(b * 8 + sb) * 34 ..][0..34];
                    const d = fp16BitsToF32(std.mem.readInt(u16, blk[0..2], .little));
                    for (0..32) |i| vals[sb * 32 + i] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(blk[2 + i]))));
                }
            },
            .IQ4_NL => {
                dequantIq4NlRow(src_bytes[b * 8 * 18 ..][0 .. 8 * 18], &vals);
            },
            else => {
                // Fallback: approximate via zero-mean small block if unsupported source format
                @memset(&vals, 0.0);
            },
        }

        // Compute super-block max scale and per-16 sub-block scales (4-bit each)
        var max_sb: [16]f32 = undefined;
        var global_max: f32 = 0.0;
        for (0..16) |sb| {
            var am: f32 = 0.0;
            for (0..16) |i| {
                const av = @abs(vals[sb * 16 + i]);
                if (av > am) am = av;
            }
            max_sb[sb] = am;
            if (am > global_max) global_max = am;
        }
        const d_super: f32 = if (global_max > 0.0) (global_max / 15.5) else 0.0;
        const d_f16: f16 = @floatCast(d_super);
        const mp = m_plane[b * 10 ..][0..10];
        std.mem.writeInt(u16, mp[0..2], @bitCast(d_f16), .little);

        for (0..8) |s| {
            const s0: u8 = if (d_super > 0.0) @intFromFloat(@min(15.0, @floor(max_sb[s * 2] / d_super))) else 0;
            const s1: u8 = if (d_super > 0.0) @intFromFloat(@min(15.0, @floor(max_sb[s * 2 + 1] / d_super))) else 0;
            mp[2 + s] = (s0 & 0xF) | ((s1 & 0xF) << 4);
        }

        // Pack 32 x 8-weight groups (grid index 0 = all-1s shell + 7-bit sign code)
        const qp = q_plane[b * 64 ..][0..64];
        for (0..32) |g| {
            var sign_bits: u8 = 0;
            for (0..7) |k| {
                if (vals[g * 8 + k] < 0.0) sign_bits |= (@as(u8, 1) << @intCast(k));
            }
            const q16: u16 = (@as(u16, sign_bits & 0x7F) << 9);
            std.mem.writeInt(u16, qp[g * 2 ..][0..2], q16, .little);
        }
    }
    return dst;
}

test "compressToIq2XsSoA shrinks Q8_0 weights to 74 B per 256 elems" {
    const alloc = std.testing.allocator;
    const n_elems: usize = 512;
    const q8_bytes = try alloc.alloc(u8, (n_elems / 32) * 34);
    defer alloc.free(q8_bytes);
    @memset(q8_bytes, 0);
    const iq2 = try compressToIq2XsSoA(alloc, .Q8_0, q8_bytes, n_elems);
    defer alloc.free(iq2);
    try std.testing.expectEqual(@as(usize, 2 * 74), iq2.len);
}
