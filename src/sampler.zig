const std = @import("std");

pub const SamplerParams = struct {
    temperature: f32 = 0.7,
    top_p: f32 = 0.95,
    min_p: f32 = 0.05,
    top_k: u32 = 0, // 0 = disabled
    repeat_penalty: f32 = 1.0,
    repeat_last_n: u32 = 64,
    seed: u64 = 0,
};

pub const Candidate = struct {
    id: u32,
    prob: f32,
};

pub const SpecVerifyResult = struct {
    n_accept: usize,
    next_tok: u32,
};

pub const Sampler = struct {
    alloc: std.mem.Allocator,
    n_vocab: usize,
    prng: std.Random.DefaultPrng,
    logits_buf: []f32,
    cand_buf: []Candidate,

    pub fn init(alloc: std.mem.Allocator, n_vocab: usize, seed: u64) !Sampler {
        const actual_seed: u64 = if (seed != 0) seed else 0x9E3779B97F4A7C15;
        return .{
            .alloc = alloc,
            .n_vocab = n_vocab,
            .prng = std.Random.DefaultPrng.init(actual_seed),
            .logits_buf = try alloc.alloc(f32, n_vocab),
            .cand_buf = try alloc.alloc(Candidate, n_vocab),
        };
    }

    pub fn deinit(self: *Sampler) void {
        self.alloc.free(self.logits_buf);
        self.alloc.free(self.cand_buf);
    }

    pub fn reseed(self: *Sampler, seed: u64) void {
        if (seed != 0) {
            self.prng = std.Random.DefaultPrng.init(seed);
        }
    }

    fn descByProb(_: void, a: Candidate, b: Candidate) bool {
        return a.prob > b.prob;
    }

    fn applyRepeatPenalty(logits: []f32, recent_tokens: []const u32, params: SamplerParams) void {
        if (params.repeat_penalty == 1.0 or params.repeat_last_n == 0 or recent_tokens.len == 0) return;
        const win_len = @min(recent_tokens.len, @as(usize, params.repeat_last_n));
        const window = recent_tokens[recent_tokens.len - win_len ..];
        for (window, 0..) |tid, i| {
            if (tid >= logits.len) continue;
            // Deduplicate within window so a token is penalized once
            var seen = false;
            for (window[0..i]) |prev| {
                if (prev == tid) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;
            if (logits[tid] > 0.0) {
                logits[tid] /= params.repeat_penalty;
            } else {
                logits[tid] *= params.repeat_penalty;
            }
        }
    }

    pub fn prepareCandidates(
        self: *Sampler,
        logits: []f32,
        recent_tokens: []const u32,
        params: SamplerParams,
    ) []Candidate {
        const n = @min(logits.len, self.n_vocab);
        applyRepeatPenalty(logits[0..n], recent_tokens, params);

        var max_logit: f32 = -std.math.inf(f32);
        for (logits[0..n]) |v| {
            if (v > max_logit) max_logit = v;
        }

        const temp = @max(params.temperature, 1e-6);
        const inv_temp = 1.0 / temp;
        const min_p_thresh: f32 = if (params.min_p > 0.0 and params.min_p < 1.0)
            max_logit + temp * @log(params.min_p)
        else
            -std.math.inf(f32);

        var count: usize = 0;
        for (logits[0..n], 0..) |v, idx| {
            if (v >= min_p_thresh) {
                const p = @exp((v - max_logit) * inv_temp);
                self.cand_buf[count] = .{ .id = @intCast(idx), .prob = p };
                count += 1;
            }
        }
        if (count == 0) {
            // Fallback to argmax if everything was filtered
            var best_id: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (logits[0..n], 0..) |v, idx| {
                if (v > best_v) {
                    best_v = v;
                    best_id = @intCast(idx);
                }
            }
            self.cand_buf[0] = .{ .id = best_id, .prob = 1.0 };
            return self.cand_buf[0..1];
        }

        var cands = self.cand_buf[0..count];
        std.mem.sort(Candidate, cands, {}, descByProb);

        if (params.top_k > 0 and cands.len > params.top_k) {
            cands = cands[0..params.top_k];
        }

        var sum: f32 = 0.0;
        for (cands) |c| sum += c.prob;
        if (sum <= 0.0) {
            cands[0].prob = 1.0;
            return cands[0..1];
        }
        const inv_sum = 1.0 / sum;
        for (cands) |*c| c.prob *= inv_sum;

        if (params.top_p > 0.0 and params.top_p < 1.0) {
            var cum: f32 = 0.0;
            var keep: usize = 0;
            for (cands, 0..) |c, idx| {
                cum += c.prob;
                keep = idx + 1;
                if (cum >= params.top_p) break;
            }
            cands = cands[0..keep];
            var new_sum: f32 = 0.0;
            for (cands) |c| new_sum += c.prob;
            const inv_new = 1.0 / new_sum;
            for (cands) |*c| c.prob *= inv_new;
        }

        return cands;
    }

    pub fn sampleFromCandidates(self: *Sampler, cands: []const Candidate) u32 {
        if (cands.len == 1) return cands[0].id;
        const u = self.prng.random().float(f32);
        var cdf: f32 = 0.0;
        for (cands) |c| {
            cdf += c.prob;
            if (u < cdf) return c.id;
        }
        return cands[cands.len - 1].id;
    }

    pub fn sample(
        self: *Sampler,
        logits: []f32,
        recent_tokens: []const u32,
        params: SamplerParams,
    ) u32 {
        const n = @min(logits.len, self.n_vocab);
        if (params.temperature <= 0.0) {
            applyRepeatPenalty(logits[0..n], recent_tokens, params);
            var best_id: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (logits[0..n], 0..) |v, idx| {
                if (v > best_v) {
                    best_v = v;
                    best_id = @intCast(idx);
                }
            }
            return best_id;
        }
        const cands = self.prepareCandidates(logits[0..n], recent_tokens, params);
        return self.sampleFromCandidates(cands);
    }

    /// Lossless speculative rejection sampling for deterministic DFlash2 drafts (q_i(d_i) = 1).
    /// `logits_rows` has `(n_max + 1) * n_vocab` floats with `logit_softcap_f32` already applied.
    pub fn verifyAndSampleDFlash2(
        self: *Sampler,
        drafts: []const u32,
        logits_rows: []f32,
        recent_tokens: *std.ArrayList(u32),
        alloc: std.mem.Allocator,
        params: SamplerParams,
    ) !SpecVerifyResult {
        const n_max = drafts.len;
        for (0..n_max) |i| {
            const row = logits_rows[i * self.n_vocab .. (i + 1) * self.n_vocab];
            const cands = self.prepareCandidates(row, recent_tokens.items, params);
            const d_tok = drafts[i];

            var p_d: f32 = 0.0;
            var d_idx: ?usize = null;
            for (cands, 0..) |c, ci| {
                if (c.id == d_tok) {
                    p_d = c.prob;
                    d_idx = ci;
                    break;
                }
            }

            const u = self.prng.random().float(f32);
            if (u < p_d) {
                try recent_tokens.append(alloc, d_tok);
                continue;
            }

            // Rejected: sample from normalized residual max(0, p_i - q_i) where q_i(d_tok) = 1
            if (d_idx) |di| {
                cands[di].prob = 0.0;
            }
            var rem_sum: f32 = 0.0;
            for (cands) |c| rem_sum += c.prob;
            if (rem_sum > 0.0) {
                const inv_rem = 1.0 / rem_sum;
                for (cands) |*c| c.prob *= inv_rem;
                const rep_tok = self.sampleFromCandidates(cands);
                try recent_tokens.append(alloc, rep_tok);
                return .{ .n_accept = i, .next_tok = rep_tok };
            } else {
                // Fallback if p_d was ~1.0 due to float rounding
                try recent_tokens.append(alloc, d_tok);
                return .{ .n_accept = i, .next_tok = d_tok };
            }
        }

        // All n_max accepted: sample bonus token from row n_max
        const bonus_row = logits_rows[n_max * self.n_vocab .. (n_max + 1) * self.n_vocab];
        const bonus_tok = self.sample(bonus_row, recent_tokens.items, params);
        try recent_tokens.append(alloc, bonus_tok);
        return .{ .n_accept = n_max, .next_tok = bonus_tok };
    }

    fn applyRepeatPenaltyTopK(
        ids: []const u32,
        vals: []f32,
        recent_tokens: []const u32,
        params: SamplerParams,
    ) void {
        if (params.repeat_penalty == 1.0 or params.repeat_last_n == 0 or recent_tokens.len == 0) return;
        const win_len = @min(recent_tokens.len, @as(usize, params.repeat_last_n));
        const window = recent_tokens[recent_tokens.len - win_len ..];
        for (ids, 0..) |tid, k| {
            var found = false;
            for (window) |w| {
                if (w == tid) {
                    found = true;
                    break;
                }
            }
            if (found) {
                if (vals[k] > 0.0) {
                    vals[k] /= params.repeat_penalty;
                } else {
                    vals[k] *= params.repeat_penalty;
                }
            }
        }
    }

    pub fn prepareCandidatesTop64(
        self: *Sampler,
        ids: []const u32,
        vals_in: []const f32,
        sum_exp_in: f32,
        recent_tokens: []const u32,
        params: SamplerParams,
    ) []Candidate {
        var local_vals: [64]f32 = undefined;
        const n = @min(ids.len, 64);
        @memcpy(local_vals[0..n], vals_in[0..n]);

        const orig_max = local_vals[0];
        const temp = @max(params.temperature, 1e-6);
        const inv_temp = 1.0 / temp;
        var adj_sum_exp = sum_exp_in;

        if (params.repeat_penalty != 1.0 and params.repeat_last_n > 0 and recent_tokens.len > 0) {
            var old_vals: [64]f32 = undefined;
            @memcpy(old_vals[0..n], local_vals[0..n]);
            applyRepeatPenaltyTopK(ids[0..n], local_vals[0..n], recent_tokens, params);
            for (0..n) |i| {
                if (local_vals[i] != old_vals[i]) {
                    adj_sum_exp -= @exp((old_vals[i] - orig_max) * inv_temp);
                    adj_sum_exp += @exp((local_vals[i] - orig_max) * inv_temp);
                }
            }
        }

        var max_v: f32 = -std.math.inf(f32);
        for (local_vals[0..n]) |v| {
            if (v > max_v) max_v = v;
        }
        const scale_adj = @exp((orig_max - max_v) * inv_temp);
        const total_exp = @max(adj_sum_exp * scale_adj, 1e-12);

        const min_p_thresh: f32 = if (params.min_p > 0.0 and params.min_p < 1.0)
            max_v + temp * @log(params.min_p)
        else
            -std.math.inf(f32);

        var count: usize = 0;
        for (0..n) |i| {
            const v = local_vals[i];
            if (v >= min_p_thresh) {
                const p = @exp((v - max_v) * inv_temp) / total_exp;
                self.cand_buf[count] = .{ .id = ids[i], .prob = p };
                count += 1;
            }
        }
        if (count == 0) {
            self.cand_buf[0] = .{ .id = ids[0], .prob = 1.0 };
            return self.cand_buf[0..1];
        }

        var cands = self.cand_buf[0..count];
        if (params.repeat_penalty != 1.0) {
            std.mem.sort(Candidate, cands, {}, descByProb);
        }
        if (params.top_k > 0 and cands.len > params.top_k) {
            cands = cands[0..params.top_k];
        }
        if (params.top_p > 0.0 and params.top_p < 1.0) {
            var surv_sum: f32 = 0.0;
            for (cands) |c| surv_sum += c.prob;
            const cutoff = params.top_p * surv_sum;
            var cum: f32 = 0.0;
            var keep: usize = 0;
            for (cands, 0..) |c, idx| {
                cum += c.prob;
                keep = idx + 1;
                if (cum >= cutoff) break;
            }
            cands = cands[0..@max(keep, 1)];
        }

        var sum: f32 = 0.0;
        for (cands) |c| sum += c.prob;
        if (sum <= 0.0) {
            cands[0].prob = 1.0;
            return cands[0..1];
        }
        const inv_sum = 1.0 / sum;
        for (cands) |*c| c.prob *= inv_sum;
        return cands;
    }

    pub fn sampleTop64(
        self: *Sampler,
        ids: []const u32,
        vals: []const f32,
        sum_exp: f32,
        recent_tokens: []const u32,
        params: SamplerParams,
    ) u32 {
        if (params.temperature <= 0.0) {
            if (params.repeat_penalty == 1.0) return ids[0];
            var local_vals: [64]f32 = undefined;
            const n = @min(ids.len, 64);
            @memcpy(local_vals[0..n], vals[0..n]);
            applyRepeatPenaltyTopK(ids[0..n], local_vals[0..n], recent_tokens, params);
            var best_i: usize = 0;
            for (1..n) |i| {
                if (local_vals[i] > local_vals[best_i]) best_i = i;
            }
            return ids[best_i];
        }
        const cands = self.prepareCandidatesTop64(ids, vals, sum_exp, recent_tokens, params);
        return self.sampleFromCandidates(cands);
    }

    pub fn verifyAndSampleDFlash2Top64(
        self: *Sampler,
        drafts: []const u32,
        tk_ids: []const u32,
        tk_vals: []const f32,
        tk_sum_exp: []const f32,
        recent_tokens: *std.ArrayList(u32),
        alloc: std.mem.Allocator,
        params: SamplerParams,
    ) !SpecVerifyResult {
        const n_max = drafts.len;
        for (0..n_max) |i| {
            const ids = tk_ids[i * 64 .. (i + 1) * 64];
            const vals = tk_vals[i * 64 .. (i + 1) * 64];
            const cands = self.prepareCandidatesTop64(ids, vals, tk_sum_exp[i], recent_tokens.items, params);
            const d_tok = drafts[i];

            var p_d: f32 = 0.0;
            var d_idx: ?usize = null;
            for (cands, 0..) |c, ci| {
                if (c.id == d_tok) {
                    p_d = c.prob;
                    d_idx = ci;
                    break;
                }
            }

            const u = self.prng.random().float(f32);
            if (u < p_d) {
                try recent_tokens.append(alloc, d_tok);
                continue;
            }

            if (d_idx) |di| {
                cands[di].prob = 0.0;
            }
            var rem_sum: f32 = 0.0;
            for (cands) |c| rem_sum += c.prob;
            if (rem_sum > 0.0) {
                const inv_rem = 1.0 / rem_sum;
                for (cands) |*c| c.prob *= inv_rem;
                const rep_tok = self.sampleFromCandidates(cands);
                try recent_tokens.append(alloc, rep_tok);
                return .{ .n_accept = i, .next_tok = rep_tok };
            } else {
                try recent_tokens.append(alloc, d_tok);
                return .{ .n_accept = i, .next_tok = d_tok };
            }
        }

        const b_ids = tk_ids[n_max * 64 .. (n_max + 1) * 64];
        const b_vals = tk_vals[n_max * 64 .. (n_max + 1) * 64];
        const bonus_tok = self.sampleTop64(b_ids, b_vals, tk_sum_exp[n_max], recent_tokens.items, params);
        try recent_tokens.append(alloc, bonus_tok);
        return .{ .n_accept = n_max, .next_tok = bonus_tok };
    }
};
