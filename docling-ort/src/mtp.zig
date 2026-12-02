//! Profiled selective-INT8 vision + Q8 unified GQA base and three MTP drafts.
//! See experiments/ort_bench_mtp.c for the graph contract and reference algorithm.
const std = @import("std");
const ort = @import("ort.zig");
const page_model = @import("pipeline.zig");
const Allocator = std.mem.Allocator;
const hidden = page_model.hidden;
const vocab = page_model.vocab;
const eos = page_model.eos_token;
const dim = page_model.dim;
pub const draft_count = 3;
const verify_width = draft_count + 1;
const base_cache_count = page_model.cache_count;
const cache_count = base_cache_count + 2 * draft_count;
const past_names = page_model.cacheNames("past");
const present_names = page_model.cacheNames("present");
const dense_names = [_]ort.Name{ "inputs_embeds", "ds0", "ds1", "ds2" };
// The actual exported base and three draft layers have 4096-row RoPE tables.
pub const context_limit = 4096;
pub const max_cap = context_limit - draft_count;

pub fn validate(intra: c_int, cap: c_int) !usize {
    if (intra < 0 or intra > 128 or cap < 1 or cap > max_cap) return error.InvalidConfig;
    return @intCast(cap);
}

pub const Engine = struct {
    gpa: Allocator,
    cap: usize,
    runtime: ort.Runtime,
    embeddings: page_model.Embeddings,
    vision: ort.Session,
    base: ort.Session,
    mtp: [draft_count]ort.Session,
    draft_lm: ort.Session,

    pub fn init(gpa: Allocator, lib_path: [*:0]const u8, models: []const u8, intra: c_int, cap: usize) !Engine {
        const runtime = try ort.Runtime.initGlobal(lib_path, intra);
        errdefer runtime.deinit();
        const weights = try page_model.artifactPath(gpa, models, "mtp_q8/embed.f32");
        defer gpa.free(weights);
        const embeddings = try page_model.Embeddings.open(weights);
        errdefer embeddings.close();
        const vision = try page_model.load(gpa, runtime, models, "vis_dyn_int8_clean/vision.onnx");
        errdefer runtime.releaseSession(vision);
        const base = try page_model.load(gpa, runtime, models, "mtp_q8/base.onnx");
        errdefer runtime.releaseSession(base);
        var mtp: [draft_count]ort.Session = undefined;
        var loaded: usize = 0;
        errdefer for (mtp[0..loaded]) |session| runtime.releaseSession(session);
        for ([_][]const u8{ "mtp_q8/mtp0.onnx", "mtp_q8/mtp1.onnx", "mtp_q8/mtp2.onnx" }, &mtp) |name, *session| {
            session.* = try page_model.load(gpa, runtime, models, name);
            loaded += 1;
        }
        const draft_lm = try page_model.load(gpa, runtime, models, "mtp_q8/draft_lm_32768.onnx");
        return .{
            .gpa = gpa,
            .cap = cap,
            .runtime = runtime,
            .embeddings = embeddings,
            .vision = vision,
            .base = base,
            .mtp = mtp,
            .draft_lm = draft_lm,
        };
    }

    pub fn deinit(self: Engine) void {
        self.runtime.releaseSession(self.draft_lm);
        for (self.mtp) |session| self.runtime.releaseSession(session);
        self.runtime.releaseSession(self.base);
        self.runtime.releaseSession(self.vision);
        self.embeddings.close();
        self.runtime.deinit();
    }

    pub fn readPage(gpa: Allocator, page_path: [*:0]const u8, cap: usize) !page_model.Page {
        return page_model.Page.readWithLimit(gpa, page_path, max_cap - cap);
    }

    pub fn runPage(self: *const Engine, page_path: [*:0]const u8, out_path: [*:0]const u8) !page_model.Result {
        const page = try readPage(self.gpa, page_path, self.cap);
        defer page.deinit(self.gpa);
        return self.runPrepared(page, out_path);
    }

    pub fn runPrepared(self: *const Engine, page: page_model.Page, out_path: [*:0]const u8) !page_model.Result {
        const seq = page.ids.len;
        const limit = seq + self.cap;
        if (limit > max_cap) return error.MtpContextCapacityExceeded;
        // Match the reference's padded layout. All sessions bind their past and
        // present to the same buffers. Stale speculative rows past the current
        // length are ignored/overwritten by the next run, not copied back.
        var cache = try Cache.init(self.runtime, limit + draft_count + 8);
        defer cache.deinit();
        const ids = try self.gpa.alloc(i32, limit);
        defer self.gpa.free(ids);
        for (page.ids, ids[0..seq]) |id, *dest| dest.* = @intCast(id);

        const history_width = limit * hidden;
        const history = try self.gpa.alloc(f32, verify_width * history_width);
        defer self.gpa.free(history);
        var h: [verify_width][]f32 = undefined;
        for (&h, 0..) |*rows, i| rows.* = history[i * history_width ..][0..history_width];
        ids[seq] = @intCast(try self.prefill(page, &cache, h[0][0 .. seq * hidden]));
        if (self.cap == 1 or ids[seq] == eos) {
            try page_model.writeIds(out_path, ids[seq..][0..1]);
            return .{ .count = 1, .eos = ids[seq] == eos };
        }

        const scratch = try self.gpa.alloc(f32, seq * hidden);
        defer self.gpa.free(scratch);
        var drafts = try self.draft(&cache, ids, &h, scratch, 0, seq);

        // The verifier always processes one confirmed token + the three drafts.
        // Reuse its I/O binding and input/output storage across all rounds.
        var embeds: [verify_width * hidden]f32 = undefined;
        const zero: [verify_width * hidden]f32 = @splat(0);
        var next_hidden: [verify_width * hidden]f32 = undefined;
        const logits = try self.gpa.alloc(f32, verify_width * vocab);
        defer self.gpa.free(logits);
        var verify: BaseBinding = undefined;
        try verify.init(self, &cache, .{ &embeds, &zero, &zero, &zero }, logits, &next_hidden, verify_width, verify_width);
        defer verify.deinit();

        // cur is the last confirmed token, which has not been fed into base yet.
        var cur = seq;
        var verify_calls: usize = 0;
        while (cur + 1 < limit and ids[cur] != eos) {
            @memcpy(embeds[0..hidden], self.embeddings.row(@intCast(ids[cur])));
            for (drafts, 1..) |token, i| @memcpy(embeds[i * hidden ..][0..hidden], self.embeddings.row(token));
            try verify.run(cur + verify_width);
            verify_calls += 1;

            var emitted: usize = 0;
            for (0..verify_width) |i| {
                // Mismatches emit the base correction then stop. If all three
                // drafts match, take the bonus fourth token from the base.
                const token = try page_model.argmax(logits[i * vocab ..][0..vocab]);
                ids[cur + 1 + i] = @intCast(token);
                emitted += 1;
                if (token == eos or cur + emitted + 1 == limit or
                    (i < draft_count and token != drafts[i])) break;
            }
            const next = cur + emitted;
            if (ids[next] != eos and next + 1 < limit) {
                @memcpy(h[0][cur * hidden .. next * hidden], next_hidden[0 .. emitted * hidden]);
                drafts = try self.draft(&cache, ids, &h, scratch, cur, next);
            }
            cur = next;
        }
        const generated = ids[seq .. cur + 1];
        try page_model.writeIds(out_path, generated);
        return .{ .count = generated.len, .eos = ids[cur] == eos, .verify_calls = verify_calls };
    }

    fn prefill(self: *const Engine, page: page_model.Page, cache: *const Cache, pre_hidden: []f32) !usize {
        const packed_rows = try page_model.packVision(self.gpa, self.runtime, self.vision, self.embeddings, page, 1);
        defer self.gpa.free(packed_rows.storage);
        const logits = try self.gpa.alloc(f32, vocab);
        defer self.gpa.free(logits);
        const seq = page.ids.len;
        var bound: BaseBinding = undefined;
        const rows = packed_rows.rows;
        try bound.init(self, cache, .{ rows[0], rows[1], rows[2], rows[3] }, logits, pre_hidden, seq, 1);
        defer bound.deinit();
        try bound.run(seq);
        return page_model.argmax(logits);
    }

    fn draft(self: *const Engine, cache: *const Cache, ids: []const i32, h: *const [verify_width][]f32, scratch: []f32, start: usize, end: usize) ![draft_count]usize {
        var drafts: [draft_count]usize = undefined;
        for (0..draft_count) |stage| {
            // Later MTP stages revisit earlier rows after a rejection; their
            // token input is shifted by stage+1 vs the base hidden position.
            const begin = start -| stage;
            const count = end - begin;
            const embeds = scratch[0 .. count * hidden];
            for (begin..end, 0..) |pos, row| {
                const source = pos + stage + 1;
                const token: usize = if (source <= end) @intCast(ids[source]) else drafts[source - end - 1];
                @memcpy(embeds[row * hidden ..][0..hidden], self.embeddings.row(token));
            }
            const h_out = h[stage + 1][begin * hidden .. end * hidden];
            try self.runLayer(stage, cache, embeds, h[stage][begin * hidden .. end * hidden], end, h_out);
            drafts[stage] = try self.draftToken(h_out[(count - 1) * hidden ..]);
        }
        return drafts;
    }

    fn runLayer(self: *const Engine, stage: usize, cache: *const Cache, embeds: []const f32, h_in: []const f32, end: usize, h_out: []f32) !void {
        var vals: [5]ort.Value = @splat(null);
        defer self.runtime.releaseValues(&vals);
        const bound = try ort.Binding.init(self.runtime, self.mtp[stage]);
        defer bound.deinit();
        const shape = [_]i64{ 1, dim(embeds.len / hidden), hidden };
        const length = [_]i32{@intCast(end)};
        const last = [_]i32{length[0] - 1};
        vals[0] = try self.runtime.tensor(f32, embeds, &shape);
        vals[1] = try self.runtime.tensor(f32, h_in, &shape);
        vals[2] = try self.runtime.tensor(f32, h_out, &shape);
        vals[3] = try self.runtime.tensor(i32, &last, &.{1});
        vals[4] = try self.runtime.tensor(i32, &length, &.{1});
        try bound.input("tok_embeds", vals[0]);
        try bound.input("prev_h", vals[1]);
        try bound.input("seqlens_k", vals[3]);
        try bound.input("total_seq_len", vals[4]);
        try bound.output("h_out", vals[2]);
        const kv = cache.values[base_cache_count + 2 * stage ..][0..2];
        try bound.input("past_k", kv[0]);
        try bound.input("past_v", kv[1]);
        try bound.output("present_k", kv[0]);
        try bound.output("present_v", kv[1]);
        try bound.run();
    }

    fn draftToken(self: *const Engine, h_last: []const f32) !usize {
        var input = [_]ort.Value{try self.runtime.tensor(f32, h_last, &.{ 1, 1, hidden })};
        defer self.runtime.releaseValues(&input);
        var output = [_]ort.Value{null};
        defer self.runtime.releaseValues(&output);
        try self.runtime.run(self.draft_lm, &.{"h_last"}, &input, &.{"draft_id"}, &output);
        const id = (try self.runtime.data(i64, output[0], &.{1}))[0];
        if (id < 0 or id >= vocab) return error.DraftTokenOutOfVocabulary;
        return @intCast(id);
    }
};

const Cache = struct {
    runtime: ort.Runtime,
    storage: *anyopaque,
    values: [cache_count]ort.Value = @splat(null),

    fn init(runtime: ort.Runtime, capacity: usize) !Cache {
        const elems = page_model.heads * capacity * page_model.head_dim;
        // calloc keeps unneeded speculative/cache-capacity pages untouched.
        const raw = std.c.calloc(cache_count * elems, @sizeOf(f32)) orelse return error.OutOfMemory;
        var self: Cache = .{ .runtime = runtime, .storage = raw };
        errdefer self.deinit();
        const data: [*]f32 = @ptrCast(@alignCast(raw));
        const shape = [_]i64{ 1, page_model.heads, dim(capacity), page_model.head_dim };
        for (&self.values, 0..) |*value, i| value.* = try runtime.tensor(f32, data[i * elems ..][0..elems], &shape);
        return self;
    }

    fn deinit(self: *Cache) void {
        self.runtime.releaseValues(&self.values);
        std.c.free(self.storage);
    }
};

const BaseBinding = struct {
    runtime: ort.Runtime,
    binding: ort.Binding,
    vals: [9]ort.Value = @splat(null),
    last: [1]i32 = .{0},
    total: [1]i32 = .{0},
    num_logits: [1]i64,

    // Address-stable: ORT borrows the scalars inside self for the lifetime of the binding.
    fn init(self: *BaseBinding, engine: *const Engine, cache: *const Cache, dense: [4][]const f32, logits: []f32, h_out: []f32, count: usize, logits_rows: usize) !void {
        const runtime = engine.runtime;
        self.* = .{ .runtime = runtime, .binding = try ort.Binding.init(runtime, engine.base), .num_logits = .{dim(logits_rows)} };
        errdefer self.deinit();
        const shape = [_]i64{ 1, dim(count), hidden };
        for (dense, dense_names, self.vals[0..4]) |data, name, *value| {
            value.* = try runtime.tensor(f32, data, &shape);
            try self.binding.input(name, value.*);
        }
        self.vals[4] = try runtime.tensor(i32, &self.last, &.{1});
        self.vals[5] = try runtime.tensor(i32, &self.total, &.{1});
        self.vals[6] = try runtime.tensor(i64, &self.num_logits, &.{1});
        self.vals[7] = try runtime.tensor(f32, logits, &.{ 1, dim(logits_rows), vocab });
        self.vals[8] = try runtime.tensor(f32, h_out, &shape);
        try self.binding.input("seqlens_k", self.vals[4]);
        try self.binding.input("total_seq_len", self.vals[5]);
        try self.binding.input("num_logits", self.vals[6]);
        try self.binding.output("logits", self.vals[7]);
        try self.binding.output("h_post", self.vals[8]);
        for (past_names, present_names, cache.values[0..base_cache_count]) |past, present, value| {
            try self.binding.input(past, value);
            try self.binding.output(present, value);
        }
    }

    fn run(self: *BaseBinding, end: usize) !void {
        self.total[0] = @intCast(end);
        self.last[0] = self.total[0] - 1;
        try self.binding.run();
    }

    fn deinit(self: *BaseBinding) void {
        self.binding.deinit();
        self.runtime.releaseValues(&self.vals);
    }
};
