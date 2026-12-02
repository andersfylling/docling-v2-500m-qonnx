//! Coarse-route Granite Docling inference, matching the exported ONNX graphs.
const std = @import("std");
const ort = @import("ort.zig");
const c = std.c;
const Allocator = std.mem.Allocator;

pub const vocab = 133800;
pub const hidden = 1024;
pub const heads = 4;
pub const head_dim = 64;
pub const cache_count = 2 * 28;
const tile_rows = 64;
const max_positions = 32768;
const tile_floats = 3 * 512 * 512;
const image_token = 100337;
pub const eos_token = 100257;
const embedding_bytes = vocab * hidden * @sizeOf(f32);

comptime {
    if (@import("builtin").target.cpu.arch.endian() != .little)
        @compileError("the page and embedding formats require a little-endian host");
}

extern "c" fn ferror(*c.FILE) c_int;

pub const Config = struct {
    intra: c_int,
    chunk: usize,
    cap: usize,

    pub fn init(intra: c_int, chunk: c_int, cap: c_int) !Config {
        if (intra < 0 or intra > 128 or chunk < 1 or chunk > 64 or cap < 1 or cap > max_positions)
            return error.InvalidConfig;
        return .{ .intra = intra, .chunk = @intCast(chunk), .cap = @intCast(cap) };
    }
};

pub const Page = struct {
    ids: []i64,
    pixels: []f32,
    image_rows: []usize,

    pub fn read(gpa: Allocator, path: [*:0]const u8, cfg: Config) !Page {
        return readWithLimit(gpa, path, max_positions - cfg.cap);
    }

    pub fn readWithLimit(gpa: Allocator, path: [*:0]const u8, max_prompt: usize) !Page {
        const file = c.fopen(path, "rb") orelse return error.OpenPageFailed;
        defer _ = c.fclose(file);
        var header: [2]u32 = undefined;
        try readExact(file, std.mem.asBytes(&header));
        const seq: usize = header[0];
        const tiles: usize = header[1];
        if (seq == 0 or seq > max_prompt or tiles == 0 or tiles > seq / tile_rows)
            return error.InvalidPageDimensions;

        const ids = try gpa.alloc(i64, seq);
        errdefer gpa.free(ids);
        try readExact(file, std.mem.sliceAsBytes(ids));
        const rows = try gpa.alloc(usize, tiles * tile_rows);
        errdefer gpa.free(rows);
        try imageRows(ids, rows);

        const pixels = try gpa.alloc(f32, tiles * tile_floats);
        errdefer gpa.free(pixels);
        try readExact(file, std.mem.sliceAsBytes(pixels));
        var extra: [1]u8 = undefined;
        if (c.fread(&extra, 1, 1, file) != 0) return error.TrailingPageData;
        if (ferror(file) != 0) return error.ReadPageFailed;
        return .{ .ids = ids, .pixels = pixels, .image_rows = rows };
    }

    pub fn deinit(self: Page, gpa: Allocator) void {
        gpa.free(self.pixels);
        gpa.free(self.image_rows);
        gpa.free(self.ids);
    }
};

fn imageRows(ids: []const i64, rows: []usize) !void {
    var count: usize = 0;
    for (ids, 0..) |id, row| {
        if (id < 0 or id >= vocab) return error.TokenOutOfVocabulary;
        if (id != image_token) continue;
        if (count == rows.len) return error.InvalidImagePlaceholders;
        if (count != 0) {
            const adjacent = rows[count - 1] + 1 == row;
            if (adjacent != (count % tile_rows != 0)) return error.InvalidImagePlaceholders;
        }
        rows[count] = row;
        count += 1;
    }
    if (count != rows.len) return error.InvalidImagePlaceholders;
}

fn readExact(file: *c.FILE, bytes: []u8) !void {
    if (c.fread(bytes.ptr, 1, bytes.len, file) != bytes.len)
        return if (ferror(file) != 0) error.ReadPageFailed else error.ShortPage;
}

pub const Embeddings = struct {
    mapping: *align(std.heap.page_size_min) const anyopaque,

    pub fn open(path: [*:0]const u8) !Embeddings {
        const fd = c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenWeightsFailed;
        defer _ = c.close(fd);
        const size = c.lseek(fd, 0, c.SEEK.END);
        if (size < 0) return error.ReadWeightsFailed;
        if (size < embedding_bytes) return error.ShortWeights;
        const mapping = c.mmap(null, embedding_bytes, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (mapping == c.MAP_FAILED) return error.MapWeightsFailed;
        return .{ .mapping = @alignCast(mapping) };
    }

    pub fn close(self: Embeddings) void {
        _ = c.munmap(@alignCast(self.mapping), embedding_bytes);
    }

    pub fn row(self: Embeddings, token: usize) []const f32 {
        const table: [*]const f32 = @ptrCast(self.mapping);
        return table[token * hidden ..][0..hidden];
    }
};

const vision_inputs = [_]ort.Name{"pixel_values"};
const vision_outputs = [_]ort.Name{ "pooler_output", "ds0", "ds1", "ds2" };
const common_inputs = [_]ort.Name{ "inputs_embeds", "attention_mask", "position_ids" };
const prefill_inputs = common_inputs ++ [_]ort.Name{ "ds0", "ds1", "ds2" };
const decode_inputs = common_inputs ++ cacheNames("past");
const text_outputs = [_]ort.Name{"logits"} ++ cacheNames("present");
const TextValues = [text_outputs.len]ort.Value;

pub fn cacheNames(comptime prefix: []const u8) [cache_count]ort.Name {
    @setEvalBranchQuota(40_000);
    var names: [cache_count]ort.Name = undefined;
    inline for (0..cache_count) |i| {
        names[i] = std.fmt.comptimePrint(prefix ++ "_{c}_{d}", .{ "kv"[i % 2], i / 2 });
    }
    return names;
}

pub const Dump = struct { prefix: []const u8, step: usize };
pub const Result = struct { count: usize, eos: bool, verify_calls: usize = 0 };

/// Sessions and the mapped embeddings are reused across pages. Callers must
/// serialize generation on an engine and release it after its last call.
pub const Engine = struct {
    gpa: Allocator,
    cfg: Config,
    runtime: ort.Runtime,
    embeddings: Embeddings,
    vision: ort.Session,
    prefill_session: ort.Session,
    decode_session: ort.Session,

    pub fn init(gpa: Allocator, lib_path: [*:0]const u8, artifacts: []const u8, cfg: Config) !Engine {
        const runtime = try ort.Runtime.init(lib_path, cfg.intra);
        errdefer runtime.deinit();
        const weights = try artifactPath(gpa, artifacts, "text.weights");
        defer gpa.free(weights);
        const embeddings = try Embeddings.open(weights);
        errdefer embeddings.close();
        const vision = try load(gpa, runtime, artifacts, "vision.onnx");
        errdefer runtime.releaseSession(vision);
        const prefill_session = try load(gpa, runtime, artifacts, "prefill.onnx");
        errdefer runtime.releaseSession(prefill_session);
        const decode_session = try load(gpa, runtime, artifacts, "decode.onnx");
        return .{
            .gpa = gpa,
            .cfg = cfg,
            .runtime = runtime,
            .embeddings = embeddings,
            .vision = vision,
            .prefill_session = prefill_session,
            .decode_session = decode_session,
        };
    }

    pub fn deinit(self: Engine) void {
        self.runtime.releaseSession(self.decode_session);
        self.runtime.releaseSession(self.prefill_session);
        self.runtime.releaseSession(self.vision);
        self.embeddings.close();
        self.runtime.deinit();
    }

    pub fn runPage(self: *const Engine, page_path: [*:0]const u8, out_path: [*:0]const u8) !Result {
        const page = try Page.read(self.gpa, page_path, self.cfg);
        defer page.deinit(self.gpa);
        return self.runPrepared(page, out_path, null);
    }

    pub fn runPrepared(self: *const Engine, page: Page, out_path: [*:0]const u8, dump: ?Dump) !Result {
        const seq = page.ids.len;
        const mask = try self.gpa.alloc(u8, seq + self.cfg.cap);
        defer self.gpa.free(mask);
        @memset(mask, 1);
        const generated = try self.gpa.alloc(i32, self.cfg.cap);
        defer self.gpa.free(generated);

        var current: TextValues = @splat(null);
        defer self.runtime.releaseValues(&current);
        try self.prefill(page, mask[0..seq], &current);
        var written: usize = 0;
        while (true) {
            // Each iteration starts with logits and cache for seq + written
            // positions. Only feed a generated token back if continuing.
            const length = seq + written;
            if (written <= 1) try self.checkCache(current[1..], length);
            const logits = try self.runtime.floats(current[0], &.{ 1, 1, vocab });
            if (dump) |spec| if (spec.step == written)
                try self.dumpStep(spec, logits, current[1..], length);
            const token = try argmax(logits);
            generated[written] = @intCast(token);
            written += 1;
            if (token == eos_token or written == generated.len) break;

            var next: TextValues = @splat(null);
            try self.decode(token, length, mask[0 .. length + 1], current[1..], &next);
            self.runtime.releaseValues(&current);
            current = next;
        }
        try self.checkCache(current[1..], seq + written - 1);
        try writeIds(out_path, generated[0..written]);
        return .{ .count = written, .eos = generated[written - 1] == eos_token };
    }

    fn prefill(self: *const Engine, page: Page, mask: []const u8, outputs: *TextValues) !void {
        const seq = page.ids.len;
        const vision_data = try packVision(self.gpa, self.runtime, self.vision, self.embeddings, page, self.cfg.chunk);
        defer self.gpa.free(vision_data.storage);
        const dense = vision_data.rows;
        const positions = try self.gpa.alloc(i64, seq);
        defer self.gpa.free(positions);
        for (positions, 0..) |*p, i| p.* = dim(i);
        const embed_shape = [_]i64{ 1, dim(seq), hidden };
        const seq_shape = [_]i64{ 1, dim(seq) };
        var input: [prefill_inputs.len]ort.Value = @splat(null);
        defer self.runtime.releaseValues(&input);
        input[0] = try self.runtime.tensor(f32, dense[0], &embed_shape);
        input[1] = try self.runtime.tensor(u8, mask, &seq_shape);
        input[2] = try self.runtime.tensor(i64, positions, &seq_shape);
        for (dense[1..], input[3..]) |data, *value| value.* = try self.runtime.tensor(f32, data, &embed_shape);
        try self.runtime.run(self.prefill_session, &prefill_inputs, &input, &text_outputs, outputs);
    }

    fn decode(self: *const Engine, token: usize, length: usize, mask: []const u8, cache: []const ort.Value, outputs: *TextValues) !void {
        var input: [decode_inputs.len]ort.Value = @splat(null);
        defer self.runtime.releaseValues(input[0..common_inputs.len]);
        const position = [_]i64{dim(length)};
        input[0] = try self.runtime.tensor(f32, self.embeddings.row(token), &.{ 1, 1, hidden });
        input[1] = try self.runtime.tensor(u8, mask, &.{ 1, dim(mask.len) });
        input[2] = try self.runtime.tensor(i64, &position, &.{ 1, 1 });
        @memcpy(input[common_inputs.len..], cache);
        try self.runtime.run(self.decode_session, &decode_inputs, &input, &text_outputs, outputs);
    }

    fn checkCache(self: *const Engine, cache: []const ort.Value, length: usize) !void {
        const shape = [_]i64{ 1, heads, dim(length), head_dim };
        for (cache) |value| try self.runtime.checkFloatShape(value, &shape);
    }

    fn dumpStep(self: *const Engine, dump: Dump, logits: []const f32, cache: []const ort.Value, length: usize) !void {
        const path = try std.fmt.allocPrintSentinel(self.gpa, "{s}.step{d}.f32", .{ dump.prefix, dump.step }, 0);
        defer self.gpa.free(path);
        const file = c.fopen(path, "wb") orelse return error.OpenDumpFailed;
        var needs_close = true;
        defer if (needs_close) {
            _ = c.fclose(file);
        };
        try write(file, std.mem.sliceAsBytes(logits));
        for (cache) |value| {
            const data = try self.runtime.floats(value, &.{ 1, heads, dim(length), head_dim });
            try write(file, std.mem.sliceAsBytes(data));
        }
        needs_close = false;
        if (c.fclose(file) != 0) return error.WriteOutputFailed;
    }
};

pub const Dense = struct { storage: []f32, rows: [4][]f32 };

pub fn packVision(gpa: Allocator, runtime: ort.Runtime, vision: ort.Session, embeddings: Embeddings, page: Page, chunk: usize) !Dense {
    const width = page.ids.len * hidden;
    const storage = try gpa.alloc(f32, 4 * width);
    errdefer gpa.free(storage);
    // DeepStack rows stay zero at non-image positions.
    @memset(storage[width..], 0);
    const dense = [4][]f32{ storage[0..width], storage[width..][0..width], storage[2 * width ..][0..width], storage[3 * width ..] };
    for (page.ids, 0..) |id, row| {
        if (id != image_token)
            @memcpy(dense[0][row * hidden ..][0..hidden], embeddings.row(@intCast(id)));
    }
    const tiles = page.image_rows.len / tile_rows;
    var first: usize = 0;
    while (first < tiles) {
        const n = @min(tiles - first, chunk);
        var input = [_]ort.Value{try runtime.tensor(f32, page.pixels[first * tile_floats ..][0 .. n * tile_floats], &.{ dim(n), 3, 512, 512 })};
        defer runtime.releaseValues(&input);
        var outputs: [vision_outputs.len]ort.Value = @splat(null);
        defer runtime.releaseValues(&outputs);
        try runtime.run(vision, &vision_inputs, &input, &vision_outputs, &outputs);
        const rows = page.image_rows[first * tile_rows ..][0 .. n * tile_rows];
        for (dense, outputs) |dest, output| {
            const features = try runtime.floats(output, &.{ dim(rows.len), hidden });
            for (rows, 0..) |row, j| @memcpy(dest[row * hidden ..][0..hidden], features[j * hidden ..][0..hidden]);
        }
        first += n;
    }
    return .{ .storage = storage, .rows = dense };
}

pub fn dim(value: usize) i64 {
    return @intCast(value);
}

pub fn artifactPath(gpa: Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, name }, 0);
}

pub fn load(gpa: Allocator, runtime: ort.Runtime, dir: []const u8, name: []const u8) !ort.Session {
    const path = try artifactPath(gpa, dir, name);
    defer gpa.free(path);
    return runtime.load(path);
}

pub fn argmax(logits: []const f32) !usize {
    var best = -std.math.inf(f32);
    var token: usize = 0;
    for (logits, 0..) |score, i| {
        if (!std.math.isFinite(score)) return error.NonFiniteLogits;
        if (score > best) {
            best = score;
            token = i;
        }
    }
    return token;
}

fn write(file: *c.FILE, bytes: []const u8) !void {
    if (c.fwrite(bytes.ptr, 1, bytes.len, file) != bytes.len) return error.WriteOutputFailed;
}

pub fn writeIds(path: [*:0]const u8, ids: []const i32) !void {
    const file = c.fopen(path, "wb") orelse return error.OpenOutputFailed;
    var needs_close = true;
    defer if (needs_close) {
        _ = c.fclose(file);
    };
    var buf: [16]u8 = undefined;
    for (ids, 0..) |token, i| {
        const sep: u8 = if (i + 1 == ids.len) '\n' else ' ';
        try write(file, std.fmt.bufPrint(&buf, "{d}{c}", .{ token, sep }) catch unreachable);
    }
    needs_close = false;
    if (c.fclose(file) != 0) return error.WriteOutputFailed;
}
