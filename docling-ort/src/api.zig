//! C ABI. Positive handles are never reused during the process lifetime.
const std = @import("std");
const pipeline = @import("pipeline.zig");
const mtp = @import("mtp.zig");
const gpa = std.heap.c_allocator;

const OpenRequest = union(enum) {
    fp32: pipeline.Config,
    mtp_q8: struct { intra: c_int, cap: usize },
};
const Engine = union(enum) {
    fp32: pipeline.Engine,
    mtp_q8: mtp.Engine,

    fn deinit(self: Engine) void {
        switch (self) {
            inline else => |engine| engine.deinit(),
        }
    }
};

// Serialize calls so a handle cannot be closed while inference is using it.
var mutex = std.c.PTHREAD_MUTEX_INITIALIZER;
var engines: std.AutoHashMapUnmanaged(c_int, Engine) = .empty;
var global_threads: ?c_int = null;
var next_handle: u64 = 1;
threadlocal var last_error: [*:0]const u8 = "";

export fn docling_ort_open(lib_path: ?[*:0]const u8, artifacts_dir: ?[*:0]const u8, intra: c_int, chunk: c_int, cap: c_int) c_int {
    last_error = "";
    const lib = lib_path orelse return fail(error.NullPath);
    const artifacts = artifacts_dir orelse return fail(error.NullPath);
    const cfg = pipeline.Config.init(intra, chunk, cap) catch |err| return fail(err);
    return open(lib, std.mem.span(artifacts), .{ .fp32 = cfg }) catch |err| fail(err);
}

export fn docling_ort_open_mtp_q8(lib_path: ?[*:0]const u8, models_dir: ?[*:0]const u8, intra: c_int, cap: c_int) c_int {
    last_error = "";
    const lib = lib_path orelse return fail(error.NullPath);
    const models = models_dir orelse return fail(error.NullPath);
    const validated_cap = mtp.validate(intra, cap) catch |err| return fail(err);
    return open(lib, std.mem.span(models), .{ .mtp_q8 = .{ .intra = intra, .cap = validated_cap } }) catch |err| fail(err);
}

fn open(lib: [*:0]const u8, dir: []const u8, request: OpenRequest) !c_int {
    if (std.c.pthread_mutex_lock(&mutex) != .SUCCESS) return error.LockFailed;
    defer _ = std.c.pthread_mutex_unlock(&mutex);
    if (next_handle > std.math.maxInt(c_int)) return error.HandleSpaceExhausted;
    // ORT reuses the live environment for a library. Do not silently reuse
    // its pool with a different requested thread count or pool mode.
    const requested_threads: ?c_int = switch (request) {
        .fp32 => null,
        .mtp_q8 => |cfg| cfg.intra,
    };
    if (engines.count() != 0 and global_threads != requested_threads) return error.IncompatibleOrtThreadPool;
    const engine: Engine = switch (request) {
        .fp32 => |cfg| .{ .fp32 = try pipeline.Engine.init(gpa, lib, dir, cfg) },
        .mtp_q8 => |cfg| .{ .mtp_q8 = try mtp.Engine.init(gpa, lib, dir, cfg.intra, cfg.cap) },
    };
    errdefer engine.deinit();
    const handle: c_int = @intCast(next_handle);
    try engines.put(gpa, handle, engine);
    global_threads = requested_threads;
    next_handle += 1;
    return handle;
}

export fn docling_ort_run_page(handle: c_int, page_path: ?[*:0]const u8, out_ids_path: ?[*:0]const u8) c_int {
    last_error = "";
    const page = page_path orelse return fail(error.NullPath);
    const out = out_ids_path orelse return fail(error.NullPath);
    if (std.c.pthread_mutex_lock(&mutex) != .SUCCESS) return fail(error.LockFailed);
    defer _ = std.c.pthread_mutex_unlock(&mutex);
    const engine = engines.getPtr(handle) orelse return fail(error.InvalidHandle);
    const result = switch (engine.*) {
        inline else => |*impl| impl.runPage(page, out),
    };
    const completed = result catch |err| return fail(err);
    return @intCast(completed.count);
}

export fn docling_ort_close(handle: c_int) void {
    if (std.c.pthread_mutex_lock(&mutex) != .SUCCESS) return;
    defer _ = std.c.pthread_mutex_unlock(&mutex);
    if (engines.fetchRemove(handle)) |entry| entry.value.deinit();
    if (engines.count() == 0) {
        engines.deinit(gpa);
        engines = .empty;
        global_threads = null;
    }
}

export fn docling_ort_last_error() [*:0]const u8 {
    return last_error;
}

fn fail(err: anyerror) c_int {
    last_error = @errorName(err);
    return -1;
}
