const std = @import("std");
const pipeline = @import("pipeline.zig");
const mtp = @import("mtp.zig");
const gpa = std.heap.c_allocator;

pub fn main(init: std.process.Init.Minimal) u8 {
    const args = init.args.vector;
    return run(args[@min(1, args.len)..]) catch |err| {
        std.debug.print("docling-ort: {t}\n", .{err});
        return 1;
    };
}

fn run(args: []const [*:0]const u8) !u8 {
    const fp32_flag = args.len != 0 and std.mem.eql(u8, std.mem.span(args[0]), "--fp32");
    const positional = if (fp32_flag) args[1..] else args;
    const fp32 = fp32_flag or positional.len >= 7; // preserve the original, longer positional form
    if (fp32 and (positional.len == 7 or positional.len == 8)) return runFp32(positional);
    if (!fp32 and positional.len >= 4 and positional.len <= 6) return runMtp(positional);
    std.debug.print(
        "usage: docling-ort LIB MODELS PAGE OUT_PREFIX [INTRA [CAP]]\n" ++
            "       docling-ort --fp32 LIB ARTIFACTS PAGE OUT_PREFIX INTRA CHUNK CAP [DUMP_STEP]\n",
        .{},
    );
    return 1;
}

fn runMtp(args: []const [*:0]const u8) !u8 {
    const intra = if (args.len >= 5) try number(args[4]) else 4;
    const cap = try mtp.validate(intra, if (args.len == 6) try number(args[5]) else 1024);
    const page = try mtp.Engine.readPage(gpa, args[2], cap);
    defer page.deinit(gpa);
    const out = try std.fmt.allocPrintSentinel(gpa, "{s}.ids", .{std.mem.span(args[3])}, 0);
    defer gpa.free(out);
    const load_start = try monotonicSeconds();
    const engine = try mtp.Engine.init(gpa, args[0], std.mem.span(args[1]), intra, cap);
    defer engine.deinit();
    const start = try monotonicSeconds();
    const result = try engine.runPrepared(page, out);
    const inference = (try monotonicSeconds()) - start;
    var usage: std.c.rusage = undefined;
    const rss_mib: f64 = if (std.c.getrusage(0, &usage) == 0) @as(f64, @floatFromInt(usage.maxrss)) / 1024 else 0;
    std.debug.print("backend=mtp_q8 generated={d} eos={d} verify_calls={d} load_s={d:.6} inference_s={d:.6} rss_mib={d:.2}\n", .{
        result.count, @intFromBool(result.eos), result.verify_calls, start - load_start, inference, rss_mib,
    });
    return if (result.eos) 0 else 2;
}

fn monotonicSeconds() !f64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return error.ClockFailed;
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

fn runFp32(args: []const [*:0]const u8) !u8 {
    const cfg = try pipeline.Config.init(try number(args[4]), try number(args[5]), try number(args[6]));
    const prefix = std.mem.span(args[3]);
    const dump: ?pipeline.Dump = if (args.len == 8) blk: {
        const step = try number(args[7]);
        if (step < 0 or step >= cfg.cap) return error.InvalidDumpStep;
        break :blk .{ .prefix = prefix, .step = @intCast(step) };
    } else null;
    const out = try std.fmt.allocPrintSentinel(gpa, "{s}.ids", .{prefix}, 0);
    defer gpa.free(out);
    const page = try pipeline.Page.read(gpa, args[2], cfg);
    defer page.deinit(gpa);
    const engine = try pipeline.Engine.init(gpa, args[0], std.mem.span(args[1]), cfg);
    defer engine.deinit();
    const result = try engine.runPrepared(page, out, dump);
    std.debug.print("generated={d} eos={d}\n", .{ result.count, @intFromBool(result.eos) });
    return if (result.eos) 0 else 2;
}

fn number(arg: [*:0]const u8) !c_int {
    return std.fmt.parseInt(c_int, std.mem.span(arg), 10) catch return error.InvalidNumericArgument;
}
