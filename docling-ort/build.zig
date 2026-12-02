const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const ort = b.addTranslateC(.{
        .root_source_file = b.path("include/onnxruntime_c_api.h"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    ort.addIncludePath(b.path("include"));
    const bindings = ort.addModule("onnxruntime");

    const lib = b.addLibrary(.{
        .name = "docling_ort",
        .linkage = .dynamic,
        .root_module = rootModule(b, target, optimize, bindings, "src/api.zig"),
    });
    b.installArtifact(lib);
    b.installFile("include/docling_ort.h", "include/docling_ort.h");
    const exe = b.addExecutable(.{
        .name = "docling-ort",
        .root_module = rootModule(b, target, optimize, bindings, "src/main.zig"),
    });
    b.installArtifact(exe);
}

fn rootModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, bindings: *std.Build.Module, path: []const u8) *std.Build.Module {
    const module = b.createModule(.{
        .root_source_file = b.path(path),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "onnxruntime", .module = bindings }},
    });
    module.linkSystemLibrary("dl", .{ .use_pkg_config = .no });
    return module;
}
