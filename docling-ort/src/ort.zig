//! Thin owner for the pinned ONNX Runtime C API. No link-time ORT dependency.
const std = @import("std");
pub const c = @import("onnxruntime");
pub const Session = *c.OrtSession;
pub const Value = ?*c.OrtValue;
pub const Name = [*c]const u8;
const version = "1.28.0";

comptime {
    if (c.ORT_API_VERSION != 28) @compileError("expected the ORT 1.28.0 headers");
}

pub const Runtime = struct {
    lib: *anyopaque,
    api: *const c.OrtApi,
    env: *c.OrtEnv,
    options: *c.OrtSessionOptions,
    memory: *c.OrtMemoryInfo,

    pub fn init(path: [*:0]const u8, intra: c_int) !Runtime {
        return initWithThreads(path, intra, false);
    }

    pub fn initGlobal(path: [*:0]const u8, intra: c_int) !Runtime {
        return initWithThreads(path, intra, true);
    }

    fn initWithThreads(path: [*:0]const u8, intra: c_int, global: bool) !Runtime {
        const lib = std.c.dlopen(path, .{ .NOW = true }) orelse {
            if (std.c.dlerror()) |message| std.log.err("dlopen: {s}", .{std.mem.span(message)});
            return error.OrtLibraryNotFound;
        };
        errdefer _ = std.c.dlclose(lib);
        const symbol = std.c.dlsym(lib, "OrtGetApiBase") orelse return error.OrtSymbolNotFound;
        const getBase: *const fn () callconv(.c) ?*const c.OrtApiBase = @ptrCast(@alignCast(symbol));
        const base = getBase() orelse return error.OrtApiUnavailable;
        const getVersion = base.GetVersionString orelse return error.OrtApiUnavailable;
        const reported = getVersion();
        if (reported == null) return error.OrtApiUnavailable;
        if (!std.mem.eql(u8, std.mem.span(reported), version)) {
            std.log.err("ORT version {s}; expected {s}", .{ std.mem.span(reported), version });
            return error.OrtVersionMismatch;
        }
        const getApi = base.GetApi orelse return error.OrtApiUnavailable;
        const raw_api = getApi(c.ORT_API_VERSION);
        if (raw_api == null) return error.OrtApiUnavailable;
        const api: *const c.OrtApi = @ptrCast(raw_api);
        inline for (.{
            "GetErrorMessage",      "ReleaseStatus",                    "CreateEnv",               "ReleaseEnv",
            "CreateSessionOptions", "ReleaseSessionOptions",            "SetSessionExecutionMode", "SetIntraOpNumThreads",
            "SetInterOpNumThreads", "SetSessionGraphOptimizationLevel", "DisableMemPattern",       "CreateCpuMemoryInfo",
            "ReleaseMemoryInfo",    "CreateSession",                    "ReleaseSession",          "CreateTensorWithDataAsOrtValue",
            "ReleaseValue",         "Run",                              "GetTensorTypeAndShape",   "ReleaseTensorTypeAndShapeInfo",
            "GetTensorElementType", "GetDimensionsCount",               "GetDimensions",           "GetTensorMutableData",
        }) |name| {
            if (@field(api, name) == null) return error.OrtApiUnavailable;
        }

        var env: ?*c.OrtEnv = null;
        if (global) {
            inline for (.{
                "CreateThreadingOptions",     "ReleaseThreadingOptions",        "SetGlobalIntraOpNumThreads",
                "SetGlobalInterOpNumThreads", "CreateEnvWithGlobalThreadPools", "DisablePerSessionThreads",
                "CreateIoBinding",            "ReleaseIoBinding",               "BindInput",
                "BindOutput",                 "RunWithBinding",
            }) |name| {
                if (@field(api, name) == null) return error.OrtApiUnavailable;
            }
            var threads: ?*c.OrtThreadingOptions = null;
            try check(api, api.CreateThreadingOptions.?(&threads));
            defer api.ReleaseThreadingOptions.?(threads);
            try check(api, api.SetGlobalIntraOpNumThreads.?(threads, intra));
            try check(api, api.SetGlobalInterOpNumThreads.?(threads, 1));
            try check(api, api.CreateEnvWithGlobalThreadPools.?(c.ORT_LOGGING_LEVEL_WARNING, "docling", threads, &env));
        } else {
            try check(api, api.CreateEnv.?(c.ORT_LOGGING_LEVEL_WARNING, "docling", &env));
        }
        errdefer api.ReleaseEnv.?(env);
        var options: ?*c.OrtSessionOptions = null;
        try check(api, api.CreateSessionOptions.?(&options));
        errdefer api.ReleaseSessionOptions.?(options);
        try check(api, api.SetSessionExecutionMode.?(options, c.ORT_SEQUENTIAL));
        if (global) {
            try check(api, api.DisablePerSessionThreads.?(options));
        } else {
            try check(api, api.SetIntraOpNumThreads.?(options, intra));
            try check(api, api.SetInterOpNumThreads.?(options, 1));
        }
        try check(api, api.SetSessionGraphOptimizationLevel.?(options, c.ORT_ENABLE_ALL));
        try check(api, api.DisableMemPattern.?(options));
        var memory: ?*c.OrtMemoryInfo = null;
        try check(api, api.CreateCpuMemoryInfo.?(c.OrtArenaAllocator, c.OrtMemTypeDefault, &memory));
        return .{ .lib = lib, .api = api, .env = env.?, .options = options.?, .memory = memory.? };
    }

    pub fn deinit(self: Runtime) void {
        self.api.ReleaseMemoryInfo.?(self.memory);
        self.api.ReleaseSessionOptions.?(self.options);
        self.api.ReleaseEnv.?(self.env);
        _ = std.c.dlclose(self.lib);
    }

    pub fn load(self: Runtime, path: [*:0]const u8) !Session {
        var session: ?*c.OrtSession = null;
        try check(self.api, self.api.CreateSession.?(self.env, path, self.options, &session));
        return session orelse error.OrtMissingOutput;
    }

    pub fn releaseSession(self: Runtime, session: Session) void {
        self.api.ReleaseSession.?(session);
    }

    /// ORT borrows the bytes without copying; keep them alive through Run.
    pub fn tensor(self: Runtime, comptime T: type, buffer: []const T, shape: []const i64) !Value {
        var value: Value = null;
        try check(self.api, self.api.CreateTensorWithDataAsOrtValue.?(
            self.memory,
            @constCast(buffer.ptr),
            buffer.len * @sizeOf(T),
            shape.ptr,
            shape.len,
            elementType(T),
            &value,
        ));
        return value orelse error.OrtMissingOutput;
    }

    pub fn run(self: Runtime, session: Session, in_names: []const Name, inputs: []const Value, out_names: []const Name, outputs: []Value) !void {
        std.debug.assert(in_names.len == inputs.len and out_names.len == outputs.len);
        @memset(outputs, null);
        errdefer self.releaseValues(outputs);
        try check(self.api, self.api.Run.?(
            session,
            null,
            in_names.ptr,
            @ptrCast(inputs.ptr),
            inputs.len,
            out_names.ptr,
            out_names.len,
            outputs.ptr,
        ));
        for (outputs) |value| if (value == null) return error.OrtMissingOutput;
    }

    pub fn releaseValues(self: Runtime, values: []Value) void {
        for (values) |*entry| {
            if (entry.*) |value| self.api.ReleaseValue.?(value);
            entry.* = null;
        }
    }

    pub fn checkFloatShape(self: Runtime, value: Value, shape: []const i64) !void {
        return self.checkShape(f32, value, shape);
    }

    fn checkShape(self: Runtime, comptime T: type, value: Value, shape: []const i64) !void {
        var info: ?*c.OrtTensorTypeAndShapeInfo = null;
        try check(self.api, self.api.GetTensorTypeAndShape.?(value, &info));
        defer self.api.ReleaseTensorTypeAndShapeInfo.?(info);
        var dtype: c.ONNXTensorElementDataType = 0;
        var rank: usize = 0;
        try check(self.api, self.api.GetTensorElementType.?(info, &dtype));
        try check(self.api, self.api.GetDimensionsCount.?(info, &rank));
        var actual: [4]i64 = undefined;
        if (dtype != elementType(T) or rank != shape.len or rank > actual.len)
            return error.UnexpectedTensorTypeOrRank;
        try check(self.api, self.api.GetDimensions.?(info, &actual, rank));
        if (!std.mem.eql(i64, shape, actual[0..rank])) return error.UnexpectedTensorShape;
    }

    pub fn floats(self: Runtime, value: Value, shape: []const i64) ![]const f32 {
        return self.data(f32, value, shape);
    }

    /// The returned slice is valid only while the owning Value is alive.
    pub fn data(self: Runtime, comptime T: type, value: Value, shape: []const i64) ![]const T {
        try self.checkShape(T, value, shape);
        var raw: ?*anyopaque = null;
        try check(self.api, self.api.GetTensorMutableData.?(value, &raw));
        const ptr: [*]const T = @ptrCast(@alignCast(raw orelse return error.OrtMissingOutput));
        var count: usize = 1;
        for (shape) |dim| count *= @intCast(dim);
        return ptr[0..count];
    }
};

/// Input and output values and their backing storage must outlive this binding.
pub const Binding = struct {
    api: *const c.OrtApi,
    session: Session,
    handle: *c.OrtIoBinding,

    pub fn init(runtime: Runtime, session: Session) !Binding {
        var handle: ?*c.OrtIoBinding = null;
        try check(runtime.api, runtime.api.CreateIoBinding.?(session, &handle));
        return .{ .api = runtime.api, .session = session, .handle = handle orelse return error.OrtMissingOutput };
    }

    pub fn input(self: Binding, name: Name, value: Value) !void {
        try check(self.api, self.api.BindInput.?(self.handle, name, value));
    }

    pub fn output(self: Binding, name: Name, value: Value) !void {
        try check(self.api, self.api.BindOutput.?(self.handle, name, value));
    }

    pub fn run(self: Binding) !void {
        try check(self.api, self.api.RunWithBinding.?(self.session, null, self.handle));
    }

    pub fn deinit(self: Binding) void {
        self.api.ReleaseIoBinding.?(self.handle);
    }
};

fn elementType(comptime T: type) c.ONNXTensorElementDataType {
    return switch (T) {
        f32 => c.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        i32 => c.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
        i64 => c.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        u8 => c.ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
        else => @compileError("unsupported tensor dtype"),
    };
}

fn check(api: *const c.OrtApi, result: c.OrtStatusPtr) !void {
    const status = result orelse return;
    defer api.ReleaseStatus.?(status);
    const message = api.GetErrorMessage.?(status);
    if (message != null) std.log.err("ORT: {s}", .{std.mem.span(message)});
    return error.OrtFailed;
}
