const std = @import("std");
const gguf = @import("gguf.zig");

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    _ = args_it.next(); // program name
    const arg1 = args_it.next() orelse {
        std.debug.print("Usage: inspect_gguf <path.gguf>\n", .{});
        return;
    };
    var gf = try gguf.GgufFile.open(alloc, arg1.ptr);
    defer gf.close();

    std.debug.print("GGUF v{d}, size={d} MB, tensors={d}, kv={d}, data_offset={d}\n", .{
        gf.version,
        gf.size / (1024 * 1024),
        gf.tensors.len,
        gf.kv_map.count(),
        gf.data_offset,
    });

    var it = gf.kv_map.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        if (std.mem.startsWith(u8, k, "tokenizer.ggml.tokens") or
            std.mem.startsWith(u8, k, "tokenizer.ggml.merges") or
            std.mem.startsWith(u8, k, "tokenizer.ggml.scores") or
            std.mem.startsWith(u8, k, "tokenizer.ggml.token_type"))
        {
            continue;
        }
        switch (entry.value_ptr.*) {
            .str => |v| {
                if (v.len > 100) {
                    std.debug.print("  {s} = <str len={d}>\n", .{ k, v.len });
                } else {
                    std.debug.print("  {s} = \"{s}\"\n", .{ k, v });
                }
            },
            .u32 => |v| std.debug.print("  {s} = {d}\n", .{ k, v }),
            .i32 => |v| std.debug.print("  {s} = {d}\n", .{ k, v }),
            .u64 => |v| std.debug.print("  {s} = {d}\n", .{ k, v }),
            .f32 => |v| std.debug.print("  {s} = {d}\n", .{ k, v }),
            .b => |v| std.debug.print("  {s} = {}\n", .{ k, v }),
            .array_u32 => |v| std.debug.print("  {s} = u32[{d}]\n", .{ k, v.len }),
            .array_i32 => |v| {
                std.debug.print("  {s} = i32[{d}] {{", .{ k, v.len });
                for (v, 0..) |item, idx| {
                    if (idx > 0) std.debug.print(",", .{});
                    std.debug.print("{d}", .{item});
                }
                std.debug.print("}}\n", .{});
            },
            .array_bool => |v| {
                std.debug.print("  {s} = bool[{d}] {{", .{ k, v.len });
                for (v, 0..) |item, idx| {
                    if (idx > 0) std.debug.print(",", .{});
                    std.debug.print("{d}", .{@intFromBool(item)});
                }
                std.debug.print("}}\n", .{});
            },
            .array_f32 => |v| std.debug.print("  {s} = f32[{d}]\n", .{ k, v.len }),
            .array_str => |v| std.debug.print("  {s} = str[{d}]\n", .{ k, v.len }),
            .array_other => |n| std.debug.print("  {s} = other[{d}]\n", .{ k, n }),
            else => {},
        }
    }
    if (args_it.next()) |arg2| {
        if (std.mem.eql(u8, arg2, "--tensors")) {
            for (gf.tensors) |t| {
                std.debug.print("  tensor {s} | type={} | dims=[{d},{d},{d},{d}]\n", .{
                    t.name, t.ggml_type, t.dims[0], t.dims[1], t.dims[2], t.dims[3],
                });
            }
        }
    }
}
