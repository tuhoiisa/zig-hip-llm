const std = @import("std");
const builtin = @import("builtin");

const FileEntry = struct {
    path: []const u8,
    size: u64,
};

const ExtStat = struct {
    ext: []const u8,
    size: u64,
    count: u64,
};

const c_reset = "\x1b[0m";
const c_bold = "\x1b[1m";
const c_dim = "\x1b[2m";
const c_cyan = "\x1b[36m";
const c_green = "\x1b[32m";
const c_yellow = "\x1b[33m";
const c_magenta = "\x1b[35m";
const c_red = "\x1b[31m";

fn formatSize(bytes: u64, buf: []u8) []const u8 {
    const f: f64 = @floatFromInt(bytes);
    if (bytes >= 1024 * 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} GB", .{f / (1024.0 * 1024.0 * 1024.0)}) catch "?";
    } else if (bytes >= 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} MB", .{f / (1024.0 * 1024.0)}) catch "?";
    } else if (bytes >= 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} KB", .{f / 1024.0}) catch "?";
    } else {
        return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "?";
    }
}

fn descFile(_: void, a: FileEntry, b: FileEntry) bool {
    return a.size > b.size;
}

fn descExt(_: void, a: ExtStat, b: ExtStat) bool {
    return a.size > b.size;
}

fn getExtension(basename: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, basename, '.')) |dot| {
        if (dot > 0 and dot + 1 < basename.len) {
            return basename[dot..];
        }
    }
    return "(no ext)";
}

fn printBar(pct: f64, width: usize) void {
    const clamped = @min(@max(pct, 0.0), 100.0);
    const filled: usize = @intFromFloat(@round((clamped / 100.0) * @as(f64, @floatFromInt(width))));
    std.debug.print("{s}[{s}", .{ c_dim, c_green });
    for (0..width) |i| {
        if (i < filled) {
            std.debug.print("#", .{});
        } else {
            if (i == filled) std.debug.print("{s}", .{c_dim});
            std.debug.print("-", .{});
        }
    }
    std.debug.print("{s}]{s}", .{ c_dim, c_reset });
}

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const io = init.io;

    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    _ = args_it.next();
    const target: []const u8 = args_it.next() orelse ".";

    var root_dir = if (std.fs.path.isAbsolute(target))
        std.Io.Dir.openDirAbsolute(io, target, .{ .iterate = true }) catch |err| {
            std.debug.print("{s}Error opening '{s}': {}{s}\n", .{ c_red, target, err, c_reset });
            return;
        }
    else
        std.Io.Dir.cwd().openDir(io, target, .{ .iterate = true }) catch |err| {
            std.debug.print("{s}Error opening '{s}': {}{s}\n", .{ c_red, target, err, c_reset });
            return;
        };
    defer root_dir.close(io);

    var walker = try root_dir.walkSelectively(alloc);
    defer walker.deinit();

    var total_size: u64 = 0;
    var file_count: u64 = 0;
    var dir_count: u64 = 0;
    var skipped_count: u64 = 0;

    var files: std.ArrayList(FileEntry) = .empty;
    var ext_map = std.StringHashMap(ExtStat).init(alloc);

    while (true) {
        const entry_opt = walker.next(io) catch {
            skipped_count += 1;
            continue;
        };
        const entry = entry_opt orelse break;

        switch (entry.kind) {
            .directory => {
                dir_count += 1;
                walker.enter(io, entry) catch {
                    skipped_count += 1;
                };
            },
            .file => {
                const st = entry.dir.statFile(io, entry.basename, .{}) catch {
                    skipped_count += 1;
                    continue;
                };
                const sz: u64 = @intCast(st.size);
                total_size += sz;
                file_count += 1;

                const path_copy = try alloc.dupe(u8, entry.path);
                try files.append(alloc, .{ .path = path_copy, .size = sz });

                const raw_ext = getExtension(entry.basename);
                const ext_lower = try std.ascii.allocLowerString(alloc, raw_ext);
                const gop = try ext_map.getOrPut(ext_lower);
                if (!gop.found_existing) {
                    gop.value_ptr.* = .{ .ext = ext_lower, .size = 0, .count = 0 };
                }
                gop.value_ptr.size += sz;
                gop.value_ptr.count += 1;
            },
            else => {},
        }
    }

    std.mem.sort(FileEntry, files.items, {}, descFile);

    var exts: std.ArrayList(ExtStat) = .empty;
    var ext_it = ext_map.valueIterator();
    while (ext_it.next()) |v| {
        try exts.append(alloc, v.*);
    }
    std.mem.sort(ExtStat, exts.items, {}, descExt);

    var sz_buf: [32]u8 = undefined;
    std.debug.print("\n{s}{s}zdu — Disk Usage Summary ({s}){s}\n", .{ c_bold, c_cyan, target, c_reset });
    std.debug.print("{s}------------------------------------------------------------{s}\n", .{ c_dim, c_reset });
    std.debug.print("  Total Size : {s}{s}{s}\n", .{ c_bold, formatSize(total_size, &sz_buf), c_reset });
    std.debug.print("  Files      : {s}{d}{s}    Folders: {s}{d}{s}", .{ c_green, file_count, c_reset, c_yellow, dir_count, c_reset });
    if (skipped_count > 0) {
        std.debug.print("    {s}Skipped (unreadable): {d}{s}", .{ c_red, skipped_count, c_reset });
    }
    std.debug.print("\n", .{});

    const top_files = @min(files.items.len, 10);
    std.debug.print("\n{s}{s}Top {d} Largest Files{s}\n", .{ c_bold, c_magenta, top_files, c_reset });
    for (files.items[0..top_files], 0..) |fe, idx| {
        const pct: f64 = if (total_size > 0)
            (@as(f64, @floatFromInt(fe.size)) / @as(f64, @floatFromInt(total_size))) * 100.0
        else
            0.0;
        std.debug.print("  {s}{d: >2}.{s} ", .{ c_dim, idx + 1, c_reset });
        printBar(pct, 18);
        std.debug.print(" {s}{d: >5.1}%{s}  {s}{s: >10}{s}  {s}\n", .{
            c_yellow,
            pct,
            c_reset,
            c_cyan,
            formatSize(fe.size, &sz_buf),
            c_reset,
            fe.path,
        });
    }

    const top_exts = @min(exts.items.len, 8);
    std.debug.print("\n{s}{s}Top {d} Extensions by Size{s}\n", .{ c_bold, c_magenta, top_exts, c_reset });
    for (exts.items[0..top_exts]) |ex| {
        const pct: f64 = if (total_size > 0)
            (@as(f64, @floatFromInt(ex.size)) / @as(f64, @floatFromInt(total_size))) * 100.0
        else
            0.0;
        std.debug.print("  {s}{s: <10}{s} ", .{ c_green, ex.ext, c_reset });
        printBar(pct, 18);
        std.debug.print(" {s}{d: >5.1}%{s}  {s}{s: >10}{s}  {s}({d} files){s}\n", .{
            c_yellow,
            pct,
            c_reset,
            c_cyan,
            formatSize(ex.size, &sz_buf),
            c_reset,
            c_dim,
            ex.count,
            c_reset,
        });
    }
    std.debug.print("\n", .{});
    _ = builtin;
}
