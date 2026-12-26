// tests/core/drive_map_test.cpp - the map file the reader checks before it opens a drive: header, paths, rows and bounds.
#include "drive_map.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {

int failures = 0;
#define CHECK(c)                                                           \
    do {                                                                   \
        if (!(c)) {                                                        \
            ++failures;                                                    \
            std::printf("FAILED line %d: %s\n", __LINE__, #c);             \
        }                                                                  \
    } while (0)

void put64(uint8_t* data, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) data[off + (size_t) i] = (uint8_t) (v >> (8 * i));
}

void put64(std::vector<uint8_t>& data, size_t off, uint64_t v) {
    if (off + 8 > data.size()) return;
    put64(data.data(), off, v);
}

std::string view(const char* tag, int drive) {
    return std::string("/dev/mapper/basalt-") + tag + "-" + std::to_string(drive);
}

constexpr const char* kTag = "0123456789abcdef";

struct Row {
    uint64_t file, bytes, disk, at;
};

std::vector<uint8_t> build(const std::vector<std::string>& paths, const std::vector<Row>& rows, uint64_t pack) {
    std::vector<uint8_t> data(32 + 64 * paths.size() + 32 * rows.size(), 0);
    std::memcpy(data.data(), "PUMICE01", 8);
    put64(data, 8, rows.size());
    put64(data, 16, pack);
    put64(data, 24, paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        uint8_t* row = &data[32 + 64 * i];
        std::memset(row, 0, 64);
        std::memcpy(row, paths[i].data(), std::min(paths[i].size(), (size_t) 63));
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        uint8_t* row = &data[32 + 64 * paths.size() + 32 * i];
        put64(row, 0, rows[i].file);
        put64(row, 8, rows[i].bytes);
        put64(row, 16, rows[i].disk);
        put64(row, 24, rows[i].at);
    }
    return data;
}

void set_path(std::vector<uint8_t>& data, size_t i, const std::string& path) {
    uint8_t* row = &data[32 + 64 * i];
    std::memset(row, 0, 64);
    std::memcpy(row, path.data(), path.size());
}

DriveMap sentinel() {
    DriveMap out;
    out.pack_bytes = 777;
    out.n_drives = 1;
    out.paths.push_back("keep");
    return out;
}

bool rejects(const std::vector<uint8_t>& data) {
    DriveMap old = sentinel();
    DriveMap out = old;
    std::string err;
    const bool ok = parse_drive_map(data.data(), data.size(), out, err);
    CHECK(!ok);
    CHECK(!err.empty());
    CHECK(out.pack_bytes == old.pack_bytes && out.n_drives == old.n_drives && out.paths == old.paths &&
          out.pieces.empty());
    return !ok;
}

bool rejects_mutation(std::vector<uint8_t> data, size_t off, uint64_t value) {
    put64(data, off, value);
    return rejects(data);
}

void test_valid_maps() {
    {
        const std::vector<std::string> paths = {view(kTag, 0), view(kTag, 1)};
        const std::vector<Row> rows = {{0, 4096, 0, 0}, {4096, 4096, 1, 4096}};
        const std::vector<uint8_t> data = build(paths, rows, 8192);
        DriveMap map;
        std::string err;
        CHECK(parse_drive_map(data.data(), data.size(), map, err));
        CHECK(err.empty());
        CHECK(map.pack_bytes == 8192);
        CHECK(map.n_drives == 2);
        CHECK(map.paths == paths);
        CHECK(map.pieces.size() == 2);
        CHECK(map.pieces[0].file == 0 && map.pieces[0].bytes == 4096 && map.pieces[0].disk == 0 && map.pieces[0].at == 0);
        CHECK(map.pieces[1].file == 4096 && map.pieces[1].bytes == 4096 && map.pieces[1].disk == 1 && map.pieces[1].at == 4096);
    }
    {   // one drive holds every piece; the final piece ends off a sector exactly at the pack's end
        const std::vector<std::string> paths = {view(kTag, 0)};
        const std::vector<Row> rows = {{0, 512, 0, 0}, {512, 488, 0, 512}};
        const std::vector<uint8_t> data = build(paths, rows, 1000);
        DriveMap map;
        std::string err;
        CHECK(parse_drive_map(data.data(), data.size(), map, err));
        CHECK(map.pack_bytes == 1000 && map.n_drives == 1 && map.pieces.size() == 2);
        CHECK(map.pieces[1].file == 512 && map.pieces[1].bytes == 488 && map.pieces[1].at == 512);
    }
    {   // both sectors of a small pack, one piece per sector
        const std::vector<std::string> paths = {view(kTag, 0)};
        const std::vector<Row> rows = {{0, 512, 0, 0}, {512, 512, 0, 512}};
        const std::vector<uint8_t> data = build(paths, rows, 1024);
        DriveMap map;
        std::string err;
        CHECK(parse_drive_map(data.data(), data.size(), map, err));
        CHECK(map.pieces.size() == 2 && map.n_drives == 1);
    }
    {   // pieces of the same drive may sit at different view offsets
        const std::vector<std::string> paths = {view(kTag, 0)};
        const std::vector<Row> rows = {{0, 4096, 0, 0}, {4096, 4096, 0, 8192}};
        const std::vector<uint8_t> data = build(paths, rows, 8192);
        DriveMap map;
        std::string err;
        CHECK(parse_drive_map(data.data(), data.size(), map, err));
        CHECK(map.pieces.size() == 2 && map.pieces[1].at == 8192);
    }
}

void test_header_rejections() {
    const std::vector<std::string> paths = {view(kTag, 0), view(kTag, 1)};
    const std::vector<Row> rows = {{0, 4096, 0, 0}, {4096, 4096, 1, 4096}};
    const std::vector<uint8_t> good = build(paths, rows, 8192);

    {
        std::vector<uint8_t> empty;
        DriveMap out = sentinel();
        std::string err;
        CHECK(!parse_drive_map(nullptr, 0, out, err));
        CHECK(!err.empty());
        CHECK(!parse_drive_map(empty.data(), 0, out, err));
        CHECK(!err.empty());
    }
    {
        std::vector<uint8_t> short_data(good.begin(), good.begin() + 31);
        CHECK(rejects(short_data));
    }
    {
        std::vector<uint8_t> bad_magic = good;
        bad_magic[0] = 'X';
        CHECK(rejects(bad_magic));
    }
    CHECK(rejects_mutation(good, 24, 0));
    CHECK(rejects_mutation(good, 24, 9));
    CHECK(rejects_mutation(good, 16, 0));    // an empty pack
    CHECK(rejects_mutation(good, 8, 0));     // no pieces
    CHECK(rejects_mutation(good, 8, 18));    // more pieces than the pack has sectors (8192/512 + 1 = 17)
    CHECK(rejects_mutation(good, 8, 1));     // a false count: two rows follow, not one
    CHECK(rejects_mutation(good, 8, 3));     // a false count: three promised, two follow
    {
        std::vector<uint8_t> short_paths(good.begin(), good.begin() + 159);   // head is 32 + 64*2 = 160
        CHECK(rejects(short_paths));
    }
    {
        std::vector<uint8_t> truncated(good.begin(), good.end() - 1);
        CHECK(rejects(truncated));
    }
    {
        std::vector<uint8_t> trailing = good;
        trailing.push_back(0);
        CHECK(rejects(trailing));
    }
    {
        std::vector<uint8_t> trailing_row = good;
        trailing_row.insert(trailing_row.end(), 32, 0);
        CHECK(rejects(trailing_row));
    }
}

void test_path_rejections() {
    const std::vector<std::string> paths = {view(kTag, 0), view(kTag, 1)};
    const std::vector<Row> rows = {{0, 4096, 0, 0}, {4096, 4096, 1, 4096}};
    const std::vector<uint8_t> good = build(paths, rows, 8192);

    {   // a full row with no NUL is not a path
        std::vector<uint8_t> data = good;
        std::memset(&data[32], 'x', 64);
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        uint8_t* row = &data[32];
        row[40] = 'X';   // after the first NUL at 37
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        uint8_t* row = &data[32];
        row[0] = 0;
        CHECK(rejects(data));
    }
    for (const uint8_t bad : {(uint8_t) 0x1f, (uint8_t) 0x7f}) {
        std::vector<uint8_t> data = good;
        data[32 + 19] = bad;   // a control byte inside the tag
        CHECK(rejects(data));
    }
    for (const std::string& raw : {std::string("/dev/sda"), std::string("/dev/sdb"), std::string("/dev/../sda"),
                                   std::string("/dev/mapper/../sda")}) {
        std::vector<uint8_t> data = good;
        set_path(data, 0, raw);
        set_path(data, 1, "/dev/sdb");
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        set_path(data, 0, "/dev/other/basalt-0123456789abcdef-0");
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        set_path(data, 0, "/dev/mapper/basalt-0123456789ABCDEF-0");
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        set_path(data, 0, "/dev/mapper/basalt-0123456789abcde-0");
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        set_path(data, 0, "/dev/mapper/basalt-0123456789abcdef");
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        set_path(data, 0, "/dev/mapper/basalt-0123456789abcdef-00");
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;
        set_path(data, 0, "/dev/mapper/basalt-0123456789abcdef-0/");
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;   // drive 1 names drive 0's view
        set_path(data, 1, view(kTag, 0));
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;   // drive 1 carries another pack tag
        set_path(data, 1, view("fedcba9876543210", 1));
        CHECK(rejects(data));
    }
    {
        std::vector<uint8_t> data = good;   // control byte beyond the terminator cannot hide either
        uint8_t* row = &data[96];
        row[40] = 0x01;
        CHECK(rejects(data));
    }
}

void test_piece_rejections() {
    const std::vector<std::string> paths = {view(kTag, 0), view(kTag, 1)};
    const std::vector<Row> rows = {{0, 4096, 0, 0}, {4096, 4096, 1, 4096}};
    const std::vector<uint8_t> good = build(paths, rows, 8192);

    {
        const std::vector<Row> bad = {{0, 4096, 0, 0}, {4096, 4096, 2, 4096}};
        CHECK(rejects(build(paths, bad, 8192)));
    }
    {
        const std::vector<Row> bad = {{0, 4096, 0, 0}, {4608, 3584, 1, 4096}};
        CHECK(rejects(build(paths, bad, 8192)));
    }
    {
        const std::vector<Row> bad = {{0, 0, 0, 0}};
        CHECK(rejects(build({paths[0]}, bad, 512)));
    }
    {
        const std::vector<Row> bad = {{4096, 4096, 0, 0}};
        CHECK(rejects(build({paths[0]}, bad, 8192)));
    }
    {
        const std::vector<Row> bad = {{0, 8704, 0, 0}};
        CHECK(rejects(build({paths[0]}, bad, 8192)));
    }
    {
        const std::vector<Row> bad = {{0, 512, 0, 1}};
        CHECK(rejects(build({paths[0]}, bad, 512)));
    }
    {
        const std::vector<Row> bad = {{0, 768, 0, 0}, {768, 256, 0, 768}};
        CHECK(rejects(build({paths[0]}, bad, 1024)));
    }
    {
        const std::vector<Row> bad = {{0, 512, 0, 0}, {512, 488, 0, 512}};
        CHECK(rejects(build({paths[0]}, bad, 1024)));
    }
    {   // an aligned offset whose extent wraps past UINT64_MAX
        const uint64_t at = UINT64_MAX - 511;
        CHECK(at % 512 == 0);
        const std::vector<Row> bad = {{0, 1024, 0, at}};
        CHECK(rejects(build({paths[0]}, bad, 1024)));
    }
    {   // no drive is left out
        const std::vector<Row> bad = {{0, 4096, 0, 0}, {4096, 4096, 0, 4096}};
        CHECK(rejects(build(paths, bad, 8192)));
    }
    {   // the pieces stop short of the pack's end
        const std::vector<Row> bad = {{0, 4096, 0, 0}};
        CHECK(rejects(build({paths[0]}, bad, 8192)));
    }
    {
        DriveMap map;
        std::string err;
        CHECK(parse_drive_map(good.data(), good.size(), map, err));
    }
}

void test_bounds() {
    const std::vector<std::string> paths = {view(kTag, 0)};
    {
        const std::vector<Row> rows = {{0, 512, 0, 0}, {512, 1024, 0, 512}};
        const std::vector<uint8_t> data = build(paths, rows, 1536);
        DriveMap map;
        std::string err;
        CHECK(parse_drive_map(data.data(), data.size(), map, err));
        uint64_t sizes[1] = {1536};
        CHECK(check_drive_map_bounds(map, sizes, err));
        sizes[0] = 1535;
        err.clear();
        CHECK(!check_drive_map_bounds(map, sizes, err));
        CHECK(!err.empty());
        CHECK(err.find("/dev/mapper/basalt-0123456789abcdef-0") != std::string::npos);
        sizes[0] = UINT64_MAX;
        CHECK(check_drive_map_bounds(map, sizes, err));
    }
    {
        DriveMap map;
        map.n_drives = 1;
        map.paths = {view(kTag, 0)};
        uint64_t sizes[1] = {0};
        std::string err;
        CHECK(check_drive_map_bounds(map, sizes, err));   // no pieces, nothing to exceed
    }
    {
        DriveMap map;
        map.n_drives = 1;
        map.paths = {view(kTag, 0)};
        map.pieces = {{0, 1024, 0, UINT64_MAX - 511}};
        uint64_t sizes[1] = {UINT64_MAX};
        std::string err;
        CHECK(!check_drive_map_bounds(map, sizes, err));
        CHECK(!err.empty());
    }
    {
        DriveMap map;
        map.n_drives = 2;
        map.paths = {view(kTag, 0), view(kTag, 1)};
        map.pieces = {{0, 512, 2, 0}};
        uint64_t sizes[2] = {1024, 1024};
        std::string err;
        CHECK(!check_drive_map_bounds(map, sizes, err));
        CHECK(!err.empty());
    }
    {
        DriveMap map;
        map.n_drives = 1;
        map.paths = {view(kTag, 0)};
        map.pieces = {{0, 512, 0, 0}};
        uint64_t sizes[2] = {1024, 1024};
        std::string err;
        CHECK(!check_drive_map_bounds(map, nullptr, err));
        CHECK(!err.empty());
        CHECK(!check_drive_map_bounds(DriveMap{}, sizes, err));
        CHECK(!err.empty());
        map.paths.clear();
        CHECK(!check_drive_map_bounds(map, sizes, err));
        CHECK(!err.empty());
    }
}

}  // namespace

int main() {
    test_valid_maps();
    test_header_rejections();
    test_path_rejections();
    test_piece_rejections();
    test_bounds();
    if (failures) {
        std::printf("drive_map: %d failures\n", failures);
        return 1;
    }
    std::printf("drive_map: ok\n");
    return 0;
}
