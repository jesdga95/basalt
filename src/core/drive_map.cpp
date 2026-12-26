// src/core/drive_map.cpp - see drive_map.hpp. Pure checks: no device, no allocation from the map's counts beyond data.
#include "drive_map.hpp"

#include <cstring>

namespace basalt::core {
namespace {

uint64_t le64(const uint8_t* b) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
    return v;
}

bool is_hex16(const char* p) {
    for (int i = 0; i < 16; ++i)
        if (!((p[i] >= '0' && p[i] <= '9') || (p[i] >= 'a' && p[i] <= 'f'))) return false;
    return true;
}

bool view_path(const std::string& path, int drive, std::string& tag, std::string& err) {
    // setup publishes /dev/mapper/basalt-<16 hex of pack and user>-<drive index>. A raw drive or any other name is not
    // a map setup made for this pack, and following it could leave the read-only view or the user's own storage.
    static const char kPrefix[] = "/dev/mapper/basalt-";
    if (path.size() > 63 || path.size() < 37 || path.compare(0, sizeof(kPrefix) - 1, kPrefix) != 0 || !is_hex16(path.data() + 19) ||
        path[35] != '-' || path.compare(36, std::string::npos, std::to_string(drive)) != 0) {
        err = "drive " + std::to_string(drive) + "'s path is not the read-only Basalt view setup publishes: " + path;
        return false;
    }
    if (drive == 0) {
        tag.assign(path, 19, 16);
    } else if (path.compare(19, 16, tag) != 0) {
        err = "the drive views do not carry one pack tag";
        return false;
    }
    return true;
}

}  // namespace

bool parse_drive_map(const uint8_t* data, size_t size, DriveMap& out, std::string& err) {
    if (!data || size < 32) { err = "too short for a map header"; return false; }
    if (std::memcmp(data, "PUMICE01", 8) != 0) { err = "not a PUMICE01 map"; return false; }
    const uint64_t pieces = le64(data + 8);
    const uint64_t pack = le64(data + 16);
    const uint64_t n_drives = le64(data + 24);
    if (n_drives < 1 || n_drives > 8) {
        err = "the map names " + std::to_string(n_drives) + " drives; a map has 1 to 8";
        return false;
    }
    if (pack == 0) { err = "the map's pack is empty"; return false; }
    if (pieces == 0) { err = "the map has no pieces"; return false; }
    if (pieces > pack / 512 + 1) { err = "the map has more pieces than the pack has sectors"; return false; }
    const uint64_t head = 32 + 64 * n_drives;
    if (size < head) { err = "too short for the drive paths"; return false; }
    const uint64_t tail = size - head;
    if (tail % 32 != 0 || tail / 32 != pieces) {
        err = "the map's length does not match its header (truncated, trailing bytes, or a false piece count)";
        return false;
    }

    DriveMap map;
    map.pack_bytes = pack;
    map.n_drives = (int) n_drives;
    map.paths.reserve((size_t) n_drives);
    std::string tag;
    for (uint64_t i = 0; i < n_drives; ++i) {
        const uint8_t* row = data + 32 + 64 * i;
        size_t len = 0;
        while (len < 64 && row[len] != 0) ++len;
        if (len == 64) { err = "drive " + std::to_string(i) + "'s path has no terminator"; return false; }
        for (size_t k = len + 1; k < 64; ++k)
            if (row[k] != 0) { err = "drive " + std::to_string(i) + "'s path has bytes after its terminator"; return false; }
        if (len == 0) { err = "drive " + std::to_string(i) + "'s path is empty"; return false; }
        for (size_t k = 0; k < len; ++k)
            if (row[k] < 0x20 || row[k] > 0x7e) { err = "drive " + std::to_string(i) + "'s path is not printable ASCII"; return false; }
        std::string path(reinterpret_cast<const char*>(row), len);
        if (!view_path(path, (int) i, tag, err)) return false;
        map.paths.push_back(std::move(path));
    }

    map.pieces.reserve((size_t) pieces);
    uint64_t cursor = 0;
    unsigned used = 0;
    for (uint64_t i = 0; i < pieces; ++i) {
        const uint8_t* row = data + head + 32 * i;
        const uint64_t file = le64(row), bytes = le64(row + 8), disk = le64(row + 16), at = le64(row + 24);
        if (disk >= n_drives) { err = "piece " + std::to_string(i) + " names a drive the map does not list"; return false; }
        if (file != cursor) { err = "piece " + std::to_string(i) + " starts at " + std::to_string(file) + ", not at the previous end " + std::to_string(cursor); return false; }
        if (file % 512 != 0) { err = "piece " + std::to_string(i) + " starts off a sector in the pack"; return false; }
        if (bytes == 0) { err = "piece " + std::to_string(i) + " is empty"; return false; }
        if (file > pack || bytes > pack - file) { err = "piece " + std::to_string(i) + " runs past the end of the pack"; return false; }
        const bool last = i + 1 == pieces;
        if (bytes % 512 != 0 && (!last || file + bytes != pack)) {
            err = "piece " + std::to_string(i) + " ends off a sector before the pack's end";
            return false;
        }
        if (at % 512 != 0) { err = "piece " + std::to_string(i) + "'s view offset is not sector aligned"; return false; }
        if (bytes > UINT64_MAX - at) { err = "piece " + std::to_string(i) + "'s view extent overflows"; return false; }
        used |= 1u << disk;
        cursor = file + bytes;
        map.pieces.push_back({file, bytes, disk, at});
    }
    if (cursor != pack) { err = "the pieces do not cover the pack"; return false; }
    if (used != ((1u << n_drives) - 1u)) { err = "a drive named by the map holds no pieces"; return false; }
    out = std::move(map);
    return true;
}

bool check_drive_map_bounds(const DriveMap& map, const uint64_t* drive_bytes, std::string& err) {
    if (!drive_bytes || map.n_drives < 1 || map.n_drives > 8 || map.paths.size() != (size_t) map.n_drives) {
        err = "a checked map needs one size per named drive";
        return false;
    }
    for (size_t i = 0; i < map.pieces.size(); ++i) {
        const DrivePiece& p = map.pieces[i];
        if (p.disk >= (uint64_t) map.n_drives) { err = "piece " + std::to_string(i) + " names an unlisted drive"; return false; }
        if (p.bytes > UINT64_MAX - p.at || p.at + p.bytes > drive_bytes[p.disk]) {
            err = "piece " + std::to_string(i) + " lies past the end of " + map.paths[p.disk];
            return false;
        }
    }
    return true;
}

}  // namespace basalt::core
