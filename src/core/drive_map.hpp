// src/core/drive_map.hpp - the drive map of a packed file, checked before a read uses it.
//
// The map is written by tools/direct/make_map.py and republished by tools/direct/isolate.py as read-only views of the
// pack's extents. Header: "PUMICE01", then piece count, the pack's bytes and the drive count; `drive count` 64-byte
// paths; then `piece count` rows of file offset, length, drive and offset inside that drive's view (all little endian).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// One run of the pack on one drive: `file` in the pack, `bytes` long, at `at` in the view of `disk`.
struct DrivePiece {
    uint64_t file = 0, bytes = 0, disk = 0, at = 0;
};

/// A checked drive map. Every piece is a positive run; rows cover the pack contiguously; only the last row may end
/// off a sector, at the pack's end; every drive named is used; paths are the read-only views setup publishes.
struct DriveMap {
    uint64_t pack_bytes = 0;
    int n_drives = 0;
    std::vector<std::string> paths;
    std::vector<DrivePiece> pieces;
};

/// Checks the exact bytes of a map file. On failure returns false with the reason in `err`; `out` is not used.
bool parse_drive_map(const uint8_t* data, size_t size, DriveMap& out, std::string& err);

/// Checks every piece lies inside the drive it names. `drive_bytes` has one size per path in `out.paths`.
bool check_drive_map_bounds(const DriveMap& map, const uint64_t* drive_bytes, std::string& err);

}  // namespace basalt::core
