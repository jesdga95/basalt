// include/basalt/core/sidecar.hpp - validated sidecar descriptors for PLE/Engram isolation and expert spill.
//
// Two small, sector-aligned little-endian container formats let a user place an extracted PLE/Engram table or a
// partial/full expert-section copy on another drive without modifying the source .basalt pack:
//
//   1. PLE/Engram sidecar ("BASALTPL", version 1):
//        PleSidecarHeader (80 bytes), zero-padded to 4096-aligned `data_offset`, followed by `n_rows * row_bytes`
//        raw table bytes. A headerless raw file whose exact byte length matches `n_rows * row_bytes` is also accepted.
//
//   2. Expert-spill sidecar ("BASALTXS", version 1):
//        ExpertSidecarHeader (64 bytes), followed immediately by `n_extents` sorted non-overlapping
//        ExpertSidecarExtent records (24 bytes each), zero-padded to 4096-aligned `data_offset`, followed by extent
//        payloads. A headerless full-pack mirror (exact primary file size) or raw experts-section mirror (exact
//        section size) is also accepted.
//
// A header's SHA-256 is compared with the pack's section digest only when both carry one. Every sidecar, headered
// or not, is then spot-checked: up to kSpotPages pages spread over the bytes it serves (the first and last always
// among them) must equal the same bytes of the pack, so a stale or different copy fails to open.
#pragma once

#include "basalt/platform/multi_direct_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

constexpr uint32_t kSidecarVersion = 1;
constexpr uint64_t kSidecarAlign = 4096;
constexpr uint32_t kMaxSidecarExtents = 65536;
constexpr int kSpotPages = 16;

constexpr char kPleSidecarMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'P', 'L'};
constexpr char kExpertSidecarMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'X', 'S'};

struct PleSidecarHeader {
    char magic[8];
    uint32_t version;
    uint32_t reserved;
    uint64_t row_bytes;
    uint64_t n_rows;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint8_t sha256[32];
};
static_assert(sizeof(PleSidecarHeader) == 80);

struct ExpertSidecarHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_extents;
    uint64_t source_bytes;
    uint64_t data_offset;
    uint8_t section_sha256[32];
};
static_assert(sizeof(ExpertSidecarHeader) == 64);

struct ExpertSidecarExtent {
    uint64_t section_offset;
    uint64_t length;
    uint64_t local_offset;
};
static_assert(sizeof(ExpertSidecarExtent) == 24);

/// Validates a PLE/Engram sidecar file against expected row geometry (and optional 32-byte SHA-256), then spot-checks
/// it against the table at `pack_offset` in `pack_path`.
/// On success, sets `out_data_offset` to the 4096-aligned byte offset of row 0 in `path`.
bool resolve_ple_sidecar(const std::string& path, const std::string& pack_path, uint64_t pack_offset,
                         uint64_t expected_n_rows, uint64_t expected_row_bytes, const uint8_t* expected_sha256,
                         uint64_t& out_data_offset, std::string& err);

/// Validates an expert-spill sidecar file against the primary pack and `experts` section geometry, then spot-checks
/// the bytes it serves against `pack_path` (`primary_file_bytes` long).
/// On success, populates `out_spec` for attachment to platform::MultiDirectFile.
bool resolve_expert_sidecar(const std::string& path, const std::string& pack_path, uint64_t primary_file_bytes,
                            uint64_t section_offset, uint64_t section_bytes, const uint8_t* expected_section_sha256,
                            platform::DriveSpec& out_spec, std::string& err);

/// Splits a comma-separated list of file paths, trimming surrounding ASCII whitespace.
/// Empty `raw` yields an empty `out` and returns true. Blank items or duplicates fail with `err`.
bool parse_path_list(const std::string& raw, std::vector<std::string>& out, std::string& err);

}  // namespace basalt::core
