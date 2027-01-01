// src/core/sidecar.cpp - validated sidecar resolution for PLE/Engram isolation and expert spill.
#include "basalt/core/sidecar.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace basalt::core {
namespace {

bool is_nonzero_digest(const uint8_t* d) {
    if (d == nullptr) return false;
    for (int i = 0; i < 32; ++i) {
        if (d[i] != 0) return true;
    }
    return false;
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

// A sidecar read without the file cache where the platform allows it: once a file has cached reads, NTFS completes its
// unbuffered ones one at a time (DirectFile::open), and those are the reads the sidecar is for.
class SidecarFile {
public:
    explicit SidecarFile(const std::string& path) : path_(path), direct_(platform::open_unbuffered(path)) {}
    ~SidecarFile() {
        if (direct_ >= 0) platform::close_fd(direct_);
        if (cached_ >= 0) platform::close_fd(cached_);
    }
    SidecarFile(const SidecarFile&) = delete;
    SidecarFile& operator=(const SidecarFile&) = delete;

    bool read(void* dst, uint64_t n, uint64_t off) {
        if (direct_ >= 0 && read_direct(dst, n, off)) return true;
        if (cached_ < 0) cached_ = platform::open_fd_utf8(path_);
        return cached_ >= 0 && platform::pread_all(cached_, dst, n, off);
    }

private:
    // Whole blocks into an aligned buffer, as an unbuffered descriptor wants them.
    bool read_direct(void* dst, uint64_t n, uint64_t off) {
        const uint64_t lead = off % kSidecarAlign;
        const uint64_t span = (lead + n + kSidecarAlign - 1) / kSidecarAlign * kSidecarAlign;
        auto* const buf = (uint8_t*) platform::alloc_aligned((size_t) span, kSidecarAlign);
        if (buf == nullptr) return false;
        uint64_t got = 0;
        while (got < lead + n) {
            const int64_t r = platform::pread(direct_, buf + got, (size_t) (span - got), off - lead + got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += (uint64_t) r;
        }
        const bool ok = got >= lead + n;
        if (ok) std::memcpy(dst, buf + lead, (size_t) n);
        platform::free_aligned(buf);
        return ok;
    }

    std::string path_;
    int direct_;
    int cached_ = -1;
};

// A run of sidecar bytes and where the same bytes sit in the pack.
struct Span {
    uint64_t pack_offset;
    uint64_t sidecar_offset;
    uint64_t bytes;
};

// Compares up to kSpotPages pages spread evenly over `spans` (taken end to end, first and last page included).
bool spot_check(const std::string& sidecar_path, const std::string& pack_path, const std::vector<Span>& spans,
                std::string& err) {
    constexpr uint64_t kPage = 4096;
    uint64_t total = 0;
    for (const Span& s : spans) total += s.bytes;
    if (total == 0) return true;
    const uint64_t pages = (total + kPage - 1) / kPage;
    const uint64_t n = std::min<uint64_t>((uint64_t) kSpotPages, pages);
    SidecarFile sidecar(sidecar_path);
    const int pack_fd = platform::open_fd_utf8(pack_path);
    if (pack_fd < 0) {
        err = "cannot open model pack to check sidecar " + sidecar_path + ": " + pack_path;
        return false;
    }
    std::vector<uint8_t> a(kPage), b(kPage);
    bool ok = true;
    for (uint64_t i = 0; i < n && ok; ++i) {
        uint64_t at = (n == 1 ? 0 : i * (pages - 1) / (n - 1)) * kPage;
        size_t k = 0;
        while (at >= spans[k].bytes) at -= spans[k++].bytes;
        const Span& s = spans[k];
        const uint64_t len = std::min(kPage, s.bytes - at);
        if (!sidecar.read(a.data(), len, s.sidecar_offset + at) ||
            !platform::pread_all(pack_fd, b.data(), len, s.pack_offset + at)) {
            err = "cannot read sidecar " + sidecar_path + " or model pack " + pack_path + " for the spot check";
            ok = false;
        } else if (std::memcmp(a.data(), b.data(), len) != 0) {
            err = "sidecar " + sidecar_path + " differs from the model pack at pack byte " +
                  std::to_string(s.pack_offset + at) + ": it is a stale or different copy";
            ok = false;
        }
    }
    platform::close_fd(pack_fd);
    return ok;
}

std::string trim_ascii(const std::string& s) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
    return s.substr(lo, hi - lo);
}

bool ple_layout(const std::string& path, uint64_t expected_n_rows, uint64_t expected_row_bytes,
                const uint8_t* expected_sha256, uint64_t& out_data_offset, std::string& err) {
    out_data_offset = 0;
    if (path.empty()) {
        err = "ple sidecar path is empty";
        return false;
    }
    uint64_t expected_bytes = 0;
    if (expected_n_rows == 0 || expected_row_bytes == 0 ||
        !mul_u64_checked(expected_n_rows, expected_row_bytes, expected_bytes)) {
        err = "invalid expected PLE table geometry";
        return false;
    }
    uint64_t fsz = 0;
    if (!platform::file_size(path, fsz)) {
        err = "cannot open PLE sidecar: " + path;
        return false;
    }
    if (fsz == 0) {
        err = "PLE sidecar is empty: " + path;
        return false;
    }

    if (fsz >= sizeof(PleSidecarHeader)) {
        PleSidecarHeader h{};
        if (!SidecarFile(path).read(&h, sizeof h, 0)) {
            err = "cannot read PLE sidecar header: " + path;
            return false;
        }
        if (std::memcmp(h.magic, kPleSidecarMagic, sizeof kPleSidecarMagic) == 0) {
            if (h.version != kSidecarVersion || h.reserved != 0) {
                err = "unsupported PLE sidecar version in " + path;
                return false;
            }
            if (h.data_offset < kSidecarAlign || (h.data_offset % kSidecarAlign) != 0) {
                err = "PLE sidecar data_offset is not 4096-byte aligned: " + path;
                return false;
            }
            if (h.row_bytes != expected_row_bytes || h.n_rows != expected_n_rows || h.data_bytes != expected_bytes) {
                err = "PLE sidecar geometry mismatch in " + path + " (got " + std::to_string(h.n_rows) + "x" +
                      std::to_string(h.row_bytes) + ", expected " + std::to_string(expected_n_rows) + "x" +
                      std::to_string(expected_row_bytes) + ")";
                return false;
            }
            if (h.data_offset > fsz || h.data_bytes > fsz - h.data_offset) {
                err = "PLE sidecar is truncated: " + path;
                return false;
            }
            if (is_nonzero_digest(expected_sha256) && is_nonzero_digest(h.sha256) &&
                std::memcmp(h.sha256, expected_sha256, 32) != 0) {
                err = "PLE sidecar SHA-256 does not match the model pack: " + path;
                return false;
            }
            out_data_offset = h.data_offset;
            return true;
        }
    }

    if (fsz == expected_bytes) {
        out_data_offset = 0;
        return true;
    }
    err = "PLE sidecar size mismatch in " + path + " (got " + std::to_string(fsz) + " bytes, expected " +
          std::to_string(expected_bytes) + " bytes raw or a BASALTPL headered sidecar)";
    return false;
}

bool expert_layout(const std::string& path, uint64_t primary_file_bytes, uint64_t section_offset,
                   uint64_t section_bytes, const uint8_t* expected_section_sha256, platform::DriveSpec& out_spec,
                   std::string& err) {
    out_spec = platform::DriveSpec{};
    if (path.empty()) {
        err = "expert spill sidecar path is empty";
        return false;
    }
    uint64_t fsz = 0;
    if (!platform::file_size(path, fsz)) {
        err = "cannot open expert spill sidecar: " + path;
        return false;
    }
    if (fsz == 0) {
        err = "expert spill sidecar is empty: " + path;
        return false;
    }

    if (fsz >= sizeof(ExpertSidecarHeader)) {
        SidecarFile file(path);
        ExpertSidecarHeader h{};
        if (!file.read(&h, sizeof h, 0)) {
            err = "cannot read expert spill sidecar header: " + path;
            return false;
        }
        if (std::memcmp(h.magic, kExpertSidecarMagic, sizeof kExpertSidecarMagic) == 0) {
            if (h.version != kSidecarVersion) {
                err = "unsupported expert spill sidecar version in " + path;
                return false;
            }
            if (h.n_extents == 0 || h.n_extents > kMaxSidecarExtents) {
                err = "invalid extent count in expert spill sidecar: " + path;
                return false;
            }
            if (h.data_offset < kSidecarAlign || (h.data_offset % kSidecarAlign) != 0 || h.data_offset > fsz) {
                err = "expert spill sidecar data_offset is invalid or unaligned: " + path;
                return false;
            }
            const uint64_t table_bytes = (uint64_t) h.n_extents * sizeof(ExpertSidecarExtent);
            if (sizeof(ExpertSidecarHeader) + table_bytes > h.data_offset) {
                err = "expert spill sidecar extent table overflows data_offset: " + path;
                return false;
            }
            if (section_bytes > 0 && h.source_bytes != section_bytes) {
                err = "expert spill sidecar section size mismatch in " + path + " (got " +
                      std::to_string(h.source_bytes) + ", expected " + std::to_string(section_bytes) + ")";
                return false;
            }
            if (is_nonzero_digest(expected_section_sha256) && is_nonzero_digest(h.section_sha256) &&
                std::memcmp(h.section_sha256, expected_section_sha256, 32) != 0) {
                err = "expert spill sidecar SHA-256 does not match the model pack: " + path;
                return false;
            }
            if ((section_offset % kSidecarAlign) != 0) {
                err = "primary experts section offset is not 4096-byte aligned";
                return false;
            }
            std::vector<ExpertSidecarExtent> raw_extents(h.n_extents);
            if (!file.read(raw_extents.data(), table_bytes, sizeof(ExpertSidecarHeader))) {
                err = "cannot read expert spill sidecar extent table: " + path;
                return false;
            }
            out_spec.path = path;
            out_spec.full_coverage = false;
            out_spec.extents.reserve(h.n_extents);
            uint64_t prev_sec_end = 0;
            for (size_t i = 0; i < raw_extents.size(); ++i) {
                const ExpertSidecarExtent& e = raw_extents[i];
                if (e.length == 0 || (e.section_offset % kSidecarAlign) != 0 || (e.length % kSidecarAlign) != 0 ||
                    (e.local_offset % kSidecarAlign) != 0) {
                    err = "expert spill sidecar extent is not 4096-byte aligned: " + path;
                    return false;
                }
                if (e.section_offset > UINT64_MAX - e.length || e.local_offset < h.data_offset ||
                    e.local_offset > fsz || e.length > fsz - e.local_offset) {
                    err = "expert spill sidecar extent lies past end of file: " + path;
                    return false;
                }
                if (section_bytes > 0 && (e.section_offset > section_bytes || e.length > section_bytes - e.section_offset)) {
                    err = "expert spill sidecar extent lies past end of experts section: " + path;
                    return false;
                }
                if (i > 0 && e.section_offset < prev_sec_end) {
                    err = "expert spill sidecar extents are not sorted and disjoint: " + path;
                    return false;
                }
                if (section_offset > UINT64_MAX - e.section_offset) {
                    err = "expert spill sidecar logical offset overflows: " + path;
                    return false;
                }
                prev_sec_end = e.section_offset + e.length;
                out_spec.extents.push_back(
                    platform::DriveExtent{section_offset + e.section_offset, e.length, e.local_offset});
            }
            return true;
        }
    }

    // Headerless fallback: exact full-pack mirror or exact experts-section mirror.
    if (primary_file_bytes > 0 && fsz == primary_file_bytes) {
        out_spec.path = path;
        out_spec.full_coverage = true;
        out_spec.logical_base = 0;
        out_spec.local_base = 0;
        out_spec.coverage_bytes = primary_file_bytes;
        return true;
    }
    if (section_bytes > 0 && fsz == section_bytes && (section_offset % kSidecarAlign) == 0) {
        out_spec.path = path;
        out_spec.full_coverage = true;
        out_spec.logical_base = section_offset;
        out_spec.local_base = 0;
        out_spec.coverage_bytes = section_bytes;
        return true;
    }
    err = "expert spill sidecar size mismatch in " + path + " (got " + std::to_string(fsz) +
          " bytes; expected a BASALTXS sidecar, a full pack mirror of " + std::to_string(primary_file_bytes) +
          " bytes, or an experts section mirror of " + std::to_string(section_bytes) + " bytes)";
    return false;
}

}  // namespace

bool resolve_ple_sidecar(const std::string& path, const std::string& pack_path, uint64_t pack_offset,
                         uint64_t expected_n_rows, uint64_t expected_row_bytes, const uint8_t* expected_sha256,
                         uint64_t& out_data_offset, std::string& err) {
    if (!ple_layout(path, expected_n_rows, expected_row_bytes, expected_sha256, out_data_offset, err)) return false;
    if (!spot_check(path, pack_path, {Span{pack_offset, out_data_offset, expected_n_rows * expected_row_bytes}},
                    err)) {
        out_data_offset = 0;
        return false;
    }
    return true;
}

bool resolve_expert_sidecar(const std::string& path, const std::string& pack_path, uint64_t primary_file_bytes,
                            uint64_t section_offset, uint64_t section_bytes, const uint8_t* expected_section_sha256,
                            platform::DriveSpec& out_spec, std::string& err) {
    if (!expert_layout(path, primary_file_bytes, section_offset, section_bytes, expected_section_sha256, out_spec,
                       err))
        return false;
    std::vector<Span> spans;
    if (!out_spec.full_coverage) {
        spans.reserve(out_spec.extents.size());
        for (const platform::DriveExtent& e : out_spec.extents)
            spans.push_back(Span{e.logical_offset, e.local_offset, e.length});
    } else if (section_bytes > 0) {
        // a full mirror serves the experts section, at the same place in the pack or from its own offset 0
        spans.push_back(Span{section_offset, out_spec.local_base + (section_offset - out_spec.logical_base),
                             section_bytes});
    } else {
        spans.push_back(Span{out_spec.logical_base, out_spec.local_base, out_spec.coverage_bytes});
    }
    if (!spot_check(path, pack_path, spans, err)) {
        out_spec = platform::DriveSpec{};
        return false;
    }
    return true;
}

bool parse_path_list(const std::string& raw, std::vector<std::string>& out, std::string& err) {
    out.clear();
    if (raw.empty()) return true;
    std::unordered_set<std::string> seen;
    size_t pos = 0;
    while (pos <= raw.size()) {
        const size_t comma = raw.find(',', pos);
        const std::string item =
            trim_ascii(comma == std::string::npos ? raw.substr(pos) : raw.substr(pos, comma - pos));
        if (item.empty()) {
            err = "empty entry in comma-separated path list";
            out.clear();
            return false;
        }
        if (!seen.insert(item).second) {
            err = "duplicate path in list: " + item;
            out.clear();
            return false;
        }
        out.push_back(item);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return true;
}

}  // namespace basalt::core
