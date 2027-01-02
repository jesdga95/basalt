// src/platform/memory_available.cpp - see include/basalt/platform/memory.hpp.
// This file: the memory the host can give (the cgroup and /proc readers), the RAM budget, the memory watchdog and the
// RAM guard.
#include "memory_internal.hpp"

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <cwchar>

namespace basalt::platform {

namespace {
// `avail` less the CMA pageblocks (see HostMemory::pinnable)
uint64_t less_cma(uint64_t avail, uint64_t cma_free, uint64_t cma_total) {
    return avail - std::min(avail, std::max(cma_free, cma_total));
}
}  // namespace

uint64_t arc_evictable_bytes(const std::string& arcstats) {
    uint64_t size = 0, minimum = 0, clean = 0;
    int found = 0;
    std::istringstream in(arcstats);
    for (std::string line; std::getline(in, line);) {
        std::istringstream fields(line);   // "<name> <type> <value>"
        std::string name;
        uint64_t type = 0, value = 0;
        if (!(fields >> name >> type >> value)) continue;
        if (name == "size") size = value;
        else if (name == "c_min") minimum = value;
        else if (name == "mru_evictable_data" || name == "mru_evictable_metadata" || name == "mfu_evictable_data" ||
                 name == "mfu_evictable_metadata") clean += std::min(value, std::numeric_limits<uint64_t>::max() - clean);
        else continue;
        ++found;
    }
    if (found != 6) return 0;
    // The counters are read one by one, so their sum may pass the size.
    clean = std::min(clean, size);
    return size - clean >= minimum ? clean : size - std::min(size, minimum);
}

uint64_t arc_evictable_memory(const std::string& path_arg) {
    const std::string path = path_arg.empty() ? arcstats_path() : path_arg;
    if (path.empty()) return 0;
    std::ifstream in(path);
    if (!in) return 0;
    std::ostringstream text;
    text << in.rdbuf();
    return arc_evictable_bytes(text.str());
}

#if defined(_WIN32)
namespace {
constexpr uint64_t kUInt64Max = std::numeric_limits<uint64_t>::max();

// An MB count as bytes, saturating: a registry value past 2^44 MB would wrap the shift.
uint64_t mb_to_bytes(unsigned long long mb) { return mb > (kUInt64Max >> 20) ? kUInt64Max : mb << 20; }
uint64_t saturating_add(uint64_t a, uint64_t b) { return b > kUInt64Max - a ? kUInt64Max : a + b; }

// A whole "<n>" field, false when it carries anything else (a partial read would credit a bogus size).
bool parse_mb(const std::wstring& s, unsigned long long& out) {
    if (s.empty()) return false;
    for (const wchar_t c : s)
        if (c < L'0' || c > L'9') return false;   // a sign or a stray character is not a size
    wchar_t* end = nullptr;
    errno = 0;
    const unsigned long long v = wcstoull(s.c_str(), &end, 10);
    if (errno == ERANGE) return false;   // a size past 2^64 is not a size the registry writes
    if (end != s.c_str() + s.size()) return false;
    out = v;
    return true;
}

// One "<path> <size MB>" entry's volume root ("C:\") and its free bytes, 0 when unreadable. Page-file paths are
// drive-letter paths; a \\?\ or UNC form yields no root and no credit.
uint64_t volume_free_bytes(const std::wstring& path) {
    if (path.size() < 3 || path[1] != L':' || path[2] != L'\\') return 0;
    wchar_t root[4] = {path[0], L':', L'\\', L'\0'};
    ULARGE_INTEGER free_bytes{};
    return GetDiskFreeSpaceExW(root, &free_bytes, nullptr, nullptr) ? free_bytes.QuadPart : 0;
}

// "<path> <n>" or "<path> <n> <m>": the sizes are the trailing tokens, so a path with spaces survives.
// False when the entry carries no number at all.
bool split_sizes(const std::wstring& s, std::wstring& path, std::vector<std::wstring>& nums) {
    nums.clear();
    size_t end = s.size();
    while (nums.size() < 2 && end > 0) {
        const size_t sp = s.find_last_of(L" \t", end - 1);
        if (sp == std::wstring::npos) break;
        const std::wstring token = s.substr(sp + 1, end - sp - 1);
        if (!token.empty()) nums.insert(nums.begin(), token);   // stray separators leave no empty size
        end = sp;
    }
    if (nums.empty()) return false;
    path = s.substr(0, end);
    return true;
}

// ExistingPageFiles names files with an NT prefix ("\??\C:\..." or "\\?\C:\..."); drop it so the path
// compares with the drive-letter form PagingFiles uses.
std::wstring normalize_pagefile_path(const std::wstring& path) {
    if (path.size() > 4 && (path.compare(0, 4, L"\\??\\") == 0 || path.compare(0, 4, L"\\\\?\\") == 0))
        return path.substr(4);
    return path;
}

// Trailing separators leave blanks on the path split_sizes returns; matching and dedup need the clean form.
void trim_path(std::wstring& path) {
    while (!path.empty() && (path.back() == L' ' || path.back() == L'\t')) path.pop_back();
}

// PagingFiles is the *pending* configuration: a page-file change applies at the next boot, so a maximum
// raised since then is not yet a ceiling Windows will honor, and crediting it would overstate the commit
// headroom. No API exposes the active maximum; the Memory Management key's last-write time is the only
// signal, and the boot's own writes land within the first minutes, so a write later than the grace means
// the configuration may be pending and no growth is credited (the raw ullAvailPageFile still counts).
// Unknown (the key or its write time unreadable) is treated the same: no credit rather than a guess.
bool pagefile_config_pending() {
    constexpr unsigned long long kBootWriteGraceSeconds = 300;
    HKEY k = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE,
                      L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management", 0,
                      KEY_QUERY_VALUE, &k) != ERROR_SUCCESS)
        return true;
    FILETIME ft{};
    const LSTATUS rc = RegQueryInfoKey(k, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, &ft);
    RegCloseKey(k);
    if (rc != ERROR_SUCCESS) return true;
    ULARGE_INTEGER w{};
    w.LowPart = ft.dwLowDateTime;
    w.HighPart = ft.dwHighDateTime;
    const unsigned long long write_unix = (w.QuadPart - 116444736000000000ull) / 10000000ull;
    FILETIME now_ft{};
    GetSystemTimeAsFileTime(&now_ft);
    ULARGE_INTEGER now{};
    now.LowPart = now_ft.dwLowDateTime;
    now.HighPart = now_ft.dwHighDateTime;
    const unsigned long long now_unix = (now.QuadPart - 116444736000000000ull) / 10000000ull;
    const unsigned long long boot_unix = now_unix - GetTickCount64() / 1000ull;
    return write_unix > boot_unix + kBootWriteGraceSeconds;
}

// The page file's growth headroom in bytes: GlobalMemoryStatusEx's ullAvailPageFile counts the file as it is
// now, but Windows grows a page file with room left on demand - when the disk has the room. The credit is the
// configured maximum minus the current size (ExistingPageFiles, else the initial size as a floor), per file,
// capped by the free bytes of the volume it lives on, shared between the files of one volume, and bounded in
// aggregate by the sum of the maxima minus the current page-file total (ullTotalPageFile - ullTotalPhys),
// which covers the case where a file has already grown past its initial size and ExistingPageFiles carries
// no size at all, and the whole credit is withheld while the Memory Management key was written after
// boot (a page-file change that has not been restarted through may name maxima Windows does not honor
// yet). 0 when the registry is unreadable or every file is already at its maximum or its disk is
// full. A system-managed file (no sizes in PagingFiles) gets no credit: the registry hides its maximum.
uint64_t pagefile_growth_bytes(uint64_t current_pagefile_bytes) {
    wchar_t buf[8192];
    DWORD cb = sizeof buf;
    if (RegGetValueW(HKEY_LOCAL_MACHINE,
                     L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management", L"PagingFiles",
                     RRF_RT_REG_MULTI_SZ, nullptr, buf, &cb) != ERROR_SUCCESS)
        return 0;
    if (pagefile_config_pending()) return 0;   // the maxima may not be active yet
    // the files' current sizes, "<path> <MB>" each; a file missing here keeps its initial size as the floor
    std::vector<std::pair<std::wstring, uint64_t>> current;
    wchar_t ebuf[8192];
    DWORD ecb = sizeof ebuf;
    if (RegGetValueW(HKEY_LOCAL_MACHINE,
                     L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management", L"ExistingPageFiles",
                     RRF_RT_REG_MULTI_SZ, nullptr, ebuf, &ecb) == ERROR_SUCCESS) {
        for (const wchar_t* s = ebuf; *s; s += wcslen(s) + 1) {
            std::wstring path;
            std::vector<std::wstring> nums;
            unsigned long long mb = 0;
            if (!split_sizes(s, path, nums) || nums.size() != 1 || !parse_mb(nums[0], mb)) continue;
            path = normalize_pagefile_path(path);
            trim_path(path);
            current.emplace_back(path, mb_to_bytes(mb));
        }
    }
    // what each volume can still hold, so two page files on one volume share its free bytes
    std::vector<std::pair<std::wstring, uint64_t>> vol_free;
    std::vector<std::wstring> seen;   // duplicate entries credit one file once
    uint64_t sum_max_bytes = 0;
    uint64_t growth = 0;
    for (const wchar_t* s = buf; *s; s += wcslen(s) + 1) {
        // each entry: "<path> <initial MB> [<maximum MB>]"; a missing or zero maximum means no growth, and a
        // malformed field means no credit rather than a bogus one
        std::wstring path;
        std::vector<std::wstring> nums;
        if (!split_sizes(s, path, nums)) continue;
        path = normalize_pagefile_path(path);
        trim_path(path);
        // a bare number left at the path's end means the entry carried three or more sizes: the last two
        // were taken as init/max and the first is really part of the path's numbers - not a registry shape,
        // so no credit rather than a misread maximum
        {
            const size_t sp = path.find_last_of(L" \t");
            unsigned long long tail = 0;
            if (sp != std::wstring::npos && parse_mb(path.substr(sp + 1), tail)) continue;
        }
        if (path.size() < 3 || path[1] != L':' || path[2] != L'\\') continue;   // not a drive-letter path
        unsigned long long init_mb = 0, max_mb = 0;
        if (!parse_mb(nums[0], init_mb)) continue;
        if (nums.size() > 1 && !parse_mb(nums[1], max_mb)) continue;
        if (nums.size() < 2 || max_mb == 0) continue;
        bool duplicate = false;
        for (const auto& p : seen)
            if (_wcsicmp(p.c_str(), path.c_str()) == 0) { duplicate = true; break; }
        if (duplicate) continue;
        seen.push_back(path);
        sum_max_bytes = saturating_add(sum_max_bytes, mb_to_bytes(max_mb));
        uint64_t cur_bytes = mb_to_bytes(init_mb);
        for (const auto& c : current)
            if (_wcsicmp(c.first.c_str(), path.c_str()) == 0) cur_bytes = std::max(cur_bytes, c.second);
        const uint64_t cur_mb = cur_bytes >> 20;
        const uint64_t want = max_mb > cur_mb ? mb_to_bytes(max_mb - cur_mb) : 0;
        if (want == 0) continue;
        const std::wstring root = path.substr(0, 3);   // "C:\" for a drive-letter path
        uint64_t* disk = nullptr;
        for (auto& v : vol_free)
            if (_wcsicmp(v.first.c_str(), root.c_str()) == 0) { disk = &v.second; break; }
        if (!disk) {
            vol_free.emplace_back(root, volume_free_bytes(path));
            disk = &vol_free.back().second;
        }
        const uint64_t take = want < *disk ? want : *disk;
        *disk -= take;
        growth = saturating_add(growth, take);
    }
    // The per-file floors use the initial size, which understates a file that has already grown; the
    // system-wide current total bounds the credit by what the maxima can still add. A missing total
    // (current_pagefile_bytes == 0) leaves the per-file credit as it stands.
    if (current_pagefile_bytes > 0 && sum_max_bytes > current_pagefile_bytes) {
        const uint64_t bound = sum_max_bytes - current_pagefile_bytes;
        if (growth > bound) growth = bound;
    } else if (current_pagefile_bytes > 0) {
        growth = 0;   // the files already hold at least the sum of their maxima
    }
    return growth;
}

// The OS's own reading, before a container limit lowers it (available_memory). A failed query returns zeros.
HostMemory os_memory() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return {};
    // ullAvailPageFile counts the page file as it is now; add what it can still grow to, so the commit
    // bound does not strangle allocations the OS would satisfy by growing the file (the RAM bound then
    // applies through capped_commit_available as before).
    // ullTotalPageFile is the RAM plus the page files as they are now; the difference is the current
    // page-file total, which bounds how much more the configured maxima can still add.
    const uint64_t current_pagefile = ms.ullTotalPageFile > ms.ullTotalPhys
                                          ? (uint64_t) (ms.ullTotalPageFile - ms.ullTotalPhys)
                                          : 0;
    const uint64_t avail_commit = saturating_add((uint64_t) ms.ullAvailPageFile,
                                                 pagefile_growth_bytes(current_pagefile));
    return commit_limited_memory((uint64_t) ms.ullAvailPhys, avail_commit);
}
uint64_t os_available_memory() { return os_memory().available; }
uint64_t os_pinnable_memory() { return os_available_memory(); }
}  // namespace
#else
namespace {
// One "<key>: <n> kB" line of /proc/meminfo in bytes (0 when absent).
uint64_t meminfo_bytes(const char* key) {
    std::ifstream in("/proc/meminfo");
    std::string line;
    const std::string k = std::string(key) + ":";
    while (std::getline(in, line))
        if (line.compare(0, k.size(), k) == 0) return std::strtoull(line.c_str() + k.size(), nullptr, 10) * 1024;
    return 0;
}

// The OS's own reading, before a container limit lowers it (available_memory).
uint64_t os_available_memory() {
    const uint64_t avail = meminfo_bytes("MemAvailable");
    return avail > 0 ? avail + arc_evictable_memory() : 0;
}
uint64_t os_pinnable_memory() {
    return less_cma(os_available_memory(), meminfo_bytes("CmaFree"), meminfo_bytes("CmaTotal"));
}
HostMemory os_memory() {
    HostMemory m;
    m.available = m.pinnable = m.host_available = m.host_pinnable = os_available_memory();
    return m;
}
}  // namespace
#endif

uint64_t total_physical_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
#endif
}

namespace {

bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;
    std::ostringstream text;
    text << input.rdbuf();
    return text.good() && parse_cgroup_memory_stat(text.str(), current, stat);
}

// cgroup v1's memory.stat: the group's hierarchical counters (total_*), the same allowance as v2's.  False when the
// file or total_inactive_file is missing (the usage is then taken as it is).
bool read_cgroup_v1_memory_stat(const std::filesystem::path& path, uint64_t usage, CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;
    bool inactive_file = false;
    std::string key;
    uint64_t value = 0, active_file = 0;
    while (input >> key >> value) {
        if (key == "total_inactive_file") { stat.inactive_file = value; inactive_file = true; }
        else if (key == "total_active_file") active_file = value;
        else if (key == "total_dirty") stat.file_dirty = value;
        else if (key == "total_writeback") stat.file_writeback = value;
    }
    if (!inactive_file) return false;
    stat.file = stat.inactive_file + active_file;
    stat.current = usage;
    stat.valid = true;
    return true;
}

}  // namespace

bool parse_cgroup_memory_stat(const std::string& text, uint64_t current, CgroupMemoryStat& stat) {
    stat = CgroupMemoryStat{};
    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false, shmem = false;
    std::istringstream input(text);
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;

        auto take = [&](bool& seen, uint64_t& out) {
            if (seen) return false;
            seen = true;
            out = value;
            return true;
        };
        if (key == "file") { if (!take(file, stat.file)) return false; }
        else if (key == "shmem") { if (!take(shmem, stat.shmem)) return false; }
        else if (key == "inactive_file") { if (!take(inactive_file, stat.inactive_file)) return false; }
        else if (key == "file_dirty") { if (!take(file_dirty, stat.file_dirty)) return false; }
        else if (key == "file_writeback") { if (!take(file_writeback, stat.file_writeback)) return false; }
    }
    if (!inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // Clean file pages are reclaimable.  The page cache is the active and inactive lists together (`file`; the
    // inactive list alone when the file total is not reported), because the container's own reads move pages to
    // the active list.  The counters can race memory.current, so bound them to charged usage first.
    // `file` counts shared memory too (pinned host buffers, tmpfs), which reclaim never frees: it is left out.
    const uint64_t page_cache = stat.file > stat.shmem ? stat.file - stat.shmem : 0;
    uint64_t reclaimable = std::min(std::max(page_cache, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    // Keep a margin: part of the cache is mapped or locked and does not come back on demand.
    reclaimable -= std::min(reclaimable / 2, limit / 64);

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

namespace {
struct LoadMemorySample {
    uint64_t floor;
    uint64_t host_available = 0;
    const char* source = "OS";
    std::filesystem::path group{};
    bool leaf = false;
    uint64_t cgroup_limit = 0;
    uint64_t cgroup_current = 0;
    uint64_t cgroup_file = 0;

    void limited_by(uint64_t room, uint64_t available, const char* metric, const std::filesystem::path& path,
                    bool is_leaf, uint64_t cap, uint64_t current, uint64_t file) {
        if (room >= available || room >= floor) return;
        source = metric;
        group = path;
        leaf = is_leaf;
        cgroup_limit = cap;
        cgroup_current = current;
        cgroup_file = file;
    }
};

bool read_host_available_memory(HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg,
                                const std::string& cgroup_root_arg, const std::string& arcstats_arg,
                                LoadMemorySample* sample = nullptr) {
    m = HostMemory{};
    const std::string meminfo = meminfo_arg.empty() ? basalt::platform::meminfo_path() : meminfo_arg;
    const std::string self_cgroup = self_cgroup_arg.empty() ? basalt::platform::self_cgroup_path() : self_cgroup_arg;
    const std::string cgroup_root = cgroup_root_arg.empty() ? basalt::platform::cgroup_root() : cgroup_root_arg;
    if (meminfo.empty()) {
        // No memory accounting files and no cgroup hierarchy here: the OS reading is the whole answer, and there is
        // no container limit tighter than it.
        m = os_memory();
        if (m.available == 0) return false;
        if (sample) sample->host_available = m.physical().available;
        return true;
    }
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0, cma_free = 0, cma_total = 0, mem_free = 0;
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && unit == "kB" && value <= std::numeric_limits<uint64_t>::max() / 1024) {
            if (key == "MemAvailable:") bytes = value * 1024;
            else if (key == "CmaFree:") cma_free = value * 1024;
            else if (key == "CmaTotal:") cma_total = value * 1024;
            else if (key == "MemFree:") mem_free = value * 1024;
        }
    }
    if (bytes == 0) return false;
    const uint64_t arc = meminfo_arg.empty() || !arcstats_arg.empty() ? arc_evictable_memory(arcstats_arg) : 0;
    bytes += std::min(arc, std::numeric_limits<uint64_t>::max() - bytes);
    if (sample) {
        sample->source = arc > 0 ? "MemAvailable and ZFS cache" : "MemAvailable";
        sample->host_available = bytes;
    }
    // A long-term pin moves its pages out of CMA pageblocks, so neither their free pages nor the cache MemAvailable
    // counts in them is pinnable: the CMA area is left out, or CmaFree where that is the larger (a CmaTotal of 0
    // beside free CMA pages is reported too).
    m.host_available = bytes;
    m.host_pinnable = less_cma(bytes, cma_free, cma_total);
    m.pinnable = m.host_pinnable;
    m.free = mem_free;
    m.cma_free = cma_free;
    m.cma_total = cma_total;
    // The tightest cgroup limit of this process's group and its ancestors.  A group whose path is not visible here
    // (a container's own cgroup namespace shows its group as the mount's root) is read at that root; a group without
    // a readable limit has none of its own.  No cgroup file or line: MemAvailable alone.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v2_path, v1_path;   // the unified group; the v1 memory controller's group
    if (std::ifstream groups(self_cgroup); groups) {
        while (std::getline(groups, line)) {
            if (line.rfind("0::/", 0) == 0) {
                v2 = true;
                v2_path = line.substr(4);
                continue;
            }
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
        }
    }
    // the group's directory under `top`, or `top` itself when the group is not visible there
    auto visible_group = [](const std::filesystem::path& top, const std::string& rel) {
        const std::string sub = rel.substr(rel.rfind('/', 0) == 0 ? 1 : 0);
        if (sub.empty()) return top;
        auto path = (top / sub).lexically_normal();
        if (path.string().rfind(top.string(), 0) != 0 || !std::filesystem::is_directory(path)) return top;
        return path;
    };
    auto account = [&](uint64_t cap, uint64_t room, uint64_t raw_room, uint64_t current, uint64_t file,
                       const auto& path, bool leaf, const char* metric) {
        if (sample) sample->limited_by(room, bytes, metric, path, leaf, cap, current, file);
        bytes = std::min(bytes, room);
        m.cgroup_limit = std::min(m.cgroup_limit, cap);
        m.cgroup_available = std::min(m.cgroup_available, room);
        m.cgroup_free = std::min(m.cgroup_free, raw_room);
        if (!leaf) {
            m.ancestor_limit = std::min(m.ancestor_limit, cap);
            m.ancestor_available = std::min(m.ancestor_available, room);
        }
    };
    if (!v1_path.empty()) {
        // cgroup v1 (also the hybrid layout, where the unified line carries no memory controller): the memory
        // controller's memory.limit_in_bytes - memory.usage_in_bytes, with the clean inactive file cache counted as
        // free as for v2.  An unlimited group says a number near 2^63 (rounded to its page size).
        const std::filesystem::path mroot = root / "memory";
        const auto leaf = visible_group(mroot, v1_path);
        for (auto path = leaf; path.string().rfind(mroot.string(), 0) == 0;
             path = path.parent_path()) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                const uint64_t raw_room = usage < cap ? cap - usage : 0;
                uint64_t room = raw_room;
                CgroupMemoryStat stat;
                if (read_cgroup_v1_memory_stat(path, usage, stat) && !cgroup_available_bytes(cap, stat, room)) return false;
                const uint64_t file = stat.valid ? (stat.file > 0 ? stat.file : stat.inactive_file) : 0;
                account(cap, room, raw_room, usage, file, path, path == leaf, "cgroup-v1");
            }
            if (path == mroot) break;
        }
    } else if (v2) {
        const auto leaf = visible_group(root, v2_path);
        for (auto path = leaf; path.string().rfind(root.string(), 0) == 0;
             path = path.parent_path()) {
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            // the host's root group, and a group whose parent does not enable the memory controller, have no limit
            if (limit_file >> limit && current_file >> current && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) return false;
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) return false;
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) return false;
                    const uint64_t raw_room = current < cap ? cap - current : 0;
                    const uint64_t file = stat.file > 0 ? stat.file : stat.inactive_file;
                    account(cap, cgroup_available, raw_room, current, file, path, path == leaf, "cgroup-v2");
                } catch (...) { return false; }
            }
            if (path == root) break;
        }
    }
    m.available = bytes;
    m.pinnable = std::min(m.host_pinnable, m.cgroup_available);
    return true;
}

HostMemory sample_memory(LoadMemorySample* sample = nullptr) {
    HostMemory m;
    if (read_host_available_memory(m, "", "", "", "", sample)) return m;
    m = os_memory();
    if (sample) *sample = {sample->floor, m.physical().available, "OS fallback", {}};
    return m;
}
}  // namespace

bool host_available_memory(HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg,
                           const std::string& cgroup_root_arg) {
    return read_host_available_memory(m, meminfo_arg, self_cgroup_arg, cgroup_root_arg, "");
}
bool host_available_memory(HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg,
                           const std::string& cgroup_root_arg, const std::string& arcstats_arg) {
    return read_host_available_memory(m, meminfo_arg, self_cgroup_arg, cgroup_root_arg, arcstats_arg);
}

uint64_t available_memory() { return sample_memory().available; }

uint64_t pinnable_memory() {
    HostMemory m;
    return host_available_memory(m) ? m.pinnable : os_pinnable_memory();
}

std::optional<uint64_t> known_pinnable_memory() {
    HostMemory m;
    if (host_available_memory(m)) return m.pinnable;
    if (os_available_memory() > 0) return os_pinnable_memory();   // a pinnable 0 is a reading
    return std::nullopt;
}

namespace {
std::atomic<uint64_t> g_ram_reserve{kDefaultRamReserveBytes};
}  // namespace

uint64_t ram_reserve() { return g_ram_reserve.load(); }

void set_ram_reserve(uint64_t bytes) { g_ram_reserve = bytes; }

uint64_t ram_budget(bool* known, bool pinned) {
    HostMemory m;
    if (host_available_memory(m)) {
        if (known) *known = true;
        return ram_usable(m, ram_reserve(), pinned);
    }
    const uint64_t avail = pinned ? os_pinnable_memory() : os_available_memory();
    const bool reading = os_available_memory() > 0;   // a pinnable 0 is a reading
    if (known) *known = reading;
    if (!reading) return UINT64_MAX;
    const uint64_t reserve = ram_reserve();
    return avail > reserve ? avail - reserve : 0;
}

namespace {
std::atomic<bool> g_resident_mode{false};
std::atomic<uint64_t> g_resident_copy{0};

struct MemoryWatchdog {
    std::mutex api_mu;
    std::mutex wait_mu;
    std::condition_variable cv;
    bool stop = false;
    std::thread thread;

    void start(uint64_t floor_bytes) {
        std::lock_guard<std::mutex> api(api_mu);
        if (floor_bytes == 0 || thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(wait_mu);
            stop = false;
        }
        thread = std::thread([this, floor_bytes] {
            for (;;) {
                {
                    std::lock_guard<std::mutex> lk(wait_mu);
                    if (stop) return;
                }
                LoadMemorySample sample{floor_bytes};
                const HostMemory now = sample_memory(&sample);
                const LoadStop why = load_stop(now, floor_bytes);
                if (why == LoadStop::Commit) {
                    basalt::log::error("basalt", "%s", commit_exhausted_message(" while loading").c_str());
                    std::fflush(basalt::log::stream());
                    hard_exit(1);
                }
                if (why == LoadStop::Ram) {
                    const uint64_t avail = now.physical().available;
                    const uint64_t reserve = ram_reserve();
                    const uint64_t eff_reserve = sample.leaf ? cgroup_ram_reserve(reserve) : reserve;
                    RamLoadCheck check{avail, sample.host_available, floor_bytes, sample.source,
                                       sample.group.string(), sample.leaf, sample.cgroup_limit,
                                       sample.cgroup_current, sample.cgroup_file};
                    basalt::log::info("basalt", "%s", ram_load_check_message(check, eff_reserve).c_str());
                    basalt::log::error("basalt", "%s",
                                       ram_exhausted_message(avail, g_resident_mode.load(), g_resident_copy.load(),
                                                             eff_reserve).c_str());
                    std::fflush(basalt::log::stream());
                    hard_exit(1);
                }
                std::unique_lock<std::mutex> lk(wait_mu);
                if (cv.wait_for(lk, std::chrono::milliseconds(100), [this] { return stop; })) return;
            }
        });
    }

    void shutdown() {
        std::lock_guard<std::mutex> api(api_mu);
        if (!thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(wait_mu);
            stop = true;
        }
        cv.notify_all();
        thread.join();
    }

    ~MemoryWatchdog() { shutdown(); }
};

MemoryWatchdog& memory_watchdog() {
    static MemoryWatchdog w;
    return w;
}
}  // namespace

bool can_commit(uint64_t bytes) {
#if defined(_WIN32)
    void* p = VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (p == nullptr) return false;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    (void) bytes;
#endif
    return true;
}

std::string commit_exhausted_message(const std::string& doing) {
    return "commit charge used up" + doing + commit_headroom_note() + "; make the page file larger";
}

std::string ram_exhausted_message(uint64_t avail, bool resident, uint64_t copy_bytes, uint64_t reserve) {
    const unsigned long long mib = (unsigned long long) (avail >> 20);
    char buf[384];
    if (!resident) {
        std::snprintf(buf, sizeof buf, "RAM ran out loading (%llu MiB free); use "
                                       "--resident-experts or --mmap-experts", mib);
    } else if (copy_bytes < (1ull << 30)) {
        // a budget of 1 GiB or more would not shrink a copy this small, so it is not offered
        std::snprintf(buf, sizeof buf, "RAM ran out loading (%llu MiB free); the resident copy is only "
                                       "%llu MiB, so something else is holding the memory (other programs, or file "
                                       "pages read while loading)", mib, (unsigned long long) (copy_bytes >> 20));
    } else {
        // the copy shrunk by what the reserve is short of leaves the reserve free again
        const uint64_t keep = copy_bytes - std::min(copy_bytes, reserve > avail ? reserve - avail : 0);
        std::snprintf(buf, sizeof buf, "RAM ran out loading (%llu MiB free); use --resident-budget-gib %llu",
                      mib, (unsigned long long) std::max<uint64_t>(1, keep >> 30));
    }
    return buf;
}

bool ram_load_check_sample(uint64_t floor_bytes, RamLoadCheck& out, const std::string& meminfo,
                           const std::string& self_cgroup, const std::string& cgroup_root,
                           const std::string& arcstats) {
    out = RamLoadCheck{};
    LoadMemorySample sample{floor_bytes};
    HostMemory m;
    if (!read_host_available_memory(m, meminfo, self_cgroup, cgroup_root, arcstats, &sample)) return false;
    out.available = m.physical().available;
    out.host_available = sample.host_available;
    out.floor = floor_bytes;
    out.source = sample.source;
    out.group = sample.group.string();
    out.leaf = sample.leaf;
    out.cgroup_limit = sample.cgroup_limit;
    out.cgroup_current = sample.cgroup_current;
    out.cgroup_file = sample.cgroup_file;
    return true;
}

std::string ram_load_check_message(const RamLoadCheck& check, uint64_t reserve_bytes) {
    std::string where = check.source;
    if (!check.group.empty()) where += " at " + check.group;
    if (check.cgroup_limit > 0) {
        char cg[160];
        std::snprintf(cg, sizeof cg, ", limit %llu MiB, current %llu MiB, file %llu MiB",
                      (unsigned long long) (check.cgroup_limit >> 20),
                      (unsigned long long) (check.cgroup_current >> 20),
                      (unsigned long long) (check.cgroup_file >> 20));
        where += cg;
    }
    char head[128], tail[160];
    std::snprintf(head, sizeof head, "RAM load check: %llu MiB available (",
                  (unsigned long long) (check.available >> 20));
    std::snprintf(tail, sizeof tail, "), %llu MiB on host, %llu MiB required, %llu MiB reserve",
                  (unsigned long long) (check.host_available >> 20),
                  (unsigned long long) (check.floor >> 20),
                  (unsigned long long) (reserve_bytes >> 20));
    return std::string(head) + where + tail;
}

void watch_resident_ram(bool resident, uint64_t copy_bytes) {
    g_resident_mode = resident;
    g_resident_copy = copy_bytes;
}

void start_memory_watchdog(uint64_t floor_bytes) { memory_watchdog().start(floor_bytes); }

void stop_memory_watchdog() { memory_watchdog().shutdown(); }

MemoryStalls parse_memory_stalls(const std::string& text) {
    MemoryStalls m;
    bool some = false, full = false;
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        const size_t k = line.find("avg10=");
        if (k == std::string::npos) continue;
        const double v = std::strtod(line.c_str() + k + 6, nullptr);
        if (line.compare(0, 5, "some ") == 0) { m.some = v; some = true; }
        else if (line.compare(0, 5, "full ") == 0) { m.full = v; full = true; }
    }
    m.known = some && full;
    return m;
}

MemoryStalls memory_stalls() {
#if defined(_WIN32)
    return {};
#else
    std::ifstream in("/proc/pressure/memory");
    if (!in) return {};
    std::string text, line;
    while (std::getline(in, line)) text += line + "\n";
    return parse_memory_stalls(text);
#endif
}

std::string ram_stop_message(uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls,
                             uint64_t others, uint64_t own) {
    const unsigned long long mib = (unsigned long long) (avail >> 20);
    char head[256];
    if (avail < hard)
        std::snprintf(head, sizeof head, "RAM critical (%llu MiB free < %llu MiB hard floor): request stopped", mib,
                      (unsigned long long) (hard >> 20));
    else if (stalls.known)
        std::snprintf(head, sizeof head, "RAM low (%llu MiB free < %llu MiB guard) and the system stalls on memory "
                                         "(some %.0f%%, full %.0f%%): request stopped",
                      mib, (unsigned long long) (floor >> 20), stalls.some, stalls.full);
    else
        std::snprintf(head, sizeof head, "RAM low (%llu MiB free < %llu MiB guard): request stopped", mib,
                      (unsigned long long) (floor >> 20));
    char tail[160] = "";
    if (own > others)
        std::snprintf(tail, sizeof tail, "; lower --resident-budget-gib");
    else if (others >= (1ull << 20))
        std::snprintf(tail, sizeof tail, "; other programs took %llu MiB since the engine was ready",
                      (unsigned long long) (others >> 20));
    return std::string(head) + tail;
}

std::string ram_low_text(uint64_t avail, uint64_t floor, bool commit) {
    const std::string free = std::to_string(avail >> 20) + " MiB free";
    if (commit) return "commit charge used up (" + free + ", RAM plus page file)";
    return "RAM low (" + free + " < " + std::to_string(floor >> 20) + " MiB guard)";
}

void release_free_heap() {
#if defined(_WIN32)
    (void) _heapmin();
#elif defined(__GLIBC__)
    (void) malloc_trim(0);
#endif
}

namespace {
// The guard's thread is detached and still runs while exit() destroys static-duration objects, so the state it locks
// and updates is allocated once on the heap and never destroyed.
struct RamGuardState {
    std::atomic<bool> on{false};
    std::atomic<RamLevel> level{RamLevel::Ok};
    std::atomic<uint64_t> floor{0};
    std::atomic<uint64_t> drops{0};
    RamGuardEpoch epoch;
    std::mutex guard_mu;   // the reading behind the level
    uint64_t avail = 0;
    uint64_t sample_floor = 0;
    bool cgroup = false;
    bool commit = false;
    std::atomic<bool> commit_low{false};
    MemoryStalls stalls;
    std::mutex judge_mu;               // one judgement at a time: the guard's thread, or an unpause
    RamLevel judged = RamLevel::Ok;    // the level the last judgement left (under judge_mu)
    BelowFloorClock below;             // how long the reading has been below the floor (under judge_mu)
#if defined(_WIN32)
    std::mutex reclaim_mu;             // held per chunk, so a withdrawn view is not touched afterwards
    const void* reclaim_base = nullptr;
    uint64_t reclaim_bytes = 0;
#endif
};

RamGuardState& ram_guard() {
    static RamGuardState* s = new RamGuardState;
    return *s;
}

// Judges the reading against the floor under g.judge_mu: sets the level, counts drops and logs changes.
void guard_judge(const HostMemory& hm, bool have_hm, uint64_t fallback_avail = 0) {
    RamGuardState& g = ram_guard();
    const uint64_t configured = g.floor.load();
    const RamGuardReading sample = have_hm ? guard_reading(hm, configured)
                                           : RamGuardReading{fallback_avail, configured};
    const uint64_t avail = sample.available;
    const uint64_t floor = sample.floor;
    const bool known = have_hm || avail > 0;
    const uint64_t hard = ram_hard_floor(floor);
    const bool below = known && floor > 0 && avail < floor;
    // the stall reading only matters below the floor
    const MemoryStalls stalls = below ? memory_stalls() : MemoryStalls{};
    const uint64_t below_ms = g.below.update(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
        below);
    const RamLevel level = sample.commit || (known && floor > 0 && avail == 0)
                               ? RamLevel::Critical
                               : ram_level(avail, floor, hard, stalls, below_ms);
    const RamLevel was = g.judged;
    // A low commit charge sheds what the engine can spare and refuses new parks; it says nothing about the RAM.
    const bool commit_low = have_hm && hm.commit_available < configured;
    const bool commit_drop = commit_low && !g.commit_low.load();
    {
        std::lock_guard<std::mutex> lock(g.guard_mu);
        g.avail = avail;
        g.sample_floor = floor;
        g.cgroup = sample.cgroup;
        g.commit = sample.commit;
        g.stalls = stalls;
        if (commit_drop || (was == RamLevel::Ok && level != RamLevel::Ok)) g.drops.fetch_add(1);
        g.commit_low = commit_low;
        g.level = level;
    }
    const unsigned long long mib = (unsigned long long) (avail >> 20);
    if (commit_drop)
        basalt::log::warn("basalt", "commit charge low: %llu MiB free (RAM plus page file; GPU memory counts too), %llu "
                          "MiB of RAM free: conversations are not parked in RAM; a larger page file gives more",
                          (unsigned long long) (hm.commit_available >> 20),
                          (unsigned long long) (hm.physical().available >> 20));
    if (sample.commit) {
        if (was != RamLevel::Critical) basalt::log::warn("basalt", "%s", ram_low_text(avail, floor, true).c_str());
        g.judged = level;
        return;
    }
    if (was == RamLevel::Ok && level != RamLevel::Ok)
        basalt::log::warn("basalt", "RAM low: %llu MiB free < %llu MiB guard", mib, (unsigned long long) (floor >> 20));
    if (level == RamLevel::Critical && was != RamLevel::Critical && stalls.known)
        basalt::log::warn("basalt", "RAM critical: %llu MiB free, hard floor %llu MiB, memory stalls some "
                          "%.0f%% full %.0f%%", mib, (unsigned long long) (hard >> 20), stalls.some, stalls.full);
    if (level == RamLevel::Critical && was != RamLevel::Critical && !stalls.known && avail >= hard)
        basalt::log::warn("basalt", "RAM critical: %llu MiB free, below the %llu MiB guard for %llu s", mib,
                          (unsigned long long) (floor >> 20), (unsigned long long) (below_ms / 1000));
    if (level == RamLevel::Low && was == RamLevel::Critical)
        basalt::log::info("basalt", "RAM low, no longer critical: %llu MiB free", mib);
    if (level == RamLevel::Ok && was != RamLevel::Ok) basalt::log::info("basalt", "RAM back: %llu MiB free", mib);
    g.judged = level;
}
#if defined(_WIN32)
constexpr uint64_t kReclaimLead = 1ull << 30;       // how far above the floor the guard gives the view back
constexpr uint64_t kReclaimChunk = 256ull << 20;    // bytes given back per lock hold

// Gives the registered view back in chunks, releasing the lock between them so a withdrawal waits for one chunk.
void reclaim_view_now() {
    RamGuardState& g = ram_guard();
    const void* base;
    uint64_t bytes;
    {
        std::lock_guard<std::mutex> lock(g.reclaim_mu);
        base = g.reclaim_base;
        bytes = g.reclaim_bytes;
    }
    for (uint64_t off = 0; base != nullptr && off < bytes; off += kReclaimChunk) {
        std::lock_guard<std::mutex> lock(g.reclaim_mu);
        if (g.reclaim_base != base) return;
        (void) drop_mapped_view(base, bytes, off, std::min(kReclaimChunk, bytes - off));
    }
}
#endif
}  // namespace

void ram_guard_reclaim_view(const void* base, uint64_t bytes) {
#if defined(_WIN32)
    RamGuardState& g = ram_guard();
    std::lock_guard<std::mutex> lock(g.reclaim_mu);
    g.reclaim_base = bytes > 0 ? base : nullptr;
    g.reclaim_bytes = g.reclaim_base != nullptr ? bytes : 0;
#else
    (void) base, (void) bytes;   // MemAvailable already counts a view's pages
#endif
}

void ram_guard_reclaim_now() {
#if defined(_WIN32)
    reclaim_view_now();
#endif
}

void start_ram_guard(uint64_t floor_bytes) {
    RamGuardState& g = ram_guard();
    g.floor = floor_bytes;
    if (g.on.exchange(true)) return;
    std::thread([&g] {
#if defined(_WIN32)
        bool logged_reclaim = false;
        uint64_t avail_after = 0;   // the reading right after the last give-back
        auto last_reclaim = std::chrono::steady_clock::now();
#endif
        for (;;) {
            const uint64_t epoch = g.epoch.sample();
            if (RamGuardEpoch::paused(epoch)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            HostMemory hm;
            bool have_hm = read_host_available_memory(hm, "", "", "", "");
            uint64_t fallback_avail = have_hm ? 0 : os_available_memory();
#if defined(_WIN32)
            const uint64_t configured = g.floor.load();
            const RamGuardReading cur = have_hm ? ram_guard_reading(hm.physical(), configured)
                                                : RamGuardReading{fallback_avail, configured};
            uint64_t avail = cur.available;
            const uint64_t floor = cur.floor;
            avail_after = reclaim_after_update(avail, avail_after);
            // A later give-back waits for the view to be read in again, so a long prompt read keeps it in check.
            const auto since = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - last_reclaim).count();
            if (reclaim_due(avail, floor, kReclaimLead, avail_after, (uint64_t) since)) {
                bool have;
                {
                    std::lock_guard<std::mutex> lock(g.reclaim_mu);
                    have = g.reclaim_base != nullptr;
                }
                if (have) {
                    const uint64_t before_reclaim = avail;
                    reclaim_view_now();
                    have_hm = read_host_available_memory(hm, "", "", "", "");
                    fallback_avail = have_hm ? 0 : os_available_memory();
                    avail_after = have_hm ? ram_guard_reading(hm.physical(), configured).available : fallback_avail;
                    last_reclaim = std::chrono::steady_clock::now();
                    if (!logged_reclaim || (avail_after > before_reclaim && avail_after - before_reclaim > (256ull << 20))) {
                        basalt::log::info("basalt", "RAM guard: mapped experts view given back at %llu MiB free (%llu MiB free now)",
                                     (unsigned long long) (before_reclaim >> 20),
                                     (unsigned long long) (avail_after >> 20));
                        logged_reclaim = true;
                    }
                }
            }
#endif
            {
                std::lock_guard<std::mutex> judge(g.judge_mu);
                if (g.epoch.accepts(epoch)) guard_judge(hm, have_hm, fallback_avail);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }).detach();   // runs for the life of the process
}

bool ram_guard_commit_low() { return ram_guard().commit_low.load(std::memory_order_relaxed); }

RamLevel ram_guard_level(uint64_t* avail, uint64_t* floor, MemoryStalls* stalls, bool* cgroup, bool* commit) {
    RamGuardState& g = ram_guard();
    if (avail || stalls || cgroup || commit) {
        std::lock_guard<std::mutex> lock(g.guard_mu);
        if (avail) *avail = g.avail;
        if (floor) *floor = g.sample_floor;
        if (stalls) *stalls = g.stalls;
        if (cgroup) *cgroup = g.cgroup;
        if (commit) *commit = g.commit;
        return g.level.load(std::memory_order_relaxed);
    }
    if (floor) *floor = g.floor.load();
    return g.level.load(std::memory_order_relaxed);
}

uint64_t ram_guard_drops() { return ram_guard().drops.load(); }

void ram_guard_pause(bool paused) {
    RamGuardState& g = ram_guard();
    std::lock_guard<std::mutex> judge(g.judge_mu);
    if (paused == RamGuardEpoch::paused(g.epoch.sample())) return;
    if (!paused) {
        g.below = BelowFloorClock{};   // a sleep is not time spent below the floor
        // Publish the fresh judgement before a new polling period begins.
        if (g.on.load()) {
            HostMemory hm;
            const bool have_hm = read_host_available_memory(hm, "", "", "", "");
            guard_judge(hm, have_hm, have_hm ? 0 : os_available_memory());
        }
    }
    g.epoch.set_paused(paused);
}

void ram_guard_refresh() {
    RamGuardState& g = ram_guard();
    std::lock_guard<std::mutex> judge(g.judge_mu);
    if (!g.on.load() || RamGuardEpoch::paused(g.epoch.sample())) return;
    HostMemory hm;
    const bool have_hm = read_host_available_memory(hm, "", "", "", "");
    guard_judge(hm, have_hm, have_hm ? 0 : os_available_memory());
    g.epoch.invalidate();
}

}  // namespace basalt::platform
