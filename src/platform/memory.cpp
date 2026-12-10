// src/platform/memory.cpp - see include/basalt/platform/memory.hpp.
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/working_set.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <dxgi1_4.h>
#include <malloc.h>   // _aligned_malloc, _aligned_free, _heapmin
#else
#include <fcntl.h>
#include <malloc.h>   // malloc_trim
#include <linux/mman.h>   // MAP_HUGE_2MB
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <cerrno>
#include <cstring>
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::platform {

#if defined(_WIN32)
namespace {
/// Enables one privilege in this process's token. A privilege can be assigned to the account and still be absent
/// from the token until the process asks for it, which is the normal state for an interactive one.
void enable_privilege(LPCWSTR name) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    if (LookupPrivilegeValueW(nullptr, name, &tp.Privileges[0].Luid)) {
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
    }
    CloseHandle(tok);
}
}  // namespace
#endif

#if defined(_WIN32)
namespace {
/// This process's hard working-set minimum as the regions locked through lock_resident need it: one ledger for all of
/// them, so a region released gives its room back and the minimum follows the bytes locked now.
struct WorkingSetQuota {
    std::mutex mu;
    bool read = false;       // the process's own minimum and maximum were read
    bool usable = false;     // and the read succeeded
    std::string read_note;
    SIZE_T max0 = 0;
    DWORD flags0 = 0;
    WorkingSetLedger ledger;
};
WorkingSetQuota& working_set_quota() {
    static WorkingSetQuota* q = new WorkingSetQuota;
    return *q;
}

/// Sets the process minimum the ledger says is due. The minimum goes in as the hard limit while any region is held:
/// only a hard minimum keeps locked pages from being trimmed back out. Once none is held the process's own flags
/// return. The maximum stays soft, so the process can still grow past it. Returns what went wrong, else empty.
/// The caller holds `q.mu`.
std::string apply_working_set(WorkingSetQuota& q, uint64_t previous) {
    const uint64_t min = q.ledger.minimum();
    const SIZE_T max = (std::max)(q.max0, (SIZE_T) (min + WorkingSetLedger::kSlack));
    const DWORD flags = q.ledger.held() == 0 ? q.flags0 : (QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T) min, max, flags)) return {};
    q.ledger.refused(previous);
    return "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (min >> 20)) + " MiB) failed (error " +
           std::to_string(GetLastError()) + ")";
}

/// Makes room in the minimum for `bytes` about to be locked. A quota that cannot be raised is reported and the lock
/// tried anyway: whatever the existing quota covers is still worth having.
std::string hold_working_set(uint64_t bytes) {
    WorkingSetQuota& q = working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.read) {
        q.read = true;
        enable_privilege(L"SeIncreaseWorkingSetPrivilege");   // to raise this process's working set
        enable_privilege(L"SeLockMemoryPrivilege");          // and to lock pages in it
        SIZE_T min = 0;
        q.usable = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min, &q.max0, &q.flags0) != 0;
        if (q.usable) q.ledger = WorkingSetLedger((uint64_t) min);
        else q.read_note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
    }
    if (!q.usable) return q.read_note;
    const uint64_t previous = q.ledger.minimum();
    return q.ledger.hold(bytes) ? apply_working_set(q, previous) : std::string();
}

/// Gives back the room of `bytes` that were reserved by hold_working_set or locked since.
void release_working_set(uint64_t bytes) {
    if (bytes == 0) return;
    WorkingSetQuota& q = working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.usable) return;
    const uint64_t previous = q.ledger.minimum();
    if (q.ledger.release(bytes)) (void) apply_working_set(q, previous);
}
}  // namespace
#endif

LockResult lock_resident(void* p, uint64_t bytes, const LockProgress& progress) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
#if defined(_WIN32)
    // Locked pages count against the minimum working set: VirtualLock can lock no more pages than it holds.
    const std::string quota_note = hold_working_set(bytes);
    // Chunked, because one call over the whole region loses everything past the first page that does not fit.
    const uint64_t chunk = progress ? 256ull << 20 : 1ull << 30;
    uint8_t* base = (uint8_t*) p;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        if (!VirtualLock(base + off, (SIZE_T) n)) {
            r.note = (quota_note.empty() ? "" : quota_note + "; ") + "VirtualLock stopped at " +
                     std::to_string((unsigned long long) (off >> 20)) + " of " +
                     std::to_string((unsigned long long) (bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = off > 0;   // what it did lock stays locked; the rest of the region is merely pageable
            release_working_set(bytes - r.locked_bytes);   // the room of what stayed unlocked
            return r;
        }
        r.locked_bytes = off + n;
        if (progress) progress(r.locked_bytes);
    }
    r.ok = true;
    const std::string locked = std::to_string((unsigned long long) (bytes >> 20)) + " MiB";
    r.note = quota_note.empty() ? "locked " + locked + " via working-set minimum + VirtualLock"
                                : quota_note + "; locked " + locked + " with the quota already in place";
    return r;
#else
    // Chunked, so a refusal leaves the exact locked size. The soft locked-memory limit is raised to the hard one the
    // first time it stops a chunk, as other servers do; only a hard limit below the region needs the user.
    const uint64_t chunk = 256ull << 20;
    bool raised = false;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        int rc = mlock((uint8_t*) p + off, (size_t) n);
        if (rc != 0 && (errno == ENOMEM || errno == EPERM) && !raised) {
            raised = true;
            struct rlimit rl {};
            if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = rl.rlim_max;
                if (setrlimit(RLIMIT_MEMLOCK, &rl) == 0) rc = mlock((uint8_t*) p + off, (size_t) n);
            }
        }
        if (rc != 0) {
            const int err = errno;
            r.ok = off > 0;   // what it did lock stays locked; the rest of the region is merely pageable
            std::ostringstream o;
            o << "mlock locked " << (r.locked_bytes >> 20) << " of " << (bytes >> 20) << " MiB: ";
            struct rlimit rl {};
            auto mib = [](rlim_t v) { return v == RLIM_INFINITY ? std::string("unlimited") : std::to_string((unsigned long long) (v >> 20)) + " MiB"; };
            if ((err == ENOMEM || err == EPERM) && getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
                o << "the locked-memory limit is " << mib(rl.rlim_cur) << " (hard " << mib(rl.rlim_max) << "); set it to at least "
                  << (bytes >> 20) << " MiB plus the engine's other locks: `ulimit -l unlimited`, systemd LimitMEMLOCK=infinity, or memlock in /etc/security/limits.conf";
            else
                o << std::strerror(err);
            r.note = o.str();
            return r;
        }
        r.locked_bytes = off + n;
        if (progress) progress(r.locked_bytes);
    }
    r.ok = true;
    r.note = raised ? "mlock, soft limit raised to the hard limit" : "mlock";
    return r;
#endif
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
#if defined(_WIN32)
    const uint64_t chunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += chunk)
        VirtualUnlock((uint8_t*) p + off, (SIZE_T) (bytes - off < chunk ? bytes - off : chunk));
    release_working_set(bytes);   // the room the lock took in the minimum goes back with it
#else
    munlock(p, bytes);
#endif
}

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
// `avail` less the CMA pageblocks (see HostMemory::pinnable)
uint64_t less_cma(uint64_t avail, uint64_t cma_free, uint64_t cma_total) {
    return avail - std::min(avail, std::max(cma_free, cma_total));
}
}  // namespace

#if defined(_WIN32)
namespace {
/// The two figures the sizing reads, from one query: available and total physical RAM in bytes. Both are 0 when the
/// query fails, which the callers read as unknown rather than as none.
void memory_status(uint64_t& avail, uint64_t& total) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) { avail = 0; total = 0; return; }
    avail = (uint64_t) ms.ullAvailPhys;
    total = (uint64_t) ms.ullTotalPhys;
}

// The OS's own reading, before a container limit lowers it (available_memory).
uint64_t os_available_memory() {
    uint64_t avail = 0, total = 0;
    memory_status(avail, total);
    return avail;
}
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
uint64_t os_available_memory() { return meminfo_bytes("MemAvailable"); }
uint64_t os_pinnable_memory() {
    return less_cma(os_available_memory(), meminfo_bytes("CmaFree"), meminfo_bytes("CmaTotal"));
}
}  // namespace
#endif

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

    void limited_by(uint64_t room, uint64_t available, const char* metric, const std::filesystem::path& path) {
        if (room >= available || room >= floor) return;
        source = metric;
        group = path;
    }
};

bool read_host_available_memory(HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg,
                                const std::string& cgroup_root_arg, LoadMemorySample* sample = nullptr) {
    m = HostMemory{};
    const std::string meminfo = meminfo_arg.empty() ? basalt::platform::meminfo_path() : meminfo_arg;
    const std::string self_cgroup = self_cgroup_arg.empty() ? basalt::platform::self_cgroup_path() : self_cgroup_arg;
    const std::string cgroup_root = cgroup_root_arg.empty() ? basalt::platform::cgroup_root() : cgroup_root_arg;
    if (meminfo.empty()) {
        // No memory accounting files and no cgroup hierarchy here: the OS reading is the whole answer, and there is
        // no container limit tighter than it.
        const uint64_t avail = os_available_memory();
        if (avail == 0) return false;
        m.available = m.pinnable = avail;
        m.cgroup_limit = ~0ull;
        if (sample) sample->host_available = avail;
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
    if (sample) {
        sample->source = "MemAvailable";
        sample->host_available = bytes;
    }
    // A long-term pin moves its pages out of CMA pageblocks, so neither their free pages nor the cache MemAvailable
    // counts in them is pinnable: the CMA area is left out, or CmaFree where that is the larger (a CmaTotal of 0
    // beside free CMA pages is reported too).
    m.pinnable = less_cma(bytes, cma_free, cma_total);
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
    if (!v1_path.empty()) {
        // cgroup v1 (also the hybrid layout, where the unified line carries no memory controller): the memory
        // controller's memory.limit_in_bytes - memory.usage_in_bytes, with the clean inactive file cache counted as
        // free as for v2.  An unlimited group says a number near 2^63 (rounded to its page size).
        const std::filesystem::path mroot = root / "memory";
        for (auto path = visible_group(mroot, v1_path); path.string().rfind(mroot.string(), 0) == 0;
             path = path.parent_path()) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                const uint64_t raw_room = usage < cap ? cap - usage : 0;
                uint64_t room = raw_room;
                CgroupMemoryStat stat;
                if (read_cgroup_v1_memory_stat(path, usage, stat) && !cgroup_available_bytes(cap, stat, room)) return false;
                if (sample) sample->limited_by(room, bytes, "cgroup-v1", path);
                bytes = std::min(bytes, room);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
                m.cgroup_free = std::min(m.cgroup_free, raw_room);
            }
            if (path == mroot) break;
        }
    } else if (v2) {
        for (auto path = visible_group(root, v2_path); path.string().rfind(root.string(), 0) == 0;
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
                    if (sample) sample->limited_by(cgroup_available, bytes, "cgroup-v2", path);
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                    m.cgroup_free = std::min(m.cgroup_free, raw_room);
                } catch (...) { return false; }
            }
            if (path == root) break;
        }
    }
    m.available = bytes;
    m.pinnable = std::min(m.pinnable, bytes);
    return true;
}

uint64_t sample_available_memory(LoadMemorySample* sample = nullptr) {
    HostMemory m;
    if (read_host_available_memory(m, "", "", "", sample)) return m.available;
    const uint64_t available = os_available_memory();
    if (sample) *sample = {sample->floor, available, "OS fallback", {}};
    return available;
}
}  // namespace

namespace {
std::atomic<uint64_t> g_ram_claim{0};
}  // namespace

uint64_t ram_claim() { return g_ram_claim.load(); }

void set_ram_claim(uint64_t bytes) { g_ram_claim = bytes; }

bool host_available_memory(HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg,
                           const std::string& cgroup_root_arg) {
    if (!read_host_available_memory(m, meminfo_arg, self_cgroup_arg, cgroup_root_arg)) return false;
    const uint64_t claim = ram_claim();
    m.available -= std::min(m.available, claim);
    m.pinnable -= std::min(m.pinnable, claim);
    return true;
}

uint64_t available_memory() { return sample_available_memory(); }

uint64_t pinnable_memory() {
    HostMemory m;
    return host_available_memory(m) ? m.pinnable : os_pinnable_memory();
}

namespace {
std::atomic<uint64_t> g_ram_reserve{kDefaultRamReserveBytes};
}  // namespace

uint64_t ram_reserve() { return g_ram_reserve.load(); }

void set_ram_reserve(uint64_t bytes) { g_ram_reserve = bytes; }

uint64_t ram_budget(bool* known, bool pinned) {
    HostMemory m;
    const bool read = host_available_memory(m);
    const uint64_t avail =
        read ? (pinned ? m.pinnable : m.available) : pinned ? os_pinnable_memory() : os_available_memory();
    const bool reading = read || os_available_memory() > 0;   // a pinnable 0 is a reading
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
        if (thread.joinable()) return;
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
                const uint64_t avail = sample_available_memory(&sample);
                if (avail > 0 && avail < floor_bytes) {
                    const auto group = sample.group.string();
                    const uint64_t reserve = ram_reserve();
                    basalt::log::info("basalt", "RAM load check: %llu MiB available (%s%s%s), %llu MiB on host, "
                                                "%llu MiB required, %llu MiB reserve",
                                      (unsigned long long) (avail >> 20), sample.source, group.empty() ? "" : " at ",
                                      group.c_str(), (unsigned long long) (sample.host_available >> 20),
                                      (unsigned long long) (floor_bytes >> 20), (unsigned long long) (reserve >> 20));
                    basalt::log::error("basalt", "%s",
                                       ram_exhausted_message(avail, g_resident_mode.load(), g_resident_copy.load(),
                                                             reserve).c_str());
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

void release_free_heap() {
#if defined(_WIN32)
    (void) _heapmin();
#elif defined(__GLIBC__)
    (void) malloc_trim(0);
#endif
}

namespace {
std::atomic<bool> g_guard_on{false};
std::atomic<RamLevel> g_guard_level{RamLevel::Ok};
std::atomic<uint64_t> g_guard_floor{0};
std::atomic<uint64_t> g_guard_drops{0};
std::atomic<bool> g_guard_paused{false};
std::mutex g_guard_mu;   // the reading behind the level
uint64_t g_guard_avail = 0;
MemoryStalls g_guard_stalls;
std::mutex g_judge_mu;   // one judgement at a time: the guard's thread, or an unpause
RamLevel g_judged = RamLevel::Ok;   // the level the last judgement left (under g_judge_mu)
BelowFloorClock g_below;            // how long the reading has been below the floor (under g_judge_mu)

// Judges the reading `avail` against the floor: sets the level, counts a drop below the floor, logs a change.
void guard_judge(uint64_t avail) {
    std::lock_guard<std::mutex> judge(g_judge_mu);
    const uint64_t floor = g_guard_floor.load();
    const uint64_t hard = ram_hard_floor(floor);
    // the stall reading only matters below the floor
    const MemoryStalls stalls = ram_below_floor(avail, floor) ? memory_stalls() : MemoryStalls{};
    const uint64_t below_ms = g_below.update(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
        ram_below_floor(avail, floor));
    const RamLevel level = ram_level(avail, floor, hard, stalls, below_ms);
    const RamLevel was = g_judged;
    {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        g_guard_avail = avail;
        g_guard_stalls = stalls;
    }
    if (was == RamLevel::Ok && level != RamLevel::Ok) g_guard_drops.fetch_add(1);
    g_guard_level = level;
    const unsigned long long mib = (unsigned long long) (avail >> 20);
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
    g_judged = level;
}
#if defined(_WIN32)
constexpr uint64_t kReclaimLead = 1ull << 30;       // how far above the floor the guard gives the view back
constexpr uint64_t kReclaimChunk = 256ull << 20;    // bytes given back per lock hold
std::mutex g_reclaim_mu;                            // held per chunk, so a withdrawn view is not touched afterwards
const void* g_reclaim_base = nullptr;
uint64_t g_reclaim_bytes = 0;

// Gives the registered view back in chunks, releasing the lock between them so a withdrawal waits for one chunk.
void reclaim_view_now() {
    const void* base;
    uint64_t bytes;
    {
        std::lock_guard<std::mutex> lock(g_reclaim_mu);
        base = g_reclaim_base;
        bytes = g_reclaim_bytes;
    }
    for (uint64_t off = 0; base != nullptr && off < bytes; off += kReclaimChunk) {
        std::lock_guard<std::mutex> lock(g_reclaim_mu);
        if (g_reclaim_base != base) return;
        (void) drop_mapped_view(base, bytes, off, std::min(kReclaimChunk, bytes - off));
    }
}
#endif
}  // namespace

void ram_guard_reclaim_view(const void* base, uint64_t bytes) {
#if defined(_WIN32)
    std::lock_guard<std::mutex> lock(g_reclaim_mu);
    g_reclaim_base = bytes > 0 ? base : nullptr;
    g_reclaim_bytes = g_reclaim_base != nullptr ? bytes : 0;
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
    g_guard_floor = floor_bytes;
    if (g_guard_on.exchange(true)) return;
    std::thread([] {
#if defined(_WIN32)
        bool logged_reclaim = false;
        uint64_t avail_after = 0;   // the reading right after the last give-back
        auto last_reclaim = std::chrono::steady_clock::now();
#endif
        for (;;) {
            if (g_guard_paused.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            uint64_t avail = available_memory();
#if defined(_WIN32)
            const uint64_t floor = g_guard_floor.load();
            // A later give-back waits for the view to be read in again, so a long prompt read keeps it in check.
            const auto since = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - last_reclaim).count();
            if (reclaim_due(avail, floor, kReclaimLead, avail_after, (uint64_t) since)) {
                bool have;
                {
                    std::lock_guard<std::mutex> lock(g_reclaim_mu);
                    have = g_reclaim_base != nullptr;
                }
                if (have) {
                    if (!logged_reclaim) {
                        basalt::log::info("basalt", "RAM guard: mapped experts view given back at %llu MiB free",
                                     (unsigned long long) (avail >> 20));
                        logged_reclaim = true;
                    }
                    reclaim_view_now();
                    avail = available_memory();
                    avail_after = avail;
                    last_reclaim = std::chrono::steady_clock::now();
                }
            }
#endif
            guard_judge(avail);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }).detach();   // runs for the life of the process
}

RamLevel ram_guard_level(uint64_t* avail, uint64_t* floor, MemoryStalls* stalls) {
    if (avail || stalls) {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        if (avail) *avail = g_guard_avail;
        if (stalls) *stalls = g_guard_stalls;
    }
    if (floor) *floor = g_guard_floor.load();
    return g_guard_level.load(std::memory_order_relaxed);
}

uint64_t ram_guard_drops() { return g_guard_drops.load(); }

void ram_guard_pause(bool paused) {
    if (paused) {
        g_guard_paused = true;
        return;
    }
    if (g_guard_paused.load()) {
        std::lock_guard<std::mutex> judge(g_judge_mu);
        g_below = BelowFloorClock{};   // a sleep is not time spent below the floor
    }
    if (g_guard_paused.exchange(false) && g_guard_on.load()) guard_judge(available_memory());
}

#if defined(_WIN32)
namespace {
constexpr uint64_t kPrefetchStep = 128ull << 10;
// Windows of one prefetch ask: bounded so a batch holds at most this much memory ahead of the access.
constexpr size_t kMaxPrefetchEntries = 512;

/// The page size, so a prefetch window starts on a page boundary.
uintptr_t page_bytes() {
    static const uintptr_t ps = [] {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize > 0 ? (uintptr_t) si.dwPageSize : (uintptr_t) 4096;
    }();
    return ps;
}
}  // namespace

bool read_ahead_enabled() { return true; }

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    advise_willneed(&p, &bytes, 1);
}

void advise_willneed(const void* const* addrs, const uint64_t* sizes, size_t n) {
    if (addrs == nullptr || sizes == nullptr || n == 0 || !read_ahead_enabled()) return;
    // A view of a file mapping takes its pages one fault at a time as they are touched, so asking for the ranges
    // ahead of the access replaces those faults with large background reads. The entries of one PrefetchVirtualMemory
    // call are read side by side; a call per window would serialize them, so the windows of every range gather into
    // one ask, flushed in bounded batches to keep the reads in flight - and the memory they hold - bounded.
    const uintptr_t pg = page_bytes();
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = (const uint8_t*) addrs[i];
        const uint64_t bytes = sizes[i];
        if (p == nullptr || bytes == 0) continue;
        const uintptr_t end = (uintptr_t) p + bytes;
        for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kPrefetchStep) {
            WIN32_MEMORY_RANGE_ENTRY entry{};
            entry.VirtualAddress = (PVOID) a;
            entry.NumberOfBytes = (SIZE_T) std::min<uintptr_t>(kPrefetchStep, end - a);
            entries.push_back(entry);
            if (entries.size() >= kMaxPrefetchEntries) {
                (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG) entries.size(), entries.data(), 0);
                entries.clear();
            }
        }
    }
    if (!entries.empty())
        (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG) entries.size(), entries.data(), 0);
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    // No descriptor-range hint on Windows: the cache manager takes no "will need" for an open handle.  Reads through
    // a descriptor are cached reads unless the caller opted out of the cache, and the cache manager already reads
    // ahead around the position a sequential reader is at.  Warming a range by reading it into a scratch buffer
    // would move the bytes twice and cost the file cache the room, so nothing is asked.  A caller holding a mapped
    // view of the same file gets the prefetch from the overload above.
    (void) fd; (void) offset; (void) bytes;
}
#else
namespace {
constexpr uint64_t kAdviseStep = 128ull << 10;
}

bool read_ahead_enabled() { return true; }

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096, end = (uintptr_t) p + bytes;
    for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kAdviseStep)
        (void) madvise((void*) a, (size_t) std::min<uintptr_t>(kAdviseStep, end - a), MADV_WILLNEED);
}

void advise_willneed(const void* const* addrs, const uint64_t* sizes, size_t n) {
    if (addrs == nullptr || sizes == nullptr || n == 0 || !read_ahead_enabled()) return;
    for (size_t i = 0; i < n; ++i) advise_willneed(addrs[i], sizes[i]);
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || !read_ahead_enabled()) return;
    for (uint64_t at = 0; at < bytes; at += kAdviseStep)
        (void) posix_fadvise(fd, (off_t) (offset + at), (off_t) std::min(kAdviseStep, bytes - at), POSIX_FADV_WILLNEED);
}
#endif

void* alloc_aligned(size_t bytes, size_t alignment) {
    if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) return nullptr;
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, bytes) != 0) return nullptr;
    return p;
#endif
}

void free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

std::string thp_defrag_mode(std::string_view line) {
    const auto open = line.find('[');
    if (open == std::string_view::npos) return {};
    const auto end = line.find(']', open + 1);
    if (end == std::string_view::npos) return {};
    return std::string(line.substr(open + 1, end - open - 1));
}

bool thp_defrag_stalls(std::string_view mode) {
    // always reclaims and compacts for every fault that finds no free huge page; madvise and defer+madvise do it
    // for a MADV_HUGEPAGE range's fault. defer and never fail fast and leave the reclaim to kcompactd.
    return mode == "always" || mode == "madvise" || mode == "defer+madvise";
}

bool thp_default_faults_stall(std::string_view enabled, std::string_view defrag) {
    return enabled == "always" && defrag == "always";
}

uint64_t thp_ready_huge_bytes(std::string_view buddyinfo, uint64_t page_size, uint64_t huge_size) {
    if (page_size == 0 || huge_size == 0 || page_size > huge_size) return 0;
    if ((page_size & (page_size - 1)) != 0 || (huge_size & (huge_size - 1)) != 0 || (huge_size % page_size) != 0)
        return 0;
    unsigned h_order = 0;
    for (uint64_t s = page_size; s < huge_size; s <<= 1) ++h_order;

    struct NodePool {
        int id = 0;
        uint64_t normal_free = 0;
        uint64_t normal_ready = 0;
        uint64_t dma32_free = 0;
        uint64_t dma32_ready = 0;
    };
    std::vector<NodePool> nodes;
    auto find_or_add = [&](int id) -> NodePool& {
        for (NodePool& n : nodes)
            if (n.id == id) return n;
        nodes.push_back(NodePool{id, 0, 0, 0, 0});
        return nodes.back();
    };
    auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
        return a > UINT64_MAX - b ? UINT64_MAX : a + b;
    };

    std::istringstream input{std::string(buddyinfo)};
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fs(line);
        std::string node_kw, node_tok, zone_kw, zone_name;
        if (!(fs >> node_kw >> node_tok >> zone_kw >> zone_name)) continue;
        if (node_kw != "Node" || zone_kw != "zone") continue;
        if (!node_tok.empty() && node_tok.back() == ',') node_tok.pop_back();
        if (node_tok.empty()) continue;
        int node_id = 0;
        try {
            size_t pos = 0;
            node_id = std::stoi(node_tok, &pos);
            if (pos != node_tok.size() || node_id < 0) continue;
        } catch (...) { continue; }
        // Legacy DMA (< 16 MiB) is protected by lowmem reserves and unavailable for user THP allocations.
        if (zone_name == "DMA") continue;

        NodePool& np = find_or_add(node_id);
        const bool is_dma32 = (zone_name == "DMA32");
        unsigned order = 0;
        uint64_t cnt = 0;
        while (fs >> cnt) {
            if (order < 63 && page_size <= (UINT64_MAX >> order)) {
                const uint64_t blk = page_size << order;
                const uint64_t bytes = cnt > UINT64_MAX / blk ? UINT64_MAX : cnt * blk;
                if (is_dma32) {
                    np.dma32_free = sat_add(np.dma32_free, bytes);
                    if (order >= h_order) np.dma32_ready = sat_add(np.dma32_ready, bytes);
                } else {
                    np.normal_free = sat_add(np.normal_free, bytes);
                    if (order >= h_order) np.normal_ready = sat_add(np.normal_ready, bytes);
                }
            }
            ++order;
        }
    }

    uint64_t populated = 0;
    uint64_t min_ready = UINT64_MAX;
    for (const NodePool& n : nodes) {
        // On nodes with Normal/Movable/HighMem (> 4 GiB), lowmem_reserve_ratio protects DMA32 from user
        // GFP_HIGHUSER_MOVABLE faults; only fall back to DMA32 on small nodes that have no higher zone.
        uint64_t node_ready = 0;
        if (n.normal_free > 0) node_ready = n.normal_ready;
        else if (n.dma32_free > 0) node_ready = n.dma32_ready;
        else continue;
        ++populated;
        if (node_ready < min_ready) min_ready = node_ready;
    }
    if (populated == 0) return 0;
    return min_ready > UINT64_MAX / populated ? UINT64_MAX : min_ready * populated;
}

uint64_t thp_safe_huge_bytes(const ThpBudgetInput& in) {
    constexpr uint64_t kMinMargin = 256ull << 20;
    constexpr uint64_t kMaxMargin = 4ull << 30;
    constexpr uint64_t kUnknownMargin = 512ull << 20;

    const uint64_t huge = in.huge_size;
    if (huge == 0 || (huge & (huge - 1)) != 0) return 0;
    const uint64_t req = in.request & ~(huge - 1);
    if (req == 0) return 0;
    if (in.enabled == "never") return 0;
    if (!thp_defrag_stalls(in.defrag)) return req;

    uint64_t margin = kUnknownMargin;
    if (in.total_ram > 0) margin = std::clamp(in.total_ram / 32, kMinMargin, kMaxMargin);

    // /proc/buddyinfo counts MIGRATE_CMA free blocks alongside normal ones; subtract CmaFree conservatively.
    uint64_t pool = in.ready_huge > in.cma_free ? in.ready_huge - in.cma_free : 0;
    if (in.mem_free > 0) {
        const uint64_t non_cma_free = in.mem_free > in.cma_free ? in.mem_free - in.cma_free : 0;
        pool = std::min(pool, non_cma_free);
    }
    pool = std::min(pool, in.cgroup_free);
    const uint64_t deduct = margin > UINT64_MAX - in.outstanding ? UINT64_MAX : margin + in.outstanding;
    const uint64_t avail = pool > deduct ? ((pool - deduct) & ~(huge - 1)) : 0;
    return std::min(req, avail);
}

uint64_t ThpBudgetTracker::reserve(ThpBudgetInput in, uint64_t rss_bytes, uint64_t vsize_bytes) {
    const bool have_proc = rss_bytes > 0 || vsize_bytes > 0;
    if (initialized && have_proc) {
        uint64_t settled = 0;
        if (rss_bytes > last_rss) settled = rss_bytes - last_rss;
        if (last_vsize > vsize_bytes) {
            const uint64_t shrunk = last_vsize - vsize_bytes;
            settled = settled > UINT64_MAX - shrunk ? UINT64_MAX : settled + shrunk;
        }
        outstanding = outstanding > settled ? outstanding - settled : 0;
    }
    if (have_proc) {
        last_rss = rss_bytes;
        last_vsize = vsize_bytes;
        initialized = true;
    }
    in.outstanding = outstanding;
    const uint64_t grant = thp_safe_huge_bytes(in);
    if (thp_defrag_stalls(in.defrag)) {
        outstanding = outstanding > UINT64_MAX - grant ? UINT64_MAX : outstanding + grant;
    }
    return grant;
}

void ThpBudgetTracker::release(uint64_t bytes) {
    outstanding = outstanding > bytes ? outstanding - bytes : 0;
}

#if !defined(_WIN32)
namespace {
struct ThpPolicy {
    bool stalls = false;
    bool default_stalls = false;
    uint64_t huge_size = 2ull << 20;
    std::string enabled;   // the kernel's enabled mode, empty when it could not be read
    std::string defrag;    // the kernel's defrag mode, empty when it could not be read
};

std::string read_thp_mode_file(const char* path) {
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return {};
    char line[256];
    std::string mode;
    if (std::fgets(line, sizeof line, f) != nullptr) mode = thp_defrag_mode(line);
    std::fclose(f);
    return mode;
}

uint64_t read_thp_pmd_size() {
    constexpr uint64_t kDefaultHuge = 2ull << 20;
    std::ifstream in("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    uint64_t v = 0;
    if ((in >> v) && v >= kDefaultHuge && (v & (v - 1)) == 0) return v;
    return kDefaultHuge;
}

// Read once per process: the policy decides every huge-page request, and it does not change underneath a load.
const ThpPolicy& thp_policy() {
    static const ThpPolicy policy = [] {
        ThpPolicy p;
        p.enabled = read_thp_mode_file("/sys/kernel/mm/transparent_hugepage/enabled");
        p.defrag = read_thp_mode_file("/sys/kernel/mm/transparent_hugepage/defrag");
        p.stalls = thp_defrag_stalls(p.defrag);
        p.default_stalls = thp_default_faults_stall(p.enabled, p.defrag);
        p.huge_size = read_thp_pmd_size();
        return p;
    }();
    return policy;
}

void read_self_statm(uint64_t page_size, uint64_t& rss_bytes, uint64_t& vsize_bytes) {
    rss_bytes = 0;
    vsize_bytes = 0;
    std::ifstream in("/proc/self/statm");
    uint64_t vsize_pages = 0, rss_pages = 0;
    if (in >> vsize_pages >> rss_pages) {
        vsize_bytes = vsize_pages > UINT64_MAX / page_size ? UINT64_MAX : vsize_pages * page_size;
        rss_bytes = rss_pages > UINT64_MAX / page_size ? UINT64_MAX : rss_pages * page_size;
    }
}

uint64_t read_buddyinfo_ready_huge(uint64_t page_size, uint64_t huge_size) {
    std::ifstream in("/proc/buddyinfo");
    if (!in) return 0;
    std::ostringstream ss;
    ss << in.rdbuf();
    return thp_ready_huge_bytes(ss.str(), page_size, huge_size);
}

struct ThpAdviceResult {
    uint64_t requested = 0;   // huge-page-aligned request
    uint64_t granted = 0;     // bytes that received MADV_HUGEPAGE (0 when refused or unbudgeted)
    uint64_t ready_huge = 0;  // buddyinfo ready huge bytes observed under stalling defrag
    bool madvise_ok = false;
};

std::mutex g_thp_budget_mu;
ThpBudgetTracker g_thp_budget;

ThpAdviceResult apply_thp_advice(void* p, uint64_t bytes) {
    ThpAdviceResult r;
    const ThpPolicy& thp = thp_policy();
    const uint64_t huge = thp.huge_size;
    if (p == nullptr || bytes < huge) return r;
    r.requested = bytes & ~(huge - 1);
    if (thp.enabled == "never") return r;
    if (!thp.stalls) {
        if (madvise(p, (size_t) bytes, MADV_HUGEPAGE) == 0) {
            r.granted = r.requested;
            r.madvise_ok = true;
        }
        return r;
    }

    const long ps = sysconf(_SC_PAGE_SIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096;
    HostMemory hm;
    uint64_t grant = 0;
    if (host_available_memory(hm)) {
        r.ready_huge = read_buddyinfo_ready_huge(page, huge);
        uint64_t rss = 0, vsize = 0;
        read_self_statm(page, rss, vsize);
        ThpBudgetInput in;
        in.enabled = thp.enabled;
        in.defrag = thp.defrag;
        in.request = bytes;
        in.ready_huge = r.ready_huge;
        in.mem_free = hm.free;
        in.cma_free = hm.cma_free;
        in.cgroup_free = hm.cgroup_free;
        in.total_ram = total_physical_memory();
        in.huge_size = huge;
        std::lock_guard<std::mutex> lk(g_thp_budget_mu);
        grant = g_thp_budget.reserve(in, rss, vsize);
    }
    if (grant > 0) {
        if (madvise(p, (size_t) grant, MADV_HUGEPAGE) == 0) {
            r.granted = grant;
            r.madvise_ok = true;
        } else {
            std::lock_guard<std::mutex> lk(g_thp_budget_mu);
            g_thp_budget.release(grant);
        }
    }
    if (r.granted < bytes && thp.default_stalls) {
        (void) madvise((uint8_t*) p + r.granted, (size_t) (bytes - r.granted), MADV_NOHUGEPAGE);
    }
    return r;
}
}  // namespace
#endif

bool hugepage_hint_withheld() {
#if defined(_WIN32)
    return false;
#else
    return thp_policy().stalls;
#endif
}

Collapse collapse_hugepages(void* p, uint64_t bytes) {
#if defined(_WIN32)
    (void) p;
    (void) bytes;
    return Collapse::Unavailable;
#else
    constexpr uint64_t kHugePage = 2ull << 20;
    constexpr int kMadvCollapse = 25;   // MADV_COLLAPSE (Linux 6.1), absent from older headers
    if (p == nullptr) return Collapse::Unavailable;
    const uintptr_t lo = ((uintptr_t) p + kHugePage - 1) & ~(uintptr_t) (kHugePage - 1);
    const uintptr_t hi = ((uintptr_t) p + (uintptr_t) bytes) & ~(uintptr_t) (kHugePage - 1);
    if (hi <= lo) return Collapse::Unavailable;
    if (madvise((void*) lo, (size_t) (hi - lo), kMadvCollapse) == 0) return Collapse::Done;
    if (errno == EINVAL) {   // a kernel without MADV_COLLAPSE: khugepaged collapses a hinted range in the background
        if (madvise((void*) lo, (size_t) (hi - lo), MADV_HUGEPAGE) == 0) return Collapse::Deferred;
    }
    return Collapse::Unavailable;
#endif
}

void advise_hugepages(void* p, uint64_t bytes) {
    constexpr uint64_t kHugePage = 2ull << 20;
    if (p == nullptr || bytes < kHugePage) return;
#if defined(_WIN32)
    (void) p;
    (void) bytes;
#else
    (void) apply_thp_advice(p, bytes);
#endif
}

void advise_no_hugepages(void* p, uint64_t bytes) {
#if defined(_WIN32)
    (void) p;
    (void) bytes;
#else
    if (p != nullptr && bytes > 0) (void) madvise(p, (size_t) bytes, MADV_NOHUGEPAGE);
#endif
}

bool drop_mapped_view(const void* base, uint64_t view_bytes, uint64_t off, uint64_t bytes) {
    if (base == nullptr || bytes == 0) return true;
#if defined(_WIN32)
    // Unlocking a range that is not locked takes its pages out of this process's working set, which is the only
    // per-range release a view has: a clean page then waits on the standby list, counted as available, and is read
    // back from the file if touched again. The call reports ERROR_NOT_LOCKED for pages that were never locked even
    // though they were released, so its result carries nothing and a range the OS declines is simply left alone.
    if (off > view_bytes || bytes > view_bytes - off) return false;
    const uintptr_t pg = page_bytes();
    const uintptr_t first = ((uintptr_t) base + (uintptr_t) off) & ~(pg - 1);
    const uintptr_t last = ((uintptr_t) base + (uintptr_t) (off + bytes) + pg - 1) & ~(pg - 1);
    constexpr uintptr_t kStep = (uintptr_t) 1 << 30;
    for (uintptr_t a = first; a < last; a += kStep)
        (void) VirtualUnlock((LPVOID) a, (SIZE_T) std::min<uintptr_t>(kStep, last - a));
    return true;
#else
    // Only whole pages can be given back: a page the range shares with a neighbour still holds bytes the caller may
    // read. So the range is widened to the page boundaries and then clipped to the view.
    if (off > view_bytes || bytes > view_bytes - off) return false;
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) return false;
    const uintptr_t page = (uintptr_t) ps;
    const uintptr_t base_addr = (uintptr_t) base;
    const uintptr_t view_end = base_addr + (uintptr_t) view_bytes;
    uintptr_t aligned_start = (base_addr + (uintptr_t) off) & ~(page - 1);
    if (aligned_start < base_addr) aligned_start = (base_addr + page - 1) & ~(page - 1);
    const uintptr_t req_end = base_addr + (uintptr_t) (off + bytes);
    const uintptr_t rem = req_end % page;
    const uintptr_t extra = rem == 0 ? 0 : page - rem;
    const uintptr_t aligned_end = extra > view_end - req_end ? view_end : req_end + extra;
    if (aligned_end <= aligned_start) return true;
    return madvise((void*) aligned_start, (size_t) (aligned_end - aligned_start), MADV_DONTNEED) == 0;
#endif
}


// ---------------------------------------------------------------------------------------------------- host regions

#if !defined(_WIN32)
std::string commit_headroom_note() { return {}; }
#endif

#if defined(_WIN32)
namespace {
// A size in GiB, for the notes that have to say how big something was.
std::string gib_size(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GiB", (double) bytes / (double) (1ull << 30));
    return buf;
}

}  // namespace

// The commit charge is the sum of RAM and the page file, so its free part is the headroom an allocation has to fit
// into.
std::string commit_headroom_note() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return "; the commit headroom is unknown";
    return "; " + gib_size((uint64_t) ms.ullAvailPageFile) + " of commit charge free out of " +
           gib_size((uint64_t) ms.ullTotalPageFile) + " (RAM plus page file), " +
           gib_size((uint64_t) ms.ullTotalPhys) + " of RAM";
}


static void* alloc_region_raw(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                              uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes) {
    (void) shared_hash;
    mapping_base = nullptr;
    mapping_bytes = 0;
    if (bytes == 0) {
        note = "cannot allocate an empty region";
        return nullptr;
    }
    if (!shared_file.empty()) {
        note = "shared arena files are not available on Windows";
        return nullptr;
    }
    // MEM_LARGE_PAGES needs SeLockMemoryPrivilege, and the account having it assigned is not enough: the process
    // enables it in its own token first. An account without the assignment fails here and falls through to the
    // ordinary allocation below, which is the expected outcome rather than an error.
    enable_privilege(L"SeLockMemoryPrivilege");
    const SIZE_T large = GetLargePageMinimum();
    if (large > 0 && bytes <= (uint64_t) SIZE_MAX - (uint64_t) (large - 1)) {
        // The requested size must be an exact multiple of the large-page minimum; the slack is under one page.
        const SIZE_T lbytes = (SIZE_T) (((SIZE_T) bytes + large - 1) / large * large);
        void* p = VirtualAlloc(nullptr, lbytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p != nullptr) {
            got = RegionBacking::LargePages;
            note = "large pages (" + std::to_string((unsigned long long) large) + " B)";
            return p;
        }
        // ERROR_NO_SYSTEM_RESOURCES is the page pool declining, ERROR_PRIVILEGE_NOT_HELD is the token and
        // ERROR_INVALID_PARAMETER a size that is not a multiple of the minimum. They need different fixes, so the
        // note carries the number.
        note = "large pages refused for " + std::to_string((unsigned long long) lbytes) +
               " B (GetLargePageMinimum=" + std::to_string((unsigned long long) large) + ", VirtualAlloc error " +
               std::to_string((unsigned long long) GetLastError()) + "); using 4 KB pages";
    } else {
        note = "this system has no large-page minimum; using 4 KB pages";
    }
    {
        // Reserve first, then commit in chunks.  A single MEM_COMMIT over the whole arena only ever says that the
        // allocation failed, and whether it can succeed depends on RAM plus page file together, which is not known
        // before the commit reaches that far.  Committing a chunk at a time makes the failure name the size it
        // reached, and the region is released before anything is returned, so a half-committed arena is never
        // handed to the caller and nothing is reported as pinned that was not.
        void* p = VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE, PAGE_READWRITE);
        if (p == nullptr) {
            got = RegionBacking::NormalPages;
            note = "cannot reserve " + gib_size(bytes) + " of arena (VirtualAlloc error " +
                   std::to_string((unsigned long long) GetLastError()) + ")" + commit_headroom_note() +
                   "; the arena needs RAM plus page file; " + note;
            return nullptr;
        }
        constexpr uint64_t kCommitChunk = 1ull << 30;
        for (uint64_t off = 0; off < bytes; off += kCommitChunk) {
            const uint64_t n = bytes - off < kCommitChunk ? bytes - off : kCommitChunk;
            if (VirtualAlloc((uint8_t*) p + off, (SIZE_T) n, MEM_COMMIT, PAGE_READWRITE) == nullptr) {
                const DWORD err = GetLastError();
                VirtualFree(p, 0, MEM_RELEASE);
                got = RegionBacking::NormalPages;
                note = "cannot commit the arena: " + gib_size(off) + " of " + gib_size(bytes) +
                       " committed (VirtualAlloc error " + std::to_string((unsigned long long) err) + ")" +
                       commit_headroom_note() + "; the arena needs RAM plus page file; " + note;
                return nullptr;
            }
        }
        got = RegionBacking::NormalPages;
        return p;
    }
}

void free_region(void* p, uint64_t bytes) {
    if (!p) return;
    (void) bytes;   // one VirtualAlloc owns the whole region
    VirtualFree(p, 0, MEM_RELEASE);
}

bool pin_budget(uint64_t& limit, std::string& why, const char* luid, uint32_t node_mask, bool shared_mapping) {
    limit = 0;
    why.clear();
    if (!luid || !node_mask) return false;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**) &factory))) return false;
    bool found = false;
    for (UINT i = 0; !found; ++i) {
        IDXGIAdapter1* adapter = nullptr;
        if (factory->EnumAdapters1(i, &adapter) != S_OK) break;
        DXGI_ADAPTER_DESC1 desc{};
        IDXGIAdapter3* budget_adapter = nullptr;
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, luid, 8) == 0 &&
            SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &budget_adapter))) {
            for (UINT node = 0; node < 32; ++node) {
                if (!(node_mask & (uint32_t(1) << node))) continue;
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (FAILED(budget_adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) continue;
                // An integrated adapter has no non-local segment: what it maps of the host's memory is local, so this
                // budget bounds nothing and the driver's refusal is the limit.
                if (info.Budget == 0) continue;
                uint64_t budget = info.Budget;
                if (shared_mapping) {
                    // Multiple mapping consumers stay within the OS's reservable working-set allowance.
                    const uint64_t available = std::min<uint64_t>(info.AvailableForReservation, budget);
                    budget = available + std::min<uint64_t>(info.CurrentReservation, budget - available);
                }
                const uint64_t reserve = pin_reserve(budget);
                const uint64_t free = budget > info.CurrentUsage ? budget - info.CurrentUsage : 0;
                const uint64_t allowance = free > reserve ? free - reserve : 0;
                if (!found || allowance < limit) {
                    limit = allowance;
                    char buf[224];
                    constexpr double GiB = 1073741824.0;
                    std::snprintf(buf, sizeof buf,
                                  "DXGI non-local budget %.2f GiB, mapping allowance %.2f GiB, used %.2f GiB, reserve %.2f GiB",
                                  (double) info.Budget / GiB, (double) budget / GiB,
                                  (double) info.CurrentUsage / GiB, (double) reserve / GiB);
                    why = buf;
                }
                found = true;
            }
            budget_adapter->Release();
        }
        adapter->Release();
    }
    factory->Release();
    return found;
}

#else
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << 26)
#endif

namespace {
constexpr uint64_t kSharedArenaHeaderBytes = 4096;
constexpr char kSharedArenaMagic[16] = "BASALT-ARENA-V1";

struct SharedArenaHeader {
    char magic[16];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t arena_bytes;
    uint64_t arena_hash;
    uint64_t reserved[4];
};
static_assert(sizeof(SharedArenaHeader) <= kSharedArenaHeaderBytes);

bool pwrite_all(int fd, const void* buf, size_t n, off_t off, int& err_out) {
    const uint8_t* p = (const uint8_t*) buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, off + (off_t) done);
        if (w < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (w == 0) {
            err_out = EIO;
            return false;
        }
        done += (size_t) w;
    }
    return true;
}

bool pread_exact(int fd, void* buf, size_t n, off_t off) {
    uint8_t* p = (uint8_t*) buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, off + (off_t) done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t) r;
    }
    return true;
}
}  // namespace

static void* alloc_region_raw(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                              uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes) {
    mapping_base = nullptr;
    mapping_bytes = 0;
    if (bytes == 0) {
        note = "cannot allocate an empty region";
        return nullptr;
    }
    if (!shared_file.empty()) {
        if (shared_hash == 0) {
            note = "shared arena requires a nonzero model hash";
            return nullptr;
        }
        if (bytes > (uint64_t) INT64_MAX - kSharedArenaHeaderBytes) {
            note = "shared arena size overflows its header";
            return nullptr;
        }
        const uint64_t file_bytes = kSharedArenaHeaderBytes + bytes;
        const int fd = open(shared_file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) {
            note = "cannot open shared arena " + shared_file + ": " + std::strerror(errno);
            return nullptr;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            const int e = errno;
            close(fd);
            note = "cannot stat shared arena " + shared_file + ": " + std::strerror(e);
            return nullptr;
        }

        const bool fresh = st.st_size == 0;
        if (fresh) {
            while (ftruncate(fd, (off_t) file_bytes) != 0) {
                if (errno == EINTR) continue;
                const int e = errno;
                close(fd);
                note = "cannot size shared arena " + shared_file + ": " + std::strerror(e);
                return nullptr;
            }
            SharedArenaHeader hdr{};
            std::memcpy(hdr.magic, kSharedArenaMagic, sizeof hdr.magic);
            hdr.version = 1;
            hdr.header_bytes = (uint32_t) kSharedArenaHeaderBytes;
            hdr.arena_bytes = bytes;
            hdr.arena_hash = shared_hash;
            int we = 0;
            if (!pwrite_all(fd, &hdr, sizeof hdr, 0, we)) {
                if (ftruncate(fd, 0) != 0) {}
                close(fd);
                note = "cannot write shared arena header " + shared_file + ": " + std::strerror(we);
                return nullptr;
            }
        } else {
            if (st.st_size < 0 || (uint64_t) st.st_size != file_bytes) {
                close(fd);
                note = "shared arena " + shared_file + " is " +
                       std::to_string((unsigned long long) st.st_size) + " B, expected " +
                       std::to_string((unsigned long long) file_bytes) + " B including its header";
                return nullptr;
            }
            SharedArenaHeader hdr{};
            if (!pread_exact(fd, &hdr, sizeof hdr, 0) ||
                std::memcmp(hdr.magic, kSharedArenaMagic, sizeof hdr.magic) != 0 ||
                hdr.version != 1 || hdr.header_bytes != kSharedArenaHeaderBytes || hdr.arena_bytes != bytes) {
                close(fd);
                note = "shared arena " + shared_file + " has an incompatible or missing header";
                return nullptr;
            }
            if (hdr.arena_hash != shared_hash) {
                close(fd);
                char b[256];
                std::snprintf(b, sizeof b,
                              "shared arena %s was written for model hash %016llx, expected %016llx",
                              shared_file.c_str(), (unsigned long long) hdr.arena_hash,
                              (unsigned long long) shared_hash);
                note = b;
                return nullptr;
            }
        }

        void* map = mmap(nullptr, (size_t) file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        const int e = errno;
        close(fd);
        if (map == MAP_FAILED) {
            note = "cannot map shared arena " + shared_file + ": " + std::strerror(e);
            return nullptr;
        }
        mapping_base = map;
        mapping_bytes = file_bytes;
        got = RegionBacking::NormalPages;
        note = "MAP_SHARED file " + shared_file + " (model hash checked)";
        return (uint8_t*) map + kSharedArenaHeaderBytes;
    }

    constexpr uint64_t kAlign = 2ull << 20;
    {
        // Linux munmap() of a MAP_HUGETLB mapping requires the length to be a multiple of the huge page size (2 MiB);
        // round up here and record the rounded length in mapping_bytes so free_region() releases it without EINVAL.
        if (bytes <= UINT64_MAX - (kAlign - 1)) {
            const uint64_t hbytes = (bytes + kAlign - 1) & ~(kAlign - 1);
            void* p = mmap(nullptr, (size_t) hbytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
            if (p != MAP_FAILED) {
                mapping_base = p;
                mapping_bytes = hbytes;
                got = RegionBacking::LargePages;
                note = "hugetlb 2 MB pages";
                return p;
            }
        }
        // MAP_HUGETLB is all-or-nothing: a pool smaller than the mapping fails exactly like an absent
        // one, and the old message guessed "no hugetlb pool configured" either way. Name the shortfall:
        // how many 2 MiB pages the mapping needs against what vm.nr_hugepages actually holds.
        const unsigned long long need = ((unsigned long long) bytes - 1ull) / (1ull << 21) + 1ull;
        unsigned long long pool = 0;
        bool have_pool = false;
        if (std::FILE* f = std::fopen("/proc/sys/vm/nr_hugepages", "r")) {
            have_pool = std::fscanf(f, "%llu", &pool) == 1;
            std::fclose(f);
        }
        note = "MAP_HUGETLB unavailable (needed " + std::to_string(need) + " 2 MiB pages, vm.nr_hugepages=" +
               (have_pool ? std::to_string(pool) : std::string("?")) + "); using 4 KB pages";
    }
    // No hugetlb mapping: a 2 MiB-aligned anonymous mapping with MADV_HUGEPAGE where the kernel's defrag policy
    // gives huge pages without stalling the fault, so transparent huge pages can back the arena. The CPU expert
    // pool streams whole experts out of this arena; with 4 KB pages every 3 MB expert costs ~750 TLB misses.
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096;
    if (bytes > UINT64_MAX - (page - 1)) {
        got = RegionBacking::NormalPages;
        return nullptr;
    }
    const uint64_t map_bytes = (bytes + page - 1) & ~(page - 1);
    if (map_bytes > UINT64_MAX - kAlign) {
        got = RegionBacking::NormalPages;
        return nullptr;
    }
    const uint64_t padded = map_bytes + kAlign;
    void* raw = mmap(nullptr, (size_t) padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    got = RegionBacking::NormalPages;
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t start = (uintptr_t) raw;
    const uintptr_t aligned = (start + (uintptr_t) kAlign - 1) & ~(uintptr_t) (kAlign - 1);
    if (aligned > start) munmap(raw, (size_t) (aligned - start));
    const uintptr_t end = aligned + (uintptr_t) map_bytes, raw_end = start + (uintptr_t) padded;
    if (raw_end > end) munmap((void*) end, (size_t) (raw_end - end));
    void* p = (void*) aligned;
    mapping_base = p;
    mapping_bytes = map_bytes;
    // The hugetlb-failure note ends in "; using 4 KB pages"; whichever huge-page sentence follows replaces it.
    auto drop_four_k = [&note] {
        const std::string four_k = "; using 4 KB pages";
        if (note.size() >= four_k.size() && note.compare(note.size() - four_k.size(), four_k.size(), four_k) == 0)
            note.resize(note.size() - four_k.size());
    };
    const ThpPolicy& thp = thp_policy();
    const ThpAdviceResult rep = apply_thp_advice(p, map_bytes);
    if (rep.madvise_ok && rep.granted >= rep.requested) {
        drop_four_k();
        note += "; transparent huge pages requested (MADV_HUGEPAGE)";
    } else if (rep.madvise_ok && rep.granted > 0) {
        drop_four_k();
        note += "; transparent huge pages requested for " + std::to_string((unsigned long long) (rep.granted >> 20)) +
                " / " + std::to_string((unsigned long long) (rep.requested >> 20)) + " MiB (kernel defrag=" +
                thp.defrag + ")";
    } else if (thp.enabled == "never") {
        drop_four_k();
        note += "; transparent huge pages not requested (kernel enabled=never)";
    } else if (thp.stalls && rep.requested > 0) {
        drop_four_k();
        note += "; transparent huge pages not requested (kernel defrag=" + thp.defrag + ", " +
                std::to_string((unsigned long long) (rep.ready_huge >> 20)) + " MiB ready)";
    }
    return p;
}

void free_region(void* p, uint64_t bytes) {
    if (!p) return;
    munmap(p, bytes);
}

bool pin_budget(uint64_t&, std::string&, const char*, uint32_t, bool) { return false; }   // no OS-side budget below the driver's own limit
#endif

void* alloc_region(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                   uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes) {
    void* p = alloc_region_raw(bytes, got, note, shared_file, shared_hash, mapping_base, mapping_bytes);
    if (p != nullptr && mapping_base == nullptr) {   // not a file mapping: the region is what gets released
        mapping_base = p;
        mapping_bytes = bytes;
    }
    return p;
}


uint64_t system_page_size() {
#if defined(_WIN32)
    return (uint64_t) page_bytes();
#else
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (uint64_t) page : 0;
#endif
}

}  // namespace basalt::platform
