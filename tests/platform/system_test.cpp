// tests/platform/system_test.cpp - the host-system questions in basalt/platform/system.hpp, the DynLib loader and the
// memory-accounting paths. CPU only. Each answer is checked for being usable; none depends on a particular machine.
#include "basalt/platform/clock.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#if defined(_WIN32)
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/win.hpp"
#else
#include <sys/prctl.h>   // the default timer slack set back for the comparison below
#include <algorithm>
#include <thread>
#include <vector>
#endif
#if defined(__GLIBC__) && !defined(__ANDROID__)
#include <link.h>
#include <pthread.h>
#endif

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("system %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

#if !defined(_WIN32)
// the median wall time of a 5 us sleep over n sleeps: the timer slack's rounding of a short sleep
double median_short_sleep_us(int n) {
    std::vector<double> us;
    us.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::microseconds(5));
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[(size_t) n / 2];
}
#endif

#if defined(_WIN32)
void trimmed_view_case() {
    using namespace basalt::platform;
    constexpr size_t private_bytes = 16ull << 20, view_bytes = 64ull << 20;
    const std::string path = temp_dir() + "/basalt_footprint_" + std::to_string(process_id()) + ".bin";
    const int fd = open_write_utf8(path);
    const bool written = fd >= 0 && pwrite_all(fd, "", 1, view_bytes - 1) && sync_fd(fd);
    if (fd >= 0) close_fd(fd);
    auto mapped = written ? MappedFile::open_ro(path, nullptr) : std::nullopt;
    if (!mapped || mapped->size() != view_bytes) {
        check(false, "map a read-only file for the trim test");
        mapped.reset();
        if (fd >= 0) remove_file(path);
        return;
    }
    const uint8_t* view = mapped->data();
    const volatile uint8_t* reads = view;
    for (size_t i = 0; i < view_bytes; i += 4096) (void) reads[i];
    const ProcessMemory b0 = process_memory();
    auto* pages = static_cast<uint8_t*>(VirtualAlloc(nullptr, private_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (pages)
        for (size_t i = 0; i < private_bytes; i += 4096) pages[i] = 1;
    drop_mapped_view(view, view_bytes, 0, view_bytes);
    const ProcessMemory b1 = process_memory();
    check(pages && VirtualFree(pages, 0, MEM_RELEASE), "allocate and release touched private pages");
    mapped.reset();
    check(remove_file(path), "remove the mapped file");
    check(b0.rss_mib > b0.footprint_mib, "mapped pages lift the working set above private commit");
    check(b1.footprint_mib >= b0.footprint_mib + 15 && b1.footprint_mib <= b0.footprint_mib + 17,
          "footprint counts private growth across a view trim");
    check(b1.rss_mib < b0.rss_mib, "trimming the mapped view shrinks the working set");
}

void leave_background_priority_case() {
    using namespace basalt::platform;
    const HANDLE self = GetCurrentProcess();
    const DWORD orig_class = GetPriorityClass(self);
    MEMORY_PRIORITY_INFORMATION orig_memory{};
    const bool memory_read = GetProcessInformation(self, ProcessMemoryPriority, &orig_memory, sizeof orig_memory);

    // the class Task Scheduler gives a task's program goes to normal, and the call says it raised it
    check(SetPriorityClass(self, BELOW_NORMAL_PRIORITY_CLASS) && leave_background_priority() &&
              GetPriorityClass(self) == NORMAL_PRIORITY_CLASS,
          "leave_background_priority raises a below-normal class to normal");

    // an idle class was asked for (start /low): the engine leaves the process alone, class and memory
    // priority both (the contract's "memory priority included"), and says it raised nothing
    MEMORY_PRIORITY_INFORMATION idle_low{}, idle_back{};
    idle_low.MemoryPriority = MEMORY_PRIORITY_LOW;
    check(SetPriorityClass(self, IDLE_PRIORITY_CLASS) &&
              SetProcessInformation(self, ProcessMemoryPriority, &idle_low, sizeof idle_low) &&
              !leave_background_priority() &&
              GetPriorityClass(self) == IDLE_PRIORITY_CLASS &&
              GetProcessInformation(self, ProcessMemoryPriority, &idle_back, sizeof idle_back) &&
              idle_back.MemoryPriority == MEMORY_PRIORITY_LOW,
          "leave_background_priority leaves an idle class and its memory priority as asked");

    // a memory priority below normal is raised to normal, and reads back as normal
    MEMORY_PRIORITY_INFORMATION low{}, back{};
    low.MemoryPriority = MEMORY_PRIORITY_LOW;
    const bool raised = SetProcessInformation(self, ProcessMemoryPriority, &low, sizeof low) &&
                        SetPriorityClass(self, NORMAL_PRIORITY_CLASS) && leave_background_priority() &&
                        GetProcessInformation(self, ProcessMemoryPriority, &back, sizeof back) &&
                        back.MemoryPriority == MEMORY_PRIORITY_NORMAL;
    check(raised, "leave_background_priority raises a low memory priority to normal");

    // a low I/O priority (what Task Scheduler gives a task) is raised to normal, while an idle class leaves it low
    using NtQueryInfoFn = LONG(WINAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    using NtSetInfoFn = LONG(WINAPI*)(HANDLE, ULONG, PVOID, ULONG);
    constexpr ULONG kProcessIoPriority = 33;
    constexpr ULONG kIoPriorityLow = 1;
    constexpr ULONG kIoPriorityNormal = 2;
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    auto query = ntdll ? reinterpret_cast<NtQueryInfoFn>(GetProcAddress(ntdll, "NtQueryInformationProcess")) : nullptr;
    auto set = ntdll ? reinterpret_cast<NtSetInfoFn>(GetProcAddress(ntdll, "NtSetInformationProcess")) : nullptr;
    ULONG orig_io = kIoPriorityNormal;
    const bool io_read = query && set && query(self, kProcessIoPriority, &orig_io, sizeof orig_io, nullptr) == 0;
    if (io_read) {
        ULONG io_low = kIoPriorityLow, io_back = 0;
        const bool io_raised = set(self, kProcessIoPriority, &io_low, sizeof io_low) == 0 &&
                               SetPriorityClass(self, NORMAL_PRIORITY_CLASS) &&
                               leave_background_priority() &&
                               query(self, kProcessIoPriority, &io_back, sizeof io_back, nullptr) == 0 &&
                               io_back == kIoPriorityNormal;
        check(io_raised, "leave_background_priority raises a low I/O priority to normal");

        io_low = kIoPriorityLow;
        io_back = 0;
        const bool io_kept = set(self, kProcessIoPriority, &io_low, sizeof io_low) == 0 &&
                             SetPriorityClass(self, IDLE_PRIORITY_CLASS) &&
                             !leave_background_priority() &&
                             query(self, kProcessIoPriority, &io_back, sizeof io_back, nullptr) == 0 &&
                             io_back == kIoPriorityLow;
        check(io_kept, "leave_background_priority leaves a low I/O priority under an idle class");
        set(self, kProcessIoPriority, &orig_io, sizeof orig_io);
    }

    // the process is left where it started: the raise is the engine's to make, the test undoes its own
    SetPriorityClass(self, orig_class);
    if (memory_read) SetProcessInformation(self, ProcessMemoryPriority, &orig_memory, sizeof orig_memory);
}
#endif
}  // namespace

int main() {
    using namespace basalt::platform;
    check(process_id() > 0, "process_id is positive");

    // the root is two path components above the executable: what is left of the path is "/<dir>/<name>"
    const std::string self = module_path(), root = install_root();
    const std::string rest = self.compare(0, root.size(), root) == 0 ? self.substr(root.size()) : std::string();
    int seps = 0;
    for (char c : rest) seps += c == '/' || c == '\\';
    check(!root.empty() && seps == 2 && (rest[0] == '/' || rest[0] == '\\'), "install_root is the directory above the executable's own");
    (void) stderr_is_terminal();   // either answer is valid; the call must not fail

    const std::string mi = meminfo_path();
    if (!mi.empty()) {
        std::ifstream f(mi);
        check((bool) f, "the memory accounting file named is readable");
        check(!self_cgroup_path().empty() && !cgroup_root().empty(), "and the cgroup paths come with it");
    } else {
        check(self_cgroup_path().empty() && cgroup_root().empty(), "no accounting file means no cgroup paths either");
    }
    check(available_memory() > 0, "available_memory reads");

    const ProcessMemory sample{1234, 40, 900, 7, 64};
#if defined(_WIN32)
    check(sample.stall_line() == "  memory: 40 MiB resident, 64 MiB private commit, 900 MiB RAM available; "
                                 "1234 total page faults so far\n",
          "stall report names private commit and all faults");
    // A small process can have less than one MiB of private commit.
    const ProcessMemory before = process_memory();
    void* untouched = VirtualAlloc(nullptr, 16ull << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    const ProcessMemory pm = process_memory();
    check(untouched && VirtualFree(untouched, 0, MEM_RELEASE), "allocate and release untouched private pages");
    check(pm.footprint_mib >= before.footprint_mib + 15 && pm.footprint_mib <= before.footprint_mib + 17,
          "footprint counts untouched private commit");
    check(pm.swap_mib == 0, "untouched private commit is not reported as swap");
    trimmed_view_case();
#else
    check(sample.stall_line() == "  memory: 40 MiB resident, 7 MiB in swap, 900 MiB RAM available; "
                                 "1234 major page faults so far\n",
          "stall report names swap and major faults");
    const ProcessMemory pm = process_memory();
    check(pm.footprint_mib == pm.rss_mib, "footprint is the resident set");
#endif
    check(pm.rss_mib > 0 && pm.avail_mib > 0, "process_memory reads this process's resident set");
    check(pm.footprint_mib > 0, "process_memory reads this process's footprint");

    std::string dev;
    const int rot = disk_rotational(temp_dir(), dev);
    check(rot >= -1 && rot <= 1, "disk_rotational answers 1, 0 or unknown");
    const ThreadWaits w = threads_in_disk_wait();
    check(w.waiting <= w.threads, "threads_in_disk_wait counts waiting within all");
    if (!mi.empty()) check(w.threads >= 1, "and lists this process's threads");

    check(keep_full_speed(), "keep_full_speed is accepted");
    check(keep_full_speed(), "and accepted again");
#if defined(__GLIBC__) && !defined(__ANDROID__)
    {
        using namespace basalt::platform;
        const auto default_stack = [] {
            pthread_attr_t a;
            size_t size = 0;
            if (pthread_getattr_default_np(&a) == 0) { (void) pthread_attr_getstacksize(&a, &size); pthread_attr_destroy(&a); }
            return size;
        };
        const auto usable = [](size_t stack) {
            size_t tls = 0;
            dl_iterate_phdr([](dl_phdr_info* info, size_t, void* data) -> int {
                for (int i = 0; i < info->dlpi_phnum; ++i)
                    if (info->dlpi_phdr[i].p_type == PT_TLS) { *static_cast<size_t*>(data) = info->dlpi_phdr[i].p_memsz; return 1; }
                return 0;
            }, &tls);
            return stack - std::min(stack, tls);
        };
        const size_t before = default_stack();
        ensure_thread_stack_covers_tls();
        const size_t after = default_stack();
        check(usable(after) >= (2u << 20), "ensure_thread_stack_covers_tls leaves a default thread 2 MiB above the static TLS");
        check(after >= before && before > 0, "and never lowers the default stack size");
        ensure_thread_stack_covers_tls();
        check(default_stack() == after, "and a second call changes nothing");
    }
#endif
#if defined(_WIN32)
    // older Windows builds accept the state but cannot report it back
    PROCESS_POWER_THROTTLING_STATE pt{};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    if (GetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof pt) != 0)
        check((pt.ControlMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0 &&
                  (pt.StateMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) == 0,
              "and the OS reports execution speed as never lowered");
    leave_background_priority_case();
#endif

    // the guarded wait sleeps only where a short sleep wakes promptly; the timer slack decides that
    const bool slack_tightened = tighten_timer_slack();
#if defined(_WIN32)
    check(slack_tightened && !short_sleeps_are_prompt(),
          "Windows has no timer-slack knob: tightening reports success and a short sleep is not prompt");
#else
    check(slack_tightened, "the timer slack tightened");
    if (slack_tightened) {
        // measure the slack's effect: with the tightened slack a 5 us sleep wakes promptly; with the default
        // (50 us) the kernel holds it for the slack window, so the same sleep wakes measurably later
        const double tight_us = median_short_sleep_us(200);
        check(prctl(PR_SET_TIMERSLACK, 50000, 0, 0, 0) == 0, "the default timer slack set for the comparison");
        const double loose_us = median_short_sleep_us(200);
        check(tighten_timer_slack(), "the slack tightens again after the comparison");
        check(tight_us < loose_us, "a short sleep wakes measurably sooner with the slack tightened");
    }
#endif

    const std::string os = host_os_name();
    check(gpu_memory_pages() == (os == "Windows" || os == "WSL2"), "gpu_memory_pages: only the Windows driver pages");

    {
        namespace fs = std::filesystem;
        const fs::path groups = fs::temp_directory_path() / ("basalt_iommu_groups_" + std::to_string(process_id()));
        check(!iommu_in_use(groups.string()), "iommu_in_use: no groups directory means no IOMMU");
        fs::create_directories(groups);
        check(!iommu_in_use(groups.string()), "an empty one, as in a guest, means none either");
        fs::create_directories(groups / "0");
        check(iommu_in_use(groups.string()) == (os != "Windows"), "and one group means an IOMMU, on Linux only");
        fs::remove_all(groups);
    }

    {
        StayAwake empty;
        check(!empty.active() && !static_cast<bool>(empty), "default StayAwake is inactive");
        empty.release();
        check(!empty.active(), "releasing an inactive StayAwake is a no-op");

#if defined(_WIN32)
        constexpr bool expect_supported = true;
#else
        constexpr bool expect_supported = false;
#endif
        check(StayAwake::supported() == expect_supported, "StayAwake::supported matches platform contract");

        StayAwake g = StayAwake::acquire("basalt system_test");
        check(static_cast<bool>(g) == g.active(), "StayAwake bool conversion matches active()");
        if (!expect_supported) {
            check(!g.active(), "StayAwake::acquire is inactive when unsupported");
        } else {
            std::printf("system_test: StayAwake::acquire active=%d\n", g.active() ? 1 : 0);
        }

        if (g.active()) {
            StayAwake moved(std::move(g));
            check(moved.active() && !g.active(), "StayAwake move constructor transfers ownership");

            StayAwake dst;
            dst = std::move(moved);
            check(dst.active() && !moved.active(), "StayAwake move assignment transfers ownership");

            StayAwake over = StayAwake::acquire("basalt system_test overwrite");
            check(over.active(), "StayAwake second guard acquired before overwrite");
            over = std::move(dst);
            check(over.active() && !dst.active(),
                  "StayAwake move assignment over an active guard releases and replaces it");

            StayAwake* same = &over;
            over = std::move(*same);
            check(over.active(), "StayAwake self-move preserves state");

            over.release();
            check(!over.active() && !static_cast<bool>(over), "StayAwake release clears active state");
            over.release();
            check(!over.active(), "StayAwake release is idempotent");

            StayAwake outer = StayAwake::acquire("basalt system_test outer");
            check(outer.active(), "StayAwake outer guard acquired");
            {
                StayAwake inner = StayAwake::acquire("basalt system_test inner");
                check(inner.active() && outer.active(), "StayAwake nested guards are independent");
                inner.release();
                check(!inner.active() && outer.active(), "StayAwake releasing inner guard leaves outer active");
            }
            check(outer.active(), "StayAwake outer guard survives inner scope exit");
            outer.release();
            check(!outer.active(), "StayAwake outer guard releases cleanly");

            StayAwake def = StayAwake::acquire(nullptr);
            check(def.active(), "StayAwake::acquire accepts a null reason");
            def.release();
        } else {
            StayAwake moved(std::move(g));
            check(!moved.active() && !g.active(), "inactive StayAwake move constructor stays inactive");

            StayAwake dst;
            dst = std::move(moved);
            check(!dst.active() && !moved.active(), "inactive StayAwake move assignment stays inactive");

            StayAwake* same = &dst;
            dst = std::move(*same);
            check(!dst.active(), "inactive StayAwake self-move stays inactive");

            dst.release();
            check(!dst.active(), "inactive StayAwake release is a no-op");
        }
    }
    const DynLib nvml = DynLib::open_nvml();
    if (nvml) {
        check(nvml.sym<void*>("nvmlInit_v2") != nullptr, "the management library, when present, exports nvmlInit_v2");
        check(nvml.sym<void*>("basalt_no_such_symbol") == nullptr, "and a missing symbol is null");
    } else {
        std::printf("system: no GPU management library here; the loader returned empty\n");
    }
    DynLib moved = DynLib();
    check(!moved, "an empty DynLib is false");

    // application libraries: a name nobody ships loads nothing; the C runtime's own does load, and names its file
    check(!DynLib::open_app(DynLib::versioned_name("basalt_no_such_library", 99)), "open_app: a missing library is empty");
#if defined(_WIN32)
    check(DynLib::versioned_name("avformat", 62) == "avformat-62.dll", "versioned_name follows the platform's spelling");
    const DynLib crt = DynLib::open_app("ucrtbase.dll");
#else
    check(DynLib::versioned_name("avformat", 62) == "libavformat.so.62", "versioned_name follows the platform's spelling");
    const DynLib crt = DynLib::open_app("libc.so.6");
#endif
    check((bool) crt && !crt.path().empty(), "open_app: the C runtime loads and path() names its file");
    const std::string crt_path = crt.path();
    const size_t cut = crt_path.find_last_of("\\/");
    const std::string crt_dir = cut != std::string::npos ? crt_path.substr(0, cut) : std::string();
#if defined(_WIN32)
    const DynLib crt_near = DynLib::open_app("ucrtbase.dll", crt_dir);
#else
    const DynLib crt_near = DynLib::open_app("libc.so.6", crt_dir);
#endif
    check((bool) crt_near && !crt_near.path().empty(), "open_app with prefer_dir loads companion library");
    return failures ? 1 : 0;
}
