// tests/platform/system_test.cpp - the host-system questions in basalt/platform/system.hpp, the DynLib loader and the
// memory-accounting paths. CPU only. Each answer is checked for being usable; none depends on a particular machine.
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <utility>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#endif

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("system %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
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

    const ProcessMemory pm = process_memory();
    check(pm.rss_mib > 0 && pm.avail_mib > 0, "process_memory reads this process's resident set");

    std::string dev;
    const int rot = disk_rotational(temp_dir(), dev);
    check(rot >= -1 && rot <= 1, "disk_rotational answers 1, 0 or unknown");
    const ThreadWaits w = threads_in_disk_wait();
    check(w.waiting <= w.threads, "threads_in_disk_wait counts waiting within all");
    if (!mi.empty()) check(w.threads >= 1, "and lists this process's threads");

    check(keep_full_speed(), "keep_full_speed is accepted");
    check(keep_full_speed(), "and accepted again");
#if defined(_WIN32)
    // older Windows builds accept the state but cannot report it back
    PROCESS_POWER_THROTTLING_STATE pt{};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    if (GetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof pt) != 0)
        check((pt.ControlMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0 &&
                  (pt.StateMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) == 0,
              "and the OS reports execution speed as never lowered");
#endif

    const std::string os = host_os_name();
    check(gpu_memory_pages() == (os == "Windows" || os == "WSL2"), "gpu_memory_pages: only the Windows driver pages");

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
