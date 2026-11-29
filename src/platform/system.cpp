// src/platform/system.cpp - see include/basalt/platform/system.hpp.
#include "basalt/platform/system.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <fcntl.h>   // _O_BINARY
#include <io.h>      // _fileno, _setmode
#include <psapi.h>   // K32GetProcessMemoryInfo
#else
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif

namespace basalt::platform {

namespace {
/// An argument for a shell's command line: wrapped in quotes the shell reads literally.
std::string shell_quote(const std::string& a) {
#if defined(_WIN32)
    return quote_arg(a);
#else
    std::string out = "'";
    for (char c : a) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += '\'';
    return out;
#endif
}
}  // namespace

std::optional<std::string> capture_output(const std::vector<std::string>& argv, bool include_stderr) {
    if (argv.empty()) return std::nullopt;
    std::string cmd;
    for (const std::string& a : argv) {
        if (!cmd.empty()) cmd += ' ';
        cmd += shell_quote(a);
    }
#if defined(_WIN32)
    cmd += include_stderr ? " 2>&1" : " 2>nul";
    // cmd.exe drops the first and last quote of a command line that holds more than one quoted word or a redirection,
    // so the whole line is wrapped in one more pair
    cmd = "\"" + cmd + "\"";
    std::FILE* pf = _popen(cmd.c_str(), "r");
#else
    cmd += include_stderr ? " 2>&1" : " 2>/dev/null";
    std::FILE* pf = popen(cmd.c_str(), "r");
#endif
    if (pf == nullptr) return std::nullopt;
    std::string out;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, pf)) > 0;) out.append(buf, n);
#if defined(_WIN32)
    _pclose(pf);
#else
    pclose(pf);
#endif
    return out;
}

#if defined(_WIN32)
// --------------------------------------------------------------------------------------------- Windows

int64_t process_id() { return (int64_t) GetCurrentProcessId(); }

std::string host_os_name() { return "Windows"; }

std::string python_interpreter(const std::string& root) {
    const std::string venv = root + "/.venv/Scripts/python.exe";
    return path_executable(venv) ? venv : "python";
}

void prefer_oom_victim() {}

bool keep_full_speed() {
    PROCESS_POWER_THROTTLING_STATE s{};
    s.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;   // the process sets its execution speed itself
    s.StateMask = 0;                                            // and it is never lowered
    return SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof s) != 0;
}

bool gpu_memory_pages() { return true; }

bool stderr_is_terminal() {
    if (!_isatty(_fileno(stderr))) return false;
    const HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode = 0;
    if (h == INVALID_HANDLE_VALUE || !GetConsoleMode(h, &mode)) return false;
    return (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 || SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
}

void set_stdio_binary() {
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
}

std::string meminfo_path() { return std::string(); }
std::string self_cgroup_path() { return std::string(); }
std::string cgroup_root() { return std::string(); }

ProcessMemory process_memory() {
    ProcessMemory m;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.avail_mib = ms.ullAvailPhys >> 20;
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc)) {
        m.faults = pmc.PageFaultCount;
        m.rss_mib = pmc.WorkingSetSize >> 20;
        m.commit_mib = pmc.PrivateUsage > pmc.WorkingSetSize ? (pmc.PrivateUsage - pmc.WorkingSetSize) >> 20 : 0;
    }
    return m;
}

int disk_rotational(const std::string&, std::string&) {
    return -1;   // sysfs names the queue on Linux; unknown means the caller does not warn
}

ThreadWaits threads_in_disk_wait() {
    return ThreadWaits{};   // state D and wchan are Linux readings; there is no per-thread wait address to list here
}

#else
// --------------------------------------------------------------------------------------------- Linux

int64_t process_id() { return (int64_t) getpid(); }

std::string host_os_name() {
    std::ifstream in("/proc/sys/kernel/osrelease");
    std::string rel;
    std::getline(in, rel);
    for (char& c : rel) c = (char) std::tolower((unsigned char) c);
    return rel.find("microsoft") != std::string::npos || rel.find("wsl") != std::string::npos ? "WSL2" : "Linux";
}

std::string python_interpreter(const std::string& root) {
    const std::string venv = root + "/.venv/bin/python";
    return path_executable(venv) ? venv : "python3";
}

void prefer_oom_victim() {
    if (std::FILE* f = std::fopen("/proc/self/oom_score_adj", "w")) { std::fputs("1000", f); std::fclose(f); }
}

bool keep_full_speed() { return true; }   // the scheduler does not slow a process for its window's state

// WSL2 reaches the GPU through the Windows driver, which pages
bool gpu_memory_pages() { return host_os_name() == "WSL2"; }

bool stderr_is_terminal() { return isatty(STDERR_FILENO) != 0; }

void set_stdio_binary() {}

std::string meminfo_path() { return "/proc/meminfo"; }
std::string self_cgroup_path() { return "/proc/self/cgroup"; }
std::string cgroup_root() { return "/sys/fs/cgroup"; }

ProcessMemory process_memory() {
    ProcessMemory m;
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');   // fields after the command name: 3 state ... 12 majflt
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
    return m;
}

int disk_rotational(const std::string& path, std::string& dev) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return -1;
    char sys[64];
    std::snprintf(sys, sizeof sys, "/sys/dev/block/%u:%u", (unsigned) major(st.st_dev), (unsigned) minor(st.st_dev));
    std::error_code ec;
    std::filesystem::path p = std::filesystem::canonical(sys, ec);
    for (int up = 0; !ec && up < 2; ++up, p = p.parent_path()) {   // a partition has its disk's queue
        std::ifstream q(p / "queue" / "rotational");
        int r = -1;
        if (q >> r) {
            dev = p.filename().string();
            return r;
        }
    }
    return -1;
}

ThreadWaits threads_in_disk_wait() {
    ThreadWaits w;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        ++w.threads;
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++w.waiting;
        std::ifstream wc(e.path() / "wchan");
        std::string name;
        std::getline(wc, name);
        ++w.where[name.empty() || name == "0" ? "?" : name];
    }
    return w;
}

#endif

double ExternalCpuLoad::sample() {
    double busy = 0, self = 0, workers = 0;   // `workers` stays 0 where the OS has no kernel-thread listing
#if defined(_WIN32)
    auto secs = [](const FILETIME& t) {
        ULARGE_INTEGER u;
        u.LowPart = t.dwLowDateTime; u.HighPart = t.dwHighDateTime;
        return (double) u.QuadPart / 1e7;   // hundred-nanosecond ticks to seconds
    };
    FILETIME idle, kern, user;
    if (GetSystemTimes(&idle, &kern, &user)) busy = secs(kern) + secs(user) - secs(idle);   // the kernel total includes the idle
    FILETIME created, exited, pk, pu;
    if (GetProcessTimes(GetCurrentProcess(), &created, &exited, &pk, &pu)) self = secs(pk) + secs(pu);
#else
    // The cpu aggregate line: user nice system idle iowait irq softirq steal guest guest_nice.  The guests bill
    // inside user, so the sum without idle and iowait is the busy time.
    if (std::ifstream f("/proc/stat"); f) {
        std::string cpu;
        long long v;
        f >> cpu;
        for (int i = 0; i < 10 && (f >> v); ++i)
            if (i != 3 && i != 4) busy += (double) v;
    }
    {
        std::ifstream f("/proc/self/stat");
        std::string line;
        std::getline(f, line);
        const char* s = std::strrchr(line.c_str(), ')');   // fields after the command name: 3 state ... 14 utime 15 stime
        long long ut = 0, st = 0;
        for (int field = 2; s && field < 14; ++field) s = std::strchr(s + 1, ' ');
        if (s) {
            ut = std::strtoll(s + 1, nullptr, 10);
            if (const char* t = std::strchr(s + 1, ' ')) st = std::strtoll(t + 1, nullptr, 10);
        }
        const double hz = (double) sysconf(_SC_CLK_TCK);   // jiffies to thread-seconds
        busy /= hz;
        self = (double) (ut + st) / hz;
    }
    {
        // Kernel reclaim and compaction workers: they page and compact on behalf of whichever process churned the
        // page cache, which on this machine is mostly us. Left in the external bucket they make the pool shed
        // against its own expert reads, down to one worker on an otherwise idle machine.
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator("/proc", ec)) {
            const std::string name = e.path().filename().string();
            if (name.empty() || !std::isdigit((unsigned char) name[0])) continue;
            std::string comm;
            {
                std::ifstream f(e.path() / "comm");
                if (!std::getline(f, comm)) continue;
            }
            if (comm.rfind("kswapd", 0) != 0 && comm.rfind("kcompactd", 0) != 0 && comm != "khugepaged") continue;
            std::ifstream f(e.path() / "stat");
            std::string line;
            if (!std::getline(f, line)) continue;
            const char* s = std::strrchr(line.c_str(), ')');   // fields after the command name: ... 14 utime 15 stime
            for (int field = 2; s && field < 14; ++field) s = std::strchr(s + 1, ' ');
            if (!s) continue;
            workers += (double) std::strtoll(s + 1, nullptr, 10);
            if (const char* t = std::strchr(s + 1, ' ')) workers += (double) std::strtoll(t + 1, nullptr, 10);
        }
        workers /= (double) sysconf(_SC_CLK_TCK);
    }
#endif
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    double ext = 0;
    if (prev_wall_ > 0 && wall > prev_wall_) {
        ext = ((busy - prev_busy_) - (self - prev_self_) - (workers - prev_workers_)) / (wall - prev_wall_);
        if (ext < 0) ext = 0;   // a process's total never outruns the machine's, but a sampling race can look that way
    }
    prev_busy_ = busy; prev_self_ = self; prev_workers_ = workers; prev_wall_ = wall;
    return ext;
}

int current_thread_id() {
#if defined(_WIN32)
    return (int) GetCurrentThreadId();
#else
    return (int) syscall(SYS_gettid);
#endif
}

CpuDenial::CpuDenial(std::vector<int> tids) : tids_(std::move(tids)) {}

void CpuDenial::scope(std::vector<int> tids) {
    if (tids_ == tids) return;
    tids_ = std::move(tids);
    prev_wait_ = prev_wall_ = 0;   // the totals of the old set have nothing to differ from
}

double CpuDenial::sample() {
#if defined(_WIN32)
    return -1;   // no per-thread record of the time a thread spent ready and off a core
#else
    // Every thread of this process, or the ones `scope` named, and only its own waiting: `schedstat`'s second field
    // is the time the thread sat on a runqueue ready to run, which is the CPU the scheduler owed it and gave someone
    // else instead. A parked worker and a thread waiting on the GPU are ready for nothing, so the scoped reading
    // leaves them out and the number says what the pool itself was refused.
    unsigned long long wait_ns = 0;
    bool read_any = false;
    if (!tids_.empty()) {
        for (const int tid : tids_) {
            std::ifstream f("/proc/self/task/" + std::to_string(tid) + "/schedstat");
            unsigned long long run = 0, wait = 0, slices = 0;
            if (f >> run >> wait >> slices) {
                wait_ns += wait;
                read_any = true;
            }
        }
    } else {
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
            std::ifstream f(e.path() / "schedstat");
            unsigned long long run = 0, wait = 0, slices = 0;
            if (f >> run >> wait >> slices) {
                wait_ns += wait;
                read_any = true;
            }
        }
    }
    if (!read_any) return -1;   // a kernel built without scheduler statistics has no answer to give
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    double denied = 0;
    // A thread that ended takes its totals with it, so the sum can go backwards across an interval; that interval
    // reports nothing rather than a negative denial.
    if (prev_wall_ > 0 && wall > prev_wall_ && wait_ns >= prev_wait_)
        denied = (static_cast<double>(wait_ns) - prev_wait_) / 1e9 / (wall - prev_wall_);
    prev_wait_ = wait_ns;
    prev_wall_ = wall;
    return denied;
#endif
}

}  // namespace basalt::platform
