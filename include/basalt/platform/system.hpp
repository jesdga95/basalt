// include/basalt/platform/system.hpp - what the engine asks the host system, so the engine itself never names one.
//
// Each call is the same question on every platform; where a platform has nothing to answer with, the call says so in
// its return value (an empty path, -1, a zero count) rather than the caller testing which OS it is on.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace basalt::platform {

/// This process's id.
int64_t process_id();

/// The kind of system the program runs on, for a benchmark row: "Linux", "Windows", or "WSL2" for Linux inside the
/// Windows subsystem.
std::string host_os_name();

/// The Python the server runs under: the virtual environment in `root` (`install_root()`) when it has one, else the interpreter name
/// the platform puts on PATH.
std::string python_interpreter(const std::string& root);

/// Asks that this process be the one ended first if the machine runs out of memory. No effect where the OS has no
/// such knob.
void prefer_oom_victim();

/// Asks that this process keep running at full speed while its window is in the background or minimized. Windows
/// otherwise lowers such a process's quality of service, which on a hybrid CPU keeps its threads on the efficiency
/// cores, where the CPU expert pool's workers wait on each other. False when the OS refused; true where the OS has no
/// such knob.
bool keep_full_speed();

/// Whether the GPU driver pages device memory out to system memory when a card is full, so that an allocation past
/// the end succeeds and the work using it stalls, instead of failing the allocation.
bool gpu_memory_pages();

/// Puts the three standard streams in binary mode where the C runtime defaults them to text, which would turn each
/// "\n" the serve protocol writes into "\r\n" and fold a "\r\n" in a request to "\n". For a process whose standard
/// streams are pipes carrying bytes; a console wants its text mode. Nothing to do where text and binary are the same.
void set_stdio_binary();

/// Whether standard error is a terminal that takes ANSI line control (a status line rewritten in place); false for a
/// pipe or a file.
bool stderr_is_terminal();

/// Where the OS keeps its memory accounting as text files, for the readers that parse them: the system's
/// `meminfo`, this process's cgroup membership and the cgroup mount. Empty where there is no such file, and the OS
/// call (`available_memory`) is the reading.
std::string meminfo_path();
std::string self_cgroup_path();
std::string cgroup_root();

/// This process's own memory use, for the stall report. Every field is 0 where the OS gives no reading.
struct ProcessMemory {
    unsigned long long faults = 0;       ///< page faults (hard ones on Linux, all of them on Windows)
    unsigned long long rss_mib = 0;      ///< resident set
    unsigned long long avail_mib = 0;    ///< RAM the system can hand out
    unsigned long long commit_mib = 0;   ///< what is swapped out
};
ProcessMemory process_memory();

/// CPU held by processes other than this one, for a governor that decides when the pool should hand cores back to
/// the machine. Each `sample` answers how many cores everyone else held since the previous call; this process's own
/// threads are excluded, so an engine busy with its experts does not read as load. Kernel reclaim and compaction
/// workers (kswapd, kcompactd, khugepaged) are excluded too: they mostly serve page-cache churn, which on a machine
/// running such a heavy file reader is the reader's own load wearing a kernel costume, and counting it made the pool
/// shed against itself. 0 on the first call (no interval yet) or where the OS gives no reading.
class ExternalCpuLoad {
public:
    double sample();

private:
    double prev_busy_ = 0, prev_self_ = 0, prev_workers_ = 0, prev_wall_ = 0;
};

/// The calling thread's OS thread id: the number that names it under `/proc/self/task` on Linux, and what a
/// `CpuDenial` scope is built from. 0 where the OS gives no such number.
int current_thread_id();

/// CPU a set of threads asked for and the machine did not give it, for a governor that hands cores back only where
/// handing them back relieves something. Each `sample` answers how many cores' worth of runqueue wait those threads
/// accumulated since the previous call: a thread ready to run that had to wait for a core counts, one with nothing to
/// do does not, and what another process does is not counted at all. So a reading of 1.0 is one worker's worth of the
/// pool's demand going unfulfilled. The threads default to every thread of this process; `scope` narrows the reading
/// to the OS thread ids given, which is what a pool being resized is asked about: the wait of a parked worker, or of
/// a thread waiting on the GPU, is not the pool's demand. An empty set asks about the whole process again. 0 on the
/// first call, on the interval that follows a `scope` (whose totals are not comparable to the last), or where a
/// thread's totals went backwards; -1 where the OS keeps no such record (Windows, or a kernel built without scheduler
/// statistics), which the caller reads as "no answer here" rather than as "nothing denied".
class CpuDenial {
public:
    explicit CpuDenial(std::vector<int> tids = {});
    /// Read the wait of these threads from now on.
    void scope(std::vector<int> tids);
    double sample();

private:
    std::vector<int> tids_;
    double prev_wait_ = 0, prev_wall_ = 0;
};

/// Whether the file at `path` is on a rotational disk (1), not (0) or unknown (-1); `dev` names the disk when known.
int disk_rotational(const std::string& path, std::string& dev);

/// The threads of this process in uninterruptible sleep (almost always waiting for the disk), counted by where in the
/// kernel they wait. `threads` is 0 where the OS has no such listing.
struct ThreadWaits {
    int waiting = 0, threads = 0;
    std::map<std::string, int> where;
};
ThreadWaits threads_in_disk_wait();

/// What a program writes to its standard output, run with `argv` (argv[0] found on PATH) and read to the end. With
/// `include_stderr` its standard error is mixed in, otherwise it is thrown away. nullopt when the program cannot be
/// started.
std::optional<std::string> capture_output(const std::vector<std::string>& argv, bool include_stderr);

}  // namespace basalt::platform
