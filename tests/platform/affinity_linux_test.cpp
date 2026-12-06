#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "affinity_linux.hpp"

#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

namespace cpu = basalt::kernels::cpu;

class DynamicCpuSet {
public:
    explicit DynamicCpuSet(size_t count)
        : count_(count), bytes_(CPU_ALLOC_SIZE(count)), set_(CPU_ALLOC(count)) {
        if (set_) CPU_ZERO_S(bytes_, set_);
    }

    ~DynamicCpuSet() {
        if (set_) CPU_FREE(set_);
    }

    DynamicCpuSet(const DynamicCpuSet&) = delete;
    DynamicCpuSet& operator=(const DynamicCpuSet&) = delete;

    cpu_set_t* get() { return set_; }
    const cpu_set_t* get() const { return set_; }
    size_t bytes() const { return bytes_; }
    size_t count() const { return count_; }
    explicit operator bool() const { return set_ != nullptr; }

private:
    size_t count_;
    size_t bytes_;
    cpu_set_t* set_;
};

static size_t initial_cpu_count() {
    const long configured = sysconf(_SC_NPROCESSORS_CONF);
    return (std::max)(size_t(128), configured > 0 ? (size_t) configured : size_t(0));
}

// Query with CPU_ALLOC rather than cpu_set_t: this must observe CPUs beyond CPU_SETSIZE too.
static bool get_affinity(std::vector<int>& ids) {
    size_t count = initial_cpu_count();
    for (int attempt = 0; attempt < 8; ++attempt) {
        DynamicCpuSet set(count);
        if (!set) return false;
        const int error = pthread_getaffinity_np(pthread_self(), set.bytes(), set.get());
        if (error == 0) {
            ids.clear();
            for (size_t i = 0; i < set.count(); ++i)
                if (CPU_ISSET_S(i, set.bytes(), set.get())) ids.push_back((int) i);
            return !ids.empty();
        }
        if (error != EINVAL || count > (size_t(1) << 20)) {
            std::fprintf(stderr, "pthread_getaffinity_np failed: %s\n", std::strerror(error));
            return false;
        }
        count *= 2;
    }
    std::fprintf(stderr, "pthread_getaffinity_np still needs a larger CPU set\n");
    return false;
}

static bool set_affinity(const std::vector<int>& ids) {
    if (ids.empty()) return false;
    const int highest = *std::max_element(ids.begin(), ids.end());
    if (highest < 0) return false;
    const size_t count = (std::max)(initial_cpu_count(), (size_t) highest + 1);
    DynamicCpuSet set(count);
    if (!set) return false;
    for (int id : ids) {
        if (id < 0 || (size_t) id >= count) return false;
        CPU_SET_S((size_t) id, set.bytes(), set.get());
    }
    const int error = pthread_setaffinity_np(pthread_self(), set.bytes(), set.get());
    if (error != 0) {
        std::fprintf(stderr, "pthread_setaffinity_np failed: %s\n", std::strerror(error));
        return false;
    }
    return true;
}

class OriginalAffinity {
public:
    bool capture() { return get_affinity(ids_); }
    const std::vector<int>& ids() const { return ids_; }
    bool restore() { return ids_.empty() || set_affinity(ids_); }
    ~OriginalAffinity() { if (!ids_.empty()) set_affinity(ids_); }

private:
    std::vector<int> ids_;
};

static bool expect_affinity(const std::vector<int>& expected, const char* label) {
    std::vector<int> actual;
    if (!get_affinity(actual)) {
        std::fprintf(stderr, "affinity test: %s: cannot query current affinity\n", label);
        return false;
    }
    if (actual != expected) {
        std::fprintf(stderr, "affinity test: %s: expected %zu CPUs, observed %zu\n",
                     label, expected.size(), actual.size());
        return false;
    }
    return true;
}

static bool topology_respects_current_mask() {
    std::vector<int> allowed;
    if (!get_affinity(allowed)) return false;
    std::vector<cpu::CpuTopology> topologies;
    topologies.push_back(cpu::detect_cpu_topology(false));
    topologies.push_back(cpu::detect_cpu_topology(false, cpu::PoolAffinity::ECores));
    for (const auto& topology : topologies) {
        if (topology.worker_cores.empty()) return false;
        for (int core : topology.worker_cores) {
            if (!std::binary_search(allowed.begin(), allowed.end(), core)) {
                std::fprintf(stderr, "affinity test: topology selected disallowed CPU %d\n", core);
                return false;
            }
        }
    }
    return true;
}

// The fast-class count against the OS's own numbers: one capacity per PHYSICAL core (a sibling shares its core's), the
// fast class being the cores above the midpoint between the extremes.  Reading the capacities here rather than trusting
// the topology is the point - a class whose cores do not all sit at the maximum must still be one class.
static bool topology_core_classes() {
    auto read = [](const std::string& path) -> long {
        long v = -1;
        if (std::FILE* f = std::fopen(path.c_str(), "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };
    std::vector<int> allowed;
    if (!get_affinity(allowed)) return false;
    std::vector<std::pair<long, long>> seen;
    std::vector<long> caps;
    for (int id : allowed) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(id);
        const long capacity = read(base + "/cpu_capacity");
        if (capacity <= 0) continue;   // this CPU publishes no capacity: nothing to compare against
        const long pkg = read(base + "/topology/physical_package_id");
        const long core = read(base + "/topology/core_id");
        if (pkg >= 0 && core >= 0) {
            const std::pair<long, long> key{pkg, core};
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
            seen.push_back(key);
        }
        caps.push_back(capacity);
    }
    if (caps.size() < 2) {
        std::puts("SKIP core classes: fewer than two cores publish a capacity");
        return true;
    }
    const long lo = *std::min_element(caps.begin(), caps.end());
    const long hi = *std::max_element(caps.begin(), caps.end());
    const long mid = (lo + hi) / 2;
    const size_t fast = (size_t) std::count_if(caps.begin(), caps.end(), [mid](long c) { return c > mid; });
    const auto topology = cpu::detect_cpu_topology(false, cpu::PoolAffinity::Auto);
    if (!topology.is_hybrid) {
        std::printf("core classes: one class (%zu cores, capacity %ld..%ld)\n", caps.size(), lo, hi);
        return true;
    }
    if ((size_t) topology.p_cores != fast || (size_t) topology.e_cores + (size_t) topology.p_cores != caps.size()) {
        std::fprintf(stderr,
                     "affinity test: %zu cores above the capacity midpoint %ld (%ld..%ld) but the topology counted %d "
                     "fast / %d slow of %zu\n",
                     fast, mid, lo, hi, topology.p_cores, topology.e_cores, caps.size());
        return false;
    }
    std::printf("core classes: %d fast / %d slow, matching the capacities (%ld..%ld, midpoint %ld)\n", topology.p_cores,
                topology.e_cores, lo, hi, mid);
    return true;
}

static bool topology_under_masks(const std::vector<int>& allowed, bool require_high) {
    if (!topology_respects_current_mask()) return false;
    if (allowed.size() >= 2) {
        const std::vector<int> sparse{allowed.front(), allowed.back()};
        if (!set_affinity(sparse) || !expect_affinity(sparse, "establish sparse mask") ||
            !topology_respects_current_mask()) return false;
        if (!set_affinity(allowed) || !expect_affinity(allowed, "restore full mask")) return false;
    } else {
        std::puts("SKIP sparse mask: fewer than two allowed CPUs");
    }
    const auto it = std::find_if(allowed.begin(), allowed.end(), [](int id) { return id >= 64; });
    if (it == allowed.end()) {
        if (require_high) {
            std::fprintf(stderr, "affinity test: --require-high-cpu requested, but no allowed CPU ID is >= 64\n");
            return false;
        }
        std::puts("SKIP high-CPU mask: no allowed CPU ID is >= 64 (use --require-high-cpu to require it)");
        return true;
    }
    const std::vector<int> high_only{*it};
    if (!set_affinity(high_only) || !expect_affinity(high_only, "establish high-only mask") ||
        !topology_respects_current_mask()) return false;
    return set_affinity(allowed) && expect_affinity(allowed, "restore full mask after high-only");
}

// The kernel's own list format, as "Cpus_allowed_list" gives it in /proc/self/task/<tid>/status: consecutive runs
// joined by "-", separate runs by ",".
static std::string cpu_list_string(const std::vector<int>& ids) {
    std::vector<int> sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    std::string out;
    for (size_t i = 0; i < sorted.size();) {
        size_t j = i;
        while (j + 1 < sorted.size() && sorted[j + 1] == sorted[j] + 1) ++j;
        if (!out.empty()) out += ",";
        out += std::to_string(sorted[i]);
        if (j > i) out += "-" + std::to_string(sorted[j]);
        i = j + 1;
    }
    return out;
}

static int count_threads_with_list(const std::string& list) {
    const std::string marker = "Cpus_allowed_list:\t" + list;
    int count = 0;
    if (DIR* dir = opendir("/proc/self/task")) {
        while (struct dirent* e = readdir(dir)) {
            if (e->d_name[0] == '.') continue;
            const std::string path = std::string("/proc/self/task/") + e->d_name + "/status";
            if (std::FILE* f = std::fopen(path.c_str(), "r")) {
                char line[512];
                while (std::fgets(line, sizeof line, f))
                    if (std::strncmp(line, marker.c_str(), marker.size()) == 0 &&
                        line[marker.size()] == '\n') {
                        ++count;
                        break;
                    }
                std::fclose(f);
            }
        }
        closedir(dir);
    }
    return count;
}

// The p-cores and e-cores affinities confine the pool on a hybrid CPU: every worker thread's CPU mask is exactly the
// topology's worker set for that affinity.  A non-hybrid CPU has one class, and there the workers stay with the OS.
static bool confines_workers_to(cpu::PoolAffinity affinity, const char* label) {
    const auto topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All);
    if (!topo.is_hybrid) {
        std::printf("SKIP %s pinning: the CPU is not hybrid\n", label);
        return true;
    }
    const std::vector<int> expected = cpu::detect_cpu_topology(true, affinity).worker_cores;
    if (expected.empty()) {
        std::printf("SKIP %s pinning: no core of that class is allowed\n", label);
        return true;
    }
    std::vector<int> allowed;
    if (!get_affinity(allowed)) return false;
    if (allowed == expected) {
        std::printf("SKIP %s pinning: the process may run on that class only\n", label);
        return true;
    }
    const std::string list = cpu_list_string(expected);
    const int n = 4;
    {
        cpu::ExpertPool pool(n, affinity);
        const int pinned = count_threads_with_list(list);
        if (pinned != n) {
            std::fprintf(stderr, "affinity test: %s affinity left %d of %d workers off %s\n", label, n - pinned, n,
                         list.c_str());
            return false;
        }
    }
    std::printf("%s pinning: %d workers confined to %s\n", label, n, list.c_str());
    return true;
}

// --host-affinity pins the host thread - the one constructing the pool - to that class on a hybrid CPU.  The workers
// are left unpinned (All affinity), so the class list names exactly one thread: the host.  A non-hybrid CPU has one
// class, and there the host stays with the OS.
static bool pins_host_to(cpu::HostAffinity host_affinity, const std::vector<int>& original, const char* label) {
    const auto topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All);
    if (!topo.is_hybrid) {
        std::printf("SKIP %s host pinning: the CPU is not hybrid\n", label);
        return true;
    }
    const std::vector<int> expected = host_affinity == cpu::HostAffinity::PCores ? topo.p_cpus : topo.e_cpus;
    if (expected.empty()) {
        std::printf("SKIP %s host pinning: no core of that class is allowed\n", label);
        return true;
    }
    std::vector<int> allowed;
    if (!get_affinity(allowed)) return false;
    if (allowed == expected) {
        std::printf("SKIP %s host pinning: the process may run on that class only\n", label);
        return true;
    }
    const std::string list = cpu_list_string(expected);
    {
        cpu::ExpertPool pool(2, cpu::PoolAffinity::All, host_affinity);
        const int pinned = count_threads_with_list(list);
        if (pinned != 1) {
            std::fprintf(stderr,
                         "affinity test: %s host affinity left %d threads on %s, expected the host thread alone\n",
                         label, pinned, list.c_str());
            return false;
        }
    }
    std::printf("%s host pinning: the host thread confined to %s\n", label, list.c_str());
    // The pin outlives the pool; hand the thread its original mask back so the checks that follow see the full set.
    return set_affinity(original);
}

int main(int argc, char** argv) {
    bool require_high = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--require-high-cpu") == 0) require_high = true;
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    OriginalAffinity original;
    if (!original.capture()) {
        std::fprintf(stderr, "affinity test: cannot capture original thread affinity\n");
        return 1;
    }
    const auto allowed = original.ids();

    // The pool takes its size from the caller as given (the sizing rules live in program/auto_plan).
    {
        cpu::ExpertPool three(3, cpu::PoolAffinity::All);
        cpu::ExpertPool none(0, cpu::PoolAffinity::Auto);
        if (three.workers() != 3 || none.workers() != 1) {
            std::fprintf(stderr, "affinity test: pool sizes %d / %d, expected 3 / 1\n", three.workers(), none.workers());
            return 1;
        }
    }

    const bool ok = confines_workers_to(cpu::PoolAffinity::ECores, "e-cores") &&
                    confines_workers_to(cpu::PoolAffinity::PCores, "p-cores") &&
                    pins_host_to(cpu::HostAffinity::ECores, allowed, "e-cores") &&
                    pins_host_to(cpu::HostAffinity::PCores, allowed, "p-cores") &&
                    topology_under_masks(allowed, require_high) && topology_core_classes();
    const bool restored = original.restore() && expect_affinity(allowed, "final original affinity cleanup");
    if (!ok || !restored) return 1;

    std::printf("affinity test: e-cores and p-cores pinning, host pinning, topology under full, sparse and high-CPU "
                "masks, and cleanup checks passed (%zu allowed CPUs)\n",
                allowed.size());
    return 0;
}

