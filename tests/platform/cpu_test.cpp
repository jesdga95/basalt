// tests/platform/cpu_test.cpp - platform::detect_cpu_topology and the thread placement calls. CPU only. Where the OS
// refuses a placement (a restricted container) the placement cases are skipped with a line saying so.
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <cstdio>
#include <future>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#elif defined(__linux__)
#include <sched.h>
#endif

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("cpu %-62s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
}  // namespace

int main() {
    using namespace basalt::platform;
    {   // an Arm /proc/cpuinfo has no model name: the core types by implementer and part, the most numerous first
        std::string gb10;
        for (int c = 0; c < 20; ++c)
            gb10 += "processor\t: " + std::to_string(c) + "\nCPU implementer\t: 0x41\nCPU part\t: " +
                    (c < 10 ? "0xd87" : "0xd85") + "\n\n";
        check(arm_cpu_name(gb10) == "10x Cortex-A725 + 10x Cortex-X925", "an Arm cpuinfo names its core types");
        check(arm_cpu_name("processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd99\n") == "1x Arm 0x41:0xd99",
              "an unknown Arm part is named by its ids");
        check(arm_cpu_name("processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X\n").empty(), "an x86 cpuinfo gives no Arm name");
    }
    {   // one owner per physical core, from fixtures rather than this machine's sysfs: a (package, core) pair can
        // repeat across cores, so a core is what the OS says its sibling CPUs are, and the pair only stands in alone
        const auto id = [](int cpu, long pkg, long core, std::vector<int> sibs) {
            detail::CpuIdentity i;
            i.cpu = cpu;
            i.pkg = pkg;
            i.core = core;
            i.siblings = std::move(sibs);
            return i;
        };
        check(detail::core_owners({id(0, 0, 0, {0, 4}), id(1, 0, 1, {1, 5}), id(4, 0, 0, {0, 4}), id(5, 0, 1, {1, 5})}) ==
                  std::vector<int>({0, 1}),
              "SMT siblings give one owner and one worker each");
        check(detail::core_owners({id(0, 0, 0, {0, 1}), id(1, 0, 0, {0, 1}), id(2, 0, 0, {2, 3}), id(3, 0, 0, {2, 3})}) ==
                  std::vector<int>({0, 2}),
              "cores numbered with one pair per cluster are still counted apart");
        check(detail::core_owners({id(0, 0, 0, {0}), id(1, 0, 0, {1}), id(2, 0, 0, {2}), id(3, 0, 0, {3})}) ==
                  std::vector<int>({0, 1, 2, 3}),
              "a pair shared by cores that each name only themselves keeps all four");
        check(detail::core_owners({id(0, 0, 0, {}), id(1, 0, 1, {}), id(4, 0, 0, {})}) == std::vector<int>({0, 1}),
              "with no sibling list anywhere the pair still groups a core");
        check(detail::core_owners({id(2, 0, 0, {2, 3}), id(3, 0, 0, {2, 3}), id(4, 0, 2, {}), id(5, 0, 2, {})}) ==
                  std::vector<int>({2, 4}),
              "a pair-matched core is not taken by a sibling group of the same number");
        check(detail::core_owners({id(9, 0, 1, {1, 9}), id(6, 0, 6, {6, 14}), id(1, 0, 1, {1, 9})}) ==
                  std::vector<int>({9, 6}),
              "the first allowed sibling owns the core even when its CPU number is higher");
        check(detail::core_owners({id(2, 0, 2, {}), id(10, 1, 2, {}), id(6, 0, 2, {})}) == std::vector<int>({2, 10}),
              "matching core numbers on different packages keep a worker each");
        check(detail::core_owners({id(6, 0, 6, {}), id(7, 0, 6, {6, 7})}) == std::vector<int>({6}),
              "a CPU whose own list is missing joins the sibling group that names it");
    }
    {   // the core classes from fixtures: the capacities as published, and the kernel's lists where it gives them
        const auto fast = [](std::vector<long> caps, const std::vector<char>& core, const std::vector<char>& atom, std::vector<int> cpus = {}) {
            std::vector<int> out;
            for (size_t i = 0; cpus.size() < caps.size(); ++i) cpus.push_back((int) i);
            const detail::CoreClasses c = detail::core_classes(cpus, caps, core, atom);
            for (size_t i = 0; c.hybrid && i < caps.size(); ++i)
                if (caps[i] > c.split) out.push_back(cpus[i]);
            return out;
        };
        const std::vector<int> two{0, 1}, none;
        check(fast({1024, 1024, 774, 774, 312}, {1, 1}, {0, 0, 1, 1}) == two,
              "efficient cores beside low-power ones are no performance cores");
        std::vector<long> caps{1024, 774, 312};
        check(detail::core_classes({0, 1, 2}, caps, {1}, {0, 1}).listed && caps.back() == detail::CoreClasses::kLowPower,
              "and the CPU in neither list is the low-power one");
        // CPUs 0-1 performance, 2-3 efficient, 4-5 low-power, and an affinity mask that leaves one class out
        const std::vector<char> core{1, 1}, atom{0, 0, 1, 1};
        check(fast({1024, 1024, 312, 312}, core, atom, {0, 1, 4, 5}) == two, "low-power cores alone beside the performance cores are the slow class");
        check(fast({774, 774, 312, 312}, core, atom, {2, 3, 4, 5}) == std::vector<int>({2, 3}), "and so they are beside the efficient cores alone");
        check(fast({312, 312}, core, atom, {4, 5}) == none, "low-power cores alone are one class");
        check(fast({1024, 1024, 1024, 1024}, {1, 1}, {0, 0, 1, 1}) == two, "the lists split capacities that are all the same");
        check(fast({-1, -1, -1, -1}, {1, 1}, {0, 0, 1, 1}) == two, "and stand in where none are published");
        check(fast({1024, 1009, 512, 512}, {}, {}) == two, "without the lists the capacities split at their midpoint");
        check(fast({1024, 1009, 1024, 1009}, {}, {}) == none, "and capacities within 10% are one class");
    }
    const CpuTopology all = detect_cpu_topology(false, CpuAffinity::All);
    check(!all.worker_cores.empty(), "at least one worker core is found");
    check(all.host_core == -1, "without skip_first no core is reserved");
    check(all.p_cores >= 1, "at least one performance core is counted");
    bool unique = true;
    for (size_t i = 0; i < all.worker_cores.size(); ++i)
        for (size_t j = i + 1; j < all.worker_cores.size(); ++j) unique &= all.worker_cores[i] != all.worker_cores[j];
    check(unique, "no core is listed twice");

    const CpuTopology skip = detect_cpu_topology(true, CpuAffinity::All);
    if (all.worker_cores.size() > 1) {
        check(skip.host_core == all.worker_cores.front(), "skip_first reserves the first core for the host");
        check(skip.worker_cores.size() + 1 == all.worker_cores.size(), "and takes it out of the workers");
    }
    for (CpuAffinity a : {CpuAffinity::Auto, CpuAffinity::PCores}) {
        const CpuTopology t = detect_cpu_topology(false, a);
        check(!t.worker_cores.empty(), "a hybrid-aware ordering still finds cores");
    }

#if defined(_WIN32)
    PROCESSOR_NUMBER target{};
    GetCurrentProcessorNumberEx(&target);
    const int cpu = target.Group * 64 + target.Number;
    std::promise<void> start;
    auto ready = start.get_future();
    int observed = -1;
    std::thread worker([&] {
        ready.wait();
        observed = current_cpu();
    });
    check(!pin_thread_to_cpus(worker, {}), "Windows rejects an empty processor set");
    check(!pin_thread_to_cpus(worker, {-1}), "Windows rejects a negative processor index");
    check(!pin_thread_to_cpus(worker, {cpu, cpu + 64}), "Windows rejects a set spanning processor groups");
    check(pin_thread_to_cpus(worker, {cpu}), "Windows pins a worker to the requested logical processor");
    GROUP_AFFINITY actual{};
    check(GetThreadGroupAffinity(worker.native_handle(), &actual) &&
              actual.Group == target.Group && actual.Mask == (KAFFINITY(1) << target.Number),
          "Windows reports the requested worker affinity");
    start.set_value();
    worker.join();
    check(observed == cpu, "the pinned worker runs on the requested logical processor");
#endif

#if defined(__linux__)
    {
        std::promise<void> start;
        auto ready = start.get_future();
        std::thread worker([&] { ready.wait(); });
        check(!pin_thread_to_cpus(worker, {}), "Linux rejects an empty CPU set");
        check(!pin_thread_to_cpus(worker, {-1}), "Linux rejects a negative CPU index");
        check(!pin_thread_to_cpus(worker, {CPU_SETSIZE}), "Linux rejects a CPU index at CPU_SETSIZE");
        check(!pin_thread_to_cpus(worker, {0, CPU_SETSIZE}), "Linux rejects a set containing an out-of-range CPU index");
        start.set_value();
        worker.join();
    }
    {
        const auto host_groups = cpu_l3_groups();
        const auto target = std::find_if(all.worker_cores.begin(), all.worker_cores.end(), [&](int cpu) {
            return std::any_of(host_groups.begin(), host_groups.end(), [cpu](const auto& group) {
                return std::binary_search(group.begin(), group.end(), cpu);
            });
        });
        if (target != all.worker_cores.end()) {
            std::promise<void> start;
            auto ready = start.get_future();
            std::vector<std::vector<int>> scoped, unscoped;
            std::thread worker([&] {
                ready.wait();
                scoped = cpu_l3_groups(true);
                unscoped = cpu_l3_groups();
            });
            const bool pinned = pin_thread_to_cpus(worker, {*target});
            start.set_value();
            worker.join();
            if (pinned) {
                check(scoped == std::vector<std::vector<int>>{{*target}}, "L3 worker groups respect inherited CPU affinity");
                check(unscoped == host_groups, "unrestricted L3 reporting still sees the host topology");
            } else {
                std::puts("cpu the OS refused worker pinning: the L3 affinity cases are skipped");
            }
        } else {
            std::puts("cpu no available CPU belongs to an L3 group: the L3 affinity cases are skipped");
        }
    }

    if (all.is_hybrid) {
        check(all.p_cores > 0 && all.e_cores + all.low_power_cores > 0, "a hybrid processor has cores of both classes");
        check(all.p_cores + all.e_cores + all.low_power_cores == (int) all.worker_cores.size(),
              "and the classes add up to its cores");
    }
    // An x86 kernel names a hybrid processor's classes in its hybrid PMUs' CPU lists, whatever cpu_capacity it
    // publishes: where this process may run on CPUs of both lists, the topology must say hybrid.
    {
        const auto listed = [](const char* path, const std::vector<int>& cpus) {
            std::FILE* f = std::fopen(path, "r");
            if (!f) return -1;
            int lo = 0, hi = 0, n = 0;
            for (;;) {
                const int got = std::fscanf(f, "%d-%d", &lo, &hi);
                if (got < 1) break;
                if (got == 1) hi = lo;
                for (int c : cpus) n += c >= lo && c <= hi;
                if (std::fgetc(f) != ',') break;
            }
            std::fclose(f);
            return n;
        };
        const int n_core = listed("/sys/devices/cpu_core/cpus", all.worker_cores);
        const int n_atom = listed("/sys/devices/cpu_atom/cpus", all.worker_cores);
        const int n_low = (std::max)(0, listed("/sys/devices/cpu_lowpower/cpus", all.worker_cores));
        if (n_core > 0 && n_atom > 0) {
            check(all.is_hybrid, "the kernel's hybrid CPU lists make the topology hybrid");
            check(all.p_cores == n_core, "the performance cores are the cpu_core list's");
            check(all.e_cores == n_atom, "the efficient cores are the cpu_atom list's");
            check(all.low_power_cores == n_low, "the low-power cores are the cpu_lowpower list's");
        } else {
            std::printf("cpu the kernel lists no hybrid classes here: the hybrid cases are skipped\n");
        }
    }
#endif

    return failures ? 1 : 0;
}
