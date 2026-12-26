// ExpertPool worker affinity and cache-local warming.
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/pool_balance.hpp"
#include "basalt/log.hpp"

namespace basalt::kernels::cpu {

bool ExpertPool::split_by_groups(const std::vector<std::vector<int>>& groups) {
    const int G = (int) groups.size();
    if (G < 2 || G > kMaxGroups || n_ < G) return false;
    int max_cpu = 0;
    for (const auto& g : groups) {
        if (g.empty()) return false;
        for (int c : g) max_cpu = (std::max)(max_cpu, c);
    }
    std::vector<int> cg((size_t) max_cpu + 1, -1);
    for (int g = 0; g < G; ++g)
        for (int c : groups[(size_t) g]) cg[(size_t) c] = g;
    idle_stop();
    wait_parked("before pinning the workers to their groups");
    std::vector<int> wg((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        wg[(size_t) i] = i % G;
        if (!basalt::platform::pin_thread_to_cpus(threads_[(size_t) i], groups[(size_t) (i % G)])) {
            basalt::log::warn("basalt", "expert pool: cannot pin worker %d to its L3 group", i);
            return false;
        }
    }
    cpu_group_ = std::move(cg);
    worker_group_ = std::move(wg);
    n_groups_ = G;
    return true;
}

bool ExpertPool::split_for_driver(std::thread& driver) {
    if (topo_.is_hybrid || n_groups_ != 0 || topo_.host_core < 0) return false;
    const auto caches = platform::cpu_l3_groups(true);
    if (caches.size() > kMaxGroups) return false;
    const auto groups = plan_l3_driver_groups(n_, topo_.host_core, caches, topo_.worker_cores);
    if (groups.empty()) return false;
    if (split_by_groups(groups) && platform::pin_thread_to_cpus(driver, {topo_.host_core})) {
        if (cpu_group_.size() <= (size_t) topo_.host_core) cpu_group_.resize((size_t) topo_.host_core + 1, -1);
        cpu_group_[(size_t) topo_.host_core] = n_groups_ - 1;
        return true;
    }

    // A failed pin can leave a prefix of the pool on its new masks.
    n_groups_ = 0;
    cpu_group_.clear();
    worker_group_.clear();
    auto allowed = topo_.worker_cores;
    allowed.push_back(topo_.host_core);
    const auto plan = plan_l3_worker_groups(n_, platform::current_cpu(), caches, allowed);
    for (size_t i = 0; i < plan.size(); ++i)
        (void) platform::pin_thread_to_cpus(threads_[i], plan[i]);
    return false;
}

int ExpertPool::group_here() const {
    const int c = basalt::platform::current_cpu();
    return c >= 0 && c < (int) cpu_group_.size() && cpu_group_[(size_t) c] >= 0 ? cpu_group_[(size_t) c] : 0;
}

void ExpertPool::warm_clear() {
    idle_stop();
    for (int g = 0; g < n_groups_; ++g) {
        warm_[g].clear();
        warm_next_[g].store(0, std::memory_order_relaxed);
    }
}

void ExpertPool::warm_expert(const NativeFmt& f, const uint8_t* blob) {
    constexpr uint64_t kChunk = 64u << 10;   // a worker's claim
    const auto add = [&](int g, const uint8_t* p, uint64_t n) {
        for (uint64_t o = 0; o < n; o += kChunk) warm_[g].push_back({p + o, (uint32_t) (std::min)(kChunk, n - o)});
    };
    for (int g = 0; g < n_groups_; ++g) {
        int flo = 0, fhi = 0, dlo = 0, dhi = 0;
        group_rows(g, n_groups_, (int) f.n_ff, flo, fhi);
        group_rows(g, n_groups_, (int) f.n_embd, dlo, dhi);
        if (f.relu2_cap <= 0.f) add(g, blob + (size_t) flo * f.gu_row, (uint64_t) (fhi - flo) * f.gu_row);   // gateless: no gate rows
        add(g, blob + f.up_off + (size_t) flo * f.up_row, (uint64_t) (fhi - flo) * f.up_row);
        add(g, blob + f.down_off + (size_t) dlo * f.d_row, (uint64_t) (dhi - dlo) * f.d_row);
    }
}

void ExpertPool::warm_start() {
    if (n_groups_ > 0) idle_start(&ExpertPool::warm_work, this);
}

// A parked worker's warm work: its group's spans, a claim at a time, one load a cache line, until they run out or the
// pool stops the work (checked every 4 KiB).
void ExpertPool::warm_work(void* ctx, int, int, const std::atomic<bool>& stop) {
    ExpertPool& pool = *(ExpertPool*) ctx;
    const int g = pool.group_here();
    const std::vector<WarmSpan>& sp = pool.warm_[g];
    uint64_t acc = 0;
    for (;;) {
        const int i = pool.warm_next_[g].fetch_add(1, std::memory_order_relaxed);
        if (i >= (int) sp.size()) break;
        const uint8_t* p = sp[(size_t) i].p;
        const uint32_t n = sp[(size_t) i].n;
        for (uint32_t o = 0; o < n; o += 4096) {
            if (stop.load(std::memory_order_relaxed)) {
                pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
                return;
            }
            const uint32_t end = (std::min)(n, o + 4096);
            for (uint32_t q = o; q < end; q += 64) acc += *(const volatile uint8_t*) (p + q);
        }
    }
    pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
}

}  // namespace basalt::kernels::cpu
