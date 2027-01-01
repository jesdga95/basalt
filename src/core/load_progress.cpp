// src/core/load_progress.cpp - the load's progress lines (load_progress.hpp).
#include "basalt/core/load_progress.hpp"

namespace basalt::core {

void LoadProgress::announce_total(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(weights_mu());
    W& w = weights();
    w.total = bytes;
    w.placed = 0;
    w.done = 0;
    w.last_done = ~0ull;
    w.last = Clock::now();
    w.miscounted = false;
    w.into.clear();
    w.shares.clear();
    w.announced = true;
    basalt::log::info("basalt load", "total %llu", (unsigned long long) w.total);
    print_weights_locked();
}

void LoadProgress::shares(const std::vector<std::pair<std::string, uint64_t>>& parts) {
    std::lock_guard<std::mutex> lk(weights_mu());
    W& w = weights();
    if (!w.announced) return;
    w.shares.clear();
    for (const auto& [target, bytes] : parts) {
        w.shares.push_back(Share{target, bytes, 0, bytes == 0});
        print_share_locked(w.shares.back());
    }
}

void LoadProgress::placed(uint64_t bytes, int share) {
    std::lock_guard<std::mutex> lk(weights_mu());
    W& w = weights();
    if (!w.announced) return;
    w.placed += bytes;
    if (w.placed > w.total) miscount_locked("more than");
    w.done = w.placed < w.total ? w.placed : w.total;
    if (share >= 0 && share < (int) w.shares.size()) {
        Share& s = w.shares[(size_t) share];
        s.done = s.done + bytes < s.total ? s.done + bytes : s.total;
        if (s.done == s.total && !s.finished) {
            s.finished = true;
            print_share_locked(s);
        }
    }
    if (due(w.done, w.last_done, w.total, w.last)) {
        print_weights_locked();
        for (Share& s : w.shares)   // the stage the bar is labelled with: its own part so far
            if (s.target == w.into && !s.finished) print_share_locked(s);
    }
}

void LoadProgress::stages(const std::vector<std::string>& targets) {
    std::lock_guard<std::mutex> lk(weights_mu());
    if (!weights().announced || targets.empty()) return;
    std::string line;
    for (const std::string& t : targets) line += (line.empty() ? "" : ", ") + t;
    basalt::log::info("basalt load", "stages %s", line.c_str());
}

void LoadProgress::into(const std::string& target) {
    std::lock_guard<std::mutex> lk(weights_mu());
    W& w = weights();
    if (!w.announced || w.into == target) return;
    w.into = target;
    basalt::log::info("basalt load", "into %s", target.c_str());
}

void LoadProgress::complete() {
    std::lock_guard<std::mutex> lk(weights_mu());
    W& w = weights();
    if (w.placed < w.total) miscount_locked("less than");
    w.done = w.total;
    for (Share& s : w.shares)   // a miscounted start ends its parts as announced, as it ends the total
        if (!s.finished) {
            s.finished = true;
            s.done = s.total;
            print_share_locked(s);
        }
    print_weights_locked();
}

void LoadProgress::kv(const std::string& target, uint64_t bytes, int64_t tokens, const char* kind) {
    std::lock_guard<std::mutex> lk(weights_mu());
    basalt::log::info("basalt load", "kv %s%s%s %llu %lld", kind, kind[0] ? " " : "", target.c_str(),
                 (unsigned long long) bytes, (long long) tokens);
}

bool LoadProgress::due(uint64_t done, uint64_t last_done, uint64_t total, Clock::time_point last) {
    if (done == last_done) return false;
    const bool by_size = total > 0 && last_done != ~0ull && (done - last_done) * 100 >= total;
    const bool by_time = std::chrono::duration<double, std::milli>(Clock::now() - last).count() >= 250.0;
    return last_done == ~0ull || by_size || by_time;
}

void LoadProgress::miscount_locked(const char* how) {
    W& w = weights();
    if (w.miscounted) return;
    w.miscounted = true;
    basalt::log::warn("basalt load", "placed %s the announced total (%llu of %llu bytes so far)", how,
                      (unsigned long long) w.placed, (unsigned long long) w.total);
    assert(!"the start placed other bytes than it announced");
}

void LoadProgress::print_share_locked(const Share& s) {
    basalt::log::info("basalt load", "share %s %llu %llu", s.target.c_str(), (unsigned long long) s.done,
                      (unsigned long long) s.total);
}

void LoadProgress::print_weights_locked() {
    W& w = weights();
    basalt::log::info("basalt load", "weights %llu %llu", (unsigned long long) w.done, (unsigned long long) w.total);
    w.last_done = w.done;
    w.last = Clock::now();
}

}  // namespace basalt::core
