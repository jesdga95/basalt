// The RAM planes of one layer are private when its last read completes.
// Only the startup plan owns this object. All callbacks join before finish.
#pragma once
#include "async.hpp"
#include <mutex>

namespace basalt::kernels::cpu::sectors {
class Landing {
    std::mutex gate_;
    std::vector<Placement> layer_;
    std::vector<uint8_t> done_;
    bool interrupted_ = false;

public:
    Placement all;
    explicit Landing(size_t layers) : layer_(layers), done_(layers, 0) {}

    void add(int layer, uint8_t* p) {
        layer_[(size_t) layer].host.push_back(p);
        all.host.push_back(p);
    }

    void landed(ExpertPool& pool, int l) {
        if ((size_t) l >= layer_.size()) return;   // ordinary draft layer
        // The pool has one idle queue. Never let two completions change its context concurrently.
        const std::lock_guard<std::mutex> lock(gate_);
        auto& work = layer_[(size_t) l];
        if (interrupted_ || done_[(size_t) l] || work.host.empty()) {
            interrupted_ = true;
            return;
        }
        pool.idle_start(Placement::run, &work, (int) work.host.size());
        if (!pool.idle_finish(&work)) interrupted_ = true;
        done_[(size_t) l] = 1;
    }

    enum class Result { Packed, Canonical, Failed };
    template<class Device>
    Result finish(ExpertPool& pool, Device transform) {
        if (interrupted_) return Result::Failed;
        bool valid = true;
        for (size_t i = 0; i < layer_.size(); ++i) {
            if (!done_[i]) return Result::Failed;
            if (layer_[i].rejected.load(std::memory_order_relaxed)) valid = false;
        }
        // Only homes exist at this point. Extension copies are seeded later from
        // the final representation. Never transform replicas a second time.
        if (valid) {
            if (!transform(all.device.data(), (int) all.device.size(), false, valid)) return Result::Failed;
            if (valid) return Result::Packed;
            bool restored = true;
            if (!transform(all.device.data(), (int) all.device.size(), true, restored) || !restored)
                return Result::Failed;
        }
        // arrange always finishes its full tile even on an outlying exponent.
        all.inverse = true;
        pool.idle_start(Placement::run, &all, (int) all.host.size());
        return pool.idle_finish(&all) ? Result::Canonical : Result::Failed;
    }
};
} // namespace basalt::kernels::cpu::sectors
