// include/basalt/model/loop/adapter.hpp - a looped adapter's device tables, owned: the model that loads one keeps it
// for as long as it runs, and its destructor frees the tables on their card.  See schedule.hpp and checkpoint.hpp.
#pragma once

#include "basalt/model/loop/checkpoint.hpp"
#include "basalt/model/loop/kernels.hpp"
#include "basalt/model/loop/schedule.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model::loop {

class Adapter {
public:
    Adapter() = default;
    ~Adapter();
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;

    /// The checkpoint's tables onto the current device (nothing for one pass, which runs the base path).
    bool upload(const Checkpoint& ck, std::string& err);

    const Config& config() const { return cfg_; }
    bool on() const { return cfg_.on(); }
    /// The visit's workspace entry, mixer or LoRA pair of `target`; null when it has none.
    const kernels::LoopEntry* entry(const Visit& v) const;
    const kernels::LoopMixer* mixer(const Visit& v) const;
    const kernels::LoopLora* lora(const Visit& v, int target) const;
    /// The widest rank of the tables: the row drivers' tmp per row.
    int max_rank() const { return max_rank_; }
    uint64_t bytes() const { return bytes_; }

private:
    void release();

    Config cfg_;
    std::vector<kernels::LoopEntry> entry_;               ///< [pass - 1]
    std::vector<kernels::LoopMixer> mixer_;               ///< [Visit::mixer], a null `a` where none
    std::vector<std::vector<kernels::LoopLora>> lora_;    ///< [Visit::lora][target]
    void* arena_ = nullptr;
    int device_ = -1;
    uint64_t bytes_ = 0;
    int max_rank_ = 0;
};

}  // namespace basalt::model::loop
