#pragma once

#include "basalt/core/expert_execution.hpp"
#include "basalt/core/expert_tier.hpp"

namespace basalt::core {

/// One bounded window's host writers. The model owns GPU dispatch, row pointers and its ordered reduction.
class LocalExpertExecution final : public ExpertExecutionBackend {
public:
    LocalExpertExecution(ExpertTier& tier, PeerExperts* peer, cudaStream_t main, int layer, const float* x,
                         ExpertTier::Lookup& lookup, const ExpertTier::Use* uses, float* rows)
        : tier_(tier), peer_(peer), main_(main), layer_(layer), x_(x), lookup_(lookup), uses_(uses), rows_(rows) {}
    LocalExpertExecution(const LocalExpertExecution&) = delete;
    LocalExpertExecution& operator=(const LocalExpertExecution&) = delete;

    bool arm_peer(const kernels::NativeExpertLayout& layout, const float* x, int tokens, int picks, int groups,
                   std::string& err);
    bool lookup(const int32_t* ids, int count, std::string& err);
    void start_cpu();
    void reading(bool value) { reading_ = value; }
    void join_word(uint32_t* word, uint32_t value) { join_.word = word; join_.value = value; join_.armed = true; }
    bool drain(bool cancel, std::string& err) override;

private:
    void failed(const std::string& err);
    ExpertTier& tier_;
    PeerExperts* peer_;
    cudaStream_t main_;
    int layer_;
    const float* x_;
    ExpertTier::Lookup& lookup_;
    const ExpertTier::Use* uses_;
    float* rows_;
    JoinWord join_;
    bool peer_attempted_ = false, lookup_attempted_ = false, cpu_ = false, reading_ = false;
    bool joined_ = false, quiesced_ = false;
    std::string failure_;
};

}  // namespace basalt::core
