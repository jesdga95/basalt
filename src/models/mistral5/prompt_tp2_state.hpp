#pragma once

#include "prompt_tp2_helpers.hpp"

namespace basalt::models::mistral5 {

struct TpPrompt {
    tp_pf::TpRankPf rk[2];
    int32_t* io_h = nullptr;    // portable pinned [2 * kMaxChunk + kMaxPass * 2 * verify_rows]
    int32_t* mtp_io_h = nullptr;
    std::vector<int> pass_rows;
    uint64_t ex_gen = 0;        // TpExpertStore placement generation matching up_ptrs/dn_ptrs/pf_mask
    bool fp8_ag = false;        // P2P: the residual's all-gathers in FP8 (the host link: BF16)
    bool sp_layout = false;     // this arena holds own-row streams + SP planes (FP8-wire P2P prompts)
    bool warmed = false;        // the sliced / SP exchange kernels are loaded (warm_tp_exchange)
    bool hold[2] = {false, false};
    std::atomic<uint64_t> idx_met[2] = {};   // each rank's count of reached indexer rendezvous (sp_idx_share)
};

}  // namespace basalt::models::mistral5
