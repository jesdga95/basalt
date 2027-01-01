// include/basalt/core/expert_tier_lab.hpp - lab: the small records the expert tier (expert_tier.hpp) keeps beside its lookups: reads ahead and wishes.
#pragma once

#include "basalt/core/lab_queue_reads.hpp"

#include <cstdint>

namespace basalt::core {

/// One read behind the decode or ahead of a layer; the expert gets its place when it landed.
struct LabLater {
    LabQueueReads::Job job;
    int layer = -1, expert = -1;
    int32_t slot = -1;
    bool by_map = false;   ///< a learned map named it (LAB_FORESEE)
};

/// LAB_HOT: an expert the routing wanted and the lossy rule left out.
struct LabWish {
    int layer = -1, expert = -1;
};

}  // namespace basalt::core
