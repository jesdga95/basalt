#pragma once

#include "model.hpp"
#include "basalt/model/memory_plan.hpp"

namespace basalt::models::minicpm5 {

// The tensor walk gives fixed costs. History, attention scratch and KV grow with context.
struct Sizing {
    uint64_t weights = 0, scratch = 0, pinned = sizeof(Staging);
    size_t split_floats = 0;
    int layers = 0, rows = 0;
    static int64_t history_width(int64_t ctx);
    size_t history_count(int64_t ctx) const { return size_t(rows) * history_width(ctx); }
    size_t partial_floats(int64_t ctx) const;
    void size_card(model::CardMemory& card, int64_t ctx, bool int8) const;
};

struct StartPlan {
    Sizing size;
    core::ExpertTierSpec spec;
    core::ExpertTier::Reserve reserve;
    uint64_t minimum = 0;
    bool unified = false;
    std::string refusal(int64_t ctx, bool int8, uint64_t free) const;
};

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out);

}  // namespace basalt::models::minicpm5
