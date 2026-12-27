// src/models/mistral5/image_group.hpp - admission for sharing one expert pass across adjacent pictures.
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <limits>

namespace basalt::models::mistral5 {

struct ImageGroupPlan {
    int rows_each = 0;
    int rows_total = 0;
};

inline bool image_group_plan(const model::PrefillImageSpan* images, int count, int min_rows, bool single_slot,
                             bool tensor, bool external_loan, bool base_adapter, ImageGroupPlan& plan) {
    plan = {};
    if (!images || count < 2 || count > 3 || !single_slot || tensor || external_loan || !base_adapter) return false;
    const model::PrefillImageSpan& first = images[0];
    if (!first.rows || first.pos < 0 || first.n_rows <= min_rows || first.n_rows > 8192) return false;
    if (first.pos > std::numeric_limits<int64_t>::max() - count * first.n_rows) return false;
    int64_t end = first.pos;
    for (int i = 0; i < count; ++i) {
        const model::PrefillImageSpan& image = images[i];
        if (!image.rows || image.pos != end || !first.same_shape(image)) return false;
        end += image.n_rows;
    }
    plan = {first.n_rows, count * first.n_rows};
    return true;
}

}  // namespace basalt::models::mistral5
