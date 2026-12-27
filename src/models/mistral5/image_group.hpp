// src/models/mistral5/image_group.hpp - admission for sharing one expert pass across pictures and one intervening text span.
#pragma once

#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::models::mistral5 {

struct ImageGroupPlan {
    int rows_each = 0;
    int rows_total = 0;
    int streams = 0;
    int images = 0;
};

inline bool image_group_plan(const model::PrefillImageSpan* images, int count, int min_rows, bool single_slot,
                             bool tensor, bool external_loan, bool base_adapter, ImageGroupPlan& plan,
                             const model::PrefillTextSpan* text = nullptr) {
    plan = {};
    if (!images || count < 2 || count > 3 || !single_slot || tensor || external_loan || !base_adapter ||
        (text && count != 2)) return false;
    const model::PrefillImageSpan& first = images[0];
    if (!first.rows || first.pos < 0 || first.n_rows <= min_rows || first.n_rows > 8192) return false;
    int64_t end = first.pos;
    for (int i = 0; i < count; ++i) {
        const model::PrefillImageSpan& image = images[i];
        if (!image.rows || !first.same_shape(image)) return false;
        if (text && i == 1) {
            if (!text->tokens || text->pos != end || text->n_tokens <= min_rows || text->n_tokens > 8192 ||
                end > std::numeric_limits<int64_t>::max() - text->n_tokens)
                return false;
            end += text->n_tokens;
        }
        if (image.pos != end) return false;
        if (end > std::numeric_limits<int64_t>::max() - image.n_rows) return false;
        end += image.n_rows;
    }
    const int first_bucket = (first.n_rows + 511) / 512;
    if (text && (text->n_tokens + 511) / 512 != first_bucket) return false;
    const int images_fed = text && text->stop_before_next_image ? 1 : count;
    plan = {std::max(first.n_rows, text ? text->n_tokens : 0),
            images_fed * first.n_rows + (text ? text->n_tokens : 0), images_fed + (text ? 1 : 0), images_fed};
    return true;
}

}  // namespace basalt::models::mistral5
