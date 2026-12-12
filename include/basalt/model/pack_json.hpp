// basalt/model/pack_json.hpp - readers that turn a pack meta JSON array into a vector (a missing or non-array node reads
// as empty).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <vector>

namespace basalt::model::pack_json {

inline std::vector<double> numbers(const core::Json* j) {
    std::vector<double> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(x.num());
    return v;
}

inline std::vector<uint64_t> unsigneds(const core::Json* j) {
    std::vector<uint64_t> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(x.u64());
    return v;
}

inline std::vector<bool> bools(const core::Json* j) {
    std::vector<bool> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(x.is_number() ? x.num() != 0 : x.b);
    return v;
}

inline std::vector<int> ints(const core::Json* j) {
    std::vector<int> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back((int) x.num());
    return v;
}

}  // namespace basalt::model::pack_json
