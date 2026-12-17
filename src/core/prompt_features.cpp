#include "basalt/core/prompt_features.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace basalt::core {
namespace {

uint64_t mix64(uint64_t value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ull;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

void hash_ids(const int32_t* ids, size_t count, int dimensions, uint64_t salt, float* output) {
    double sums[64] = {};
    for (size_t i = 0; i < count; ++i) {
        const uint64_t hashed = mix64((uint64_t) ids[i] + salt);
        sums[hashed % (uint64_t) dimensions] += (hashed & 1) ? 1.0 : -1.0;
    }
    const double scale = count ? 1.0 / std::sqrt((double) count) : 0.0;
    for (int i = 0; i < dimensions; ++i) output[i] = (float) (sums[i] * scale);
}

}  // namespace

bool PromptFeatures::open(const int32_t* prompt, size_t count, int32_t user_marker, int32_t assistant_marker,
                          std::vector<int32_t> special_ids, std::string& err) {
    valid_ = false;
    prompt_tokens_ = turn_index_ = 0;
    static_.fill(0);
    special_ids_.clear();
    if (prompt == nullptr || count == 0 || count > (size_t) std::numeric_limits<int>::max()) {
        err = "prompt features: empty or oversized prompt";
        return false;
    }
    size_t user = count, assistant = count;
    int turns = 0;
    for (size_t i = 0; i < count; ++i) {
        if (prompt[i] < 0) {
            err = "prompt features: negative token id";
            return false;
        }
        if (prompt[i] == user_marker) {
            user = i;
            ++turns;
        }
    }
    if (user == count) {
        err = "prompt features: no current-user marker";
        return false;
    }
    for (size_t i = user + 1; i < count; ++i)
        if (prompt[i] == assistant_marker) {
            assistant = i;
            break;
        }
    if (assistant == count) {
        err = "prompt features: no assistant marker after the current user";
        return false;
    }
    std::sort(special_ids.begin(), special_ids.end());
    special_ids.erase(std::unique(special_ids.begin(), special_ids.end()), special_ids.end());
    if (std::binary_search(special_ids.begin(), special_ids.end(), user_marker) == false ||
        std::binary_search(special_ids.begin(), special_ids.end(), assistant_marker) == false) {
        err = "prompt features: role markers must be special tokens";
        return false;
    }
    prompt_tokens_ = (int) count;
    turn_index_ = std::max(turns - 1, 0);
    prompt_end_[0] = count > 1 ? prompt[count - 2] : -1;
    prompt_end_[1] = prompt[count - 1];
    special_ids_ = std::move(special_ids);
    hash_ids(prompt, count, 16, 0x50524f4d5054ull, static_.data());
    hash_ids(prompt + user + 1, assistant - user - 1, 16, 0x55534552ull, static_.data() + 16);
    const size_t tail = std::min<size_t>(count, 8);
    hash_ids(prompt + count - tail, tail, 8, 0x5441494cull, static_.data() + 32);
    static_[40] = 0;
    static_[41] = 0;
    static_[42] = 0;
    static_[43] = 0;
    static_[44] = 0;
    static_[45] = 0;
    static_[46] = 0;
    static_[47] = 0;
    valid_ = true;
    return true;
}

bool PromptFeatures::features(int64_t position, int32_t current, float* output) const {
    if (!valid_ || output == nullptr || current < 0 || position < 0 || position >= prompt_tokens_ + 10000000ll)
        return false;
    std::copy(static_.begin(), static_.end(), output);
    hash_ids(&current, 1, 8, 0x43555252454e54ull, output + 40);
    const bool prompt_end = current == prompt_end_[0] || current == prompt_end_[1];
    const bool special = prompt_end || std::binary_search(special_ids_.begin(), special_ids_.end(), current);
    output[48] = (float) (std::log1p((double) prompt_tokens_) / 12);
    output[49] = (float) (std::log1p((double) turn_index_) / 3);
    output[50] = turn_index_ == 0 ? 1.0f : 0.0f;
    output[51] = special ? 1.0f : 0.0f;
    output[52] = position == prompt_tokens_ - 1 ? 1.0f : 0.0f;
    output[53] = (float) (std::min((double) position / std::max(prompt_tokens_, 1), 8.0) / 8);
    output[54] = prompt_end ? 1.0f : 0.0f;
    output[55] = 1.0f;
    return true;
}

}  // namespace basalt::core
