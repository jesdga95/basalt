#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class PromptFeatures {
public:
    static constexpr int kDimensions = 56;
    static constexpr int kStaticDimensions = 48;

    bool open(const int32_t* prompt, size_t count, int32_t user_marker, int32_t assistant_marker,
              std::vector<int32_t> special_ids, std::string& err);
    bool valid() const { return valid_; }
    int prompt_tokens() const { return prompt_tokens_; }
    int turn_index() const { return turn_index_; }
    bool features(int64_t position, int32_t current, float* output) const;

private:
    bool valid_ = false;
    int prompt_tokens_ = 0, turn_index_ = 0;
    int32_t prompt_end_[2] = {-1, -1};
    std::vector<int32_t> special_ids_;
    std::array<float, kStaticDimensions> static_{};
};

}  // namespace basalt::core
