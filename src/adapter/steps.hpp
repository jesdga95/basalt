// src/adapter/steps.hpp - what the readers hand to the merge: each factor pair's place and where its bytes stand in the file.
#pragma once

#include "basalt/adapter/adapter.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace basalt::adapter::detail {

inline constexpr uint64_t kMaxHeader = 32ull << 20;    // bytes of a file's header read into memory
inline constexpr uint64_t kMaxTensors = 1u << 16;

inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
/// A name out of a file, as an error line may show it: short, and no control character or non-ASCII byte.
std::string shown(const std::string& name);

inline uint64_t size_of(Num t) { return t == Num::F32 ? 4 : 2; }
inline constexpr uint64_t kSlabAlign = 256;
inline constexpr uint64_t slab_aligned(uint64_t n) { return (n + kSlabAlign - 1) & ~(kSlabAlign - 1); }

/// One factor in the file: value (expert e, rank r, column j) is element e se + r sr + j sj of `count` at `offset`.
struct Mat {
    uint64_t offset = 0, count = 0;
    Num type = Num::F32;
    bool q8 = false;                  ///< Q8_0 blocks (32 values: an F16 scale, then their int8), widened to F32 as it is read
    uint64_t se = 0, sr = 0, sj = 0;
    uint64_t bytes() const { return q8 ? count / 32 * 34 : count * size_of(type); }
};

struct Step {
    int place = 0;
    const Source* source = nullptr;   ///< null: the place's own rows, in its order
    int rank = 0;
    float scale = 1.0f;
    Mat a, b;
    enum class Kind { LowRank, Project, Add } kind = Kind::LowRank;   ///< Project, Add: `a` is the direction
};

/// An open file, closed with the object.
struct Reader {
    explicit Reader(const std::string& path);
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    void bytes(void* dst, uint64_t n, uint64_t off) const;   ///< throws past the end
    int fd = -1;
    uint64_t size = 0;
};

using Names = std::multimap<std::string, std::pair<int, const Source*>>;

/// Steps of one module or tensor name for every place it feeds: checks widths and that the places take all of its rows.
/// `out_rows`: the file tensor's outputs; `made`: a step with rank, scale and factors set.
void add_steps(std::vector<Step>& steps, const Places& places, const Names& names, const std::string& name, int64_t in,
               int64_t out_rows, int64_t experts, const Step& made);

/// `no_alpha`: a LoRA whose file gives no alpha, so its factors run at the user's scale alone.
std::vector<Step> gguf_steps(const Reader& f, const File& file, const Places& places, bool& no_alpha);
std::vector<Step> peft_steps(const Reader& tensors, const Reader& config, const Places& places);

}  // namespace basalt::adapter::detail
