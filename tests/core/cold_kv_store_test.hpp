#pragma once

#include "core/cold_kv_store.hpp"

#include <stdexcept>

namespace cold_kv_test {

using basalt::hkv::ColdKvConfig;
using basalt::hkv::ColdKvStats;
using basalt::hkv::ColdKvStore;
using basalt::hkv::PageKey;
using basalt::hkv::TierPolicy;

using PosVec = std::vector<int32_t>;

constexpr uint32_t kPageTokens = 32;
constexpr uint32_t kMainRow = 528;
constexpr uint32_t kMtpRow = 1024;
constexpr uint64_t kMainLogical = static_cast<uint64_t>(kPageTokens) * kMainRow;  // 16,896
constexpr uint64_t kMtpLogical = static_cast<uint64_t>(kPageTokens) * kMtpRow;    // 32,768
constexpr uint32_t kLayers = 9;
constexpr uint32_t kPagesPerLayer = (1u << 19) / kPageTokens;  // 512K / 32 = 16,384
constexpr uint64_t kTotalLogical = 8ull * kMainLogical * kPagesPerLayer + kMtpLogical * kPagesPerLayer;  // 2,751,463,424

extern std::string g_test_path;
extern std::string g_bench_path;
extern uint64_t g_checks;

struct TestFailure : std::runtime_error {
    explicit TestFailure(const std::string& what) : std::runtime_error(what) {}
};

#define REQUIRE(cond)                                                                                   \
    do {                                                                                                \
        ++g_checks;                                                                                     \
        if (!(cond)) {                                                                                  \
            throw TestFailure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " FAILED: " #cond); \
        }                                                                                               \
    } while (0)

#define REQUIRE_OK(expr, errvar)                                                                                 \
    do {                                                                                                         \
        ++g_checks;                                                                                              \
        if (!(expr)) {                                                                                           \
            throw TestFailure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " FAILED: " #expr         \
                              " err=[" + std::string(errvar) + "]");                                               \
        }                                                                                                        \
    } while (0)

struct AlignedBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    explicit AlignedBuffer(std::size_t n) : ptr(basalt::hkv::cold_kv_alloc_aligned(n)), bytes(n) {
        if (ptr == nullptr) throw std::runtime_error("aligned allocation failed");
    }
    ~AlignedBuffer() { basalt::hkv::cold_kv_free_aligned(ptr); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    uint8_t* u8() { return static_cast<uint8_t*>(ptr); }
    const uint8_t* u8() const { return static_cast<const uint8_t*>(ptr); }
};

uint64_t align_up_u64(uint64_t v, uint64_t a);
uint64_t splitmix_once(uint64_t x);
void fill_row(uint8_t* dst, uint32_t layer, uint64_t token, uint32_t row_bytes);
void fill_page(std::vector<uint8_t>& out, uint32_t layer, uint64_t page_idx, uint32_t page_tokens, uint32_t row_bytes);
void fill_custom(std::vector<uint8_t>& out, std::size_t bytes, uint64_t seed);
std::vector<uint32_t> mistral_layers();
bool file_exists(const std::string& path);
PageKey key_of(uint64_t slot, uint64_t gen, uint32_t layer, uint64_t page_idx);
void verify_page(ColdKvStore& store, uint64_t slot, uint64_t gen, uint32_t layer, uint64_t page_idx,
                 uint32_t page_tokens, uint32_t row_bytes, const std::vector<uint8_t>& expected,
                 const char* line_tag);
void verify_positions(ColdKvStore& store, uint64_t slot, uint64_t gen, uint32_t layer,
                             const PosVec& positions, uint32_t row_bytes,const char* line_tag);

void test_share_cow_and_extent_reclaim();
void test_mistral_heterogeneous_layout();
void test_errors_and_short_read();
void run_benchmarks();

}  // namespace cold_kv_test
