// include/basalt/core/conversation_hash.hpp - the token-prefix hash every content-addressed conversation key comes from.
//
// Declared here and not in src/core/conversation_store_format.hpp because the serve layer builds keys too (the block
// index behind --kv-block-index-mib) and that header is on no target's include path: `tiers` exports `include/` only
// (cmake/core_libs.cmake, target_include_directories(tiers PUBLIC ...)), and the translation units that include it
// live in src/core themselves. The definitions stay in src/core/conversation_store_format.cpp, as
// conversation_store_hash_file's (src/core/conversation_store.cpp) do.
//
// key_of folds the token ids, the pictures that start below the extent and the adapter the prompt was read under
// (adapter_seed), and nothing else.
// It carries no model identity and no layer range: two processes that disagree about either collide on one key. The
// disk store carries its identity in the file name (conversation_store_format.hpp, the file-name builder) and checks
// it on read (conversation_store.cpp, the read-side identity compare); a per-process index does not need it, and must
// add it before it is shared across processes.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {
namespace conversation_store_format {

// Streaming XXH64 hasher matching conversation_store_hash() at every byte boundary.
// digest() is non-destructive, so repeated update() + digest() hashes growing prefixes in linear time.
class Xxh64Stream {
public:
    explicit Xxh64Stream(uint64_t seed) noexcept { reset(seed); }

    void reset(uint64_t seed) noexcept;
    void update(const void* data, size_t n) noexcept;
    uint64_t digest() const noexcept;

private:
    uint64_t total_len_ = 0;
    uint64_t seed_ = 0;
    uint64_t v1_ = 0;
    uint64_t v2_ = 0;
    uint64_t v3_ = 0;
    uint64_t v4_ = 0;
    uint8_t buf_[32]{};
    uint32_t buf_len_ = 0;
};

uint64_t key_from_ids_hash(uint64_t ids_hash, size_t n, const std::vector<ConversationImageKey>& imgs);

// What the hash of a key's tokens starts from: 1 for the base model, else the adapter's id hashed.
uint64_t adapter_seed(uint64_t adapter);
uint64_t key_of(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, uint64_t adapter);

uint64_t key_of(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, uint64_t adapter);

}  // namespace conversation_store_format
}  // namespace basalt::core