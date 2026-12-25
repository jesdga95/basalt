#pragma once
// include/basalt/platform/sha256.hpp - SHA-256 (FIPS 180-4), streaming, host only.  The model container's section
// digests (model_format.hpp) are checked with it at load.
//
//     Sha256 h;
//     h.update(bytes, n);          // as many times as the read gives
//     uint8_t digest[32];
//     h.finish(digest);            // resets the state; the object is reusable

#include <cstddef>
#include <cstdint>

namespace basalt::platform {

class Sha256 {
public:
    Sha256() { reset(); }
    void reset();
    void update(const void* bytes, size_t n);
    /// The digest and a reset (the object hashes the next stream from scratch).
    void finish(uint8_t out[32]);

private:
    void block(const uint8_t* p);
    uint32_t state_[8];
    uint8_t buf_[64];
    uint64_t total_;   ///< bytes fed so far
    size_t fill_;
};

/// One-shot digest of `n` bytes.
void sha256(const void* bytes, size_t n, uint8_t out[32]);

}  // namespace basalt::platform
