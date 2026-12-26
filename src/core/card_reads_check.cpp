// src/core/card_reads_check.cpp - see card_reads_check.hpp. Pure checks, shared by CardReads and its host tests.
#include "card_reads_check.hpp"

namespace basalt::core {

bool card_reads_check(const CardReads::Blob* blobs, int n, uint64_t region_bytes, uint64_t pack_bytes, std::string* err) {
    auto bad = [&](const char* why) {
        if (err) *err = why;
        return false;
    };
    if (n < 0 || n > CardReads::kMost) return bad("a batch has 0 to kMost blobs");
    if (n > 0 && !blobs) return bad("a non-empty batch needs blobs");
    if (n > 0 && (region_bytes == 0 || pack_bytes == 0)) return bad("a batch needs an open region and pack");
    for (int i = 0; i < n; ++i) {
        const CardReads::Blob& b = blobs[i];
        if (b.bytes == 0) return bad("a blob has no bytes to read");
        if (b.off % 512 != 0 || b.bytes % 512 != 0) return bad("a blob's pack offset or length is not sector aligned");
        if (b.at % 512 != 0) return bad("a blob's region offset is not sector aligned");
        if (b.off > pack_bytes || b.bytes > pack_bytes - b.off) return bad("a blob runs past the end of the pack");
        if (b.at > region_bytes || b.bytes > region_bytes - b.at) return bad("a blob runs past the end of the region");
    }
    return true;
}

}  // namespace basalt::core
