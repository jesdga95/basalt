// tests/core/card_reads_check_test.cpp - the batch rules shared by both CardReads backends: count, alignment, range and overflow.
#include "card_reads_check.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {

int failures = 0;
#define CHECK(c)                                                           \
    do {                                                                   \
        if (!(c)) {                                                        \
            ++failures;                                                    \
            std::printf("FAILED line %d: %s\n", __LINE__, #c);             \
        }                                                                  \
    } while (0)

using Blob = CardReads::Blob;

bool accepts(const Blob* blobs, int n, uint64_t region, uint64_t pack) {
    std::string err = "unchanged";
    const bool ok = card_reads_check(blobs, n, region, pack, &err);
    CHECK(ok);
    CHECK(err == "unchanged");
    CHECK(card_reads_check(blobs, n, region, pack, nullptr));
    return ok;
}

bool rejects(const Blob* blobs, int n, uint64_t region, uint64_t pack) {
    std::string err;
    const bool ok = card_reads_check(blobs, n, region, pack, &err);
    CHECK(!ok);
    CHECK(!err.empty());
    // no error pointer must still report the failure without touching memory
    CHECK(!card_reads_check(blobs, n, region, pack, nullptr));
    return !ok;
}

void test_counts_and_open_sizes() {
    accepts(nullptr, 0, 0, 0);
    accepts(nullptr, 0, 1024, 1024);
    {
        const Blob b = {0, 512, 0};
        accepts(&b, 0, 0, 0);
        rejects(nullptr, 1, 1024, 1024);
        rejects(&b, -1, 1024, 1024);
        rejects(&b, 1, 0, 1024);
        rejects(&b, 1, 1024, 0);
        accepts(&b, 1, 512, 512);
    }
    {
        std::vector<Blob> many(CardReads::kMost, Blob{0, 512, 0});
        accepts(many.data(), CardReads::kMost, 512, 512);
        many.push_back(Blob{0, 512, 0});
        rejects(many.data(), CardReads::kMost + 1, 512, 512);
    }
    rejects(nullptr, -1, 1024, 1024);
    rejects(nullptr, CardReads::kMost + 1, 1024, 1024);
}

void test_blob_rejections() {
    auto bad = [](Blob b, uint64_t region, uint64_t pack) {
        return rejects(&b, 1, region, pack);
    };
    bad({0, 0, 0}, 1024, 1024);
    bad({1, 512, 0}, 1024, 1024);      // pack offset off a sector
    bad({0, 100, 0}, 1024, 1024);      // length off a sector
    bad({0, 512, 1}, 1024, 1024);      // region offset off a sector
    bad({1024, 512, 0}, 1024, 1024);   // pack offset at the pack's end
    bad({1024, 512, 1024}, 1024, 1024); // both offsets at their region's end
    bad({512, 1024, 0}, 1024, 1024);   // the read runs past the pack
    bad({0, 1024, 0}, 512, 1024);      // the read runs past the region
    bad({0, 512, 1024}, 1024, 1024);   // region offset at the region's end
    bad({0, 512, 513}, 1024, 1024);
}

void test_boundaries_and_overflow() {
    auto acc = [](Blob b, uint64_t region, uint64_t pack) { return accepts(&b, 1, region, pack); };
    auto rej = [](Blob b, uint64_t region, uint64_t pack) { return rejects(&b, 1, region, pack); };
    acc({512, 512, 0}, 1024, 1024);            // exact end of the pack
    acc({512, 512, 512}, 1024, 1024);          // exact ends of both regions
    acc({0, 1024, 0}, 1024, 1024);             // both reads at 0 and full length
    {
        const uint64_t off = UINT64_MAX - 1023;  // sector aligned; a 512-byte read still ends in range
        CHECK(off % 512 == 0);
        acc({off, 512, off}, UINT64_MAX, UINT64_MAX);
    }
    {
        const uint64_t off = UINT64_MAX - 511;   // sector aligned; the last 512-byte read crosses the end
        CHECK(off % 512 == 0);
        rej({off, 512, off}, UINT64_MAX, UINT64_MAX);
    }
    {
        // the pack bound fails while the region bound would pass
        const uint64_t off = UINT64_MAX - 511;
        CHECK(rej({off, 512, 0}, 1024, UINT64_MAX));
    }
    {
        // and the other way around
        const uint64_t at = UINT64_MAX - 511;
        CHECK(rej({0, 512, at}, UINT64_MAX, 1024));
    }
    {
        // a range whose arithmetic would wrap if it were added first
        const uint64_t off = UINT64_MAX - 511;
        CHECK(rej({off, 1024, 0}, 2048, UINT64_MAX));
        CHECK(rej({0, 1024, off}, UINT64_MAX, 2048));
    }
}

void test_batch_order() {
    const Blob good[2] = {{0, 512, 0}, {512, 512, 512}};
    accepts(good, 2, 1024, 1024);
    const Blob bad[2] = {{0, 512, 0}, {512, 1024, 0}};
    rejects(bad, 2, 1024, 1024);
    const Blob off[2] = {{0, 512, 0}, {512, 512, 513}};
    rejects(off, 2, 1024, 1024);
    rejects(nullptr, 2, 1024, 1024);
}

}  // namespace

int main() {
    test_counts_and_open_sizes();
    test_blob_rejections();
    test_boundaries_and_overflow();
    test_batch_order();
    if (failures) {
        std::printf("card_reads_check: %d failures\n", failures);
        return 1;
    }
    std::printf("card_reads_check: ok\n");
    return 0;
}
