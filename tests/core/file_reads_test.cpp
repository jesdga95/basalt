// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/core/sidecar.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FileReads;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test.bin";
    constexpr size_t kBytes = (9u << 20) + 12345;   // not a multiple of the alignment: the last blob ends mid-page
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(7);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    FileReads reads;
    std::string err;
    CHECK(reads.open(path, fd, err));
    std::printf("file_reads_test: %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");

    // blobs at aligned and unaligned offsets, shorter and longer than a piece, one ending at the end of the file
    const uint64_t offs[] = {0, 4096, 1, 4095, 123457, (3u << 20) - 7, kBytes - 2500000, kBytes - 777};
    const uint64_t lens[] = {4096, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777};
    for (int round = 0; round < 3; ++round) {
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        reads.start(blobs);
        CHECK(reads.busy());
        CHECK(reads.wait(err));
        CHECK(!reads.busy());
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }
    // a blob past the end of the file fails the batch, and the next batch works again
    std::vector<uint8_t> past(100);
    reads.start({{kBytes - 50, 100, past.data()}});
    CHECK(!reads.wait(err));
    std::vector<uint8_t> again(5000);
    reads.start({{10, 5000, again.data()}});
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, 5000) == 0);
    CHECK(reads.wait(err));   // nothing out: returns at once

    // Each state belongs to one entire blob. A multi-piece short read fails without poisoning a successful sibling.
    FileReads::ReadState good_state{}, bad_state{}, empty_state{};
    std::vector<uint8_t> short_blob((2u << 20) + 1), good_blob((2u << 20) + 1);
    reads.start({{1, good_blob.size(), good_blob.data(), &good_state},
                 {kBytes - (2u << 20), short_blob.size(), short_blob.data(), &bad_state},
                 {0, 0, nullptr, &empty_state}});
    CHECK(reads.wait_one(empty_state, err));
    CHECK(reads.wait_one(good_state, err));
    CHECK(std::memcmp(good_blob.data(), data.data() + 1, good_blob.size()) == 0);
    CHECK(!reads.wait_one(bad_state, err));
    CHECK(bad_state.load() == FileReads::State::Failed);
    CHECK(!reads.wait(err));
    reads.start({{10, again.size(), again.data(), &bad_state}});
    CHECK(reads.wait_one(bad_state, err));
    CHECK(bad_state.load() == FileReads::State::Ready);
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, again.size()) == 0);

    // the same blobs read around the file cache, as a split stage or a peer tier sized by itself refills them (on
    // Windows too): the misaligned pieces go through the staging buffer and the last one is a short read at the end of
    // the file
    {
        FileReads around;
        CHECK(around.open(path, fd, err, /*mapped_elsewhere=*/false));
        std::printf("file_reads_test: refills %s\n", around.unbuffered() ? "unbuffered" : "through the file cache");
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        around.start(blobs);
        CHECK(around.wait(err));
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }

    // the direct path: 4096-aligned offsets, lengths and destinations land in place, no staging copy
    const std::string apath = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_aligned.bin";
    constexpr size_t kABytes = 6u << 20;   // a whole number of pages: every blob can go direct
    std::vector<uint8_t> adata(kABytes);
    for (uint8_t& b : adata) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(apath.c_str(), "wb");
        CHECK(f && std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
        if (f) std::fclose(f);
    }
    const int afd = basalt::platform::open_fd_utf8(apath);
    CHECK(afd >= 0);
    FileReads areads;
    CHECK(areads.open(apath, afd, err, /*mapped_elsewhere=*/false));   // direct on Windows too
    const uint64_t aoffs[] = {0, 4096, 1u << 20, kABytes - (2u << 20)};
    const uint64_t alens[] = {4096, (1u << 20) + 4096, 2u << 20, 2u << 20};   // multiples of 4096; the last ends at EOF
    std::vector<uint8_t*> adst;
    for (size_t i = 0; i < sizeof(alens) / sizeof(alens[0]); ++i)
        adst.push_back((uint8_t*) basalt::platform::alloc_aligned(alens[i], 4096));
    std::vector<FileReads::Blob> ablobs;
    for (size_t i = 0; i < adst.size(); ++i) ablobs.push_back({aoffs[i], alens[i], adst[i]});
    areads.start(ablobs);
    CHECK(areads.wait(err));
    for (size_t i = 0; i < adst.size(); ++i) {
        CHECK(std::memcmp(adst[i], adata.data() + aoffs[i], alens[i]) == 0);
        basalt::platform::free_aligned(adst[i]);
    }
    // a direct candidate past the end of the file fails the batch, and the next batch works again
    uint8_t* past_al = (uint8_t*) basalt::platform::alloc_aligned(8192, 4096);
    areads.start({{kABytes - 4096, 8192, past_al, &bad_state}});
    CHECK(!areads.wait_one(bad_state, err));
    CHECK(!areads.wait(err));
    basalt::platform::free_aligned(past_al);
    uint8_t* again_al = (uint8_t*) basalt::platform::alloc_aligned(4096, 4096);
    areads.start({{0, 4096, again_al}});
    CHECK(areads.wait(err));
    CHECK(std::memcmp(again_al, adata.data(), 4096) == 0);
    basalt::platform::free_aligned(again_al);
    // an empty batch completes at once
    areads.start({});
    CHECK(areads.wait(err));

    // multi-drive expert-spill sidecar (BASALTXS partial extents + raw full mirror): bit-exact parity across aligned
    // and unaligned reads spanning covered and uncovered ranges
    {
        constexpr uint64_t kSecOff = 1u << 20;
        constexpr uint64_t kSecBytes = 4u << 20;
        constexpr uint64_t kChunk = 512u << 10;
        const std::string sp_partial = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_spill.bsx";
        const std::string sp_mirror = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_mirror.bin";

        // Full raw mirror of apath
        {
            std::FILE* f = std::fopen(sp_mirror.c_str(), "wb");
            CHECK(f && std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
            if (f) std::fclose(f);
        }
        // Partial BASALTXS sidecar covering alternating 512 KiB extents of [kSecOff, kSecOff + kSecBytes)
        {
            basalt::core::ExpertSidecarHeader h{};
            std::memcpy(h.magic, basalt::core::kExpertSidecarMagic, 8);
            h.version = basalt::core::kSidecarVersion;
            h.n_extents = 4;
            h.source_bytes = kSecBytes;
            h.data_offset = 4096;
            std::vector<basalt::core::ExpertSidecarExtent> exts;
            std::vector<uint8_t> payload;
            for (uint64_t i = 0; i < 4; ++i) {
                const uint64_t sec_off = i * (2 * kChunk);
                const uint64_t loc_off = h.data_offset + payload.size();
                exts.push_back({sec_off, kChunk, loc_off});
                payload.insert(payload.end(), adata.begin() + (ptrdiff_t) (kSecOff + sec_off),
                               adata.begin() + (ptrdiff_t) (kSecOff + sec_off + kChunk));
            }
            std::vector<uint8_t> hdr_page(4096, 0);
            std::memcpy(hdr_page.data(), &h, sizeof h);
            std::memcpy(hdr_page.data() + sizeof h, exts.data(), exts.size() * sizeof(exts[0]));
            std::FILE* f = std::fopen(sp_partial.c_str(), "wb");
            CHECK(f && std::fwrite(hdr_page.data(), 1, hdr_page.size(), f) == hdr_page.size());
            CHECK(f && std::fwrite(payload.data(), 1, payload.size(), f) == payload.size());
            if (f) std::fclose(f);
        }

        FileReads multi;
        CHECK(multi.open(apath, afd, {sp_partial, sp_mirror}, kSecOff, kSecBytes, nullptr, err, false));
        CHECK(multi.drive_count() == 3);

        for (int round = 0; round < 3; ++round) {
            std::vector<std::vector<uint8_t>> mdst;
            std::vector<FileReads::Blob> mblobs;
            const uint64_t moffs[] = {0, kSecOff, kSecOff + kChunk, kSecOff + 2 * kChunk + 137,
                                      kSecOff + 5 * kChunk + 4096, kABytes - (1u << 20)};
            const uint64_t mlens[] = {512u << 10, kChunk, kChunk, 700000, 400000, 1u << 20};
            for (size_t i = 0; i < sizeof(moffs) / sizeof(moffs[0]); ++i) mdst.emplace_back(mlens[i], 0);
            for (size_t i = 0; i < mdst.size(); ++i) mblobs.push_back({moffs[i], mlens[i], mdst[i].data()});
            multi.start(mblobs);
            CHECK(multi.wait(err));
            for (size_t i = 0; i < mdst.size(); ++i) {
                CHECK(std::memcmp(mdst[i].data(), adata.data() + moffs[i], mlens[i]) == 0);
            }
        }
        const auto stats = multi.drive_stats();
        CHECK(stats.size() == 3);
        uint64_t sum_reads = 0;
        for (const auto& st : stats) sum_reads += st.reads;
        CHECK(sum_reads > 0);
        CHECK(multi.effective_bw_bps() > 0.0);

        // Invalid sidecar fails fast instead of silently falling back
        FileReads bad_multi;
        CHECK(!bad_multi.open(apath, afd, {std::string(BASALT_TEST_TMPDIR) + "/missing_sidecar.bsx"}, kSecOff,
                              kSecBytes, nullptr, err, false));
        CHECK(!bad_multi.is_open());

        // Duplicate primary path rejected cleanly
        FileReads dup_multi;
        CHECK(!dup_multi.open(apath, afd, {apath}, kSecOff, kSecBytes, nullptr, err, false));
        CHECK(!dup_multi.is_open());

        std::remove(sp_partial.c_str());
        std::remove(sp_mirror.c_str());
    }

    basalt::platform::close_fd(afd);
    std::remove(apath.c_str());
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
