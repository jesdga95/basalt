// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/core/sidecar.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <thread>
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
using basalt::platform::FileCache;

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

    // next_landed: the entries of the blobs that landed, each once, and those that share a blob; never one still out
    {
        using State = FileReads::State;
        FileReads::ReadState states[3]{State::Ready, State::Pending, State::Ready};
        const int index[] = {2, 0, 1, 2};
        bool reading[] = {true, false, true, true}, landed[4];
        CHECK(reads.next_landed(states, index, reading, landed, 4) == 2);
        CHECK(landed[0] && !landed[1] && !landed[2] && landed[3]);
        CHECK(!reading[0] && !reading[1] && reading[2] && !reading[3]);
        states[1] = State::Failed;
        CHECK(reads.next_landed(states, index, reading, landed, 4) == -1);
        reading[2] = false;
        CHECK(reads.next_landed(states, index, reading, landed, 4) == 0);

        for (const bool fails : {false, true}) {
            std::vector<uint8_t> dst[3];
            std::vector<FileReads::Blob> blobs;
            for (int b = 0; b < 3; ++b) {
                const uint64_t bytes = 1000 + ((uint64_t) b << 20), off = fails && b == 2 ? kBytes - bytes / 2 : 77;
                dst[b].resize(bytes);
                blobs.push_back({off, bytes, dst[b].data(), &states[b]});
            }
            bool out[] = {true, true, true, true};
            int seen[4] = {}, n;
            reads.start(blobs);
            while ((n = reads.next_landed(states, index, out, landed, 4)) > 0) {
                CHECK(std::count(landed, landed + 4, true) == n);
                for (int i = 0; i < 4; ++i) {
                    if (!landed[i]) continue;
                    ++seen[i];
                    CHECK(std::memcmp(dst[index[i]].data(), data.data() + 77, dst[index[i]].size()) == 0);
                }
            }
            CHECK(n == (fails ? -1 : 0) && reads.wait(err) == !fails);
            CHECK(seen[0] == !fails && seen[3] == !fails && (fails || (seen[1] == 1 && seen[2] == 1)));
        }

        // without the wait: 0 while every blob is still out, its entries left marked, then what landed as above
        const auto poll = [&](bool* marks, int k) { return reads.next_landed(states, index, marks, landed, k, /*wait=*/false); };
        for (FileReads::ReadState& state : states) state = State::Pending;
        bool out[] = {true, true, true, true};
        CHECK(poll(out, 4) == 0);
        CHECK(std::count(out, out + 4, true) == 4 && std::count(landed, landed + 4, true) == 0);
        states[2] = State::Ready;
        CHECK(poll(out, 4) == 2 && landed[0] && !landed[1] && !landed[2] && landed[3]);
        CHECK(!out[0] && out[1] && out[2] && !out[3]);
        CHECK(poll(out, 4) == 0 && out[1] && out[2]);
        states[0] = State::Failed;
        CHECK(poll(out, 4) == -1);
        out[1] = out[2] = false;
        CHECK(poll(out, 4) == 0);   // none left

        // a read polled until it lands; index[0] is states[2]
        std::vector<uint8_t> polled((2u << 20) + 1);
        bool one = true;
        int n;
        reads.start({{77, polled.size(), polled.data(), &states[2]}});
        while ((n = poll(&one, 1)) == 0) std::this_thread::yield();
        CHECK(n == 1 && landed[0] && !one);
        CHECK(std::memcmp(polled.data(), data.data() + 77, polled.size()) == 0);
        CHECK(reads.wait(err));
    }

    // the same blobs read around the file cache, as a split stage or a peer tier sized by itself refills them (on
    // Windows too): the misaligned pieces go through the staging buffer and the last one is a short read at the end of
    // the file
    {
        FileReads around;
        CHECK(around.open(path, fd, err, FileCache::Bypass));
        std::printf("file_reads_test: refills %s\n", around.unbuffered() ? "unbuffered" : "through the file cache");
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        around.start(blobs);
        CHECK(around.wait(err));
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }

    // Blobs that start and end anywhere in a page, at destinations of any alignment, through the file cache and around it.
    // The whole arena must match: the fill on both sides of every blob shows that no piece wrote past its ends.
    {
        constexpr uint64_t page = 4096, piece = 256u << 10, residue = 3584;
        constexpr uint64_t expert = 3 * piece + 10 * page + residue;   // an STQ expert ends 3,584 bytes past a page
        struct Range { uint64_t off, bytes, shift; };                  // shift: of the destination from a page boundary
        const Range ranges[] = {
            {0, expert, 0}, {expert, expert, 64}, {2 * expert, expert, residue}, {3 * expert, expert, 1},   // consecutive
            {page + residue, 2 * piece - residue + 100, 1},   // the last piece is 100 bytes
            {5 * page + 1, 3 * piece, residue},               // ... and one byte
            {12 * page + 5, 2 * piece - 5, 5},                // ... and a whole one
            {11 * page, piece + 17, 0},                       // only the length is unaligned
            {8 * page - 1, 2, page - 1},                      // two bytes across a page boundary
            {9 * page + 10, 100, 9},                          // inside one page
            {kBytes - 2 * piece - 333, 2 * piece + 333, 777},   // up to the end of the file
        };
        const auto slot_bytes = [&](const Range& r) { return ((r.shift + r.bytes + page - 1) / page + 2) * page; };
        size_t total = 0;
        for (const Range& r : ranges) total += slot_bytes(r);
        constexpr uint8_t fill = 0x5a;
        const auto filled = [&](const uint8_t* p, const uint8_t* end) { return std::count(p, end, fill) == end - p; };
        uint8_t* arena = (uint8_t*) basalt::platform::alloc_aligned(total, page);
        CHECK(arena != nullptr);
        for (const FileCache cache : {FileCache::BypassOnLinux, FileCache::Use, FileCache::Bypass}) {
            FileReads packed;
            CHECK(packed.open(path, fd, err, cache));
            std::memset(arena, fill, total);
            std::vector<uint8_t> want(total, fill);
            FileReads::ReadState states[std::size(ranges)]{};
            std::vector<FileReads::Blob> blobs;
            size_t slot = 0;
            for (const Range& r : ranges) {
                const size_t to = slot + page + r.shift;
                blobs.push_back({r.off, r.bytes, arena + to, &states[blobs.size()]});
                std::memcpy(want.data() + to, data.data() + r.off, r.bytes);
                slot += slot_bytes(r);
            }
            packed.start(blobs);
            for (const FileReads::ReadState& state : states) CHECK(packed.wait_one(state, err));
            CHECK(packed.wait(err));
            CHECK(std::memcmp(arena, want.data(), total) == 0);

            // one that runs past the end of the file fails, and still writes only inside its destination
            std::memset(arena, fill, total);
            uint8_t* dst = arena + page + 1;
            packed.start({{kBytes - 2 * piece, 2 * piece + 50, dst}});
            CHECK(!packed.wait(err));
            CHECK(filled(arena, dst) && filled(dst + 2 * piece + 50, arena + total));
        }
        basalt::platform::free_aligned(arena);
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
    // A path can name a replacement pack after the model opened its descriptor.
    for (const FileCache cache : {FileCache::Bypass, FileCache::BypassOnLinux, FileCache::Use}) {
        FileReads pinned;
        const bool opened = pinned.open(apath, fd, err, cache);
        CHECK(opened);
        if (!opened) continue;
        if (cache == FileCache::Use) CHECK(!pinned.unbuffered());
        std::vector<uint8_t> landed(8195);
        pinned.start({{123, landed.size(), landed.data()}});
        CHECK(pinned.wait(err));
        CHECK(std::memcmp(landed.data(), data.data() + 123, landed.size()) == 0);
    }
    FileReads areads;
    CHECK(areads.open(apath, afd, err, FileCache::Bypass));   // direct on Windows too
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

    // More destinations than the submission queue can hold. Reuse them with different
    // file offsets and check every guard byte, including the final partial refill.
    {
        constexpr int count = 211;
        FileReads::ReadState states[count]{};
        std::vector<std::vector<uint8_t>> dst(count);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<FileReads::Blob> requests;
            for (int i = 0; i < count; ++i) {
                const size_t size = i % 11 == 0 ? (1u << 20) + 13 : 8191;
                const size_t off = (i * 17011u + pass * 4097u) % (kABytes - size);
                dst[i].assign(size + 2, 0x5a);
                requests.push_back({off, size, dst[i].data() + 1, &states[i]});
            }
            areads.start(requests);
            for (int i = 0; i < count; ++i) {
                CHECK(areads.wait_one(states[i], err));
                CHECK(std::memcmp(requests[i].dst, adata.data() + requests[i].off, requests[i].bytes) == 0);
                CHECK(dst[i].front() == 0x5a && dst[i].back() == 0x5a);
            }
            CHECK(areads.wait(err));
        }
    }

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
        CHECK(multi.open(apath, afd, {sp_partial, sp_mirror}, kSecOff, kSecBytes, nullptr, err, FileCache::Bypass));
        CHECK(multi.drive_count() == 3);
        CHECK(multi.in_flight_depth() == 256);

        // four drives: depth caps at 256 (96 per drive) while staging stays bounded at 96,
        // exercising both aligned direct reads and >96 misaligned staged reads in one batch without deadlock.
        {
            const std::string sp_mirror2 = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_mirror2.bin";
            {
                std::FILE* f = std::fopen(sp_mirror2.c_str(), "wb");
                CHECK(f && std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
                if (f) std::fclose(f);
            }
            FileReads quad;
            CHECK(quad.open(apath, afd, {sp_partial, sp_mirror, sp_mirror2}, kSecOff, kSecBytes, nullptr, err, FileCache::Bypass));
            CHECK(quad.drive_count() == 4);
            CHECK(quad.in_flight_depth() == 256);

            constexpr size_t kMisaligned = 112;  // exceeds kMaxStageSlots (96)
            constexpr size_t kDirect = 24;
            std::vector<std::vector<uint8_t>> unaligned_dst(kMisaligned);
            std::vector<uint8_t*> direct_dst(kDirect, nullptr);
            std::vector<FileReads::Blob> qblobs;
            qblobs.reserve(kMisaligned + kDirect);
            for (size_t i = 0; i < kMisaligned; ++i) {
                const uint64_t off = ((i * 32768u) % (kABytes - 65536u)) + 137u;
                unaligned_dst[i].resize(12345u);
                qblobs.push_back({off, unaligned_dst[i].size(), unaligned_dst[i].data()});
            }
            for (size_t i = 0; i < kDirect; ++i) {
                const uint64_t off = ((i * 65536u) % (kABytes - 65536u)) / 4096u * 4096u;
                direct_dst[i] = (uint8_t*) basalt::platform::alloc_aligned(32768u, 4096);
                qblobs.push_back({off, 32768u, direct_dst[i]});
            }
            quad.start(qblobs);
            CHECK(quad.wait(err));
            for (size_t i = 0; i < kMisaligned; ++i) {
                CHECK(std::memcmp(unaligned_dst[i].data(), adata.data() + qblobs[i].off, unaligned_dst[i].size()) == 0);
            }
            for (size_t i = 0; i < kDirect; ++i) {
                CHECK(std::memcmp(direct_dst[i], adata.data() + qblobs[kMisaligned + i].off, 32768u) == 0);
                basalt::platform::free_aligned(direct_dst[i]);
            }
            std::remove(sp_mirror2.c_str());
        }

        for (int round = 0; round < 3; ++round) {
            std::vector<std::vector<uint8_t>> mdst;
            std::vector<FileReads::Blob> mblobs;
            const uint64_t moffs[] = {0, kSecOff, kSecOff + kChunk, kSecOff + 2 * kChunk + 137,
                                      kSecOff + 5 * kChunk + 4096, kABytes - (1u << 20)};
            const uint64_t mlens[] = {512u << 10, kChunk, kChunk, 700000, 400000, 1u << 20};
            for (size_t i = 0; i < sizeof(moffs) / sizeof(moffs[0]); ++i) mdst.emplace_back(mlens[i], uint8_t{0});
            for (size_t i = 0; i < mdst.size(); ++i) mblobs.push_back({moffs[i], mlens[i], mdst[i].data()});
            multi.start(mblobs);
            CHECK(multi.wait(err));
            for (size_t i = 0; i < mdst.size(); ++i) {
                CHECK(std::memcmp(mdst[i].data(), adata.data() + moffs[i], mlens[i]) == 0);
            }
        }
        const auto stats = multi.drive_stats();
        CHECK(stats.size() == 3);
        for (const auto& st : stats) CHECK(st.reads > 0);

        // A copy cut short while it is open: the pack serves what the copy no longer holds. Windows refuses the cut.
        {
            FileReads pair;
            CHECK(pair.open(apath, afd, {sp_mirror}, kSecOff, kSecBytes, nullptr, err, FileCache::Bypass));
            std::error_code refused;
            std::filesystem::resize_file(sp_mirror, 4096, refused);
            if (!refused) {
                std::vector<uint8_t> whole(adata.size());
                pair.start({{0, whole.size(), whole.data()}});
                CHECK(pair.wait(err));
                CHECK(whole == adata);
                const auto st = pair.drive_stats();
                CHECK(st.size() == 2 && st[1].reads > 0);
            }
        }

        // Invalid sidecar fails fast instead of silently falling back
        FileReads bad_multi;
        CHECK(!bad_multi.open(apath, afd, {std::string(BASALT_TEST_TMPDIR) + "/missing_sidecar.bsx"}, kSecOff,
                              kSecBytes, nullptr, err, FileCache::Bypass));
        CHECK(!bad_multi.is_open());

        // Duplicate primary path rejected cleanly
        FileReads dup_multi;
        CHECK(!dup_multi.open(apath, afd, {apath}, kSecOff, kSecBytes, nullptr, err, FileCache::Bypass));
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
