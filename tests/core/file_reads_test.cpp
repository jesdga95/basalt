// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/core/tier_policy.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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

// Blobs of many MiB, some longer than the longest read, through the file cache and around it: at the page offset of their
// destination, where whole pages can land in place, and at another one, where every byte is staged. The file ends mid-page.
static void check_large_blobs(const std::string& path) {
    constexpr uint64_t page = 4096, mib = 1u << 20, residue = 3584;
    constexpr uint64_t file_bytes = 30 * mib + 1234, expert = 14 * mib + 10 * page + residue;
    std::vector<uint8_t> data(file_bytes, 0xa5);
    std::mt19937_64 rng(11);
    for (size_t i = 0; i + sizeof(uint64_t) <= data.size(); i += sizeof(uint64_t)) {
        const uint64_t v = rng();
        std::memcpy(&data[i], &v, sizeof v);
    }
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    struct Range { uint64_t off, bytes, shift; };   // shift: of the destination from a page boundary
    const Range ranges[] = {
        {page, 17 * mib + 5 * page, 0},                        // whole pages only, more than one read takes
        {1000, 20 * mib + 77, 1000},                           // the same page offset: a page staged at each end
        {expert, expert, residue},                             // ... as an expert in the middle of a pack has it
        {expert, expert, 512},                                 // another page offset
        {7, 8 * mib + 9, 64},
        {file_bytes - 9 * mib, 9 * mib, 1234},                 // to the end of the file, at the same page offset
        {file_bytes - 5 * mib, 5 * mib, 5},                    // ... and at another
        {5 * page + 100, 200, 100},                            // inside one page
        {6 * page + 100, 2 * page, 100},                       // one whole page between two parts
        {8 * page, page - 1, 0},                               // no whole page
        {10 * page - 1, 2, page - 1},                          // two bytes across a page boundary
    };
    const auto slot_bytes = [&](const Range& r) { return ((r.shift + r.bytes + page - 1) / page + 2) * page; };
    size_t total = 0;
    for (const Range& r : ranges) total += slot_bytes(r);
    constexpr uint8_t fill = 0x5a;
    const auto filled = [&](const uint8_t* p, const uint8_t* end) { return std::count(p, end, fill) == end - p; };
    uint8_t* arena = (uint8_t*) basalt::platform::alloc_aligned(total, page);
    CHECK(arena != nullptr);
    if (fd < 0 || arena == nullptr) return;
    for (const FileCache cache : {FileCache::Bypass, FileCache::BypassOnLinux, FileCache::Use}) {
        std::string err;
        FileReads reads;
        CHECK(reads.open(path, fd, err, cache));
        std::printf("file_reads_test: large blobs %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");
        std::memset(arena, fill, total);
        FileReads::ReadState states[std::size(ranges)]{};
        std::vector<FileReads::Blob> blobs;
        size_t slot = 0;
        for (const Range& r : ranges) {
            blobs.push_back({r.off, r.bytes, arena + slot + page + r.shift, &states[blobs.size()]});
            slot += slot_bytes(r);
        }
        reads.start(blobs);
        for (const FileReads::ReadState& state : states) CHECK(reads.wait_one(state, err));
        CHECK(reads.wait(err));
        const uint8_t* before = arena;   // the end of the blob before: nothing between two of them was written
        for (const FileReads::Blob& b : blobs) {
            CHECK(std::memcmp(b.dst, data.data() + b.off, b.bytes) == 0);
            CHECK(filled(before, b.dst));
            before = b.dst + b.bytes;
        }
        CHECK(filled(before, arena + total));

        // One that runs past the end of the file fails alone, writes only inside its destination, and leaves the reader usable.
        std::memset(arena, fill, total);
        FileReads::ReadState bad{}, good{};
        const uint64_t bad_bytes = 6 * mib + 50;
        uint8_t *bad_dst = arena + page + 1234, *good_dst = arena + 8 * mib;
        reads.start({{file_bytes - 6 * mib, bad_bytes, bad_dst, &bad}, {page, 5 * mib, good_dst, &good}});
        CHECK(!reads.wait_one(bad, err));
        CHECK(reads.wait_one(good, err));
        CHECK(!reads.wait(err));
        CHECK(std::memcmp(good_dst, data.data() + page, 5 * mib) == 0);
        CHECK(filled(arena, bad_dst) && filled(bad_dst + bad_bytes, good_dst) && filled(good_dst + 5 * mib, arena + total));
        reads.start({{expert, expert, arena + residue}});
        CHECK(reads.wait(err));
        CHECK(std::memcmp(arena + residue, data.data() + expert, expert) == 0);
    }
    basalt::platform::free_aligned(arena);
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
}

// RAM places with slack that take one expert after another, each at another page offset. The whole arena must match: a read
// writes the expert's bytes alone, not the slack around them nor the neighbouring places.
static void check_places(const std::string& path, int fd, const std::vector<uint8_t>& data) {
    using basalt::core::policy::kPlaceSlack;
    constexpr uint64_t lead = 784, bytes = (1u << 20) + 1536, place = bytes + kPlaceSlack, places = 3;
    constexpr uint64_t total = (places * place + kPlaceSlack - 1) / kPlaceSlack * kPlaceSlack;
    constexpr uint8_t fill = 0x5a;
    const uint64_t experts = (data.size() - lead) / bytes;
    CHECK(experts > places);
    uint8_t* arena = (uint8_t*) basalt::platform::alloc_aligned(total, kPlaceSlack);
    CHECK(arena != nullptr);
    if (arena == nullptr) return;
    for (const FileCache cache : {FileCache::Bypass, FileCache::BypassOnLinux, FileCache::Use}) {
        FileReads reads;
        std::string err;
        CHECK(reads.open(path, fd, err, cache));
        std::memset(arena, fill, total);
        std::vector<uint8_t> want(total, fill);
        for (uint64_t first = 0; first + places <= experts; ++first) {
            std::vector<FileReads::Blob> blobs;
            for (uint64_t p = 0; p < places; ++p) {
                const uint64_t off = lead + (first + p) * bytes;
                const uint64_t to = p * place + basalt::core::policy::place_shift(off, p * place);
                CHECK((off - reinterpret_cast<uintptr_t>(arena + to)) % kPlaceSlack == 0 && to + bytes <= (p + 1) * place);
                blobs.push_back({off, bytes, arena + to});
                std::memcpy(want.data() + to, data.data() + off, bytes);
            }
            reads.start(blobs);
            CHECK(reads.wait(err));
            CHECK(std::memcmp(arena, want.data(), total) == 0);
        }
    }
    basalt::platform::free_aligned(arena);
}

int main() {
    check_large_blobs(std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_large.bin");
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
    check_places(path, fd, data);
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

    // the same blobs read around the file cache on every platform: the misaligned pieces go through the staging buffer
    // and the last one is a short read at the end of the file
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
    basalt::platform::close_fd(afd);
    std::remove(apath.c_str());
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
