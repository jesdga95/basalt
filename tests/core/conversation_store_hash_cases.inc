namespace {

// Independent scalar reference XXH64 implementation used only for parity verification.
uint64_t ref_xxh64(const void* data, size_t n, uint64_t seed) {
    constexpr uint64_t P1 = 11400714785074694791ull;
    constexpr uint64_t P2 = 14029467366897019727ull;
    constexpr uint64_t P3 = 1609587929392839161ull;
    constexpr uint64_t P4 = 9650029242287828579ull;
    constexpr uint64_t P5 = 2870177450012600261ull;
    auto rl = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
    auto ld64 = [](const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; };
    auto ld32 = [](const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
    auto rd = [&](uint64_t acc, uint64_t in) { return rl(acc + in * P2, 31) * P1; };
    auto mg = [&](uint64_t acc, uint64_t v) { return (acc ^ rd(0, v)) * P1 + P4; };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = n;
    uint64_t h;
    if (rem >= 32) {
        uint64_t a = seed + P1 + P2, b = seed + P2, c = seed, d = seed - P1;
        while (rem >= 32) {
            a = rd(a, ld64(p));
            b = rd(b, ld64(p + 8));
            c = rd(c, ld64(p + 16));
            d = rd(d, ld64(p + 24));
            p += 32;
            rem -= 32;
        }
        h = rl(a, 1) + rl(b, 7) + rl(c, 12) + rl(d, 18);
        h = mg(h, a);
        h = mg(h, b);
        h = mg(h, c);
        h = mg(h, d);
    } else {
        h = seed + P5;
    }
    h += static_cast<uint64_t>(n);
    while (rem >= 8) { h = rl(h ^ rd(0, ld64(p)), 27) * P1 + P4; p += 8; rem -= 8; }
    if (rem >= 4) { h = rl(h ^ static_cast<uint64_t>(ld32(p)) * P1, 23) * P2 + P3; p += 4; rem -= 4; }
    while (rem > 0) { h = rl(h ^ static_cast<uint64_t>(*p) * P5, 11) * P1; ++p; --rem; }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

}  // namespace

// Verifies 2x-unrolled XXH64, streaming Xxh64Stream prefix hashing, and parallel hash_srcs against scalar references.
void xxh64_and_parallel_hash_parity() {
    namespace fmt = basalt::core::conversation_store_format;
    const uint64_t seeds[] = {0ull, 1ull, 2ull, 7ull, 131ull, 0x9e3779b185ebca87ull, UINT64_MAX};

    // Known canonical XXH64 empty-input vector and nullptr handling.
    CHECK(conversation_store_hash(nullptr, 0, 0) == 0xef46db3751d8e999ull);
    for (uint64_t seed : seeds) {
        CHECK(conversation_store_hash(nullptr, 0, seed) == ref_xxh64(nullptr, 0, seed));
        fmt::Xxh64Stream s(seed);
        CHECK(s.digest() == ref_xxh64(nullptr, 0, seed));
        s.update(nullptr, 0);
        CHECK(s.digest() == ref_xxh64(nullptr, 0, seed));
    }

    // Lengths 0..512 and unaligned offsets 0..15 across multiple seeds.
    std::vector<uint8_t> buf(600);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 223 + 37) ^ (i >> 3));
    for (uint64_t seed : seeds) {
        for (size_t len = 0; len <= 512; ++len) {
            const uint64_t want = ref_xxh64(buf.data(), len, seed);
            CHECK(conversation_store_hash(buf.data(), len, seed) == want);
        }
        for (size_t off = 1; off < 16; ++off) {
            for (size_t len : {size_t(0), size_t(1), size_t(4), size_t(7), size_t(8), size_t(15), size_t(31),
                               size_t(32), size_t(33), size_t(63), size_t(64), size_t(65), size_t(95), size_t(96),
                               size_t(127), size_t(128), size_t(129), size_t(257)}) {
                CHECK(conversation_store_hash(buf.data() + off, len, seed) == ref_xxh64(buf.data() + off, len, seed));
            }
        }
    }

    // Non-destructive streaming digest at every byte boundary 0..256 and across diverse chunk sizes.
    for (uint64_t seed : {uint64_t(0), uint64_t(1), uint64_t(0x123456789abcdef0ull)}) {
        fmt::Xxh64Stream byte_stream(seed);
        CHECK(byte_stream.digest() == ref_xxh64(buf.data(), 0, seed));
        for (size_t i = 0; i < 256; ++i) {
            byte_stream.update(buf.data() + i, 1);
            CHECK(byte_stream.digest() == ref_xxh64(buf.data(), i + 1, seed));
        }
        for (size_t step : {size_t(3), size_t(7), size_t(13), size_t(31), size_t(32), size_t(33),
                            size_t(63), size_t(64), size_t(65), size_t(97)}) {
            byte_stream.reset(seed);
            size_t pos = 0;
            while (pos < 512) {
                const size_t n = std::min(step, size_t(512) - pos);
                byte_stream.update(buf.data() + pos, n);
                pos += n;
                CHECK(byte_stream.digest() == ref_xxh64(buf.data(), pos, seed));
            }
        }
    }

    // Multi-MB one-shot + streaming parity.
    {
        const size_t big_n = (3u << 20) + 137;
        std::vector<uint8_t> big(big_n);
        for (size_t i = 0; i < big_n; ++i) big[i] = static_cast<uint8_t>((i * 131 + 19) ^ (i >> 11));
        const uint64_t want = ref_xxh64(big.data(), big_n, 42);
        CHECK(conversation_store_hash(big.data(), big_n, 42) == want);
        fmt::Xxh64Stream s(42);
        size_t pos = 0;
        for (size_t chunk : {size_t(17), size_t(32), size_t(65537), size_t(1u << 20), size_t(500000), big_n}) {
            const size_t n = std::min(chunk, big_n - pos);
            s.update(big.data() + pos, n);
            pos += n;
            CHECK(s.digest() == ref_xxh64(big.data(), pos, 42));
            if (pos == big_n) break;
        }
        CHECK(s.digest() == want);
    }

    // Incremental prefix key_from_ids_hash parity against key_of (with empty, sorted, and unsorted images).
    {
        std::vector<int32_t> ids(fmt::kBlockCells * 8);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i * 37 - 11);
        const std::vector<std::vector<ConversationImageKey>> img_sets = {
            {},
            {{100, 0xaaa1ull}, {4096, 0xbbb2ull}, {12287, 0xccc3ull}, {20000, 0xddd4ull}},
            {{20000, 0xddd4ull}, {100, 0xaaa1ull}, {12288, 0xeee5ull}, {4095, 0xfff6ull}},
        };
        for (uint64_t adapter : {uint64_t{0}, uint64_t{1}, uint64_t{0xfeedfacecafe1234}}) {
            for (const auto& imgs : img_sets) {
                fmt::Xxh64Stream stream(fmt::adapter_seed(adapter));
                for (int64_t b = 0; b < 8; ++b) {
                    const size_t c0 = static_cast<size_t>(b * fmt::kBlockCells);
                    stream.update(ids.data() + c0, static_cast<size_t>(fmt::kBlockCells) * sizeof(int32_t));
                    const size_t len = c0 + static_cast<size_t>(fmt::kBlockCells);
                    CHECK(fmt::key_from_ids_hash(stream.digest(), len, imgs) == fmt::key_of(ids.data(), len, imgs, adapter));
                }
            }
        }
    }

    // PrefixKeyCursor parity against key_of / key_from_ids_hash across live/root/block orderings,
    // duplicate/boundary/unsorted image positions, non-zero adapters, and non-monotonic queries.
    {
        const int64_t B = fmt::kBlockCells;
        std::vector<int32_t> ids(static_cast<size_t>(B * 6 + 333));
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i * 41 - 19);
        const std::vector<std::vector<ConversationImageKey>> img_sets = {
            {},
            {{0, 0x1111ull}, {512, 0x2222ull}, {B - 1, 0x3333ull}, {B, 0x4444ull},
             {B, 0x5555ull}, {B * 2 + 7, 0x6666ull}, {B * 4, 0x7777ull}, {static_cast<int64_t>(ids.size()) - 1, 0x8888ull}},
            {{B * 5, 0x9999ull}, {100, 0xaaaaull}, {B, 0xbbbbull}, {100, 0xccccull}, {B * 2 - 1, 0xddddull}},
        };
        const auto check_exact = [&](fmt::PrefixKeyCursor& cursor, int64_t len,
                                     const std::vector<ConversationImageKey>& imgs, uint64_t adapter) {
            const uint64_t ids_hash =
                conversation_store_hash(ids.data(), static_cast<size_t>(len) * sizeof(int32_t), fmt::adapter_seed(adapter));
            const uint64_t want = fmt::key_from_ids_hash(ids_hash, static_cast<size_t>(len), imgs);
            CHECK(cursor.at(len) == want);
            CHECK(want == fmt::key_of(ids.data(), static_cast<size_t>(len), imgs, adapter));
        };
        for (uint64_t adapter : {uint64_t{0}, uint64_t{1}, uint64_t{0xfeedfacecafe1234ull}}) {
            for (const auto& imgs : img_sets) {
                // Typical load order: live -> root -> blocks (including block extending past live, and block == live/root).
                for (const auto& [root, live] : std::vector<std::pair<int64_t, int64_t>>{
                         {0, B * 3 + 50},
                         {512, B * 5 + 123},
                         {B, B * 4},
                         {B * 2 + 10, B - 1},        // root > live (unsorted checkpoint pair)
                         {B * 2, B * 2},             // root == live == block boundary
                         {B + 17, B * 6 + 333},      // live at end of ids
                         {-1, B * 3 - 1},            // no root, last block past live
                         {B * 3 + 5, -1},            // no live state file, root past early blocks
                     }) {
                    fmt::PrefixKeyCursor cursor(ids, imgs, adapter, root, B, 6);
                    if (live >= 0) check_exact(cursor, live, imgs, adapter);
                    if (root >= 0) check_exact(cursor, root, imgs, adapter);
                    for (int64_t b = 0; b < 6; ++b) check_exact(cursor, (b + 1) * B, imgs, adapter);
                    // Re-queries hit cache or fall back identically.
                    if (root >= 0) check_exact(cursor, root, imgs, adapter);
                    if (live >= 0) check_exact(cursor, live, imgs, adapter);
                }
                // No blocks (n_blocks == 0) and non-monotonic arbitrary queries.
                {
                    fmt::PrefixKeyCursor cursor(ids, imgs, adapter, 1024, 0, 0);
                    for (int64_t pos : {B * 5 + 10, int64_t(1024), int64_t(0), B * 2 + 3, B * 6 + 333, int64_t(77)})
                        check_exact(cursor, pos, imgs, adapter);
                }
            }
        }
    }

    // Parallel hash_srcs parity: multi-source, single-large-source, mixed view+copy, kLive seed, and failure.
    {
        fmt::Aligned stage(fmt::kStage);
        CHECK(stage.p != nullptr);

        // Multi-source viewable payload across heterogeneous sources.
        std::vector<std::vector<uint8_t>> bufs(6);
        const size_t sizes[6] = {(2u << 20) + 17, (3u << 20), 65539, (4u << 20) + 511, 13, (1u << 20) + 1};
        for (size_t i = 0; i < 6; ++i) {
            bufs[i].resize(sizes[i]);
            for (size_t j = 0; j < sizes[i]; ++j) bufs[i][j] = static_cast<uint8_t>((i * 53 + j * 19) ^ (j >> 7));
        }
        fmt::Srcs srcs;
        for (size_t i = 0; i < 6; ++i)
            fmt::add(srcs, fmt::kK + static_cast<uint32_t>(i % 5), static_cast<uint32_t>(i), sizes[i],
                     fmt::host_bytes(bufs[i].data(), sizes[i]));
        // Add a kLive-indexed source to verify 32-bit wrap seed parity.
        fmt::add(srcs, fmt::kGdn, fmt::kLive, sizes[2], fmt::host_bytes(bufs[2].data(), sizes[2]));
        const uint64_t total_blocks = fmt::number_blocks(srcs);
        std::vector<uint64_t> got;
        CHECK(fmt::hash_srcs(srcs, stage, got));
        CHECK(got.size() == total_blocks);
        for (const auto& s : srcs) {
            const uint64_t seed = s.s.kind * 131u + s.s.index;
            for (uint64_t from = 0; from < s.s.bytes; from += fmt::kBlock) {
                const uint64_t n = std::min(fmt::kBlock, s.s.bytes - from);
                const uint8_t* p = s.view(from, n);
                CHECK(p != nullptr && got[s.s.first_hash + from / fmt::kBlock] == ref_xxh64(p, static_cast<size_t>(n), seed));
            }
        }

        // Single large viewable source spanning multiple hash blocks.
        {
            const size_t single_n = (6u << 20) + 29;
            std::vector<uint8_t> single_buf(single_n);
            for (size_t j = 0; j < single_n; ++j) single_buf[j] = static_cast<uint8_t>((j * 41 + 9) ^ (j >> 9));
            fmt::Srcs single;
            fmt::add(single, fmt::kGdn, 0, single_n, fmt::host_bytes(single_buf.data(), single_n));
            const uint64_t n_blk = fmt::number_blocks(single);
            std::vector<uint64_t> got_single;
            CHECK(fmt::hash_srcs(single, stage, got_single));
            CHECK(got_single.size() == n_blk);
            const uint64_t seed = single[0].s.kind * 131u + single[0].s.index;
            for (uint64_t from = 0; from < single_n; from += fmt::kBlock) {
                const uint64_t n = std::min(fmt::kBlock, static_cast<uint64_t>(single_n) - from);
                CHECK(got_single[from / fmt::kBlock] == ref_xxh64(single_buf.data() + from, static_cast<size_t>(n), seed));
            }
        }

        // Mixed viewable + copy-only blocks in the same Srcs list.
        fmt::Srcs mixed;
        fmt::add(mixed, fmt::kK, 0, sizes[3], fmt::host_bytes(bufs[3].data(), sizes[3]));
        {
            ConversationBytes alternating;
            alternating.size = sizes[1];
            const uint8_t* raw = bufs[1].data();
            alternating.read = [raw](uint64_t o, uint8_t* d, uint64_t n) {
                std::memcpy(d, raw + o, static_cast<size_t>(n));
                return true;
            };
            alternating.view = [raw](uint64_t o, uint64_t) -> const uint8_t* {
                return ((o / fmt::kBlock) % 2 == 0) ? (raw + o) : nullptr;
            };
            fmt::add(mixed, fmt::kV, 0, sizes[1], std::move(alternating));
        }
        fmt::number_blocks(mixed);
        std::vector<uint64_t> got_mixed;
        CHECK(fmt::hash_srcs(mixed, stage, got_mixed));
        for (const auto& s : mixed) {
            const uint64_t seed = s.s.kind * 131u + s.s.index;
            for (uint64_t from = 0; from < s.s.bytes; from += fmt::kBlock) {
                const uint64_t n = std::min(fmt::kBlock, s.s.bytes - from);
                std::vector<uint8_t> tmp(static_cast<size_t>(n));
                CHECK(s.copy(from, tmp.data(), n));
                CHECK(got_mixed[s.s.first_hash + from / fmt::kBlock] == ref_xxh64(tmp.data(), tmp.size(), seed));
            }
        }

        // Copy failure returns false cleanly.
        fmt::Srcs failing;
        fmt::add(failing, fmt::kK, 0, sizes[3], fmt::host_bytes(bufs[3].data(), sizes[3]));
        ConversationBytes bad;
        bad.size = sizes[1];
        bad.read = [](uint64_t, uint8_t*, uint64_t) { return false; };
        fmt::add(failing, fmt::kV, 0, sizes[1], std::move(bad));
        fmt::number_blocks(failing);
        std::vector<uint64_t> bad_hashes;
        CHECK(!fmt::hash_srcs(failing, stage, bad_hashes));
    }
}
