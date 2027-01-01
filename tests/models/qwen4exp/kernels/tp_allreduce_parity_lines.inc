// tests/models/qwen4exp/kernels/tp_allreduce_parity_lines.inc - the decode sum of 1 to 8 rows over host memory, whose words
// carry the tag of their turn (TpSync::my_lines), included from tp_allreduce_parity.cu.

// Sums of 1 to 8 rows in random order, every other one in place, one rank late by up to 60,000 cycles.  No two sums have
// the same values, so a word that an earlier sum left, of this width or another, never passes for the right one.
void check_lines_mixed(Pair& p, Dev d[2], int sums) {
    static uint32_t seed = 20000;
    std::mt19937 rng(21);
    for (int i = 0; i < sums; ++i) {
        const int rows = 1 + (int) (rng() % TpSync::kLineRows);
        const long long late = (long long) (rng() % 60001);
        const bool on0 = rng() & 1;
        check_f32(p, d, rows, seed += 2, on0 ? late : 0, on0 ? 0 : late, (i & 1) != 0);
    }
}

// Eight rows with NaNs of two payloads, zeros and infinities of both signs and subnormals at random places.  Every window
// of 1, 3 and 8 of them has, on both ranks, the bits that the kernel with a flag (a pair opened without `lines`) gives
// these rows in one sum of 8: a row's bits depend neither on the window's width nor on the row's place in it.
void check_lines_special(Pair& p, Dev d[2]) {
    constexpr uint32_t kBits[8] = {0x7fc00001u, 0xffc12345u, 0x80000000u, 0x00000000u,
                                   0x7f800000u, 0xff800000u, 0x00000001u, 0x807fffffu};
    constexpr int kRows = TpSync::kLineRows;
    std::mt19937 rng(22);
    std::vector<float> h[2] = {partial((size_t) kRows * N, 23), partial((size_t) kRows * N, 24)};
    for (std::vector<float>& v : h)
        for (float& x : v)
            if (rng() % 4 == 0) std::memcpy(&x, &kBits[rng() % 8], 4);
    TpSync flag[2];
    std::string err;
    if (!tp_sync_alloc(flag, g_dev[0], g_dev[1], kRows * N, 0, p.link, err)) {
        fail("open a pair without `lines`", p.name, 0, 0);
        return;
    }
    const auto sum = [&](TpSync* pair, int first, int rows, std::vector<uint32_t>* out) {
        const size_t n = (size_t) rows * N;
        for (int r = 0; r < 2; ++r) {
            d[r].ensure(r, n);
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaMemcpy(d[r].in, h[r].data() + (size_t) first * N, n * 4, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
        }
        both([&](int r) {
            tp_allreduce_f32(d[r].in, d[r].out, (int) n, pair[r], p.s[r]);
            CK(cudaStreamSynchronize(p.s[r]));
        });
        for (int r = 0; r < 2; ++r) {
            out[r].resize(n);
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaMemcpy(out[r].data(), d[r].out, n * 4, cudaMemcpyDeviceToHost));
        }
    };
    std::vector<uint32_t> want[2], got[2];
    sum(flag, 0, kRows, want);
    for (int rows : {1, 3, 8})
        for (int first = 0; first + rows <= kRows; ++first) {
            sum(p.dec, first, rows, got);
            for (int r = 0; r < 2; ++r)
                if (std::memcmp(got[r].data(), want[0].data() + (size_t) first * N, got[r].size() * 4) != 0)
                    fail("special values: tagged words != the kernel with a flag", p.name, rows, first);
        }
    tp_sync_free(flag);
}

// Rank 0 sums alone, rank 1's words already in its ring but for some of them.  Both ranks report the failure; a block that
// misses a word leaves its output as it was, and the others store exact sums.  A reset comes first, which makes the sum
// turn 1 of its ring, in slot 1, and another after it: then sums of mixed widths are right again.
void check_lines_partial(Pair& p, Dev d[2]) {
    std::string err;
    for (int rows : {1, TpSync::kLineRows}) {
        const int n = rows * N, words = n / 2, all = rows * TpSync::kLineWords, mid = words / 2;
        const std::vector<float> h[2] = {partial((size_t) n, 700u + (uint32_t) rows),
                                         partial((size_t) n, 720u + (uint32_t) rows)};
        std::vector<uint64_t> sent((size_t) all, 0);
        for (int i = 0; i < words; ++i) {
            uint64_t v;
            std::memcpy(&v, h[1].data() + 2 * (size_t) i, 8);
            sent[(size_t) i] = v | (1ull << 63);
            sent[(size_t) (words + i / 32)] |= (1ull << 32) | ((v >> 63) << (i % 32));
        }
        // the missing words [lo, hi): all, the first, the last pair of values, a word of lent bits, the 32 of a warp
        const int bits = words + mid / 32 + 1;
        const int gaps[][2] = {{0, all}, {0, 1}, {words - 1, words}, {bits, bits + 1}, {mid + 32, mid + 64}};
        for (const auto& [lo, hi] : gaps) {
            tp_sync_abort(p.dec[0]);
            if (!tp_sync_recover(p.dec, 5000, err)) {
                fail("reset before a sum with missing words", p.name, rows, lo);
                return;
            }
            std::vector<uint64_t> ring(sent);
            std::fill(ring.begin() + lo, ring.begin() + hi, 0);
            CK(cudaSetDevice(g_dev[0]));
            d[0].ensure(0, (size_t) n);
            uint64_t* const slot1 = p.dec[0].my_lines + TpSync::line_ring(rows) + all;
            CK(cudaMemcpy(slot1, ring.data(), ring.size() * 8, cudaMemcpyDefault));
            CK(cudaMemcpy(d[0].in, h[0].data(), (size_t) n * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d[0].out, 0xa5, (size_t) n * 4));
            CK(cudaDeviceSynchronize());
            tp_allreduce_f32(d[0].in, d[0].out, n, p.dec[0], p.s[0]);
            CK(cudaStreamSynchronize(p.s[0]));
            if (!tp_sync_timed_out(p.dec[0]) || !tp_sync_timed_out(p.dec[1]))
                fail("missing words are not reported", p.name, rows, lo);
            std::vector<float> out((size_t) n);
            CK(cudaMemcpy(out.data(), d[0].out, (size_t) n * 4, cudaMemcpyDeviceToHost));
            // the blocks take 512 words each in turn, and the lent bits of their 16 warps
            bool lost[TpSync::kLineBlocks] = {};
            for (int w = lo; w < hi; ++w) lost[(w < words ? w / 512 : (w - words) / 16) % TpSync::kLineBlocks] = true;
            size_t bad = 0;
            for (int i = 0; i < n; ++i) {
                float want = h[0][(size_t) i] + h[1][(size_t) i];
                if (lost[i / 1024 % TpSync::kLineBlocks]) std::memset(&want, 0xa5, 4);
                if (std::memcmp(&out[(size_t) i], &want, 4) != 0) ++bad;
            }
            if (bad) fail("a sum with missing words", p.name, rows * 10000 + lo, (long long) bad);
            if (!tp_sync_recover(p.dec, 5000, err)) fail("reset after a sum with missing words", p.name, rows, lo);
            check_lines_mixed(p, d, 100);
        }
    }
}

// The cards idle for two seconds between two runs of sums, as a server's do between two requests.
void check_lines_idle(Pair& p, Dev d[2]) {
    check_lines_mixed(p, d, 10);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    check_lines_mixed(p, d, 10);
}
