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

// Eight rows where NaNs of two payloads, zeros and infinities of both signs, subnormals and an ordinary value each face
// every other one, the two ranks' values at one index, at random places.  Every window of 1, 3 and 8 of these rows has, on
// both ranks, the bits that the kernel with a flag (a pair opened without `lines`) gives them in one sum of 8: a row's
// bits depend neither on the window's width nor on the row's place in it.
void check_lines_special(Pair& p, Dev d[2]) {
    constexpr uint32_t kBits[8] = {0x7fc00001u, 0xffc12345u, 0x80000000u, 0x00000000u,
                                   0x7f800000u, 0xff800000u, 0x00000001u, 0x807fffffu};
    constexpr int kRows = TpSync::kLineRows;
    std::mt19937 rng(22);
    std::vector<float> h[2] = {partial((size_t) kRows * N, 23), partial((size_t) kRows * N, 24)};
    for (size_t i = 0, pair = 0; i < h[0].size(); ++i) {
        if (rng() % 4 != 0) continue;
        const size_t a = pair / 9 % 9, b = pair % 9;   // 8: the ordinary value already there
        if (a < 8) std::memcpy(&h[0][i], &kBits[a], 4);
        if (b < 8) std::memcpy(&h[1][i], &kBits[b], 4);
        ++pair;
    }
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
    if (want[0] != want[1]) fail("special values: the kernel with a flag, rank 0 != rank 1", p.name, kRows, 0);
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

// Sums launched as a window launches them: 100 in place, of 1 to 8 rows, in a captured graph where each kernel may start in
// the tail of the one before, with random delays on either rank.  After a value's first sum both ranks hold the same bits
// and each later sum doubles them, so a word of an earlier turn, or an input read too early, shows in the end.
void check_lines_queued(Pair& p, Dev d[2], int rounds) {
    const size_t n = (size_t) TpSync::kLineRows * N;
    std::mt19937 rng(31);
    const int before = fails;
    for (int round = 0; round < rounds && fails == before; ++round) {
        const std::vector<float> h[2] = {partial(n, 30000u + 2 * (uint32_t) round),
                                         partial(n, 30001u + 2 * (uint32_t) round)};
        std::vector<int> rows(100);
        for (int& t : rows) t = 1 + (int) (rng() % TpSync::kLineRows);
        std::vector<float> want[2] = {h[0], h[1]};
        for (int t : rows)
            for (size_t i = 0; i < (size_t) t * N; ++i) want[0][i] = want[1][i] = want[0][i] + want[1][i];
        cudaGraphExec_t ge[2] = {nullptr, nullptr};
        for (int r = 0; r < 2; ++r) {
            d[r].ensure(r, n);
            CK(cudaSetDevice(g_dev[r]));
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(p.s[r], cudaStreamCaptureModeThreadLocal));
            {
                const PdlScope pdl(true, true);
                for (int t : rows) {
                    if (rng() % 8 == 0) spin_kernel<<<1, 1, 0, p.s[r]>>>((long long) (rng() % 200001));
                    tp_allreduce_f32(d[r].in, d[r].in, t * N, p.dec[r], p.s[r]);
                }
            }
            CK(cudaStreamEndCapture(p.s[r], &g));
            CK(cudaGraphInstantiate(&ge[r], g, 0));
            CK(cudaGraphDestroy(g));
        }
        for (int replay = 0; replay < 3; ++replay) {
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(g_dev[r]));
                CK(cudaMemcpy(d[r].in, h[r].data(), n * 4, cudaMemcpyHostToDevice));
                CK(cudaDeviceSynchronize());
            }
            both([&](int r) {
                CK(cudaGraphLaunch(ge[r], p.s[r]));
                CK(cudaStreamSynchronize(p.s[r]));
            });
            for (int r = 0; r < 2; ++r) {
                std::vector<float> got(n);
                CK(cudaSetDevice(g_dev[r]));
                CK(cudaMemcpy(got.data(), d[r].in, n * 4, cudaMemcpyDeviceToHost));
                if (std::memcmp(got.data(), want[r].data(), n * 4) != 0)
                    fail("queued sums != the host's sums", p.name, round, replay);
            }
        }
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaGraphExecDestroy(ge[r]));
        }
    }
}

// Rank 1 runs a whole window alone, 80 sums of 8 rows.  Both ranks report the failure, nothing is stored, and the window
// ends within the 5 seconds the engine waits for it: one wait lasts its full time, the others stop on the abort word.
// After the reset sums of mixed widths are right again.
void check_lines_absent(Pair& p, Dev d[2]) {
    const size_t n = (size_t) TpSync::kLineRows * N;
    CK(cudaSetDevice(g_dev[1]));
    d[1].ensure(1, n);
    CK(cudaMemset(d[1].in, 0xa5, n * 4));
    CK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 80; ++i) tp_allreduce_f32(d[1].in, d[1].in, (int) n, p.dec[1], p.s[1]);
    CK(cudaStreamSynchronize(p.s[1]));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<uint32_t> got(n);
    CK(cudaMemcpy(got.data(), d[1].in, n * 4, cudaMemcpyDeviceToHost));
    if (!std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == 0xa5a5a5a5u; }))
        fail("a rank alone stored a sum", p.name, 80, 0);
    if (!tp_sync_timed_out(p.dec[0]) || !tp_sync_timed_out(p.dec[1])) fail("an absent rank is not reported", p.name, 80, 0);
    if (ms >= 5000) fail("a window alone lasts too long (ms)", p.name, 80, (long long) ms);
    std::string err;
    if (!tp_sync_recover(p.dec, 5000, err)) fail("reset after a window alone", p.name, 80, 0);
    std::printf("%s: 80 sums of 8 rows alone ended after %.0f ms, reset\n", p.name, ms);
    check_lines_mixed(p, d, 100);
}
