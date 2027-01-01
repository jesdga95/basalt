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
