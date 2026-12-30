// Mixed-rate device-planned v8 decode benchmark (`exl3_expert_grouped_v8_dev` with PDL):
// spans KIND=1 (N<=42) and KIND=2 (N>=44) around ~3.00 bpw avg at geometry `h x ff`.
void gpu_bench_pair_v8_dev(int h, int ff, int groups, int per, cudaStream_t s, int window = 16,
                           int only_n = 0) {   // only_n: every expert at this rate, not the mix
    constexpr int kMixN16[5] = {40, 44, 48, 52, 56};   // mean N=48 (3.00 bpw), mixes KIND=1 and KIND=2
    constexpr int kMixN18[5] = {44, 48, 52, 56, 60};   // W18 window mix
    const int* kMixN = window == 18 ? kMixN18 : kMixN16;
    const int ne = groups * per;
    std::vector<cpu::NativeFmt> fmts((size_t) groups);
    std::vector<k::Exl3ExpertDesc> h_descs((size_t) groups);
    std::vector<size_t> offs((size_t) groups + 1, 0);
    std::string err;
    for (int g = 0; g < groups; ++g) {
        const int n = only_n ? only_n : kMixN[g % 5];
        const int pt = pair_type(n, window);
        if (!cpu::native_fmt(pt, pt, h, ff, fmts[(size_t) g], err)) {
            std::printf("bench PAIR1 v8_dev (%dx%d): %s\n", h, ff, err.c_str());
            return;
        }
        h_descs[(size_t) g] = k::exl3_expert_desc_pair1(pt, pt, h, ff);
        offs[(size_t) g + 1] = offs[(size_t) g] + fmts[(size_t) g].bytes;
    }
    const size_t set_bytes = offs[(size_t) groups];
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (free_b / 4 < set_bytes + ((size_t) 64 << 20)) {
        std::printf("bench PAIR1 v8_dev (%dx%d): skipped, %zu MiB free of %zu MiB\n", h, ff, free_b >> 20, total_b >> 20);
        return;
    }
    const int rot = (int) std::max<size_t>(1, std::min<size_t>(256 / (size_t) groups + 1, free_b / 4 / set_bytes));
    uint8_t* d_blobs = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    k::Exl3ExpertDesc* d_descs = nullptr;
    unsigned long long* d_tabs = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_eids = nullptr;
    CK(cudaMalloc(&d_blobs, set_bytes * (size_t) rot));
    CK(cudaMalloc(&d_x, (size_t) per * (size_t) h * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(ne, h, ff)));
    CK(cudaMalloc(&d_out, (size_t) ne * (size_t) h * 4));
    CK(cudaMalloc(&d_descs, (size_t) groups * sizeof(k::Exl3ExpertDesc)));
    CK(cudaMalloc(&d_tabs, (size_t) rot * (size_t) groups * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, (size_t) (groups + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) ne * 4));
    CK(cudaMalloc(&d_tok, (size_t) ne * 4));
    CK(cudaMalloc(&d_eids, (size_t) ne * 4));

    std::mt19937 rng(19);
    std::vector<uint8_t> h_set(set_bytes);
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    for (int g = 0; g < groups; ++g) {
        uint8_t* dst_b = h_set.data() + offs[(size_t) g];
        const size_t tr = fmts[(size_t) g].bytes - fmts[(size_t) g].tail;
        for (size_t i = 0; i < tr; ++i) dst_b[i] = (uint8_t) rng();
        uint8_t* vp = dst_b + tr;
        const int vn[6] = {h, ff, h, ff, ff, h};
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < vn[m]; ++i, vp += 2)
                put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
    }
    for (int r = 0; r < rot; ++r)
        CK(cudaMemcpy(d_blobs + set_bytes * (size_t) r, h_set.data(), set_bytes, cudaMemcpyHostToDevice));
    std::vector<float> h_x((size_t) per * (size_t) h);
    for (float& v : h_x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_descs, h_descs.data(), (size_t) groups * sizeof(k::Exl3ExpertDesc), cudaMemcpyHostToDevice));

    std::vector<unsigned long long> h_tabs((size_t) rot * (size_t) groups);
    for (int r = 0; r < rot; ++r)
        for (int g = 0; g < groups; ++g)
            h_tabs[(size_t) r * (size_t) groups + (size_t) g] =
                (unsigned long long) (d_blobs + set_bytes * (size_t) r + offs[(size_t) g]);
    std::vector<int32_t> h_start((size_t) groups + 1), h_dst((size_t) ne), h_tok((size_t) ne), h_eids((size_t) ne);
    for (int g = 0; g < groups; ++g) {
        h_start[(size_t) g] = g * per;
        for (int j = 0; j < per; ++j) {
            const int idx = g * per + j;
            h_dst[(size_t) idx] = idx;
            h_tok[(size_t) idx] = j;
            h_eids[(size_t) idx] = g;
        }
    }
    h_start[(size_t) groups] = ne;
    const int32_t h_ng = groups;
    CK(cudaMemcpy(d_tabs, h_tabs.data(), h_tabs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, h_start.data(), h_start.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &h_ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * 4, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time = [&](int rotations, int it) {
        auto run = [&](int i) {
            k::PdlScope pdl(true);
            k::exl3_expert_grouped_v8_dev(h, ff, d_descs, d_eids, d_tabs + (size_t) (i % rotations) * (size_t) groups,
                                          d_start, d_ng, d_dst, d_tok, groups, ne, d_x, d_scr, d_out, s);
        };
        for (int i = 0; i < 20; ++i) run(i);
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < it; ++i) run(i);
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1e3 * ms / it;
    };
    const double warm = time(1, 200), cold = time(rot, 200);
    const double mb = (double) set_bytes / 1e6;
    std::printf("bench PAIR1 v8_dev %s (%dx%d, %s): %2d experts x %d token%s: warm %.1f us per call (%.0f GB/s), "
                "cold over %.0f MB %.1f us (%.0f GB/s) of %.1f MB weights\n",
                window == 18 ? "W18" : "W16", h, ff, only_n ? "one rate" : "mix ~3.00 bpw", groups, per, per > 1 ? "s" : "", warm, mb / warm * 1e3, mb * rot,
                cold, mb / cold * 1e3, mb);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_scr); cudaFree(d_out); cudaFree(d_descs);
    cudaFree(d_tabs); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok); cudaFree(d_eids);
}

// W16 vs W18 GPU rows (single-type exl3_expert_grouped) and band-pair (exl3_expert_grouped_v8 with >= 512-block
// grid) throughput for one rate at the DeepSeek-V4.1 geometry (5120 x 2304), groups experts x per tokens.
void gpu_bench_w16_w18(int h, int ff, int groups, int per, cudaStream_t s) {
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t approx = (size_t) groups * (size_t) ((double) h * ff * 64.0 / 128.0 * 3.0 + 1e5);
    if (free_b < approx + ((size_t) 64 << 20)) {
        std::printf("bench PAIR1 W16/W18 (%dx%d): skipped, %zu MiB free of %zu MiB\n", h, ff, free_b >> 20,
                    total_b >> 20);
        return;
    }
    const int cap = groups * per;
    std::printf("bench PAIR1 W16 vs W18 rows vs band-pair (%dx%d, %d experts x %d token%s, median of 50 runs)\n", h, ff,
                groups, per, per > 1 ? "s" : "");
    for (const int n : {36, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64}) {
        for (const int window : {16, 18}) {
            if (window == 18 && n < 44) continue;
            cpu::NativeFmt f;
            if (!fmt_pair_of_w(n, window, f)) return;
            const k::NativeExpertLayout L = k::exl3_expert_layout(f.gu_type, f.d_type, h, ff);
            const size_t vec_b = cpu::exl3_vec_bytes(h, ff);
            const size_t trellis_b = L.bytes - vec_b;
            uint8_t* d_blobs = nullptr;
            float *d_x = nullptr, *d_out = nullptr;
            void* d_scr = nullptr;
            unsigned long long* d_ptr = nullptr;
            int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gu = nullptr,
                    *d_dn = nullptr;
            uint32_t *d_vo = nullptr, *d_do = nullptr;
            CK(cudaMalloc(&d_blobs, L.bytes * (size_t) groups));
            CK(cudaMalloc(&d_x, (size_t) per * (size_t) h * 4));
            CK(cudaMalloc(&d_out, (size_t) cap * (size_t) h * 4));
            CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(cap, h, ff)));
            CK(cudaMalloc(&d_ptr, (size_t) groups * sizeof(unsigned long long)));
            CK(cudaMalloc(&d_start, (size_t) (groups + 1) * 4));
            CK(cudaMalloc(&d_ng, 4));
            CK(cudaMalloc(&d_dst, (size_t) cap * 4));
            CK(cudaMalloc(&d_tok, (size_t) cap * 4));
            CK(cudaMalloc(&d_gu, (size_t) groups * 4));
            CK(cudaMalloc(&d_dn, (size_t) groups * 4));
            CK(cudaMalloc(&d_vo, (size_t) groups * 4));
            CK(cudaMalloc(&d_do, (size_t) groups * 4));
            std::mt19937 rng(31 + (unsigned) n + (unsigned) window);
            std::vector<uint8_t> blob(L.bytes);
            for (size_t i = 0; i < trellis_b; ++i) blob[i] = (uint8_t) rng();
            for (size_t i = trellis_b; i < L.bytes; i += 2) {
                const uint16_t half = (uint16_t) (rng() | 1u);
                std::memcpy(blob.data() + i, &half, 2);
            }
            for (int g = 0; g < groups; ++g)
                CK(cudaMemcpy(d_blobs + L.bytes * (size_t) g, blob.data(), L.bytes, cudaMemcpyHostToDevice));
            std::vector<float> hx((size_t) per * (size_t) h);
            for (float& v : hx) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
            CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            std::vector<unsigned long long> ptr((size_t) groups);
            std::vector<int32_t> start((size_t) groups + 1), dst((size_t) cap), tok((size_t) cap), idx((size_t) groups);
            std::vector<uint32_t> vo((size_t) groups, (uint32_t) (L.bytes - vec_b)),
                down_off((size_t) groups, (uint32_t) L.down_off);
            for (int g = 0; g < groups; ++g) {
                ptr[(size_t) g] = (unsigned long long) (d_blobs + L.bytes * (size_t) g);
                start[(size_t) g] = g * per;
                idx[(size_t) g] = g;
                for (int j = 0; j < per; ++j) {
                    dst[(size_t) (g * per + j)] = g * per + j;
                    tok[(size_t) (g * per + j)] = j;
                }
            }
            start[(size_t) groups] = cap;
            const int32_t ng = groups;
            CK(cudaMemcpy(d_ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gu, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_dn, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vo, vo.data(), vo.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_do, down_off.data(), down_off.size() * 4, cudaMemcpyHostToDevice));
            const k::Exl3RateBucket gu_b{f.gu_type, 0, groups, L.up_off};
            const k::Exl3RateBucket d_b{f.d_type, 0, groups, 0};
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            auto time = [&](auto&& fn) {
                for (int i = 0; i < 10; ++i) fn();
                CK(cudaEventRecord(e0, s));
                for (int i = 0; i < 50; ++i) fn();
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                return 1e3 * ms / 50.0;
            };
            const double us_rows = time([&] {
                k::exl3_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, groups, cap, d_x, d_scr, d_out, s,
                                       groups, 10.f);
            });
            const double us_bp = time([&] {
                k::exl3_expert_grouped_v8(h, ff, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do, d_gu, &gu_b, 1, d_dn,
                                         &d_b, 1, cap, d_x, d_scr, d_out, s, 10.f);
            });
            const double bytes = (double) groups * (double) trellis_b;
            std::printf("  n=%d W%d: rows %7.1f us (%5.2f GB/s)  band-pair %7.1f us (%5.2f GB/s)\n", n, window,
                        us_rows, bytes / (us_rows * 1e3), us_bp, bytes / (us_bp * 1e3));
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            for (void* p : {(void*) d_blobs, (void*) d_x, (void*) d_out, d_scr, (void*) d_ptr, (void*) d_start,
                            (void*) d_ng, (void*) d_dst, (void*) d_tok, (void*) d_gu, (void*) d_dn, (void*) d_vo,
                            (void*) d_do})
                cudaFree(p);
        }
    }
}

// Mixed W16/W18 decode-window dispatch benchmark: `groups` experts, one token each, bucketed by gu/down type as the
// engine does. Times the full exl3_expert_grouped_v8 call (in/mid/out plus its per-window band-pair launches).
void gpu_bench_mixed_v8(const char* name, const int* gu_n, const int* gu_w, const int* dn_n, const int* dn_w, int groups,
                        cudaStream_t s) {
    constexpr int h = 5120, ff = 2304, kT = 1;
    std::mt19937 rng(91);
    std::vector<float> x;
    inputs(x, kT, rng);
    const size_t vec_b = cpu::exl3_vec_bytes(h, ff);
    std::vector<cpu::NativeFmt> fmts(groups);
    std::vector<k::NativeExpertLayout> lays(groups);
    std::vector<uint8_t*> d_blobs(groups, nullptr);
    double total_bytes = 0;
    for (int g = 0; g < groups; ++g) {
        std::string err;
        if (!cpu::native_fmt(pair_type(gu_n[g], gu_w[g]), pair_type(dn_n[g], dn_w[g]), h, ff, fmts[g], err)) {
            std::printf("mixed bench fmt: %s\n", err.c_str());
            return;
        }
        lays[g] = k::exl3_expert_layout(fmts[g].gu_type, fmts[g].d_type, h, ff);
        std::vector<uint8_t> hb(fmts[g].bytes);
        random_blob(fmts[g], hb.data(), rng);
        CK(cudaMalloc(&d_blobs[g], fmts[g].bytes));
        CK(cudaMemcpy(d_blobs[g], hb.data(), fmts[g].bytes, cudaMemcpyHostToDevice));
        total_bytes += (double) (lays[g].bytes - vec_b);
    }
    std::vector<unsigned long long> ptr(groups);
    std::vector<int32_t> start(groups + 1), dst(groups), tok(groups, 0), gu_idx, d_idx;
    std::vector<uint32_t> vo(groups), down_off(groups);
    std::vector<k::Exl3RateBucket> gu_b, d_b;
    std::vector<bool> gdone(groups, false), ddone(groups, false);
    for (int g = 0; g < groups; ++g) {
        ptr[g] = (unsigned long long) d_blobs[g];
        start[g] = g;
        dst[g] = g;
        vo[g] = (uint32_t) (lays[g].bytes - vec_b);
        down_off[g] = (uint32_t) lays[g].down_off;
    }
    start[groups] = groups;
    for (int g0 = 0; g0 < groups; ++g0) {
        if (!gdone[g0]) {
            const int off = (int) gu_idx.size();
            for (int g = g0; g < groups; ++g)
                if (!gdone[g] && fmts[g].gu_type == fmts[g0].gu_type) { gdone[g] = true; gu_idx.push_back(g); }
            gu_b.push_back({fmts[g0].gu_type, off, (int) gu_idx.size() - off, lays[g0].up_off});
        }
        if (!ddone[g0]) {
            const int off = (int) d_idx.size();
            for (int g = g0; g < groups; ++g)
                if (!ddone[g] && fmts[g].d_type == fmts[g0].d_type) { ddone[g] = true; d_idx.push_back(g); }
            d_b.push_back({fmts[g0].d_type, off, (int) d_idx.size() - off, 0});
        }
    }
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    CK(cudaMalloc(&d_x, (size_t) kT * h * 4));
    CK(cudaMalloc(&d_out, (size_t) groups * h * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(groups, h, ff)));
    CK(cudaMalloc(&d_ptr, (size_t) groups * 8));
    CK(cudaMalloc(&d_start, (size_t) (groups + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) groups * 4));
    CK(cudaMalloc(&d_tok, (size_t) groups * 4));
    CK(cudaMalloc(&d_vo, (size_t) groups * 4));
    CK(cudaMalloc(&d_do, (size_t) groups * 4));
    CK(cudaMalloc(&d_gui, (size_t) gu_idx.size() * 4));
    CK(cudaMalloc(&d_di, (size_t) d_idx.size() * 4));
    CK(cudaMemcpy(d_x, x.data(), (size_t) kT * h * 4, cudaMemcpyHostToDevice));
    const int32_t ng = groups;
    CK(cudaMemcpy(d_ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vo, vo.data(), vo.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_do, down_off.data(), down_off.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gui, gu_idx.data(), gu_idx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_di, d_idx.data(), d_idx.size() * 4, cudaMemcpyHostToDevice));
    auto call = [&] {
        k::exl3_expert_grouped_v8(h, ff, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do, d_gui, gu_b.data(),
                                  (int) gu_b.size(), d_di, d_b.data(), (int) d_b.size(), groups, d_x, d_scr, d_out, s,
                                  10.f);
    };
    for (int i = 0; i < 10; ++i) call();
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < 50; ++i) call();
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double us = 1e3 * ms / 50.0;
    std::printf("  %-34s %d experts, %zu gu / %zu dn bkt: %7.1f us/call (%5.2f GB/s trellis)\n", name, groups,
                gu_b.size(), d_b.size(), us, total_bytes / (us * 1e3));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (int g = 0; g < groups; ++g) cudaFree(d_blobs[g]);
    for (void* p : {(void*) d_x, (void*) d_out, d_scr, (void*) d_ptr, (void*) d_start, (void*) d_ng, (void*) d_dst,
                    (void*) d_tok, (void*) d_vo, (void*) d_do, (void*) d_gui, (void*) d_di})
        cudaFree(p);
}
