// Two second cards for the same layers (PeerLink::second): has[e] says which card computes an expert. Card 1 returns the row it was
// sent, card 2 returns a constant row; a pair's row must come from the card its expert belongs to, and both cards must hold the choices.
// Each card's return stores only the rows of the pairs its plan holds (the experts it has), into its own rows buffer.
void test_dual_exchange() {
    constexpr int kLayers = 4, kExperts = 64, kK = 8;
    constexpr uint32_t kFill = 0x40404040u;   // card 2's rows: every word
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    for (const int d : {1, 2}) {
        cudaSetDevice(0);
        cudaDeviceEnablePeerAccess(d, 0);
        cudaSetDevice(d);
        cudaDeviceEnablePeerAccess(0, 0);
    }
    cudaSetDevice(0);
    (void) cudaGetLastError();
    const int width = 1024;
    const int rows_list[] = {1, 3, 8, 17, 33, 64, 65, 100, 128};
    cudaStream_t sm, sp[2];
    unsigned long long *sent, *done[2], *go[2], *last[2];
    unsigned* arrive;
    float *back[2], *p_lat[2], *p_out[2];
    int32_t* p_ids[2];
    int32_t *p_dst[2], *p_start[2], *p_ng[2];
    unsigned* p_arrive[2];
    sent = zeros<unsigned long long>(kLayers);
    arrive = zeros<unsigned>(1);
    cudaStreamCreate(&sm);
    std::vector<uint8_t> has_h((size_t) kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) has_h[(size_t) l * kExperts + e] = (uint8_t) (1 + ((e * 7 + l * 3) % 5 < 2 ? 1 : 0));
    uint8_t* has = dev(has_h);
    unsigned long long* tab = zeros<unsigned long long>(kExperts);
    float* host_rows = dev(std::vector<float>((size_t) kPeerPairs * width, -1.f));
    MoeBell* bell = zeros<MoeBell>(1);
    uint32_t* seq = zeros<uint32_t>(1);
    for (int c = 0; c < 2; ++c) {
        cudaSetDevice(0);
        done[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        back[c] = zeros<float>((size_t) kPeerPairs * width);
        cudaSetDevice(c + 1);
        cudaStreamCreate(&sp[c]);
        go[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        last[c] = zeros<unsigned long long>(kLayers);
        p_ids[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_lat[c] = zeros<float>((size_t) kLayers * kPeerRows * width);
        p_out[c] = zeros<float>((size_t) kPeerPairs * width);
        p_dst[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_start[c] = zeros<int32_t>((size_t) kLayers * 4);
        p_ng[c] = dev(std::vector<int32_t>{1});
        p_arrive[c] = zeros<unsigned>(1);
    }
    cudaSetDevice(0);
    int bad_rows = 0, bad_ids = 0, windows = 0, from[2] = {0, 0};
    for (int rep = 0; rep < 8; ++rep)
        for (const int rows : rows_list) {
            const int pairs = rows * kK;
            std::vector<int32_t*> ids(kLayers);
            std::vector<float*> x(kLayers), merged(kLayers);
            std::vector<std::vector<float>> xh(kLayers);
            std::vector<std::vector<int32_t>> idh(kLayers);
            for (int l = 0; l < kLayers; ++l) {
                std::mt19937 g(1000u * rep + 10u * rows + l);
                idh[l].resize((size_t) pairs);
                for (int32_t& e : idh[l]) e = (int32_t) (g() % kExperts);
                xh[l] = rnd((size_t) rows * width, -4.f, 4.f, 77u * rep + 5u * rows + l);
                ids[l] = dev(idh[l]);
                x[l] = dev(xh[l]);
                merged[l] = zeros<float>((size_t) pairs * width);
            }
            const auto side = [&](int c, int l) {
                PeerSide w;
                w.go = go[c] + (size_t) l * kPeerFlagStride;
                w.ids = p_ids[c] + (size_t) l * kPeerPairs;
                w.lat = p_lat[c] + (size_t) l * kPeerRows * width;
                w.done = done[c] + (size_t) l * kPeerFlagStride;
                w.rows = back[c];
                return w;
            };
            const auto link = [&](int l) {
                PeerLink k;
                const PeerSide a = side(0, l);
                k.go = a.go, k.ids = a.ids, k.lat = a.lat, k.done = a.done, k.rows = a.rows;
                k.second = side(1, l);
                k.sent = sent + l;
                k.arrive = arrive;
                k.has = has + (size_t) l * kExperts;
                k.lost = lost;
                return k;
            };
            for (int c = 0; c < 2; ++c)   // each card's plan: the pairs whose experts it holds, in order
                for (int l = 0; l < kLayers; ++l) {
                    std::vector<int32_t> mine;
                    for (int p = 0; p < pairs; ++p)
                        if (has_h[(size_t) l * kExperts + (size_t) idh[l][(size_t) p]] == c + 1) mine.push_back(p);
                    const int32_t st[4] = {0, (int32_t) mine.size(), (int32_t) mine.size(), 0};
                    if (!mine.empty()) cudaMemcpy(p_dst[c] + (size_t) l * kPeerPairs, mine.data(), mine.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(p_start[c] + (size_t) l * 4, st, sizeof st, cudaMemcpyHostToDevice);
                }
            for (int c = 0; c < 2; ++c) {   // each card's chain first, then the main card's layers
                cudaSetDevice(c + 1);
                for (int l = 0; l < kLayers; ++l) {
                    PeerChain ch;
                    ch.go = go[c] + (size_t) l * kPeerFlagStride;
                    ch.last = last[c] + l;
                    ch.done = done[c] + (size_t) l * kPeerFlagStride;
                    ch.lost = lost;
                    ch.arrive = p_arrive[c];
                    ch.layer = l;
                    ch.live = 1;
                    peer_take(ch, sp[c]);
                    if (c == 0) {
                        const float* lat = p_lat[0] + (size_t) l * kPeerRows * width;
                        for (int j = 0; j < kK; ++j)
                            cudaMemcpy2DAsync(p_out[0] + (size_t) j * width, (size_t) kK * width * 4, lat, (size_t) width * 4,
                                              (size_t) width * 4, (size_t) rows, cudaMemcpyDeviceToDevice, sp[0]);
                    } else {
                        cudaMemsetAsync(p_out[1], 0x40, (size_t) pairs * width * 4, sp[1]);
                    }
                    peer_return(ch, p_out[c], back[c], p_dst[c] + (size_t) l * kPeerPairs, p_start[c] + (size_t) l * 4, p_ng[c], pairs, width, sp[c]);
                }
            }
            cudaSetDevice(0);
            for (int l = 0; l < kLayers; ++l) {
                const PeerLink k = link(l);
                peer_send(k, ids[l], x[l], rows, kK, width, sm);
                moe_merge(ids[l], rows, kK, tab, host_rows, merged[l], width, bell, seq, sm, nullptr, 0, k);
            }
            cudaStreamSynchronize(sm);
            for (int c = 0; c < 2; ++c) {
                cudaSetDevice(c + 1);
                cudaStreamSynchronize(sp[c]);
            }
            cudaSetDevice(0);
            for (int l = 0; l < kLayers; ++l) {
                const std::vector<float> got = host(merged[l], (size_t) pairs * width);
                for (int p = 0; p < pairs; ++p) {
                    const int card = has_h[(size_t) l * kExperts + (size_t) idh[l][(size_t) p]] - 1;
                    ++from[card];
                    bool ok = true;
                    for (int c = 0; c < width && ok; ++c) {
                        uint32_t w;
                        std::memcpy(&w, &got[(size_t) p * width + c], 4);
                        uint32_t want = kFill;
                        if (card == 0) std::memcpy(&want, &xh[l][(size_t) (p / kK) * width + c], 4);
                        ok = w == want;
                    }
                    bad_rows += ok ? 0 : 1;
                }
                for (int c = 0; c < 2; ++c)
                    if (host(p_ids[c] + (size_t) l * kPeerPairs, (size_t) pairs) != idh[l]) ++bad_ids;
                cudaFree(ids[l]);
                cudaFree(x[l]);
                cudaFree(merged[l]);
            }
            ++windows;
        }
    expect(bad_rows == 0 && cudaGetLastError() == cudaSuccess, "dual peer exchange: every pair's row comes from the card its expert belongs to");
    expect(bad_ids == 0, "dual peer exchange: both cards hold the choices that were sent");
    expect(*lost == 0, "dual peer exchange: no wait gave up");
    std::printf("dual peer exchange: %d windows of 1..128 rows, %d layers each, %d pairs from card 1, %d from card 2, %d bad rows, %d bad choice lists\n",
                windows, kLayers, from[0], from[1], bad_rows, bad_ids);
    cudaFreeHost(lost);
}

// The cost of the exchange around one layer, with one second card and with two: the main card sends a layer's choices and latent rows,
// each card's chain (queued ahead, already waiting) does no expert work but returns the rows of the pairs it holds, as a real chain
// does, and the main card waits and merges. Median over windows of the time from the first send to the end of the last merge, per layer.
void bench_exchange(int n_cards) {
    constexpr int kLayers = 4, kExperts = 64, kK = 10, kWidth = 768, kReps = 40;
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    for (int d = 1; d <= n_cards; ++d) {
        cudaSetDevice(0);
        cudaDeviceEnablePeerAccess(d, 0);
        cudaSetDevice(d);
        cudaDeviceEnablePeerAccess(0, 0);
    }
    cudaSetDevice(0);
    (void) cudaGetLastError();
    cudaStream_t sm, sp[2] = {nullptr, nullptr};
    cudaStreamCreate(&sm);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    unsigned long long* sent = zeros<unsigned long long>(kLayers);
    unsigned* arrive = zeros<unsigned>(1);
    std::vector<uint8_t> has_h((size_t) kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) has_h[(size_t) l * kExperts + e] = (uint8_t) (n_cards == 2 && (e * 7 + l * 3) % 5 < 2 ? 2 : 1);
    uint8_t* has = dev(has_h);
    unsigned long long* tab = zeros<unsigned long long>(kExperts);
    float* host_rows = zeros<float>((size_t) kPeerPairs * kWidth);
    float* merged = zeros<float>((size_t) kPeerPairs * kWidth);
    MoeBell* bell = zeros<MoeBell>(1);
    uint32_t* seq = zeros<uint32_t>(1);
    unsigned long long *done[2], *go[2], *last[2];
    float *back[2], *p_lat[2], *p_out[2];
    int32_t *p_ids[2], *p_dst[2], *p_start[2], *p_ng[2];
    unsigned* p_arrive[2];
    for (int c = 0; c < n_cards; ++c) {
        cudaSetDevice(0);
        done[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        back[c] = zeros<float>((size_t) kPeerPairs * kWidth);
        cudaSetDevice(c + 1);
        cudaStreamCreate(&sp[c]);
        go[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        last[c] = zeros<unsigned long long>(kLayers);
        p_ids[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_lat[c] = zeros<float>((size_t) kLayers * kPeerRows * kWidth);
        p_out[c] = zeros<float>((size_t) kPeerPairs * kWidth);
        p_dst[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_start[c] = zeros<int32_t>((size_t) kLayers * 4);
        p_ng[c] = zeros<int32_t>(1);
        p_arrive[c] = zeros<unsigned>(1);
        const int32_t one = 1;
        cudaMemcpy(p_ng[c], &one, 4, cudaMemcpyHostToDevice);
    }
    cudaSetDevice(0);
    for (const int rows : {1, 8, 64, 128}) {
        const int pairs = rows * kK;
        std::vector<int32_t> idh((size_t) pairs);
        std::mt19937 g(5u + rows);
        for (int32_t& e : idh) e = (int32_t) (g() % kExperts);
        int32_t* ids = dev(idh);
        float* x = dev(rnd((size_t) rows * kWidth, -4.f, 4.f, 9u + rows));
        // each card's plan for each layer: the pairs whose experts it holds, in order
        int returned = 0;
        for (int c = 0; c < n_cards; ++c)
            for (int l = 0; l < kLayers; ++l) {
                std::vector<int32_t> mine;
                for (int q = 0; q < pairs; ++q)
                    if (has_h[(size_t) l * kExperts + (size_t) idh[q]] == c + 1) mine.push_back(q);
                const int32_t st[4] = {0, (int32_t) mine.size(), (int32_t) mine.size(), 0};
                if (!mine.empty()) cudaMemcpy(p_dst[c] + (size_t) l * kPeerPairs, mine.data(), mine.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(p_start[c] + (size_t) l * 4, st, sizeof st, cudaMemcpyHostToDevice);
                returned += (int) mine.size();
            }
        std::vector<float> us;
        for (int rep = -5; rep < kReps; ++rep) {   // five windows to warm up, not kept
            for (int c = 0; c < n_cards; ++c) {
                cudaSetDevice(c + 1);
                for (int l = 0; l < kLayers; ++l) {
                    PeerChain ch;
                    ch.go = go[c] + (size_t) l * kPeerFlagStride;
                    ch.last = last[c] + l;
                    ch.done = done[c] + (size_t) l * kPeerFlagStride;
                    ch.lost = lost;
                    ch.layer = l;
                    ch.live = 1;
                    ch.arrive = p_arrive[c];
                    peer_take(ch, sp[c]);
                    peer_return(ch, p_out[c], back[c], p_dst[c] + (size_t) l * kPeerPairs, p_start[c] + (size_t) l * 4, p_ng[c], pairs,
                                kWidth, sp[c]);
                }
            }
            cudaSetDevice(0);
            std::this_thread::sleep_for(std::chrono::milliseconds(3));   // the chains are waiting before the window starts, as in the engine
            cudaEventRecord(t0, sm);
            for (int l = 0; l < kLayers; ++l) {
                PeerLink k;
                k.go = go[0] + (size_t) l * kPeerFlagStride;
                k.ids = p_ids[0] + (size_t) l * kPeerPairs;
                k.lat = p_lat[0] + (size_t) l * kPeerRows * kWidth;
                k.done = done[0] + (size_t) l * kPeerFlagStride;
                k.rows = back[0];
                if (n_cards == 2) {
                    k.second.go = go[1] + (size_t) l * kPeerFlagStride;
                    k.second.ids = p_ids[1] + (size_t) l * kPeerPairs;
                    k.second.lat = p_lat[1] + (size_t) l * kPeerRows * kWidth;
                    k.second.done = done[1] + (size_t) l * kPeerFlagStride;
                    k.second.rows = back[1];
                }
                k.sent = sent + l;
                k.arrive = arrive;
                k.has = has + (size_t) l * kExperts;
                k.lost = lost;
                peer_send(k, ids, x, rows, kK, kWidth, sm);
                moe_merge(ids, rows, kK, tab, host_rows, merged, kWidth, bell, seq, sm, nullptr, 0, k);
            }
            cudaEventRecord(t1, sm);
            cudaEventSynchronize(t1);
            for (int c = 0; c < n_cards; ++c) {
                cudaSetDevice(c + 1);
                cudaStreamSynchronize(sp[c]);
            }
            cudaSetDevice(0);
            float ms = 0;
            cudaEventElapsedTime(&ms, t0, t1);
            if (rep >= 0) us.push_back(ms * 1000.f / kLayers);
        }
        std::sort(us.begin(), us.end());
        const double med = us[us.size() / 2];
        // bytes over the links in one layer: the rows and choices out for each card and the rows of the pairs each card holds back
        const double bytes = (double) n_cards * ((double) rows * kWidth * 4 + (double) pairs * 4) + (double) returned / kLayers * kWidth * 4;
        std::printf("exchange per layer, %d second card%s, %2d rows: %6.1f us (best %6.1f, worst %6.1f), %.1f GB/s over the links\n", n_cards,
                    n_cards == 1 ? " " : "s", rows, med, us.front(), us.back(), bytes / (med * 1e-6) / 1e9);
        cudaFree(ids);
        cudaFree(x);
    }
    expect(*lost == 0 && cudaGetLastError() == cudaSuccess, "exchange microbench: no wait gave up");
    cudaFreeHost(lost);
}
