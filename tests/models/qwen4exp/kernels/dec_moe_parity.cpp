// tests/models/qwen4exp/kernels/dec_moe_parity.cpp - DEC_MOE's kernels on real GGUF experts against the path they replace.
//
//     build/dec_moe_parity <shard1.gguf> [layer,layer,...] [--bench | --stress N]
//     build/dec_moe_parity --nvfp4 [--bench | --stress N]   (synthetic NVFP4 experts with their scale tail, no GGUF)
//     build/dec_moe_parity --a3b [--bench]       (the same NVFP4 experts at Qwen4-35B-A3B's widths: 2048 wide, 512-wide
//                                                 experts, 256 experts top-8, windows of 1..32 rows, and a two-card
//                                                 window of every width up to kVerifyDmMaxRows)
//     build/dec_moe_parity --a3b-kq [--bench]    (Qwen4-35B-A3B K-quant/IQ pairs, with peer math)
//     build/dec_moe_parity --a3b-gsq [--bench]   (the i-quant down pairs of the GSQ-RCO GGUFs at the same widths, with peer math)
//     build/dec_moe_parity --kq [--bench]        (synthetic Q4_K / Q5_K / Q6_K gate/up with Q5_1 / Q8_0 down, and
//                                                 IQ2_XXS / IQ2_S / IQ3_XXS / IQ4_XS gate/up with Q5_0 down, and
//                                                 IQ2_S / IQ3_XXS / IQ3_S gate/up with Q5_1 down, no GGUF)
//
// Per layer (default: one of each gate/up + down format pair):
//   peer math   the persistent kernel's work items (dec_moe_peer_math_test) vs native_expert_grouped, every card
//   route       dec_moe_route's plan, kinds, q8_1 rows (vs quantize_q8_1_rows) and mapped publications
//   tail        route + native_expert_grouped + dec_moe_combine vs the old chain (grouped into hit rows, the mapped
//               CPU/peer rows copied, hit add, native_moe_combine_multi)
//   window      (two cards) 48 rings through the peer kernel: the peer rows vs native_expert_grouped on the peer
//   peers       two further peers: the route's kinds, every ring and doorbell (one launch, split, glue) vs a CPU
//               reference, and the combine reading their rows as it reads the first peer's
// All bitwise. The mixed i-quant / Q5_1 pairs, and NVFP4 at 2048 x 512, also check group width, the row a
// token lands in, and a dequantized CPU reference (max absolute and relative error).
// --bench adds: the VRAM share's grouped call (us, GB/s of expert bytes), and per ring on CUDA0 the route + wait
// with and without peer entries, alone and behind the VRAM call (what CUDA0 waits for the peer).
#include "dec_moe_parity.hpp"

#include <sstream>

using namespace dec_moe_parity_test;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 2 && std::strcmp(argv[1], "--a3b-exl3") == 0) {   // the peer's EXL3/STQ product (one or two cards)
        bool exl_bench = false;
        for (int i = 2; i < argc; ++i) exl_bench = exl_bench || std::strcmp(argv[i], "--bench") == 0;
        dec_moe_parity_test::exl3_peer_checks(exl_bench);
        return dec_moe_parity_test::g_fail ? 1 : 0;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: dec_moe_parity <shard1.gguf> [layer,layer,...] [--bench | --stress N [--stress-dup] [--stress-torn] "
                     "[--stress-seed N] [--stress-warm PCT]]\n       dec_moe_parity --nvfp4 [--bench | --stress N]\n       dec_moe_parity --a3b [--bench]\n"
                     "       dec_moe_parity --a3b-mxfp8 [--bench]\n"
                     "       dec_moe_parity --kq [--bench]\n");
        return 2;
    }
    bool bench = false;
    int stress_n = 0;
    bool stress_dup = false, stress_torn = false;
    unsigned stress_seed = 4242u;
    int stress_warm = 75;
    std::vector<int> layers;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { bench = true; continue; }
        if (std::strcmp(argv[i], "--stress") == 0 && i + 1 < argc) { stress_n = std::atoi(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--stress-dup") == 0) { stress_dup = true; continue; }
        if (std::strcmp(argv[i], "--stress-torn") == 0) { stress_torn = true; continue; }
        if (std::strcmp(argv[i], "--stress-seed") == 0 && i + 1 < argc) { stress_seed = (unsigned) std::atoi(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--stress-warm") == 0 && i + 1 < argc) { stress_warm = std::atoi(argv[++i]); continue; }
        std::stringstream ss(argv[i]);
        std::string t;
        while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str()));
    }
    const bool a3b_kq = std::strcmp(argv[1], "--a3b-kq") == 0;
    const bool a3b_mx8 = std::strcmp(argv[1], "--a3b-mxfp8") == 0;
    const bool a3b_gsq = std::strcmp(argv[1], "--a3b-gsq") == 0;
    const bool a3b = a3b_kq || a3b_gsq || a3b_mx8 || std::strcmp(argv[1], "--a3b") == 0;
    const bool nvfp4 = (a3b && !a3b_kq && !a3b_gsq && !a3b_mx8) || std::strcmp(argv[1], "--nvfp4") == 0;
    const bool kq = a3b_kq || a3b_gsq || std::strcmp(argv[1], "--kq") == 0;
    if (a3b) { H = 2048; FF = 512; NE = 256; KK = 8; MT = K::kDmCap / 8; stress_n = 0; }
    const bool synth = nvfp4 || a3b_mx8 || kq;
    std::unique_ptr<basalt::GgufFile> gguf_p;
    if (!synth) gguf_p = std::make_unique<basalt::GgufFile>(argv[1]);
    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "device count");
    const bool two = ndev >= 2;
    std::printf("dec_moe_parity: %d device(s)%s\n", ndev, two ? " (window test on device 1)" : "");
    // the layers' formats; by default the first layer of each pair
    std::vector<std::pair<int, int>> fmt(64, {-1, -1});
    std::vector<int> auto_layers;
    if (nvfp4) { fmt[0] = {40, 40}; auto_layers.push_back(0); layers.clear(); }
    if (a3b_mx8) { fmt[0] = {46, 46}; auto_layers.push_back(0); layers.clear(); }
    if (a3b_gsq) {   // every i-quant down pair of the GSQ-RCO GGUFs at Qwen4-35B-A3B geometry
        fmt[0] = {21, 21}; fmt[1] = {22, 21}; fmt[2] = {16, 21}; fmt[3] = {17, 21}; fmt[4] = {18, 21}; fmt[5] = {29, 21};
        fmt[6] = {22, 22}; fmt[7] = {17, 22}; fmt[8] = {21, 22}; fmt[9] = {16, 22}; fmt[10] = {29, 22}; fmt[11] = {19, 22};
        fmt[12] = {22, 18}; fmt[13] = {17, 18}; fmt[14] = {18, 18}; fmt[15] = {21, 18};
        fmt[16] = {16, 17}; fmt[17] = {17, 17}; fmt[18] = {21, 17}; fmt[19] = {29, 17}; fmt[20] = {29, 16}; fmt[21] = {19, 16};
        for (int i = 0; i < 22; ++i) auto_layers.push_back(i);
        stress_n = 0;
    } else if (a3b_kq) {   // K-quant and mixed IQ pairs at Qwen4-35B-A3B geometry
        fmt[0] = {12, 13}; fmt[1] = {23, 13}; fmt[2] = {12, 14}; fmt[3] = {13, 14}; fmt[4] = {14, 14}; fmt[5] = {8, 8};
        fmt[6] = {23, 12}; fmt[7] = {12, 12}; fmt[8] = {14, 12}; fmt[9] = {13, 12}; fmt[10] = {8, 13}; fmt[11] = {13, 13};
        fmt[12] = {20, 12}; fmt[13] = {20, 13}; fmt[14] = {21, 12}; fmt[15] = {21, 13}; fmt[16] = {22, 12}; fmt[17] = {22, 13};
        fmt[18] = {18, 23};   // IQ3_XXS gate/up with IQ4_XS down (GGUF packs that mix the two)
        fmt[19] = {10, 23}; fmt[20] = {11, 23}; fmt[21] = {12, 23}; fmt[22] = {23, 23}; fmt[23] = {11, 12};   // the GSQ-RCO Q4_K_S mixes
        stress_n = 0;
        for (int i = 0; i < 24; ++i) {
            auto_layers.push_back(i);
            const auto [gt, dt] = fmt[i];
            // Q4_K, Q5_K and IQ4_XS down require whole 256-value blocks on every path.
            if (dt != GGML_TYPE_Q4_K && dt != GGML_TYPE_Q5_K && dt != GGML_TYPE_IQ4_XS) continue;
            if (K::dec_moe_formats_ok(gt, dt, 2560, 640, -1, true) ||
                K::dec_moe_formats_ok(gt, dt, 2560, 640, -1, false) ||
                K::dec_moe_glue_ok(K::native_expert_layout(gt, dt, 2560, 640))) {
                std::printf("refusal check failed: gate/up %d, down %d must not be accepted at 2560 x 640\n", gt, dt);
                ++g_fail;
            }
        }
    } else if (kq) {
        fmt[0] = {12, 7}; fmt[1] = {12, 8}; fmt[2] = {13, 8}; fmt[3] = {8, 8}; fmt[4] = {14, 8};
        fmt[5] = {16, 6}; fmt[6] = {22, 6}; fmt[7] = {18, 6}; fmt[8] = {23, 6};
        fmt[9] = {21, 8}; fmt[10] = {23, 8};
        fmt[11] = {22, 7}; fmt[12] = {18, 7}; fmt[13] = {21, 7};
        auto_layers = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}; stress_n = 0;
    }
    for (int l = 0; !synth && l < 64; ++l) {
        const basalt::GgufFile& gguf = *gguf_p;
        const auto* g = gguf.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const auto* d = gguf.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        if (!g || !d) continue;
        fmt[l] = {(int) g->type, (int) d->type};
        bool seen = false;
        for (int a : auto_layers) seen |= fmt[a] == fmt[l];
        if (!seen) auto_layers.push_back(l);
    }
    if (layers.empty()) layers = auto_layers;
    if (stress_n > 0) {   // the first listed layer only
        if (!two || fmt[layers[0]].first < 0) { std::fprintf(stderr, "--stress: two cards and a layer with experts\n"); return 2; }
        stress(gguf_p.get(), layers[0], fmt[layers[0]].first, fmt[layers[0]].second, stress_n, stress_dup, stress_torn, stress_seed,
               stress_warm);
        std::printf("dec_moe_parity --stress: %s\n", g_fail ? "FAILED" : "no hang, bitwise equal");
        return g_fail ? 1 : 0;
    }

    cudaStream_t s0, s1 = nullptr;
    ck(cudaSetDevice(0), "dev0");
    ck(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "stream");
    if (two) {
        ck(cudaSetDevice(1), "dev1");
        ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "stream");
        ck(cudaSetDevice(0), "dev0");
    }
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);

    for (int l : layers) {
        if (l < 0 || l >= 64 || fmt[l].first < 0) { std::printf("layer %d: no experts\n", l); ++g_fail; continue; }
        const int gt = fmt[l].first, dt = fmt[l].second;
        const auto L = K::native_expert_layout(gt, dt, H, FF);
        // the peer and VRAM kernels: one expert width; CUDA0's tail (route, grouped, combine): any the grouped
        // kernels take
        const bool peer_ok = K::dec_moe_formats_ok(gt, dt, H, FF), tail_ok = K::dec_moe_formats_ok(gt, dt, H, FF, -1, false);
        std::printf("layer %d: gate/up type %d, down type %d, %lld wide, %lld-wide experts, %.2f MB per expert, formats %s\n",
                    l, gt, dt, (long long) H, (long long) FF, L.bytes / 1e6,
                    peer_ok ? "covered" : tail_ok ? "covered on CUDA0 (no peer kernel)" : "NOT COVERED");
        // the pairs the peer's kernel must take too, checked against a CPU reference
        const bool ref_down = a3b_gsq || (a3b_kq && (dt == GGML_TYPE_Q4_K || dt == GGML_TYPE_Q5_K || dt == GGML_TYPE_IQ4_XS));
        if (!tail_ok || ((!a3b || ref_down) && !peer_ok)) { ++g_fail; continue; }
        // NX distinct experts' blobs; expert id e uses blob e % NX
        constexpr int NX = 48;
        std::vector<uint8_t> blobs = nvfp4 ? nvfp4_blobs(L, NX, rng) : a3b_mx8 ? mxfp8_blobs(L, NX, rng)
                                                                     : kq ? kq_blobs(L, NX, rng)
                                                                     : std::vector<uint8_t>((size_t) NX * L.bytes);
        for (int x = 0; !synth && x < NX; ++x) {
            const basalt::GgufFile& gguf = *gguf_p;
            const auto* tg = gguf.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            const auto* tu = gguf.find("blk." + std::to_string(l) + ".ffn_up_exps.weight");
            const auto* td = gguf.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            const size_t E = (size_t) ((x * 37 + 5) % NE);
            uint8_t* b = blobs.data() + (size_t) x * L.bytes;
            std::memcpy(b, gguf.tensor_data(*tg) + E * L.up_off, L.up_off);
            std::memcpy(b + L.up_off, gguf.tensor_data(*tu) + E * L.up_off, L.up_off);
            std::memcpy(b + L.down_off, gguf.tensor_data(*td) + E * (L.bytes - L.down_off), L.bytes - L.down_off);
        }
        std::vector<float> x((size_t) MT * H);
        for (auto& v : x) v = nd(rng);

        Dev dv[2];
        for (int d = 0; d < (two ? 2 : 1); ++d) {
            ck(cudaSetDevice(d), "dev");
            dv[d].blob = dmal<uint8_t>(blobs.size());
            ck(cudaMemcpy(dv[d].blob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "blobs");
            dv[d].x = dmal<float>(x.size());
            ck(cudaMemcpy(dv[d].x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
            dv[d].xq = dmal<uint8_t>((size_t) MT * H / 32 * 36);
            K::quantize_q8_1_rows(dv[d].x, MT, H, dv[d].xq, nullptr);
            dv[d].scr = dmal<uint8_t>(K::native_expert_scratch_bytes(K::kDmCap, FF));
            dv[d].scr2 = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes((int) H, (int) FF));
            dv[d].out = dmal<float>((size_t) K::kDmCap * H);
            dv[d].out2 = dmal<float>((size_t) K::kDmCap * H);
        }
        ck(cudaSetDevice(0), "dev0");

        // ---- peer math: groups of 1..8 entries, scattered destinations
        if (!peer_ok) std::printf("  peer math, two-card window: skipped (their kernels take experts up to 640 wide, in 32-value steps)\n");
        for (int d = 0; peer_ok && d < (two ? 2 : 1); ++d) {
            ck(cudaSetDevice(d), "dev");
            Groups G;
            const int sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2};
            int e = 0;
            std::vector<int> perm(K::kDmCap);
            for (int i = 0; i < K::kDmCap; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            std::vector<int> rows;
            for (int g = 0; g < 10; ++g) {
                G.ptr.push_back((unsigned long long) (dv[d].blob + (size_t) ((g * 5 + 1) % NX) * L.bytes));
                G.start.push_back(e);
                for (int j = 0; j < sizes[g]; ++j, ++e) {
                    G.tok.push_back((g + 3 * j) % MT);
                    G.dst.push_back(perm[e]);
                    rows.push_back(perm[e]);
                }
            }
            G.start.push_back(e);
            G.upload();
            const cudaStream_t s = d ? s1 : s0;
            ck(cudaMemsetAsync(dv[d].out, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
            ck(cudaMemsetAsync(dv[d].out2, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
            K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, K::kDmCap, K::kDmCap, dv[d].xq,
                                     dv[d].scr, dv[d].out, s);
            K::dec_moe_peer_math_test(L, G.d_ptr, G.d_start, (int) G.ptr.size(), G.d_tok, G.d_dst, dv[d].xq, dv[d].scr2,
                                      dv[d].out2, s);
            ck(cudaStreamSynchronize(s), "peer math");
            const auto a = down(dv[d].out, (size_t) K::kDmCap * H), b = down(dv[d].out2, (size_t) K::kDmCap * H);
            report(d ? "peer math (device 1)" : "peer math (device 0)", l, ndiff_rows(a, b, rows), rows.size() * H);
            if (nvfp4 && a3b) {
                // Same experts and destinations, with the small window's gate/up dispatch. Group sizes span 1..8.
                ck(cudaMemsetAsync(dv[d].out, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
                K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, 64, 64, dv[d].xq,
                                         dv[d].scr, dv[d].out, s);
                ck(cudaStreamSynchronize(s), "paired gate/up");
                const auto paired = down(dv[d].out, (size_t) K::kDmCap * H);
                report("gate/up pairs vs wide window", l, ndiff_rows(a, paired, rows), rows.size() * H);
            }
            {   // groups past the rows a tile holds (the persistent kernel runs them in tiles), up to a group of 64
                Groups W;
                const int wsizes[] = {13, 16, 25, 32, 40, 64};
                int we = 0;
                std::vector<int> wrows;
                for (int g = 0; g < 6; ++g) {
                    W.ptr.push_back((unsigned long long) (dv[d].blob + (size_t) ((g * 7 + 2) % NX) * L.bytes));
                    W.start.push_back(we);
                    for (int j = 0; j < wsizes[g]; ++j, ++we) {
                        W.tok.push_back((g + 5 * j) % MT);
                        W.dst.push_back(perm[we]);
                        wrows.push_back(perm[we]);
                    }
                }
                W.start.push_back(we);
                W.upload();
                ck(cudaMemsetAsync(dv[d].out, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
                ck(cudaMemsetAsync(dv[d].out2, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
                K::native_expert_grouped(L, W.d_ptr, W.d_start, W.d_n, W.d_dst, W.d_tok, K::kDmCap, K::kDmCap, dv[d].xq,
                                         dv[d].scr, dv[d].out, s);
                K::dec_moe_peer_math_test(L, W.d_ptr, W.d_start, (int) W.ptr.size(), W.d_tok, W.d_dst, dv[d].xq,
                                          dv[d].scr2, dv[d].out2, s);
                ck(cudaStreamSynchronize(s), "wide peer math");
                const auto wa = down(dv[d].out, (size_t) K::kDmCap * H), wb = down(dv[d].out2, (size_t) K::kDmCap * H);
                report(d ? "peer math, wide groups (device 1)" : "peer math, wide groups (device 0)", l,
                       ndiff_rows(wa, wb, wrows), wrows.size() * H);
            }
            const bool iq_ref = kq && ((dt == GGML_TYPE_Q5_1 &&
                                        (gt == GGML_TYPE_IQ2_S || gt == GGML_TYPE_IQ3_XXS || gt == GGML_TYPE_IQ3_S)) ||
                                       (a3b_kq && dt == GGML_TYPE_Q4_K));
            if (d == 0 && (iq_ref || ref_down || (nvfp4 && a3b))) {
                const auto xq = down(static_cast<const uint8_t*>(dv[d].xq), (size_t) MT * H / 32 * 36);
                check_iq_q5_reference(L, blobs, xq, G, b, l, dv[d].blob);

                // Compute the same entries as singleton groups, preserving their activations and destinations.
                std::vector<unsigned long long> singleton_ptrs(e);
                std::vector<int32_t> singleton_starts(e + 1);
                for (size_t group = 0; group < G.ptr.size(); ++group) {
                    for (int i = G.start[group]; i < G.start[group + 1]; ++i) {
                        singleton_ptrs[i] = G.ptr[group];
                        singleton_starts[i] = i;
                    }
                }
                singleton_starts[e] = e;
                ck(cudaMemcpy(G.d_ptr, singleton_ptrs.data(), singleton_ptrs.size() * sizeof(singleton_ptrs[0]),
                              cudaMemcpyHostToDevice), "singleton pointers");
                ck(cudaMemcpy(G.d_start, singleton_starts.data(), singleton_starts.size() * sizeof(singleton_starts[0]),
                              cudaMemcpyHostToDevice), "singleton starts");
                ck(cudaMemsetAsync(dv[d].out2, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
                K::dec_moe_peer_math_test(L, G.d_ptr, G.d_start, e, G.d_tok, G.d_dst, dv[d].xq, dv[d].scr2, dv[d].out2, s);
                ck(cudaStreamSynchronize(s), "singleton peer math");
                const auto singleton = down(dv[d].out2, (size_t) K::kDmCap * H);
                report("peer math (alone vs group)", l, ndiff_rows(b, singleton, rows), rows.size() * H);
                if (ref_down || (nvfp4 && a3b)) {
                    // the same entries, written to other rows: a token's row does not follow its place in the window
                    std::vector<int32_t> shifted((size_t) e);
                    for (int i = 0; i < e; ++i) shifted[(size_t) i] = (G.dst[(size_t) i] + 17) % (int) K::kDmCap;
                    ck(cudaMemcpy(G.d_dst, shifted.data(), shifted.size() * 4, cudaMemcpyHostToDevice), "shift dst");
                    ck(cudaMemsetAsync(dv[d].out2, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
                    K::dec_moe_peer_math_test(L, G.d_ptr, G.d_start, e, G.d_tok, G.d_dst, dv[d].xq, dv[d].scr2,
                                              dv[d].out2, s);
                    ck(cudaStreamSynchronize(s), "shifted peer math");
                    const auto moved = down(dv[d].out2, (size_t) K::kDmCap * H);
                    size_t differ = 0;
                    for (int i = 0; i < e; ++i)
                        for (int64_t c = 0; c < H; ++c)
                            differ += std::memcmp(&b[(size_t) G.dst[(size_t) i] * H + c],
                                                  &moved[(size_t) shifted[(size_t) i] * H + c], 4) != 0;
                    report("peer math (other row)", l, differ, (size_t) e * H);
                }
            }
        }
        ck(cudaSetDevice(0), "dev0");

        // ---- route + tail on CUDA0, T = 1, 3, 8 (--a3b: up to the 32 rows of top-8 the tables hold)
        int32_t* d_res0 = dmal<int32_t>(NE);
        int32_t* d_res1 = dmal<int32_t>(NE);
        std::vector<int32_t> res0(NE), res1(NE);
        for (int e = 0; e < NE; ++e) {
            const int r = (int) (rng() % 8);
            res0[e] = r < 6 ? e % NX : -1;            // the slot = the blob
            res1[e] = r == 6 ? e % NX : -1;
        }
        if (a3b) { res0[7] = 7 % NX; res1[7] = -1; }   // the expert every token routes to is CUDA0's
        ck(cudaMemcpy(d_res0, res0.data(), NE * 4, cudaMemcpyHostToDevice), "res");
        ck(cudaMemcpy(d_res1, res1.data(), NE * 4, cudaMemcpyHostToDevice), "res");
        K::DmPlan* d_plan = dmal<K::DmPlan>(1);
        void* d_xq2 = dmal<uint8_t>((size_t) MT * H / 32 * 36);
        int32_t* d_ids = dmal<int32_t>(K::kDmCap);
        float* d_w = dmal<float>(K::kDmCap);
        float* d_sh = dmal<float>((size_t) MT * H);
        float* d_bo = dmal<float>((size_t) MT * H);
        float* d_bo2 = dmal<float>((size_t) MT * H);
        float* d_parts = dmal<float>((size_t) K::kDmCap * H);
        float* d_hit = dmal<float>((size_t) K::kDmCap * H);
        unsigned int* d_ctr = dmal<unsigned int>(4);
        constexpr int RINGS = 48;
        K::DmRing* h_rings = hmap<K::DmRing>(RINGS);
        float* h_x = hmap<float>((size_t) RINGS * MT * H);
        uint8_t* h_xq = hmap<uint8_t>((size_t) RINGS * MT * H / 32 * 36);
        uint32_t* h_words = hmap<uint32_t>(64);   // [0] host seq [16] peer seq [32] peer done [48] host flag
        float* h_cpu = hmap<float>((size_t) K::kDmCap * H);
        float* h_peer = hmap<float>((size_t) K::kDmCap * H);
        float* h_ymiss = hmap<float>((size_t) K::kDmCap * H);
        const size_t xq_stride = (size_t) MT * H / 32 * 36;
        const std::vector<int> Ts = a3b ? std::vector<int>{1, 3, 8, 9, 12, 16, 24, 32} : std::vector<int>{1, 3, 8};
        LayerCase c{.bench = bench, .a3b = a3b, .s0 = s0, .s1 = s1, .rng = rng, .nd = nd, .l = l, .L = L,
                    .peer_ok = peer_ok, .blobs = blobs, .x = x, .dv = dv, .d_res0 = d_res0, .d_res1 = d_res1, .res0 = res0, .res1 = res1,
                    .d_plan = d_plan, .d_xq2 = d_xq2, .d_ids = d_ids, .d_w = d_w, .d_sh = d_sh, .d_bo = d_bo, .d_bo2 = d_bo2, .d_parts = d_parts,
                    .d_hit = d_hit, .d_ctr = d_ctr, .h_rings = h_rings, .h_x = h_x, .h_xq = h_xq, .h_words = h_words,
                    .h_cpu = h_cpu, .h_peer = h_peer, .h_ymiss = h_ymiss, .xq_stride = xq_stride};
        for (int T : Ts) {
            window_checks(c, T);
        }

        // ---- the window on two cards
        if (two && peer_ok) {
            two_card_checks(c);
        }
        for (int d = 0; d < (two ? 2 : 1); ++d) {
            ck(cudaSetDevice(d), "dev");
            ck(cudaDeviceSynchronize(), "sync");
            cudaFree(dv[d].blob);
        }
        ck(cudaSetDevice(0), "dev0");
    }
    std::printf("dec_moe_parity: %s\n", g_fail ? "FAILED" : "all bitwise equal");
    return g_fail ? 1 : 0;
}
