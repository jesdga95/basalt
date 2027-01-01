// Once per model load, before decode graphs are captured.
#include "models/mistral5/model.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/peer_projection.hpp"

#include <utility>

namespace basalt::models::mistral5::asym {
// Time on the primary timeline, including the hand-off and the read back from mapped memory.
// These buffers are private to attach. No request, KV, expert placement or graph is used for calibration.
namespace {
struct Probe {
    cudaEvent_t begin = nullptr, end = nullptr;
    float* output = nullptr;
    uint8_t* codes = nullptr;
    uint8_t* temp = nullptr;
    ~Probe() {
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (output) cudaFree(output);
        if (codes) cudaFree(codes);
    }
    std::vector<uint8_t> snapshot(int count) const {
        std::vector<uint8_t> bytes(count * sizeof(float));
        check(cudaMemcpy(bytes.data(), output, bytes.size(), cudaMemcpyDeviceToHost), "probe snapshot");
        return bytes;
    }
    template<class F> float time(cudaStream_t stream, F work) {
        check(cudaEventRecord(begin, stream), "sample start");
        for (int i = 0; i < 8; ++i) work(i);
        check(cudaEventRecord(end, stream), "sample end");
        check(cudaEventSynchronize(end), "sample sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, begin, end), "sample elapsed");
        return ms;
    }
};
}  // namespace

// Warm only the primary's GDP prefix in the mapped merge after sparse attention.
Mx8 Stripe::next_gdp_prefix(const Mistral5Model& m, int rows, size_t bi) const {
    if ((rows != 3 && rows != 4)) return {};
    const auto& f = m.flags();
    if (m.adapters() || !automatic_vram_placement(f.expert_cache, f.diag_tier_frozen, f.diag_tier_vram, f.diag_tier_ram))
        return {};
    const auto& blocks = m.blocks();
    if (bi + 1 >= blocks.size() || blocks[bi + 1].b.kind != Kind::Gdp) return {};
    Mx8 in = blocks[bi + 1].gdp.in;
    if (!in.w || in.paired || in.K != asym::input || in.rows != 18432) return {};
    // Keep local-only profiles as controls. Never read the helper suffix or a partial tile.
    const int suffix = helper_rows(in.w, rows);
    if (suffix <= 0 || suffix >= in.rows || suffix % 16) return {};
    in.rows = std::min<int64_t>(in.rows - suffix, 2048);
    return in;
}

// The projection buffers stay live even when no vocabulary split wins.
void Stripe::release_vocab() noexcept {
    if (!vocab) return;
    {
        core::OnDevice on(helper);
        if (aux) cudaFree(std::exchange(aux, nullptr));
        cudaFree(std::exchange(vocab, nullptr));
    }
    if (collect) {
        cudaStreamSynchronize(collect);
        cudaStreamDestroy(std::exchange(collect, nullptr));
    }
    if (collected) cudaEventDestroy(std::exchange(collected, nullptr));
    if (transit) cudaFreeHost(std::exchange(transit, nullptr));
    scores = nullptr;
    kept = 0;
}

void Stripe::prepare_vocab(const Mistral5Model& m) {
    if (!m.vproxy() || !m.vhead_scratch()) return;
    const auto& head = m.head();
    constexpr size_t proxy_row = K / 4 + K / 16;
    if (head.paired || !head.w || head.K != K || head.rows < 65536 || head.rows > 1048576 || head.rows % 2048) return;
    kernels::PdlScope plain(false);
    const int v = (int)head.rows;
    {
        core::OnDevice on(helper);
        size_t free, total;
        // A peer-only build for an older GPU includes the projection kernel,
        // but the vocabulary kernels are compiled for the main architecture.
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, helper), "vocab helper architecture");
        if (!core::cuda_cc_is_ours(prop.major, prop.minor)) return;
        check(cudaMemGetInfo(&free, &total), "vocab headroom");
        constexpr size_t margin = 640ull << 20;
        if (free <= margin) return;
        kept = int(std::min<size_t>(v / 2, (free - margin) / (proxy_row + cap * sizeof(float)))) / 2048 * 2048;
        if (kept < 16384) return;
        allocate(cudaMalloc(&vocab, size_t(kept) * proxy_row), "vocab suffix");
        allocate(cudaMalloc(&aux, kernels::mx_vhead_scratch_bytes()), "helper histogram");
        check(cudaMemsetAsync(aux, 0, kernels::mx_vhead_scratch_bytes(), compute), "zero helper histogram");

    }
    allocate(cudaStreamCreateWithFlags(&collect, cudaStreamNonBlocking), "readout copy stream");
    allocate(cudaEventCreateWithFlags(&collected, cudaEventDisableTiming), "readout joined");
    allocate(cudaHostAlloc(&transit, cap * kept * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "vocab staging");
    {
        core::OnDevice on(helper);
        check(cudaHostGetDevicePointer(&scores, transit, 0), "map score mirror");
    }
    std::vector<uint8_t> copy(size_t(kept) * proxy_row);
    const size_t codes = K / 4, scales = K / 16;
    check(cudaMemcpy(copy.data(), m.vproxy() + size_t(v-kept) * codes, kept * codes, cudaMemcpyDeviceToHost), "vocab codes");
    check(cudaMemcpy(copy.data() + kept * codes, m.vproxy() + v * codes + (v-kept) * scales, kept * scales,
                     cudaMemcpyDeviceToHost), "vocab scales");
    {
        core::OnDevice on(helper);
        check(cudaMemcpy(vocab, copy.data(), copy.size(), cudaMemcpyHostToDevice), "vocab mirror");
        check(cudaStreamSynchronize(nullptr), "vocab upload");
    }
    Probe p;
    allocate(cudaEventCreate(&p.begin), "readout begin");
    allocate(cudaEventCreate(&p.end), "readout end");
    allocate(cudaMalloc(&p.output, cap * v * sizeof(float)), "readout probe");
    allocate(cudaMalloc(&p.codes, cap * qbytes), "readout codes");
    std::vector<float> signal(K * cap);
    for (size_t i = 0; i < signal.size(); ++i) signal[i] = float(int((i * 197) % 257) - 128) / 128.f;
    check(cudaMemcpy(p.output, signal.data(), signal.size() * sizeof(float), cudaMemcpyHostToDevice), "readout signal");
    kernels::native_quantize_q8_1(p.output, p.codes, K, cap, edge);
    for (int cols = 1; cols <= cap; ++cols) {
        auto run = [&](int) {
            if (share_vocab(cols)) readout(m, p.codes, p.output, cols, kVheadDepth, edge, true);
            else kernels::mx_vhead_score(m.vproxy(), p.codes, p.output, K, v, cols, m.vhead_scratch(), edge, nullptr, 0, kVheadDepth);
        };
        auto measure = [&]() {
            Samples s{};
            for (float& x : s) x = p.time(edge, run);
            return median(s) / 8;
        };
        const float local = measure();
        auto snapshot = [&]() {
            auto bytes = p.snapshot(cols * v);
            const size_t n = bytes.size();
            bytes.resize(n + cols * sizeof(float));
            check(cudaMemcpy(bytes.data() + n, kernels::mx_vhead_cutoffs(m.vhead_scratch()), cols * sizeof(float),
                             cudaMemcpyDeviceToHost), "probe cutoffs");
            return bytes;
        };
        const auto golden = snapshot();
        int chosen = 0;
        float best = local;
        for (int part = 1; part <= 6; ++part) {
            int n = (kept * (part + 4) / 16) / 2048 * 2048;
            if (n == 0 || n == send[cols - 1]) continue;
            send[cols - 1] = n;
            // Do not allow a stale last column to pass the parity test.
            check(cudaMemsetAsync(p.output, 0xff, size_t(cols) * v * sizeof(float), edge), "poison output");
            const float ms = measure();
            const bool exact = snapshot() == golden;
            basalt::log::info("basalt mistral5", "peer score test cols=%d n=%d ms=%.4f exact=%d", cols,n,ms,int(exact));
            if (ms < best && use_helper(local, ms) && exact) {
                best = ms; chosen = n;
            }
        }
        send[cols - 1] = chosen;
        basalt::log::info("basalt mistral5", "peer proxy cols=%d cap=%d chosen=%d local=%.4f ms result=%.4f ms",
                          cols, kept, chosen, local, best);
    }
}

bool Stripe::calibrate(const Mistral5Model& model, const std::vector<const uint8_t*>& sources) {
    kernels::PdlScope plain(false);
    Probe probe;
    allocate(cudaEventCreate(&started), "feedback start");
    allocate(cudaEventCreate(&finished), "feedback end");
    allocate(cudaEventCreate(&probe.begin), "probe begin");
    allocate(cudaEventCreate(&probe.end), "probe end");
    allocate(cudaMalloc(&probe.output, cap * N * sizeof(float)), "probe output");
    allocate(cudaMalloc(&probe.codes, cap * qbytes * 5), "probe codes");
    probe.temp = probe.codes + cap * qbytes;
    std::vector<float> signal(K * cap);
    for (size_t i = 0; i < signal.size(); ++i) signal[i] = float(int((i * 73) % 257) - 128) / 128.f;
    check(cudaMemcpy(probe.output, signal.data(), signal.size() * sizeof(float), cudaMemcpyHostToDevice), "probe input");
    kernels::native_quantize_q8_1(probe.output, probe.codes, K, cap, edge);
    check(cudaStreamSynchronize(edge), "probe quantization");
    check(cudaMemcpy(hx, probe.codes, cap * qbytes, cudaMemcpyDeviceToHost), "probe mirror");

    std::array<const BlockWeights*, 4> mlp{};
    int count = 0;
    for (const auto& b : model.blocks())
        if (b.b.kind == Kind::Mlp) mlp[count++] = &b;
    bool active = false;
    for (int rows = 1; rows <= cap; ++rows) {
        const auto project = [&](int n, int phase) {
            return probe.time(edge, [&](int i) {
                const auto* w = sources[phase * 8 + i];
                if (!n) {
                    kernels::native_mxfp8_mmvq(w, probe.codes, probe.output, K, N, rows, edge);
                    return;
                }
                check(cudaEventRecord(sent, edge), "probe publish");
                {
                    core::OnDevice on(helper);
                    check(cudaStreamWaitEvent(compute, sent), "probe activation");
                    helper_grid(x1, dx, far.at(w) + (size_t)(take - n) * rowbytes, y1, n, rows, compute);
                    check(cudaEventRecord(computed, compute), "probe result");
                }
                four_grid(w, probe.codes, probe.output, N - n, N, rows, edge);
                check(cudaStreamWaitEvent(edge, computed), "probe reply");
                move_rows(y0, probe.output + N - n, n * 4, N * 4, rows, edge);
            });
        };
        const auto feed = [&](bool share) {
            return probe.time(edge, [&](int i) {
                const auto& b = *mlp[i % mlp.size()];
                if (share) {
                    dense(b.up, b.down, probe.codes, probe.temp, probe.output, rows, model.geo().clamp, edge);
                    return;
                }
                kernels::native_mxfp8_mmvq_relu2_q8_1(b.up.w, probe.codes, probe.temp, K, 4 * K, rows, model.geo().clamp, edge);
                kernels::native_mxfp8_paired_mmvq(b.down.w, probe.temp, probe.output, 4 * K, rows, edge);
            });
        };
        // Warm both devices, reverse sweep order and rotate the weights to avoid timing one cached matrix.
        project(0, 3);
        project(take, 3);
        feed(false);
        feed(true);
        Samples local{}, dense_local{}, dense_shared{};
        std::array<Samples, cuts> cost{};
        for (int r = 0; r < 3; ++r) {
            if (r != 1) local[r] = project(0, r);
            for (int j = 0; j < cuts; ++j) {
                const int i = r == 1 ? cuts - j - 1 : j;
                if (cut(i) <= take) cost[i][r] = project(cut(i), r);
            }
            if (r == 1) local[r] = project(0, r);
            dense_local[r] = feed(false);
            dense_shared[r] = feed(true);
        }
        Profile profile;
        profile.local = median(local);
        for (int i = 0; i < cuts; ++i) profile.split[i] = median(cost[i]);
        auto& d = plan[rows - 1];
        d = {profile.choose(false), profile.choose(true), use_helper(median(dense_local), median(dense_shared))};
        // Repeat the winning cuts outside the timed interval. Check the last product using
        // real weights and the actual mapped return path, with no local result left in its place.
        const auto clear = [&] {
            check(cudaMemsetAsync(probe.output, 0xff, rows * N * sizeof(float), edge), "probe clear");
        };
        if (d.plain || d.routed) {
            project(0, 3);
            const auto reference = probe.snapshot(rows * N);
            for (int n : {d.plain, d.routed == d.plain ? 0 : d.routed}) {
                if (!n) continue;
                clear();
                project(n, 3);
                if (probe.snapshot(rows * N) == reference) continue;
                if (d.plain == n) d.plain = 0;
                if (d.routed == n) d.routed = 0;
                basalt::log::info("basalt mistral5", "peer probe mismatch rows=%d suffix=%d, keeping local", rows, n);
            }
        }
        if (d.dense) {
            feed(false);
            const auto reference = probe.snapshot(rows * K);
            clear();
            feed(true);
            d.dense = probe.snapshot(rows * K) == reference;
            if (!d.dense) basalt::log::info("basalt mistral5", "peer dense probe mismatch rows=%d, keeping local", rows);
        }
        int light = 0;
        if (d.routed) {
            // The helper also runs experts. Test a smaller suffix on those blocks.
            for (int i = 0; i < cuts && cut(i) * 3 <= d.routed * 2; ++i)
                if (profile.split[i] > 0) light = cut(i);
            if (light) {
                project(0, 3);
                const auto reference = probe.snapshot(rows * N);
                clear();
                project(light, 3);
                if (probe.snapshot(rows * N) != reference) light = 0;
            }
        }
        feedback[rows - 1] = Balance(d, light);
        active |= d.active();
        basalt::log::info("basalt mistral5", "peer plan rows=%d plain=%d routed=%d dense=%d cap=%d",
                          rows, d.plain, d.routed, int(d.dense), take);
    }
    return active;
}

// Timing events live outside graph capture. No device or stream synchronization in the hot path.
int Stripe::choose(int rows, uint64_t key) {
    if (measured >= 0) {
        auto status = cudaEventQuery(finished);
        if (status == cudaSuccess) {
            float ms = 0;
            check(cudaEventElapsedTime(&ms, started, finished), "window time");
            auto& prev = feedback[measured];
            const int sampled = prev.evaluating;
            if (prev.observe(variant, ms)) {
                const auto& d = prev.choices[prev.winner];
                basalt::log::info("basalt mistral5", "peer window rows=%d ms=%.3f/%.3f/%.3f/%.3f plain=%d routed=%d dense=%d",
                                  measured + 1, prev.middle(0), prev.middle(1), sampled > 2 ? prev.middle(2) : 0.f,
                                  sampled > 3 ? prev.middle(3) : 0.f, d.plain, d.routed, int(d.dense));
            }
            measured = -1;
        } else if (status != cudaErrorNotReady) {
            check(status, "window query");
        }
    }
    auto& b = feedback[rows - 1];
    const int choice = measured >= 0 ? (b.disabled ? 0 : b.winner) : b.select(key);
    plan[rows - 1] = b.choices[choice];
    return choice;
}

bool Stripe::replay(core::CapturedGraph& graph, int rows, cudaStream_t stream, std::string& err) {
    auto& b = feedback[rows - 1];
    if (measured >= 0 || !b.measuring()) return graph.launch(stream, err);
    check(cudaEventRecord(started, stream), "window start");
    if (!graph.launch(stream, err)) return false;
    check(cudaEventRecord(finished, stream), "window finish");
    measured = rows - 1;
    variant = b.current;
    return true;
}
}  // namespace basalt::models::mistral5::asym
