// Once per model load, before decode graphs are captured.
#include "models/mistral5/model.hpp"
#include "models/mistral5/peer_projection.hpp"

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
        auto& balance = feedback[rows - 1];
        balance.choices[0] = d;
        if (d.routed) {
            // The helper also runs experts. Test a smaller suffix on those blocks.
            int light = 0;
            for (int i = 0; i < cuts && cut(i) * 3 <= d.routed * 2; ++i)
                if (profile.split[i] > 0) light = cut(i);
            if (light) {
                project(0, 3);
                const auto reference = probe.snapshot(rows * N);
                clear();
                project(light, 3);
                if (probe.snapshot(rows * N) != reference) light = 0;
            }
            balance.add({d.plain, light, d.dense});
        }
        balance.add({});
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
            if (prev.observe(variant, ms)) {
                const auto& d = prev.choices[prev.winner];
                basalt::log::info("basalt mistral5", "peer window rows=%d ms=%.3f/%.3f/%.3f plain=%d routed=%d dense=%d",
                                  measured + 1, prev.middle(0), prev.middle(1), prev.middle(2), d.plain, d.routed, int(d.dense));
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
