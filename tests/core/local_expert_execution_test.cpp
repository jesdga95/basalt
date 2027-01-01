#include "basalt/core/local_expert_execution.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {
using namespace basalt;
using Status = core::ExpertExecutionStatus;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
bool cuda_ok(cudaError_t e, const char* what) {
    check(e == cudaSuccess, what);
    if (e != cudaSuccess) std::printf("CUDA: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}
}  // namespace

int main(int argc, char** argv) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) return 77;
    constexpr int dim = 256, experts = 16, q4k = 12;
    const auto layout = kernels::native_expert_layout(q4k, q4k, dim, dim);
    const std::string path = argc > 1 ? argv[1] : std::string(BASALT_TEST_TMPDIR) + "/local_expert_execution_test.bin";
    std::vector<uint8_t> weights(experts * layout.bytes, 0);
    auto* file = platform::open_file_utf8(path, "wb");
    if (!file) return 1;
    check(std::fwrite(weights.data(), 1, weights.size(), file) == weights.size(), "write zero-weight fixture");
    std::fclose(file);
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) return 1;
    float *x = nullptr, *rows = nullptr, *device_rows = nullptr;
    uint32_t *word = nullptr, *device_word = nullptr;
    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaHostAlloc(&x, dim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable), "activation buffer") ||
        !cuda_ok(cudaHostAlloc(&rows, dim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable), "output buffer") ||
        !cuda_ok(cudaHostAlloc(&word, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable), "completion word") ||
        !cuda_ok(cudaHostGetDevicePointer(&device_word, word, 0), "mapped word") ||
        !cuda_ok(cudaMalloc(&device_rows, dim * sizeof(float)), "consumer buffer") ||
        !cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "main stream")) return 1;
    std::fill_n(x, dim, 1.f);
    *word = 0;
    // Load the wait kernel before queuing any host-dependent wait on this stream.
    kernels::wait_flag_ge(device_word, 0, stream);
    cuda_ok(cudaStreamSynchronize(stream), "wait kernel preload");
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "local executor";
    spec.n_layers = 1;
    spec.n_expert = experts;
    spec.top_k = 1;
    spec.n_embd = dim;
    spec.n_ff = dim;
    spec.layers.push_back({q4k, q4k, 0, layout.bytes, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, weights.size());
    spec.diag_tier_ram = 2;
    spec.diag_tier_vram = 0;
    spec.min_copy_slots = 0;
    {
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        std::string err;
        bool opened = tier.open({}, rows, plan, err);
        if (opened) { core::Loader loader; opened = loader.run(plan, err) && tier.attach(err); }
        if (!opened) { std::printf("open: %s\n", err.c_str()); return 1; }
        core::ExpertCompletion completion;
        uint32_t sequence = 0;
        for (int mode = 0; mode < 5; ++mode) {
            const int32_t expert = 8 + mode;
            core::ExpertBatch<8, 8> batch;
            core::ExpertTier::Lookup lookup;
            check(batch.group(&expert, 1, 1, experts, err), "route one expert");
            std::fill_n(rows, dim, -99.f);
            {
                core::LocalExpertExecution local(tier, nullptr, stream, 0, x, lookup, batch.uses.data(), rows);
                core::ExpertExecution execution(completion, local);
                tier.begin_token();
                check(local.lookup(&expert, 1, err), "file-backed lookup");
                check(lookup.reading[0], "fixture starts a cold expert read");
                local.reading(true);
                if (mode >= 2) {
                    check(tier.await_reads(err), "make CPU job available");
                    lookup.reading[0] = false;
                    local.reading(false);
                    local.start_cpu();
                }
                local.join_word(word, ++sequence);
                kernels::wait_flag_ge(device_word, sequence, stream);
                cuda_ok(cudaMemcpyAsync(device_rows, rows, dim * sizeof(float), cudaMemcpyHostToDevice, stream),
                        "enqueue consumer behind completion");
                if (mode == 0 || mode == 2) check(execution.finish(err), "normal file/CPU completion");
                if (mode == 4) {
                    err = "injected submission error";
                    check(!execution.fail(err) && err == "injected submission error", "failure preserves its original error");
                }
                // Modes 1/3 leave through the scope while a file read/CPU batch and GPU consumer are in flight.
            }
            const bool cancelled = mode == 1 || mode == 3;
            check(completion.snapshot().status == (mode == 4 ? Status::Failed : cancelled ? Status::Cancelled : Status::Succeeded), "terminal status");
            if (cancelled || mode == 4) cuda_ok(cudaStreamQuery(stream), "cancel/failure drains queued main consumer before reuse");
            cuda_ok(cudaStreamSynchronize(stream), "main stream joined");
            if (!cancelled && mode != 4) {
                std::vector<float> got(dim);
                cuda_ok(cudaMemcpy(got.data(), device_rows, dim * sizeof(float), cudaMemcpyDeviceToHost), "consumer output");
                check(std::all_of(got.begin(), got.end(), [](float value) { return value == 0.f; }), "zero expert output");
            }
        }
        if (cards >= 2) {
            core::PeerExperts peer;
            check(peer.open_plain(1, 1, experts, dim, dim, rows, err), "peer without resident slots");
            for (int mode = 0; mode < 3; ++mode) {
                core::ExpertBatch<8, 8> batch;
                core::ExpertTier::Lookup lookup;
                {
                    core::LocalExpertExecution local(tier, &peer, stream, 0, x, lookup, batch.uses.data(), rows);
                    core::ExpertExecution execution(completion, local);
                    check(local.arm_peer(layout, x, 1, 1, 1, err), "arm empty peer share");
                    if (mode) check(peer.raise(0, nullptr, nullptr, err), "raise empty plan");
                    local.join_word(word, ++sequence);
                    kernels::wait_flag_ge(device_word, sequence, stream);
                    if (mode == 2) check(execution.finish(err), "empty peer completion joins its input readers");
                }
                check(!peer.armed() && peer.prepare_for_copy_pump(err), "peer drained after abandon/empty completion");
                if (mode != 2) cuda_ok(cudaStreamQuery(stream), "peer cancellation releases main wait");
                cuda_ok(cudaStreamSynchronize(stream), "empty peer main stream");
            }
        } else std::printf("SKIP peer cases: second GPU unavailable\n");
    }
    cudaFree(device_rows);
    cudaFreeHost(word);
    cudaFreeHost(rows);
    cudaFreeHost(x);
    cudaStreamDestroy(stream);
    platform::close_fd(fd);
    std::printf("local expert execution: %d failures\n", failures);
    return failures ? 1 : 0;
}
