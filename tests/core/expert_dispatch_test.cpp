// tests/core/expert_dispatch_test.cpp - the verify window dispatch's exit hygiene: the expert -> job map comes
// back empty after every window, an early return included, and the device-planned branch tolerates a missing
// residency table.  CPU only: a none-layout, a source whose blobs are missing, and both windows fail before
// the pool is reached.
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <vector>

namespace {
int fail(const char* what) {
    std::fprintf(stderr, "FAIL %s\n", what);
    return 1;
}

// Every blob is missing except (0, 3): the first window builds one job before its out-of-range id fails it,
// the second fails at the first job.  Neither window reaches the pool.
struct MissingSource : basalt::core::ExpertSource {
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        static const uint8_t held[16] = {};
        return (layer == 0 && expert == 3) ? held : nullptr;
    }
};

// Pinned expert without a mapped device alias: must NOT be scheduled for PCIe fetch (no null ptr2).
struct UnmappedPinnedSource : basalt::core::ExpertSource {
    uint8_t host[16] = {};
    int host_reads = 0;
    const uint8_t* blob(int64_t, int64_t e) override {
        if (e != 2) return nullptr;
        ++host_reads;
        return host;
    }
    bool pinned(int64_t, int64_t e) const override { return e == 2; }
    bool pcie_layer(int64_t) const override { return true; }
    const uint8_t* device_alias(int64_t, int64_t) const override { return nullptr; }
};

bool job_of_clean(const basalt::core::ExpertDispatch& d) {
    return d.job_of.size() == (size_t) d.n_expert &&
           std::all_of(d.job_of.begin(), d.job_of.end(), [](int16_t j) { return j == -1; });
}
}  // namespace

int main() {
    using basalt::core::ExpertDispatch;
    constexpr int64_t kNE = 8, kLayers = 2;
    basalt::kernels::cpu::expert_layout_none(kLayers);
    std::vector<float> x(8, 0.5f), out(8, 0.0f);
    MissingSource src;

    // window 1: a valid id whose job is built, then an out-of-range one - the window fails mid-build.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        const int32_t ids[2] = {3, 99};
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 2, 1, out.data());
        if (!d.failed || d.fail_layer != 0 || d.fail_expert != 99) return fail("the out-of-range id");
        if (!job_of_clean(d)) return fail("job_of after the early return");
    }

    // window 2, same object with the failure cleared: a device plan and no residency table.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 1;
        d.src = &src;
        std::vector<int32_t> counts(4), start(3), dst(2), tok(2), start2(2);
        std::vector<unsigned long long> ptr(2), ptr2(2);
        basalt::core::GpuPlanSink sink;
        sink.counts = counts.data();
        sink.start = start.data();
        sink.dst = dst.data();
        sink.tok = tok.data();
        sink.ptr = ptr.data();
        sink.ptr2 = ptr2.data();
        sink.start2 = start2.data();
        sink.staging_cap = 0;
        sink.cap = 2;
        d.plan = &sink;
        const int32_t ids[1] = {5};
        d.usage.resize(kLayers * kNE);
        if (d.usage_weight != 1.0f) return fail("ordinary routing weight");
        d.usage_weight = 0.5f;
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 1, out.data());
        if (d.usage[kNE + 5] != 0.5f) return fail("one weighted route at its layer and expert");
        if (!d.failed || d.fail_layer != 1 || d.fail_expert != 5) return fail("the missing blob under a plan");
        if (!job_of_clean(d)) return fail("job_of after the second early return");
    }

    // window 3: the widest window the verifier holds (every row of it, 10 routed experts a row) is inside the dispatch's tables:
    // it gets as far as the first missing blob, and one row more is refused for the tables.
    {
        constexpr int64_t kRows = basalt::kernels::kVerifyMaxT, kK = 10;
        const int64_t H = std::max<int64_t>(1, (int64_t) basalt::kernels::cpu::expert_layout().fmt[0].n_embd);
        std::vector<float> xw((size_t) ((kRows + 1) * H), 0.5f);
        std::vector<float> ow((size_t) ((kRows + 1) * kK * H), 0.0f);
        std::vector<int32_t> ids((size_t) ((kRows + 1) * kK), 5);
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        basalt::core::expert_pool_dispatch_multi(d, xw.data(), ids.data(), kRows, kK, ow.data());
        if (!d.failed || d.fail_expert != 5) return fail("the widest window reaches the dispatch");
        if (!job_of_clean(d)) return fail("job_of after the widest window");
        ExpertDispatch d2;
        d2.n_expert = kNE;
        d2.layers = 0;
        d2.src = &src;
        basalt::core::expert_pool_dispatch_multi(d2, xw.data(), ids.data(), kRows + 1, kK, ow.data());
        if (!d2.failed || d2.fail_expert == 5) return fail("one row past the tables is refused");
    }

    // window 4: a pinned source whose device_alias() is null must not schedule a null PCIe fetch pointer.
    {
        UnmappedPinnedSource unmapped;
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &unmapped;
        d.pcie_num = 256;
        std::vector<int32_t> counts(4), start(3), dst(2), tok(2), start2(2);
        std::vector<unsigned long long> ptr(2), ptr2(2, 0xdeadbeefULL);
        basalt::core::GpuPlanSink sink;
        sink.counts = counts.data();
        sink.start = start.data();
        sink.dst = dst.data();
        sink.tok = tok.data();
        sink.ptr = ptr.data();
        sink.ptr2 = ptr2.data();
        sink.start2 = start2.data();
        sink.staging_cap = 2;
        sink.cap = 2;
        d.plan = &sink;
        // Expert 2 has a real pinned host blob but no device alias. Missing expert 3 stops the window before the pool.
        const int32_t ids[2] = {2, 3};
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 2, out.data());
        if (counts[2] != 0 || d.pcie_experts != 0) return fail("null device_alias scheduled a PCIe fetch");
        if (!d.failed || d.fail_expert != 3 || unmapped.host_reads != 1 || d.multi_entries != 1)
            return fail("unmapped pinned miss should build one CPU job and read its blob once");
        if (!job_of_clean(d)) return fail("job_of after unmapped pinned miss");
    }

    // window 5: mixed same-layer misses (mapped pinned + unmapped pinned + unpinned):
    // only the mapped pinned expert is scheduled for PCIe fetch; the others fall back to CPU blob lookup.
    {
        alignas(16) uint8_t mapped_alias[16] = {};
        struct MixedSource final : basalt::core::ExpertSource {
            const uint8_t* alias = nullptr;
            uint8_t host[2][16] = {};
            int reads_by_expert[3] = {};
            const uint8_t* blob(int64_t, int64_t e) override {
                if (e != 1 && e != 2) return nullptr;
                ++reads_by_expert[e];
                return host[e - 1];
            }
            bool pinned(int64_t, int64_t e) const override { return e == 1 || e == 2; }
            const uint8_t* device_alias(int64_t, int64_t e) const override { return e == 1 ? alias : nullptr; }
            bool pcie_layer(int64_t) const override { return true; }
        } mixed;
        mixed.alias = mapped_alias;
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &mixed;
        d.pcie_num = 256;
        std::vector<int32_t> counts(4), start(4), dst(4), tok(4), start2(4);
        std::vector<unsigned long long> ptr(4), ptr2(4, 0xdeadbeefULL);
        basalt::core::GpuPlanSink sink;
        sink.counts = counts.data();
        sink.start = start.data();
        sink.dst = dst.data();
        sink.tok = tok.data();
        sink.ptr = ptr.data();
        sink.ptr2 = ptr2.data();
        sink.start2 = start2.data();
        sink.staging_cap = 4;
        sink.cap = 4;
        d.plan = &sink;
        const int32_t ids[3] = {1, 2, 3};
        std::vector<float> out3((size_t) (3 * std::max<int64_t>(1, (int64_t) x.size())), 0.0f);
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 3, out3.data());
        if (counts[2] != 1 || d.pcie_experts != 1) return fail("mixed layer did not schedule exactly 1 PCIe fetch");
        if (ptr2[0] != (unsigned long long) (uintptr_t) mapped_alias) return fail("mixed layer PCIe ptr2 mismatch");
        if (!d.failed || d.fail_expert != 3 || d.multi_entries != 1 || mixed.reads_by_expert[2] != 1)
            return fail("mixed layer should build one CPU job for expert 2 before missing expert 3");
        if (mixed.reads_by_expert[1] != 1) return fail("count the mapped expert once when PCIe takes it");
        if (!job_of_clean(d)) return fail("job_of after mixed layer misses");
    }

    std::puts("expert dispatch: job_of is empty after every exit, a plan without a residency table is a miss, and the tables hold the widest window");
    return 0;
}
