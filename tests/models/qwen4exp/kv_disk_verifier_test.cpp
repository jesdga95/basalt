// tests/models/qwen4exp/kv_disk_verifier_test.cpp - verifies Verifier preserves kv_disk errors and emits zero tokens.
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace basalt::core {
struct VerifierDiskTestAccess {
    static void bind(Verifier& v, SessionState* ss, ModelGeometry* g, int32_t* h_out, int T) {
        v.device_ = 0;
        v.ss_ = ss;
        v.g_ = g;
        v.cs_ = nullptr;
        v.dm_ = nullptr;
        v.max_t_ = 8;
        v.h_out_ = h_out;
        v.fl_.T = T;
        v.fl_.pos0 = 0;
        v.fl_.early_sample = false;
        v.fl_.do_ple = false;
        v.fl_.sampled = false;
        v.fl_.biased = false;
        v.fl_.probe = false;
        v.head_sampling_ = false;
        v.prof_on_ = false;
        v.le_ = g->n_layers;
        v.windows = 0;
    }
    static bool run_end(Verifier& v, int32_t* out, std::string& err) { return v.run_end(out, err); }
    static bool run_begin(Verifier& v, int T, const int32_t* tokens, int64_t pos0, std::string& err) {
        return v.run_begin(T, tokens, pos0, err);
    }
};
}  // namespace basalt::core

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    cudaMemset(p, 0, n * sizeof(T));
    return p;
}

template <typename T>
void halloc_pair(size_t n, T** h, T** d) {
    if (cudaHostAlloc(h, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {
        std::fprintf(stderr, "cudaHostAlloc failed\n");
        std::exit(1);
    }
    std::memset(*h, 0, n * sizeof(T));
}

k::KvStreamMap alloc_map(int64_t n_blocks, int64_t n_slots) {
    k::KvStreamMap m{};
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    m.page_table = dalloc<int32_t>((size_t) n_blocks);
    m.slot_block = dalloc<int32_t>((size_t) n_slots);
    m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
    m.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m.ctl = dalloc<int32_t>((size_t) k::kKvCtlInts);
    m.miss_block = dalloc<int32_t>((size_t) n_slots);
    m.miss_slot = dalloc<int32_t>((size_t) n_slots);
    k::kv_stream_reset(m, nullptr);
    return m;
}

void free_map(k::KvStreamMap& m) {
    cudaFree(m.page_table);
    cudaFree(m.slot_block);
    cudaFree(m.slot_stamp);
    cudaFree(m.slot_ref);
    cudaFree(m.ctl);
    cudaFree(m.miss_block);
    cudaFree(m.miss_slot);
}
}  // namespace

int main() {
    std::printf("kv_disk_verifier_test:\n");
    k::wait_abort_clear();
    k::wait_abort_init();

    const std::string dir = basalt::platform::temp_dir() + "/basalt_kv_disk_verifier_test";
    basalt::platform::make_dirs(dir);

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 2048, n_slots = 1024, ring_blocks = 64;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const size_t code_bytes = 2048, scale_elems = (size_t) s.n_head_kv * s.page_size * (s.head_dim / k::KV_Q8_GROUP);

    int8_t *sk = dalloc<int8_t>(4 * code_bytes), *sv = dalloc<int8_t>(4 * code_bytes);
    uint16_t *sks = dalloc<uint16_t>(4 * scale_elems), *svs = dalloc<uint16_t>(4 * scale_elems);
    int8_t *lk = dalloc<int8_t>((size_t) n_slots * code_bytes), *lv = dalloc<int8_t>((size_t) n_slots * code_bytes);
    uint16_t *lks = dalloc<uint16_t>((size_t) n_slots * scale_elems), *lvs = dalloc<uint16_t>((size_t) n_slots * scale_elems);

    int8_t *hkq = nullptr, *dkq = nullptr, *hvq = nullptr, *dvq = nullptr;
    uint16_t *hks = nullptr, *dks = nullptr, *hvs = nullptr, *dvs = nullptr;
    halloc_pair<int8_t>((size_t) ring_blocks * code_bytes, &hkq, &dkq);
    halloc_pair<int8_t>((size_t) ring_blocks * code_bytes, &hvq, &dvq);
    halloc_pair<uint16_t>((size_t) ring_blocks * scale_elems, &hks, &dks);
    halloc_pair<uint16_t>((size_t) ring_blocks * scale_elems, &hvs, &dvs);
    k::KvHostPools hdev{};
    hdev.k_q = dkq; hdev.v_q = dvq; hdev.k_scale = dks; hdev.v_scale = dvs; hdev.ring_blocks = ring_blocks;

    k::KvDiskBacking disk;
    std::string err;
    check(disk.init(dir, 1, n_blocks, s, err, ring_blocks, 1024), "kv_disk init");
    check(disk.register_layer(0, hkq, hvq, hks, hvs, err), "kv_disk register_layer");

    int32_t* ident = dalloc<int32_t>(4);
    const int32_t id_h[4] = {0, 1, 2, 3};
    cudaMemcpy(ident, id_h, sizeof(id_h), cudaMemcpyHostToDevice);
    k::QsaAttnPools stage{};
    stage.k_q = sk; stage.v_q = sv; stage.k_scale = sks; stage.v_scale = svs; stage.page_table = ident;
    check(disk.flush_from_stage(0, stage, 0, 4, nullptr, err), "flush blocks [0, 4)");
    check(disk.truncate_backing_for_test(4096, err), "truncate open backing file to 4096 B");

    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    k::QsaAttnPools slots{};
    slots.k_q = lk; slots.v_q = lv; slots.k_scale = lks; slots.v_scale = lvs; slots.page_table = m.page_table;
    std::vector<int32_t> hids((size_t) cap, 0);
    for (int i = 0; i < 16; ++i) hids[(size_t) i] = i;
    const int32_t hst[4] = {15, 16, 4, 16};
    int32_t* ids = dalloc<int32_t>((size_t) cap);
    int32_t* steps = dalloc<int32_t>(4);
    cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(steps, hst, sizeof(hst), cudaMemcpyHostToDevice);

    // Real truncated-file short read through the resolver.
    k::kv_stream_resolve_disk(m, slots, hdev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
    cudaDeviceSynchronize();
    check(disk.has_error() && k::wait_abort_code() != 0, "resolver latched kv_disk error and wait_abort");

    // Verify Verifier::run_end preserves the kv_disk error and writes ZERO tokens into `out`.
    basalt::core::SessionState ss{};
    ss.kv_disk = &disk;
    basalt::core::ModelGeometry g{};
    g.n_layers = 40;
    int32_t h_out[4] = {99, 100, 101, 102};
    constexpr int32_t kSentinel = 0x12345678;
    int32_t out[4] = {kSentinel, kSentinel, kSentinel, kSentinel};

    basalt::core::Verifier v;
    basalt::core::VerifierDiskTestAccess::bind(v, &ss, &g, h_out, 4);
    err.clear();
    const bool end_ok = basalt::core::VerifierDiskTestAccess::run_end(v, out, err);
    check(!end_ok, "Verifier::run_end returns false on kv_disk read failure");
    check(err.find("short or failed disk read") != std::string::npos &&
          err.find("discarded") != std::string::npos &&
          err.find("restart") != std::string::npos &&
          err.find("timed out") == std::string::npos,
          "run_end preserves storage error (not timeout)");
    check(out[0] == kSentinel && out[1] == kSentinel && out[2] == kSentinel && out[3] == kSentinel,
          "run_end emits zero tokens from the failed window");
    check(v.windows == 0, "run_end does not advance completed window count");

    // Verify Verifier::run_begin also preserves the kv_disk error ahead of the generic abort word.
    const int32_t tok_in[4] = {1, 2, 3, 4};
    err.clear();
    const bool beg_ok = basalt::core::VerifierDiskTestAccess::run_begin(v, 4, tok_in, 0, err);
    check(!beg_ok && err.find("short or failed disk read") != std::string::npos &&
          err.find("timed out") == std::string::npos,
          "run_begin preserves storage error ahead of abort word");

    // Verify a genuine device wait timeout still reports a timeout when kv_disk has no error.
    disk.reset_state();
    k::wait_abort_clear();
    k::wait_abort_release();
    err.clear();
    const bool to_ok = basalt::core::VerifierDiskTestAccess::run_end(v, out, err);
    check(!to_ok && err.find("timed out") != std::string::npos,
          "genuine wait_abort timeout still reports timeout");

    k::wait_abort_clear();
    disk.release();
    free_map(m);
    cudaFree(ident); cudaFree(ids); cudaFree(steps);
    cudaFree(sk); cudaFree(sv); cudaFree(sks); cudaFree(svs);
    cudaFree(lk); cudaFree(lv); cudaFree(lks); cudaFree(lvs);
    cudaFreeHost(hkq); cudaFreeHost(hvq); cudaFreeHost(hks); cudaFreeHost(hvs);
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
