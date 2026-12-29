// tests/kernels/dense_mul1_race_parity.cpp - the dense EXL3 decode scratch race in KernelOps::attn_rows (dense pack).
// attn_kv (n_out = kLatent 512) ran on the priority branch stream br_[0] and attn_q_a (n_out = kAttnQRank 1280) on the
// main stream with the SAME CardScratch::exl3 scratch, and the first join between the streams is after qb
// (ops_kernels_attn.cpp:146 .. :250). The fix gives br_[0] its own exl3_br buffer; this test runs the two products
// concurrently on a priority and a default stream with the model's two scratch buffers (sized as the engine sizes
// exl3_br and exl3) and asserts both outputs bitwise equal the serialized run.
// Same-scratch concurrent fails 99-383 of 1500 iterations per R (cappy-dense/race_probe_out.txt).
//
//     dense_mul1_race_parity
#include "basalt/kernels/exl3_kernels.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
using exl3_reference::put_f16;

#define CK(x) do { if ((x) != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

namespace {

constexpr int kK = 5120;      // kAttnEmbd
constexpr int kRv = 512;      // kLatent: attn_kv output width
constexpr int kRq = 1280;     // kAttnQRank: attn_q_a output width
constexpr int kK2 = 12;       // the dense EXL3 pack's rate
constexpr int kRows = 64;     // kAttnMaxRows: the scratch geometry the engine allocates for
constexpr int kVocab = 129280; // the engine's exl3_ is sized for the head (n_out = n_vocab)
constexpr int kIters = 1500;

struct Arenas {
    std::vector<void*> v;
    ~Arenas() { for (void* p : v) cudaFree(p); }
    void* take(size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        v.push_back(p);
        return p;
    }
};

// a dense EXL3 blob: output-major random tiles, then suh fp16 [K] (small), svh fp16 [rows_p] (near 1)
std::vector<uint8_t> make_blob(int rows_p, std::mt19937& rng) {
    const size_t tb = (size_t) kK * (size_t) rows_p * (size_t) kK2 / 16;
    std::vector<uint8_t> b(tb + 2 * ((size_t) kK + (size_t) rows_p));
    for (size_t i = 0; i < tb; ++i) b[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    uint8_t* v = b.data() + tb;
    for (int i = 0; i < kK; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * su(rng));
    for (int i = 0; i < rows_p; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * sv(rng));
    return b;
}

int g_fail = 0;

void run_R(int R, void* dkv, void* dqa, float* dx, void* scr_kv, size_t sb_kv, void* scr_qa, size_t sb_qa, Arenas& ar,
           cudaStream_t sA, cudaStream_t sB) {
    const size_t kv_f = (size_t) R * kRv, qa_f = (size_t) R * kRq;
    float *ykv = (float*) ar.take(kv_f * 4), *yqa = (float*) ar.take(qa_f * 4);
    std::vector<float> ref_kv(kv_f), ref_qa(qa_f), got_kv(kv_f), got_qa(qa_f);
    // serialized reference on one stream
    CK(cudaMemset(ykv, 0, kv_f * 4)); CK(cudaMemset(yqa, 0, qa_f * 4));
    k::dense_mul1_gemm(dkv, dx, ykv, kK, kRv, R, kK2, scr_kv, sb_kv, nullptr);
    k::dense_mul1_gemm(dqa, dx, yqa, kK, kRq, R, kK2, scr_qa, sb_qa, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(ref_kv.data(), ykv, kv_f * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_qa.data(), yqa, qa_f * 4, cudaMemcpyDeviceToHost));

    // concurrent: attn_kv on the priority stream br_[0], attn_q_a on the main stream, each with its own scratch
    int bad_conc_kv = 0, bad_conc_qa = 0, bad_ser = 0, first_bad = -1;
    for (int it = 0; it < kIters; ++it) {
        CK(cudaMemsetAsync(ykv, 0, kv_f * 4, sA));
        CK(cudaMemsetAsync(yqa, 0, qa_f * 4, sB));
        k::dense_mul1_gemm(dkv, dx, ykv, kK, kRv, R, kK2, scr_kv, sb_kv, sA);
        k::dense_mul1_gemm(dqa, dx, yqa, kK, kRq, R, kK2, scr_qa, sb_qa, sB);
        CK(cudaStreamSynchronize(sA)); CK(cudaStreamSynchronize(sB));
        CK(cudaMemcpy(got_kv.data(), ykv, kv_f * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_qa.data(), yqa, qa_f * 4, cudaMemcpyDeviceToHost));
        const bool okv = std::memcmp(ref_kv.data(), got_kv.data(), kv_f * 4) == 0;
        const bool oqa = std::memcmp(ref_qa.data(), got_qa.data(), qa_f * 4) == 0;
        if (!okv) ++bad_conc_kv;
        if (!oqa) ++bad_conc_qa;
        if ((!okv || !oqa) && first_bad < 0) first_bad = it;
    }
    // serialized control: both products on one stream, one shared scratch
    for (int it = 0; it < kIters; ++it) {
        CK(cudaMemset(ykv, 0, kv_f * 4)); CK(cudaMemset(yqa, 0, qa_f * 4));
        k::dense_mul1_gemm(dkv, dx, ykv, kK, kRv, R, kK2, scr_qa, sb_qa, nullptr);
        k::dense_mul1_gemm(dqa, dx, yqa, kK, kRq, R, kK2, scr_qa, sb_qa, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got_kv.data(), ykv, kv_f * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_qa.data(), yqa, qa_f * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(ref_kv.data(), got_kv.data(), kv_f * 4) != 0 ||
            std::memcmp(ref_qa.data(), got_qa.data(), qa_f * 4) != 0) ++bad_ser;
    }
    const bool pass = bad_conc_kv == 0 && bad_conc_qa == 0 && bad_ser == 0;
    if (!pass) ++g_fail;
    std::printf("R=%d iters=%d  CONCURRENT kv_bad=%d qa_bad=%d (first bad iter %d)  SERIALIZED bad=%d  => %s\n", R,
                kIters, bad_conc_kv, bad_conc_qa, first_bad, bad_ser, pass ? "PASS" : "FAIL");
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) { std::printf("no CUDA device\n"); return 77; }
    std::mt19937 rng(777);
    std::vector<float> x((size_t) 8 * kK);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);

    const int rows_kv = (int) k::dense_exl3_rows_padded(kRv), rows_qa = (int) k::dense_exl3_rows_padded(kRq);
    const std::vector<uint8_t> bkv = make_blob(rows_kv, rng), bqa = make_blob(rows_qa, rng);
    if (bkv.size() != k::dense_exl3_blob_bytes(kK, rows_kv, kK2) ||
        bqa.size() != k::dense_exl3_blob_bytes(kK, rows_qa, kK2)) { std::printf("blob size\n"); return 1; }
    Arenas ar;
    void* dkv = ar.take(bkv.size()); CK(cudaMemcpy(dkv, bkv.data(), bkv.size(), cudaMemcpyHostToDevice));
    void* dqa = ar.take(bqa.size()); CK(cudaMemcpy(dqa, bqa.data(), bqa.size(), cudaMemcpyHostToDevice));
    float* dx = (float*) ar.take(x.size() * 4);
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));

    // the model's scratch sizes: exl3_br sized for attn_kv (kLatent), exl3 sized for the head (n_vocab)
    const size_t sb_kv = k::dense_mul1_scratch_bytes(kRows, kK, kRv);
    const size_t sb_qa = k::dense_mul1_scratch_bytes(kRows, kK, kVocab);
    std::printf("scratch exl3_br=%zu exl3=%zu (kRows=%d K=%d kLatent=%d kAttnQRank=%d n_vocab=%d k2=%d)\n", sb_kv,
                sb_qa, kRows, kK, kRv, kRq, kVocab, kK2);
    void* scr_kv = ar.take(sb_kv);
    void* scr_qa = ar.take(sb_qa);

    // streams as the engine makes them: br_ = greatest priority, main = default
    int least = 0, greatest = 0;
    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    cudaStream_t sA = nullptr, sB = nullptr;
    CK(cudaStreamCreateWithPriority(&sA, cudaStreamNonBlocking, greatest));
    CK(cudaStreamCreate(&sB));

    for (int R : {1, 2, 4, 8}) run_R(R, dkv, dqa, dx, scr_kv, sb_kv, scr_qa, sb_qa, ar, sA, sB);
    CK(cudaStreamDestroy(sA)); CK(cudaStreamDestroy(sB));
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
