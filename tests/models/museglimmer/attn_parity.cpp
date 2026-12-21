// tests/models/museglimmer/attn_parity.cpp - the prompt attention against a CPU reference in double over the same
// fp16 queries and fp16 or int8 keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std,
         mg::KvType type = mg::KvType::F16) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t stride = mg::kv_cell_bytes(type, KV, HD);
    // Keep the values actually stored in the cache for the double reference.
    auto pack = [&](std::vector<float>& x) {
        std::vector<uint8_t> cache((size_t) (cap * stride));
        for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
            auto* cell = cache.data() + (p % cap) * stride;
            for (int i = 0; i < KV * HD; ++i) {
                float& value = x[(size_t) (p * KV * HD + i)];
                if (type == mg::KvType::F16) {
                    const __half v = __float2half_rn(value);
                    std::memcpy(cell + i * 2, &v, 2);
                } else {
                    const int group = i / mg::kKvGroup;
                    const float scale = (4 + group) / 128.f;
                    const __half sc = __float2half_rn(scale);
                    if (i % mg::kKvGroup == 0) std::memcpy(cell + KV * HD + group * 2, &sc, 2);
                    const int code = std::clamp((int) std::round(value / scale), -127, 127);
                    cell[i] = (uint8_t) code;
                    value = (float) code * scale;
                }
            }
        }
        return cache;
    };
    const auto kc = pack(kf), vc = pack(vf);
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    a.kv_type = type, a.kv.cs = a.kv.vcs = stride;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<float> out(q.size()), again(q.size());
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaMemcpy(again.data(), dout, again.size() * 4, cudaMemcpyDeviceToHost));
    if (type == mg::KvType::I8) {
        const size_t bytes = (size_t) std::min<int64_t>(keys, cap) * KV * HD * 2;
        void *sk, *sv;
        ck(cudaMalloc(&sk, bytes));
        ck(cudaMalloc(&sv, bytes));
        for (int pass : {0, 1, 1, 0}) {
            a.stage_k = sk;
            a.stage_v = sv;
            a.stage_bytes = bytes - (pass ? 0 : 1);
            ck(cudaMemset(sk, 0x7f, bytes));
            ck(cudaMemset(sv, 0x7f, bytes));
            cudaEvent_t t, u;
            ck(cudaEventCreate(&t));
            ck(cudaEventCreate(&u));
            ck(cudaEventRecord(t));
            for(int i=0;i<4;i++) mg::attn_prompt(a,rows,nullptr);
            ck(cudaEventRecord(u));
            ck(cudaEventSynchronize(u));
            float ms=0;
            ck(cudaEventElapsedTime(&ms,t,u));
            ck(cudaEventDestroy(t)); ck(cudaEventDestroy(u));
            ck(cudaMemcpy(again.data(),dout,out.size()*4,cudaMemcpyDeviceToHost));
            unsigned k=0,v=0;
            ck(cudaMemcpy(&k,sk,4,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(&v,sv,4,cudaMemcpyDeviceToHost));
            const bool used = k!=0x7f7f7f7fu && v!=0x7f7f7f7fu;
            const bool same = !std::memcmp(out.data(),again.data(),out.size()*4);
            std::printf("rows %d keys %lld stage %d used %d exact %d ms %.4f\n",
                        rows,(long long)keys,pass,used,same,ms/4);
            if (!same || (used != (pass != 0))) std::exit(1);
        }
        cudaFree(sk);
        cudaFree(sv);
        a.stage_k = a.stage_v = nullptr;
        if (rows == 2048) {
            cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
            return;
        }
    }
    // the reference on every 7th row (and the last): fp16 q, k, v as the kernel reads them, everything else in double
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += fp16(qr[i]) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    // Recompute the last position alone with the same prefix and ring contents.
    const size_t at = (size_t) (rows - 1) * H * HD;
    a.q = dq + at, a.gate = dg + at, a.pos0 += rows - 1;
    mg::attn_prompt(a, 1, nullptr);
    ck(cudaMemcpy(again.data(), dout, H * HD * 4, cudaMemcpyDeviceToHost));
    check(std::memcmp(again.data(), out.data() + at, H * HD * 4) == 0, "the same bits alone and at the end of a batch");
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        run("ring",2048,4096,4095,2048,0.25,mg::KvType::I8);
        for (int keys : {2048,4096,16384,32768,65536,106496,131072}) {
            run("stage",0,keys,keys-2048,2048,0.25,mg::KvType::I8);
        }
        return 0;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    run("int8, short ring with partial last tile", 2048, 4128, 0, 129, 0.25, mg::KvType::I8);
    run("int8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::I8);
    run("int8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::I8);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
