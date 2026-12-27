// tests/models/museglimmer/attn_parity.cpp - prompt and decode attention against a CPU reference in double over the same
// queries and fp16 or int8 keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/kernels/bf16_bits.hpp"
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

double e4m3_val(uint8_t code) {
    const int sign = (code & 0x80u) ? -1 : 1;
    const int exp = (code >> 3) & 15, man = code & 7;
    if (exp == 15 && man == 7) return 0.0;
    const double mag = exp == 0 ? std::ldexp(man / 8.0, -6) : std::ldexp(1.0 + man / 8.0, exp - 7);
    return sign * mag;
}

uint8_t e4m3_nearest(float v) {
    const double a = std::fabs((double) v);
    int best = 0;
    double best_d = std::fabs(a);
    for (int c = 1; c < 0x7f; ++c) {
        const double d = std::fabs(e4m3_val((uint8_t) c) - a);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best = c;
            best_d = d;
        }
    }
    return (uint8_t) (best | (std::signbit(v) ? 0x80 : 0));
}

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
// Check the data exchanged between cards independently of peer access. Decode the two groups
// into separate buffers on this device, then check every BF16 result against the full launch.
void split_groups(const mg::Attn& full, int64_t first, int n, const std::vector<uint16_t>& expected) {
    constexpr int W = mg::kPeerWidth;
    constexpr int64_t step = mg::kv_cell_bytes(mg::KvType::I8, 1, mg::kHeadDim);
    const size_t half = (size_t) n * W;
    const int64_t end = first + n;
    mg::SegKv kv;
    kv.cs = step + 16, kv.vcs = step + 32, kv.cap = end;
    ck(cudaMalloc(&kv.k, kv.cs * end));
    ck(cudaMalloc(&kv.v, kv.vcs * end));
    unsigned* packet;
    float *q, *g;
    uint16_t* out;
    ck(cudaMalloc(&q, half * sizeof(float)));
    ck(cudaMalloc(&g, half * sizeof(float)));
    ck(cudaMalloc(&out, half * sizeof(uint16_t)));
    const size_t words = std::max((size_t) first * mg::kPeerCellWords, (size_t) n * mg::kPeerPacketWords);
    ck(cudaMalloc(&packet, words * sizeof(unsigned)));
    if (first) {
        // Deliberately split the transfer at an odd position.
        const int cut = (int) first / 2 | 1;
        for (int i : {0, cut}) {
            const int count = (i ? (int) first : cut) - i;
            if (count <= 0) continue;
            mg::seed_peer_heads(true, full.kv.c[0], i, count, packet, nullptr);
            mg::seed_peer_heads(false, kv, i, count, packet, nullptr);
        }
    }
    mg::hand_off_heads(full, n, packet, nullptr);
    mg::take_heads(kv, n, full.pos, q, g, packet, nullptr);
    auto a = full;
    a.first_group = true;
    ck(cudaMemset(a.act, 0xff, 2 * half * sizeof(uint16_t)));
    mg::attn_decode(a, n, nullptr);
    auto b = full;
    b.q = q, b.gate = g, b.ld_gate = W, b.sh.n_head = mg::kPeerHeads, b.sh.n_kv = 1;
    b.act = out, b.kv.c[0] = kv;
    mg::attn_decode(b, n, nullptr);
    std::vector<uint16_t> local(2 * half), peer(half);
    ck(cudaMemcpy(local.data(), a.act, 2 * half * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(peer.data(), out, half * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    bool exact = true;
    for (size_t i = 0; i < half; ++i) {
        const size_t at = i / W * 2 * W + i % W;
        exact &= expected[at] == local[at] && expected[at + W] == peer[i] && local[at + W] == 0xffff;
    }
    check(exact, "two INT8 groups match all heads and the local half leaves its neighbor untouched");
    ck(cudaFree(kv.k));
    ck(cudaFree(kv.v));
    ck(cudaFree(packet));
    ck(cudaFree(q));
    ck(cudaFree(g));
    ck(cudaFree(out));
}


void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std,
         mg::KvType type = mg::KvType::F16, bool decode = false, bool staged = false, int ref_step = 7) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cell_bytes = mg::kv_cell_bytes(type, KV, HD);
    // Leave different amounts of padding between K and V cells to catch a copy using the other plane's stride.
    const int64_t ks = cell_bytes + (decode ? 16 : 0), vs = cell_bytes + (decode ? 32 : 0);
    // Keep the values actually stored in the cache for the double reference.
    auto pack = [&](std::vector<float>& x, int64_t stride) {
        std::vector<uint8_t> cache((size_t) (cap * stride));
        for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
            auto* cell = cache.data() + (p % cap) * stride;
            for (int i = 0; i < KV * HD; ++i) {
                float& value = x[(size_t) (p * KV * HD + i)];
                if (type == mg::KvType::F16) {
                    const __half v = __float2half_rn(value);
                    std::memcpy(cell + i * 2, &v, 2);
                } else if (type == mg::KvType::F8) {
                    const uint8_t code = e4m3_nearest(value);
                    cell[i] = code;
                    value = (float) e4m3_val(code);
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
    const auto kc = pack(kf, ks), vc = pack(vf, vs);
    float *dq, *dg, *dout;
    void *dk, *dv, *dsk = nullptr, *dsv = nullptr;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    const size_t stage_bytes = (size_t) cap * KV * HD * sizeof(__half);
    if (staged) {
        ck(cudaMalloc(&dsk, stage_bytes));
        ck(cudaMalloc(&dsv, stage_bytes));
        ck(cudaMemset(dsk, 0xa5, stage_bytes));
        ck(cudaMemset(dsv, 0xa5, stage_bytes));
    }
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    a.kv_type = type, a.kv.cs = ks, a.kv.vcs = vs;
    if (staged) a.stage_k = dsk, a.stage_v = dsv, a.stage_bytes = stage_bytes;
    auto attend = [&](int n, float* dst) {
        const size_t count = (size_t) n * H * HD;
        if (!decode) {
            mg::attn_prompt(a, n, nullptr);
            ck(cudaMemcpy(dst, dout, count * sizeof(float), cudaMemcpyDeviceToHost));
            return;
        }
        std::vector<int32_t> pos(n);
        for (int r = 0; r < n; ++r) pos[r] = (int32_t) (a.pos0 + r);
        int32_t* dp;
        float* scratch;
        ck(cudaMalloc(&dp, n * sizeof(int32_t)));
        ck(cudaMemcpy(dp, pos.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t bytes = mg::attn_scratch_floats(n, H, HD) * sizeof(float);
        ck(cudaMalloc(&scratch, bytes));
        ck(cudaMemset(scratch, 0xFF, bytes));
        mg::Attn d;
        d.q = a.q, d.pos = dp, d.gate = a.gate, d.ld_gate = a.ld_gate, d.sh = a.sh;
        d.kv.c[0] = a.kv, d.kv_type = type, d.max_keys = keys;
        d.scratch = scratch, d.act = dout;
        mg::attn_decode(d, n, nullptr);
        std::vector<uint16_t> bits(count);
        ck(cudaMemcpy(bits.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (!window) {
            // A captured graph covers the full context even on its shortest call. Unused chunks stay untouched.
            std::vector<uint8_t> partial(bytes), replay(bytes);
            ck(cudaMemcpy(partial.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            d.max_keys = std::max<int64_t>(keys, 524288);
            ck(cudaMemset(scratch, 0xFF, bytes));
            ck(cudaMemset(dout, 0xFF, count * sizeof(uint16_t)));
            mg::attn_decode(d, n, nullptr);
            ck(cudaMemcpy(replay.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            std::vector<uint16_t> wide(count);
            ck(cudaMemcpy(wide.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            check(partial == replay && bits == wide, "global decode partials and output match at full grid size");
            if (type == mg::KvType::I8 && n <= mg::kRows) split_groups(d, a.pos0, n, bits);
        }
        std::transform(bits.begin(), bits.end(), dst, basalt::kernels::f32_from_bf16);
        ck(cudaFree(scratch));
        ck(cudaFree(dp));
    };
    std::vector<float> out(q.size()), again(q.size());
    attend(rows, out.data());
    attend(rows, again.data());
    void *sk = nullptr, *sv = nullptr;
    if (!decode && type == mg::KvType::I8) {
        const size_t bytes = (size_t)cap * KV * HD * sizeof(__half);
        ck(cudaMalloc(&sk, bytes));
        ck(cudaMalloc(&sv, bytes));
        a.stage_k = sk;
        a.stage_v = sv;
        a.stage_bytes = bytes;
        attend(rows, again.data());
        check(std::memcmp(out.data(), again.data(), q.size() * sizeof(float)) == 0,
              "INT8 prompt with expanded planes matches inline bits");
        a.stage_bytes = (size_t)std::min(cap, keys) * KV * HD * sizeof(__half) - 1;
        attend(rows, again.data());
        check(std::memcmp(out.data(), again.data(), q.size() * sizeof(float)) == 0,
              "undersized planes fall back to inline");
        a.stage_bytes = bytes;
        attend(rows, out.data());
        attend(rows, again.data());
    }
    // Check every seventh row and the last. The prompt rounds its queries to fp16.
    // Decode keeps the residual as a second term, so compare against the full query.
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    double max_relative = 0, worst_ref = 0, worst_out = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + ref_step < rows || r == rows - 1 ? r + ref_step : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i)
                    d += (decode ? (double) qr[i] : fp16(qr[i])) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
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
                if (decode && o != 0.0 && e / std::fabs(o) > max_relative) {
                    max_relative = e / std::fabs(o);
                    worst_ref = o;
                    worst_out = out[at];
                }
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    uint64_t out_hash = 14695981039346656037ull;
    const auto* raw_out = reinterpret_cast<const uint8_t*>(out.data());
    for (size_t i = 0; i < out.size() * sizeof(float); ++i) out_hash = (out_hash ^ raw_out[i]) * 1099511628211ull;
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g, hash %016llx\n", name, max_err, rel,
                (unsigned long long) out_hash);
    if (decode)
        std::printf("max relative error %.3g at reference %.6g, output %.6g\n", max_relative, worst_ref, worst_out);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    if (staged && !decode) {
        // Verify staging actually executed (not silent fallback to inline) by checking dsk sentinel was overwritten.
        const int64_t kmin = window > 0 ? std::max<int64_t>(0, pos0 - window + 1) : 0;
        const size_t probe_off = (size_t) (kmin % cap) * KV * HD * sizeof(__half);
        std::vector<uint8_t> probe_buf(256, 0xa5);
        ck(cudaMemcpy(probe_buf.data(), static_cast<const uint8_t*>(dsk) + probe_off, probe_buf.size(), cudaMemcpyDeviceToHost));
        bool stage_written = std::any_of(probe_buf.begin(), probe_buf.end(), [](uint8_t b) { return b != 0xa5; });
        check(stage_written, "staged path populated FP16 staging plane");
        mg::AttnPrompt inline_a = a;
        inline_a.stage_k = inline_a.stage_v = nullptr;
        inline_a.stage_bytes = 0;
        mg::attn_prompt(inline_a, rows, nullptr);
        std::vector<float> inline_out(q.size());
        ck(cudaMemcpy(inline_out.data(), dout, q.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(std::equal(out.begin(), out.end(), inline_out.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
              "staged path matches inline path bit-for-bit");
        if (window == 0) {   // planes of a third of the cells: the same rows resumed over slabs
            const size_t state_bytes = (size_t) rows * H * 4 * 2 * sizeof(float);
            void* state = nullptr;
            ck(cudaMalloc(&state, state_bytes));
            mg::AttnPrompt slabs = a;
            slabs.stage_bytes = stage_bytes / 3, slabs.stage_state = state, slabs.stage_state_bytes = state_bytes;
            mg::attn_prompt(slabs, rows, nullptr);
            ck(cudaMemcpy(inline_out.data(), dout, q.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check(std::memcmp(out.data(), inline_out.data(), q.size() * sizeof(float)) == 0, "slabs match the full planes");
            ck(cudaFree(state));
        }
    }
    // Recompute rows across block, warp and 48-key-tile offsets alone with the same prefix and ring contents.
    bool inv_ok = true;
    const int64_t orig_pos0 = a.pos0;
    for (int pr : {0, 16, 47, 48, rows - 1}) {
        if (pr >= rows) continue;
        const size_t at = (size_t) pr * H * HD;
        a.q = dq + at, a.gate = dg + at, a.pos0 = orig_pos0 + pr;
        attend(1, again.data());
        inv_ok &= std::memcmp(again.data(), out.data() + at, H * HD * 4) == 0;
    }
    check(inv_ok, "the same bits alone and across batch/tile offsets");
    if (sk) ck(cudaFree(sk));
    if (sv) ck(cudaFree(sv));
    if (dsk) cudaFree(dsk);
    if (dsv) cudaFree(dsv);
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

void bench_prompt(const char* name, mg::KvType type, int64_t pos0, int rows, bool staged) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
    const int64_t cap = pos0 + rows;
    const int64_t cb = mg::kv_cell_bytes(type, KV, HD);
    float *dq = nullptr, *dg = nullptr, *dout = nullptr;
    void *dk = nullptr, *dv = nullptr, *dsk = nullptr, *dsv = nullptr;
    const size_t q_bytes = (size_t) rows * H * HD * sizeof(float);
    const size_t kv_bytes = (size_t) cap * cb;
    const size_t stage_bytes = (size_t) cap * KV * HD * sizeof(__half);
    ck(cudaMalloc(&dq, q_bytes));
    ck(cudaMalloc(&dg, q_bytes));
    ck(cudaMalloc(&dout, q_bytes));
    ck(cudaMalloc(&dk, kv_bytes));
    ck(cudaMalloc(&dv, kv_bytes));
    ck(cudaMemset(dq, 0, q_bytes));
    ck(cudaMemset(dg, 0, q_bytes));
    ck(cudaMemset(dk, 0, kv_bytes));
    ck(cudaMemset(dv, 0, kv_bytes));
    if (staged) {
        ck(cudaMalloc(&dsk, stage_bytes));
        ck(cudaMalloc(&dsv, stage_bytes));
        ck(cudaMemset(dsk, 0xa5, stage_bytes));
        ck(cudaMemset(dsv, 0xa5, stage_bytes));
    }
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = 0;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap, a.kv.cs = cb, a.kv.vcs = cb;
    a.kv_type = type;
    if (staged) a.stage_k = dsk, a.stage_v = dsv, a.stage_bytes = stage_bytes;
    for (int i = 0; i < 3; ++i) mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0));
    ck(cudaEventCreate(&t1));
    constexpr int kIters = 10;
    ck(cudaEventRecord(t0));
    for (int i = 0; i < kIters; ++i) mg::attn_prompt(a, rows, nullptr);
    ck(cudaEventRecord(t1));
    ck(cudaEventSynchronize(t1));
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1));
    const double us = (double) ms * 1000.0 / kIters;
    const double mean_keys = (double) pos0 + 0.5 * (double) rows;
    const double flops = 4.0 * (double) rows * mean_keys * H * HD;
    const double tflops = flops / (us * 1e6);
    const double bytes = (double) (2 * kv_bytes + 3 * q_bytes + (staged ? 4 * stage_bytes : 0));
    const double gbs = bytes / (us * 1e3);
    std::printf("bench %-34s: %8.1f us | %6.1f TFLOP/s | %6.1f GB/s\n", name, us, tflops, gbs);
    cudaEventDestroy(t0), cudaEventDestroy(t1);
    if (dsk) cudaFree(dsk);
    if (dsv) cudaFree(dsv);
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench_prompt("fp8 staged 1024x131072", mg::KvType::F8, 130048, 1024, true);
        bench_prompt("fp8 inline 1024x131072", mg::KvType::F8, 130048, 1024, false);
        bench_prompt("fp16 direct 1024x131072", mg::KvType::F16, 130048, 1024, false);
        bench_prompt("int8 staged 4096x16384", mg::KvType::I8, 12288, 4096, true);
        bench_prompt("int8 inline 4096x16384", mg::KvType::I8, 12288, 4096, false);
        bench_prompt("int8 staged 4096x131072", mg::KvType::I8, 126976, 4096, true);
        bench_prompt("int8 inline 4096x131072", mg::KvType::I8, 126976, 4096, false);
        bench_prompt("int8 staged 4096x524288", mg::KvType::I8, 520192, 4096, true);
        bench_prompt("int8 inline 4096x524288", mg::KvType::I8, 520192, 4096, false);
        return 0;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("fp16 direct, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    run("int8, global, expanded planes", 0, 4352, 4096, 160, 0.25, mg::KvType::I8);
    int sms = 1;
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int tail_rows = 6 * (sms / 2 * 2) + 1;   // a position past whole 12-position waves on this card
    if (tail_rows < 4096)
        run("int8, global, expanded planes with a tail wave", 0, 4096, 4096 - tail_rows, tail_rows, 0.25,
            mg::KvType::I8, false, false, tail_rows / 8);
    run("fp8 staged, global, rows 4000..4299", 0, 4300, 4000, 300, 0.25, mg::KvType::F8, false, true);
    run("fp8 staged, sliding window, ring wrap", 2048, 4128, 4093, 135, 0.25, mg::KvType::F8, false, true);
    run("fp8 staged, global, sharp scores, rows 3950..4149", 0, 4150, 3950, 200, 0.6, mg::KvType::F8, false, true);
    run("int8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::I8);
    run("int8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::I8);
    run("int8 decode, unequal cell strides", 0, 128, 29, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, five rows from zero", 0, 128, 0, 5, 0.25, mg::KvType::I8, true);
    run("int8 decode, four rows straddling a tile", 0, 160, 127, 4, 0.25, mg::KvType::I8, true);
    run("int8 decode, one and two tiles in the same group", 0, 1088, 1017, 63, 0.25, mg::KvType::I8, true);
    run("int8 decode, across 4096 keys", 0, 4160, 4089, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, unequal strides across ring wrap", 2048, 4128, 4120, 16, 0.25, mg::KvType::I8, true);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
