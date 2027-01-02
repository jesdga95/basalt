// tests/kernels/adapter_parity.cpp - the adapter kernels against the plain sum in double precision (GPU, synthetic).
//   1. a window's rows, every activation and output type, ranks 1 to 512, on the widths of real projections;
//   2. a row's bits: the same alone, in any company, at any position, in a prompt chunk;
//   3. rows of different adapters in one window; the base's rows, places an adapter leaves alone and the columns between
//      rows keep their bits;
//   4. a step on its own input (a residual stream), a constant, one-hot inputs, a head's width;
//   5. a captured graph follows the table and the row map it finds at each replay;
//   6. the routed experts of a window and of a chunk, factors in every type, dropped picks, a folded scale.
#include "basalt/kernels/adapter.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ka = basalt::kernels::adapter;
namespace kb = basalt::kernels;
using ka::Num;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "adapter_parity: %s\n", cudaGetErrorString(e)); std::exit(2); }
}

std::mt19937 rng(11);
float gauss(float s) { return std::normal_distribution<float>(0.0f, s)(rng); }

size_t size_of(Num t) { return t == Num::F32 ? 4 : 2; }
/// Values as a kernel reads them, and what each one is after its type's rounding.
struct Vals {
    Num type = Num::F32;
    std::vector<uint8_t> raw;
    std::vector<float> v;
    Vals() = default;
    Vals(size_t n, Num t, float s) : type(t), raw(n * size_of(t)), v(n) {
        for (size_t i = 0; i < n; ++i) set(i, gauss(s));
    }
    void set(size_t i, float x) {
        if (type == Num::F32) { std::memcpy(raw.data() + i * 4, &x, 4); v[i] = x; return; }
        const uint16_t b = type == Num::F16 ? kb::f16_from_f32(x) : kb::bf16_from_f32(x);
        std::memcpy(raw.data() + i * 2, &b, 2);
        v[i] = type == Num::F16 ? kb::f32_from_f16(b) : kb::f32_from_bf16(b);
    }
};
float read(const std::vector<uint8_t>& raw, Num t, size_t i) {
    if (t == Num::F32) { float x; std::memcpy(&x, raw.data() + i * 4, 4); return x; }
    uint16_t b;
    std::memcpy(&b, raw.data() + i * 2, 2);
    return t == Num::F16 ? kb::f32_from_f16(b) : kb::f32_from_bf16(b);
}

struct Dev {
    void* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t bytes) : n(bytes) { ck(cudaMalloc(&p, std::max<size_t>(bytes, 4))); }
    template <class T> explicit Dev(const std::vector<T>& h) : Dev(h.size() * sizeof(T)) { put(h); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    template <class T> void put(const std::vector<T>& h) { ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<uint8_t> get() const {
        std::vector<uint8_t> h(n);
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
        return h;
    }
    template <class T> T* at(size_t i = 0) const { return (T*) p + i; }
};

/// One adapter's factors at one place, on both sides.
struct Pair {
    int in, out, rank, experts;
    Vals a, b;
    std::vector<float> bias;
    float scale;
    Dev da, db, dbias;
    Pair(int in, int out, int rank, Num t = Num::F32, bool with_bias = false, int experts = 1)
        : in(in), out(out), rank(rank), experts(experts), a((size_t) experts * rank * in, t, 0.05f), b((size_t) experts * rank * out, t, 0.05f),
          bias(with_bias ? (size_t) out : 0), scale(0.75f), da(a.raw), db(b.raw), dbias((size_t) out * 4) {
        for (float& x : bias) x = gauss(0.1f);
        if (with_bias) dbias.put(bias);
    }
    ka::Factors factors() const {
        return {rank ? da.p : nullptr, rank ? db.p : nullptr, bias.empty() ? nullptr : dbias.at<float>(), scale, rank, a.type, 0};
    }
};

struct Error { double abs = 0, rel = 0; };   // rel: over the sum of the terms' sizes
/// got[j] against base[j] + s B (A x) + bias in double; false past the bound. `x(i)`: the row's values.
template <class X, class G, class B>
bool row_ok(const Pair& p, int e, double scale, Num y_type, const X& x, const G& got, const B& base, Error& worst) {
    std::vector<double> z((size_t) p.rank), za((size_t) p.rank);
    for (int r = 0; r < p.rank; ++r)
        for (int i = 0; i < p.in; ++i) {
            const double t = (double) x(i) * p.a.v[((size_t) e * p.rank + r) * p.in + i];
            z[(size_t) r] += t;
            za[(size_t) r] += std::fabs(t);
        }
    bool ok = true;
    for (int j = 0; j < p.out; ++j) {
        double d = 0, size = 0;
        for (int r = 0; r < p.rank; ++r) {
            const double b = p.b.v[((size_t) e * p.rank + r) * p.out + j];
            d += z[(size_t) r] * b;
            size += za[(size_t) r] * std::fabs(b);
        }
        double want = base(j) + scale * d;
        size = size * std::fabs(scale) + std::fabs((double) base(j));
        if (!p.bias.empty()) { want += p.bias[(size_t) j]; size += std::fabs(p.bias[(size_t) j]); }
        const double err = std::fabs(got(j) - want);
        worst.abs = std::max(worst.abs, err);
        worst.rel = std::max(worst.rel, err / std::max(size, 1e-30));
        ok &= err <= 2e-6 * size + (y_type == Num::BF16 ? std::fabs(want) / 256.0 : 0.0) + 1e-9;
    }
    return ok;
}
const char* name(Num t) { return t == Num::F32 ? "F32" : t == Num::F16 ? "F16" : "BF16"; }
std::string told(const Error& e) {
    char t[80];
    std::snprintf(t, sizeof t, " (max abs %.2g, rel %.2g)", e.abs, e.rel);
    return t;
}
bool same(const std::vector<uint8_t>& a, size_t i, const std::vector<uint8_t>& b, size_t j, size_t n) {
    return std::memcmp(a.data() + i, b.data() + j, n) == 0;
}

/// The rows a decode window takes; a prompt chunk takes every number format.
bool window_takes(Num x, Num y) { return x != Num::F16 && y == Num::F32; }

/// 1 and 2: `rows` rows of one adapter at the places `outs`, as a window where one takes them and as a chunk.
void widths(const char* what, int in, const std::vector<int>& outs, int rank, Num xt, Num yt, bool bias, Num ft = Num::F32) {
    constexpr int kRows = 19, kGap = 3;
    std::vector<std::unique_ptr<Pair>> pairs;
    std::vector<ka::Factors> table;
    for (int o : outs) { pairs.push_back(std::make_unique<Pair>(in, o, rank, ft, bias)); table.push_back(pairs.back()->factors()); }
    const Vals x((size_t) kRows * in, xt, 1.0f);
    const Dev dx(x.raw), dt(table), map(std::vector<int32_t>(kRows, 0));
    std::vector<Vals> base;
    for (int o : outs) base.emplace_back((size_t) kRows * (o + kGap), yt, 1.0f);
    const size_t u = size_of(yt), xu = size_of(xt);
    const Dev dz(ka::scratch_floats((int) outs.size(), kRows, rank) * 4);
    const ka::Scratch zs{dz.at<float>(), rank};
    // rows first .. first + n - 1 as one launch, on fresh copies of the base's rows
    const auto run = [&](int first, int n, bool chunk) {
        std::vector<std::unique_ptr<Dev>> y;
        std::vector<ka::Dest> d;
        for (size_t k = 0; k < outs.size(); ++k) {
            y.push_back(std::make_unique<Dev>(base[k].raw));
            d.push_back({dt.at<ka::Factors>(k), y[k]->at<uint8_t>((size_t) first * (outs[k] + kGap) * u), outs[k] + kGap, outs[k]});
        }
        const void* row = dx.at<uint8_t>((size_t) first * in * xu);
        if (chunk || !window_takes(xt, yt)) ka::chunk(row, xt, in, in, d.data(), (int) d.size(), yt, n, zs, nullptr);
        else ka::window(row, xt, in, in, d.data(), (int) d.size(), yt, n, {map.at<int32_t>(), 1, 0}, zs, nullptr);
        std::vector<std::vector<uint8_t>> out;
        for (const auto& b : y) out.push_back(b->get());
        return out;
    };
    const auto whole = run(0, kRows, false), chunk = run(0, kRows, true);
    Error worst;
    bool ok = true, bits = whole == chunk, gaps = true;
    for (size_t k = 0; k < outs.size(); ++k)
        for (int t = 0; t < kRows; ++t) {
            const size_t at = (size_t) t * (outs[k] + kGap);
            if (rank <= 16 || t < 3 || t == kRows - 1)
                ok &= row_ok(*pairs[k], 0, pairs[k]->scale, yt, [&](int i) { return x.v[(size_t) t * in + i]; },
                             [&](int j) { return read(whole[k], yt, at + j); }, [&](int j) { return base[k].v[at + j]; }, worst);
            gaps &= same(whole[k], (at + outs[k]) * u, base[k].raw, (at + outs[k]) * u, kGap * u);
        }
    for (const auto& [first, n] : {std::pair{0, 1}, {7, 1}, {18, 1}, {3, 2}, {5, 8}, {2, 11}}) {
        const auto part = run(first, n, false);
        for (size_t k = 0; k < outs.size(); ++k) {
            const size_t row = (size_t) (outs[k] + kGap) * u;
            bits &= same(part[k], first * row, whole[k], first * row, n * row);
            gaps &= same(part[k], 0, base[k].raw, 0, first * row) && same(part[k], (first + n) * row, base[k].raw, (first + n) * row, (kRows - first - n) * row);
        }
    }
    const std::string id = std::string(what) + " r" + std::to_string(rank) + " " + name(xt) + ">" + name(yt) +
                           (ft == Num::F32 ? "" : std::string(" [") + name(ft) + "]") + (bias ? " + b" : "");
    check(ok, id + told(worst));
    if (!bits) check(false, id + ": the same bits alone, in company, in a chunk");
    if (!gaps) check(false, id + ": nothing written beside the rows");
}

void mixed(int kOut = 2048) {   // 3 and 5
    constexpr int kIn = 512, kRows = 13, kPlaces = 2;
    const Pair a(kIn, kOut, 3, Num::F16), b(kIn, kOut, 40, Num::BF16, true), constant(kIn, kOut, 0, Num::F32, true);
    std::vector<ka::Factors> table(4 * kPlaces);
    table[0 * kPlaces + 1] = a.factors();
    table[1 * kPlaces + 1] = b.factors();
    table[2 * kPlaces + 1] = constant.factors();   // 3: nothing at this place
    const Pair* of[] = {&a, &b, &constant, nullptr};
    const Vals x((size_t) kRows * kIn, Num::F32, 1.0f), base((size_t) kRows * kOut, Num::F32, 1.0f);
    const Dev dx(x.raw), dt(table);
    Dev dm((size_t) kRows * 4), dy(base.raw);
    const Dev dz(ka::scratch_floats(1, kRows, 40) * 4);
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    cudaGraph_t g;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    const ka::Dest d{dt.at<ka::Factors>(1), dy.p, kOut, kOut};
    ka::window(dx.p, Num::F32, kIn, kIn, &d, 1, Num::F32, kRows, {dm.at<int32_t>(), 1, kPlaces}, {dz.at<float>(), 40}, s);
    ck(cudaStreamEndCapture(s, &g));
    ck(cudaGraphInstantiate(&exec, g, 0));
    bool ok = true, still = true;
    Error worst;
    for (int turn = 0; turn < 4; ++turn) {
        std::vector<int32_t> map((size_t) kRows);
        for (int t = 0; t < kRows; ++t) map[(size_t) t] = turn == 3 ? -1 : (int32_t) (rng() % 5) - 1;
        dm.put(map);
        dy.put(base.raw);
        ck(cudaGraphLaunch(exec, s));
        ck(cudaStreamSynchronize(s));
        const auto got = dy.get();
        for (int t = 0; t < kRows; ++t) {
            const Pair* p = map[(size_t) t] < 0 ? nullptr : of[map[(size_t) t]];
            const size_t at = (size_t) t * kOut;
            if (!p) still &= same(got, at * 4, base.raw, at * 4, kOut * 4);
            else ok &= row_ok(*p, 0, p->scale, Num::F32, [&](int i) { return x.v[(size_t) t * kIn + i]; }, [&](int j) { return read(got, Num::F32, at + j); },
                              [&](int j) { return base.v[at + j]; }, worst);
        }
    }
    const std::string tag = kOut >= 32768 ? " (wide R=8)" : "";
    check(ok, "a captured window, its rows' adapters changed between replays" + tag + told(worst));
    check(still, "the base's rows and a place the adapter leaves alone keep their bits" + tag);
    ck(cudaGraphExecDestroy(exec));
    ck(cudaGraphDestroy(g));
    ck(cudaStreamDestroy(s));
}

/// Bitwise parity: native 16-bit factors match the exact same values pre-widened to FP32 across step, z/y, wide, chunk, and embed.
void widened_exact(Num ft) {
    constexpr int kRows = 19;
    const auto run_dense = [&](int in, int out, int rank, Num xt, Num yt) {
        const Pair p(in, out, rank, ft, true);
        const Dev da32(p.a.v), db32(p.b.v);
        const ka::Factors f16 = p.factors();
        const ka::Factors f32{da32.p, db32.p, f16.bias, f16.scale, f16.rank, Num::F32, 0};
        const Vals x((size_t) kRows * in, xt, 1.0f), base((size_t) kRows * out, yt, 1.0f);
        const Dev dx(x.raw), t16(std::vector<ka::Factors>{f16}), t32(std::vector<ka::Factors>{f32});
        const Dev map(std::vector<int32_t>(kRows, 0)), dz(ka::scratch_floats(1, kRows, rank) * 4);
        Dev y16(base.raw), y32(base.raw), c16(base.raw), c32(base.raw);
        const ka::Dest d16{t16.at<ka::Factors>(), y16.p, out, out}, d32{t32.at<ka::Factors>(), y32.p, out, out};
        const ka::Dest cd16{t16.at<ka::Factors>(), c16.p, out, out}, cd32{t32.at<ka::Factors>(), c32.p, out, out};
        const bool window = window_takes(xt, yt);
        if (window) {
            ka::window(dx.p, xt, in, in, &d16, 1, yt, kRows, {map.at<int32_t>(), 1, 0}, {dz.at<float>(), rank}, nullptr);
            ka::window(dx.p, xt, in, in, &d32, 1, yt, kRows, {map.at<int32_t>(), 1, 0}, {dz.at<float>(), rank}, nullptr);
        }
        ka::chunk(dx.p, xt, in, in, &cd16, 1, yt, kRows, {dz.at<float>(), rank}, nullptr);
        ka::chunk(dx.p, xt, in, in, &cd32, 1, yt, kRows, {dz.at<float>(), rank}, nullptr);
        const auto g16 = y16.get(), g32 = y32.get(), gc16 = c16.get(), gc32 = c32.get();
        return gc16 == gc32 && (!window || (g16 == g32 && g16 == gc16));
    };
    bool ok = run_dense(2048, 2048, 8, Num::F32, Num::F32) &&
              run_dense(2048, 4096, 64, Num::F16, Num::BF16) &&
              run_dense(1024, 32768, 37, Num::BF16, Num::F32);
    // one-hot embedding
    {
        constexpr int kVocab = 2048, kN = 1024;
        const Pair p(kVocab, kN, 5, ft);
        const Dev da32(p.a.v), db32(p.b.v);
        const ka::Factors f16 = p.factors();
        const ka::Factors f32{da32.p, db32.p, nullptr, f16.scale, f16.rank, Num::F32, 0};
        std::vector<int32_t> ids(kRows);
        for (int32_t& id : ids) id = (int32_t) (rng() % kVocab);
        const Vals base((size_t) kRows * kN, Num::F32, 1.0f);
        const Dev di(ids), t16(std::vector<ka::Factors>{f16}), t32(std::vector<ka::Factors>{f32}), dm(std::vector<int32_t>(kRows, 0));
        Dev y16(base.raw), y32(base.raw);
        ka::embed_window(di.at<int32_t>(), kVocab, {t16.at<ka::Factors>(), y16.p, kN, kN}, kRows, {dm.at<int32_t>(), 1, 0}, nullptr);
        ka::embed_window(di.at<int32_t>(), kVocab, {t32.at<ka::Factors>(), y32.p, kN, kN}, kRows, {dm.at<int32_t>(), 1, 0}, nullptr);
        ok &= y16.get() == y32.get();
    }
    check(ok, std::string("native ") + name(ft) + " factors bit-identical to pre-widened F32");
}

void residual() {   // 4: four streams a token, x and y the same rows
    constexpr int kN = 2048, kStreams = 4, kTokens = 9, kRows = kTokens * kStreams;
    constexpr Num kNum = Num::F32;
    Pair v(kN, kN, 1);
    double len = 0;
    for (float x : v.a.v) len += (double) x * x;
    for (int j = 0; j < kN; ++j) {   // h -= (h . v) v
        const float u = (float) (v.a.v[(size_t) j] / std::sqrt(len));
        v.a.set((size_t) j, u);
        v.b.set((size_t) j, -u);
    }
    v.scale = 1.0f;
    v.da.put(v.a.raw);
    v.db.put(v.b.raw);
    const Vals h((size_t) kRows * kN, kNum, 3.0f);
    std::vector<int32_t> map((size_t) kTokens, 0);
    map[4] = -1;
    const Dev dt(std::vector<ka::Factors>{v.factors()}), dm(map);
    Dev dh(h.raw), dc(h.raw);
    const Dev dz(ka::scratch_floats(1, kRows, 1) * 4);
    const ka::Dest d{dt.at<ka::Factors>(), dh.p, kN, kN}, c{dt.at<ka::Factors>(), dc.p, kN, kN};
    ka::window(dh.p, kNum, kN, kN, &d, 1, kNum, kRows, {dm.at<int32_t>(), kStreams, 0}, {nullptr, 1}, nullptr);
    ka::chunk(dc.p, kNum, kN, kN, &c, 1, kNum, kRows, {dz.at<float>(), 1}, nullptr);
    const auto got = dh.get(), chunk = dc.get();
    bool ok = true, bits = true;
    Error worst;
    const size_t row = kN * size_of(kNum);
    for (int t = 0; t < kRows; ++t) {
        const size_t at = (size_t) t * kN;
        if (t / kStreams == 4) { bits &= same(got, t * row, h.raw, t * row, row); continue; }
        bits &= same(got, t * row, chunk, t * row, row);
        ok &= row_ok(v, 0, 1.0, kNum, [&](int i) { return h.v[at + i]; }, [&](int j) { return read(got, kNum, at + j); }, [&](int j) { return h.v[at + j]; }, worst);
    }
    check(ok && bits, std::string("a direction projected out of a residual stream, ") + name(kNum) + told(worst));
}

void embedding() {
    constexpr int kVocab = 5000, kN = 2304, kRows = 21;
    for (Num ft : {Num::F32, Num::BF16, Num::F16})
      for (int rank : {5, 280, 304, 512}) {
        const Pair p(kVocab, kN, rank, ft);
        std::vector<int32_t> ids((size_t) kRows);
        for (int32_t& i : ids) i = (int32_t) (rng() % kVocab);
        ids[3] = kVocab - 1;
        const Vals base((size_t) kRows * kN, Num::F32, 1.0f);
        const Dev di(ids), dt(std::vector<ka::Factors>{p.factors()}), dm(std::vector<int32_t>((size_t) kRows, 0));
        Dev dy(base.raw), dc(base.raw);
        ka::embed_window(di.at<int32_t>(), kVocab, {dt.at<ka::Factors>(), dy.p, kN, kN}, kRows, {dm.at<int32_t>(), 1, 0}, nullptr);
        ka::embed_chunk(di.at<int32_t>(), kVocab, {dt.at<ka::Factors>(), dc.p, kN, kN}, kRows, nullptr);
        const auto got = dy.get();
        bool ok = got == dc.get();
        Error worst;
        for (int t = 0; t < kRows; ++t)
            ok &= row_ok(p, 0, p.scale, Num::F32, [&](int i) { return i == ids[(size_t) t] ? 1.0f : 0.0f; },
                         [&](int j) { return read(got, Num::F32, (size_t) t * kN + j); },
                         [&](int j) { return base.v[(size_t) t * kN + j]; }, worst);
        check(ok, std::string("one-hot inputs [") + name(ft) + "] r=" + std::to_string(rank) + told(worst));
    }
}

void experts(int in, int out, int count, int rank, Num ft) {   // 6
    constexpr int kUsed = 4, kRows = 9, kPairs = kRows * kUsed;
    const Pair p(in, out, rank, ft, false, count), q(in, out, rank + 3, Num::F32, false, count);
    const Dev table(std::vector<ka::Factors>{p.factors(), q.factors()});
    std::vector<int32_t> map((size_t) kRows), ids((size_t) kPairs), dst((size_t) kPairs, -7);
    for (int t = 0; t < kRows; ++t) map[(size_t) t] = t % 3 - 1;   // the base, p, q
    for (int32_t& e : ids) e = (int32_t) (rng() % (unsigned) count);
    ids[5] = -1;
    // this card's entries: a shuffled part of the pairs, in two groups that begin past entry 0
    std::vector<int32_t> order((size_t) kPairs);
    for (int i = 0; i < kPairs; ++i) order[(size_t) i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    const std::vector<int32_t> start{2, 11, 30, 34}, groups{2};
    for (int i = 0; i < kPairs; ++i) dst[(size_t) i] = order[(size_t) i];
    const Vals base((size_t) kPairs * out, Num::F32, 1.0f);
    const Dev dm(map), di(ids), dd(dst), ds(start), dg(groups);
    const ka::WindowExperts plan{ds.at<int32_t>(), dg.at<int32_t>(), dd.at<int32_t>(), di.at<int32_t>(), kPairs, kUsed, count};
    const std::string id = " " + std::to_string(in) + ">" + std::to_string(out) + " r" + std::to_string(rank) + " " + name(ft);
    for (Num ht : {Num::F32, Num::F16, Num::BF16}) {
        const bool paired = ht != Num::F32;
        const Vals h((size_t) kPairs * in, ht, 1.0f);
        const Dev dh(h.raw);
        Dev dy(base.raw);
        ka::window_experts(table.at<ka::Factors>(), {dm.at<int32_t>(), 1, 1}, plan, dh.p, ht, paired, in, dy.at<float>(), out, nullptr, rank + 3);
        const auto got = dy.get();
        std::vector<bool> ran((size_t) kPairs);
        bool ok = true, still = true, bits = true;
        Error worst;
        const auto x_of = [&](int entry) {
            return [&, entry](int i) { return h.v[(size_t) entry * in + (paired ? kb::xt::xh_pos(i) : i)]; };
        };
        for (int i = start[0]; i < start[2]; ++i) {
            const int pair = dst[(size_t) i], e = ids[(size_t) pair], ad = map[(size_t) (pair / kUsed)];
            if (e < 0 || ad < 0) continue;
            ran[(size_t) pair] = true;
            const Pair& f = ad ? q : p;
            const size_t at = (size_t) pair * out;
            ok &= row_ok(f, e, f.scale, Num::F32, x_of(i), [&](int j) { return read(got, Num::F32, at + j); }, [&](int j) { return base.v[at + j]; }, worst);
            // the same row as a chunk's only one
            Vals plain((size_t) in, ht, 1.0f);
            for (int k = 0; k < in; ++k) plain.set((size_t) k, x_of(i)(k));
            Vals y0((size_t) out, Num::F32, 1.0f);
            for (int j = 0; j < out; ++j) y0.set((size_t) j, base.v[at + j]);
            const Dev dx(plain.raw);
            Dev one(y0.raw);
            ka::ChunkExperts c;
            c.n = 1;
            c.rows = 1;
            c.expert[0] = e;
            ka::chunk_experts(f.factors(), c, dx.p, ht, in, one.p, Num::F32, out, nullptr);
            bits &= same(one.get(), 0, got, at * 4, (size_t) out * 4);
        }
        for (int i = 0; i < kPairs; ++i)
            if (!ran[(size_t) i]) still &= same(got, (size_t) i * out * 4, base.raw, (size_t) i * out * 4, (size_t) out * 4);
        check(ok, "a window's experts" + id + ", h " + name(ht) + told(worst));
        check(still && bits, "  other tiers' pairs, dropped picks and the base's rows keep their bits; a chunk's row has the same");
    }
    // a chunk: segments of 1 to 700 rows, h rebased, a folded scale for two experts of three
    const std::vector<int32_t> bounds{40, 41, 741, 741, 750, 830};
    constexpr int kSeg = 5, kStart = 40, kEnd = 830;
    std::vector<float> folded{2.5f, 0.125f, 1.0f, 0.0f, 3.0f};
    const Dev db(bounds), df(folded);
    for (const auto& [ht, yt] : {std::pair{Num::F32, Num::F32}, {Num::F16, Num::F32}, {Num::BF16, Num::F32}, {Num::BF16, Num::BF16}}) {
        const Vals h((size_t) (kEnd - kStart) * in, ht, 1.0f), y0((size_t) kEnd * out, yt, 1.0f);
        const Dev dh(h.raw);
        Dev dy(y0.raw);
        ka::ChunkExperts c;
        c.n = kSeg;
        c.rows = kEnd - kStart;
        c.h_start = kStart;
        c.bounds = db.at<int32_t>();
        for (int s = 0; s < kSeg; ++s) {
            c.expert[s] = (s * 7 + 1) % count;
            c.down_scale[s] = s == 1 ? nullptr : df.at<float>((size_t) s);
        }
        ka::chunk_experts(p.factors(), c, dh.p, ht, in, dy.p, yt, out, nullptr);
        const auto got = dy.get();
        bool ok = same(got, 0, y0.raw, 0, (size_t) kStart * out * size_of(yt));
        Error worst;
        for (int s = 0; s < kSeg; ++s)
            for (int t = bounds[(size_t) s]; t < bounds[(size_t) s + 1]; t += t < bounds[(size_t) s] + 9 ? 1 : 97) {
                const size_t at = (size_t) t * out;
                if (s == 3) { ok &= same(got, at * size_of(yt), y0.raw, at * size_of(yt), (size_t) out * size_of(yt)); continue; }
                const double scale = (double) p.scale / (s == 1 ? 1.0f : folded[(size_t) s]);
                ok &= row_ok(p, c.expert[s], scale, yt, [&](int i) { return h.v[(size_t) (t - kStart) * in + i]; },
                             [&](int j) { return read(got, yt, at + j); }, [&](int j) { return y0.v[at + j]; }, worst);
            }
        check(ok, "a chunk's experts" + id + ", " + name(ht) + ">" + name(yt) + told(worst));
    }
}

void decode_tiling_parity() {   // 7: decode tiling across row/rank/width boundaries, solo and mixed, matches chunk bit-for-bit
    constexpr int kIn = 1024, kRows = 19, kPlaces = 2;
    constexpr Num yt = Num::F32;
    for (const auto& [out, bias] : {std::pair{512, false}, {8192, true}, {515, true}}) {
        const Pair r16(kIn, out, 16, Num::F32, bias), r17(kIn, out, 17, Num::F32, bias);
        const Pair r96(kIn, out, 96, Num::F32, bias), c0(kIn, out, 0, Num::F32, true);
        std::vector<ka::Factors> table(4 * kPlaces);
        table[0 * kPlaces + 1] = r16.factors();
        table[1 * kPlaces + 1] = r17.factors();
        table[2 * kPlaces + 1] = r96.factors();
        table[3 * kPlaces + 1] = c0.factors();
        const Pair* of[] = {&r16, &r17, &r96, &c0};
        const Vals x((size_t) kRows * kIn, Num::F32, 1.0f), base((size_t) kRows * out, yt, 1.0f);
        const size_t u = size_of(yt), row_b = (size_t) out * u;
        const Dev dx(x.raw), dt(table);
        const Dev dz(ka::scratch_floats(1, kRows, 96) * 4);
        const auto run_solo = [&](int ad, int max_r, int n, bool chunk) {
            std::vector<int32_t> map((size_t) n, ad);
            const Dev dm(map);
            Dev dy(base.raw);
            const ka::Dest d{dt.at<ka::Factors>(chunk ? (size_t) ad * kPlaces + 1 : 1), dy.p, out, out};
            if (chunk) ka::chunk(dx.p, Num::F32, kIn, kIn, &d, 1, yt, n, {dz.at<float>(), max_r}, nullptr);
            else ka::window(dx.p, Num::F32, kIn, kIn, &d, 1, yt, n, {dm.at<int32_t>(), 1, kPlaces}, {dz.at<float>(), max_r}, nullptr);
            return dy.get();
        };
        const auto solo16_w = run_solo(0, 16, kRows, false), solo16_c = run_solo(0, 16, kRows, true);
        const auto solo17_w = run_solo(1, 17, kRows, false), solo17_c = run_solo(1, 17, kRows, true);
        const auto solo96_w = run_solo(2, 96, kRows, false), solo96_c = run_solo(2, 96, kRows, true);
        const auto solo96_1 = run_solo(2, 96, 1, false), solo0_w = run_solo(3, 0, kRows, false);
        std::vector<int32_t> mix_map((size_t) kRows);
        for (int t = 0; t < kRows; ++t) mix_map[(size_t) t] = (t % 5) - 1;   // -1, r16, r17, r96, bias-only
        const Dev dm(mix_map);
        Dev dy(base.raw);
        const ka::Dest dm_dest{dt.at<ka::Factors>(1), dy.p, out, out};
        ka::window(dx.p, Num::F32, kIn, kIn, &dm_dest, 1, yt, kRows, {dm.at<int32_t>(), 1, kPlaces}, {dz.at<float>(), 96}, nullptr);
        const auto mixed_got = dy.get();
        bool ok = true, bits = (solo16_w == solo16_c) && (solo17_w == solo17_c) && (solo96_w == solo96_c) &&
                               same(solo96_1, 0, solo96_w, 0, row_b);
        Error worst;
        for (int t = 0; t < kRows; ++t) {
            const int ad = mix_map[(size_t) t];
            const std::vector<uint8_t>& want = ad < 0 ? base.raw : (ad == 0 ? solo16_w : ad == 1 ? solo17_w : ad == 2 ? solo96_w : solo0_w);
            bits &= same(mixed_got, (size_t) t * row_b, want, (size_t) t * row_b, row_b);
            if (ad >= 0) {
                const size_t at = (size_t) t * out;
                ok &= row_ok(*of[ad], 0, of[ad]->scale, yt, [&](int i) { return x.v[(size_t) t * kIn + i]; },
                             [&](int j) { return read(mixed_got, yt, at + j); }, [&](int j) { return base.v[at + j]; }, worst);
            }
        }
        const std::string tag = "tiling out=" + std::to_string(out) + " " + name(yt) + (bias ? " + b" : "");
        check(ok, tag + told(worst));
        check(bits, "  " + tag + ": mixed r16/r17/r96/bias matches solo and chunk bit-for-bit");
    }
}

}  // namespace

int main() {
    std::printf("adapter_parity\n");
    for (Num x : {Num::F32, Num::F16, Num::BF16})
        for (Num y : {Num::F32, Num::BF16}) widths("q+k+v", 2048, {8192, 512, 512}, 8, x, y, false);
    for (int r : {1, 2, 7, 16, 17, 37, 64, 96, 256, 257, 280, 304, 512}) widths("qkv+z+a+b", 2048, {8192, 4096, 32, 32}, r, Num::F32, Num::F32, false);
    widths("high-rank ssm out", 4096, {2048}, 280, Num::F32, Num::F32, false, Num::BF16);
    widths("high-rank ssm out", 4096, {2048}, 304, Num::F16, Num::BF16, false, Num::F16);
    widths("attention out", 4096, {2048}, 16, Num::F16, Num::F32, false);
    widths("attention out", 4096, {2048}, 17, Num::F16, Num::F32, false);
    widths("attention out", 6144, {2560}, 32, Num::F32, Num::BF16, true);
    widths("MLP down", 19968, {6656}, 8, Num::BF16, Num::BF16, false);
    widths("shared gate+up", 2048, {512, 512}, 128, Num::F32, Num::F32, false);
    widths("q+k+v", 2048, {8192, 512, 512}, 8, Num::F32, Num::F32, false, Num::BF16);
    widths("q+k+v", 2048, {8192, 512, 512}, 8, Num::F16, Num::BF16, false, Num::F16);
    widths("q+k+v", 2048, {8192, 512, 512}, 64, Num::F16, Num::BF16, false, Num::BF16);
    widths("attention out", 4096, {2048}, 32, Num::BF16, Num::F32, true, Num::F16);
    widths("head", 2048, {200064}, 37, Num::F32, Num::F32, false);
    widths("head", 2048, {200064}, 37, Num::F32, Num::F32, false, Num::BF16);
    widths("head", 2048, {200064}, 96, Num::F32, Num::F32, false);
    // Unaligned input/output widths, tiny widths, misaligned pointers with canaries, multi-slab chunk, high-rank in-place,
    // and full 32-row wide-head tile (35 rows = one full 32-row block + 3-row tail).
    widths("odd widths", 387, {515, 131}, 37, Num::F32, Num::BF16, true, Num::BF16);
    widths("odd widths", 387, {515}, 8, Num::BF16, Num::F32, true, Num::F16);
    widths("tiny widths", 3, {1, 2, 3}, 5, Num::F32, Num::F32, true, Num::F32);
    widths("tiny widths", 1, {3}, 17, Num::BF16, Num::BF16, true, Num::F16);
    // Aligned widths/strides with +1 element misaligned X, Y, A, B, bias pointers and canary sentinels around Y.
    {
        constexpr int kIn = 512, kOut = 256, kRows = 19, kRank = 33, kPad = 1;
        const Pair p(kIn, kOut, kRank, Num::BF16, true);
        const Vals x((size_t) kRows * kIn, Num::BF16, 1.0f), base((size_t) kRows * kOut, Num::F32, 1.0f);
        auto shift = [](const std::vector<uint8_t>& src, size_t esz, uint8_t canary) {
            std::vector<uint8_t> out(src.size() + 2 * esz, canary);
            std::memcpy(out.data() + esz, src.data(), src.size());
            return out;
        };
        std::vector<uint8_t> bias_raw(p.bias.size() * 4);
        std::memcpy(bias_raw.data(), p.bias.data(), bias_raw.size());
        const auto a_pad = shift(p.a.raw, 2, 0x5a), b_pad = shift(p.b.raw, 2, 0x5a);
        const auto bias_pad = shift(bias_raw, 4, 0x5a), x_pad = shift(x.raw, 2, 0x5a);
        const auto y_pad = shift(base.raw, 4, 0xa5);
        const Dev da(a_pad), db(b_pad), dbias(bias_pad), dx(x_pad);
        ka::Factors pf = p.factors();
        pf.a = (const uint16_t*) da.p + kPad;
        pf.b = (const uint16_t*) db.p + kPad;
        pf.bias = (const float*) dbias.p + kPad;
        const Dev dt(std::vector<ka::Factors>{pf}), dm(std::vector<int32_t>(kRows, 0));
        const Dev dz(ka::scratch_floats(1, kRows, kRank) * 4);
        Dev yw(y_pad), yc(y_pad);
        const ka::Dest dw{dt.at<ka::Factors>(), (float*) yw.p + kPad, kOut, kOut};
        const ka::Dest dc{dt.at<ka::Factors>(), (float*) yc.p + kPad, kOut, kOut};
        ka::window((const uint16_t*) dx.p + kPad, Num::BF16, kIn, kIn, &dw, 1, Num::F32, kRows, {dm.at<int32_t>(), 1, 0}, {dz.at<float>(), kRank}, nullptr);
        ka::chunk((const uint16_t*) dx.p + kPad, Num::BF16, kIn, kIn, &dc, 1, Num::F32, kRows, {dz.at<float>(), kRank}, nullptr);
        const auto gw_pad = yw.get(), gc_pad = yc.get();
        const auto canary = [](uint8_t v) { return v == 0xa5; };
        bool ok = gw_pad == gc_pad && std::all_of(gw_pad.begin(), gw_pad.begin() + 4, canary) && std::all_of(gw_pad.end() - 4, gw_pad.end(), canary);
        std::vector<uint8_t> gw(gw_pad.begin() + 4, gw_pad.end() - 4);
        Error worst;
        for (int t = 0; t < kRows; ++t)
            ok &= row_ok(p, 0, p.scale, Num::F32, [&](int i) { return x.v[(size_t) t * kIn + i]; },
                         [&](int j) { return read(gw, Num::F32, (size_t) t * kOut + j); },
                         [&](int j) { return base.v[(size_t) t * kOut + j]; }, worst);
        check(ok, "misaligned +1 base pointers with canaries (BF16>F32, r=33, 19 rows) match chunk bit-for-bit" + told(worst));
    }
    // Multi-dest fused output buffer with non-multiple-of-4 column offsets.
    {
        constexpr int kIn = 512, kOut0 = 257, kOut1 = 129, kLd = kOut0 + kOut1, kRows = 17, kRank = 33;
        const Pair p0(kIn, kOut0, kRank, Num::F32, true), p1(kIn, kOut1, kRank, Num::BF16, false);
        const Vals x((size_t) kRows * kIn, Num::F32, 1.0f), base((size_t) kRows * kLd, Num::F32, 1.0f);
        const Dev dx(x.raw), dt(std::vector<ka::Factors>{p0.factors(), p1.factors()}), dm(std::vector<int32_t>(kRows, 0));
        const Dev dz(ka::scratch_floats(2, kRows, kRank) * 4);
        Dev yw(base.raw), yc(base.raw);
        const ka::Dest dw[2] = {{dt.at<ka::Factors>(0), yw.p, kLd, kOut0}, {dt.at<ka::Factors>(1), (float*) yw.p + kOut0, kLd, kOut1}};
        const ka::Dest dc[2] = {{dt.at<ka::Factors>(0), yc.p, kLd, kOut0}, {dt.at<ka::Factors>(1), (float*) yc.p + kOut0, kLd, kOut1}};
        ka::window(dx.p, Num::F32, kIn, kIn, dw, 2, Num::F32, kRows, {dm.at<int32_t>(), 1, 2}, {dz.at<float>(), kRank}, nullptr);
        ka::chunk(dx.p, Num::F32, kIn, kIn, dc, 2, Num::F32, kRows, {dz.at<float>(), kRank}, nullptr);
        const auto gw = yw.get(), gc = yc.get();
        Error worst;
        bool ok = gw == gc;
        for (int t : {0, 7, 16}) {
            ok &= row_ok(p0, 0, p0.scale, Num::F32, [&](int i) { return x.v[(size_t) t * kIn + i]; },
                         [&](int j) { return read(gw, Num::F32, (size_t) t * kLd + j); },
                         [&](int j) { return base.v[(size_t) t * kLd + j]; }, worst);
            ok &= row_ok(p1, 0, p1.scale, Num::F32, [&](int i) { return x.v[(size_t) t * kIn + i]; },
                         [&](int j) { return read(gw, Num::F32, (size_t) t * kLd + kOut0 + j); },
                         [&](int j) { return base.v[(size_t) t * kLd + kOut0 + j]; }, worst);
        }
        check(ok, "fused multi-dest with unaligned column offset (257+129, r=33, 17 rows) matches chunk bit-for-bit" + told(worst));
    }
    // Multi-slab prompt chunk (4097 rows > kSlab = 4096) and high-rank in-place (x == y, r = 17 and 64).
    {
        constexpr int kIn = 256, kOut = 256, kRows = 4097, kRank = 33;
        const Pair p(kIn, kOut, kRank, Num::BF16, true);
        const Vals x((size_t) kRows * kIn, Num::BF16, 1.0f), base((size_t) kRows * kOut, Num::F32, 1.0f);
        const Dev dx(x.raw), dt(std::vector<ka::Factors>{p.factors()});
        const Dev dz(ka::scratch_floats(1, kRows, kRank) * 4);
        Dev yc(base.raw);
        const ka::Dest dc{dt.at<ka::Factors>(), yc.p, kOut, kOut};
        ka::chunk(dx.p, Num::BF16, kIn, kIn, &dc, 1, Num::F32, kRows, {dz.at<float>(), kRank}, nullptr);
        const auto gc = yc.get();
        Error worst;
        bool ok = true;
        for (int t : {0, 15, 4095, 4096})
            ok &= row_ok(p, 0, p.scale, Num::F32, [&](int i) { return x.v[(size_t) t * kIn + i]; },
                         [&](int j) { return read(gc, Num::F32, (size_t) t * kOut + j); },
                         [&](int j) { return base.v[(size_t) t * kOut + j]; }, worst);
        check(ok, "multi-slab chunk 4097 rows (r=33, BF16->F32)" + told(worst));
    }
    for (int r : {17, 64, 280, 304, 512}) {
        constexpr int kD = 512, kRows = 17;
        const Pair p(kD, kD, r, Num::F32, true);
        const Vals base((size_t) kRows * kD, Num::F32, 1.0f);
        const Dev dt(std::vector<ka::Factors>{p.factors()}), dm(std::vector<int32_t>(kRows, 0));
        const Dev dz(ka::scratch_floats(1, kRows, r) * 4);
        Dev yw(base.raw), yc(base.raw);
        const ka::Dest dw{dt.at<ka::Factors>(), yw.p, kD, kD}, dc{dt.at<ka::Factors>(), yc.p, kD, kD};
        ka::window(yw.p, Num::F32, kD, kD, &dw, 1, Num::F32, kRows, {dm.at<int32_t>(), 1, 0}, {dz.at<float>(), r}, nullptr);
        ka::chunk(yc.p, Num::F32, kD, kD, &dc, 1, Num::F32, kRows, {dz.at<float>(), r}, nullptr);
        const auto gw = yw.get(), gc = yc.get();
        Error worst;
        bool ok = gw == gc;
        for (int t : {0, 8, 16})
            ok &= row_ok(p, 0, p.scale, Num::F32, [&](int i) { return base.v[(size_t) t * kD + i]; },
                         [&](int j) { return read(gw, Num::F32, (size_t) t * kD + j); },
                         [&](int j) { return base.v[(size_t) t * kD + j]; }, worst);
        check(ok, "high-rank in-place r=" + std::to_string(r) + " (17 rows) matches chunk bit-for-bit" + told(worst));
    }
    // Mixed ranks (0, 1, 33, 256) on wide head boundary out=32769 across 33 rows.
    {
        constexpr int kIn = 512, kOut = 32769, kRows = 33;
        const Pair p0(kIn, kOut, 0, Num::F32, true), p1(kIn, kOut, 1, Num::BF16, false),
                   p33(kIn, kOut, 33, Num::F16, true), p256(kIn, kOut, 256, Num::F32, false);
        const Pair* ps[4] = {&p0, &p1, &p33, &p256};
        const Vals x((size_t) kRows * kIn, Num::F32, 1.0f), base((size_t) kRows * kOut, Num::F32, 1.0f);
        const Dev dx(x.raw), dt(std::vector<ka::Factors>{p0.factors(), p1.factors(), p33.factors(), p256.factors()});
        std::vector<int32_t> map(kRows);
        for (int t = 0; t < kRows; ++t) map[(size_t) t] = (t % 5) - 1;
        const Dev dm(map), dz(ka::scratch_floats(1, kRows, 256) * 4);
        Dev yw(base.raw);
        const ka::Dest dw{dt.at<ka::Factors>(), yw.p, kOut, kOut};
        ka::window(dx.p, Num::F32, kIn, kIn, &dw, 1, Num::F32, kRows, {dm.at<int32_t>(), 1, 1}, {dz.at<float>(), 256}, nullptr);
        const auto gw = yw.get();
        Error worst;
        bool ok = true;
        for (int t : {0, 1, 2, 3, 4, 31, 32}) {
            const int ad = map[(size_t) t];
            const size_t at = (size_t) t * kOut;
            if (ad < 0) ok &= same(gw, at * 4, base.raw, at * 4, (size_t) kOut * 4);
            else ok &= row_ok(*ps[ad], 0, ps[ad]->scale, Num::F32, [&](int i) { return x.v[(size_t) t * kIn + i]; },
                              [&](int j) { return read(gw, Num::F32, at + j); },
                              [&](int j) { return base.v[at + j]; }, worst);
        }
        check(ok, "wide head mixed ranks 0/1/33/256 (33 rows, out=32769)" + told(worst));
    }
    {
        constexpr int kIn = 512, kOut = 32770, kRows = 35;
        const Pair p(kIn, kOut, 64, Num::BF16, true);
        const Vals x((size_t) kRows * kIn, Num::F32, 1.0f), base((size_t) kRows * kOut, Num::F32, 1.0f);
        const Dev dx(x.raw), dt(std::vector<ka::Factors>{p.factors()}), dm(std::vector<int32_t>(kRows, 0));
        const Dev dz(ka::scratch_floats(1, kRows, 64) * 4);
        Dev yw(base.raw), yc(base.raw);
        const ka::Dest dw{dt.at<ka::Factors>(), yw.p, kOut, kOut}, dc{dt.at<ka::Factors>(), yc.p, kOut, kOut};
        ka::window(dx.p, Num::F32, kIn, kIn, &dw, 1, Num::F32, kRows, {dm.at<int32_t>(), 1, 0}, {dz.at<float>(), 64}, nullptr);
        ka::chunk(dx.p, Num::F32, kIn, kIn, &dc, 1, Num::F32, kRows, {dz.at<float>(), 64}, nullptr);
        const auto gw = yw.get(), gc = yc.get();
        Error worst;
        bool ok = gw == gc;
        for (int t : {0, 15, 31, 32, 34})
            ok &= row_ok(p, 0, p.scale, Num::F32, [&](int i) { return x.v[(size_t) t * kIn + i]; },
                         [&](int j) { return read(gw, Num::F32, (size_t) t * kOut + j); },
                         [&](int j) { return base.v[(size_t) t * kOut + j]; }, worst);
        check(ok, "wide head 35 rows (full 32-row tile + tail, unaligned out) matches chunk bit-for-bit" + told(worst));
    }
    for (const auto& [xt, yt] : {std::pair{Num::F16, Num::F32}, {Num::F32, Num::BF16}}) {
        float rows[1] = {};
        int32_t map[1] = {};
        const ka::Dest d{nullptr, rows, 1, 1};
        bool refused = false;
        try { ka::window(map, xt, 1, 1, &d, 1, yt, 1, {map, 1, 0}, {rows, 1}, nullptr); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, std::string("a window of ") + name(xt) + ">" + name(yt) + " rows is refused");
    }
    widened_exact(Num::BF16);
    widened_exact(Num::F16);
    mixed(2048);
    mixed(32768);
    decode_tiling_parity();
    residual();
    embedding();
    experts(512, 2048, 256, 2, Num::BF16);
    experts(512, 2048, 256, 2, Num::F16);
    experts(640, 2560, 512, 1, Num::F32);
    // Each mixed window also contains rank + 3. Check the last compact and first wide table.
    experts(512, 2048, 5, 253, Num::F16);
    experts(512, 2048, 5, 254, Num::F16);
    experts(512, 2048, 5, 280, Num::BF16);
    experts(512, 2048, 5, 304, Num::F16);
    experts(512, 2048, 5, 509, Num::F32);
    experts(1152, 2304, 128, 16, Num::F32);
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
