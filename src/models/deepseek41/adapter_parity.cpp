// src/models/deepseek41/adapter_parity.cpp - an adapter beside one synthetic layer's weights against the same layer with the
// product merged into them: every place of the attention and the shared expert, in a decode window and in a prompt chunk; the steps on
// outputs, the Engram's and the residual streams' against the CPU; a window of several adapters against each alone.
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include "basalt/artifact/dequant.hpp"

#include <filesystem>
#include <fstream>
#include <random>

namespace basalt::models::deepseek41 {

constexpr int kRows = kMaxT, kRank = 4;
constexpr int kQ8 = 8;   // ggml's Q8_0: 32 values, an fp16 scale and their int8
namespace fs = std::filesystem;

struct Matrix {
    std::string name;
    At at;
    int in, out;
    std::vector<float> w, a, b;   // [out][in], [rank][in], [rank][out]
};

std::vector<uint8_t> q8_0(const std::vector<float>& w) {
    std::vector<uint8_t> out(w.size() / 32 * 34);
    for (size_t i = 0; i < w.size() / 32; ++i) {
        float top = 0;
        for (int j = 0; j < 32; ++j) top = std::max(top, std::fabs(w[i * 32 + j]));
        const __half d = __float2half(top / 127.f);
        std::memcpy(&out[i * 34], &d, 2);
        for (int j = 0; j < 32; ++j) out[i * 34 + 2 + j] = (uint8_t) (int8_t) std::clamp(std::lround(w[i * 32 + j] / __half2float(d)), -127l, 127l);
    }
    return out;
}

// MXFP8 blocks of 128 values under one scale, 2^-6.
std::vector<uint8_t> mxfp8(const std::vector<float>& w) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i < w.size(); ++i) {
        if (i % 128 == 0) out.insert(out.end(), 4, 121);
        out.push_back(__nv_fp8_e4m3(w[i] * 64.f).__x);
    }
    return out;
}

// A GGUF file of FP32 tensors, each a multiple of 32 bytes.
struct Named { std::string name; std::vector<uint64_t> dims; std::vector<float> v; };
void write(const fs::path& path, const std::vector<std::pair<std::string, std::string>>& meta, const std::vector<Named>& tensors) {
    std::string h = "GGUF", data;
    const auto put = [&](const auto& v) { h.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
    const auto text = [&](const std::string& s) { put((uint64_t) s.size()), h += s; };
    put((uint32_t) 3), put((uint64_t) tensors.size()), put((uint64_t) meta.size() + 1);
    for (const auto& [k, v] : meta) text(k), put((uint32_t) 8), text(v);
    text("adapter.lora.alpha"), put((uint32_t) 6), put((float) kRank);
    for (const Named& t : tensors) {
        text(t.name), put((uint32_t) t.dims.size());
        for (const uint64_t d : t.dims) put(d);
        put((uint32_t) 0), put((uint64_t) data.size());
        data.append(reinterpret_cast<const char*>(t.v.data()), t.v.size() * 4);
    }
    h.resize((h.size() + 31) / 32 * 32);
    std::ofstream(path, std::ios::binary) << h << data;
}

struct Synthetic {
    DsModel m;
    std::vector<Matrix> mats;
    std::vector<float> vector = dstest::randn(kAttnEmbd, 9);   // the last adapter: added to the residual streams
    cudaStream_t st = nullptr;

    void tensor(const std::string& name, int type, const void* data, size_t bytes) {
        DevTensor& t = m.dev_["blk.0." + name];
        t.type = type, t.bytes = bytes;
        dstest::check(cudaMalloc(&t.ptr, bytes), "a tensor");
        dstest::check(core::device_copy(t.ptr, data, bytes, cudaMemcpyHostToDevice), "a tensor");
    }
    void floats(const std::string& name, const std::vector<float>& v) { tensor(name, 0, v.data(), v.size() * 4); }

    bool build(std::string& err) {
        dstest::check(cudaStreamCreate(&st), "stream");
        Geometry& g = m.pack_.geo;
        g.n_layers = 1, g.n_embd = kAttnEmbd, g.n_ff_exp = 2304, g.n_shared = 1, g.n_used = 6, g.n_expert = 384;
        g.compress_ratio = {0}, g.clamp_shexp = {10.f};
        m.pack_.engram.layers = {0}, m.pack_.engram.hash.n_gram = 2, m.pack_.engram.hash.n_head = 1;
        m.ctx_ = 4096;
        m.kv_pool_[0].pool.set_budget(256ull << 20);
        for (const auto& [name, at] : {std::pair{"attn_kv", At::Kv}, {"attn_q_a", At::Qa}, {"attn_q_b", At::Qb}, {"attn_output_b", At::Out},
                                       {"ffn_gate_shexp", At::Gate}, {"ffn_up_shexp", At::Up}, {"ffn_down_shexp", At::Down}, {"engram_kv", At::Engram},
                                       {"attn_output_b", At::OutAfter}, {"ffn_down_shexp", At::DownAfter}}) {
            const adapter::Place p = m.places().list[(size_t) place_of(0, at)];
            const uint32_t seed = 100 + 3 * (uint32_t) at;
            Matrix x{p.gguf[0].name, at, p.in, p.out, {}, dstest::randn((size_t) kRank * p.in, seed + 1, 1.f / std::sqrt((float) p.in)),
                     dstest::randn((size_t) kRank * p.out, seed + 2, 0.5f)};
            if (at != At::Engram && at != At::OutAfter && at != At::DownAfter) {
                x.w = dstest::randn((size_t) p.in * p.out, seed, 1.f / std::sqrt((float) p.in));
                const std::vector<uint8_t> q = q8_0(x.w);
                tensor(std::string(name) + ".weight", kQ8, q.data(), q.size());
            }
            mats.push_back(std::move(x));
        }
        const std::vector<uint8_t> oa = q8_0(dstest::randn((size_t) kAttnGroups * kAttnOutRank * kAttnGroupIn, 7, 1.f / std::sqrt((float) kAttnGroupIn)));
        tensor("attn_output_a.weight", kQ8, oa.data(), oa.size());
        floats("attn_kv_a_norm.weight", std::vector<float>(kLatent, 1.f));
        floats("attn_q_a_norm.weight", std::vector<float>(kAttnQRank, 1.f));
        floats("attn_sinks.weight", std::vector<float>((size_t) kAttnHeads * kAttnHeadDim, 0.f));
        const fs::path dir = fs::temp_directory_path() / ("ds41_adapter_parity_" + std::to_string(std::random_device{}()));
        fs::create_directories(dir);
        std::vector<adapter::Named> named;
        for (const Matrix& x : mats) {
            const fs::path f = dir / (x.name + ".gguf");
            std::vector<float> b(x.b.size());   // the file's order: an output's ranks side by side
            for (int r = 0; r < kRank; ++r)
                for (int j = 0; j < x.out; ++j) b[(size_t) j * kRank + r] = x.b[(size_t) r * x.out + j];
            write(f, {{"general.architecture", "deepseek41"}, {"general.type", "adapter"}, {"adapter.type", "lora"}},
                  {{x.name + ".lora_a", {(uint64_t) x.in, (uint64_t) kRank}, x.a}, {x.name + ".lora_b", {(uint64_t) kRank, (uint64_t) x.out}, b}});
            named.push_back({x.name, {{f.string()}}});
        }
        const fs::path v = dir / "vector.gguf";
        write(v, {{"general.architecture", "controlvector"}}, {{"direction.0", {(uint64_t) kAttnEmbd}, vector}});
        named.push_back({"vector", {{v.string(), 1.f, -1, -1, "add"}}});
        bool ok = m.bank_.read(m.places(), named, err);
        std::string missing;
        if (ok && (m.bank_.holds(0, 1, false, missing) || missing.find("runs layer 0 without the factors of adapter blk.0.attn_kv") == std::string::npos)) {
            err = "a card without factors was taken for one that has them: " + missing;
            return false;
        }
        ok = ok && m.bank_.upload(err) && m.bank_.holds(0, 1, true, err);
        fs::remove_all(dir);
        g.adapter_rank = m.bank_.max_rank();
        return ok;
    }

    /// The shared expert's own weights in MXFP8 from here on.
    void shared_mxfp8() {
        for (const Matrix& x : mats) {
            if (x.w.empty() || (x.at != At::Gate && x.at != At::Up && x.at != At::Down)) continue;
            cudaFree(m.dev_.at(x.name).ptr);
            const std::vector<uint8_t> w = mxfp8(x.w);
            tensor(x.name.substr(std::strlen("blk.0.")), kMxfp8, w.data(), w.size());
        }
    }

    /// The layer with matrix `i` holding the adapter's product (`on`), or its own weights again.
    void merge(size_t i, bool on) {
        const Matrix& x = mats[i];
        std::vector<float> w = x.w;
        for (int j = 0; on && j < x.out; ++j)
            for (int r = 0; r < kRank; ++r) {
                const float b = x.b[(size_t) r * x.out + j];
                for (int k = 0; k < x.in; ++k) w[(size_t) j * x.in + k] += b * x.a[(size_t) r * x.in + k];
            }
        const std::vector<uint8_t> q = q8_0(w);
        dstest::check(core::device_copy(m.dev_.at(x.name).ptr, q.data(), q.size(), cudaMemcpyHostToDevice), "merge");
    }
};

/// The shared expert of the prompt path without the experts' tier it opens with.
struct PromptShared {
    PrefillFfnImpl f;
    PromptShared(const DsModel& m, LayerOps& ops, size_t R = kSharedRows) : f(m, ops, (int) R, 0) {
        namespace mmq = basalt::prefill::mmq;
        const size_t F = (size_t) m.geo().n_ff_exp;
        f.max_rows_ = (int64_t) R;
        std::vector<int32_t> ident(R);
        for (size_t i = 0; i < R; ++i) ident[i] = (int32_t) i;
        const bool ok = f.dev(f.xq1_, mmq::q8_bytes((int64_t) R, m.geo().n_embd)) && f.dev(f.xq2_, mmq::q8_bytes((int64_t) R, (int64_t) F)) &&
                        f.dev(f.gu_, 3 * R * F * 4) && f.dev(f.sbnd_, 32) && f.dev(f.ident_, R * 4);
        dstest::check(ok ? core::device_copy(f.ident_, ident.data(), R * 4, cudaMemcpyHostToDevice) : cudaErrorMemoryAllocation, "the prompt's buffers");
    }
};

std::vector<float> step(const Matrix& x, const std::vector<float>& in, std::vector<float> y, int rows) {
    for (int t = 0; t < rows; ++t)
        for (int r = 0; r < kRank; ++r) {
            double z = 0;
            for (int k = 0; k < x.in; ++k) z += (double) x.a[(size_t) r * x.in + k] * in[(size_t) t * x.in + k];
            for (int j = 0; j < x.out; ++j) y[(size_t) t * x.out + j] += (float) (z * x.b[(size_t) r * x.out + j]);
        }
    return y;
}

int run() {
    dstest::Verdict v;
    std::string err;
    Synthetic s;
    const auto need = [&](bool ok, const char* what) {
        if (ok) return;
        std::printf("%s: %s\n", what, err.c_str());
        std::exit(1);
    };
    need(s.build(err), "the synthetic layer");
    KernelOps ops(s.m, 0);
    need(ops.init(0, err) && ops.ensure_positions(1024, err) && ops.open_batch(1024, err), "the layer's operations");
    PromptShared prompt(s.m, ops);
    const size_t E = (size_t) kAttnEmbd;
    const std::vector<float> x = dstest::randn(kRows * E, 3);
    dstest::Dev<float> dx(x), dy(kRows * E);

    enum Path { WindowAttention, PromptAttention, WindowShared, PromptShared_ };
    const auto out = [&](Path p, const std::vector<int32_t>& adapters) {
        ops.set_adapter(p == PromptAttention || p == PromptShared_ ? adapters[0] : -1);
        ops.stage_adapters(p == WindowAttention || p == WindowShared ? adapters : std::vector<int32_t>(kRows, -1), s.st);
        ops.stage_positions(0, kRows, s.st);
        const bool ok = p == WindowAttention   ? ops.attn_impl(0, kRows, dx.p, dy.p, s.st, err)
                        : p == PromptAttention ? ops.attention_batch(0, 0, kRows, nullptr, dx.p, dy.p, (int) E, s.st, err)
                        : p == WindowShared    ? ops.shared_impl(0, kRows, dx.p, dy.p, s.st, err)
                                               : prompt.f.shared(0, kRows, dx.p, dy.p, s.st, err);
        need(ok && cudaDeviceSynchronize() == cudaSuccess, "a path");
        return dy.down();
    };
    const auto all = [](int a) { return std::vector<int32_t>(kRows, a); };
    const std::vector<float> plain[4] = {out(WindowAttention, all(-1)), out(PromptAttention, all(-1)), out(WindowShared, all(-1)), out(PromptShared_, all(-1))};
    v.expect(dstest::compare(plain[0], plain[1]).rms_rel < 0.05 && dstest::compare(plain[2], plain[3]).rms_rel < 0.05, "the plain layer: window and prompt agree");

    std::vector<std::vector<float>> alone(s.mats.size());
    for (size_t i = 0; i < s.mats.size(); ++i) {
        const Matrix& m = s.mats[i];
        if (m.at == At::Engram) continue;
        const bool ffn = m.at == At::Gate || m.at == At::Up || m.at == At::Down || m.at == At::DownAfter;
        for (const Path p : ffn ? std::array{WindowShared, PromptShared_} : std::array{WindowAttention, PromptAttention}) {
            const std::vector<float> got = out(p, all((int) i));
            if (p == WindowShared) alone[i] = got;
            std::vector<float> want;
            if (m.w.empty()) {
                want = step(m, plain[p], plain[p], kRows);
            } else {
                s.merge(i, true);
                want = out(p, all(-1));
                s.merge(i, false);
            }
            const double off = dstest::compare(got, want).rms_rel, moved = dstest::compare(plain[p], want).rms_rel;
            std::printf("%-28s %s: beside against %s %.2g, the plain layer is %.2g away\n", m.name.c_str(), p == WindowAttention || p == WindowShared ? "window" : "prompt",
                        m.w.empty() ? "the CPU" : "merged", off, moved);
            v.expect(off < (m.w.empty() ? 1e-5 : 0.05) && moved > 0.2, m.name.c_str());
        }
    }

    // a window of the plain model and four adapters on the shared expert, whose rows do not read each other
    std::vector<int32_t> rows(kRows, -1);
    std::vector<int32_t> ffn;
    for (size_t i = 0; i < alone.size(); ++i)
        if (!alone[i].empty()) ffn.push_back((int32_t) i);
    for (int t = 0; t < kRows; ++t) rows[(size_t) t] = t % 5 == 4 ? -1 : ffn[(size_t) (t % 5)];
    const std::vector<float> mixed = out(WindowShared, rows);
    bool bits = true;
    for (int t = 0; t < kRows; ++t) {
        const std::vector<float>& ref = rows[(size_t) t] < 0 ? plain[WindowShared] : alone[(size_t) rows[(size_t) t]];
        bits &= std::memcmp(&mixed[(size_t) t * E], &ref[(size_t) t * E], E * 4) == 0;
    }
    v.expect(bits, "each row of a mixed window has its adapter's bits, the plain rows the plain layer's");

    for (size_t i = 0; i < s.mats.size(); ++i) {
        const Matrix& m = s.mats[i];
        if (m.at != At::Engram) continue;
        const std::vector<float> in = dstest::randn((size_t) kRows * m.in, 11), y = dstest::randn((size_t) kRows * m.out, 12);
        dstest::Dev<float> di(in), d(y);
        ops.set_adapter((int) i);
        ops.adapt_chunk(0, At::Engram, di.p, d.p, kRows, s.st);
        dstest::check(cudaStreamSynchronize(s.st), "the Engram's step");
        v.expect(dstest::compare(d.down(), step(m, in, y, kRows)).rms_rel < 1e-5, "the Engram's step");
    }
    const std::vector<float> streams = dstest::randn((size_t) kRows * kHcMult * E, 13);
    std::vector<float> steered = streams;
    for (size_t i = 0; i < steered.size(); ++i) steered[i] += s.vector[i % E];
    for (const bool window : {true, false}) {
        dstest::Dev<float> d(streams);
        ops.set_adapter((int) s.mats.size());
        ops.stage_adapters(all((int) s.mats.size()), s.st);
        if (window) ops.adapt_window(0, At::Stream, d.p, d.p, kRows, s.st);
        else ops.adapt_chunk(0, At::Stream, d.p, d.p, kRows, s.st);
        dstest::check(cudaStreamSynchronize(s.st), "the streams' step");
        v.expect(dstest::compare(d.down(), steered).rms_rel < 1e-6, "a vector on every residual stream");
    }
    // Shared AttnBatch rebind across two sessions: exact pointer reuse and bitwise parity with switching adapters.
    {
        struct SharedSentinel final : Prefill {
            bool run(const int32_t*, int, int64_t, int64_t, std::vector<int32_t>&, std::string&,
                     const model::PrefillCallbacks&, const int32_t*, int) override { return false; }
            bool left_rows() const override { return false; }
            bool run_embeddings(const float*, int, int64_t, std::vector<int32_t>&, std::string&,
                                const model::PrefillCallbacks&) override { return false; }
            int capacity() const override { return 1024; }
            bool rebind(LayerOps* const[2], void* const[2], std::string&) override { return true; }
            void detach() override {}
        };
        int attn_ad = -1;
        for (size_t i = 0; i < s.mats.size() && attn_ad < 0; ++i)
            if (s.mats[i].at == At::Kv) attn_ad = (int) i;
        need(attn_ad >= 0, "an attention adapter");
        const std::vector<float> ref_ad = out(PromptAttention, all(attn_ad));
        s.m.shared_prefill() = std::make_shared<SharedSentinel>();
        const AttnBatch* batch0 = s.m.shared_attn_batch(0).get();
        v.expect(batch0 != nullptr, "shared AttnBatch is populated by open_batch");
        ops.close_batch();
        v.expect(s.m.shared_attn_batch(0).get() == batch0, "shared AttnBatch stays alive across detach while shared Prefill is live");
        KernelOps ops2(s.m, 0);
        need(ops2.init(0, err) && ops2.ensure_positions(1024, err) && ops2.open_batch(1024, err), "second slot ops");
        v.expect(s.m.shared_attn_batch(0).get() == batch0, "second slot rebinds the exact same AttnBatch instance");
        auto run2 = [&](int ad) {
            ops2.set_adapter(ad);
            need(ops2.attention_batch(0, 0, kRows, nullptr, dx.p, dy.p, (int) E, s.st, err) &&
                 cudaDeviceSynchronize() == cudaSuccess, "rebound attention_batch");
            return dy.down();
        };
        const std::vector<float> got_plain = run2(-1);
        const std::vector<float> got_ad = run2(attn_ad);
        v.expect(std::memcmp(got_plain.data(), plain[PromptAttention].data(), got_plain.size() * 4) == 0,
                 "rebound AttnBatch matches base PromptAttention bitwise");
        v.expect(std::memcmp(got_ad.data(), ref_ad.data(), got_ad.size() * 4) == 0,
                 "rebound AttnBatch switches to second slot's adapter bitwise");
        ops2.close_batch();
        s.m.clear_shared_prefill();
        v.expect(s.m.shared_attn_batch(0) == nullptr && s.m.shared_attn_batch_cap(0) == 0,
                 "clear_shared_prefill releases shared AttnBatch");
    }
    // MXFP8 weights take a longer chunk in larger pieces: its rows are those of the halves
    s.shared_mxfp8();
    {
        constexpr int kHalf = kSharedRows;
        need(ops.open_batch(1024, err), "the batch workspace again");
        PromptShared wide(s.m, ops, 2 * kHalf);
        std::vector<float> base;
        dstest::Dev<float> in(dstest::randn(2 * kHalf * E, 21)), whole(2 * kHalf * E), halves(2 * kHalf * E);
        for (int i = -1; i < (int) s.mats.size(); ++i) {
            const At at = i < 0 ? At::Gate : s.mats[(size_t) i].at;
            if (at != At::Gate && at != At::Up && at != At::Down && at != At::DownAfter) continue;
            ops.set_adapter(i);
            need(wide.f.shared(0, 2 * kHalf, in.p, whole.p, s.st, err) && wide.f.shared(0, kHalf, in.p, halves.p, s.st, err) &&
                 wide.f.shared(0, kHalf, in.p + kHalf * E, halves.p + kHalf * E, s.st, err) && cudaDeviceSynchronize() == cudaSuccess, "a long chunk");
            const std::vector<float> got = whole.down();
            if (i < 0) base = got;
            const double off = dstest::compare(got, halves.down()).rms_rel;
            std::printf("%-28s 2048 rows at once against 1024 twice: %.2g\n", i < 0 ? "no adapter, MXFP8" : s.mats[(size_t) i].name.c_str(), off);
            v.expect(off < 1e-5 && (i < 0 || dstest::compare(got, base).rms_rel > 0.2), "a long chunk of the shared expert");
        }
    }
    std::printf(v.failures ? "FAILED (%d)\n" : "PASS\n", v.failures);
    return v.failures ? 1 : 0;
}

}  // namespace basalt::models::deepseek41

int main() { return basalt::models::deepseek41::run(); }
