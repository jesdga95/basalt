// src/models/hy4flash/adapter_parity.cpp - runtime adapter parity for Hy4-flash / Hy4.1-flash:
// tests attention, dense MLP, MoE shared + latent projections, Engram, output projection edits,
// residual control vectors (add + project), mixed-adapter batch window isolation, and decode vs prompt parity.
#include "models/hy4flash/session_internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::hy4flash {
namespace {

constexpr int kRank = 4;
constexpr int kQ8 = 8;
constexpr int kWinRows = 4;
constexpr int kChunkRows = 12;   // > kMaxWindow (8) to exercise prompt paths
namespace fs = std::filesystem;

void check_cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hy4flash_adapter_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

std::vector<float> randn(size_t n, uint32_t seed, float scale = 1.f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.f, scale);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

double rms_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / std::max(den, 1e-18));
}

std::vector<uint8_t> q8_0(const std::vector<float>& w) {
    std::vector<uint8_t> out(w.size() / 32 * 34);
    for (size_t i = 0; i < w.size() / 32; ++i) {
        float top = 0.f;
        for (int j = 0; j < 32; ++j) top = std::max(top, std::fabs(w[i * 32 + j]));
        const __half d = __float2half(top > 0.f ? top / 127.f : 1.f);
        std::memcpy(&out[i * 34], &d, 2);
        const float df = __half2float(d);
        for (int j = 0; j < 32; ++j)
            out[i * 34 + 2 + j] = (uint8_t) (int8_t) std::clamp(std::lround(w[i * 32 + j] / df), -127l, 127l);
    }
    return out;
}

struct NamedTensor {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<float> v;
};

void write_gguf(const fs::path& path, const std::vector<std::pair<std::string, std::string>>& meta,
                const std::vector<NamedTensor>& tensors) {
    std::string h = "GGUF", data;
    const auto put = [&](const auto& v) { h.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
    const auto text = [&](const std::string& s) { put((uint64_t) s.size()), h += s; };
    put((uint32_t) 3), put((uint64_t) tensors.size()), put((uint64_t) meta.size() + 1);
    for (const auto& [k, v] : meta) text(k), put((uint32_t) 8), text(v);
    text("adapter.lora.alpha"), put((uint32_t) 6), put((float) kRank);
    for (const NamedTensor& t : tensors) {
        text(t.name), put((uint32_t) t.dims.size());
        for (const uint64_t d : t.dims) put(d);
        put((uint32_t) 0), put((uint64_t) data.size());
        data.append(reinterpret_cast<const char*>(t.v.data()), t.v.size() * 4);
    }
    h.resize((h.size() + 31) / 32 * 32);
    std::ofstream(path, std::ios::binary) << h << data;
}

struct Matrix {
    std::string name;
    int layer = 0;
    At at = At::Kv;
    int in = 0, out = 0;
    std::vector<float> w, a, b;   // [out][in], [rank][in], [rank][out]
};

std::vector<float> cpu_step(const Matrix& x, const std::vector<float>& in, std::vector<float> y, int rows) {
    for (int t = 0; t < rows; ++t)
        for (int r = 0; r < kRank; ++r) {
            double z = 0.0;
            for (int k = 0; k < x.in; ++k) z += (double) x.a[(size_t) r * x.in + k] * in[(size_t) t * x.in + k];
            for (int j = 0; j < x.out; ++j) y[(size_t) t * x.out + j] += (float) (z * x.b[(size_t) r * x.out + j]);
        }
    return y;
}

}  // namespace

struct Synthetic {
    Hy4Model m;
    std::vector<Matrix> mats;
    std::vector<float> vec_add, vec_proj;
    int ad_add = -1, ad_proj = -1;

    void put_tensor(const std::string& full_name, int type, const void* data, size_t bytes,
                    std::vector<uint64_t> shape = {}) {
        DevTensor& t = m.dev_[full_name];
        t.type = type;
        t.bytes = bytes;
        t.device = 0;
        t.shape = std::move(shape);
        const size_t past = !t.shape.empty() && prefill::mmq::supported(type)
                                ? (size_t) prefill::mmq::read_past_bytes(type, (int64_t) t.shape[0])
                                : 0;
        check_cu(cudaMalloc(&t.ptr, bytes + past), "alloc tensor");
        if (past > 0) check_cu(cudaMemset((uint8_t*) t.ptr + bytes, 0, past), "zero tail");
        check_cu(core::device_copy(t.ptr, data, bytes, cudaMemcpyHostToDevice), "upload tensor");
    }

    void put_f32(const std::string& full_name, const std::vector<float>& v) {
        put_tensor(full_name, 0, v.data(), v.size() * 4);
    }

    bool build(std::string& err) {
        Geometry& g = m.pack_.geo;
        g.n_layers = 2;
        g.n_embd = 256;
        g.n_vocab = 256;
        g.n_ff = 512;
        g.n_dense = 1;
        g.q_lora = 256;
        g.kv_lora = 512;
        g.qk_dim = 256;
        g.v_dim = 256;
        g.rope_dim = 64;
        g.n_expert = 4;
        g.n_used = 2;
        g.n_ff_exp = 256;
        g.n_shared = 1;
        g.n_latent = 256;
        g.hc_mult = 4;
        g.window = 64;
        g.idx_heads = 2;
        g.idx_dim = 64;
        g.idx_top_k = 16;
        g.idx_pool = 4;
        g.context_length = 512;
        g.heads = {8, 8};
        g.swa = {true, true};
        g.indexed = {false, false};
        g.clamp_exp = {0.f, 0.f};
        m.pack_.experts.resize(2);
        m.pack_.engram.present = true;
        m.pack_.engram.layers = {1};
        m.pack_.engram.n_gram = 2;
        m.pack_.engram.n_head = 1;
        m.pack_.engram.row_values = 96;
        m.pack_.engram.row_bytes = 96;
        m.ctx_ = 512;
        m.kv_pool_[0].pool.set_budget(256ull << 20);
        m.tier_lo_ = {1, 1};
        m.tier_n_ = {1, 1};

        const adapter::Places places = m.places();
        struct Spec {
            int l;
            const char* name;
            At at;
            bool has_weight;
        };
        const std::vector<Spec> specs = {
            {0, "attn_q_a.weight", At::Qa, true},
            {0, "attn_q_b.weight", At::Qb, true},
            {0, "attn_kv_a_mqa.weight", At::Kv, true},
            {0, "attn_gate.weight", At::Gate, true},
            {0, "attn_output.weight", At::Out, true},
            {0, "attn_output.output", At::OutAfter, false},
            {0, "ffn_gate.weight", At::MlpGate, true},
            {0, "ffn_up.weight", At::MlpUp, true},
            {0, "ffn_down.weight", At::MlpDown, true},
            {0, "ffn_down.output", At::DownAfter, false},
            {1, "ffn_gate_shexp.weight", At::MlpGate, true},
            {1, "ffn_up_shexp.weight", At::MlpUp, true},
            {1, "ffn_down_shexp.weight", At::MlpDown, true},
            {1, "ffn_routed_down.weight", At::LatDown, true},
            {1, "ffn_routed_up.weight", At::LatUp, true},
            {1, "ffn_down_shexp.output", At::DownAfter, false},
            {1, "ffn_routed_up.output", At::LatUpAfter, false},
            {1, "engram_kv.weight", At::Engram, true},
        };
        for (size_t idx = 0; idx < specs.size(); ++idx) {
            const Spec& sp = specs[idx];
            const adapter::Place& pl = places.list[(size_t) place_of(sp.l, sp.at)];
            const uint32_t seed = 200u + 5u * (uint32_t) idx;
            Matrix x;
            x.name = pl.gguf[0].name;
            x.layer = sp.l;
            x.at = sp.at;
            x.in = pl.in;
            x.out = pl.out;
            x.a = randn((size_t) kRank * x.in, seed + 1, 1.f / std::sqrt((float) x.in));
            x.b = randn((size_t) kRank * x.out, seed + 2, 0.5f);
            if (sp.has_weight) {
                x.w = randn((size_t) x.in * x.out, seed, 1.f / std::sqrt((float) x.in));
                const auto q = q8_0(x.w);
                put_tensor(x.name, kQ8, q.data(), q.size(), {(uint64_t) x.in, (uint64_t) x.out});
            }
            mats.push_back(std::move(x));
        }
        // Auxiliary attention tensors on layer 0
        const int H = g.heads[0];
        const auto kb = q8_0(randn((size_t) H * g.kv_lora * (g.qk_dim - g.rope_dim), 71, 1.f / 12.f));
        const auto vb = q8_0(randn((size_t) H * g.v_dim * g.kv_lora, 72, 1.f / 22.f));
        put_tensor("blk.0.attn_k_b.weight", kQ8, kb.data(), kb.size(), {(uint64_t) (g.qk_dim - g.rope_dim), (uint64_t) (H * g.kv_lora)});
        put_tensor("blk.0.attn_v_b.weight", kQ8, vb.data(), vb.size(), {(uint64_t) g.kv_lora, (uint64_t) (H * g.v_dim)});
        put_f32("blk.0.attn_q_a_norm.weight", std::vector<float>((size_t) g.q_lora, 1.f));
        put_f32("blk.0.attn_kv_a_norm.weight", std::vector<float>((size_t) g.kv_lora, 1.f));
        put_f32("blk.0.attn_sinks.weight", std::vector<float>((size_t) H, 0.f));
        put_f32("blk.0.post_attention_norm.weight", std::vector<float>((size_t) g.n_embd, 1.f));
        // Router & Engram auxiliary tensors on layer 1
        put_f32("blk.1.ffn_gate_inp.weight", randn((size_t) g.n_expert * g.n_embd, 73, 0.1f));
        put_f32("blk.1.exp_probs_b.bias", std::vector<float>((size_t) g.n_expert, 0.f));
        put_f32("blk.1.engram_lookup_norm.weight", std::vector<float>((size_t) m.pack_.engram.n_cols() * m.pack_.engram.row_values, 1.f));
        put_f32("blk.1.engram_kv_b.weight", std::vector<float>((size_t) 5 * g.n_embd, 0.f));
        put_f32("blk.1.engram_gate.weight", std::vector<float>((size_t) 4 * g.n_embd, 1.f));
        put_f32("blk.1.engram_pre_gamma.weight", std::vector<float>((size_t) g.n_embd, 1.f));
        put_f32("blk.1.engram_hc_scale.weight", std::vector<float>((size_t) 4 * g.n_embd, 0.5f));

        // Write GGUF files and read bank
        const fs::path dir = fs::temp_directory_path() / ("hy4_adapter_parity_" + std::to_string(std::random_device{}()));
        fs::create_directories(dir);
        std::vector<adapter::Named> named;
        for (const Matrix& x : mats) {
            const fs::path f = dir / (x.name + ".gguf");
            std::vector<float> b(x.b.size());
            for (int r = 0; r < kRank; ++r)
                for (int j = 0; j < x.out; ++j) b[(size_t) j * kRank + r] = x.b[(size_t) r * x.out + j];
            write_gguf(f, {{"general.architecture", "hy4flash"}, {"general.type", "adapter"}, {"adapter.type", "lora"}},
                       {{x.name + ".lora_a", {(uint64_t) x.in, (uint64_t) kRank}, x.a},
                        {x.name + ".lora_b", {(uint64_t) kRank, (uint64_t) x.out}, b}});
            named.push_back({x.name, {{f.string()}}});
        }
        vec_add = randn((size_t) g.n_embd, 901, 0.5f);
        vec_proj = randn((size_t) g.n_embd, 902, 1.f);
        double nrm = 0.0;
        for (float v : vec_proj) nrm += (double) v * v;
        nrm = std::sqrt(nrm);
        for (float& v : vec_proj) v = (float) ((double) v / nrm);
        const fs::path va = dir / "vec_add.gguf";
        const fs::path vp = dir / "vec_proj.gguf";
        write_gguf(va, {{"general.architecture", "controlvector"}}, {{"direction.0", {(uint64_t) g.n_embd}, vec_add}});
        write_gguf(vp, {{"general.architecture", "controlvector"}}, {{"direction.0", {(uint64_t) g.n_embd}, vec_proj}});
        ad_add = (int) named.size();
        named.push_back({"vec_add", {{va.string(), 1.f, -1, -1, "add"}}});
        ad_proj = (int) named.size();
        named.push_back({"vec_proj", {{vp.string(), 1.f, -1, -1, "project"}}});

        // Also verify an unsupported target (router) is refused cleanly
        const fs::path bad = dir / "bad_router.gguf";
        write_gguf(bad, {{"general.architecture", "hy4flash"}, {"general.type", "adapter"}, {"adapter.type", "lora"}},
                   {{"blk.1.ffn_gate_inp.weight.lora_a", {(uint64_t) g.n_embd, 1}, std::vector<float>((size_t) g.n_embd, 0.f)},
                    {"blk.1.ffn_gate_inp.weight.lora_b", {1, (uint64_t) g.n_expert}, std::vector<float>((size_t) g.n_expert, 0.f)}});
        adapter::Bank bad_bank;
        std::string bad_err;
        if (bad_bank.read(places, {{"bad", {{bad.string()}}}}, bad_err)) {
            err = "unsupported router tensor was accepted silently";
            fs::remove_all(dir);
            return false;
        }

        const bool ok = m.bank_.read(places, named, err) && m.bank_.upload(err) && m.bank_.holds(0, g.n_layers, false, err);
        fs::remove_all(dir);
        g.adapter_rank = std::max(1, m.bank_.max_rank());
        return ok;
    }

    void merge(size_t i, bool on) {
        const Matrix& x = mats[i];
        std::vector<float> w = x.w;
        for (int j = 0; on && j < x.out; ++j)
            for (int r = 0; r < kRank; ++r) {
                const float b = x.b[(size_t) r * x.out + j];
                for (int k = 0; k < x.in; ++k) w[(size_t) j * x.in + k] += b * x.a[(size_t) r * x.in + k];
            }
        const auto q = q8_0(w);
        check_cu(core::device_copy(m.dev_.at(x.name).ptr, q.data(), q.size(), cudaMemcpyHostToDevice), "merge");
    }

    static int run_all() {
        int fails = 0;
        auto expect = [&](bool ok, const char* what) {
            if (!ok) {
                std::printf("FAIL: %s\n", what);
                ++fails;
            }
        };
        Synthetic syn;
        std::string err;
        if (!syn.build(err)) {
            std::printf("build failed: %s\n", err.c_str());
            return 1;
        }
        Session s(syn.m);
        if (!s.init(err) || !s.ensure_positions(64, err) || !s.ensure_tier_staging(err)) {
            std::printf("session init failed: %s\n", err.c_str());
            return 1;
        }
        // Open chunk buffers (`big_`) for kChunkRows = 12 so we can test both decode window (4) and prompt chunk (12)
        if (!s.make_bufs(s.big_, kChunkRows, err)) {
            std::printf("make_bufs(12) failed: %s\n", err.c_str());
            return 1;
        }

        const int E = syn.m.geo().n_embd;
        const std::vector<float> x_chunk = randn((size_t) kChunkRows * E, 31);

        auto run_attn = [&](int R, int ad) {
            s.use(R > kMaxWindow ? s.big_ : s.sc_->dec);
            s.bsegs_.clear();
            s.adapter_ = ad;
            s.adapted_ = ad >= 0;
            check_cu(core::device_copy(s.xn_, x_chunk.data(), (size_t) R * E * 4, cudaMemcpyHostToDevice), "copy xn");
            if (!s.attention(0, 0, R, err, /*fuse_hc=*/false)) {
                std::printf("attention failed: %s\n", err.c_str());
                std::exit(1);
            }
            check_cu(cudaStreamSynchronize(s.stream_), "sync attn");
            std::vector<float> out((size_t) R * E);
            check_cu(core::device_copy(out.data(), s.attn_, out.size() * 4, cudaMemcpyDeviceToHost), "read attn");
            return out;
        };

        auto run_dense_ffn = [&](int R, int ad) {
            s.use(R > kMaxWindow ? s.big_ : s.sc_->dec);
            s.bsegs_.clear();
            s.adapter_ = ad;
            s.adapted_ = ad >= 0;
            check_cu(core::device_copy(s.xn_, x_chunk.data(), (size_t) R * E * 4, cudaMemcpyHostToDevice), "copy xn");
            if (!s.ffn(0, R, err, /*fuse_tail=*/false)) {
                std::printf("ffn failed: %s\n", err.c_str());
                std::exit(1);
            }
            check_cu(cudaStreamSynchronize(s.stream_), "sync ffn");
            std::vector<float> out((size_t) R * E);
            check_cu(core::device_copy(out.data(), s.mlp_, out.size() * 4, cudaMemcpyDeviceToHost), "read mlp");
            return out;
        };

        auto run_moe_head = [&](int R, int ad, bool want_xlat) {
            s.use(R > kMaxWindow ? s.big_ : s.sc_->dec);
            s.bsegs_.clear();
            s.adapter_ = ad;
            s.adapted_ = ad >= 0;
            check_cu(core::device_copy(s.xn_, x_chunk.data(), (size_t) R * E * 4, cudaMemcpyHostToDevice), "copy xn");
            s.moe_head(1, R, /*prompt=*/R > kMaxWindow);
            check_cu(cudaStreamSynchronize(s.stream_), "sync moe_head");
            const int dim = want_xlat ? syn.m.geo().n_latent : E;
            std::vector<float> out((size_t) R * dim);
            check_cu(core::device_copy(out.data(), want_xlat ? s.xlat_ : s.sh_, out.size() * 4, cudaMemcpyDeviceToHost),
                     "read moe_head");
            return out;
        };

        auto run_moe_tail = [&](int R, int ad, const std::vector<float>& lat_in) {
            s.use(R > kMaxWindow ? s.big_ : s.sc_->dec);
            s.bsegs_.clear();
            s.adapter_ = ad;
            s.adapted_ = ad >= 0;
            check_cu(cudaMemsetAsync(s.sh_, 0, (size_t) R * E * 4, s.stream_), "zero sh");
            check_cu(core::device_copy(s.lat_out_, lat_in.data(), (size_t) R * syn.m.geo().n_latent * 4, cudaMemcpyHostToDevice),
                     "copy lat");
            s.moe_tail(1, R);
            check_cu(cudaStreamSynchronize(s.stream_), "sync moe_tail");
            std::vector<float> out((size_t) R * E);
            check_cu(core::device_copy(out.data(), s.mlp_, out.size() * 4, cudaMemcpyDeviceToHost), "read moe_tail");
            return out;
        };

        const std::vector<float> lat_in = randn((size_t) kChunkRows * syn.m.geo().n_latent, 41);
        const std::vector<float> plain_attn_w = run_attn(kWinRows, -1);
        const std::vector<float> plain_attn_c = run_attn(kChunkRows, -1);
        const std::vector<float> plain_ffn_w = run_dense_ffn(kWinRows, -1);
        const std::vector<float> plain_ffn_c = run_dense_ffn(kChunkRows, -1);
        const std::vector<float> plain_sh_w = run_moe_head(kWinRows, -1, false);
        const std::vector<float> plain_sh_c = run_moe_head(kChunkRows, -1, false);
        const std::vector<float> plain_ld_w = run_moe_head(kWinRows, -1, true);
        const std::vector<float> plain_ld_c = run_moe_head(kChunkRows, -1, true);
        const std::vector<float> plain_lu_w = run_moe_tail(kWinRows, -1, lat_in);
        const std::vector<float> plain_lu_c = run_moe_tail(kChunkRows, -1, lat_in);

        // Compare every projection beside vs merged (or CPU for *After / Engram) in both window and prompt modes
        std::vector<std::vector<float>> ffn_alone(syn.mats.size());
        for (size_t i = 0; i < syn.mats.size(); ++i) {
            const Matrix& mat = syn.mats[i];
            if (mat.at == At::Engram) {
                const EngramInfo& en = syn.m.pack().engram;
                const size_t row_bytes = (size_t) en.n_cols() * en.row_values;
                std::vector<uint8_t> raw((size_t) kWinRows * row_bytes);
                for (size_t k = 0; k < raw.size(); ++k) raw[k] = (uint8_t) (0x38 + (k * 7u + 3u) % 16u);
                const std::vector<float> x0 = randn((size_t) kWinRows * syn.m.geo().hc_mult * E, 53);
                const int32_t toks[kWinRows] = {1, 2, 3, 4};
                auto run_engram = [&](int ad, std::vector<float>& erows_out, std::vector<float>& ekv_out) {
                    s.use(s.sc_->dec);
                    s.bsegs_.clear();
                    s.adapter_ = ad;
                    s.adapted_ = ad >= 0;
                    s.pf_.assign(1, {});
                    s.pf_[0].issued = true;
                    s.pf_[0].collected = true;
                    s.pf_[0].valid.assign(kWinRows, 1.f);
                    s.pf_[0].at = {0, 1, 2, 3};
                    s.pf_[0].raw = raw;
                    check_cu(core::device_copy(s.X_, x0.data(), x0.size() * 4, cudaMemcpyHostToDevice), "copy X eng");
                    if (!s.engram(1, 0, kWinRows, toks, err)) {
                        std::printf("engram failed: %s\n", err.c_str());
                        std::exit(1);
                    }
                    check_cu(cudaStreamSynchronize(s.stream_), "sync engram");
                    erows_out.resize((size_t) kWinRows * mat.in);
                    ekv_out.resize((size_t) kWinRows * mat.out);
                    std::vector<float> x_out(x0.size());
                    check_cu(core::device_copy(erows_out.data(), s.erows_, erows_out.size() * 4, cudaMemcpyDeviceToHost), "erows");
                    check_cu(core::device_copy(ekv_out.data(), s.ekv_, ekv_out.size() * 4, cudaMemcpyDeviceToHost), "ekv");
                    check_cu(core::device_copy(x_out.data(), s.X_, x_out.size() * 4, cudaMemcpyDeviceToHost), "read X eng");
                    s.pf_.clear();
                    return x_out;
                };
                std::vector<float> er_p, kv_p, er_g, kv_g, er_m, kv_m;
                const std::vector<float> x_plain = run_engram(-1, er_p, kv_p);
                const std::vector<float> x_got = run_engram((int) i, er_g, kv_g);
                syn.merge(i, true);
                const std::vector<float> x_merged = run_engram(-1, er_m, kv_m);
                syn.merge(i, false);
                const double kv_off = rms_rel(kv_g, cpu_step(mat, er_p, kv_p, kWinRows));
                const double x_off = rms_rel(x_got, x_merged), x_mv = rms_rel(x_plain, x_got);
                std::printf("%-28s engram forward: ekv vs CPU %.2g | X beside vs merged %.2g (delta %.2g)\n",
                            mat.name.c_str(), kv_off, x_off, x_mv);
                expect(kv_off < 1e-5 && x_off < 0.05 && x_mv > 0.01, mat.name.c_str());
                continue;
            }
            for (const int R : {kWinRows, kChunkRows}) {
                const bool is_w = R == kWinRows;
                std::vector<float> got, want, base;
                if (mat.layer == 0 && (mat.at == At::Qa || mat.at == At::Qb || mat.at == At::Kv || mat.at == At::Gate ||
                                       mat.at == At::Out || mat.at == At::OutAfter)) {
                    base = is_w ? plain_attn_w : plain_attn_c;
                    got = run_attn(R, (int) i);
                    if (mat.w.empty()) {
                        // OutAfter acts inside Session::attention on attn_raw_ before post_attention_norm; capture
                        // attn_raw_ straight from run_attn above and verify both attn_raw_ and post-norm attn_ output.
                        std::vector<float> got_raw((size_t) R * E);
                        check_cu(core::device_copy(got_raw.data(), s.attn_raw_, got_raw.size() * 4, cudaMemcpyDeviceToHost), "got_raw");
                        s.use(R > kMaxWindow ? s.big_ : s.sc_->dec);
                        s.bsegs_.clear();
                        s.adapter_ = -1;
                        s.adapted_ = false;
                        check_cu(core::device_copy(s.xn_, x_chunk.data(), (size_t) R * E * 4, cudaMemcpyHostToDevice), "xn");
                        s.attention(0, 0, R, err, /*fuse_hc=*/false);
                        check_cu(cudaStreamSynchronize(s.stream_), "sync raw");
                        std::vector<float> raw((size_t) R * E);
                        check_cu(core::device_copy(raw.data(), s.attn_raw_, raw.size() * 4, cudaMemcpyDeviceToHost), "raw");
                        const std::vector<float> ref_raw = cpu_step(mat, raw, raw, R);
                        std::vector<float> ref_norm((size_t) R * E);
                        for (int t = 0; t < R; ++t) {
                            double ss = 0.0;
                            for (int c = 0; c < E; ++c) {
                                const double v = ref_raw[(size_t) t * E + c];
                                ss += v * v;
                            }
                            const float inv = (float) (1.0 / std::sqrt(ss / (double) E + (double) syn.m.geo().rms_eps));
                            for (int c = 0; c < E; ++c) ref_norm[(size_t) t * E + c] = ref_raw[(size_t) t * E + c] * inv;
                        }
                        const double raw_off = rms_rel(got_raw, ref_raw), raw_mv = rms_rel(raw, ref_raw);
                        const double out_off = rms_rel(got, ref_norm), out_mv = rms_rel(base, got);
                        std::printf("%-28s %s: raw %.2g (delta %.2g) | attn_out %.2g (delta %.2g)\n", mat.name.c_str(),
                                    is_w ? "window" : "prompt", raw_off, raw_mv, out_off, out_mv);
                        expect(raw_off < 1e-5 && raw_mv > 0.2 && out_off < 1e-5 && out_mv > 0.1, mat.name.c_str());
                        continue;
                    }
                    syn.merge(i, true);
                    want = run_attn(R, -1);
                    syn.merge(i, false);
                } else if (mat.layer == 0) {
                    base = is_w ? plain_ffn_w : plain_ffn_c;
                    got = run_dense_ffn(R, (int) i);
                    if (is_w) ffn_alone[i] = got;
                    if (mat.w.empty()) {
                        want = cpu_step(mat, base, base, R);
                    } else {
                        syn.merge(i, true);
                        want = run_dense_ffn(R, -1);
                        syn.merge(i, false);
                    }
                } else if (mat.at == At::LatDown) {
                    base = is_w ? plain_ld_w : plain_ld_c;
                    got = run_moe_head(R, (int) i, true);
                    syn.merge(i, true);
                    want = run_moe_head(R, -1, true);
                    syn.merge(i, false);
                } else if (mat.at == At::LatUp || mat.at == At::LatUpAfter) {
                    base = is_w ? plain_lu_w : plain_lu_c;
                    got = run_moe_tail(R, (int) i, lat_in);
                    if (mat.w.empty()) {
                        want = cpu_step(mat, base, base, R);
                    } else {
                        syn.merge(i, true);
                        want = run_moe_tail(R, -1, lat_in);
                        syn.merge(i, false);
                    }
                } else {
                    base = is_w ? plain_sh_w : plain_sh_c;
                    got = run_moe_head(R, (int) i, false);
                    if (mat.w.empty()) {
                        want = cpu_step(mat, base, base, R);
                    } else {
                        syn.merge(i, true);
                        want = run_moe_head(R, -1, false);
                        syn.merge(i, false);
                    }
                }
                const double off = rms_rel(got, want), mv = rms_rel(base, want);
                std::printf("%-28s %s: beside vs %s %.2g (delta %.2g)\n", mat.name.c_str(), is_w ? "window" : "prompt",
                            mat.w.empty() ? "CPU" : "merged", off, mv);
                expect(off < (mat.w.empty() ? 1e-5 : 0.05) && mv > 0.1, mat.name.c_str());
            }
        }

        // Mixed-adapter batch window on layer 0 dense FFN: plain (-1) + 3 distinct adapters in one batch
        {
            std::vector<int> ffn_ads;
            for (size_t i = 0; i < ffn_alone.size(); ++i)
                if (!ffn_alone[i].empty()) ffn_ads.push_back((int) i);
            expect(ffn_ads.size() >= 3, "at least 3 dense FFN adapters for mixed batch");
            Session s0(syn.m), s1(syn.m), s2(syn.m), s3(syn.m);
            s0.adapter_ = ffn_ads[0];
            s1.adapter_ = -1;
            s2.adapter_ = ffn_ads[1];
            s3.adapter_ = ffn_ads[2];
            s.use(s.sc_->dec);
            s.bsegs_ = {{&s0, 0, 1, 0, 1}, {&s1, 1, 1, 0, 1}, {&s2, 2, 1, 0, 1}, {&s3, 3, 1, 0, 1}};
            s.stage_batch_adapters(kWinRows);
            check_cu(core::device_copy(s.xn_, x_chunk.data(), (size_t) kWinRows * E * 4, cudaMemcpyHostToDevice), "mixed xn");
            expect(s.ffn(0, kWinRows, err, false), "mixed batch ffn");
            check_cu(cudaStreamSynchronize(s.stream_), "mixed sync");
            std::vector<float> mixed((size_t) kWinRows * E);
            check_cu(core::device_copy(mixed.data(), s.mlp_, mixed.size() * 4, cudaMemcpyDeviceToHost), "read mixed");
            const int row_ad[4] = {ffn_ads[0], -1, ffn_ads[1], ffn_ads[2]};
            bool bits = true;
            for (int r = 0; r < kWinRows; ++r) {
                const std::vector<float>& ref = row_ad[r] < 0 ? plain_ffn_w : ffn_alone[(size_t) row_ad[r]];
                bits &= std::memcmp(&mixed[(size_t) r * E], &ref[(size_t) r * E], (size_t) E * 4) == 0;
            }
            std::printf("mixed-adapter batch window bitwise: %s\n", bits ? "EXACT" : "DIFF");
            expect(bits, "mixed-adapter batch window matches each adapter bitwise");
            s.bsegs_.clear();
        }

        // Residual stream control vectors: mode=add and mode=project across 4 streams, solo chunk + mixed batch
        {
            const int S = syn.m.geo().hc_mult;
            const std::vector<float> x_st = randn((size_t) kWinRows * S * E, 61);
            auto ref_add = x_st, ref_proj = x_st;
            for (int t = 0; t < kWinRows * S; ++t) {
                double dot = 0.0;
                for (int c = 0; c < E; ++c) {
                    ref_add[(size_t) t * E + c] += syn.vec_add[(size_t) c];
                    dot += (double) x_st[(size_t) t * E + c] * syn.vec_proj[(size_t) c];
                }
                for (int c = 0; c < E; ++c) ref_proj[(size_t) t * E + c] -= (float) (dot * syn.vec_proj[(size_t) c]);
            }
            for (const bool is_proj : {false, true}) {
                s.use(s.sc_->dec);
                s.bsegs_.clear();
                s.adapter_ = is_proj ? syn.ad_proj : syn.ad_add;
                s.adapted_ = true;
                check_cu(core::device_copy(s.X_, x_st.data(), x_st.size() * 4, cudaMemcpyHostToDevice), "copy X");
                s.adapt_stream(0, s.X_, kWinRows);
                check_cu(cudaStreamSynchronize(s.stream_), "sync stream");
                std::vector<float> got(x_st.size());
                check_cu(core::device_copy(got.data(), s.X_, got.size() * 4, cudaMemcpyDeviceToHost), "read X");
                const double off = rms_rel(got, is_proj ? ref_proj : ref_add);
                std::printf("At::Stream (%s) chunk: %.2g\n", is_proj ? "project" : "add", off);
                expect(off < 1e-6, is_proj ? "Stream project" : "Stream add");
            }
            // Mixed batch: tok0=add, tok1=plain(-1), tok2=project, tok3=plain(-1)
            Session s0(syn.m), s1(syn.m), s2(syn.m), s3(syn.m);
            s0.adapter_ = syn.ad_add;
            s1.adapter_ = -1;
            s2.adapter_ = syn.ad_proj;
            s3.adapter_ = -1;
            s.use(s.sc_->dec);
            s.bsegs_ = {{&s0, 0, 1, 0, 1}, {&s1, 1, 1, 0, 1}, {&s2, 2, 1, 0, 1}, {&s3, 3, 1, 0, 1}};
            s.stage_batch_adapters(kWinRows);
            check_cu(core::device_copy(s.X_, x_st.data(), x_st.size() * 4, cudaMemcpyHostToDevice), "copy X mixed");
            s.adapt_stream(0, s.X_, kWinRows);
            check_cu(cudaStreamSynchronize(s.stream_), "sync stream mixed");
            std::vector<float> got(x_st.size());
            check_cu(core::device_copy(got.data(), s.X_, got.size() * 4, cudaMemcpyDeviceToHost), "read X mixed");
            std::vector<float> want = x_st;
            std::memcpy(&want[0], &ref_add[0], (size_t) S * E * 4);
            std::memcpy(&want[(size_t) 2 * S * E], &ref_proj[(size_t) 2 * S * E], (size_t) S * E * 4);
            const double off = rms_rel(got, want);
            const bool plain_exact =
                std::memcmp(&got[(size_t) 1 * S * E], &x_st[(size_t) 1 * S * E], (size_t) S * E * 4) == 0 &&
                std::memcmp(&got[(size_t) 3 * S * E], &x_st[(size_t) 3 * S * E], (size_t) S * E * 4) == 0;
            std::printf("At::Stream mixed batch: %.2g (plain rows bitwise: %s)\n", off, plain_exact ? "EXACT" : "DIFF");
            expect(off < 1e-6 && plain_exact, "At::Stream mixed batch matches CPU & leaves plain rows bitwise intact");
            s.bsegs_.clear();
        }

        // A prompt chunk's stages take turns in one allocation (make_bufs on big_): the bits of buffers kept apart. The rows
        // are more than a window layer's piece, so a piece's latent lands beside products the next pieces still read, and
        // the second pass over big_ starts on what the first one left.
        {
            constexpr int kRows = kSwaStep + 44;
            s.use(s.sc_->dec);
            s.big_.release();
            Bufs apart;
            const bool open = s.make_bufs(s.big_, kRows, err) && s.make_bufs(apart, kRows, err);
            expect(open, "prompt chunk buffers, shared and apart");
            if (open) {
                const Bufs& b = s.big_;
                expect(b.olat == b.qabs && b.vout == b.q && b.pair_rows == b.q && b.erows == b.q && b.gate != b.q && b.ekv != b.erows,
                       "the prompt's buffers share one scratch");
                const Bufs& w = s.sc_->dec;
                expect(apart.olat != apart.qabs && apart.vout != apart.q && apart.pair_rows != apart.q && w.olat != w.qabs && w.vout != w.q,
                       "every other set keeps its buffers apart");
                const int S = syn.m.geo().hc_mult;
                const EngramInfo& en = syn.m.pack().engram;
                const std::vector<float> xn = randn((size_t) kRows * E, 67), x0 = randn((size_t) kRows * S * E, 68);
                const std::vector<int32_t> toks((size_t) kRows, 1);
                std::vector<uint8_t> raw((size_t) kRows * en.n_cols() * en.row_values);
                for (size_t k = 0; k < raw.size(); ++k) raw[k] = (uint8_t) (0x38 + (k * 7u + 3u) % 16u);
                const auto run = [&](const Bufs& on) {   // the Engram's streams, then the attention's rows
                    s.use(on);
                    s.bsegs_.clear();
                    s.adapter_ = -1;
                    s.adapted_ = false;
                    s.pf_.assign(1, {});
                    s.pf_[0].issued = s.pf_[0].collected = true;
                    s.pf_[0].valid.assign((size_t) kRows, 1.f);
                    s.pf_[0].at.resize((size_t) kRows);
                    std::iota(s.pf_[0].at.begin(), s.pf_[0].at.end(), 0);
                    s.pf_[0].raw = raw;
                    check_cu(core::device_copy(s.X_, x0.data(), x0.size() * 4, cudaMemcpyHostToDevice), "copy X shared");
                    check_cu(core::device_copy(s.xn_, xn.data(), xn.size() * 4, cudaMemcpyHostToDevice), "copy xn shared");
                    expect(s.engram(1, 0, kRows, toks.data(), err) && s.attention(0, 0, kRows, err, /*fuse_hc=*/false),
                           "a prompt chunk's Engram and attention");
                    check_cu(cudaStreamSynchronize(s.stream_), "sync shared");
                    s.pf_.clear();
                    std::vector<float> out(x0.size() + xn.size());
                    check_cu(core::device_copy(out.data(), s.X_, x0.size() * 4, cudaMemcpyDeviceToHost), "read X shared");
                    check_cu(core::device_copy(out.data() + x0.size(), s.attn_, xn.size() * 4, cudaMemcpyDeviceToHost), "read attn shared");
                    return out;
                };
                const std::vector<float> want = run(apart), first = run(s.big_), again = run(s.big_);
                const bool bits = std::memcmp(want.data(), first.data(), want.size() * 4) == 0 &&
                                  std::memcmp(want.data(), again.data(), want.size() * 4) == 0;
                std::printf("prompt chunk on shared buffers bitwise: %s\n", bits ? "EXACT" : "DIFF");
                expect(bits, "a prompt chunk on shared buffers matches buffers kept apart");
            }
            s.use(s.sc_->dec);
            s.big_.release();
            apart.release();
        }

        std::printf(fails ? "FAILED (%d)\n" : "PASS\n", fails);
        return fails ? 1 : 0;
    }
};

}  // namespace basalt::models::hy4flash

int main() { return basalt::models::hy4flash::Synthetic::run_all(); }
