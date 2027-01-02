// src/models/deepseek41/adapter_parity.cpp - an adapter beside one synthetic layer's weights against the same layer with the
// product merged into them: every place of the attention and the shared expert, in a decode window and in a prompt chunk; the steps on
// outputs, the Engram's and the residual streams' against the CPU; a window of several adapters against each alone.
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include "basalt/adapter/apply.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/iq_kernels.hpp"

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
    std::vector<float> vector = dstest::randn(kAttnEmbd, 9);   // added to each residual stream (5120-wide)
    std::vector<float> joint_u0, joint_u1;                     // orthonormal 20480-wide joint 4-stream basis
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
        const size_t J = (size_t) kHcMult * kAttnEmbd;
        joint_u0 = dstest::randn(J, 14);
        double n0 = 0;
        for (float f : joint_u0) n0 += (double) f * f;
        n0 = std::sqrt(n0);
        for (float& f : joint_u0) f = (float) ((double) f / n0);
        joint_u1 = dstest::randn(J, 15);
        double dot = 0;
        for (size_t i = 0; i < J; ++i) dot += (double) joint_u0[i] * joint_u1[i];
        for (size_t i = 0; i < J; ++i) joint_u1[i] = (float) ((double) joint_u1[i] - dot * joint_u0[i]);
        double n1 = 0;
        for (float f : joint_u1) n1 += (double) f * f;
        n1 = std::sqrt(n1);
        for (float& f : joint_u1) f = (float) ((double) f / n1);
        std::vector<float> jboth = joint_u0;
        jboth.insert(jboth.end(), joint_u1.begin(), joint_u1.end());
        const fs::path jv = dir / "joint_vector.gguf";
        write(jv, {{"general.architecture", "controlvector"}, {"controlvector.mode_hint", "project"}},
              {{"direction.0", {(uint64_t) J, 2}, jboth}});
        named.push_back({"joint_vector", {{jv.string()}}});
        bool ok = m.bank_.read(m.places(), named, err);
        std::string missing;
        if (ok && (m.bank_.holds(0, 1, false, missing) || missing.find("runs layer 0 without the factors of adapter blk.0.attn_kv") == std::string::npos)) {
            err = "a card without factors was taken for one that has them: " + missing;
            return false;
        }
        ok = ok && m.bank_.upload(err) && m.bank_.holds(0, 1, true, err);
        fs::remove_all(dir);
        g.adapter_rank = std::max(1, m.bank_.max_rank());
        return ok;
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

    static void test_expert_down(dstest::Verdict& v);
};

/// The shared expert of the prompt path without the experts' tier it opens with.
struct PromptShared {
    PrefillFfnImpl f;
    PromptShared(const DsModel& m, LayerOps& ops) : f(m, ops, 1024, 0) {
        namespace mmq = basalt::prefill::mmq;
        const size_t F = (size_t) m.geo().n_ff_exp, R = kSharedRows;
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

void Synthetic::test_expert_down(dstest::Verdict& v) {
    constexpr int kExp = 4, kUsed = 2, kTok = 4, kPairs = kTok * kUsed;
    constexpr float kClamp = 10.f;
    const int E = kAttnEmbd, F = 2304;
    cudaStream_t st = nullptr;
    dstest::check(cudaStreamCreate(&st), "expert stream");
    DsModel m;
    Geometry& g = m.pack_.geo;
    g.n_layers = 1, g.n_embd = E, g.n_ff_exp = F, g.n_shared = 1, g.n_used = kUsed, g.n_expert = kExp;
    g.compress_ratio = {0}, g.clamp_shexp = {kClamp}, g.clamp_exp = {kClamp};
    m.ctx_ = 1024;
    m.kv_pool_[0].pool.set_budget(64ull << 20);

    // Two distinct routed-expert LoRA adapters in GGUF format: [experts][rank][in] and [experts][out][rank]
    std::vector<float> a_dat[2], b_dat[2];
    const fs::path dir = fs::temp_directory_path() / ("ds41_exp_parity_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    std::vector<adapter::Named> named;
    for (int ad = 0; ad < 2; ++ad) {
        a_dat[ad] = dstest::randn((size_t) kExp * kRank * F, 700 + 10 * ad, 1.f / std::sqrt((float) F));
        b_dat[ad] = dstest::randn((size_t) kExp * kRank * E, 701 + 10 * ad, 0.5f);
        std::vector<float> b_file(b_dat[ad].size());
        for (int e = 0; e < kExp; ++e)
            for (int r = 0; r < kRank; ++r)
                for (int j = 0; j < E; ++j)
                    b_file[((size_t) e * E + j) * kRank + r] = b_dat[ad][((size_t) e * kRank + r) * E + j];
        const fs::path f = dir / ("exp_" + std::to_string(ad) + ".gguf");
        write(f, {{"general.architecture", "deepseek41"}, {"general.type", "adapter"}, {"adapter.type", "lora"}},
              {{"blk.0.ffn_down_exps.weight.lora_a", {(uint64_t) F, (uint64_t) kRank, (uint64_t) kExp}, a_dat[ad]},
               {"blk.0.ffn_down_exps.weight.lora_b", {(uint64_t) kRank, (uint64_t) E, (uint64_t) kExp}, b_file}});
        named.push_back({"exp_" + std::to_string(ad), {{f.string()}}});
    }
    std::string err;
    bool ok = m.bank_.read(m.places(), named, err) && m.bank_.experts() && m.bank_.upload(err) &&
              m.bank_.upload_experts(0, 1, err) && m.bank_.holds(0, 1, true, err);
    fs::remove_all(dir);
    v.expect(ok, "At::ExpertDown reads and uploads to device");
    if (!ok) {
        std::printf("expert bank: %s\n", err.c_str());
        cudaStreamDestroy(st);
        return;
    }
    g.adapter_rank = std::max(1, m.bank_.max_rank());

    // Synthetic Q8_0 routed experts (gate/up large enough to hit clamp_exp = 10.f)
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ8, kQ8, E, F);
    std::vector<uint8_t> blobs((size_t) kExp * L.bytes);
    std::vector<std::vector<float>> wg(kExp), wu(kExp), wd(kExp);
    for (int e = 0; e < kExp; ++e) {
        wg[e] = dstest::randn((size_t) F * E, 800 + 3 * e, 4.f / std::sqrt((float) E));
        wu[e] = dstest::randn((size_t) F * E, 801 + 3 * e, 4.f / std::sqrt((float) E));
        wd[e] = dstest::randn((size_t) E * F, 802 + 3 * e, 1.f / std::sqrt((float) F));
        const auto qg = q8_0(wg[e]), qu = q8_0(wu[e]), qd = q8_0(wd[e]);
        uint8_t* p = blobs.data() + (size_t) e * L.bytes;
        std::memcpy(p, qg.data(), qg.size());
        std::memcpy(p + L.up_off, qu.data(), qu.size());
        std::memcpy(p + L.down_off, qd.data(), qd.size());
    }
    dstest::Dev<uint8_t> d_blobs(blobs);
    const std::vector<float> x = dstest::randn((size_t) kTok * E, 850, 2.5f);
    dstest::Dev<float> dx(x);
    const size_t xq_bytes = kernels::native_q8_1_bytes(E, kTok);
    dstest::Dev<uint8_t> d_xq(xq_bytes);
    kernels::native_quantize_q8_1(dx.p, d_xq.p, E, kTok, st);

    // 4 tokens x 2 experts, mixed adapters: tok0 -> ad0, tok1 -> plain(-1), tok2 -> ad1, tok3 -> ad0
    const int32_t ids[kPairs] = {0, 2, 1, 0, 2, 3, 3, 1};
    const int32_t ad_rows[kTok] = {0, -1, 1, 0};
    unsigned long long ptrs[kExp];
    for (int e = 0; e < kExp; ++e) ptrs[e] = (unsigned long long) (d_blobs.p + (size_t) e * L.bytes);
    const int32_t start[kExp + 1] = {0, 2, 4, 6, 8};
    const int32_t ng = kExp;
    const int32_t dst[kPairs] = {0, 3, 2, 7, 1, 4, 5, 6};
    const int32_t tok[kPairs] = {0, 1, 1, 3, 0, 2, 2, 3};
    dstest::Dev<unsigned long long> d_ptr(std::vector<unsigned long long>(ptrs, ptrs + kExp));
    dstest::Dev<int32_t> d_start(std::vector<int32_t>(start, start + kExp + 1));
    dstest::Dev<int32_t> d_ng(std::vector<int32_t>{ng});
    dstest::Dev<int32_t> d_dst(std::vector<int32_t>(dst, dst + kPairs));
    dstest::Dev<int32_t> d_tok(std::vector<int32_t>(tok, tok + kPairs));
    dstest::Dev<int32_t> d_ids(std::vector<int32_t>(ids, ids + kPairs));
    dstest::Dev<int32_t> d_ad(std::vector<int32_t>(ad_rows, ad_rows + kTok));
    dstest::Dev<uint8_t> d_scr(kernels::native_expert_scratch_bytes(kPairs, F));
    dstest::Dev<float> d_base((size_t) kPairs * E), d_rows((size_t) kPairs * E);

    kernels::native_expert_grouped_clamped(L, kClamp, d_ptr.p, d_start.p, d_ng.p, d_dst.p, d_tok.p, kExp, kPairs,
                                           d_xq.p, d_scr.p, d_base.p, st);
    dstest::check(cudaMemcpyAsync(d_rows.p, d_base.p, (size_t) kPairs * E * 4, cudaMemcpyDeviceToDevice, st), "copy base");
    kernels::NativeExpertLayout lim = L;
    lim.swiglu_limit = kClamp;
    const float* d_h = kernels::native_expert_hidden(lim, d_scr.p, kPairs, st);
    v.expect(d_h != nullptr, "native_expert_hidden returns non-null for clamped Q8_0");
    const int place = place_of(0, At::ExpertDown);
    kernels::adapter::WindowExperts wp{d_start.p, d_ng.p, d_dst.p, d_ids.p, kPairs, kUsed, kExp};
    kernels::adapter::window_experts(m.bank_.slots(place, 0), {d_ad.p, 1, m.bank_.stride()}, wp, d_h,
                                     kernels::adapter::Num::F32, false, F, d_rows.p, E, st);
    dstest::check(cudaStreamSynchronize(st), "window_experts sync");

    // Verify against CPU adapter::add_expert on the extracted hidden rows (and plain rows bitwise unchanged)
    const std::vector<float> h_base = d_base.down(), h_got = d_rows.down();
    std::vector<float> h_hid((size_t) kPairs * F);
    dstest::check(core::device_copy(h_hid.data(), d_h, h_hid.size() * 4, cudaMemcpyDeviceToHost), "copy hidden");
    std::vector<float> h_ref = h_base;
    const adapter::Place& pdesc = m.bank_.places().list[(size_t) place];
    for (int i = 0; i < kPairs; ++i) {
        const int pair = dst[i], t = pair / kUsed, ad = ad_rows[t];
        if (const adapter::Factors* f = m.bank_.host(place, ad))
            adapter::add_expert(*f, pdesc, ids[pair], &h_hid[(size_t) i * F], &h_ref[(size_t) pair * E]);
    }
    const double win_off = dstest::compare(h_got, h_ref).rms_rel;
    const double win_moved = dstest::compare(h_base, h_ref).rms_rel;
    bool plain_bits = true;
    for (int k = 0; k < kUsed; ++k)
        plain_bits &= std::memcmp(&h_got[(size_t) (1 * kUsed + k) * E], &h_base[(size_t) (1 * kUsed + k) * E], E * 4) == 0;
    std::printf("At::ExpertDown decode window: gpu vs cpu %.2g (delta %.2g)\n", win_off, win_moved);
    v.expect(win_off < 1e-5 && win_moved > 0.2 && plain_bits, "At::ExpertDown decode window matches CPU & leaves plain rows bitwise intact");

    // Verify prefill adapt_chunk_experts (both FP32 and FP16 hidden inputs) against CPU reference
    KernelOps ops(m, 0);
    if (!ops.init(0, err)) {
        v.expect(false, "ops.init for chunk_experts");
        cudaStreamDestroy(st);
        return;
    }
    ops.set_adapter(0);
    const std::vector<int32_t> eids = {0, 1, 2, 3};
    std::vector<float> chunk_ref((size_t) kPairs * E, 0.f);
    for (int q = 0; q < kExp; ++q)
        for (int r = start[q]; r < start[q + 1]; ++r)
            adapter::add_expert(*m.bank_.host(place, 0), pdesc, q, &h_hid[(size_t) r * F], &chunk_ref[(size_t) r * E]);
    dstest::Dev<float> d_c32((size_t) kPairs * E), d_c16((size_t) kPairs * E);
    cudaMemsetAsync(d_c32.p, 0, (size_t) kPairs * E * 4, st);
    cudaMemsetAsync(d_c16.p, 0, (size_t) kPairs * E * 4, st);
    ops.adapt_chunk_experts(0, eids.data(), kExp, kPairs, d_start.p, d_h, adapter::Num::F32, d_c32.p, nullptr, st);
    std::vector<uint16_t> h_f16(h_hid.size());
    for (size_t i = 0; i < h_hid.size(); ++i) h_f16[i] = __half_as_ushort(__float2half_rn(h_hid[i]));
    dstest::Dev<uint16_t> d_hf16(h_f16);
    ops.adapt_chunk_experts(0, eids.data(), kExp, kPairs, d_start.p, d_hf16.p, adapter::Num::F16, d_c16.p, nullptr, st);
    dstest::check(cudaStreamSynchronize(st), "chunk_experts sync");
    const double c32_off = dstest::compare(d_c32.down(), chunk_ref).rms_rel;
    const double c16_off = dstest::compare(d_c16.down(), chunk_ref).rms_rel;
    std::printf("At::ExpertDown prefill chunk: fp32 %.2g, fp16 %.2g\n", c32_off, c16_off);
    v.expect(c32_off < 1e-5 && c16_off < 1e-3, "At::ExpertDown prefill chunk matches CPU for FP32 and FP16 hidden");

    // Multi-slice prefill check (> ChunkExperts::kMax = 128): 129 experts with 1 row in slots 0..127 and 64 rows in
    // slot 128, exercising the second slice's nonzero bounds offset and multiple grid-stride iterations.
    constexpr int kSliceExp = kernels::adapter::ChunkExperts::kMax + 1;
    constexpr int kTailRows = 64;
    constexpr int kSliceRows = (kSliceExp - 1) + kTailRows;
    std::vector<int32_t> eids_s((size_t) kSliceExp), bounds_s((size_t) kSliceExp + 1);
    for (int q = 0; q < kSliceExp; ++q) {
        eids_s[(size_t) q] = q == kSliceExp - 1 ? (kExp - 1) : (q % (kExp - 1));
        bounds_s[(size_t) q] = q;
    }
    bounds_s[(size_t) kSliceExp] = kSliceRows;
    const std::vector<float> h_s = dstest::randn((size_t) kSliceRows * F, 888, 1.f);
    std::vector<uint16_t> h_s16(h_s.size());
    for (size_t i = 0; i < h_s.size(); ++i) h_s16[i] = __half_as_ushort(__float2half_rn(h_s[i]));
    std::vector<float> slice_ref((size_t) kSliceRows * E, 0.f);
    for (int q = 0; q < kSliceExp; ++q)
        for (int r = bounds_s[(size_t) q]; r < bounds_s[(size_t) q + 1]; ++r)
            adapter::add_expert(*m.bank_.host(place, 0), pdesc, eids_s[(size_t) q], &h_s[(size_t) r * F],
                                &slice_ref[(size_t) r * E]);
    dstest::Dev<int32_t> d_bs(bounds_s);
    dstest::Dev<float> d_hs(h_s), d_s32((size_t) kSliceRows * E), d_s16((size_t) kSliceRows * E);
    dstest::Dev<uint16_t> d_hs16(h_s16);
    cudaMemsetAsync(d_s32.p, 0, (size_t) kSliceRows * E * 4, st);
    cudaMemsetAsync(d_s16.p, 0, (size_t) kSliceRows * E * 4, st);
    ops.adapt_chunk_experts(0, eids_s.data(), kSliceExp, kSliceRows, d_bs.p, d_hs.p, adapter::Num::F32, d_s32.p,
                            nullptr, st);
    ops.adapt_chunk_experts(0, eids_s.data(), kSliceExp, kSliceRows, d_bs.p, d_hs16.p, adapter::Num::F16, d_s16.p,
                            nullptr, st);
    dstest::check(cudaStreamSynchronize(st), "chunk_experts multi-slice sync");
    const std::vector<float> got_s32 = d_s32.down(), got_s16 = d_s16.down();
    const double s32_off = dstest::compare(got_s32, slice_ref).rms_rel;
    const double s16_off = dstest::compare(got_s16, slice_ref).rms_rel;
    const size_t tail_off = (size_t) (kSliceExp - 1) * E;
    const std::vector<float> t32(got_s32.begin() + (ptrdiff_t) tail_off, got_s32.end());
    const std::vector<float> t16(got_s16.begin() + (ptrdiff_t) tail_off, got_s16.end());
    const std::vector<float> tref(slice_ref.begin() + (ptrdiff_t) tail_off, slice_ref.end());
    const double t32_off = dstest::compare(t32, tref).rms_rel;
    const double t16_off = dstest::compare(t16, tref).rms_rel;
    std::printf("At::ExpertDown prefill 129-expert slice: all fp32 %.2g fp16 %.2g | tail(64) fp32 %.2g fp16 %.2g\n",
                s32_off, s16_off, t32_off, t16_off);
    v.expect(s32_off < 1e-5 && s16_off < 1e-3 && t32_off < 1e-5 && t16_off < 1e-3,
             "At::ExpertDown 129-expert multi-slice chunk matches CPU including second-slice offset");
    cudaStreamDestroy(st);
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
    const int ad_vec = (int) s.mats.size(), ad_joint = ad_vec + 1;
    for (const bool window : {true, false}) {
        dstest::Dev<float> d(streams);
        ops.set_adapter(ad_vec);
        ops.stage_adapters(all(ad_vec), s.st);
        if (window) ops.adapt_window(0, At::Stream, d.p, d.p, kRows, s.st);
        else ops.adapt_chunk(0, At::Stream, d.p, d.p, kRows, s.st);
        dstest::check(cudaStreamSynchronize(s.st), "the streams' step");
        v.expect(dstest::compare(d.down(), steered).rms_rel < 1e-6, "a vector on every residual stream");
    }
    const size_t J = (size_t) kHcMult * E;
    std::vector<float> joint_steered = streams;
    for (int t = 0; t < kRows; ++t) {
        double c0 = 0, c1 = 0;
        const size_t base = (size_t) t * J;
        for (size_t i = 0; i < J; ++i) {
            c0 += (double) s.joint_u0[i] * streams[base + i];
            c1 += (double) s.joint_u1[i] * streams[base + i];
        }
        for (size_t i = 0; i < J; ++i)
            joint_steered[base + i] = (float) ((double) streams[base + i] - c0 * s.joint_u0[i] - c1 * s.joint_u1[i]);
    }
    for (const bool window : {true, false}) {
        dstest::Dev<float> d(streams);
        ops.set_adapter(ad_joint);
        ops.stage_adapters(all(ad_joint), s.st);
        if (window) ops.adapt_window(0, At::Stream, d.p, d.p, kRows, s.st);
        else ops.adapt_chunk(0, At::Stream, d.p, d.p, kRows, s.st);
        dstest::check(cudaStreamSynchronize(s.st), "the joint 4-stream residual step");
        v.expect(dstest::compare(d.down(), joint_steered).rms_rel < 1e-6, "a joint 20480-wide projection on 4 streams");
    }
    {
        std::vector<int32_t> mixed_rows(kRows, -1);
        std::vector<float> mixed_ref = streams;
        for (int t = 0; t < kRows; ++t) {
            const size_t base = (size_t) t * J;
            if (t % 3 == 0) {
                mixed_rows[(size_t) t] = ad_vec;
                std::copy_n(steered.begin() + (ptrdiff_t) base, J, mixed_ref.begin() + (ptrdiff_t) base);
            } else if (t % 3 == 1) {
                mixed_rows[(size_t) t] = ad_joint;
                std::copy_n(joint_steered.begin() + (ptrdiff_t) base, J, mixed_ref.begin() + (ptrdiff_t) base);
            }
        }
        dstest::Dev<float> d(streams);
        ops.stage_adapters(mixed_rows, s.st);
        ops.adapt_window(0, At::Stream, d.p, d.p, kRows, s.st);
        dstest::check(cudaStreamSynchronize(s.st), "mixed narrow and joint residual window");
        v.expect(dstest::compare(d.down(), mixed_ref).rms_rel < 1e-6, "mixed window of 5120-wide, 20480-wide, and base rows");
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
    Synthetic::test_expert_down(v);
    std::printf(v.failures ? "FAILED (%d)\n" : "PASS\n", v.failures);
    return v.failures ? 1 : 0;
}

}  // namespace basalt::models::deepseek41

int main() { return basalt::models::deepseek41::run(); }
