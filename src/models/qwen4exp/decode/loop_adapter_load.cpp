// src/models/qwen4exp/decode/loop_adapter_load.cpp - see include/basalt/models/qwen4exp/loop_adapter_load.hpp.
//
// The metadata's choices and defaults are the release's (loopedqwen-next `loop_math.py`, as iamwavecut/ninfer-all's
// tools/reference/qwen4_exp_loop.py reads them).  Only version-3 checkpoints (`core_steps.*`) are taken: their mixer
// reads the previous pass's core exit, s_hat is n_s(m) * rms(a) and LoopCD matches the RMS over the whole stack.
#include "basalt/models/qwen4exp/loop_adapter_load.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

namespace basalt::models::qwen4exp {
namespace {

using basalt::core::Json;
using basalt::kernels::LoopAdapter;
using basalt::kernels::LoopLora;
using basalt::kernels::LoopTarget;

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> v;
    int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 0; }
};

bool read_file(const std::filesystem::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

// every tensor of the file as FP32 (F32 as stored, BF16 / F16 widened)
bool read_safetensors(const std::filesystem::path& p, std::map<std::string, Tensor>& out, std::string& err) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { err = "cannot open " + p.string(); return false; }
    uint64_t hn = 0;
    f.read(reinterpret_cast<char*>(&hn), 8);
    if (!f || hn == 0 || hn > (256ull << 20)) { err = "not a safetensors file: " + p.string(); return false; }
    std::string hdr((size_t) hn, '\0');
    f.read(hdr.data(), (std::streamsize) hn);
    Json root;
    if (!f || !basalt::core::parse_json(hdr.data(), hdr.size(), root, err) || !root.is_object()) {
        if (err.empty()) err = "bad safetensors header";
        err = p.string() + ": " + err;
        return false;
    }
    std::vector<char> raw;
    for (const auto& [name, j] : root.members) {
        if (name == "__metadata__") continue;
        const Json *dt = j.get("dtype"), *sh = j.get("shape"), *of = j.get("data_offsets");
        if (!dt || !sh || !of || !sh->is_array() || !of->is_array() || of->items.size() != 2) {
            err = p.string() + ": malformed entry " + name;
            return false;
        }
        Tensor t;
        uint64_t n = 1;
        for (const Json& d : sh->items) { t.shape.push_back(d.i64()); n *= (uint64_t) d.i64(); }
        const uint64_t a = of->items[0].u64(), b = of->items[1].u64();
        const int esz = dt->s == "F32" ? 4 : (dt->s == "BF16" || dt->s == "F16") ? 2 : 0;
        if (esz == 0 || b < a || b - a != n * (uint64_t) esz) {
            err = p.string() + ": " + name + " is " + dt->s + " of an unexpected size";
            return false;
        }
        raw.resize((size_t) (b - a));
        f.seekg((std::streamoff) (8 + hn + a));
        f.read(raw.data(), (std::streamsize) raw.size());
        if (!f) { err = p.string() + ": truncated at " + name; return false; }
        t.v.resize((size_t) n);
        if (esz == 4) {
            std::memcpy(t.v.data(), raw.data(), raw.size());
        } else {
            const auto* s = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < n; ++i) {
                if (dt->s == "BF16") t.v[i] = basalt::kernels::f32_from_bf16(s[i]);
                else {
                    const uint32_t h = s[i], sign = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
                    float x = e == 0 ? std::ldexp((float) m, -24) : e == 31 ? (m ? NAN : INFINITY)
                                                                          : std::ldexp((float) (m | 1024u), (int) e - 25);
                    uint32_t bits;
                    std::memcpy(&bits, &x, 4);
                    bits |= sign;
                    std::memcpy(&t.v[i], &bits, 4);
                }
            }
        }
        out.emplace(name, std::move(t));
    }
    return true;
}

struct Uploader {
    std::string& err;
    const float* up(const std::vector<float>& v) {
        float* d = nullptr;
        if (cudaMalloc(&d, v.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "loop adapter: device allocation failed";
            return nullptr;
        }
        return d;
    }
    float* scratch(size_t n) {
        float* d = nullptr;
        if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) { err = "loop adapter: device allocation failed"; return nullptr; }
        return d;
    }
};

const char* suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::GdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::GdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::GdnA: return "linear_attn.in_proj_a";
        case LoopTarget::GdnB: return "linear_attn.in_proj_b";
        case LoopTarget::GdnOut: return "linear_attn.out_proj";
        case LoopTarget::QsaQ: return "self_attn.q_proj";
        case LoopTarget::QsaK: return "self_attn.k_proj";
        case LoopTarget::QsaV: return "self_attn.v_proj";
        case LoopTarget::QsaO: return "self_attn.o_proj";
        case LoopTarget::Router: return "mlp.gate";
        case LoopTarget::ShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::ShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::ShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

}  // namespace

bool loop_adapter_load(const LoopLoadOptions& o, int64_t n_layers, int64_t n_embd, int64_t hc, std::string& summary,
                       std::string& err) {
    namespace fs = std::filesystem;
    const fs::path st = fs::u8path(o.path);
    fs::path mp = st;
    mp.replace_extension(".json");
    std::string mtext;
    Json meta, lc;
    if (!read_file(mp, mtext)) { err = "loop adapter: its metadata " + mp.string() + " is missing"; return false; }
    if (!basalt::core::parse_json(mtext.data(), mtext.size(), meta, err) || !meta.is_object()) {
        err = "loop adapter: " + mp.string() + ": " + err;
        return false;
    }
    if (const Json* j = meta.get("loop_config"); j && j->is_object()) lc = *j;
    auto num = [&](const char* k, double d) {
        const Json* j = lc.get(k);
        return j && j->is_number() ? j->num() : d;
    };
    auto str = [&](const char* k, const char* d) {
        const Json* j = lc.get(k);
        return j && j->is_string() ? j->s : std::string(d);
    };

    std::map<std::string, Tensor> ts;
    if (!read_safetensors(st, ts, err)) { err = "loop adapter: " + err; return false; }
    for (const auto& [n, t] : ts)
        if (n.rfind("cross_pass_mixers.", 0) == 0) {
            err = "loop adapter: a version-1 checkpoint (cross_pass_mixers.*) is not supported; use a version-3 one";
            return false;
        }
    if (str("mode", "gated_workspace") != "gated_workspace" || str("mixer_source", "core_exit") != "core_exit" ||
        str("s_hat_mode", "mul_ref_rms") != "mul_ref_rms" || str("loop_cd_rms_mode", "global") != "global") {
        err = "loop adapter: the checkpoint's loop_config asks for a variant this engine does not run";
        return false;
    }

    LoopAdapter la;
    la.core_start = (int) num("core_start", 16);
    la.core_end = (int) num("core_end", 32);
    la.n_embd = n_embd;
    la.hc = hc;
    la.hc_dim = n_embd * hc;
    const float alpha = (float) num("lora_alpha", 32.0);
    const int max_passes = (int) num("max_passes", 8);
    int trained = (int) num("max_trained_passes", -1);
    if (trained < 0) {
        const Json* tm = meta.get("T_max");
        trained = tm && tm->is_number() ? (int) tm->num() : max_passes + 1;
    }
    la.passes = o.passes > 0 ? o.passes : (int) num("num_passes", 2);
    la.cd_omega = o.cd_omega >= 0.0f ? o.cd_omega : (float) num("loop_cd_omega", 0.0);
    la.cd_ref_first = o.cd_ref >= 0 ? o.cd_ref == 1 : str("loop_cd_ref", "prev") == "first";
    la.chunk = std::max(1, o.chunk);
    const int core_len = la.core_end - la.core_start;
    if (la.core_start < 1 || core_len < 1 || la.core_end > n_layers) {
        err = "loop adapter: core [" + std::to_string(la.core_start) + ", " + std::to_string(la.core_end) +
              ") does not fit a " + std::to_string(n_layers) + "-layer model";
        return false;
    }
    if (la.passes < 1 || la.passes > max_passes) {
        err = "loop adapter: --loop-passes must be 1.." + std::to_string(max_passes);
        return false;
    }
    if (la.passes == 1) {   // the base model: nothing to install
        basalt::kernels::loop_adapter_install(LoopAdapter{});
        summary = "loop adapter: 1 pass (the base model)";
        return true;
    }
    // loop_math.clamp_pass_slot: max_extra_passes slots and the trained cap
    auto slot = [&](int i) { return std::max(0, std::min({i, max_passes - 2, trained - 2})); };
    auto need = [&](const std::string& n, int64_t elems) -> const Tensor* {
        auto it = ts.find(n);
        if (it == ts.end()) { err = "loop adapter: tensor " + n + " is missing"; return nullptr; }
        if (elems >= 0 && (int64_t) it->second.v.size() != elems) {
            err = "loop adapter: tensor " + n + " has " + std::to_string(it->second.v.size()) + " values, not " +
                  std::to_string(elems);
            return nullptr;
        }
        return &it->second;
    };
    // base + pass[slot(p - 1)] + rem[slot(T - 1 - p)] over hc_dim
    auto gate = [&](const std::string& base, const std::string& pass, const std::string& rem, int p,
                    std::vector<float>& out) -> bool {
        const Tensor* b = need(base, la.hc_dim);
        if (!b) return false;
        out = b->v;
        auto itp = ts.find(pass), itr = ts.find(rem);
        if (itp == ts.end() || itr == ts.end()) return true;
        const int64_t rows_p = (int64_t) itp->second.v.size() / la.hc_dim, rows_r = (int64_t) itr->second.v.size() / la.hc_dim;
        const int sp = std::min<int>(slot(p - 1), (int) rows_p - 1), sr = std::min<int>(slot(la.passes - 1 - p), (int) rows_r - 1);
        for (int64_t j = 0; j < la.hc_dim; ++j)
            out[(size_t) j] += itp->second.v[(size_t) (sp * la.hc_dim + j)] + itr->second.v[(size_t) (sr * la.hc_dim + j)];
        return true;
    };

    Uploader u{err};
    // the workspace entry
    {
        const Tensor *ns = need("workspace_entry.norm_s.weight", la.hc_dim), *na = need("workspace_entry.norm_a.weight", la.hc_dim),
                     *ea = need("workspace_entry.entry_a", -1), *eb = need("workspace_entry.entry_b", -1);
        if (!ns || !na || !ea || !eb) return false;
        la.entry_rank = (int) ea->dim(0);
        if (ea->dim(1) != 2 * la.hc_dim || eb->dim(0) != la.hc_dim || eb->dim(1) != la.entry_rank || la.entry_rank > 128) {
            err = "loop adapter: the workspace entry's shapes do not fit this model";
            return false;
        }
        la.entry_norm_s = u.up(ns->v); la.entry_norm_a = u.up(na->v);
        la.entry_a = u.up(ea->v); la.entry_b = u.up(eb->v);
        if (!la.entry_norm_s || !la.entry_norm_a || !la.entry_a || !la.entry_b) return false;
        for (int p = 1; p < la.passes; ++p) {
            std::vector<float> gs, gm;
            const std::string w = "workspace_entry.";
            if (!gate(w + "g_state_base", w + "g_state_pass", w + "g_state_rem", p, gs) ||
                !gate(w + "g_mix_base", w + "g_mix_pass", w + "g_mix_rem", p, gm))
                return false;
            for (float& v : gs) v = std::tanh(v);
            basalt::kernels::LoopEntryPass ep{u.up(gs), u.up(gm)};
            if (!ep.tanh_gs || !ep.gm) return false;
            la.entry_pass.push_back(ep);
        }
    }
    // the mixers (where the checkpoint has one)
    la.mixers.resize((size_t) core_len);
    int n_mixers = 0;
    for (int i = 0; i < core_len; ++i) {
        const std::string m = "core_steps." + std::to_string(i) + ".mixer.";
        if (ts.find(m + "norm.weight") == ts.end()) continue;
        const Tensor *nw = need(m + "norm.weight", la.hc_dim), *ma = need(m + "mix_a", -1), *mb = need(m + "mix_b", -1);
        if (!nw || !ma || !mb) return false;
        const int r = (int) ma->dim(0);
        if (ma->dim(1) != la.hc_dim || mb->dim(0) != la.hc_dim || mb->dim(1) != r || r > 128 ||
            (la.mixer_rank != 0 && r != la.mixer_rank)) {
            err = "loop adapter: mixer " + std::to_string(i) + "'s shapes do not fit this model";
            return false;
        }
        la.mixer_rank = r;
        LoopAdapter::Mixer& mx = la.mixers[(size_t) i];
        mx.norm = u.up(nw->v); mx.a = u.up(ma->v); mx.b = u.up(mb->v);
        if (!mx.norm || !mx.a || !mx.b) return false;
        for (int p = 1; p < la.passes; ++p) {
            std::vector<float> g, dk;
            if (!gate(m + "gamma", m + "gamma_pass", m + "gamma_rem", p, g) ||
                !gate(m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem", p, dk))
                return false;
            basalt::kernels::LoopMixerPass mp2{u.up(g), u.up(dk)};
            if (!mp2.g || !mp2.dk) return false;
            mx.pass.push_back(mp2);
        }
        ++n_mixers;
    }
    // the low-rank updates: (alpha / r) B ((A x) (1 + pass + rem)), the gate folded into B
    auto lora = [&](const std::string& pfx, int p, LoopLora& dst) -> bool {
        auto ia = ts.find(pfx + ".lora_a"), ib = ts.find(pfx + ".lora_b");
        if (ia == ts.end() || ib == ts.end()) return true;   // a GDN layer has no QSA updates and the other way round
        const Tensor &A = ia->second, &B = ib->second;
        const int rank = (int) std::min({A.dim(0), A.dim(1), B.dim(1)});
        if (A.dim(0) != rank || B.dim(1) != rank || rank > 128) { err = "loop adapter: " + pfx + "'s shapes are not a rank-r pair"; return false; }
        std::vector<float> g((size_t) rank, 1.0f);
        if (p >= 1) {
            auto ip = ts.find(pfx + ".pass_delta"), ir = ts.find(pfx + ".rem_delta");
            if (ip != ts.end() && ir != ts.end()) {
                const int rows = (int) ip->second.dim(0);
                const int sp = std::min(slot(p - 1), rows - 1), sr = std::min(slot(la.passes - 1 - p), rows - 1);
                for (int r = 0; r < rank; ++r)
                    g[(size_t) r] += ip->second.v[(size_t) (sp * rank + r)] + ir->second.v[(size_t) (sr * rank + r)];
            }
        }
        const float scale = alpha / (float) rank;
        std::vector<float> b(B.v.size());
        for (int64_t o2 = 0; o2 < B.dim(0); ++o2)
            for (int r = 0; r < rank; ++r)
                b[(size_t) (o2 * rank + r)] = B.v[(size_t) (o2 * rank + r)] * g[(size_t) r] * scale;
        dst.a = u.up(A.v);
        dst.b = u.up(b);
        dst.in = (int) A.dim(1);
        dst.out = (int) B.dim(0);
        dst.rank = rank;
        return dst.a != nullptr && dst.b != nullptr;
    };
    const int nt = (int) LoopTarget::Count;
    int hooks = 0;
    la.core.resize((size_t) (la.passes - 1) * core_len * nt);
    for (int p = 1; p < la.passes; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int t = 0; t < nt; ++t) {
                LoopLora& d = la.core[((size_t) (p - 1) * core_len + i) * nt + t];
                if (!lora("core_steps." + std::to_string(i) + ".layer." + suffix((LoopTarget) t), p, d)) return false;
                hooks += d.valid() ? 1 : 0;
            }
    la.coda_layers = (int) std::min<int64_t>((int64_t) num("coda_lora_layers", 8), n_layers - la.core_end);
    la.coda.resize((size_t) la.coda_layers * nt);
    for (int i = 0; i < la.coda_layers; ++i)
        for (int t = 0; t < nt; ++t) {
            LoopLora& d = la.coda[(size_t) i * nt + t];
            if (!lora("coda." + std::to_string(i) + "." + suffix((LoopTarget) t), 0, d)) return false;
            hooks += d.valid() ? 1 : 0;
        }
    la.tmp = u.scratch((size_t) la.chunk * 128);
    la.tmp_side = u.scratch((size_t) la.chunk * 128);
    la.ws_s = u.scratch((size_t) la.chunk * la.hc_dim);
    la.ws_a = u.scratch((size_t) la.chunk * la.hc_dim);
    la.ws_rms = u.scratch((size_t) la.chunk * la.hc);
    if (!la.tmp || !la.tmp_side || !la.ws_s || !la.ws_a || !la.ws_rms) return false;
    basalt::kernels::loop_adapter_install(la);
    char buf[256];
    std::snprintf(buf, sizeof buf, "loop adapter: %d passes over layers %d-%d, %d mixers, %d updates, coda %d layers, LoopCD %s",
                  la.passes, la.core_start, la.core_end - 1, n_mixers, hooks, la.coda_layers,
                  la.cd_omega != 0.0f ? (la.cd_ref_first ? "first" : "prev") : "off");
    summary = buf;
    return true;
}

}  // namespace basalt::models::qwen4exp
