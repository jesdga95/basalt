// src/models/qwen4exp/loop/adapter.cpp - --loop-adapter: reads the checkpoint, checks every tensor against the
// geometry, folds the passes on the host and uploads the tables.  See include/basalt/models/qwen4exp/loop.hpp.
#include "basalt/models/qwen4exp/loop.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/model_file.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>

namespace basalt::core {
namespace {

struct TensorInfo {
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
    std::string dtype;
};

struct Checkpoint {
    FileRange file;
    uint64_t data0 = 0;
    std::map<std::string, TensorInfo> info;
    std::map<std::string, std::vector<float>> cache;
    std::string& err;

    std::string dims(const std::vector<int64_t>& s) const {
        std::string r = "[";
        for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string((long long) s[i]);
        return r + "]";
    }
    bool has(const std::string& name) const { return info.count(name) != 0; }
    // the tensor, read once; null with err when absent (and required), not f32 or not of `shape`
    const float* get(const std::string& name, const std::vector<int64_t>& shape, bool required = true) {
        const auto it = info.find(name);
        if (it == info.end()) {
            if (required) err = "loop adapter: " + name + " is missing";
            return nullptr;
        }
        const TensorInfo& t = it->second;
        uint64_t n = 1;
        for (int64_t d : shape) n *= (uint64_t) d;
        if (t.dtype != "F32" || t.shape != shape || t.end - t.begin != n * 4) {
            err = "loop adapter: " + name + " must be " + dims(shape) + " f32";
            return nullptr;
        }
        auto c = cache.find(name);
        if (c == cache.end()) {
            std::vector<float> v((size_t) n);
            if (!read_range_at(file, data0 + t.begin, v.data(), n * 4, err)) return nullptr;
            c = cache.emplace(name, std::move(v)).first;
        }
        return c->second.data();
    }
};

bool read_json(const std::string& path, Json& out, std::string& err) {
    std::vector<uint8_t> bytes;
    if (!read_range(FileRange(path), bytes, err)) { err = "loop adapter: " + err; return false; }
    if (!parse_json((const char*) bytes.data(), bytes.size(), out, err)) { err = "loop adapter: " + path + ": " + err; return false; }
    return true;
}

bool open_checkpoint(Checkpoint& ck, std::string& err) {
    uint64_t hlen = 0;
    if (!read_range_at(ck.file, 0, &hlen, 8, err)) { err = "loop adapter: " + err; return false; }
    if (hlen == 0 || hlen > (64ull << 20)) { err = "loop adapter: " + ck.file.path + " is not a safetensors file"; return false; }
    std::vector<char> text((size_t) hlen);
    Json h;
    if (!read_range_at(ck.file, 8, text.data(), hlen, err) || !parse_json(text.data(), text.size(), h, err) || !h.is_object()) {
        err = "loop adapter: " + ck.file.path + ": " + (err.empty() ? "bad header" : err);
        return false;
    }
    ck.data0 = 8 + hlen;
    const uint64_t fsize = ck.file.size();
    for (const auto& [name, v] : h.members) {
        if (name == "__metadata__") continue;
        const Json *dt = v.get("dtype"), *sh = v.get("shape"), *of = v.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !of || !of->is_array() || of->items.size() != 2) {
            err = "loop adapter: " + name + ": bad header entry";
            return false;
        }
        TensorInfo t;
        t.dtype = dt->s;
        for (const Json& d : sh->items) t.shape.push_back(d.i64());
        t.begin = of->items[0].u64();
        t.end = of->items[1].u64();
        if (t.begin > t.end || ck.data0 > fsize || t.end > fsize - ck.data0) {
            err = "loop adapter: " + name + ": data offsets past the end of the file";
            return false;
        }
        ck.info.emplace(name, std::move(t));
    }
    return true;
}

// "<prefix><digits>.<rest>": the index and the rest
bool split_index(const std::string& name, const char* prefix, long& idx, std::string& rest) {
    const size_t n = std::strlen(prefix);
    if (name.compare(0, n, prefix) != 0) return false;
    const size_t dot = name.find('.', n);
    if (dot == std::string::npos || dot == n || dot - n > 6 || name.find_first_not_of("0123456789", n) != dot) return false;
    idx = std::strtol(name.c_str() + n, nullptr, 10);
    if (std::to_string(idx) != name.substr(n, dot - n)) return false;   // "01" is not a spelling of 1
    rest = name.substr(dot + 1);
    return true;
}

}  // namespace

bool loop_adapter_load(const std::string& path, int passes, const ModelGeometry& g, std::string& summary, std::string& err) {
    err.clear();
    const std::string ext = ".safetensors";
    if (path.size() <= ext.size() || path.compare(path.size() - ext.size(), ext.size(), ext) != 0) {
        err = "loop adapter: " + path + " must be a .safetensors file";
        return false;
    }
    Json js;
    if (!read_json(path.substr(0, path.size() - ext.size()) + ".json", js, err)) return false;
    const Json* arch = js.get("arch");
    const Json* lc = js.get("loop_config");
    if (arch == nullptr || !arch->is_string() || arch->s != "qwen4_exp") { err = "loop adapter: arch must be qwen4_exp"; return false; }
    if (lc == nullptr || !lc->is_object()) { err = "loop adapter: loop_config is missing"; return false; }
    auto num = [&](const char* k, double& v) {
        const Json* j = lc->get(k);
        if (j == nullptr || !j->is_number()) { err = std::string("loop adapter: loop_config.") + k + " is missing"; return false; }
        v = j->num();
        if (!(v >= -1e6 && v <= 1e6)) { err = std::string("loop adapter: loop_config.") + k + " is out of range"; return false; }
        return true;
    };
    const Json* mode = lc->get("mode");
    if (mode == nullptr || !mode->is_string() || mode->s != "gated_workspace") { err = "loop adapter: mode must be gated_workspace"; return false; }
    double cs = 0, ce = 0, mp = 0, alpha = 0, coda = 0;
    if (!num("core_start", cs) || !num("core_end", ce) || !num("max_passes", mp) ||
        !num("lora_alpha", alpha) || !num("coda_lora_layers", coda))
        return false;
    LoopConfig c;
    c.core_lb = (int64_t) cs;
    c.core_le = (int64_t) ce;
    c.coda = (int64_t) coda;
    // layer 1's PLE block and the head's read stay outside the core
    if (c.core_lb < 2 || c.core_le <= c.core_lb || c.core_le >= g.n_layers) {
        err = "loop adapter: core_start/core_end must be inside [2, " + std::to_string((long long) g.n_layers) + ")";
        return false;
    }
    if (c.coda < 0 || c.core_le + c.coda > g.n_layers) { err = "loop adapter: coda_lora_layers runs past the model"; return false; }
    if (alpha <= 0) { err = "loop adapter: lora_alpha must be positive"; return false; }
    if (cs != (double) (int64_t) cs || ce != (double) (int64_t) ce || coda != (double) (int64_t) coda || mp != (double) (int) mp ||
        mp < 2 || mp > 64) {
        err = "loop adapter: core_start, core_end, coda_lora_layers must be integers and max_passes 2..64";
        return false;
    }
    const int max_passes = (int) mp;
    c.passes = passes > 0 ? passes : kLoopDefaultPasses;
    if (max_passes < 2 || c.passes < 2 || c.passes > max_passes) {
        err = "--loop-passes: 2.." + std::to_string(max_passes) + ", got '" + std::to_string(c.passes) + "'";
        return false;
    }
    c.n_slots = max_passes - 1;
    if (const Json* tm = lc->get("t_max"); tm != nullptr && tm->is_number() && tm->i64() >= 2) c.max_slot = (int) (tm->i64() - 2);
    const Json* ppc = lc->get("per_pass_conditioning");
    if (ppc != nullptr && ppc->type != Json::Type::Bool) { err = "loop adapter: per_pass_conditioning must be true or false"; return false; }
    const bool per_pass = ppc == nullptr || ppc->b;

    Checkpoint ck{FileRange(path), 0, {}, {}, err};
    if (!open_checkpoint(ck, err)) return false;

    const int64_t N = g.n_embd, HCD = g.hc_dim(), CL = c.core_len(), S = c.n_slots;
    const int64_t in_of[kLoopTargets] = {N, N, N, N, g.ssm_value_dim, N, N, N, g.n_head * g.head_dim, N, N, N, g.n_ff};
    const int64_t out_of[kLoopTargets] = {g.ssm_conv_channels, g.ssm_value_dim, g.ssm_v_heads, g.ssm_v_heads, N,
                                          g.n_head * g.head_dim * 2, g.n_head_kv * g.head_dim, g.n_head_kv * g.head_dim,
                                          N, g.n_expert, g.n_ff, g.n_ff, N};
    // every name belongs to a known group: a misspelt tensor of a needed one must not pass silently
    for (const auto& [name, t] : ck.info) {
        long i = 0;
        std::string rest;
        const bool core = split_index(name, "core_steps.", i, rest);
        const bool cd = !core && split_index(name, "coda.", i, rest);
        if (name.rfind("dflash_bridges.", 0) == 0 || name.rfind("workspace_entry.", 0) == 0) continue;   // a drafter's taps (unused); the entry is checked below
        if (core && i >= 0 && i < CL && rest.rfind("mixer.", 0) == 0) continue;
        bool ok = (core && i >= 0 && i < CL && rest.rfind("layer.", 0) == 0) || (cd && i >= 0 && i < c.coda);
        if (ok) {
            if (core) rest = rest.substr(6);
            const int64_t l = (core ? c.core_lb : c.core_le) + i;
            ok = false;
            for (int k = 0; k < kLoopTargets && !ok; ++k) {
                const std::string tn = kLoopTargetNames[k];
                if (rest.compare(0, tn.size() + 1, tn + ".") != 0) continue;
                const std::string sfx = rest.substr(tn.size() + 1);
                ok = (sfx == "lora_a" || sfx == "lora_b" || (core && (sfx == "pass_delta" || sfx == "rem_delta"))) &&
                     !(loop_target_qsa(k) && !is_qsa_layer(g, l)) && !(loop_target_gdn(k) && is_qsa_layer(g, l));
            }
        }
        if (!ok) { err = "loop adapter: unexpected tensor " + name; return false; }
    }

    // ---- the fold, into one host blob that is uploaded in one copy
    std::vector<float> blob;
    std::vector<std::pair<const float**, size_t>> fix;
    auto put = [&](const float*& slot, const float* src, size_t n) {
        const size_t off = blob.size();
        blob.insert(blob.end(), src, src + n);
        blob.resize((blob.size() + 63) & ~(size_t) 63);   // 256-byte aligned tables
        fix.emplace_back(&slot, off);
    };
    LoopWeights w;
    w.entry.resize((size_t) c.passes - 1);
    w.mixer.resize((size_t) ((c.passes - 1) * CL));
    w.lora.resize((size_t) ((c.passes - 1) * CL + c.coda));
    auto row = [&](const float* t, int idx, int64_t width) { return t ? t + (size_t) loop_slot(idx, c) * width : nullptr; };

    {   // the workspace entry
        const std::string p = "workspace_entry.";
        const auto ea_it = ck.info.find(p + "entry_a");
        const int64_t er = ea_it == ck.info.end() || ea_it->second.shape.empty() ? 0 : ea_it->second.shape[0];
        if (er < 1 || er > kernels::kLoopMixMaxRank) { err = "loop adapter: workspace_entry.entry_a must have rank 1..128"; return false; }
        const float *ns = ck.get(p + "norm_s.weight", {HCD}), *na = ck.get(p + "norm_a.weight", {HCD}),
                    *ea = ck.get(p + "entry_a", {er, 2 * HCD}), *eb = ck.get(p + "entry_b", {HCD, er}),
                    *gsb = ck.get(p + "g_state_base", {HCD}), *gmb = ck.get(p + "g_mix_base", {HCD}),
                    *gsp = ck.get(p + "g_state_pass", {S, HCD}), *gsr = ck.get(p + "g_state_rem", {S, HCD}),
                    *gmp = ck.get(p + "g_mix_pass", {S, HCD}), *gmr = ck.get(p + "g_mix_rem", {S, HCD});
        if (!ns || !na || !ea || !eb || !gsb || !gmb || !gsp || !gsr || !gmp || !gmr) return false;
        for (const auto& [name, t] : ck.info)
            if (name.rfind(p, 0) == 0 && !ck.cache.count(name)) { err = "loop adapter: unexpected tensor " + name; return false; }
        kernels::LoopEntry& e0 = w.entry[0];
        e0.rank = (int) er;
        put(e0.norm_s, ns, HCD); put(e0.norm_a, na, HCD); put(e0.a, ea, er * 2 * HCD); put(e0.b, eb, HCD * er);
        for (int pass = 1; pass < c.passes; ++pass) {
            kernels::LoopEntry& e = w.entry[(size_t) pass - 1];
            e.rank = (int) er;
            const int pi = pass - 1, ri = c.passes - 1 - pass;
            const std::vector<float> gs = loop_fold_gate(gsb, per_pass ? row(gsp, pi, HCD) : nullptr, per_pass ? row(gsr, ri, HCD) : nullptr, HCD, true);
            const std::vector<float> gm = loop_fold_gate(gmb, per_pass ? row(gmp, pi, HCD) : nullptr, per_pass ? row(gmr, ri, HCD) : nullptr, HCD, false);
            put(e.gs, gs.data(), gs.size()); put(e.gm, gm.data(), gm.size());
        }
    }
    for (int64_t i = 0; i < CL; ++i) {   // the cross-pass mixers
        const std::string p = "core_steps." + std::to_string((long long) i) + ".mixer.";
        const auto ma_it = ck.info.find(p + "mix_a");
        const int64_t mr = ma_it == ck.info.end() || ma_it->second.shape.empty() ? 0 : ma_it->second.shape[0];
        if (mr < 1 || mr > kernels::kLoopMixMaxRank) { err = "loop adapter: " + p + "mix_a must have rank 1..128"; return false; }
        const float *nw = ck.get(p + "norm.weight", {HCD}), *ma = ck.get(p + "mix_a", {mr, HCD}), *mb = ck.get(p + "mix_b", {HCD, mr}),
                    *gb = ck.get(p + "gamma", {HCD}), *db = ck.get(p + "delta_kappa", {HCD}),
                    *gp = ck.get(p + "gamma_pass", {S, HCD}), *gr = ck.get(p + "gamma_rem", {S, HCD}),
                    *dp = ck.get(p + "dkappa_pass", {S, HCD}), *dr = ck.get(p + "dkappa_rem", {S, HCD});
        if (!nw || !ma || !mb || !gb || !db || !gp || !gr || !dp || !dr) return false;
        for (const auto& [name, t] : ck.info)
            if (name.rfind(p, 0) == 0 && !ck.cache.count(name)) { err = "loop adapter: unexpected tensor " + name; return false; }
        kernels::LoopMixer& m0 = w.mixer[(size_t) i];
        put(m0.norm, nw, HCD); put(m0.a, ma, mr * HCD); put(m0.b, mb, HCD * mr);
        for (int pass = 1; pass < c.passes; ++pass) {
            kernels::LoopMixer& m = w.mixer[(size_t) ((pass - 1) * CL + i)];
            m.rank = (int) mr;
            const int pi = pass - 1, ri = c.passes - 1 - pass;
            const std::vector<float> gg = loop_fold_gate(gb, per_pass ? row(gp, pi, HCD) : nullptr, per_pass ? row(gr, ri, HCD) : nullptr, HCD, false);
            const std::vector<float> dk = loop_fold_gate(db, per_pass ? row(dp, pi, HCD) : nullptr, per_pass ? row(dr, ri, HCD) : nullptr, HCD, false);
            put(m.g, gg.data(), gg.size()); put(m.dk, dk.data(), dk.size());
        }
    }
    int pairs = 0;
    // the LoRAs: A once per (layer, target), one folded B per pass
    for (int64_t j = 0; j < CL + c.coda; ++j) {
        const bool core = j < CL;
        const std::string p = core ? "core_steps." + std::to_string((long long) j) + ".layer." : "coda." + std::to_string((long long) (j - CL)) + ".";
        for (int k = 0; k < kLoopTargets; ++k) {
            const std::string tp = p + kLoopTargetNames[k] + ".";
            if (!ck.has(tp + "lora_a") && !ck.has(tp + "lora_b")) {
                if (ck.has(tp + "pass_delta") || ck.has(tp + "rem_delta")) { err = "loop adapter: " + tp + "*_delta without its LoRA"; return false; }
                continue;
            }
            if (core && ck.has(tp + "pass_delta") != ck.has(tp + "rem_delta")) {
                err = "loop adapter: " + tp + "pass_delta and rem_delta come together";
                return false;
            }
            const auto& ash = ck.info.count(tp + "lora_a") ? ck.info.at(tp + "lora_a").shape : std::vector<int64_t>{};
            const int64_t r = ash.empty() ? 0 : ash[0];
            if (r < 1 || r > kernels::kLoopLoraMaxRank) { err = "loop adapter: " + tp + "lora_a must have rank 1..16"; return false; }
            const float *a = ck.get(tp + "lora_a", {r, in_of[k]}), *b = ck.get(tp + "lora_b", {out_of[k], r});
            const float *pd = core ? ck.get(tp + "pass_delta", {S, r}, false) : nullptr;
            const float *rd = core ? ck.get(tp + "rem_delta", {S, r}, false) : nullptr;
            if (!a || !b || !err.empty()) return false;
            ++pairs;
            const int nsets = core ? c.passes - 1 : 1;
            for (int s = 0; s < nsets; ++s) {
                const size_t set = core ? (size_t) (s * CL + j) : (size_t) ((c.passes - 1) * CL + (j - CL));
                kernels::LoopLora& L = w.lora[set][(size_t) k];
                L.in = (int) in_of[k]; L.out = (int) out_of[k]; L.rank = (int) r;
                if (s == 0) put(L.a, a, (size_t) r * in_of[k]);   // later passes share it (below)
                const int pass = s + 1;
                const bool cond = core && per_pass && pd && rd;
                const std::vector<float> be = loop_fold_lora_b(b, (int) out_of[k], (int) r, cond ? row(pd, pass - 1, r) : nullptr,
                                                               cond ? row(rd, c.passes - 1 - pass, r) : nullptr, alpha);
                put(L.b, be.data(), be.size());
            }
        }
    }
    // ---- upload
    w.bytes = blob.size() * sizeof(float);
    if (cudaMalloc(&w.arena, w.bytes) != cudaSuccess ||
        device_copy(w.arena, blob.data(), w.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (w.arena) cudaFree(w.arena);
        err = "loop adapter: the device tables (" + std::to_string((unsigned long long) (w.bytes >> 20)) + " MiB) do not fit";
        return false;
    }
    const float* base = (const float*) w.arena;
    for (auto& [slot, off] : fix) *slot = base + off;
    // the tables later passes share with pass 1
    for (size_t i = 1; i < w.entry.size(); ++i) {
        w.entry[i].norm_s = w.entry[0].norm_s; w.entry[i].norm_a = w.entry[0].norm_a;
        w.entry[i].a = w.entry[0].a; w.entry[i].b = w.entry[0].b;
    }
    for (int64_t i = 0; i < CL; ++i)
        for (int pass = 2; pass < c.passes; ++pass) {
            kernels::LoopMixer& m = w.mixer[(size_t) ((pass - 1) * CL + i)];
            const kernels::LoopMixer& m0 = w.mixer[(size_t) i];
            m.norm = m0.norm; m.a = m0.a; m.b = m0.b;
        }
    for (int64_t j = 0; j < CL; ++j)
        for (int s = 1; s < c.passes - 1; ++s)
            for (int k = 0; k < kLoopTargets; ++k) w.lora[(size_t) (s * CL + j)][(size_t) k].a = w.lora[(size_t) j][(size_t) k].a;
    loop_configure(c);
    loop_set_weights(std::move(w));
    char line[160];
    std::snprintf(line, sizeof line, "T=%d core=[%lld,%lld) coda=%lld targets=%d %.0f MiB", c.passes, (long long) c.core_lb,
                  (long long) c.core_le, (long long) c.coda, pairs, (double) loop_weights().bytes / (1 << 20));
    summary = line;
    return true;
}

}  // namespace basalt::core
