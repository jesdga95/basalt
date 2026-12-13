// src/model/loop/checkpoint.cpp - --loop-adapter: the checkpoint's files, its tensors and the schema readers (host
// only).  See include/basalt/model/loop/checkpoint.hpp.
#include "basalt/model/loop/checkpoint.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <utility>

namespace basalt::model::loop {
namespace {

using core::FileRange;
using core::Json;

struct TensorInfo {
    size_t file = 0;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
    std::string dtype;
};

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {   // subnormal: normalize
            int e = -1;
            uint32_t m = man;
            do { ++e; m <<= 1; } while ((m & 0x400) == 0);
            bits = sign | (uint32_t) (127 - 15 - e) << 23 | (m & 0x3ff) << 13;
        }
    } else if (exp == 0x1f) bits = sign | 0x7f800000u | man << 13;
    else bits = sign | (exp - 15 + 127) << 23 | man << 13;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float bf16_to_float(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::string dims(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string((long long) s[i]);
    return r + "]";
}

/// The checkpoint's safetensors files and their tensors, read on demand and kept as float.
struct Tensors {
    std::vector<FileRange> files;
    std::vector<uint64_t> data0;
    std::map<std::string, TensorInfo> info;
    std::map<std::string, std::vector<float>> cache;
    std::string& err;

    bool has(const std::string& name) const { return info.count(name) != 0; }
    const std::vector<int64_t>* shape(const std::string& name) const {
        const auto it = info.find(name);
        return it == info.end() ? nullptr : &it->second.shape;
    }
    int64_t dim0(const std::string& name) const {
        const auto* s = shape(name);
        return s == nullptr || s->empty() ? 0 : (*s)[0];
    }
    /// The tensor as float, read once; null with err when absent (and required) or not of `shape`.  With `flat_ok` a
    /// shape holding the same number of elements is taken too: the published sidecars write a gate's rows as
    /// [passes, hc, n_embd] where this reader flattens them to [passes, hc * n_embd].
    const float* get(const std::string& name, const std::vector<int64_t>& want, bool required = true, bool flat_ok = false) {
        const auto it = info.find(name);
        if (it == info.end()) {
            if (required) err = "loop adapter: " + name + " is missing";
            return nullptr;
        }
        const TensorInfo& t = it->second;
        uint64_t n = 1;
        for (int64_t d : want) n *= (uint64_t) d;
        uint64_t got = 1;
        for (int64_t d : t.shape) got *= (uint64_t) d;
        const uint64_t size = t.dtype == "F32" ? 4 : t.dtype == "BF16" || t.dtype == "F16" ? 2 : 0;
        if (size == 0) {
            err = "loop adapter: " + name + " is " + t.dtype + "; F32, BF16 and F16 are supported";
            return nullptr;
        }
        if ((t.shape != want && !(flat_ok && got == n)) || t.end - t.begin != n * size) {
            err = "loop adapter: " + name + " must be " + dims(want) + ", got " + dims(t.shape);
            return nullptr;
        }
        auto c = cache.find(name);
        if (c == cache.end()) {
            std::vector<float> v((size_t) n);
            if (size == 4) {
                if (!core::read_range_at(files[t.file], data0[t.file] + t.begin, v.data(), n * 4, err)) return nullptr;
            } else {
                std::vector<uint16_t> h((size_t) n);
                if (!core::read_range_at(files[t.file], data0[t.file] + t.begin, h.data(), n * 2, err)) return nullptr;
                const bool bf = t.dtype == "BF16";
                for (size_t i = 0; i < h.size(); ++i) v[i] = bf ? bf16_to_float(h[i]) : half_to_float(h[i]);
            }
            if (!std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); })) {
                err = "loop adapter: " + name + " contains non-finite values";
                return nullptr;
            }
            c = cache.emplace(name, std::move(v)).first;
        }
        return c->second.data();
    }
};

bool open_file(Tensors& ts, size_t idx, std::string& err) {
    const FileRange& file = ts.files[idx];
    uint64_t hlen = 0;
    if (!core::read_range_at(file, 0, &hlen, 8, err)) { err = "loop adapter: " + err; return false; }
    if (hlen == 0 || hlen > (64ull << 20)) { err = "loop adapter: " + file.path + " is not a safetensors file"; return false; }
    std::vector<char> text((size_t) hlen);
    Json h;
    if (!core::read_range_at(file, 8, text.data(), hlen, err) || !core::parse_json(text.data(), text.size(), h, err) ||
        !h.is_object()) {
        err = "loop adapter: " + file.path + ": " + (err.empty() ? "bad header" : err);
        return false;
    }
    const uint64_t data0 = 8 + hlen, fsize = file.size();
    ts.data0.push_back(data0);
    for (const auto& [name, v] : h.members) {
        if (name == "__metadata__") continue;
        const Json *dt = v.get("dtype"), *sh = v.get("shape"), *of = v.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !of || !of->is_array() || of->items.size() != 2) {
            err = "loop adapter: " + name + ": bad header entry";
            return false;
        }
        TensorInfo t;
        t.file = idx;
        t.dtype = dt->s;
        if (sh->count != sh->items.size() || of->count != 2 || of->items[0].type != Json::Type::Int || of->items[0].neg ||
            of->items[1].type != Json::Type::Int || of->items[1].neg) {
            err = "loop adapter: " + name + ": invalid shape or offsets";
            return false;
        }
        for (const Json& d : sh->items) {
            if (d.type != Json::Type::Int || d.neg || d.u > (1ull << 30)) {
                err = "loop adapter: " + name + ": invalid dimension";
                return false;
            }
            t.shape.push_back(d.i64());
        }
        t.begin = of->items[0].u64();
        t.end = of->items[1].u64();
        if (t.begin > t.end || data0 > fsize || t.end > fsize - data0) {
            err = "loop adapter: " + name + ": data offsets past the end of " + file.path;
            return false;
        }
        if (!ts.info.emplace(name, std::move(t)).second) {
            err = "loop adapter: " + name + " appears in more than one file";
            return false;
        }
    }
    return true;
}

uint64_t hash_file(const FileRange& file, uint64_t h, std::string& err, bool& ok) {
    const uint64_t size = file.size();
    h = core::conversation_store_hash(&size, sizeof size, h);
    std::vector<uint8_t> bytes(1 << 20);
    for (uint64_t offset = 0; offset < size; offset += bytes.size()) {
        const size_t n = (size_t) std::min<uint64_t>(bytes.size(), size - offset);
        if (!core::read_range_at(file, offset, bytes.data(), n, err)) {
            ok = false;
            return h;
        }
        h = core::conversation_store_hash(bytes.data(), n, h);
    }
    return h;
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

/// The files of `path`: the JSON and the safetensors, sorted.
bool find_files(const std::string& path, std::string& json, std::vector<std::string>& tensors, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string ext = ".safetensors";
    if (fs::is_directory(path, ec)) {
        for (const auto& e : fs::directory_iterator(path, ec)) {
            if (!e.is_regular_file(ec)) continue;
            const std::string p = e.path().string(), x = e.path().extension().string();
            if (x == ext) tensors.push_back(p);
            else if (x == ".json") {
                if (!json.empty()) { err = "loop adapter: " + path + " holds more than one .json"; return false; }
                json = p;
            }
        }
        std::sort(tensors.begin(), tensors.end());
        if (json.empty() || tensors.empty()) {
            err = "loop adapter: " + path + " must hold one .json and its .safetensors files";
            return false;
        }
        return true;
    }
    if (path.size() <= ext.size() || path.compare(path.size() - ext.size(), ext.size(), ext) != 0) {
        err = "loop adapter: " + path + " must be a .safetensors file or a directory";
        return false;
    }
    json = path.substr(0, path.size() - ext.size()) + ".json";
    tensors.push_back(path);
    return true;
}

/// loop_config's fields, each read strictly.
struct Fields {
    const Json* lc;
    std::string& err;
    bool num(const char* k, double& v) {
        const Json* j = lc->get(k);
        if (j == nullptr || !j->is_number()) { err = std::string("loop adapter: loop_config.") + k + " is missing"; return false; }
        v = j->num();
        if (!(v >= -1e6 && v <= 1e6)) { err = std::string("loop adapter: loop_config.") + k + " is out of range"; return false; }
        return true;
    }
    bool integer(const char* k, int64_t& v) {
        double d = 0;
        if (!num(k, d)) return false;
        if (d != std::trunc(d)) { err = std::string("loop adapter: loop_config.") + k + " must be an integer"; return false; }
        v = (int64_t) d;
        return true;
    }
    /// An integer that may be omitted: absent keeps `v` (the caller's default), present but not an integer is an
    /// error exactly as the strict `integer` above.
    bool optional_integer(const char* k, int64_t& v) {
        const Json* j = lc->get(k);
        if (j == nullptr) return true;
        double d = 0;
        if (!num(k, d)) return false;
        if (d != std::trunc(d)) { err = std::string("loop adapter: loop_config.") + k + " must be an integer"; return false; }
        v = (int64_t) d;
        return true;
    }
    /// A boolean that may be omitted: absent takes `fallback`, present must be a boolean.
    bool optional_boolean(const char* k, bool& v, bool fallback) {
        const Json* j = lc->get(k);
        if (j == nullptr) { v = fallback; return true; }
        if (j->type != Json::Type::Bool) { err = std::string("loop adapter: loop_config.") + k + " must be a boolean"; return false; }
        v = j->b;
        return true;
    }
    /// A string that may be omitted: absent takes the only supported `value`, present must equal it exactly.
    bool optional_text(const char* k, const char* value) {
        const Json* j = lc->get(k);
        if (j == nullptr) return true;
        if (!j->is_string() || j->s != value) {
            err = std::string("loop adapter: loop_config.") + k + " must be " + value;
            return false;
        }
        return true;
    }
    bool text(const char* k, const char* value) {
        const Json* j = lc->get(k);
        if (!j || !j->is_string() || j->s != value) {
            err = std::string("loop adapter: loop_config.") + k + " must be " + value;
            return false;
        }
        return true;
    }
    bool boolean(const char* k, bool& value) {
        const Json* j = lc->get(k);
        if (!j || j->type != Json::Type::Bool) { err = std::string("loop adapter: loop_config.") + k + " must be a boolean"; return false; }
        value = j->b;
        return true;
    }
};

/// Schema version 3, mode gated_workspace: a workspace entry, cross-pass mixers on listed core layers, per-pass gate
/// conditioning and rank-r LoRAs on the core and the coda.
bool read_v3_gated_workspace(const Json& js, Tensors& ts, int passes, const ModelSpec& spec, Checkpoint& ck, std::string& err) {
    const Json* lc = js.get("loop_config");
    Fields f{lc, err};
    double alpha = 0, omega = 0;
    int64_t cs = 0, ce = 0, mp = 0, coda = 0, hidden = spec.n_embd, hc = spec.hc;
    int64_t trained = 0, declared = 0, entry_rank = 0, mixer_rank = 0;
    const bool have_trained = lc->get("max_trained_passes") != nullptr;
    if (!f.integer("core_start", cs) || !f.integer("core_end", ce) || !f.integer("max_passes", mp) || !f.num("lora_alpha", alpha) ||
        !f.integer("coda_lora_layers", coda) || !f.optional_integer("hidden_size", hidden) ||
        !f.optional_integer("hc_count", hc) || !f.integer("num_passes", declared) ||
        !f.integer("entry_rank", entry_rank) || !f.integer("mixer_rank", mixer_rank) || !f.num("loop_cd_omega", omega))
        return false;
    if (!f.optional_integer("max_trained_passes", trained)) return false;
    if (!have_trained) trained = declared;   // the checkpoint's own pass count is what it was trained for
    if (hidden != spec.n_embd || hc != spec.hc) {
        err = "loop adapter: hidden_size " + std::to_string((long long) hidden) + " / hc_count " + std::to_string((long long) hc) +
              " do not match the model's " + std::to_string((long long) spec.n_embd) + " / " + std::to_string((long long) spec.hc);
        return false;
    }
    bool delta_match = true, per_pass = false, cd_match = false;
    if (!f.optional_boolean("delta_rms_match", delta_match, true) || !f.boolean("per_pass_conditioning", per_pass) ||
        !f.boolean("loop_cd_rms_match", cd_match) || !f.optional_text("s_hat_mode", "rms_match") ||
        !f.optional_text("mixer_source", "core_exit") || !f.optional_text("loop_cd_rms_mode", "per_stream"))
        return false;
    // loop_cd_ref: "first" is the schema's value.  "prev" is accepted because the folds below never read it: the
    // workspace/mixer gates and the LoRA delta below fold the per-pass row slot(pass-1) and
    // the remaining row slot(T-1-pass) with fold_gate/fold_lora_b (schedule.cpp:108-126), which take no reference;
    // kernels.hpp:30-53 defines the runtime gates as those folded values, and the runtime's only reference-consuming
    // path (loop_cd_hidden) needs loop_cd_omega != 0, which the check below refuses.  So the fold of a checkpoint is
    // the same whether its metadata says "first" or "prev"; any other value is still refused by name.
    const Json* ref = lc->get("loop_cd_ref");
    if (ref != nullptr) {
        if (!ref->is_string()) { err = "loop adapter: loop_config.loop_cd_ref must be a string"; return false; }
        if (ref->s != "first" && ref->s != "prev") {
            err = "loop adapter: loop_config.loop_cd_ref must be \"first\" or \"prev\", got " + ref->s;
            return false;
        }
    }
    if (!delta_match) { err = "loop adapter: delta_rms_match=false is not supported by schema v3"; return false; }
    if (omega != 0) { err = "loop adapter: LoopCD guidance (loop_cd_omega != 0) is not supported"; return false; }
    if (entry_rank < 1 || entry_rank > 4096 || mixer_rank < 1 || mixer_rank > 4096) {
        err = "loop adapter: entry_rank/mixer_rank out of range";
        return false;
    }
    const int64_t max_le = spec.max_core_le > 0 ? spec.max_core_le : spec.n_layers;
    Config& c = ck.cfg;
    c.n_layers = spec.n_layers;
    c.core_lb = cs;
    c.core_le = ce;
    c.coda = coda;
    if (c.core_lb < spec.min_core_lb || c.core_le <= c.core_lb || c.core_le > max_le) {
        err = "loop adapter: the core [" + std::to_string((long long) cs) + ", " + std::to_string((long long) ce) + ") must lie in [" +
              std::to_string((long long) spec.min_core_lb) + ", " + std::to_string((long long) max_le) + ")";
        return false;
    }
    if (c.coda < 0 || c.core_le + c.coda > spec.n_layers) { err = "loop adapter: coda_lora_layers runs past the model"; return false; }
    if (mp < 2 || mp > 64) { err = "loop adapter: max_passes must be 2..64"; return false; }
    const Json* tm = js.get("T_max");
    // A missing T_max means the adapter was trained for its max_trained_passes (and, when that is missing too,
    // for num_passes); a present one must still equal max_trained_passes exactly.
    if ((tm != nullptr && (!tm->is_number() || tm->num() != (double) trained)) ||
        trained < 1 || trained > mp || declared < 1 || declared > trained) {
        err = "loop adapter: T_max, num_passes and max_trained_passes are inconsistent";
        return false;
    }
    c.max_trained = (int) trained;
    c.passes = passes == 0 ? (int) declared : passes;
    if (c.passes < 1 || c.passes > trained) {
        err = "--loop-passes: this adapter is trained for 1.." + std::to_string((long long) trained) + " passes, got " +
              std::to_string(c.passes);
        return false;
    }
    c.n_slots = (int) mp - 1;
    c.max_slot = (int) trained - 2;
    const Json* mixers = lc->get("mixer_layers");
    if (mixers) {
        if (!mixers->is_array() || mixers->count != mixers->items.size()) {
            err = "loop adapter: loop_config.mixer_layers must be an array";
            return false;
        }
        for (const Json& layer : mixers->items) {
            if (!layer.is_number() || layer.num() != std::trunc(layer.num()) || layer.num() < (double) c.core_lb ||
                layer.num() >= (double) c.core_le || (!c.mixer_layers.empty() && layer.num() <= (double) c.mixer_layers.back())) {
                err = "loop adapter: mixer_layers must be unique increasing physical layers inside the core";
                return false;
            }
            c.mixer_layers.push_back(layer.i64());
        }
    } else {
        // The published json omits mixer_layers.  The tensors are authoritative: a core layer carries a mixer
        // exactly when it has core_steps.<i>.mixer.mix_a, so derive the list from them.  A present key keeps the
        // strict list above; this branch runs only when the key is absent.
        for (const auto& entry : ts.info) {
            long i = 0;
            std::string rest;
            if (split_index(entry.first, "core_steps.", i, rest) && i >= 0 && i < c.core_len() &&
                rest.rfind("mixer.mix_a", 0) == 0) {
                const int64_t layer = c.core_lb + i;
                if (std::find(c.mixer_layers.begin(), c.mixer_layers.end(), layer) == c.mixer_layers.end())
                    c.mixer_layers.push_back(layer);
            }
        }
        std::sort(c.mixer_layers.begin(), c.mixer_layers.end());
    }
    ck.schema = "v3 gated_workspace";
    ck.entry_rank = (int) entry_rank;
    ck.mixer_rank = (int) mixer_rank;
    ck.delta_rms_match = delta_match;

    const int64_t HCD = spec.n_embd * spec.hc, CL = c.core_len(), S = c.n_slots, T = c.passes;
    const int nt = (int) spec.targets.size();
    const auto target_at = [&](int64_t l, int k) { return !spec.target_at || spec.target_at(l, k); };
    // every name belongs to a known group: a misspelt tensor of a needed one must not pass silently
    for (const auto& [name, t] : ts.info) {
        long i = 0;
        std::string rest;
        const bool core = split_index(name, "core_steps.", i, rest);
        const bool cd = !core && split_index(name, "coda.", i, rest);
        if (name.rfind("workspace_entry.", 0) == 0) continue;
        // dflash_bridges.* are the zero-initialised low-rank taps of a block-diffusion draft model: in the
        // published implementations the bridge output goes only to captured drafter features (the layer's h is
        // returned unchanged), and neither sibling engine reads these tensors at all.  This engine has no such
        // drafter, so they are read and discarded here; the name must still start with the exact prefix, so
        // dflash_bridges2.* or a stray tap for a layer outside the file stays refused below.
        if (name.rfind("dflash_bridges.", 0) == 0) continue;
        if (core && i >= 0 && i < CL && rest.rfind("mixer.", 0) == 0 && c.has_mixer(c.core_lb + i)) continue;
        bool ok = (core && i >= 0 && i < CL && rest.rfind("layer.", 0) == 0) || (cd && i >= 0 && i < c.coda);
        if (ok) {
            if (core) rest = rest.substr(6);
            const int64_t l = (core ? c.core_lb : c.core_le) + i;
            ok = false;
            for (int k = 0; k < nt && !ok; ++k) {
                const std::string& tn = spec.targets[(size_t) k].name;
                if (rest.compare(0, tn.size() + 1, tn + ".") != 0) continue;
                const std::string sfx = rest.substr(tn.size() + 1);
                ok = (sfx == "lora_a" || sfx == "lora_b" || (core && (sfx == "pass_delta" || sfx == "rem_delta"))) && target_at(l, k);
            }
        }
        if (!ok) { err = "loop adapter: unexpected tensor " + name; return false; }
    }
    const auto row = [&](const float* t, int idx, int64_t width) { return t ? t + (size_t) c.slot(idx) * width : nullptr; };
    const auto copy = [](const float* p, int64_t n) { return std::vector<float>(p, p + n); };
    const auto only_read = [&](const std::string& p) {
        for (const auto& [name, t] : ts.info)
            if (name.rfind(p, 0) == 0 && !ts.cache.count(name)) { err = "loop adapter: unexpected tensor " + name; return false; }
        return true;
    };

    {   // the workspace entry
        const std::string p = "workspace_entry.";
        const int64_t er = ts.dim0(p + "entry_a");
        if (er != entry_rank) { err = "loop adapter: workspace_entry.entry_a rank does not match entry_rank"; return false; }
        const float *ns = ts.get(p + "norm_s.weight", {HCD}, true, true),
                    *na = ts.get(p + "norm_a.weight", {HCD}, true, true),
                    *ea = ts.get(p + "entry_a", {er, 2 * HCD}), *eb = ts.get(p + "entry_b", {HCD, er}),
                    *gsb = ts.get(p + "g_state_base", {HCD}, true, true),
                    *gmb = ts.get(p + "g_mix_base", {HCD}, true, true),
                    *gsp = ts.get(p + "g_state_pass", {S, HCD}, true, true),
                    *gsr = ts.get(p + "g_state_rem", {S, HCD}, true, true),
                    *gmp = ts.get(p + "g_mix_pass", {S, HCD}, true, true),
                    *gmr = ts.get(p + "g_mix_rem", {S, HCD}, true, true);
        if (!ns || !na || !ea || !eb || !gsb || !gmb || !gsp || !gsr || !gmp || !gmr || !only_read(p)) return false;
        ck.norm_s = copy(ns, HCD);
        ck.norm_a = copy(na, HCD);
        ck.entry_a = copy(ea, er * 2 * HCD);
        ck.entry_b = copy(eb, HCD * er);
        for (int pass = 1; pass < T; ++pass) {
            const int pi = pass - 1, ri = (int) T - 1 - pass;
            ck.gs.push_back(fold_gate(gsb, per_pass ? row(gsp, pi, HCD) : nullptr, per_pass ? row(gsr, ri, HCD) : nullptr, HCD, true));
            ck.gm.push_back(fold_gate(gmb, per_pass ? row(gmp, pi, HCD) : nullptr, per_pass ? row(gmr, ri, HCD) : nullptr, HCD, true));
        }
    }
    for (int64_t i = 0; i < CL; ++i) {   // the cross-pass mixers
        if (!c.has_mixer(c.core_lb + i)) continue;
        const std::string p = "core_steps." + std::to_string((long long) i) + ".mixer.";
        const int64_t mr = ts.dim0(p + "mix_a");
        if (mr != mixer_rank) { err = "loop adapter: " + p + "mix_a rank does not match mixer_rank"; return false; }
        const float *nw = ts.get(p + "norm.weight", {HCD}, true, true), *ma = ts.get(p + "mix_a", {mr, HCD}),
                    *mb = ts.get(p + "mix_b", {HCD, mr}), *gb = ts.get(p + "gamma", {HCD}, true, true),
                    *db = ts.get(p + "delta_kappa", {HCD}, true, true),
                    *gp = ts.get(p + "gamma_pass", {S, HCD}, true, true),
                    *gr = ts.get(p + "gamma_rem", {S, HCD}, true, true),
                    *dp = ts.get(p + "dkappa_pass", {S, HCD}, true, true),
                    *dr = ts.get(p + "dkappa_rem", {S, HCD}, true, true);
        if (!nw || !ma || !mb || !gb || !db || !gp || !gr || !dp || !dr || !only_read(p)) return false;
        HostMixer m;
        m.core = i;
        m.norm = copy(nw, HCD);
        m.a = copy(ma, mr * HCD);
        m.b = copy(mb, HCD * mr);
        for (int pass = 1; pass < T; ++pass) {
            const int pi = pass - 1, ri = (int) T - 1 - pass;
            m.g.push_back(fold_gate(gb, per_pass ? row(gp, pi, HCD) : nullptr, per_pass ? row(gr, ri, HCD) : nullptr, HCD, true));
            m.dk.push_back(fold_gate(db, per_pass ? row(dp, pi, HCD) : nullptr, per_pass ? row(dr, ri, HCD) : nullptr, HCD, true));
        }
        ck.mixers.push_back(std::move(m));
    }
    for (int64_t j = 0; j < CL + c.coda; ++j) {   // the LoRAs: core visit j of every extra pass, then the coda
        const bool core = j < CL;
        const std::string p = core ? "core_steps." + std::to_string((long long) j) + ".layer." : "coda." + std::to_string((long long) (j - CL)) + ".";
        for (int k = 0; k < nt; ++k) {
            const LoraTarget& tg = spec.targets[(size_t) k];
            const std::string tp = p + tg.name + ".";
            if (!ts.has(tp + "lora_a") && !ts.has(tp + "lora_b")) {
                if (ts.has(tp + "pass_delta") || ts.has(tp + "rem_delta")) { err = "loop adapter: " + tp + "*_delta without its LoRA"; return false; }
                continue;
            }
            if (core && ts.has(tp + "pass_delta") != ts.has(tp + "rem_delta")) {
                err = "loop adapter: " + tp + "pass_delta and rem_delta come together";
                return false;
            }
            const int64_t r = ts.dim0(tp + "lora_a");
            if (r < 1 || r > 4096) { err = "loop adapter: " + tp + "lora_a has an invalid rank"; return false; }
            const float *a = ts.get(tp + "lora_a", {r, tg.in}), *b = ts.get(tp + "lora_b", {tg.out, r});
            const float *pd = core ? ts.get(tp + "pass_delta", {S, r}, false) : nullptr,
                        *rd = core ? ts.get(tp + "rem_delta", {S, r}, false) : nullptr;
            if (!a || !b || !err.empty()) return false;
            if (std::all_of(b, b + tg.out * r, [](float x) { return x == 0.0f; })) {
                ++ck.zero_loras;
                continue;
            }
            if (!spec.nonzero_lora) {
                err = "loop adapter: " + tp + "lora_b is nonzero, and this model applies no adapter LoRAs yet";
                return false;
            }
            // alpha scales the nonzero LoRAs only (fold_lora_b): a zero-LoRA checkpoint may carry 0
            if (alpha <= 0) { err = "loop adapter: lora_alpha must be positive"; return false; }
            if (!c.on()) continue;
            const int sets = core ? (int) T - 1 : 1;
            for (int s = 0; s < sets; ++s) {
                HostLora h;
                h.target = k;
                h.rank = (int) r;
                h.a = copy(a, r * tg.in);
                if (core) {
                    const int pass = s + 1, pi = pass - 1, ri = (int) T - 1 - pass;
                    h.set = (int) (s * CL + j);
                    h.b = fold_lora_b(b, (int) tg.out, (int) r, per_pass ? row(pd, pi, r) : nullptr, per_pass ? row(rd, ri, r) : nullptr, alpha);
                } else {
                    h.set = (int) ((T - 1) * CL + (j - CL));
                    h.b = fold_lora_b(b, (int) tg.out, (int) r, nullptr, nullptr, alpha);
                }
                ck.loras.push_back(std::move(h));
            }
        }
    }
    return true;
}

}  // namespace

int Checkpoint::max_rank() const {
    int r = std::max(entry_rank, mixer_rank);
    for (const HostLora& l : loras) r = std::max(r, l.rank);
    return r;
}

std::string Checkpoint::summary() const {
    char line[200];
    if (!cfg.on()) {
        std::snprintf(line, sizeof line, "%s, T=1: the base path; %d zero LoRA pairs validated", schema.c_str(), zero_loras);
        return line;
    }
    std::snprintf(line, sizeof line, "%s, T=%d of %d trained, core [%lld,%lld), coda %lld, %zu mixers, %zu LoRA tables, %d zero", schema.c_str(),
                  cfg.passes, cfg.max_trained, (long long) cfg.core_lb, (long long) cfg.core_le, (long long) cfg.coda, mixers.size(),
                  loras.size(), zero_loras);
    return line;
}

bool read_checkpoint(const std::string& path, int passes, const ModelSpec& spec, Checkpoint& out, std::string& err) {
    err.clear();
    out = Checkpoint{};
    std::string json_path;
    std::vector<std::string> paths;
    if (!find_files(path, json_path, paths, err)) return false;
    std::vector<uint8_t> bytes;
    Json js;
    if (!core::read_range(FileRange(json_path), bytes, err)) { err = "loop adapter: " + err; return false; }
    if (!core::parse_json((const char*) bytes.data(), bytes.size(), js, err)) { err = "loop adapter: " + json_path + ": " + err; return false; }
    uint64_t h = core::conversation_store_hash(bytes.data(), bytes.size(), 0);
    Tensors ts{{}, {}, {}, {}, err};
    for (size_t i = 0; i < paths.size(); ++i) {
        ts.files.emplace_back(paths[i]);
        if (!open_file(ts, i, err)) return false;
        bool ok = true;
        h = hash_file(ts.files[i], h, err, ok);
        if (!ok) { err = "loop adapter: " + err; return false; }
    }
    const Json* lc = js.get("loop_config");
    const Json* version = js.get("version");
    if (lc == nullptr || !lc->is_object()) { err = "loop adapter: loop_config is missing"; return false; }
    const Json* mode = lc->get("mode");
    const long long v = version && version->type == Json::Type::Int ? (long long) version->i64() : -1;
    const std::string m = mode && mode->is_string() ? mode->s : "";
    bool ok = false;
    if (v == 3 && m == "gated_workspace") ok = read_v3_gated_workspace(js, ts, passes, spec, out, err);
    else {
        err = "loop adapter: schema version " + std::to_string(v) + " mode '" + m + "' is not supported (supported: 3 gated_workspace)";
        return false;
    }
    if (!ok) return false;
    const std::string identity = out.schema + " passes " + std::to_string(out.cfg.passes);
    out.cfg.identity = core::conversation_store_hash(identity.data(), identity.size(), h);
    if (out.cfg.identity == 0) out.cfg.identity = 1;
    return true;
}

}  // namespace basalt::model::loop
