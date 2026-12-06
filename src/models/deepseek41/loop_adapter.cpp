// src/models/deepseek41/loop_adapter.cpp - the `sushi-dsv41-loop-v1` loader: a minimal, dependency-free safetensors
// and JSON reader that parses the exported loop bundle on the host and validates every expected LoRA target strictly.
// Free of CUDA so a CPU test drives it; the device upload and the CUDA kernels are in loop_adapter.cu.
#include "models/deepseek41/loop_adapter.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace basalt::models::deepseek41 {
namespace {

using basalt::kernels::f32_from_bf16;
using basalt::kernels::f32_from_f16;

// The largest coda span accepted when the caller did not pass an expected layer count; a model has far fewer layers.
constexpr int kMaxCodaSpan = 1024;

// ---- minimal JSON (safetensors header and the loop / adapter configs) -------------------------------------------

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* find(const std::string& key) const {
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { out.type = JsonVal::kBool; out.b = true; p += 4; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { out.type = JsonVal::kBool; out.b = false; p += 5; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { out.type = JsonVal::kNull; p += 4; return true; }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    if (!jp.parse_val(root)) return false;
    jp.skip_ws();
    return jp.p == jp.end;   // the whole text is one value
}

std::string read_text_file(const std::string& path, bool& ok) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { ok = false; return {}; }
    std::ostringstream ss;
    ss << f.rdbuf();
    ok = true;
    return ss.str();
}

// ---- safetensors (F32 / BF16 / F16, converted to FP32) -----------------------------------------------------------

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

using TensorMap = std::map<std::string, HostTensor>;

bool load_safetensors_cpu(const std::string& path, TensorMap& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (256ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    const uint64_t file_size = (uint64_t) std::max<std::streamoff>(0, f.seekg(0, std::ios::end).tellg());
    const uint64_t data_span = file_size > data_base ? file_size - data_base : 0;
    f.seekg((std::streamoff) data_base, std::ios::beg);
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") continue;
        if (val.type != JsonVal::kObj) continue;
        const JsonVal* v_dt = val.find("dtype");
        const JsonVal* v_sh = val.find("shape");
        const JsonVal* v_of = val.find("data_offsets");
        if (!v_dt || v_dt->type != JsonVal::kStr || !v_sh || v_sh->type != JsonVal::kArr || !v_of ||
            v_of->type != JsonVal::kArr || v_of->arr.size() != 2 || v_of->arr[0].type != JsonVal::kNum ||
            v_of->arr[1].type != JsonVal::kNum) {
            err = "loop_adapter: malformed tensor entry '" + name + "' in " + path;
            return false;
        }
        const std::string dtype = v_dt->str;
        int esz = 0;   // element size in bytes
        if (dtype == "F32") esz = 4;
        else if (dtype == "BF16" || dtype == "F16") esz = 2;
        else { err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name; return false; }

        // Bounds before any allocation.  Every JSON number is validated on the `double` (finite, non-negative, within
        // range) BEFORE it is cast, so a NaN / negative / absurdly large header value cannot reach an integer cast as
        // UB.  Offsets and dims are bounded by data_span (the whole data section), which also caps nelem so it cannot
        // overflow, and the byte count must match the dtype.
        const auto offset_in_range = [&](const JsonVal& v, uint64_t& out) {
            if (!std::isfinite(v.num) || v.num < 0.0 || v.num > (double) data_span) return false;
            out = (uint64_t) v.num;
            return true;
        };
        uint64_t off0 = 0, off1 = 0;
        if (!offset_in_range(v_of->arr[0], off0) || !offset_in_range(v_of->arr[1], off1) || off1 < off0) {
            err = "loop_adapter: offsets out of range for " + name;
            return false;
        }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : v_sh->arr) {
            if (d.type != JsonVal::kNum || !std::isfinite(d.num) || d.num < 1.0 || d.num > (double) data_span) {
                err = "loop_adapter: invalid shape for " + name;
                return false;
            }
            const int64_t dim = (int64_t) d.num;
            nelem *= (uint64_t) dim;
            if (nelem > data_span) { err = "loop_adapter: element count for " + name + " exceeds the file"; return false; }
            ht.shape.push_back(dim);
        }
        if (nbytes != nelem * (uint64_t) esz) {
            err = "loop_adapter: " + dtype + " byte size mismatch for " + name;
            return false;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }
        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else {   // F16
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_f16(src[i]);
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

bool all_zero(const std::vector<float>& v) {
    for (const float x : v) if (x != 0.0f) return false;
    return true;
}

// ---- the sushi LoRA extractor ------------------------------------------------------------------------------------

// The eight targets and the config name each may appear under, mapped to the DsLayerLoRAHost member it fills.
enum Site { kWqA, kWqB, kWkv, kWoB, kShW1, kShW3, kShW2, kSiteCount };

// The name the export writes each site under (in preference order), matching the trainer / PEFT layouts.
const char* const kSitePatterns[kSiteCount][3] = {
    {"attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"},
    {"attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"},
    {"attn.linears.wkv", "attn.wkv", "self_attn.wkv"},
    {"attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"},
    {"ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1"},
    {"ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3"},
    {"ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2"},
};

bool end_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

const std::string* find_suffix(const TensorMap& keys, const std::string& pat, bool is_a) {
    static const std::string kASufLo = ".lora_a";
    static const std::string kASufPft = ".lora_A.weight";
    static const std::string kBSufLo = ".lora_b";
    static const std::string kBSufPft = ".lora_B.weight";
    const std::string s_lo = pat + (is_a ? kASufLo : kBSufLo);
    const std::string s_pft = pat + (is_a ? kASufPft : kBSufPft);
    for (const auto& [name, t] : keys) {
        (void) t;
        if (end_with(name, s_lo) || end_with(name, s_pft)) return &name;
    }
    return nullptr;
}

// Reads one pattern's A/B pair into `dst` in trainer layout ([in, rank] and [rank, out]); a `.lora_A.weight` layout
// is transposed on the host.  False on a shape mismatch; a missing pair leaves `present` false (absent is normal).
bool read_pair(const TensorMap& tensors, const std::string& pat, DsLoRAPairHost& dst, std::string& err) {
    const std::string* ka = find_suffix(tensors, pat, true);
    const std::string* kb = find_suffix(tensors, pat, false);
    if (!ka || !kb) return true;
    const HostTensor& ta = tensors.at(*ka);
    const HostTensor& tb = tensors.at(*kb);
    const bool peft = end_with(*ka, ".lora_A.weight");
    if (ta.shape.size() != 2 || tb.shape.size() != 2) {
        err = "loop_adapter: LoRA '" + pat + "' is not 2D";
        return false;
    }
    int in_dim, rank, out_dim;
    if (peft) {   // lora_A [r, in], lora_B [out, r]: transpose to [in, r] and [r, out]
        rank = (int) ta.shape[0];
        in_dim = (int) ta.shape[1];
        out_dim = (int) tb.shape[0];
        if ((int) tb.shape[1] != rank) {
            err = "loop_adapter: LoRA '" + pat + "' rank mismatch (PEFT layout)";
            return false;
        }
        dst.a.assign((size_t) in_dim * rank, 0.0f);
        for (int r = 0; r < rank; ++r)
            for (int i = 0; i < in_dim; ++i) dst.a[(size_t) i * rank + r] = ta.data[(size_t) r * in_dim + i];
        dst.b.assign((size_t) rank * out_dim, 0.0f);
        for (int r = 0; r < rank; ++r)
            for (int o = 0; o < out_dim; ++o) dst.b[(size_t) r * out_dim + o] = tb.data[(size_t) o * rank + r];
    } else {   // trainer layout: lora_a [in, r], lora_b [r, out]
        in_dim = (int) ta.shape[0];
        rank = (int) ta.shape[1];
        out_dim = (int) tb.shape[1];
        if ((int) tb.shape[0] != rank) {
            err = "loop_adapter: LoRA '" + pat + "' rank mismatch (trainer layout)";
            return false;
        }
        dst.a = ta.data;
        dst.b = tb.data;
    }
    if (rank <= 0 || in_dim <= 0 || out_dim <= 0) {
        err = "loop_adapter: LoRA '" + pat + "' has a zero dimension";
        return false;
    }
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    dst.present = true;
    return true;
}

bool extract_layer_lora(const TensorMap& tensors, int layer_id, const std::string& part_dir, int n_groups,
                        const std::vector<std::string>& expected_targets, DsLayerLoRAHost& ll, std::string& err) {
    const std::string prefixes[3] = {"blocks." + std::to_string(layer_id) + ".",
                                     "layers." + std::to_string(layer_id) + ".",
                                     "model.layers." + std::to_string(layer_id) + "."};
    TensorMap layer_keys;
    for (const auto& [name, t] : tensors) {
        bool hit = false;
        for (const std::string& p : prefixes) if (name.compare(0, p.size(), p) == 0) { hit = true; break; }
        if (hit) layer_keys.emplace(name, t);
    }
    if (layer_keys.empty()) {
        err = "loop_adapter: no LoRA tensors for layer " + std::to_string(layer_id) + " in " + part_dir;
        return false;
    }

    DsLoRAPairHost* pairs[kSiteCount] = {&ll.wq_a, &ll.wq_b, &ll.wkv, &ll.wo_b, &ll.sh_w1, &ll.sh_w3, &ll.sh_w2};
    for (int s = 0; s < kSiteCount; ++s) {
        for (int p = 0; p < 3; ++p) {
            if (read_pair(layer_keys, kSitePatterns[s][p], *pairs[s], err)) {
                if (pairs[s]->present) break;   // found under this name; try the next alternative only if absent
            } else {
                return false;
            }
        }
    }

    // The grouped wo_a: g0 present means all groups must be present and stack into [G, in, r] / [G, r, out].
    {
        DsLoRAPairHost g;
        bool found = false;
        const char* const g0pat[3] = {"attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"};
        for (int p = 0; p < 3; ++p) {
            if (read_pair(layer_keys, g0pat[p], g, err)) {
                if (g.present) { found = true; break; }
            } else {
                return false;
            }
        }
        if (found) {
            ll.wo_a.rank = g.rank;
            ll.wo_a.group_in = g.in_dim;
            ll.wo_a.group_out = g.out_dim;
            ll.wo_a.n_groups = n_groups;
            ll.wo_a.a = g.a; ll.wo_a.a.resize((size_t) n_groups * g.in_dim * g.rank);
            ll.wo_a.b = g.b; ll.wo_a.b.resize((size_t) n_groups * g.rank * g.out_dim);
            for (int gg = 1; gg < n_groups; ++gg) {
                const std::string pats[3] = {"attn.linears.wo_a.g" + std::to_string(gg),
                                             "attn.wo_a.g" + std::to_string(gg),
                                             "attn.wo_a_" + std::to_string(gg)};
                DsLoRAPairHost gp;
                bool ok = false;
                for (int p = 0; p < 3; ++p) {
                    if (read_pair(layer_keys, pats[p], gp, err)) {
                        if (gp.present) { ok = true; break; }
                    } else {
                        return false;
                    }
                }
                if (!ok) {
                    err = "loop_adapter: missing wo_a group " + std::to_string(gg) + " for layer " +
                          std::to_string(layer_id) + " in " + part_dir;
                    return false;
                }
                if (gp.rank != g.rank || gp.in_dim != g.in_dim || gp.out_dim != g.out_dim) {
                    err = "loop_adapter: wo_a group " + std::to_string(gg) + " shape mismatch for layer " +
                          std::to_string(layer_id);
                    return false;
                }
                std::copy(gp.a.begin(), gp.a.end(),
                          ll.wo_a.a.begin() + (size_t) gg * g.in_dim * g.rank);
                std::copy(gp.b.begin(), gp.b.end(),
                          ll.wo_a.b.begin() + (size_t) gg * g.rank * g.out_dim);
            }
            ll.wo_a.present = true;
        }
    }

    // Strict validation: every expected target must be present, and no unknown target is accepted.
    for (const std::string& tgt : expected_targets) {
        const DsLoRAPairHost* p = nullptr;
        bool check_group = false;
        if (tgt == "wq_a") p = &ll.wq_a;
        else if (tgt == "wq_b") p = &ll.wq_b;
        else if (tgt == "wkv") p = &ll.wkv;
        else if (tgt == "wo_b") p = &ll.wo_b;
        else if (tgt == "shexp_w1" || tgt == "w1") p = &ll.sh_w1;
        else if (tgt == "shexp_w3" || tgt == "w3") p = &ll.sh_w3;
        else if (tgt == "shexp_w2" || tgt == "w2") p = &ll.sh_w2;
        else if (tgt == "wo_a") check_group = true;
        else { err = "loop_adapter: unsupported LoRA target '" + tgt + "' in " + part_dir; return false; }
        const bool present = check_group ? ll.wo_a.present : (p && p->present);
        if (!present) {
            err = "loop_adapter: expected LoRA target '" + tgt + "' missing for layer " + std::to_string(layer_id) +
                  " in " + part_dir;
            return false;
        }
    }
    return true;
}

bool load_adapter_part(const std::string& dir, const char* part, int lo, int hi, int expected_n_layers,
                       std::map<int, DsLayerLoRAHost>& out, std::string& err) {
    const std::string part_dir = dir + "/" + part;
    bool ok = false;
    const std::string cfg_text = read_text_file(part_dir + "/adapter_config.json", ok);
    if (!ok) return true;   // an absent part is normal (a bundle may carry only the core, or only the coda)
    JsonVal cfg;
    if (!parse_json(cfg_text, cfg) || cfg.type != JsonVal::kObj) {
        err = "loop_adapter: cannot parse " + part_dir + "/adapter_config.json";
        return false;
    }
    TensorMap tensors;
    if (!load_safetensors_cpu(part_dir + "/adapter.safetensors", tensors, err)) return false;

    const JsonVal* v_layers = cfg.find("adapter_layers");
    if (!v_layers || v_layers->type != JsonVal::kArr) {
        err = "loop_adapter: " + part_dir + "/adapter_config.json has no adapter_layers";
        return false;
    }
    int n_groups = 8;
    if (const JsonVal* g = cfg.find("wo_a_groups")) {
        if (g->type != JsonVal::kNum) {
            err = "loop_adapter: " + part_dir + " wo_a_groups is not a number";
            return false;
        }
        n_groups = (int) g->num;
        if (n_groups < 1 || n_groups > 256) {
            err = "loop_adapter: " + part_dir + " wo_a_groups " + std::to_string(n_groups) + " out of range [1,256]";
            return false;
        }
    }
    std::vector<std::string> targets;
    if (const JsonVal* t = cfg.find("targets"); t && t->type == JsonVal::kArr) {
        for (const JsonVal& e : t->arr) if (e.type == JsonVal::kStr) targets.push_back(e.str);
    } else {
        targets = {"wq_a", "wo_b"};
    }

    for (const JsonVal& lv : v_layers->arr) {
        if (lv.type != JsonVal::kNum || !std::isfinite(lv.num) || lv.num < 0.0 || lv.num > (double) (1 << 20)) {
            err = "loop_adapter: " + part_dir + " has invalid adapter_layers entry";
            return false;
        }
        const int layer_id = (int) lv.num;
        if (layer_id < lo || layer_id >= hi) {
            err = "loop_adapter: " + std::string(part) + " layer " + std::to_string(layer_id) +
                  " outside [" + std::to_string(lo) + ", " + std::to_string(hi) + ")";
            return false;
        }
        if (expected_n_layers > 0 && layer_id >= expected_n_layers) {
            err = "loop_adapter: " + std::string(part) + " layer " + std::to_string(layer_id) +
                  " past the model's " + std::to_string(expected_n_layers) + " layers";
            return false;
        }
        DsLayerLoRAHost ll;
        if (!extract_layer_lora(tensors, layer_id, part_dir, n_groups, targets, ll, err)) return false;
        out.emplace(layer_id, std::move(ll));
    }
    return true;
}

}  // namespace

bool ds41_loop_parse_host(const std::string& path_in, int expected_n_layers, DsLoopBundleHost& out, std::string& err) {
    std::string dir = path_in;
    while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
    if (end_with(dir, "/loop.json") || end_with(dir, "\\loop.json")) dir.resize(dir.size() - 10);
    bool ok = false;
    const std::string meta_text = read_text_file(dir + "/loop.json", ok);
    if (!ok) {
        err = "loop_adapter: no loop.json in " + dir + " (a sushi-dsv41-loop-v1 export directory)";
        return false;
    }
    JsonVal meta;
    if (!parse_json(meta_text, meta) || meta.type != JsonVal::kObj) {
        err = "loop_adapter: cannot parse " + dir + "/loop.json";
        return false;
    }
    const JsonVal* v_core = meta.find("core");
    if (!v_core || v_core->type != JsonVal::kArr || v_core->arr.size() != 2 ||
        v_core->arr[0].type != JsonVal::kNum || v_core->arr[1].type != JsonVal::kNum ||
        !std::isfinite(v_core->arr[0].num) || !std::isfinite(v_core->arr[1].num)) {
        err = "loop_adapter: loop.json has no valid core [start, end]";
        return false;
    }
    out.core_start = (int) v_core->arr[0].num;
    out.core_end = (int) v_core->arr[1].num;
    int passes = 1;
    if (const JsonVal* v = meta.find("passes"); v && v->type == JsonVal::kNum && std::isfinite(v->num)) passes = (int) v->num;
    out.passes = passes;
    if (const JsonVal* v = meta.find("hidden"); v && v->type == JsonVal::kNum && std::isfinite(v->num)) out.hidden = (int) v->num;
    if (const JsonVal* v = meta.find("hc_mult"); v && v->type == JsonVal::kNum && std::isfinite(v->num)) out.hc_mult = (int) v->num;
    if (const JsonVal* v = meta.find("entry_rank"); v && v->type == JsonVal::kNum && std::isfinite(v->num)) out.entry_rank = (int) v->num;
    if (const JsonVal* v = meta.find("lora_rank"); v && v->type == JsonVal::kNum && std::isfinite(v->num)) out.lora_rank = (int) v->num;
    if (const JsonVal* v = meta.find("lora_scale"); v && v->type == JsonVal::kNum) out.lora_scale = (float) v->num;
    if (const JsonVal* v = meta.find("control")) out.control = v->type == JsonVal::kBool ? v->b : v->num != 0.0;

    if (out.core_start < 0 || out.core_end <= out.core_start) {
        err = "loop_adapter: invalid core [" + std::to_string(out.core_start) + ", " + std::to_string(out.core_end) + "]";
        return false;
    }
    if (out.passes < 2 || out.passes > 16) {
        err = "loop_adapter: loop.json passes " + std::to_string(out.passes) +
              " (a loop bundle trains 2..16)";
        return false;
    }
    if (out.hidden <= 0 || out.hc_mult <= 0) {
        err = "loop_adapter: loop.json hidden / hc_mult not set";
        return false;
    }
    if (!std::isfinite(out.lora_scale) || out.lora_scale < 0.0f) {
        err = "loop_adapter: loop.json lora_scale must be finite and >= 0";
        return false;
    }
    if (expected_n_layers > 0 && out.core_end > expected_n_layers) {
        err = "loop_adapter: core_end " + std::to_string(out.core_end) + " past the model's " +
              std::to_string(expected_n_layers) + " layers";
        return false;
    }

    TensorMap et;
    if (!load_safetensors_cpu(dir + "/entry.safetensors", et, err)) return false;
    const int64_t D = out.hidden;
    for (int q = 1; q < out.passes; ++q) {
        const std::string p = "entry.p" + std::to_string(q) + ".";
        const HostTensor* gs = nullptr;
        const HostTensor* gm = nullptr;
        const HostTensor* a = nullptr;
        const HostTensor* b = nullptr;
        auto take = [&](const std::string& key, const HostTensor*& dst) -> bool {
            auto it = et.find(p + key);
            if (it == et.end()) { err = "loop_adapter: entry.safetensors missing " + p + key; return false; }
            dst = &it->second;
            return true;
        };
        if (!take("gs", gs) || !take("gm", gm) || !take("a", a) || !take("b", b)) return false;
        if (gs->shape.size() != 2 || (int64_t) gs->shape[0] != out.hc_mult || (int64_t) gs->shape[1] != D) {
            err = "loop_adapter: entry.p" + std::to_string(q) + " gs shape mismatch (expected [" +
                  std::to_string(out.hc_mult) + ", " + std::to_string(D) + "])";
            return false;
        }
        if (gm->shape.size() != 2 || (int64_t) gm->shape[0] != out.hc_mult || (int64_t) gm->shape[1] != D) {
            err = "loop_adapter: entry.p" + std::to_string(q) + " gm shape mismatch (expected [" +
                  std::to_string(out.hc_mult) + ", " + std::to_string(D) + "])";
            return false;
        }
        if (a->shape.size() != 2 || (int64_t) a->shape[0] != 2 * D ||
            (out.entry_rank > 0 && (int64_t) a->shape[1] != out.entry_rank)) {
            err = "loop_adapter: entry.p" + std::to_string(q) + " a shape mismatch (expected [2*" +
                  std::to_string(D) + ", rank])";
            return false;
        }
        const int rank = (int) a->shape[1];
        if (rank <= 0) {
            err = "loop_adapter: entry.p" + std::to_string(q) + " a has a non-positive rank";
            return false;
        }
        if (b->shape.size() != 2 || (int64_t) b->shape[0] != rank || (int64_t) b->shape[1] != D) {
            err = "loop_adapter: entry.p" + std::to_string(q) + " b shape mismatch (expected [" +
                  std::to_string(rank) + ", " + std::to_string(D) + "])";
            return false;
        }
        DsEntryHost e;
        e.gs = gs->data;
        e.gm = gm->data;
        e.a = a->data;
        e.b = b->data;
        e.rank = rank;
        e.is_zero = all_zero(gs->data) && all_zero(gm->data);
        out.entries.emplace(q, std::move(e));
        if (out.entry_rank == 0) out.entry_rank = rank;
        if (out.lora_rank == 0) { /* filled from the core LoRAs below */ }
    }

    if (!load_adapter_part(dir, "core", out.core_start, out.core_end, expected_n_layers, out.core_lora, err))
        return false;
    const int coda_hi = expected_n_layers > 0 ? expected_n_layers : out.core_end + kMaxCodaSpan;
    if (!load_adapter_part(dir, "coda", out.core_end, coda_hi, expected_n_layers, out.coda_lora, err)) return false;

    // `lora_rank` is what the caller sizes its shared LoRA scratch from (see DsLoopAdapter::lora_rank); every site is
    // then driven with its own pair rank.  A bundle whose loop.json understates a rank that the tensors actually carry
    // would under-size that scratch and let ds41_lora_add write past it, so treat the declared value as a lower bound
    // and raise it to the largest rank actually present across every core / coda layer and site.
    for (const auto* part : {&out.core_lora, &out.coda_lora}) {
        for (const auto& [L, ll] : *part) {
            const DsLoRAPairHost* pairs[] = {&ll.wq_a, &ll.wq_b, &ll.wkv, &ll.wo_b, &ll.sh_w1, &ll.sh_w3, &ll.sh_w2};
            for (const DsLoRAPairHost* p : pairs)
                if (p->present) out.lora_rank = std::max(out.lora_rank, p->rank);
            if (ll.wo_a.present) out.lora_rank = std::max(out.lora_rank, ll.wo_a.rank);
        }
    }
    return true;
}

}  // namespace basalt::models::deepseek41
