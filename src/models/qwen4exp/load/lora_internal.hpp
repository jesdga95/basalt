// src/models/qwen4exp/load/lora_internal.hpp - the parts of --lora that are arithmetic and order, with no card in
// sight: the safetensors reader (with its metadata OWNED by the caller), PEFT's checkpoint key naming, the module
// rules, the GDN stored-order map and the merge itself. lora.cpp is the device I/O around them; the tests under
// tests/models/qwen4exp are the other half of this boundary - they include this header directly and never touch a GPU.
//
// The conventions reproduced here are the converter's (tools/convert i8_quantize and model_sections gdn_index); see
// lora.cpp for which and why. Two invariants hold throughout: parse_safetensors hands back an owned value, never a
// pointer into its own frame; checkpoint keys arrive wrapped as base_model.model.<path>.lora_A.weight and are
// unwrapped before the module rules see them.
#pragma once

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp {
namespace lora_internal {

using basalt::core::Json;

// ---- the safetensors file: an 8-byte little-endian header length, a JSON header, then the tensors' bytes

struct Entry {
    std::string dtype;
    std::vector<int64_t> shape;
    int64_t begin = 0, end = 0;   // within the data section
};

inline bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::error_code ec;
    if (!f || !std::filesystem::is_regular_file(path, ec)) {   // some standard libraries open a directory
        err = "cannot open '" + path + "'";
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 8) {
        err = "'" + path + "' is too small to be a safetensors file";
        return false;
    }
    out.resize((size_t) sz);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "cannot read '" + path + "'";
        return false;
    }
    return true;
}

// The metadata comes back as an owned value: callers read rank and alpha only after this function returns, so
// nothing may point into its frame. `metadata` is reset here - a file without __metadata__ leaves it Null, which
// meta_number reads as "no such key".
inline bool parse_safetensors(const std::vector<uint8_t>& buf, std::map<std::string, Entry>& entries, uint64_t& data_base,
                              Json& metadata, std::string& err) {
    if (buf.size() < 8) {
        err = "the file is too small to be a safetensors file";
        return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, buf.data(), 8);
    // buf.size() >= 8 is established above, so this subtraction cannot underflow; adding instead would wrap for a
    // length near UINT64_MAX and hand parse_json an out-of-bounds end pointer.
    if (hdr_len == 0 || hdr_len > buf.size() - 8) {
        err = "invalid safetensors header length";
        return false;
    }
    Json hdr;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(buf.data() + 8), (size_t) hdr_len, hdr, err)) {
        err = "safetensors JSON header: " + err;
        return false;
    }
    if (!hdr.is_object()) {
        err = "safetensors header is not an object";
        return false;
    }
    data_base = 8 + hdr_len;
    const uint64_t data_bytes = buf.size() - data_base;
    metadata = Json{};
    for (const auto& kv : hdr.members) {
        const std::string& name = kv.first;
        const Json& val = kv.second;
        if (name == "__metadata__") {
            if (val.is_object()) metadata = val;   // owned: a copy, not a view into hdr
            continue;
        }
        if (!val.is_object()) {
            err = "safetensors entry '" + name + "' is not an object";
            return false;
        }
        const Json* dt = val.get("dtype");
        const Json* sh = val.get("shape");
        const Json* off = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->items.size() != 2) {
            err = "safetensors entry '" + name + "' is missing dtype/shape/data_offsets";
            return false;
        }
        Entry e;
        e.dtype = dt->s;
        for (const Json& s : sh->items) {
            if (!s.is_number()) {
                err = "safetensors entry '" + name + "' has a non-integer shape";
                return false;
            }
            e.shape.push_back(s.i64());
        }
        int64_t b[2] = {0, 0};
        for (int i = 0; i < 2; ++i) {
            const Json& o = off->items[i];
            if (!o.is_number()) {
                err = "safetensors entry '" + name + "' has non-integer data_offsets";
                return false;
            }
            b[i] = o.i64();
        }
        if (b[0] < 0 || b[1] < b[0] || (uint64_t) b[1] > data_bytes) {
            err = "safetensors entry '" + name + "' has out-of-range data_offsets";
            return false;
        }
        e.begin = b[0];
        e.end = b[1];
        entries.emplace(name, std::move(e));
    }
    if (entries.empty()) {
        err = "the safetensors file holds no tensors";
        return false;
    }
    return true;
}

// rank/alpha as the file states them: a number, or a string holding one (PEFT writes strings)
inline bool meta_number(const Json* md, const char* key, int64_t& out) {
    if (md == nullptr) return false;
    const Json* v = md->get(key);
    if (v == nullptr) return false;
    if (v->is_number()) {
        out = v->i64();
        return out > 0;
    }
    if (v->is_string()) {
        errno = 0;
        char* endp = nullptr;
        const long long n = std::strtoll(v->s.c_str(), &endp, 10);
        if (errno != 0 || endp == v->s.c_str() || *endp != '\0' || n <= 0) return false;
        out = n;
        return true;
    }
    return false;
}

// The same statement shape for a value that may be fractional: alpha scales the delta continuously (rank stays whole,
// being a matrix dimension), so lora_alpha is kept as written instead of truncated. Accepts an Int, a Float or a
// string holding either; requires positive and finite.
inline bool json_to_double(const Json* v, double& out) {
    if (v == nullptr) return false;
    if (v->type == Json::Type::Int) {
        out = (double) v->i64();
    } else if (v->type == Json::Type::Float) {
        out = v->f;
    } else if (v->is_string()) {
        errno = 0;
        char* endp = nullptr;
        const double d = std::strtod(v->s.c_str(), &endp);
        if (errno != 0 || endp == v->s.c_str() || *endp != '\0') return false;
        out = d;
    } else {
        return false;
    }
    return std::isfinite(out) && out > 0;
}

inline bool meta_positive(const Json* md, const char* key, double& out) {
    if (md == nullptr) return false;
    return json_to_double(md->get(key), out);
}

// ---- the adapter's own config, beside the file: what PEFT actually saves rank and alpha in. save_pretrained writes
// adapter_config.json next to adapter_model.safetensors with "r" and "lora_alpha", and its safetensors header only
// ever says {"format": "pt"} (peft v0.17.1, peft_model.py's save_pretrained). --lora takes the file alone, so the
// config is consulted when the header lacks a usable pair; a missing config is not an error by itself - the caller
// reports what it could not find. rslora and DoRA scale or extend the delta beyond B @ A * alpha / rank, non-empty
// alpha_pattern/rank_pattern give modules their own ranks and scales: v1 merges one whole-number rank and one global
// scale, so all of these are refused by name rather than silently mis-applied.
struct AdapterConfig {
    bool found = false;
    int64_t rank = 0;
    double alpha = 0;   // kept as written: lora_alpha may be fractional
    bool rslora = false, dora = false;
    bool alpha_pattern = false, rank_pattern = false;   // per-module patterns the config declares and v1 cannot apply
};

inline bool read_adapter_config(const std::string& safetensors_path, AdapterConfig& cfg, std::string& err) {
    const size_t slash = safetensors_path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? std::string() : safetensors_path.substr(0, slash + 1);
    const std::string path = dir + "adapter_config.json";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::error_code ec;
    if (!f || !std::filesystem::is_regular_file(path, ec)) {
        // Absence is not an error: resolve's own message covers that case. But a config that EXISTS and cannot be
        // opened (permissions, I/O fault, a directory at the path) leaves the adapter's mode unknowable, so it must
        // read as unreadable rather than absent - otherwise rslora/DoRA/pattern checks would silently pass over it.
        if (std::filesystem::exists(path, ec) || ec) err = "cannot open '" + path + "'";
        return false;   // genuinely absent: the error stays empty
    }
    const std::streamoff sz = f.tellg();
    std::vector<uint8_t> buf((size_t) sz);
    f.seekg(0);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err = "cannot read '" + path + "'";
        return false;
    }
    Json j;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(buf.data()), (size_t) sz, j, err)) {
        err = "adapter_config.json: " + err;
        return false;
    }
    if (!j.is_object()) {
        err = "adapter_config.json is not an object";
        return false;
    }
    cfg.found = true;
    const Json* r = j.get("r");
    if (r != nullptr && r->is_number()) cfg.rank = r->i64();
    const Json* ap = j.get("alpha_pattern");
    if (ap != nullptr && ap->type == Json::Type::Object && !ap->members.empty()) cfg.alpha_pattern = true;
    const Json* rp = j.get("rank_pattern");
    if (rp != nullptr && rp->type == Json::Type::Object && !rp->members.empty()) cfg.rank_pattern = true;
    const Json* rs = j.get("use_rslora");
    if (rs != nullptr && rs->type == Json::Type::Bool && rs->b) cfg.rslora = true;
    const Json* d = j.get("use_dora");
    if (d != nullptr && d->type == Json::Type::Bool && d->b) cfg.dora = true;
    const Json* a = j.get("lora_alpha");
    double ad = 0;
    if (a != nullptr && json_to_double(a, ad)) cfg.alpha = ad;   // fractional alphas survive the whole-number cut
    return true;
}

// ---- the storage orders

enum class Perm { None, Rows, Cols };

// rank/alpha for a merge, from the file's own statements: PEFT-style safetensors metadata first ("rank"/"alpha",
// numbers or strings; alpha keeps any fractional value), then - because save_pretrained keeps them only in the sibling
// adapter_config.json, its header saying just {"format": "pt"} - that config beside the file. The config is read
// either way and decides the adapter's shape before values: rslora and DoRA scale or extend the delta beyond B @ A * alpha / rank,
// non-empty alpha_pattern/rank_pattern give modules their own ranks and scales, and v1 merges one whole-number rank
// and one global scale - all three are refused by name even when the header states usable numbers. False with err.
inline bool resolve_rank_alpha(const std::string& safetensors_path, const Json& metadata, int64_t& rank, double& alpha,
                               std::string& err) {
    AdapterConfig cfg;
    std::string cerr;
    const bool have_cfg = read_adapter_config(safetensors_path, cfg, cerr);   // absent: false with an empty cerr
    if (have_cfg && (cfg.rslora || cfg.dora)) {
        err = safetensors_path + ": its adapter scales the delta with " + (cfg.rslora ? "rslora" : "DoRA") +
              "; v1 merges B @ A * alpha / rank only";
        return false;
    }
    if (have_cfg && (cfg.alpha_pattern || cfg.rank_pattern)) {
        err = safetensors_path + ": its adapter sets " + (cfg.alpha_pattern ? "alpha_pattern" : "rank_pattern") +
              "; v1 merges one rank and one global scale for every module, so per-module patterns are refused";
        return false;
    }
    if (!have_cfg && !cerr.empty()) {   // present but unreadable: its shape cannot be ruled out either way
        err = safetensors_path + ": " + cerr;
        return false;
    }
    if (meta_number(&metadata, "rank", rank) && meta_positive(&metadata, "alpha", alpha))
        return true;   // values come from the file itself first
    if (have_cfg && cfg.rank > 0 && cfg.alpha > 0) {
        rank = cfg.rank;
        alpha = cfg.alpha;
        return true;
    }
    err = "its metadata lacks a usable rank/alpha (PEFT writes both into the safetensors header, or keeps them in "
          "an adapter_config.json beside the file); --lora needs them";
    return false;
}

// ---- what a successful merge consumed. apply_lora records the hash of exactly the bytes it read from the adapter
// file together with the effective rank and alpha; the disk conversation identity is built from this snapshot, so it
// names the weights that were merged rather than whatever sits at the path when identity is queried later.
struct AppliedAdapter {
    uint64_t hash = 0;
    int64_t rank = 0;
    double alpha = 0;   // the effective value, fractional ones included
};

inline std::optional<AppliedAdapter>& applied_adapter() {
    static std::optional<AppliedAdapter> slot;
    return slot;
}

// Deterministic text for a number in identity words: integers print without a decimal point, fractions round-trip.
inline std::string num_to_words(double d) {
    char b[40];
    std::snprintf(b, sizeof b, "%.17g", d);
    return b;
}

// The words a snapshot contributes to the conversation store's identity text. Same bytes under different rank or
// alpha yield different words, so effective configurations cannot share an identity.
inline std::string applied_adapter_words(const AppliedAdapter& a) {
    return "lora " + std::to_string(a.hash) + " rank " + std::to_string(a.rank) + " alpha " + num_to_words(a.alpha);
}

// model_sections.py gdn_block_source / gdn_index for one position: the checkpoint row or column a GGUF position
// above `first` holds.  Identity below `first`.
inline int64_t gdn_src(int64_t pos, int64_t first, int64_t v_heads, int64_t k_heads, int64_t head) {
    if (pos < first) return pos;
    const int64_t b = (pos - first) / head;
    const int64_t lane = (pos - first) % head;
    const int64_t src_head = (b % k_heads) * (v_heads / k_heads) + b / k_heads;
    return first + src_head * head + lane;
}

// ---- the modules v1 merges: the checkpoint name -> the pack's canonical tensor, its stored order and its pattern.
// A file naming anything else is refused by that name - a silently skipped module would be a subtly wrong model,
// not a smaller one.
struct ModuleRule {
    const char* suffix;
    const char* pat;   // the canonical name's printf pattern, %lld for the layer
    Perm perm;
    bool gdn_first;    // Rows tensors whose `first` is 2*k*d (the q and k channels) rather than 0
};

inline constexpr ModuleRule kRules[] = {
    {"linear_attn.in_proj_qkv", "blk.%lld.attn_qkv.weight", Perm::Rows, true},
    {"linear_attn.in_proj_z", "blk.%lld.attn_gate.weight", Perm::Rows, false},
    {"linear_attn.out_proj", "blk.%lld.ssm_out.weight", Perm::Cols, false},
    {"self_attn.q_proj", "blk.%lld.attn_q.weight", Perm::None, false},
    {"self_attn.k_proj", "blk.%lld.attn_k.weight", Perm::None, false},
    {"self_attn.v_proj", "blk.%lld.attn_v.weight", Perm::None, false},
    {"self_attn.o_proj", "blk.%lld.attn_output.weight", Perm::None, false},
    {"mlp.shared_expert.gate_proj", "blk.%lld.ffn_gate_shexp.weight", Perm::None, false},
    {"mlp.shared_expert.up_proj", "blk.%lld.ffn_up_shexp.weight", Perm::None, false},
    {"mlp.shared_expert.down_proj", "blk.%lld.ffn_down_shexp.weight", Perm::None, false},
};

inline std::string canonical_name(const ModuleRule& rule, int64_t layer) {
    char buf[96];
    std::snprintf(buf, sizeof buf, rule.pat, (long long) layer);
    return buf;
}

// ---- PEFT checkpoint key naming. save_pretrained stores each adapter tensor as
// base_model.model.<path>.lora_A.weight / .lora_B.weight: the LoraModel/PeftModel wrapper prefix and the
// nn.Parameter's ".weight" attribute (peft v0.17.1 docs/source/developer_guides/checkpoint.md). unwrap removes
// exactly those two decorations - the suffix first, then the prefix - and nothing else, so files written without
// either wrapper still match as before. `bare` is the key with both removed; callers judge
// A/B-ness on it and report errors under the ORIGINAL name.
inline void peft_unwrap(const std::string& key, std::string& bare) {
    bare = key;
    static constexpr char kSuffix[] = ".weight";
    if (bare.size() >= sizeof(kSuffix) - 1 && std::equal(bare.end() - (sizeof(kSuffix) - 1), bare.end(), kSuffix))
        bare.erase(bare.size() - (sizeof(kSuffix) - 1));
    static constexpr char kWrap[] = "base_model.model.";
    if (bare.size() >= sizeof(kWrap) - 1 && std::equal(bare.begin(), bare.begin() + (sizeof(kWrap) - 1), kWrap))
        bare.erase(0, sizeof(kWrap) - 1);
}

// One mappable tensor pair: the rule it matched, its layer, the pack's canonical name and the file's two keys.
struct LoraPair {
    const ModuleRule* rule = nullptr;
    int64_t layer = 0;
    std::string canonical;
    std::string a_key, b_key;
};

// Collect the file's A/B pairs by canonical name. Every entry must be one: anything that is not a mappable
// lora_A/lora_B tensor - a bias vector, a modules_to_save copy, a DoRA magnitude - is refused by name instead of
// skipped, so a file holding extra pieces can never start quietly merged in part. Keys are unwrapped first
// (peft_unwrap); every message names the key as the file wrote it.
inline bool collect_pairs(const std::map<std::string, Entry>& entries, int64_t n_layers,
                          std::map<std::string, LoraPair>& pairs, std::string& err) {
    const std::string prefix = "model.layers.";
    for (const auto& kv : entries) {
        const std::string& key = kv.first;
        std::string bare;
        peft_unwrap(key, bare);
        const bool is_a = bare.size() >= 7 && std::equal(bare.end() - 7, bare.end(), ".lora_A");
        const bool is_b = !is_a && bare.size() >= 7 && std::equal(bare.end() - 7, bare.end(), ".lora_B");
        if (!is_a && !is_b) {
            err = key + ": is not a lora_A/lora_B tensor; --lora merges whole adapters only (v1 does not merge "
                  "modules_to_save weights, bias vectors or DoRA magnitude vectors)";
            return false;
        }
        const std::string base = bare.substr(0, bare.size() - 7);
        if (base.compare(0, prefix.size(), prefix) != 0) {
            err = key + ": not a model.layers.<n>.<module>.lora_A/B tensor";
            return false;
        }
        // The layer number accumulates from zero: no digits is "p still at the prefix", not a sentinel value that
        // the accumulation would then corrupt (-1 * 10 + 0 = -10 for layer 0).  A huge number stops growing past
        // the model's size and the dot check below refuses it.
        size_t p = prefix.size();
        int64_t layer = 0;
        while (p < base.size() && base[p] >= '0' && base[p] <= '9') {
            if (layer > n_layers) break;
            layer = layer * 10 + (base[p++] - '0');
        }
        if (p == prefix.size() || p >= base.size() || base[p] != '.' || layer >= n_layers) {
            err = key + ": not a model.layers.<n>.<module> tensor of this " + std::to_string(n_layers) + "-layer model";
            return false;
        }
        const std::string module = base.substr(p + 1);
        const ModuleRule* rule = nullptr;
        for (const ModuleRule& r : kRules) {
            if (module == r.suffix) {
                rule = &r;
                break;
            }
        }
        if (rule == nullptr) {
            err = key + ": module '" + module + "' is not a merge target in v1 (attention and shared-expert "
                  "projections only)";
            return false;
        }
        const std::string canon = canonical_name(*rule, layer);
        LoraPair& pr = pairs[canon];
        pr.rule = rule;
        pr.layer = layer;
        pr.canonical = canon;   // the map key alone is not enough: the merge looks tensors up by this field
        if (is_a) {
            if (!pr.a_key.empty()) {
                err = key + ": two lora_A tensors map to the same '" + pr.canonical + "'";
                return false;
            }
            pr.a_key = key;
        } else {
            if (!pr.b_key.empty()) {
                err = key + ": two lora_B tensors map to the same '" + pr.canonical + "'";
                return false;
            }
            pr.b_key = key;
        }
    }
    if (pairs.empty()) {
        err = "holds no mappable LoRA tensors";
        return false;
    }
    for (const auto& kv : pairs) {
        const LoraPair& pr = kv.second;
        if (pr.a_key.empty() || pr.b_key.empty()) {
            err = pr.canonical + ": the file has " + (pr.a_key.empty() ? "lora_B but no lora_A" : "lora_A but no lora_B");
            return false;
        }
    }
    return true;
}

// The converter refuses non-finite checkpoint weights before storing them: a NaN would decode to code -127 through
// the fmaxf chain and an Inf would make its row's scale Inf, so both are checked on the decoded matrices before any
// delta lands.
inline bool finite_ok(const std::string& canon, const float* v, size_t n, std::string& err) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) {
            err = canon + ": holds a non-finite weight at index " + std::to_string(i) +
                  "; v1 refuses NaN and Inf, as the converter does";
            return false;
        }
    }
    return true;
}

// Validate the adapter file without a device, before the model loads: read it, parse its header, resolve rank/alpha,
// collect the pairs and check their dtype, so a wrong path, an unsupported mode or pattern, a non-adapter tensor or
// a wrong dtype is refused while aborting is still cheap. The deferred merge repeats every check on the bytes it
// actually consumes; nothing here touches weights.
inline bool validate_adapter_file(const std::string& path, int64_t n_layers, std::string& err) {
    std::vector<uint8_t> buf;
    if (!read_file(path, buf, err)) return false;
    std::map<std::string, Entry> entries;
    uint64_t data_base = 0;
    basalt::core::Json metadata;   // owned: the parse copies what it finds
    if (!parse_safetensors(buf, entries, data_base, metadata, err)) {
        err = path + ": " + err;
        return false;
    }
    int64_t rank = 0;
    double alpha = 0;
    if (!resolve_rank_alpha(path, metadata, rank, alpha, err)) return false;
    std::map<std::string, LoraPair> pairs;
    if (!collect_pairs(entries, n_layers, pairs, err)) return false;
    for (const auto& kv : pairs) {
        const Entry& ae = entries.at(kv.second.a_key);
        const Entry& be = entries.at(kv.second.b_key);
        if (ae.dtype != "BF16" || be.dtype != "BF16") {
            err = kv.first + ": its A/B matrices are " + ae.dtype + "/" + be.dtype + "; v1 merges BF16 only";
            return false;
        }
    }
    (void) rank;   // resolved to prove the file states usable values; the merge resolves again on what it consumes
    return true;
}

// ---- one pair's tensors against the pack projection they would merge into. The messages are apply_lora's own, kept
// here so a test can refuse without a card: dtype BF16 only (v1), shapes [rank, in] and [out, rank], byte sizes
// agreeing with them.
inline bool pair_tensors_ok(const std::string& canon, const Entry& ae, const Entry& be, int64_t in, int64_t out,
                            int64_t rank, std::string& err) {
    if (ae.dtype != "BF16" || be.dtype != "BF16") {
        err = canon + ": its A/B matrices are " + ae.dtype + "/" + be.dtype + "; v1 merges BF16 only";
        return false;
    }
    if (ae.shape.size() != 2 || ae.shape[0] != rank || ae.shape[1] != in) {
        err = canon + ": A is [" + std::to_string(ae.shape.size() > 0 ? ae.shape[0] : -1) + ", " +
              std::to_string(ae.shape.size() > 1 ? ae.shape[1] : -1) + "], expected [rank=" + std::to_string(rank) +
              ", in=" + std::to_string(in) + "]";
        return false;
    }
    if (be.shape.size() != 2 || be.shape[0] != out || be.shape[1] != rank) {
        err = canon + ": B is [" + std::to_string(be.shape.size() > 0 ? be.shape[0] : -1) + ", " +
              std::to_string(be.shape.size() > 1 ? be.shape[1] : -1) + "], expected [out=" + std::to_string(out) +
              ", rank=" + std::to_string(rank) + "]";
        return false;
    }
    // The products must not wrap before they are compared: dimensions declared near 2^64 could make a wrapped
    // product equal a small payload's byte counts and send the merge past its buffers.
    const uint64_t rr = (uint64_t) rank, ii = (uint64_t) in, oo = (uint64_t) out;
    if ((ii != 0 && rr > UINT64_MAX / 2 / ii) || (rr != 0 && oo > UINT64_MAX / 2 / rr)) {
        err = canon + ": its declared rank and shapes overflow the expected byte counts";
        return false;
    }
    if ((uint64_t)(ae.end - ae.begin) != (uint64_t) 2 * rank * in ||
        (uint64_t)(be.end - be.begin) != (uint64_t) 2 * out * rank) {
        err = canon + ": its A/B byte sizes disagree with their shapes";
        return false;
    }
    return true;
}

// The permuted tensors' stored order must match the model's own GDN geometry, or the merge would read the wrong rows
// or columns. On success `first` is where the permutation starts (0 for a tensor v1 does not permute).
inline bool gdn_order_ok(const ModuleRule& rule, int64_t k_heads, int64_t v_heads, int64_t head_dim, int64_t out,
                         int64_t in, int64_t& first, std::string& err) {
    first = 0;
    if (rule.perm == Perm::None) return true;
    if (k_heads <= 0 || v_heads % k_heads != 0 || head_dim <= 0) {
        err = "the model's GDN geometry is unusable for its stored order";
        return false;
    }
    first = rule.gdn_first ? 2 * k_heads * head_dim : 0;
    const int64_t n = rule.perm == Perm::Rows ? out : in;
    if (n <= first || (n - first) % head_dim != 0 || (n - first) / head_dim != v_heads) {
        err = "its stored order does not match the model's GDN geometry (" + std::to_string(out) + "x" +
              std::to_string(in) + ", k=" + std::to_string(k_heads) + " v=" + std::to_string(v_heads) + " d=" +
              std::to_string(head_dim) + ")";
        return false;
    }
    return true;
}

// One tensor's rows on the host: dequantize each row, add its delta (B's checkpoint row against A, scaled by
// alpha/rank), requantize by the converter's rule and store the new codes and scales back over the inputs.
// `a`/`b` are already float32; `col_src` is null unless the tensor's columns are stored permuted (Cols).
// `thread_cap` bounds the worker count (the default is all cores, at most 16); rows are independent and each
// element's sum runs over the rank in one fixed order, so a merge is bit-identical whatever the thread count -
// which is why a test can pin it to 1 and compare.
inline void merge_rows(int64_t in, int64_t out, int64_t rank, float lora_scale, const float* a, const float* b, Perm perm,
                       int64_t first, int64_t k_heads, int64_t v_heads, int64_t head_dim,
                       const std::vector<int64_t>* col_src, uint8_t* codes, float* scales, int thread_cap = 16) {
    unsigned hw = std::thread::hardware_concurrency();
    const int nthreads = (int) std::min<unsigned>(hw ? hw : 1, (unsigned) std::max(1, thread_cap));
    auto worker = [&](int64_t r0, int64_t r1) {
        std::vector<float> w((size_t) in);
        for (int64_t j = r0; j < r1; ++j) {
            const int64_t src_row = perm == Perm::Rows ? gdn_src(j, first, v_heads, k_heads, head_dim) : j;
            const float row_scale = scales[j];
            for (int64_t c = 0; c < in; ++c) w[c] = (float)(int8_t) codes[(size_t) j * in + c] * row_scale;
            const float* brow = b + (size_t) src_row * rank;
            for (int64_t kk = 0; kk < rank; ++kk) {
                const float bv = brow[kk];
                if (bv == 0.0f) continue;
                const float scaled = bv * lora_scale;
                const float* arow = a + (size_t) kk * in;
                if (col_src == nullptr) {
                    for (int64_t c = 0; c < in; ++c) w[c] += scaled * arow[c];
                } else {
                    for (int64_t c = 0; c < in; ++c) w[c] += scaled * arow[(*col_src)[c]];
                }
            }
            // i8_quantize's row rule: amax / 127 stored as float32, codes against that stored scale to nearest with
            // ties to even, clamped to +/-127; a zero scale's codes are zero.
            float amax = 0.0f;
            for (int64_t c = 0; c < in; ++c) {
                const float x = std::fabs(w[c]);
                if (x > amax) amax = x;
            }
            const float s = amax / 127.0f;
            scales[j] = s;
            int8_t* crow = reinterpret_cast<int8_t*>(codes + (size_t) j * in);
            if (s > 0.0f) {
                for (int64_t c = 0; c < in; ++c) {
                    float q = std::rintf(w[c] / s);
                    q = std::fminf(std::fmaxf(q, -127.0f), 127.0f);
                    crow[c] = (int8_t)(int) q;
                }
            } else {
                std::memset(crow, 0, (size_t) in);
            }
        }
    };
    const int64_t chunk = (out + nthreads - 1) / nthreads;
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) {
        const int64_t r0 = (int64_t) t * chunk;
        const int64_t r1 = std::min<int64_t>(out, r0 + chunk);
        if (r0 >= r1) break;
        ts.emplace_back(worker, r0, r1);
    }
    for (std::thread& th : ts) th.join();
}

}  // namespace lora_internal
}  // namespace basalt::models::qwen4exp