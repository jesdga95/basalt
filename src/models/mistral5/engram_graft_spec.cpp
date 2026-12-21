// src/models/mistral5/engram_graft_spec.cpp - manifest parsing, GGUF donor tokenizer loading,
// cross-tokenizer rolling 4-gram hashing, Q8_0/row quant helpers, and VRAM estimation for Mistral 5 Engram grafts.
#include "models/mistral5/engram_graft.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "pretok_cased.hpp"
#include "unicode_flags.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace pq8 = basalt::prefill::q8;
namespace fs = std::filesystem;

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeIq4Nl = 20;
constexpr int kTypeMxfp4 = 39;
constexpr int kTypeMxfp8 = 43;

void pretok_donor_joyai(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Left3Resplit);
}

void pretok_recipient_tekken(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "cannot size " + path;
        return false;
    }
    out.resize((size_t) sz);
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "cannot read " + path;
        return false;
    }
    return true;
}

std::string resolve_rel(const fs::path& base, const std::string& p) {
    if (p.empty()) return {};
    const fs::path fp(p);
    return fp.is_absolute() ? p : (base / fp).lexically_normal().string();
}

std::string first_existing(const fs::path& dir, std::initializer_list<const char*> names) {
    std::error_code ec;
    for (const char* n : names) {
        const fs::path c = dir / n;
        if (fs::exists(c, ec)) return c.string();
    }
    return {};
}

// Appends a UTF-8/arbitrary byte string as a JSON string literal (RFC 8259).
void append_json_string(std::string& out, const char* s, size_t n) {
    out.push_back('"');
    static constexpr char kHex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        const uint8_t c = (uint8_t) s[i];
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back((char) c);
                }
                break;
        }
    }
    out.push_back('"');
}

// Minimal platform-neutral GGUF v2/v3 metadata cursor to extract full tokenizer arrays without truncation.
struct GgufScan {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t off = 0;

    bool need(size_t k) const { return k <= n && off <= n - k; }

    template <class T>
    bool read(T& v) {
        if (!need(sizeof(T))) return false;
        std::memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return true;
    }

    bool read_str(std::string_view& sv) {
        uint64_t len = 0;
        if (!read(len) || !need((size_t) len)) return false;
        sv = std::string_view(reinterpret_cast<const char*>(p + off), (size_t) len);
        off += (size_t) len;
        return true;
    }

    bool skip_scalar(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return need(1) ? (off += 1, true) : false;   // U8/I8/BOOL
            case 2: case 3: return need(2) ? (off += 2, true) : false;           // U16/I16
            case 4: case 5: case 6: return need(4) ? (off += 4, true) : false;   // U32/I32/F32
            case 10: case 11: case 12: return need(8) ? (off += 8, true) : false;// U64/I64/F64
            case 8: { std::string_view sv; return read_str(sv); }                // STRING
            default: return false;
        }
    }

    bool skip_val(uint32_t t, int depth = 0) {
        if (depth > 4) return false;
        if (t != 9) return skip_scalar(t);
        uint32_t elem = 0;
        uint64_t cnt = 0;
        if (!read(elem) || !read(cnt)) return false;
        for (uint64_t i = 0; i < cnt; ++i)
            if (!skip_val(elem, depth + 1)) return false;
        return true;
    }
};

bool load_donor_tokenizer_gguf(const std::string& path, program::Tokenizer& tok, std::string& err) {
    auto mf = platform::MappedFile::open_ro(path, &err);
    if (!mf) return false;
    GgufScan sc{mf->data(), (size_t) mf->size(), 0};
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!sc.read(magic) || magic != 0x46554747u || !sc.read(ver) || ver < 2 || ver > 3 ||
        !sc.read(n_tensors) || !sc.read(n_kv)) {
        err = path + ": not a GGUF v2/v3 file";
        return false;
    }
    (void) n_tensors;

    std::string vocab_json, merges_txt, types_json;
    bool have_vocab = false, have_merges = false, have_types = false;
    size_t n_tokens = 0;

    for (uint64_t i = 0; i < n_kv && !(have_vocab && have_merges && have_types); ++i) {
        std::string_view key;
        uint32_t vtype = 0;
        if (!sc.read_str(key) || !sc.read(vtype)) {
            err = path + ": truncated GGUF metadata";
            return false;
        }
        if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            if (!sc.read(elem) || elem != 8 || !sc.read(cnt) || cnt == 0 || cnt > (1ull << 22)) {
                err = path + ": bad tokenizer.ggml.tokens array";
                return false;
            }
            n_tokens = (size_t) cnt;
            vocab_json.reserve(n_tokens * 16);
            vocab_json.push_back('{');
            for (uint64_t j = 0; j < cnt; ++j) {
                std::string_view piece;
                if (!sc.read_str(piece)) {
                    err = path + ": truncated tokenizer.ggml.tokens";
                    return false;
                }
                if (j > 0) vocab_json.push_back(',');
                append_json_string(vocab_json, piece.data(), piece.size());
                vocab_json.push_back(':');
                vocab_json += std::to_string(j);
            }
            vocab_json.push_back('}');
            have_vocab = true;
        } else if (key == "tokenizer.ggml.merges" && vtype == 9) {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            if (!sc.read(elem) || elem != 8 || !sc.read(cnt) || cnt > (1ull << 23)) {
                err = path + ": bad tokenizer.ggml.merges array";
                return false;
            }
            merges_txt.reserve((size_t) cnt * 12);
            for (uint64_t j = 0; j < cnt; ++j) {
                std::string_view m;
                if (!sc.read_str(m)) {
                    err = path + ": truncated tokenizer.ggml.merges";
                    return false;
                }
                merges_txt.append(m.data(), m.size());
                merges_txt.push_back('\n');
            }
            have_merges = true;
        } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            if (!sc.read(elem) || (elem != 4 && elem != 5) || !sc.read(cnt) || cnt > (1ull << 22)) {
                err = path + ": bad tokenizer.ggml.token_type array";
                return false;
            }
            types_json.reserve((size_t) cnt * 2 + 2);
            types_json.push_back('[');
            for (uint64_t j = 0; j < cnt; ++j) {
                int32_t ty = 0;
                if (!sc.read(ty)) {
                    err = path + ": truncated tokenizer.ggml.token_type";
                    return false;
                }
                if (j > 0) types_json.push_back(',');
                types_json += std::to_string(ty);
            }
            types_json.push_back(']');
            have_types = true;
        } else {
            if (!sc.skip_val(vtype)) {
                err = path + ": malformed GGUF metadata value for " + std::string(key);
                return false;
            }
        }
    }
    if (!have_vocab) {
        err = path + ": missing tokenizer.ggml.tokens";
        return false;
    }
    if (!have_types) {
        types_json.reserve(n_tokens * 2 + 2);
        types_json.push_back('[');
        for (size_t j = 0; j < n_tokens; ++j) {
            if (j > 0) types_json.push_back(',');
            types_json.push_back('1');
        }
        types_json.push_back(']');
    }
    tok.set_pretokenize(pretok_donor_joyai);
    tok.set_ignore_merges(false);
    tok.set_sentencepiece(false);
    return tok.load(vocab_json, merges_txt, types_json, err);
}

uint64_t slot_vram_bytes(int n_embd, int row_dim) {
    const int64_t kv_rows = (int64_t) (kStreams + 1) * n_embd;
    const uint64_t q8_blocks = (uint64_t) kv_rows * (uint64_t) (row_dim / 32) * 34ull;
    const uint64_t codes = (uint64_t) kv_rows * (uint64_t) row_dim;
    const uint64_t scales_t = pq8::scale_plane_bytes(kv_rows, row_dim);
    const uint64_t gate = (uint64_t) kStreams * (uint64_t) n_embd * 4ull;
    return q8_blocks + codes + scales_t + gate;
}

}  // namespace

void quantize_f16_to_q8_0(const uint16_t* src_f16, uint8_t* dst_q8, size_t n_elems) {
    const size_t n_blocks = n_elems / 32;
    for (size_t b = 0; b < n_blocks; ++b) {
        float vals[32];
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) {
            vals[j] = bk::f32_from_f16(src_f16[b * 32 + (size_t) j]);
            amax = std::max(amax, std::fabs(vals[j]));
        }
        const float d = amax / 127.f;
        const float inv = d > 0.f ? 1.f / d : 0.f;
        uint8_t* out = dst_q8 + b * 34;
        const uint16_t d16 = bk::f16_from_f32(d);
        std::memcpy(out, &d16, 2);
        auto* qs = reinterpret_cast<int8_t*>(out + 2);
        for (int j = 0; j < 32; ++j) {
            const int q = (int) std::lrintf(vals[j] * inv);
            qs[j] = (int8_t) std::clamp(q, -127, 127);
        }
    }
}

bool dequant_engram_row(int ggml_type, int n_vals, const uint8_t* raw, float* dst) {
    if (n_vals <= 0 || !raw || !dst) return false;
    int blk_vals = 0;
    size_t blk_bytes = 0;
    switch (ggml_type) {
        case kTypeQ8_0: blk_vals = 32; blk_bytes = 34; break;
        case kTypeIq4Nl: blk_vals = 32; blk_bytes = 18; break;
        case kTypeMxfp4: blk_vals = 32; blk_bytes = 17; break;
        case kTypeMxfp8: blk_vals = 32; blk_bytes = 33; break;
        case kTypeQ5_K: blk_vals = 256; blk_bytes = 176; break;
        case kTypeQ6_K: blk_vals = 256; blk_bytes = 210; break;
        default: return false;
    }
    if (n_vals % blk_vals != 0) return false;
    for (int i = 0; i < n_vals / blk_vals; ++i) {
        const uint8_t* blk = raw + (size_t) i * blk_bytes;
        float* out = dst + (size_t) i * blk_vals;
        switch (ggml_type) {
            case kTypeQ8_0: dequantize_q8_0(blk, out); break;
            case kTypeIq4Nl: dequantize_iq4_nl(blk, out); break;
            case kTypeMxfp4: dequantize_mxfp4(blk, out); break;
            case kTypeMxfp8: {
                const float sc = ue8m0_to_fp32(blk[0]);
                for (int j = 0; j < 32; ++j) out[j] = e4m3_to_fp32(blk[1 + j]) * sc;
                break;
            }
            case kTypeQ5_K: dequantize_q5_K(blk, out); break;
            case kTypeQ6_K: dequantize_q6_K(blk, out); break;
        }
    }
    return true;
}

void engram_hash_donor_ids(const EngramGraftMeta& meta, int slot, const int32_t* ds_ids, int n_ds, EngramGraftMode mode,
                           uint64_t shuffle_seed, int32_t* out_rows) {
    const int n_gram = meta.n_gram;
    const int n_cols = meta.n_cols();
    const uint64_t* mult = meta.mult.data() + (size_t) slot * (size_t) n_gram;
    const uint32_t* offs = meta.offsets.data() + (size_t) slot * (size_t) n_cols;
    const uint32_t* primes = meta.primes.data() + (size_t) slot * (size_t) n_cols;
    const int32_t pad = meta.pad_mapped_id;
    const auto cid = [&](int32_t id) -> int32_t {
        if (id < 0 || (size_t) id >= meta.token_map.size()) return -1;
        return meta.token_map[(size_t) id];
    };

    uint64_t toks[16] = {};
    std::vector<uint64_t> heap_toks;
    uint64_t* tbuf = toks;
    if (n_gram > 16) {
        heap_toks.resize((size_t) n_gram);
        tbuf = heap_toks.data();
    }

    int32_t c0 = n_ds > 0 ? cid(ds_ids[n_ds - 1]) : -1;
    bool blocked = c0 < 0;
    tbuf[0] = (uint64_t) (blocked ? pad : c0);
    for (int s = 1; s < n_gram; ++s) {
        const int idx = n_ds - 1 - s;
        const int32_t c = idx < 0 ? -1 : cid(ds_ids[idx]);
        blocked = blocked || (c < 0);
        tbuf[s] = (uint64_t) (blocked ? pad : c);
    }

    uint64_t rolling = tbuf[0] * mult[0];
    for (int o = 1; o < n_gram; ++o) {
        rolling ^= tbuf[o] * mult[o];
        for (int h = 0; h < meta.heads_per_ngram; ++h) {
            const int col = (o - 1) * meta.heads_per_ngram + h;
            const uint32_t pr = primes[col];
            int32_t rid = (int32_t) ((pr ? (uint32_t) (rolling % (uint64_t) pr) : 0u) + offs[col]);
            if (mode == EngramGraftMode::ShuffledHash) {
                rid = engram_shuffle_in_bucket(rid, offs[col], pr, shuffle_seed, slot, col);
            }
            out_rows[col] = rid;
        }
    }
}

bool parse_engram_graft_spec(const std::string& path, EngramGraftSpec& spec, std::string& err) {
    if (path.empty()) {
        err = "--engram-graft path is empty";
        return false;
    }
    std::error_code ec;
    fs::path p(path);
    if (!fs::exists(p, ec)) {
        err = "--engram-graft: path does not exist: " + path;
        return false;
    }
    fs::path manifest_path;
    fs::path base_dir;
    if (fs::is_directory(p, ec)) {
        base_dir = p;
        if (fs::exists(p / "engram_graft.json", ec)) manifest_path = p / "engram_graft.json";
    } else {
        manifest_path = p;
        base_dir = p.parent_path();
    }

    spec = EngramGraftSpec{};
    if (!manifest_path.empty()) {
        std::vector<uint8_t> raw;
        if (!read_file_bytes(manifest_path.string(), raw, err)) return false;
        core::Json j;
        if (!core::parse_json(reinterpret_cast<const char*>(raw.data()), raw.size(), j, err) || !j.is_object()) {
            err = manifest_path.string() + ": invalid JSON manifest: " + err;
            return false;
        }
        auto get_str = [&](const char* k) -> std::string {
            const core::Json* v = j.get(k);
            return (v && v->is_string()) ? v->s : std::string{};
        };
        spec.engram_file = resolve_rel(base_dir, get_str("engram_file"));
        spec.donor_vocab = resolve_rel(base_dir, get_str("donor_vocab"));
        spec.meta_json = resolve_rel(base_dir, get_str("meta_json"));
        spec.token_map = resolve_rel(base_dir, get_str("token_map"));
        spec.kv_bin[0] = resolve_rel(base_dir, get_str("kv_bin"));
        spec.gate_bin[0] = resolve_rel(base_dir, get_str("gate_bin"));
        if (spec.kv_bin[0].empty()) spec.kv_bin[0] = resolve_rel(base_dir, get_str("kv_bin_0"));
        if (spec.gate_bin[0].empty()) spec.gate_bin[0] = resolve_rel(base_dir, get_str("gate_bin_0"));
        spec.kv_bin[1] = resolve_rel(base_dir, get_str("kv_bin_1"));
        spec.gate_bin[1] = resolve_rel(base_dir, get_str("gate_bin_1"));

        if (const core::Json* a = j.get("alpha"); a && a->is_array()) {
            for (size_t i = 0; i < std::min<size_t>(a->items.size(), kEngramMaxSlots); ++i)
                spec.alpha[i] = (float) a->items[i].num();
        }
        if (const core::Json* t = j.get("tau"); t && t->is_array()) {
            for (size_t i = 0; i < std::min<size_t>(t->items.size(), kEngramMaxSlots); ++i)
                spec.tau[i] = (float) t->items[i].num();
        }
        if (const core::Json* sm = j.get("stream_mask"); sm && sm->is_array() && sm->items.size() == kStreams) {
            for (int c = 0; c < kStreams; ++c) spec.stream_mask[c] = (float) sm->items[(size_t) c].num();
        }
        if (const core::Json* w = j.get("window_tokens"); w && w->is_number()) {
            spec.window_tokens = std::max(1, (int) w->i64());
        }
        if (const core::Json* po = j.get("prefill_only"); po && po->type == core::Json::Type::Bool) {
            spec.prefill_only = po->b;
        }
        if (const std::string m = get_str("mode"); !m.empty()) {
            if (m == "true" || m == "true_hash") spec.mode = EngramGraftMode::TrueHash;
            else if (m == "shuffled" || m == "shuffled_hash") spec.mode = EngramGraftMode::ShuffledHash;
            else {
                err = manifest_path.string() + ": unknown mode '" + m + "' (use 'true' or 'shuffled')";
                return false;
            }
        }
        if (const core::Json* sd = j.get("shuffle_seed"); sd && sd->is_number()) spec.shuffle_seed = sd->u64();
        if (const std::string io = get_str("io"); !io.empty()) {
            if (io == "ram") spec.ram_table = true;
            else if (io == "direct") spec.ram_table = false;
            else {
                err = manifest_path.string() + ": unknown io '" + io + "' (use 'direct' or 'ram')";
                return false;
            }
        }
        if (const core::Json* cr = j.get("cache_rows"); cr && cr->is_number() && cr->i64() >= 0) {
            spec.cache_rows = (uint64_t) cr->i64();
        }
    }

    // Auto-fill standard adapter bundle filenames from base_dir if omitted.
    if (spec.meta_json.empty()) spec.meta_json = first_existing(base_dir, {"ds41_engram_meta.json", "engram_meta.json"});
    if (spec.token_map.empty()) spec.token_map = first_existing(base_dir, {"ds41_token_map.bin", "token_map.bin"});
    if (spec.kv_bin[0].empty()) spec.kv_bin[0] = first_existing(base_dir, {"adapter_m4mx_slot0_kv_f16.bin", "slot0_kv_f16.bin"});
    if (spec.gate_bin[0].empty()) spec.gate_bin[0] = first_existing(base_dir, {"adapter_m4mx_slot0_gate_f32.bin", "slot0_gate_f32.bin"});
    if (spec.kv_bin[1].empty()) spec.kv_bin[1] = first_existing(base_dir, {"adapter_m4mx_slot1_kv_f16.bin", "slot1_kv_f16.bin"});
    if (spec.gate_bin[1].empty()) spec.gate_bin[1] = first_existing(base_dir, {"adapter_m4mx_slot1_gate_f32.bin", "slot1_gate_f32.bin"});
    if (spec.engram_file.empty()) spec.engram_file = first_existing(base_dir, {"engram.gguf", "engram-Q8_0.gguf_file"});
    if (spec.donor_vocab.empty()) spec.donor_vocab = first_existing(base_dir, {"donor_vocab.gguf", "donor_vocab"});

    if (spec.engram_file.empty() || spec.donor_vocab.empty() || spec.meta_json.empty() || spec.token_map.empty()) {
        err = "--engram-graft: requires engram_file, donor_vocab, meta_json, and token_map (via manifest JSON or directory)";
        return false;
    }
    if (spec.kv_bin[0].empty() && spec.kv_bin[1].empty()) {
        err = "--engram-graft: requires at least one adapter kv_bin/gate_bin pair";
        return false;
    }
    return true;
}

bool load_engram_graft_meta(const std::string& meta_json_path, const std::string& token_map_path, EngramGraftMeta& meta,
                            std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(meta_json_path, raw, err)) return false;
    core::Json j;
    if (!core::parse_json(reinterpret_cast<const char*>(raw.data()), raw.size(), j, err) || !j.is_object()) {
        err = meta_json_path + ": invalid JSON: " + err;
        return false;
    }
    meta = EngramGraftMeta{};
    auto num = [&](const char* k, int64_t def) -> int64_t {
        const core::Json* v = j.get(k);
        return (v && v->is_number()) ? v->i64() : def;
    };
    meta.n_gram = (int) num("ngram_size", 4);
    meta.heads_per_ngram = (int) num("heads_per_ngram", 8);
    meta.head_dim = (int) num("ple_head_dim", (int) num("engram_ne0", 256));
    meta.ggml_type = (int) num("engram_ggml_type", kTypeQ8_0);
    meta.row_bytes = (uint32_t) num("engram_row_bytes", 272);
    meta.data_offset = (uint64_t) num("engram_data_offset", 0);
    meta.n_rows = (uint64_t) num("engram_ne1", 0);
    meta.pad_mapped_id = (int32_t) num("engram_pad_mapped_id", num("engram_pad_token_id", 2));

    if (const core::Json* pl = j.get("ple_layers"); pl && pl->is_array() && !pl->items.empty()) {
        meta.n_slots = (int) std::min<size_t>(pl->items.size(), kEngramMaxSlots);
        for (int s = 0; s < meta.n_slots; ++s) meta.ple_layers[s] = (int) pl->items[(size_t) s].i64();
    } else {
        meta.n_slots = 2;
        meta.ple_layers[0] = 1;
        meta.ple_layers[1] = 14;
    }
    const int n_cols = meta.n_cols();
    if (meta.n_gram < 2 || meta.heads_per_ngram <= 0 || meta.head_dim <= 0 || meta.row_dim() % 64 != 0) {
        err = meta_json_path + ": unsupported Engram geometry";
        return false;
    }
    const core::Json* mult = j.get("layer_multipliers_u64");
    const core::Json* offs = j.get("head_offsets");
    const core::Json* prs = j.get("head_vocab_sizes");
    if (!mult || !mult->is_array() || (int) mult->items.size() < meta.n_slots * meta.n_gram ||
        !offs || !offs->is_array() || (int) offs->items.size() < meta.n_slots * n_cols ||
        !prs || !prs->is_array() || (int) prs->items.size() < meta.n_slots * n_cols) {
        err = meta_json_path + ": missing layer_multipliers_u64, head_offsets, or head_vocab_sizes";
        return false;
    }
    meta.mult.resize((size_t) (meta.n_slots * meta.n_gram));
    for (size_t i = 0; i < meta.mult.size(); ++i) meta.mult[i] = mult->items[i].u64();
    meta.offsets.resize((size_t) (meta.n_slots * n_cols));
    meta.primes.resize((size_t) (meta.n_slots * n_cols));
    for (size_t i = 0; i < meta.offsets.size(); ++i) {
        meta.offsets[i] = (uint32_t) offs->items[i].u64();
        meta.primes[i] = (uint32_t) prs->items[i].u64();
    }

    std::vector<uint8_t> tmap_bytes;
    if (!read_file_bytes(token_map_path, tmap_bytes, err)) return false;
    const int64_t expect_entries = num("token_map_size", 0);
    if (tmap_bytes.empty()) {
        err = token_map_path + ": empty token map";
        return false;
    }
    if (expect_entries > 0 && tmap_bytes.size() == (size_t) expect_entries * 8) {
        meta.token_map.resize((size_t) expect_entries);
        for (size_t i = 0; i < (size_t) expect_entries; ++i) {
            int64_t v = 0;
            std::memcpy(&v, tmap_bytes.data() + i * 8, 8);
            meta.token_map[i] = (int32_t) v;
        }
    } else if (expect_entries > 0 && tmap_bytes.size() == (size_t) expect_entries * 4) {
        meta.token_map.resize((size_t) expect_entries);
        std::memcpy(meta.token_map.data(), tmap_bytes.data(), tmap_bytes.size());
    } else if (expect_entries <= 0 && tmap_bytes.size() % 4 == 0) {
        meta.token_map.resize(tmap_bytes.size() / 4);
        std::memcpy(meta.token_map.data(), tmap_bytes.data(), tmap_bytes.size());
    } else {
        err = token_map_path + ": unexpected token map byte size " + std::to_string(tmap_bytes.size()) +
              " (expected " + std::to_string(expect_entries) + " int32 or int64 entries)";
        return false;
    }
    return true;
}

bool load_donor_tokenizer(const std::string& path, program::Tokenizer& tok, std::string& err) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        std::vector<uint8_t> vj, mj, tj;
        if (!read_file_bytes((fs::path(path) / "vocab.json").string(), vj, err) ||
            !read_file_bytes((fs::path(path) / "merges.txt").string(), mj, err) ||
            !read_file_bytes((fs::path(path) / "token_type.json").string(), tj, err)) {
            return false;
        }
        tok.set_pretokenize(pretok_donor_joyai);
        tok.set_ignore_merges(false);
        tok.set_sentencepiece(false);
        return tok.load(std::string_view(reinterpret_cast<const char*>(vj.data()), vj.size()),
                        std::string_view(reinterpret_cast<const char*>(mj.data()), mj.size()),
                        std::string_view(reinterpret_cast<const char*>(tj.data()), tj.size()), err);
    }
    return load_donor_tokenizer_gguf(path, tok, err);
}

bool load_recipient_tokenizer(const core::ModelFile& mf, program::Tokenizer& tok, std::string& err) {
    std::vector<uint8_t> vj, mj, tj;
    if (!mf.read("tokenizer/vocab.json", vj, err) || !mf.read("tokenizer/merges.txt", mj, err) ||
        !mf.read("tokenizer/token_type.json", tj, err)) {
        return false;
    }
    tok.set_pretokenize(pretok_recipient_tekken);
    tok.set_ignore_merges(true);
    tok.set_sentencepiece(false);
    return tok.load(std::string_view(reinterpret_cast<const char*>(vj.data()), vj.size()),
                    std::string_view(reinterpret_cast<const char*>(mj.data()), mj.size()),
                    std::string_view(reinterpret_cast<const char*>(tj.data()), tj.size()), err);
}

bool estimate_engram_graft_vram(const std::string& path, int n_embd, uint64_t& dev_bytes, uint64_t& host_bytes,
                                std::string& err) {
    dev_bytes = 0;
    host_bytes = 0;
    if (path.empty()) return true;
    EngramGraftSpec spec;
    EngramGraftMeta meta;
    if (!parse_engram_graft_spec(path, spec, err) || !load_engram_graft_meta(spec.meta_json, spec.token_map, meta, err)) {
        return false;
    }
    const int row_dim = meta.row_dim();
    int active = 0;
    for (int e = 0; e < kEngramMaxSlots; ++e) {
        if (!spec.kv_bin[e].empty() && !spec.gate_bin[e].empty()) {
            dev_bytes += slot_vram_bytes(n_embd, row_dim);
            ++active;
        }
    }
    // Prompt tile scratch (~20 MiB) + solo work buffers (~4 MiB)
    dev_bytes += (uint64_t) kEngramPromptTile * (uint64_t) row_dim * 4ull +
                 (uint64_t) kEngramPromptTile * (uint64_t) (kStreams + 1) * (uint64_t) n_embd * 4ull +
                 pq8::act_bytes(kEngramPromptTile, row_dim) + (4ull << 20);
    if (spec.ram_table) {
        host_bytes += meta.n_rows * (uint64_t) meta.row_bytes;
    } else {
        host_bytes += spec.cache_rows * (uint64_t) meta.row_bytes;
    }
    host_bytes += (uint64_t) active * (uint64_t) kEngramPromptTile * (uint64_t) row_dim * 4ull;
    return true;
}

}  // namespace basalt::models::mistral5
