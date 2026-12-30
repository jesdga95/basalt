// src/models/deepseek41/dspine2_parity.cpp - checks of the DSpine2 drafter.
//
//   ds41_dspine2_parity [--cpu] [--gguf F]                 the file contract (F's too) and window bookkeeping, then (with
//                                                          a GPU) the kernels and whole blocks on random weights
//   ds41_dspine2_parity --fixture DIR --gguf F --weights D a golden block, an array a file: manifest.txt has a line
//                                                          "name kind dims..." for each NAME.bin
//   ds41_dspine2_parity --time [--gguf F --weights D]      ms of a commit, the stages, the shortlist and the tail
//
// F is a drafter's GGUF; D holds the target's token table and output matrix, token_embd.bf16 and output_weight.bf16.
// Exit 0: all checks pass, 1: a failure; without a GPU only the first part runs.
#include "models/deepseek41/dspine2_internal.hpp"
#include "models/deepseek41/dspine2_parity.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <utility>

using namespace basalt::models::deepseek41;
using namespace basalt::models::deepseek41::dspine2_detail;
using namespace ds2test;
using basalt::MetaType;
using basalt::MetaValue;
using basalt::TensorInfo;

namespace ds2test {
int g_checks = 0, g_failed = 0;
}

namespace {

// ---- a synthetic file -------------------------------------------------------------------------------------------------

using MetaMap = std::map<std::string, MetaValue>;

MetaMap good_meta(int experts, int32_t mask) {
    MetaMap m;
    const auto u32 = [&](const char* k, uint64_t v) { m[k].u = v; };
    const auto f32 = [&](const char* k, float v) {
        m[k].type = MetaType::F32;
        m[k].f = v;
    };
    const auto list = [&](const char* k, std::vector<uint64_t> v) {
        MetaValue& a = m[k];
        a.type = MetaType::ARRAY;
        a.count = v.size();
        for (uint64_t x : v) {
            a.items.emplace_back();
            a.items.back().u = x;
        }
    };
    m["general.architecture"].type = MetaType::STRING;
    m["general.architecture"].s = "dspine2";
    u32("dspine2.block_count", 3);
    u32("dspine2.embedding_length", 5120);
    u32("dspine2.feed_forward_length", 2304);
    u32("dspine2.block_size", 8);
    u32("dspine2.expert_count", (uint64_t) experts);
    u32("dspine2.expert_used_count", 3);
    u32("dspine2.attention.head_count", 64);
    u32("dspine2.attention.head_dim", 512);
    u32("dspine2.attention.sliding_window", 128);
    u32("dspine2.attention.sparse_topk", 768);
    list("dspine2.target_layers", {21, 37, 38, 39});
    list("dspine2.window_kv_layers", {37, 38, 39});
    u32("dspine2.global_kv_layer", 20);
    list("dspine2.index_layers", {32, 36});
    u32("dspine2.aux_fusion_rank", 1024);
    u32("dspine2.ctx_slot_rank", 512);
    u32("dspine2.pass1_topk_cand", 1024);
    f32("dspine2.expert_weights_scale", 1.5f);
    f32("dspine2.swiglu_clamp", 10.0f);
    f32("dspine2.rms_norm_eps", 1e-20f);
    f32("dspine2.bridge_rms_norm_eps", 1e-6f);
    f32("dspine2.tail_scale", 0.5f);
    u32("tokenizer.ggml.mask_token_id", (uint64_t) mask);
    return m;
}

constexpr int kExpertTypes[kStages] = {39, 16, 39};   // MXFP4 and, through the native kernels, IQ2_XXS
constexpr int kIq4Nl = 20;
constexpr int kVocab = 129280;

std::vector<TensorInfo> good_tensors(int experts, uint64_t& bytes, int tail_type = kMxfp8) {
    std::vector<TensorInfo> v;
    bytes = 0;
    for (const Want& w : wanted_tensors(experts)) {
        TensorInfo t;
        t.name = w.name;
        t.shape = w.shape;
        t.type = w.kind == Kind::F32 ? 0 : w.kind == Kind::Dense ? kMxfp8 : (uint32_t) kExpertTypes[w.name[4] - '0'];
        if (w.kind == Kind::Dense && w.name.rfind("tail.", 0) == 0) t.type = (uint32_t) tail_type;
        t.offset = bytes;
        bytes += (basalt::tensor_payload_bytes(t) + 31) / 32 * 32;
        v.push_back(std::move(t));
    }
    return v;
}

template <class T>
void put(std::string& b, T v) {
    b.append(reinterpret_cast<const char*>(&v), sizeof v);
}
void put_text(std::string& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b += s;
}
void put_value(std::string& b, const MetaValue& v) {
    if (v.type == MetaType::STRING) put_text(b, v.s);
    else if (v.type == MetaType::F32) put<float>(b, (float) v.f);
    else put<uint32_t>(b, (uint32_t) v.u);
}

/// Random weights of a size that keeps every product near its input's size.
void write_file(const std::string& path, int experts, int32_t mask, int tail_type = kMxfp8) {
    uint64_t bytes = 0;
    const std::vector<TensorInfo> tensors = good_tensors(experts, bytes, tail_type);
    const MetaMap meta = good_meta(experts, mask);
    std::string h;
    put<uint32_t>(h, 0x46554747u);
    put<uint32_t>(h, 3);
    put<uint64_t>(h, tensors.size());
    put<uint64_t>(h, meta.size());
    for (const auto& [k, v] : meta) {
        put_text(h, k);
        put<uint32_t>(h, (uint32_t) v.type);
        if (v.type == MetaType::ARRAY) {
            put<uint32_t>(h, (uint32_t) v.elem);
            put<uint64_t>(h, v.count);
            for (const MetaValue& i : v.items) put_value(h, i);
        } else {
            put_value(h, v);
        }
    }
    for (const TensorInfo& t : tensors) {
        put_text(h, t.name);
        put<uint32_t>(h, (uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put<uint64_t>(h, d);
        put<uint32_t>(h, t.type);
        put<uint64_t>(h, t.offset);
    }
    h.resize((h.size() + 31) / 32 * 32, 0);
    std::ofstream f(path, std::ios::binary);
    f.write(h.data(), (std::streamsize) h.size());
    Rng r(11);
    std::vector<uint8_t> b;
    for (const TensorInfo& t : tensors) {
        b.assign((basalt::tensor_payload_bytes(t) + 31) / 32 * 32, 0);
        const auto has = [&](const char* part) { return t.name.find(part) != std::string::npos; };
        if (t.type == 0) {
            const bool norm = has("norm");
            const float mean = norm || has("_scale") ? 1.0f : 0.0f;
            const float sd = norm ? .1f : has("hc_") ? .003f : has("ffn_gate_inp") ? .014f : .1f;
            auto* v = reinterpret_cast<float*>(b.data());
            for (uint64_t i = 0; i < t.elements(); ++i) v[i] = mean + sd * r.normal();
        } else {
            for (size_t i = 0; i + 8 <= b.size(); i += 8) {
                const uint64_t x = r.next();
                std::memcpy(&b[i], &x, 8);
            }
            const double sd = 1.0 / std::sqrt((double) t.shape[0]);
            if (t.type == (uint32_t) kMxfp8) {
                const auto scale = (uint8_t) (127 + std::lround(std::log2(sd / .73)));
                for (size_t i = 0; i + 132 <= b.size(); i += 132) {
                    for (size_t k = 0; k < 4; ++k) b[i + k] = scale;
                    for (size_t k = 4; k < 132; ++k) b[i + k] = (uint8_t) ((b[i + k] & 0x87) | 0x30);   // 0.5 to 0.94
                }
            } else if (t.type == 39) {
                const auto scale = (uint8_t) (127 + std::lround(std::log2(sd / 2.9)));
                for (size_t i = 0; i + 17 <= b.size(); i += 17) b[i] = scale;
            } else if (t.type == (uint32_t) kIq4Nl) {
                for (size_t i = 0; i + 18 <= b.size(); i += 18) {   // an fp16 scale of 2^-12, then values of about 70
                    b[i] = 0x00;
                    b[i + 1] = 0x10;
                }
            } else {
                for (size_t i = 0; i + 66 <= b.size(); i += 66) {   // iq2_xxs: an fp16 scale, then grid indices
                    b[i] = 0x00;
                    b[i + 1] = 0x0c;
                }
            }
        }
        f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    }
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }
}

// ---- without a GPU ----------------------------------------------------------------------------------------------------

void contract_tests() {
    std::printf("the file contract\n");
    uint64_t bytes = 0;
    const MetaMap meta = good_meta(64, 128799);
    const std::vector<TensorInfo> tensors = good_tensors(64, bytes);
    Meta m;
    const std::string why = file_problem(meta, tensors, bytes, kVocab, m);
    check(why.empty() && m.experts == 64 && m.block == 8 && m.mask_id == 128799 && m.tail_scale == 0.5f, "a good file " + why);
    {
        uint64_t n = 0;
        std::vector<TensorInfo> t = good_tensors(64, n, kIq4Nl);
        std::string e = file_problem(meta, t, n, kVocab, m);
        check(e.empty(), "a good file with an IQ4_NL tail " + e);
        TensorInfo s;
        s.name = kShortlist;
        s.shape = {kN, kVocab};
        s.type = (uint32_t) kIq4Nl;
        s.offset = n;
        t.push_back(s);
        n += basalt::tensor_payload_bytes(s);
        e = file_problem(meta, t, n, kVocab, m);
        check(e.empty(), "and with a shortlist matrix " + e);
        check(file_problem(meta, t, n, kVocab + 16, m).find(kShortlist) != std::string::npos, "refused: a shortlist of another vocabulary");
    }
    const std::pair<const char*, std::vector<uint64_t>> spec[] = {
        {"aux.down.weight", {20480, 1024}},         {"entry.eh_proj.weight", {10240, 5120}},
        {"entry.slot_embed", {5120, 7}},            {"slot_init.down.weight", {10240, 3584}},
        {"slot_init.up.6.weight", {512, 5120}},     {"blk.2.attn_q_b.weight", {1280, 32768}},
        {"blk.0.attn_output_a.weight", {4096, 8192}}, {"blk.1.swa_gate", {512}},
        {"blk.1.hc_ffn_fn.weight", {20480, 24}},    {"blk.2.ffn_down_exps.weight", {2304, 5120, 64}},
        {"blk.0.ffn_gate_inp.weight", {5120, 64}},  {"tail.gate_e.weight", {5120, 5120}}};
    bool ok = true;
    for (const auto& [name, shape] : spec)
        ok = ok && std::any_of(tensors.begin(), tensors.end(), [&](const TensorInfo& t) { return t.name == name && t.shape == shape; });
    check(ok && tensors.size() == 116, "names and shapes (" + std::to_string(tensors.size()) + " tensors)");

    const auto refused = [&](const char* what, const std::string& part, const std::function<void(MetaMap&, std::vector<TensorInfo>&)>& change) {
        MetaMap mm = meta;
        std::vector<TensorInfo> tt = tensors;
        change(mm, tt);
        Meta o;
        const std::string p = file_problem(mm, tt, bytes, kVocab, o);
        check(p.find(part) != std::string::npos, std::string("refused: ") + what + " (" + p + ")");
    };
    const auto at = [](std::vector<TensorInfo>& v, const std::string& name) -> TensorInfo& {
        return *std::find_if(v.begin(), v.end(), [&](const TensorInfo& t) { return t.name == name; });
    };
    refused("a DSpark file", "not a DSpine2", [](MetaMap& mm, auto&) { mm["general.architecture"].s = "dflash"; });
    refused("no architecture", "not a DSpine2", [](MetaMap& mm, auto&) { mm.erase("general.architecture"); });
    refused("two stages", "block_count", [](MetaMap& mm, auto&) { mm["dspine2.block_count"].u = 2; });
    refused("a block of 4", "block_size", [](MetaMap& mm, auto&) { mm["dspine2.block_size"].u = 4; });
    refused("two experts", "expert_count", [](MetaMap& mm, auto&) { mm["dspine2.expert_count"].u = 2; });
    refused("129 experts", "expert_count", [](MetaMap& mm, auto&) { mm["dspine2.expert_count"].u = 129; });
    refused("other taps", "target_layers", [](MetaMap& mm, auto&) { mm["dspine2.target_layers"].items[0].u = 20; });
    refused("no tail scale", "tail_scale", [](MetaMap& mm, auto&) { mm.erase("dspine2.tail_scale"); });
    refused("a mask token past the vocabulary", "mask_token_id", [](MetaMap& mm, auto&) { mm["tokenizer.ggml.mask_token_id"].u = kVocab; });
    refused("a missing tensor", "no tensor tail.down.weight", [&](auto&, auto& tt) { at(tt, "tail.down.weight").name = "x"; });
    refused("a wrong shape", "blk.1.swa_wkv.weight", [&](auto&, auto& tt) { at(tt, "blk.1.swa_wkv.weight").shape = {512, 5120}; });
    refused("a BF16 norm", "must be FP32", [&](auto&, auto& tt) { at(tt, "blk.0.attn_norm.weight").type = 30; });
    refused("an FP32 matrix", "no decode kernel", [&](auto&, auto& tt) { at(tt, "aux.up.weight").type = 0; });
    refused("BF16 experts", "no expert kernel", [&](auto&, auto& tt) { at(tt, "blk.0.ffn_up_exps.weight").type = 30; });
    refused("mixed expert types", "one type", [&](auto&, auto& tt) { at(tt, "blk.0.ffn_up_exps.weight").type = 16; });
    refused("a cut file", "runs past", [&](auto&, auto& tt) { at(tt, "tail.down.weight").offset += 64; });
    for (int e : {3, 128}) {
        uint64_t n = 0;
        const std::vector<TensorInfo> t = good_tensors(e, n);
        check(file_problem(good_meta(e, 5), t, n, kVocab, m).empty() && m.experts == e, std::to_string(e) + " experts per stage");
    }
}

void file_test(const std::string& path) {
    try {
        const basalt::GgufFile g(path);
        Meta m;
        const std::string why = file_problem(g.metadata(), g.tensors(), g.file_size() - g.data_start(), kVocab, m);
        check(why.empty(), path + ": " + (why.empty() ? std::to_string(m.experts) + " experts per stage, tail scale " + std::to_string(m.tail_scale) : why));
    } catch (const std::exception& e) {
        check(false, e.what());
    }
}

void window_tests() {
    std::printf("what a window knows\n");
    uint32_t mask[4];
    const auto bits = [&](const WindowState& w, int64_t pos) {
        const int64_t start = std::max<int64_t>(0, pos - kDspine2Win);
        w.own_mask(start, (int) (pos - start), mask);
        int n = 0;
        for (uint32_t m : mask) n += std::popcount(m);
        return n;
    };
    WindowState w;
    check(bits(w, 1000) == 0 && w.prev_pos == -1 && w.union_pos == -1, "nothing at first");
    w.commit(0, 5, true);
    check(bits(w, 5) == 5 && w.prev_pos == 4 && w.union_pos == 4, "a first commit");
    w.commit(5, 1000, false);
    check(bits(w, 1005) == 128 && w.prev_pos == 1004 && w.union_pos == 4, "a long commit without selections");
    w.commit(1005, 7, true);
    check(bits(w, 1012) == 128 && w.union_pos == 1011, "a verify window's commit");
    w.forget_from(1010);
    check(bits(w, 1010) == 128 && w.prev_pos == -1 && w.union_pos == -1, "a short rewind keeps the older rows");
    check(bits(w, 1012) == 126 && (mask[3] >> 30) == 0, "and hides the rows after it");
    w.commit(1010, 1, true);
    check(bits(w, 1011) == 128 && w.prev_pos == 1010, "the next commit");
    w.forget_from(900);
    // the long commit left rows from 877 on
    check(bits(w, 900) == 23 && !(mask[0] & 1u) && mask[3] >> 31, "a long rewind: rows it does not hold are hidden");
    w.commit(500, 3, false);
    check(bits(w, 503) == 3 && w.union_pos == -1, "a commit further back drops what came after it");
    w.reset();
    check(bits(w, 503) == 0 && w.prev_pos == -1, "reset");
}

// ---- whole blocks -----------------------------------------------------------------------------------------------------

/// A file in the temporary directory while it is needed.
struct TempFile {
    std::string path = (std::filesystem::temp_directory_path() / ("ds41_dspine2_" + std::to_string(std::random_device{}()))).string();
    ~TempFile() {
        std::error_code e;
        std::filesystem::remove(path, e);
    }
};

/// BF16 rows as IQ4_NL: the largest value of each 32 at an end of the codebook, the others at its nearest entry.
std::vector<uint8_t> iq4_nl(const std::vector<uint16_t>& v) {
    static const float book[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::array<uint8_t, 256> nearest;
    for (int i = 0; i < 256; ++i)
        nearest[(size_t) i] = (uint8_t) (std::min_element(book, book + 16, [&](float a, float b) {
                                             return std::fabs(a - (float) (i - 128)) < std::fabs(b - (float) (i - 128));
                                         }) - book);
    std::vector<uint8_t> out(v.size() / 32 * 18);
    for (size_t b = 0; b * 32 < v.size(); ++b) {
        float x[32], top = 0;
        for (size_t i = 0; i < 32; ++i) {
            x[i] = bf16_value(v[b * 32 + i]);
            if (std::fabs(x[i]) > std::fabs(top)) top = x[i];
        }
        const uint16_t d = half_bits(-top / 127);
        const float scale = half_value(d), inv = scale != 0 ? 1 / scale : 0;
        std::memcpy(&out[b * 18], &d, 2);
        for (size_t i = 0; i < 32; ++i)
            out[b * 18 + 2 + i % 16] |= (uint8_t) (nearest[(size_t) std::clamp((int) std::lround(x[i] * inv) + 128, 0, 255)] << (i / 16 * 4));
    }
    return out;
}

/// A stand-in for the target: its output matrix, token table, caches, and the rows a verify window hands over.
struct World {
    int V;
    std::vector<uint16_t> head, emb;
    Dev<uint16_t> d_head;
    TempFile temp;
    basalt::core::FileRange tokens;
    std::unique_ptr<Dev<uint8_t>> four_bit, ring[3], glob;
    std::unique_ptr<Dev<float>> aux, hl40;
    std::unique_ptr<Dev<int32_t>> idx32, idx36;

    World(int vocab, const std::string& weights) : V(vocab), head((size_t) vocab * kN), emb(head.size()), d_head(head.size()) {
        const size_t bytes = head.size() * sizeof(uint16_t);
        if (weights.empty()) {
            // a table of normals, indexed at random: fast, and rows differ
            Rng r(21);
            std::vector<uint16_t> table(1 << 16);
            for (uint16_t& v : table) v = bf16_bits(.02f * r.normal());
            for (size_t i = 0; i < head.size(); i += 4) {
                const uint64_t a = r.next(), b = r.next();
                for (size_t k = 0; k < 4; ++k) {
                    head[i + k] = table[(a >> (16 * k)) & 0xffff];
                    emb[i + k] = table[(b >> (16 * k)) & 0xffff];
                }
            }
            std::ofstream(temp.path, std::ios::binary).write(reinterpret_cast<const char*>(emb.data()), (std::streamsize) bytes);
            tokens = basalt::core::FileRange(temp.path, 0, bytes);
        } else {
            tokens = basalt::core::FileRange(weights + "/token_embd.bf16", 0, bytes);
            std::ifstream e(tokens.path, std::ios::binary), o(weights + "/output_weight.bf16", std::ios::binary);
            e.read(reinterpret_cast<char*>(emb.data()), (std::streamsize) bytes);
            o.read(reinterpret_cast<char*>(head.data()), (std::streamsize) bytes);
            if (!e || !o) {
                std::fprintf(stderr, "cannot read %s/{token_embd,output_weight}.bf16\n", weights.c_str());
                std::exit(1);
            }
        }
        need(cudaMemcpy(d_head.p, head.data(), bytes, cudaMemcpyHostToDevice), "the output matrix");
        four_bit = std::make_unique<Dev<uint8_t>>(iq4_nl(head));
    }

    /// Random caches of `rows` positions and what a window that commits them hands over.
    void random_rows(int rows) {
        Rng r(22);
        for (auto& p : ring) p = std::make_unique<Dev<uint8_t>>(random_fp8_rows(kDspine2Ring, r));
        glob = std::make_unique<Dev<uint8_t>>(random_fp4_rows((size_t) rows, r));
        aux = std::make_unique<Dev<float>>(r.normals((size_t) rows * 4 * kN, 0, 1));
        hl40 = std::make_unique<Dev<float>>(r.normals((size_t) rows * kN, 0, 1));
        std::vector<int32_t> a((size_t) kTopK, -1), b = a;
        for (int i = 0; i < std::min(rows / 2, kTopK); ++i) {
            a[(size_t) i] = 2 * i;
            b[(size_t) i] = i;
        }
        idx36 = std::make_unique<Dev<int32_t>>(a);
        idx32 = std::make_unique<Dev<int32_t>>(b);
    }
    Dspine2DraftContext ctx() const {
        Dspine2DraftContext c;
        for (int l = 0; l < 3; ++l) c.win_ring[l] = ring[l]->p;
        c.win_cap = (int) (ring[0]->n / kWinRowBytes);
        c.glob_kv = glob->p;
        c.glob_cap = (int64_t) (glob->n / kCompRowBytes);
        return c;
    }
    Dspine2StepInput rows(int w, int64_t pos0, int first, int n, bool ids) const {
        Dspine2StepInput c;
        c.window = w;
        c.pos0 = pos0;
        c.n_rows = n;
        c.d_aux = aux->p + (size_t) first * 4 * kN;
        c.d_hl40 = hl40->p + (size_t) first * kN;
        if (ids) {
            c.d_idx32 = idx32->p;
            c.d_idx36 = idx36->p;
        }
        return c;
    }
    /// The file's drafter with its first pass over the BF16 output matrix, or over four bits: the file's own shortlist
    /// matrix, else this world's.
    std::unique_ptr<Dspine2Drafter> drafter(const std::string& gguf, int windows, bool fast, Dspine2Drafter::Impl*& raw) const {
        auto i = std::make_unique<Dspine2Drafter::Impl>();
        raw = i.get();
        i->src.n_vocab = V;
        i->src.head = d_head.p;
        i->src.tokens = tokens;
        i->src.embedding_row = [this](int32_t id, float* out, std::string& err) {
            if (id < 0 || id >= V) {
                err = "token id out of range";
                return false;
            }
            for (int k = 0; k < kN; ++k) out[k] = bf16_value(emb[(size_t) id * kN + (size_t) k]);
            return true;
        };
        std::string err;
        if (!i->load(basalt::core::FileRange(gguf), windows, err)) {
            std::fprintf(stderr, "ds41_dspine2_parity: %s\n", err.c_str());
            std::exit(1);
        }
        if (!fast) i->shortlist = {};
        else if (!i->shortlist.p) i->shortlist = {four_bit->p, kIq4Nl};
        auto d = std::make_unique<Dspine2Drafter>(std::move(i));
        for (int w = 0; w < windows; ++w) (void) d->open_window();
        return d;
    }
};

void must(bool ok, const std::string& err) {
    if (ok) return;
    check(false, err);
    std::exit(1);
}

/// ms of the second pass alone: one slot's candidates, spread over the vocabulary, on BF16 rows and on Q6_K rows.
void time_cand_scores(const World& world) {
    Rng r(33);
    std::vector<uint8_t> q6((size_t) world.V * kN / 256 * 210);
    for (uint8_t& b : q6) b = (uint8_t) r.next();   // any codes: only the time counts
    std::vector<int32_t> ids(kDspine2CandCap);
    for (int32_t& id : ids) id = (int32_t) (r.next() % (uint64_t) world.V);
    Dev<uint8_t> d_q6(q6);
    Dev<int32_t> cand(ids);
    Dev<float> h(r.normals(kN, 0, 1)), score((size_t) kDspine2CandCap);
    double each[2] = {};
    for (const bool q6k : {false, true}) {
        const void* head = q6k ? (const void*) d_q6.p : (const void*) world.d_head.p;
        std::chrono::steady_clock::time_point t0;
        for (int i = -10; i < 1000; ++i) {
            if (i == 0) {
                need(cudaDeviceSynchronize(), "cand_scores");
                t0 = std::chrono::steady_clock::now();
            }
            dspine2_cand_scores(head, q6k, cand.p, 1, 0, h.p, 1, 0, 1, score.p, nullptr);
        }
        need(cudaDeviceSynchronize(), "cand_scores");
        each[q6k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 1000;
    }
    std::printf("ms of the candidate scores alone, %d rows of %d: BF16 %.4f, Q6_K %.4f\n", kDspine2CandCap, world.V,
                each[0], each[1]);
}

/// The tokens of a slot's shortlist.
std::set<int32_t> shortlist_of(const Dspine2Drafter::Impl& p, int row) {
    const std::vector<int32_t> v = fetch(p.cand + (size_t) row * kDspine2CandCap, kDspine2CandCap, p.st);
    std::set<int32_t> r(v.begin(), v.end());
    r.erase(-1);
    return r;
}

void block_tests() {
    std::printf("whole blocks on random weights\n");
    const int V = 16384, rows = 300, B = 8;
    World world(V, "");
    world.random_rows(rows);
    TempFile f;
    write_file(f.path, 8, V - 1, kIq4Nl);
    Dspine2Drafter::Impl* p = nullptr;
    const std::unique_ptr<Dspine2Drafter> d = world.drafter(f.path, 3, false, p);
    const Dspine2DraftContext ctx = world.ctx();
    std::string err;
    const auto h_base = [&](int first, int n) { return fetch(p->h_base + (size_t) first * kN, (size_t) n * kN, p->st); };
    const auto draft = [&](int w, int64_t pos, int n, const DsparkDrawMeta* m = nullptr) {
        DsparkDraft o;
        must(d->draft_begin(w, 1234, pos, n, ctx, err, m) && d->draft_end(o, err), err);
        return o;
    };
    const auto same_tokens = [](const DsparkDraft& a, const DsparkDraft& b, int n) {
        return std::equal(a.token, a.token + n, b.token) && std::equal(a.conf, a.conf + n, b.conf);
    };

    must(d->commit_rows(world.rows(0, 0, 0, rows, true), err), err);
    for (int at = 0, k = 1; at < rows; at += k, k = k % 16 + 1)
        must(d->commit_rows(world.rows(1, at, at, std::min(k, rows - at), at + k >= rows), err), err);
    const size_t ring = (size_t) kStages * kDspine2Ring * kLatent;
    const auto own_rows = [&](int w) {
        const std::vector<uint16_t> v = fetch(p->own + (size_t) w * ring, ring, p->st);
        std::vector<float> f;
        for (int l = 0; l < kStages; ++l)
            for (int64_t q = rows - kDspine2Win; q < rows; ++q)
                for (int c = 0; c < kLatent; ++c)
                    f.push_back(bf16_value(v[((size_t) l * kDspine2Ring + (size_t) (q % kDspine2Ring)) * kLatent + (size_t) c]));
        return f;
    };
    check_close(own_rows(1), own_rows(0), 1e-3, "rows committed one window at a time or at once");
    check_close(fetch(p->prev + kN, kN, p->st), fetch(p->prev, kN, p->st), 1e-3, "the last fused row");

    const DsparkDraft a = draft(0, rows, B);
    const std::vector<float> h8 = h_base(0, B);
    check(compare(h8.data(), h8.data(), h8.size()).finite && a.n == B && !a.drawn && a.pos == rows && a.anchor == 1234, "a block of 8");
    check(std::all_of(a.token, a.token + B, [&](int32_t t) { return t >= 0 && t < V; }) &&
              std::all_of(a.conf, a.conf + B, [](float c) { return c > 0 && c <= 1; }), "tokens and confidences in range");
    const DsparkDraft again = draft(0, rows, B);
    check(same_tokens(a, again, B) && h_base(0, B) == h8, "the replayed graphs give the same bits");
    {   // a quantized token table has no BF16 rows to read: a drafter that decodes them drafts the same
        const basalt::core::FileRange file = std::exchange(world.tokens, {});
        Dspine2Drafter::Impl* unused = nullptr;
        const std::unique_ptr<Dspine2Drafter> e = world.drafter(f.path, 1, false, unused);
        world.tokens = file;
        DsparkDraft o;
        must(e->commit_rows(world.rows(0, 0, 0, rows, true), err) && e->draft_begin(0, 1234, rows, B, ctx, err) &&
                 e->draft_end(o, err), err);
        check(same_tokens(a, o, B), "a token table decoded row by row drafts the same as the BF16 one read");
    }
    for (int n : {1, 5}) {
        const DsparkDraft o = draft(0, rows, n);
        check_close(h_base(0, n), std::vector<float>(h8.begin(), h8.begin() + n * kN), 2e-2,
                    std::to_string(n) + " slots are the first of 8 (tokens " + (same_tokens(a, o, n) ? "equal" : "differ") + ")");
        check(o.n == n, "their number");
    }

    // sessions together: another window with the same rows, and one that lies elsewhere
    must(d->commit_rows(world.rows(2, 0, 0, 200, true), err), err);
    const DsparkDraft other = draft(2, 200, B);
    std::vector<float> want = h8;
    for (int k = 0; k < 2; ++k) {
        const std::vector<float> h = k == 0 ? h8 : (draft(2, 200, B), h_base(0, B));
        want.insert(want.end(), h.begin(), h.end());
    }
    DsparkBatchItem items[3];
    Dspine2DraftContext ctxs[3] = {ctx, ctx, ctx};
    DsparkDraft out[3];
    for (int w = 0; w < 3; ++w) {
        items[w].window = w;
        items[w].anchor = 1234;
        items[w].pos = w == 2 ? 200 : rows;
        items[w].n_out = w == 1 ? 5 : B;
    }
    must(d->draft_batch(items, ctxs, 3, out, err), err);
    check_close(h_base(0, 3 * B), want, 2e-2, std::string("three sessions at once (tokens ") +
                (same_tokens(out[0], a, B) && same_tokens(out[2], other, B) ? "equal)" : "differ)"));
    check(out[0].n == B && out[1].n == 5 && out[2].pos == 200, "their numbers and positions");

    DsparkDrawMeta m;
    m.temperature = 1.0f;
    m.seed = 99;
    const DsparkDraft x = draft(0, rows, B, &m), y = draft(0, rows, B, &m);
    bool good = x.drawn && same_tokens(x, y, B);
    for (int j = 0; j < B; ++j) {
        double sum = 0;
        bool in = false;
        for (int i = 0; i < kDsparkQMax; ++i) {
            sum += x.q_p[j][i];
            in = in || (x.q_ids[j][i] == x.token[j] && x.q_p[j][i] > 0);
        }
        good = good && in && std::fabs(sum - 1) < 1e-6 && x.conf[j] == x.q_p[j][0];
    }
    check(good, "drawn blocks: repeatable, from proposals that sum to 1");

    // the shortlists against the 1,024 best tokens of the BF16 output matrix, and the same block over four bits
    std::vector<std::set<int32_t>> best;
    for (int row = 0; row < B; ++row) {
        std::vector<std::pair<float, int32_t>> y((size_t) V);
        for (int v = 0; v < V; ++v) {
            float a = 0;
            for (int i = 0; i < kN; ++i) a -= bf16_value(world.head[(size_t) v * kN + (size_t) i]) * h8[(size_t) row * kN + (size_t) i];
            y[(size_t) v] = {a, v};
        }
        std::nth_element(y.begin(), y.begin() + kDspine2TopK, y.end());
        best.emplace_back();
        for (int i = 0; i < kDspine2TopK; ++i) best.back().insert(y[(size_t) i].second);
    }
    Dspine2Drafter::Impl* p4 = nullptr;
    const std::unique_ptr<Dspine2Drafter> d4 = world.drafter(f.path, 3, true, p4);
    must(d4->commit_rows(world.rows(0, 0, 0, rows, true), err) && d4->commit_rows(world.rows(1, 0, 0, rows, true), err) &&
             d4->commit_rows(world.rows(2, 0, 0, 200, true), err), err);
    (void) draft(0, rows, B);
    DsparkDraft o4;
    must(d4->draft_begin(0, 1234, rows, B, ctx, err) && d4->draft_end(o4, err), err);
    for (const bool fast : {false, true}) {
        size_t common = 0;
        for (int row = 0; row < B; ++row)
            for (int32_t t : shortlist_of(fast ? *p4 : *p, row)) common += best[(size_t) row].count(t);
        const double share = (double) common / (B * kDspine2TopK);
        char text[120];
        std::snprintf(text, sizeof text, "the %s shortlist holds %.1f%% of the 1,024 best tokens", fast ? "4-bit" : "BF16", 100 * share);
        check(share > (fast ? .7 : .93), text);
    }
    must(d4->draft_batch(items, ctxs, 3, out, err), err);
    check(out[0].token[0] == o4.token[0], "the 4-bit shortlist of 24 columns");

    // rewinds and restored chats: what is not known is left out, and nothing breaks
    d->forget_from(0, 250);
    (void) draft(0, 250, B);
    check(p->h_meta[0].prev_valid == 0 && compare(h_base(0, B).data(), h8.data(), (size_t) B * kN).finite, "after a rewind");
    d->reset(0);
    for (int64_t pos : {(int64_t) 0, (int64_t) 3, (int64_t) rows}) {
        (void) draft(0, pos, B);
        check(compare(h_base(0, B).data(), h8.data(), (size_t) B * kN).finite, "a window that knows nothing, position " + std::to_string(pos));
    }
    check(!d->draft_end(o4, err) && !d->draft_begin(7, 1, 5, B, ctx, err), "calls out of order are refused");
}

// ---- a golden block of eval_dspine2.py --------------------------------------------------------------------------------

struct Fixture {
    std::string dir;
    std::map<std::string, std::pair<std::string, std::vector<size_t>>> arrays;   // kind, shape
    explicit Fixture(const std::string& d) : dir(d) {
        std::ifstream f(dir + "/manifest.txt");
        for (std::string line; std::getline(f, line);) {
            std::istringstream l(line);
            std::string name, kind;
            l >> name >> kind;
            auto& a = arrays[name];
            a.first = kind;
            for (size_t n; l >> n;) a.second.push_back(n);
        }
    }
    template <class T>
    std::vector<T> get(const std::string& name) const {
        const auto it = arrays.find(name);
        size_t n = it == arrays.end() ? 0 : 1;
        if (n)
            for (size_t k : it->second.second) n *= k;
        std::vector<T> v(n);
        std::ifstream f(dir + "/" + name + ".bin", std::ios::binary);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * sizeof(T)));
        if (!n || !f) {
            std::fprintf(stderr, "fixture: cannot read %s\n", name.c_str());
            std::exit(1);
        }
        return v;
    }
};

int vocab_of(const std::string& weights) {
    std::error_code e;
    const auto bytes = std::filesystem::file_size(weights + "/output_weight.bf16", e);
    if (e) {
        std::fprintf(stderr, "no %s/output_weight.bf16\n", weights.c_str());
        std::exit(1);
    }
    return (int) (bytes / (2 * (uint64_t) kN));
}

void fixture_tests(const std::string& dir, const std::string& gguf, const std::string& weights) {
    std::printf("the golden block %s\n", dir.c_str());
    const Fixture f(dir);
    World world(vocab_of(weights), weights);
    Dspine2Drafter::Impl* p = nullptr;
    auto d = world.drafter(gguf, 1, false, p);
    const int32_t anchor = f.get<int32_t>("anchor")[0];
    const int64_t pos = f.get<int64_t>("pos")[0], pos0 = f.get<int64_t>("commit_pos0")[0];
    const int B = std::min(f.get<int32_t>("block")[0], p->meta.block), n = (int) (pos - pos0);
    const char* rings[3] = {"win37", "win38", "win39"};
    for (int l = 0; l < 3; ++l) world.ring[l] = std::make_unique<Dev<uint8_t>>(f.get<uint8_t>(rings[l]));
    world.glob = std::make_unique<Dev<uint8_t>>(f.get<uint8_t>("glob20"));
    world.aux = std::make_unique<Dev<float>>(f.get<float>("aux"));
    world.hl40 = std::make_unique<Dev<float>>(f.get<float>("hl40"));
    world.idx32 = std::make_unique<Dev<int32_t>>(f.get<int32_t>("idx32"));
    world.idx36 = std::make_unique<Dev<int32_t>>(f.get<int32_t>("idx36"));
    std::string err;
    must(d->commit_rows(world.rows(0, pos0, 0, n, true), err), err);

    const std::vector<float> fused = f.get<float>("fused"), own = f.get<float>("own_swa");
    check_close(fetch(p->prev, kN, p->st), std::vector<float>(fused.end() - kN, fused.end()), .02, "fused, the last row");
    std::vector<float> got, want;
    const std::vector<uint16_t> ring = fetch(p->own, (size_t) kStages * kDspine2Ring * kLatent, p->st);
    for (int64_t q = std::max(pos0, pos - kDspine2Win); q < pos; ++q)
        for (int l = 0; l < kStages; ++l)
            for (int c = 0; c < kLatent; ++c) {
                got.push_back(bf16_value(ring[((size_t) l * kDspine2Ring + (size_t) (q % kDspine2Ring)) * kLatent + (size_t) c]));
                want.push_back(own[((size_t) (q - pos0) * kStages + (size_t) l) * kLatent + (size_t) c]);
            }
    check_close(got, want, .03, "own_swa");

    // the block through its graphs, then again piece by piece
    DsparkDraft g;
    must(d->draft_begin(0, anchor, pos, B, world.ctx(), err) && d->draft_end(g, err), err);
    const auto near = [&](const char* name, const float* have, size_t vals, double limit) {
        std::vector<float> w = f.get<float>(name);
        w.resize(vals);
        check_close(fetch(have, vals, p->st), w, limit, name);
    };
    near("h_base", p->h_base, (size_t) B * kN, .1);
    p->run_entry(1, B);
    near("entry", p->cur, (size_t) B * kN, .03);
    const char* stages[kStages] = {"stage0", "stage1", "stage2"};
    for (int l = 0; l < kStages; ++l) {
        p->run_stage(l, 1, B);
        near(stages[l], p->x, (size_t) B * 4 * kN, .1);
    }
    const std::vector<int32_t> cand = f.get<int32_t>("cand_ids"), greedy = f.get<int32_t>("greedy_tokens");
    const std::vector<float> logits = f.get<float>("tail_logits");
    const size_t K = cand.size() / f.get<int32_t>("block")[0];
    for (const bool fast : {false, true}) {
        const std::string who = fast ? "4-bit shortlist: " : "BF16 shortlist: ";
        if (fast) {
            d.reset();
            d = world.drafter(gguf, 1, true, p);
            must(d->commit_rows(world.rows(0, pos0, 0, n, true), err), err);
        }
        must(d->draft_begin(0, anchor, pos, B, world.ctx(), err) && d->draft_end(g, err), err);
        size_t common = 0;
        std::vector<float> have, wanted;
        int same = 0;
        bool prefix = true;
        for (int j = 0; j < B; ++j) {
            p->run_tail(1, j + 1);   // leaves slot j's scores
            const std::vector<int32_t> ids = fetch(p->cand + (size_t) j * kDspine2CandCap, kDspine2CandCap, p->st);
            const std::vector<float> sc = fetch(p->score, kDspine2CandCap, p->st);
            std::map<int32_t, float> mine;
            for (size_t i = 0; i < ids.size(); ++i)
                if (ids[i] >= 0) mine[ids[i]] = sc[i];
            for (size_t i = 0; i < K; ++i)
                if (const auto it = mine.find(cand[(size_t) j * K + i]); it != mine.end()) {
                    ++common;
                    if (!prefix) continue;   // the golden scores follow the golden tokens
                    have.push_back(it->second);
                    wanted.push_back(logits[(size_t) j * K + i]);
                }
            prefix = prefix && g.token[j] == greedy[(size_t) j];
            same += prefix;
            std::printf("    slot %d: token %d, golden %d, confidence %.4f\n", j, g.token[j], greedy[(size_t) j], g.conf[j]);
        }
        const double share = (double) common / (double) ((size_t) B * K);
        check(share > (fast ? .85 : .93), who + std::to_string(100 * share) + "% of the golden candidates");
        check_close(have, wanted, .05, who + "scores while the tokens agree");
        check(same > 0, who + std::to_string(same) + " of " + std::to_string(B) + " greedy tokens before the first difference");
    }
    DsparkDrawMeta m;
    m.temperature = 1.0f;
    m.seed = 7;
    must(d->draft_begin(0, anchor, pos, B, world.ctx(), err, &m) && d->draft_end(g, err), err);
    double worst = 0;
    float lo = 1, hi = 0;
    for (int j = 0; j < B; ++j) {
        double sum = 0;
        for (float q : g.q_p[j]) sum += q;
        worst = std::max(worst, std::fabs(sum - 1));
        lo = std::min(lo, g.conf[j]);
        hi = std::max(hi, g.conf[j]);
    }
    char text[120];
    std::snprintf(text, sizeof text, "drawn: proposals sum to 1 within %.2g, confidence %.4f to %.4f", worst, lo, hi);
    check(worst < 1e-6 && lo > 0 && hi <= 1, text);
}

// ---- time -------------------------------------------------------------------------------------------------------------

void time_blocks(std::string gguf, const std::string& weights) {
    std::unique_ptr<TempFile> f;
    const int V = weights.empty() ? 129280 : vocab_of(weights), rows = 4096, rounds = 100;
    if (gguf.empty()) {
        f = std::make_unique<TempFile>();
        gguf = f->path;
        write_file(gguf, 64, V - 1);
    }
    World world(V, weights);
    world.random_rows(rows);
    std::string err;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("ms per block, mean of %d: a commit of 4 rows, stages, shortlist, tail, begin to end\n", rounds);
    for (const bool fast : {false, true}) {
        Dspine2Drafter::Impl* p = nullptr;
        const auto d = world.drafter(gguf, 1, fast, p);
        must(d->commit_rows(world.rows(0, 0, 0, rows, true), err), err);
        std::printf("  the %s shortlist, %.2f GiB on the card\n", fast ? "4-bit" : "BF16", (double) d->device_bytes() / 1073741824.0);
        for (int B : {5, 8}) {
            if (B > p->meta.block) break;
            for (const bool drawn : {false, true}) {
                DsparkDrawMeta m;   // what a chat at temperature 1 sends: no top_k, no top_p
                m.temperature = 1.0f;
                m.top_k = 0;
                double commit = 0, whole = 0;
                for (int i = -10; i < rounds; ++i) {
                    if (i == 0) {
                        commit = whole = p->ms_stages = p->ms_shortlist = p->ms_tail = 0;
                        p->blocks = 0;
                    }
                    const auto t0 = now();
                    must(d->commit_rows(world.rows(0, rows - 4, rows - 4, 4, true), err), err);
                    need(cudaStreamSynchronize(p->st), "a commit");
                    const auto t1 = now();
                    DsparkDraft o;
                    m.seed = (uint64_t) (i + 11);
                    must(d->draft_begin(0, 1234, rows, B, world.ctx(), err, drawn ? &m : nullptr) && d->draft_end(o, err), err);
                    commit += ms(t0, t1);
                    whole += ms(t1, now());
                }
                const double n = (double) p->blocks;
                std::printf("    %d drafts %s  commit %.3f  stages %.3f  shortlist %.3f  tail %.3f  total %.3f\n", B, drawn ? "T=1   " : "greedy", commit / n, p->ms_stages / n, p->ms_shortlist / n,
                            p->ms_tail / n, whole / n);
            }
        }
    }
    time_cand_scores(world);
}

}  // namespace

int main(int argc, char** argv) {
    std::string fixture, gguf, weights;
    bool cpu = false, timing = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        std::string* v = a == "--fixture" ? &fixture : a == "--gguf" ? &gguf : a == "--weights" ? &weights : nullptr;
        if (v && i + 1 < argc) *v = argv[++i];
        else if (a == "--cpu") cpu = true;
        else if (a == "--time") timing = true;
        else {
            std::fprintf(stderr, "usage: ds41_dspine2_parity [[--cpu] [--gguf F] | --time [--gguf F --weights DIR] | --fixture DIR --gguf F --weights DIR]\n");
            return 2;
        }
    }
    if (!fixture.empty() && (gguf.empty() || weights.empty())) {
        std::fprintf(stderr, "--fixture needs --gguf and --weights\n");
        return 2;
    }
    if (fixture.empty() && !timing) {
        contract_tests();
        if (!gguf.empty()) file_test(gguf);
        window_tests();
        union_reference_tests();
    }
    int cards = 0;
    if (!cpu && (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1)) std::printf("no GPU: the rest is skipped\n");
    if (cards > 0) {
        cudaStream_t s = nullptr;
        need(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "a stream");
        if (!fixture.empty()) fixture_tests(fixture, gguf, weights);
        else if (!timing) {
            kernel_tests(s);
            block_tests();
        }
        if (timing) time_blocks(gguf, weights);
        cudaStreamDestroy(s);
    } else if (!fixture.empty() || timing) {
        return 77;
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : !cpu && cards < 1 ? 77 : 0;   // without --cpu, a run that skipped the GPU half is a skip
}
