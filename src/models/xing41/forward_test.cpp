// src/models/xing41/forward_test.cpp - CacheLayout sizing check + end-to-end GPU forward & parity harness.
#include "basalt/core/loader.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/model.hpp"
#include "models/xing41/session.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::models::xing41;

namespace {

bool fail(const char* msg) {
    std::printf("FAIL: %s\n", msg);
    return false;
}

bool test_cache_layout_sizing() {
    Geometry g;
    g.n_layers = 45;
    g.kv_lora = 512;
    g.qk_rope = 64;
    g.idx_dim = 128;
    g.indexer_types.assign(45, 0);
    for (int l : {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}) g.indexer_types[(size_t) l] = 1;
    if (g.num_full_indexers() != 12) return fail("expected 12 full indexers on release geometry");

    const CacheLayout fp8 = CacheLayout::from_geo(g, true);
    if (fp8.kv_row_bytes() != 656) return fail("expected 656 B/row for FP8 MLA KV");
    if (fp8.idx_row_bytes() != 68) return fail("expected 68 B/row for MXFP4 Indexer K");
    const uint64_t expected_128k_fp8 = 45ull * 131072ull * 656ull + 12ull * 131072ull * 68ull;
    if (fp8.total_bytes(131072) != expected_128k_fp8) return fail("128K FP8 cache sizing mismatch");

    const CacheLayout fp16 = CacheLayout::from_geo(g, false);
    if (fp16.kv_row_bytes() != 1152) return fail("expected 1152 B/row for FP16 MLA KV");
    if (fp16.idx_row_bytes() != 256) return fail("expected 256 B/row for FP16 Indexer K");
    return true;
}

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

bool run_pack(const std::string& pack_path, const std::string& kv_mode, const std::vector<int32_t>& prompt,
              int n_decode, int diag_tier_vram, const std::string& dump_path) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("xing41_forward_test: no CUDA device, skipping GPU pack run\n");
        return true;
    }

    XingModel model;
    basalt::model::LoadRequest req;
    req.paths = {pack_path};
    req.kv = kv_mode;
    req.max_context = 512;
    req.diag_tier_vram = diag_tier_vram;

    basalt::core::LoadPlan reads;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
    basalt::model::Result res = model.plan(req, reads, sessions);
    if (!res.ok()) {
        std::printf("FAIL: model.plan: %s\n", res.message.c_str());
        return false;
    }
    basalt::core::Loader loader;
    std::string err;
    if (!loader.prepare({0}, err) || !loader.run(reads, err)) {
        std::printf("FAIL: loader: %s\n", err.c_str());
        return false;
    }
    res = model.attach(req, sessions);
    if (!res.ok()) {
        std::printf("FAIL: model.attach: %s\n", res.message.c_str());
        return false;
    }
    if (sessions.size() != 1) return fail("expected 1 session");

    basalt::model::ModelSession& sess = *sessions[0];
    const int n_vocab = (int) model.desc().n_vocab;

    auto run_once = [&](std::vector<float>& all_logits, std::vector<int32_t>& picks) -> bool {
        all_logits.clear();
        picks.clear();
        std::vector<float> row((size_t) n_vocab);
        int32_t next_tok = -1;

        // Prefill prompt[0..n-2], then decode last prompt token so logits come from full prompt.
        if (prompt.size() > 1) {
            basalt::model::PrefillRequest pr;
            pr.tokens = prompt.data();
            pr.n_tokens = (int) prompt.size() - 1;
            pr.pos = 0;
            pr.total_tokens = (int) prompt.size();
            basalt::model::Result r = sess.prefill_chunk(pr);
            if (!r.ok()) {
                std::printf("FAIL: prefill_chunk: %s\n", r.message.c_str());
                return false;
            }
            sess.end_prompt();
        }

        basalt::model::DecodeRequest dr;
        dr.tokens = &prompt.back();
        dr.n_tokens = 1;
        dr.pos = (int64_t) prompt.size() - 1;
        dr.next_token = &next_tok;
        dr.logits = row.data();
        basalt::model::Result r = sess.decode_window(dr);
        if (!r.ok()) {
            std::printf("FAIL: decode_window (prompt last): %s\n", r.message.c_str());
            return false;
        }
        for (float v : row) {
            if (!std::isfinite(v)) return fail("non-finite prefill logit");
        }
        all_logits.insert(all_logits.end(), row.begin(), row.end());
        picks.push_back(next_tok);

        int64_t pos = (int64_t) prompt.size();
        for (int step = 0; step < n_decode; ++step) {
            int32_t cur = next_tok;
            basalt::model::DecodeRequest sdr;
            sdr.tokens = &cur;
            sdr.n_tokens = 1;
            sdr.pos = pos;
            sdr.next_token = &next_tok;
            sdr.logits = row.data();
            r = sess.decode_window(sdr);
            if (!r.ok()) {
                std::printf("FAIL: decode_window step %d: %s\n", step, r.message.c_str());
                return false;
            }
            for (float v : row) {
                if (!std::isfinite(v)) return fail("non-finite decode logit");
            }
            all_logits.insert(all_logits.end(), row.begin(), row.end());
            picks.push_back(next_tok);
            ++pos;
        }
        return true;
    };

    std::vector<float> logits1, logits2;
    std::vector<int32_t> picks1, picks2;
    if (!run_once(logits1, picks1)) return false;
    // Run a second time from pos=0 to verify cache reset determinism.
    if (!run_once(logits2, picks2)) return false;

    double max_diff = 0.0;
    for (size_t i = 0; i < logits1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs((double) logits1[i] - (double) logits2[i]));
    }
    const double reset_tol = (diag_tier_vram >= 0) ? 5e-3 : 1e-4;
    if (picks1 != picks2 || max_diff > reset_tol) {
        std::printf("FAIL: pos=0 reset non-deterministic (max_diff=%.6g)\n", max_diff);
        return false;
    }

    std::printf("xing41_forward_test: pack=%s kv=%s picks=[", pack_path.c_str(), kv_mode.c_str());
    for (size_t i = 0; i < picks1.size(); ++i) std::printf("%s%d", i ? "," : "", picks1[i]);
    std::printf("] reset_diff=%.3e info=(%s)\n", max_diff, sess.info_words().c_str());

    if (!dump_path.empty()) {
        std::ofstream f(dump_path, std::ios::binary);
        if (!f) return fail("cannot open dump path");
        const int32_t hdr[2] = {(int32_t) picks1.size(), n_vocab};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(picks1.data()), (std::streamsize) (picks1.size() * sizeof(int32_t)));
        f.write(reinterpret_cast<const char*>(logits1.data()), (std::streamsize) (logits1.size() * sizeof(float)));
        if (!f.good()) return fail("failed writing dump file");
    }
    return true;
}

bool write_synthetic_stq_v8_pack(const std::string& path) {
    using namespace basalt::core;
    const int n_layers = 3, n_dense = 1, E = 256, n_ff = 512, n_ff_exp = 128, V = 256;
    const int n_head = 8, q_lora = 128, kv_lora = 512, qk_nope = 128, qk_rope = 64, v_dim = 128;
    const int idx_heads = 8, idx_dim = 128, idx_top_k = 16, n_expert = 4, n_used = 2;
    const int rates[4] = {192, 196, 200, 219};  // PAIR1 W16 (n=24,32,40) + W18 (n=48)

    std::mt19937 rng(20261230);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    std::vector<uint8_t> gguf_sec, mtp_sec;
    std::ostringstream t_json, mtp_t_json;
    bool first_t = true, first_mt = true;

    auto add_f32 = [&](std::vector<uint8_t>& sec, std::ostringstream& js, bool& first, const std::string& name,
                       const std::vector<uint64_t>& shape, float val_override = NAN) {
        while (sec.size() % kTensorAlign) sec.push_back(0);
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        const uint64_t off = sec.size();
        const uint64_t bytes = n * 4;
        sec.resize(off + bytes);
        float* p = reinterpret_cast<float*>(sec.data() + off);
        for (uint64_t i = 0; i < n; ++i) p[i] = std::isnan(val_override) ? nd(rng) : val_override;
        if (!first) js << ",";
        first = false;
        js << "\"" << name << "\":{\"type_id\":0,\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) js << (i ? "," : "") << shape[i];
        js << "],\"offset\":" << off << ",\"bytes\":" << bytes << "}";
    };

    auto add_attn = [&](std::vector<uint8_t>& sec, std::ostringstream& js, bool& first, const std::string& pfx,
                        bool full_idx) {
        add_f32(sec, js, first, pfx + "attn_norm.weight", {(uint64_t) E}, 1.0f);
        add_f32(sec, js, first, pfx + "attn_q_a.weight", {(uint64_t) E, (uint64_t) q_lora});
        add_f32(sec, js, first, pfx + "attn_q_a_norm.weight", {(uint64_t) q_lora}, 1.0f);
        add_f32(sec, js, first, pfx + "attn_q_b.weight", {(uint64_t) q_lora, (uint64_t) (n_head * (qk_nope + qk_rope))});
        add_f32(sec, js, first, pfx + "attn_kv_a_mqa.weight", {(uint64_t) E, (uint64_t) (kv_lora + qk_rope)});
        add_f32(sec, js, first, pfx + "attn_kv_a_norm.weight", {(uint64_t) kv_lora}, 1.0f);
        add_f32(sec, js, first, pfx + "attn_kv_b.weight", {(uint64_t) kv_lora, (uint64_t) (n_head * (qk_nope + v_dim))});
        add_f32(sec, js, first, pfx + "attn_output.weight", {(uint64_t) (n_head * v_dim), (uint64_t) E});
        if (full_idx) {
            add_f32(sec, js, first, pfx + "indexer.wq_b.weight", {(uint64_t) q_lora, (uint64_t) (idx_heads * idx_dim)});
            add_f32(sec, js, first, pfx + "indexer.wk.weight", {(uint64_t) E, (uint64_t) idx_dim});
            add_f32(sec, js, first, pfx + "indexer.k_norm.weight", {(uint64_t) idx_dim}, 1.0f);
            add_f32(sec, js, first, pfx + "indexer.k_norm.bias", {(uint64_t) idx_dim}, 0.0f);
            add_f32(sec, js, first, pfx + "indexer.weights_proj.weight", {(uint64_t) E, (uint64_t) idx_heads});
        }
        add_f32(sec, js, first, pfx + "ffn_norm.weight", {(uint64_t) E}, 1.0f);
    };

    add_f32(gguf_sec, t_json, first_t, "token_embd.weight", {(uint64_t) E, (uint64_t) V});
    add_f32(gguf_sec, t_json, first_t, "output_norm.weight", {(uint64_t) E}, 1.0f);
    add_f32(gguf_sec, t_json, first_t, "output.weight", {(uint64_t) E, (uint64_t) V});
    for (int l = 0; l < n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        add_attn(gguf_sec, t_json, first_t, pfx, l != 2);
        if (l < n_dense) {
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_gate.weight", {(uint64_t) E, (uint64_t) n_ff});
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_up.weight", {(uint64_t) E, (uint64_t) n_ff});
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_down.weight", {(uint64_t) n_ff, (uint64_t) E});
        } else {
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_gate_inp.weight", {(uint64_t) E, (uint64_t) n_expert});
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_exp_probs_b", {(uint64_t) n_expert}, 0.0f);
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_gate_shexp.weight", {(uint64_t) E, (uint64_t) n_ff_exp});
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_up_shexp.weight", {(uint64_t) E, (uint64_t) n_ff_exp});
            add_f32(gguf_sec, t_json, first_t, pfx + "ffn_down_shexp.weight", {(uint64_t) n_ff_exp, (uint64_t) E});
        }
    }

    auto make_stq_blob = [&](int type) {
        const auto L = basalt::kernels::exl3_expert_layout(type, type, E, n_ff_exp);
        std::vector<uint8_t> b(L.bytes, 0);
        const size_t vec_off = L.bytes - basalt::kernels::cpu::exl3_vec_bytes(E, n_ff_exp);
        std::uniform_int_distribution<int> bd(0, 255);
        for (size_t i = 0; i < vec_off; ++i) b[i] = (uint8_t) bd(rng);
        // Set all six FP16 suh/svh vectors to small finite +/-0.125 (0x3000 / 0xb000) so outputs stay well-conditioned.
        for (size_t i = vec_off; i + 2 <= L.bytes; i += 2) {
            const uint16_t h = (bd(rng) & 1) ? 0x3000u : 0xb000u;
            std::memcpy(b.data() + i, &h, 2);
        }
        return b;
    };

    // Main experts section (# experts v8 mixed W16+W18 PAIR1)
    std::vector<uint8_t> exp_sec;
    std::ostringstream layout;
    layout << "# experts v8\n";
    uint64_t max_blob = 0;
    uint64_t blob_sz[4] = {};
    for (int e = 0; e < n_expert; ++e) {
        blob_sz[e] = basalt::kernels::exl3_expert_layout(rates[e], rates[e], E, n_ff_exp).bytes;
        max_blob = std::max(max_blob, blob_sz[e]);
    }
    for (int l = n_dense; l < n_layers; ++l) {
        const uint64_t l_off = exp_sec.size();
        layout << l << " " << rates[3] << " " << rates[3] << " " << l_off << " " << max_blob << " " << rates[3] << "\n";
        for (int e = 0; e < n_expert; ++e) {
            layout << "e " << l << " " << e << " " << rates[e] << " " << rates[e] << " " << rates[e] << " "
                   << blob_sz[e] << "\n";
            auto b = make_stq_blob(rates[e]);
            exp_sec.insert(exp_sec.end(), b.begin(), b.end());
        }
    }

    // Optional Layer-3 MTP section with v8 STQ-PAIR1 experts
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.enorm.weight", {(uint64_t) E}, 1.0f);
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.hnorm.weight", {(uint64_t) E}, 1.0f);
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.eh_proj.weight", {(uint64_t) (2 * E), (uint64_t) E});
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.shared_head_norm.weight", {(uint64_t) E}, 1.0f);
    add_attn(mtp_sec, mtp_t_json, first_mt, "mtp.", true);
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.ffn_gate_inp.weight", {(uint64_t) E, (uint64_t) n_expert});
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.ffn_exp_probs_b", {(uint64_t) n_expert}, 0.0f);
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.ffn_gate_shexp.weight", {(uint64_t) E, (uint64_t) n_ff_exp});
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.ffn_up_shexp.weight", {(uint64_t) E, (uint64_t) n_ff_exp});
    add_f32(mtp_sec, mtp_t_json, first_mt, "mtp.ffn_down_shexp.weight", {(uint64_t) n_ff_exp, (uint64_t) E});
    while (mtp_sec.size() % kTensorAlign) mtp_sec.push_back(0);
    const uint64_t mtp_exp_off = mtp_sec.size();
    for (int e = 0; e < n_expert; ++e) {
        auto b = make_stq_blob(rates[e]);
        mtp_sec.insert(mtp_sec.end(), b.begin(), b.end());
    }

    std::ostringstream meta;
    meta << "{\"arch\":\"xing41\",\"gguf_kv\":{"
         << "\"xing41.block_count\":" << n_layers << ",\"xing41.leading_dense_block_count\":" << n_dense
         << ",\"xing41.embedding_length\":" << E << ",\"xing41.feed_forward_length\":" << n_ff
         << ",\"xing41.vocab_size\":" << V << ",\"xing41.context_length\":512"
         << ",\"xing41.attention.head_count\":" << n_head << ",\"xing41.attention.q_lora_rank\":" << q_lora
         << ",\"xing41.attention.kv_lora_rank\":" << kv_lora << ",\"xing41.attention.qk_nope_head_dim\":" << qk_nope
         << ",\"xing41.attention.qk_rope_head_dim\":" << qk_rope << ",\"xing41.attention.v_head_dim\":" << v_dim
         << ",\"xing41.attention.indexer.head_count\":" << idx_heads
         << ",\"xing41.attention.indexer.head_dim\":" << idx_dim << ",\"xing41.attention.indexer.top_k\":" << idx_top_k
         << ",\"xing41.attention.indexer.types\":[1,1,0]"
         << ",\"xing41.expert_count\":" << n_expert << ",\"xing41.expert_used_count\":" << n_used
         << ",\"xing41.expert_shared_count\":1,\"xing41.expert_feed_forward_length\":" << n_ff_exp << "},"
         << "\"tensors\":{" << t_json.str() << "},"
         << "\"mtp\":{\"layer\":" << n_layers << ",\"tensors\":{" << mtp_t_json.str() << "},"
         << "\"experts\":{\"gu_type\":" << rates[3] << ",\"d_type\":" << rates[3]
         << ",\"n_expert\":" << n_expert << ",\"offset\":" << mtp_exp_off << ",\"blob_bytes\":" << max_blob
         << ",\"expert_gu_type\":[" << rates[0] << "," << rates[1] << "," << rates[2] << "," << rates[3] << "]"
         << ",\"expert_d_type\":[" << rates[0] << "," << rates[1] << "," << rates[2] << "," << rates[3] << "]"
         << ",\"expert_bytes\":[" << blob_sz[0] << "," << blob_sz[1] << "," << blob_sz[2] << "," << blob_sz[3]
         << "]}}}";

    const std::string meta_s = meta.str();
    const std::string lay_s = layout.str();
    struct Sec { std::string name; const uint8_t* data; uint64_t bytes; };
    const std::vector<Sec> secs = {
        {"meta", reinterpret_cast<const uint8_t*>(meta_s.data()), meta_s.size()},
        {"experts.layout", reinterpret_cast<const uint8_t*>(lay_s.data()), lay_s.size()},
        {"gguf", gguf_sec.data(), gguf_sec.size()},
        {"experts", exp_sec.data(), exp_sec.size()},
        {"mtp", mtp_sec.data(), mtp_sec.size()},
    };

    auto align_up = [](uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); };
    uint64_t cur = kSectionAlign;
    std::vector<SectionEntry> entries(secs.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        std::memset(&entries[i], 0, sizeof(SectionEntry));
        std::strncpy(entries[i].name, secs[i].name.c_str(), sizeof(entries[i].name) - 1);
        entries[i].offset = cur;
        entries[i].bytes = secs[i].bytes;
        cur = align_up(cur + secs[i].bytes, kSectionAlign);
    }
    FileHeader hdr{};
    std::memcpy(hdr.magic, kModelMagic, 8);
    hdr.version = kModelVersionV2;
    hdr.n_sections = (uint32_t) secs.size();
    hdr.file_bytes = cur;

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    std::vector<uint8_t> head(kHeaderBytes, 0);
    std::memcpy(head.data(), &hdr, sizeof(hdr));
    std::memcpy(head.data() + sizeof(hdr), entries.data(), entries.size() * sizeof(SectionEntry));
    f.write(reinterpret_cast<const char*>(head.data()), (std::streamsize) head.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        f.seekp((std::streamoff) entries[i].offset);
        f.write(reinterpret_cast<const char*>(secs[i].data), (std::streamsize) secs[i].bytes);
    }
    if ((uint64_t) f.tellp() < cur) {
        f.seekp((std::streamoff) (cur - 1));
        const char z = 0;
        f.write(&z, 1);
    }
    return f.good();
}

bool test_synthetic_stq_v8_parity() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return true;

    const std::string pack_path = "/tmp/xing41_synth_stq_v8_test.basalt";
    if (!write_synthetic_stq_v8_pack(pack_path)) return fail("failed writing synthetic STQ v8 pack");
    struct Unlink {
        std::string p;
        ~Unlink() { std::remove(p.c_str()); }
    } cleanup{pack_path};

    auto eval_mode = [&](int diag_vram, bool frozen, bool use_prefill, basalt::program::GpuMode gmode,
                         std::vector<float>& out_logits, std::vector<int32_t>& picks,
                         std::vector<int32_t>& mtp_drafts) -> bool {
        XingModel model;
        basalt::model::LoadRequest req;
        req.paths = {pack_path};
        req.kv = "fp16";
        req.max_context = 256;
        req.diag_tier_vram = diag_vram;
        req.diag_tier_frozen = frozen;
        req.spec = 4;
        req.draft = true;
        req.gpus.mode = gmode;
        if (gmode == basalt::program::GpuMode::Peer || gmode == basalt::program::GpuMode::Split) {
            basalt::model::GpuCards::Card c0{}, c1{};
            c0.device = 0; c0.index = 0; c0.free = 16ull << 30;
            c1.device = 1; c1.index = 1; c1.free = 16ull << 30;
            req.gpus.cards.push_back(c0);
            req.gpus.cards.push_back(c1);
            req.gpus.given = {0.5, 0.5};
        }

        basalt::core::LoadPlan reads;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
        if (auto r = model.plan(req, reads, sessions); !r.ok()) {
            std::printf("FAIL: stq plan failed: %s\n", r.message.c_str());
            return false;
        }
        basalt::core::Loader loader;
        std::string err;
        std::vector<int> devs = (gmode == basalt::program::GpuMode::One) ? std::vector<int>{0} : std::vector<int>{0, 1};
        if (!loader.prepare(devs, err) || !loader.run(reads, err)) {
            std::printf("FAIL: stq loader failed: %s\n", err.c_str());
            return false;
        }
        if (auto r = model.attach(req, sessions); !r.ok()) {
            std::printf("FAIL: stq attach failed: %s\n", r.message.c_str());
            return false;
        }
        if (!model.has_stq_layers() || !model.mtp_is_stq()) return fail("expected STQ main + MTP flags");

        basalt::model::ModelSession& sess = *sessions[0];
        const int V = (int) model.desc().n_vocab;
        // 72 prompt tokens ensures PromptMoe::routed_stq runs BOTH > 16-row cuBLAS GEMM, <= 16-row fused, and StqPeerPrefill (T >= 64).
        const int plen = 72;
        std::vector<int32_t> prompt((size_t) plen);
        for (int i = 0; i < plen; ++i) prompt[(size_t) i] = (i * 11 + 5) % V;
        out_logits.resize((size_t) V);
        picks.clear();

        if (use_prefill) {
            basalt::model::PrefillRequest pr;
            pr.tokens = prompt.data();
            pr.n_tokens = plen - 1;
            pr.pos = 0;
            pr.total_tokens = plen;
            if (auto r = sess.prefill_chunk(pr); !r.ok()) {
                std::printf("FAIL: stq prefill_chunk failed: %s\n", r.message.c_str());
                return false;
            }
            sess.end_prompt();
        } else {
            for (int i = 0; i < plen - 1; ++i) {
                int32_t tok = prompt[(size_t) i], dummy = 0;
                basalt::model::DecodeRequest dr;
                dr.tokens = &tok;
                dr.n_tokens = 1;
                dr.pos = i;
                dr.next_token = &dummy;
                if (auto r = sess.decode_window(dr); !r.ok()) {
                    std::printf("FAIL: stq seq decode failed: %s\n", r.message.c_str());
                    return false;
                }
            }
        }

        int32_t next_tok = -1;
        basalt::model::DecodeRequest dr;
        dr.tokens = &prompt.back();
        dr.n_tokens = 1;
        dr.pos = plen - 1;
        dr.next_token = &next_tok;
        dr.logits = out_logits.data();
        if (auto r = sess.decode_window(dr); !r.ok()) {
            std::printf("FAIL: stq final decode failed: %s\n", r.message.c_str());
            return false;
        }
        picks.push_back(next_tok);

        // Exercise Layer-3 MTP STQ-PAIR1 v8 draft_chain
        mtp_drafts.assign(3, -1);
        float conf[3] = {};
        int nd = 0;
        if (!sess.draft_begin(next_tok, plen, 3).ok()) return fail("stq mtp draft_begin failed");
        if (!sess.draft_end(mtp_drafts.data(), conf, 3, nd, {}).ok()) return fail("stq mtp draft_end failed");
        mtp_drafts.resize((size_t) nd);

        // Exercise 4-row verify window
        int32_t win[4] = {next_tok, nd > 0 ? mtp_drafts[0] : 1, nd > 1 ? mtp_drafts[1] : 2, nd > 2 ? mtp_drafts[2] : 3};
        int32_t rtoks[4] = {};
        basalt::model::DecodeRequest wdr;
        wdr.tokens = win;
        wdr.n_tokens = 4;
        wdr.pos = plen;
        wdr.row_tokens = rtoks;
        if (!sess.decode_window(wdr).ok()) return fail("stq 4-row verify window failed");
        for (int i = 0; i < 4; ++i) picks.push_back(rtoks[i]);
        return true;
    };

    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    std::vector<float> log_gpu, log_cpu, log_prefill;
    std::vector<int32_t> pk_gpu, pk_cpu, pk_prefill, dr_gpu, dr_cpu, dr_prefill;
    if (!eval_mode(/*diag_vram=*/4, /*frozen=*/true, /*use_prefill=*/false, basalt::program::GpuMode::One, log_gpu, pk_gpu, dr_gpu)) return false;
    if (!eval_mode(/*diag_vram=*/2, /*frozen=*/true, /*use_prefill=*/false, basalt::program::GpuMode::One, log_cpu, pk_cpu, dr_cpu)) return false;
    if (!eval_mode(/*diag_vram=*/4, /*frozen=*/true, /*use_prefill=*/true, basalt::program::GpuMode::One, log_prefill, pk_prefill, dr_prefill)) return false;

    const double d_gpu_cpu = rel_l2(log_gpu, log_cpu);
    const double d_prefill = rel_l2(log_prefill, log_gpu);
    std::printf("  stq_v8_parity (1-GPU): gpu_vs_mixed_cpu rel_l2=%.3e prefill_vs_seq rel_l2=%.3e drafts=%zu (match=%d) picks_match=(%d,%d)\n",
                d_gpu_cpu, d_prefill, dr_gpu.size(), (int) (dr_gpu == dr_cpu), (int) (pk_gpu == pk_cpu),
                (int) (pk_prefill == pk_gpu));
    if (d_gpu_cpu > 1e-2) return fail("STQ v8 GPU vs CPU logits rel_l2 > 1e-2");
    if (d_prefill > 2e-2) return fail("STQ v8 prefill vs sequential decode logits rel_l2 > 2e-2");
    if (dr_gpu.empty() || dr_gpu != dr_cpu) return fail("STQ v8 MTP draft_chain mismatch between GPU and CPU");

    if (ndev >= 2) {
        std::vector<float> log_peer, log_split;
        std::vector<int32_t> pk_peer, pk_split, dr_peer, dr_split;
        if (!eval_mode(/*diag_vram=*/2, /*frozen=*/true, /*use_prefill=*/true, basalt::program::GpuMode::Peer, log_peer, pk_peer, dr_peer)) return false;
        if (!eval_mode(/*diag_vram=*/2, /*frozen=*/true, /*use_prefill=*/true, basalt::program::GpuMode::Split, log_split, pk_split, dr_split)) return false;
        const double d_peer = rel_l2(log_peer, log_gpu);
        const double d_split = rel_l2(log_split, log_gpu);
        std::printf("  stq_v8_parity (2-GPU): peer_prefill rel_l2=%.3e split_prefill rel_l2=%.3e picks_match=(%d,%d)\n",
                    d_peer, d_split, (int) (pk_peer == pk_gpu), (int) (pk_split == pk_gpu));
        if (d_peer > 2e-2) return fail("STQ v8 2-GPU peer prefill rel_l2 > 2e-2");
        if (d_split > 2e-2) return fail("STQ v8 2-GPU split prefill rel_l2 > 2e-2");
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (!test_cache_layout_sizing()) return 1;
    if (!test_synthetic_stq_v8_parity()) return 1;

    std::string pack_path;
    std::string kv_mode = "fp16";
    std::string dump_path;
    std::vector<int32_t> prompt;
    int n_decode = 4;
    int diag_tier_vram = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) {
            kv_mode = argv[++i];
        } else if (a == "--dump-logits" && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = parse_csv_ids(argv[++i]);
        } else if (a == "--decode" && i + 1 < argc) {
            n_decode = std::atoi(argv[++i]);
        } else if (a == "--diag-tier-vram" && i + 1 < argc) {
            diag_tier_vram = std::atoi(argv[++i]);
        } else if (pack_path.empty()) {
            pack_path = a;
        }
    }

    if (prompt.empty()) {
        for (int i = 0; i < 24; ++i) prompt.push_back(10 + i * 7);
    }

    if (!pack_path.empty()) {
        if (!run_pack(pack_path, kv_mode, prompt, n_decode, diag_tier_vram, dump_path)) return 1;
    }

    std::printf("xing41_forward_test: ok\n");
    return 0;
}
