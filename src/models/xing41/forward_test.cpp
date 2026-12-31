// src/models/xing41/forward_test.cpp - CacheLayout sizing check + end-to-end GPU forward & parity harness.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/model/memory_plan.hpp"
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

bool write_synthetic_stq_v8_pack(const std::string& path, int dense_stq_mode = 0) {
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

    // Optional meta.dense_stq section:
    //   mode 1: mixed W16 n40 + W18 n56 PAIR1 across Dense MLP, Attention, Shared Experts & MTP.
    //   mode 2: shared_experts-only (n_ff_exp=128 < 2*E=512) to verify sc.max_k >= 2*gate.K decode scratch sizing.
    std::vector<uint8_t> dstq_sec;
    std::ostringstream dstq_json;
    if (dense_stq_mode > 0) {
        std::uniform_int_distribution<int> bd(0, 255);
        bool first_ds = true;
        auto add_dstq = [&](const std::string& name, uint64_t in_d, uint64_t out_d, int tid, int rate_n) {
            while (dstq_sec.size() % 256) dstq_sec.push_back(0);
            const uint64_t off = dstq_sec.size();
            const uint64_t tr_b = (out_d * in_d * (uint64_t) rate_n) / 128ull;
            const uint64_t tot_b = tr_b + 2ull * in_d + 2ull * out_d;
            dstq_sec.resize(off + tot_b);
            for (uint64_t i = 0; i < tr_b; ++i) dstq_sec[off + i] = (uint8_t) bd(rng);
            for (uint64_t i = tr_b; i + 2 <= tot_b; i += 2) {
                const uint16_t h = (bd(rng) & 1) ? 0x3000u : 0xb000u;
                std::memcpy(dstq_sec.data() + off + i, &h, 2);
            }
            if (!first_ds) dstq_json << ",";
            first_ds = false;
            dstq_json << "\"" << name << "\":{\"type_id\":" << tid << ",\"in\":" << in_d << ",\"out\":" << out_d
                      << ",\"offset\":" << off << "}";
        };
        if (dense_stq_mode == 1) {
            add_dstq("blk.0.ffn_gate.weight", (uint64_t) E, (uint64_t) n_ff, 200, 40);
            add_dstq("blk.0.ffn_up.weight", (uint64_t) E, (uint64_t) n_ff, 223, 56);
            add_dstq("blk.0.ffn_down.weight", (uint64_t) n_ff, (uint64_t) E, 223, 56);
            add_dstq("blk.1.attn_q_b.weight", (uint64_t) q_lora, (uint64_t) (n_head * (qk_nope + qk_rope)), 223, 56);
            add_dstq("blk.1.attn_output.weight", (uint64_t) (n_head * v_dim), (uint64_t) E, 200, 40);
            add_dstq("blk.2.attn_q_b.weight", (uint64_t) q_lora, (uint64_t) (n_head * (qk_nope + qk_rope)), 223, 56);
            add_dstq("blk.2.attn_output.weight", (uint64_t) (n_head * v_dim), (uint64_t) E, 200, 40);
        }
        add_dstq("blk.1.ffn_gate_shexp.weight", (uint64_t) E, (uint64_t) n_ff_exp, 200, 40);
        add_dstq("blk.1.ffn_up_shexp.weight", (uint64_t) E, (uint64_t) n_ff_exp, 223, 56);
        add_dstq("blk.1.ffn_down_shexp.weight", (uint64_t) n_ff_exp, (uint64_t) E, 223, 56);
        add_dstq("mtp.ffn_gate_shexp.weight", (uint64_t) E, (uint64_t) n_ff_exp, 200, 40);
        add_dstq("mtp.ffn_up_shexp.weight", (uint64_t) E, (uint64_t) n_ff_exp, 223, 56);
        add_dstq("mtp.ffn_down_shexp.weight", (uint64_t) n_ff_exp, (uint64_t) E, 223, 56);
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
         << "]}}";
    if (dense_stq_mode > 0) {
        meta << ",\"dense_stq\":{\"section\":\"dense_stq\",\"hadamard\":128,\"tile_order\":\"pair_major\","
             << "\"codebook_digest\":\"c089b4eb\",\"codebook\":\"pair1-w16+w18-v1\",\"tensors\":{" << dstq_json.str()
             << "}}";
    }
    meta << "}";

    const std::string meta_s = meta.str();
    const std::string lay_s = layout.str();
    struct Sec { std::string name; const uint8_t* data; uint64_t bytes; };
    std::vector<Sec> secs = {
        {"meta", reinterpret_cast<const uint8_t*>(meta_s.data()), meta_s.size()},
        {"experts.layout", reinterpret_cast<const uint8_t*>(lay_s.data()), lay_s.size()},
        {"gguf", gguf_sec.data(), gguf_sec.size()},
        {"experts", exp_sec.data(), exp_sec.size()},
        {"mtp", mtp_sec.data(), mtp_sec.size()},
    };
    if (dense_stq_mode > 0) secs.push_back({"dense_stq", dstq_sec.data(), dstq_sec.size()});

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

bool test_synthetic_stq_v8_parity(int dense_stq_mode = 0) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return true;

    const std::string pack_path = "/tmp/xing41_synth_stq_v8_m" + std::to_string(dense_stq_mode) + "_test.basalt";
    if (!write_synthetic_stq_v8_pack(pack_path, dense_stq_mode)) return fail("failed writing synthetic STQ v8 pack");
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
        if (dense_stq_mode > 0 && !model.pack().has_dense_stq) return fail("expected has_dense_stq == true");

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
    const char* tag = dense_stq_mode == 2 ? "shexp_dense_stq+v8"
                                          : (dense_stq_mode == 1 ? "dense_stq+v8" : "stq_v8");
    std::printf("  %s_parity (1-GPU): gpu_vs_mixed_cpu rel_l2=%.3e prefill_vs_seq rel_l2=%.3e drafts=%zu (match=%d) picks_match=(%d,%d)\n",
                tag, d_gpu_cpu, d_prefill, dr_gpu.size(), (int) (dr_gpu == dr_cpu), (int) (pk_gpu == pk_cpu),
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
        std::printf("  %s_parity (2-GPU): peer_prefill rel_l2=%.3e split_prefill rel_l2=%.3e picks_match=(%d,%d)\n",
                    tag, d_peer, d_split, (int) (pk_peer == pk_gpu), (int) (pk_split == pk_gpu));
        if (d_peer > 2e-2) return fail("STQ v8 2-GPU peer prefill rel_l2 > 2e-2");
        if (d_split > 2e-2) return fail("STQ v8 2-GPU split prefill rel_l2 > 2e-2");
    }
    return true;
}

bool test_host_vmm_and_multislot_batch() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return true;

    const std::string path = "/tmp/xing41_test_p6_batch.basalt";
    struct Cleanup {
        std::string p;
        ~Cleanup() { std::remove(p.c_str()); }
    } cleanup{path};

    if (!write_synthetic_stq_v8_pack(path, /*dense_stq_mode=*/1)) return fail("could not build synthetic pack for Phase 6 test");

    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    // 1. Verify --kv-resident host (0 MiB VRAM KV) and --kv-resident auto vs VRAM KV on 1 GPU.
    auto run_residency = [&](bool host_vmm, bool auto_vmm, std::vector<float>& out_logits,
                             uint64_t& out_vram_kv) -> bool {
        basalt::models::xing41::XingModel model;
        basalt::model::LoadRequest req;
        req.paths = {path};
        req.max_context = 256;
        req.kv = "fp8";
        req.kv_floor = auto_vmm ? 17 : basalt::core::kKvFloorFull;
        req.kv_host_vmm = host_vmm;
        req.kv_host_vmm_auto = auto_vmm;
        req.spec = 4;
        req.draft = true;
        req.diag_tier_vram = 4;
        req.diag_tier_frozen = true;
        req.gpus.mode = basalt::program::GpuMode::One;
        req.gpus.cards.push_back({});
        req.gpus.cards.back().device = 0;

        basalt::core::LoadPlan reads;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
        if (auto r = model.plan(req, reads, sessions); !r.ok()) {
            std::printf("FAIL: p6 residency plan failed: %s\n", r.message.c_str());
            return false;
        }
        basalt::core::Loader loader;
        std::string err;
        if (!loader.prepare({0}, err) || !loader.run(reads, err)) {
            std::printf("FAIL: p6 residency loader failed: %s\n", err.c_str());
            return false;
        }
        if (auto r = model.attach(req, sessions); !r.ok()) {
            std::printf("FAIL: p6 residency attach failed: %s\n", r.message.c_str());
            return false;
        }
        basalt::model::MemoryAsk ask;
        ask.req = req;
        ask.context = req.max_context;
        ask.kv = req.kv;
        ask.cards.push_back({0, 0, 6ull << 30, 8ull << 30});
        ask.host_available = 16ull << 30;
        basalt::model::MemoryPlan dry;
        XingModel::plan_memory(ask, dry);
        const uint64_t held = model.kv_pool().reservoir.floor_bytes();
        if (!dry.why.empty() || dry.cards.empty() || dry.cards[0].kv != held ||
            (!host_vmm && !held) || (host_vmm && !auto_vmm && held)) return fail("KV plan and held pages disagree");
        basalt::model::ModelSession& s = *sessions[0];
        const int V = (int) model.desc().n_vocab;
        std::vector<int32_t> prompt = {3, 11, 23, 37, 51, 67, 79, 97, 103, 113};
        basalt::model::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) prompt.size() - 1;
        pr.pos = 0;
        pr.total_tokens = (int) prompt.size();
        if (auto r = s.prefill_chunk(pr); !r.ok()) return fail("p6 residency prefill failed");
        s.end_prompt();

        out_logits.resize((size_t) V);
        int32_t next_tok = -1;
        basalt::model::DecodeRequest dr;
        dr.tokens = &prompt.back();
        dr.n_tokens = 1;
        dr.pos = (int64_t) prompt.size() - 1;
        dr.next_token = &next_tok;
        dr.logits = out_logits.data();
        if (auto r = s.decode_window(dr); !r.ok()) return fail("p6 residency decode failed");

        out_vram_kv = 0;
        for (const auto& ck : s.kv_by_card()) out_vram_kv += ck.bytes;
        s.kv_trim(0);
        if (model.kv_pool().reservoir.free_bytes() < held) return fail("trim released the requested floor");
        uint64_t after_trim = 0;
        for (const auto& ck : s.kv_by_card()) after_trim += ck.bytes;
        if (after_trim != 0) return fail("kv_trim(0) did not release VRAM KV");
        return true;
    };

    std::vector<float> log_vram, log_host, log_auto;
    uint64_t vram_kv_b = 0, host_kv_b = 0, auto_kv_b = 0;
    if (!run_residency(false, false, log_vram, vram_kv_b)) return false;
    if (!run_residency(true, false, log_host, host_kv_b)) return false;
    if (!run_residency(true, true, log_auto, auto_kv_b)) return false;
    const double d_host = rel_l2(log_host, log_vram);
    const double d_auto = rel_l2(log_auto, log_vram);
    std::printf("  kv_resident parity: vram_kv=%.1f MiB host_kv=%.1f MiB (rel_l2=%.3e) auto_kv=%.1f MiB (rel_l2=%.3e)\n",
                (double) vram_kv_b / 1048576.0, (double) host_kv_b / 1048576.0, d_host,
                (double) auto_kv_b / 1048576.0, d_auto);
    if (host_kv_b != 0) return fail("--kv-resident host must use 0 bytes of VRAM KV");
    if (d_host > 1e-5) return fail("--kv-resident host logits diverged from VRAM KV");
    if (d_auto > 1e-5) return fail("--kv-resident auto logits diverged from VRAM KV");

    // 2. Verify 2-slot concurrent decode_batch (mixed window widths 2 + 3 = 5 rows + MTP isolation) on 1-GPU & 2-GPU split.
    auto run_multislot = [&](basalt::program::GpuMode gmode, const char* label) -> bool {
        basalt::models::xing41::XingModel model;
        basalt::model::LoadRequest req;
        req.paths = {path};
        req.max_context = 256;
        req.sessions = 2;
        req.kv_floor = basalt::core::kKvFloorFull;
        req.kv = "fp8";
        req.spec = 4;
        req.draft = true;
        req.diag_tier_vram = 4;
        req.diag_tier_frozen = true;
        req.gpus.mode = gmode;
        if (gmode == basalt::program::GpuMode::One) {
            req.gpus.cards.push_back({});
            req.gpus.cards.back().device = 0;
        } else {
            req.gpus.cards.push_back({});
            req.gpus.cards.back().device = 0;
            req.gpus.cards.push_back({});
            req.gpus.cards.back().device = 1;
            req.gpus.diag_cut = 2;  // Layer 2 is an IndexShare layer -> exercises split IndexShare batch handoff!
        }

        basalt::core::LoadPlan reads;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
        if (auto r = model.plan(req, reads, sessions); !r.ok()) {
            std::printf("FAIL: %s multislot plan failed: %s\n", label, r.message.c_str());
            return false;
        }
        if (sessions.size() != 2) return fail("expected 2 sessions for multislot test");
        for (int c = 0; c < model.cards(); ++c) {
            const auto& shared = model.kv_pool(c);
            if (!shared.floor_one_conv || shared.reservoir.floor_bytes() != 2 * shared.floor_one_conv)
                return fail("full floor must hold both slots on every card");
        }
        if (!model.draft_tier() || !model.draft_tier()->frozen() || !model.tier()->frozen())
            return fail("frozen placement must cover both target and MTP");
        basalt::core::Loader loader;
        std::string err;
        std::vector<int> devs = (gmode == basalt::program::GpuMode::One) ? std::vector<int>{0} : std::vector<int>{0, 1};
        if (!loader.prepare(devs, err) || !loader.run(reads, err)) return fail("multislot loader failed");
        if (auto r = model.attach(req, sessions); !r.ok()) return fail("multislot attach failed");

        const int V = (int) model.desc().n_vocab;
        std::vector<int32_t> pA = {2, 7, 13, 19, 23, 29, 31, 37, 41, 43};
        std::vector<int32_t> wA = {47, 53};
        std::vector<int32_t> pB = {5, 11, 17, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103};
        std::vector<int32_t> wB = {107, 109, 113};

        auto prefill_slot = [&](basalt::model::ModelSession& s, const std::vector<int32_t>& p) -> bool {
            basalt::model::PrefillRequest pr;
            pr.tokens = p.data();
            pr.n_tokens = (int) p.size();
            pr.pos = 0;
            pr.total_tokens = (int) p.size();
            if (!s.prefill_chunk(pr).ok()) return false;
            s.end_prompt();
            return true;
        };

        // Solo reference on Slot 0 (prompt A, 2-row window) and Slot 1 (prompt B, 3-row window)
        if (!prefill_slot(*sessions[0], pA)) return fail("solo prefill A failed");
        auto& slot = *sessions[0];
        basalt::core::RunningState saved;
        std::vector<basalt::core::ConversationKv> cells;
        const auto pos = (int64_t) pA.size();
        if (!slot.running_state(pos, true, saved).ok() || !slot.save_cells(cells, pos).ok())
            return fail("cannot park slot A");
        std::vector<uint8_t> hidden(saved.bytes());
        if (hidden.empty() || !basalt::core::running_copy_out(saved, hidden.data(), err))
            return fail("cannot save MTP bridge");
        size_t payload = 0;
        for (const auto& cell : cells) payload += cell.k.size() + cell.v.size();
        if (payload != slot.cells_bytes(pos)) return fail("wrong park size");
        int32_t solo_tokA[2] = {};
        std::vector<float> solo_logA0((size_t) V), solo_logA1((size_t) V);
        {
            basalt::model::DecodeRequest dr;
            dr.tokens = wA.data();
            dr.n_tokens = 2;
            dr.pos = (int64_t) pA.size();
            dr.row_tokens = solo_tokA;
            if (!sessions[0]->decode_window(dr).ok()) return fail("solo decode A failed");
            if (!sessions[0]->copy_logits(0, solo_logA0.data()).ok() ||
                !sessions[0]->copy_logits(1, solo_logA1.data()).ok())
                return fail("solo copy_logits A failed");
        }
        int32_t solo_drA[2] = {};
        int solo_ndA = 0;
        {
            float cA[2] = {};
            if (!sessions[0]->draft_begin(solo_tokA[1], (int64_t) pA.size() + 2, 2).ok() ||
                !sessions[0]->draft_end(solo_drA, cA, 2, solo_ndA, {}).ok())
                return fail("solo draft A failed");
        }

        if (!prefill_slot(*sessions[1], pB)) return fail("solo prefill B failed");
        int32_t solo_tokB[3] = {};
        std::vector<float> solo_logB0((size_t) V), solo_logB2((size_t) V);
        {
            basalt::model::DecodeRequest dr;
            dr.tokens = wB.data();
            dr.n_tokens = 3;
            dr.pos = (int64_t) pB.size();
            dr.row_tokens = solo_tokB;
            if (!sessions[1]->decode_window(dr).ok()) return fail("solo decode B failed");
            if (!sessions[1]->copy_logits(0, solo_logB0.data()).ok() ||
                !sessions[1]->copy_logits(2, solo_logB2.data()).ok())
                return fail("solo copy_logits B failed");
        }
        int32_t solo_drB[2] = {};
        int solo_ndB = 0;
        {
            float cB[2] = {};
            if (!sessions[1]->draft_begin(solo_tokB[2], (int64_t) pB.size() + 3, 2).ok() ||
                !sessions[1]->draft_end(solo_drB, cB, 2, solo_ndB, {}).ok())
                return fail("solo draft B failed");
        }

        // A rejected suffix releases rows beyond the accepted prefix. Its last hidden row still bridges the next turn.
        slot.kv_trim(pos + 1);
        basalt::core::RunningState partial;
        if (!slot.running_state(pos + 1, true, partial).ok() || partial.bytes() != hidden.size() ||
            slot.running_state(pos + 2, true, partial).ok()) return fail("partial trim lost the accepted MTP row");

        // Trim both slots back to 0 and re-run concurrently via decode_batch (2 + 3 = 5 rows!)
        sessions[0]->kv_trim(0);
        sessions[1]->kv_trim(0);
        for (int s = 0; s < 2; ++s) {
            for (const auto& ck : sessions[s]->kv_by_card()) {
                if (ck.bytes != 0) return fail("multislot kv_trim(0) leaked VRAM KV");
            }
        }

        // Replace the slot's previous contents before resuming. The solo run above is the fresh-read reference.
        if (!prefill_slot(slot, pB)) return fail("overwrite slot failed");
        slot.kv_trim(0);
        cells.back().k.pop_back();
        if (slot.restore_cells(cells, pos).ok()) return fail("accepted truncated cache");
        cells.back().k.resize(cells.back().k.size() + 1);
        basalt::core::RunningState target;
        if (!slot.restore_cells(cells, pos).ok() || !slot.running_state(pos, false, target).ok() ||
            target.bytes() != hidden.size() || !basalt::core::running_copy_in(target, hidden.data(), err) ||
            !slot.running_restored(pos, nullptr).ok()) return fail("cannot resume parked slot A");
        if (!prefill_slot(*sessions[1], pB)) return fail("batch prefill B failed");

        int32_t bat_tokA[2] = {};
        int32_t bat_tokB[3] = {};
        basalt::model::ModelSession* pair[2] = {sessions[0].get(), sessions[1].get()};
        basalt::model::DecodeRequest reqs[2]{};
        reqs[0].tokens = wA.data();
        reqs[0].n_tokens = 2;
        reqs[0].pos = (int64_t) pA.size();
        reqs[0].row_tokens = bat_tokA;
        reqs[1].tokens = wB.data();
        reqs[1].n_tokens = 3;
        reqs[1].pos = (int64_t) pB.size();
        reqs[1].row_tokens = bat_tokB;
        if (auto r = sessions[0]->decode_batch(pair, reqs, 2); !r.ok()) {
            std::printf("FAIL: %s decode_batch failed: %s\n", label, r.message.c_str());
            return false;
        }

        std::vector<float> bat_logA0((size_t) V), bat_logA1((size_t) V), bat_logB0((size_t) V), bat_logB2((size_t) V);
        if (!sessions[0]->copy_logits(0, bat_logA0.data()).ok() ||
            !sessions[0]->copy_logits(1, bat_logA1.data()).ok() ||
            !sessions[1]->copy_logits(0, bat_logB0.data()).ok() ||
            !sessions[1]->copy_logits(2, bat_logB2.data()).ok()) {
            return fail("batch copy_logits failed");
        }

        int32_t bat_drA[2] = {}, bat_drB[2] = {};
        int bat_ndA = 0, bat_ndB = 0;
        {
            float cA[2] = {}, cB[2] = {};
            if (!sessions[0]->draft_begin(bat_tokA[1], (int64_t) pA.size() + 2, 2).ok() ||
                !sessions[0]->draft_end(bat_drA, cA, 2, bat_ndA, {}).ok() ||
                !sessions[1]->draft_begin(bat_tokB[2], (int64_t) pB.size() + 3, 2).ok() ||
                !sessions[1]->draft_end(bat_drB, cB, 2, bat_ndB, {}).ok()) {
                return fail("batch post-draft failed");
            }
        }

        const double dA = std::max(rel_l2(bat_logA0, solo_logA0), rel_l2(bat_logA1, solo_logA1));
        const double dB = std::max(rel_l2(bat_logB0, solo_logB0), rel_l2(bat_logB2, solo_logB2));
        const bool tok_ok = (bat_tokA[0] == solo_tokA[0] && bat_tokA[1] == solo_tokA[1] &&
                             bat_tokB[0] == solo_tokB[0] && bat_tokB[1] == solo_tokB[1] && bat_tokB[2] == solo_tokB[2]);
        const bool dr_ok = (bat_ndA == solo_ndA && bat_ndB == solo_ndB &&
                            std::equal(bat_drA, bat_drA + bat_ndA, solo_drA) &&
                            std::equal(bat_drB, bat_drB + bat_ndB, solo_drB));
        std::printf("  multislot decode_batch (%s): slotA rel_l2=%.3e slotB rel_l2=%.3e picks_match=%d mtp_match=%d pool='%s'\n",
                    label, dA, dB, (int) tok_ok, (int) dr_ok, sessions[0]->kv_pool_line().c_str());
        if (dA > 1e-4 || dB > 1e-4) return fail("decode_batch logits diverged from solo decode");
        if (!tok_ok) return fail("decode_batch picks diverged from solo decode");
        if (!dr_ok) return fail("decode_batch MTP drafts diverged from solo decode");
        if (sessions[0]->kv_fits_after(64, *sessions[1]) != -1) return fail("kv_fits_after should be -1 when already backed");
        return true;
    };

    if (!run_multislot(basalt::program::GpuMode::One, "1-GPU")) return false;
    if (ndev >= 2) {
        if (!run_multislot(basalt::program::GpuMode::Split, "2-GPU split")) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (!test_cache_layout_sizing()) return 1;
    if (!test_synthetic_stq_v8_parity(/*dense_stq_mode=*/0)) return 1;
    if (!test_synthetic_stq_v8_parity(/*dense_stq_mode=*/1)) return 1;
    if (!test_synthetic_stq_v8_parity(/*dense_stq_mode=*/2)) return 1;
    if (!test_host_vmm_and_multislot_batch()) return 1;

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
