// src/models/xing41/forward_test.cpp - CacheLayout sizing check + end-to-end GPU forward & parity harness.
#include "basalt/core/loader.hpp"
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

}  // namespace

int main(int argc, char** argv) {
    if (!test_cache_layout_sizing()) return 1;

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
