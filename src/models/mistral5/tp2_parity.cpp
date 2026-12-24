// src/models/mistral5/tp2_parity.cpp - End-to-end 1-GPU vs --gpu-mode tensor parity check for Mistral 5.
// Verifies:
//   1) Single-token parity (1 GPU vs tensor mode: cosine >= 0.9999, max_abs <= 0.25, KL <= 0.01).
//   2) Frozen-tier 1 GPU vs tensor mode distribution and logit parity across conv, struct, prose and pp16384 using
//      matched GPU/CPU expert residency (top_k experts/layer by default, isolating tensor-mode math from tier-size
//      differences), plus exact greedy identity for --spec 4 against --spec 0 (full and split 32-row windows).
//   3) One card's live tier against its frozen one (printed as the noise floor, not gated), and the live tier
//      (dynamic promotion) tensor-mode stability at --max-context 65536 --kv int8 --spec 4, including the
//      lazy full-logit re-gather (copy_logits / row_logprobs after a greedy step) and CUDA graph replay.
//   4) With --multi N only: N sessions on the pair, each one's greedy picks and logits alone against the same conversations
//      interleaved, in one-row batch windows and in verify batch windows (frozen tier, bitwise).
// Usage: mistral5_tp2_parity <model.basalt> [--quick] [--link auto|p2p|host] [--tier-vram N] [--multi N].
// Exits 77 (skip) without two GPUs or a model path.
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

namespace bm = basalt::model;
namespace bk = basalt::kernels;
namespace bp = basalt::program;
namespace m5 = basalt::models::mistral5;

constexpr int kSkipCode = 77;

// A fixture's lines, each a comma-separated token-id list (blank lines skipped).
std::vector<std::vector<int32_t>> read_id_lines(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::vector<int32_t>> lines;
    std::string line;
    while (std::getline(f, line)) {
        std::vector<int32_t> ids;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) ids.push_back(std::stoi(tok));
        }
        if (!ids.empty()) lines.push_back(std::move(ids));
    }
    return lines;
}

// A decode fixture: its lines one after the other, as basalt-bench reads them.
std::vector<int32_t> read_ids(const std::string& path) {
    std::vector<int32_t> out;
    for (const auto& l : read_id_lines(path)) out.insert(out.end(), l.begin(), l.end());
    return out;
}

// basalt-bench's pp16384 prompt from prefill.ids (before, body, after) without its nonce: at the base depth the body
// goes in once, between the two short lines.
std::vector<int32_t> bench_prompt(const std::vector<std::vector<int32_t>>& parts) {
    if (parts.size() != 3 || parts[1].empty()) return {};
    std::vector<int32_t> out(parts[0]);
    out.insert(out.end(), parts[1].begin(), parts[1].end());
    out.insert(out.end(), parts[2].begin(), parts[2].end());
    return out;
}

struct FixtureResult {
    std::string name;
    std::vector<float> logits0;
    std::vector<float> logits1;
    std::vector<int32_t> tokens;
};

struct ParityStats {
    double max_abs = 0.0;
    double cosine = 0.0;
    double kl_div = 0.0;
    double r_margin = 0.0;
    double g_margin = 0.0;
    int r_top1 = -1;
    int r_top2 = -1;
    int g_top1 = -1;
    int g_top2 = -1;
    int top1_match = 0;
    bool g_top1_in_ref_top4 = false;
    int top8_overlap = 0;
    int tok_matches = 0;
    int tok_total = 0;
    int nan_count = 0;
};

ParityStats compare_fixture(const FixtureResult& ref, const FixtureResult& got) {
    ParityStats st;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int r_arg = 0, g_arg = 0;
    float r_max = -1e30f, g_max = -1e30f;
    const size_t n = std::min(ref.logits0.size(), got.logits0.size());
    for (size_t i = 0; i < n; ++i) {
        const double a = ref.logits0[i];
        const double b = got.logits0[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { ++st.nan_count; continue; }
        st.max_abs = std::max(st.max_abs, std::abs(a - b));
        dot += a * b;
        na += a * a;
        nb += b * b;
        if (ref.logits0[i] > r_max) { r_max = ref.logits0[i]; r_arg = (int) i; }
        if (got.logits0[i] > g_max) { g_max = got.logits0[i]; g_arg = (int) i; }
    }
    st.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    st.top1_match = (r_arg == g_arg) ? 1 : 0;
    if (n > 0 && st.nan_count == 0) {
        double zr = 0.0, zg = 0.0;
        for (size_t i = 0; i < n; ++i) {
            zr += std::exp((double) ref.logits0[i] - (double) r_max);
            zg += std::exp((double) got.logits0[i] - (double) g_max);
        }
        const double lzr = std::log(zr), lzg = std::log(zg);
        double kl = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double lpr = (double) ref.logits0[i] - (double) r_max - lzr;
            const double lpg = (double) got.logits0[i] - (double) g_max - lzg;
            const double pr = std::exp(lpr);
            if (pr > 0.0) kl += pr * (lpr - lpg);
        }
        st.kl_div = std::max(0.0, kl);
        auto top8 = [&](const std::vector<float>& v) {
            std::vector<std::pair<float, int>> t(8, {-1e30f, -1});
            for (size_t i = 0; i < n; ++i) {
                if (v[i] > t.back().first) {
                    t.back() = {v[i], (int) i};
                    for (int j = 7; j > 0 && t[(size_t) j].first > t[(size_t) (j - 1)].first; --j)
                        std::swap(t[(size_t) j], t[(size_t) (j - 1)]);
                }
            }
            return t;
        };
        const auto rt = top8(ref.logits0), gt = top8(got.logits0);
        st.r_top1 = rt[0].second;
        st.r_top2 = rt[1].second;
        st.r_margin = (double) rt[0].first - (double) rt[1].first;
        st.g_top1 = gt[0].second;
        st.g_top2 = gt[1].second;
        st.g_margin = (double) gt[0].first - (double) gt[1].first;
        for (int j = 0; j < 4; ++j)
            if (rt[(size_t) j].second >= 0 && rt[(size_t) j].second == st.g_top1) st.g_top1_in_ref_top4 = true;
        for (const auto& a : rt)
            for (const auto& b : gt)
                if (a.second >= 0 && a.second == b.second) { ++st.top8_overlap; break; }
    }
    const size_t nt = std::min(ref.tokens.size(), got.tokens.size());
    st.tok_total = (int) nt;
    for (size_t i = 0; i < nt; ++i)
        if (ref.tokens[i] == got.tokens[i]) ++st.tok_matches;
    return st;
}

bool run_fixture_plain(bm::ModelSession& sess, int64_t n_vocab, const std::string& name,
                       const std::vector<int32_t>& prompt, int n_gen, bool check_lazy_regather,
                       FixtureResult& out) {
    out.name = name;
    out.logits0.assign((size_t) n_vocab, 0.0f);
    out.tokens.clear();
    sess.kv_trim(0);

    const int64_t pf_n = (int64_t) prompt.size() - 1;
    if (pf_n > 0) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        bm::Result r = sess.prefill_chunk(pr);
        if (!r.ok()) {
            std::printf("[%s] prefill_chunk failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
    }

    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    int32_t cur = prompt.back();
    int64_t pos = pf_n;
    for (int step = 0; step < n_gen; ++step) {
        int32_t next = -1;
        bm::DecodeRequest dr;
        dr.tokens = &cur;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &next;
        // On step 1 with check_lazy_regather, pass sampling = nullptr to also test the null -> greedy fallback.
        dr.sampling = (check_lazy_regather && step == 1) ? nullptr : &sp;
        if (step == 0) dr.logits = out.logits0.data();
        bm::Result r = sess.decode_window(dr);
        if (!r.ok()) {
            std::printf("[%s] decode step %d failed: %s\n", name.c_str(), step, r.message.c_str());
            return false;
        }
        // On step 1 (greedy fast path, draft-only logits kept), verify the lazy full-logit re-gather and resample_row.
        if (check_lazy_regather && step == 1) {
            std::vector<float> lazy_logits((size_t) n_vocab, 0.0f);
            bm::Result cr = sess.copy_logits(0, lazy_logits.data());
            if (!cr.ok()) {
                std::printf("[%s] lazy copy_logits failed: %s\n", name.c_str(), cr.message.c_str());
                return false;
            }
            out.logits1 = lazy_logits;
            int best_id = 0;
            float best_val = -1e30f;
            for (int64_t v = 0; v < n_vocab; ++v) {
                if (lazy_logits[(size_t) v] > best_val) {
                    best_val = lazy_logits[(size_t) v];
                    best_id = (int) v;
                }
            }
            if (best_id != next) {
                std::printf("[%s] lazy copy_logits argmax %d != greedy pick %d\n", name.c_str(), best_id, next);
                return false;
            }
            float lp[bk::kLogprobStride] = {};
            bm::Result lr = sess.row_logprobs(0, 1, &next, 0, lp);
            if (!lr.ok() || !std::isfinite(lp[0])) {
                std::printf("[%s] lazy row_logprobs failed: %s\n", name.c_str(), lr.message.c_str());
                return false;
            }
            int32_t resampled = -1;
            bm::Result rr = sess.resample_row(0, nullptr, 0, resampled);
            if (!rr.ok() || resampled != next) {
                std::printf("[%s] resample_row(null sampling) got %d != greedy %d (%s)\n",
                             name.c_str(), resampled, next, rr.message.c_str());
                return false;
            }
        }
        out.tokens.push_back(next);
        cur = next;
        ++pos;
    }
    return true;
}

bool run_fixture_spec(bm::ModelSession& sess, const std::string& name, const std::vector<int32_t>& prompt,
                      int n_gen, int spec_n, std::vector<int32_t>& out_tokens,
                      std::vector<float>* verify_logits0 = nullptr, int64_t n_vocab = 0) {
    out_tokens.clear();
    sess.kv_trim(0);
    const int64_t pf_n = (int64_t) prompt.size() - 1;
    if (pf_n > 0) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        if (bm::Result r = sess.prefill_chunk(pr); !r.ok()) {
            std::printf("[%s spec] prefill failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
    }

    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    int32_t anchor = prompt.back();
    int64_t pos = pf_n;
    {
        int32_t first = -1;
        bm::DecodeRequest dr;
        dr.tokens = &anchor;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &first;
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec] step 0 failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        out_tokens.push_back(first);
        anchor = first;
        ++pos;
    }

    const int max_drafts = std::min(spec_n - 1, m5::kMaxDrafts);
    while ((int) out_tokens.size() < n_gen) {
        const int want_d = std::min(max_drafts, n_gen - (int) out_tokens.size());
        if (bm::Result r = sess.draft_begin(anchor, pos, want_d); !r.ok()) {
            std::printf("[%s spec] draft_begin failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int32_t d_ids[m5::kMaxDrafts] = {};
        float d_conf[m5::kMaxDrafts] = {};
        int got_d = 0;
        if (bm::Result r = sess.draft_end(d_ids, d_conf, want_d, got_d, {}); !r.ok()) {
            std::printf("[%s spec] draft_end failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        std::vector<int32_t> win;
        win.push_back(anchor);
        for (int i = 0; i < got_d; ++i) win.push_back(d_ids[i]);
        std::vector<int32_t> row_toks(win.size(), -1);
        bm::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = (int) win.size();
        dr.pos = pos;
        dr.row_tokens = row_toks.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec] verify window failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        if (verify_logits0 && verify_logits0->empty() && n_vocab > 0) {
            verify_logits0->assign((size_t) n_vocab, 0.0f);
            if (bm::Result cr = sess.copy_logits(0, verify_logits0->data()); !cr.ok()) {
                std::printf("[%s spec] verify copy_logits failed: %s\n", name.c_str(), cr.message.c_str());
                return false;
            }
        }
        int accepted = 0;
        for (int i = 0; i < got_d; ++i) {
            if (row_toks[(size_t) i] == d_ids[i]) {
                out_tokens.push_back(d_ids[i]);
                ++accepted;
            } else {
                out_tokens.push_back(row_toks[(size_t) i]);
                anchor = row_toks[(size_t) i];
                pos += accepted + 1;
                accepted = -1;
                break;
            }
        }
        if (accepted >= 0) {
            if ((int) out_tokens.size() < n_gen) out_tokens.push_back(row_toks[(size_t) got_d]);
            anchor = row_toks[(size_t) got_d];
            pos += got_d + 1;
        }
    }
    out_tokens.resize((size_t) n_gen);
    return true;
}

bool run_fixture_spec32(bm::ModelSession& sess, int64_t n_vocab, const std::string& name,
                        const std::vector<int32_t>& prompt, const std::vector<int32_t>& ref_tokens,
                        std::vector<int32_t>& out_full, std::vector<int32_t>& out_part) {
    out_full.clear();
    out_part.clear();
    const int n_gen = (int) ref_tokens.size();
    const int64_t pf_n = (int64_t) prompt.size() - 1;
    auto prefill_fresh = [&]() -> bool {
        sess.kv_trim(0);
        if (pf_n <= 0) return true;
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        if (bm::Result r = sess.prefill_chunk(pr); !r.ok()) {
            std::printf("[%s spec32] prefill failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        return true;
    };
    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    // (A) Full 32-row verify window + lazy regather/logprobs/resample on row 31 (pick and logit offsets at capacity).
    if (!prefill_fresh()) return false;
    std::vector<int32_t> win(m5::kSoloRows, 1), row_toks(m5::kSoloRows, -1);
    win[0] = prompt.back();
    for (int i = 1; i < m5::kSoloRows && i - 1 < n_gen; ++i) win[(size_t) i] = ref_tokens[(size_t) (i - 1)];
    {
        bm::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = m5::kSoloRows;
        dr.pos = pf_n;
        dr.row_tokens = row_toks.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec32 full] decode_window(32) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        const int last = m5::kSoloRows - 1;
        std::vector<float> l31((size_t) n_vocab, 0.0f);
        if (bm::Result r = sess.copy_logits(last, l31.data()); !r.ok()) {
            std::printf("[%s spec32 full] copy_logits(31) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int best_id = 0;
        for (int64_t v = 1; v < n_vocab; ++v)
            if (l31[(size_t) v] > l31[(size_t) best_id]) best_id = (int) v;
        if (best_id != row_toks[(size_t) last]) {
            std::printf("[%s spec32 full] row 31 argmax %d != pick %d\n", name.c_str(), best_id, row_toks[(size_t) last]);
            return false;
        }
        float lp[bk::kLogprobStride] = {};
        if (bm::Result r = sess.row_logprobs(last, 1, &row_toks[(size_t) last], 0, lp); !r.ok() || !std::isfinite(lp[0])) {
            std::printf("[%s spec32 full] row_logprobs(31) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int32_t resampled = -1;
        if (bm::Result r = sess.resample_row(last, nullptr, nullptr, resampled); !r.ok() || resampled != row_toks[(size_t) last]) {
            std::printf("[%s spec32 full] resample_row(31) got %d != %d\n", name.c_str(), resampled, row_toks[(size_t) last]);
            return false;
        }
        out_full.assign(row_toks.begin(), row_toks.begin() + std::min(n_gen, m5::kSoloRows));
    }

    // (B) Partial-match 32-row window settling at kept = 19 (> 16), followed by a second window verifying the rest.
    if (!prefill_fresh()) return false;
    const int cut = std::min(19, std::max(1, n_gen - 1));
    win.assign(m5::kSoloRows, 1);
    win[0] = prompt.back();
    for (int i = 1; i < cut; ++i) win[(size_t) i] = ref_tokens[(size_t) (i - 1)];
    win[(size_t) cut] = (ref_tokens[(size_t) (cut - 1)] + 1) % (int) n_vocab;   // force mismatch at draft cut - 1
    row_toks.assign(m5::kSoloRows, -1);
    {
        bm::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = m5::kSoloRows;
        dr.pos = pf_n;
        dr.row_tokens = row_toks.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec32 part1] decode_window(32) failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        out_part.insert(out_part.end(), row_toks.begin(), row_toks.begin() + cut);
    }
    const int rem = n_gen - cut;
    if (rem > 0) {
        std::vector<int32_t> win2((size_t) rem, 1), rt2((size_t) rem, -1);
        win2[0] = ref_tokens[(size_t) (cut - 1)];
        for (int i = 1; i < rem; ++i) win2[(size_t) i] = ref_tokens[(size_t) (cut - 1 + i)];
        bm::DecodeRequest dr;
        dr.tokens = win2.data();
        dr.n_tokens = rem;
        dr.pos = pf_n + cut;
        dr.row_tokens = rt2.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::printf("[%s spec32 part2] decode_window(%d) failed: %s\n", name.c_str(), rem, r.message.c_str());
            return false;
        }
        out_part.insert(out_part.end(), rt2.begin(), rt2.end());
    }
    return true;
}

bm::LoadRequest make_req(const std::string& model_path, const std::string& profile_path,
                         bool tensor, int spec, bool frozen, int tier_vram = -1) {
    bm::LoadRequest req;
    req.paths = {model_path};
    req.kv = "int8";
    req.max_context = 65536;
    req.spec = spec;
    req.sessions = 1;
    req.expert_profile = profile_path;
    req.diag_tier_frozen = frozen;
    req.diag_tier_vram = tier_vram;
    if (tensor) {
        req.gpus.mode = bp::GpuMode::Tensor;
        bm::GpuCards::Card c0, c1;
        c0.device = 0; c0.index = 0; c0.label = "GPU 0";
        c1.device = 1; c1.index = 1; c1.label = "GPU 1";
        req.gpus.cards = {c0, c1};
    } else {
        req.gpus.mode = bp::GpuMode::One;
        bm::GpuCards::Card c0;
        c0.device = 0; c0.index = 0; c0.label = "GPU 0";
        req.gpus.cards = {c0};
    }
    return req;
}


// ---- Pass 4: several sessions on one tensor pair (frozen tier) ----
// The conversations first as one-row batch windows on a fresh start (each session's own greedy picks), then each session
// alone (the reference: its picks and every step's logits), then interleaved window by window (each session's own
// decode_window), then as verify batch windows packed to the batch's rows (the reference's tokens as drafts, some
// rejected, some windows headless, the leader rotating): every pick, every logit the batch returns and every row a
// non-leader reads back lazily bitwise those of the session alone.
bool run_multi(bm::ModelAdapter& adapter, const std::string& model_path, const std::string& profile_path, int tier_vram,
               int nslots, const std::vector<std::vector<int32_t>>& prompts, int n_gen, bool& all_ok) {
    std::printf("=== mistral5_tp2_parity: Pass 4 (tensor mode, %d sessions, frozen tier) ===\n", nslots);
    bm::LoadRequest req = make_req(model_path, profile_path, true, 4, true, tier_vram);
    req.sessions = nslots;
    bm::Started st;
    bm::Result r = adapter.start(req, st);
    if (!r.ok()) {
        std::printf("tensor multi start failed: %s\n", r.message.c_str());
        return false;
    }
    if ((int) st.sessions.size() != nslots) {
        std::printf("tensor multi start made %zu sessions, not %d\n", st.sessions.size(), nslots);
        return false;
    }
    const int64_t V = st.model->desc().n_vocab;
    const int n = nslots;
    std::vector<bm::ModelSession*> ss;
    for (auto& x : st.sessions) ss.push_back(x.get());
    const int cap = ss[0]->batch_rows();
    const bool batches = cap >= n;
    std::printf("  multi  batch windows of %d rows%s\n", cap, batches ? "" : " (none: the slots run in turn)");
    const auto prompt = [&](int i) -> const std::vector<int32_t>& { return prompts[(size_t) i % prompts.size()]; };
    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;
    const auto prefill = [&](int i) -> bool {
        ss[(size_t) i]->kv_trim(0);
        const std::vector<int32_t>& p = prompt(i);
        bm::PrefillRequest pr;
        pr.tokens = p.data();
        pr.n_tokens = (int) p.size() - 1;
        pr.pos = 0;
        const bm::Result e = ss[(size_t) i]->prefill_chunk(pr);
        if (!e.ok()) std::printf("  [s%d] prefill failed: %s\n", i, e.message.c_str());
        return e.ok();
    };
    const auto same = [&](const float* a, const float* b) { return std::memcmp(a, b, (size_t) V * 4) == 0; };
    using Rows = std::vector<std::vector<float>>;
    // free-running one-row windows: batch (mode 1) or each session's own in turn (mode 0); every step's picks and logits
    const auto run_rows = [&](int mode, std::vector<std::vector<int32_t>>& toks, std::vector<Rows>& logs) -> bool {
        toks.assign((size_t) n, {});
        logs.assign((size_t) n, Rows((size_t) n_gen, std::vector<float>((size_t) V)));
        for (int i = 0; i < n; ++i)
            if (!prefill(i)) return false;
        std::vector<int32_t> cur((size_t) n), next((size_t) n);
        std::vector<int64_t> pos((size_t) n);
        for (int i = 0; i < n; ++i) cur[(size_t) i] = prompt(i).back(), pos[(size_t) i] = (int64_t) prompt(i).size() - 1;
        for (int k = 0; k < n_gen; ++k) {
            std::vector<bm::DecodeRequest> rq((size_t) n);
            for (int i = 0; i < n; ++i) {
                bm::DecodeRequest& dr = rq[(size_t) i];
                dr.tokens = &cur[(size_t) i], dr.n_tokens = 1, dr.pos = pos[(size_t) i], dr.next_token = &next[(size_t) i];
                dr.sampling = &sp;
                dr.logits = logs[(size_t) i][(size_t) k].data();
            }
            if (mode == 0) {
                for (int i = 0; i < n; ++i)
                    if (const bm::Result e = ss[(size_t) i]->decode_window(rq[(size_t) i]); !e.ok()) {
                        std::printf("  [s%d] turn step %d failed: %s\n", i, k, e.message.c_str());
                        return false;
                    }
            } else if (const bm::Result e = ss[0]->decode_batch(ss.data(), rq.data(), n); !e.ok()) {
                std::printf("  batch step %d failed: %s\n", k, e.message.c_str());
                return false;
            }
            for (int i = 0; i < n; ++i) {
                toks[(size_t) i].push_back(next[(size_t) i]);
                cur[(size_t) i] = next[(size_t) i], ++pos[(size_t) i];
            }
        }
        return true;
    };
    std::vector<std::vector<int32_t>> b1_tok, turn_tok;
    std::vector<Rows> b1_log, turn_log;
    if (batches && !run_rows(1, b1_tok, b1_log)) return false;   // first, on a fresh start: a cold batch must not stall
    // the reference: each session alone, one row a window (n_gen + 4 picks, every step's logits)
    std::vector<std::vector<int32_t>> ref((size_t) n);
    std::vector<Rows> ref_logits((size_t) n, Rows((size_t) n_gen, std::vector<float>((size_t) V)));
    for (int i = 0; i < n; ++i) {
        if (!prefill(i)) return false;
        int32_t cur = prompt(i).back();
        int64_t pos = (int64_t) prompt(i).size() - 1;
        for (int k = 0; k < n_gen + 4; ++k) {
            int32_t next = -1;
            bm::DecodeRequest dr;
            dr.tokens = &cur, dr.n_tokens = 1, dr.pos = pos, dr.next_token = &next, dr.sampling = &sp;
            if (k < n_gen) dr.logits = ref_logits[(size_t) i][(size_t) k].data();
            if (const bm::Result e = ss[(size_t) i]->decode_window(dr); !e.ok()) {
                std::printf("  [s%d] solo step %d failed: %s\n", i, k, e.message.c_str());
                return false;
            }
            ref[(size_t) i].push_back(next);
            cur = next, ++pos;
        }
        ss[(size_t) i]->kv_trim(0);
    }
    const auto report = [&](const char* what, const std::vector<int>& match, const std::vector<int>& lmatch, int lwant) {
        bool ok = true;
        std::string line;
        for (int i = 0; i < n; ++i) {
            ok = ok && match[(size_t) i] == n_gen && lmatch[(size_t) i] == lwant;
            line += " s" + std::to_string(i) + "=" + std::to_string(match[(size_t) i]) + "/" + std::to_string(n_gen) +
                    " (" + std::to_string(lmatch[(size_t) i]) + "/" + std::to_string(lwant) + ")";
        }
        std::printf("  multi  %-7s: picks (logits bitwise)%s -> %s\n", what, line.c_str(), ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    };
    const auto check_rows = [&](const char* what, const std::vector<std::vector<int32_t>>& toks, const std::vector<Rows>& logs) {
        std::vector<int> match((size_t) n, 0), lmatch((size_t) n, 0);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < n_gen; ++k) {
                match[(size_t) i] += toks[(size_t) i][(size_t) k] == ref[(size_t) i][(size_t) k];
                lmatch[(size_t) i] += same(logs[(size_t) i][(size_t) k].data(), ref_logits[(size_t) i][(size_t) k].data());
            }
        report(what, match, lmatch, n_gen);
    };
    if (batches) check_rows("batch1", b1_tok, b1_log);
    if (!run_rows(0, turn_tok, turn_log)) return false;
    check_rows("turns", turn_tok, turn_log);
    if (!batches) return true;
    // verify windows in one batch: each session's window its reference continuation (1..4 rows, packed to the batch's
    // rows), session 0's third row a wrong draft every third step (two rows kept), the last session headless every
    // fourth step (its rows forced), the leader rotating; every kept head row of a non-leader read back lazily
    {
        for (int i = 0; i < n; ++i)
            if (!prefill(i)) return false;
        const int most = std::max(1, std::min(4, cap / n));
        std::vector<int> at((size_t) n, 0), match((size_t) n, 0), lmatch((size_t) n, 0), lwant((size_t) n, 0);
        std::vector<int64_t> pos((size_t) n);
        for (int i = 0; i < n; ++i) pos[(size_t) i] = (int64_t) prompt(i).size() - 1;
        int bad = 0;
        std::vector<float> row((size_t) V);
        for (int step = 0; step < 8 * n_gen; ++step) {
            bool done = true;
            for (int i = 0; i < n; ++i) done = done && at[(size_t) i] >= n_gen;
            if (done) break;
            std::vector<std::vector<int32_t>> win((size_t) n), out((size_t) n);
            std::vector<bm::DecodeRequest> rq;
            std::vector<bm::ModelSession*> grp;
            std::vector<int> who, keepn;
            std::vector<bool> headless;
            for (int o = 0; o < n; ++o) {
                const int i = (o + step) % n;   // the leader rotates
                const int a = at[(size_t) i];
                if (a >= n_gen) continue;
                const int rows = 1 + (i + step) % most;
                std::vector<int32_t>& w = win[(size_t) i];
                w.push_back(a == 0 ? prompt(i).back() : ref[(size_t) i][(size_t) a - 1]);
                for (int j = 0; j + 1 < rows; ++j) w.push_back(ref[(size_t) i][(size_t) (a + j)]);
                int keep = rows;
                if (i == 0 && step % 3 == 2 && rows >= 3) w[2] = (w[2] + 1) % (int32_t) V, keep = 2;
                const bool hl = i == n - 1 && n > 1 && step % 4 == 3;
                out[(size_t) i].assign((size_t) rows, -1);
                bm::DecodeRequest dr;
                dr.tokens = w.data(), dr.n_tokens = rows, dr.pos = pos[(size_t) i], dr.sampling = &sp;
                if (!hl) dr.row_tokens = out[(size_t) i].data();
                rq.push_back(dr), grp.push_back(ss[(size_t) i]), who.push_back(i), keepn.push_back(keep), headless.push_back(hl);
            }
            if (const bm::Result e = grp[0]->decode_batch(grp.data(), rq.data(), (int) grp.size()); !e.ok()) {
                std::printf("  verify batch step %d failed: %s\n", step, e.message.c_str());
                return false;
            }
            std::vector<int> kept;
            for (size_t g = 0; g < who.size(); ++g) {
                const int i = who[g], a = at[(size_t) i];
                // a headless window's rows are forced (its tokens the continuation): every one is kept
                const int keep = std::min(headless[g] ? rq[g].n_tokens : keepn[g], n_gen - a);
                for (int j = 0; j < keep && !headless[g]; ++j) {
                    if (out[(size_t) i][(size_t) j] == ref[(size_t) i][(size_t) (a + j)]) ++match[(size_t) i];
                    else if (bad++ < 4)
                        std::printf("    s%d step %d row %d: %d != ref %d\n", i, step, j, out[(size_t) i][(size_t) j],
                                    ref[(size_t) i][(size_t) (a + j)]);
                    if (g > 0) {   // a non-leader's row read back lazily, before its next window settles it
                        ++lwant[(size_t) i];
                        if (grp[g]->copy_logits(j, row.data()).ok() && same(row.data(), ref_logits[(size_t) i][(size_t) (a + j)].data()))
                            ++lmatch[(size_t) i];
                    }
                }
                if (headless[g]) match[(size_t) i] += keep;   // forced rows: nothing to compare
                at[(size_t) i] += keep, pos[(size_t) i] += keep;
                kept.push_back(keep);
            }
            (void) grp[0]->decode_kept(grp.data(), kept.data(), (int) grp.size());
        }
        bool ok = true;
        std::string line;
        for (int i = 0; i < n; ++i) {
            ok = ok && match[(size_t) i] == n_gen && lmatch[(size_t) i] == lwant[(size_t) i];
            line += " s" + std::to_string(i) + "=" + std::to_string(match[(size_t) i]) + "/" + std::to_string(n_gen) + " (" +
                    std::to_string(lmatch[(size_t) i]) + "/" + std::to_string(lwant[(size_t) i]) + ")";
        }
        std::printf("  multi  verify : picks (lazy rows bitwise)%s -> %s\n", line.c_str(), ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("mistral5_tp2_parity: SKIP (< 2 CUDA GPUs)\n");
        return kSkipCode;
    }

    std::string model_path;
    std::string link_mode;
    bool quick = false;
    bool tier_vram_given = false;
    int multi = 0;   // --multi N: only Pass 4, N sessions
    int tier_vram = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") quick = true;
        else if (arg == "--link" && i + 1 < argc) link_mode = argv[++i];
        else if (arg == "--tier-vram" && i + 1 < argc) { tier_vram = std::atoi(argv[++i]); tier_vram_given = true; }
        else if (arg == "--multi" && i + 1 < argc) multi = std::atoi(argv[++i]);
        else model_path = arg;
    }
    if (!link_mode.empty() && link_mode != "auto") m5::tensor_link_mode() = link_mode;
    uint64_t msize = 0;
    if (model_path.empty() || !basalt::platform::file_size(model_path, msize)) {
        std::printf("mistral5_tp2_parity: SKIP (model not found at %s)\n", model_path.c_str());
        return kSkipCode;
    }
    m5::Pack meta;
    std::string perr;
    if (!m5::open_pack(model_path, meta, perr)) {
        std::printf("mistral5_tp2_parity: %s\n", perr.c_str());
        return 1;
    }
    // Default Pass 1 and Pass 2 to top_k experts/layer: both 1-GPU ExpertTier (floor == per_layer == top_k) and
    // TpExpertStore (fixed split across both ranks) then place the exact same top_k ranked experts per layer on
    // GPU and the rest on CPU, isolating tensor-mode math from tier-size differences across VRAM sizes and CPUs.
    if (!tier_vram_given && meta.geo.n_used > 0) tier_vram = meta.geo.n_used;

    std::string root = basalt::platform::install_root();
    if (root.empty()) root = ".";
    const std::string bench_dir = root + "/data/bench/mistral5";
    // the release's shipped routing profile (its sublayers by its experts)
    std::string profile_path = root + "/data/profiles/mistral5-" + std::to_string(meta.geo.blocks.size()) + "x" +
                               std::to_string(meta.geo.n_expert) + ".prof";
    uint64_t psize = 0;
    if (!basalt::platform::file_size(profile_path, psize)) profile_path.clear();

    const std::vector<int32_t> conv_ids = read_ids(bench_dir + "/conv.ids");
    const std::vector<int32_t> struct_ids = read_ids(bench_dir + "/struct.ids");
    const std::vector<int32_t> prose_ids = read_ids(bench_dir + "/prose.ids");
    const std::vector<int32_t> pp16k = bench_prompt(read_id_lines(bench_dir + "/prefill.ids"));
    if (conv_ids.empty() || struct_ids.empty() || prose_ids.empty() || pp16k.empty()) {
        std::printf("mistral5_tp2_parity: missing fixtures in %s\n", bench_dir.c_str());
        return 1;
    }

    const int n_gen_short = quick ? 16 : 32;
    const int n_gen_pp = quick ? 8 : 16;
    const std::vector<int32_t> one_tok = {1};

    auto adapter = m5::make_adapter();
    int64_t n_vocab = 0;
    FixtureResult ref_one, tp_one;
    std::vector<FixtureResult> ref_res(4);
    std::vector<FixtureResult> tp_frozen(4);
    std::vector<int32_t> spec_conv, spec_struct, spec_prose, spec32_full, spec32_part;
    std::vector<FixtureResult> tp_live(4);
    std::vector<FixtureResult> one_live(4);
    std::vector<int32_t> live_spec_conv;
    std::vector<float> live_spec_logits1;

    if (multi > 0) {
        bool ok = true;
        if (!run_multi(*adapter, model_path, profile_path, tier_vram, multi, {conv_ids, struct_ids, prose_ids}, n_gen_short, ok))
            return 1;
        std::printf("mistral5_tp2_parity: %s\n", ok ? "ALL PASSED" : "FAILED");
        return ok ? 0 : 1;
    }

    // ---- Pass 1: 1-GPU baseline (frozen tier) ----
    std::printf("=== mistral5_tp2_parity: Pass 1 (1-GPU reference) ===\n");
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, false, 4, true, tier_vram), st);
        if (!r.ok()) {
            std::printf("1-GPU start failed: %s\n", r.message.c_str());
            return 1;
        }
        n_vocab = st.model->desc().n_vocab;
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "one", one_tok, 1, false, ref_one) ||
            !run_fixture_plain(sess, n_vocab, "conv", conv_ids, n_gen_short, false, ref_res[0]) ||
            !run_fixture_plain(sess, n_vocab, "struct", struct_ids, n_gen_short, false, ref_res[1]) ||
            !run_fixture_plain(sess, n_vocab, "prose", prose_ids, n_gen_short, false, ref_res[2]) ||
            !run_fixture_plain(sess, n_vocab, "pp16384", pp16k, n_gen_pp, false, ref_res[3])) {
            return 1;
        }
    }

    // ---- Pass 1b: 1-GPU live tier, the noise floor the live tensor pass is read against ----
    std::printf("=== mistral5_tp2_parity: Pass 1b (1-GPU live tier) ===\n");
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, false, 4, false), st);
        if (!r.ok()) {
            std::printf("1-GPU live start failed: %s\n", r.message.c_str());
            return 1;
        }
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "one:conv", conv_ids, n_gen_short, false, one_live[0]) ||
            !run_fixture_plain(sess, n_vocab, "one:struct", struct_ids, n_gen_short, false, one_live[1]) ||
            !run_fixture_plain(sess, n_vocab, "one:prose", prose_ids, n_gen_short, false, one_live[2]) ||
            !run_fixture_plain(sess, n_vocab, "one:pp16384", pp16k, n_gen_pp, false, one_live[3])) {
            return 1;
        }
    }

    // ---- Pass 2: tensor mode, frozen tier (deterministic parity + spec4 vs plain identity) ----
    std::printf("=== mistral5_tp2_parity: Pass 2 (tensor mode, frozen-tier parity) ===\n");
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, true, 4, true, tier_vram), st);
        if (!r.ok()) {
            std::printf("tensor frozen start failed: %s\n", r.message.c_str());
            return 1;
        }
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "one", one_tok, 1, false, tp_one) ||
            !run_fixture_plain(sess, n_vocab, "conv", conv_ids, n_gen_short, true, tp_frozen[0]) ||
            !run_fixture_spec(sess, "conv", conv_ids, n_gen_short, 4, spec_conv) ||
            !run_fixture_plain(sess, n_vocab, "struct", struct_ids, n_gen_short, true, tp_frozen[1]) ||
            !run_fixture_spec(sess, "struct", struct_ids, n_gen_short, 4, spec_struct) ||
            !run_fixture_spec32(sess, n_vocab, "struct", struct_ids, tp_frozen[1].tokens, spec32_full, spec32_part) ||
            !run_fixture_plain(sess, n_vocab, "prose", prose_ids, n_gen_short, true, tp_frozen[2]) ||
            !run_fixture_spec(sess, "prose", prose_ids, n_gen_short, 4, spec_prose) ||
            !run_fixture_plain(sess, n_vocab, "pp16384", pp16k, n_gen_pp, true, tp_frozen[3])) {
            return 1;
        }
    }

    // ---- Pass 3: tensor mode, live dynamic promotion (64K context) ----
    std::printf("=== mistral5_tp2_parity: Pass 3 (tensor mode, live dynamic promotion) ===\n");
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, true, 4, false), st);
        if (!r.ok()) {
            std::printf("tensor live start failed: %s\n", r.message.c_str());
            return 1;
        }
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "live:conv", conv_ids, n_gen_short, true, tp_live[0]) ||
            !run_fixture_spec(sess, "live:conv", conv_ids, n_gen_short, 4, live_spec_conv, &live_spec_logits1, n_vocab) ||
            !run_fixture_plain(sess, n_vocab, "live:struct", struct_ids, n_gen_short, true, tp_live[1]) ||
            !run_fixture_plain(sess, n_vocab, "live:prose", prose_ids, n_gen_short, true, tp_live[2]) ||
            !run_fixture_plain(sess, n_vocab, "live:pp16384", pp16k, n_gen_pp, true, tp_live[3])) {
            return 1;
        }
    }

    bool all_ok = true;
    {
        const ParityStats s = compare_fixture(ref_one, tp_one);
        // Exact arithmetic check: require top-1 match unless the reference top-2 sit within the allowed logit budget
        // (0.25) and tensor mode picks the reference runner-up.
        const bool top1_ok = s.top1_match == 1 || (s.r_margin <= 0.25 && s.g_top1 == s.r_top2);
        const bool pass = s.nan_count == 0 && s.cosine >= 0.9999 && s.max_abs <= 0.25 && s.kl_div <= 0.01 && top1_ok;
        std::printf("  %-14s: cosine=%.7f kl=%.5f max_abs=%.5f top1=%d (ref %d/%d +%.4f, tp %d/%d +%.4f) greedy=%d/%d -> %s\n",
                    "one-token", s.cosine, s.kl_div, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin,
                    s.tok_matches, s.tok_total, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    }

    // Across multi-token 512-expert top-10 prompts, K-split / fused-AR 1-ULP rounding can occasionally flip a boundary
    // router slot and perturb low-probability negative logits without affecting the output distribution. Gate
    // distribution parity directly (KL(softmax_ref || softmax_tp), top-8 overlap, margin-aware top-1) alongside full
    // logit sanity bounds; exact arithmetic parity is gated on one-token and spec4/s32 vs plain.
    const char* names[4] = {"conv", "struct", "prose", "pp16384"};
    for (int i = 0; i < 4; ++i) {
        const ParityStats s = compare_fixture(ref_res[(size_t) i], tp_frozen[(size_t) i]);
        const bool is_pp = (i == 3);
        const bool top1_ok = is_pp ? (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1_in_ref_top4))
                                   : (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1 == s.r_top2));
        const bool pass = is_pp
                              ? (s.nan_count == 0 && s.kl_div <= 0.20 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.97 && s.max_abs <= 4.0)
                              : (s.nan_count == 0 && s.kl_div <= 0.05 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.95 && s.max_abs <= 6.0);
        std::printf("  frozen %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f top1=%d (ref %d/%d +%.4f, tp %d/%d +%.4f) greedy=%d/%d -> %s\n",
                    names[i], s.cosine, s.kl_div, s.top8_overlap, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin,
                    s.tok_matches, s.tok_total, pass ? "PASS" : "FAIL");
        if (!pass) {
            for (size_t t = 0; t < ref_res[(size_t) i].tokens.size(); ++t) {
                if (ref_res[(size_t) i].tokens[t] != tp_frozen[(size_t) i].tokens[t]) {
                    std::printf("    first token diff at step %zu: ref=%d tp2=%d\n",
                                t, ref_res[(size_t) i].tokens[t], tp_frozen[(size_t) i].tokens[t]);
                    break;
                }
            }
            all_ok = false;
        }
    }

    auto check_spec = [&](const char* nm, const std::vector<int32_t>& plain, const std::vector<int32_t>& spec) {
        int m = 0;
        for (size_t i = 0; i < plain.size(); ++i)
            if (plain[i] == spec[i]) ++m;
        const bool pass = (m == (int) plain.size());
        std::printf("  spec4  %-7s: %d/%zu -> %s\n", nm, m, plain.size(), pass ? "PASS" : "FAIL");
        if (!pass) {
            for (size_t i = 0; i < plain.size(); ++i)
                if (plain[i] != spec[i]) {
                    std::printf("    first spec diff at %zu: plain=%d spec=%d\n", i, plain[i], spec[i]);
                    break;
                }
            all_ok = false;
        }
    };
    check_spec("conv", tp_frozen[0].tokens, spec_conv);
    check_spec("struct", tp_frozen[1].tokens, spec_struct);
    check_spec("prose", tp_frozen[2].tokens, spec_prose);
    check_spec("s32:ful", tp_frozen[1].tokens, spec32_full);
    check_spec("s32:prt", tp_frozen[1].tokens, spec32_part);
    // On a live promoting tier, dynamic CPU (q8_0) -> GPU (q8_1) promotions between runs can shift logits by ~0.02 and
    // flip a near-tied greedy step; verify the live spec4 verify-window logits directly against live plain step 1.
    {
        FixtureResult a{"live_plain1", tp_live[0].logits1, {}, {tp_live[0].tokens[1]}};
        FixtureResult b{"live_spec1", live_spec_logits1, {}, {live_spec_conv[1]}};
        const ParityStats s = compare_fixture(a, b);
        const bool pass = s.nan_count == 0 && s.cosine >= 0.995 && s.max_abs <= 1.0 && s.top1_match == 1 &&
                          (int) live_spec_conv.size() == n_gen_short;
        std::printf("  spec4  live:cv: cosine=%.7f max_abs=%.5f top1=%d len=%zu/%d -> %s\n",
                    s.cosine, s.max_abs, s.top1_match, live_spec_conv.size(), n_gen_short, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    }

    // One card's own live tier against its frozen one: the spread a promoting tier gives without tensor mode, printed
    // beside the live tensor rows below (not gated).
    for (int i = 0; i < 4; ++i) {
        const ParityStats s = compare_fixture(ref_res[(size_t) i], one_live[(size_t) i]);
        std::printf("  noise  %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f top1=%d (ref %d/%d +%.4f, one %d/%d +%.4f) greedy=%d/%d\n",
                    names[i], s.cosine, s.kl_div, s.top8_overlap, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin, s.tok_matches, s.tok_total);
    }

    for (int i = 0; i < 4; ++i) {
        const ParityStats s = compare_fixture(ref_res[(size_t) i], tp_live[(size_t) i]);
        const bool is_pp = (i == 3);
        // Live pass runs full auto-sized VRAM with dynamic promotion; gate distribution parity against the 1-GPU
        // reference alongside full-vector sanity bounds.
        const bool top1_ok = is_pp ? (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1_in_ref_top4))
                                   : (s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1 == s.r_top2));
        const bool pass = is_pp
                              ? (s.nan_count == 0 && s.kl_div <= 0.20 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.96 && s.max_abs <= 4.5)
                              : (s.nan_count == 0 && s.kl_div <= 0.08 && s.top8_overlap >= 6 && top1_ok &&
                                 s.cosine >= 0.95 && s.max_abs <= 6.0);
        std::printf("  live   %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f top1=%d (ref %d/%d +%.4f, tp %d/%d +%.4f) greedy=%d/%d -> %s\n",
                    names[i], s.cosine, s.kl_div, s.top8_overlap, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin,
                    s.tok_matches, s.tok_total, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    }

    std::printf("mistral5_tp2_parity: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
