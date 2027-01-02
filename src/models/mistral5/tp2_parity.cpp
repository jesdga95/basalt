// src/models/mistral5/tp2_parity.cpp - End-to-end 1-GPU vs --gpu-mode tensor parity check for Mistral 5.
// Verifies:
//   1) Single-token parity (1 GPU vs tensor mode: cosine >= 0.9999, max_abs <= 0.25, KL <= 0.01).
//   2) Frozen-tier 1 GPU vs tensor mode distribution and logit parity across conv, struct, prose and pp16384 using
//      matched GPU/CPU expert residency (top_k experts/layer by default, isolating tensor-mode math from tier-size
//      differences), plus exact greedy identity for --spec 4 against --spec 0 (full and split 32-row windows).
//   3) Live tier (dynamic promotion) tensor-mode stability at --max-context 65536 --kv int8 --spec 4, including the
//      lazy full-logit re-gather (copy_logits / row_logprobs after a greedy step) and CUDA graph replay.
//   4) Batched sessions: 4 tensor sessions decoded together through decode_batch (one row each per round),
//      slot 0 compared against its solo plain run (step-0 logits + greedy tokens). Then a mixed one-row and
//      two-row batch with a rejected draft, followed by solo windows on both sessions.
// Usage: mistral5_tp2_parity <model.basalt> [--quick] [--link auto|p2p|host] [--tier-vram N].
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

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    std::vector<int32_t> out;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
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

// Pass 4: prefill each prompt up to the token starting its first window.
bool prefill_batch_slot(bm::ModelSession& sess, const std::vector<int32_t>& prompt, int slot) {
    sess.kv_trim(0);
    if (prompt.size() == 1) return true;
    bm::PrefillRequest pr;
    pr.tokens = prompt.data();
    pr.n_tokens = (int) prompt.size() - 1;
    pr.pos = 0;
    if (bm::Result r = sess.prefill_chunk(pr); !r.ok()) {
        std::printf("[batch] slot %d prefill failed: %s\n", slot, r.message.c_str());
        return false;
    }
    return true;
}

// Every session prefills its own prompt, then all decode together
// through decode_batch (one row per session per round, greedy). Slot 0's step-0
// logits and tokens are captured for comparison against its solo plain run.
bool run_fixture_batched(std::vector<bm::ModelSession*>& sess, int64_t n_vocab, const std::string& name,
                         const std::vector<const std::vector<int32_t>*>& prompts, int n_gen, FixtureResult& out0,
                         std::vector<std::vector<int32_t>>& all_tokens) {
    const int n = (int) sess.size();
    out0.name = name;
    out0.logits0.assign((size_t) n_vocab, 0.0f);
    out0.tokens.clear();
    all_tokens.assign((size_t) n, {});
    std::vector<int32_t> cur((size_t) n), nextv((size_t) n, -1);
    std::vector<int64_t> pos((size_t) n, 0);
    for (int i = 0; i < n; ++i) {
        const std::vector<int32_t>& prompt = *prompts[(size_t) i];
        if (!prefill_batch_slot(*sess[(size_t) i], prompt, i)) return false;
        cur[(size_t) i] = prompt.back();
        pos[(size_t) i] = (int64_t) prompt.size() - 1;
    }
    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;
    for (int step = 0; step < n_gen; ++step) {
        std::vector<bm::DecodeRequest> reqs((size_t) n);
        for (int i = 0; i < n; ++i) {
            bm::DecodeRequest& dr = reqs[(size_t) i];
            dr.tokens = &cur[(size_t) i];
            dr.n_tokens = 1;
            dr.pos = pos[(size_t) i];
            dr.next_token = &nextv[(size_t) i];
            dr.sampling = &sp;
            if (i == 0 && step == 0) dr.logits = out0.logits0.data();
        }
        if (bm::Result r = sess[0]->decode_batch(sess.data(), reqs.data(), n); !r.ok()) {
            std::printf("[%s batch] decode_batch step %d failed: %s\n", name.c_str(), step, r.message.c_str());
            return false;
        }
        for (int i = 0; i < n; ++i) {
            all_tokens[(size_t) i].push_back(nextv[(size_t) i]);
            cur[(size_t) i] = nextv[(size_t) i];
            ++pos[(size_t) i];
        }
    }
    out0.tokens = all_tokens[0];
    return true;
}

// Both slots keep one row. Only the first advanced its scan and convolution in place. The first solo
// call settles the batch, the second settles a normal one-row window on the same session.
bool run_fixture_mixed(bm::ModelSession* const* sess, int64_t n_vocab,
                       const std::vector<const std::vector<int32_t>*>& prompts,
                       const FixtureResult& single, const FixtureResult& multi) {
    const FixtureResult* ref[] = {&single, &multi};
    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;
    const int32_t rejected = (multi.tokens[0] + 1) % (int) n_vocab;
    const int32_t inputs[][2] = {{prompts[0]->back(), 0}, {prompts[1]->back(), rejected}};
    int32_t picks[2][2] = {{-1, -1}, {-1, -1}};
    bm::DecodeRequest batch[2];
    for (int i = 0; i < 2; ++i) {
        if (!prefill_batch_slot(*sess[i], *prompts[i], i)) return false;
        batch[i].tokens = inputs[i];
        batch[i].n_tokens = i + 1;
        batch[i].pos = (int64_t) prompts[i]->size() - 1;
        batch[i].row_tokens = picks[i];
        batch[i].sampling = &sp;
    }
    if (bm::Result r = sess[0]->decode_batch(sess, batch, 2); !r.ok()) {
        std::printf("[mixed] decode_batch failed: %s\n", r.message.c_str());
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        int32_t cur = picks[i][0];
        if (cur != ref[i]->tokens[0]) {
            std::printf("[mixed] slot %d batch pick %d != solo %d\n", i, cur, ref[i]->tokens[0]);
            return false;
        }
        FixtureResult settled;
        settled.logits0.resize((size_t) n_vocab);
        for (int step = 1; step <= 2; ++step) {
            int32_t next = -1;
            bm::DecodeRequest dr;
            dr.tokens = &cur;
            dr.n_tokens = 1;
            dr.pos = batch[i].pos + step;
            dr.next_token = &next;
            dr.sampling = &sp;
            if (step == 1) dr.logits = settled.logits0.data();
            if (bm::Result r = sess[i]->decode_window(dr); !r.ok()) {
                std::printf("[mixed] slot %d solo step %d failed: %s\n", i, step, r.message.c_str());
                return false;
            }
            if (next != ref[i]->tokens[(size_t) step]) {
                std::printf("[mixed] slot %d step %d pick %d != solo %d\n", i, step, next, ref[i]->tokens[(size_t) step]);
                return false;
            }
            cur = next;
        }
        // A damaged history can still pick the expected token. Check the distribution after settling too.
        const ParityStats s = compare_fixture({ref[i]->name, ref[i]->logits1, {}, {}}, settled);
        std::printf("  mixed  %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f\n",
                    ref[i]->name.c_str(), s.cosine, s.kl_div, s.top8_overlap, s.max_abs);
        if (s.nan_count || s.kl_div > 0.05 || s.top8_overlap < 6 || s.cosine < 0.95 || s.max_abs > 6.0) return false;
    }
    std::printf("  mixed  one-row + partial keep (1/2), then two solo steps per slot -> PASS\n");
    return true;
}

bm::LoadRequest make_req(const std::string& model_path, const std::string& profile_path,
                         bool tensor, int spec, bool frozen, int tier_vram = -1, int sessions = 1) {
    bm::LoadRequest req;
    req.paths = {model_path};
    req.kv = "int8";
    req.max_context = 65536;
    req.spec = spec;
    req.sessions = sessions;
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
    int tier_vram = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") quick = true;
        else if (arg == "--link" && i + 1 < argc) link_mode = argv[++i];
        else if (arg == "--tier-vram" && i + 1 < argc) { tier_vram = std::atoi(argv[++i]); tier_vram_given = true; }
        else model_path = arg;
    }
    if (!link_mode.empty() && link_mode != "auto") m5::tensor_link_mode() = link_mode;
    uint64_t msize = 0;
    if (model_path.empty() || !basalt::platform::file_size(model_path, msize)) {
        std::printf("mistral5_tp2_parity: SKIP (model not found at %s)\n", model_path.c_str());
        return kSkipCode;
    }
    if (!tier_vram_given) {
        // Default Pass 1 and Pass 2 to top_k experts/layer: both 1-GPU ExpertTier (floor == per_layer == top_k) and
        // TpExpertStore (fixed split across both ranks) then place the exact same top_k ranked experts per layer on
        // GPU and the rest on CPU, isolating tensor-mode math from tier-size differences across VRAM sizes and CPUs.
        m5::Pack meta;
        std::string perr;
        if (m5::open_pack(model_path, meta, perr) && meta.geo.n_used > 0) tier_vram = meta.geo.n_used;
    }

    std::string root = basalt::platform::install_root();
    if (root.empty()) root = ".";
    const std::string bench_dir = root + "/data/bench/mistral5";
    std::string profile_path = root + "/data/profiles/mistral5-72x512.prof";
    uint64_t psize = 0;
    if (!basalt::platform::file_size(profile_path, psize)) profile_path.clear();

    const std::vector<int32_t> conv_ids = read_ids(bench_dir + "/conv.ids");
    const std::vector<int32_t> struct_ids = read_ids(bench_dir + "/struct.ids");
    const std::vector<int32_t> prose_ids = read_ids(bench_dir + "/prose.ids");
    std::vector<int32_t> pf_src = read_ids(bench_dir + "/prefill.ids");
    if (conv_ids.empty() || struct_ids.empty() || prose_ids.empty() || pf_src.empty()) {
        std::printf("mistral5_tp2_parity: missing fixtures in %s\n", bench_dir.c_str());
        return 1;
    }
    std::vector<int32_t> pp16k;
    pp16k.reserve(16384);
    while (pp16k.size() < 16384) {
        const size_t take = std::min(pf_src.size(), 16384 - pp16k.size());
        pp16k.insert(pp16k.end(), pf_src.begin(), pf_src.begin() + (std::ptrdiff_t) take);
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
    std::vector<int32_t> live_spec_conv;
    std::vector<float> live_spec_logits1;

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

    // ---- Pass 4: tensor mode, 4 sessions decoded as one batch (slot 0 vs solo plain) ----
    std::printf("=== mistral5_tp2_parity: Pass 4 (tensor mode, batched sessions) ===\n");
    FixtureResult batch_out;
    std::vector<std::vector<int32_t>> batch_tokens;
    bool batch_ran = false;
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, true, 4, true, tier_vram, 4), st);
        if (!r.ok()) {
            std::printf("tensor batched start failed: %s\n", r.message.c_str());
            return 1;
        }
        std::vector<bm::ModelSession*> sptrs;
        for (auto& s : st.sessions) sptrs.push_back(s.get());
        const std::vector<const std::vector<int32_t>*> prompts = {&prose_ids, &conv_ids, &struct_ids, &prose_ids};
        if (sptrs.size() != prompts.size()) {
            std::printf("tensor batched start returned %zu sessions, expected %zu\n", sptrs.size(), prompts.size());
            return 1;
        }
        batch_ran = run_fixture_batched(sptrs, n_vocab, "batch", prompts, n_gen_short, batch_out, batch_tokens);
        if (!batch_ran || !run_fixture_mixed(sptrs.data(), n_vocab, prompts, tp_frozen[2], tp_frozen[0])) return 1;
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

    {
        const ParityStats s = compare_fixture(tp_frozen[2], batch_out);
        const bool top1_ok = s.top1_match == 1 || (s.r_margin <= 0.50 && s.g_top1 == s.r_top2);
        const bool tokens_ok = batch_ran && s.tok_total == n_gen_short && s.tok_matches >= n_gen_short - 1;
        const bool pass = batch_ran && s.nan_count == 0 && s.kl_div <= 0.05 && s.top8_overlap >= 6 && top1_ok &&
                          s.cosine >= 0.95 && s.max_abs <= 6.0 && tokens_ok;
        std::printf("  batch  %-7s: cosine=%.7f kl=%.5f top8=%d/8 max_abs=%.5f top1=%d (ref %d/%d +%.4f, tp %d/%d +%.4f) greedy=%d/%d -> %s\n",
                    "prose", s.cosine, s.kl_div, s.top8_overlap, s.max_abs, s.top1_match,
                    s.r_top1, s.r_top2, s.r_margin, s.g_top1, s.g_top2, s.g_margin,
                    s.tok_matches, s.tok_total, pass ? "PASS" : "FAIL");
        if (!pass) {
            for (size_t t = 0; t < tp_frozen[2].tokens.size() && t < batch_out.tokens.size(); ++t) {
                if (tp_frozen[2].tokens[t] != batch_out.tokens[t]) {
                    std::printf("    first batch token diff at step %zu: solo=%d batched=%d\n",
                                t, tp_frozen[2].tokens[t], batch_out.tokens[t]);
                    break;
                }
            }
            all_ok = false;
        }
    }

    std::printf("mistral5_tp2_parity: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
