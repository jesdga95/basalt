// tests/models/dory2/forward_test.cpp - a pack through the model's own start, session and forward pass (GPU):
//   dory2_forward_test PACK REF [CONTEXT [LOOP_DRAFT]]
// CONTEXT (default 8192) sizes the cache: the attention splits its work by it. LOOP_DRAFT (default 0) sets --loop-draft:
// the drafts run on the main cache: a greedy decode with the chain's drafts keeps the plain run's tokens and logits.
// Its inputs: M=tests/models/dory2/make_reference.py, RELEASE a folder with the release's config and tokenizer files:
//   python3 $M checkpoint RELEASE CKPT [--nvfp4] [--rank N]
//   python3 tools/convert/convert.py --checkpoint CKPT --out PACK
//   python3 $M reference CKPT LOOPS TOKENS REF
// REF (little endian): int32 loops, n, n_vocab; n int32 token ids; [n][n_vocab] float32 logits of a reference run.
// The reference rounds what the kernels round: the products' activations to bf16, and in the attention K, V, the scaled
// query and a chunk's probabilities to fp16. Single precision flips some of those roundings, so the bounds hold for a model
// whose layers do not amplify them. Decoding token by token must give the reference's logits; every cut of the same tokens into prompt parts, and a
// continuation from a restored checkpoint, must give the decode's own logits bit for bit.
#include "models/dory2/adapter.hpp"
#include "models/dory2/model.hpp"
#include "models/dory2/session.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
void need(const model::Result& r, const std::string& what) {
    if (r.ok()) return;
    std::printf("FAIL %s: %s\n", what.c_str(), r.message.c_str());
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::printf("usage: %s PACK REF [CONTEXT [LOOP_DRAFT]]\n", argv[0]);
        return 2;
    }
    std::ifstream f(argv[2], std::ios::binary);
    int32_t head[3] = {};
    f.read((char*) head, sizeof head);
    const int loops = head[0], n = head[1], vocab = head[2];
    if (!f || n < 2 || vocab < 1) {
        std::printf("FAIL cannot read %s\n", argv[2]);
        return 1;
    }
    std::vector<int32_t> tokens((size_t) n);
    std::vector<float> want((size_t) n * vocab);
    f.read((char*) tokens.data(), (std::streamsize) (tokens.size() * 4));
    f.read((char*) want.data(), (std::streamsize) (want.size() * 4));
    if (!f) {
        std::printf("FAIL %s is short\n", argv[2]);
        return 1;
    }

    models::dory2::loops_flag() = loops;
    models::dory2::loop_draft_flag() = argc == 5 ? std::atoi(argv[4]) : 0;
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = std::max(n, argc == 4 ? std::atoi(argv[3]) : 8192);
    model::Started started;
    need(models::dory2::make_adapter()->start(req, started), "start");
    check(started.model->desc().n_vocab == vocab, "the pack has the reference's vocabulary");
    if (failures) return 1;
    model::ModelSession& s = *started.sessions[0];

    const auto decode = [&](int64_t pos, float* out) {
        model::DecodeRequest r;
        int32_t next = -1;
        r.tokens = &tokens[(size_t) pos], r.n_tokens = 1, r.pos = pos, r.next_token = &next, r.logits = out;
        need(s.decode_window(r), "decode at " + std::to_string(pos));
        check(next == (int32_t) (std::max_element(out, out + vocab) - out), "the pick at " + std::to_string(pos) + " is the largest logit");
    };
    const auto prefill = [&](int64_t pos, int count) {
        model::PrefillRequest r;
        r.tokens = &tokens[(size_t) pos], r.n_tokens = count, r.pos = pos;
        need(s.prefill_chunk(r), "prefill at " + std::to_string(pos));
    };
    const size_t row = (size_t) vocab * sizeof(float);

    // token by token against the reference
    std::vector<float> got(want.size());
    std::vector<double> off_by((size_t) n);
    double sum = 0;
    int same = 0;
    for (int i = 0; i < n; ++i) {
        float* g = &got[(size_t) i * vocab];
        const float* w = &want[(size_t) i * vocab];
        decode(i, g);
        for (int v = 0; v < vocab; ++v) {
            const double d = std::fabs((double) g[v] - w[v]);
            sum += (double) w[v] * w[v];
            if (!(d <= off_by[(size_t) i])) off_by[(size_t) i] = d;
        }
        same += std::max_element(g, g + vocab) - g == std::max_element(w, w + vocab) - w;
    }
    const double rms = std::sqrt(sum / (double) want.size());
    const bool finite = std::all_of(off_by.begin(), off_by.end(), [](double d) { return std::isfinite(d); });
    check(finite, "every logit is finite");
    if (!finite) return 1;
    std::sort(off_by.begin(), off_by.end());
    const double median = off_by[(size_t) n / 2], worst = off_by.back();
    std::printf("%d loops, %d tokens: max |difference| median token %.3e, worst %.3e, logits rms %.3f, same top token %d/%d\n", loops, n, median,
                worst, rms, same, n);
    check(median < 2e-2 * rms, "the median token within 2% of the reference's rms");
    check(worst < 5e-2 * rms, "every token within 5% of the reference's rms");
    check(same * 100 >= n * 97, "the reference's top token at 97% of the positions");

    // every cut of the prompt gives the decode's bits
    std::vector<float> last((size_t) vocab);
    for (const int cut : {1, 3, 17, 127, 128, 129, n - 1}) {
        if (cut >= n) continue;
        for (int at = 0; at < n - 1; at += cut) prefill(at, std::min(cut, n - 1 - at));
        decode(n - 1, last.data());
        check(std::memcmp(last.data(), &got[(size_t) (n - 1) * vocab], row) == 0, "prompt parts of " + std::to_string(cut) + " give the decode's bits");
    }

    // a checkpoint halfway: its state and cells back, then the rest again
    const int half = n / 2;
    prefill(0, half);
    core::RunningState st;
    need(s.running_state(half, true, st), "running_state");
    check(st.bytes() == s.running_bytes(), "running_bytes is the state's size");
    std::vector<uint8_t> kept(st.regions_bytes());
    size_t off = 0;
    for (const auto& r : st.regions) {
        check(cudaMemcpy(kept.data() + off, r.dev, r.bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "checkpoint read");
        off += r.bytes;
    }
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, half), "save_cells");
    std::vector<int32_t> other(tokens.rbegin(), tokens.rend());
    tokens.swap(other);
    prefill(0, n - 1);   // another conversation over the same cells
    tokens.swap(other);
    model::DecodeRequest bad;
    bad.tokens = &tokens[(size_t) half], bad.n_tokens = 1, bad.pos = half;
    check(!s.decode_window(bad).ok(), "a window away from the running state is refused");
    // the server's order on a session that holds something else: the state's size, the cells, then the state
    prefill(0, 1);
    need(s.running_state(half, false, st), "running_state asked for its size before the cells are back");
    check(st.bytes() == kept.size(), "the size asked for is the kept state's");
    need(s.restore_cells(cells, half), "restore_cells");
    need(s.running_state(half, false, st), "running_state to restore");
    off = 0;
    for (const auto& r : st.regions) {
        check(cudaMemcpy(r.dev, kept.data() + off, r.bytes, cudaMemcpyHostToDevice) == cudaSuccess, "checkpoint write");
        off += r.bytes;
    }
    need(s.running_restored(half, st.head.data()), "running_restored");
    if (n - 1 > half) prefill(half, n - 1 - half);
    decode(n - 1, last.data());
    check(std::memcmp(last.data(), &got[(size_t) (n - 1) * vocab], row) == 0, "a restored checkpoint gives the decode's bits");

    // a sampled window repeats with its seed and draw index, and a masked redraw keeps to the mask
    kernels::SamplerParams sp;
    sp.top_k = 0, sp.top_p = 1.0f, sp.seed = 5;
    const auto sampled = [&](uint64_t counter) {
        prefill(0, half);
        model::DecodeRequest r;
        int32_t next = -1;
        sp.counter = counter;
        r.tokens = &tokens[(size_t) half], r.n_tokens = 1, r.pos = half, r.next_token = &next, r.sampling = &sp;
        need(s.decode_window(r), "sampled window");
        return next;
    };
    std::vector<int32_t> a, b;
    for (uint64_t c = 0; c < 4; ++c) a.push_back(sampled(c));
    for (uint64_t c = 0; c < 4; ++c) b.push_back(sampled(c));
    check(a == b, "the same seed and draw index give the same token");
    check(std::any_of(a.begin(), a.end(), [&](int32_t t) { return t != a[0]; }), "another draw index gives another token");
    std::vector<uint32_t> mask((size_t) (vocab + 31) / 32, 0u);
    mask[1] = 1u << 3;   // token 35 alone
    int32_t only = -1;
    need(s.resample_row(0, mask.data(), nullptr, only), "resample_row");
    check(only == 35, "a masked redraw takes the one token allowed");

    // one row at a time, capture off and on: the same bits for every token, through a cache reset and a loop change
    {
        models::dory2::Dory2Model& dm = *dynamic_cast<models::dory2::Dory2Model*>(started.model.get());
        const int T = 200, base_loops = dm.cache().loops, alt_loops = base_loops > 1 ? base_loops - 1 : base_loops;
        const uint64_t half =
            models::dory2::state_size(dm.geo(), base_loops).position_bytes() / 2 * (uint64_t) dm.cache().context;
        const auto run_rows = [&](bool capture, std::vector<float>& out) {
            dm.forward().set_capture(capture);
            out.assign((size_t) T * vocab, 0.0f);
            check(cudaMemset(dm.cache().k, 0, half) == cudaSuccess && cudaMemset(dm.cache().v, 0, half) == cudaSuccess,
                  "the cache cleared");
            for (int i = 0; i < T; ++i) {
                const int64_t pos = i % 100;   // pos 0 again at token 100
                dm.cache().loops = i >= 150 && i < 170 ? alt_loops : base_loops;
                model::DecodeRequest r;
                int32_t next = -1;
                r.tokens = &tokens[(size_t) pos], r.n_tokens = 1, r.pos = pos, r.next_token = &next,
                r.logits = &out[(size_t) i * vocab];
                need(s.decode_window(r), "row decode at " + std::to_string(i));
            }
            dm.cache().loops = base_loops;
        };
        std::vector<float> plain, graphed;
        run_rows(false, plain);
        run_rows(true, graphed);
        dm.forward().set_capture(true);
        int differ = 0;
        for (int i = 0; i < T; ++i)
            differ += std::memcmp(&plain[(size_t) i * vocab], &graphed[(size_t) i * vocab], row) != 0;
        check(differ == 0, "capture on gives the capture-off bits for all " + std::to_string(T) + " rows (" +
                               std::to_string(differ) + " differ)");
    }

    // windows of 2, 3, 5 and 8 rows: each keeps a prefix (cycling 1..rows) and fills the rest with wrong tokens; the kept
    // rows' logits and the final state are the one-row run's bits
    {
        models::dory2::Dory2Model& dm = *dynamic_cast<models::dory2::Dory2Model*>(started.model.get());
        const int T = std::min(200, n);
        const uint64_t cache_bytes =
            models::dory2::state_size(dm.geo(), dm.cache().loops).position_bytes() / 2 * (uint64_t) dm.cache().context;
        const auto clear = [&]() {
            check(cudaMemset(dm.cache().k, 0, cache_bytes) == cudaSuccess && cudaMemset(dm.cache().v, 0, cache_bytes) == cudaSuccess,
                  "the cache cleared");
        };
        const auto state_of = [&](std::vector<uint8_t>& out) {
            core::RunningState rs;
            need(s.running_state(T, true, rs), "running_state of the window check");
            out.assign(rs.regions_bytes(), 0);
            size_t at = 0;
            for (const auto& r : rs.regions) {
                check(cudaMemcpy(out.data() + at, r.dev, r.bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "state read");
                at += r.bytes;
            }
        };
        std::vector<float> ref((size_t) T * vocab);
        clear();
        for (int i = 0; i < T; ++i) {
            model::DecodeRequest r;
            int32_t next = -1;
            r.tokens = &tokens[(size_t) i], r.n_tokens = 1, r.pos = i, r.next_token = &next, r.logits = &ref[(size_t) i * vocab];
            need(s.decode_window(r), "reference row at " + std::to_string(i));
        }
        std::vector<uint8_t> ref_state;
        state_of(ref_state);

        for (const int rows : {2, 3, 5, 8}) {
            clear();
            std::vector<float> got((size_t) T * vocab, 0.0f);
            std::vector<int32_t> wt((size_t) rows);
            int i = 0, step = 0;
            while (i < T) {
                const int m = std::min(rows, T - i), kept = 1 + step % m;
                for (int t = 0; t < m; ++t) {   // the rows past kept get a wrong token
                    const int32_t tok = tokens[(size_t) (i + t)];
                    wt[(size_t) t] = t < kept ? tok : (tok + 1) % vocab;
                }
                model::DecodeRequest r;
                int32_t next = -1;
                r.tokens = wt.data(), r.n_tokens = m, r.pos = i, r.next_token = &next;
                need(s.decode_window(r), "window of " + std::to_string(m) + " rows at " + std::to_string(i));
                for (int t = 0; t < kept; ++t) need(s.copy_logits(t, &got[(size_t) (i + t) * vocab]), "copy_logits");
                if (step % 2 == 1) {   // every other window settles by decode_kept, the rest by the next position
                    model::ModelSession* one = &s;
                    int keep = kept;
                    need(s.decode_kept(&one, &keep, 1), "decode_kept");
                }
                i += kept;
                ++step;
            }
            int bad = 0;
            for (int t = 0; t < T; ++t) bad += std::memcmp(&got[(size_t) t * vocab], &ref[(size_t) t * vocab], row) != 0;
            std::vector<uint8_t> state;
            state_of(state);
            const std::string name = std::to_string(rows) + "-row windows give the one-row logits for all " + std::to_string(T);
            check(bad == 0, name + " rows (" + std::to_string(bad) + " differ)");
            check(state == ref_state, std::to_string(rows) + "-row windows leave the one-row state");
        }

        // row_logprobs: after a 1-row and a 5-row window, each row's pick and top token are log-softmax of copy_logits
        for (const int rows : {1, 5}) {
            clear();
            model::DecodeRequest r;
            int32_t next = -1;
            r.tokens = tokens.data(), r.n_tokens = rows, r.pos = 0, r.next_token = &next;
            need(s.decode_window(r), "logprobs window of " + std::to_string(rows) + " rows");
            const int top = 3;
            std::vector<int32_t> picks((size_t) rows);
            for (int t = 0; t < rows; ++t) picks[(size_t) t] = tokens[(size_t) (rows - 1 - t)];
            std::vector<float> lp((size_t) rows * kernels::kLogprobStride), lg((size_t) vocab);
            need(s.row_logprobs(0, rows, picks.data(), top, lp.data()), "row_logprobs");
            check(!s.row_logprobs(rows, 1, picks.data(), top, lp.data()).ok(), "a row past the window is refused");
            for (int t = 0; t < rows; ++t) {
                need(s.copy_logits(t, lg.data()), "copy_logits for the logprobs");
                const double mx = *std::max_element(lg.begin(), lg.end());
                double sum = 0;
                for (int v = 0; v < vocab; ++v) sum += std::exp((double) lg[(size_t) v] - mx);
                const double lse = mx + std::log(sum);
                const int best = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
                const float* o = &lp[(size_t) t * kernels::kLogprobStride];
                int32_t top_id = -1;
                std::memcpy(&top_id, &o[2], sizeof(int32_t));
                const double want_pick = (double) lg[(size_t) picks[(size_t) t]] - lse;
                const double want_top = (double) lg[(size_t) best] - lse;
                const std::string at = "row " + std::to_string(t) + " of " + std::to_string(rows);
                check(std::fabs(o[0] - want_pick) < 1e-4, at + ": the pick's log probability");
                check(std::fabs(o[1] - lse) < 1e-4, at + ": the logsumexp");
                check(top_id == best && std::fabs(o[3] - want_top) < 1e-4, at + ": the top token");
            }
        }

        // the mean time of a window of each size, each committed by the next one
        for (const int rows : {1, 2, 4, 8}) {
            clear();
            const int count = T / rows;
            double total = 0;
            for (int w = 0; w < count; ++w) {
                model::DecodeRequest r;
                int32_t next = -1;
                r.tokens = &tokens[(size_t) (w * rows)], r.n_tokens = rows, r.pos = w * rows, r.next_token = &next;
                const auto t0 = std::chrono::steady_clock::now();
                need(s.decode_window(r), "timed window");
                const auto t1 = std::chrono::steady_clock::now();
                if (w > 0) total += std::chrono::duration<double, std::milli>(t1 - t0).count();   // the first one warms up
            }
            std::printf("%d-row window: mean %.3f ms over %d windows\n", rows, total / (count - 1), count - 1);
        }
    }

    // greedy decode of 100 tokens after a 64-token prompt, with drafts on the main cache: the plain run is one-row windows;
    // each draft run keeps the plain run's tokens, and each kept row's logits are the plain run's bits
    if (models::dory2::loop_draft_flag() != 0) {
        models::dory2::Dory2Model& dm = *dynamic_cast<models::dory2::Dory2Model*>(started.model.get());
        models::dory2::Dory2Session& ds = *dynamic_cast<models::dory2::Dory2Session*>(&s);
        const int64_t P = 64, G = 100;
        check(dm.loop_draft() != 0 && n >= P, "drafting is on, and the reference has the 64-token prompt");
        if (failures) return 1;
        // one row at pos, its pick (greedy) returned; out gets its logits when set
        const auto one = [&](int64_t pos, int32_t tok, float* out) {
            model::DecodeRequest r;
            int32_t next = -1;
            r.tokens = &tok, r.n_tokens = 1, r.pos = pos, r.next_token = &next, r.logits = out;
            need(s.decode_window(r), "draft test decode at " + std::to_string(pos));
            return next;
        };
        // the plain run: seq holds the prompt and the picks; plain[k] is the logits after position P - 1 + k
        std::vector<int32_t> seq(tokens.begin(), tokens.begin() + P);
        std::vector<float> plain((size_t) G * vocab);
        for (int64_t q = 0; q < P + G - 1; ++q) {
            const int32_t pick = one(q, seq[(size_t) q], q >= P - 1 ? &plain[(size_t) (q - (P - 1)) * vocab] : nullptr);
            if (q >= P - 1) seq.push_back(pick);
        }
        ds.diag_wrong_drafts(0);
        // a draft run of up to `want` drafts a window; skew makes every draft wrong. Returns false at the first row that differs.
        const auto run = [&](int want, int skew) {
            ds.diag_wrong_drafts(skew);
            std::vector<int32_t> out(tokens.begin(), tokens.begin() + P);
            for (int64_t q = 0; q < P - 1; ++q) one(q, out[(size_t) q], nullptr);
            int64_t p = P - 1;   // the window's start: out[p] is its anchor
            int windows = 0, drafted = 0, accepted = 0;
            bool same = true;
            while ((int64_t) out.size() < P + G && same) {
                const int32_t anchor = out[(size_t) p];
                int32_t ids[8] = {}, win[8] = {};
                float conf[8] = {};
                int nd = 0;
                const auto keep_all = [](const float*, int, int) { return true; };
                need(ds.draft_begin(anchor, p, want), "draft_begin at " + std::to_string(p));
                need(ds.draft_end(ids, conf, want, nd, keep_all), "draft_end at " + std::to_string(p));
                win[0] = anchor;
                for (int j = 0; j < nd; ++j) win[j + 1] = ids[j];
                int32_t picks[8] = {};
                model::DecodeRequest r;
                r.tokens = win, r.n_tokens = nd + 1, r.pos = p, r.row_tokens = picks;
                need(ds.decode_window(r), "draft window at " + std::to_string(p));
                int a = 0;   // drafts kept: each draft equal to the pick before it
                while (a < nd && picks[a] == win[a + 1]) ++a;
                for (int i = 0; i <= a && same; ++i) {   // rows 0..a are kept: their logits are the plain run's
                    const int64_t k = p + i - (P - 1);
                    if (k < 0 || k >= G) continue;
                    std::vector<float> got((size_t) vocab);
                    need(ds.copy_logits(i, got.data()), "draft copy_logits");
                    same = std::memcmp(got.data(), &plain[(size_t) k * vocab], row) == 0;
                    if (!same) check(false, "kept row " + std::to_string(i) + " at position " + std::to_string(p + i) +
                                                " has the plain run's bits");
                }
                for (int j = 1; j <= a; ++j) out.push_back(win[j]);
                out.push_back(picks[a]);
                p += a + 1;
                ++windows, drafted += nd, accepted += a;
            }
            const bool tokens_same = same && out.size() >= (size_t) (P + G) &&
                                     std::memcmp(out.data(), seq.data(), (size_t) (P + G) * sizeof(int32_t)) == 0;
            std::printf("drafts up to %d%s: %d windows, %d drafted, %d accepted\n", want, skew ? " (all wrong)" : "", windows,
                        drafted, accepted);
            check(tokens_same, "the drafts' " + std::to_string(P + G) + " tokens are the plain run's (up to " +
                                   std::to_string(want) + " drafts)");
            return tokens_same;
        };
        bool ok = true;
        for (const int want : {1, 3, 7}) ok = ok && run(want, 0);
        ok = ok && run(7, 1);
        ds.diag_wrong_drafts(0);
        check(ok, "the draft runs ran");
    }

    // a borrowed run: one loop over the main K/V and a copy of the main GDP state (the chain). The chain leaves the main
    // state and the cells below the anchor as they were, and the cells from the anchor on are never read before written.
    {
        models::dory2::Dory2Model& dm = *dynamic_cast<models::dory2::Dory2Model*>(started.model.get());
        models::dory2::Cache& mc = dm.cache();
        const auto& g = dm.geo();
        const int64_t p = 64, W = 4, C = 7;   // anchor, window rows, chain length
        const int64_t kvd = (int64_t) g.n_kv_head * g.head_dim;
        const models::dory2::StateSize ss = models::dory2::state_size(g, mc.loops);
        const uint64_t gbytes = ss.running_bytes(), kv = ss.position_bytes() / 2 * (uint64_t) mc.context;
        const int64_t ninst = (int64_t) (kv / 2) / (mc.context * kvd);   // instances of one K or V buffer
        bool fine = n >= p + 8 && mc.loops >= 1 && ninst >= 1;
        if (!fine) std::printf("borrowed run: the reference is too short or the model has no attention\n");

        cudaStream_t st = nullptr;
        float *dev_out = nullptr, *dev_chain = nullptr, *gdp_copy = nullptr;
        fine = fine && cudaStreamCreate(&st) == cudaSuccess && cudaMalloc(&dev_out, (size_t) W * row) == cudaSuccess &&
               cudaMalloc(&dev_chain, row) == cudaSuccess && cudaMalloc(&gdp_copy, gbytes) == cudaSuccess;
        models::dory2::Cache ch = mc;   // the main K/V, a chain of one loop on a copy of the main GDP state
        ch.gdp = gdp_copy, ch.run_loops = 1;

        // the byte (offset, length) of cells [from, to) of every instance of one K or V buffer
        const auto bands = [&](int64_t from, int64_t to) {
            std::vector<std::pair<uint64_t, uint64_t>> b;
            for (int64_t i = 0; i < ninst; ++i)
                b.push_back({(uint64_t) ((i * mc.context + from) * kvd * 2), (uint64_t) ((to - from) * kvd * 2)});
            return b;
        };
        const auto snap = [&](const uint16_t* buf, int64_t from, int64_t to) {
            std::vector<char> out;
            for (const auto& [off, len] : bands(from, to)) {
                const size_t at = out.size();
                out.resize(at + len);
                fine = fine &&
                       cudaMemcpy(out.data() + at, (const char*) buf + off, len, cudaMemcpyDeviceToHost) == cudaSuccess;
            }
            return out;
        };
        const auto same = [&](const uint16_t* buf, int64_t from, int64_t to, const std::vector<char>& want) {
            const std::vector<char> now = snap(buf, from, to);
            return now.size() == want.size() && std::memcmp(now.data(), want.data(), want.size()) == 0;
        };
        const auto poison = [&](uint16_t* buf, int64_t from, int64_t to) {   // 0xFF bytes: fp16 NaN
            for (const auto& [off, len] : bands(from, to))
                fine = fine && cudaMemset((char*) buf + off, 0xFF, len) == cudaSuccess;
        };
        const auto gdp_host = [&]() {
            std::vector<char> out((size_t) gbytes);
            fine = fine && cudaMemcpy(out.data(), mc.gdp, gbytes, cudaMemcpyDeviceToHost) == cudaSuccess;
            return out;
        };
        // the main state after prefill of the first p tokens, one row at a time
        const auto reset = [&]() {
            fine = fine && cudaMemset(mc.gdp, 0, gbytes) == cudaSuccess && cudaMemset(mc.k, 0, kv) == cudaSuccess &&
                   cudaMemset(mc.v, 0, kv) == cudaSuccess;
            for (int64_t i = 0; fine && i < p; ++i) {
                std::string e;
                fine = dm.forward().run(mc, &tokens[(size_t) i], 1, i, nullptr, false, st, e) &&
                       cudaStreamSynchronize(st) == cudaSuccess;
                if (!fine) std::printf("%s\n", e.c_str());
            }
        };
        const auto copy_gdp = [&]() {
            fine = fine && cudaMemcpy(gdp_copy, mc.gdp, gbytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
        };
        // C one-row passes of the chain at positions from..
        const auto chain = [&](int64_t from) {
            for (int64_t i = 0; fine && i < C; ++i) {
                std::string e;
                fine = dm.forward().run(ch, &tokens[(size_t) (from + i)], 1, from + i, dev_chain, false, st, e) &&
                       cudaStreamSynchronize(st) == cudaSuccess;
                if (!fine) std::printf("%s\n", e.c_str());
            }
        };
        // the window of W rows at p on the main cache: all rows' logits
        const auto window = [&](std::vector<float>& out) {
            std::string e;
            out.assign((size_t) W * vocab, 0.f);
            fine = fine && dm.forward().run(mc, &tokens[(size_t) p], (int) W, p, dev_out, true, st, e) &&
                   cudaStreamSynchronize(st) == cudaSuccess &&
                   cudaMemcpy(out.data(), dev_out, W * row, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (!fine) std::printf("%s\n", e.c_str());
        };

        // test 1: the chain leaves the main GDP state and the cells below the anchor as they were
        std::vector<float> clean((size_t) W * vocab), after((size_t) W * vocab);
        reset();
        const std::vector<char> gdp0 = fine ? gdp_host() : std::vector<char>();
        const std::vector<char> k0 = snap(mc.k, 0, p), v0 = snap(mc.v, 0, p);
        copy_gdp();
        chain(p);
        check(fine && gdp_host() == gdp0, "a chain of " + std::to_string(C) + " leaves the main GDP state as it was");
        check(fine && same(mc.k, 0, p, k0) && same(mc.v, 0, p, v0), "a chain leaves the K/V cells below the anchor as they were");
        window(after);
        reset();
        window(clean);
        check(fine && std::memcmp(clean.data(), after.data(), clean.size() * 4) == 0,
              "a window after a chain gives the logits of the same window without one");

        // test 2: cells from the anchor on are NaN: the window still gives the clean bits
        reset();
        copy_gdp();
        chain(p);
        poison(mc.k, p, mc.context);
        poison(mc.v, p, mc.context);
        std::vector<float> poisoned((size_t) W * vocab);
        window(poisoned);
        check(fine && std::memcmp(clean.data(), poisoned.data(), clean.size() * 4) == 0,
              "NaN cells from the anchor on give the window's bits");

        // test 3: alternating main and chain one-row passes, with graphs on and off: the same bits
        const int N = (int) std::min<int64_t>(n, 100);
        const auto alternate = [&](bool capture, std::vector<float>& mo, std::vector<float>& co) {
            dm.forward().set_capture(capture);
            fine = fine && cudaMemset(mc.gdp, 0, gbytes) == cudaSuccess && cudaMemset(mc.k, 0, kv) == cudaSuccess &&
                   cudaMemset(mc.v, 0, kv) == cudaSuccess;
            mo.assign((size_t) N * vocab, 0.f), co.assign((size_t) N * vocab, 0.f);
            for (int i = 0; fine && i < N; ++i) {
                std::string e;
                fine = dm.forward().run(mc, &tokens[(size_t) i], 1, i, dev_chain, false, st, e) &&
                       cudaStreamSynchronize(st) == cudaSuccess &&
                       cudaMemcpy(&mo[(size_t) i * vocab], dev_chain, row, cudaMemcpyDeviceToHost) == cudaSuccess;
                fine = fine && dm.forward().run(ch, &tokens[(size_t) i], 1, i, dev_chain, false, st, e) &&
                       cudaStreamSynchronize(st) == cudaSuccess &&
                       cudaMemcpy(&co[(size_t) i * vocab], dev_chain, row, cudaMemcpyDeviceToHost) == cudaSuccess;
                if (!fine) std::printf("%s\n", e.c_str());
            }
            dm.forward().set_capture(true);
        };
        std::vector<float> mg, cg, mn, cn;
        cudaMemset(gdp_copy, 0, gbytes);
        alternate(true, mg, cg);
        alternate(false, mn, cn);
        check(fine && std::memcmp(mg.data(), mn.data(), mg.size() * 4) == 0 &&
                  std::memcmp(cg.data(), cn.data(), cg.size() * 4) == 0,
              "alternating main and chain passes: graphs give the direct passes' bits for " + std::to_string(N) + " tokens");

        cudaFree(dev_out);
        cudaFree(dev_chain);
        cudaFree(gdp_copy);
        cudaStreamDestroy(st);
        check(fine, "the borrowed-run checks ran");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
