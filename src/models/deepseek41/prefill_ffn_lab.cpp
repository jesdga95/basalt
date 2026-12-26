// src/models/deepseek41/prefill_ffn_lab.cpp - lab: PrefillFfnImpl's reads ahead of the next layers (LAB_NEXT, LAB_PROMPT_VOTES), what crosses to the card early (LAB_EARLY_UP), which rows may lose an expert.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/lab_clock.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "models/deepseek41/prefill_ffn_lab.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace basalt::models::deepseek41 {

void PrefillFfnImpl::lab_rows(const int32_t* tokens, int n_tokens, int64_t pos0, bool more) {
    if (prompt_skip() <= 0.0) return;
    // LAB_PROMPT_START=P: the part P instead of LAB_PROMPT_SKIP as long as a prompt that begins at its first token has not come to its first message: a client's instructions and tools. They are stored
    // and serve all of its chats, so they are worth the longer read: 19,593 tokens of them read with 6% left out made a third of fast's distance from the exact mode
    static const double start = [] { const char* v = std::getenv("LAB_PROMPT_START"); return v != nullptr ? std::atof(v) : -1.0; }();
    constexpr int32_t kUserMark = 128803;
    if (!more && pos0 == 0) message_seen_ = false;
    else if (pos0 != (more ? 0 : start_end_)) message_seen_ = true;   // it goes on from a stored chat: whatever that held, this is no start
    message_seen_ = message_seen_ || std::find(tokens, tokens + n_tokens, kUserMark) != tokens + n_tokens;
    start_end_ = message_seen_ ? -1 : pos0 + n_tokens;
    skip_ = start >= 0.0 && !message_seen_ && pos0 + n_tokens >= 1024 ? start : prompt_skip();
    // DeepSeek's marks are the ids 0 to 2 and 128798 up; four first words, because every later word looks at them
    if (!more) lab_mark_.clear();
    const size_t r0 = lab_mark_.size();
    lab_mark_.resize(r0 + (size_t) n_tokens, 0);
    for (int t = 0; t < n_tokens; ++t) lab_mark_[r0 + (size_t) t] = pos0 + t < 4 || (tokens[t] >= 0 && tokens[t] < 3) || tokens[t] >= 128798;
}

// Whether a chunk of T tokens stages its groups ahead of the routing. lab: not with LAB_TILES=2: a layer's experts then come through a queue that is always full (LAB_NEXT) and the kernels of iq1s_tiles.cu, 31 instead of
// 36 s for 19,593 tokens in exact mode. And not above kMaxChunk (LAB_MAX_CHUNK): with 19,592 tokens in one chunk this path left broken values in the caches, one row in 15 of the reply was nan; with 16,384 it does not
bool PrefillFfnImpl::reads_ahead(int T) const {
    return prompt_skip() <= 0.0 && lab_tiles() < 2 && T <= prefillp::kMaxChunk && (int64_t) T * g_.n_used >= prefillp::kAheadPairs;
}

bool PrefillFfnImpl::votes_there() const {
    bool there = false;
    for (int s = 0; s < 1 << 18 && !there; ++s) {   // a few milliseconds at most
        there = *(const volatile uint32_t*) (votes_ + g_.n_expert) == votes_seqs_[0];
        if (!there) platform::cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return there;
}

bool PrefillFfnImpl::early_up(int il, std::string& err) {
    const int next = il + 1 - tier_lo_;
    up_.clear(), up_layer_ = -1;
    if (early_up_most() <= 0 || !tier_ || next >= run_layers_ || votes_layer_ != il + 1 || !votes_ || !votes_there()) return true;
    const ExpertLayer& en = m_.pack().experts[(size_t) (il + 1)];
    if (en.has_per_expert() || layer_is_exl3(en) || !direct_weights(en, g_)) return true;
    std::vector<std::pair<float, int>> want;
    double all = 0.0;
    for (int e = 0; e < g_.n_expert; ++e) {
        all += votes_[e];
        const core::ExpertTier::Source src = tier_->locate(next, e);
        if (votes_[e] > 0.0f && !src.dev && src.pinned) want.push_back({votes_[e], e});
    }
    std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    const size_t stride = staged_stride(en);
    // as many as cross while attention and router run, some 10 us a token; more would stand in the way of what the routing asks for
    static const double token_ms = [] { const char* v = std::getenv("LAB_EARLY_MS"); return v != nullptr ? std::atof(v) : 0.010; }();
    const int fit = (int) (token_ms * layer_tokens_[(size_t) next] / (1e3 * (double) en.blob_bytes / link_rate()));
    for (int i = 0; i < std::min({early_up_most(), fit, 2 * stage_n_, (int) want.size()}); ++i) {
        if (want[(size_t) i].first < 2e-4 * all) break;   // too light to count on
        const int s = (int) ((launch_ + (uint64_t) (i / stage_n_)) & 1), q = i % stage_n_, e = want[(size_t) i].second;
        Stage& B = stage_[s];
        if (q == 0 && (!stage_ok(cudaStreamWaitEvent(copy_, B.done, 0), err) || !stage_ok(cudaStreamWaitEvent(copy_, B.back, 0), err))) return false;
        const uint8_t* const src = tier_->locate(next, e).pinned;
        if (!stage_ok(cudaMemcpyAsync(B.blobs + stride * (size_t) q, src, en.blob_bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
        up_.push_back({e, s, q, src});
    }
    if (!up_.empty()) up_layer_ = il + 1;
    lab::PromptClock::get().up += (long) up_.size();
    return true;
}

double PrefillFfnImpl::lab_cpu_row_ms() {
    static const double ms = [] { const char* v = std::getenv("LAB_CPU_SHARE"); return v != nullptr ? std::atof(v) : 0.0; }();
    return ms;
}

// lab: LAB_CPU_SHARE=MS: a RAM expert of c rows costs the processor 0.2 ms (its bytes out of RAM) and MS ms a row, the card's bus its bytes: the processor takes the smallest jobs until both are done at the same time.
// (As it was: never more rows than experts left on the bus, 15 experts a layer at most. A PCIe 4.0 x4 link needs 1.1 ms for each expert, and with fewer reads from the drive it was what short prompts waited for.)
bool PrefillFfnImpl::lab_cpu_share(int il, int T, const float* w, const std::vector<std::vector<int32_t>>& by, const std::vector<int>& used,
                                   Share& s, std::vector<uint8_t>& stays, std::vector<int32_t>& tok_row, std::string& err) {
    if (split_share_ != nullptr && T >= 512) return true;
    const double cpu_row_ms = lab_cpu_row_ms();
    const int K = g_.n_used, tl = il - tier_lo_;
    const PromptHost& host = m_.prompt_host();
    const size_t n = (size_t) g_.n_embd;
    CpuRows& cpu = s.cpu;
    const double link = link_rate();
    const double blob_ms = 1e3 * (double) m_.pack().experts[(size_t) il].blob_bytes / link;
    double bus = 0.0, busy = 0.0;
    std::vector<std::pair<int, int>> jobs;   // rows, expert
    for (int e : used) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (src.dev || src.peer || crossed(il, e) != nullptr) continue;   // (what has crossed already costs the bus nothing)
        bus += blob_ms;
        if (src.pinned) jobs.push_back({(int) by[(size_t) e].size(), e});
    }
    std::sort(jobs.begin(), jobs.end());
    // lab: LAB_CPU_MANY=MS: whole experts through a kernel for many rows (ManyRows), MS ms a row (0.009 measured) beside the 0.2 ms its bytes take out of RAM. Before that the chunk's inputs come over,
    // behind it the rows go back: a row a pair, or summed by token where that is less
    static const double many_ms = [] { const char* v = std::getenv("LAB_CPU_MANY"); return v != nullptr ? std::atof(v) : 0.0; }();
    const kernels::cpu::NativeFmt& fmt = tier_->fmt(tl);
    if (many_ms > 0.0 && T <= 3072 && !active_share(tl) && kernels::cpu::ManyRows::fits(fmt)) {
        const double row_ms = 1e3 * (double) n * 4.0 / link;
        busy = (double) T * row_ms + 0.1;
        int rows = 0;
        for (const auto& [c, e] : jobs) {
            const double cost = 0.2 + many_ms * c, home = (double) std::min(T, rows + c) * row_ms;
            if (busy + cost + home > bus - blob_ms) break;
            s.many.push_back({tier_->locate(tl, e).pinned, by[(size_t) e]});
            stays[(size_t) e] = 1;
            rows += c, busy += cost, bus -= blob_ms;
        }
        float* const room = s.many.empty() ? nullptr : host.many((size_t) T, n);
        if (!room) {
            for (const auto& x1 : s.many)
                for (int e : used)
                    if (tier_->locate(tl, e).pinned == x1.blob) stays[(size_t) e] = 0;
            s.many.clear();
        } else {
            s.many_sum = rows >= T;
            s.many_rows = (size_t) (s.many_sum ? T : rows);
            if (s.many_sum) {
                s.many_w = many_hw_;
                if (s.many_w.size() != (size_t) T * K) {
                    s.many_w.resize((size_t) T * K);
                    if (cudaMemcpy(s.many_w.data(), w, s.many_w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "deepseek41: the experts' weights did not reach the host";
                        return false;
                    }
                }
            }
        }
        jobs.clear();
    }
    for (const auto& [c, e] : jobs) {
        const double cost = 0.2 + cpu_row_ms * c;
        if (busy + cost > bus - blob_ms || (int) cpu.pair.size() + c > host.share_rows) break;
        const std::vector<int32_t>& pairs = by[(size_t) e];
        for (int i = 0; i < c; i += kCpuRows)   // a job of the pool holds that many rows
            cpu.add(g_, host, tier_->locate(tl, e).pinned, std::vector<int32_t>(pairs.begin() + i, pairs.begin() + std::min(c, i + kCpuRows)), tok_row);
        stays[(size_t) e] = 1;
        busy += cost, bus -= blob_ms;
    }
    return true;
}

int PrefillFfnImpl::next_piece(int il, int e) const {
    for (size_t k = 0; k < next_.size(); ++k)
        if (next_[k]->expert == e && next_[k]->layer == il) return (int) k;
    return -1;
}

bool PrefillFfnImpl::next_open() {
    if (next_reads_) return true;
    const PromptHost& host = m_.prompt_host();
    if (next_most() < 0 || !tier_ || tier_->peer() || !host.ring || slot_ % 4096 != 0 || reinterpret_cast<uintptr_t>(host.ring) % 4096 != 0) return false;
    static const int depth = [] { const char* v = std::getenv("LAB_NEXT_DEPTH"); return v != nullptr ? std::atoi(v) : 48; }();   // requests of 1 MB in flight
    std::string err;
    next_reads_ = std::make_unique<core::LabQueueReads>();
    if (!next_reads_->open(m_.pack().experts_range.path, m_.experts_fd(), depth, err, /*bounce=*/false)) {
        basalt::log::warn("basalt deepseek41", "LAB_NEXT is off: %s", err.c_str());
        next_reads_.reset();
        return false;
    }
    for (int k = 0; k < host.ring_pieces; ++k) next_.push_back(std::make_unique<Next>());
    if (guess_depth() > 0) next_reads_->low_most(guess_depth());
    (void) cudaEventSynchronize(ring_free_);   // the copies of the reads that had the ring before
    return true;
}

// Whether the experts from the file come through these reads, which then have the ring to themselves.
bool PrefillFfnImpl::next_ready(const ExpertLayer& el) {
    return next_reads_ != nullptr || (slot_ >= (el.blob_bytes + 4095) / 4096 * 4096 + 4096 && !el.has_per_expert() && next_open());
}

// The routing of layer il is known: what was read ahead for it and is needed stays.
void PrefillFfnImpl::next_routed(int il, const std::vector<std::vector<int32_t>>& by) {
    need_.clear(), guess_.clear();
    need_at_ = guess_at_ = 0;
    need_layer_ = il;
    for (auto& n : next_) {
        if (n->expert < 0 || (n->layer > il && votes_far() > 1)) continue;
        const bool wanted = n->layer == il && !by[(size_t) n->expert].empty();
        if (wanted && guess_depth() > 0) next_reads_->raise(&n->job, false);   // the guess was right: with the needed ones now
        else if (n->layer != il || next_reads_->drop(&n->job) || !wanted) n->expert = -1;
    }
}

int PrefillFfnImpl::votes_far() const {
    static const int n = [] { const char* v = std::getenv("LAB_VOTES_FAR"); return v != nullptr ? std::clamp(std::atoi(v), 1, kVotesFar) : 1; }();
    return n;
}

void PrefillFfnImpl::votes(int il, int ahead, int T, const float* x, float* logits, float* gate32, void* stream) {
    if (ahead == 1) votes_layer_ = -1;
    if (!tier_ || !((prompt_votes_most() > 0 && next_most() >= 0) || early_up_most() > 0) || ahead < 1 || ahead > kVotesFar) return;
    core::OnDevice here(device_);
    const int E = g_.n_expert;
    if (votes_dev_ == nullptr) {
        const size_t room = (size_t) kVotesFar * (size_t) (E + 1) * 4;
        if (cudaMalloc((void**) &votes_dev_, (size_t) E * 4) != cudaSuccess || cudaMemset(votes_dev_, 0, (size_t) E * 4) != cudaSuccess ||
            cudaHostAlloc((void**) &votes_, room, cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        std::memset(votes_, 0, room);
    }
    const DevTensor *gate = m_.tensor(il, "ffn_gate_inp.weight"), *bias = m_.tensor(il, "exp_probs_b.bias");
    if (gate == nullptr || bias == nullptr) return;
    if (ahead > 1) votes_take(ahead);   // what stands in its place goes before it is written over
    if (gate->type == 30) kernels::router_widen((const uint16_t*) gate->ptr, gate32, (int64_t) E * (int64_t) g_.n_embd, stream);
    kernels::f32_rows_dot(x, gate->type == 30 ? gate32 : (const float*) gate->ptr, logits, T, E, (int64_t) g_.n_embd, stream);
    votes_seqs_[ahead - 1] = ++votes_seq_, votes_layers_[ahead - 1] = il;
    prompt_votes(logits, (const float*) bias->ptr, T, E, g_.n_used, prompt_power(), votes_dev_, votes_ + (size_t) (ahead - 1) * (size_t) (E + 1), votes_seq_, stream);
    if (ahead == 1) votes_layer_ = il;
}

// The votes `ahead` layers on, if they have arrived, become the freshest of their layer unless nearer ones are there.
void PrefillFfnImpl::votes_take(int ahead) {
    const int il = votes_layers_[ahead - 1];
    const float* const v = votes_ + (size_t) (ahead - 1) * (size_t) (g_.n_expert + 1);
    if (il < 0 || *(const volatile uint32_t*) (v + g_.n_expert) != votes_seqs_[ahead - 1]) return;
    std::atomic_thread_fence(std::memory_order_acquire);
    votes_layers_[ahead - 1] = -1;
    Fresh& f = fresh_[il & 7];
    if (f.layer == il && f.ahead < ahead) return;
    f.layer = il, f.ahead = ahead, f.v.assign(v, v + g_.n_expert);
}

// lab: LAB_VOTES_FAR > 1: the experts that the next layers will probably read from the drive, the nearest layer first, each layer's heaviest first. The queue is sorted anew at every layer: what is not begun yet is dropped before.
void PrefillFfnImpl::guess(int il) {
    static const double keep = [] { const char* v = std::getenv("LAB_VOTES_KEEP"); return v != nullptr ? std::atof(v) : 1.0; }();
    static const double keep_far = [] { const char* v = std::getenv("LAB_VOTES_KEEP_FAR"); return v != nullptr ? std::atof(v) : 0.0; }();   // ... of the layers behind the next one (0: half as much again for each)
    for (auto& n : next_)
        if (n->expert >= 0 && n->layer > il && n->job.state.load(std::memory_order_acquire) == 0 && next_reads_->drop(&n->job)) n->expert = -1;
    for (int far = 2; far <= votes_far(); ++far) votes_take(far);
    for (int far = 1; far <= votes_far(); ++far) {
        const int nl = il + far - tier_lo_;
        if (nl >= run_layers_) break;
        const float* v = nullptr;
        int ahead = far;
        if (far == 1 && votes_layer_ == il + 1 && votes_there()) v = votes_;
        else if (const Fresh& f = fresh_[(il + far) & 7]; f.layer == il + far) v = f.v.data(), ahead = f.ahead;
        if (v == nullptr) continue;
        const ExpertLayer& en = m_.pack().experts[(size_t) (il + far)];
        if (layer_is_exl3(en) || en.has_per_expert() || slot_ < (en.blob_bytes + 4095) / 4096 * 4096 + 4096) continue;
        const double k = ahead == 1 ? keep : keep_far > 0.0 ? keep_far : keep * (1.0 + 0.5 * (ahead - 1)), spare = prompt_skip() > 0.0 ? k * prompt_skip() : 0.03 * ahead;
        std::vector<std::pair<float, int>> want;
        double all = 0.0, rest = 0.0;
        for (int e = 0; e < g_.n_expert; ++e) {
            all += v[e];
            const core::ExpertTier::Source src = tier_->locate(nl, e);
            if (v[e] > 0.0f && !src.dev && !src.pinned && !src.peer) want.push_back({v[e], e}), rest += v[e];
        }
        std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int taken = 0;
        for (const auto& [weight, e] : want) {
            if (rest <= spare * all || ++taken > prompt_votes_most()) break;
            rest -= weight;
            if (next_piece(il + far, e) < 0) guess_.push_back({il + far, e});
        }
    }
}

// `used`: the experts the main card computes, in the products' order.
void PrefillFfnImpl::next_need(int il, const std::vector<int>& used) {
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    if (slot_ < (el.blob_bytes + 4095) / 4096 * 4096 + 4096 || el.has_per_expert() || !next_ready(el)) return;
    const int tl = il - tier_lo_;
    const auto from_file = [&](int l, int e) {
        const core::ExpertTier::Source src = tier_->locate(l, e);
        return !src.dev && !src.pinned && !src.peer;
    };
    for (int e : used)
        if (from_file(tl, e) && next_piece(il, e) < 0) need_.push_back(e);
    // the next layer's experts that are not at hand, by their uses in the prompts before: one is worth a read when this chunk probably uses it.
    // Uses fade by half in LAB_PROMPT_HEAT tokens, so h uses mean about h * T / 700 in a chunk of T. Before the first prompt: the profile's order
    const int nl = tl + 1;
    if (votes_far() > 1) {
        if (prompt_votes_most() > 0) guess(il);
    } else if (votes_layer_ == il + 1 && nl < run_layers_) {   // the next layer's own router has looked at this layer's rows: what it would read, the most valuable first
        const ExpertLayer& en = m_.pack().experts[(size_t) (il + 1)];
        const bool there = prompt_votes_most() > 0 && votes_there();
        // LAB_VOTES_KEEP=x (1): the guesses end where the experts not at hand carry less than x times the part that may be left out. What is there is used, so a guess at a light expert is a read that would have been spared: with 1 a prompt on a
        // known subject read twice as many, with 2 only a new subject's prompts guess
        static const double keep = [] { const char* v = std::getenv("LAB_VOTES_KEEP"); return v != nullptr ? std::atof(v) : 1.0; }();
        const double spare = skip_ > 0.0 ? keep * skip_ : 0.03;   // what the lightest carry is not worth a guess: they may be left out, or (nothing left out) the guess is often wrong
        if (there && !layer_is_exl3(en) && !en.has_per_expert() && slot_ >= (en.blob_bytes + 4095) / 4096 * 4096 + 4096) {
            std::vector<std::pair<float, int>> want;
            double all = 0.0, rest = 0.0;
            for (int e = 0; e < g_.n_expert; ++e) {
                all += votes_[e];
                if (votes_[e] > 0.0f && from_file(nl, e)) want.push_back({votes_[e], e}), rest += votes_[e];
            }
            std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            int taken = 0;
            for (const auto& w : want) {
                if (rest <= spare * all || ++taken > prompt_votes_most()) break;
                rest -= w.first;
                guess_.push_back({il + 1, w.second});
            }
        }
    } else if (next_most() > 0 && nl < run_layers_ && (size_t) nl < layer_tokens_.size() && layer_tokens_[(size_t) nl] >= 256) {
        const ExpertLayer& en = m_.pack().experts[(size_t) (il + 1)];
        if (!layer_is_exl3(en) && !en.has_per_expert() && slot_ >= (en.blob_bytes + 4095) / 4096 * 4096 + 4096) {
            const float T = (float) layer_tokens_[(size_t) nl];
            bool any = false;
            for (int e = 0; e < g_.n_expert; ++e) any = any || tier_->heat_of(nl, e) > 0.0f;
            std::vector<std::pair<float, int>> want;
            for (int r = 0; r < g_.n_expert; ++r) {
                const int e = tier_->ranked(nl, r);
                const float h = tier_->heat_of(nl, e);
                if ((any ? h * T >= 700.0f : T >= 1000.0f && (int) want.size() < next_most() / 2) && from_file(nl, e)) want.push_back({h, e});
            }
            std::stable_sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if ((int) want.size() > next_most()) want.resize((size_t) next_most());
            for (const auto& w : want) guess_.push_back({il + 1, w.second});
        }
    }
    next_pump();
}

// Free places of the ring take the next experts on the lists.
void PrefillFfnImpl::next_pump() {
    for (int p = 0; p < 2; ++p)
        if (std::any_of(next_.begin(), next_.end(), [&](const auto& n) { return n->drain == p; }) && cudaEventQuery(stage_[p].copied) == cudaSuccess) next_free(p);
    int held = 0;   // places that experts of later layers take: 16 stay for the layer at work
    if (votes_far() > 1)
        for (const auto& n : next_) held += n->expert >= 0 && n->layer > need_layer_;
    for (size_t k = 0; k < next_.size(); ++k) {
        Next& n = *next_[k];
        if (n.expert >= 0 || n.drain >= 0 || n.job.state.load(std::memory_order_acquire) == 0) continue;
        n.job.low = false;
        if (need_at_ < need_.size()) n.layer = need_layer_, n.expert = need_[need_at_++];
        else if (guess_at_ < guess_.size() && (votes_far() <= 1 || held < (int) next_.size() - 16)) n.layer = guess_[guess_at_].layer, n.expert = guess_[guess_at_++].expert, n.job.low = guess_depth() > 0, ++held, ++lab::PromptClock::get().ahead;
        else return;
        const ExpertLayer& el = m_.pack().experts[(size_t) n.layer];
        n.job.off = m_.pack().experts_range.offset + el.offset + (uint64_t) n.expert * el.blob_bytes;
        n.job.bytes = el.blob_bytes;
        n.job.dst = m_.prompt_host().ring + slot_ * k + n.job.off % 4096;   // as it lies in the file: the drive writes it there itself
        n.job.slack = true;
        next_reads_->push(&n.job);
    }
}

// Nothing writes into the ring or reads from it any more (the copies have been waited for).
void PrefillFfnImpl::next_end() {
    for (Fresh& f : fresh_) f.layer = -1;
    for (int& l : votes_layers_) l = -1;
    need_.clear(), guess_.clear();
    need_at_ = guess_at_ = 0;
    for (auto& n : next_) {
        if (n->job.state.load(std::memory_order_acquire) == 0 && !next_reads_->drop(&n->job)) (void) next_reads_->wait(&n->job);
        n->expert = n->drain = -1;
    }
}

double PrefillFfnImpl::link_rate() const {
    static double links[8] = {};
    double& link = links[device_ & 7];
    if (link == 0.0) link = std::max(1e9, 0.85 * (double) core::device_rates(device_).link_bytes);   // what a copy of an expert reaches: 27 of 31.5, 6.4 of 7.9 GB/s
    return link;
}

}  // namespace basalt::models::deepseek41
