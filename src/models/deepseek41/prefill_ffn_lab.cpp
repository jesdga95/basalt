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

// lab: whether one of this branch's own ways is on that uses the file's reader, the ring or the pinned stages before a layer's router
// has chosen, or that changes afterwards which experts a layer reads and in which order. Main's reads during the attention
// (prime_iq_files) then stay out for good: a switch holds for the whole process, so neither starts in the middle of the other's work.
bool PrefillFfnImpl::own_read_ahead() const {
    static const bool on = std::getenv("LAB_NEXT") != nullptr || lab_tiles() > 0 || early_up_most() > 0 || prompt_votes_most() > 0 ||
                           prompt_skip() > 0.0 || std::getenv("LAB_PROMPT_START") != nullptr || core::ExpertTier::prompt_heat() > 0.0;
    return on;
}

// lab: LAB_CPU_ROW_MS: the processor computes the rows of its experts while the cards work; they come behind the others at `at`.
bool PrefillFfnImpl::start_many(Share& s, int tl, int T, const float* x, int64_t at, int32_t* map_h) {
    const int K = g_.n_used;
    const size_t n = (size_t) g_.n_embd;
    const PromptHost& host = m_.prompt_host();
    int64_t i = at;
    for (const auto& x1 : s.many)
        for (int32_t p : x1.pairs) map_h[(size_t) p] = s.many_sum ? -1 : (int32_t) i++;
    s.cpu_thread = std::thread([this, tl, T, K, n, x, &s, &host] {
        core::OnDevice here(device_);
        float* const room = host.many((size_t) T, n);
        auto t = lab::PromptClock::C::now();
        // the ids came after these rows on the layers' stream: they are whole
        s.many_ok = cudaMemcpyAsync(room, x, (size_t) T * n * sizeof(float), cudaMemcpyDeviceToHost, ids_st_) == cudaSuccess && cudaStreamSynchronize(ids_st_) == cudaSuccess;
        lab::PromptClock::lap(s.many_in, t);
        if (s.many_ok) many_.run(tier_->fmt(tl), s.many, K, room, T, s.many_w.data(), s.many_sum, room, *tier_->pool());
        lab::PromptClock::lap(s.many_run, t);
    });
    return true;
}

bool PrefillFfnImpl::finish_many(Share& s, void* rows_over, std::string& err) {
    float* const to = rows_ + (size_t) s.cpu_at * (size_t) g_.n_embd;
    if (!s.many_ok || cudaMemcpyAsync(to, m_.prompt_host().many(s.many_rows, (size_t) g_.n_embd), s.many_rows * (size_t) g_.n_embd * sizeof(float), cudaMemcpyHostToDevice, (cudaStream_t) rows_over) != cudaSuccess) {
        err = "deepseek41: the processor's rows of a prompt did not cross";
        return false;
    }
    if (s.many_sum) s.peer_acc = to;
    return true;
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

// lab: LAB_PROMPT_SKIP=P: of the experts that would have to be read from the file, those that carry the least routed
// weight are left out (their entries add nothing), up to the part P of the layer's weight. No word may lose more than
// the part LAB_PROMPT_LOSS of its own, a mark or first word LAB_PROMPT_MARK. Changes the output.
bool PrefillFfnImpl::lab_skip(int il, int T, const float* w, bool staged, std::vector<std::vector<int32_t>>& by, std::vector<int>& used,
                              int32_t* map_h, cudaStream_t st, std::string& err) {
    many_hw_.clear();
    if (prompt_skip() <= 0.0 || !tier_) return true;
    const int K = g_.n_used;
    std::vector<float>& hw = many_hw_;
    hw.resize((size_t) T * K);
    if (staged && w_staged_) std::copy(h_w_, h_w_ + hw.size(), hw.begin());   // (they came with the ids: the card goes on with the shared expert and the votes meanwhile)
    else if (!stage_ok(cudaStreamSynchronize(st), err) || !stage_ok(cudaMemcpy(hw.data(), w, hw.size() * 4, cudaMemcpyDeviceToHost), err)) return false;
    // LAB_PROMPT_SKIP_RAM=r: experts that RAM holds may go too, judged by their price: one costs the part r of what a read from the drive costs (0.1: 0.25 against 2.5 ms), so it has to be that much lighter. The part P stays the same for both together
    static const double ram_price = [] { const char* v = std::getenv("LAB_PROMPT_SKIP_RAM"); return v != nullptr ? std::atof(v) : 0.0; }();
    struct Light {
        double key, s;
        int e;
        bool ram;
    };
    std::vector<Light> file;
    double all = 0.0, lost = 0.0, weight = 0.0, weight_lost = 0.0, fourth = 0.0, fourth_lost = 0.0;
    int left = 0, left_ram = 0, of_file = 0;
    std::vector<double> sum((size_t) T, 0.0), gone((size_t) T, 0.0), one((size_t) g_.n_expert, 0.0), four((size_t) g_.n_expert, 0.0);
    for (int p = 0; p < T * K; ++p) sum[(size_t) (p / K)] += hw[(size_t) p];
    for (int e : used) {
        double s = 0.0;
        for (int32_t p : by[(size_t) e]) {
            const double w1 = hw[(size_t) p], part = w1 / (sum[(size_t) (p / K)] + 1e-30);
            one[(size_t) e] += w1, four[(size_t) e] += part * part * part * part;
            double worth = part;
            for (int i = 1; i < prompt_power(); ++i) worth *= part;
            s += prompt_power() == 1 ? w1 : worth;
        }
        weight += one[(size_t) e], fourth += four[(size_t) e];
        all += s;
        const core::ExpertTier::Source src = tier_->locate(il - tier_lo_, e);
        if (!src.dev && !src.pinned && !src.peer && next_piece(il, e) < 0) file.push_back({s, s, e, false}), ++of_file;
        else if (ram_price > 0.0 && !src.dev && src.pinned && crossed(il, e) == nullptr) file.push_back({s / ram_price, s, e, true});   // (one that has crossed already costs nothing more)
    }
    std::sort(file.begin(), file.end(), [](const Light& a, const Light& b) { return a.key != b.key ? a.key < b.key : a.e < b.e; });
    const size_t shift = lab_mark_.size() > (size_t) T ? lab_mark_.size() - (size_t) T : 0;   // late layers take the chunk's last rows only
    const auto most = [&](int t) { return (size_t) t + shift < lab_mark_.size() && lab_mark_[(size_t) t + shift] ? prompt_mark() : prompt_loss(); };
    for (const auto& [key, s, e, ram] : file) {
        if (lost + s > skip_ * all) break;
        bool fits = true;
        for (int32_t p : by[(size_t) e]) {
            const int t = p / K;
            if (gone[(size_t) t] + hw[(size_t) p] > most(t) * sum[(size_t) t] + 1e-9) { fits = false; break; }
        }
        if (!fits) continue;
        for (int32_t p : by[(size_t) e]) gone[(size_t) (p / K)] += hw[(size_t) p];
        lost += s;
        weight_lost += one[(size_t) e], fourth_lost += four[(size_t) e];
        ++(ram ? left_ram : left);
        for (int32_t p : by[(size_t) e]) map_h[(size_t) p] = -1;
        by[(size_t) e].clear();
    }
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return by[(size_t) e].empty(); }), used.end());
    if (il % 10 == 0)
        basalt::log::info("basalt deepseek41", "lab prompt skip: layer %d, %d tokens: %d of %d experts from the file left out, %d of RAM's, %.2f%% of the weight, %.2f%% of its fourth powers", il, T,
                          left, of_file, left_ram, 100.0 * weight_lost / weight, 100.0 * fourth_lost / fourth);
    return true;
}

// The order in which the launches take a layer's experts.
void PrefillFfnImpl::lab_order(int il, const std::vector<std::vector<int32_t>>& by, std::vector<int>& used) {
    // lab: LAB_TILES=1: a launch computes tiles of one width for all of its experts, as wide as the most used one asked for: with 42 rows an expert on average and one of 120 among eight, two thirds of the
    // columns were empty. The experts go by use, so that those of a launch are alike, card and RAM mixed evenly as before (the bus is busy all the time), and each launch takes the width that costs least
    if (lab_tiles() > 0 && tier_) {
        std::vector<int> there, here, later;   // on the card; to be copied to it; still to come from the drive: with LAB_TILES=2 those go last, so that the drive reads while the card computes the others
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(il - tier_lo_, e);
            const int k = src.dev || src.pinned || src.peer || lab_tiles() < 2 ? -1 : next_piece(il, e);
            const bool waits = lab_tiles() >= 2 && !src.dev && !src.pinned && !src.peer && (k < 0 || next_[(size_t) k]->job.state.load(std::memory_order_acquire) == 0);
            (src.dev ? there : waits ? later : here).push_back(e);
        }
        const auto more = [&](int a, int b) { const size_t x = by[(size_t) a].size(), y = by[(size_t) b].size(); return x != y ? x > y : a < b; };
        for (std::vector<int>* v : {&there, &here, &later}) std::sort(v->begin(), v->end(), more);
        used.clear();
        for (size_t i = 0, k = 0; i < there.size() || k < here.size();) {
            const bool card = k == here.size() || (i < there.size() && i * here.size() <= k * there.size());
            used.push_back(card ? there[i++] : here[k++]);
        }
        used.insert(used.end(), later.begin(), later.end());
    }
    // lab: LAB_EARLY_UP: the experts that have crossed already come first, those of a stage in the group that takes it; the rest behind them in their order
    if (up_layer_ == il && !up_.empty()) {
        std::vector<int> part[2], rest;
        for (int e : used) {
            const Up* const u = crossed(il, e);
            if (u != nullptr) part[(size_t) ((uint64_t) u->stage ^ (launch_ & 1))].push_back(e);
            else rest.push_back(e);
        }
        used.clear();
        size_t r = 0;
        for (int g = 0; g < 2; ++g) {
            used.insert(used.end(), part[g].begin(), part[g].end());
            for (int i = (int) part[g].size(); i < stage_n_ && r < rest.size(); ++i) used.push_back(rest[r++]);
        }
        used.insert(used.end(), rest.begin() + (ptrdiff_t) r, rest.end());
    }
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

void PrefillFfnImpl::votes(int il, int ahead, int T, const float* x, float* logits, void* stream) {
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
    if (gate->type == 30) kernels::f32_rows_dot(x, (const uint16_t*) gate->ptr, logits, T, E, (int64_t) g_.n_embd, stream);
    else kernels::f32_rows_dot(x, (const float*) gate->ptr, logits, T, E, (int64_t) g_.n_embd, stream);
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

// The workspaces go to another chat: nothing of the last one's prompt stays (detach() has stopped the reads).
void PrefillFfnImpl::lab_detach() {
    if (back_) cudaStreamSynchronize(back_);
    up_.clear(), up_layer_ = -1;
    votes_layer_ = -1;
    for (int& l : votes_layers_) l = -1;
    for (Fresh& f : fresh_) f.layer = -1;
    many_hw_.clear();
    w_staged_ = false;
    lab_mark_.clear();
    message_seen_ = false;
    start_end_ = -1;
}

double PrefillFfnImpl::link_rate() const {
    static double links[8] = {};
    double& link = links[device_ & 7];
    if (link == 0.0) link = std::max(1e9, 0.85 * (double) core::device_rates(device_).link_bytes);   // what a copy of an expert reaches: 27 of 31.5, 6.4 of 7.9 GB/s
    return link;
}

bool PrefillFfnImpl::lab_keep_hot(LabGroup& lg, bool heat, std::string& err) {
    const int tl = lg.tl, nb = lg.nb;
    int& swaps = lg.swaps;
    const size_t bytes = lg.bytes;
    const int* const used = lg.used;
    const auto& by = lg.by;
    const std::vector<uint8_t>&stays = lg.stays, &passed = lg.passed;
    std::vector<uint8_t>& moved = lg.moved;
    std::vector<int>& from_file = lg.from_file;
    std::vector<int32_t>&card_in = lg.card_in, &card_out = lg.card_out, &heat_in = lg.heat_in, &heat_out = lg.heat_out;
    const auto& destination = lg.destination;
    Stage& B = lg.stage;
    const cudaStream_t st = lg.stream;
    // the hottest go from the stage into slots of the card's coldest whose products are queued (this stream keeps the order);
    // then RAM takes the next ones from the file, planned anew because the experts gone to the card count as held twice
    // lab: LAB_COLDEST=N: a new expert takes the place of the coldest that card and RAM hold together. As it was, the hottest went to the card and what left the card was gone, however cold RAM's own were: 40% more reads
    // for the prompts of an agent. Then up to N experts of a layer that RAM holds change places with much colder ones of the card, so that the reply finds the hot ones there
    static const int coldest = [] { const char* v = std::getenv("LAB_COLDEST"); return v != nullptr ? std::atoi(v) : -1; }();
    if (heat && coldest >= 0) {
        std::vector<uint8_t> free((size_t) g_.n_expert);
        moved.resize((size_t) g_.n_expert);
        for (int e = 0; e < g_.n_expert; ++e) free[(size_t) e] = !stays[(size_t) e] && !moved[(size_t) e] && (passed[(size_t) e] || by[(size_t) e].empty());
        const auto hot = [&](int q) { return tier_->heat_of(tl, used[q]); };
        std::sort(from_file.begin(), from_file.end(), [&](int a, int b) { return hot(a) != hot(b) ? hot(a) > hot(b) : a < b; });
        // The order of the copies: what leaves the card goes over back_, behind this group's copies to the card (they read the RAM places that are given up) and behind the products and slot copies
        // queued so far; a slot is written again on the products' stream once its bytes have left.
        struct Copy {
            uint8_t* to;
            const uint8_t* from;
        };
        std::vector<Copy> fresh, slots_in, out, in;
        for (int q : from_file) {
            const core::ExpertTier::Coldest c = tier_->heat_coldest(tl, free, false);
            if (c.expert < 0) break;
            if (!c.twice && hot(q) <= c.heat + 0.5f) continue;
            const int e = used[q];
            if (c.on_card) slots_in.push_back({tier_->heat_take_card(tl, e, c.expert), destination(q)});
            else fresh.push_back({tier_->heat_take(tl, e, c.expert), destination(q)});
            moved[(size_t) e] = 1, free[(size_t) e] = 0;   // its bytes are on their way
        }
        std::vector<int> ram;
        for (int q = 0; q < nb && swaps < coldest; ++q)
            if (const core::ExpertTier::Source src = tier_->locate(tl, used[q]); !src.dev && src.pinned && std::find(from_file.begin(), from_file.end(), q) == from_file.end()) ram.push_back(q);
        std::sort(ram.begin(), ram.end(), [&](int a, int b) { return hot(a) != hot(b) ? hot(a) > hot(b) : a < b; });
        for (int q : ram) {
            if (swaps >= coldest) break;
            const core::ExpertTier::Coldest c = tier_->heat_coldest(tl, free, true);
            if (c.expert < 0 || hot(q) <= 1.5f * c.heat + 4.0f) break;
            uint8_t *slot = nullptr, *place = nullptr;
            const int e = used[q];
            if (!tier_->heat_swap(tl, e, c.expert, slot, place)) continue;
            ++swaps;
            moved[(size_t) c.expert] = moved[(size_t) e] = 1, free[(size_t) c.expert] = free[(size_t) e] = 0;
            out.push_back({place, slot}), in.push_back({slot, destination(q)});
        }
        const auto copy_all = [&](const std::vector<Copy>& v, cudaMemcpyKind kind, cudaStream_t on) {
            for (const Copy& c : v)
                if (!stage_ok(cudaMemcpyAsync(c.to, c.from, bytes, kind, on), err)) return false;
            return true;
        };
        if (!copy_all(slots_in, cudaMemcpyDeviceToDevice, st)) return false;
        if (!fresh.empty() || !out.empty()) {
            if (!stage_ok(cudaEventRecord(in_ev_, st), err) || !stage_ok(cudaStreamWaitEvent(back_, in_ev_, 0), err) || !stage_ok(cudaStreamWaitEvent(back_, B.copied, 0), err)) return false;
            if (!copy_all(out, cudaMemcpyDeviceToHost, back_) || !stage_ok(cudaEventRecord(out_ev_, back_), err)) return false;
            if (!copy_all(fresh, cudaMemcpyDeviceToHost, back_) || !stage_ok(cudaEventRecord(B.back, back_), err)) return false;
            if (!out.empty() && (!stage_ok(cudaStreamWaitEvent(st, out_ev_, 0), err) || !copy_all(in, cudaMemcpyDeviceToDevice, st))) return false;
        }
    } else {
    if (!card_in.empty())
        for (int q = 0; q < nb; ++q) {
            const int e = used[q];
            if (std::find(card_in.begin(), card_in.end(), e) == card_in.end()) continue;
            const auto o = std::find_if(card_out.begin(), card_out.end(), [&](int32_t v) { return v >= 0 && (passed[(size_t) v] || by[(size_t) v].empty()); });
            if (o == card_out.end()) break;
            uint8_t* const to = tier_->heat_take_card(tl, e, *o);
            *o = -1;
            if (!stage_ok(cudaMemcpyAsync(to, destination(q), bytes, cudaMemcpyDeviceToDevice, st), err)) return false;
        }
    if (heat && !from_file.empty()) tier_->heat_plan(tl, heat_in, heat_out);
    if (heat && !from_file.empty() && !heat_in.empty())
        for (int q : from_file) {
            const int e = used[q];
            if (std::find(heat_in.begin(), heat_in.end(), e) == heat_in.end()) continue;
            const auto o = std::find_if(heat_out.begin(), heat_out.end(), [&](int32_t v) { return v >= 0 && !stays[(size_t) v] && (passed[(size_t) v] || by[(size_t) v].empty()); });
            if (o == heat_out.end()) break;
            uint8_t* const to = tier_->heat_take(tl, e, *o);
            *o = -1;
            if (!stage_ok(cudaMemcpyAsync(to, destination(q), bytes, cudaMemcpyDeviceToHost, copy_), err)) return false;
        }
    }
    return true;
}

bool PrefillFfnImpl::lab_trace(int il, int T, const float* w, cudaStream_t st, std::string& err) {
    const int K = g_.n_used;
    // lab: LAB_PTRACE names a file; every layer of every prompt chunk appends {layer, tokens, k, 1} int32, the ids int32 and their weights fp32
    static std::FILE* const lab = [] { const char* v = std::getenv("LAB_PTRACE"); return v != nullptr ? std::fopen(v, "wb") : nullptr; }();
    if (lab != nullptr) {
        static std::mutex mu;
        std::vector<float> hw((size_t) T * K);
        if (!stage_ok(cudaStreamSynchronize(st), err) || !stage_ok(cudaMemcpy(hw.data(), w, hw.size() * 4, cudaMemcpyDeviceToHost), err)) return false;
        std::lock_guard<std::mutex> lk(mu);
        const int32_t head[4] = {il, T, K, 1};
        std::fwrite(head, sizeof head, 1, lab);
        std::fwrite(h_ids_, 4, (size_t) T * K, lab);
        std::fwrite(hw.data(), 4, hw.size(), lab);
        std::fflush(lab);
    }
    return true;
}

// As lab_keep_hot, for a group that was staged ahead: first the card's slots, then places in RAM.
void PrefillFfnImpl::lab_keep_hot_ahead(int tl, int e0, int G, size_t bytes, Stage& D, const std::vector<uint8_t>& away, std::vector<int32_t>& card_in, std::vector<int32_t>& card_out,
                                        std::vector<int32_t>& heat_in, std::vector<int32_t>& heat_out, cudaStream_t st) {
    const int here_end = e0 + kStageExperts;   // products queued up to here
    const int gone = (int) std::min<int64_t>(issued_ - (int64_t) tl * G, G) * kStageExperts;   // copies to the card queued up to here
    const auto staged = [&](int e) { return e >= e0 && e < here_end && D.h_w_gu[e - e0] != nullptr; };   // (where the group's launch read it)
    for (const int32_t e : card_in) {
        if (!staged(e)) continue;
        const auto o = std::find_if(card_out.begin(), card_out.end(), [&](int32_t v) { return v >= 0 && v < here_end; });
        if (o == card_out.end()) break;
        uint8_t* const to = tier_->heat_take_card(tl, e, *o);
        *o = -1;
        cudaMemcpyAsync(to, D.h_w_gu[e - e0], bytes, cudaMemcpyDeviceToDevice, st);
    }
    tier_->heat_plan(tl, heat_in, heat_out);
    for (const int32_t e : heat_in) {
        if (!staged(e)) continue;
        const auto o = std::find_if(heat_out.begin(), heat_out.end(), [&](int32_t v) { return v >= 0 && v < gone && !away[(size_t) v]; });   // (the other card reads its own from RAM)
        if (o == heat_out.end()) break;
        uint8_t* const to = tier_->heat_take(tl, e, *o);
        *o = -1;
        cudaMemcpyAsync(to, D.h_w_gu[e - e0], bytes, cudaMemcpyDeviceToHost, copy_);
    }
}

}  // namespace basalt::models::deepseek41
