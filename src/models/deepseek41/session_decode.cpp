// src/models/deepseek41/session_decode.cpp - Session drafting and decode windows, row resampling, logprobs, device bias and mask, and the draw prepare.
#include "basalt/core/lab_clock.hpp"
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (!drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
    holding_ = false;   // drafts a batch left unread are another round's
    last_drawn_.drawn = false;
    const int cap = std::min(max_window() - 1, kDsparkBlock);
    if (cap < 1) return {model::Status::Error, "deepseek41: drafting requires a decode window of at least 2"};
    DsparkDrawMeta dm{};
    const bool use_drawn = has_sampling_ && !sampling_.greedy && sampling_.temperature > 0.0f && sampling_.draw_drafts;
    if (use_drawn) {
        dm.pos = pos;
        dm.seed = sampling_.seed;
        dm.top_k = sampling_.top_k;
        dm.min_keep = sampling_.min_keep;
        dm.temperature = sampling_.temperature;
        dm.top_p = sampling_.top_p;
        dm.min_p = sampling_.min_p;
    }
    std::string err;
    // lab: LAB_PIPE: the token is known now: when the first card has guessed another one it begins anew, beside the drafter
    const bool piped = pipe_ && pipe_->live && m_.piper() == this;
    if (!piped) settle();
    else if (pipe_->holds(&anchor, 1, pos)) ++pipe_->right, pipe_->was_right = true;
    else {
        pipe_stop();
        ++(pipe_->n > 0 ? pipe_->wrong : pipe_->none);
        pipe_start(&anchor, 1, pos);
    }
    if (piped) pipe_->drafts = std::chrono::steady_clock::now();
    // lab: LAB_PIPE_CHAIN=c (0): the text went along with the drafter's last guess: the one behind it, if it has a chance of c or more, is the next, and the drafter rests
    static const float chain = [] { const char* v = std::getenv("LAB_PIPE_CHAIN"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    if (const int along = piped && pipe_->was_right ? pipe_along(pos, anchor) : -1; along >= 0 && along < last_block_.n && (pipe_->n > 1 || last_block_.conf[along] >= chain)) {
        ++pipe_->chains;
        if (!flush_features(pos, err)) return {model::Status::Error, err};
        DsparkDraft d = last_block_;
        d.drawn = false;
        d.pos = pos, d.anchor = anchor, d.n = last_block_.n - along;
        for (int i = 0; i < d.n; ++i) d.token[i] = last_block_.token[i + along], d.conf[i] = last_block_.conf[i + along];
        held_ = d, holding_ = true, chain_held_ = true;
        for (int c = 1; c < nc_; ++c) {
            ToCard there(*this, c);
            op_[(size_t) c]->commit_window(pos, stream_);
            op_[(size_t) c]->end_window();
        }
        return {};
    }
    if (!flush_features(pos, err) ||
        !drafter_->draft_begin(dwin_, anchor, pos, piped ? cap : std::clamp(n, 1, cap), err, use_drawn ? &dm : nullptr))
        return {model::Status::Error, err};
    const int c_end = split_ && split_pipe_overlap_ ? 1 : nc_;
    for (int c = piped ? 1 : 0; c < c_end; ++c) {   // the compressor commits the drafter does not read run beside it (on their cards; lab: the first card's caches are the other thread's)
        ToCard there(*this, c);
        op_[(size_t) c]->commit_window(pos, stream_);
        op_[(size_t) c]->end_window();   // what is still queued runs while it drafts
    }
    if (!piped) prepare_row0(anchor, pos);
    if (!piped) ask_before(anchor, pos);   // lab
    return {};
}

// All sessions share the model's drafter: flush every slot's features, overlap each slot's window commit and row-0
// prefetch, and run the drafter in batched GPU passes. Each session's draft_end returns the drafts stored in held_.
model::Result Session::draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 0) return {};
    settle();   // lab
    if (split_ && two_windows_wanted()) core::LabQueueReads::quiet(2, true);   // lab: the next window's rows of the word table come right behind the drafts (batch_layers_range ends it)
    if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
    std::vector<Session*> ss((size_t) count);
    DsparkDrafter* d0 = nullptr;
    for (int i = 0; i < count; ++i) {
        Session* s = dynamic_cast<Session*>(peers[i]);
        if (s == nullptr) return {model::Status::Error, "deepseek41: a draft batch of sessions of another model"};
        if (!s->drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
        if (i == 0) d0 = s->drafter_.get();
        ss[(size_t) i] = s;
    }
    bool shared_drafter = d0 != nullptr;
    for (int i = 1; i < count && shared_drafter; ++i) shared_drafter = ss[(size_t) i]->drafter_.get() == d0;
    if (!shared_drafter) {
        for (int i = 0; i < count; ++i) {
            if (model::Result r = ss[(size_t) i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
            std::string err;
            if (!ss[(size_t) i]->drafter_->draft_end(ss[(size_t) i]->held_, err)) return {model::Status::Error, err};
            ss[(size_t) i]->holding_ = true;
        }
        return {};
    }
    std::vector<DsparkBatchItem> items((size_t) count);
    std::vector<DsparkDrawMeta> dms((size_t) count);
    std::vector<DsparkDraft> drafts((size_t) count);
    std::string err;
    for (int i = 0; i < count; ++i) {
        Session* s = ss[(size_t) i];
        s->holding_ = false;
        s->last_drawn_.drawn = false;
        const int cap = std::min(s->max_window() - 1, kDsparkBlock);
        if (cap < 1) return {model::Status::Error, "deepseek41: drafting requires a decode window of at least 2"};
        const bool use_drawn =
            s->has_sampling_ && !s->sampling_.greedy && s->sampling_.temperature > 0.0f && s->sampling_.draw_drafts;
        if (use_drawn) {
            DsparkDrawMeta& dm = dms[(size_t) i];
            dm.pos = pos[i];
            dm.seed = s->sampling_.seed;
            dm.top_k = s->sampling_.top_k;
            dm.min_keep = s->sampling_.min_keep;
            dm.temperature = s->sampling_.temperature;
            dm.top_p = s->sampling_.top_p;
            dm.min_p = s->sampling_.min_p;
        }
        if (!s->flush_features(pos[i], err)) return {model::Status::Error, err};
        DsparkBatchItem& it = items[(size_t) i];
        it.window = s->dwin_;
        it.anchor = anchors[i];
        it.pos = pos[i];
        it.n_out = std::clamp(n[i], 1, cap);
        it.draw = use_drawn ? &dms[(size_t) i] : nullptr;
    }
    for (int i = 0; i < count; ++i) {
        Session* s = ss[(size_t) i];
        const int c_end = s->split_ && s->split_pipe_overlap_ ? 1 : s->nc_;
        for (int c = 0; c < c_end; ++c) {
            ToCard there(*s, c);
            s->op_[(size_t) c]->commit_window(pos[i], s->stream_);
            s->op_[(size_t) c]->end_window();
        }
        s->prepare_row0(anchors[i], pos[i]);
    }
    if (!d0->draft_batch(items.data(), count, drafts.data(), err)) return {model::Status::Error, err};
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i]->held_ = drafts[(size_t) i];
        ss[(size_t) i]->holding_ = true;
    }
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (!drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
    std::string err;
    DsparkDraft d;
    take_before();   // lab: its names are here long before the drafts
    if (holding_) {
        d = held_;
        holding_ = false;
    } else if (!drafter_->draft_end(d, err)) {
        return {model::Status::Error, err};
    }
    last_drawn_ = d;
    if (!chain_held_) {   // lab
        last_block_ = d;
        static std::FILE* const blocks = [] { const char* v = std::getenv("LAB_BLOCK_LOG"); return v != nullptr ? std::fopen(v, "w") : nullptr; }();   // a line a block: position, the token there, its guesses with their stated chances
        if (blocks != nullptr) {
            std::fprintf(blocks, "%lld %d", (long long) d.pos, d.anchor);
            for (int i = 0; i < d.n; ++i) std::fprintf(blocks, " %d:%.4f", d.token[i], (double) d.conf[i]);
            std::fputc('\n', blocks), std::fflush(blocks);
        }
        if (pipe_ && pipe_->live) rows_soon(d);
    }
    chain_held_ = false;
    if (pipe_ && pipe_->live) pipe_->draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pipe_->drafts).count();
    n = std::min(max_n, d.n);
    std::copy(d.token, d.token + n, ids);
    std::copy(d.conf, d.conf + n, conf);
    return {};
}

float Session::look_limit() {
    static const float p = [] { const char* v = std::getenv("LAB_LOOK"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    return p;
}

// LAB_WAIT_START=x:N[,x:N...]: a reply's first N tokens wait from x on (the first pair whose N is not reached yet), the rest from LAB_WAIT on.
const std::vector<std::pair<float, int>>& Session::wait_start() {
    static const std::vector<std::pair<float, int>> list = [] {
        std::vector<std::pair<float, int>> v;
        for (const char* p = std::getenv("LAB_WAIT_START"); p != nullptr && *p != 0;) {
            char* end = nullptr;
            const float x = std::strtof(p, &end);
            if (*end != ':') break;
            v.push_back({std::max(1e-6f, x), (int) std::strtol(end + 1, &end, 10)});
            p = *end == ',' ? end + 1 : nullptr;
        }
        return v;
    }();
    return list;
}

// The file holds token ids, for instance of all numbers and signs of arithmetic: a slip there costs a result, not a word. A negative one
// (a point, a comma) counts only behind another of the list. 2^20 more: an equals sign; 2^21 more: a token with a digit (both for LAB_CARE_SURE).
const std::vector<uint8_t>& Session::care_ids() {
    static const std::vector<uint8_t> on = [] {
        std::vector<uint8_t> v;
        const char* const p = std::getenv("LAB_CARE_IDS");
        std::FILE* const f = p != nullptr && *p != 0 ? std::fopen(p, "r") : nullptr;
        if (f == nullptr) {
            if (p != nullptr && *p != 0) basalt::log::warn("basalt deepseek41", "lab: cannot read LAB_CARE_IDS %s", p);
            return v;
        }
        for (long id; std::fscanf(f, "%ld", &id) == 1;) {
            const size_t all = (size_t) std::labs(id), t = all & ((1u << 20) - 1);
            if (t >= v.size()) v.resize(t + 1);
            v[t] = id < 0 ? kCareBehind : all >> 20 == 1 ? kCareEquals : all >> 20 == 2 ? kCareDigit : kCare;
        }
        std::fclose(f);
        return v;
    }();
    return on;
}

uint32_t Session::careful_tokens(const int32_t* tokens, int n, int64_t pos) const {
    const auto kind = [&](int32_t t) { return t >= 0 && (size_t) t < care_ids().size() ? care_ids()[(size_t) t] : (uint8_t) kCareNone; };
    bool before = false, result = false;   // what stands before the window: a token with care; a result, that is what follows an equals sign up to the next word
    for (int64_t end = std::min<int64_t>(pos, (int64_t) hist_.size()), q = std::max<int64_t>(end - 12, 0); q < end; ++q) {
        const uint8_t k = kind(hist_[(size_t) q]);
        before = k == kCareBehind ? before : k != kCareNone;
        result = k == kCareEquals || (result && before);
    }
    uint32_t rows = 0, results = 0;
    for (int i = 0; i < n && i < 32; ++i) {
        const uint8_t k = kind(tokens[i]);
        before = k == kCareBehind ? before : k != kCareNone;
        result = k == kCareEquals || (result && before);
        rows |= (uint32_t) before << i, results |= (uint32_t) result << i;
    }
    // LAB_CARE_SURE=c[:d]: no care for a row whose next token the drafter names with a chance of c or more (d, when it names one with a digit): the form of a list, of a tool call. What
    // follows an equals sign keeps it always: with c = 0.9 alone turbo wrote 4 + 20 + 7 + 8 = 35.
    static const std::pair<float, float> sure = [] {
        const char* v = std::getenv("LAB_CARE_SURE");
        char* end = nullptr;
        const float c = v != nullptr ? std::strtof(v, &end) : 0.0f;
        return std::pair<float, float>(c, end != nullptr && *end == ':' ? std::strtof(end + 1, nullptr) : c);
    }();
    if (const DsparkDraft& d = last_block_; sure.first > 0.0f && rows != 0 && d.n > 0 && d.pos == pos && d.anchor == tokens[0])
        for (int i = 0; i < std::min(std::min(n, d.n), 32) && (i == 0 || d.token[i - 1] == tokens[i]); ++i)
            if (!(results >> i & 1u) && d.conf[i] >= (kind(d.token[i]) == kCareDigit ? sure.second : sure.first)) rows &= ~(1u << i);
    return rows;
}

void Session::set_care(uint32_t rows, int64_t pos, int lo, int hi) {
    static const float usual = [] { const char* v = std::getenv("LAB_WAIT"); return v != nullptr ? (float) std::atof(v) : 1.0f; }();
    float fast = usual;
    // LAB_AUTO=on:off:x: LAB_WAIT and the quick rules for RAM's experts (LAB_RAM_MOST, LAB_PLAN, LAB_PLAN_LATE) hold as long as they leave out less than the part `on` of the routed weight; from `off` on
    // the limit x and the rules of the mode "fast", until the topic is an easier one again. What they would leave out is counted in every window
    static const std::array<double, 3> automatic = [] {
        std::array<double, 3> v{0.0, 0.0, 0.25};
        if (const char* e = std::getenv("LAB_AUTO")) std::sscanf(e, "%lf:%lf:%lf", &v[0], &v[1], &v[2]);
        return v;
    }();
    if (automatic[0] > 0.0) {
        double lost = 0.0;
        int cards = 0;
        const int at = card_;
        for (int i = 0; i < nc_; ++i) {
            set_card(i);
            if (lossy_ && lossy_->quick_lost_of_late() >= 0.0) lost += lossy_->quick_lost_of_late(), ++cards;
        }
        if (cards > 0) quick_ = lost / cards < (quick_ ? automatic[1] : automatic[0]);
        for (int i = 0; i < nc_; ++i) {
            set_card(i);
            if (lossy_) lossy_->set_quick(quick_);
        }
        set_card(at);
        if (!quick_) fast = (float) automatic[2];
        lab::Clock::get().quick += quick_;
    }
    for (const auto& [x, n] : wait_start())
        if (pos - reply_from_ < n) { fast = std::min(x, usual); break; }
    static const float slow = [] { const char* v = std::getenv("LAB_LOOK_WAIT"); return v != nullptr ? std::max(1e-6f, (float) std::atof(v)) : 1e-6f; }();
    const int was = card_;
    for (int i = lo; i < std::min(hi, nc_); ++i) {
        set_card(i);
        if (lossy_) lossy_->set_care(rows, fast, slow);
    }
    set_card(was);
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (!prefillp::may_decode(r.pos, whole_from_)) return {model::Status::Error, kSkippedRows};
    lab::Alt::get().window(r.pos, reply_from_ < 0 || r.pos < reply_from_ ? r.pos : reply_from_);   // lab
    if (r.pos > 0 && pipe_wanted() && (r.n_tokens == 1 || (pipe_ && pipe_->live && pipe_->holds(r.tokens, r.n_tokens, r.pos)))) return pipe_window(r);   // lab
    settle();
    LossyWindow lossy(*this);
    in_prompt_ = false;
    if (r.n_tokens < 1) return {model::Status::Error, "deepseek41: empty decode window"};
    const float limit = lossy_ ? look_limit() : 0.0f;   // lab
    const bool cares = lossy_ && (limit > 0.0f || !wait_start().empty() || !care_ids().empty());
    if (reply_from_ < 0 || r.pos < reply_from_) reply_from_ = r.pos;
    const bool again = careful_pos_ == r.pos;
    careful_pos_ = -1;
    // LAB_LOOK_GUESS=c: a row behind which the drafter gives its own guess less than the chance c is computed with care at once, when it
    // is likely enough to be reached (LAB_LOOK_REACH, 0.5)
    static const float guess = [] { const char* v = std::getenv("LAB_LOOK_GUESS"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    static const float reach_from = [] { const char* v = std::getenv("LAB_LOOK_REACH"); return v != nullptr ? (float) std::atof(v) : 0.5f; }();
    static std::FILE* const log = [] { const char* v = std::getenv("LAB_LOOK_LOG"); return v != nullptr ? std::fopen(v, "w") : nullptr; }();   // a line a pass: position, rows, rows with care, ms, then for each row its best token's chance and the drafter's (-1: none)
    const DsparkDraft& d = last_block_;
    uint32_t care = again ? 1u : 0u;
    if (cares && !care_ids().empty()) care |= careful_tokens(r.tokens, r.n_tokens, r.pos);
    int known = 0;   // rows whose next token the drafter guessed
    if (limit > 0.0f && d.n > 0 && d.pos == r.pos && d.anchor == r.tokens[0]) {
        float reach = 1.0f;
        for (int i = 0; i < std::min(r.n_tokens, d.n) && i < 32 && (i == 0 || d.token[i - 1] == r.tokens[i]); ++i, ++known) {
            if (d.conf[i] < guess && reach >= reach_from && !(care >> i & 1u)) care |= 1u << i, ++looks_[4];
            reach *= d.conf[i];
        }
    }
    // LAB_ROW_WAIT=1: what is lost by an expert left out grows with the third power of its part of the row (the KLD with the fourth), with how open the row's next token is (one the drafter is sure of can hardly
    // change) and with the chance that the row counts at all: the limit of a row is LAB_WAIT times the inverse cube root of the last two
    if (lossy_ && core::ExpertTier::by_row()) {
        float f[8], reach = 1.0f;
        const bool told = d.n > 0 && d.pos == r.pos && d.anchor == r.tokens[0];
        bool same = told;
        for (int i = 0; i < 8; ++i) {
            same = same && i < r.n_tokens && (i == 0 || (i <= d.n && d.token[i - 1] == r.tokens[i]));
            const float c = same && i < d.n ? std::clamp(d.conf[i], 0.0f, 1.0f) : -1.0f;
            const float open = c >= 0.0f ? (1.0f - c) * (0.47f + 0.90f * c) : 0.195f;
            f[i] = std::clamp(std::pow(reach * (0.3f + 0.7f * open / 0.2f), -1.0f / 3.0f), 0.75f, 1.6f);
            reach *= c >= 0.0f ? std::max(c, 0.2f) : 1.0f;
        }
        const int was = card_;
        for (int i = 0; i < nc_; ++i) {
            set_card(i);
            if (lossy_) lossy_->set_row_waits(r.most_accepted != nullptr || r.n_tokens == 1 ? f : nullptr);   // (a prompt's tail: every row counts)
        }
        set_card(was);
    }
    const auto noted = [&](int rows, int64_t pos, std::chrono::steady_clock::time_point t0) {
        if (log == nullptr || limit <= 0.0f) return;
        std::fprintf(log, "%lld %d %x %.2f", (long long) pos, rows, care, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        for (int i = 0; i < rows; ++i) std::fprintf(log, " %.4f:%.4f", (double) h_sure_[i], i < known ? (double) d.conf[i] : -1.0);
        std::fputc('\n', log);
        std::fflush(log);
    };
    if (r.row_tokens) {
        if (r.n_tokens > kMaxWindow) return {model::Status::Error, "deepseek41: the decode window is too long"};
        std::string err;
        if (!prepare_draw(r, err)) return {model::Status::Error, err};
        // a window whose rows all count whatever they say (a prompt's tail) is computed with care as a whole
        if (r.most_accepted == nullptr && r.n_tokens > 1) care = ~0u;
        for (;;) {
            if (cares) set_care(care, r.pos);
            const auto t0 = std::chrono::steady_clock::now();
            auto& lab = lab::Clock::get();   // LAB_WLOG: position, rows, rows with care, how many cards planned, ms; of them ids, launch, processor, drive, its experts, rest, the word table's rows; experts waited for, layers with the processor's experts; ms before the first layer, behind the last one
            double part[lab::kParts];
            std::copy(lab.part, lab.part + lab::kParts, part);
            const long reads = lab.n_reads_, cpus = lab.n_cpu_;
            const double table = lab.wlog != nullptr ? (double) m_.engram_reader().snapshot().wait_us : 0.0;
            if (!step(r.tokens, r.n_tokens, r.pos, true, r.row_tokens, r.logits, err)) return {model::Status::Error, err};
            if (lab.wlog != nullptr) {
                std::fprintf(lab.wlog, "%lld %d %x %ld %.2f", (long long) (r.pos - reply_from_), r.n_tokens, cares ? care : 0u, lab.planned, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                for (int i = 0; i < lab::kParts; ++i) std::fprintf(lab.wlog, " %.2f", lab.part[i] - part[i]);
                std::fprintf(lab.wlog, " %.2f %ld %ld %.2f %.2f\n", ((double) m_.engram_reader().snapshot().wait_us - table) / 1000, lab.n_reads_ - reads, lab.n_cpu_ - cpus, lab.before, lab.after);
                std::fflush(lab.wlog);
            }
            noted(r.n_tokens, r.pos, t0);
            if (limit <= 0.0f || (care & 1u) || h_sure_[0] >= limit) break;
            care |= 1u;
            ++looks_[2];
        }
        if (limit > 0.0f) {
            ++looks_[0], looks_[1] += r.n_tokens;
            for (int i = 1; i < r.n_tokens && r.most_accepted != nullptr; ++i) {
                if (h_sure_[i] >= limit || (i < 32 && (care >> i & 1u))) continue;
                *r.most_accepted = i - 1;
                careful_pos_ = r.pos + i;
                break;
            }
            look_report(again);
        }
        return {};
    }
    for (int i = 0; i < r.n_tokens; ++i) {
        const bool last = i + 1 == r.n_tokens;
        std::string err;
        if (last && !prepare_draw(r, err)) return {model::Status::Error, err};
        if (r.n_tokens > 1) care = ~0u;
        for (;;) {
            if (cares) set_care(care, r.pos);
            const auto t0 = std::chrono::steady_clock::now();
            if (!step(r.tokens + i, 1, r.pos + i, last, last ? r.next_token : nullptr, last ? r.logits : nullptr, err))
                return {model::Status::Error, err};
            noted(1, r.pos + i, t0);
            if (limit <= 0.0f || (care & 1u) || h_sure_[0] >= limit) break;
            care |= 1u;
            ++looks_[2];
        }
        if (limit > 0.0f) ++looks_[0], ++looks_[1], look_report(again);
    }
    return {};
}

void Session::look_report(bool again) {
    looks_[3] += again;
    static ngram::ReaderStats was;   // the small reads of the n-gram table since the last line
    if (looks_[0] % 100 == 0) {
        const ngram::ReaderStats s = m_.engram_reader().snapshot();
        const double n = std::max(1.0, (double) (s.reads - was.reads));
        basalt::log::info("basalt deepseek41", "lab small reads: %.1f rows a window asked, %.0f%% at hand, %.1f reads, %.2f ms each, the decode waited %.2f ms a window for them",
                          (double) (s.requests - was.requests) / 100, 100.0 * (double) (s.cache_hits - was.cache_hits) / std::max(1.0, (double) (s.requests - was.requests)),
                          (double) (s.reads - was.reads) / 100, (s.read_us_sum - was.read_us_sum) / n / 1000, (s.wait_us - was.wait_us) / 100 / 1000);
        was = s;
        was.read_us.clear();
    }
    if (looks_[0] % 100 == 0)
        basalt::log::info("basalt deepseek41", "lab look: %lld windows of %lld rows; second looks: %lld at once, %lld as the next window's first row; %lld rows with care by the drafter's doubt",
                          (long long) looks_[0], (long long) looks_[1], (long long) looks_[2], (long long) looks_[3], (long long) looks_[4]);
}

bool Session::can_use_vhead(int ncols, bool want_logits) const {
    VheadEligibility e;
    e.want_logits = want_logits;
    e.has_proxy = m_.vhead_proxy() != nullptr;
    e.has_ws = m_.vhead_ws() != nullptr;
    e.has_q8 = head_q8_ != nullptr;
    e.shape_supported = kernels::q6k_vhead_supported((int) g_.n_embd, g_.n_vocab, ncols);
    e.draw_kernel = draw_kernel_;
    e.bias_on = draws_.bias_on();
    e.has_penalties = history_len_ > 0 && (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f ||
                                           sampling_.penalty_present != 0.0f);
    e.greedy = sampling_.greedy || sampling_.temperature <= 0.0f;
    e.narrow_top_k = kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) <= kernels::kSamplerNarrowMax;
    return vhead_eligible(e);
}

bool Session::ensure_exact_head(std::string& err) {
    return head_vstate_.ensure_exact(
        [&](int n_rows, std::string& e) {
            const DevTensor* head = m_.tensor("output.weight");
            if (!head || !head->ptr || !head_q8_) {
                e = "deepseek41: cannot recompute exact head logits";
                return false;
            }
            kernels::native_mmvq(head->type, head->ptr, head_q8_, logits_, (int) g_.n_embd, g_.n_vocab, n_rows,
                                 stream_);
            if (cudaPeekAtLastError() != cudaSuccess) {
                e = std::string("deepseek41: exact head recompute failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            return true;
        },
        err);
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    ToCard hc(*this, head_);   // the logits and draws live with the head card
    std::string e;
    if (!ensure_exact_head(e)) return {model::Status::Error, e};
    kernels::SamplerParams sp = sampling_;
    sp.n_drawn = 0;
    sp.drafts = nullptr;
    sp.q_ids = nullptr;
    sp.q_p = nullptr;
    sp.q_n = 0;
    if (!draws_.redraw(head_rows(), row, sp, allow_mask, bias, false, am_dev_, h_next_, e)) return {model::Status::Error, e};
    token = *h_next_;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (n <= 0 || row0 < 0 || row0 + n > kMaxWindow) return {model::Status::Error, "row_logprobs: rows out of range"};
    ToCard hc(*this, head_);   // the head rows stand with the head card
    std::string e;
    if (!ensure_exact_head(e)) return {model::Status::Error, e};
    float* d_out = lp_buf_ + kernels::row_logprobs_scratch_floats(kMaxWindow, (int) g_.n_vocab);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kMaxWindow * kernels::kLogprobStride);
    switch (draws_.logprobs(head_rows(), row0, n, picks, top, lp_buf_, d_out, d_picks, out)) {
        case core::HeadDraws::Logprobs::picks: return {model::Status::Error, "row_logprobs: the picks copy failed"};
        case core::HeadDraws::Logprobs::rows: return {model::Status::Error, "row_logprobs: the kernel failed"};
        case core::HeadDraws::Logprobs::ok: break;
    }
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    ToCard hc(*this, head_);
    std::string e;
    if (!ensure_exact_head(e)) return {model::Status::Error, e};
    const cudaStream_t st = stream_;
    cudaStreamSynchronize(st);
    if (basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "the head logits copy failed"};
    return {};
}

// How the next pick is drawn: the shared sampler when the request samples, biases or penalizes, else the argmax.
bool Session::prepare_draw(const model::DecodeRequest& r, std::string& err, bool piped) {
    history_len_ = 0;
    draw_kernel_ = false;
    if (r.sampling != nullptr) {
        sampling_ = *r.sampling;
    } else {
        sampling_ = kernels::SamplerParams{};
        sampling_.greedy = true;
    }
    has_sampling_ = true;
    sampling_.n_drawn = 0;
    sampling_.drafts = nullptr;
    sampling_.q_ids = nullptr;
    sampling_.q_p = nullptr;
    sampling_.q_n = 0;
    sampling_.logit_bias = draws_.bias();
    const int src_len = r.history != nullptr && r.history_len > 0 ? r.history_len : 0;
    history_len_ = std::min(src_len, kHistoryCap);
    draw_kernel_ = !sampling_.greedy || draws_.bias_on() || history_len_ > 0;
    ToCard hc(*this, head_);   // the sampler, its wide workspace and the penalties stand with the head card
    const bool narrow = kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) <= kernels::kSamplerNarrowMax;
    if (!sampling_.greedy && !narrow && !kernels::sampler_wide_reserve(g_.n_vocab, stream_)) {
        err = "out of device memory for the sampler";
        return false;
    }
    int drawn_n = 0;
    const bool have_drawn = last_drawn_.drawn && r.tokens != nullptr && last_drawn_.pos == r.pos &&
                            last_drawn_.anchor == r.tokens[0];
    last_drawn_.drawn = false;   // single-use: never pair an older proposal with a later window
    if ((piped || (r.drawn_drafts && r.row_tokens && r.n_tokens > 1)) && !sampling_.greedy &&
        sampling_.temperature > 0.0f && sampling_.draw_drafts && have_drawn) {
        const int lim = std::min(r.n_tokens - (piped ? 0 : 1), std::min(last_drawn_.n, kDsparkBlock));
        while (drawn_n < lim && (drawn_n == r.n_tokens - 1 || last_drawn_.token[drawn_n] == r.tokens[1 + drawn_n])) ++drawn_n;
    }
    if (drawn_n > 0) {
        if (h_drawn_ == nullptr) {
            if (cudaHostAlloc((void**) &h_drawn_, sizeof(DrawnPack), cudaHostAllocPortable) != cudaSuccess) {
                err = "out of pinned host memory for drawn drafts";
                return false;
            }
            std::memset(h_drawn_, 0, sizeof(DrawnPack));
        }
        if (d_drawn_ == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, sizeof(DrawnPack)) != cudaSuccess) {
                err = "out of device memory for drawn drafts";
                return false;
            }
            allocs_.push_back(v);
            d_drawn_ = static_cast<DrawnPack*>(v);
        }
        for (int i = 0; i < drawn_n; ++i) {
            h_drawn_->ids[i] = last_drawn_.token[i];
            std::memcpy(h_drawn_->q_ids + (size_t) i * kDsparkQMax, last_drawn_.q_ids[i],
                        (size_t) kDsparkQMax * sizeof(int32_t));
            std::memcpy(h_drawn_->q_p + (size_t) i * kDsparkQMax, last_drawn_.q_p[i],
                        (size_t) kDsparkQMax * sizeof(float));
        }
        sampling_.drafts = d_drawn_->ids;
        sampling_.q_ids = d_drawn_->q_ids;
        sampling_.q_p = d_drawn_->q_p;
        sampling_.q_n = kDsparkQMax;
        sampling_.n_drawn = drawn_n;
    }
    if (history_len_ > 0) {
        const int n_rows = r.row_tokens ? r.n_tokens : 1;
        const int first_row = r.row_tokens ? 0 : std::max(0, r.n_tokens - 1);
        if (n_rows < 1 || n_rows > kMaxWindow) {
            err = "deepseek41: penalty history rows out of range";
            return false;
        }
        if (d_hist_ == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, (size_t) kHistoryCap * kMaxWindow * sizeof(int32_t)) != cudaSuccess) {
                err = "out of device memory for the penalties";
                return false;
            }
            allocs_.push_back(v);
            d_hist_ = (int32_t*) v;
        }
        const int32_t* src = r.history + (size_t) first_row * (size_t) src_len + (size_t) (src_len - history_len_);
        const size_t row_bytes = (size_t) history_len_ * sizeof(int32_t);
        const cudaError_t ce =
            src_len == history_len_
                ? cudaMemcpyAsync(d_hist_, src, (size_t) n_rows * row_bytes, cudaMemcpyHostToDevice, stream_)
                : cudaMemcpy2DAsync(d_hist_, row_bytes, src, (size_t) src_len * sizeof(int32_t), row_bytes,
                                    (size_t) n_rows, cudaMemcpyHostToDevice, stream_);
        if (ce != cudaSuccess) {
            err = "the penalty history upload failed";
            return false;
        }
    }
    return true;
}

bool Session::fail(const std::string& s) {
    err_ = s;
    return false;
}

const float* Session::wf(int layer, const char* suffix) {
    const DevTensor* t = m_.tensor(layer, suffix);
    return t ? (const float*) t->ptr : nullptr;
}

// dev -> file `<dir>/<name>.<layer>.<pos>.bin` for the parity comparison
void Session::dump(const char* name, int layer, int64_t pos, const void* dev, size_t bytes) {
    if (dump_dir_.empty()) return;
    std::vector<char> h(bytes);
    cudaStreamSynchronize(stream_);
    basalt::core::device_copy(h.data(), dev, bytes, cudaMemcpyDefault);   // device or mapped host memory
    const std::string path = dump_dir_ + "/" + name + "." + std::to_string(layer) + "." + std::to_string(pos) + ".bin";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(h.data(), 1, bytes, f);
        std::fclose(f);
    }
}

bool Session::engram_at(int il) const {
    for (int l : m_.pack().engram.layers)
        if (l == il) return true;
    return false;
}

// The n_gram - 1 tokens before position `pos`, oldest first; hist_ holds every position below it.
void Session::engram_prev(int64_t pos, int32_t* prev) const {
    const int np = m_.pack().engram.hash.n_gram - 1;
    for (int j = 0; j < np; ++j) {
        const int64_t q = pos - np + j;
        prev[j] = q >= 0 ? hist_[(size_t) q] : 0;
    }
}

}  // namespace basalt::models::deepseek41
