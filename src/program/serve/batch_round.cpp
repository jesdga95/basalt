// src/program/serve/batch_round.cpp - the batch slots' rounds, for every model (docs/architecture/batching.md): the split pipeline
// across two cards, then each round: the windows, the rows they share, the groups that run as one batch through the model's sessions,
// then each slot's accepted drafts, grammar, logprobs, tokens out and next drafts.
#include "slot_window.hpp"
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/protocol.hpp"

#include <cstdlib>
#include <iterator>

namespace basalt::program::serve {

// A/B switch while the draft cost model is measured: BASALT_EXP_DRAFT_COST=1 prices a round's draft rows (DraftCost)
static bool draft_cost_on() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_EXP_DRAFT_COST");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// lab: LAB_JOB_ROWS=N: the rows of one of two windows in flight, at most (0: as many as the batch takes). The kernels for few rows read a matrix once for all of them and are
// hardly slower with 8 than with 3; past 8 others take over that need two to three times as long.
static int lab_job_rows() {
    static const int n = [] { const char* v = std::getenv("LAB_JOB_ROWS"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

// lab: when each slot last went into one of two windows in flight. The two groups form as the chats come and would stay as they are, three chats in one and one in the other: a job
// takes half of the busy slots at most, those that have waited longest, and the one left over joins the other group a round later.
static std::vector<uint64_t> job_turn;
static uint64_t job_turns = 0;
static void lab_even(std::vector<int>& avail, size_t in_flight) {
    const size_t half = (avail.size() + in_flight + 1) / 2;
    if (lab_job_rows() <= 0 || avail.size() <= half) return;
    const auto turn = [](int b) { return (size_t) b < job_turn.size() ? job_turn[(size_t) b] : 0; };
    std::stable_sort(avail.begin(), avail.end(), [&](int a, int b) { return turn(a) < turn(b); });
    avail.resize(half);
    std::sort(avail.begin(), avail.end());
}

namespace {

// One microbatch in flight across a 2-card split pipeline: card 0 has finished decode_batch_stage0, and the
// background worker runs decode_batch_stage1 on card 1 concurrently with the other microbatch's card-0 work.
struct SplitPipeJob {
    std::vector<int> slots;
    std::vector<SlotWin> wins;
    std::vector<basalt::model::ModelSession*> ss;
    std::vector<basalt::model::DecodeRequest> rq;
    Clock::time_point t0{};
    int spec_cap = 0;
    int per_slot_cap = 0;
    int n_act = 0;
    int share = 0;   // the slots that share the job's rows (pipeline_share_slots): its drafts' cap, not n_act
    bool confident = false;
    basalt::model::Result res{};
    double ms = 0.0;   // lab: its second half
};

void rebind_win_ptrs(SlotWin& w) {
    w.d.tokens = w.win.data();
    if (w.reading) {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.headless ? nullptr : &w.out[(size_t) w.T - 1];
    } else if (w.T > 1) {
        w.d.row_tokens = w.out.data();
        w.d.next_token = nullptr;
    } else {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.out.data();
    }
    w.d.history = w.history.empty() ? nullptr : w.history.data();
    if (w.d.tree_accepted != nullptr) w.d.tree_accepted = &w.tree_acc;
    if (w.d.most_accepted != nullptr) w.d.most_accepted = &w.most_acc;
}

}  // namespace

struct Runtime::SplitPipe {
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool pending = false;
    bool done = false;
    std::unique_ptr<SplitPipeJob> cur;

    ~SplitPipe() { shutdown(); }

    bool has_inflight() const { return cur != nullptr; }

    bool slot_inflight(int b) const {
        if (!cur) return false;
        return std::find(cur->slots.begin(), cur->slots.end(), b) != cur->slots.end();
    }

    void ensure_worker() {
        if (worker.joinable()) return;
        stop = false;
        worker = std::thread([this] {
            for (;;) {
                SplitPipeJob* job = nullptr;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return pending || stop; });
                    if (stop && !pending) return;
                    pending = false;
                    job = cur.get();
                }
                const Clock::time_point t0 = Clock::now();
                job->res = job->ss[0]->decode_batch_stage1(job->ss.data(), job->rq.data(), (int) job->ss.size());
                job->ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                }
                cv.notify_one();
            }
        });
    }

    void launch(std::unique_ptr<SplitPipeJob> job) {
        ensure_worker();
        {
            std::lock_guard<std::mutex> lk(mu);
            cur = std::move(job);
            done = false;
            pending = true;
        }
        cv.notify_one();
    }

    std::unique_ptr<SplitPipeJob> wait_stage1() {
        std::unique_ptr<SplitPipeJob> out;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (!cur) return nullptr;
            cv.wait(lk, [this] { return done; });
            out = std::move(cur);
            done = false;
        }
        return out;
    }

    void shutdown() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
};

void Runtime::SplitPipeDeleter::operator()(SplitPipe* p) const { delete p; }

bool Runtime::pipeline_slot_inflight(int b) const {
    return split_pipe_ && split_pipe_->slot_inflight(b);
}

void Runtime::stop_split_pipeline() {
    if (split_pipe_) {
        split_pipe_->shutdown();
        split_pipe_.reset();
    }
}

namespace {

struct DraftPlan {
    std::vector<basalt::model::ModelSession*> ds;
    std::vector<int32_t> anchors;
    std::vector<int64_t> dpos;
    std::vector<int> dn;
};

}  // namespace

bool Runtime::drain_split_pipeline() {
    if (!split_pipe_ || !split_pipe_->has_inflight()) return true;
    std::unique_ptr<SplitPipeJob> job = split_pipe_->wait_stage1();
    if (!job) return true;
    if (!job->res.ok()) {
        std::printf("ERR %s\n", job->res.message.c_str());
        return false;
    }
    std::vector<int> kept;
    DraftPlan dp;
    kept.reserve(job->slots.size());
    for (size_t k = 0; k < job->slots.size(); ++k) {
        const int b = job->slots[k];
        job->wins[k].round0 = job->t0;
        job->wins[k].solo = job->n_act == 1;
        if (!slot_window_accept(b, job->wins[k])) return false;
        kept.push_back(job->wins[k].kept);
        if (job->confident && job->wins[k].want > 0) job->wins[k].want = kSpecMax;
        else
            job->wins[k].want =
                std::min(job->wins[k].want, std::min(job->per_slot_cap - 1, std::max(0, (job->spec_cap + job->share - 1) / job->share - 1)));
        if (job->wins[k].want > 0) {
            const BSlot& sl = bs[(size_t) b];
            dp.ds.push_back(&slot_session(b));
            dp.anchors.push_back(sl.x);
            dp.dpos.push_back(sl.p);
            dp.dn.push_back(job->wins[k].want);
        }
    }
    if (const basalt::model::Result r = job->ss[0]->decode_kept(job->ss.data(), kept.data(), (int) job->ss.size()); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    if (!dp.ds.empty()) {
        const basalt::model::Result r =
            dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), (int) dp.ds.size());
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        for (size_t k = 0; k < job->slots.size(); ++k) job->wins[k].drafting = r.ok() && job->wins[k].want > 0;
    }
    stats_lookups_end();
    for (size_t k = 0; k < job->slots.size(); ++k)
        if (!slot_window_end(job->slots[k], job->wins[k])) return false;
    return true;
}

// One window of every ready active slot.  A model that does not batch decodes them one session at a time: the slot's drafts
// as a solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does
// packs the windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the
// weights, a lone window as a solo one; each group's sessions learn the rows they keep, then draft as one pass, and every
// slot then finishes as above.  On a 2-card split model that supports stage0/stage1 pipelining, >= 2 active decoding slots
// split into two balanced microbatches so card 0 (stage 0 + drafting) overlaps card 1 (stage 1) continuously across rounds.
bool Runtime::batch_round() {
    if (o.conversation_cache_prefault_mib > 0) {
        int largest = -1;
        for (int b = 0; b < (int) bs.size(); ++b)
            if (bs[(size_t) b].active && !bs[(size_t) b].swapped &&
                (largest < 0 || bs[(size_t) b].p > bs[(size_t) largest].p)) largest = b;
        if (largest >= 0) set_park_prefault_target(bs[(size_t) largest].p, false, largest);
    }
    // the command thread's work between two rounds (decode_gaps.hpp): the span from the last round's end to here;
    // counted here rather than in dispatch(), so the prompt reads' next_batch_window rounds are counted too
    if (round_end_.time_since_epoch().count() != 0)
        gap_between_ms += std::chrono::duration<double, std::milli>(Clock::now() - round_end_).count();
    struct RoundOut {
        Runtime& rt;
        ~RoundOut() { rt.round_end_ = Clock::now(); }   // the round ends on the way out, at any return point
    } const round_out{*this};
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        basalt::log::error("basalt batch", "a round failed: %s", m.c_str());   // lab
        return false;
    };
    const auto use_draft_cost = [&](const basalt::model::ModelSession& s, int slots) {
        if (o.reproducible || s.max_window() <= 1 || (s.split_pipeline_capable() && !s.pairs())) return false;
        const int b = s.batch_rows();
        if (slots > (int) basalt::kernels::kWindowSegsMax || (b > 0 && s.round_rows(slots) > b)) return false;
        if (s.full_draft_windows(slots)) return draft_cost_on();
        return s.measured_rounds() && s.routed_experts().first > 0;
    };
    const auto plan_windows = [&](const std::vector<int>& slots_in, int total_act, int cap, std::vector<SlotWin>& wins,
                                  std::vector<int>& rows, int& spec_cap, int& per_slot_cap, bool& confident, int share_slots,
                                  bool use_dcost) {
        constexpr int kShortSpecCap = 16;
        constexpr int kLongSpecCap = 96;
        const int n_local = (int) slots_in.size();
        const int slot_cap_by_n = total_act >= 24 ? 2 : total_act >= 6 ? 3 : total_act >= 2 ? 5 : cap;
        spec_cap = cap;
        per_slot_cap = std::min(cap, slot_cap_by_n);
        wins.resize(slots_in.size());
        rows.resize(slots_in.size());
        confident = false;
        const BSlot& s0 = bs[(size_t) slots_in[0]];
        if (use_dcost && total_act > 1) {
            // the draft rows the windows' cost model prices best, taken in order of their chance
            const basalt::model::ModelSession& sess0 = slot_session(slots_in[0]);
            const int most = std::max(1, sess0.max_window());
            std::vector<std::vector<double>> joint(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const int b = slots_in[(size_t) i];
                const BSlot& sl = bs[(size_t) b];
                const int own_lim = slot_session(b).window_limit(sl.p);
                const int lim = (int) std::min<int64_t>(
                    {(int64_t) sl.n_dr, (int64_t) most - 1, std::max<int64_t>(0, slot_context(b) - sl.p - 1),
                     own_lim > 0 ? (int64_t) std::max(0, own_lim - 1) : INT64_MAX});
                double all = 1.0;
                for (int k = 0; k < lim; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
            }
            const auto trim_rows = [&](int r) { return sess0.window_rows_class(r); };
            const std::vector<int> share = dcost.shares(joint, most, cap, trim_rows);
            per_slot_cap = most;
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = true;
                wins[(size_t) i].cost_planned = true;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        } else if (slot_session(slots_in[0]).full_draft_windows(total_act)) {   // every slot its whole window, within the round's rows
            per_slot_cap = full_window_rows(cap, share_slots);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const std::vector<int> share = batch_fair_shares(rows, std::max(n_local, cap * n_local / std::max(1, total_act)));
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else if (slot_session(slots_in[0]).own_window(s0.dprob, s0.n_dr) > 0) {
            int64_t max_pos = 0;
            for (int i = 0; i < n_local; ++i) max_pos = std::max(max_pos, bs[(size_t) slots_in[(size_t) i]].p);
            spec_cap = max_pos >= 4096 ? std::min(cap, kLongSpecCap) : std::min(cap, kShortSpecCap);
            const int row_cap = std::min(cap, std::max(n_local, spec_cap));
            per_slot_cap = std::min(row_cap, slot_cap_by_n);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const std::vector<int> share = batch_fair_shares(rows, row_cap);
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else {
            confident = total_act > 1;
            if (confident) per_slot_cap = std::min(cap, kSpecMax + 1);
            std::vector<std::vector<double>> joint(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const BSlot& sl = bs[(size_t) slots_in[(size_t) i]];
                double all = 1.0;
                const int max_k = std::min(sl.n_dr, std::max(0, per_slot_cap - 1));
                for (int k = 0; k < max_k; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
            }
            const std::vector<int> share =
                confident ? batch_confident_shares(joint, (int) bs.size(), cap, total_act) : batch_shares(joint, cap);
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = confident;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], std::min(share[(size_t) i], per_slot_cap));
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        }
    };
    const auto make_job = [&](const std::vector<int>& slots_in, std::vector<SlotWin>& wins_in, const std::vector<size_t>& group,
                              int spec_cap, int per_slot_cap, int n_act, bool confident) {
        auto job = std::make_unique<SplitPipeJob>();
        job->t0 = Clock::now();
        job->spec_cap = spec_cap;
        job->per_slot_cap = per_slot_cap;
        job->n_act = n_act;
        job->share = n_act;
        job->confident = confident;
        job->slots.reserve(group.size());
        job->wins.reserve(group.size());
        job->ss.reserve(group.size());
        job->rq.reserve(group.size());
        ++job_turns;
        for (const size_t i : group) {
            if (job_turn.size() <= (size_t) slots_in[i]) job_turn.resize((size_t) slots_in[i] + 1);
            job_turn[(size_t) slots_in[i]] = job_turns;
            job->slots.push_back(slots_in[i]);
            job->wins.push_back(std::move(wins_in[i]));
            job->ss.push_back(&slot_session(slots_in[i]));
        }
        for (size_t k = 0; k < job->wins.size(); ++k) {
            rebind_win_ptrs(job->wins[k]);
            job->rq.push_back(job->wins[k].d);
        }
        return job;
    };
    // Phase A of completing a finished stage-1 job (runs while card 1 is idle, so grammar/logprobs/decode_kept are race-free).
    const auto accept_job = [&](SplitPipeJob& job, DraftPlan& dp) -> bool {
        if (!job.res.ok()) return failed(job.res.message);
        std::vector<int> kept;
        kept.reserve(job.slots.size());
        for (size_t k = 0; k < job.slots.size(); ++k) {
            const int b = job.slots[k];
            job.wins[k].round0 = job.t0;
            job.wins[k].solo = job.n_act == 1;
            if (!slot_window_accept(b, job.wins[k])) return false;
            kept.push_back(job.wins[k].kept);
            if (job.confident && job.wins[k].want > 0) job.wins[k].want = kSpecMax;
            else
                job.wins[k].want =
                    std::min(job.wins[k].want, std::min(job.per_slot_cap - 1, std::max(0, (job.spec_cap + job.share - 1) / job.share - 1)));
            if (job.wins[k].want > 0) {
                const BSlot& sl = bs[(size_t) b];
                dp.ds.push_back(&slot_session(b));
                dp.anchors.push_back(sl.x);
                dp.dpos.push_back(sl.p);
                dp.dn.push_back(job.wins[k].want);
            }
        }
        if (const basalt::model::Result r = job.ss[0]->decode_kept(job.ss.data(), kept.data(), (int) job.ss.size()); !r.ok())
            return failed(r.message);
        stats_lookups_end();
        return true;
    };
    // Phase B of completing a finished stage-1 job (runs on card 0 concurrently with the next microbatch's card-1 stage 1).
    const auto draft_and_end_job = [&](SplitPipeJob& job, DraftPlan& dp, bool card1_busy) -> bool {
        if (!dp.ds.empty()) {
            for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_overlap(card1_busy);
            const basalt::model::Result r =
                dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), (int) dp.ds.size());
            for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_overlap(false);
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (size_t k = 0; k < job.slots.size(); ++k) job.wins[k].drafting = r.ok() && job.wins[k].want > 0;
        }
        for (size_t k = 0; k < job.slots.size(); ++k)
            if (!slot_window_end(job.slots[k], job.wins[k])) return false;
        return true;
    };

    // lab: text that slots have yet to read, more than a window takes, runs as one pass for all of them (ModelSession::prefill_group), between two rounds: an expert that several need is
    // read once. While others write it waits for company, LAB_GROUP_WAIT ms at most: alone it would stand in their way nearly as long as together. The shortest texts go first; a pass
    // takes the rows of a prompt chunk while others write, and a text that is longer goes on after some rounds.
    std::vector<uint8_t> waits(bs.size(), 0);   // no window takes these slots
    // lab: LAB_TURNS=N: of several chats one at a time reads its text and writes, for N tokens of its reply (half of it while another waits for its first) or until it ends, then the one that has waited longest; all keep their places in the
    // cards' memory. Where the experts do not fit into memory they follow one chat's subject; four at once pushed each other's out (turbo's text broke, the exact mode crawled at 2 tokens a second each).
    // LAB_PAIR=K (2): K chats have a turn at once: two of them go through the cards at a time, one on each (below).
    static const int turns = [] { const char* v = std::getenv("LAB_TURNS"); return v != nullptr ? std::atoi(v) : 0; }();
    static const int together = [] { const char* v = std::getenv("LAB_PAIR"); return v != nullptr ? std::max(1, std::atoi(v)) : 1; }();
    if (turns > 0) {
        struct Line {
            Clock::time_point since{}, t0{};   // when it began to wait; its request
        };
        struct Turn {
            int slot;
            int64_t from;   // its reply's tokens when the turn began
        };
        static std::vector<Line> line;
        static std::vector<Turn> turn;
        line.resize(bs.size());
        const auto runs = [&](int b) { return b >= 0 && b < (int) bs.size() && bs[(size_t) b].active && !bs[(size_t) b].stop; };
        const auto has_turn = [&](int b) { return std::any_of(turn.begin(), turn.end(), [&](const Turn& t) { return t.slot == b; }); };
        const Clock::time_point now = Clock::now();
        for (int b = 0; b < (int) bs.size(); ++b) {
            if (!runs(b)) line[(size_t) b] = {};
            else if (line[(size_t) b].t0 != bs[(size_t) b].t0) {   // a new request: it goes to the end of the line
                line[(size_t) b] = {now, bs[(size_t) b].t0};
                std::erase_if(turn, [&](const Turn& t) { return t.slot == b; });
            }
        }
        std::erase_if(turn, [&](const Turn& t) { return !runs(t.slot); });
        bool others = false, first = false;   // others wait; one of them for its first token: a turn is half as long then
        for (int b = 0; b < (int) bs.size(); ++b)
            if (runs(b) && !has_turn(b)) others = true, first = first || bs[(size_t) b].produced == 0;
        // (one that waits for room in the caches does not hold a turn: the room may be another's, who would wait for the turn)
        std::vector<Turn> over;
        std::erase_if(turn, [&](const Turn& t) {
            const bool ends = others && (!slot_ready(t.slot) || bs[(size_t) t.slot].produced - t.from >= (first ? turns / 2 : turns));
            if (ends) over.push_back(t);
            return ends;
        });
        while ((int) turn.size() < together) {
            int next = -1;
            for (int b = 0; b < (int) bs.size(); ++b)
                if (runs(b) && !has_turn(b) && slot_ready(b) && std::none_of(over.begin(), over.end(), [&](const Turn& t) { return t.slot == b; }) &&
                    (next < 0 || line[(size_t) b].since < line[(size_t) next].since)) next = b;
            if (next < 0) break;
            turn.push_back({next, bs[(size_t) next].produced});
            if (bs[(size_t) next].produced > 0) slot_session(next).turn_begins();
        }
        for (const Turn& t : over) {
            line[(size_t) t.slot].since = now;
            if ((int) turn.size() < together) turn.push_back(t);   // nobody else can go on
        }
        for (int b = 0; b < (int) bs.size(); ++b)
            if (runs(b) && !has_turn(b)) waits[(size_t) b] = 1, bs[(size_t) b].gap_armed = false;
    }
    const auto unread = [](const BSlot& sl) {   // up to its turn checkpoint, else up to its last token
        const int64_t all = (int64_t) sl.pend.size();
        return sl.pend_check > sl.p ? std::min(all, sl.pend_check - sl.p) : all;
    };
    const auto group_read = [&](std::vector<int> rd, bool others) -> bool {
        const basalt::model::ModelSession& s0 = slot_session(rd[0]);
        int64_t room = others ? s0.prefill_window_rows() : 4 * (int64_t) s0.prefill_window_rows();
        std::stable_sort(rd.begin(), rd.end(), [&](int a, int b) { return unread(bs[(size_t) a]) < unread(bs[(size_t) b]); });
        const Clock::time_point t0 = Clock::now();
        std::vector<int> slots;
        std::vector<SlotWin> wins;
        std::vector<basalt::model::ModelSession*> ss;
        for (int b : rd) {
            BSlot& sl = bs[(size_t) b];
            const int n = (int) std::min(unread(sl), room);
            if (n < 1 || (!slots.empty() && n < unread(sl) && n < 512)) continue;
            room -= n;
            SlotWin w;
            w.reading = true;
            w.T = n;
            w.round0 = t0;
            w.win.push_back(sl.x);
            w.win.insert(w.win.end(), sl.pend.begin(), sl.pend.begin() + (n - 1));
            slots.push_back(b);
            wins.push_back(std::move(w));
            ss.push_back(&slot_session(b));
        }
        std::vector<basalt::model::PrefillRequest> rq(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            basalt::model::PrefillRequest& r = rq[i];
            r.tokens = wins[i].win.data();
            r.n_tokens = r.total_tokens = wins[i].T;
            r.pos = bs[(size_t) slots[i]].p;
            r.rows_after = 0;
            r.more = false;
            r.others = others;
            r.progress = [](int) { basalt::core::progress_beat(); };
        }
        basalt::model::Result r = slots.size() > 1 ? ss[0]->prefill_group(ss.data(), rq.data(), (int) ss.size()) : ss[0]->prefill_chunk(rq[0]);
        if (!r.ok() && slots.size() > 1) {   // no room for them together, perhaps: one after the other
            basalt::log::warn("basalt batch", "a shared read of %d prompts failed (%s): one after the other", (int) slots.size(), r.message.c_str());
            for (size_t i = 0; i < slots.size(); ++i)
                if (r = ss[i]->prefill_chunk(rq[i]); !r.ok()) break;
        }
        if (!r.ok()) return failed(r.message);
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!slot_window_accept(slots[i], wins[i]) || !slot_window_end(slots[i], wins[i])) return false;
            bs[(size_t) slots[i]].waits_from = {};
        }
        basalt::core::progress_beat();
        return true;
    };
    {
        static const double wait_ms = [] { const char* v = std::getenv("LAB_GROUP_WAIT"); return v != nullptr ? std::atof(v) : 2500.0; }();
        const Clock::time_point now = Clock::now();
        static const bool joint = [] { const char* v = std::getenv("LAB_TURNS_READ"); return v != nullptr && v[0] == '1'; }();
        std::vector<int> rd, also;
        int writing = 0;
        double longest = 0.0, youngest = 1e9;
        for (int b = 0; b < (int) bs.size(); ++b) {
            BSlot& sl = bs[(size_t) b];
            // lab: LAB_TURNS_READ=1: when the chat whose turn it is has text to read, the others' unread text goes with it in one pass: an expert that several need is fetched once
            if (sl.active && !sl.stop && waits[(size_t) b] && joint && slot_session(b).prefill_groups() && slot_ready(b) && unread(sl) > slot_session(b).max_window()) also.push_back(b);
            if (!sl.active || waits[(size_t) b]) continue;
            if (sl.stop || !slot_session(b).prefill_groups() || unread(sl) <= slot_session(b).max_window()) {
                ++writing;
                continue;
            }
            if (sl.waits_from == Clock::time_point{}) sl.waits_from = now;
            longest = std::max(longest, std::chrono::duration<double, std::milli>(now - sl.waits_from).count());
            youngest = std::min(youngest, std::chrono::duration<double, std::milli>(now - sl.waits_from).count());
            rd.push_back(b);
        }
        if (!rd.empty()) rd.insert(rd.end(), also.begin(), also.end());
        // chats that start together arrive some milliseconds apart: a pass takes seconds, so it begins only when nobody new has come for LAB_GROUP_GATHER ms
        static const double gather_ms = [] { const char* v = std::getenv("LAB_GROUP_GATHER"); return v != nullptr ? std::atof(v) : 8.0; }();
        if (turns <= 0 && !rd.empty() && writing == 0 && rd.size() < bs.size() && youngest < gather_ms && longest < 6 * gather_ms) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return true;
        }
        if (!rd.empty() && (writing == 0 || longest >= wait_ms || turns > 0)) {   // (a turn begins with the whole text)
            if (split_pipe_ && split_pipe_->has_inflight() && !drain_split_pipeline()) return false;
            return group_read(rd, writing > 0 && turns <= 0);
        }
        for (int b : rd) waits[(size_t) b] = 1;
    }

    // lab: LAB_PAIR: two chats at once, each in windows of its own, as if it were alone: while the second card runs its layers for one chat's window, the first runs its own for the next chat's, the one that has waited longest.
    // A chat's drafts start before the next window's second half goes to their card, and are read beside it.
    if (together > 1) {
        for (int b = 0; b < (int) bs.size(); ++b) {   // a few forced tokens to read, between two windows of a reply too: that chat's step runs alone, the other one waits for it
            if (!bs[(size_t) b].active || bs[(size_t) b].stop || waits[(size_t) b] || bs[(size_t) b].pend.empty() || !slot_ready(b)) continue;
            if (!drain_split_pipeline()) return false;
            for (int o = 0; o < (int) bs.size(); ++o) waits[(size_t) o] = waits[(size_t) o] || (o != b && bs[(size_t) o].active);
            break;
        }
        const bool under_way = split_pipe_ && split_pipe_->has_inflight();
        std::vector<int> run;
        for (int b = 0; b < (int) bs.size(); ++b) {
            BSlot& sl = bs[(size_t) b];
            if (under_way && split_pipe_->slot_inflight(b)) continue;
            if (sl.active && sl.stop) {
                end_slot(b, "cancel");
                std::fflush(stdout);
                continue;
            }
            if (sl.active && !waits[(size_t) b] && sl.pend.empty() && slot_ready(b) && slot_session(b).pairs()) run.push_back(b);
        }
        if (!run.empty() && run.size() + (under_way ? 1 : 0) >= 2) {
            const auto last = [](int b) { return (size_t) b < job_turn.size() ? job_turn[(size_t) b] : 0; };
            const std::vector<int> one{*std::min_element(run.begin(), run.end(), [&](int x, int y) { return last(x) < last(y); })};
            basalt::model::ModelSession& s = slot_session(one[0]);
            static double ms[5] = {};   // the first half, waited for the other chat's second one, its tokens and the start of its drafts, its drafts, that second half itself
            static long windows = 0, rows_all = 0;
            Clock::time_point at = Clock::now();
            const auto lap = [&](int i) {
                const Clock::time_point t = Clock::now();
                ms[i] += std::chrono::duration<double, std::milli>(t - at).count();
                at = t;
            };
            lone_round = true;
            s.set_paired(true);
            std::vector<SlotWin> wins;
            std::vector<int> rows;
            int spec_cap = 0, per_slot_cap = 0;
            bool confident = false;
            plan_windows(one, 1, s.round_rows(1), wins, rows, spec_cap, per_slot_cap, confident, 1, false);
            auto job = make_job(one, wins, {0}, spec_cap, per_slot_cap, 1, confident);
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            const basalt::model::Result r0 = s.decode_batch_stage0(job->ss.data(), job->rq.data(), 1);
            lap(0);
            std::unique_ptr<SplitPipeJob> prev = under_way ? split_pipe_->wait_stage1() : nullptr;
            lap(1);
            if (!r0.ok()) return failed(r0.message);
            DraftPlan dp;
            if (prev) {
                if (!accept_job(*prev, dp)) {
                    basalt::log::error("basalt batch", "lab pair: slot %d's window of %d rows at %lld was not taken", prev->slots[0], prev->wins[0].T, (long long) prev->wins[0].d.pos);
                    return false;
                }
                if (!dp.ds.empty()) {
                    const basalt::model::Result r = dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), 1);
                    if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
                    prev->wins[0].drafting = r.ok() && prev->wins[0].want > 0;
                }
            }
            stats_lookups_begin();
            split_pipe_->launch(std::move(job));
            lap(2);
            if (!prev) return true;
            if (!slot_window_end(prev->slots[0], prev->wins[0])) {
                basalt::log::error("basalt batch", "lab pair: slot %d's window of %d rows at %lld did not end well", prev->slots[0], prev->wins[0].T, (long long) prev->wins[0].d.pos);
                return false;
            }
            lap(3);
            ms[4] += prev->ms, rows_all += rows[0];
            if (++windows % 200 == 0) {
                const double n = (double) windows;
                basalt::log::info("basalt batch", "lab pair: %ld windows of %.2f rows, ms a window: the first half %.1f, waited for the other chat's second half %.1f, took its tokens %.1f, its drafts %.1f = %.1f; the second half itself %.1f",
                                  windows, (double) rows_all / n, ms[0] / n, ms[1] / n, ms[2] / n, ms[3] / n, (ms[0] + ms[1] + ms[2] + ms[3]) / n, ms[4] / n);
            }
            return true;
        }
        if (under_way && !drain_split_pipeline()) return false;   // nobody is left beside it
        for (int b = 0; b < (int) bs.size(); ++b)
            if (bs[(size_t) b].active) slot_session(b).set_paired(false);
    }

    // Steady-state split-pipeline continuation: an earlier microbatch is already running stage 1 on card 1.
    if (split_pipe_ && split_pipe_->has_inflight()) {
        std::vector<int> avail;
        bool any_reading = false;
        for (int b = 0; b < (int) bs.size(); ++b) {
            if (split_pipe_->slot_inflight(b)) continue;
            if (bs[(size_t) b].active && bs[(size_t) b].stop) {
                end_slot(b, "cancel");
                std::fflush(stdout);
                continue;
            }
            if (bs[(size_t) b].active && slot_ready(b) && !waits[(size_t) b]) {
                avail.push_back(b);
                if (!bs[(size_t) b].pend.empty()) any_reading = true;
            }
        }
        if (!any_reading) lab_even(avail, split_pipe_->cur ? split_pipe_->cur->slots.size() : 0);
        const auto all_pipe_ok = [&](const std::vector<int>& ss) {
            return !ss.empty() && std::all_of(ss.begin(), ss.end(), [&](int b) { return slot_session(b).split_pipeline_capable() && !slot_session(b).pairs(); });
        };
        const int cap = !avail.empty() ? slot_session(avail[0]).batch_rows() : 0;
        if (!avail.empty() && !any_reading && all_pipe_ok(avail)) {
            if (cap <= 0) {
                // Non-batching split model: pick the next slot round-robin after the in-flight one.
                const int prev_slot = split_pipe_->cur->slots[0];
                int next_b = avail[0];
                for (int b : avail)
                    if (b > prev_slot) {
                        next_b = b;
                        break;
                    }
                std::vector<int> one_slot{next_b};
                std::vector<SlotWin> one_win(1);
                slot_window_begin(next_b, one_win[0], 1 << 20);
                auto next_job = make_job(one_slot, one_win, {0}, 1 << 20, 1 << 20, 1, false);
                const basalt::model::Result r0 =
                    next_job->ss[0]->decode_batch_stage0(next_job->ss.data(), next_job->rq.data(), 1);
                std::unique_ptr<SplitPipeJob> prev = split_pipe_->wait_stage1();
                if (!r0.ok()) return failed(r0.message);
                DraftPlan dp;
                if (!accept_job(*prev, dp)) return false;
                if (prev->ss[0]->split_pipeline_draft_on_stage1()) {
                    if (!draft_and_end_job(*prev, dp, /*card1_busy=*/false)) return false;
                    stats_lookups_begin();
                    split_pipe_->launch(std::move(next_job));
                    return true;
                }
                stats_lookups_begin();
                split_pipe_->launch(std::move(next_job));
                return draft_and_end_job(*prev, dp, /*card1_busy=*/true);
            }
            const int total_act = (int) avail.size() + (int) split_pipe_->cur->slots.size();
            std::vector<SlotWin> wins;
            std::vector<int> rows;
            int spec_cap = 0, per_slot_cap = 0;
            bool confident = false;
            const bool full = slot_session(avail[0]).full_draft_windows(total_act);
            const int micro_cap = lab_job_rows() > 0 ? std::max((int) avail.size(), std::min(cap, lab_job_rows())) : pipeline_job_cap(cap, (int) avail.size(), total_act, full);
            const int share = pipeline_share_slots((int) avail.size(), total_act, full);
            plan_windows(avail, total_act, micro_cap, wins, rows, spec_cap, per_slot_cap, confident, share, false);
            const std::vector<std::vector<size_t>> groups = batch_groups(rows, cap);
            if (groups.size() == 1) {
                auto next_job = make_job(avail, wins, groups[0], spec_cap, per_slot_cap, total_act, confident);
                next_job->share = share;
                // Run stage 0 of `avail` on card 0 concurrently with the in-flight stage 1 on card 1.
                const basalt::model::Result r0 =
                    next_job->ss[0]->decode_batch_stage0(next_job->ss.data(), next_job->rq.data(), (int) next_job->ss.size());
                std::unique_ptr<SplitPipeJob> prev = split_pipe_->wait_stage1();
                if (!r0.ok()) return failed(r0.message);
                DraftPlan dp;
                if (!accept_job(*prev, dp)) return false;
                if (prev->ss[0]->split_pipeline_draft_on_stage1()) {
                    if (!draft_and_end_job(*prev, dp, /*card1_busy=*/false)) return false;
                    stats_lookups_begin();
                    split_pipe_->launch(std::move(next_job));
                    return true;
                }
                stats_lookups_begin();
                split_pipe_->launch(std::move(next_job));
                return draft_and_end_job(*prev, dp, /*card1_busy=*/true);
            }
        }
        // Fallback / drain: finish the in-flight microbatch cleanly, then handle remaining slots normally below.
        if (!drain_split_pipeline()) return false;
    }

    std::vector<int> act;
    bool any_reading = false;
    for (int b = 0; b < (int) bs.size(); ++b) {
        // a stopped request ends before another window feeds a token: the solo loop ends at the window boundary the same
        // way, so what the slot keeps is the tokens its client saw (the client continues the conversation from there)
        if (bs[(size_t) b].active && bs[(size_t) b].stop) {
            end_slot(b, "cancel");
            std::fflush(stdout);
            continue;
        }
        if (bs[(size_t) b].active && !waits[(size_t) b]) {
            if (slot_ready(b)) {
                act.push_back(b);
                if (!bs[(size_t) b].pend.empty()) any_reading = true;
            } else {
                bs[(size_t) b].gap_armed = false;   // a KV wait is not a judged gap: its next window starts fresh
            }
        }
    }
    if (act.empty()) return true;
    lone_round = act.size() == 1;
    const auto all_act_pipe_ok = [&] {
        return std::all_of(act.begin(), act.end(), [&](int b) { return slot_session(b).split_pipeline_capable() && !slot_session(b).pairs(); });
    };
    const auto ms_since = [](const Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    const int batch_cap = slot_session(act[0]).batch_rows();
    if (batch_cap <= 0) {
        if (act.size() >= 2 && !any_reading && all_act_pipe_ok()) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            std::vector<int> sa{act[0]}, sb{act[1]};
            std::vector<SlotWin> wa(1), wb(1);
            slot_window_begin(act[0], wa[0], 1 << 20);
            slot_window_begin(act[1], wb[0], 1 << 20);
            auto job_a = make_job(sa, wa, {0}, 1 << 20, 1 << 20, 1, false);
            auto job_b = make_job(sb, wb, {0}, 1 << 20, 1 << 20, 1, false);
            stats_lookups_begin();
            if (const basalt::model::Result r0 = job_a->ss[0]->decode_batch_stage0(job_a->ss.data(), job_a->rq.data(), 1); !r0.ok())
                return failed(r0.message);
            split_pipe_->launch(std::move(job_a));
            const basalt::model::Result r0b = job_b->ss[0]->decode_batch_stage0(job_b->ss.data(), job_b->rq.data(), 1);
            std::unique_ptr<SplitPipeJob> done_a = split_pipe_->wait_stage1();
            if (!r0b.ok()) return failed(r0b.message);
            DraftPlan dp;
            if (!accept_job(*done_a, dp)) return false;
            if (done_a->ss[0]->split_pipeline_draft_on_stage1()) {
                if (!draft_and_end_job(*done_a, dp, /*card1_busy=*/false)) return false;
                stats_lookups_begin();
                split_pipe_->launch(std::move(job_b));
                return true;
            }
            stats_lookups_begin();
            split_pipe_->launch(std::move(job_b));
            return draft_and_end_job(*done_a, dp, /*card1_busy=*/true);
        }
        // the model's work between rounds (an adaptive tier follows what the slots route), as before a batch round's windows
        if (const basalt::model::Result r = slot_session(act[0]).round_begin((int) act.size()); !r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        for (const int b : act) {
            SlotWin w;   // each slot's own record: a window's marks (its emit, its reading) are not the next slot's
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            stats_lookups_begin();
            basalt::core::WindowParts wp0{}, wp1{};
            w.have_parts = slot_session(b).window_parts(wp0);
            double win_ms = 0;
            w.tw0 = Clock::now();
            {
                const basalt::core::window_clock::Owner owner;   // this thread owns the window: its timers fill the parts
                {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = slot_session(b).decode_window(w.d); !r.ok()) return failed(r.message);
                }
                w.tw1 = Clock::now();
                if (w.have_parts) slot_session(b).window_parts(wp1);   // while the window is still owned: the parts are this thread's own
            }
            if (!w.reading) decode_busy_s += win_ms / 1000;
            gap_work_ms += win_ms;   // once per decode_window call
            w.win_ms = win_ms;
            if (w.have_parts) {
                w.parts = parts_diff(wp1, wp0);
                gap_offload_ms += std::min(win_ms, std::max(0.0, w.parts.cpu_offload_ms));   // the offload inside gap_work_ms
            }
            if (!slot_window_finish(b, w)) return false;
            stats_lookups_end();
        }
        return true;
    }
    const int n_act = (int) act.size();
    if (const basalt::model::Result r = slot_session(act[0]).round_begin(n_act); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    const Clock::time_point round0 = Clock::now();
    // `cap`: the drafts' rows (round_rows, past batch_cap when the round runs several full windows), or one row a slot when
    // the rounds measured more without drafts; the groups take up to batch_cap rows, so a slot reading its prompt's forced
    // rows is not held to a draft share
    const bool measured = slot_session(act[0]).measured_rounds() && !o.reproducible;   // --reproducible: the fixed rules
    const bool dcost_on = !any_reading && use_draft_cost(slot_session(act[0]), n_act);
    if (dcost_on) {
        const std::pair<int, int> ex = slot_session(act[0]).routed_experts();
        dcost.set_experts(ex.first, ex.second);
    }
    // DraftCost prices each draft row against a single-window t(R) = a + b R + c U(R) model (pruning down to 1 row/slot
    // whenever drafts do not pay), so it supersedes both the coarse SpecPolicy on/off switch and GroupPolicy splitting.
    const bool bandits = measured && !dcost_on;
    const bool spec = !bandits || slot_session(act[0]).full_draft_windows(n_act) || spolicy.draft(n_act);
    const bool two = n_act >= 2 && !any_reading && lab_job_rows() > 0 && all_act_pipe_ok();   // lab
    const int job_cap = two ? std::max((n_act + 1) / 2, std::min(batch_cap, lab_job_rows())) : batch_cap;
    const int cap = !spec ? std::min(batch_cap, n_act) : two ? std::min(2 * job_cap, slot_session(act[0]).round_rows(n_act)) : slot_session(act[0]).round_rows(n_act);
    std::vector<SlotWin> wins;
    std::vector<int> rows;
    int spec_cap = 0, per_slot_cap = 0;
    bool confident = false;
    plan_windows(act, n_act, cap, wins, rows, spec_cap, per_slot_cap, confident, n_act, dcost_on);

    // Prime the 2-card split pipeline when >= 2 decoding slots can split into two balanced microbatches.
    if (n_act >= 2 && !any_reading && all_act_pipe_ok()) {
        std::vector<std::vector<size_t>> pgroups = split_pipeline_groups(rows, job_cap);
        while (two && pgroups.size() != 2) {   // lab: windows that do not fit into two jobs give a draft up each, the longest first
            size_t most = 0;
            for (size_t i = 1; i < rows.size(); ++i)
                if (rows[i] >= rows[most]) most = i;
            if (rows[most] < 2) break;
            slot_window_begin(act[most], wins[most], rows[most] - 1);
            if (wins[most].T >= rows[most]) break;
            rows[most] = wins[most].T;
            pgroups = split_pipeline_groups(rows, job_cap);
        }
        if (pgroups.size() == 2) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            auto job_a = make_job(act, wins, pgroups[0], spec_cap, per_slot_cap, n_act, confident);
            auto job_b = make_job(act, wins, pgroups[1], spec_cap, per_slot_cap, n_act, confident);
            stats_lookups_begin();
            if (const basalt::model::Result r0 =
                    job_a->ss[0]->decode_batch_stage0(job_a->ss.data(), job_a->rq.data(), (int) job_a->ss.size());
                !r0.ok())
                return failed(r0.message);
            split_pipe_->launch(std::move(job_a));
            const basalt::model::Result r0b =
                job_b->ss[0]->decode_batch_stage0(job_b->ss.data(), job_b->rq.data(), (int) job_b->ss.size());
            std::unique_ptr<SplitPipeJob> done_a = split_pipe_->wait_stage1();
            if (!r0b.ok()) return failed(r0b.message);
            DraftPlan dp;
            if (!accept_job(*done_a, dp)) return false;
            if (done_a->ss[0]->split_pipeline_draft_on_stage1()) {
                if (!draft_and_end_job(*done_a, dp, /*card1_busy=*/false)) return false;
                stats_lookups_begin();
                split_pipe_->launch(std::move(job_b));
                return true;
            }
            stats_lookups_begin();
            split_pipe_->launch(std::move(job_b));
            return draft_and_end_job(*done_a, dp, /*card1_busy=*/true);
        }
    }

    std::vector<std::vector<size_t>> groups =
        bandits ? gpolicy.groups(rows, batch_cap, basalt::kernels::kWindowSegsMax) : batch_groups(rows, batch_cap);
    if (any_reading) {
        // Forced rows ignore draft shares. Above the model's preferred width the expert plan can change.
        const int prefix_cap = slot_session(act[0]).round_rows(1);
        if (prefix_cap < batch_cap)
            limit_folded_groups(groups, rows, prefix_cap, [&](size_t i) {
                const BSlot& sl = bs[(size_t) act[i]];
                return (!sl.pend.empty() && sl.pend_limit) ||
                       (sl.pend_check > sl.p && sl.pend_check - sl.p < (int64_t) sl.pend.size());
            });
    }
    std::vector<bool> adapted;
    for (const int b : act) adapted.push_back(bs[(size_t) b].active_adapter() != 0);
    part_adapted_groups(groups, adapted);
    // each group's rows down to a count whose graphs the model captured ahead: the longest decoding windows give up their
    // last draft rows first (a slot keeps its row; a slot reading its prompt is not trimmed)
    for (const std::vector<size_t>& group : groups) {
        int total = 0;
        for (const size_t i : group) total += rows[i];
        const int target = slot_session(act[0]).window_rows_class(total);
        if (target >= total) continue;
        std::vector<int> want(rows);
        for (int over = total - target; over > 0; --over) {
            size_t best = SIZE_MAX;
            for (const size_t i : group)
                if (want[i] > 1 && bs[(size_t) act[i]].pend.empty() && (best == SIZE_MAX || want[i] >= want[best])) best = i;
            if (best == SIZE_MAX) break;
            --want[best];
        }
        for (const size_t i : group)
            if (want[i] < rows[i]) {
                slot_window_begin(act[i], wins[i], want[i]);
                rows[i] = wins[i].T;
            }
    }
    last_round_rows = 0;
    for (const int r : rows) last_round_rows += r;
    if (bandits && n_act > 1 && ++gp_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "round groups: %s; tokens a ms by slot class with drafts and without:%s",
                          gpolicy.describe().c_str(), spolicy.describe().c_str());
    if (dcost_on && n_act > 1 && ++dc_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "draft cost: %s", dcost.describe().c_str());
    int round_tokens = 0, round_fin = 0;
    const bool full_windows = slot_session(act[0]).full_draft_windows(n_act);
    double round_win_ms = 0.0, round_draft_ms = 0.0;
    int round_win_rows = 0;
    const auto group_busy_reading = [&](const std::vector<size_t>& group) {
        for (const size_t i : group)
            if (wins[i].reading) return true;
        return false;
    };
    for (const std::vector<size_t>& group : groups) {
        const Clock::time_point t0 = Clock::now();
        stats_lookups_begin();
        std::vector<basalt::model::ModelSession*> ss;
        for (const size_t i : group) ss.push_back(&slot_session(act[i]));
        basalt::core::WindowParts wp0{}, wp1{};
        const bool have_parts = ss[0]->window_parts(wp0);
        double win_ms = 0;
        int group_rows = 0;
        for (const size_t i : group) group_rows += rows[i];
        const Clock::time_point tw0 = Clock::now();
        Clock::time_point tw1;   // set inside the Owner block below: the per-slot loop after it reads it
        {
            const basalt::core::window_clock::Owner owner;   // this thread owns the group's window: its timers fill the parts
            {
                if (group.size() == 1) {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_window(wins[group[0]].d); !r.ok()) return failed(r.message);
                } else {
                    std::vector<basalt::model::DecodeRequest> rq;
                    for (const size_t i : group) rq.push_back(wins[i].d);
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_batch(ss.data(), rq.data(), (int) group.size()); !r.ok()) return failed(r.message);
                }
            }
            tw1 = Clock::now();
            if (have_parts) ss[0]->window_parts(wp1);   // while the window is still owned: the parts are this thread's own
        }
        bool group_busy = false;
        for (const size_t i : group) group_busy = group_busy || !wins[i].reading;
        if (group_busy) decode_busy_s += win_ms / 1000;
        gap_work_ms += win_ms;   // once per call: a group counts once, not once per slot
        basalt::core::WindowParts gp{};   // the group's parts: one difference for all of its slots
        if (have_parts) gp = parts_diff(wp1, wp0);
        for (const size_t i : group) {
            wins[i].win_ms = win_ms;
            wins[i].have_parts = have_parts;
            if (have_parts) wins[i].parts = gp;
        }
        // the group's offload, clamped to its window as pick_cause clamps it: it sits inside gap_work_ms too
        if (have_parts) gap_offload_ms += std::min(win_ms, std::max(0.0, gp.cpu_offload_ms));
        round_win_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        round_win_rows += group_rows;
        if (dcost_on && n_act > 1 && group.size() > 1 && !group_busy_reading(group) && !ss[0]->window_cold()) {
            const double obs_ms = win_ms - ss[0]->window_capture_ms();
            if (obs_ms > 0.0) dcost.observe(group_rows, obs_ms);
        }
        // every slot's tokens and the rows each keeps, then the group's drafts as one pass, then each slot's tokens out
        // and drafts read
        std::vector<int> kept;
        std::vector<basalt::model::ModelSession*> ds;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            wins[i].round0 = t0;
            wins[i].tw0 = tw0;
            wins[i].tw1 = tw1;
            wins[i].solo = group.size() == 1;
            if (!slot_window_accept(act[i], wins[i])) return false;
            kept.push_back(wins[i].kept);
            if (!wins[i].reading) round_tokens += wins[i].kept;
            if (wins[i].fin != nullptr) ++round_fin;
        }
        // full draft windows: a slot that drafts asks for the drafts the next round's window can take, its share at the
        // slots that did not finish (a ceiling: admissions and the round's split can leave it less)
        const int n_next = std::max(1, n_act - round_fin);
        const int next_most = std::min(full_window_rows(slot_session(act[0]).round_rows(n_next), n_next),
                                       slot_session(act[0]).max_window()) - 1;
        for (const size_t i : group) {
            // bound drafted tokens to what a slot's share of the batch window can verify next round; a confident round's
            // slots draft the most the rule may take, or, when every slot's least drafts pass the cap, the even share
            // batch_confident_shares leaves each
            if (confident && wins[i].want > 0)
                wins[i].want = n_act * (kSpecMin + 1) > cap ? std::max(0, (cap + n_act - 1) / n_act - 1) : kSpecMax;
            else wins[i].want = std::min(wins[i].want, std::min(per_slot_cap - 1, std::max(0, (spec_cap + n_act - 1) / n_act - 1)));
            // (with no draft row next round the slot keeps this round's ask: its chain still advances its draft K/V)
            if (wins[i].want > 0 && full_windows && !dcost_on && next_most > 0) wins[i].want = next_most;
            if (wins[i].want > 0) {
                const BSlot& sl = bs[(size_t) act[i]];
                ds.push_back(&slot_session(act[i]));
                anchors.push_back(sl.x);
                dpos.push_back(sl.p);
                // the drafts its chain may make: the ask, or under the cost planner (which can give one slot its whole
                // window) the most a window takes
                dn.push_back(full_windows && dcost_on ? slot_session(act[i]).max_window() - 1 : wins[i].want);
            }
        }
        const Clock::time_point kept0 = Clock::now();
        if (const basalt::model::Result r = ss[0]->decode_kept(ss.data(), kept.data(), (int) ss.size()); !r.ok()) return failed(r.message);
        gap_work_ms += ms_since(kept0);
        // the drafts and their reads are many short launches: a prompt chunk reading beside holds its next layers meanwhile
        basalt::model::beside_yield().store(true, std::memory_order_release);
        struct Resume {
            ~Resume() { basalt::model::beside_yield().store(false, std::memory_order_release); }
        } resume;
        // the tokens go out while the drafter runs (a model whose drafts are read lazily leaves it running to here)
        for (const size_t i : group) slot_window_emit(act[i], wins[i]);
        if (!ds.empty()) {
            const Clock::time_point draft0 = Clock::now();
            const basalt::model::Result r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
            const double draft_ms = ms_since(draft0);
            gap_work_ms += draft_ms;
            round_draft_ms += draft_ms;
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        stats_lookups_end();
        for (const size_t i : group)
            if (!slot_window_end(act[i], wins[i])) return false;
        basalt::model::beside_yield().store(false, std::memory_order_release);
    }
    // (a round that reads prompt rows is not the steady state the group means follow: they stay out of them)
    if (bandits && n_act > 1 && !any_reading) gpolicy.observe_round(round_win_rows, round_win_ms);
    const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
    if (bandits) spolicy.observe(round_tokens, round_ms);
    if (dcost_on && n_act > 1 && round_draft_ms > 0.0) dcost.observe_draft(round_draft_ms);
    return true;
}

}  // namespace basalt::program::serve
