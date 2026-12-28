// tests/models/qwen4exp/serve/beside_loan_test.cpp - a prompt chunk that borrowed cache slots beside a running slot. The chunk's
// worker posts the loan and its return to the serving thread (BesideMail); that thread runs the slot's rounds meanwhile, and every
// round, and the read's next chunk, waits for the whole return (LoanReturnState, latched_loan_return_error), as the engine's do.
// After a clean chunk, a failed copy in the return, or a STOP: no posted work is left, the slot and the read each end once, the table
// never names a slot that holds the prompt path's buffers, and a fresh request computes what one alone does. The table, the cache and the
// copies are plain memory here; tools/loan_return_harness.py `beside` runs the same on a card.
#include "models/qwen4exp/serve/beside_mail.hpp"
#include "basalt/platform/clock.hpp"
#include "models/qwen4exp/serve/loan_moves.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace basalt::models::qwen4exp::serve;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

void nap(int us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }

constexpr int32_t kOut = -1, kBuffers = -2;
constexpr int32_t kExperts = 200, kFirst = 40;   // the loan takes slots 40-199: batches of 64, 64 and 32

// The residency table and the cache, with the engine's rules for a loan and its return (prompt_read.cpp).
struct Card {
    std::vector<int32_t> table, cache;   // an expert's slot (kOut: none); a slot's expert (kBuffers: the prompt path's bytes)
    std::vector<LentEntry> lent;
    LoanReturnState state;
    std::thread copier;
    std::atomic<size_t> recorded{0};
    std::string copy_error, failed;

    Card() {
        for (int32_t i = 0; i < kExperts; ++i) {
            table.push_back(i);
            cache.push_back(i);
        }
    }
    ~Card() {
        if (copier.joinable()) copier.join();
    }

    void lend() {
        for (int32_t i = kFirst; i < kExperts; ++i) {
            lent.emplace_back(i, table[(size_t) i]);
            table[(size_t) i] = kOut;
            cache[(size_t) i] = kBuffers;
        }
    }

    // Engine::begin_loan_return: the copies run on a thread of their own; the one of batch `fail` fails (-1: none)
    void begin_return(int fail) {
        state.begin(std::move(lent), (size_t) kExperts);
        lent.clear();
        recorded = 0;
        copier = std::thread([this, fail] {
            const std::vector<LentEntry>& back = state.entries;
            for (size_t first = 0, batch = 0; first < back.size(); ++batch) {
                if ((int) batch == fail) {
                    copy_error = "injected";
                    return;
                }
                const size_t last = loan_return_batch_end(first, back.size());
                for (size_t i = first; i < last; ++i) cache[(size_t) back[i].second] = back[i].first;
                nap(30);
                recorded.store(batch + 1, std::memory_order_release);
                first = last;
            }
        });
    }

    struct Events {
        Card& c;
        bool lost = false;
        bool failed() const { return lost; }
        void join() {
            if (c.copier.joinable()) c.copier.join();
            lost = !c.copy_error.empty();
        }
        LoanEvent query(size_t batch) {
            if (batch < c.recorded.load(std::memory_order_acquire)) return LoanEvent::Landed;
            return lost ? LoanEvent::Failed : LoanEvent::Pending;
        }
    };

    // Engine::finish_loan_return on a server of several slots
    bool finish(bool wait, std::string& e) {
        if (const auto latched = latched_loan_return_error(wait, true, failed)) {
            e = *latched;
            return false;
        }
        if (!state.active()) return true;
        Events events{*this};
        if (state.finish(wait, events, table, [] { return true; })) failed = copy_error;
        if (const auto latched = latched_loan_return_error(wait, true, failed)) {
            e = *latched;
            return false;
        }
        return true;
    }

    // what a request computes: every expert from its slot, one that is out from its RAM copy; `bad` when the table names a slot
    // that holds something else
    uint64_t answer(bool& bad) const {
        uint64_t sum = 0;
        for (int32_t i = 0; i < kExperts; ++i) {
            const int32_t slot = table[(size_t) i], held = slot == kOut ? i : cache[(size_t) slot];
            bad = bad || held != i;
            sum = sum * 31 + (uint64_t) held;
        }
        return sum;
    }
};

struct Ends {
    int slot = 0, read = 0;
    std::string slot_error, read_error;
};

// Two chunks of a read beside one running slot (SessionRequest::read_beside, Engine::slot_read_beside).
void read_beside(Card& card, BesideMail& mail, int fail, bool stop, Ends& ends, int& posted, int& ran, int& rounds, bool& bad) {
    bool slot_runs = true;
    const auto round = [&] {
        std::string e;
        if (!card.finish(true, e)) {   // round_begin
            slot_runs = false;
            ++ends.slot;
            ends.slot_error = e;
            (void) card.answer(bad);   // the table still names no slot the return did not reach
            return;
        }
        (void) card.answer(bad);
        ++rounds;
    };
    for (int chunk = 0; chunk < 2; ++chunk) {
        std::atomic<bool> done{false};
        std::string e;
        bool ok = true;
        std::thread worker([&] {
            const auto post = [&](const std::function<void()>& job) {
                ++posted;
                mail.run([&] { job(); ++ran; });
            };
            mail.enter();
            post([&] { ok = card.finish(true, e); });   // slot_read_beside's first job
            if (ok) {
                post([&] { card.lend(); });
                nap(20);                                 // rounds run here with the loan out
                post([&] { nap(20); });                  // an expert is out: the layers run on the serving thread
            }
            post([&] { if (ok) card.begin_return(fail); });   // the last job: read_pause
            mail.leave();
            done = true;
        });
        while (!done) {
            mail.service();
            if (slot_runs) round();
            nap(10);
        }
        worker.join();
        if (!ok || stop) {   // refused, or the STOP seen once the chunk is done
            ++ends.read;
            ends.read_error = e;
            break;
        }
        if (chunk == 1) ++ends.read;
    }
    if (slot_runs) round();   // the slot goes on after the read; a return still out lands first
    if (slot_runs) ++ends.slot;
}

void run(const char* name, int fail, bool stop) {
    bool drained = true, once = true, told = true, clean = true, same = true;
    int rounds = 0;
    bool alone_bad = false;
    const uint64_t alone = Card().answer(alone_bad);
    for (int i = 0; i < 100; ++i) {
        Card card;
        BesideMail mail;
        Ends ends;
        int posted = 0, ran = 0, extra = 0;
        bool bad = false;
        read_beside(card, mail, fail, stop, ends, posted, ran, rounds, bad);
        mail.service();   // nothing is posted: runs nothing
        const std::atomic<bool> idle{false};
        mail.drain(idle);
        mail.run([&] { ++extra; });   // no chunk is beside: at once
        drained = drained && posted == ran && !mail.on() && extra == 1;
        once = once && ends.slot == 1 && ends.read == 1;
        clean = clean && !bad;
        std::string e;
        const bool serves = card.finish(true, e);
        if (fail < 0) {
            told = told && ends.slot_error.empty() && ends.read_error.empty() && serves;
            same = same && card.answer(bad) == alone && !bad && card.table == Card().table;
        } else {
            // every consumer of the cache hears the same error, a later one too: the engine ends on it and a new one serves
            const std::string want = "expert loan return failed: injected";
            told = told && ends.slot_error == want && (stop || ends.read_error == want) && !serves && e == want;
        }
    }
    std::printf("%s (%d rounds)\n", name, rounds);
    check(drained, "  every posted job ran once and none is left");
    check(once, "  the running slot and the read each ended once");
    check(told, fail < 0 ? "  neither ended with an error" : "  both, and a later request, hear the failed copy");
    check(clean, "  the table never names a slot that holds prompt buffers");
    if (fail < 0) check(same, "  a fresh request computes what one alone does");
}
}  // namespace

int main() {
    run("a loan that goes back", -1, false);
    run("a STOP during the chunk", -1, true);
    run("the first batch's copy fails", 0, false);
    run("the second batch's copy fails", 1, false);
    run("the last batch's copy fails, and a STOP", 2, true);
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
