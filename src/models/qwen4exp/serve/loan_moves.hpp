// basalt/program/serve/loan_moves.hpp - the residency-table side of a prompt loan beside decoding slots.
//
// A loan that does not cover the next one gives back the entries the next loan leaves alone and keeps the rest; before
// a loan (or the KV) takes the expert cache's last slots, the experts there the decoding slots routed lately trade
// places with less-routed ones below.  A slot a loan still holds has the prompt path's buffers in it, not its expert,
// so a trade never reads it: that expert comes from its RAM copy.  Plain tables in, decisions out; no engine state.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// A residency-table entry the prompt path borrowed: (layer * n_expert + expert, cache slot).
using LentEntry = std::pair<int32_t, int32_t>;

/// A loan that does not cover the next one, laid out from slot `first`: `again` holds the entries the next loan takes
/// again (their slots still hold the prompt path's buffers), `back` the ones it gives back (refilled now).
struct LoanSplit {
    std::vector<LentEntry> again, back;
};
LoanSplit split_loan(const std::vector<LentEntry>& lent, int64_t first);

/// Publish returns in batches rather than uploading residency after every expert.
inline constexpr size_t kLoanReturnBatch = 64;
size_t loan_return_batch_end(size_t first, size_t count);
void order_loan_return(std::vector<LentEntry>& entries, const std::vector<uint32_t>& hist,
                       const std::vector<int32_t>& profile);
/// Apply only the prefix that has landed since the caller's last successful publication.
void publish_loan_return(const std::vector<LentEntry>& entries, size_t published, size_t landed,
                         std::vector<int32_t>& residency);
/// Entries in the first `recorded_batches` batches once their stream is drained: whole batches only.
size_t loan_return_landed_entries(size_t recorded_batches, size_t entry_count);
/// Keep only lent entries whose slot is in `[0, live_slots)`; when none stay, the loan's chunk is cleared too.
void retain_lent_slots_below(std::vector<LentEntry>& lent, int64_t& lent_chunk, int64_t live_slots);

enum class LoanEvent { Pending, Landed, Failed };

struct LoanReturnState {
    std::vector<LentEntry> entries;
    std::vector<uint8_t> protected_experts;
    size_t landed = 0, published = 0;

    bool active() const { return !entries.empty(); }
    bool reserves(size_t expert) const { return !protected_experts.empty() && protected_experts[expert]; }
    void begin(std::vector<LentEntry> lent, size_t n_experts);
    void clear();
    // Publish the prefix below `landed_count` into `residency` and return the unpublished entries whose slot is in
    // `[0, live_slots)`; their residency rows stay kNotResident. Ends the return's protected state.
    std::vector<LentEntry> finish_partial(size_t landed_count, std::vector<int32_t>& residency, int64_t live_slots);
    void begin_window(const std::vector<float>& usage) { before_ = usage; }
    void end_window(const std::vector<float>& usage);

    // The worker claims a fixed prefix, including the batch in flight. Only the serving
    // thread reorders the rest. Drop the lock before issuing any GPU work.
    template <class Fill>
    bool copy_batch(const std::vector<const uint8_t*>& blobs, Fill fill) {
        size_t first, last;
        {
            std::lock_guard lock(order_mu_);
            first = claimed_;
            claimed_ = last = loan_return_batch_end(first, entries.size());
        }
        for (size_t i = first; i < last; ++i) {
            const auto& [expert, slot] = entries[i];
            if (!fill(expert, slot, blobs[(size_t) expert])) return false;
        }
        return true;
    }

    // Events owns the fences. It joins before reuse on errors and reports only the completed prefix.
    template <class Events, class Upload>
    std::optional<size_t> finish(bool wait, Events& events, std::vector<int32_t>& residency, Upload upload) {
        if (!active()) return std::nullopt;
        auto advance = [&](bool join) {
            if (join || events.failed()) events.join();
            while (landed < entries.size()) {
                const LoanEvent status = events.query(landed / kLoanReturnBatch);
                if (status == LoanEvent::Failed) events.join();
                if (status != LoanEvent::Landed) break;
                landed = loan_return_batch_end(landed, entries.size());
            }
        };
        auto publish = [&] {
            publish_loan_return(entries, published, landed, residency);
            if (!upload()) return false;
            published = landed;
            return true;
        };
        advance(wait);
        if (landed != published && !publish()) {
            // A failed upload leaves the host prefix valid, but the device table must be rewritten.
            if (!events.failed()) advance(true);
            (void) publish();
        }
        if (landed != entries.size() && !events.failed()) return std::nullopt;
        const size_t restored = landed;
        clear();
        return restored;
    }

private:
    std::mutex order_mu_;
    size_t claimed_ = 0;
    std::vector<float> before_;
};

/// The latched loan-return failure a full wait re-reports: engaged only when the caller waits (`wait`) on a
/// multi-slot server (`multi_slot`) with a kept copy failure (`failed`), and then carrying the exact terminal
/// text the turn receives. Every other combination proceeds: a non-waiting caller does not fail on it yet,
/// and the single-slot partial path warns and continues.
std::optional<std::string> latched_loan_return_error(bool wait, bool multi_slot, const std::string& failed);

/// One trade before a loan or the KV takes the cache's slots from `first` on: `hot`, an expert there that the decoding
/// slots routed lately, takes slot `to` below `first` from `cold`, a less-routed expert of its layer with a RAM copy,
/// which takes `hot`'s slot `from`.  `from_ram`: `from` holds no expert (a loan still out laid its buffers there), so
/// `hot`'s bytes come from its RAM copy.
struct RoutedTrade {
    int32_t hot = 0, cold = 0, from = 0, to = 0;
    bool from_ram = false;
};

/// The trades of one layer of `n` experts: `use` their recent routing, `slot` their cache slots (negative: none),
/// `in_ram` whether each has a RAM copy, `lent_out` (null: none) whether each one's slot belongs to a loan still out.
/// The routed experts from `first` on (one whose slot is lent out only with a RAM copy) trade, most-routed first, with
/// the least-routed RAM-backed experts below `first` while the hot one is routed more.  Appends to `out`; returns the
/// routed experts from `first` on.
int64_t plan_routed_trades(const float* use, const int32_t* slot, const uint8_t* in_ram, const uint8_t* lent_out,
                           int32_t n, int64_t first, std::vector<RoutedTrade>& out);

/// Whether a prompt read beside decoding slots can lay its buffers in memory of its own instead of lending cache
/// slots: `need` bytes must fit in the card's free memory with `reserve` bytes left free after it.  Then no expert
/// leaves the cache for the read, and the decoding slots compute every expert where they did before it.
bool own_buffers_fit(uint64_t free_bytes, uint64_t reserve_bytes, uint64_t need_bytes);

/// Leave room above the reserve for other slots' KV growth or a multi-chunk read's layer-grouped staging.
/// A single chunk in the only slot needs neither.
inline uint64_t own_headroom(int64_t slots, int64_t tokens, int64_t chunk) {
    return slots <= 1 && tokens <= chunk ? 128ull << 20 : 1ull << 30;
}

}  // namespace basalt::models::qwen4exp::serve
