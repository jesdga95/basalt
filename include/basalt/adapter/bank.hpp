// include/basalt/adapter/bank.hpp - the adapters an engine serves beside one copy of the weights: their factors on every card
// that runs a place of theirs, and the table the kernels find them in.
//
// The bank is filled at the start and does not change after it, so captured graphs may hold its addresses. An engine
// without adapters has no bank: nothing here is allocated, launched or logged for it.
#pragma once

#include "basalt/adapter/adapter.hpp"
#include "basalt/adapter/cuts.hpp"
#include "basalt/kernels/adapter.hpp"

#include <map>
#include <string>
#include <vector>

namespace basalt::adapter {

class Bank {
public:
    static constexpr int kBase = -1;       ///< the index of the base model
    static constexpr int kUnknown = -2;

    Bank() = default;
    ~Bank();
    Bank(const Bank&) = delete;
    Bank& operator=(const Bank&) = delete;

    /// Reads every adapter into RAM.
    bool read(Places places, const std::vector<Named>& named, std::string& err);
    /// The factors on the current device, once; not the routed experts'. Before any graph is captured there.
    bool upload(std::string& err);
    /// The routed experts' of layers [first, last) too: a card holds them for the experts it may run.
    bool upload_experts(int64_t first, int64_t last, std::string& err);
    /// Every adapter's factors once per card of `cuts` over `n_layers` layers, each card taking only its layers (the
    /// embedding on card 0, a head on the last card), then each card checked with `holds` for its part. An empty cut
    /// uploads nothing. Before any graph is captured there.
    bool upload_for_cuts(const std::vector<CardRange>& cuts, int64_t n_layers, std::string& err);
    /// Release all per-card adapter factor allocations (e.g. before retrying a moved split cut).
    void clear_cards();

    /// Whether the current device holds every adapter's factors for layers [first, last) and outside the layers, the routed experts' too
    /// with `experts`; false with a line naming the card and the first place it lacks. For a start, once every card has its layers.
    bool holds(int64_t first, int64_t last, bool experts, std::string& err) const;
    /// Whether every card of `cuts` over `n_layers` holds its assigned adapter factors (and routed experts when `experts`).
    bool holds_for_cuts(const std::vector<CardRange>& cuts, int64_t n_layers, bool experts, std::string& err) const;

    /// The adapter of a request that names `name` (empty: names none).
    int find(const std::string& name) const;
    uint64_t id(int adapter) const { return adapter < 0 ? 0 : adapters_[(size_t) adapter].id; }
    int by_id(uint64_t id) const;
    bool decode_only(int adapter) const { return adapter >= 0 && adapters_[(size_t) adapter].decode_only; }
    bool decode_only_by_id(uint64_t id) const { return decode_only(by_id(id)); }

    /// The table's column of `place` on `device`; its rows are `stride()` apart, one an adapter. Throws on a card without a table.
    const kernels::adapter::Factors* slots(int place, int device) const;
    /// The table's entry of an adapter that has factors at `place` (host()). Throws on a card without them.
    kernels::adapter::Factors on_card(int place, int adapter, int device) const;
    int stride() const { return (int) places_.list.size(); }
    /// The highest rank an adapter has at `place`; 0: none has factors there. `biased`: one adds a constant.
    int rank(int place) const { return ranks_[(size_t) place]; }
    bool biased(int place) const { return biased_[(size_t) place]; }
    bool touches(int place) const { return rank(place) > 0 || biased(place); }
    /// The highest rank at a place that is no routed expert's.
    int max_rank() const { return max_rank_; }
    /// An adapter has factors for routed experts.
    bool experts() const { return experts_; }
    const Places& places() const { return places_; }
    /// The factors `adapter` has at `place` in RAM; null: none.
    const Factors* host(int place, int adapter) const;

private:
    struct Card {
        kernels::adapter::Factors* table = nullptr;
        std::vector<kernels::adapter::Factors> rows;   ///< the table as uploaded
        std::vector<void*> owned;
    };
    bool place(Card& card, int device, bool experts, int64_t first, int64_t last, int card_index, int cards,
               std::string& err);
    /// `holds` on `device` for the part of a cut `card_index` of `cards` runs: only the places `place_on_card` gives
    /// that card, so a later card is not asked for the embedding.
    bool holds_on(int device, int64_t first, int64_t last, bool experts, int card_index, int cards,
                  std::string& err) const;
    Places places_;
    std::vector<std::string> names_;
    std::vector<Adapter> adapters_;
    std::vector<int> ranks_;
    std::vector<bool> biased_;
    int max_rank_ = 0;
    bool experts_ = false;
    std::map<int, Card> cards_;
};

}  // namespace basalt::adapter
