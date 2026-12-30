// src/models/mistral5/routed_split.hpp - which experts of a routed read go over the link, and whether such a read pays (no GPU
// types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

/// The longest routed read: one chunk of the prompt path.
inline constexpr int kRoutedRows = 16384;
/// The pool's rows of a layer that have page-locked room at once. A layer that leaves the pool more takes them in turns.
inline constexpr int kRoutedPoolRows = 32768;

/// The bytes between two latent rows as the pool reads them: 8-bit values with an eighth of scales and sums, to whole 64.
inline size_t routed_act_stride(int n_latent) { return ((size_t) n_latent + (size_t) n_latent / 8 + 63) / 64 * 64; }

/// The host memory of the routed reads, the same for every length and opened once.
struct RoutedRoom {
    uint64_t choices = 0;    ///< [rows * used] int32: the choices, and again the pairs of the pool's rows
    uint64_t latent = 0;     ///< [rows][latent] FP32
    uint64_t table = 0;      ///< [2][experts] addresses
    uint64_t pool = 0;       ///< [kRoutedPoolRows][latent] FP32
    uint64_t pageable = 0;   ///< [rows] activations as the pool reads them
    uint64_t pinned() const { return 2 * choices + latent + table + pool; }
};

inline RoutedRoom routed_room(int experts, int used, int latent) {
    RoutedRoom r;
    r.choices = (uint64_t) kRoutedRows * used * sizeof(int32_t);
    r.latent = (uint64_t) kRoutedRows * latent * sizeof(float);
    r.table = (uint64_t) 2 * experts * sizeof(void*);
    r.pool = (uint64_t) kRoutedPoolRows * latent * sizeof(float);
    r.pageable = (uint64_t) kRoutedRows * routed_act_stride(latent);
    return r;
}

/// Whether the start opens that room, for the engine and its dry run alike: `ram` is what the expert tier could take when it was sized
/// (core::ram_tier_room), `taken` what it and the buffers beside it did take. The room only gets what is left, so no expert loses its
/// place for it. Without it every read copies all off-card experts in.
inline bool routed_room_opens(uint64_t ram, uint64_t taken, const RoutedRoom& r) {
    return ram >= taken && ram - taken >= r.pinned() + r.pageable;
}

/// The staging of a routed read, in experts. While a layer's rows read the experts that came ahead of its choices and those it copied in
/// itself, the next layer's ahead arrive. So odd layers get theirs at one end and even layers at the other, and a layer's own copies lie
/// between the two. Every slot takes a copy's place on the card, so it holds what the layers are expected to need.
struct RoutedStage {
    static constexpr int kOwn = 256, kAhead = 200;   ///< the most a layer copies in itself, and the most it gets ahead of its choices
    std::vector<int> own;                            ///< [layers] room for what each layer copies in itself
    std::vector<int> ahead;                          ///< [layers + 1] the experts each layer gets ahead, none after the last
    int slots = 0;                                   ///< the open staging's

    /// Room for a layer that is expected to copy `n` in itself: a quarter more, as its rows' choices are not those expected.
    static int own_for(int n) { return std::min(kOwn, n + n / 4 + 8); }

    bool any() const { return std::any_of(ahead.begin(), ahead.end(), [](int n) { return n > 0; }); }

    /// The slots it takes when a layer has at most `off` experts off the card.
    int need(int off) const {
        int most = std::min(off, ahead[0]);
        for (size_t l = 0; l < own.size(); ++l) most = std::max(most, std::min(off, own[l] + ahead[l]) + ahead[l + 1]);
        return most;
    }
    /// Fewer ahead where the open staging has fewer slots than that.
    void fit(int off) {
        ahead[0] = std::min(ahead[0], slots);
        for (size_t l = 0; l < own.size(); ++l) ahead[l + 1] = std::clamp(slots - std::min(off, own[l] + ahead[l]), 0, ahead[l + 1]);
    }

    /// The room for layer `l`'s own copies when `got` of its experts came ahead, and the slots of either kind's k-th.
    int own_room(int l, int got) const { return slots - got - ahead[(size_t) l + 1]; }
    int ahead_at(int l, int k) const { return l % 2 ? k : slots - 1 - k; }
    int own_at(int l, int k) const { return ahead_at(l + 1, ahead[(size_t) l + 1] + k); }
};

/// What must be left to page-lock before the start: the room, or what the link's probe takes for a moment where that is more.
inline uint64_t routed_pin_need(const RoutedRoom& r, uint64_t probe) { return std::max<uint64_t>(r.pinned(), probe); }

/// Whether the start may page-lock `need` bytes more. `told`: it is known what the driver still backs, `left`. Where it is not, only if
/// every layer was page-locked: past what a driver backs, a card can stop answering for good.
inline bool routed_room_backed(bool all_locked, bool told, uint64_t left, uint64_t need) { return told ? left >= need : all_locked; }

struct RoutedSplit {
    int copies = 0;          ///< the first experts of the order are copied in
    int pool_rows = 0;       ///< the rows of the others, the CPU pool's
    double pool_units = 0;   ///< their work, in full jobs
};

/// The work of `rows` rows of one expert in full jobs of `job_rows` rows. A job reads the expert's weights once: half its cost is
/// that read, half goes with its rows.
inline double routed_units(int rows, int job_rows) {
    return 0.5 * ((rows + job_rows - 1) / job_rows) + 0.5 * rows / job_rows;
}

/// The work of a turn of the pool: `jobs` jobs that hold `rows` rows between them.
inline double routed_turn_units(size_t jobs, int rows, int job_rows) { return 0.5 * (double) jobs + 0.5 * rows / job_rows; }

/// `order`: the off-card experts a layer's rows chose, the most rows first; `rows[e]`: the rows of expert e. Experts are copied in from
/// the front, at most `room`, until one more copy (`copy_ms` each) would end after the pool's work on the others (`job_ms` a full job).
/// The pool has `more_ms` beside the copies: the link may still bring what it was given ahead before them, and the card computes its own
/// experts' rows after them before it needs the pool's.
inline RoutedSplit routed_split(const std::vector<int>& order, const std::vector<int>& rows, int room, int job_rows, double copy_ms,
                                double job_ms, double more_ms = 0) {
    RoutedSplit s;
    for (int e : order) s.pool_rows += rows[(size_t) e], s.pool_units += routed_units(rows[(size_t) e], job_rows);
    room = std::min(room, (int) order.size());
    while (s.copies < room && more_ms + (s.copies + 1) * copy_ms <= s.pool_units * job_ms) {
        const int n = rows[(size_t) order[(size_t) s.copies++]];
        s.pool_rows -= n, s.pool_units -= routed_units(n, job_rows);
    }
    return s;
}

/// The time of a copy, or of a full job, after a layer in which `n` of them took `ms`. Fewer than 32 scatter and carry what a batch costs by
/// itself, so they only count when they took less than half as long as thought: a time that a hold-up made far too long leaves that side few,
/// and they bring it back. One layer raises it by a quarter at most.
inline double routed_retimed(double now, double ms, double n) {
    const double each = ms / n;
    if (n < 32 && !(each < 0.5 * now)) return now;
    return 0.75 * now + 0.25 * std::min(each, 2 * now);
}

/// The link's time an expert, one for page-locked memory and one for a layer the driver did not page-lock: such a copy goes through the
/// driver's own buffer. One that was not timed at the start (0) counts as twice as long.
struct LinkTimes {
    double locked = 0, held = 0;
    void probed(double ms, double held_ms) { locked = ms, held = ms > 0 && held_ms > 0 ? std::max(ms, held_ms) : 2 * ms; }
    double& of(bool layer_locked) { return layer_locked ? locked : held; }
};

/// A time with a part for every row and a part for none, from the reads before, each at half the weight of the next.
class RowTime {
public:
    void saw(int rows, double ms) {
        for (double* s : {&n_, &x_, &y_, &xx_, &xy_}) *s *= 0.5;
        n_ += 1, x_ += rows, y_ += ms, xx_ += (double) rows * rows, xy_ += rows * ms;
    }
    bool known() const { return n_ > 0; }
    /// That of `rows` rows. Reads of about one length do not tell the two parts apart: then all of it goes with the rows.
    double at(int rows) const {
        if (!known()) return 0;
        const double x = x_ / n_, y = y_ / n_, spread = xx_ / n_ - x * x, each = y / x;
        const double slope = spread > 0.01 * x * x ? std::clamp((xy_ / n_ - x * y) / spread, 0., each) : each;
        return y + slope * (rows - x);
    }

private:
    double n_ = 0, x_ = 0, y_ = 0, xx_ = 0, xy_ = 0;
};

/// What a layer of a routed read is expected to need of the link and the pool, from the choices of the reads before: the rows
/// that chose each expert, older reads at half the weight of the next. Before a layer's first read all experts are as likely.
/// And how long the link has nothing to do before those choices, by the rows.
class RoutedChoices {
public:
    void open(int layers, int experts, int used) {
        experts_ = experts, even_ = (double) used / experts;
        chosen_.assign((size_t) layers * experts, 0.f);
        rows_.assign((size_t) layers, 0.);
        free_.assign((size_t) layers, {});
    }

    /// Layer `l` of a read of `rows` rows: `chosen[e]` of them chose expert e. The link was free for `free_ms` before they had.
    void saw(int l, const std::vector<int>& chosen, int rows, double free_ms = 0) {
        float* c = chosen_.data() + (size_t) l * experts_;
        for (int e = 0; e < experts_; ++e) c[e] = 0.5f * c[e] + (float) chosen[(size_t) e];
        rows_[(size_t) l] = 0.5 * rows_[(size_t) l] + rows;
        free_[(size_t) l].saw(rows, free_ms);
    }

    /// The experts that fit into the link's free time before layer `l` of a read of `rows` rows chooses, `copy_ms` each. None before the
    /// layer's first read.
    int ahead(int l, int rows, double copy_ms) const {
        const double ms = free_[(size_t) l].at(rows);
        return ms > 0 && copy_ms > 0 ? (int) std::min<double>(RoutedStage::kAhead, ms / copy_ms) : 0;
    }

    /// The split of layer `l` a read of `rows` rows is expected to get; `off[e]`: expert e is off the card. The `ahead` busiest of them
    /// are on the card by then.
    RoutedSplit expect(int l, const uint8_t* off, int rows, int room, int job_rows, double copy_ms, double job_ms, int ahead = 0) {
        const float* c = chosen_.data() + (size_t) l * experts_;
        const double each = rows / (rows_[(size_t) l] + kEvenRows);
        expected_.assign((size_t) experts_, 0);
        order_.clear();
        double rare = 0;   // experts expected in less than one row: as many of them get one as that adds up to
        for (int e = 0; e < experts_; ++e) {
            if (!off[e]) continue;
            const double n = each * (c[e] + kEvenRows * even_);
            if (n < 1 && (rare += n) < 1) continue;
            if (n < 1) rare -= 1;
            expected_[(size_t) e] = std::max(1, (int) std::lround(n));
            order_.push_back(e);
        }
        std::sort(order_.begin(), order_.end(), [&](int a, int b) { return expected_[(size_t) a] > expected_[(size_t) b]; });
        order_.erase(order_.begin(), order_.begin() + std::min<std::ptrdiff_t>(ahead, (std::ptrdiff_t) order_.size()));
        return routed_split(order_, expected_, room, job_rows, copy_ms, job_ms);
    }

    /// The `n` experts that layer `l` most likely chooses of those `off(e)` names, by the reads before, the likeliest first.
    template <class Off> void likely(int l, const Off& off, int n, std::vector<int32_t>& out) const {
        const float* c = chosen_.data() + (size_t) l * experts_;
        out.clear();
        for (int e = 0; e < experts_; ++e)
            if (off(e)) out.push_back(e);
        const size_t k = std::min(out.size(), (size_t) std::max(n, 0));
        std::partial_sort(out.begin(), out.begin() + (std::ptrdiff_t) k, out.end(), [c](int32_t a, int32_t b) { return c[a] != c[b] ? c[a] > c[b] : a < b; });
        out.resize(k);
    }

private:
    static constexpr double kEvenRows = 64;   // the rows' worth of even choices beside the seen ones: a short read misses most experts
    int experts_ = 0;
    double even_ = 0;
    std::vector<float> chosen_;   // [layer * experts + e]
    std::vector<double> rows_;    // [layer]
    std::vector<RowTime> free_;   // [layer]
    std::vector<int> expected_, order_;
};

/// What the link and the pool are expected to take for a layer, side by side. The rows past kRoutedPoolRows wait for their turn until the
/// card has done its part, so their share of the pool's time comes on top.
inline double routed_layer_ms(const RoutedSplit& s, double copy_ms, double job_ms) {
    const double pool = s.pool_units * job_ms, first = s.pool_rows > kRoutedPoolRows ? pool * kRoutedPoolRows / s.pool_rows : pool;
    return std::max(s.copies * copy_ms, first) + (pool - first);
}

/// What a layer's copies of a pass are expected to take. `off`: its experts off the card now; `staged`: what a layer of the last pass
/// copied in, more where the pass borrowed the card's copies of experts for its buffers (0: no pass yet). `pass_ms`: the link's time an
/// expert in a pass, whose hundreds of copies a layer run back to back; `routed_ms`: in a routed read, whose copies are fewer and run beside
/// the pool's reads of RAM. The shorter counts: a pass that was held up would otherwise keep every later one out.
inline double pass_layer_ms(int off, int staged, double pass_ms, double routed_ms) {
    return std::max(off, staged) * (pass_ms > 0 ? std::min(pass_ms, routed_ms) : routed_ms);
}

/// Whether a routed read is expected to take less than a pass that copies every off-card expert in. All in milliseconds, summed over
/// the layers: `split`, the link and the pool side by side; `card`, the card's work until the choices are back, or its upper bound
/// from a pass (negative: neither yet, then taken as long as the split); `copies`, a pass's copies, which the card's work of a pass
/// can hide behind but not shorten. On a link fast enough that the card's own work outlasts the copies this is never true.
inline bool routed_pays(double split, double card, double copies) { return split + (card < 0 ? split : card) < copies; }

/// Whether a read of `rows` rows is tried as the first routed one although the estimate is against it. Before one there is only a split for even
/// choices, the longest there is, and a pass's time, which holds its copies: short reads would stay passes for good. What the first one
/// measures decides from then on.
inline constexpr int kRoutedTry = 2048;
inline bool routed_first(int rows, bool measured) { return !measured && rows <= kRoutedTry; }

}  // namespace basalt::models::mistral5
