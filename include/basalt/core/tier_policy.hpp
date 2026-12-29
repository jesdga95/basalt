// include/basalt/core/tier_policy.hpp - the admission and placement rules of the expert tiers, free of CUDA so a
// CPU test can drive them with synthetic id streams.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <vector>

namespace basalt::core::policy {

constexpr int kPromoteWindow = 64;              // tokens within which a repeat miss earns a VRAM slot
constexpr uint64_t kPieceBytes = 1ull << 20;    // largest single promotion copy
constexpr int kPeerGapPieces = 3;               // second card exchange pieces per layer: about what one head leaves its bus
constexpr uint64_t kPeerMoveAge = 1280;         // lookups (~32 windows) the second card's victim must be older than the main card's
constexpr int kPromoteUses = 12;                // CPU uses that earn a VRAM slot when the RAM tier caches the file
constexpr int kUseHalfLife = 128;               // tokens after which those counts halve

/// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
    if (++uses < threshold) return false;
    uses = 0;
    return true;
}

/// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    return period > 0 && token / period != (token + n) / period;
}

/// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }

/// Cap lookup counts so an expert that was hot long ago gives way within a few halvings.
constexpr uint16_t kLookCap = 15;

/// One more lookup of an expert, including hits.
inline void count_look(uint16_t& looks) {
    if (looks < kLookCap) ++looks;
}

/// The stamp clock advances once per layer lookup. Give a burst of hits eight windows of extra weight.
inline uint64_t recent_look_span(int n_layers) { return 8ull * n_layers; }

/// A recent hit is worth two extra lookups for replacement only. Zero is an untouched slot.
inline uint16_t look_score(uint16_t looks, uint64_t stamp, uint64_t now, uint64_t recent_span) {
    return stamp && recent_span && now - stamp <= recent_span ? (uint16_t) (looks + 2) : looks;
}

/// Use the latest chunk for as many verification rows as it read. Each prompt row made top_k picks.
inline uint64_t mark_prompt_hits(const std::vector<int>& rows, int top_k, uint64_t now, uint8_t* hits) {
    uint64_t picks = 0;
    for (size_t e = 0; e < rows.size(); ++e) {
        hits[e] = rows[e] > 0;
        if (hits[e]) picks += (uint64_t) rows[e];
    }
    return top_k > 0 ? now + picks / (uint64_t) top_k : now;
}

/// With victims picked by use: whether a slot whose expert has `looks_a` lookups and was last used at `stamp_a` gives way
/// before one with `looks_b` and `stamp_b`. Fewer lookups first; the one used longest ago among equals.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

/// `last` is the token + 1 of the previous miss of an expert (0 = never); true when it falls within `window` tokens.
inline bool repeat_miss(uint64_t last, uint64_t token, int window) {
    return last != 0 && token + 1 - last <= (uint64_t) window;
}

/// How the main card picks the expert that gives way: by use counts (`freq`: the fewest lookups first, with the
/// victim_half_life decay), by last use (`lru`: the stamp), or `auto`: freq on a card of kFreqVramThreshold or more,
/// lru below it.
enum class EvictPolicy { Auto, Freq, Lru };

/// The VRAM from which a card keeps its experts by use counts: the RTX PRO 6000 class. Below it (RTX PRO 4000,
/// RTX 3500 Ada) the last-used stamp is the better victim.
inline constexpr uint64_t kFreqVramThreshold = 48ull << 30;

/// Tokens after which the use counts halve when a freq card's model set no victim_half_life of its own.
inline constexpr int kFreqHalfLife = 256;

/// The lookup-count half-life for a resolved victim policy. The model's value is independent of the policy; only
/// freq supplies the default when the model leaves it at zero.
inline uint64_t evict_half_life(EvictPolicy p, int configured) {
    if (configured > 0) return (uint64_t) configured;
    return p == EvictPolicy::Freq ? (uint64_t) kFreqHalfLife : 0;
}

inline EvictPolicy resolve_evict_policy(EvictPolicy p, uint64_t total_b) {
    if (p != EvictPolicy::Auto) return p;
    return total_b >= kFreqVramThreshold ? EvictPolicy::Freq : EvictPolicy::Lru;
}

inline const char* evict_policy_name(EvictPolicy p) {
    switch (p) {
    case EvictPolicy::Freq: return "freq";
    case EvictPolicy::Lru: return "lru";
    default: return "auto";
    }
}

/// Reads the --expert-evict value; false for anything but auto, freq or lru.
inline bool evict_policy_from_name(const char* text, EvictPolicy& out) {
    if (text == nullptr) return false;
    const std::string_view name(text);
    if (name == "auto") out = EvictPolicy::Auto;
    else if (name == "freq") out = EvictPolicy::Freq;
    else if (name == "lru") out = EvictPolicy::Lru;
    else return false;
    return true;
}

// The data-driven choice between freq and lru (auto once it has measured enough): every window of routed lookups is
// scored by where it was served, the scores of a policy slide over its last windows, and the incumbent gives way only
// to a clear lead. kFreqVramThreshold above is then the cold-start default alone, not the decision.

/// The service of one window of routed lookups, by source: the main card's VRAM, the second card(s), the RAM tier and
/// the pack file. It is the tier's hits_, peer_hits_, ram_hits_ and file_hits_ over the window; every routed lookup is
/// served by exactly one of them, so lookups() is the window's routed expert count. The bytes of the served experts
/// are counted beside the hits: a v8 layer sizes every expert of its own, so bytes weigh a source's share where hits
/// alone would treat a big and a small expert as equal.
struct EvictWindow {
    uint64_t main = 0;   ///< served by the main card's VRAM
    uint64_t peer = 0;   ///< served by a second card
    uint64_t ram = 0;    ///< served from the pinned RAM tier
    uint64_t file = 0;   ///< read from the pack file
    uint64_t peer_bytes = 0, ram_bytes = 0, file_bytes = 0;   ///< bytes of those served experts
    uint64_t lookups() const { return main + peer + ram + file; }
};

/// The fallback fetch cost of each source in units of one second-card fetch: a main card hit costs nothing (the
/// expert sits where the GPU computes it), a peer fetch is one PCIe copy, a RAM read one host read of the same bytes
/// and a file read one SSD read. They apply only to a source no measurement covers yet (EvictCosts): the measured
/// price replaces them as soon as a transfer of that source has been timed.
inline constexpr double kEvictCostPeer = 1.0;
inline constexpr double kEvictCostRam = 2.0;
inline constexpr double kEvictCostFile = 10.0;

/// Placeholder nanoseconds per fallback weight unit until a measurement supplies a scale. A measured source's
/// per-transfer price then scales every fallback term, so measured nanoseconds are never added to an unscaled
/// placeholder. While every source is unmeasured only the weights' ratio matters and this value cancels.
inline constexpr double kFallbackNsPerWeight = 1000.0;

/// One source's measured transfer cost: moving averages of nanoseconds per byte and per transfer over the samples a
/// tier feeds where a transfer's duration already occurs (a file read batch, a peer refill wait, a CPU batch join).
/// Unmeasured until the first sample with bytes and time.
///
/// The newest sample weighs kAlpha; the ring of the last kWindow raw per-byte samples is the window the outlier
/// treatment works on: once kMinSamples are in, a sample's time is winsorized at the upper Tukey fence
/// (q3 + kFence * (q3 - q1)) of that window, so one burst does not drag the average. The fence comes from the
/// measured quantiles, not from a fixed percentage; the ring keeps the samples as measured, so the fence follows
/// the data (a lasting higher rate is accepted after kWindow samples). bytes and ns stay raw.
struct TransferCost {
    static constexpr double kAlpha = 0.125;   ///< weight of the newest sample
    static constexpr int kWindow = 16;         ///< raw samples the outlier fence is computed over
    static constexpr int kMinSamples = 8;      ///< samples before the fence applies (the average alone before)
    static constexpr double kFence = 1.5;      ///< Tukey's fence: cap at q3 + kFence * (q3 - q1)
    uint64_t samples = 0, bytes = 0, ns = 0;
    double ns_per_byte = 0.0, ns_per_transfer = 0.0;
    double ring[kWindow] = {};   ///< the last per-byte samples as measured, the fence's data
    int ring_n = 0, ring_next = 0;

    /// The upper Tukey fence of the ring's per-byte samples; HUGE_VAL until kMinSamples are in.
    double fence() const {
        if (ring_n < kMinSamples) return HUGE_VAL;
        double v[kWindow];
        std::copy(ring, ring + ring_n, v);
        std::sort(v, v + ring_n);
        const auto q = [&](double p) {
            const double x = p * (double) (ring_n - 1);
            const int i = (int) x, j = i + 1 < ring_n ? i + 1 : i;
            return v[i] + (x - (double) i) * (v[j] - v[i]);
        };
        const double q1 = q(0.25), q3 = q(0.75);
        return q3 + kFence * (q3 - q1);
    }
    void add(uint64_t b, uint64_t t) {
        if (b == 0 || t == 0) return;
        ++samples;
        bytes += b;
        ns += t;
        double pb = (double) t / (double) b, pt = (double) t;
        if (const double cap = fence(); pb > cap) {
            pb = cap;
            pt = cap * (double) b;   // the same sample, its time capped with it
        }
        ring[ring_next] = (double) t / (double) b;
        ring_next = (ring_next + 1) % kWindow;
        if (ring_n < kWindow) ++ring_n;
        ns_per_byte = samples == 1 ? pb : ns_per_byte + kAlpha * (pb - ns_per_byte);
        ns_per_transfer = samples == 1 ? pt : ns_per_transfer + kAlpha * (pt - ns_per_transfer);
    }
    bool measured() const { return samples > 0; }
    /// Starts over explicitly, for example after a topology change.
    void reset() { *this = TransferCost{}; }
};

/// The CBO's cost model: what each source's transfers measured, and whether the cards reach each other.
struct EvictCosts {
    TransferCost peer, ram, file;
    /// The main card reaches the second card device to device (CUDA peer access). Without it the
    /// second card's copies cross pinned host memory (PeerExperts queues its expert copies as
    /// H2D/D2H between pinned host memory and the slot), so a peer fetch never costs less than
    /// the RAM path for the same bytes.
    bool peer_p2p = true;

    /// Sets the peer link's topology. A change resets the peer measurements: a copy over the other
    /// path is a different cost. (The tier sets it once at open, from CUDA, before any sample.)
    void set_peer_p2p(bool p2p) {
        if (p2p == peer_p2p) return;
        peer_p2p = p2p;
        peer.reset();
    }

    /// Starts every source's average over when the cost model is explicitly reset. Phase changes normally retain
    /// these averages; the peer link's topology stays as it is.
    void reset() {
        peer.reset();
        ram.reset();
        file.reset();
    }

    /// The common nanosecond scale for fallback weights. A measured transfer is the reference; before one exists
    /// the placeholder is used. The reference only scales fallback terms, while measured sources keep their own
    /// byte and transfer measurements.
    double fallback_ns_per_weight() const {
        if (peer.measured()) return peer.ns_per_transfer / kEvictCostPeer;
        if (ram.measured()) return ram.ns_per_transfer / kEvictCostRam;
        if (file.measured()) return file.ns_per_transfer / kEvictCostFile;
        return kFallbackNsPerWeight;
    }

    /// The fallback price of one hit from a source (nanoseconds).
    static double fallback_per_hit(double weight, double ns_per_weight = kFallbackNsPerWeight) {
        return weight * ns_per_weight;
    }
    double ram_per_hit() const {
        return ram.measured() ? ram.ns_per_transfer : fallback_per_hit(kEvictCostRam, fallback_ns_per_weight());
    }
    double file_per_hit() const {
        return file.measured() ? file.ns_per_transfer : fallback_per_hit(kEvictCostFile, fallback_ns_per_weight());
    }
    double peer_per_hit() const {
        return peer.measured() ? peer.ns_per_transfer : fallback_per_hit(kEvictCostPeer, fallback_ns_per_weight());
    }

    /// The cost of `hits` served lookups of one source: bytes times the measured ns per byte, else hits times the
    /// per-transfer price (measured or fallback).
    static double source_cost(const TransferCost& c, double fallback, uint64_t hits, uint64_t bytes) {
        if (c.measured() && bytes > 0) return (double) bytes * c.ns_per_byte;
        if (c.measured()) return (double) hits * c.ns_per_transfer;
        return (double) hits * fallback;
    }
    double window_cost(const EvictWindow& w) const {
        double peer_cost = source_cost(peer, peer_per_hit(), w.peer, w.peer_bytes);
        if (!peer_p2p) {   // the peer path goes through host memory: it cannot be cheaper than the RAM path
            const double ram_path = source_cost(ram, ram_per_hit(), w.peer, w.peer_bytes);
            if (ram_path > peer_cost) peer_cost = ram_path;
        }
        return peer_cost + source_cost(ram, ram_per_hit(), w.ram, w.ram_bytes) +
               source_cost(file, file_per_hit(), w.file, w.file_bytes);
    }
    double window_cost_per_lookup(const EvictWindow& w) const {
        return w.lookups() == 0 ? 0.0 : window_cost(w) / (double) w.lookups();
    }
};

/// One window's fetch cost, and per routed lookup, with the fallback weights alone (no measurement): the score the
/// policy choice compared before it learned the sources' prices.
inline double evict_cost(const EvictWindow& w) {
    return (double) w.peer * kEvictCostPeer + (double) w.ram * kEvictCostRam + (double) w.file * kEvictCostFile;
}
inline double evict_cost_per_lookup(const EvictWindow& w) {
    return w.lookups() == 0 ? 0.0 : evict_cost(w) / (double) w.lookups();
}
inline double evict_cost(const EvictWindow& w, const EvictCosts& c) { return c.window_cost(w); }
inline double evict_cost_per_lookup(const EvictWindow& w, const EvictCosts& c) { return c.window_cost_per_lookup(w); }

/// The sliding window of one policy's measured scores: the last kEvictSamples windows it ran, each with the window
/// index it ran at. A sample older than kEvictHorizon windows is not compared: the workload may have changed.
inline constexpr int kEvictSamples = 4;
inline constexpr uint64_t kEvictProbeEvery = 16;   ///< windows an incumbent runs before the other policy is probed again
inline constexpr uint64_t kEvictHorizon = 40;      ///< spans two probe rounds, so a probed policy collects kEvictMinSamples

struct EvictStats {
    struct Sample {
        uint64_t at = 0;   ///< window index
        double cost = 0;   ///< fetch cost per routed lookup
    };
    Sample ring[kEvictSamples];
    int n = 0;     ///< samples stored (up to kEvictSamples)
    int next = 0;  ///< where the next sample goes

    void add(uint64_t window, double cost) {
        ring[next] = {window, cost};
        next = (next + 1) % kEvictSamples;
        if (n < kEvictSamples) ++n;
    }
    /// How many samples are newer than kEvictHorizon windows before `window`.
    int fresh(uint64_t window) const {
        int c = 0;
        for (int i = 0; i < n; ++i) c += ring[i].at + kEvictHorizon > window;
        return c;
    }
    /// The mean cost of the fresh samples, or -1 without any.
    double mean(uint64_t window) const {
        double sum = 0;
        int c = 0;
        for (int i = 0; i < n; ++i)
            if (ring[i].at + kEvictHorizon > window) {
                sum += ring[i].cost;
                ++c;
            }
        return c == 0 ? -1.0 : sum / (double) c;
    }
};

/// The lead a challenger needs: with kEvictMinSamples fresh samples on both sides, its mean cost per lookup must be
/// kEvictLead below the incumbent's (relative). Inside the band the incumbent stays: hysteresis, so one noisy window
/// never flips the policy.
inline constexpr int kEvictMinSamples = 2;
inline constexpr double kEvictLead = 0.15;
/// Windows after a switch that are not scored: the cache still holds the old policy's victims.
inline constexpr int kEvictWarmup = 1;
/// Routed expert lookups in one scored window (the tier closes a window when it served this many).
inline constexpr uint64_t kEvictWindowLookups = 32768;
/// The fewest lookups a decode window ended by a phase change may hold to be scored: a thinner sample says nothing
/// stable and is dropped. A placeholder magnitude (a quarter of the cap) until load tests justify another.
inline constexpr uint64_t kEvictMinWindowLookups = kEvictWindowLookups / 4;

/// Rows a begin_token window counts as decode at most. This is an UNPROVEN row heuristic, not a phase signal: the
/// tier gets no phase argument from the model, and the row count is all it knows. It is wrong in both directions - a
/// chunked prompt whose chunk is this narrow counts as decode, and a batched decode of more rows (or a caller that
/// clips the count it passes) as prompt. Both streams are kept apart and reported (decode_seen, prompt_seen);
/// neither misclassification is detected. Placeholder until a model names its phase.
inline constexpr uint64_t kEvictPhaseRows = 64;

/// The two phases' windows: the decode window the policy is scored on, and the prompt window counted apart (a
/// prompt streams every expert and says nothing about which victim policy fits decode).
///
/// Only lookups counted as decode enter the scored window, it closes only on kEvictWindowLookups of them, and a
/// prompt never closes it: the cap is the scored sample, not a counter prompts feed. A decode window a prompt
/// interrupts is ended: scored when it holds kEvictMinWindowLookups, dropped otherwise. The phase split is the
/// unproven kEvictPhaseRows heuristic, so both streams' totals are kept for the report and a wrong split stays
/// visible instead of silently filling the sample.
struct EvictPhaseWindows {
    EvictWindow decode, prompt;
    bool prompt_phase = false;
    uint64_t prompt_lookups = 0;   ///< prompt lookups of closed prompt windows (the open one is added)
    uint64_t decode_lookups = 0;   ///< decode lookups of scored windows (the open one is added)
    uint64_t dropped = 0;          ///< decode lookups of windows dropped at a phase change

    /// Starts a window of `n_tokens` rows. A prompt beginning ends the open decode window: `ended` gets it and true
    /// is returned when it holds kEvictMinWindowLookups, else it is dropped. The previous prompt window's lookups
    /// add to the report.
    bool begin(uint64_t n_tokens, EvictWindow& ended) {
        prompt_lookups += prompt.lookups();
        prompt = {};
        const bool next = n_tokens > kEvictPhaseRows;
        bool took = false;
        if (!prompt_phase && next) took = take_partial(ended);   // a decode window does not span a prompt
        prompt_phase = next;
        return took;
    }
    /// The window the current phase counts into.
    EvictWindow& active() { return prompt_phase ? prompt : decode; }
    /// Every prompt lookup so far, the open window's included.
    uint64_t prompt_seen() const { return prompt_lookups + prompt.lookups(); }
    /// Every lookup counted as decode so far, scored or dropped.
    uint64_t decode_seen() const { return decode_lookups + dropped + decode.lookups(); }
    /// Takes the decode window when it reached kEvictWindowLookups: true and `out` filled then.
    bool take_full(EvictWindow& out) {
        if (decode.lookups() < kEvictWindowLookups) return false;
        out = decode;
        decode = {};
        decode_lookups += out.lookups();
        return true;
    }
    /// Ends the open decode window early (a phase change): returns it when it holds kEvictMinWindowLookups, else
    /// drops it as too thin to compare.
    bool take_partial(EvictWindow& out) {
        if (decode.lookups() < kEvictMinWindowLookups) {
            drop_partial();
            return false;
        }
        out = decode;
        decode = {};
        decode_lookups += out.lookups();
        return true;
    }
    /// Discards a partial decode window, counting its lookups as dropped.
    void drop_partial() {
        dropped += decode.lookups();
        decode = {};
    }
};

/// Whether `challenger` clearly beats `incumbent` at `window`: both have kEvictMinSamples fresh samples and the
/// challenger's mean is kEvictLead (relative) below the incumbent's.
inline bool evict_clearly_better(const EvictStats& challenger, const EvictStats& incumbent, uint64_t window) {
    if (challenger.fresh(window) < kEvictMinSamples || incumbent.fresh(window) < kEvictMinSamples) return false;
    const double have = incumbent.mean(window), want = challenger.mean(window);
    return want < have * (1.0 - kEvictLead);
}

/// Chooses the main card's victim policy from measured windows instead of a fixed rule.
///
/// Every finished window is scored (evict_cost_per_lookup) by the policy that ran it and kept in that policy's
/// sliding ring (EvictStats). The incumbent keeps the card unless the other policy clearly leads (kEvictLead on
/// fresh samples). When the other policy has no fresh sample it is probed: kEvictWarmup discarded windows, then one
/// scored window; it becomes the incumbent only if it clearly leads, else the incumbent returns. So a changed
/// workload can win the other policy back, at the named price of the probe (kEvictWarmup + 1 of every
/// kEvictProbeEvery windows). Until both policies have enough data the cold-start policy (resolve_evict_policy's
/// 48 GiB split) runs unchanged.
class EvictChooser {
public:
    explicit EvictChooser(EvictPolicy cold_start)
        : cold_(cold_start), incumbent_(cold_start), running_(cold_start) {}

    /// Folds one finished window, served by current(), and returns the policy of the next window.
    /// The fallback weights alone score it (no measured source price yet).
    EvictPolicy observe(const EvictWindow& w) { return observe(w, EvictCosts{}); }
    /// The same with the measured price of each source: the window is scored by EvictCosts::window_cost.
    EvictPolicy observe(const EvictWindow& w, const EvictCosts& costs) {
        if (w.lookups() == 0) return running_;   // nothing served: no evidence
        const uint64_t now = window_++;
        if (mode_ == Mode::Warmup || mode_ == Mode::ProbeWarmup) {
            if (--left_ <= 0) mode_ = mode_ == Mode::Warmup ? Mode::Run : Mode::Probe;
            return running_;
        }
        stats_[index(running_)].add(now, evict_cost_per_lookup(w, costs));
        if (mode_ == Mode::Probe) {
            last_probe_ = now;
            probed_ = true;
            if (evict_clearly_better(stats_[index(other())], stats_[index(incumbent_)], now)) {
                incumbent_ = other();
                ++switches_;
                mode_ = Mode::Run;   // the probe ran this policy warm: it stays
            } else {
                running_ = incumbent_;
                mode_ = Mode::Warmup;   // the probe took the incumbent's slots: its first window is cold
                left_ = kEvictWarmup;
            }
            return running_;
        }
        // the incumbent ran this window (Mode::Run)
        if (evict_clearly_better(stats_[index(other())], stats_[index(incumbent_)], now)) {
            incumbent_ = other();
            ++switches_;
            running_ = incumbent_;
            mode_ = Mode::Warmup;
            left_ = kEvictWarmup;
            last_probe_ = now;
            probed_ = true;
            return running_;
        }
        if (stats_[index(incumbent_)].fresh(now) >= kEvictMinSamples &&
            (!probed_ || now - last_probe_ >= kEvictProbeEvery)) {   // the other's sample would be stale: probe it
            running_ = other();
            mode_ = Mode::ProbeWarmup;
            left_ = kEvictWarmup;
        }
        return running_;
    }

    EvictPolicy current() const { return running_; }     ///< the policy the next window runs
    EvictPolicy incumbent() const { return incumbent_; } ///< the policy the comparison believes in
    EvictPolicy cold_start() const { return cold_; }
    const EvictStats& stats(EvictPolicy p) const { return stats_[index(p)]; }
    uint64_t windows() const { return window_; }
    uint64_t switches() const { return switches_; }   ///< incumbent changes, not phase alignments
    /// Discards every sample scored under the old costs and returns to the cold-start state.
    void reset() { *this = EvictChooser(cold_); }
    /// Starts a phase with the policy that is actually running, retaining learned samples and the window clock.
    /// Only aligning a different policy restarts the current warmup or probe; reset() still clears everything.
    void reset(EvictPolicy policy) {
        cold_ = policy;
        if (incumbent_ == policy && running_ == policy) return;
        incumbent_ = running_ = policy;
        mode_ = Mode::Run;
        left_ = 0;
    }

private:
    enum class Mode { Run, Warmup, Probe, ProbeWarmup };
    static int index(EvictPolicy p) { return p == EvictPolicy::Freq ? 0 : 1; }
    EvictPolicy other() const { return incumbent_ == EvictPolicy::Freq ? EvictPolicy::Lru : EvictPolicy::Freq; }

    EvictPolicy cold_, incumbent_, running_;
    EvictStats stats_[2];   ///< [Freq, Lru]
    Mode mode_ = Mode::Run;
    int left_ = 0;            ///< windows left in the warmup or probe
    uint64_t window_ = 0;     ///< windows observed (scored or discarded)
    uint64_t switches_ = 0;   ///< incumbent changes since the last full reset
    uint64_t last_probe_ = 0;
    bool probed_ = false;
};

/// Which CPU lookup the SSD share counts: one whose blob has no RAM place (the CPU reads it from the mapped file), or whose
/// RAM place a file read is filling for this very lookup (`reading`). A lookup served from a place that an earlier lookup
/// already filled is a RAM lookup: that read was counted by the lookup that started it. The SSD lookups are a subset of
/// the CPU's, so VRAM, second card, bus copy and CPU still add up to the routed lookups.
inline bool file_lookup(bool in_ram_place, bool reading) { return !in_ram_place || reading; }

/// How many experts of every layer each place holds.
struct Homes {
    int main = 0;   ///< on the main card and nowhere else; 0 when its slots are only copies of the RAM tier
    int peer = 0;   ///< on the second card and nowhere else
    int ram = 0;    ///< pinned in RAM
    int file = 0;   ///< read from the pack
};

/// RAM shares the card's lookup history when enabled. A file cache on its own uses the CPU use boundary.
inline int look_half_life(int victim_half_life, const Homes& homes, bool frozen) {
    if (victim_half_life > 0) return victim_half_life;
    return homes.file > 0 && homes.ram > 0 && !frozen ? kUseHalfLife : 0;
}

/// `main_slots`: what the main card can hold through a prompt at the full context; `peer_slots`: the room on the second
/// card (0 without one); `ram_slots`: the room in RAM above the floor right now; `ram_cap`: the places per layer the
/// machine has for the tier whatever else is running (its total RAM less the engine's own buffers and the floor, not
/// limited to one layer's experts), or -1 when the tier's size was given and `ram_slots` is all there is.
/// The main card keeps its homes unless copies-only fits twice over: `ram_cap` takes what the second card does not and as
/// many places again as the main card would have homed (copies-only decodes slower than homes, so it is picked only where
/// RAM leaves no doubt), and `ram_slots` takes everything the tier would then hold (`left`). `ram_cap` alone cannot decide
/// it: it counts the whole machine, so on a desktop whose other programs hold RAM it says roomy while the RAM free now
/// is short, and the missing places would go to the SSD where homes, which leave their experts off the RAM tier, keep
/// every expert in RAM. The page cache never moves the choice: the free RAM read counts clean cache as free.
/// What RAM cannot take stays in the file, so a shortfall of N places puts N experts there.
Homes plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap);

/// Host RAM room a tier covering `n_layers` of the model's `total_layers` MoE layers counts toward `plan_homes`'s
/// `ram_cap` (the whole machine's expert RAM room shared proportionally by layer count). When this tier owns every
/// layer (`total_layers <= n_layers`, including `total_layers == 0`), returns `whole_room` unchanged.
inline uint64_t split_ram_share(uint64_t whole_room, int n_layers, int total_layers) {
    if (n_layers <= 0 || total_layers <= n_layers) return whole_room;
    const uint64_t n = (uint64_t) n_layers, t = (uint64_t) total_layers;
    return (whole_room / t) * n + (whole_room % t) * n / t;
}

/// How the tier refills experts from the file. Beside a given budget they go through the file cache when `room`, the RAM
/// left for it, holds all the `spilled` bytes: a cache that keeps evicting them is slower than reading around it. An
/// automatic tier of several cards may use all the RAM above the reserve, so its refills keep the cache out of that.
inline platform::FileCache refill_cache(bool ram_given, bool several_cards, uint64_t spilled, uint64_t room) {
    if (ram_given && spilled <= room) return platform::FileCache::Use;
    return several_cards && !ram_given ? platform::FileCache::Bypass : platform::FileCache::BypassOnLinux;
}

/// Demand of one split stage when dividing a shared host RAM pool across stages: `demand_bytes` is the bytes the stage
/// needs for its off-GPU experts (0 when all experts fit on its GPU), and `one_each_ram` is one RAM place per layer.
struct SplitRamStage {
    uint64_t demand_bytes = 0;
    uint64_t one_each_ram = 0;
};

/// Overflow-safe pure integer floor(total * part / whole), always <= total.
uint64_t scale_share(uint64_t total, uint64_t part, uint64_t whole);

/// Splits `total_ram_bytes` across split stages in proportion to each stage's `demand_bytes`, preserving a 1-slot cache
/// floor (`2 * one_each_ram`: 1 resident slot plus 1 swap spare) for every active stage whenever the floors fit.
/// Guarantees `0 <= out[i] <= stages[i].demand_bytes`, exact `demand_bytes` when their sum fits, and
/// `sum(out) == min(total_ram_bytes, sum(demand_bytes))`.
std::vector<uint64_t> split_ram_budgets(const std::vector<SplitRamStage>& stages, uint64_t total_ram_bytes);

/// `cap_places` for a v8 per-expert tier whose whole RAM footprint is `compact_ram_total` and whose `main_homes`
/// tiered main-card homes occupy `main_homes_bytes` of VRAM (for `min(main_homes, n_expert - min(peer_slots, n_expert))`
/// homes). Comparing excess RAM (`slice_room - compact_ram_total`) against `main_homes_bytes` rather than
/// `one_each_ram` keeps `plan_homes`'s `ram_cap >= left + homed` bar in the same byte units as tiered `main_homes`, so
/// higher tiered slot counts never flip a roomy discrete-GPU host out of copies-only mode.
uint64_t v8_cap_places(int n_expert, int main_homes, int peer_slots, uint64_t slice_room,
                       uint64_t compact_ram_total, uint64_t one_each_ram, uint64_t main_homes_bytes);

/// Free host RAM left for the RAM expert tier on a unified-memory GPU (where GPU VRAM and host RAM share one physical
/// pool), after subtracting the main card's planned expert homes (`homes_bytes`) and their full-context prompt reserve.
inline uint64_t unified_ram_available_bytes(uint64_t host_avail, uint64_t homes_bytes, uint64_t gpu_reserve) {
    const uint64_t commit = homes_bytes <= UINT64_MAX - gpu_reserve ? homes_bytes + gpu_reserve : UINT64_MAX;
    return host_avail > commit ? host_avail - commit : 0;
}

inline uint64_t unified_ram_available(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t gpu_reserve) {
    const uint64_t homes = main_homes > 0 ? (uint64_t) main_homes * one_each_gpu : 0;
    return unified_ram_available_bytes(host_avail, homes, gpu_reserve);
}

/// Minimum `unified_ram_available_bytes(...)` needed so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve`.
inline uint64_t unified_ram_need_avail(uint64_t tier_reserve, uint64_t one_each_ram, int want_ram) {
    if (want_ram <= 0 || one_each_ram == 0) return tier_reserve;
    const uint64_t need_room = (uint64_t) (want_ram + 1) * one_each_ram;
    const uint64_t need_above = need_room + (need_room + 35) / 36;
    return tier_reserve <= UINT64_MAX - need_above ? tier_reserve + need_above : UINT64_MAX;
}

/// Target pinned RAM slots per layer to carve from `main_homes` on a unified-memory GPU when experts spill to the
/// file (`main_homes + peer_slots < n_expert`). Keeping a small pinned RAM cache lets the async file reader and VRAM
/// promotion stay active instead of leaving cold domain experts permanently unpromotable on synchronous mmap faults.
int unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k);

/// Main-card home slots to yield on a unified-memory GPU so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve` in `host_avail`. Never shrinks
/// `main_homes` below `min_main`.
int unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
                        uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main);

/// Main-card home slots to yield on a unified-memory GPU when `homes` slots occupy `homes_bytes_fn(homes)` bytes of
/// VRAM (non-uniform tiered v8 layouts), so `want_ram` pinned RAM slots fit above `tier_reserve`. Never shrinks
/// `main_homes` below `min_main`.
template <class HomesBytesFn>
inline int unified_carve_homes_by_bytes(uint64_t host_avail, int main_homes, HomesBytesFn&& homes_bytes_fn,
                                        uint64_t one_each_ram, uint64_t gpu_reserve, uint64_t tier_reserve,
                                        int want_ram, int min_main) {
    if (want_ram <= 0 || main_homes <= min_main || one_each_ram == 0) return 0;
    const uint64_t need_avail = unified_ram_need_avail(tier_reserve, one_each_ram, want_ram);
    int h = main_homes;
    while (h > min_main && unified_ram_available_bytes(host_avail, homes_bytes_fn(h), gpu_reserve) < need_avail) --h;
    return main_homes - h;
}

/// Target fraction of top GPU-resident ranks assigned to a peer card by memory bandwidth for layers with uniform
/// per-expert blob sizes. Returns 0 when per-expert blob sizes vary (preserving prefix Hall-condition slot sizing and
/// compact peer packing), bandwidth is unknown, or the peer is under 40% of the main card's bandwidth (preserving
/// main-first banded placement for much slower peers).
inline double peer_stripe_share(double main_gbps, double peer_gbps, bool uniform_blobs = true) {
    if (!uniform_blobs || main_gbps <= 0.0 || peer_gbps <= 0.0) return 0.0;
    if (peer_gbps < 0.4 * main_gbps) return 0.0;
    return peer_gbps / (main_gbps + peer_gbps);
}

constexpr double kPeerBwPenaltyScale = 400.0;   // LRU age handicap (lookups) per unit of (main_bw / peer_bw - 1) slowdown
constexpr double kPeerLoadBiasScale = 320.0;    // max LRU age shift (lookups) from per-layer load skew
constexpr double kPeerMainLoadFrac = 0.20;      // main-card non-routed work share of window GPU routed hits

/// Whether a promotion into the second card is preferred over the main card, combining LRU victim age
/// with memory-bandwidth ratio and per-layer EMA load balance for uniform-blob layers (falling back to
/// the legacy age margin when per-expert blob sizes vary or bandwidth is unknown).
inline bool prefer_peer_promotion(uint64_t peer_stamp, uint64_t main_stamp, bool has_main,
                                  double main_gbps, double peer_gbps, float ema_main, float ema_peer,
                                  bool uniform_blobs = true) {
    if (!has_main) return true;
    if (!uniform_blobs || main_gbps <= 0.0 || peer_gbps <= 0.0) return peer_stamp + kPeerMoveAge < main_stamp;
    const double ratio = std::clamp(peer_gbps / main_gbps, 0.1, 4.0);
    const int64_t base_pen = ratio < 1.0 ? (int64_t) ((1.0 / ratio - 1.0) * kPeerBwPenaltyScale) : 0;
    const double tot = (double) ema_main + (double) ema_peer;
    const double lm = (double) ema_main + std::max(1.0, tot * kPeerMainLoadFrac);
    const double lp = (double) ema_peer / ratio;
    const double imb = (lm - lp) / std::max(1.0, lm + lp);
    const int64_t load_bias = (int64_t) std::llround(imb * kPeerLoadBiasScale);
    const int64_t age_diff = peer_stamp <= main_stamp
                                 ? (int64_t) std::min<uint64_t>(main_stamp - peer_stamp, 1ull << 60)
                                 : -(int64_t) std::min<uint64_t>(peer_stamp - main_stamp, 1ull << 60);
    return age_diff + load_bias > base_pen;
}

constexpr double kPeerMainLoadOffset = 1.5;     // minimum main-card expert-equivalent offset for shared-expert / dense work
constexpr double kPeerRebalanceThreshold = 2.0; // minimum normalized load skew (experts) that triggers one background swap
constexpr double kPeerRebalanceFrac = 0.20;     // proportional skew hysteresis across wide decode windows

/// Per-layer active background rebalance direction: +1 moves one hot main-card copy onto the peer in the background
/// (zero CPU misses) when the main card is overloaded, 0 holds. Peer-to-main relief stays on natural promotions via
/// prefer_peer_promotion() so hot peer experts are never evicted to RAM to force a CPU miss.
inline int peer_rebalance_dir(double main_gbps, double peer_gbps, float ema_main, float ema_peer) {
    if (main_gbps <= 0.0 || peer_gbps <= 0.0) return 0;
    const double ratio = std::clamp(peer_gbps / main_gbps, 0.1, 4.0);
    const double tot = (double) ema_main + (double) ema_peer;
    const double lm = (double) ema_main + std::max(kPeerMainLoadOffset, tot * kPeerMainLoadFrac);
    const double lp = (double) ema_peer / ratio;
    const double thr = std::max(kPeerRebalanceThreshold, tot * kPeerRebalanceFrac);
    if (lm - lp > thr) return 1;
    return 0;
}

/// Where the expert at routing rank `r` lives: the main card's homes first, then the head of the RAM tier when the
/// main card's slots copy it (`copies` slots), the second card's homes, the rest of the RAM tier, the file.
/// With `peer_share > 0`, the top `main_n + h.peer` ranks interleave across main and peer in proportion to `peer_share`.
enum class Place { Main, Peer, Ram, File };
inline Place place_of_rank(const Homes& h, int copies, int r, double peer_share = 0.0) {
    if (peer_share > 0.0 && h.peer > 0) {
        const int main_n = h.main > 0 ? h.main : (copies < h.ram ? copies : h.ram);
        const int gpu_n = main_n + h.peer;
        if (r >= 0 && r < gpu_n) {
            const double p = std::clamp(peer_share, 0.0, 1.0);
            auto peer_upto = [&](int k) {
                if (k <= 0) return 0;
                const int want = (int) std::floor((double) k * p + 0.5);
                const int lo = k > main_n ? k - main_n : 0;
                return want < lo ? lo : want > h.peer ? h.peer : want;
            };
            if (peer_upto(r + 1) > peer_upto(r)) return Place::Peer;
            return h.main > 0 ? Place::Main : Place::Ram;
        }
        return r < h.main + h.peer + h.ram ? Place::Ram : Place::File;
    }
    if (r < h.main) return Place::Main;
    const int lead = h.main > 0 ? 0 : copies < h.ram ? copies : h.ram;
    if (r - h.main < lead) return Place::Ram;
    if (r - h.main - lead < h.peer) return Place::Peer;
    return r < h.main + h.peer + h.ram ? Place::Ram : Place::File;
}

/// Distinct expert sizes found among both the start's main-card homes and its RAM experts of a per-expert layer
/// (ordered by first appearance in RAM), following `place_of_rank(h, 0, r)` so peer-card homes are skipped.
template <class SizeAtRank>
inline std::vector<uint64_t> swap_sizes_of_ranks(const Homes& h, int n_expert, SizeAtRank size_at_rank) {
    std::vector<uint64_t> homes, both;
    if (h.main <= 0 || h.ram <= 0) return both;
    for (int r = 0; r < n_expert; ++r)
        if (place_of_rank(h, 0, r) == Place::Main) homes.push_back(size_at_rank(r));
    for (int r = 0; r < n_expert; ++r) {
        if (place_of_rank(h, 0, r) != Place::Ram) continue;
        const uint64_t b = size_at_rank(r);
        if (std::find(homes.begin(), homes.end(), b) != homes.end() &&
            std::find(both.begin(), both.end(), b) == both.end())
            both.push_back(b);
    }
    return both;
}

/// Several second cards: card c holds the second-card homes of layers [lo[c], hi[c]) and of no other layer, so each layer
/// still has exactly one second card. Blocks are contiguous and differ by at most one layer, the larger ones first.
struct PeerBlocks {
    std::vector<int> lo, hi;
};
inline PeerBlocks split_layers(int n_layers, int n_cards) {
    PeerBlocks b;
    const int each = n_layers / n_cards, extra = n_layers % n_cards;
    for (int c = 0, at = 0; c < n_cards; ++c) {
        b.lo.push_back(at);
        at += each + (c < extra ? 1 : 0);
        b.hi.push_back(at);
    }
    return b;
}
inline int owner_of(const PeerBlocks& b, int layer) {
    for (size_t c = 0; c < b.lo.size(); ++c)
        if (layer >= b.lo[c] && layer < b.hi[c]) return (int) c;
    return -1;
}
/// The second-card homes every layer gets: the fewest any card holds for its own block. `block_bytes[c]`: one slot in
/// every layer of card c's block (256-rounded blobs, the per-layer term of the tier's `one_each`); `reserve`: what each
/// card leaves free. One card with every layer is the single second card's count.
inline int uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes, uint64_t reserve,
                              int n_expert) {
    uint64_t slots = (uint64_t) n_expert;
    for (size_t c = 0; c < room.size(); ++c)
        slots = std::min<uint64_t>(slots, room[c] > reserve && block_bytes[c] > 0 ? (room[c] - reserve) / block_bytes[c] : 0);
    return (int) slots;
}
/// Blocks sized to each card's room: the contiguous split, in card order and with every card holding at least one layer,
/// that gives every layer the most second-card homes `homes` such that each card's block fits:
/// homes * (one slot in every layer of the block) <= room - reserve. `layer_bytes[l]`: one slot of layer l (256-rounded,
/// as the tier's one_each). `homes` 0 (blocks by count, for the record) when even one home per layer does not fit or there
/// are more cards than layers. Feasibility only falls as homes rise, so a binary search finds the best count; each count
/// is checked exactly over every contiguous split (reach[c][i]: the first c cards can hold the first i layers). Filling
/// each card as far as it goes is NOT enough when the cards' rooms differ: a big early block can starve a small card.
/// Reserves are in bytes. Missing entries use zero and extra entries are ignored.
PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
                          const std::vector<uint64_t>& reserves, int n_expert, int& homes);
PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve,
                          int n_expert, int& homes);

/// A second-card slot in its own card's numbering: the card's first layer starts at 0. The tier's global slot of
/// (layer, n) is layer * homes_peer + n.
inline int32_t local_slot(const PeerBlocks& b, int homes_peer, int layer, int n) {
    return (int32_t) ((layer - b.lo[(size_t) owner_of(b, layer)]) * homes_peer + n);
}

/// Split homes: every second card holds a share of every layer's second-card homes, instead of a block of layers. The
/// layer's peer rank n (0 <= n < total) goes to card `card[n]` as that card's `at[n]`-th slot of the layer, the same in every
/// layer; card c numbers its own slots from 0, layer by layer, `per[c]` to a layer.
struct PeerSplit {
    std::vector<int> per;        ///< [card] its slots in each layer
    std::vector<uint8_t> card;   ///< [n] the card holding peer rank n of a layer
    std::vector<int> at;         ///< [n] which of that card's slots in the layer it takes
    bool on() const { return !card.empty(); }
    int total() const { return (int) card.size(); }
    int32_t local(int layer, int n) const { return (int32_t) ((int64_t) layer * per[card[(size_t) n]] + at[(size_t) n]); }
};

/// What each card holds of every layer when the block deal gave card c `homes` slots in each layer of its block
/// (`block_unit[c]`: the bytes of one slot in each of those layers) and `all_unit` is the bytes of one slot in every layer:
/// the most slots a layer that fit in those bytes, so no card holds more than the block deal gave it.
inline std::vector<int> split_counts(int homes, const std::vector<uint64_t>& block_unit, uint64_t all_unit) {
    std::vector<int> per(block_unit.size(), 0);
    if (homes <= 0 || all_unit == 0) return per;
    for (size_t c = 0; c < per.size(); ++c) per[c] = (int) std::min<uint64_t>((uint64_t) homes, (uint64_t) homes * block_unit[c] / all_unit);
    return per;
}

/// The hottest peer ranks go round the cards by smooth weighted round robin: each rank to the card with the most credit
/// among those with slots left, so a card's share of the hot ranks follows its weight and each card ends with exactly
/// `per[c]`. `weight[c]` <= 0 or a missing weight counts as `per[c]` (the cards' slot shares). Deterministic: the same
/// counts and weights give the same split, ties to the lower card.
PeerSplit split_homes(const std::vector<int>& per, const std::vector<double>& weight = {});

/// The split of only the first `homes` peer ranks of a layer, when the plan keeps fewer second-card homes than were dealt;
/// each card keeps the slots of those ranks (the empty split when none).
inline PeerSplit split_trim(const PeerSplit& s, int homes) {
    PeerSplit t;
    t.per.assign(s.per.size(), 0);
    for (int n = 0; n < homes && n < s.total(); ++n) {
        t.card.push_back(s.card[(size_t) n]);
        t.at.push_back(s.at[(size_t) n]);
        ++t.per[s.card[(size_t) n]];
    }
    return t;
}

/// Exact uniform peer homes per layer when each peer slot is sized to its assigned expert's 256-byte-aligned blob
/// (`ranked_bytes[layer][rank_offset[layer] + s]`). Each peer card `c` owns `[blocks.lo[c], blocks.hi[c])` and must fit
/// all `h` slots across its block plus `read_past` within `room[c] - reserve[c]`. Caps at `n_expert - rank_offset[l]`.
int compact_peer_slots(const PeerBlocks& blocks, const std::vector<std::vector<uint64_t>>& ranked_bytes,
                       const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                       const std::vector<uint64_t>& reserve, int n_expert, uint64_t read_past = 64);

/// Slots per layer in proportion to `weights` (one per layer), `per_layer` a layer on average: the same total as every layer
/// holding `per_layer`, each layer within [lo, hi]. Shares are rounded down, then the slots left go one at a time to the
/// layers furthest below their exact share (the lower layer first on a tie), so the same weights always give the same
/// layout. When the bounds cannot hold the total, it holds as much of it as they allow.
std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi);

/// Misses of a layer go half to the CPU (rounded up) and the rest to the bus; the file-backed ones can only go to the
/// CPU. Returns how many of the `pinned` misses the bus fetches, given `file` file-backed misses.
inline int bus_count(int pinned, int file) {
    const int m = pinned + file;
    const int cpu = (m + 1) / 2 > file ? (m + 1) / 2 : file;
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// Scratch slots on a second card for the misses its own link fetches: the most a layer sends it.
constexpr int kPeerFetchSlots = 8;

/// Splits `bus` PCIe-fetched misses between the main card's link (`link0`) and the peer card's link (`link1`),
/// weighted by their measured PCIe link rates. On symmetric links (`link0 == link1`), equals `bus / 2` for `bus >= 2`;
/// on asymmetric links (e.g., PCIe 5.0 x16 + PCIe 4.0 x4), keeps proportionally more misses on the faster link so the
/// slower link never becomes the straggler for the adaptive bus controller.
inline int adaptive_peer_bus_count(int bus, double link0 = 1.0, double link1 = 1.0) {
    if (bus < 2) return 0;
    if (link0 <= 0.0 || link1 <= 0.0) return bus / 2;
    const double share = link1 / (link0 + link1);
    const int n = (int) std::floor((double) bus * share + 1e-9);
    return std::clamp(n, 0, bus - 1);
}

/// Of the bus's misses (bus_count), how many a second card fetches over its own link and computes, the main card's link
/// taking the rest. Splits evenly across both links whenever the bus takes at least two misses (including odd miss counts
/// in speculative/batched windows where one link carrying 3+ blobs would bottleneck behind the CPU).
inline int peer_bus_count(int pinned, int file) { return adaptive_peer_bus_count(bus_count(pinned, file)); }

/// The bus's share of the misses an adaptive split hands to the PCIe bus instead of the CPU experts, per card and
/// decode-window regime (bus_regime): it starts at the even split, where adaptive_bus_count is bus_count, and walks
/// by kBusShareStep toward whatever the machine's bus and CPU finish first.
constexpr float kBusShareInit = 0.50f;
constexpr float kBusShareMin = 0.15f;
constexpr float kBusShareMax = 0.95f;
constexpr float kBusShareStep = 0.005f;
constexpr float kBusShareFastStep = 0.025f;
constexpr uint32_t kBusShareFastObs = 24;   // first N paired CPU+bus observations per regime
constexpr int kBusSmallMaxTokens = 2;   // a window of at most this many tokens is the small regime
constexpr int kBusRegimes = 2;

/// The regime a window of `n_tokens` decodes in: 0 the short windows, 1 the longer ones; their bus fetches and CPU
/// experts overlap differently, so each keeps its own share.
inline int bus_regime(int n_tokens) { return n_tokens <= kBusSmallMaxTokens ? 0 : 1; }

/// Like bus_count, at `share` instead of the even split: of `pinned + file` misses, `share` of them (rounded down)
/// would go to the bus, keeping at least 1 probe fetch whenever `pinned > 0` and `m >= 2` so small-K single-token
/// windows (e.g. K=6 at kBusShareMin=0.15) still observe fetch_ev_ and can recover from the floor; the CPU keeps every
/// file-backed miss and the bus never takes more than `pinned`. At share == kBusShareInit this is exactly bus_count.
inline int adaptive_bus_count(int pinned, int file, float share) {
    const float s = std::clamp(share, kBusShareMin, kBusShareMax);
    const int m = pinned + file;
    // A measured share above the even split means PCIe has proven faster than the CPU, so round to the nearest miss
    // instead of flooring: a single pinned miss (m == 1) then goes over the bus instead of blocking the CPU. At or
    // below the even split the floor keeps adaptive_bus_count(pinned, file, kBusShareInit) == bus_count(pinned, file).
    int want_bus = s > 0.55f ? (int) ((float) m * s + 0.5f) : (int) ((float) m * s);
    if (want_bus == 0 && pinned > 0 && m >= 2) want_bus = 1;
    const int cpu = std::max(file, m - want_bus);
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

struct BusSplit {
    int copies;
    bool observe;
};

/// The pool keeps the experts it warmed. Split the remaining cold reads, rounding to the nearest copy on a probe.
/// If the admission rule prevents that split, an early bus finish does not say to increase the share.
inline BusSplit cold_bus_split(int copyable, int cpu_only, float share, bool probe) {
    const int n = copyable + cpu_only;
    const int want = (int) (n * share + (probe || share > 0.55f ? 0.5f : 0.0f));
    const bool observe = probe && want > 0 && want <= copyable && n >= 2;
    const int copies = observe && want == n ? n - 1 : std::min(copyable, want);
    return {copies, observe};
}

/// One fetch observation (the CPU share joined, the bus not awaited): the share shrinks when the bus was still busy,
/// grows when it was idle, and always stays in [kBusShareMin, kBusShareMax]. The first kBusShareFastObs observations of
/// a regime ramp by kBusShareFastStep so a short cold probe reaches the measured split quickly.
inline float update_bus_share(float share, bool bus_busy, uint32_t obs = kBusShareFastObs) {
    const float step = obs < kBusShareFastObs ? kBusShareFastStep : kBusShareStep;
    const float next = share + (bus_busy ? -step : step);
    return next < kBusShareMin ? kBusShareMin : next > kBusShareMax ? kBusShareMax : next;
}

/// The second card's share is queued before its plan, so its grouped kernels run this many groups side by side and stride
/// over the rest: `2 * n_tok + 1` for slower or banded peers (`peer_share <= 0`), scaling up to `min(24, 8 * n_tok)`
/// when bandwidth-proportional striping routes a substantial share of each window to the peer.
inline int64_t peer_groups(int n_tok, double peer_share = 0.0) {
    const int64_t t = n_tok > 1 ? (int64_t) n_tok : 1;
    const int64_t legacy = 2 * (int64_t) n_tok + 1;
    if (peer_share <= 0.0) return legacy;
    const int64_t scaled = (int64_t) std::ceil((double) t * 16.0 * std::clamp(peer_share, 0.0, 1.0));
    return std::min<int64_t>(24, std::max(legacy, scaled));
}

/// Copies of at most kPieceBytes needed for `bytes`.
inline int pieces(uint64_t bytes) { return (int) ((bytes + kPieceBytes - 1) / kPieceBytes); }

/// Slots per layer that fit in `free_bytes` with `keep` left free; at most `most`.
inline int64_t slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
    if (free_bytes <= keep || one_each == 0 || most <= 0) return 0;
    const uint64_t n = (free_bytes - keep) / one_each;
    return n < (uint64_t) most ? (int64_t) n : most;
}

/// Even with all copies lent, each expert needs either a home across the layers or its staging space.
/// This lower bound ignores the work buffers and KV, so a false result rules out even the narrowest prompt.
inline bool staging_possible(uint64_t free_bytes, uint64_t one_each, uint64_t per_off, int64_t experts) {
    return experts <= 0 || std::min(one_each, per_off) <= free_bytes / (uint64_t) experts;
}

/// Homes per layer that fit in `free_bytes` with `keep` left free and `per_off` more for each of the `most` experts a layer
/// leaves off the card (a prompt's staging of it): h one_each + (most - h) per_off + keep <= free_bytes. A home that
/// takes no more than the staging it spares fits none, as with no room.
inline int64_t homes_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, uint64_t per_off, int64_t most) {
    if (most <= 0 || (per_off > 0 && per_off >= one_each)) return 0;
    return slots_beside(free_bytes, keep + (uint64_t) most * per_off, one_each - per_off, most);
}

/// Extra slots per layer beside `per_layer` open ones: what `free_bytes` holds above the tier's own room (`room`) and the
/// reserve (`floor`), within the expert count and the slot cap (`cap` < 0: none).
inline int64_t grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int64_t cap) {
    const int64_t limit = cap >= 0 && cap < n_expert ? cap : n_expert;
    return slots_beside(free_bytes, room + floor, one_each, limit - per_layer);
}

/// The bytes of a KV floor held before the tier opens that an arrangement counts free: the floor (`floor_bytes`), at most
/// one whole-context conversation (`one_conv`) and the caches' share of the room the arrangement leaves (`caches`), never
/// the kernel modules' part of that room (`beside` less `modules`). Prompt workspaces cannot live in a floor's pages, so
/// room that holds workspaces alone counts none of it.
inline uint64_t kv_floor_credit(uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside, uint64_t modules) {
    const uint64_t room = beside > modules ? beside - modules : 0;
    return std::min(std::min(floor_bytes, one_conv), std::min(caches, room));
}

/// Whether a tier of `base` + `ext` slots per layer honours an exact count of `asked` per layer (`asked` <= 0: auto,
/// anything goes). The plan caps its slots at the count, so fewer than it means the card could not hold it.
inline bool holds_exact(int64_t asked, int64_t base, int64_t ext) { return asked <= 0 || base + ext >= asked; }

/// The bytes of slot state a start keeps free beside the tier, `slot` bytes for each of `slots` slots. A tier that learns
/// lends its slots to the state of a slot that starts later, so it keeps one slot's; a frozen tier cannot give anything up
/// afterwards, so it keeps every slot's, or the slots past the first few that fit would all wait.
inline uint64_t slot_state_room(uint64_t slot, int slots, bool frozen) {
    return slot * (uint64_t) (frozen && slots > 1 ? slots : 1);
}

/// Copies-only beside a second card: how many of a layer's `base_n` copy slots take an expert the second card homes.
/// The RAM head (`homes_ram` experts) is held in RAM anyway; the slots past it fill from RAM too, up to `places` RAM
/// places a layer, and never past what the second card homes (`homes_peer`). The start's estimate and the load both
/// count with this, so they agree.
inline int lead_dup_in_layer(int base_n, int homes_ram, int homes_peer, int places) {
    const int upto = base_n < places ? base_n : places;
    const int n = upto - homes_ram;
    return n <= 0 ? 0 : n < homes_peer ? n : homes_peer;
}

/// The most RAM places a layer (from `homes_ram` up to `cap`) whose duplicates fit in `room_bytes`, where
/// `bytes_for(places)` is the bytes of every layer's duplicates at that many places (never less as places grow).
template <class BytesFn>
inline int lead_places_fit(int homes_ram, int cap, uint64_t room_bytes, BytesFn&& bytes_for) {
    int lo = homes_ram, hi = cap > homes_ram ? cap : homes_ram;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (bytes_for(mid) <= room_bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// The recency stamp of the `put`-th expert (from 0) a seed or a restore places in a layer, in routing order, out of a
/// block of stamps ending at `top`: the first is the newest, so a lend that keeps the newest keeps the hottest, and a
/// take-back that brings the newest first brings the hottest first, before any decode has stamped them.
inline uint64_t seed_stamp(uint64_t top, int64_t put) { return top > (uint64_t) put ? top - (uint64_t) put : 1; }

/// Whether a copy of one expert is kept (by a lend) or brought back (by a take-back) before a copy of another. In a lead
/// tier an expert only RAM homes comes first: without its copy the CPU serves it, while the second card serves a copy the
/// lend lost. Among the same kind the more recently used comes first. A tier with no lead copies has no such expert, and
/// this is only the recency.
inline bool copy_first(bool a_ram_homed, uint64_t a_stamp, bool b_ram_homed, uint64_t b_stamp) {
    return a_ram_homed != b_ram_homed ? a_ram_homed : a_stamp > b_stamp;
}

/// Slots per layer a lent arena opens again with: all `lent` when they fit above the reserve, else what fits above the
/// tier's own room and the reserve.
inline int64_t reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
    const int64_t whole = slots_beside(free_bytes, floor, one_each, lent);
    return whole == lent ? lent : slots_beside(free_bytes, room + floor, one_each, lent);
}

/// The pinned expert of a layer to give up: the least recently used one not in `busy[0..n_busy)`; ties to the lowest id.
/// `idx[e] >= 0` marks pinned experts, `stamp[e]` the last use. Returns -1 when none qualifies.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy) {
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || stamp[e] < stamp[best]) best = e;
    }
    return best;
}

/// `pick_victim` for a card that picks by use counts: the fewest lookups first, the least recently used among equals
/// (yields_before). `looks[e]` are the decayed counts of the same (layer, expert) rows as `idx`.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, const uint16_t* looks, int n_expert,
                       const int* busy, int n_busy) {
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || yields_before(looks[e], stamp[e], looks[best], stamp[best])) best = e;
    }
    return best;
}

/// A returning home may also have to skip places still being read. Check that only for a better candidate.
/// A null lookup history ranks by stamp alone, including when the caller supplies visit stamps.
template <class CapFn, class Evictable>
inline int pick_fitting_victim_by_use(const int32_t* idx, const uint64_t* stamp, const uint16_t* looks, int n_expert,
                                      uint64_t now, uint64_t recent_span, uint64_t need_bytes, CapFn&& cap_of,
                                      Evictable&& evictable) {
    int best = -1;
    uint16_t best_score = 0;
    uint64_t best_cap = 0;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        const uint64_t cap = cap_of(idx[e]);
        if (cap < need_bytes) continue;
        const uint16_t score = looks ? look_score(looks[e], stamp[e], now, recent_span) : 0;
        if (best >= 0) {
            const bool tied = score == best_score && stamp[e] == stamp[best];
            if (tied ? cap >= best_cap : !yields_before(score, stamp[e], best_score, stamp[best])) continue;
        }
        if (!evictable(e)) continue;
        best = e;
        best_score = score;
        best_cap = cap;
    }
    return best;
}

/// For demand reads, protect every pick in the window. Break equal scores by age, then tightest fit, then id.
template <class CapFn>
inline int pick_fitting_victim_by_use(const int32_t* idx, const uint64_t* stamp, const uint16_t* looks, int n_expert,
                                      const int* busy, int n_busy, uint64_t now, uint64_t recent_span,
                                      uint64_t need_bytes, CapFn&& cap_of) {
    const auto available = [&](int e) { return n_busy == 0 || std::find(busy, busy + n_busy, e) == busy + n_busy; };
    return pick_fitting_victim_by_use(idx, stamp, looks, n_expert, now, recent_span, need_bytes, cap_of, available);
}

/// Uniform places all fit and have equal capacity.
inline int pick_victim_by_use(const int32_t* idx, const uint64_t* stamp, const uint16_t* looks, int n_expert,
                              const int* busy, int n_busy, uint64_t now, uint64_t recent_span) {
    return pick_fitting_victim_by_use(idx, stamp, looks, n_expert, busy, n_busy, now, recent_span, 0,
                                      [](int32_t) { return uint64_t{0}; });
}

/// Peer VRAM budget for prompt-share tuning: protects `peer_reserve` (plus `prefill_keep`) and `acc_keep` before
/// growing above `base_peer`. Candidates that stay at or below `base_peer` strictly free VRAM and never spend reserve.
inline uint64_t peer_share_tune_budget(uint64_t free_bytes, uint64_t base_peer, uint64_t peer_reserve,
                                       uint64_t acc_keep, uint64_t prefill_keep) {
    const uint64_t avail = free_bytes + base_peer;
    const uint64_t base_keep = acc_keep + prefill_keep;
    const uint64_t grow_keep = peer_reserve + base_keep;
    const uint64_t acc_budget = avail > base_keep ? avail - base_keep : 0;
    const uint64_t grow_budget = avail > grow_keep ? avail - grow_keep : 0;
    return std::min(acc_budget, std::max(base_peer, grow_budget));
}

}  // namespace basalt::core::policy
