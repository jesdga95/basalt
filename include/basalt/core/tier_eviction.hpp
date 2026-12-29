// include/basalt/core/tier_eviction.hpp - main card victim selection and its measured cost per lookup.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace basalt::core::policy {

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

}  // namespace basalt::core::policy
