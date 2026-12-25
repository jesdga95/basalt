// src/models/dory2/kernels/gdp.hpp - see gdp.cu: the Gated DeltaProduct (GDP) mixer between its projections.
//
// The gated delta rule with M rank-1 updates a token: the state decays once, takes M key/value pairs in order, and is
// read once by the query after the last. Per value head h, whose key head is h / (hv / hk):
//
//   S  <- S * exp(-exp(a_log[h]) * softplus(a[h] + dt[h]))
//   S  <- S + sigmoid(b[s][h]) * (v_s - S k_s) k_s^T        s = 0 .. M-1
//   o  <- S q
//
// Rows are consecutive tokens, the token as the slow index. Every output is the same bits for any split of the tokens
// into calls. The state is value-major: state[h][i] is one contiguous row over the key channels.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::dory2 {

struct GdpShape {
    int hv = 0;   ///< value heads
    int hk = 0;   ///< key heads (hv a multiple of it)
    int k = 0;    ///< key channels a head
    int v = 0;    ///< value channels a head
    int m = 0;    ///< updates a token
    bool bf16 = false;   ///< the state is held in bf16, rounded after each token (else fp32)
    /// The state's size in floats; the conv history follows it.
    int64_t state_floats() const { return (int64_t) hv * v * k / (bf16 ? 2 : 1); }
    /// One token's update of the state, as gdp_scan_defer logs it: the decays [hv], the keys [m][hk][k], then each value
    /// row's m factors, padded to 4.
    int64_t log_keys() const { return hv; }
    int64_t log_factors() const { return (log_keys() + (int64_t) m * hk * k + 3) / 4 * 4; }
    int64_t log_floats() const { return log_factors() + (int64_t) hv * v * 4; }
    int value_dim() const { return hv * v; }
    int key_dim() const { return hk * k; }
    /// The convolved channels: v_0 .. v_{m-1}, k_0 .. k_{m-1}, q.
    int channels() const { return m * value_dim() + (m + 1) * key_dim(); }
};

constexpr int kGdpTaps = 4;

/// Whether these kernels take the shape; the entry points return false, with nothing launched, for any other.
bool gdp_supported(const GdpShape& s);

/// Causal depthwise convolution and SiLU of the raw projections, then each k_s and q over its L2 norm
/// (sqrt(sum + 1e-6)) a key head, q also times k^-0.5.
///   mixed   [rows][channels] f32
///   conv    [channels][4] f32     tap 3 is the token itself
///   history [channels][3] f32     in/out: the last three raw rows, oldest first
///   fronts  [rows][channels] f32  out
///   store   false leaves history untouched
bool gdp_front(const float* mixed, const float* conv, float* history, float* fronts, int rows, const GdpShape& s,
               cudaStream_t stream, bool store = true);

/// The recurrence over the rows, `state` updated in place.
///   state [hv][v][k] f32  in/out      fronts [rows][channels] f32   gdp_front's
///   b [rows][m * hv] f32              a [rows][hv] f32              raw projections
///   a_log, dt [hv] f32                o [rows][hv * v] f32          out
///   store   false leaves state untouched (o is still written)
bool gdp_scan(float* state, const float* fronts, const float* b, const float* a, const float* a_log, const float* dt,
              float* o, int rows, const GdpShape& s, cudaStream_t stream, bool store = true);

/// y = w * rms_norm(o * silu(z)), the mean square taken over each of the hk groups of value_dim / hk values.
///   o, z, y [rows][value_dim] f32 (y may be o)   w [value_dim] f32   act (optional) [rows][value_dim] bf16 of y
bool gdp_close(const float* o, const float* z, const float* w, float* y, int rows, float eps, const GdpShape& s,
               cudaStream_t stream, uint16_t* act = nullptr);

constexpr int kGdpLanes = 64;

/// Lanes of one launch: lane l is consecutive tokens of one chat, rows first[l] .. first[l] + rows[l] - 1 of the
/// arrays, its state state[l]. Bit l of store writes the state back. The lanes may leave gaps between their rows.
struct GdpLanes {
    int n = 0;
    int first[kGdpLanes]{}, rows[kGdpLanes]{};
    float* state[kGdpLanes]{};
    float* log[kGdpLanes]{};   ///< log_floats() each, 16-byte aligned: gdp_scan_defer and gdp_flush only
    uint64_t store = 0;
    /// The largest first + rows.
    int span() const {
        int s = 0;
        for (int l = 0; l < n; ++l) s = first[l] + rows[l] > s ? first[l] + rows[l] : s;
        return s;
    }
};

/// gdp_front for each lane, its history at state[l] + history_off (the store bit of its lane).
///   mixed [span][channels] f32     fronts [span][channels] f32 out, the lanes' rows
///   the other arrays as gdp_front; each lane's bit of lanes.store decides its history
bool gdp_front_lanes(const float* mixed, const float* conv, int64_t history_off, const GdpLanes& lanes, float* fronts,
                     const GdpShape& s, cudaStream_t stream);

/// gdp_scan for each lane, its state at lanes.state[l] (the store bit of its lane).
///   fronts [span][channels] f32   b, a, o as gdp_scan, over span rows
bool gdp_scan_lanes(const GdpLanes& lanes, const float* fronts, const float* b, const float* a, const float* a_log,
                    const float* dt, float* o, const GdpShape& s, cudaStream_t stream);

/// gdp_scan_lanes for lanes of one row that all store, writing each state every second token only: with many chats
/// the state's writes are what the scan waits for. pending [n] i32 (device): 0, the state is current: the token's update
/// goes to the lane's log and the state stays; 1, the log holds the update before this token's: both go into the state.
/// o has the bits of gdp_scan_lanes, and so has the state once nothing is pending. The caller flips pending after each call.
bool gdp_scan_defer(const GdpLanes& lanes, const int32_t* pending, const float* fronts, const float* b, const float* a,
                    const float* a_log, const float* dt, float* o, const GdpShape& s, cudaStream_t stream);

/// Brings the states of lanes with a pending update up to date (lanes.state and lanes.log; nothing else is read).
bool gdp_flush(const GdpLanes& lanes, const GdpShape& s, cudaStream_t stream);

}  // namespace basalt::models::dory2
