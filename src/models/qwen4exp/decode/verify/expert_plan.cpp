#include "common.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

// A host-to-device upload in pieces of at most kSmallCopy bytes: a copy that small passes the expert copies queued on
// the card's copy engine (an adaptive round's), a larger one waits behind all of them.
constexpr size_t kSmallCopy = 16384;
static cudaError_t copy_small(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    for (size_t o = 0; o < bytes; o += kSmallCopy) {
        const cudaError_t e = cudaMemcpyAsync((uint8_t*) dst + o, (const uint8_t*) src + o, std::min(kSmallCopy, bytes - o),
                                              cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

// The residency tables the window classifies with: host_res and the peer's, as they are now (between windows).
// Each upload is queued on the stream that reads it (CUDA0's window, the peer's): a plain cudaMemcpy from pageable
// memory may return before its DMA lands, and the window's route kernel would then read a table half old, half new
// (an expert with two tiers in one ring).
bool Verifier::dm_sync(std::string& err) {
    DecMoe* d = dm_;
    const size_t LE = d->shadow0.size();
    auto span = [&](const int32_t* now, std::vector<int32_t>& sh, size_t& a, size_t& b) {
        a = LE; b = 0;
        if (std::memcmp(now, sh.data(), LE * 4) == 0) return false;
        for (size_t i = 0; i < LE; ++i)
            if (now[i] != sh[i]) { if (a == LE) a = i; b = i + 1; }
        if (a < b) std::memcpy(sh.data() + a, now + a, (b - a) * 4);
        return a < b;
    };
    size_t a = 0, b = 0;
    uint8_t* pin = nullptr;
    if (d->pin != nullptr) {
        pin = d->pin + (size_t) d->pin_i * d->pin_stride;
        d->pin_i = (d->pin_i + 1) % DecMoe::kPinSlots;
    }
    int32_t* const pin_res0 = (int32_t*) pin;
    unsigned long long* const pin_ptab0 = (unsigned long long*) (pin + (pin ? (size_t) LE * 4 : 0));
    int32_t* const pin_res1 = (int32_t*) (pin + (pin ? (size_t) LE * 12 : 0));
    unsigned long long* const pin_ptab1 = (unsigned long long*) (pin + (pin ? (size_t) LE * 16 : 0));
    auto blob_addr0 = [&](size_t i) {
        const int32_t slot = d->shadow0[i];
        return slot >= 0 ? (unsigned long long) (hits_.cache_base + (hits_.slot_off ? (size_t) hits_.slot_off[slot]
                                                                                    : (size_t) slot * hits_.blob))
                         : 0ull;
    };
    std::vector<uint32_t>& ch = d->put_i;
    // A few changed entries (a swap round's): the table-put kernel writes them from its launch arguments on the
    // window's stream, in place of copies of the span between the first and the last.  res0's entries go as the
    // aligned int32 pairs that hold them, both halves from the mirror.
    ch.clear();
    const bool moved0 = std::memcmp(hits_.h_res, d->shadow0.data(), LE * 4) != 0;
    if (moved0 && LE % 2 == 0) {
        for (size_t i = 0; i < LE; ++i)
            if (hits_.h_res[i] != d->shadow0[i]) {
                ch.push_back((uint32_t) i);
                if (ch.size() > (size_t) basalt::kernels::kDmTablePutMax) break;
            }
    }
    const bool put0 = !ch.empty() && ch.size() <= (size_t) basalt::kernels::kDmTablePutMax;
    if (put0) {
        decode_events().tag(1u << 4);
        for (const uint32_t i : ch) d->shadow0[i] = hits_.h_res[i];
        basalt::kernels::DmTablePut rp, tp;
        rp.tab = reinterpret_cast<unsigned long long*>(d->res0);
        tp.tab = d->ptab0;
        for (const uint32_t i : ch) {
            const uint32_t w = i / 2;
            if (rp.n == 0 || rp.idx[rp.n - 1] != w) {
                rp.idx[rp.n] = w;
                rp.val[rp.n] = (unsigned long long) (uint32_t) d->shadow0[2 * (size_t) w] |
                               ((unsigned long long) (uint32_t) d->shadow0[2 * (size_t) w + 1] << 32);
                ++rp.n;
            }
            if (tp.tab != nullptr) {
                tp.idx[tp.n] = i;
                tp.val[tp.n] = blob_addr0(i);
                ++tp.n;
            }
        }
        const OnDevice on(device_);
        if (!basalt::kernels::dec_moe_table_put(rp, cs_) || (tp.tab != nullptr && !basalt::kernels::dec_moe_table_put(tp, cs_))) {
            err = "verify: device-planned MoE residency update";
            return false;
        }
    }
    const bool up0 = moved0 && !put0 && span(hits_.h_res, d->shadow0, a, b);
    if (up0) {
        decode_events().tag(1u << 4);
        const int32_t* src = d->shadow0.data() + a;
        if (pin) { std::memcpy(pin_res0 + a, src, (b - a) * 4); src = pin_res0 + a; }
        if (copy_small(d->res0 + a, src, (b - a) * 4, cs_) != cudaSuccess) {
            err = "verify: device-planned MoE residency upload";
            return false;
        }
    }
    if (d->ptab0 != nullptr && a < b) {   // the same span as blob addresses (a < b only after an upload above)
        std::vector<unsigned long long> pv;
        unsigned long long* p = pin_ptab0 + a;
        if (!pin) { pv.resize(b - a); p = pv.data(); }
        for (size_t i = a; i < b; ++i) p[i - a] = blob_addr0(i);
        if (copy_small(d->ptab0 + a, p, (b - a) * 8, cs_) != cudaSuccess) {
            err = "verify: glue table upload";
            return false;
        }
    }
    ch.clear();
    if (d->pdev >= 0) {
        const int32_t* now = peer_->residency().data();
        if (std::memcmp(now, d->shadow1.data(), LE * 4) != 0)
            for (size_t i = 0; i < LE; ++i)
                if (now[i] != d->shadow1[i]) ch.push_back((uint32_t) i);
        if (!ch.empty()) {
            a = ch.front();
            b = (size_t) ch.back() + 1;
            std::memcpy(d->shadow1.data() + a, now + a, (b - a) * 4);
        }
    }
    if (!ch.empty()) {
        decode_events().tag(1u << 5);
        const int32_t* src = d->shadow1.data() + a;
        if (pin) { std::memcpy(pin_res1 + a, src, (b - a) * 4); src = pin_res1 + a; }
        if (copy_small(d->res1 + a, src, (b - a) * 4, cs_) != cudaSuccess) {
            err = "verify: device-planned MoE peer residency upload";
            return false;
        }
        auto addr = [&](size_t i) {
            return d->shadow1[i] >= 0 ? (unsigned long long) peer_->slot_address(d->shadow1[i]) : 0ull;
        };
        const OnDevice on(d->pdev);
        if (ch.size() > (size_t) basalt::kernels::kDmTablePutMax * 4) {   // a wholesale change (the first window)
            std::vector<unsigned long long> pv;
            unsigned long long* p = pin_ptab1 + a;
            if (!pin) { pv.resize(b - a); p = pv.data(); }
            for (size_t i = a; i < b; ++i) p[i - a] = addr(i);
            if (cudaMemcpyAsync(d->ptab + a, p, (b - a) * 8, cudaMemcpyHostToDevice, d->ps) != cudaSuccess) {
                err = "verify: device-planned MoE peer table upload";
                return false;
            }
        } else {
            // the changed entries ride in kernel arguments: the peer window behind them on the stream never waits
            // for the refill copies queued ahead of it on the card's copy engine
            basalt::kernels::DmTablePut tp;
            tp.tab = d->ptab;
            for (size_t k = 0; k < ch.size(); k += (size_t) basalt::kernels::kDmTablePutMax) {
                tp.n = (int) std::min(ch.size() - k, (size_t) basalt::kernels::kDmTablePutMax);
                for (int j = 0; j < tp.n; ++j) {
                    tp.idx[j] = ch[k + (size_t) j];
                    tp.val[j] = addr(ch[k + (size_t) j]);
                }
                if (!basalt::kernels::dec_moe_table_put(tp, d->ps)) {
                    err = "verify: device-planned MoE peer table update";
                    return false;
                }
            }
        }
    }
    // further peers: pageable sources, so each copy has taken its bytes when the call returns
    for (DecMoe::XPeer& x : d->xp) {
        ch.clear();
        const int32_t* now = x.peer->residency().data();
        if (std::memcmp(now, x.shadow.data(), LE * 4) != 0)
            for (size_t i = 0; i < LE; ++i)
                if (now[i] != x.shadow[i]) ch.push_back((uint32_t) i);
        if (ch.empty()) continue;
        a = ch.front();
        b = (size_t) ch.back() + 1;
        std::memcpy(x.shadow.data() + a, now + a, (b - a) * 4);
        if (copy_small(x.res + a, x.shadow.data() + a, (b - a) * 4, cs_) != cudaSuccess) {
            err = "verify: device-planned MoE residency upload of a further peer";
            return false;
        }
        auto addr = [&](size_t i) {
            return x.shadow[i] >= 0 ? (unsigned long long) x.peer->slot_address(x.shadow[i]) : 0ull;
        };
        const OnDevice on(x.dev);
        if (ch.size() > (size_t) basalt::kernels::kDmTablePutMax * 4) {   // a wholesale change (the first window)
            std::vector<unsigned long long> pv(b - a);
            for (size_t i = a; i < b; ++i) pv[i - a] = addr(i);
            if (cudaMemcpyAsync(x.ptab + a, pv.data(), (b - a) * 8, cudaMemcpyHostToDevice, x.ps) != cudaSuccess) {
                err = "verify: device-planned MoE table upload of a further peer";
                return false;
            }
            continue;
        }
        basalt::kernels::DmTablePut tp;
        tp.tab = x.ptab;
        for (size_t k = 0; k < ch.size(); k += (size_t) basalt::kernels::kDmTablePutMax) {
            tp.n = (int) std::min(ch.size() - k, (size_t) basalt::kernels::kDmTablePutMax);
            for (int j = 0; j < tp.n; ++j) {
                tp.idx[j] = ch[k + (size_t) j];
                tp.val[j] = addr(ch[k + (size_t) j]);
            }
            if (!basalt::kernels::dec_moe_table_put(tp, x.ps)) {
                err = "verify: device-planned MoE table update of a further peer";
                return false;
            }
        }
    }
    return true;
}

unsigned int* Verifier::landed_words() const { return dm_ != nullptr && dm_->landed_pin != nullptr ? dm_->landed : nullptr; }

bool Verifier::landed_ok() const {
    if (landed_words() == nullptr || !landed_glue_ || !tail_on()) return false;
    for (int t = 1; t <= solo_max_t(); ++t)
        if ((ar_off_ ? exec_nr_[t] : exec_[t]) == nullptr || (ar_off_ ? stale_nr_[t] : stale_[t])) return false;
    if (device_ < 0 || device_ >= 64) return false;
    static std::atomic<int> cap[64];
    int ok = cap[device_].load(std::memory_order_acquire);
    if (ok == 0) {
        int engines = 0, concurrent = 0, integrated = 1;
        const bool queried =
            cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, device_) == cudaSuccess &&
            cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentKernels, device_) == cudaSuccess &&
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_) == cudaSuccess;
        if (!queried) (void) cudaGetLastError();
        ok = (queried && engines > 0 && concurrent != 0 && integrated == 0) ? 1 : 2;
        cap[device_].store(ok, std::memory_order_release);
    }
    return ok == 1;
}

bool Verifier::landed_need(uint32_t round, std::string& err) {
    if (landed_words() == nullptr) return true;
    const OnDevice on_device(device_);
    uint32_t* src = dm_->landed_pin + dm_->landed_i;
    dm_->landed_i = (dm_->landed_i + 1) % DecMoe::kPinSlots;
    *src = round;
    if (cudaMemcpyAsync(dm_->landed + dm_->rings, src, 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = "verify: the landed words' upload";
        return false;
    }
    return true;
}

bool Verifier::dm_fence(cudaStream_t s) {
    if (!tail_on()) return true;
    const OnDevice on_device(device_);
    if (fence_ev_ == nullptr && cudaEventCreateWithFlags(&fence_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        fence_ev_ = nullptr;
        return false;
    }
    return cudaEventRecord(fence_ev_, cs_) == cudaSuccess && cudaStreamWaitEvent(s, fence_ev_, 0) == cudaSuccess;
}

}  // namespace basalt::core
