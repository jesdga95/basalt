#pragma once

#include "basalt/log.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace basalt::core {

enum class ExpertExecutionStatus : uint64_t { Idle, Pending, CancelRequested, Succeeded, Failed, Cancelled };

struct ExpertExecutionSnapshot {
    uint64_t ticket = 0;
    ExpertExecutionStatus status = ExpertExecutionStatus::Idle;
};

/// One accepted batch at a time. Tickets never repeat; a delayed completion cannot retire another batch.
/// Cancellation is a request, not completion: the backend must drain before publishing Cancelled or Failed.
class ExpertCompletion {
public:
    static constexpr uint64_t kMaxTicket = UINT64_MAX >> 3;

    uint64_t begin() noexcept {
        uint64_t old = word_.load(std::memory_order_acquire);
        for (;;) {
            const auto s = decode(old);
            if (s.status == ExpertExecutionStatus::Pending || s.status == ExpertExecutionStatus::CancelRequested ||
                s.ticket == kMaxTicket) return 0;
            const uint64_t ticket = s.ticket + 1;
            if (word_.compare_exchange_weak(old, encode(ticket, ExpertExecutionStatus::Pending),
                                           std::memory_order_acq_rel)) return ticket;
        }
    }

    bool request_cancel(uint64_t ticket) noexcept {
        uint64_t old = encode(ticket, ExpertExecutionStatus::Pending);
        if (!ticket || ticket > kMaxTicket) return false;
        if (word_.compare_exchange_strong(old, encode(ticket, ExpertExecutionStatus::CancelRequested),
                                         std::memory_order_acq_rel)) return true;
        return old == encode(ticket, ExpertExecutionStatus::CancelRequested);
    }

    /// Success cannot consume a cancellation request. The caller must drain and explicitly publish Cancelled.
    bool complete(uint64_t ticket, ExpertExecutionStatus result) noexcept {
        if (!ticket || ticket > kMaxTicket ||
            (result != ExpertExecutionStatus::Succeeded && result != ExpertExecutionStatus::Failed &&
             result != ExpertExecutionStatus::Cancelled)) return false;
        uint64_t old = word_.load(std::memory_order_acquire);
        for (;;) {
            const auto s = decode(old);
            if (s.ticket != ticket || (s.status != ExpertExecutionStatus::Pending &&
                                      s.status != ExpertExecutionStatus::CancelRequested)) return false;
            if (result == ExpertExecutionStatus::Succeeded && s.status != ExpertExecutionStatus::Pending) return false;
            if (result == ExpertExecutionStatus::Cancelled && s.status != ExpertExecutionStatus::CancelRequested) return false;
            if (word_.compare_exchange_weak(old, encode(ticket, result), std::memory_order_acq_rel)) return true;
        }
    }

    ExpertExecutionSnapshot snapshot() const noexcept { return decode(word_.load(std::memory_order_acquire)); }

private:
    static uint64_t encode(uint64_t ticket, ExpertExecutionStatus status) noexcept {
        return (ticket << 3) | (uint64_t) status;
    }
    static ExpertExecutionSnapshot decode(uint64_t word) noexcept {
        return {word >> 3, (ExpertExecutionStatus) (word & 7)};
    }
    std::atomic<uint64_t> word_{0};
};

class ExpertExecutionBackend {
public:
    virtual ~ExpertExecutionBackend() = default;
    /// Joins every writer, including after error. Cancellation also quiesces queued consumers before buffer reuse.
    /// Must be idempotent: a cancellation racing a normal join may require a second drain with cancel=true.
    virtual bool drain(bool cancel, std::string& err) = 0;
};

/// Scope the backend's borrowed batch buffers outside this object. Destruction cancels and drains unfinished work.
/// Only request_cancel() on the completion may run concurrently; finish/cancel and backend submission have one driver.
class ExpertExecution {
public:
    ExpertExecution(ExpertCompletion& completion, ExpertExecutionBackend& backend)
        : completion_(completion), backend_(backend), ticket_(completion.begin()) {}
    ExpertExecution(const ExpertExecution&) = delete;
    ExpertExecution& operator=(const ExpertExecution&) = delete;
    ~ExpertExecution() {
        if (!ticket_ || retired_) return;
        std::string err;
        if (!cancel(err)) basalt::log::error("expert execution", "cleanup: %s", err.c_str());
    }

    uint64_t ticket() const { return ticket_; } ///< Zero: not accepted; do not submit work to the backend.

    bool finish(std::string& err) {
        if (!check(err)) return false;
        const bool cancelling = completion_.snapshot().status == ExpertExecutionStatus::CancelRequested;
        if (cancelling) {
            if (cancel(err)) err = "expert execution: cancelled";
            return false;
        }
        if (!backend_.drain(false, err)) {
            completion_.complete(ticket_, ExpertExecutionStatus::Failed);
            retired_ = true;
            return false;
        }
        if (completion_.complete(ticket_, ExpertExecutionStatus::Succeeded)) {
            retired_ = true;
            return true;
        }
        // Cancellation won the publication race: queued consumers must also leave the borrowed buffers.
        if (cancel(err)) err = "expert execution: cancelled";
        return false;
    }

    bool cancel(std::string& err) {
        if (!check(err)) return false;
        const bool requested = completion_.request_cancel(ticket_);
        const bool ok = backend_.drain(true, err);
        retired_ = true;
        if (!requested) {
            if (ok) err = "expert execution: ticket already completed";
            return false;
        }
        completion_.complete(ticket_, ok ? ExpertExecutionStatus::Cancelled : ExpertExecutionStatus::Failed);
        return ok;
    }

    /// A submission or model-side operation failed. Preserve its error, drain and publish failure, never success.
    bool fail(std::string& err) {
        if (!check(err)) return false;
        std::string cleanup;
        if (!backend_.drain(true, cleanup) && !cleanup.empty() && !err.empty() && cleanup != err)
            basalt::log::error("expert execution", "cleanup after failure: %s", cleanup.c_str());
        if (err.empty()) err = cleanup.empty() ? "expert execution: failed" : cleanup;
        completion_.complete(ticket_, ExpertExecutionStatus::Failed);
        retired_ = true;
        return false;
    }

private:
    bool check(std::string& err) const {
        if (ticket_ && !retired_) return true;
        err = ticket_ ? "expert execution: already retired" : "expert execution: busy or ticket space exhausted";
        return false;
    }
    ExpertCompletion& completion_;
    ExpertExecutionBackend& backend_;
    uint64_t ticket_ = 0;
    bool retired_ = false;
};

}  // namespace basalt::core
