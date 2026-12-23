#include "basalt/core/expert_execution.hpp"

#include <array>
#include <cstdio>
#include <functional>
#include <thread>
#include <vector>

namespace {
using namespace basalt::core;
using Status = ExpertExecutionStatus;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}

// Models separate host writers and a consumer that cannot reuse their buffers until the completion gate opens.
struct Backend final : ExpertExecutionBackend {
    std::vector<std::thread> writers;
    std::array<int, 3> rows{};
    std::vector<bool> drains;
    std::function<void()> after_join;
    bool fail = false, consumer_drained = false;
    ~Backend() { for (auto& worker : writers) if (worker.joinable()) worker.join(); }
    void start() {
        for (size_t i = 0; i < rows.size(); ++i) writers.emplace_back([&, i] {
            for (int j = 0; j < 50; ++j) std::this_thread::yield();
            rows[i] = 101 + (int) i;
        });
    }
    bool drain(bool cancel, std::string& err) override {
        drains.push_back(cancel);
        for (auto& writer : writers) if (writer.joinable()) writer.join();
        if (cancel || fail) consumer_drained = true;
        if (after_join) { auto callback = std::move(after_join); callback(); }
        if (fail) err = "simulated backend failure";
        return !fail;
    }
};
}  // namespace

int main() {
    ExpertCompletion completion;
    check(completion.snapshot().status == Status::Idle, "initial state idle");
    check(!completion.complete(0, Status::Succeeded) && !completion.request_cancel(0), "zero ticket invalid");
    uint64_t ticket = completion.begin();
    check(ticket == 1 && completion.begin() == 0, "one accepted batch at a time");
    check(!completion.complete(ticket + 1, Status::Succeeded), "foreign completion refused");
    check(!completion.complete(ticket, Status::Idle) && !completion.complete(ticket, Status::Cancelled),
          "only an explicitly cancelled batch can publish cancellation");
    check(completion.request_cancel(ticket) && completion.request_cancel(ticket), "cancellation request idempotent");
    check(completion.begin() == 0 && !completion.complete(ticket, Status::Succeeded), "cancel request never exposes success");
    check(completion.snapshot().status == Status::CancelRequested, "cancel remains in flight until drain completes");
    check(completion.complete(ticket, Status::Cancelled), "cancelled completion published after drain");
    check(!completion.complete(ticket, Status::Failed) && !completion.request_cancel(ticket), "terminal result immutable");
    const uint64_t next = completion.begin();
    check(next > ticket && !completion.complete(ticket, Status::Succeeded), "stale reply cannot complete reused batch slot");
    check(completion.complete(next, Status::Failed), "failure is terminal");
    check(!completion.complete(ExpertCompletion::kMaxTicket + 1, Status::Failed) &&
          !completion.request_cancel(ExpertCompletion::kMaxTicket + 1), "out-of-range ticket refused");

    std::string err;
    {
        Backend backend;
        ExpertExecution execution(completion, backend);
        check(execution.ticket() != 0, "execution accepted");
        Backend second_backend;
        ExpertExecution refused(completion, second_backend);
        check(!refused.ticket() && !refused.finish(err), "busy execution rejected before backend submission");
        backend.start();
        check(execution.finish(err), "normal execution succeeds");
        check(backend.rows == std::array<int, 3>{101, 102, 103}, "all delayed writers joined before success");
        check(!backend.consumer_drained && backend.drains == std::vector<bool>{false}, "success adds no consumer barrier");
        check(!execution.finish(err) && !execution.cancel(err), "repeat retirement does not drain again");
    }
    {
        Backend backend;
        {
            ExpertExecution abandoned(completion, backend);
            backend.start();
        }
        check(completion.snapshot().status == Status::Cancelled && backend.consumer_drained,
              "scope exit drains writers and consumers before cancelled completion");
        check(backend.rows == std::array<int, 3>{101, 102, 103}, "abandoned scope retains borrowed buffers until writers end");
    }
    {
        Backend backend;
        ExpertExecution execution(completion, backend);
        backend.start();
        completion.request_cancel(execution.ticket());
        check(!execution.finish(err) && completion.snapshot().status == Status::Cancelled && backend.consumer_drained,
              "pending cancellation joins instead of consuming output");
    }
    {
        Backend backend;
        ExpertExecution execution(completion, backend);
        backend.start();
        backend.after_join = [&] { completion.request_cancel(execution.ticket()); };
        check(!execution.finish(err) && completion.snapshot().status == Status::Cancelled,
              "cancellation can win after writer join but before publication");
        check(backend.drains == std::vector<bool>({false, true}) && backend.consumer_drained,
              "publication race triggers a second consumer drain");
    }
    {
        Backend backend;
        ExpertExecution execution(completion, backend);
        backend.start();
        err = "submission failed";
        check(!execution.fail(err) && err == "submission failed" && completion.snapshot().status == Status::Failed,
              "submission error preserved and explicitly published as failure");
        check(backend.consumer_drained && backend.rows == std::array<int, 3>{101, 102, 103}, "failed submission drains all work");
    }
    {
        Backend backend;
        ExpertExecution execution(completion, backend);
        backend.start();
        backend.fail = true;
        completion.request_cancel(execution.ticket());
        check(!execution.finish(err) && err == "simulated backend failure" && completion.snapshot().status == Status::Failed,
              "backend failure preserved during cancellation");
        check(backend.consumer_drained && backend.rows == std::array<int, 3>{101, 102, 103},
              "failure joins every writer, not just the one that reported error");
    }

    // Publication is also the memory fence for a completion delivered by another thread.
    for (int trial = 0; trial < 128; ++trial) {
        std::array<int, 16> rows{};
        ticket = completion.begin();
        std::thread worker([&] {
            rows.fill(73);
            completion.complete(ticket, Status::Succeeded);
        });
        while (completion.snapshot().status == Status::Pending) std::this_thread::yield();
        check(rows.front() == 73 && rows.back() == 73, "acquired completion publishes row writes");
        worker.join();
    }
    for (int trial = 0; trial < 128; ++trial) {
        ticket = completion.begin();
        std::atomic<bool> go{false};
        std::thread cancel([&] { while (!go.load()) std::this_thread::yield(); completion.request_cancel(ticket); });
        std::thread finish([&] { while (!go.load()) std::this_thread::yield(); completion.complete(ticket, Status::Succeeded); });
        go.store(true);
        cancel.join();
        finish.join();
        const auto s = completion.snapshot();
        check(s.status == Status::Succeeded || s.status == Status::CancelRequested, "cancel/success race is linearizable");
        if (s.status == Status::CancelRequested) check(completion.complete(ticket, Status::Cancelled), "driver drains cancelled race");
        check(!completion.complete(ticket, Status::Failed), "late duplicate completion cannot change winner");
    }
    std::printf("expert execution: %d failures\n", failures);
    return failures ? 1 : 0;
}
