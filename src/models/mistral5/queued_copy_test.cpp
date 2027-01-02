// src/models/mistral5/queued_copy_test.cpp - a copy the runtime refuses throws before its bytes are used (queued_copy.hpp). Without a card
// a given error is checked alone, and on Windows Arm64 the runtime then has no text for it.
#include "models/mistral5/queued_copy.hpp"
#include "models/mistral5/tp_experts_async.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::mistral5;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

// A finished DMA may replace only the victim that was selected when the copy started.
void check_promotion(bool listed, int resident) {
    tp_ex_async::AsyncState a;
    a.init(1, 2);
    std::vector<uint8_t> busy(3);
    std::vector<std::vector<int32_t>> slots(1);
    if (listed) slots[0].push_back(1);
    std::vector<int32_t> layer{-1, 0}, expert{-1, resident};
    tp_ex_async::queue_promo(a, 0, 2, 3, false, 1, 1, 4, nullptr, busy);
    a.batches[0].items.swap(a.queued);
    a.ring_head = 0;
    a.ring_count = 1;
    bool evicted = false, assigned = false, failed = false;
    const bool ok = tp_ex_async::commit_front(0, 3, a, busy, slots, layer, expert, [](int32_t) { return true; },
        [&](int, int) { evicted = true; }, [&](int, int, int32_t) { assigned = true; },
        [&](const std::string&) { failed = true; });
    if (listed && resident == 1) {
        check(ok && !failed && evicted && assigned && !a.busy() && slots[0][0] == 0 &&
              a.retiring_slots == std::vector<int32_t>{1},
              "a matching promotion replaces its victim and retires the old slot");
    } else {
        check(!ok && failed && !evicted && !assigned && a.retiring_slots.empty() && expert[1] == resident &&
              layer[0] == -1 && layer[1] == 0 && (!listed || slots[0][0] == 1),
              "a missing or changed victim cannot publish a copy or retire a live slot");
    }
}

// FIFO multi-batch ring commits batches independently without disturbing newer in-flight batches.
void check_ring_fifo() {
    tp_ex_async::AsyncState a;
    a.init(2, 4);
    std::vector<uint8_t> busy(6);
    std::vector<std::vector<int32_t>> slots(1);
    slots[0] = {2, 3};
    std::vector<int32_t> layer{-1, -1, 0, 0}, expert{-1, -1, 0, 1};
    tp_ex_async::queue_promo(a, 0, 4, 6, false, 2, 0, 4, nullptr, busy);
    a.batches[0].items.swap(a.queued);
    a.ring_count = 1;
    check(a.can_queue(false) && a.inflight_items() == 1, "ring accepts second batch while first is in flight");
    tp_ex_async::queue_promo(a, 0, 5, 6, false, 3, 1, 4, nullptr, busy);
    a.batches[1].items.swap(a.queued);
    a.ring_count = 2;
    check(!a.can_queue(false) && a.inflight_items() == 2, "exhausted staging slots pause further non-empty queuing");
    int evs = 0, asg = 0;
    const bool ok0 = tp_ex_async::commit_front(0, 6, a, busy, slots, layer, expert, [](int32_t) { return true; },
        [&](int, int) { ++evs; }, [&](int, int, int32_t) { ++asg; }, [](const std::string&) {});
    check(ok0 && evs == 1 && asg == 1 && a.ring_count == 1 && a.inflight_items() == 1 && busy[4] == 0 && busy[5] == 1,
          "front batch commits while second batch stays in flight");
    const bool ok1 = tp_ex_async::commit_front(0, 6, a, busy, slots, layer, expert, [](int32_t) { return true; },
        [&](int, int) { ++evs; }, [&](int, int, int32_t) { ++asg; }, [](const std::string&) {});
    check(ok1 && evs == 2 && asg == 2 && !a.busy() && a.retiring_slots.size() == 2 && busy[5] == 0,
          "second batch commits cleanly and retires its old slot");
    // Ring holds kAsyncMaxBatches (16) concurrent single-item batches without stalling at 4.
    tp_ex_async::AsyncState full;
    constexpr int n = tp_ex_async::kAsyncMaxBatches;
    full.init(n, 2 * n);
    std::vector<uint8_t> fbusy(2 * n);
    std::vector<std::vector<int32_t>> fslots(1);
    std::vector<int32_t> flayer(2 * n, -1), fexp(2 * n, -1);
    for (int i = 0; i < n; ++i) {
        fslots[0].push_back(n + i);
        flayer[(size_t) (n + i)] = 0;
        fexp[(size_t) (n + i)] = i;
        tp_ex_async::queue_promo(full, 0, n + i, 2 * n, false, n + i, i, 4, nullptr, fbusy);
        full.batches[i].items.swap(full.queued);
        full.ring_count = i + 1;
        if (i == 3) check(!full.ring_full() && full.can_queue(false), "ring does not stall at 4 in-flight batches");
    }
    check(n == 16 && full.ring_full() && !full.can_queue(false) && full.inflight_items() == (size_t) n,
          "ring fills only at kAsyncMaxBatches (16)");
    int f_ev = 0, f_asg = 0;
    for (int i = 0; i < n; ++i) {
        const bool ok = tp_ex_async::commit_front(0, 2 * n, full, fbusy, fslots, flayer, fexp,
            [](int32_t) { return true; }, [&](int, int) { ++f_ev; }, [&](int, int, int32_t) { ++f_asg; },
            [](const std::string&) {});
        check(ok && f_ev == i + 1 && f_asg == i + 1 && fbusy[(size_t) (n + i)] == 0,
              "16-batch FIFO ring commits in order");
    }
    check(!full.busy() && full.retiring_slots.size() == (size_t) n, "all 16 batches retired cleanly");
}

/// The message `queue` throws, empty when it does not. `used`: what follows it, a read of the copy's bytes, was reached.
template <class Queue> std::string refusal(Queue queue, bool& used) {
    used = false;
    try {
        queue();
        used = true;
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}
}  // namespace

int main() {
    check_promotion(true, 1);
    check_promotion(false, 1);
    check_promotion(true, 0);
    check_ring_fifo();
    bool used = true;
    const std::string head = "mistral5 prompt: cannot copy a layer's choices: ";
    const auto refused = [&](const std::string& why) { return !used && why.rfind(head, 0) == 0 && why.size() > head.size(); };
    check(refused(refusal([] { require_queued(cudaErrorInvalidValue, "a layer's choices"); }, used)), "an error throws, and names the copy and why");
    check(refusal([] { require_queued(cudaSuccess, "a layer's choices"); }, used).empty() && used, "no error: the bytes are used");

    int cards = 0;
    if (cudaGetDeviceCount(&cards) == cudaSuccess && cards > 0) {
        int from[4] = {1, 2, 3, 4}, to[4] = {7, 7, 7, 7};
        const auto copy = [&](void* dst, const void* src, cudaMemcpyKind kind) {
            return refusal([&] { queue_copy(dst, src, sizeof from, kind, nullptr, "a layer's choices"); }, used);
        };
        check(refused(copy(nullptr, from, cudaMemcpyHostToDevice)), "nothing is used after a refused copy to the card");
        check(refused(copy(to, nullptr, cudaMemcpyDeviceToHost)) && to[0] == 7, "a refused copy back leaves the old bytes, and they are not used");
        void* dev = nullptr;
        check(cudaMalloc(&dev, sizeof from) == cudaSuccess, "room on the card");
        check(copy(dev, from, cudaMemcpyHostToDevice).empty() && used, "a good copy goes through after a refused one");
        check(copy(to, dev, cudaMemcpyDeviceToHost).empty() && cudaStreamSynchronize(nullptr) == cudaSuccess && to[3] == 4, "and back");
        cudaFree(dev);
    }
    if (failures) return 1;
    std::printf("mistral5 queued copies: ok%s\n", cards > 0 ? "" : " (no card: the runtime's own refusals are not run)");
    return 0;
}
