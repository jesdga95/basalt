// src/models/mistral5/queued_copy_test.cpp - a copy the runtime refuses throws before its bytes are used (queued_copy.hpp). Without a card
// only a given error is checked: what the runtime does with a copy where there is no driver differs between platforms.
#include "models/mistral5/queued_copy.hpp"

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
