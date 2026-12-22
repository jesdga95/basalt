// src/models/mistral5/queued_copy_test.cpp - a copy the runtime refuses throws before its bytes are used (queued_copy.hpp). The refusals need
// no card: without one every copy is refused.
#include "models/mistral5/queued_copy.hpp"

#include <cstdio>
#include <cstring>

using namespace basalt::models::mistral5;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

/// Queues the copy and then uses `to`, as a read does. The message of the refusal, empty when it was not refused.
std::string copy_and_use(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, bool& used) {
    used = false;
    try {
        queue_copy(to, from, bytes, kind, nullptr, "a layer's choices");
        used = true;
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}
}  // namespace

int main() {
    int from[4] = {1, 2, 3, 4}, to[4] = {7, 7, 7, 7};
    bool used = true;
    const std::string why = copy_and_use(nullptr, from, sizeof from, cudaMemcpyHostToDevice, used);
    check(!used, "nothing is used after a refused copy to the card");
    check(why.find("a layer's choices") != std::string::npos, "the error names the copy");
    check(why.size() > std::strlen("mistral5 prompt: cannot copy a layer's choices: "), "and says why");
    copy_and_use(to, nullptr, sizeof to, cudaMemcpyDeviceToHost, used);
    check(!used && to[0] == 7, "a refused copy back leaves the old bytes, and they are not used");

    int cards = 0;
    if (cudaGetDeviceCount(&cards) == cudaSuccess && cards > 0) {
        void* dev = nullptr;
        check(cudaMalloc(&dev, sizeof from) == cudaSuccess, "room on the card");
        check(copy_and_use(dev, from, sizeof from, cudaMemcpyHostToDevice, used).empty() && used, "a good copy goes through after a refused one");
        check(copy_and_use(to, dev, sizeof to, cudaMemcpyDeviceToHost, used).empty() && cudaStreamSynchronize(nullptr) == cudaSuccess && to[3] == 4,
              "and back");
        cudaFree(dev);
    }
    if (failures) return 1;
    std::printf("mistral5 queued copies: ok\n");
    return 0;
}
