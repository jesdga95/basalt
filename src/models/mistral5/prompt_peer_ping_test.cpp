// src/models/mistral5/prompt_peer_ping_test.cpp - host tests for prompt direct-peer keepalive error handling.
#include "models/mistral5/prompt_peer_ping.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

namespace {

using basalt::models::mistral5::PeerPingStatus;
using basalt::models::mistral5::PeerPingTarget;
using basalt::models::mistral5::alloc_peer_ping_words;
using basalt::models::mistral5::ping_peer_words;

constexpr int kOk = 0;
constexpr int kOom = 2;
constexpr int kIllegalAddr = 700;
constexpr int kInvalidDev = 101;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

struct FakeOps {
    int ok_code = kOk;
    int oom_code = kOom;
    int current_dev = 0;
    int get_dev_status = kOk;
    int clear_calls = 0;
    int last_error = kOk;
    int alloc_calls = 0;
    int ping_calls = 0;
    int free_calls = 0;
    uintptr_t next_ptr = 0x1000;
    std::map<int, int> set_dev_fail_at;   // call count -> status (1-based)
    int set_dev_calls = 0;
    std::map<int, int> malloc_status_by_dev;
    std::map<int, int> memset_status_by_dev;
    std::set<void*> live_ptrs;
    std::vector<int> pinged_devs;
    std::vector<void*> pinged_streams;

    int get_device(int* dev) {
        if (get_dev_status != kOk) {
            last_error = get_dev_status;
            return get_dev_status;
        }
        *dev = current_dev;
        return kOk;
    }

    int set_device(int dev) {
        ++set_dev_calls;
        if (const auto it = set_dev_fail_at.find(set_dev_calls); it != set_dev_fail_at.end()) {
            last_error = it->second;
            return it->second;
        }
        current_dev = dev;
        return kOk;
    }

    int malloc_word(void** ptr) {
        ++alloc_calls;
        if (const auto it = malloc_status_by_dev.find(current_dev); it != malloc_status_by_dev.end()) {
            last_error = it->second;
            *ptr = nullptr;
            return it->second;
        }
        *ptr = reinterpret_cast<void*>(next_ptr);
        next_ptr += 0x100;
        live_ptrs.insert(*ptr);
        return kOk;
    }

    int free_word(void* ptr) {
        ++free_calls;
        live_ptrs.erase(ptr);
        return kOk;
    }

    int memset_word(void* ptr, void* stream) {
        ++ping_calls;
        pinged_devs.push_back(current_dev);
        pinged_streams.push_back(stream);
        (void) ptr;
        if (const auto it = memset_status_by_dev.find(current_dev); it != memset_status_by_dev.end()) {
            last_error = it->second;
            return it->second;
        }
        return kOk;
    }

    void clear_last_error() {
        ++clear_calls;
        last_error = kOk;
    }
};

}  // namespace

int main() {
    void* const s1 = reinterpret_cast<void*>(0x11);
    void* const s2 = reinterpret_cast<void*>(0x22);
    void* const s3 = reinterpret_cast<void*>(0x33);

    // 1. Setup OOM degrades gracefully, clears only OOM, keeps other peer's word, restores lead device.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.malloc_status_by_dev[2] = kOom;
        const std::vector<PeerPingTarget> peers = {{1, true, s1}, {2, true, s2}};
        std::vector<void*> words;
        const PeerPingStatus st = alloc_peer_ping_words(peers, words, ops);
        check(st.ok && st.code == kOk, "setup OOM returns ok");
        check(ops.clear_calls == 1 && ops.last_error == kOk, "setup OOM clears last error once");
        check(ops.current_dev == 0, "setup OOM restores lead device");
        check(words.size() == 2 && words[0] != nullptr && words[1] == nullptr, "setup OOM leaves failed peer null");
        check(ops.live_ptrs.size() == 1, "setup OOM keeps surviving peer allocation");
    }

    // 2. Setup fatal cudaMalloc (700) fails without clearing last error, restores lead device, frees earlier words.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.malloc_status_by_dev[2] = kIllegalAddr;
        const std::vector<PeerPingTarget> peers = {{1, true, s1}, {2, true, s2}};
        std::vector<void*> words;
        const PeerPingStatus st = alloc_peer_ping_words(peers, words, ops);
        check(!st.ok && st.code == kIllegalAddr, "setup fatal malloc propagates 700");
        check(ops.clear_calls == 0 && ops.last_error == kIllegalAddr, "setup fatal malloc does not clear last error");
        check(ops.current_dev == 0, "setup fatal malloc restores lead device");
        check(words.empty() && ops.live_ptrs.empty() && ops.free_calls == 1, "setup fatal malloc frees earlier words");
    }

    // 3. Setup failed cudaGetDevice fails immediately without allocating.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.get_dev_status = kIllegalAddr;
        const std::vector<PeerPingTarget> peers = {{1, true, s1}};
        std::vector<void*> words;
        const PeerPingStatus st = alloc_peer_ping_words(peers, words, ops);
        check(!st.ok && st.code == kIllegalAddr, "setup failed get_device propagates error");
        check(ops.alloc_calls == 0 && ops.set_dev_calls == 0, "setup failed get_device skips set_device and malloc");
        check(ops.clear_calls == 0 && ops.last_error == kIllegalAddr, "setup failed get_device preserves last error");
        check(words.empty(), "setup failed get_device leaves words empty");
    }

    // 4. Setup failed cudaSetDevice(saved) restore propagates failure and cleans up words without clearing error.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.set_dev_fail_at[2] = kInvalidDev;   // call 1 = peer 1, call 2 = restore to 0
        const std::vector<PeerPingTarget> peers = {{1, true, s1}};
        std::vector<void*> words;
        const PeerPingStatus st = alloc_peer_ping_words(peers, words, ops);
        check(!st.ok && st.code == kInvalidDev, "setup failed restore propagates error");
        check(ops.clear_calls == 0 && ops.last_error == kInvalidDev, "setup failed restore preserves last error");
        check(words.empty() && ops.live_ptrs.empty(), "setup failed restore frees allocated words");
    }

    // 5. Setup failed set_device(peer) frees earlier peer words, restores lead device, preserves error.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.set_dev_fail_at[2] = kInvalidDev;   // call 1 = peer 1 ok, call 2 = peer 2 fails
        const std::vector<PeerPingTarget> peers = {{1, true, s1}, {2, true, s2}};
        std::vector<void*> words;
        const PeerPingStatus st = alloc_peer_ping_words(peers, words, ops);
        check(!st.ok && st.code == kInvalidDev, "setup failed peer select propagates error");
        check(ops.clear_calls == 0 && ops.last_error == kInvalidDev, "setup failed peer select preserves error");
        check(ops.current_dev == 0, "setup failed peer select restores lead device");
        check(words.empty() && ops.live_ptrs.empty() && ops.free_calls == 1, "setup failed peer select frees words");
    }

    // 6. Ping cudaMemsetAsync (700) + successful restore fails WITHOUT clearing last error and stops further pings.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.memset_status_by_dev[1] = kIllegalAddr;
        const std::vector<PeerPingTarget> peers = {{1, true, s1}, {2, true, s2}};
        const std::vector<void*> words = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000)};
        const PeerPingStatus st = ping_peer_words(peers, words, ops);
        check(!st.ok && st.code == kIllegalAddr, "ping fatal memset propagates 700");
        check(ops.clear_calls == 0 && ops.last_error == kIllegalAddr, "ping fatal memset preserves last error");
        check(ops.current_dev == 0, "ping fatal memset restores lead device");
        check(ops.ping_calls == 1, "ping fatal memset stops before second peer");
    }

    // 7. Ping failed restore propagates failure without clearing last error.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.set_dev_fail_at[2] = kInvalidDev;   // call 1 = peer 1, call 2 = restore to 0
        const std::vector<PeerPingTarget> peers = {{1, true, s1}};
        const std::vector<void*> words = {reinterpret_cast<void*>(0x1000)};
        const PeerPingStatus st = ping_peer_words(peers, words, ops);
        check(!st.ok && st.code == kInvalidDev, "ping failed restore propagates error");
        check(ops.clear_calls == 0 && ops.last_error == kInvalidDev, "ping failed restore preserves last error");
        check(!st.err.empty(), "ping failed restore provides error message");
    }

    // 8. Ping fatal memset AND failed restore keeps primary 700 code and records restore failure.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.memset_status_by_dev[1] = kIllegalAddr;
        ops.set_dev_fail_at[2] = kInvalidDev;
        const std::vector<PeerPingTarget> peers = {{1, true, s1}};
        const std::vector<void*> words = {reinterpret_cast<void*>(0x1000)};
        const PeerPingStatus st = ping_peer_words(peers, words, ops);
        check(!st.ok && st.code == kIllegalAddr, "ping dual failure keeps primary 700 code");
        check(st.err.find("cannot restore device") != std::string::npos, "ping dual failure reports restore error");
        check(ops.clear_calls == 0, "ping dual failure does not clear last error");
    }

    // 9. Ping failed get_device stops immediately without switching device or issuing pings.
    {
        FakeOps ops;
        ops.current_dev = 0;
        ops.get_dev_status = kIllegalAddr;
        const std::vector<PeerPingTarget> peers = {{1, true, s1}};
        const std::vector<void*> words = {reinterpret_cast<void*>(0x1000)};
        const PeerPingStatus st = ping_peer_words(peers, words, ops);
        check(!st.ok && st.code == kIllegalAddr, "ping failed get_device propagates error");
        check(ops.set_dev_calls == 0 && ops.ping_calls == 0, "ping failed get_device launches no work");
        check(ops.clear_calls == 0, "ping failed get_device does not clear last error");
    }

    // 10. Happy path skips non-direct, null-stream, and null-ptr entries and restores lead device.
    {
        FakeOps ops;
        ops.current_dev = 0;
        const std::vector<PeerPingTarget> peers = {
            {1, false, s1},   // non-direct
            {2, true, nullptr},   // null stream
            {3, true, s3},   // eligible, null word in ping
            {4, true, s2},   // eligible
        };
        std::vector<void*> words;
        const PeerPingStatus setup = alloc_peer_ping_words(peers, words, ops);
        check(setup.ok && ops.current_dev == 0 && ops.alloc_calls == 2, "happy setup allocates only eligible peers");
        check(words.size() == 4 && !words[0] && !words[1] && words[2] && words[3], "happy setup slot alignment");
        words[2] = nullptr;   // simulate skipped null ptr
        const PeerPingStatus ping = ping_peer_words(peers, words, ops);
        check(ping.ok && ops.current_dev == 0, "happy ping succeeds and restores lead device");
        check(ops.ping_calls == 1 && ops.pinged_devs[0] == 4 && ops.pinged_streams[0] == s2,
              "happy ping skips non-direct, null-stream, and null-ptr entries");
        check(ops.clear_calls == 0, "happy path never clears last error");
    }

    if (g_fail == 0) std::printf("mistral5_prompt_peer_ping_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
