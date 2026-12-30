// tests/core/conversation_kv_stream_geometry_test.cpp - the shared streamed K/V restore driver's
// validation-before-first-write, checkable with no device present (label: cpu).
//
// Every rejection below fires in the driver's validation loop before the first destination write and
// before any device is probed, so none of them needs a CUDA device: with CUDA_VISIBLE_DEVICES="" the
// entry cudaGetDevice fails harmlessly, the probe is only reached for a part with bytes != 0 that
// passed every earlier guard, and drain_devices() iterates the (empty) device set. The all-parts-empty
// table reaches kv.read() and returns true on a device-less host.
//
// Deliberately NOT here: anything that reaches the sink. The sink selects a device
// (DeviceRestore::select), so bounds checks, strided landing, mid-delivery failure, two-device drain
// and the throwing-reader prefix stay in the GPU tests: test_strided / test_rejected_before_any_write /
// test_mid_delivery_failure / test_two_devices in conversation_kv_stream_test.cpp and the mid-delivery
// refusal in mistral5_cells_stream_test.cpp. Do not re-add them here.
//
// Scope: CI gets a guard on the validation matrix and the empty-table path. It does not cover strided
// landing, the drain, device restoration, or the throw path - those remain hand-run on hardware.
#include "basalt/core/conversation_kv_stream.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

// Declares sizes without owning the memory, and records whether the driver ever entered the read.
// A real FakeKvRead's bytes() is data[l][p].size(), which cannot express the overflow sizes below.
class DeclaredKvRead final : public ConversationKvRead {
public:
    std::vector<std::array<uint64_t, 5>> sizes;
    size_t entered = 0;
    bool verdict = true;
    size_t layers() const override { return sizes.size(); }
    uint64_t bytes(size_t l, int p) const override { return sizes[l][p]; }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        ++entered;
        (void) sink;
        (void) error;
        return verdict;  // never delivers: a reaching-the-sink case is a GPU case
    }
};

ConversationKvPart part(void* dst, uint64_t bytes, uint64_t page = 0, uint64_t stride = 0, int device = 0) {
    return ConversationKvPart{dst, bytes, page, stride, device};
}

ConversationKvLayer empty_layer() {
    ConversationKvLayer l;
    l.parts.fill(ConversationKvPart{});
    return l;
}

std::vector<uint8_t> canary(size_t n = 64) { return std::vector<uint8_t>(n, 0xA5); }

bool all_a5(const std::vector<uint8_t>& v) {
    for (const uint8_t b : v)
        if (b != 0xA5) return false;
    return true;
}

void expect_reject(const char* name, DeclaredKvRead& kv, const std::vector<ConversationKvLayer>& layers,
                   const std::vector<const std::vector<uint8_t>*> canaries, const char* want_in_error = nullptr) {
    std::string error;
    check(!conversation_kv_stream_restore(kv, layers, error), name);
    check(!error.empty(), "rejection carries a reason");
    if (want_in_error) check(error.find(want_in_error) != std::string::npos, "rejection names the guard");
    check(kv.entered == 0, "read was never entered");
    for (const auto* c : canaries) check(all_a5(*c), "canary untouched");
}

}  // namespace

int main() {
    // 1. Layer count differs, both directions: rejected before any other check.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{}, std::array<uint64_t, 5>{}};
        auto c = canary();
        expect_reject("layer count: read has 2, table has 1", kv, {empty_layer()}, {&c}, "layer count differs");
    }
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{}};
        auto c = canary();
        expect_reject("layer count: read has 1, table has 2", kv, {empty_layer(), empty_layer()}, {&c},
                      "layer count differs");
    }
    // 2. Payload smaller than destination (read 8, destination 9).
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{8, 0, 0, 0, 0}};
        auto c = canary();
        auto layer = empty_layer();
        layer.parts[0] = part(c.data(), 9);
        expect_reject("payload smaller than destination", kv, {layer}, {&c}, "payload size differs");
    }
    // 3. Payload larger than destination (read 8, destination 7): the size check is an equality,
    // so both directions must fail.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{8, 0, 0, 0, 0}};
        auto c = canary();
        auto layer = empty_layer();
        layer.parts[0] = part(c.data(), 7);
        expect_reject("payload larger than destination", kv, {layer}, {&c}, "payload size differs");
    }
    // 4. Declared bytes with no destination.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{0, 8, 0, 0, 0}};
        auto c = canary();
        auto layer = empty_layer();
        layer.parts[1] = part(nullptr, 8);
        expect_reject("declared part with no destination", kv, {layer}, {&c}, "has no destination");
    }
    // 5. Page larger than stride.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{4096, 0, 0, 0, 0}};
        auto c = canary();
        auto layer = empty_layer();
        layer.parts[0] = part(c.data(), 4096, /*page=*/4096, /*stride=*/1024);
        expect_reject("page larger than stride", kv, {layer}, {&c}, "stride is smaller than its page");
    }
    // 6. First overflow guard: bytes > UINT64_MAX - (page - 1).
    //    page = 0x8000000000000000, stride = 0xffffffffffffffff, bytes = 0x8000000000000001:
    //    threshold = 0xffffffffffffffff - 0x7fffffffffffffff = 0x8000000000000000 < bytes, so the
    //    first guard fires. page < stride and page != stride, so the page/stride guard and the
    //    contiguous branch cannot shadow it. dst is a real canary so the destination guard cannot
    //    shadow it either.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{0x8000000000000001ULL, 0, 0, 0, 0}};
        auto c = canary();
        auto layer = empty_layer();
        layer.parts[0] = part(c.data(), 0x8000000000000001ULL, /*page=*/0x8000000000000000ULL,
                              /*stride=*/0xffffffffffffffffULL);
        expect_reject("strided extent overflows, first guard", kv, {layer}, {&c}, "strided extent overflows");
    }
    // 7. Second overflow guard: (pages - 1) > (UINT64_MAX - page) / stride.
    //    page = 0x1000000000000 (2^48), stride = 0x8000000000000000, bytes = 0xffff000000000000:
    //    first guard threshold = 0xffffffffffffffff - 0x0ffffffffffff = 0xffff000000000000, and
    //    bytes == threshold, so guard 1 does NOT fire (it is a strict >). pages = bytes / page =
    //    0xffff (remainder 0), rhs = (UINT64_MAX - page) / stride = 1, and 0xfffe > 1, so the
    //    second guard fires. page < stride and page != stride, as in case 6.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{0xffff000000000000ULL, 0, 0, 0, 0}};
        auto c = canary();
        auto layer = empty_layer();
        layer.parts[0] = part(c.data(), 0xffff000000000000ULL, /*page=*/0x1000000000000ULL,
                              /*stride=*/0x8000000000000000ULL);
        expect_reject("strided extent overflows, second guard", kv, {layer}, {&c}, "strided extent overflows");
    }
    // 8. All parts empty: the read is entered, nothing is probed or written, and the driver
    //    returns true with no device present.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{}};
        std::string error;
        check(conversation_kv_stream_restore(kv, {empty_layer()}, error), "all-empty table restores");
        check(error.empty(), "all-empty restore has no error");
        check(kv.entered == 1, "all-empty restore entered the read once");
    }
    // 9. Same table, read fails: still false, with a reason synthesised by the driver.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{}};
        kv.verdict = false;
        std::string error;
        check(!conversation_kv_stream_restore(kv, {empty_layer()}, error), "failing read on empty table fails");
        check(!error.empty(), "failing read on empty table carries a reason");
        check(kv.entered == 1, "failing read on empty table entered the read once");
    }
    // 10. Mixed table: one valid zero-byte part, one bad part in the second layer. The whole
    //     table is rejected before any write, so every canary stays untouched.
    {
        DeclaredKvRead kv;
        kv.sizes = {std::array<uint64_t, 5>{0, 0, 0, 0, 0}, std::array<uint64_t, 5>{0, 0, 8, 0, 0}};
        auto c0 = canary();
        auto c1 = canary();
        auto l0 = empty_layer();
        l0.parts[0] = part(c0.data(), 0);
        auto l1 = empty_layer();
        l1.parts[2] = part(c1.data(), 7);
        expect_reject("one bad part rejects the whole table", kv, {l0, l1}, {&c0, &c1}, "payload size differs");
    }
    std::printf("conversation_kv_stream_geometry_test: %d checks passed\n", checks);
    return 0;
}
