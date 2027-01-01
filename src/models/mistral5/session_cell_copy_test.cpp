// src/models/mistral5/session_cell_copy_test.cpp - CPU fault injection at the
// copy_cells_span/finish_copies boundary (session_cell_copy.hpp): a full
// Session save/restore needs a model and real cards, so this test wraps the
// CUDA runtime (GNU --wrap, as conversation_transfer_test does), fails a
// late enqueue, and checks that every started card is still drained and the
// first failure survives. The loop below mirrors save_park_cells and
// restore_cells: enqueue a card's spans, then drain_started_card
// unconditionally, and stop starting new cards only after that drain.
#include "models/mistral5/session_cell_copy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int copy_calls = 0, sync_calls = 0;
int fail_copy = 0, fail_sync = 0;  // 1-indexed call to fail; 0: never
std::vector<uintptr_t> sync_streams;

void reset_faults() {
    copy_calls = sync_calls = fail_copy = fail_sync = 0;
    sync_streams.clear();
}

cudaStream_t fake_stream(int card) { return reinterpret_cast<cudaStream_t>((uintptr_t) 0x1000 + (uintptr_t) card); }

}  // namespace

extern "C" cudaError_t __wrap_cudaMemcpy2DAsync(void* dst, size_t dst_pitch, const void* src, size_t src_pitch,
                                                size_t width, size_t height, enum cudaMemcpyKind kind,
                                                cudaStream_t) {
    if (++copy_calls == fail_copy) return cudaErrorInvalidValue;
    for (size_t y = 0; y < height; ++y) {
        const uint8_t* s = static_cast<const uint8_t*>(src) + y * src_pitch;
        uint8_t* d = static_cast<uint8_t*>(dst) + y * dst_pitch;
        if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyHostToDevice) std::memcpy(d, s, width);
        else
            std::memcpy(const_cast<uint8_t*>(s), d, width);  // never used here; keep the wrapper total
    }
    return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    sync_streams.push_back(reinterpret_cast<uintptr_t>(stream));
    return ++sync_calls == fail_sync ? cudaErrorUnknown : cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGetDeviceCount(int* count) {
    *count = 0;  // no device: any_integrated_device() is false
    return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }

using namespace basalt::models::mistral5;

namespace {

int fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++fail;
}

constexpr int kRows = 3, kPitch = 16;

// A host image and a card range of the same shape, filled with a byte pattern
// that identifies its offset, so a copy that lands in the wrong place shows.
struct Fixture {
    basalt::core::ConversationBuffer buf;
    std::vector<uint8_t> dev;
    std::vector<CardCellSpan> spans;  // card 0: sparse-attention, then the MTP span

    Fixture() {
        buf.resize((size_t) kRows * kPitch);
        buf.visit(0, buf.size(), [](uint8_t* p, size_t n, size_t at) -> bool {
            for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) (at + i);
            return true;
        });
        dev.assign((size_t) kRows * kPitch, 0);
        spans = {{0, 0, 8}, {8, 8, 8}};
    }
};

bool image_matches_dev(const Fixture& f) {
    std::vector<uint8_t> got(f.buf.size());
    if (!f.buf.read(got.data(), 0, got.size())) return false;
    return got == f.dev;
}

bool copy_span(Fixture& f, const CardCellSpan& sp, bool to_host, int card) {
    if (to_host)
        return copy_cells_span<true>(f.buf, f.dev.data(), kRows, kPitch, kPitch, sp, fake_stream(card));
    return copy_cells_span<false>(f.buf, f.dev.data(), kRows, kPitch, kPitch, sp, fake_stream(card));
}

void test_successful_spans_both_directions() {
    Fixture f;
    reset_faults();
    std::vector<uint8_t> want((size_t) kRows * kPitch);
    for (size_t i = 0; i < want.size(); ++i) want[i] = (uint8_t) i;
    f.dev = want;  // device holds the pattern; the image starts zeroed
    f.buf.visit(0, f.buf.size(), [](uint8_t* p, size_t n, size_t) -> bool {
        std::fill(p, p + n, 0);
        return true;
    });
    bool ok = true;
    for (const CardCellSpan& sp : f.spans) ok = copy_span(f, sp, true, 0) && ok;
    drain_started_card(true, fake_stream(0), ok);
    check(ok && sync_streams == std::vector<uintptr_t>{reinterpret_cast<uintptr_t>(fake_stream(0))},
          "device-to-host spans drain the started card once");
    check(image_matches_dev(f) && f.dev == want, "device-to-host spans land the image bytes");

    reset_faults();
    std::fill(f.dev.begin(), f.dev.end(), 0);
    ok = true;
    for (const CardCellSpan& sp : f.spans) ok = copy_span(f, sp, false, 0) && ok;
    drain_started_card(false, fake_stream(0), ok);
    check(ok && sync_streams.size() == 1 && image_matches_dev(f), "host-to-device spans drain and land");
}

void test_late_enqueue_failure_drains_started_cards() {
    Fixture f;
    reset_faults();
    fail_copy = 2;  // card 0's span lands, card 1's span fails
    bool ok = true;
    // One span per card, three cards: mirrors the save/restore loops.
    for (int c = 0; c < 3 && ok; ++c) {
        if (!copy_span(f, f.spans[0], true, c)) ok = false;
        drain_started_card(true, fake_stream(c), ok);
    }
    check(!ok && copy_calls == 2, "a late enqueue failure is reported");
    check(sync_streams == std::vector<uintptr_t>({reinterpret_cast<uintptr_t>(fake_stream(0)),
                                                 reinterpret_cast<uintptr_t>(fake_stream(1))}),
          "the failed card is drained and the unstarted card is not started");
}

void test_card0_mtp_span_failure_drains() {
    Fixture f;
    reset_faults();
    fail_copy = 2;  // sparse-attention span lands, the separate MTP span fails
    bool ok = true;
    for (const CardCellSpan& sp : f.spans) {
        if (!copy_span(f, sp, true, 0)) {
            ok = false;
            break;
        }
    }
    drain_started_card(true, fake_stream(0), ok);
    check(!ok && sync_streams.size() == 1, "card 0 drains after its MTP span fails");
}

void test_drain_failure_preserves_first_failure() {
    reset_faults();
    bool ok = false;  // an earlier enqueue already failed
    fail_sync = 1;
    const bool keep = drain_started_card(true, fake_stream(0), ok);
    check(!keep && !ok && sync_streams.size() == 1, "drain still runs after an enqueue failure and keeps it");
    reset_faults();
    ok = true;
    fail_sync = 1;
    check(!drain_started_card(false, fake_stream(1), ok) && !ok && sync_streams.size() == 1,
          "a drain failure on its own reports failure");
}

}  // namespace

int main() {
    test_successful_spans_both_directions();
    test_late_enqueue_failure_drains_started_cards();
    test_card0_mtp_span_failure_drains();
    test_drain_failure_preserves_first_failure();
    return fail ? 1 : 0;
}
