// tests/models/deepseek41/dspine2_rows_test.cpp - which drafter a start runs, how many drafts a block makes, and which
// rows and ids of a prompt read or a decode window reach the DSpine2 drafter. A mock stands in for the drafter.
#include "models/deepseek41/dspine2_rows.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

constexpr int kLayers = 40;

// Keeps which position each ring slot holds, as the drafter's own window does.
struct MockDrafter {
    std::vector<int64_t> pos = std::vector<int64_t>((size_t) kWindowSlots, -1);
    const int32_t* idx32 = nullptr;
    const int32_t* idx36 = nullptr;

    void commit(const Dspine2StepInput& in) {
        for (int64_t p = in.pos0; p < in.pos0 + in.n_rows; ++p) pos[(size_t) (p % kWindowSlots)] = p;
        idx32 = in.d_idx32;
        idx36 = in.d_idx36;
    }
    bool holds(int64_t lo, int64_t hi) const {
        for (int64_t p = lo; p < hi; ++p)
            if (pos[(size_t) (p % kWindowSlots)] != p) return false;
        return true;
    }
};

struct Rows {
    float aux = 0.0f, hl40 = 0.0f;
    std::vector<int32_t> i32 = std::vector<int32_t>((size_t) kMaxT * kTopK);
    std::vector<int32_t> i36 = std::vector<int32_t>((size_t) kMaxT * kTopK);
    bool take(Dspine2StepInput& in, int64_t pos0, int n, int64_t upto, int idx_row) const {
        return dspine2_take(in, 0, pos0, n, upto, idx_row, &aux, &hl40, i32.data(), i36.data(), nullptr);
    }
};

// A prompt read in chunks, its rows past the skip layer cut as prefill.cpp cuts them: the drafter ends with the whole
// window before the stop.
void prompt_carry(const std::vector<int>& chunks, int skip_layer) {
    int64_t stop = 0, pos0 = 0;
    for (int T : chunks) stop += T;
    const int64_t below = skip_layer > 0 ? prefillp::far_below(stop, kLayers, skip_layer, kWindow) : 0;
    Rows rows;
    MockDrafter d;
    for (int T : chunks) {
        const int cut = (int) std::clamp<int64_t>(below - pos0, 0, T);
        const int q = std::min(T - cut, kWindow);
        Dspine2StepInput in;
        const bool any = rows.take(in, pos0 + T - q, q, pos0 + T, q - 1);   // as chunk_done: the last row's ids in slot 0
        CHECK(any == (q > 0));
        if (any) {
            d.commit(in);
            CHECK(d.idx32 == rows.i32.data() && d.idx36 == rows.i36.data());
        }
        pos0 += T;
    }
    CHECK(d.holds(std::max<int64_t>(stop - kWindow, 0), stop));
}

std::string section(const DrafterChoice& c, bool want_refused, bool want_note) {
    std::string note;
    bool refused = false;
    const std::string s = drafter_section(c, note, refused);
    CHECK(refused == want_refused);
    CHECK(note.empty() != want_note);
    return s;
}

void choices() {
    DrafterChoice both;
    both.dspine2 = both.dspark = true;
    CHECK(section(both, false, false) == "dspine2/gguf");
    DrafterChoice c = both;
    c.name = "dspark";
    CHECK(section(c, false, false) == "dspark/gguf");
    c.name = "dspine2";
    CHECK(section(c, false, false) == "dspine2/gguf");
    // a start DSpine2 cannot run on: DSpark by default, a refusal when it was asked for
    for (int k = 0; k < 4; ++k) {
        c = both;
        (k == 0 ? c.fp8 : k == 1 ? c.main_card : c.matrices) = false;
        if (k == 3) c.matrices = true, c.split = true;
        CHECK(section(c, false, true) == "dspark/gguf");
        c.dspark = false;
        CHECK(section(c, false, true).empty());
        c.name = "dspine2";
        CHECK(section(c, true, true).empty());
    }
    // the matrices it reads: BF16, Q8_0, Q6_K and Q5_K token tables, BF16 and Q6_K output matrices
    for (int type : {30, 8, 14, 13}) CHECK(dspine2_reads_table(type));
    CHECK(dspine2_reads_head(30) && dspine2_reads_head(14) && !dspine2_reads_head(8) && !dspine2_reads_head(13));
    CHECK(!dspine2_reads_table(0) && !dspine2_reads_table(46) && !dspine2_reads_head(-1));
    DrafterChoice none;
    CHECK(section(none, false, false).empty());
    none.name = "dspark";
    CHECK(section(none, true, true).empty());
    none.name = "dspine2";
    CHECK(section(none, true, true).empty());
    DrafterChoice old;
    old.dspark = true;
    CHECK(section(old, false, false) == "dspark/gguf");
}

}  // namespace

int main() {
    choices();
    CHECK(dspine2_session_bytes(5120) == 128ull * 5 * 5120 * 4 + 2ull * kMaxT * 512 * 4);
    CHECK(std::fabs(dspine2_draft_temp(0.5f) - 0.4f) < 1e-6f && dspine2_draft_temp(0.0f) == 0.0f);
    CHECK(dspine2_n_out(0, 7) == 5 && dspine2_n_out(2, 7) == 5 && dspine2_n_out(6, 7) == 6 && dspine2_n_out(12, 7) == 7);
    CHECK(dspine2_n_out(2, 3) == 3);

    for (int skip : {0, 20}) {
        prompt_carry({1000, 30}, skip);
        prompt_carry({4096, 1}, skip);
        prompt_carry({4096, 4096, 700}, skip);
        prompt_carry({60}, skip);
    }

    // a decode window of 6 with 2 drafts accepted: rows 0..2, and row 2's ids
    Rows rows;
    Dspine2StepInput in;
    CHECK(rows.take(in, 500, 6, 503, 0));
    CHECK(in.pos0 == 500 && in.n_rows == 3);
    CHECK(in.d_idx32 == rows.i32.data() + 2 * kTopK && in.d_idx36 == rows.i36.data() + 2 * kTopK);
    CHECK(!rows.take(in, 500, 6, 500, 0));   // nothing accepted
    CHECK(!rows.take(in, 500, 6, 400, 0));   // rewound past the window
    CHECK(!rows.take(in, 500, 0, 506, 0));   // nothing pending
    CHECK(rows.take(in, 500, 6, 900, 0) && in.n_rows == 6);
    // a prompt chunk keeps its last row's ids only: a cut before it has none
    CHECK(rows.take(in, 500, 6, 503, 5) && in.d_idx32 == nullptr && in.d_idx36 == nullptr);

    if (g_fail) return 1;
    std::printf("ds41_dspine2_rows_test: ok\n");
    return 0;
}
