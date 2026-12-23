#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <algorithm>
#include <cstdio>

using basalt::core::Dflash2Drafter;
using basalt::core::bind_batch_drawn_row;
using basalt::kernels::CandidateDraw;
using basalt::kernels::SamplerParams;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL   %s\n", what);
        ++failures;
    }
}

constexpr int slots = Dflash2Drafter::kBatchSlots, drafts = 7, top = 16, stride = drafts * top;

void sampled_windows() {
    using basalt::core::DraftCumTable;
    const auto pick = [](const float* p, int n, int cap, float scale) {
        return Dflash2Drafter::sampled_window(p, n, cap, DraftCumTable::Dflash2, scale);
    };
    const float high[] = {1, 1, 1, 1, 1, 1, 1}, low[] = {0, 0, 0}, mixed[] = {0, 1};
    check(pick(nullptr, 0, 8, 1.f) == 1, "anchor alone without drafts");
    check(pick(high, 7, 8, 1.f) == 8, "all seven high-confidence drafts");
    check(pick(high, 7, 4, 1.f) == 4, "cap bounds the prefix");
    check(pick(high, 2, 8, 1.f) == 3, "stop at the available drafts");
    check(pick(low, 3, 8, 1.f) == 2, "short low-confidence prefix");
    check(pick(low, 3, 8, 1.2f) == 1, "higher cost can favor the anchor alone");
    check(pick(mixed, 2, 8, 1.2f) == 3, "a later prefix can recover the setup cost");
}

void plans() {
    const auto taps = Dflash2Drafter::prompt_taps();
    constexpr int ld = 5 * 2048;
    check(taps.scratch_rows == 256 && taps.rows == 2048, "prompt scratch is chunked but taps span the full prompt chunk");
    check(taps.device_bytes(ld) == 40ULL << 20, "plan and device fallback include every prompt tap row");
    check(taps.device_bytes(ld, true) == 0, "mapped prompt taps consume no device buffer");
    int all[slots];
    for (int i = 0; i < slots; ++i) all[i] = i;
    check(Dflash2Drafter::batch_plan_valid(all, slots), "all physical slots");
    for (int i = 0; i <= slots; ++i)
        check(Dflash2Drafter::bank_offset(i, drafts, top) == (size_t) i * stride, "disjoint slot and solo banks");
    for (int count : {-1, 0, slots + 1})
        check(!Dflash2Drafter::batch_plan_valid(all, count), "invalid count");
    for (int bad : {-1, slots, 0}) {
        all[slots - 1] = bad;
        check(!Dflash2Drafter::batch_plan_valid(all, slots), "invalid or repeated slot");
    }
}

void interleaved(const int* first, int nfirst, const int* next, int nnext) {
    int32_t ids[(slots + 1) * stride] = {};
    float p[(slots + 1) * stride] = {};
    CandidateDraw draw;
    draw.temperature = 1.0f;
    const auto launch = [&](const int* group, int count, int tag) {
        for (int i = 0; i < count; ++i) {
            Dflash2Drafter::bind_draw_bank(draw, group, i, drafts, top, ids, p);
            std::fill_n(draw.q_ids, stride, tag + i);
            std::fill_n(draw.q_p, stride, (float) (tag + i));
        }
    };
    launch(first, nfirst, 10);
    launch(next, nnext, 20);   // both groups have a compact row zero
    launch(nullptr, 1, 30);
    check(draw.q_ids == ids + slots * stride && draw.q_p == p + slots * stride, "solo writes its own bank");
    draw.temperature = 0.0f;
    Dflash2Drafter::bind_draw_bank(draw, first, 0, drafts, top, ids, p);
    check(!draw.q_ids && !draw.q_p, "a non-drawn row has no proposal outputs");
    const size_t off = Dflash2Drafter::bank_offset(0, drafts, top);
    check(std::count(ids + off, ids + off + stride, 10) == stride &&
          std::count(p + off, p + off + stride, 10.0f) == stride, "slot zero retains its entire proposal until verify");
}

bool cleared(const SamplerParams& sp) {
    return sp.n_drawn == 0 && !sp.drafts && !sp.q_ids && !sp.q_p && sp.q_n == 0;
}

void rows() {
    int32_t tokens[8] = {}, ids[stride] = {};
    float p[stride] = {};
    SamplerParams slot;
    slot.n_drawn = drafts;
    slot.q_n = top;
    slot.q_ids = ids;
    slot.q_p = p;
    int t = 0;
    for (int n : {3, 1, 4}) {
        for (int j = 0; j < n; ++j, ++t) {
            SamplerParams sp = slot;
            bind_batch_drawn_row(sp, t, j, n, tokens);
            if (j + 1 == n) check(cleared(sp), "bonus and single-row segments have no proposal");
            else check(sp.n_drawn == 1 && sp.drafts == tokens + t + 1 && sp.q_ids == ids + j * top &&
                       sp.q_p == p + j * top && sp.q_n == top, "next staged token and segment-local q row");
        }
    }
    const auto disarmed = [&](SamplerParams sp) {
        sp.drafts = tokens;
        bind_batch_drawn_row(sp, 5, 1, 4, tokens);
        return cleared(sp);
    };
    SamplerParams sp = slot;
    sp.q_ids = nullptr;
    check(disarmed(sp), "missing proposal ids");
    sp = slot;
    sp.q_p = nullptr;
    check(disarmed(sp), "missing proposal probabilities");
    sp = slot;
    sp.q_n = 0;
    check(disarmed(sp), "empty proposal row");
    sp = slot;
    sp.n_drawn = 1;
    check(disarmed(sp), "row beyond the drawn prefix");
}
}  // namespace

int main() {
    const int even[] = {0, 2}, odd[] = {1, 3};
    const int group[] = {0, 1, 2}, ready[] = {1, 2};
    sampled_windows();
    plans();
    interleaved(even, 2, odd, 2);
    interleaved(group, 3, ready, 2);
    rows();
    return failures != 0;
}
