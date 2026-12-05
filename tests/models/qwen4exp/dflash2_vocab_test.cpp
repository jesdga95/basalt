// tests/models/qwen4exp/dflash2_vocab_test.cpp - the DFlash 2 head's draft vocabulary: the head mode the planner and
// bind take for missing, malformed and valid lists (bind never screens where the planner reserved no screen), the lists
// bind refuses, and the context rows' uploads (a prompt noted while a copy is pending, the ring wrapping, a failed
// submission) - host only, the device copies played back in order.
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static std::string fixture(const std::string& name, const void* data, size_t bytes) {
    const std::string path = "dflash2_vocab_test_" + name + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        std::printf("FAIL   cannot write the fixture %s\n", path.c_str());
        ++failures;
        return path;
    }
    if (bytes > 0) std::fwrite(data, 1, bytes, f);
    std::fclose(f);
    return path;
}

static std::string fixture(const std::string& name, const std::vector<int32_t>& ids) {
    return fixture(name, ids.data(), ids.size() * 4);
}

// The planner's mode (the head's type unknown: q80 true) and bind's outcome for a list: Listed with the base read,
// Listed refused (load fails), or the mode bind takes without reading.
struct Outcome {
    Dflash2Head plan, bind;
    bool refused = false;
    int64_t n_base = 0;
};
static Outcome resolve(const FileRange& list, bool q80, bool rows, bool screen, int64_t n_vocab, int top_k) {
    const uint64_t bytes = list.empty() ? 0 : list.size();
    Outcome o;
    o.plan = dflash2_head_mode(bytes, true, rows, screen);
    o.bind = dflash2_head_mode(bytes, q80, rows, screen);
    if (o.bind == Dflash2Head::Listed) {
        std::vector<int32_t> base;
        std::string err;
        o.refused = !dflash2_read_list(list, n_vocab, top_k, base, err);
        o.n_base = (int64_t) base.size();
    }
    return o;
}

// Bind takes the screen only where the planner reserved it.
static bool budgeted(const Outcome& o) { return o.bind != Dflash2Head::Screen || o.plan == Dflash2Head::Screen; }

static void lists() {
    const int64_t nv = 5000;
    const int top = 16;
    std::vector<int32_t> valid;   // a base tier of 3,000 ascending ids, then an added tier from a lower id
    for (int32_t i = 0; i < 3000; ++i) valid.push_back(i + i / 3);
    for (int32_t i = 1; i < 500; i += 2) valid.push_back(i * 3 + 2);
    const FileRange ok_list(fixture("valid", valid));
    Outcome o = resolve(ok_list, true, true, true, nv, top);
    check(o.plan == Dflash2Head::Listed && o.bind == Dflash2Head::Listed && !o.refused && o.n_base == 3000,
          "a valid list: listed in the plan and at bind, its base tier read up to the first descent");

    o = resolve(FileRange(), true, true, true, nv, top);
    check(o.plan == Dflash2Head::Screen && o.bind == Dflash2Head::Screen, "no list: the screen, planned and bound");
    o = resolve(FileRange("dflash2_vocab_test_absent.bin"), true, true, true, nv, top);
    check(o.plan == Dflash2Head::Screen && o.bind == Dflash2Head::Screen, "a list file that cannot be read: the screen in both");
    o = resolve(FileRange(fixture("empty", nullptr, 0)), true, true, true, nv, top);
    check(o.plan == Dflash2Head::Screen && o.bind == Dflash2Head::Screen, "an empty list: the screen in both");
    o = resolve(ok_list, true, false, true, nv, top);
    check(o.plan == Dflash2Head::Screen && o.bind == Dflash2Head::Screen,
          "no tensor cores (or a width the rows kernel does not take): the screen in both");
    o = resolve(ok_list, false, true, true, nv, top);
    check(o.bind == Dflash2Head::Whole && budgeted(o), "a head other than Q8_0: every row, inside the plan");

    // malformed lists: planned as listed, refused at bind (the load fails), never a screen the plan did not hold
    const uint8_t five[5] = {1, 0, 0, 0, 2}, six[6] = {1, 0, 0, 0, 2, 0};
    struct Bad { const char* what; FileRange list; };
    std::vector<int32_t> dup = valid, neg = valid, past = valid, longer(nv + 1), few = {3, 7, 9}, edge = valid;
    dup[1200] = dup[1199];
    neg[0] = -1;
    past[2999] = (int32_t) nv;
    for (int64_t i = 0; i < nv + 1; ++i) longer[(size_t) i] = (int32_t) (i % nv);
    edge.insert(edge.begin() + 3000, edge[2999]);   // the added tier starts on the base's last id
    const Bad bad[] = {
        {"a 5-byte list", FileRange(fixture("five", five, sizeof(five)))},
        {"a 6-byte list", FileRange(fixture("six", six, sizeof(six)))},
        {"a repeated base id", FileRange(fixture("dup", dup))},
        {"a negative id", FileRange(fixture("neg", neg))},
        {"an id at n_vocab", FileRange(fixture("past", past))},
        {"more ids than the vocabulary", FileRange(fixture("longer", longer))},
        {"fewer base ids than the head's candidates", FileRange(fixture("few", few))},
        {"a repeat across the tiers' boundary", FileRange(fixture("edge", edge))},
    };
    for (const Bad& b : bad) {
        o = resolve(b.list, true, true, true, nv, top);
        const std::string what = std::string(b.what) + ": planned listed, refused at bind";
        check(o.plan == Dflash2Head::Listed && o.bind == Dflash2Head::Listed && o.refused && budgeted(o), what.c_str());
    }

    // every combination: bind's screen is always the plan's
    bool all = true;
    const uint64_t sizes[] = {0, 5, 12000};
    for (uint64_t b : sizes)
        for (int m = 0; m < 8; ++m) {
            Outcome x;
            const bool rows = (m & 1) != 0, screen = (m & 2) != 0, q80 = (m & 4) != 0;
            x.plan = dflash2_head_mode(b, true, rows, screen);
            x.bind = dflash2_head_mode(b, q80, rows, screen);
            all = all && budgeted(x);
        }
    check(all, "over every list size, head type and capability: bind screens only where the plan reserved the screen");
}

// The device's map of the context rows, written by played-back copies out of the staging.
struct Device {
    std::vector<int32_t> map = std::vector<int32_t>((size_t) Dflash2CtxRows::kRows, -1);
    void copy(const Dflash2CtxRows::Upload& u, const int32_t* stage) {
        for (int k = 0; k < u.spans; ++k)
            for (int64_t i = u.first[k]; i < u.first[k] + u.n[k]; ++i) map[(size_t) i] = stage[i];
    }
};

static bool same(const Device& d, const Dflash2CtxRows& r) {
    for (int64_t i = 0; i < Dflash2CtxRows::kRows; ++i)
        if (d.map[(size_t) i] != r.row(i)) return false;
    return true;
}

// Each row's token is marked as a context row, distinct, and no other token is.
static bool consistent(const Dflash2CtxRows& r, int64_t n_vocab) {
    std::vector<int> seen((size_t) n_vocab, 0);
    for (int64_t i = 0; i < Dflash2CtxRows::kRows; ++i) {
        const int32_t t = r.row(i);
        if (t < 0) continue;
        if (seen[(size_t) t]++ || r.scored(t) != 2) return false;
    }
    for (int32_t t = 0; t < n_vocab; ++t)
        if (r.scored(t) == 2 && !seen[(size_t) t]) return false;
    return true;
}

static void rows() {
    const int64_t nv = 20000, R = Dflash2CtxRows::kRows;
    std::vector<int32_t> base;
    for (int32_t i = 0; i < 100; ++i) base.push_back(i);
    Dflash2CtxRows r;
    r.reset(nv, base.data(), (int64_t) base.size());
    std::vector<int32_t> stage((size_t) R, 7777);
    Device dev;

    r.note(5);
    check(r.noted() == 0 && r.scored(5) == 1, "a listed token takes no row");
    std::vector<int32_t> a;   // a prompt of 1,000 distinct unlisted tokens, some repeated and some listed between them
    for (int32_t i = 0; i < 1000; ++i) {
        a.push_back(1000 + i);
        if (i % 7 == 0) a.push_back(3);
        if (i % 11 == 0) a.push_back(1000 + i / 2);
    }
    r.note_prompt(a.data(), (int64_t) a.size());
    check(r.noted() == Dflash2CtxRows::kPromptRows && r.scored(1999) == 2 && r.scored(1000) == 0 && consistent(r, nv),
          "a prompt takes its latest 768 unlisted tokens");

    // draft 1 stages the rows; its copy is queued but has not run when a second prompt arrives
    r.note(4000);
    const Dflash2CtxRows::Upload u1 = r.stage(stage.data());
    r.sent(u1);
    const std::vector<int32_t> at_u1(stage.begin(), stage.begin() + u1.n[0]);
    check(u1.spans == 1 && u1.first[0] == 0 && u1.n[0] == 769 && u1.upto == 769, "draft 1 stages rows 0 .. 768");
    std::vector<int32_t> b;
    for (int32_t i = 0; i < 900; ++i) b.push_back(8000 + i);
    r.note_prompt(b.data(), (int64_t) b.size());
    check(r.noted() == 769 + 768 && consistent(r, nv), "a second prompt wraps the ring (rows 769 .. 1023, then 0 .. 512)");
    const std::vector<int32_t> before = stage;
    const Dflash2CtxRows::Upload busy = r.stage(stage.data());
    check(busy.spans == 0 && stage == before && r.busy(), "the staging is not rewritten while draft 1's copy is pending");
    dev.copy(u1, stage.data());   // the stream reaches draft 1's copy now
    check(std::equal(at_u1.begin(), at_u1.end(), dev.map.begin()),
          "draft 1's copy delivers the rows as staged, not the second prompt's");
    r.released();

    // draft 2: the rows noted since draft 1's upload, across the ring's end
    r.note(4001);
    const Dflash2CtxRows::Upload u2 = r.stage(stage.data());
    r.sent(u2);
    check(u2.spans == 2 && u2.first[0] == 769 && u2.n[0] == R - 769 && u2.first[1] == 0 && u2.n[1] == 769 + 768 + 1 - R,
          "draft 2 stages the second prompt's rows and its anchor in two spans");
    dev.copy(u2, stage.data());
    r.released();
    check(same(dev, r), "after draft 2's copy the device's rows are the host's");

    // a failed submission: its rows are not marked sent, so the next draft stages them again
    std::vector<int32_t> c;
    for (int32_t i = 0; i < 300; ++i) c.push_back(12000 + i);
    r.note_prompt(c.data(), (int64_t) c.size());
    const Dflash2CtxRows::Upload lost = r.stage(stage.data());
    check(lost.spans >= 1, "rows staged for a submission that fails");
    r.released();   // the stream drained, nothing copied
    r.note(4002);
    const Dflash2CtxRows::Upload u3 = r.stage(stage.data());
    r.sent(u3);
    int64_t n3 = 0;
    for (int k = 0; k < u3.spans; ++k) n3 += u3.n[k];
    check(n3 == 301 && u3.upto == r.noted(), "the next draft stages the failed rows again with its anchor");
    dev.copy(u3, stage.data());
    r.released();
    check(same(dev, r), "after the retry the device's rows are the host's");

    // more rows noted than the ring holds between two uploads: the whole ring goes up once
    std::vector<int32_t> d;
    for (int32_t i = 0; i < 3000; ++i) d.push_back(15000 + (i % 2500));
    r.note_prompt(d.data(), (int64_t) d.size());
    for (int32_t t = 0; t < 1500; ++t) r.note(16000 + t + (t % 3 ? 0 : 2000));
    const Dflash2CtxRows::Upload u4 = r.stage(stage.data());
    r.sent(u4);
    int64_t n4 = 0;
    for (int k = 0; k < u4.spans; ++k) n4 += u4.n[k];
    dev.copy(u4, stage.data());
    r.released();
    check(n4 == R && same(dev, r) && consistent(r, nv), "rows past the ring's size: the whole ring, once, and the device matches");
    const Dflash2CtxRows::Upload none = r.stage(stage.data());
    check(none.spans == 0 && !r.busy(), "nothing noted since: no upload");

    // a prompt of new tokens, then tokens resident at entry: only the new ones take rows, and they survive
    Dflash2CtxRows m;
    m.reset(nv, base.data(), (int64_t) base.size());
    for (int32_t t = 1000; t < 1000 + R; ++t) m.note(t);
    std::vector<int32_t> mixed;
    for (int32_t t = 3000; t < 3768; ++t) mixed.push_back(t);
    for (int32_t t = 1000; t < 1000 + R; ++t) mixed.push_back(t);
    const int64_t at0 = m.noted();
    m.note_prompt(mixed.data(), (int64_t) mixed.size());
    bool kept = true;
    for (int32_t t = 3000; t < 3768; ++t) kept = kept && m.scored(t) == 2;
    check(m.noted() - at0 == Dflash2CtxRows::kPromptRows && kept && consistent(m, nv),
          "a prompt whose resident tokens follow its new ones: 768 rows taken, the new tokens kept");
}

int main() {
    std::printf("qwen4exp_dflash2_vocab_test:\n");
    lists();
    rows();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
