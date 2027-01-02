// tests/program/script_guard_grammar_test.cpp - end-to-end CPU tests for ScriptGuard + grammar::Guard interaction
// across both Request::decode_loop (solo) and Runtime::slot_window_accept (batch slot).
#include "decode_loop.hpp"
#include "slot_window.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace basalt::program;
using namespace basalt::program::serve;

namespace {

int g_fail = 0;
int g_bad_row = -1;       // the row whose scores are all g_bad_score (-1: none)
float g_bad_score = NAN;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

// Compact byte-level vocabulary spanning JSON syntax, ASCII, ambiguous 0xE3 lead, and UTF-8 continuations:
enum Tok : int32_t {
    kQuote = 0,        // "\""
    kLBrace = 1,       // "{"
    kRBrace = 2,       // "}"
    kColon = 3,        // ":"
    kA = 4,            // "a" (Latin)
    kOk = 5,           // "ok" (Latin)
    kE3 = 6,           // "\xE3" (ambiguous 3-byte lead)
    kKanaCont = 7,     // "\x81\x82" (E3 81 82 -> あ, Kana)
    kCjkCont = 8,      // "\x90\x80" (E3 90 80 -> 㐀, CJK Ext-A)
    kHangulCont = 9,   // "\x84\xB1" (E3 84 B1 -> ㄱ, Hangul Jamo)
    kKanaB2 = 10,      // "\x81" (E3 81 -> Kana byte 2)
    kKanaB3 = 11,      // "\x82" (byte 3 of あ)
    kCjk = 12,         // "中" (complete CJK)
    kNewline = 13,     // "\n" (illegal inside JSON string)
    kNeutralCont = 14, // "\x88\x80" (E3 88 80 -> ㈀ U+3200, valid UTF-8, unguarded script 0)
    kThinkOpen = 15,   // "<think>"
    kThinkClose = 16,  // "</think>"
    kEos = 17,         // end token
    kVocabSize = 18,
};

struct VocabFixture {
    std::optional<grammar::PackVocab> pack;
    std::shared_ptr<ScriptVocab> sv;

    VocabFixture() {
        std::vector<std::string> bytes(kVocabSize);
        bytes[kQuote] = "\"";
        bytes[kLBrace] = "{";
        bytes[kRBrace] = "}";
        bytes[kColon] = ":";
        bytes[kA] = "a";
        bytes[kOk] = "ok";
        bytes[kE3] = "\xE3";
        bytes[kKanaCont] = "\x81\x82";
        bytes[kCjkCont] = "\x90\x80";
        bytes[kHangulCont] = "\x84\xB1";
        bytes[kKanaB2] = "\x81";
        bytes[kKanaB3] = "\x82";
        bytes[kCjk] = "中";
        bytes[kNewline] = "\n";
        bytes[kNeutralCont] = "\x88\x80";
        bytes[kThinkOpen] = "<think>";
        bytes[kThinkClose] = "</think>";
        bytes[kEos] = "";

        std::vector<int32_t> ends = {kEos};
        grammar::PackVocab pv;
        pv.vocab = std::make_shared<const grammar::Vocab>(bytes, ends);
        pv.think_open = kThinkOpen;
        pv.think_close = kThinkClose;
        pack = std::move(pv);
        sv = std::make_shared<ScriptVocab>();
        sv->build(*pack->vocab);
    }
};

struct ResampleLog {
    int row = -1;
    bool masked = false;
    bool has_bias = false;
    std::vector<float> bias;
    int32_t returned = -1;
};

struct ResampleStep {
    int32_t tok = -1;
    bool require_allowed = true;
};

struct WindowScript {
    std::vector<int32_t> drafts;   // window[1..T-1]
    std::vector<int32_t> picks;    // out[0..T-1]
};

bool mask_allows(const uint32_t* allow_mask, int32_t tok) {
    if (allow_mask == nullptr) return true;
    return ((allow_mask[(size_t) tok >> 5] >> (unsigned) ((uint32_t) tok & 31u)) & 1u) != 0u;
}

struct ResampleOracle {
    std::vector<ResampleStep> plan;
    size_t idx = 0;
    std::vector<ResampleLog> logs;

    bool draw(int row, const uint32_t* allow_mask, const float* bias, int32_t& tok, std::string& err) {
        if (idx >= plan.size()) {
            err = "unexpected resample_row call";
            return false;
        }
        const ResampleStep step = plan[idx++];
        ResampleLog entry;
        entry.row = row;
        entry.masked = allow_mask != nullptr;
        entry.has_bias = bias != nullptr;
        if (bias != nullptr) entry.bias.assign(bias, bias + kVocabSize);
        if (step.require_allowed && !mask_allows(allow_mask, step.tok)) {
            err = "planned token not permitted by grammar mask";
            return false;
        }
        tok = step.tok;
        entry.returned = tok;
        logs.push_back(std::move(entry));
        return true;
    }
};

struct FakeSlotSession final : basalt::model::ModelSession {
    ResampleOracle* oracle = nullptr;
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        std::string err;
        if (oracle == nullptr || !oracle->draw(row, allow_mask, bias, token, err))
            return {basalt::model::Status::Error, err};
        return {};
    }
    basalt::model::Result copy_logits(int row, float* out) override {
        for (int i = 0; i < kVocabSize; ++i) out[i] = row == g_bad_row ? g_bad_score : -(float) i;
        return {};
    }
};

struct TestRuntime final : Runtime {
    FakeSlotSession sess{};

    TestRuntime(CommonOptions& opts, basalt::core::ModelFile& mf, std::string& err_s, const int64_t& nv,
                std::optional<grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    bool enc_command(const std::string&) override { return true; }
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

struct SoloTestRequest final : Request {
    struct Backend {
        static constexpr bool kSpeculates = true;
        struct TierStep {
            explicit TierStep(Backend&) {}
            void before_window(int, int, bool) {}
            void after_commit() {}
            void finish() {}
            bool ok() const { return true; }
        };

        SoloTestRequest& q;
        std::vector<WindowScript> windows;
        size_t widx = 0;
        ResampleOracle oracle;
        std::vector<int32_t> emitted;

        Flow decode_begin() { return Flow::proceed; }
        void seed_tiers() {}
        int max_verify_window() const { return 8; }
        int max_lookup_window() const { return 8; }
        int max_greedy_lookup_window() const { return max_lookup_window(); }
        void decode_state_begin() {}
        void decode_stats_begin() {}
        int draft_window() const {
            if (widx >= windows.size()) return 1;
            return (int) windows[widx].drafts.size() + 1;
        }
        void lookup_window(int&, bool&, int&) {}
        void fill_drafts(int T, bool) {
            if (widx >= windows.size()) return;
            for (int i = 1; i < T && (size_t) (i - 1) < windows[widx].drafts.size(); ++i)
                q.window[(size_t) i] = windows[widx].drafts[(size_t) (i - 1)];
        }
        bool window_held() const { return true; }
        bool is_tree_draft() const { return false; }
        int max_window() const { return 8; }
        int64_t most_rows() const { return 8; }
        int grammar_extend_limit(int, bool, int) const { return 0; }
        bool can_grammar_draft() const { return false; }
        void note_grammar_draft(bool, bool) {}
        int before_window(int, int64_t) { return widx < windows.size() ? 0 : 1; }
        int32_t* history_stage() { return nullptr; }
        void upload_history(int) {}
        void mark_before_run() {}
        bool window_parts(basalt::core::WindowParts&) const { return false; }
        bool run_window(int T, int, int&) {
            if (widx >= windows.size()) return false;
            const auto& picks = windows[widx].picks;
            for (int i = 0; i < T && (size_t) i < picks.size(); ++i) q.outv[(size_t) i] = picks[(size_t) i];
            ++widx;
            return true;
        }
        bool take_held(int) { return false; }
        bool window_failed() const { return false; }
        bool window_refused() const { return false; }
        const char* window_error() const { return ""; }
        void relax_note_forced(int) {}
        int accept_drafts(int T) const {
            int a = 0;
            while (a < T - 1 && q.window[(size_t) a + 1] == q.outv[(size_t) a]) ++a;
            return a;
        }
        bool can_continue_after_redraw(bool greedy) const { return greedy; }
        bool resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok,
                          std::string& err) {
            return oracle.draw(row, allow_mask, bias, tok, err);
        }
        bool copy_logits(int row, float* out) {
            for (int i = 0; i < kVocabSize; ++i) out[i] = row == g_bad_row ? g_bad_score : -(float) i;
            return true;
        }
        bool row_logprobs(int, int, const int32_t*, int, float*) { return true; }
        bool after_accept(int, int&, int, bool, bool, bool, bool, bool& hold) { hold = false; return true; }
        void note_draft_probs(bool, int) {}
        void stamp_before_commit() {}
        bool commit(int, std::string&, int) { return true; }
        void on_token(int32_t tok) { emitted.push_back(tok); }
        void count_round() {}
        template <class After>
        bool draft_next(int, int, int, bool, bool, bool, bool, After& after_launch) {
            after_launch();
            return true;
        }
        bool draft_fatal() const { return false; }
        void window_timing(int, int, bool, Clock::time_point, Clock::time_point, Clock::time_point, Clock::time_point) {}
        bool window_cold() const { return false; }
        void observe_policy(bool, bool, int, int, int, int, Clock::time_point) {}
        void mark_after_window() {}
        void mark_loop_end() {}
        void shed_low() {}
        void stamp_loop_end() {}
        void decode_end() {}
    };

    explicit SoloTestRequest(Runtime& rt) : Request(rt) {}

    struct RunResult {
        Flow flow = Flow::error;
        std::vector<int32_t> emitted;
        std::vector<ResampleLog> resamples;
        ScriptGuard final_sg{};
        int64_t grammar_resamples = 0;
        bool grammar_dead = false;
    };

    RunResult run_script(const ScriptGuard& init_sg, const std::string& grammar_json,
                         std::vector<WindowScript> win_scripts, std::vector<ResampleStep> resample_plan,
                         const std::vector<int64_t>& grammar_prompt = {}, long long limit = 32) {
        ids = {kA};
        n = 1;
        fold_p0 = 0;
        max_new = limit;
        req_logprobs = -1;
        req_temperature = 0.0f;
        req_sp.greedy = true;
        hist_n = 0;
        slot_b = -1;
        batch_first = false;
        cancelled = false;
        ppl = nullptr;
        grammar_dead = false;
        grammar_resamples = 0;
        script_guard = init_sg;
        std::string gerr;
        gguard = std::make_unique<grammar::Guard>(*runtime_.grammar_vocab);
        CHECK(gguard->begin(grammar_json, grammar_prompt.empty() ? nullptr : grammar_prompt.data(),
                            grammar_prompt.size(), gerr) &&
              gguard->on());

        Backend b{*this, std::move(win_scripts), 0, ResampleOracle{std::move(resample_plan), 0, {}}, {}};
        RunResult out;
        out.flow = decode_loop(b);
        out.emitted = std::move(b.emitted);
        out.resamples = std::move(b.oracle.logs);
        out.final_sg = script_guard;
        out.grammar_resamples = grammar_resamples;
        out.grammar_dead = grammar_dead;
        CHECK(b.oracle.idx == b.oracle.plan.size());
        return out;
    }

private:
    Flow prepare_image() override { return Flow::proceed; }
    Flow decode() override { return Flow::proceed; }
    Flow set_sampling() override { return Flow::proceed; }
    Flow read_to(int64_t) override { return Flow::proceed; }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint&) override { return true; }
};

struct SlotRunResult {
    bool ok = false;
    std::vector<int32_t> emitted;
    std::vector<ResampleLog> resamples;
    ScriptGuard final_sg{};
    int64_t grammar_resamples = 0;
};

SlotRunResult run_slot_script(VocabFixture& vf, const ScriptGuard& init_sg, const std::string& grammar_json,
                              const std::vector<WindowScript>& windows, std::vector<ResampleStep> resample_plan,
                              const std::vector<int64_t>& grammar_prompt = {}, int64_t limit = 32) {
    CommonOptions opts{};
    opts.max_context = 4096;
    opts.eos_ids = {kEos};
    basalt::core::ModelFile mf{};
    std::string err_s;
    const int64_t nv = kVocabSize;
    TestRuntime rt(opts, mf, err_s, nv, vf.pack);
    rt.script_vocab = vf.sv;
    rt.bs.resize(1);
    rt.slot_sampling.resize(1);
    rt.slot_sampling[0].greedy = true;
    rt.slot_sampling[0].temperature = 0.0f;

    Runtime::BSlot& sl = rt.bs[0];
    sl.active = true;
    sl.x = kA;
    sl.p = 1;
    sl.produced = 0;
    sl.max_new = limit;
    sl.lp_top = -1;
    sl.script_guard = init_sg;
    sl.guard = std::make_unique<grammar::Guard>(*vf.pack);
    std::string gerr;
    CHECK(sl.guard->begin(grammar_json, grammar_prompt.empty() ? nullptr : grammar_prompt.data(),
                          grammar_prompt.size(), gerr) &&
          sl.guard->on());

    ResampleOracle oracle{std::move(resample_plan), 0, {}};
    rt.sess.oracle = &oracle;

    SlotRunResult res;
    res.ok = true;
    for (const WindowScript& ws : windows) {
        if (sl.produced >= sl.max_new) break;
        SlotWin w;
        w.T = (int) ws.drafts.size() + 1;
        w.win.resize((size_t) w.T);
        w.win[0] = sl.x;
        for (size_t i = 0; i < ws.drafts.size(); ++i) w.win[i + 1] = ws.drafts[i];
        w.out = ws.picks;
        w.d.drawn_drafts = false;
        const size_t ids_before = sl.ids.size();
        if (!rt.slot_window_accept(0, w)) {
            res.ok = false;
            break;
        }
        const int emitted_here = (int) (sl.ids.size() - ids_before);
        // Tokens emitted by this window are out[0 .. emitted_here - 1] (when w.fin != "error" on row 0).
        if (!w.line.empty()) {
            for (int i = 0; i < emitted_here; ++i) res.emitted.push_back(w.out[(size_t) i]);
        }
        if (w.fin != nullptr) break;
    }
    res.resamples = std::move(oracle.logs);
    res.final_sg = sl.script_guard;
    res.grammar_resamples = sl.grammar_resamples;
    CHECK(oracle.idx == oracle.plan.size());
    return res;
}

SoloTestRequest::RunResult run_solo_script(VocabFixture& vf, const ScriptGuard& init_sg, const std::string& grammar_json,
                                           std::vector<WindowScript> windows, std::vector<ResampleStep> resample_plan,
                                           const std::vector<int64_t>& grammar_prompt = {}, long long limit = 32) {
    CommonOptions opts{};
    opts.max_context = 4096;
    opts.eos_ids = {kEos};
    basalt::core::ModelFile mf{};
    std::string err_s;
    const int64_t nv = kVocabSize;
    TestRuntime rt(opts, mf, err_s, nv, vf.pack);
    rt.script_vocab = vf.sv;
    SoloTestRequest req(rt);
    return req.run_script(init_sg, grammar_json, std::move(windows), std::move(resample_plan), grammar_prompt, limit);
}

ScriptGuard make_guard(const ScriptVocab& sv, CommonOptions::ScriptFilter mode) {
    ScriptGuard g;
    const int64_t latin_prompt[] = {kOk};
    g.begin(mode, &sv, latin_prompt, 1);
    return g;
}

const std::string kJsonObject = R"({"kind":"json_object"})";

// 1. Grammar redraw replaces a proposed token with ambiguous lead 0xE3, followed by a banned continuation in the next
//    window: tested for ban-cjk (E3 + 90 80 CJK Ext-A), auto (E3 + 81 82 Kana), and hard CJK|Kana (E3 + 81 82 Kana).
void test_redraw_inserts_e3_rejects_next_window(VocabFixture& vf) {
    // 1a. ban-cjk: redraw inserts E3 -> next window proposes CJK Ext-A continuation (90 80) -> hard-banned (-inf)
    {
        const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},   // "{"
            {{}, {kQuote}},    // "\"" (enters JSON key string)
            {{}, {kNewline}},  // rejected by grammar -> redraws to kE3
            {{}, {kCjkCont}},  // E3 + 90 80 = 㐀 (CJK Ext-A) -> must be rejected by ScriptGuard!
            {{}, {kQuote}},    // "\""
            {{}, {kColon}},    // ":"
            {{}, {kQuote}},    // "\""
            {{}, {kQuote}},    // "\""
            {{}, {kRBrace}},   // "}"
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {
            {kE3, true},          // grammar redraw at window 2
            {kNeutralCont, false}, // script resample at window 3 (unmasked)
        };
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kE3, kNeutralCont, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 2 && slot.resamples.size() == 2);
        for (const auto& logs : {solo.resamples, slot.resamples}) {
            CHECK(logs[0].masked && logs[0].has_bias && logs[0].bias[kOk] == 0.0f);
            CHECK(!logs[1].masked && logs[1].has_bias && std::isinf(logs[1].bias[kCjkCont]) &&
                  std::isinf(logs[1].bias[kHangulCont]) && std::isinf(logs[1].bias[kOk]) &&
                  logs[1].bias[kNeutralCont] == 0.0f);
        }
    }

    // 1b. auto (Latin prompt bans Kana + CJK + Hangul) and hard CJK|Kana: redraw inserts E3 -> next window proposes
    //     81 82 (Kana あ) -> Kana continuation rejected using committed E3 prefix!
    for (bool hard_kana : {false, true}) {
        ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::auto_mode);
        if (hard_kana) {
            sg.hard_ban = true;
            sg.banned_mask = kScriptCJK | kScriptKana;
        }
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},
            {{}, {kQuote}},
            {{}, {kNewline}},   // grammar redraw -> kE3
            {{}, {kKanaCont}},  // E3 + 81 82 (あ, Kana) -> must be rejected by ScriptGuard!
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {
            {kE3, true},
            {kNeutralCont, false},
        };
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kE3, kNeutralCont, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 2 && slot.resamples.size() == 2);
        for (const auto& logs : {solo.resamples, slot.resamples}) {
            CHECK(!logs[1].masked && logs[1].has_bias && logs[1].bias[kNeutralCont] == 0.0f);
            if (hard_kana) {
                CHECK(std::isinf(logs[1].bias[kKanaCont]) && std::isinf(logs[1].bias[kKanaB2]) &&
                      logs[1].bias[kHangulCont] == 0.0f);
            } else {
                CHECK(logs[1].bias[kKanaCont] < 0.0f && !std::isinf(logs[1].bias[kKanaCont]) &&
                      logs[1].bias[kKanaB2] < 0.0f);
            }
        }
    }
}

// 2. Inverse: proposed token (or discarded tail) carries 0xE3, and grammar redraw removes/truncates it.
//    Neither the redraw bias nor the next window may inherit 0xE3 from the discarded pick.
void test_redraw_removes_e3_inverse(VocabFixture& vf) {
    const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);

    // 2a. Single-token window proposes E3 right after '{' (illegal outside a JSON string): grammar replaces E3 with '"'.
    {
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},  // "{"
            {{}, {kE3}},      // illegal outside string -> grammar redraw removes E3, emits "\""
            {{}, {kOk}},      // ASCII inside string: must pass with 0 resamples (would fail if E3 leaked!)
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {{kQuote, true}};
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kOk, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 1 && slot.resamples.size() == 1);
        for (const auto& logs : {solo.resamples, slot.resamples}) {
            // Redraw bias must be static (utf8_len == 0), NOT pending_utf8_bias({0xE3}) which bans '"' and "ok".
            CHECK(logs[0].masked && logs[0].has_bias && logs[0].bias[kQuote] == 0.0f && logs[0].bias[kOk] == 0.0f);
        }
    }

    // 2b. Multi-token speculative window proposes [kNewline, kE3] (a = 1): grammar rejects row 0 and truncates row 1 (kE3).
    {
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},
            {{}, {kQuote}},
            {{kNewline}, {kNewline, kE3}},  // window=[kQuote, kNewline], out=[kNewline, kE3] -> a=1; miss at 0 drops kE3!
            {{}, {kOk}},                    // must pass with 0 resamples
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {{kA, true}};
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kA, kOk, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 1 && slot.resamples.size() == 1);
    }
}

// 3. Accepted prefix in the same window ends with 0xE3 and grammar misses directly on the next row:
//    grammar redraw must receive pending_utf8_bias({0xE3}) built from the accepted prefix state.
void test_accepted_prefix_e3_redraw_bias(VocabFixture& vf) {
    // 3a. ban-cjk (hard_ban): schema requires {"a":"ok\u3200"}; out=[kOk, kE3, kKanaCont] passes ScriptGuard
    //     (Kana is not in ban-cjk), then grammar rejects row 2 (kKanaCont) directly and redraws with pending_utf8_bias.
    {
        const std::string kConstSchema =
            R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"string","const":"ok\u3200"}},)"
            R"("required":["a"],"additionalProperties":false}})";
        const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},
            {{}, {kQuote}},
            {{}, {kA}},
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{kOk, kE3}, {kOk, kE3, kKanaCont}},   // rows 0..1 accepted, row 2 rejected by grammar directly!
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {{kNeutralCont, true}};
        const auto solo = run_solo_script(vf, sg, kConstSchema, wins, plan);
        const auto slot = run_slot_script(vf, sg, kConstSchema, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kA, kQuote, kColon, kQuote, kOk, kE3, kNeutralCont, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 1 && slot.resamples.size() == 1);
        for (const auto& logs : {solo.resamples, slot.resamples}) {
            CHECK(logs[0].row == 2 && logs[0].masked && logs[0].has_bias);
            CHECK(std::isinf(logs[0].bias[kCjkCont]) && std::isinf(logs[0].bias[kHangulCont]) &&
                  std::isinf(logs[0].bias[kOk]) && logs[0].bias[kNeutralCont] == 0.0f);
        }
    }

    // 3b. auto (soft penalty): out=[kOk, kE3, kNewline] inside JSON string; soft ScriptGuard does not hard-ban
    //     broken UTF-8, so grammar rejects row 2 (kNewline) directly. ScriptGuard must NOT have cleared utf8_buf
    //     on the rejected kNewline, so grammar redraw still sees pending_utf8_bias({0xE3})!
    {
        const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::auto_mode);
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},
            {{}, {kQuote}},
            {{kOk, kE3}, {kOk, kE3, kNewline}},
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {{kNeutralCont, true}};
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kOk, kE3, kNeutralCont, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 1 && slot.resamples.size() == 1);
        for (const auto& logs : {solo.resamples, slot.resamples}) {
            CHECK(logs[0].row == 2 && logs[0].masked && logs[0].has_bias);
            CHECK(logs[0].bias[kKanaCont] < 0.0f && logs[0].bias[kCjkCont] < 0.0f &&
                  logs[0].bias[kNeutralCont] == 0.0f);
        }
    }
}

// 4. Resumed speculative suffix after grammar redraw (both solo and slot paths):
//    window=[kQuote, kE3, kCjkCont], out=[kNewline, kCjkCont, kQuote] (initial a=0 because out[0] != window[1]).
//    Grammar redraw at row 0 picks kE3 == window[1], resuming rows 1..2; ScriptGuard must check resumed row 1!
void test_resumed_speculative_suffix(VocabFixture& vf) {
    // 4a. ban-cjk split continuation in resumed suffix: redraw picks E3, resumed row 1 has 90 80 (CJK Ext-A) -> caught!
    {
        const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},
            {{}, {kQuote}},
            {{kE3, kCjkCont}, {kNewline, kCjkCont, kQuote}},
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {
            {kE3, true},           // row 0 grammar redraw -> matches window[1], resumes rows 1..2
            {kNeutralCont, false}, // row 1 script resample -> catches E3 + 90 80, truncates before row 2
        };
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kE3, kNeutralCont, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 2 && slot.resamples.size() == 2);
        for (const auto& logs : {solo.resamples, slot.resamples}) {
            CHECK(logs[0].row == 0 && logs[0].masked);
            CHECK(logs[1].row == 1 && !logs[1].masked && std::isinf(logs[1].bias[kCjkCont]) &&
                  logs[1].bias[kNeutralCont] == 0.0f);
        }
    }

    // 4b. Direct banned token ("中") in resumed suffix after grammar redraw picks "ok" == window[1].
    {
        const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},
            {{}, {kQuote}},
            {{kOk, kCjk}, {kNewline, kCjk, kQuote}},
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {
            {kOk, true},  // row 0 grammar redraw -> matches window[1], resumes row 1 (kCjk)
            {kA, false},  // row 1 script resample -> catches kCjk
        };
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kOk, kA, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 2 && slot.resamples.size() == 2);
    }

    // 4c. Script resample on resumed row 1 returns a grammar-illegal token (kNewline): falls through to grammar redraw
    //     at row 1 while STILL preserving pending_utf8_bias({0xE3}) from accepted row 0.
    {
        const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);
        const std::vector<WindowScript> wins = {
            {{}, {kLBrace}},
            {{}, {kQuote}},
            {{kE3, kCjkCont}, {kNewline, kCjkCont, kQuote}},
            {{}, {kQuote}},
            {{}, {kColon}},
            {{}, {kQuote}},
            {{}, {kQuote}},
            {{}, {kRBrace}},
            {{}, {kEos}},
        };
        const std::vector<ResampleStep> plan = {
            {kE3, true},          // row 0 grammar redraw -> matches window[1]
            {kNewline, false},    // row 1 script resample -> grammar rejects kNewline!
            {kNeutralCont, true}, // row 1 grammar redraw -> must still see pending_utf8_bias({0xE3})!
        };
        const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
        const std::vector<int32_t> want = {kLBrace, kQuote, kE3, kNeutralCont, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
        CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.final_sg.utf8_len == 0);
        CHECK(slot.ok && slot.emitted == want && slot.final_sg.utf8_len == 0);
        CHECK(solo.resamples.size() == 3 && slot.resamples.size() == 3);
        for (const auto& logs : {solo.resamples, slot.resamples}) {
            CHECK(logs[2].row == 1 && logs[2].masked && logs[2].has_bias &&
                  std::isinf(logs[2].bias[kCjkCont]) && std::isinf(logs[2].bias[kOk]) &&
                  logs[2].bias[kNeutralCont] == 0.0f);
        }
    }
}

// 5. Auto-mode unlock hygiene: a discarded pick past a grammar miss must not unlock a guarded script.
void test_discarded_tail_does_not_unlock(VocabFixture& vf) {
    ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::auto_mode);
    // Simulate one prior CJK hit at emitted_pos == 0; next CJK within 16 tokens would unlock if accepted.
    sg.last_hit_pos[0] = 0;
    const std::vector<WindowScript> wins = {
        {{}, {kLBrace}},
        {{}, {kQuote}},
        // window=[kQuote, kNewline], out=[kNewline, kCjk] -> row 0 rejected by grammar, row 1 (kCjk) discarded!
        {{kNewline}, {kNewline, kCjk}},
        {{}, {kQuote}},
        {{}, {kColon}},
        {{}, {kQuote}},
        {{}, {kQuote}},
        {{}, {kRBrace}},
        {{}, {kEos}},
    };
    const std::vector<ResampleStep> plan = {{kOk, true}};
    const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan);
    const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan);
    const std::vector<int32_t> want = {kLBrace, kQuote, kOk, kQuote, kColon, kQuote, kQuote, kRBrace, kEos};
    CHECK(solo.flow == Flow::proceed && solo.emitted == want && (solo.final_sg.banned_mask & kScriptCJK) != 0);
    CHECK(slot.ok && slot.emitted == want && (slot.final_sg.banned_mask & kScriptCJK) != 0);
    CHECK(solo.resamples.size() == 1 && slot.resamples.size() == 1);
    for (const auto& logs : {solo.resamples, slot.resamples}) {
        CHECK(logs[0].masked && logs[0].has_bias && logs[0].bias[kCjk] < 0.0f);
    }
}

// 6. Thinking block with active grammar: ScriptGuard resample inside <think> must NOT trigger answer-grammar mask.
void test_thinking_block_script_resample(VocabFixture& vf) {
    const ScriptGuard sg = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);
    const std::vector<int64_t> think_prompt = {kThinkOpen};
    const std::vector<WindowScript> wins = {
        {{}, {kCjk}},        // banned inside <think> -> script resample to kOk (must NOT fail JSON grammar!)
        {{}, {kThinkClose}}, // closes thinking -> answer grammar activates
        {{}, {kLBrace}},
        {{}, {kRBrace}},
        {{}, {kEos}},
    };
    const std::vector<ResampleStep> plan = {{kOk, false}};
    const auto solo = run_solo_script(vf, sg, kJsonObject, wins, plan, think_prompt);
    const auto slot = run_slot_script(vf, sg, kJsonObject, wins, plan, think_prompt);
    const std::vector<int32_t> want = {kOk, kThinkClose, kLBrace, kRBrace, kEos};
    CHECK(solo.flow == Flow::proceed && solo.emitted == want && solo.grammar_resamples == 0);
    CHECK(slot.ok && slot.emitted == want && slot.grammar_resamples == 0);
    CHECK(solo.resamples.size() == 1 && slot.resamples.size() == 1);
    for (const auto& logs : {solo.resamples, slot.resamples}) {
        CHECK(!logs[0].masked && logs[0].has_bias && std::isinf(logs[0].bias[kCjk]));
    }
}

// 7. The samplers answer token 0 (here `"`) for a row without scores (all NaN, or all equal): the request ends with an
//    error at that row, on its own or behind an accepted draft, and a pick of 0 that is the likeliest token stays.
void test_row_without_scores(VocabFixture& vf) {
    CHECK(row_without_scores({1.0f, NAN, 2.0f}) && !row_without_scores({1.0f, -INFINITY, 2.0f}));
    const ScriptGuard ban_cjk = make_guard(*vf.sv, CommonOptions::ScriptFilter::ban_cjk);
    const std::vector<WindowScript> wins = {{{}, {kLBrace}}, {{kQuote}, {kQuote, kOk}}};
    const auto run = [&](const std::vector<WindowScript>& w, int bad, bool want_ok, size_t n_ok = 3, size_t n_bad = 1,
                         const std::vector<ResampleStep>& plan = {}, const ScriptGuard& sg = {}) {
        g_bad_row = bad;
        const auto solo = run_solo_script(vf, sg, kJsonObject, w, plan);
        const auto slot = run_slot_script(vf, sg, kJsonObject, w, plan);
        g_bad_row = -1;
        CHECK((solo.flow == Flow::proceed) == want_ok && slot.ok == want_ok);
        const size_t want = want_ok ? n_ok : n_bad;
        CHECK(solo.emitted.size() == want && slot.emitted.size() == want);
    };
    run(wins, -1, true);
    run({{{}, {kLBrace}}, {{kQuote, kOk, kQuote}, {kQuote, kOk, kQuote, kColon}}}, -1, true, 5);
    // the grammar redraws row 0 to the next draft, and the accepted rows go on behind it
    const std::vector<WindowScript> resumed = {{{}, {kLBrace}}, {{}, {kQuote}}, {{kOk, kQuote}, {kNewline, kQuote, kColon}}};
    run(resumed, -1, true, 5, 2, {{kOk, true}});
    for (const float score : {NAN, 0.0f, -INFINITY}) {
        g_bad_score = score;
        run(wins, 0, false);
        // {"ok": the closing quote, behind two accepted drafts
        run({{{}, {kLBrace}}, {{kQuote, kOk, kQuote}, {kQuote, kOk, kQuote, kColon}}}, 2, false);
        run(resumed, 1, false, 5, 2, {{kOk, true}});
        run({{{}, {kLBrace}}, {{}, {kColon}}}, 0, false, 2, 1, {{kQuote, true}});   // the redraw itself answers 0
        run({{{}, {kLBrace}}, {{kQuote}, {kQuote, kCjk}}}, 1, false, 3, 1, {{kQuote, false}}, ban_cjk);   // the script filter's
    }
}

}  // namespace

int main() {
    VocabFixture vf;
    test_redraw_inserts_e3_rejects_next_window(vf);
    test_redraw_removes_e3_inverse(vf);
    test_accepted_prefix_e3_redraw_bias(vf);
    test_resumed_speculative_suffix(vf);
    test_discarded_tail_does_not_unlock(vf);
    test_thinking_block_script_resample(vf);
    test_row_without_scores(vf);
    if (g_fail == 0) std::printf("script_guard_grammar_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
