#include "serving_session_fixture.hpp"
#include "basalt/platform/system.hpp"
#include "program/cli/tokens.hpp"

#include <filesystem>
#include <fstream>
#include "program/serve/slot_window.hpp"

using namespace serving_session_test;
void serving_session_edges();
void serving_session_lifetime();
void serving_session_greedy_lookup();

static void packed_neural_offer() {
    Fixture fixture(false, 16 << 20, 2);
    auto& rt = *fixture.runtime;
    rt.bpolicy.emplace(4);
    auto& session = *fixture.sessions[0];
    session.max_win = session.max_lookup = session.max_greedy_lookup = session.lookup_rows = 4;
    auto& sl = rt.bs[0];
    sl.active = true;
    sl.max_new = 16;
    sl.x = 10;
    sl.n_dr = sl.n_dr_neural = 3;
    for (int i = 0; i < 3; ++i) {
        sl.dr[i] = 11 + i;
        sl.dprob[i] = 0.99f;
    }
    for (int rows : {1, 2, 4}) {
        SlotWin w;
        w.packed_rows = rows;
        rt.slot_window_begin(0, w, 4);
        check(w.T == rows && !w.from_sfx && w.win.back() == 9 + rows,
              "the packed neural offer survives variable-width lookup planning");
    }
}

static void shared_lookup_tail() {
    Fixture fixture(false, 16 << 20, 2);
    auto& rt = *fixture.runtime;
    rt.bpolicy.emplace(8);
    for (int i = 0; i < 32; ++i) rt.dcost.observe(1 + i % 16, 1.0);
    const std::vector<int> slots{1, 0};
    std::vector<SlotWin> wins(2);
    std::vector<int> rows(2);
    for (size_t i = 0; i < slots.size(); ++i) {
        const int b = slots[i];
        auto& session = *fixture.sessions[(size_t) b];
        session.max_win = session.max_lookup = session.max_greedy_lookup = 4;
        session.lookup_rows = 8;
        auto& sl = rt.bs[(size_t) b];
        sl.active = true;
        sl.drawn0 = 10 + b;
        sl.produced = 3;
        sl.max_new = b == 0 ? 10 : 7;
        sl.pen_n = 3;
        // Both replies quote a prompt span, but only one has room beyond the neural window.
        const int base = 100 * b;
        for (int j = 1; j <= 48; ++j) sl.ids.push_back(base + j);
        for (int j = 1; j < 24; ++j) sl.ids.push_back(base + j);
        sl.p = (int64_t) sl.ids.size();
        sl.x = base + 24;
        sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>();
        sl.sfx->append(sl.ids.data(), sl.ids.size());
        sl.sfx->append(sl.x);
        sl.n_dr = sl.n_dr_neural = 1;
        sl.dr[0] = base + 70;
        sl.dprob[0] = 0.5f;
        wins[i].cost_planned = true;
        rt.slot_window_begin(b, wins[i], 2);
        rows[i] = wins[i].T;
    }
    const auto plan_quote = [&](int32_t first, float chance) {
        rt.bs[0].dr[0] = first;
        rt.bs[0].dprob[0] = chance;
        rt.slot_window_begin(0, wins[1], 2);
        rows[1] = wins[1].T;
        rt.plan_shared_lookups(slots, wins, rows, 16);
    };
    for (int32_t first : {25, 70}) {
        plan_quote(first, 0.99f);
        check(rows[1] == 2 && wins[1].d.drawn_drafts && wins[1].win[1] == first,
              "a sampled lookup cannot replace a confident draft based on first-token agreement");
    }
    plan_quote(70, 0.5f);
    const auto& sibling = wins[0];
    check(rows[0] == 2 && sibling.T == 2 && sibling.d.drawn_drafts && sibling.win == std::vector<int32_t>{124, 170} &&
          sibling.d.sampling && sibling.d.sampling->counter == 14 && sibling.d.output_remaining == 4 &&
          sibling.out == std::vector<int32_t>{-1, -1} && sibling.history == std::vector<int32_t>{122, 123, 124, 123, 124, 170},
          "a short output budget preserves the sibling's neural window and penalty rows");
    auto& wide = wins[1];
    const auto& d = wide.d;
    check(rows[1] == 7 && wide.T == 7 && wide.from_sfx && wide.match == 24 && d.n_tokens == 7 &&
          !d.drawn_drafts && !d.tree_accepted && !d.next_token && d.row_tokens == wide.out.data() && wide.out.size() == 7,
          "a long match replaces the neural draft with independently verified rows");
    check(d.pos == 71 && d.output_remaining == 7 && d.sampling && d.sampling->counter == 13 &&
          d.tokens == wide.win.data() && wide.win.size() == 7 && d.history_len == 3 &&
          d.history == wide.history.data() && wide.history.size() == 21,
          "the widened request resumes its own draw stream and history");
    // With more draws available, a nine-row batch must still leave the neural sibling its two rows.
    rt.bs[0].max_new = 14;
    rt.slot_window_begin(0, wide, 2);
    rows[1] = wide.T;
    rt.plan_shared_lookups(slots, wins, rows, 9);
    check(rows[0] == 2 && sibling.d.drawn_drafts && sibling.d.sampling && sibling.d.sampling->counter == 14 &&
          rows[1] == 7 && wide.T == 7 && wide.from_sfx && d.n_tokens == 7 && !d.drawn_drafts &&
          d.output_remaining == 11 && d.sampling && d.sampling->counter == 13 && d.tokens == wide.win.data() &&
          d.row_tokens == wide.out.data() && wide.out.size() == 7 && d.history_len == 3 &&
          d.history == wide.history.data() && wide.history.size() == 21,
          "a shortened copy retains independent draws and the sibling keeps its neural draft");
    for (int t = 0; t < d.n_tokens; ++t) {
        check(d.tokens[t] == 24 + t, "the anchor is followed by the quoted continuation");
        for (int j = 0; j < d.history_len; ++j)
            check(d.history[t * d.history_len + j] == 22 + t + j, "penalties see only the prefix through this row");
        d.row_tokens[t] = 25 + t;
    }
    check(rt.slot_window_accept(0, wide) && wide.kept == 7 && rt.bs[0].x == 31 && rt.bs[0].produced == 10,
          "verified copies advance through the bonus pick");
    rt.slot_window_begin(0, wide, 2);
    rows[1] = wide.T;
    rt.plan_shared_lookups(slots, wins, rows, 16);
    check(wide.match >= 24 && wide.T <= 2 && d.output_remaining == 4 && d.sampling && d.sampling->counter == 20 &&
          d.tokens[0] == 31 && d.history && d.history[0] == 29 && d.history[1] == 30 && d.history[2] == 31 &&
          sibling.d.sampling && sibling.d.sampling->counter == 14,
          "a continuing match stops borrowing inside the normal window without consuming sibling draws");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--prompt-protocol") == 0) {
        basalt::platform::set_stdio_binary();
        Fixture fixture(false);
        check(fixture.runtime->init_protocol() == 0, "the input protocol starts without a device");
        std::string line;
        while (fixture.runtime->next_line(line)) std::printf("MAIN %s\n", line.c_str());
        return 0;
    }
    {
        std::vector<int64_t> ids;
        std::string error;
        check(cli::parse_i64_list(" ,01,,\t-0\n2\v3\f4\r2147483647,", ids, error) &&
                  ids == std::vector<int64_t>{1, 0, 2, 3, 4, 2147483647},
              "commas and all whitespace separate decimal IDs");
        for (const char* bad : {"1,2x", "1,-1", "1,+2", "1,2-0", "1,2147483648", "1,0x2"}) {
            check(!cli::parse_i64_list(bad, ids, error) && ids.empty() &&
                      error == "invalid token id: expected an integer in [0, 2147483647]",
                  "a malformed ID rejects the entire list");
        }
        check(!cli::parse_i64_list(" ,\t,", ids, error) && ids.empty() && error == "token list was empty",
              "an empty list has a distinct error");
        const std::filesystem::path nul_path = std::filesystem::temp_directory_path() / "basalt_tokens_nul_test.txt";
        {
            std::ofstream out(nul_path, std::ios::binary);
            out.write("123\0garbage", 11);
        }
        check(cli::load_tokens_file(nul_path.string().c_str(), ids) == 2 && ids.empty(),
              "load_tokens_file rejects a file containing a NUL byte");
        check(cli::load_spec_oracle(nul_path.string(), ids) == 2 && ids.empty(),
              "load_spec_oracle rejects a file containing a NUL byte");
        std::error_code ec;
        std::filesystem::remove(nul_path, ec);
    }
    {
        Fixture fixture(false);
        auto& rt = *fixture.runtime;
        rt.in_lines.emplace_back("BGEN 0 4 unknown=a=b more=1 temperature=0 11,12,13");
        rt.in_lines.emplace_back(std::string("BGEN 1 3 21,22") + '\0' + " more=1 23");
        check(rt.dispatch() == Flow::next && rt.admit_hold && rt.line == "GEN 1 unknown=a=b temperature=0 11,12,13" &&
                  rt.bs[0].active && rt.bs[0].max_new == 4, "the first admission holds for the next command");
        check(rt.dispatch() == Flow::next && !rt.admit_hold && rt.line == "GEN 1 21,22" &&
                  rt.bs[1].active && rt.bs[1].max_new == 3, "a marker past the end of the command is ignored");
        fixture.finish();
    }
    const std::vector<int32_t> prompt(97171, 7);
    for (const bool copying : {true, false}) {
        Fixture fixture(copying);
        const auto handle = fixture.hold(prompt);
        const std::vector<int> stages{1, 1, 3, 6, 6, 1};
        int requests = 0;
        for (const int count : stages) {
            for (int slot = 0; slot < count; ++slot) {
                const int64_t reused = fixture.admit(slot, handle, slot + 1 < count);
                check(reused == (requests++ == 0 ? 0 : 97170), "staged bursts reuse the exact prompt extent");
            }
            fixture.finish();
            check(fixture.counts.full_reads == 1, "all warm stages have zero redundant full reads");
            check(fixture.runtime->conversations->bytes() <= 16u << 20, "RAM images stay within budget");
        }
        check(fixture.counts.restored > 0, "continuations restore the saved recurrence state");
        check(copying ? fixture.counts.copies > 0 : fixture.counts.host_restores > 0,
              "the selected cell-transfer path actually ran");
    }
    for (const bool copying : {true, false}) {
        Fixture fixture(copying);
        std::vector<uint64_t> handles;
        for (int i = 0; i < 6; ++i) handles.push_back(fixture.hold(prompt));
        for (int slot = 0; slot < 6; ++slot)
            check(fixture.admit(slot, handles[(size_t) slot], slot < 5) == (slot == 0 ? 0 : 97170),
                  "a cold simultaneous wave has one full read and five exact restores");
        fixture.finish();
        check(fixture.counts.full_reads == 1, "the cold wave reads the prompt once");
    }
    for (int mode = 0; mode < 4; ++mode) {
        Fixture fixture(mode != 0);
        for (auto* session : fixture.sessions) {
            session->eligible = mode != 1;
            if (mode == 2) session->copy_status = Status::Refused;
            if (mode == 3) session->copy_status = Status::Error;
        }
        std::vector<uint64_t> handles;
        for (int i = 0; i < 6; ++i) {
            std::vector<int32_t> ids(16384, 11);
            ids.insert(ids.end(), 512, 40 + i);
            handles.push_back(fixture.hold(ids));
        }
        for (int slot = 0; slot < 6; ++slot)
            check(fixture.admit(slot, handles[(size_t) slot], slot < 5) == (slot == 0 ? 0 : 16384),
                  "distinct tails restore their exact shared prefix through the RAM fallback");
        fixture.finish();
        check(fixture.counts.full_reads == 1 && fixture.counts.host_restores == 5,
              "ineligibility, refusal and partial-copy errors do not duplicate full reads");
    }
    {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        check(fixture.admit(0, handle) == 0, "the pool-retry leader reads once");
        fixture.sessions[1]->refuse_backs = 100;
        fixture.admit(1, handle);
        check(!fixture.runtime->bs[1].active && fixture.counts.full_reads == 1, "BWAIT consumes no prompt cells");
        fixture.finish();
        fixture.sessions[1]->refuse_backs = 0;
        check(fixture.admit(1, handle) == 97170, "BWAIT retries against the retained leader checkpoint");
        fixture.finish();
    }
    {
        Fixture fixture(false);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        fixture.admit(1, handle);
        const size_t bytes = fixture.runtime->conversations->bytes();
        check(bytes > 0, "the first RAM fallback retains its host image");
        fixture.sessions[2]->restore_status = Status::Refused;
        fixture.admit(2, handle);
        check(fixture.runtime->conversations->bytes() == bytes, "a failed destination restore returns the borrowed image");
        fixture.sessions[2]->restore_status = Status::Ok;
        check(fixture.admit(3, handle) == 97170, "a later receiver still restores the unmodified host image");
        fixture.finish();
    }
    {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        check(!fixture.sessions[0]->can_copy_cells_from(*fixture.sessions[0], 2048), "self-copy is refused");
        Fixture unrelated(true);
        check(!unrelated.sessions[0]->can_copy_cells_from(*fixture.sessions[0], 2048), "another model instance is refused");
        check(fixture.admit(1, handle, false, 4, "alt") == 0, "adapter boundaries never share cells");
        fixture.finish();
    }
    packed_neural_offer();
    shared_lookup_tail();
    serving_session_edges();
    serving_session_lifetime();
    serving_session_greedy_lookup();
    std::printf("serving_session_test: %d checks passed\n", assertions);
    return 0;
}
