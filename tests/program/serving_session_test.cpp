#include "serving_session_fixture.hpp"
#include "basalt/platform/system.hpp"
#include "program/cli/tokens.hpp"

#include <filesystem>
#include <fstream>

using namespace serving_session_test;
void serving_session_edges();
void serving_session_lifetime();
void serving_session_nodisk();
void serving_session_greedy_lookup();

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
    serving_session_edges();
    serving_session_lifetime();
    serving_session_nodisk();
    serving_session_greedy_lookup();
    std::printf("serving_session_test: %d checks passed\n", assertions);
    return 0;
}
