// tests/program/sleep_order_test.cpp - the order of a SLEEP's and a WAKE's steps (sleep_order.hpp): the conversations
// are written before the model gives anything back, every step that reads the GPU comes before the reply, the reply is
// the last thing done, and only a SLEEP that succeeded leaves the engine asleep.
#include "sleep_order.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::serve::sleep_or_wake;

namespace {

// records what ran, in order; `refuse` is the model's refusal ("" none)
struct Steps {
    bool slots_decode = false;
    std::string refuse;
    std::vector<std::string> ran;
    bool decoding() { return slots_decode; }
    void write_conversations() { ran.push_back("write"); }
    void model(bool down, std::string& err, std::string& reply) {
        ran.push_back(down ? "model down" : "model up");
        if (refuse.empty()) reply = "VRAM reserve_mib=500 expert_slots=452\n";
        else err = refuse;
    }
    void pause_ram_guard(bool paused) { ran.push_back(paused ? "guard paused" : "guard judging"); }
    void send_facts() { ran.push_back("facts"); }
    void answer(const std::string& line) { ran.push_back("answer " + line); }
};

using Ran = std::vector<std::string>;

}  // namespace

int main() {
    {   // a SLEEP: the write first, the reply last, asleep after it
        Steps s;
        CHECK(sleep_or_wake(s, true));
        CHECK((s.ran == Ran{"write", "model down", "guard paused", "facts",
                            "answer VRAM reserve_mib=500 expert_slots=452\n"}));
    }
    {   // a SLEEP the model refuses: its conversations were written all the same, the refusal is the reply, awake
        Steps s;
        s.refuse = "SLEEP: unspecified launch failure";
        CHECK(!sleep_or_wake(s, true));
        CHECK((s.ran == Ran{"write", "model down", "guard judging", "facts",
                            "answer ERR SLEEP: unspecified launch failure\n"}));
    }
    {   // a SLEEP while slots decode: refused before anything is written or given back
        Steps s;
        s.slots_decode = true;
        CHECK(!sleep_or_wake(s, true));
        CHECK((s.ran == Ran{"guard judging", "facts", "answer ERR SLEEP: not while batch slots are decoding\n"}));
    }
    {   // a WAKE: nothing to write, the guard judges again, awake
        Steps s;
        CHECK(!sleep_or_wake(s, false));
        CHECK((s.ran == Ran{"model up", "guard judging", "facts", "answer VRAM reserve_mib=500 expert_slots=452\n"}));
    }
    {   // a WAKE that fails answers with why; the engine is not asleep either way (the server ends it)
        Steps s;
        s.refuse = "VRAM: the RAM copy could not be registered again";
        CHECK(!sleep_or_wake(s, false));
        CHECK((s.ran == Ran{"model up", "guard judging", "facts",
                            "answer ERR VRAM: the RAM copy could not be registered again\n"}));
    }
    {   // a WAKE while slots decode
        Steps s;
        s.slots_decode = true;
        CHECK(!sleep_or_wake(s, false));
        CHECK((s.ran == Ran{"guard judging", "facts", "answer ERR WAKE: not while batch slots are decoding\n"}));
    }
    if (g_fail) return 1;
    std::printf("sleep_order_test: ok\n");
    return 0;
}
