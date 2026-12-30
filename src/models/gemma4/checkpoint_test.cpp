// src/models/gemma4/checkpoint_test.cpp - a checkpoint saved behind the end of a prompt read (checkpoint_lag_rows) has
// the bytes of one saved at a cut there: a few rows behind, as the server's turn checkpoint lies, and as far behind as
// the session allows. Needs a Gemma 4 pack (argument or BASALT_GEMMA4_PACK) and a GPU; exits 77 without either.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace basalt::models::gemma4 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& r, const char* what) {
    if (r.ok()) return;
    std::fprintf(stderr, "%s: %s\n", what, r.message.c_str());
    std::exit(1);
}

void read(model::ModelSession& s, const std::vector<int32_t>& text, int64_t end) {
    model::PrefillRequest r;
    r.tokens = text.data(), r.n_tokens = (int) end, r.pos = 0;
    need(s.prefill_chunk(r), "prefill");
}

std::vector<uint8_t> saved(model::ModelSession& s, int64_t pos) {
    core::RunningState st;
    need(s.running_state(pos, true, st), "running_state");
    std::vector<uint8_t> bytes(st.bytes());
    std::string err;
    if (!core::running_copy_out(st, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_GEMMA4_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Gemma 4 pack (argument or BASALT_GEMMA4_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::gemma4::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 8192;
    req.sessions = 1;
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "session");

    const int64_t lag = s.checkpoint_lag_rows();
    check(lag > 0, "a checkpoint may be saved behind the read's end");
    std::vector<int32_t> text(8000);
    for (size_t i = 0; i < text.size(); ++i) text[i] = (int32_t) (1000 + i * 37 % 5000);
    // one inside the first chunk, one after the window's rings have wrapped
    for (const int64_t pos : {(int64_t) 40, (int64_t) 5000}) {
        read(s, text, pos);
        const std::vector<uint8_t> cut = saved(s, pos);
        for (const int64_t behind : {(int64_t) 5, lag}) {
            read(s, text, pos + behind);
            check(!cut.empty() && saved(s, pos) == cut,
                  "position " + std::to_string(pos) + " saved " + std::to_string(behind) + " rows behind has the bytes of the cut");
        }
        read(s, text, pos + lag + 1);
        core::RunningState st;
        check(!s.running_state(pos, true, st).ok(), "one row further is refused");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
