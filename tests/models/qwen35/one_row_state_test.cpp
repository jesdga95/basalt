// tests/models/qwen35/one_row_state_test.cpp - a run of one-row decode windows keeps the GDN state each row leaves: the
// greedy tokens they give are the picks of one window over the same rows from the same state.  The two commit the state
// differently (a one-row window may write the state after its row into the other buffer and swap it in; a longer window
// commits the kept rows), and the window's rows are bitwise the same at every width, so the tokens must match exactly.
// Needs a 27B pack (argument or BASALT_QWEN35_PACK) and its GPU; exits 77 without either.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35/adapter.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {
[[noreturn]] void die(const char* what, const std::string& msg) {
    std::fprintf(stderr, "%s: %s\n", what, msg.c_str());
    std::exit(1);
}
[[noreturn]] void die(const char* what, const model::Result& e) { die(what, e.message); }

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    if (const model::Result e = s.running_state(pos, true, rs); !e.ok()) die("running_state", e);
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) die("copy out", err);
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_QWEN35_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no 27B pack (argument or BASALT_QWEN35_PACK) or no GPU\n");
        return 77;
    }
    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "%s: %s\n", pack.c_str(), err.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::qwen35::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 4096;
    req.draft = true;   // windows of up to 16 rows
    req.spec = 16;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) die("start", e);
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) die("session", e);

    // a prompt of ordinary token ids, all but its last read as a prompt
    const int n = 777, rows = 12;
    std::vector<int32_t> prompt(n);
    for (int i = 0; i < n; ++i) prompt[(size_t) i] = 1000 + (int32_t) ((i * 7919) % 30000);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = n - 1;
    p.total_tokens = n - 1;
    if (const model::Result e = s.prefill_chunk(p); !e.ok()) die("prefill", e);
    const int64_t at = n - 1;
    const std::vector<uint8_t> state = save(s, at);

    // one-row windows: each row's greedy token is the next row
    std::vector<int32_t> window(rows), one_row_tokens(rows);
    int32_t tok = prompt.back();
    for (int i = 0; i < rows; ++i) {
        window[(size_t) i] = tok;
        model::DecodeRequest r;
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = at + i;
        r.next_token = &one_row_tokens[(size_t) i];
        if (const model::Result e = s.decode_window(r); !e.ok()) die("decode", e);
        tok = one_row_tokens[(size_t) i];
    }

    // the same rows as one window from the same state
    if (!restore(s, state, at)) {
        std::printf("FAIL the state goes back\n");
        return 1;
    }
    std::vector<int32_t> picks(rows, -1);
    model::DecodeRequest r;
    r.tokens = window.data();
    r.n_tokens = rows;
    r.pos = at;
    r.row_tokens = picks.data();
    if (const model::Result e = s.decode_window(r); !e.ok()) die("window", e);

    int same = 0;
    while (same < rows && picks[(size_t) same] == one_row_tokens[(size_t) same]) ++same;
    std::printf("one-row tokens:");
    for (int32_t t : one_row_tokens) std::printf(" %d", t);
    std::printf("\nwindow picks:  ");
    for (int32_t t : picks) std::printf(" %d", t);
    std::printf("\n%s one-row windows give the window's picks (%d of %d rows agree before the first difference)\n",
                same == rows ? "ok  " : "FAIL", same, rows);
    return same == rows ? 0 : 1;
}
