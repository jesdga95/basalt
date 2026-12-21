// tests/models/museglimmer/cvec_test.cpp - a control vector switched off and on between requests of one session, as the
// server's cvec=0|1 does: a synthetic vector of the pack's width in project mode changes the logits; requests that
// alternate on, off, on, off each give the bits of their own mode's first request; and a prompt parked with one setting
// (its running state and global cells) and put back after a request with the other setting continues with the logits
// bits of a fresh read in its own setting. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU;
// exits 77 without either.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/pack.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A llama.cpp control-vector GGUF: general.architecture "controlvector" and a random f32 direction.<l> per layer 1..L-1.
bool write_vector(const std::string& path, int layers, int width) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, (uint64_t) (layers - 1));
    put<uint64_t>(b, 2);
    put_str(b, "general.architecture");
    put<uint32_t>(b, 8);             // string
    put_str(b, "controlvector");
    put_str(b, "controlvector.model_hint");
    put<uint32_t>(b, 8);
    put_str(b, "museglimmer");
    const uint64_t bytes = (uint64_t) width * 4, stride = (bytes + 31) / 32 * 32;
    for (int l = 1; l < layers; ++l) {
        put_str(b, "direction." + std::to_string(l));
        put<uint32_t>(b, 1);
        put<uint64_t>(b, (uint64_t) width);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, (uint64_t) (l - 1) * stride);
    }
    b.resize((b.size() + 31) / 32 * 32);
    std::mt19937 g(7);
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (int l = 1; l < layers; ++l) {
        const size_t at = b.size();
        for (int j = 0; j < width; ++j) put<float>(b, n(g));
        b.resize(at + stride);
    }
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

struct Parked {
    std::vector<uint8_t> state;
    std::vector<core::ConversationKv> cells;
};

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    mg::Pack pk;
    std::string perr;
    if (!mg::open_pack(pack, pk, perr)) {
        std::fprintf(stderr, "pack: %s\n", perr.c_str());
        return 1;
    }
    const std::string vec = (std::filesystem::temp_directory_path() / "museglimmer_cvec_test.gguf").string();
    if (!write_vector(vec, pk.geo.n_layers, pk.geo.n_embd)) {
        std::fprintf(stderr, "cannot write %s\n", vec.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    req.kv = "nvfp4";
    req.vram_reserve_mib = 300;
    req.vram_reserve_given = true;
    req.cvec.files = {{vec, 1.0f}};
    req.cvec.project = true;
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    const int64_t nv = started.model->desc().n_vocab;

    constexpr int kPrompt = 40;
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = 1000 + (int32_t) ((i * 7919) % 100000);
    // the prompt read to its last row, then the window on that row: its logits
    const auto read = [&]() {
        model::PrefillRequest p;
        p.tokens = prompt.data(), p.n_tokens = kPrompt - 1, p.pos = 0, p.total_tokens = kPrompt - 1;
        need(s.prefill_chunk(p), "prefill");
    };
    const auto last = [&]() {
        std::vector<float> logits((size_t) nv);
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &prompt.back(), r.n_tokens = 1, r.pos = kPrompt - 1, r.next_token = &next, r.logits = logits.data();
        need(s.decode_window(r), "decode");
        return logits;
    };
    const auto request = [&](bool on) {
        s.set_control_vector(on);
        read();
        return last();
    };
    const auto same = [](const std::vector<float>& x, const std::vector<float>& y) {
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
    };
    const auto park = [&]() {
        Parked p;
        p.state = save(s, kPrompt - 1);
        need(s.save_cells(p.cells, kPrompt - 1), "save_cells");
        return p;
    };
    const auto resume = [&](bool on, const Parked& p) {
        s.set_control_vector(on);
        need(s.restore_cells(p.cells, kPrompt - 1), "restore_cells");
        if (!restore(s, p.state, kPrompt - 1)) {
            std::fprintf(stderr, "restore failed\n");
            std::exit(1);
        }
        return last();
    };

    const std::vector<float> on = request(true), off = request(false);
    bool finite = true;
    for (const std::vector<float>* v : {&on, &off})
        for (float x : *v)
            if (!std::isfinite(x)) finite = false;
    check(finite, "every logit is finite with the vector on and off");
    check(!same(on, off), "the vector changes the logits");
    check(same(request(true), on), "on after off: the first on request's bits");
    check(same(request(false), off), "off after on: the first off request's bits");
    check(same(request(true), on) && same(request(false), off) && same(request(false), off) && same(request(true), on),
          "on, off, off, on: each request its own setting's bits");

    // a prompt parked with one setting, a request with the other, then the parked prompt put back and continued
    s.set_control_vector(true);
    read();
    const Parked parked_on = park();
    check(same(request(false), off), "an off request after an on prompt was parked: the off bits");
    check(same(resume(true, parked_on), on), "the on prompt put back after an off request: the on bits");
    s.set_control_vector(false);
    read();
    const Parked parked_off = park();
    check(same(request(true), on), "an on request after an off prompt was parked: the on bits");
    check(same(resume(false, parked_off), off), "the off prompt put back after an on request: the off bits");

    std::error_code ec;
    std::filesystem::remove(vec, ec);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
