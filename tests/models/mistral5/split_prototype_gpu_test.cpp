// tests/models/mistral5/split_prototype_gpu_test.cpp - GPU prototype tests for Mistral 5 split optimizations.
// Needs two sm_120 GPUs; exits 77 without them.
#include "basalt/core/card_link.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/program/gpu_select.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/split_prototype.hpp"
#include "models/mistral5/split_run.hpp"
#include "basalt/kernels/mx_vhead.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <filesystem>
#include <memory>
#include <system_error>
#include <utility>
namespace {

using basalt::models::mistral5::split_prototype::TransportRingEvent;
using basalt::models::mistral5::split_prototype::TransportRingEventKind;
using basalt::models::mistral5::split_prototype::TransportRingObserver;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

std::vector<int> sm120_devices() {
    std::vector<int> out;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return out;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major != 12) continue;
        cudaSetDevice(d);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (2ull << 30)) out.push_back(d);
    }
    cudaSetDevice(prev);
    return out;
}

int find_event(const std::vector<TransportRingEvent>& events, TransportRingEventKind kind, int slice, int slot) {
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].kind == kind && events[i].slice == slice && events[i].slot == slot) return (int) i;
    }
    return -1;
}

bool verify_ring_order(const TransportRingObserver& obs, bool peer, std::string& why) {
    if (obs.slices_run < 4) {
        why = "expected at least 4 slices to exercise 2-slot reuse, got " + std::to_string(obs.slices_run);
        return false;
    }
    if (obs.slice_loop_stream_syncs != 0) {
        why = "unexpected cudaStreamSynchronize inside slice loop: " + std::to_string(obs.slice_loop_stream_syncs);
        return false;
    }
    if (obs.drain_stream_syncs != 2) {
        why = "expected 2 drain cudaStreamSynchronize calls, got " + std::to_string(obs.drain_stream_syncs);
        return false;
    }
    if (obs.total_stream_syncs != obs.slice_loop_stream_syncs + obs.drain_stream_syncs) {
        why = "stream sync count mismatch: total=" + std::to_string(obs.total_stream_syncs) +
              " loop=" + std::to_string(obs.slice_loop_stream_syncs) +
              " drain=" + std::to_string(obs.drain_stream_syncs);
        return false;
    }
    int last_consumed = -1;
    for (int s = 0; s < obs.slices_run; ++s) {
        const int slot = s % 2;
        const int src_copy = find_event(obs.events, TransportRingEventKind::kSourceCopy, s, slot);
        const int ready = find_event(obs.events, TransportRingEventKind::kReadyRecord, s, slot);
        const int dst_wait = find_event(obs.events, TransportRingEventKind::kDestWaitReady, s, slot);
        const int consumed = find_event(obs.events, TransportRingEventKind::kConsumedRecord, s, slot);
        if (src_copy < 0 || ready < 0 || dst_wait < 0 || consumed < 0) {
            why = "missing ring event on slice " + std::to_string(s);
            return false;
        }
        if (!(src_copy < ready && ready < dst_wait && dst_wait < consumed)) {
            why = "out-of-order events on slice " + std::to_string(s);
            return false;
        }
        if (!peer) {
            const int dst_copy = find_event(obs.events, TransportRingEventKind::kDestCopy, s, slot);
            if (!(dst_wait < dst_copy && dst_copy < consumed)) {
                why = "mapped destination H2D copy not ordered between wait(ready) and record(consumed) on slice " +
                      std::to_string(s);
                return false;
            }
        }
        if (s >= 2) {
            const int prev_consumed = find_event(obs.events, TransportRingEventKind::kConsumedRecord, s - 2, slot);
            const int wait_consumed = find_event(obs.events, TransportRingEventKind::kSourceWaitConsumed, s, slot);
            const int reuse = find_event(obs.events, TransportRingEventKind::kSlotReuse, s, slot);
            if (prev_consumed < 0 || wait_consumed < 0 || reuse < 0) {
                why = "missing reuse/backpressure event on slice " + std::to_string(s);
                return false;
            }
            if (!(prev_consumed < wait_consumed && wait_consumed < reuse && reuse < src_copy)) {
                why = "slot reuse not gated by prior consumed event on slice " + std::to_string(s);
                return false;
            }
        }
        if (s == obs.slices_run - 1) last_consumed = consumed;
    }
    int loop_sync_events = 0;
    int drain_sync_events = 0;
    for (size_t i = 0; i < obs.events.size(); ++i) {
        if (obs.events[i].kind != TransportRingEventKind::kStreamSynchronize) continue;
        if ((int) i <= last_consumed || obs.events[i].slice >= 0) {
            ++loop_sync_events;
        } else {
            ++drain_sync_events;
        }
    }
    if (loop_sync_events != 0) {
        why = "recorded kStreamSynchronize inside slice loop: " + std::to_string(loop_sync_events);
        return false;
    }
    if (drain_sync_events != 2) {
        why = "expected 2 kStreamSynchronize events during drain, got " + std::to_string(drain_sync_events);
        return false;
    }
    return true;
}

void test_transport_ring_probe(const std::vector<int>& devs) {
    constexpr int kEmbd = 5120;
    int src_dev = devs[0];
    int dst_dev = devs[1];
    bool peer_ok = false;
    for (size_t i = 0; i < devs.size() && !peer_ok; ++i) {
        for (size_t j = 0; j < devs.size() && !peer_ok; ++j) {
            if (i == j) continue;
            if (basalt::core::can_access_peer(devs[i], devs[j])) {
                src_dev = devs[i];
                dst_dev = devs[j];
                peer_ok = true;
            }
        }
    }
    const int row_cases[] = {16, 352};
    for (int rows : row_cases) {
        const std::string tag = "transport_ring_probe mapped rows=" + std::to_string(rows) + " (" +
                                std::to_string(src_dev) + "->" + std::to_string(dst_dev) + ")";
        std::string err;
        TransportRingObserver obs;
        const bool ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
            src_dev, dst_dev, rows, kEmbd, false, err, &obs);
        check(ok && err.empty(), tag + " runs cleanly" + (err.empty() ? "" : " (" + err + ")"));
        check(obs.bitwise_match, tag + " bitwise parity vs synchronous reference");
        std::string order_why;
        const bool ordered = verify_ring_order(obs, false, order_why);
        check(ordered, tag + " event ordering, zero slice-loop sync, and drain syncs" +
                           (order_why.empty() ? "" : " (" + order_why + ")"));
    }

    if (peer_ok) {
        for (int rows : row_cases) {
            const std::string tag = "transport_ring_probe peer rows=" + std::to_string(rows) + " (" +
                                    std::to_string(src_dev) + "->" + std::to_string(dst_dev) + ")";
            std::string err;
            TransportRingObserver obs;
            const bool ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
                src_dev, dst_dev, rows, kEmbd, true, err, &obs);
            check(ok && err.empty(), tag + " runs cleanly" + (err.empty() ? "" : " (" + err + ")"));
            check(obs.bitwise_match, tag + " bitwise parity vs synchronous reference");
            std::string order_why;
            const bool ordered = verify_ring_order(obs, true, order_why);
            check(ordered, tag + " event ordering, zero slice-loop sync, and drain syncs" +
                               (order_why.empty() ? "" : " (" + order_why + ")"));
        }
    } else {
        for (int rows : row_cases) {
            std::printf("skip transport_ring_probe peer parity rows=%d (%d->%d): unverified — no verified cross-GPU P2P pair\n",
                        rows, src_dev, dst_dev);
        }
        std::string reject_err;
        const bool rejected = !basalt::models::mistral5::split_prototype::transport_ring_probe(
            src_dev, dst_dev, 16, kEmbd, true, reject_err);
        check(rejected && !reject_err.empty(),
              "transport_ring_probe rejects unverified cross-GPU peer mode");
    }

    // Exercise the 6-argument public prototype signature directly (cross-GPU mapped).
    std::string err;
    const bool direct_ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
        src_dev, dst_dev, 16, kEmbd, false, err);
    check(direct_ok && err.empty(),
          std::string("transport_ring_probe 6-arg signature (mapped ") + std::to_string(src_dev) + "->" +
              std::to_string(dst_dev) + ")" + (err.empty() ? "" : " (" + err + ")"));
}

}  // namespace

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

bool file_nonempty(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fclose(f);
    return n > 0;
}

std::string resolve_pack(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (file_nonempty(argv[i])) return argv[i];
    if (const char* e = std::getenv("BASALT_MISTRAL5_PACK"); e && *e && file_nonempty(e)) return e;
#ifdef MISTRAL5_SRC_DIR
    const std::string out = (std::filesystem::temp_directory_path() / "mistral5_tiny.basalt").string();
    for (const std::string& py : {std::string("python3"), std::string(MISTRAL5_SRC_DIR) + "/.venv/bin/python", std::string("python")}) {
        const std::string cmd = "'" + py + "' '" + std::string(MISTRAL5_SRC_DIR) + "/tools/convert/mistral5_tiny_pack.py' '" + out + "' >/dev/null 2>&1";
        if (std::system(cmd.c_str()) == 0 && file_nonempty(out)) return out;
    }
#endif
    return "";
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

[[noreturn]] void die(const char* what, const std::string& msg) {
    std::fprintf(stderr, "%s: %s\n", what, msg.c_str());
    std::exit(1);
}

std::vector<int32_t> make_prompt(int n, uint32_t seed = 12345) {
    std::vector<int32_t> out((size_t) n);
    uint32_t x = seed;
    for (int32_t& t : out) {
        x = x * 1664525u + 1013904223u;
        t = 1000 + (int32_t) ((x >> 8) % 256);
    }
    return out;
}

struct Saved {
    basalt::core::RunningState rs;
    std::vector<uint8_t> bytes;
};

Saved save_state(basalt::model::ModelSession& s, int64_t pos) {
    Saved sv;
    if (const basalt::model::Result e = s.running_state(pos, true, sv.rs); !e.ok()) die("running_state", e.message);
    sv.bytes.resize(sv.rs.bytes());
    std::memcpy(sv.bytes.data(), sv.rs.head.data(), sv.rs.head.size());
    std::string err;
    if (!basalt::core::running_copy_out(sv.rs, sv.bytes.data(), err)) die("running_copy_out", err);
    return sv;
}

void restore_state(basalt::model::ModelSession& s, int64_t pos, const Saved& sv) {
    basalt::core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok()) die("running_state", "restore description failed");
    if (rs.bytes() != sv.bytes.size()) die("restore_state", "state bytes differ");
    std::string err;
    if (!basalt::core::running_copy_in(rs, sv.bytes.data(), err)) die("running_copy_in", err);
    if (const basalt::model::Result e = s.running_restored(pos, sv.bytes.data()); !e.ok()) die("running_restored", e.message);
}

uint64_t state_hash(basalt::model::ModelSession& s, int64_t pos) {
    const Saved sv = save_state(s, pos);
    return fnv(sv.bytes.data(), sv.bytes.size());
}

int32_t window(basalt::model::ModelSession& s, const int32_t* tok, int T, int64_t pos, int V,
               std::vector<int32_t>& picks, std::vector<uint64_t>& logits) {
    std::vector<int32_t> rows((size_t) T, -1);
    std::vector<float> lg((size_t) V, 0.f);
    basalt::model::DecodeRequest r;
    r.tokens = tok;
    r.n_tokens = T;
    r.pos = pos;
    r.row_tokens = rows.data();
    r.logits = lg.data();
    if (const basalt::model::Result e = s.decode_window(r); !e.ok()) die("decode", e.message);
    picks.insert(picks.end(), rows.begin(), rows.end());
    logits.push_back(fnv(lg.data(), (size_t) V * sizeof(float)));
    return rows.back();
}

void capture_drafts(basalt::model::ModelSession& s, int32_t anchor, int64_t pos, std::vector<int32_t>& ids_out) {
    constexpr int kCap = 8;
    if (const basalt::model::Result e = s.draft_begin(anchor, pos, 3); !e.ok()) die("draft_begin", e.message);
    int32_t ids[kCap] = {};
    float conf[kCap] = {};
    int n = 0;
    if (const basalt::model::Result e = s.draft_end(ids, conf, 3, n, {}); !e.ok()) die("draft_end", e.message);
    if (n < 1) die("draft_end", "the drafter returned no tokens");
    ids_out.insert(ids_out.end(), ids, ids + n);
}

basalt::model::Started start_proto_model(const std::string& pack, const std::vector<int>& devs, bool prototype) {
    cudaSetDevice(devs[0]);
    const auto a = basalt::models::mistral5::make_adapter();
    basalt::model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2;
    req.draft = true;
    req.spec = 4;
    basalt::model::GpuCards cards;
    cards.mode = basalt::program::GpuMode::Split;
    cards.diag_cut = 2;
    for (int i = 0; i < 2; ++i) {
        basalt::model::GpuCards::Card k;
        k.device = devs[(size_t) i];
        k.index = devs[(size_t) i];
        k.label = "GPU " + std::to_string(devs[(size_t) i]);
        cards.cards.push_back(k);
    }
    req.gpus = cards;
    basalt::model::Started started;
    if (const basalt::model::Result e = a->start(req, started); !e.ok()) die("start", e.message);
    if ((int) started.sessions.size() < 2) die("start", "fewer than two sessions");
    if (prototype) {
        if (const auto* mm = dynamic_cast<const basalt::models::mistral5::Mistral5Model*>(started.model.get()))
            if (mm->split_shared()) mm->split_shared()->set_prototype_mode(true);
    }
    for (auto& s : started.sessions)
        if (const basalt::model::Result e = s->prepare(); !e.ok()) die("prepare", e.message);
    return started;
}

struct ProtoOut {
    std::vector<int32_t> batch_picks, decode_picks, verify_picks, verify_picks2;
    std::vector<uint64_t> batch_logits, decode_logits, verify_logits, verify_logits2, states;
};

ProtoOut run_proto_case(const std::string& pack, const std::vector<int>& devs, bool prototype) {
    basalt::model::Started started = start_proto_model(pack, devs, prototype);
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(32);
    const int64_t pos0 = (int64_t) prompt.size() - 1;  // 31
    for (auto& s : started.sessions) {
        basalt::model::PrefillRequest p;
        p.tokens = prompt.data();
        p.n_tokens = (int) prompt.size() - 1;
        p.total_tokens = p.n_tokens;
        if (const basalt::model::Result e = s->prefill_chunk(p); !e.ok()) die("prefill", e.message);
    }
    ProtoOut out;
    // Batch twice, restoring both sessions between runs so the second run replays the
    // per-card batch graphs captured by the first.
    const auto run_batch = [&]() {
        std::vector<int32_t> t0 = make_prompt(4, 777), t1 = make_prompt(4, 778);
        std::vector<int32_t> rows0(t0.size(), -1), rows1(t1.size(), -1);
        std::vector<float> l0((size_t) V, 0.f), l1((size_t) V, 0.f);
        basalt::model::DecodeRequest r[2];
        r[0].tokens = t0.data(); r[0].n_tokens = (int) t0.size(); r[0].pos = pos0;
        r[0].row_tokens = rows0.data(); r[0].logits = l0.data();
        r[1].tokens = t1.data(); r[1].n_tokens = (int) t1.size(); r[1].pos = pos0;
        r[1].row_tokens = rows1.data(); r[1].logits = l1.data();
        basalt::model::ModelSession* peers[2] = {started.sessions[0].get(), started.sessions[1].get()};
        if (const basalt::model::Result e = started.sessions[0]->decode_batch(peers, r, 2); !e.ok())
            die("decode_batch", e.message);
        out.batch_picks.insert(out.batch_picks.end(), rows0.begin(), rows0.end());
        out.batch_picks.insert(out.batch_picks.end(), rows1.begin(), rows1.end());
        out.batch_logits.push_back(fnv(l0.data(), (size_t) V * sizeof(float)));
        out.batch_logits.push_back(fnv(l1.data(), (size_t) V * sizeof(float)));
        out.states.push_back(state_hash(*started.sessions[0], pos0 + 4));
        out.states.push_back(state_hash(*started.sessions[1], pos0 + 4));
    };
    const Saved before0 = save_state(*started.sessions[0], pos0);
    const Saved before1 = save_state(*started.sessions[1], pos0);
    run_batch();
    restore_state(*started.sessions[0], pos0, before0);
    restore_state(*started.sessions[1], pos0, before1);
    run_batch();
    // Decode three one-row windows: keys_of starts at 1024 and caps at max_context=1024,
    // so all three share bucket {1024} and the second and third replay.
    basalt::model::ModelSession& s = *started.sessions[0];
    int32_t tok = prompt.back();
    int64_t pos = pos0 + 4;  // the batch windows advanced the session past pos0
    for (int i = 0; i < 3; ++i) tok = window(s, &tok, 1, pos++, V, out.decode_picks, out.decode_logits);
    out.states.push_back(state_hash(s, pos));
    // Speculative verify twice, restoring between runs so the second replays.
    const Saved before_v = save_state(s, pos);
    const auto run_verify = [&](std::vector<int32_t>& picks, std::vector<uint64_t>& logits) {
        std::vector<int32_t> drafts;
        capture_drafts(s, tok, pos, drafts);
        std::vector<int32_t> tokens = {tok};
        tokens.insert(tokens.end(), drafts.begin(), drafts.end());
        std::vector<int32_t> rows(tokens.size(), -1);
        std::vector<float> lg((size_t) V, 0.f);
        basalt::model::DecodeRequest r;
        r.tokens = tokens.data(); r.n_tokens = (int) tokens.size(); r.pos = pos;
        r.row_tokens = rows.data(); r.logits = lg.data();
        if (const basalt::model::Result e = s.decode_window(r); !e.ok()) die("verify", e.message);
        picks.insert(picks.end(), rows.begin(), rows.end());
        logits.push_back(fnv(lg.data(), (size_t) V * sizeof(float)));
        int keep = (int) tokens.size();
        for (size_t i = 0; i + 1 < tokens.size(); ++i)
            if (rows[i] != tokens[i + 1]) { keep = (int) i + 1; break; }
        out.states.push_back(state_hash(s, pos + keep));
    };
    run_verify(out.verify_picks, out.verify_logits);
    restore_state(s, pos, before_v);
    run_verify(out.verify_picks2, out.verify_logits2);
    return out;
}

void check_graph_caches(const std::vector<int>& devs, const std::string& pack);

void test_graph_prototype_per_card_capture(const std::vector<int>& devs, const std::string& pack) {
    using namespace basalt::models::mistral5;
    // With prototype mode off (the shipped split path) the capture observer must stay
    // completely untouched: no events, no counters, no captures.
    split_prototype::graph_capture_observer_for_test() = split_prototype::GraphCaptureObserver{};
    const ProtoOut direct = run_proto_case(pack, devs, false);
    {
        const auto& off = split_prototype::graph_capture_observer_for_test();
        check(off.events.empty() && off.captures_started == 0 && off.captures_completed == 0 &&
              off.captured_waits == 0 && off.captured_records == 0 && off.captured_peer_copy_outs == 0 &&
              off.outside_waits == 0 && off.outside_records == 0 && off.outside_peer_copy_outs == 0 && !off.capturing,
              "capture observer records nothing while prototype mode is off");
    }
    split_prototype::graph_capture_observer_for_test() = split_prototype::GraphCaptureObserver{};
    const ProtoOut proto = run_proto_case(pack, devs, true);
    check(proto.batch_picks == direct.batch_picks && proto.batch_logits == direct.batch_logits,
          "graph prototype batch picks/logits bitwise match direct execution (two runs each)");
    check(proto.decode_picks == direct.decode_picks && proto.decode_logits == direct.decode_logits,
          "graph prototype decode picks/logits bitwise match direct execution (capture + replay)");
    check(proto.verify_picks == direct.verify_picks && proto.verify_logits == direct.verify_logits &&
          proto.verify_picks2 == direct.verify_picks && proto.verify_logits2 == direct.verify_logits,
          "graph prototype speculative verify bitwise matches direct execution (capture + replay)");
    check(proto.states == direct.states,
          "graph prototype running-state hashes bitwise match direct execution");
    check_graph_caches(devs, pack);
    const auto& obs = split_prototype::graph_capture_observer_for_test();
    check(obs.captures_started > 0 && obs.captures_started == obs.captures_completed,
          "graph prototype opened and closed per-card captures");
    check(obs.captured_waits == 0 && obs.captured_records == 0 && obs.captured_peer_copy_outs == 0,
          "graph prototype captured no destination wait, cross-card record, or peer copy-out");
    check(obs.outside_waits > 0 && obs.outside_records > 0,
          "graph prototype hops were observed outside capture");
    check(!obs.capturing, "graph prototype left no capture open");
}

void check_graph_caches(const std::vector<int>& devs, const std::string& pack) {
    using namespace basalt::models::mistral5;
    basalt::model::Started started = start_proto_model(pack, devs, true);
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(32);
    const int64_t pos0 = (int64_t) prompt.size() - 1;
    for (auto& s : started.sessions) {
        basalt::model::PrefillRequest p;
        p.tokens = prompt.data();
        p.n_tokens = (int) prompt.size() - 1;
        p.total_tokens = p.n_tokens;
        if (const basalt::model::Result e = s->prefill_chunk(p); !e.ok()) die("prefill", e.message);
    }
    const auto* mm = dynamic_cast<const Mistral5Model*>(started.model.get());
    if (!mm || !mm->split_shared()) { check(false, "graph cache check needs a split model"); return; }
    SplitShared* sp = mm->split_shared();
    // One batch window (captures per-card batch graphs), then two decode windows (capture + replay).
    // Pin the distinct-key capture count: batch = 2 bodies + card-0 finish_head = 3,
    // first decode = 2 bodies + card-0 finish_head = 3, second decode = replay only.
    split_prototype::graph_capture_observer_for_test() = split_prototype::GraphCaptureObserver{};
    {
        std::vector<int32_t> t0 = make_prompt(4, 777), t1 = make_prompt(4, 778);
        std::vector<int32_t> rows0(t0.size(), -1), rows1(t1.size(), -1);
        std::vector<float> l0((size_t) V, 0.f), l1((size_t) V, 0.f);
        basalt::model::DecodeRequest r[2];
        r[0].tokens = t0.data(); r[0].n_tokens = (int) t0.size(); r[0].pos = pos0;
        r[0].row_tokens = rows0.data(); r[0].logits = l0.data();
        r[1].tokens = t1.data(); r[1].n_tokens = (int) t1.size(); r[1].pos = pos0;
        r[1].row_tokens = rows1.data(); r[1].logits = l1.data();
        basalt::model::ModelSession* peers[2] = {started.sessions[0].get(), started.sessions[1].get()};
        if (const basalt::model::Result e = started.sessions[0]->decode_batch(peers, r, 2); !e.ok())
            die("decode_batch", e.message);
    }
    check(split_prototype::graph_capture_observer_for_test().captures_started == 3 &&
          split_prototype::graph_capture_observer_for_test().captures_completed == 3,
          "graph prototype batch window captured exactly 3 distinct graphs (2 bodies + finish_head)");
    Session* leader = dynamic_cast<Session*>(started.sessions[0].get());
    if (!leader) { check(false, "graph cache check needs a Session"); return; }
    int32_t tok = prompt.back();
    int64_t pos = pos0 + 4;  // the batch window advanced the session past pos0
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
    // Prefill may already have captured decode shapes; snapshot so the decode
    // windows below must add exactly one new body per card, and no more.
    std::vector<size_t> decode_sizes_before, decode_bodies_before;
    for (const auto& cache : leader->split_decode_graph_caches()) {
        decode_sizes_before.push_back(cache ? cache->size() : 0);
        decode_bodies_before.push_back(cache ? cache->valid_bodies() : 0);
    }
    tok = window(*leader, &tok, 1, pos++, V, picks, logits);
    check(split_prototype::graph_capture_observer_for_test().captures_started == 6 &&
          split_prototype::graph_capture_observer_for_test().captures_completed == 6,
          "graph prototype first decode window captured exactly 3 more distinct graphs");
    tok = window(*leader, &tok, 1, pos++, V, picks, logits);
    check(split_prototype::graph_capture_observer_for_test().captures_started == 6 &&
          split_prototype::graph_capture_observer_for_test().captures_completed == 6,
          "graph prototype second decode window replayed with no new capture");
    const auto& decode_caches = leader->split_decode_graph_caches();
    const auto& batch_caches = leader->split_serial_batch_graph_caches();
    check(decode_caches.size() == 2 && batch_caches.size() == 2,
          "graph prototype keeps one decode and one batch cache per card");
    bool all_on_card = true, off_card = false;
    for (int c = 0; c < 2; ++c)
        if (TierExperts* ex = mm->experts(c)) {
            all_on_card = all_on_card && ex->all_on_card();
            off_card = off_card || ex->off_card();
        }
    for (int c = 0; c < 2; ++c) {
        const SplitGraphKey key = split_decode_graph_key(c, 1024, all_on_card, off_card, 1, 1, 0, false,
                                                         sp->window_hop_transport(c));
        check(key.bucket == std::vector<int64_t>{1024} &&
              key.fields == std::vector<uint64_t>{(uint64_t) c, all_on_card ? 1u : 0u, off_card ? 1u : 0u, 1, 1, 0, 0,
                                                  (uint64_t) (uint32_t) sp->window_hop_transport(c)},
              "graph prototype decode key fields are exactly card/residency/head/rows/vhead/adapted/copy_out");
        check((size_t) c < decode_sizes_before.size() && decode_caches[(size_t) c] &&
              decode_caches[(size_t) c]->size() == decode_sizes_before[(size_t) c] + 1 &&
              decode_caches[(size_t) c]->valid_bodies() == decode_bodies_before[(size_t) c] + 1,
              "graph prototype decode windows add exactly one body per card " + std::to_string(c));
        const SplitGraphSet* set = decode_caches[(size_t) c] ? decode_caches[(size_t) c]->find(key) : nullptr;
        check(set && set->body.valid(),
              "graph prototype has a valid decode body graph on card " + std::to_string(c));
        if (c == 0)
            check(set && set->finish_head && set->finish_head->valid(),
                  "graph prototype has a valid card-0 decode finish_head graph");
        else
            check(set && !set->finish_head.has_value(),
                  "graph prototype leaves finish_head empty on card " + std::to_string(c));
    }
    for (int c = 0; c < 2; ++c) {
        const auto& cache = batch_caches[(size_t) c];
        check(cache && cache->size() == 1 && cache->valid_bodies() == 1,
              "graph prototype has exactly one batch body per card " + std::to_string(c));
        if (c == 0)
            check(cache && cache->any_finish_head_valid(), "graph prototype has a valid card-0 batch finish_head graph");
        else
            check(cache && !cache->any_finish_head(), "graph prototype leaves batch finish_head empty on card " + std::to_string(c));
    }
    check(leader->batch_captured() == false, "graph prototype keeps Session::batch_captured() == false");
    // Stale-bucket eviction on real captured graphs: a keep bucket of {2048} drops
    // the {1024} sets, keeping the current bucket drops nothing.
    if (decode_caches.size() == 2 && decode_caches[0] && decode_caches[1]) {
        const size_t keep_size = decode_caches[1]->size();
        check(decode_caches[1]->evict_bucket({1024}) == 0 && decode_caches[1]->size() == keep_size,
              "graph prototype evict_bucket keeps the current decode bucket");
        const size_t drop_size = decode_caches[0]->size();
        check(decode_caches[0]->evict_bucket({2048}) == drop_size && decode_caches[0]->size() == 0,
              "graph prototype evict_bucket drops stale decode buckets");
    } else {
        check(false, "graph prototype eviction check needs two decode caches");
    }
}

void test_graph_prototype_vhead_finish_head(const std::vector<int>& devs, const std::string& pack) {
    using namespace basalt::models::mistral5;
    // Regression for the split decode graph key: with vhead != 0, card 0's body
    // and finish_head must share one SplitGraphSet key. The pre-fix
    // `finish_head ? vhead : 0` keyed the body with vhead 0 and the finish_head
    // with vhead 1, so the finish_head lookup missed and ran direct every time.
    basalt::model::Started started = start_proto_model(pack, devs, true);
    const std::vector<int32_t> prompt = make_prompt(32);
    const int64_t pos0 = (int64_t) prompt.size() - 1;
    for (auto& s : started.sessions) {
        basalt::model::PrefillRequest p;
        p.tokens = prompt.data();
        p.n_tokens = (int) prompt.size() - 1;
        p.total_tokens = p.n_tokens;
        if (const basalt::model::Result e = s->prefill_chunk(p); !e.ok()) die("prefill", e.message);
    }
    Session* leader = dynamic_cast<Session*>(started.sessions[0].get());
    const auto* mm = dynamic_cast<const Mistral5Model*>(started.model.get());
    if (!leader || !mm || !mm->split_shared()) { check(false, "vhead finish_head check needs a split Session"); return; }
    SplitShared* sp = mm->split_shared();
    check(mm->vproxy() != nullptr && mm->vhead_scratch() != nullptr &&
              basalt::kernels::mx_vhead_supported((int) mm->geo().n_embd, (int) mm->geo().n_vocab, 1),
          "vhead finish_head fixture admits the card-0 vhead proxy and scratch");
    if (!mm->vproxy() || !mm->vhead_scratch()) return;
    cudaSetDevice(devs[0]);
    const int32_t tok = prompt.back();
    split_prototype::graph_capture_observer_for_test() = split_prototype::GraphCaptureObserver{};
    std::string err;
    const bool ok1 = leader->split_forward_prototype(&tok, 1, pos0, 1, nullptr, err, 1);
    check(ok1, "vhead=1 prototype decode window runs" + (err.empty() ? "" : " (" + err + ")"));
    const auto& obs1 = split_prototype::graph_capture_observer_for_test();
    check(obs1.captures_started == 3 && obs1.captures_completed == 3,
          "first vhead=1 decode window captured 2 bodies plus the card-0 finish_head");
    const bool ok2 = leader->split_forward_prototype(&tok, 1, pos0 + 1, 1, nullptr, err, 1);
    check(ok2, "second vhead=1 prototype decode window runs" + (err.empty() ? "" : " (" + err + ")"));
    const auto& obs2 = split_prototype::graph_capture_observer_for_test();
    check(obs2.captures_started == 3 && obs2.captures_completed == 3,
          "second vhead=1 decode window replayed body and finish_head with no new capture");
    bool all_on_card = true, off_card = false;
    for (int c = 0; c < 2; ++c)
        if (TierExperts* ex = mm->experts(c)) {
            all_on_card = all_on_card && ex->all_on_card();
            off_card = off_card || ex->off_card();
        }
    const SplitGraphKey key = split_decode_graph_key(0, 1024, all_on_card, off_card, 1, 1, 1, false,
                                                     sp->window_hop_transport(0));
    const auto& caches = leader->split_decode_graph_caches();
    const SplitGraphSet* set = caches.size() == 2 && caches[0] ? caches[0]->find(key) : nullptr;
    check(set && set->body.valid() && set->finish_head && set->finish_head->valid(),
          "card-0 vhead=1 key holds body and finish_head in one SplitGraphSet");
    check(leader->batch_captured() == false, "vhead finish_head check keeps Session::batch_captured() == false");
}
void test_graph_prototype_embeds_bypass(const std::vector<int>& devs, const std::string& pack) {

    using namespace basalt::models::mistral5;
    basalt::model::Started started = start_proto_model(pack, devs, true);
    const std::vector<int32_t> prompt = make_prompt(32);
    const int64_t pos0 = (int64_t) prompt.size() - 1;
    for (auto& s : started.sessions) {
        basalt::model::PrefillRequest p;
        p.tokens = prompt.data();
        p.n_tokens = (int) prompt.size() - 1;
        p.total_tokens = p.n_tokens;
        if (const basalt::model::Result e = s->prefill_chunk(p); !e.ok()) die("prefill", e.message);
    }
    Session* leader = dynamic_cast<Session*>(started.sessions[0].get());
    const auto* mm = dynamic_cast<const Mistral5Model*>(started.model.get());
    if (!leader || !mm || !mm->split_shared()) { check(false, "embeds bypass check needs a split Session"); return; }
    SplitShared* sp = mm->split_shared();
    const int E = mm->geo().n_embd;
    cudaSetDevice(devs[0]);
    const int32_t tok = prompt.back();
    split_prototype::graph_capture_observer_for_test() = split_prototype::GraphCaptureObserver{};
    std::vector<size_t> decode_sizes_before;
    for (const auto& cache : leader->split_decode_graph_caches())
        decode_sizes_before.push_back(cache ? cache->size() : 0);
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::vector<float> host((size_t) E, 0.01f * (float) (attempt + 1));
        float* dev_embeds = nullptr;
        if (cudaMalloc(&dev_embeds, host.size() * sizeof(float)) != cudaSuccess) {
            check(false, "embeds bypass check could not allocate device embeds");
            return;
        }
        if (cudaMemcpy(dev_embeds, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(dev_embeds);
            check(false, "embeds bypass check could not upload device embeds");
            return;
        }
        std::string err;
        const bool ok = leader->split_forward_prototype(&tok, 1, pos0 + attempt, 1, dev_embeds, err);
        check(ok, "graph prototype embeds call runs direct with a fresh device pointer" + (err.empty() ? "" : " (" + err + ")"));
        (void) sp->sync();
        cudaFree(dev_embeds);
        const auto& obs = split_prototype::graph_capture_observer_for_test();
        check(obs.captures_started == 0 && obs.captures_completed == 0,
              "graph prototype captures nothing when embeds != nullptr");
        bool caches_unchanged = leader->split_decode_graph_caches().size() == decode_sizes_before.size();
        for (size_t i = 0; i < decode_sizes_before.size() && caches_unchanged; ++i)
            caches_unchanged = !leader->split_decode_graph_caches()[i] ||
                               leader->split_decode_graph_caches()[i]->size() == decode_sizes_before[i];
        check(caches_unchanged, "graph prototype adds no decode graph for embeds calls");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<int> devs = sm120_devices();
    const std::string pack = resolve_pack(argc, argv);
    if (devs.size() < 2) {
        std::printf("skip mistral5_split_prototype_gpu_test: need 2 sm_120 GPUs, found %zu\n", devs.size());
        return 77;
    }
    test_transport_ring_probe(devs);
    if (!pack.empty()) test_graph_prototype_per_card_capture(devs, pack);
    if (!pack.empty()) test_graph_prototype_embeds_bypass(devs, pack);
    if (!pack.empty()) test_graph_prototype_vhead_finish_head(devs, pack);
    else std::printf("skip test_graph_prototype_per_card_capture: no Mistral 5 tiny pack\n");
    std::printf("\nmistral5_split_prototype_gpu_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
