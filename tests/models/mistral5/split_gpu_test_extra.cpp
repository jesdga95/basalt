// tests/models/mistral5/split_gpu_test_extra.cpp - the split GPU tests split out of split_gpu_test.cpp:
// the peer prompts, the mixed-hop GPU parity, the async host-bounce events, and the batch-captured,
// idle-KV and GDP/MoE-overlap gates.  Needs the same pack and two sm_120 GPUs as split_gpu_test.cpp;
// exits 77 without them.

#include "split_gpu_test_support.hpp"

namespace {

void try_peer(const model::ModelAdapter& a, const std::string& pack, const std::vector<int>& devs) {
    if (devs.size() < 2) return;
    cudaSetDevice(devs[0]);
    Setup su;
    su.cards = 2;
    su.slots = 1;
    su.prompt = 32;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    req.draft = true;
    req.spec = 4;
    req.gpus = cards_of(su, devs, program::GpuMode::Peer);
    model::Started started;
    const model::Result e = a.start(req, started);
    if (!e.ok()) {
        std::printf("skip peer mode: the tiny pack's start was refused (%s)\n", e.message.c_str());
        return;
    }
    check(true, "peer mode still starts on the tiny pack");
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (!s->prepare().ok()) {
        check(false, "peer mode session prepares");
        return;
    }
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(su.prompt);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = su.prompt - 1;
    p.total_tokens = p.n_tokens;
    if (const model::Result r = s->prefill_chunk(p); !r.ok()) die("peer prefill", r.message);
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
    int32_t tok = prompt.back();
    int64_t pos = su.prompt - 1;
    for (int i = 0; i < 2; ++i) tok = window(*s, &tok, 1, pos++, V, picks, logits);
    check(tok >= 0 && tok < V, "peer mode decodes a token in the vocabulary");
}

// Three peer cards (two peers): a 352-row prompt is past chunk_from() (320 rows; only fully resident TP2 uses 32), so the
// read runs as prompt chunks (ordinary upstream chunked prompt staging).
// Only start/prepare/prefill/decode success and in-vocabulary picks are asserted: the peer placement the start picks
// decides which experts are staged, so exact output equality against one card would be placement-dependent.
void try_peer3(const model::ModelAdapter& a, const std::string& pack, const std::vector<int>& devs) {
    if (devs.size() < 3) {
        std::printf("skip: three-card peer prompt needs three sm_120 GPUs with room for the tiny model (%d available)\n",
                    (int) devs.size());
        return;
    }
    cudaSetDevice(devs[0]);
    Setup su;
    su.cards = 3;
    su.slots = 1;
    su.prompt = 352;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    req.draft = true;
    req.spec = 4;
    req.gpus = cards_of(su, devs, program::GpuMode::Peer);
    model::Started started;
    const model::Result e = a.start(req, started);
    if (!e.ok()) {
        std::printf("skip three-card peer mode: the tiny pack's start was refused (%s)\n", e.message.c_str());
        return;
    }
    check(true, "three-card peer mode starts on the tiny pack");
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (!s->prepare().ok()) {
        check(false, "three-card peer mode session prepares");
        return;
    }
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(su.prompt);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = su.prompt - 1;
    p.total_tokens = p.n_tokens;
    if (const model::Result r = s->prefill_chunk(p); !r.ok()) die("peer3 prefill", r.message);
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
    int32_t tok = prompt.back();
    int64_t pos = su.prompt - 1;
    for (int i = 0; i < 2; ++i) tok = window(*s, &tok, 1, pos++, V, picks, logits);
    bool sane = picks.size() == 2 && logits.size() == 2;
    for (int32_t pick : picks) sane = sane && pick >= 0 && pick < V;
    check(sane, "three-card peer mode prefills a 351-token prompt in the 352-row setup and decodes in-vocabulary picks");
}

struct HopOverrideGuard {
    std::vector<models::mistral5::SplitHopTransport>& slot;
    std::vector<models::mistral5::SplitHopTransport> prev;
    explicit HopOverrideGuard(std::vector<models::mistral5::SplitHopTransport> next)
        : slot(models::mistral5::split_hop_transport_override_for_test()), prev(slot) {
        slot = std::move(next);
    }
    ~HopOverrideGuard() { slot = std::move(prev); }
};

void test_split_mixed_hop_gpu_parity(const model::ModelAdapter& a, const std::string& pack,
                                     const std::vector<int>& devs, const Out& ref) {
    const auto check_policy = [&](int cards, const std::vector<models::mistral5::SplitHopTransport>& hops,
                                  const std::string& tag) {
        HopOverrideGuard guard(hops);
        Setup su;
        su.cards = cards;
        su.mtp = true;
        if (cards == 2) {
            su.cut = 2;
        } else {
            su.given = true;
            su.shares = {0.336, 0.332, 0.332};
        }
        // Assert the production SplitShared transports, not just parity: window hops come from
        // init_optional_hops and prompt hops from ensure_prompt_hops after the prefill above.
        // A forced kPeer falls back to kAsyncMapped when peer access is not verified both ways,
        // and a shed planned budget (window_transport / prompt_transport == 0) forces kLegacyMapped.
        bool inspected = false;
        std::vector<models::mistral5::SplitHopTransport> actual_window, actual_prompt;
        const auto inspect = [&](const models::mistral5::Mistral5Model* mm) {
            const models::mistral5::SplitShared* sp = mm->split_shared();
            if (!sp) return;
            const auto& plan = mm->split_optional_plan();
            const auto expected = [&](bool prompt) {
                std::vector<models::mistral5::SplitHopTransport> out;
                for (int c = 0; c < cards; ++c) {
                    const bool fits = plan.cards.size() == (size_t) cards &&
                                     (prompt ? plan.cards[(size_t) c].prompt_transport > 0
                                             : plan.cards[(size_t) c].window_transport > 0);
                    if (!fits || c >= (int) hops.size()) {
                        out.push_back(models::mistral5::SplitHopTransport::kLegacyMapped);
                        continue;
                    }
                    auto want = hops[(size_t) c];
                    const int dst = (c + 1) % cards;
                    if (want == models::mistral5::SplitHopTransport::kPeer &&
                        !(core::can_access_peer(devs[(size_t) c], devs[(size_t) dst]) &&
                          core::can_access_peer(devs[(size_t) dst], devs[(size_t) c])))
                        want = models::mistral5::SplitHopTransport::kAsyncMapped;
                    out.push_back(want);
                }
                return out;
            };
            for (int c = 0; c < cards; ++c) {
                actual_window.push_back(sp->window_hop_transport(c));
                actual_prompt.push_back(sp->prompt_hop_transport(c));
            }
            check(actual_window == expected(false), "window_hop_transport selects the forced transports (" + tag + ")");
            check(actual_prompt == expected(true), "prompt_hop_transport selects the forced transports (" + tag + ")");
            inspected = true;
        };
        compare(ref, run(a, pack, su, devs, inspect), tag);
        check(inspected, "mixed-hop run inspects the production split transports (" + tag + ")");
    };

    check_policy(2,
                 {models::mistral5::SplitHopTransport::kLegacyMapped,
                  models::mistral5::SplitHopTransport::kLegacyMapped},
                 "mixed-hop forced legacy/legacy, 2 cards");
    check_policy(2,
                 {models::mistral5::SplitHopTransport::kAsyncMapped,
                  models::mistral5::SplitHopTransport::kAsyncMapped},
                 "mixed-hop forced async/async, 2 cards");
    check_policy(2,
                 {models::mistral5::SplitHopTransport::kAsyncMapped,
                  models::mistral5::SplitHopTransport::kLegacyMapped},
                 "mixed-hop async forward + legacy return, 2 cards");

    const bool peer01 = core::can_access_peer(devs[0], devs[1]) && core::can_access_peer(devs[1], devs[0]);
    if (peer01) {
        check_policy(2,
                     {models::mistral5::SplitHopTransport::kPeer,
                      models::mistral5::SplitHopTransport::kPeer},
                     "mixed-hop verified peer/peer, 2 cards");
    } else {
        std::printf("skip: cross-GPU P2P peer parity is unverified on this host (core::can_access_peer false for %d<->%d)\n",
                    devs[0], devs[1]);
        check_policy(2,
                     {models::mistral5::SplitHopTransport::kPeer,
                      models::mistral5::SplitHopTransport::kPeer},
                     "mixed-hop peer request falls back to async mapped, 2 cards");
    }

    if (devs.size() >= 3) {
        check_policy(3,
                     {models::mistral5::SplitHopTransport::kAsyncMapped,
                      models::mistral5::SplitHopTransport::kLegacyMapped,
                      models::mistral5::SplitHopTransport::kAsyncMapped},
                     "mixed-hop 3-card async/legacy/async fallback");
    } else {
        std::printf("skip: 3-card mixed-hop GPU parity needs three sm_120 GPUs (%d available)\n", (int) devs.size());
    }
}

void check_copy_host_async_case(const std::vector<int>& devs, int rows, int slice, bool expect_ok, int fail_slice,
                               const std::string& tag) {
    const int src_dev = devs[0];
    const int dst_dev = devs[1];
    constexpr int kEmbd = 5120;
    const int64_t per_row = (int64_t) models::mistral5::kStreams * kEmbd;
    const size_t total_elems = (size_t) rows * (size_t) per_row;
    const size_t total_bytes = total_elems * sizeof(float);
    const uint64_t hop_bytes = models::mistral5::split_handoff_streams_bytes(
        std::min(rows, models::mistral5::kSplitAsyncSliceRows), kEmbd);
    models::mistral5::SplitShared sp;
    sp.n_embd_ = kEmbd;
    models::mistral5::SplitHop hop;
    hop.transport = models::mistral5::SplitHopTransport::kAsyncMapped;
    hop.bytes = hop_bytes;
    hop.slot = 0;
    cudaStream_t src_stream = nullptr, dst_stream = nullptr;
    float* d_src = nullptr;
    float* d_dst = nullptr;
    bool alloc_ok = true;
    {
        const core::OnDevice on(src_dev);
        alloc_ok = alloc_ok && cudaStreamCreateWithFlags(&src_stream, cudaStreamNonBlocking) == cudaSuccess;
        alloc_ok = alloc_ok && cudaMalloc(&d_src, total_bytes) == cudaSuccess;
        for (int i = 0; i < 2 && alloc_ok; ++i) {
            alloc_ok = alloc_ok && cudaEventCreateWithFlags(&hop.ready[i], cudaEventDisableTiming) == cudaSuccess;
            alloc_ok = alloc_ok && cudaHostAlloc((void**) &hop.pinned[i], (size_t) hop_bytes,
                                                cudaHostAllocPortable) == cudaSuccess;
        }
    }
    {
        const core::OnDevice on(dst_dev);
        alloc_ok = alloc_ok && cudaStreamCreateWithFlags(&dst_stream, cudaStreamNonBlocking) == cudaSuccess;
        alloc_ok = alloc_ok && cudaMalloc(&d_dst, total_bytes) == cudaSuccess;
        for (int i = 0; i < 2 && alloc_ok; ++i) {
            alloc_ok = alloc_ok && cudaEventCreateWithFlags(&hop.consumed[i], cudaEventDisableTiming) == cudaSuccess;
        }
    }
    check(alloc_ok && src_stream && dst_stream && d_src && d_dst, tag + " allocates streams, buffers and hop slots");
    if (alloc_ok && src_stream && dst_stream && d_src && d_dst) {
    std::vector<float> h_in(total_elems);
    for (size_t i = 0; i < total_elems; ++i)
        h_in[i] = (float) ((int32_t) ((i % 997u) - 498u)) * 0.015625f;
    {
        const core::OnDevice on(src_dev);
        check(cudaMemcpyAsync(d_src, h_in.data(), total_bytes, cudaMemcpyHostToDevice, src_stream) == cudaSuccess &&
                  cudaStreamSynchronize(src_stream) == cudaSuccess,
              tag + " uploads its source pattern");
    }
    models::mistral5::async_host_bounce_observer_for_test() = models::mistral5::AsyncHostBounceObserver{};
    models::mistral5::async_host_bounce_observer_for_test().active = true;
    models::mistral5::async_host_bounce_fail_slice_for_test() = fail_slice;
    std::string err;
    const bool ok = sp.copy_host_async(hop, d_dst, dst_dev, d_src, src_dev, src_stream, rows, slice, dst_stream, err);
    const auto obs = models::mistral5::async_host_bounce_observer_for_test();
    models::mistral5::async_host_bounce_fail_slice_for_test() = -1;
    check(ok == expect_ok, tag + (expect_ok ? " succeeds" : " fails as injected") +
                               (err.empty() ? "" : " (" + err + ")"));
    check(expect_ok ? err.empty() : err.find("injected") != std::string::npos,
          tag + " preserves the first error on failure");
    check(obs.slice_loop_stream_syncs == 0, tag + " makes no cudaStreamSynchronize calls in the slice loop");
    check(expect_ok ? obs.total_stream_syncs == 0 : obs.drain_stream_syncs == 2 && obs.total_stream_syncs == 2,
          tag + (expect_ok ? " makes no host synchronizations on success" : " drains both streams on error"));
    check(obs.slices_run == (expect_ok ? models::mistral5::split_async_slice_count(rows, slice) : fail_slice) &&
          obs.calls == 1 && obs.total_slices == (expect_ok ? models::mistral5::split_async_slice_count(rows, slice) : fail_slice),
          tag + " reports the slices it completed");
    if (expect_ok) {
        std::vector<float> h_got(total_elems, 0.0f);
        {
            const core::OnDevice on(dst_dev);
            check(cudaStreamSynchronize(dst_stream) == cudaSuccess &&
                      cudaMemcpy(h_got.data(), d_dst, total_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                  tag + " drains and downloads its destination");
        }
        check(std::memcmp(h_got.data(), h_in.data(), total_bytes) == 0,
              tag + " is bitwise identical to its source pattern");
    } else {
        // copy_host_async already drained both streams; the resources must be safely destroyable.
        bool drained = true;
        {
            const core::OnDevice on(src_dev);
            drained = drained && cudaStreamSynchronize(src_stream) == cudaSuccess;
        }
        {
            const core::OnDevice on(dst_dev);
            drained = drained && cudaStreamSynchronize(dst_stream) == cudaSuccess;
        }
        check(drained, tag + " leaves both streams drained after the injected failure");
    }
    }
    {
        const core::OnDevice on(src_dev);
        if (src_stream) cudaStreamDestroy(src_stream);
        if (d_src) cudaFree(d_src);
        for (int i = 0; i < 2; ++i) {
            if (hop.ready[i]) cudaEventDestroy(hop.ready[i]);
            if (hop.pinned[i]) cudaFreeHost(hop.pinned[i]);
        }
    }
    {
        const core::OnDevice on(dst_dev);
        if (dst_stream) cudaStreamDestroy(dst_stream);
        if (d_dst) cudaFree(d_dst);
        for (int i = 0; i < 2; ++i) {
            if (hop.consumed[i]) cudaEventDestroy(hop.consumed[i]);
        }
    }
    (void) cudaGetLastError();
}
// Every failing branch of copy_host_async must drain both streams and preserve the
// first error, even when err was already set before the call.
void check_copy_host_async_error_drains(const std::vector<int>& devs) {
    const int src_dev = devs[0], dst_dev = devs[1];
    constexpr int kEmbd = 5120;
    constexpr int rows = 32, slice = 16;
    const int64_t per_row = (int64_t) models::mistral5::kStreams * kEmbd;
    const size_t total_elems = (size_t) rows * (size_t) per_row;
    const size_t total_bytes = total_elems * sizeof(float);
    const uint64_t hop_bytes = models::mistral5::split_handoff_streams_bytes(
        std::min(rows, models::mistral5::kSplitAsyncSliceRows), kEmbd);
    models::mistral5::SplitShared sp;
    sp.n_embd_ = kEmbd;
    models::mistral5::SplitHop hop;
    hop.transport = models::mistral5::SplitHopTransport::kAsyncMapped;
    hop.bytes = hop_bytes;
    hop.slot = 0;
    cudaStream_t src_stream = nullptr, dst_stream = nullptr;
    float* d_src = nullptr;
    float* d_dst = nullptr;
    bool alloc_ok = true;
    {
        const core::OnDevice on(src_dev);
        alloc_ok = alloc_ok && cudaStreamCreateWithFlags(&src_stream, cudaStreamNonBlocking) == cudaSuccess;
        alloc_ok = alloc_ok && cudaMalloc(&d_src, total_bytes) == cudaSuccess;
        for (int i = 0; i < 2 && alloc_ok; ++i) {
            alloc_ok = alloc_ok && cudaEventCreateWithFlags(&hop.ready[i], cudaEventDisableTiming) == cudaSuccess;
            alloc_ok = alloc_ok && cudaHostAlloc((void**) &hop.pinned[i], (size_t) hop_bytes,
                                                cudaHostAllocPortable) == cudaSuccess;
        }
    }
    {
        const core::OnDevice on(dst_dev);
        alloc_ok = alloc_ok && cudaStreamCreateWithFlags(&dst_stream, cudaStreamNonBlocking) == cudaSuccess;
        alloc_ok = alloc_ok && cudaMalloc(&d_dst, total_bytes) == cudaSuccess;
        for (int i = 0; i < 2 && alloc_ok; ++i) {
            alloc_ok = alloc_ok && cudaEventCreateWithFlags(&hop.consumed[i], cudaEventDisableTiming) == cudaSuccess;
        }
    }
    check(alloc_ok && src_stream && dst_stream && d_src && d_dst,
          "copy_host_async error-drain cases allocate streams, buffers and hop slots");
    const auto reset_obs = [&]() {
        models::mistral5::async_host_bounce_observer_for_test() = models::mistral5::AsyncHostBounceObserver{};
        models::mistral5::async_host_bounce_observer_for_test().active = true;
        models::mistral5::async_host_bounce_fail_slice_for_test() = -1;
    };
    const auto expect_drain = [&](const std::string& tag, const std::string& err) {
        const auto obs = models::mistral5::async_host_bounce_observer_for_test();
        check(obs.calls == 1 && obs.drain_stream_syncs == 2 && obs.total_stream_syncs == 2 &&
              obs.slice_loop_stream_syncs == 0 && obs.total_slices == 0,
              tag + " drains both streams on error");
        (void) err;
    };
    if (!alloc_ok || !src_stream || !dst_stream || !d_src || !d_dst) {
        goto cleanup;
    }
    {
        const core::OnDevice on(src_dev);
        check(cudaMemsetAsync(d_src, 0x3c, total_bytes, src_stream) == cudaSuccess &&
              cudaStreamSynchronize(src_stream) == cudaSuccess,
              "copy_host_async error-drain cases upload their source pattern");
    }
    // Unallocated hop: pinned[0] missing.
    {
        float* saved = hop.pinned[0];
        hop.pinned[0] = nullptr;
        reset_obs();
        std::string err;
        const bool ok = sp.copy_host_async(hop, d_dst, dst_dev, d_src, src_dev, src_stream, rows, slice, dst_stream, err);
        hop.pinned[0] = saved;
        check(!ok && err.find("not allocated") != std::string::npos,
              "copy_host_async unallocated hop fails");
        expect_drain("copy_host_async unallocated hop", err);
    }
    // Oversized slice: hop.bytes covers only 8 rows, slice is 16.
    {
        const uint64_t saved = hop.bytes;
        hop.bytes = models::mistral5::split_handoff_streams_bytes(8, kEmbd);
        reset_obs();
        std::string err;
        const bool ok = sp.copy_host_async(hop, d_dst, dst_dev, d_src, src_dev, src_stream, rows, slice, dst_stream, err);
        hop.bytes = saved;
        check(!ok && err.find("exceeds") != std::string::npos,
              "copy_host_async oversized slice fails");
        expect_drain("copy_host_async oversized slice", err);
    }
    // Invalid arguments with err preset: drain still runs, preset error preserved.
    {
        reset_obs();
        std::string err = "preset first error";
        const bool ok = sp.copy_host_async(hop, nullptr, dst_dev, d_src, src_dev, src_stream, rows, slice, dst_stream, err);
        check(!ok && err == "preset first error", "copy_host_async invalid arguments preserve a preset error");
        expect_drain("copy_host_async invalid arguments", err);
    }
    // Injected failure with err preset: drain still runs, preset error preserved.
    {
        reset_obs();
        models::mistral5::async_host_bounce_fail_slice_for_test() = 0;
        std::string err = "preset first error";
        const bool ok = sp.copy_host_async(hop, d_dst, dst_dev, d_src, src_dev, src_stream, rows, slice, dst_stream, err);
        models::mistral5::async_host_bounce_fail_slice_for_test() = -1;
        check(!ok && err == "preset first error", "copy_host_async injected failure preserves a preset error");
        expect_drain("copy_host_async injected failure with preset error", err);
    }
cleanup:
    {
        const core::OnDevice on(src_dev);
        if (src_stream) cudaStreamDestroy(src_stream);
        if (d_src) cudaFree(d_src);
        for (int i = 0; i < 2; ++i) {
            if (hop.ready[i]) cudaEventDestroy(hop.ready[i]);
            if (hop.pinned[i]) cudaFreeHost(hop.pinned[i]);
        }
    }
    {
        const core::OnDevice on(dst_dev);
        if (dst_stream) cudaStreamDestroy(dst_stream);
        if (d_dst) cudaFree(d_dst);
        for (int i = 0; i < 2; ++i) {
            if (hop.consumed[i]) cudaEventDestroy(hop.consumed[i]);
        }
    }
    (void) cudaGetLastError();
}

void test_split_async_host_bounce_events(const model::ModelAdapter& a, const std::string& pack,
                                         const std::vector<int>& devs, const Out& ref) {
    // 352-row prompt through the real split prefill, forced to async hops on both cards:
    // prefill_step_split now stages each hop with copy_host_async. Prove the runtime
    // predicate held and copy_host_async actually ran (not a silent legacy fallback):
    // run() prefills two sessions, each staging both hops once (351 rows = 22 slices).
    {
        HopOverrideGuard guard({models::mistral5::SplitHopTransport::kAsyncMapped,
                                models::mistral5::SplitHopTransport::kAsyncMapped});
        models::mistral5::async_host_bounce_observer_for_test() = models::mistral5::AsyncHostBounceObserver{};
    models::mistral5::async_host_bounce_observer_for_test().active = true;
        models::mistral5::async_host_bounce_fail_slice_for_test() = -1;
        Setup su;
        su.cards = 2;
        su.cut = 2;
        su.mtp = true;
        su.prompt = 352;
        bool inspected = false, uses_async = false;
        const auto inspect = [&](const models::mistral5::Mistral5Model* mm) {
            if (!mm || !mm->split_shared()) return;
            const auto* sp = mm->split_shared();
            inspected = true;
            uses_async = sp->prompt_hop_transport(0) == models::mistral5::SplitHopTransport::kAsyncMapped &&
                         sp->prompt_hop_transport(1) == models::mistral5::SplitHopTransport::kAsyncMapped &&
                         sp->prompt_hop_uses_async_staging(0, 351) && sp->prompt_hop_uses_async_staging(1, 351);
        };
        compare(ref, run(a, pack, su, devs, inspect), "async host bounce 352-row prompt, forced async/async");
        check(inspected && uses_async,
              "async host bounce 352-row prompt uses async staging for both prompt hops");
        const auto obs = models::mistral5::async_host_bounce_observer_for_test();
        check(obs.calls == 4 && obs.total_slices == 4 * 22 && obs.total_stream_syncs == 0 &&
              obs.slice_loop_stream_syncs == 0,
              "async host bounce 352-row prompt actually ran copy_host_async for both hops of both sessions");
    }
    // Raw sliced staging: 352 rows is 22 slices of 16 rows, not 256; 4096 rows is the 256-slice case.
    check_copy_host_async_case(devs, 352, 16, true, -1, "copy_host_async 352 rows, 16-row slices");
    check_copy_host_async_case(devs, 4096, 16, true, -1, "copy_host_async 4096 rows, 16-row slices (256 slices)");
    check_copy_host_async_case(devs, 352, 16, false, 3, "copy_host_async injected failure on slice 3");
    check_copy_host_async_error_drains(devs);
}

// The split batch driver gate is permanent: split windows run their launches
// directly (batch_forward), never through a driver-owned captured graph, so
// batch_captured() stays false on every topology.
void test_split_batch_captured_gate(const model::ModelAdapter& a, const std::string& pack,
                                    const std::vector<int>& devs) {
    Setup su;
    su.cards = 2;
    su.cut = 2;
    su.slots = 2;
    su.mtp = false;
    su.prompt = 32;
    model::Started started = start_model(a, pack, su, devs, false);
    auto* sess = dynamic_cast<models::mistral5::Session*>(started.sessions.front().get());
    check(sess != nullptr, "split_batch_captured_gate: session is accessible");
    check(sess && sess->batch_captured() == false,
          "split_batch_captured_gate: Session::batch_captured() == false");
}

// Idle-KV recycling is single-pool only: on a split model the three entry points
// refuse before touching any per-card pool, even with a session present.
void test_split_idle_kv_disabled(const model::ModelAdapter& a, const std::string& pack,
                                 const std::vector<int>& devs) {
    Setup su;
    su.cards = 2;
    su.cut = 2;
    su.slots = 2;
    su.mtp = false;
    su.prompt = 32;
    model::Started started = start_model(a, pack, su, devs, false);
    auto* mm = dynamic_cast<models::mistral5::Mistral5Model*>(started.model.get());
    auto* sess = dynamic_cast<models::mistral5::Session*>(started.sessions.front().get());
    check(mm != nullptr && sess != nullptr && mm->split(), "split_idle_kv_disabled: split model and session");
    check(mm && mm->idle_kept_bytes() == 0, "split_idle_kv_disabled: idle_kept_bytes() == 0 under split");
    check(mm && !mm->reclaim_idle_kv(nullptr, UINT64_MAX, 0, 0, false),
          "split_idle_kv_disabled: reclaim_idle_kv() refuses under split");
    check(mm && sess && !mm->claim_idle_kv(sess), "split_idle_kv_disabled: claim_idle_kv() refuses under split");
}

void test_gdp_moe_overlap_gate(const model::ModelAdapter& a, const std::string& pack,
                              const std::vector<int>& devs) {
    using basalt::models::mistral5::kRows;
    // The gate is a pure pointer/geometry predicate, so it is exercised on a real
    // GDP+MoE block's weights and a real TierExperts, with synthetic Work buffers
    // (distinct cudaMallocs, then deliberately aliased). The end-to-end part then
    // compares the overlapped one-card and two-card runs bitwise against a
    // non-overlapped/direct GDP+MoE reference (test-only hook).
    Setup su;
    su.cards = 1;
    su.slots = 1;
    su.mtp = false;
    su.prompt = 32;
    model::Started started = start_model(a, pack, su, devs, false);
    auto* sess = dynamic_cast<models::mistral5::Session*>(started.sessions.front().get());
    const auto* mm = dynamic_cast<const models::mistral5::Mistral5Model*>(started.model.get());
    check(sess != nullptr && mm != nullptr, "gdp_moe_overlap_gate: session and model are accessible");
    if (!sess || !mm) return;
    const auto& blocks = mm->blocks();
    const models::mistral5::BlockWeights* gdp_block = nullptr;
    for (const auto& b : blocks)
        if (b.b.kind == models::mistral5::Kind::Gdp && b.moe.layer >= 0) { gdp_block = &b; break; }
    check(gdp_block != nullptr, "gdp_moe_overlap_gate: tiny pack has a GDP+MoE block");
    if (!gdp_block) return;
    models::mistral5::TierExperts* ex = mm->experts(0);
    check(ex != nullptr && ex->all_on_card(), "gdp_moe_overlap_gate: one-card experts are all on card 0");
    if (!ex) return;

    cudaSetDevice(devs[0]);
    std::vector<void*> allocs;
    auto alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) return nullptr;
        allocs.push_back(p);
        return p;
    };
    models::mistral5::Work w;
    w.R = kRows;
    w.prompt = false;
    w.ex_rows = (float*) alloc(1 << 20);
    w.rw = (float*) alloc(1 << 20);
    w.latn = (float*) alloc(1 << 20);
    w.routed = (float*) alloc(1 << 20);
    w.ad_zr = (float*) alloc(1 << 20);
    w.xa = (float*) alloc(1 << 20);
    w.xq = alloc(1 << 20);
    w.proj = (float*) alloc(1 << 20);
    w.ab = (float*) alloc(1 << 20);
    w.go = (float*) alloc(1 << 20);
    w.upd = (float*) alloc(1 << 20);
    w.xf = (float*) alloc(1 << 20);
    w.ffh = (float*) alloc(1 << 20);
    w.ad_z = (float*) alloc(1 << 20);
    const bool buffers_ok = w.ex_rows && w.rw && w.latn && w.routed && w.ad_zr && w.xa && w.xq && w.proj && w.ab &&
                            w.go && w.upd && w.xf && w.ffh && w.ad_z;
    check(buffers_ok, "gdp_moe_overlap_gate: synthetic Work buffers allocated");
    if (!buffers_ok) {
        for (void* p : allocs) cudaFree(p);
        return;
    }

    check(sess->moe_finish_overlap_ok(*gdp_block, w, 1, ex),
          "gdp_moe_overlap_gate: true for a forked GDP+MoE block, all-on-card, 1 row");
    check(sess->moe_finish_overlap_ok(*gdp_block, w, kRows, ex),
          "gdp_moe_overlap_gate: true at rows == kRows");
    check(!sess->moe_finish_overlap_ok(*gdp_block, w, kRows + 1, ex),
          "gdp_moe_overlap_gate: false at rows == kRows + 1");
    check(!sess->moe_finish_overlap_ok(*gdp_block, w, 0, ex),
          "gdp_moe_overlap_gate: false at rows == 0");
    check(!sess->moe_finish_overlap_ok(*gdp_block, w, 1, nullptr),
          "gdp_moe_overlap_gate: false with no expert tier");
    {
        models::mistral5::BlockWeights sdsa_block = *gdp_block;
        sdsa_block.b.kind = models::mistral5::Kind::Sdsa;
        check(!sess->moe_finish_overlap_ok(sdsa_block, w, 1, ex),
              "gdp_moe_overlap_gate: false for a non-GDP (Sdsa) block");
        models::mistral5::BlockWeights mlp_block = *gdp_block;
        mlp_block.b.kind = models::mistral5::Kind::Mlp;
        check(!sess->moe_finish_overlap_ok(mlp_block, w, 1, ex),
              "gdp_moe_overlap_gate: false for a non-GDP (Mlp) block");
        models::mistral5::BlockWeights no_moe = *gdp_block;
        no_moe.moe.layer = -1;
        check(!sess->moe_finish_overlap_ok(no_moe, w, 1, ex),
              "gdp_moe_overlap_gate: false when b.moe.layer < 0");
    }
    {
        models::mistral5::Work pw = w;
        pw.prompt = true;
        check(!sess->moe_finish_overlap_ok(*gdp_block, pw, 1, ex),
              "gdp_moe_overlap_gate: false for a prompt Work at rows == 1 (w.prompt, not prompt_rows)");
    }
    {
        models::mistral5::BlockWeights zero_ab = *gdp_block;
        zero_ab.gdp.ab.rows = 0;
        check(!sess->moe_finish_overlap_ok(zero_ab, w, 1, ex),
              "gdp_moe_overlap_gate: false for an empty b.gdp.ab shape");
        models::mistral5::BlockWeights zero_lat_up = *gdp_block;
        zero_lat_up.moe.lat_up.K = 0;
        check(!sess->moe_finish_overlap_ok(zero_lat_up, w, 1, ex),
              "gdp_moe_overlap_gate: false for an empty b.moe.lat_up shape");
    }
    // Every alias collision: each moe_finish buffer against each GDP/ffn buffer and
    // each GDP / lat_up weight pointer used by the block.
    // Adapter scratch (w.ad_z / w.ad_zr) exists only when adapter_rank > 0;
    // with no adapters adapt() is a no-op, so aliasing it is not a hazard.
    const bool adapter_scratch = mm->geo().adapter_rank > 0;
    std::vector<std::pair<const char*, void*>> targets = {
        {"w.xa", (void*) w.xa}, {"w.xq", w.xq}, {"w.proj", (void*) w.proj}, {"w.ab", (void*) w.ab},
        {"w.go", (void*) w.go}, {"w.upd", (void*) w.upd}, {"w.xf", (void*) w.xf}, {"w.ffh", (void*) w.ffh},
        {"b.gdp.in.w", (void*) gdp_block->gdp.in.w},
        {"b.gdp.out.w", (void*) gdp_block->gdp.out.w}, {"b.gdp.ab.w", (void*) gdp_block->gdp.ab.w},
        {"b.gdp.conv", (void*) gdp_block->gdp.conv}, {"b.gdp.a_log", (void*) gdp_block->gdp.a_log},
        {"b.gdp.dt_bias", (void*) gdp_block->gdp.dt_bias}, {"b.gdp.norm", (void*) gdp_block->gdp.norm},
        {"b.moe.lat_up.w", (void*) gdp_block->moe.lat_up.w}, {"b.moe.lat_norm", (void*) gdp_block->moe.lat_norm},
        {"b.moe.sh_up.w", (void*) gdp_block->moe.sh_up.w}, {"b.moe.sh_down.w", (void*) gdp_block->moe.sh_down.w},
    };
    if (adapter_scratch) targets.push_back({"w.ad_z", (void*) w.ad_z});
    struct FinishField { const char* name; float* models::mistral5::Work::* ptr; };
    // float* fields only (w.xq is void*, but aliasing it is covered via the float* fields' targets).
    std::vector<FinishField> finish_fields = {
        {"w.ex_rows", &models::mistral5::Work::ex_rows}, {"w.rw", &models::mistral5::Work::rw},
        {"w.latn", &models::mistral5::Work::latn}, {"w.routed", &models::mistral5::Work::routed},
    };
    if (adapter_scratch) finish_fields.push_back({"w.ad_zr", &models::mistral5::Work::ad_zr});
    for (const auto& field : finish_fields) {
        float* saved = w.*field.ptr;
        for (const auto& target : targets) {
            if (!target.second) continue;
            w.*field.ptr = (float*) target.second;
            check(!sess->moe_finish_overlap_ok(*gdp_block, w, 1, ex),
                  std::string("gdp_moe_overlap_gate: false when ") + field.name + " aliases " + target.first);
        }
        w.*field.ptr = saved;
    }
    // An offset (interior) alias, not just a base-pointer alias.
    {
        float* saved = w.ex_rows;
        w.ex_rows = (float*) ((char*) w.xf + 4);
        check(!sess->moe_finish_overlap_ok(*gdp_block, w, 1, ex),
              "gdp_moe_overlap_gate: false for an interior (offset) alias of w.xf");
        w.ex_rows = saved;
    }
    check(sess->moe_finish_overlap_ok(*gdp_block, w, 1, ex),
          "gdp_moe_overlap_gate: true again after restoring disjoint buffers");
    for (void* p : allocs) cudaFree(p);
    allocs.clear();

    // Off-card experts: cap each card's expert slots so the tier spills off-card.
    {
        Setup spill;
        spill.cards = 2;
        spill.cut = 2;
        spill.slots = 1;
        spill.mtp = false;
        spill.tier_vram = 2;
        spill.prompt = 32;
        model::Started spill_started = start_model(a, pack, spill, devs, false);
        auto* spill_sess = dynamic_cast<models::mistral5::Session*>(spill_started.sessions.front().get());
        const auto* spill_mm = dynamic_cast<const models::mistral5::Mistral5Model*>(spill_started.model.get());
        check(spill_sess != nullptr && spill_mm != nullptr, "gdp_moe_overlap_gate: spill session and model accessible");
        if (spill_sess && spill_mm) {
            const models::mistral5::BlockWeights* spill_block = nullptr;
            for (const auto& b : spill_mm->blocks())
                if (b.b.kind == models::mistral5::Kind::Gdp && b.moe.layer >= 0) { spill_block = &b; break; }
            check(spill_block != nullptr, "gdp_moe_overlap_gate: spill model has a GDP+MoE block");
            if (spill_block) {
                const size_t card = spill_mm->card_of_block(0);
                (void) card;
                models::mistral5::TierExperts* spill_ex = spill_mm->experts(0);
                check(spill_ex != nullptr && !spill_ex->all_on_card(),
                      "gdp_moe_overlap_gate: tier_vram=2 spills experts off-card");
                if (spill_ex) {
                    models::mistral5::Work sw;
                    sw.R = kRows;
                    sw.prompt = false;
                    sw.ex_rows = (float*) alloc(1 << 20);
                    sw.rw = (float*) alloc(1 << 20);
                    sw.latn = (float*) alloc(1 << 20);
                    sw.routed = (float*) alloc(1 << 20);
                    sw.ad_zr = (float*) alloc(1 << 20);
                    sw.xa = (float*) alloc(1 << 20);
                    sw.xq = alloc(1 << 20);
                    sw.proj = (float*) alloc(1 << 20);
                    sw.ab = (float*) alloc(1 << 20);
                    sw.go = (float*) alloc(1 << 20);
                    sw.upd = (float*) alloc(1 << 20);
                    sw.xf = (float*) alloc(1 << 20);
                    sw.ffh = (float*) alloc(1 << 20);
                    sw.ad_z = (float*) alloc(1 << 20);
                    check(!spill_sess->moe_finish_overlap_ok(*spill_block, sw, 1, spill_ex),
                          "gdp_moe_overlap_gate: false for off-card experts");
                    for (void* p : allocs) cudaFree(p);
                    allocs.clear();
                }
            }
        }
    }
    // End-to-end: the reference is a genuine non-overlapped/direct GDP+MoE run
    // (the test-only hook disables only the GDP overlap; the pre-existing Sdsa
    // overlap is unchanged). Both the overlapped one-card run and the overlapped
    // two-card split run must be bitwise identical to it -- comparing two
    // overlapped runs would not catch a bug shared by both.
    Setup ref_su;
    ref_su.mtp = true;
    ref_su.slots = 2;
    ref_su.prompt = 64;
    models::mistral5::Session::gdp_moe_overlap_disabled_for_test() = true;
    const Out ref = run(a, pack, ref_su, devs);
    models::mistral5::Session::gdp_moe_overlap_disabled_for_test() = false;
    compare(ref, run(a, pack, ref_su, devs),
            "gdp_moe_overlap_gate: overlapped 1 card vs non-overlapped direct GDP+MoE");
    Setup split_su = ref_su;
    split_su.cards = 2;
    split_su.cut = 2;
    compare(ref, run(a, pack, split_su, devs),
            "gdp_moe_overlap_gate: overlapped 2 cards, cut 2, vs non-overlapped direct GDP+MoE");
}

}  // namespace

int main(int argc, char** argv) {
    std::string greedy_dump;
    const std::string pack = resolve_pack(argc, argv, &greedy_dump);
    const std::vector<int> devs = sm120_devices();
    if (pack.empty() || devs.size() < 2) {
        std::printf("skip: no Mistral 5 tiny pack (argument, BASALT_MISTRAL5_PACK or tools/convert/mistral5_tiny_pack.py) "
                    "or fewer than two sm_120 GPUs\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::mistral5::make_adapter();
    test_split_batch_captured_gate(*a, pack, devs);
    test_split_idle_kv_disabled(*a, pack, devs);
    test_gdp_moe_overlap_gate(*a, pack, devs);

    Setup ref_su;
    ref_su.mtp = true;
    const Out ref = run(*a, pack, ref_su, devs);

    try_peer(*a, pack, devs);
    try_peer3(*a, pack, devs);
    test_split_mixed_hop_gpu_parity(*a, pack, devs, ref);
    test_split_async_host_bounce_events(*a, pack, devs, ref);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
