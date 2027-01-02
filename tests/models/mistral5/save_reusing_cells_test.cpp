// tests/models/mistral5/save_reusing_cells_test.cpp - byte-exact incremental KV reuse across append, parallel delta,
// divergent tail, shrink, MTP pos-1 rewrite, running_restored/trim/copy invalidation, stale rejection, VRAM single-array
// mode, and (with --pack PATH) real-model prefill/decode/draft/trim repark checks in host-VMM and VRAM modes.
#include <cuda_runtime.h>

#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/model/adapter.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

using namespace basalt;
using namespace basalt::models::mistral5;

namespace {

void fill_rows(std::vector<uint8_t>& buf, int64_t row_bytes, int64_t from, int64_t to, uint8_t tag) {
    for (int64_t p = from; p < to; ++p) {
        const size_t base = static_cast<size_t>(p * row_bytes);
        for (int64_t j = 0; j < row_bytes; ++j)
            buf[base + static_cast<size_t>(j)] = static_cast<uint8_t>((p * 37 + j * 131 + tag * 17) & 0xff);
    }
}

bool kv_equal(const std::vector<core::ConversationKv>& a, const std::vector<core::ConversationKv>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].format != b[i].format || a[i].page_size != b[i].page_size || a[i].cells != b[i].cells ||
            a[i].heads != b[i].heads || a[i].head_dim != b[i].head_dim || a[i].k != b[i].k || a[i].v != b[i].v ||
            a[i].k_scale != b[i].k_scale || a[i].v_scale != b[i].v_scale || a[i].pooled != b[i].pooled)
            return false;
    }
    return true;
}

struct StreamGuard {
    cudaStream_t& s;
    ~StreamGuard() {
        if (s) {
            cudaStreamDestroy(s);
            s = nullptr;
        }
    }
};

template <class CheckFn>
void run_reuse_case(model::ModelSession& s, const char* label, int64_t new_pos, int64_t expect_keep,
                    core::ConversationKvReuse& reuse, CheckFn&& check, bool in_place = false) {
    std::vector<core::ConversationKv> full;
    check(s.save_cells(full, new_pos).ok(), label);
    const size_t peak = s.cells_capture_bytes(new_pos, &reuse);
    check((peak != SIZE_MAX) == (expect_keep > 0), label);
    size_t reused = SIZE_MAX;
    const void* old_data = reuse.kv.data();
    std::vector<core::ConversationKv> saved;
    auto& dst = in_place ? reuse.kv : saved;
    check(s.save_reusing_cells(dst, new_pos, reuse, &reused).ok(), label);
    check(reused == (expect_keep > 0 ? s.cells_bytes(expect_keep) : 0), label);
    if (expect_keep > 0) {
        check(dst.data() == old_data, label);
        check(reuse.unchanged_tokens == expect_keep, label);
        size_t final_bytes = dst.capacity() * sizeof(core::ConversationKv);
        for (const auto& layer : dst) final_bytes += layer.bytes();
        check(peak >= final_bytes, label);
    } else {
        if (!in_place) check(reuse.kv.empty(), label);
        check(reuse.captured_tokens == 0 && reuse.unchanged_tokens == 0 && reuse.stages.empty(), label);
    }
    check(kv_equal(dst, full), label);
    if (!in_place) reuse = {std::move(saved), new_pos, new_pos, {}};
    else {
        reuse.captured_tokens = new_pos;
        reuse.unchanged_tokens = new_pos;
    }
}

int run_pack_suite(const std::string& pack) {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  [pack] %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
        return ok;
    };
    const auto greedy = [&](model::ModelSession& s, int32_t tok, int64_t pos, int steps) {
        std::vector<int32_t> out;
        out.reserve((size_t) steps);
        for (int i = 0; i < steps; ++i) {
            int32_t next = -1;
            model::DecodeRequest r;
            r.tokens = &tok;
            r.n_tokens = 1;
            r.pos = pos + i;
            r.next_token = &next;
            check(s.decode_window(r).ok(), "pack decode_window");
            out.push_back(next);
            tok = next;
        }
        return out;
    };
    auto save_run = [&](model::ModelSession& s, int64_t pos) {
        core::RunningState st;
        check(s.running_state(pos, true, st).ok(), "pack save running_state");
        if (st.stream) check(cudaStreamSynchronize(static_cast<cudaStream_t>(st.stream)) == cudaSuccess, "sync before D2H state");
        std::vector<uint8_t> buf;
        for (const auto& reg : st.regions) {
            const size_t off = buf.size();
            buf.resize(off + reg.bytes);
            if (reg.bytes) check(cudaMemcpy(buf.data() + off, reg.dev, reg.bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H state");
        }
        return buf;
    };
    auto restore_run = [&](model::ModelSession& s, const std::vector<uint8_t>& buf, int64_t pos) {
        core::RunningState st;
        check(s.running_state(pos, false, st).ok(), "pack restore running_state");
        if (st.stream) check(cudaStreamSynchronize(static_cast<cudaStream_t>(st.stream)) == cudaSuccess, "sync before H2D state");
        size_t off = 0;
        for (const auto& reg : st.regions) {
            if (reg.bytes) check(cudaMemcpy(reg.dev, buf.data() + off, reg.bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D state");
            off += reg.bytes;
        }
        check(s.running_restored(pos, nullptr).ok(), "pack running_restored");
    };

    for (const bool host_vmm : {false, true}) {
        std::printf("--- real pack test (%s) ---\n", host_vmm ? "--kv-resident host" : "VRAM");
        auto adapter = make_adapter();
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = 4096;
        req.sessions = 1;
        req.kv = "fp8";
        req.kv_host_vmm = host_vmm;
        req.draft = true;
        req.spec = 3;
        req.diag_tier_frozen = true;
        model::Started started;
        if (!check(adapter->start(req, started).ok(), "pack start")) return 1;
        model::ModelSession& s = *started.sessions.front();
        if (!check(s.prepare().ok(), "pack prepare")) return 1;

        std::vector<int32_t> prompt(128);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(100 + (i * 19) % 2000);
        model::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = static_cast<int>(prompt.size() - 1);
        pr.total_tokens = pr.n_tokens;
        if (!check(s.prefill_chunk(pr).ok(), "pack prefill_chunk")) return 1;

        const std::vector<int32_t> lead_early = greedy(s, prompt.back(), pr.n_tokens, 6);
        const int64_t at_early = pr.n_tokens + 6;
        const std::vector<uint8_t> state_early = save_run(s, at_early);

        const std::vector<int32_t> lead = greedy(s, lead_early.back(), at_early, 24);
        const int64_t at = at_early + 24;
        // Exercise real MTP drafting before parking so MTP cache rows are live.
        int32_t dids[4] = {};
        float dconf[4] = {};
        int nd = 0;
        check(s.draft_begin(lead.back(), at, 3).ok(), "pack draft_begin");
        check(s.draft_end(dids, dconf, 3, nd, {}).ok(), "pack draft_end");

        const std::vector<uint8_t> state = save_run(s, at);
        std::vector<core::ConversationKv> base;
        if (!check(s.save_cells(base, at).ok(), "pack initial save_cells")) return 1;

        // 1. Restore, decode more tokens (triggers MTP pos-1 write), then incremental repark.
        core::ConversationKvReuse reuse{std::move(base), at, at, {}};
        check(s.restore_cells(reuse.kv, at).ok(), "pack restore_cells");
        restore_run(s, state, at);
        const std::vector<int32_t> cont = greedy(s, lead.back(), at, 12);
        const int64_t after_dec = at + 12;
        const std::vector<uint8_t> state_after_dec = save_run(s, after_dec);
        run_reuse_case(s, "pack decode append + MTP pos-1", after_dec, at - 16, reuse, check);

        // 2. Restore the ACTUAL incremental KV image produced by save_reusing_cells + matching after_dec state,
        // and verify exact token-for-token greedy identity on subsequent generation.
        const std::vector<int32_t> cont_next = greedy(s, cont.back(), after_dec, 8);
        check(s.restore_cells(reuse.kv, after_dec).ok(), "pack restore incremental image");
        restore_run(s, state_after_dec, after_dec);
        const std::vector<int32_t> after_restore = greedy(s, cont.back(), after_dec, 8);
        check(after_restore == cont_next, "pack greedy identity from incremental image");

        // 3. Restore after_dec, rewind via running_restored + real prefill_chunk at at_early.
        check(s.restore_cells(reuse.kv, after_dec).ok(), "pack restore before prefill rewind");
        restore_run(s, state_early, at_early);
        std::vector<int32_t> alt(24);
        for (size_t i = 0; i < alt.size(); ++i) alt[i] = static_cast<int32_t>(500 + i * 3);
        model::PrefillRequest rw;
        rw.tokens = alt.data();
        rw.n_tokens = static_cast<int>(alt.size());
        rw.pos = at_early;
        rw.total_tokens = rw.n_tokens;
        check(s.prefill_chunk(rw).ok(), "pack prefill_chunk rewind");
        run_reuse_case(s, "pack prefill rewind clamps prefix", at, at_early - 16, reuse, check);

        // 4. Restore, then real kv_trim(at - 40): verify positions > cells_valid_ is refused, and valid trimmed extent reuses cleanly.
        check(s.restore_cells(reuse.kv, at).ok(), "pack restore before kv_trim");
        restore_run(s, state, at);
        s.kv_trim(at - 40);
        check(s.kv_back(at).ok(), "pack re-back after kv_trim");
        std::vector<core::ConversationKv> invalid_out;
        check(!s.save_reusing_cells(invalid_out, at, reuse, nullptr).ok(), "pack save_reusing_cells rejects positions > cells_valid_");
        run_reuse_case(s, "pack kv_trim clamps restored prefix", at - 40, at - 40 - 16, reuse, check);

        // 5. Restore without running_restored, then prefill_chunk at pos = 0 to directly prove prefill_chunk's keep_restored(0) hook.
        check(s.restore_cells(reuse.kv, at - 40).ok(), "pack restore before prefill_chunk(0)");
        std::vector<int32_t> fresh_toks(32);
        for (size_t i = 0; i < fresh_toks.size(); ++i) fresh_toks[i] = static_cast<int32_t>(700 + i * 5);
        model::PrefillRequest p0;
        p0.tokens = fresh_toks.data();
        p0.n_tokens = static_cast<int>(fresh_toks.size());
        p0.pos = 0;
        p0.total_tokens = p0.n_tokens;
        check(s.prefill_chunk(p0).ok(), "pack prefill_chunk(0) clears restored prefix");
        run_reuse_case(s, "pack prefill_chunk(0) invalidates reuse", 32, 0, reuse, check);
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

}  // namespace

struct SaveReusingCellsTestAccess {
static int run() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1 || cudaSetDevice(0) != cudaSuccess) {
        std::printf("SKIP  no CUDA device\n");
        return 77;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < (1ull << 30)) {
        std::printf("SKIP  insufficient VRAM\n");
        return 77;
    }

    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
        return ok;
    };

    // 1. Pooled host-VMM mode (heterogeneous 528 B SDSA + 1024 B BF16 MTP layers + VRAM idx_cells_).
    if (core::vmm::host_granularity() != 0) {
        constexpr int64_t kMaxPos = 36000;   // 36000 * 528 = 18.13 MiB (> 16 MiB segment); MTP 36000 * 1024 = 35.16 MiB
        constexpr int64_t kLayerStrides[3] = {528, 528, 1024};
        constexpr int64_t kIdxBytes = 144;
        constexpr int kLayers = 3;

        Mistral5Model m;
        m.ctx_ = kMaxPos;
        m.kv_host_vmm_ = true;
        if (!check(cudaStreamCreateWithFlags(&m.stream_[0], cudaStreamNonBlocking) == cudaSuccess, "host stream create"))
            return 1;
        StreamGuard sg{m.stream_[0]};
        m.kv_pool().pool.set_budget(256ull << 20);

        Session s(m);
        s.stream_ = m.stream_[0];
        std::string err;
        for (int i = 0; i < kLayers; ++i) {
            auto* p = static_cast<uint8_t*>(s.pk_.add(kLayerStrides[i], kMaxPos, err, /*host_vmm=*/true));
            if (!check(p != nullptr, "host VMM layer alloc")) return 1;
            s.kv_layers_.push_back(p);
            s.kv_layer_cs_.push_back(kLayerStrides[i]);
        }
        if (!check(s.pk_.host_vmm(kLayers), "host VMM active")) return 1;
        s.cs_ = kLayerStrides[0];
        s.cells_ = s.kv_layers_[0];
        std::vector<void*> idx;
        s.idx_cs_ = s.pk_.add_cells({kIdxBytes, kIdxBytes, kIdxBytes}, kMaxPos, idx, err, /*host_vmm=*/false);
        if (!check(s.idx_cs_ > 0 && !idx.empty() && idx[0] != nullptr, "host indexer alloc")) return 1;
        s.idx_cells_ = static_cast<uint8_t*>(idx[0]);

        bool refused = false;
        if (!check(s.pk_.back(kMaxPos, m.kv_pool(), s.stream_, refused, err), "host back 36000")) return 1;
        s.backed_ = s.cells_valid_ = kMaxPos;

        std::vector<std::vector<uint8_t>> host_kv(kLayers);
        for (int i = 0; i < kLayers; ++i)
            host_kv[i].resize(static_cast<size_t>(kMaxPos * kLayerStrides[i]));
        std::vector<uint8_t> host_idx(static_cast<size_t>(kMaxPos * s.idx_cs_));
        const auto upload_range = [&](int64_t from, int64_t to, uint8_t tag) {
            for (int i = 0; i < kLayers; ++i) {
                const int64_t stride = kLayerStrides[i];
                fill_rows(host_kv[i], stride, from, to, static_cast<uint8_t>(tag + i));
                check(cudaMemcpy(s.kv_layers_[i] + static_cast<size_t>(from * stride),
                                 host_kv[i].data() + static_cast<size_t>(from * stride),
                                 static_cast<size_t>((to - from) * stride), cudaMemcpyHostToDevice) == cudaSuccess,
                      "upload KV range");
            }
            fill_rows(host_idx, s.idx_cs_, from, to, static_cast<uint8_t>(tag + 10));
            check(cudaMemcpy(s.idx_cells_ + static_cast<size_t>(from * s.idx_cs_),
                             host_idx.data() + static_cast<size_t>(from * s.idx_cs_),
                             static_cast<size_t>((to - from) * s.idx_cs_), cudaMemcpyHostToDevice) == cudaSuccess,
                  "upload idx range");
            s.cells_valid_ = std::max(s.cells_valid_, to);
        };

        const int64_t at = 1000;
        upload_range(0, kMaxPos, 1);

        std::vector<core::ConversationKv> base;
        check(s.reuses_restored_cells(), "reuses_restored_cells is true");
        const size_t fresh_est = s.cells_capture_bytes(at, nullptr);
        check(fresh_est >= s.cells_bytes(at), "null reuse covers payload bytes");
        if (!check(s.save_cells(base, at).ok(), "initial save_cells")) return 1;
        size_t base_kv_bytes = base.capacity() * sizeof(core::ConversationKv);
        for (const auto& layer : base) base_kv_bytes += layer.bytes();
        check(fresh_est >= base_kv_bytes, "null reuse covers full SavedConversation K/V footprint");

        // Short append + MTP rewrite at pos - 1 (999, including 1024 B BF16 MTP layer) + new tokens [1000, 1024).
        core::ConversationKvReuse reuse{std::move(base), at, at, {}};
        check(s.restore_cells(reuse.kv, at).ok(), "restore for short append");
        upload_range(at - 1, at + 24, 3);
        run_reuse_case(s, "short append with pos-1 rewrite", at + 24, at - 16, reuse, check);

        // Second reuse without a fresh restore must fall back cleanly.
        run_reuse_case(s, "second reuse without restore falls back", at + 24, 0, reuse, check);

        // Large append crossing 8192-row parallel threshold and 16 MiB segment boundary.
        check(s.restore_cells(reuse.kv, at + 24).ok(), "restore for parallel cross-segment append");
        upload_range(at + 23, 35000, 5);
        run_reuse_case(s, "large cross-segment parallel append", 35000, at + 24 - 16, reuse, check);

        // Shrink with tail rewrite at new_pos - 1.
        check(s.restore_cells(reuse.kv, 35000).ok(), "restore for shrink");
        upload_range(799, 800, 7);
        run_reuse_case(s, "shrink with tail rewrite", 800, 800 - 16, reuse, check);

        // Divergent tail via caller unchanged_tokens < captured_tokens.
        check(s.restore_cells(reuse.kv, 800).ok(), "restore for divergent tail");
        reuse.unchanged_tokens = 600;
        upload_range(600, 900, 9);
        run_reuse_case(s, "divergent tail unchanged_tokens", 900, 600 - 16, reuse, check);

        // In-place save (&kv == &reuse.kv) reusing prefix.
        check(s.restore_cells(reuse.kv, 900).ok(), "restore for in-place save");
        upload_range(899, 950, 11);
        run_reuse_case(s, "in-place save_reusing_cells", 950, 900 - 16, reuse, check, /*in_place=*/true);

        // In-place save fallback (&kv == &reuse.kv with malformed metadata) clears stale reuse metadata.
        check(s.restore_cells(reuse.kv, 950).ok(), "restore for in-place fallback");
        reuse.kv[0].page_size = 2;
        reuse.stages.emplace_back();
        run_reuse_case(s, "in-place fallback clears metadata", 950, 0, reuse, check, /*in_place=*/true);

        // running_restored clamps restored_tokens_ even if caller passes higher unchanged_tokens.
        check(s.restore_cells(reuse.kv, 950).ok(), "restore for running_restored clamp");
        check(s.running_restored(700, nullptr).ok(), "running_restored rewind to 700");
        upload_range(700, 960, 13);
        run_reuse_case(s, "running_restored clamps restored prefix", 960, 700 - 16, reuse, check);

        // keep_restored(0) invalidates reuse.
        check(s.restore_cells(reuse.kv, 960).ok(), "restore for keep_restored(0)");
        s.keep_restored(0);
        run_reuse_case(s, "keep_restored(0) invalidates reuse", 960, 0, reuse, check);

        // Short prefix <= 16 falls back cleanly.
        check(s.restore_cells(reuse.kv, 960).ok(), "restore for short prefix");
        reuse.unchanged_tokens = 16;
        run_reuse_case(s, "prefix <= 16 falls back", 960, 0, reuse, check);

        // Malformed metadata falls back cleanly.
        check(s.restore_cells(reuse.kv, 960).ok(), "restore for bad page_size");
        reuse.kv[0].page_size = 2;
        run_reuse_case(s, "bad page_size falls back", 960, 0, reuse, check);

        check(s.restore_cells(reuse.kv, 960).ok(), "restore for non-empty v");
        reuse.kv[0].v.resize(16);
        run_reuse_case(s, "non-empty v falls back", 960, 0, reuse, check);

        check(s.restore_cells(reuse.kv, 960).ok(), "restore for unchanged > captured");
        reuse.unchanged_tokens = 961;
        run_reuse_case(s, "unchanged > captured falls back", 960, 0, reuse, check);

        // A kv_trim clamps the live range below the requested positions: capture budgeting must refuse the
        // reuse plan (SIZE_MAX, so park_current falls back to a fresh capture) instead of planning a reuse
        // that save_reusing_cells() then refuses.
        check(s.restore_cells(reuse.kv, 960).ok(), "restore for kv_trim budgeting");
        reuse.captured_tokens = reuse.unchanged_tokens = 960;
        // What kv_trim(500) does to the fields reusable_prefix reads (the synthetic model has no expert
        // tier, so kv_trim itself cannot run here): clamp the live extent and the restored identity.
        s.keep_restored(500);
        s.cells_valid_ = 500;
        s.backed_ = 500;
        check(s.cells_capture_bytes(960, &reuse) == SIZE_MAX, "reuse plan refused past trimmed cells_valid_");
        check(s.cells_capture_bytes(500, &reuse) != SIZE_MAX, "reuse plan still offered at the trimmed extent");
        std::vector<core::ConversationKv> trimmed_out;
        check(!s.save_reusing_cells(trimmed_out, 960, reuse, nullptr).ok(), "save past trimmed cells_valid_ is refused");
        // The fields above only simulated the trim's bookkeeping; put them back so the next case starts clean.
        s.cells_valid_ = s.backed_ = 960;

        check(s.restore_cells(reuse.kv, 960).ok(), "restore for non-empty stages");
        reuse.stages.emplace_back();
        run_reuse_case(s, "non-empty stages falls back", 960, 0, reuse, check);

        // Ownership mismatch falls back cleanly.
        check(s.restore_cells(reuse.kv, 960).ok(), "restore for ownership mismatch");
        std::vector<core::ConversationKv> other;
        check(s.save_cells(other, 960).ok(), "independent save for ownership mismatch");
        other.swap(reuse.kv);
        run_reuse_case(s, "ownership mismatch falls back", 960, 0, reuse, check);

        // stale_ blocks both budgeting and direct save_reusing_cells.
        check(s.restore_cells(reuse.kv, 960).ok(), "restore for stale check");
        s.stale_ = true;
        check(s.cells_capture_bytes(960, &reuse) == SIZE_MAX, "stale session refuses reuse budget");
        std::vector<core::ConversationKv> stale_out;
        check(!s.save_reusing_cells(stale_out, 960, reuse, nullptr).ok(), "stale session refuses direct save_reusing_cells");
        s.stale_ = false;
    }

    // 2. VRAM single-array mode (kv_layers_.empty(), cells_ + cs_): full matrix + copy_cells_from invalidation.
    {
        constexpr int64_t kMaxPos = 2048;
        constexpr int64_t kStride = 1024;

        Mistral5Model m;
        m.ctx_ = kMaxPos;
        m.kv_host_vmm_ = false;
        if (!check(cudaStreamCreateWithFlags(&m.stream_[0], cudaStreamNonBlocking) == cudaSuccess, "vram stream 0"))
            return 1;
        StreamGuard sg0{m.stream_[0]};
        if (!check(cudaStreamCreateWithFlags(&m.stream_[1], cudaStreamNonBlocking) == cudaSuccess, "vram stream 1"))
            return 1;
        StreamGuard sg1{m.stream_[1]};
        m.kv_pool().pool.set_budget(64ull << 20);

        auto make_vram_session = [&](Session& s, cudaStream_t st) {
            s.stream_ = st;
            std::string err;
            std::vector<void*> at_ptrs;
            s.cs_ = s.pk_.add_cells({kStride}, kMaxPos, at_ptrs, err, /*host_vmm=*/false);
            if (!check(s.cs_ > 0 && !at_ptrs.empty() && at_ptrs[0] != nullptr, "vram cell alloc")) return false;
            s.cells_ = static_cast<uint8_t*>(at_ptrs[0]);
            bool refused = false;
            if (!check(s.pk_.back(kMaxPos, m.kv_pool(), s.stream_, refused, err), "vram back 2048")) return false;
            s.backed_ = s.cells_valid_ = kMaxPos;
            return true;
        };

        Session s(m), src(m);
        if (!make_vram_session(s, m.stream_[0]) || !make_vram_session(src, m.stream_[1])) return 1;

        std::vector<uint8_t> host_cells(static_cast<size_t>(kMaxPos * s.cs_));
        const auto upload = [&](Session& target, int64_t from, int64_t to, uint8_t tag) {
            fill_rows(host_cells, target.cs_, from, to, tag);
            check(cudaMemcpy(target.cells_ + static_cast<size_t>(from * target.cs_),
                             host_cells.data() + static_cast<size_t>(from * target.cs_),
                             static_cast<size_t>((to - from) * target.cs_), cudaMemcpyHostToDevice) == cudaSuccess,
                  "upload vram cells");
            target.cells_valid_ = std::max(target.cells_valid_, to);
        };
        upload(s, 0, kMaxPos, 21);
        upload(src, 0, kMaxPos, 41);

        std::vector<core::ConversationKv> base;
        if (!check(s.save_cells(base, 512).ok(), "vram initial save")) return 1;
        core::ConversationKvReuse reuse{std::move(base), 512, 512, {}};

        // Append with pos-1 rewrite.
        check(s.restore_cells(reuse.kv, 512).ok(), "vram restore append");
        upload(s, 511, 700, 23);
        run_reuse_case(s, "vram append with pos-1 rewrite", 700, 512 - 16, reuse, check);

        // Shrink.
        check(s.restore_cells(reuse.kv, 700).ok(), "vram restore shrink");
        upload(s, 399, 400, 25);
        run_reuse_case(s, "vram shrink", 400, 400 - 16, reuse, check);

        // Divergent tail.
        check(s.restore_cells(reuse.kv, 400).ok(), "vram restore divergent");
        reuse.unchanged_tokens = 300;
        upload(s, 300, 450, 27);
        run_reuse_case(s, "vram divergent tail", 450, 300 - 16, reuse, check);

        // In-place fallback clears metadata.
        check(s.restore_cells(reuse.kv, 450).ok(), "vram restore in-place fallback");
        reuse.kv[0].head_dim = 64;
        run_reuse_case(s, "vram in-place fallback", 450, 0, reuse, check, /*in_place=*/true);

        // copy_cells_from invalidates restored prefix.
        check(s.restore_cells(reuse.kv, 450).ok(), "vram restore before copy_cells_from");
        check(s.copy_cells_from(src, 450).ok(), "vram copy_cells_from");
        run_reuse_case(s, "vram copy_cells_from invalidates reuse", 450, 0, reuse, check);
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
};

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--pack") == 0) return run_pack_suite(argv[2]);
    return SaveReusingCellsTestAccess::run();
}
