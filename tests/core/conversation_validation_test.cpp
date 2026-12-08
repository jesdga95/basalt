// Host-only validation fixtures. CUDA is linked but must never be initialized:
// invalid restores must return before the first CUDA call or destination write.
#include <algorithm>
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <cstring>

#if defined(CONVERSATION_TEST_TRANSFERS)
// GNU/ELF link wrapping exercises the actual restore control flow without
// initializing CUDA or deliberately poisoning a real device context. This is
// host-backend fault injection, not a claim of hardware-failure recovery.
namespace {
int copy_calls = 0, sync_calls = 0, fail_copy = 0, fail_sync = 0;
size_t copied_bytes = 0;
}
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (++copy_calls == fail_copy) return cudaErrorInvalidValue;
    copied_bytes += n;
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
// the checkpoint transfer queues its copies and waits on the stream once: the same fault points as blocking copies
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t) {
    return __wrap_cudaMemcpy(dst, src, n, kind);
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    return ++sync_calls == fail_sync ? cudaErrorUnknown : cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
#endif

using namespace basalt::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
struct Pools {
    QsaState st;
    std::array<std::vector<uint8_t>, 8> data;
    Pools(const ModelGeometry& g, int format) {
        st.max_cells = 96; st.n_pages = st.n_slots = 24; st.idx_pooled_rows = 26;
        st.kv_int8 = format == 1; st.kv_q4 = format == 2;
        const size_t per = format == 2 ? basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                      : g.head_dim * (format == 1 ? 1 : 2);
        data[0].resize(96 * g.n_head_kv * per, 0xa5); data[1] = data[0];
        data[2].resize(format == 1 ? 96 * g.n_head_kv * (g.head_dim / 64) * 2 : 0, 0xa5); data[3] = data[2];
        data[4].resize(26 * g.idx_key_dim * 4, 0xa5);
        data[5].resize(3 * g.idx_key_dim * 4, 0xa5);
        data[6].resize(g.idx_key_dim * 4, 0xa5); data[7].assign(4, 0xa5);
        if (format == 2) { st.k_q4 = data[0].data(); st.v_q4 = data[1].data(); }
        else if (format == 1) {
            st.k_q = (int8_t*) data[0].data(); st.v_q = (int8_t*) data[1].data();
            st.k_scale = (uint16_t*) data[2].data(); st.v_scale = (uint16_t*) data[3].data();
        } else { st.k_pool = (uint16_t*) data[0].data(); st.v_pool = (uint16_t*) data[1].data(); }
        st.idx_pooled = (float*) data[4].data(); st.idx_pooled_stride = g.idx_key_dim; st.idx_tail = (float*) data[5].data();
        st.idx_dead = (float*) data[6].data(); st.idx_block_pos = (int32_t*) data[7].data();
    }
    ConversationKv image(const ModelGeometry& g, bool index) const {
        ConversationKv k;
        k.format = qsa_kv_format(st); k.cells = 12; k.page_size = 4;
        k.heads = g.n_head_kv; k.head_dim = g.head_dim; k.idx_dim = g.idx_key_dim;
        k.pooled_rows = index ? 3 : 0;
        k.k.resize(data[0].size() / 8, 13); k.v = k.k;
        k.k_scale.resize(data[2].size() / 8, 13); k.v_scale = k.k_scale;
        k.pooled.resize(k.pooled_rows * g.idx_key_dim * 4, 13);
        return k;
    }
};

void fixture(int format, int experts, bool zero_qsa, bool ple) {
    ModelGeometry g;
    g.n_layers = zero_qsa ? 3 : 8; g.n_expert = experts;
    g.ssm_state_size = 2; g.ssm_v_heads = 2; g.ssm_conv_channels = 8;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    std::string error;
    ConversationStateSizes z;
    check(conversation_state_sizes(g, z, error), "checked canonical/pruned/zero-QSA sizing");
    Pools first(g, format), last(g, format), draft(g, format);
    std::array<QsaState, 2> layers{first.st, last.st};
    std::vector<uint8_t> gdn(z.gdn, 0xa5), history(ple ? z.ple : 0, 0xa5);
    SessionState ss;
    ss.max_cells = 96; ss.gdn_state = (float*) gdn.data();
    // the whole-model carve, as session_init leaves a one-GPU session
    ss.layer_hi = g.n_layers; ss.gdn_alloc = g.n_gdn_layers(); ss.qsa_alloc = g.n_qsa_layers();
    ss.ple_hist = ple ? (float*) history.data() : nullptr;
    ss.qsa_states = zero_qsa ? nullptr : layers.data();
    SavedConversation image;
    image.geometry = {g.n_embd,g.n_layers,g.qsa_interval,g.ssm_state_size,g.ssm_k_heads,g.ssm_v_heads,
                      g.ssm_d_conv,g.ssm_conv_channels,g.ssm_value_dim,g.n_head,g.n_head_kv,g.head_dim,
                      g.idx_q_heads,g.idx_key_dim,g.hc,g.hc_lr,g.n_expert,g.n_ff};
    image.layer_hi = g.n_layers;
    auto checkpoint = [&](size_t tokens) {
        ConversationCheckpoint c;
        c.ids.resize(tokens);
        for (size_t i = 0; i < tokens; ++i) c.ids[i] = (int32_t) i + 1;
        c.imgs = {{1, 44}};
        c.state_a.resize(z.gdn, 13); c.state_b.resize(ple ? z.ple : 0, 13);
        c.state_c.resize(g.n_qsa_layers() * z.tail, 13); c.state_d.resize(g.n_qsa_layers() * z.dead, 13);
        c.state_e.resize(g.n_qsa_layers() * z.block_pos, 13);
        return c;
    };
    image.live = checkpoint(9); image.checkpoints.push_back(checkpoint(5));
    image.kv.reserve((size_t) g.n_qsa_layers() + 1);
    if (!zero_qsa) { image.kv.push_back(first.image(g, true)); image.kv.push_back(last.image(g, true)); }
    image.kv.push_back(draft.image(g, false));
    check(conversation_snapshot_validate(image, ss, g, draft.st, error), "complete image validates without CUDA");
    size_t estimate = 0;
    check(conversation_snapshot_bytes({image.live.ids,image.live.imgs,image.checkpoints,true},ss,g,draft.st,estimate,error),
          "capture estimate works without CUDA");
    check(estimate == image.bytes(), "estimate covers checkpoint/indexer/spare payloads");
    auto unchanged = [&] {
        auto pristine = [](const auto& bytes) { return std::all_of(bytes.begin(),bytes.end(),[](uint8_t b){return b==0xa5;}); };
        if (!pristine(gdn) || !pristine(history) || ss.ple_prev[0] != -1 || ss.ple_prev[1] != -1) return false;
        for (const auto* p : {&first,&last,&draft}) for (const auto& bytes : p->data) if (!pristine(bytes)) return false;
        return true;
    };
    auto reject = [&](const std::function<void(SavedConversation&)>& mutate, const char* label) {
        auto bad = image; mutate(bad);
        check(conversation_snapshot_restore(bad,ss,g,draft.st,error) == ConversationRestore::invalid,label);
        check(unchanged(), "invalid restore did not touch any layer or running-state buffer");
    };
    reject([](auto& s){s.kv.back().k.pop_back();}, "late draft corruption rejected before first layer write");
    reject([](auto& s){s.geometry[16] = 128;}, "different expert geometry rejected");
    reject([](auto& s){s.live.stage_parts.emplace_back();}, "layer-split live state rejected before writes");
    reject([](auto& s){s.checkpoints[0].stage_parts.emplace_back();}, "layer-split checkpoint rejected before writes");
    reject([](auto& s){s.kv.pop_back();}, "missing KV layer rejected");
    reject([](auto& s){s.live.state_a.pop_back();}, "bad live recurrence rejected");
    reject([](auto& s){s.checkpoints.back().state_a.pop_back();}, "bad retained checkpoint rejected");
    reject([](auto& s){s.checkpoints.back().ids[0] = 99;}, "foreign checkpoint prefix rejected");
    reject([](auto& s){s.checkpoints.back().imgs[0].hash++;}, "foreign checkpoint image rejected");
    reject([](auto& s){s.live.imgs[0].start = -1;}, "negative image position rejected");
    reject([](auto& s){s.live.ids[0] = -1;}, "negative live token rejected");
    reject([](auto& s){s.live.state_b.push_back(0);}, "PLE size/enabled mismatch rejected");
    reject([](auto& s){s.live.state_c.push_back(0);}, "tail size/zero-QSA mismatch rejected");
    if (!zero_qsa) {
        reject([](auto& s){s.kv[1].pooled.pop_back();}, "late indexer spare row corruption rejected");
        reject([](auto& s){s.live.state_d.pop_back();}, "missing indexer spare key rejected");
        reject([](auto& s){s.live.state_e.pop_back();}, "missing indexer metadata rejected");
        ss.qsa_states = nullptr;
        check(!conversation_snapshot_validate(image,ss,g,draft.st,error), "missing QSA targets rejected");
        ss.qsa_states = layers.data();
        reject([](auto& s){s.layer_lo = 4;}, "snapshot from another layer range rejected");
        // The carve: a split stage owning layers [4, 8) holds GDN rows 3..5 and QSA ordinal 1 only
        SessionState stage = ss;
        stage.layer_lo = 4; stage.gdn_alloc = 3; stage.qsa_ord0 = 1; stage.qsa_alloc = 1;
        ConversationStateSizes zs;
        check(conversation_session_sizes(g,stage,zs,error) && zs.gdn == z.gdn / 6 * 3 && zs.tail == z.tail,
              "carved session sizes cover the owned rows only");
        check(!conversation_checkpoint_validate(image.live,stage,g,error), "whole-model checkpoint rejected by a carve");
        ConversationCheckpoint part = image.live;
        part.state_a.resize(zs.gdn); part.state_c.resize(zs.tail); part.state_d.resize(zs.dead);
        part.state_e.resize(zs.block_pos);
        check(conversation_checkpoint_validate(part,stage,g,error), "carve-sized checkpoint validates");
        check(!conversation_snapshot_validate(image,stage,g,draft.st,error), "whole-model snapshot rejected by a carve");
        stage.qsa_alloc = 2;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the last QSA ordinal rejected");
        stage.qsa_alloc = 1; stage.gdn_alloc = 7;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the GDN rows rejected");
    }
    auto bad_geometry = g; bad_geometry.ssm_state_size = std::numeric_limits<int64_t>::max();
    check(!conversation_state_sizes(bad_geometry,z,error), "running-state arithmetic overflow rejected");
    bad_geometry = g; bad_geometry.qsa_interval = 0;
    check(!conversation_state_sizes(bad_geometry,z,error), "zero layer interval rejected before division");
    bad_geometry = g; bad_geometry.n_head_kv = std::numeric_limits<int64_t>::max();
    check(conversation_kv_bytes(draft.st,bad_geometry,9,false)==0, "KV byte overflow rejected");
#if defined(CONVERSATION_TEST_TRANSFERS)
    auto reset = [&] {
        for (auto* p : {&first,&last,&draft}) for (auto& bytes : p->data) std::fill(bytes.begin(),bytes.end(),0xa5);
        std::fill(gdn.begin(),gdn.end(),0xa5); std::fill(history.begin(),history.end(),0xa5);
        ss.ple_prev[0] = ss.ple_prev[1] = -1;
        copy_calls = sync_calls = fail_copy = fail_sync = 0;
    };
    reset(); fail_sync = 1;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "pre-transfer CUDA synchronization failure is fatal");
    check(copy_calls==0 && unchanged(), "pre-sync failure did not mutate state");
    reset(); fail_copy = 1;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "first CUDA transfer failure is fatal");
    check(unchanged(), "first-copy failure did not mutate state");
    reset(); fail_copy = 2;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "partial CUDA transfer failure is fatal, not an invalid-image fallback");
    check(!unchanged(), "fault fixture genuinely produced partial state");
    reset(); fail_sync = 2;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "post-transfer CUDA synchronization failure is fatal");
    check(copy_calls>0 && !unchanged(), "post-sync failure occurred after state writes");
    reset();
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::restored,
          "injected host transfer backend completes a valid restore");
    auto same=[](const auto& a,const auto& b){ return std::equal(a.begin(),a.end(),b.begin(),b.end()); };
    check(same(gdn,image.live.state_a) && same(history,image.live.state_b) && ss.ple_prev[0]==8 && ss.ple_prev[1]==9,
          "successful restore publishes correct running state and PLE window");
    uint64_t fingerprint = 0;
    check(conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back verifies complete draft payload");
    draft.data[0][0] ^= 1;
    check(!conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back detects corrupted draft byte");
    draft.data[0][0] ^= 1;
    fail_copy = copy_calls + 1;
    check(!conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back transfer failure is not a successful fingerprint");
    reset(); copied_bytes = 0;
    const ConversationView view{image.live.ids,image.live.imgs,image.checkpoints,true};
    SavedConversation full,incremental;
    check(conversation_snapshot_save(full,view,ss,g,draft.st,error), "full capture through host transfer backend");
    const size_t full_copies = copied_bytes;
    ConversationKvReuse reuse{full.kv,9,9,{}};
    size_t peak = 0, reused = 0;
    check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.st,peak,error), "incremental capture admission without transfers");
    copied_bytes = 0;
    const bool saved_incrementally = conversation_snapshot_save(incremental,view,ss,g,draft.st,error,std::move(reuse),&reused);
    if (!saved_incrementally) std::fprintf(stderr,"capture error: %s\n",error.c_str());
    check(saved_incrementally, "incremental capture through host backend");
    check(reused > 0 && copied_bytes + reused == full_copies, "reused byte count measures transfers actually omitted");
    check(incremental.bytes() <= peak && incremental.live.state_a == full.live.state_a, "running state refreshed within admitted allocation");
    for (size_t i=0;i<full.kv.size();++i)
        check(incremental.kv[i].k==full.kv[i].k && incremental.kv[i].v==full.kv[i].v &&
              incremental.kv[i].k_scale==full.kv[i].k_scale && incremental.kv[i].v_scale==full.kv[i].v_scale &&
              incremental.kv[i].pooled==full.kv[i].pooled, "incremental and full capture agree across every payload");
    reuse = {full.kv,9,9,{}};
    reuse.kv.back().k.pop_back();
    copy_calls = sync_calls = 0;
    check(!conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.st,peak,error), "malformed retained draft rejected before admission");
    check(!copy_calls && !sync_calls, "invalid retained storage performs no CUDA calls");
    reuse = {full.kv,9,9,{}};
    fail_copy = copy_calls + 1;
    SavedConversation unpublished;
    check(!conversation_snapshot_save(unpublished,view,ss,g,draft.st,error,std::move(reuse)), "incremental capture copy failure is reported");
    check(unpublished.kv.empty() && unpublished.live.ids.empty(), "failed incremental capture cannot publish a partial image");
#endif
}

#if defined(CONVERSATION_TEST_TRANSFERS)
// The streamed block seam: conversation_kv_block_save draws one block's cells out of the device pools into a slot in
// the block file's section order, conversation_kv_block_restore writes them back.  Checked against a position ramp so
// the exact cell range, the buffer order and each layer's slot offset are pinned, not merely a round trip.
void block_seam_test() {
    ModelGeometry g;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    const int64_t upto = 12, ib = 4;   // qsa_real_shapes(): page_size 4 cells, idx_block 4 cells
    const auto ramp = [](int k, int layer, uint64_t pos) { return (uint8_t) (pos + 1 + k * 101 + layer * 37); };
    Pools qsa(g, 0), draft(g, 0);   // a QSA layer (indexer on) and a draft layer (indexer off)
    for (int k : {0, 1, 4}) for (size_t j = 0; j < qsa.data[k].size(); ++j) qsa.data[k][j] = ramp(k, 0, j);
    for (int k : {0, 1}) for (size_t j = 0; j < draft.data[k].size(); ++j) draft.data[k][j] = ramp(k, 1, j);
    ConversationKvLayer layers[2] = {{&qsa.st, true}, {&draft.st, false}};
    // The rates the model knows: K and V are 128 B per cell (1 head * 64 dims * 2 B), a pooled row 32 B (idx_dim 8 *
    // 4 B).  The draft layer's attention has no indexer, so its pooled rate is nil.  Format 0 carries no scales.
    std::vector<ConversationRate> rates(2);
    for (auto& r : rates) { r.cell[0] = 128; r.cell[1] = 128; }
    rates[0].row = 32;
    const int64_t cell_start = 4, cell_count = 4;   // the second four-cell block
    const auto unit = [&](int i, int k) -> uint64_t { return k < 4 ? rates[i].cell[k] : rates[i].row; };
    const auto count = [&](int k) -> uint64_t { return k < 4 ? (uint64_t) cell_count : (uint64_t) (cell_count / ib); };
    const auto base = [&](int i, int k) -> uint64_t {
        return unit(i, k) * (uint64_t) (k < 4 ? cell_start : cell_start / ib);
    };
    uint64_t slot_bytes = 0;
    for (int i = 0; i < 2; ++i) for (int k = 0; k < 5; ++k) slot_bytes += unit(i, k) * count(k);
    std::vector<uint8_t> slot(slot_bytes, 0xCC);
    std::string error;
    check(conversation_kv_block_save(slot.data(), layers, 2, g, rates, ib, cell_start, cell_count, upto, error),
          "streamed block save draws the block's cells");
    // What the slot must hold: per layer, per buffer, the device ramp over the block's cell range, in section order.
    std::vector<uint8_t> want;
    for (int i = 0; i < 2; ++i)
        for (int k = 0; k < 5; ++k)
            for (uint64_t m = 0; m < unit(i, k) * count(k); ++m) want.push_back(ramp(k, i, base(i, k) + m));
    check(want.size() == slot_bytes && std::equal(want.begin(), want.end(), slot.begin()),
          "the slot holds each buffer's block cells in the file's section order");
    // Round trip: poison the device over the range, restore from the slot, the ramp comes back byte for byte.
    Pools* pools[2] = {&qsa, &draft};
    for (int i = 0; i < 2; ++i)
        for (int k : {0, 1, 4})
            for (uint64_t m = 0; m < unit(i, k) * count(k); ++m) (*pools[i]).data[k][base(i, k) + m] ^= 0xFF;
    check(conversation_kv_block_restore(slot.data(), layers, 2, g, rates, ib, cell_start, cell_count, upto, error),
          "streamed block restore writes the cells back");
    bool clean = true;
    for (int i = 0; i < 2; ++i)
        for (int k : {0, 1, 4})
            for (uint64_t m = 0; m < unit(i, k) * count(k); ++m)
                if ((*pools[i]).data[k][base(i, k) + m] != ramp(k, i, base(i, k) + m)) clean = false;
    check(clean, "restore returns the poisoned range to its ramp");
}

// The streamed park's tail: conversation_kv_save_tail copies only the cells past the last whole block into the
// image's buffers, and those bytes are exactly the tail slice of a whole-image save.  Checked against a position
// ramp, so the range is pinned - a capture of the wrong cells would carry the wrong bytes, not merely the wrong size.
void tail_capture_test() {
    ModelGeometry g;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    const int64_t upto = 12, tail_from = 8;   // page_size 4, idx_block 4 (qsa_real_shapes)
    const auto ramp = [](int k, uint64_t pos) { return (uint8_t) (pos + 1 + k * 101); };
    Pools qsa(g, 0);
    for (int k : {0, 1, 4}) for (size_t j = 0; j < qsa.data[k].size(); ++j) qsa.data[k][j] = ramp(k, j);
    auto bytes = [](const ConversationBuffer& b) {
        std::vector<uint8_t> out(b.size());
        b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t at) { std::memcpy(out.data() + at, p, n); return true; });
        return out;
    };
    std::string error;
    ConversationKv full, tail;
    check(conversation_kv_save(full, qsa.st, g, upto, true, error), "whole-image save through the host backend");
    check(conversation_kv_save_tail(tail, qsa.st, g, tail_from, upto, true, error), "tail capture through the host backend");
    check(tail.cells == full.cells && tail.pooled_rows == full.pooled_rows && tail.format == full.format &&
              tail.page_size == full.page_size,
          "the tail image carries the whole extent's metadata");
    const auto full_k = bytes(full.k), tail_k = bytes(tail.k);
    const auto full_v = bytes(full.v), tail_v = bytes(tail.v);
    const auto full_p = bytes(full.pooled), tail_p = bytes(tail.pooled);
    const uint64_t k_base = 128 * (uint64_t) tail_from;   // K and V are 128 B per cell
    check(tail_k.size() == full_k.size() - k_base && std::equal(full_k.begin() + k_base, full_k.end(), tail_k.begin()),
          "the tail K is the whole image's K past tail_from");
    check(tail_v.size() == full_v.size() - k_base && std::equal(full_v.begin() + k_base, full_v.end(), tail_v.begin()),
          "the tail V is the whole image's V past tail_from");
    const uint64_t p_base = 32 * (uint64_t) (tail_from / 4);   // pooled rows are 32 B; tail_from's row is 8/4 = 2
    check(tail_p.size() + p_base == full_p.size() && std::equal(full_p.begin() + p_base, full_p.end(), tail_p.begin()),
          "the tail pooled rows are the whole image's past tail_from's row");
    check(tail_k[0] == ramp(0, k_base) && tail_p[0] == ramp(4, p_base),
          "the tail bytes are the device's at the tail's offsets, not at zero");
    ConversationKv draft;
    check(conversation_kv_save_tail(draft, qsa.st, g, tail_from, upto, false, error), "tail capture without an indexer");
    check(draft.pooled.empty() && draft.pooled_rows == 0 && draft.k.size() == tail.k.size(),
          "the draft tail carries no pooled rows and the same K/V range");
}

// A layer the block seam cannot read out of a pool - a batch-spec draft's, which its owner keeps in the drafter's K/V
// store - is captured whole, cut for the tail, and copied from that image block by block.  Both halves are checked
// against the pool path over the same cells: the same tail bytes and metadata, the same block slot byte for byte, so
// a batch-spec streamed park writes the files a whole-image park writes (#1559 R7.5).
void host_image_layer_test() {
    ModelGeometry g;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    const int64_t upto = 12, ib = 4, tail_from = 8, cell_start = 4, cell_count = 4;
    const auto ramp = [](int k, uint64_t pos) { return (uint8_t) (pos + 1 + k * 101); };
    Pools draft(g, 0);   // a draft layer: its attention carries no indexer
    for (int k : {0, 1}) for (size_t j = 0; j < draft.data[k].size(); ++j) draft.data[k][j] = ramp(k, j);
    auto bytes = [](const ConversationBuffer& b) {
        std::vector<uint8_t> out(b.size());
        b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t at) { std::memcpy(out.data() + at, p, n); return true; });
        return out;
    };
    std::string error;
    ConversationKv whole;
    check(conversation_kv_save(whole, draft.st, g, upto, false, error), "the drafter's layer captured whole");
    check(whole.cells == upto && whole.pooled_rows == 0 && whole.pooled.empty(), "the whole image spans the extent");
    ConversationKv cut, drawn;
    check(conversation_kv_tail_from_image(cut, whole, tail_from, error), "the layer's tail cut from the whole image");
    check(conversation_kv_save_tail(drawn, draft.st, g, tail_from, upto, false, error), "the same tail drawn from the pools");
    check(cut.cells == drawn.cells && cut.pooled_rows == drawn.pooled_rows && cut.format == drawn.format &&
              cut.page_size == drawn.page_size && cut.heads == drawn.heads && cut.head_dim == drawn.head_dim &&
              cut.idx_dim == drawn.idx_dim,
          "the cut tail carries the same whole-extent metadata");
    check(bytes(cut.k) == bytes(drawn.k) && bytes(cut.v) == bytes(drawn.v) && bytes(cut.pooled) == bytes(drawn.pooled),
          "the cut tail holds the pool draw's cells past tail_from");
    check(!bytes(cut.k).empty() && bytes(cut.k)[0] == ramp(0, 128 * (uint64_t) tail_from),
          "the cut tail starts at the tail's cells, not at zero");
    check(!conversation_kv_tail_from_image(cut, whole, upto + 4, error), "a tail start past the extent is refused");

    std::vector<ConversationRate> rates(1);
    check(conversation_kv_rates(draft.st, g, upto, false, rates[0], error), "the draft layer's rates");
    ConversationKvLayer from_pool[1] = {{&draft.st, false}};
    ConversationKvLayer from_image[1] = {{nullptr, false, &whole}};
    uint64_t slot_bytes = 0;
    for (int k = 0; k < 5; ++k)
        slot_bytes += (k < 4 ? rates[0].cell[k] : rates[0].row) * (uint64_t) (k < 4 ? cell_count : cell_count / ib);
    std::vector<uint8_t> pool_slot(slot_bytes, 0xCC), image_slot(slot_bytes, 0xEE);
    check(conversation_kv_block_save(pool_slot.data(), from_pool, 1, g, rates, ib, cell_start, cell_count, upto, error),
          "the block drawn out of the pools");
    check(conversation_kv_block_save(image_slot.data(), from_image, 1, g, rates, ib, cell_start, cell_count, upto, error),
          "the same block copied out of the layer's image");
    check(pool_slot == image_slot && image_slot[0] == ramp(0, 128 * (uint64_t) cell_start),
          "an image-backed layer's block is the pool layer's block, byte for byte");
    check(!conversation_kv_block_save(image_slot.data(), from_image, 1, g, rates, ib, upto, cell_count, upto, error),
          "a block past the layer's extent is refused");
    check(!conversation_kv_block_restore(image_slot.data(), from_image, 1, g, rates, ib, cell_start, cell_count, upto,
                                         error),
          "an image-backed layer is not restored back through the seam");
}

// The tiling the streamed disk files depend on: every whole block drawn through the seam, laid end to end in the slot's
// section order, then the captured tail, is the whole-image park's own K, V and pooled bytes - for the layer with an
// indexer and for the draft layer without one.  block_seam_test pins one block's slot and tail_capture_test one tail's
// slice; this pins that the blocks and the tail cover the extent with no gap, no repeat and no wrong stride, which is
// what makes a streamed park write the files a whole-image park writes (#1559).
void streamed_park_parity_test() {
    ModelGeometry g;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    const int64_t upto = 14, ib = 4, bs = 4;   // page_size 4: three whole blocks of 4 cells, then a 2-cell tail
    const int64_t tail_from = (upto / bs) * bs;
    const auto ramp = [](int k, int layer, uint64_t pos) { return (uint8_t) (pos + 1 + k * 101 + layer * 37); };
    Pools qsa(g, 0), draft(g, 0);   // one layer whose attention indexes, one that does not
    for (int k : {0, 1, 4}) for (size_t j = 0; j < qsa.data[k].size(); ++j) qsa.data[k][j] = ramp(k, 0, j);
    for (int k : {0, 1}) for (size_t j = 0; j < draft.data[k].size(); ++j) draft.data[k][j] = ramp(k, 1, j);
    ConversationKvLayer layers[2] = {{&qsa.st, true}, {&draft.st, false}};
    std::vector<ConversationRate> rates(2);
    for (auto& r : rates) { r.cell[0] = 128; r.cell[1] = 128; }
    rates[0].row = 32;
    const auto unit = [&](int i, int k) -> uint64_t { return k < 4 ? rates[i].cell[k] : rates[i].row; };
    const auto count = [&](int k) -> uint64_t { return k < 4 ? (uint64_t) bs : (uint64_t) (bs / ib); };
    const auto section = [&](int i, int k) -> uint64_t {   // one buffer's bytes at their place in one block's slot
        uint64_t at = 0;
        for (int j = 0; j < i; ++j) for (int b = 0; b < 5; ++b) at += unit(j, b) * count(b);
        for (int b = 0; b < k; ++b) at += unit(i, b) * count(b);
        return at;
    };
    uint64_t slot_bytes = 0;
    for (int i = 0; i < 2; ++i) for (int k = 0; k < 5; ++k) slot_bytes += unit(i, k) * count(k);
    auto bytes = [](const ConversationBuffer& b) {
        std::vector<uint8_t> out(b.size());
        b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t at) { std::memcpy(out.data() + at, p, n); return true; });
        return out;
    };
    const auto append = [](std::vector<uint8_t>& into, const std::vector<uint8_t>& from, uint64_t at, uint64_t n) {
        into.insert(into.end(), from.begin() + (long) at, from.begin() + (long) (at + n));
    };
    std::string error;
    ConversationKv whole[2];
    check(conversation_kv_save(whole[0], qsa.st, g, upto, true, error), "whole-image park of the layer with an indexer");
    check(conversation_kv_save(whole[1], draft.st, g, upto, false, error), "whole-image park of the draft layer");
    std::vector<uint8_t> streamed_k[2], streamed_v[2], streamed_p[2];
    std::vector<uint8_t> slot(slot_bytes, 0xCC);   // 0xCC: a section the seam leaves unwritten stays visible
    for (int64_t start = 0; start < tail_from; start += bs) {
        std::fill(slot.begin(), slot.end(), 0xCC);
        check(conversation_kv_block_save(slot.data(), layers, 2, g, rates, ib, start, bs, upto, error),
              "a whole block drawn through the seam");
        for (int i = 0; i < 2; ++i) {
            append(streamed_k[i], slot, section(i, 0), unit(i, 0) * count(0));
            append(streamed_v[i], slot, section(i, 1), unit(i, 1) * count(1));
            if (rates[i].row) append(streamed_p[i], slot, section(i, 4), unit(i, 4) * count(4));
        }
    }
    ConversationKv tail[2];
    check(conversation_kv_save_tail(tail[0], qsa.st, g, tail_from, upto, true, error), "the indexing layer's tail");
    check(conversation_kv_save_tail(tail[1], draft.st, g, tail_from, upto, false, error), "the draft layer's tail");
    for (int i = 0; i < 2; ++i) {
        const auto tk = bytes(tail[i].k), tv = bytes(tail[i].v), tp = bytes(tail[i].pooled);
        streamed_k[i].insert(streamed_k[i].end(), tk.begin(), tk.end());
        streamed_v[i].insert(streamed_v[i].end(), tv.begin(), tv.end());
        streamed_p[i].insert(streamed_p[i].end(), tp.begin(), tp.end());
        const bool idx = i == 0;
        check(streamed_k[i] == bytes(whole[i].k),
              idx ? "the blocks and the tail are the whole image's K" : "the draft layer's K tiles the same way");
        check(streamed_v[i] == bytes(whole[i].v),
              idx ? "the blocks and the tail are the whole image's V" : "the draft layer's V tiles the same way");
        check(streamed_p[i] == bytes(whole[i].pooled),
              idx ? "the pooled rows tile the extent without a repeat or a gap"
                  : "the draft layer streams no pooled rows at all");
    }
}
#endif

// The rates a streamed park is given are pure geometry: the layout's bytes over its cells and rows.  Checked
// without CUDA - the layout is arithmetic - so this runs in both the validation and the transfer test.
void rates_test() {
    ModelGeometry g;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    Pools qsa(g, 0);
    std::string error;
    ConversationRate rates;
    check(conversation_kv_rates(qsa.st, g, 12, true, rates, error), "rates for a layer with an indexer");
    check(rates.cell[0] == 128 && rates.cell[1] == 128 && rates.cell[2] == 0 && rates.cell[3] == 0 && rates.row == 32,
          "128 B per K/V cell and 32 B per pooled row for this geometry");
    check(conversation_kv_rates(qsa.st, g, 12, false, rates, error), "rates for a draft layer");
    check(rates.cell[0] == 128 && rates.cell[1] == 128 && rates.row == 0,
          "the draft layer keeps its K/V rates and carries no pooled row");
}
}

int main() {
    for (int format : {0,1,2}) for (int experts : {256,512})
        for (bool zero_qsa : {false,true}) for (bool ple : {false,true}) fixture(format,experts,zero_qsa,ple);
#if defined(CONVERSATION_TEST_TRANSFERS)
    block_seam_test();
    tail_capture_test();
    host_image_layer_test();
    streamed_park_parity_test();
#endif
    rates_test();
    std::printf("conversation_validation_test: %d host-only checks passed\n", checks);
}
