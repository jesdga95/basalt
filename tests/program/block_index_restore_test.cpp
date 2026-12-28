// tests/program/block_index_restore_test.cpp - the serve-side lookup of --kv-block-index-mib on the CPU, no device:
// Request::restore() takes a running state the block index holds at a stride boundary only while some slot still holds
// those cells - by its ids, or by the cell proof (cells_verified, cells_owner_key) a read left or restore() set for a
// copied or restored image - and only when the boundary beats every other match the slot, the chain, the live
// conversation, the RAM tier or the disk tier offers; an index that loses or is refused leaves the request to the
// source that matched further, and a refusal is reported once for the boundary when the entry names a slot the runtime
// has; a bound boundary whose copy or mount fails falls back to the slot's own match or reads the prompt from the
// start; a closed index (the default) is never asked. Request::read_prompt() plans a resume through the index as a
// stride resume, like the chain's own stride checkpoint, because the index carries no chain checkpoint to say so. The
// session-side copy and mount are a double here: the test covers Request::restore()'s choice of source and its
// reaction to a copy or mount that fails.
#include "prompt_parts.hpp"
#include "request.hpp"
#include "state.hpp"

#include "basalt/core/block_index.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_hash.hpp"

#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// The block stride of the prompts below (--prompt-cache-every).
constexpr int64_t kStride = 8;

struct FakeSession final : basalt::model::ModelSession {
    bool copies_cells() const override { return true; }   // a session that copies cells directly between slots
    void kv_trim(int64_t) override {}
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};
    // The slot this request reads in: it copies no cells into itself (SessionRuntime::active_slot and
    // slot_copy_possible). The request's own slot is 0 unless a case says otherwise.
    int active_ = 0;
    bool cells_copyable = true;   // session-level copy support and the RAM tier, for the other slots
    int copy_from_calls = 0, copy_cells_calls = 0;
    int last_from = -1, last_cells_slot = -1;
    int64_t last_cells_pos = 0, last_ck_len = -1;
    std::vector<uint8_t> last_ck_state;
    std::function<bool(int, int64_t, std::string&)> on_copy_cells;

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf, std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return true; }
    bool copy_from_slot(int b, const ConvCheckpoint* ck, std::string&) override {
        ++copy_from_calls;
        last_from = b;
        last_ck_len = ck != nullptr ? (int64_t) ck->ids.size() : -1;
        last_ck_state = ck != nullptr ? std::vector<uint8_t>(ck->state_a.begin(), ck->state_a.end()) : std::vector<uint8_t>{};
        return true;
    }
    bool copy_cells_to(int b, int64_t pos, std::string& e) override {
        ++copy_cells_calls;
        last_cells_slot = b;
        last_cells_pos = pos;
        return on_copy_cells ? on_copy_cells(b, pos, e) : true;
    }
    bool slot_copy_possible(int b, int64_t positions) override {
        if (b < 0 || b >= (int) bs.size() || b == active_ || bs[(size_t) b].swapped || positions <= 0) return false;
        return cells_copyable;
    }
    // SessionRuntime: batch slots keep their own sessions, so cells are never shared; checkpoints are shared when the
    // model copies cells or the RAM tier is on. The request's slot is slot 0 only in a batch configuration.
    bool slots_share_cells() const override { return false; }
    bool slots_copy_checkpoints() const override { return sess.copies_cells() || (conversations && conversations->enabled()); }
    bool slot0_solo() const override { return o.batch > 0; }
    int64_t slot_context(int) const override { return o.max_context; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

struct TestRequest final : Request {
    explicit TestRequest(TestRuntime& r) : Request(r), trt(r) {}
    TestRuntime& trt;
    using Request::at;
    using Request::from_live;
    using Request::geni;
    using Request::ids;
    using Request::ids32;
    using Request::indexed;
    using Request::max_new;
    using Request::n;
    using Request::own_slot;
    using Request::ppl;
    using Request::read_from;
    using Request::req_adapter;
    using Request::resume;
    using Request::resumed_from0;
    using Request::resumed_index;
    using Request::resumed_partial;
    using Request::room_admitted_;
    using Request::root_at;
    using Request::runtime_;
    using Request::slot_ck;
    using Request::slot_source;
    using Request::slot_tokens;
    using Request::stride_at;
    using Request::turn_anchor;
    using Request::turn_at;
    using Request::restore;
    using Request::read_prompt;

    int64_t stride_rows = 0;
    std::vector<int64_t> read_stops;
    int mount_calls = 0;
    MountedState last_mount{};
    std::function<Flow()> on_admit;
    std::function<bool(const MountedState&)> on_mount;

    Flow admit_room() override { return on_admit ? on_admit() : Flow::proceed; }
    Flow prepare_image() override { return Flow::proceed; }
    Flow decode() override { return Flow::proceed; }
    Flow set_sampling() override { return Flow::proceed; }
    bool release_room() override { return true; }
    int64_t prompt_checkpoint_rows() const override { return stride_rows; }
    bool turn_checkpoint_at_last_token() const override { return true; }   // SessionRequest's
    Flow read_to(int64_t to) override {
        read_stops.push_back(to);
        at = to;
        return Flow::proceed;
    }
    bool checkpoint_mount(const MountedState& s) override {
        ++mount_calls;
        last_mount = s;
        // SessionRequest::checkpoint_mount (session_request.cpp) refuses an indexed state whose entry the index no
        // longer holds at that epoch; the restore below that call is a device operation and is not part of this test.
        if (s.key != 0 && !trt.blocks.holds(s.key, s.epoch)) return false;
        return on_mount ? on_mount(s) : true;
    }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile mf;
    std::string err_s;
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv;
    // A compiler can give every case its own stack slot. Keep the large runtime off the Windows thread stack.
    std::unique_ptr<TestRuntime> runtime;
    TestRuntime& rt;
    TestRequest req;
    explicit Harness(const std::vector<int32_t>& prompt)
        : runtime(std::make_unique<TestRuntime>(opts, mf, err_s, nv, pv)), rt(*runtime), req(rt) {
        opts.max_context = (int64_t) prompt.size() + 16;
        opts.prompt_cache = 4;
        opts.batch = 3;   // the batch configuration index serving runs in: slots exist and slot 0 is the solo session
        rt.solo_slot = -1;
        rt.admit_slot = -1;
        rt.admit_backed = (int64_t) prompt.size() + 16;
        // The respell path is not part of the lookup: a pack without text tokenizer tables leaves the note set.
        rt.text_tokenizer_note = "block index lookup test";
        rt.bs.resize(3);
        rt.conversations = basalt::core::ConversationCache(1 << 20, 4);
        req.ids.assign(prompt.begin(), prompt.end());
        req.ids32 = prompt;
        req.n = (int64_t) prompt.size();
        req.max_new = 8;
        rt.cur = req.ids;
    }
};

std::vector<int32_t> prompt_of(size_t n) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = int32_t(1 + (i * 3) % 7);
    return ids;
}

// The conversation the prompt shares the first `at` tokens with, and leaves there.
std::vector<int32_t> diverged(const std::vector<int32_t>& prompt, int64_t at) {
    std::vector<int32_t> ids(prompt.begin(), prompt.begin() + at);
    for (int32_t id : {40, 41, 42, 43}) ids.push_back(id);
    return ids;
}

// A prompt of `n` tokens with the turn token 11 at `first` (and at `second`, when given).
std::vector<int32_t> turn_prompt(size_t n, int64_t first, int64_t second = -1) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = int32_t(1 + i % 5);
    ids[(size_t) first] = 11;
    if (second >= 0) ids[(size_t) second] = 11;
    return ids;
}

std::shared_ptr<basalt::core::CheckpointBytes> state_of(uint8_t fill) {
    return std::make_shared<basalt::core::CheckpointBytes>(64, fill);
}

uint64_t key_of(const std::vector<int32_t>& ids, int64_t len, const std::vector<ImgKey>& imgs = {}, uint64_t adapter = 0) {
    return basalt::core::conversation_store_format::key_of(ids.data(), (size_t) len, imgs, adapter);
}

void open_index(Harness& h) {
    std::string err;
    CHECK(h.rt.blocks.open(1, kStride, h.opts.prompt_cache, err));
    CHECK(h.rt.blocks.enabled() && h.rt.blocks.stride() == kStride);
}

// One conversation's boundary at `at` in slot `slot`, keyed by the first `at` tokens of `ids` as registered.
uint32_t put_entry(Harness& h, int slot, int64_t at, uint64_t adapter, const std::vector<int32_t>& ids,
                   const std::vector<ImgKey>& imgs, std::shared_ptr<const basalt::core::CheckpointBytes> state) {
    const uint32_t rec = h.rt.blocks.record_for(slot, adapter);
    CHECK(rec != 0);
    CHECK(h.rt.blocks.put(rec, key_of(ids, at, imgs, adapter), at, slot, adapter, std::move(state)) == rec);
    return rec;
}

// A request resumed at 8 on the chain: its fields and a chain checkpoint at 8 of `source`, the checkpoint left in
// runtime_.checks as the request's chain.
void arm_chain_resume(Harness& h, TestRequest& r, const std::vector<int32_t>& TP, ConvCheckpoint::Source source) {
    r.ids.assign(TP.begin(), TP.end());
    r.ids32 = TP;
    r.n = (int64_t) TP.size();
    r.max_new = 8;
    r.stride_rows = kStride;
    r.resume = 8;
    r.read_from = 8;
    r.from_live = false;
    r.resumed_index = false;
    ConvCheckpoint ck;
    ck.source = source;
    ck.ids.assign(TP.begin(), TP.begin() + 8);
    ck.state_a.assign(64, 9);
    h.rt.checks = {ck};
}

}  // namespace

int main() {
    const std::vector<int32_t> P = prompt_of(24);
    const uint64_t Key4 = key_of(P, 4), Key8 = key_of(P, 8), Key12 = key_of(P, 12), Key16 = key_of(P, 16);

    {   // An idle slot holds a conversation that followed the prompt to the boundary and left it there: the index's
        // boundary beats the slot's own turn checkpoint at 4. The cells are copied, the index's state is mounted with
        // its key and epoch, and the copy proves the request's own slot to the boundary under the index's key.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x5A);
        put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.cached = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        ConvCheckpoint turn;
        turn.ids.assign(P.begin(), P.begin() + 4);
        turn.state_a.assign(64, 1);
        s1.checks = {turn};
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.read_from == 8 && h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.req.indexed.tokens == 8 && h.req.indexed.slot == 1 && h.req.indexed.key == Key8 && h.req.indexed.epoch == 1);
        CHECK(h.req.slot_source == 1 && h.req.slot_tokens == 8 && h.req.slot_ck == nullptr);
        CHECK(h.rt.copy_cells_calls == 1 && h.rt.last_cells_slot == 1 && h.rt.last_cells_pos == 8);
        CHECK(h.rt.copy_from_calls == 0 && h.req.mount_calls == 1);
        CHECK(h.req.last_mount.pos == 8 && h.req.last_mount.key == Key8 && h.req.last_mount.epoch == 1);
        CHECK(h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 8));
        CHECK(h.rt.checks.empty());   // an indexed boundary carries no chain checkpoint
        CHECK(h.rt.bs[0].cells_verified == 8 && h.rt.bs[0].cells_owner_key == Key8);
        CHECK(h.rt.bound_index_reported_ == 0);
    }
    {   // A slot decoding another request whose conversation starts with the prompt: by its ids alone, with no chain
        // checkpoint on the slot at all.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x6B);
        put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 1 && h.rt.last_cells_slot == 1 && h.rt.last_cells_pos == 8);
        CHECK(h.rt.copy_from_calls == 0 && h.req.mount_calls == 1 && h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 8));
    }
    {   // The index does not displace a longer match the slot offers as its own chain checkpoint (12 tokens): the
        // checkpoint is copied and mounted, the index is reported not taken once for the boundary, and the proof the
        // request's own slot carried before is cleared by the copy.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x11));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        ConvCheckpoint ck;
        ck.ids.assign(P.begin(), P.begin() + 12);
        ck.state_a.assign(64, 5);
        s1.checks = {ck};
        h.rt.bs[0].cells_verified = 16;
        h.rt.bs[0].cells_owner_key = Key16;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 12 && h.req.from_live && !h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.copy_from_calls == 1 && h.rt.last_from == 1 && h.rt.last_ck_len == 12 &&
              h.rt.last_ck_state == std::vector<uint8_t>(64, 5));
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 12));
        CHECK(h.rt.checks.size() == 1 && h.rt.checks[0].ids.size() == 12);
        CHECK(h.req.indexed.tokens == 8 && h.req.indexed.slot == 1 && h.rt.bound_index_reported_ == 1);
        CHECK(h.rt.bs[0].cells_verified == 0 && h.rt.bs[0].cells_owner_key == 0);
    }
    {   // A tie with the slot's own checkpoint at the same extent is the chain's: the checkpoint is copied and comes
        // along as the request's chain, not the index's state.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x22));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        ConvCheckpoint ck;
        ck.ids.assign(P.begin(), P.begin() + 8);
        ck.state_a.assign(64, 3);
        s1.checks = {ck};
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.from_live && !h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.copy_from_calls == 1 && h.rt.last_from == 1 && h.rt.last_ck_len == 8 &&
              h.rt.last_ck_state == std::vector<uint8_t>(64, 3));
        CHECK(h.rt.checks.size() == 1 && h.rt.checks[0].ids.size() == 8 && h.rt.bound_index_reported_ == 1);
    }
    {   // The entry's slot is swapped out (its cells are gone): another slot, which a read is filling, is qualified by
        // its cell proof - cells_verified 16 under the key of this prompt's first 16 tokens, though its ids are
        // another conversation - and serves the boundary.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x33);
        put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.cached = true;
        s1.swapped = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        Runtime::BSlot& s2 = h.rt.bs[2];
        for (int32_t id = 40; id < 56; ++id) s2.ids.push_back(id);
        s2.cells_verified = 16;
        s2.cells_owner_key = Key16;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.req.indexed.slot == 2 && h.req.indexed.tokens == 8 && h.req.indexed.key == Key8);
        CHECK(h.rt.copy_cells_calls == 1 && h.rt.last_cells_slot == 2 && h.rt.last_cells_pos == 8);
        CHECK(h.rt.copy_from_calls == 0 && h.req.mount_calls == 1 && h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.bs[0].cells_verified == 8 && h.rt.bs[0].cells_owner_key == Key8 && h.rt.bound_index_reported_ == 0);
    }
    {   // Another slot was read through by a conversation that shares the prompt's first 8 tokens and differs after
        // them, and left that conversation's proof (to 16, under its key): the proof certifies another conversation,
        // not this prompt's prefix. Refused, read from the start, the entry is still held and the refusal is reported.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x34));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.cached = true;
        s1.swapped = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        std::vector<int32_t> other = diverged(P, 8);
        other.resize(16, 9);
        Runtime::BSlot& s2 = h.rt.bs[2];
        s2.ids = other;
        s2.cells_verified = 16;
        s2.cells_owner_key = key_of(other, 16);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index && !h.req.from_live);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.live.empty());
        CHECK(h.req.indexed.tokens == 8 && h.req.indexed.slot == 1 && h.rt.bound_index_reported_ == 1);
        CHECK(h.rt.blocks.holds(Key8, 1));
    }
    {   // A slot a read is filling (neither cached nor active) is not taken by its ids, which are the conversation
        // it served before the read began.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x41));
        h.rt.bs[1].ids = diverged(P, 8);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.req.indexed.tokens == 8 && h.rt.bound_index_reported_ == 1);
    }
    {   // The read filling that slot proved its cells to 12 under this prompt's key: the proof qualifies it even
        // though its ids name another conversation.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x42);
        put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.ids = diverged(P, 8);
        s1.cells_verified = 12;
        s1.cells_owner_key = Key12;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 1 && h.rt.last_cells_slot == 1 && h.req.mount_calls == 1);
        CHECK(h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.bs[0].cells_verified == 8 && h.rt.bs[0].cells_owner_key == Key8 && h.rt.bound_index_reported_ == 0);
    }
    {   // The proof must reach the boundary: proved to 4, the boundary at 8 is refused.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x43));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.ids = diverged(P, 8);
        s1.cells_verified = 4;
        s1.cells_owner_key = Key4;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0 && h.rt.bound_index_reported_ == 1);
    }
    {   // A prompt shorter than the proved extent is refused: its prefix cannot be checked against the proof, which
        // covers 16 tokens (hashing past the prompt is what the length guard keeps out).
        const std::vector<int32_t> short_prompt(P.begin(), P.begin() + 12);
        Harness h(short_prompt);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x51));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.ids = diverged(P, 8);
        s1.cells_verified = 16;
        s1.cells_owner_key = Key16;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0 && h.rt.bound_index_reported_ == 1);
    }
    {   // The same proof and boundary with a prompt long enough to re-hash over the proved extent: served.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x52);
        put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.ids = diverged(P, 8);
        s1.cells_verified = 16;
        s1.cells_owner_key = Key16;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.req.mount_calls == 1 && h.req.last_mount.state.get() == st.get());
    }
    {   // The entry was recorded for the request's adapter 0, but the slot's cells were read under another adapter:
        // refused.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x44));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.cached = true;
        s1.adapter = 5;
        s1.ids = diverged(P, 8);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.bound_index_reported_ == 1);
    }
    {   // The request runs under that adapter: the record and the slot agree, and the boundary is served under its
        // adapter's key.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x45);
        const uint64_t key5 = key_of(P, 8, {}, 5);
        put_entry(h, 1, 8, 5, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.cached = true;
        s1.adapter = 5;
        s1.ids = diverged(P, 8);
        h.req.req_adapter = 5;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index);
        CHECK(h.req.indexed.key == key5 && h.req.last_mount.key == key5 && h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.bs[0].cells_verified == 8 && h.rt.bs[0].cells_owner_key == key5);
    }
    {   // The request's own slot 0 is holding a read that proved its cells to 16: served in place. The slot copies no
        // cells into itself, so the proof alone qualifies it; copy_cells_to takes the active-slot branch without
        // copying, the index's state mounts over the cells already in place, and the proof stays as it was (to 16).
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x61);
        put_entry(h, 0, 8, 0, P, {}, st);
        Runtime::BSlot& s0 = h.rt.bs[0];
        s0.ids = diverged(P, 8);
        s0.cells_verified = 16;
        s0.cells_owner_key = Key16;
        h.rt.active_ = 0;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.req.indexed.slot == 0 && h.req.indexed.tokens == 8);
        CHECK(h.rt.copy_cells_calls == 1 && h.rt.last_cells_slot == 0 && h.rt.last_cells_pos == 8);
        CHECK(h.rt.copy_from_calls == 0 && h.req.mount_calls == 1 && h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 8));
        CHECK(h.rt.bs[0].cells_verified == 16 && h.rt.bs[0].cells_owner_key == Key16 && h.rt.bound_index_reported_ == 0);
    }
    {   // The request's own slot without a proof: its ids are the conversation it served before, and nothing proves
        // the cells. Refused.
        Harness h(P);
        open_index(h);
        put_entry(h, 0, 8, 0, P, {}, state_of(0x62));
        h.rt.bs[0].ids = diverged(P, 8);
        h.rt.active_ = 0;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.req.indexed.slot == 0 && h.req.indexed.tokens == 8 && h.rt.bound_index_reported_ == 1);
    }
    {   // The slot serves the boundary by its ids, but its cells cannot be copied (and it is not the request's own
        // slot): refused.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x63));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        h.rt.cells_copyable = false;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0 && h.rt.bound_index_reported_ == 1);
    }
    {   // The copy fails and the slot offers nothing else: the prompt is read from the start, the copy's error is
        // cleared, and the index entry is kept.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x71));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        h.rt.on_copy_cells = [](int, int64_t, std::string& e) { e = "injected cell copy failure"; return false; };
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index && !h.req.from_live);
        CHECK(h.rt.copy_cells_calls == 1 && h.rt.last_cells_slot == 1 && h.rt.last_cells_pos == 8);
        CHECK(h.req.mount_calls == 0 && h.rt.copy_from_calls == 0);
        CHECK(h.rt.live.empty() && h.rt.err.empty());   // the copy's error was cleared on the fallback
        CHECK(h.rt.blocks.holds(Key8, 1) && h.rt.bound_index_reported_ == 0);
    }
    {   // The copy fails, but the slot has its own chain match (root at 2, turn at 4): the request falls back to it
        // - the chain checkpoint is copied and mounted, its root comes along ahead of it, and nothing mounts from the
        // index.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x72));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        ConvCheckpoint root;
        root.source = ConvCheckpoint::kRoot;
        root.ids.assign(P.begin(), P.begin() + 2);
        root.state_a.assign(64, 2);
        ConvCheckpoint turn;
        turn.ids.assign(P.begin(), P.begin() + 4);
        turn.state_a.assign(64, 4);
        s1.checks = {root, turn};
        h.rt.on_copy_cells = [](int, int64_t, std::string& e) { e = "injected cell copy failure"; return false; };
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 4 && !h.req.resumed_index && h.req.from_live && h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 1 && h.req.mount_calls == 0);
        CHECK(h.rt.copy_from_calls == 1 && h.rt.last_from == 1 && h.rt.last_ck_len == 4 &&
              h.rt.last_ck_state == std::vector<uint8_t>(64, 4));
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 4));
        CHECK(h.rt.checks.size() == 2 && h.rt.checks[0].ids.size() == 2 && h.rt.checks[0].source == ConvCheckpoint::kRoot &&
              h.rt.checks[1].ids.size() == 4);
        CHECK(h.rt.err.empty() && h.rt.bs[0].cells_verified == 0 && h.rt.bound_index_reported_ == 0);
    }
    {   // The cells were copied but the mount refuses: the entry the match named left the index and the same boundary
        // was registered again since (a new epoch). The mount's error is cleared, the request reads from the start,
        // and the new entry stands.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x81);
        const uint32_t rec1 = put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        const auto replacement = state_of(0x82);
        h.req.on_mount = [&](const MountedState& s) {
            h.rt.blocks.drop(rec1);
            const uint32_t rec2 = h.rt.blocks.record_for(1, 0);
            CHECK(h.rt.blocks.put(rec2, s.key, s.pos, 1, 0, replacement) == rec2);
            h.rt.err = "the entry left the index";
            return h.rt.blocks.holds(s.key, s.epoch);
        };
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.mount_calls == 1 && h.req.last_mount.key == Key8 && h.req.last_mount.epoch == 1 &&
              h.req.last_mount.pos == 8 && h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.copy_cells_calls == 1);
        CHECK(h.req.resume == 0 && !h.req.resumed_index && h.rt.live.empty() && h.rt.err.empty());
        CHECK(!h.rt.blocks.holds(Key8, 1) && h.rt.blocks.holds(Key8, 2));
        CHECK(h.rt.blocks.entries() == 1 && h.rt.blocks.bytes() == replacement->size());
    }
    {   // The default: a closed index is never asked. The slot's turn checkpoint serves the request, and the proof
        // the request's own slot carried before is cleared by the copy.
        Harness h(P);
        CHECK(!h.rt.blocks.enabled());
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        ConvCheckpoint turn;
        turn.ids.assign(P.begin(), P.begin() + 4);
        turn.state_a.assign(64, 4);
        s1.checks = {turn};
        h.rt.bs[0].cells_verified = 16;
        h.rt.bs[0].cells_owner_key = Key16;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 4 && !h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.copy_from_calls == 1 && h.rt.last_from == 1 && h.rt.last_ck_len == 4);
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 4));
        CHECK(h.rt.bs[0].cells_verified == 0 && h.rt.bs[0].cells_owner_key == 0);
    }
    {   // A closed index and a slot with nothing to offer: the prompt is read from the start.
        Harness h(P);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
    }
    {   // Pictures below the boundary are part of the key; a picture at or above it is not compared. The prompt's
        // pictures are {2,42} below and {10,7} above; the slot's are {2,42} below and {10,99} above. The boundary is
        // served, and the request's live pictures are those below the boundary only.
        const std::vector<ImgKey> below{{2, 42}}, req_imgs{{2, 42}, {10, 7}}, slot_imgs{{2, 42}, {10, 99}};
        Harness h(P);
        open_index(h);
        const auto st = state_of(0x91);
        put_entry(h, 1, 8, 0, P, req_imgs, st);
        h.rt.req_imgs = req_imgs;
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        s1.imgs = slot_imgs;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.req.mount_calls == 1 && h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 8) && h.rt.live_imgs == below);
        CHECK(h.rt.bs[0].cells_verified == 8 && h.rt.bs[0].cells_owner_key == key_of(P, 8, below));
    }
    {   // The same picture position below the boundary under another hash: the slot does not hold this prompt's
        // prefix. Refused.
        const std::vector<ImgKey> imgs{{2, 42}};
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, imgs, state_of(0x92));
        h.rt.req_imgs = imgs;
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        s1.imgs = {{2, 99}};
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0 && h.rt.bound_index_reported_ == 1);
    }
    {   // A conversation parked in the RAM tier matches 12 tokens of the prompt, past the boundary at 8: the index is
        // not taken, the tier's image is restored, and its proof of the request's slot is the image's own extent.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x93));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        basalt::core::SavedConversation s;
        s.live.ids.assign(P.begin(), P.begin() + 12);
        s.live.state_a.resize(64, 7);
        s.adapter = 0;
        ConvCheckpoint root;
        root.source = ConvCheckpoint::kRoot;
        root.ids = {P.front()};
        root.state_a.resize(64, 7);
        s.checkpoints = {root};
        h.rt.conversations->put(std::move(s));
        CHECK(h.rt.conversations->best(h.req.ids32, {}, 0).tokens == 12);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 12 && h.req.from_live && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 12));
        CHECK(h.req.indexed.tokens == 8 && h.rt.bound_index_reported_ == 1);
        CHECK(h.rt.bs[0].cells_verified == 12 && h.rt.bs[0].cells_owner_key == Key12);
    }
    {   // The live conversation continues 12 tokens of the prompt, past the boundary at 8: the index is not taken
        // and the live resume stands; the proof the request's own slot carried before is cleared.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x94));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(P, 8);
        h.rt.live.assign(P.begin(), P.begin() + 12);
        h.rt.live_ok = true;
        h.rt.adapter_cached = 0;
        h.rt.bs[0].cells_verified = 16;
        h.rt.bs[0].cells_owner_key = Key16;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 12 && h.req.from_live && !h.req.resumed_index && !h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 12));
        CHECK(h.req.indexed.tokens == 8 && h.rt.bound_index_reported_ == 1);
        CHECK(h.rt.bs[0].cells_verified == 0 && h.rt.bs[0].cells_owner_key == 0);
    }
    {   // A prompt that leaves the indexed conversation before the first boundary: the index matches nothing, nothing
        // is copied and nothing is reported.
        std::vector<int32_t> Q = P;
        Q[0] = 30;
        Harness h(Q);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x95));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index && h.req.indexed.tokens == 0 && h.req.indexed.key == 0);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.bound_index_reported_ == 0);
    }
    {   // An entry naming a slot the runtime does not have (slot 3 of 3) is refused and not reported.
        Harness h(P);
        open_index(h);
        put_entry(h, 3, 8, 0, P, {}, state_of(0x96));
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index && h.req.indexed.tokens == 8 && h.req.indexed.slot == 3);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0 && h.rt.bound_index_reported_ == 0);
    }
    {   // The slot holds fewer tokens than the boundary: its ids cannot certify the boundary, and without a proof it
        // is refused.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0x97));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.cached = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 4);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index && h.req.indexed.tokens == 8);
        CHECK(h.rt.copy_cells_calls == 0 && h.req.mount_calls == 0 && h.rt.bound_index_reported_ == 1);
    }
    {   // Deferred admission in batch slot 2: the first look refuses slot 1's cells (not copyable yet), admit_room()
        // frees them, and the re-select after admission asks the index again and serves the boundary into slot 2.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0xA1);
        put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        h.rt.admit_slot = 2;
        h.rt.admit_max_new = 8;
        h.rt.active_ = 2;
        h.rt.cells_copyable = false;
        h.req.room_admitted_ = false;
        int admit_calls = 0;
        h.req.on_admit = [&] {
            ++admit_calls;
            h.rt.cells_copyable = true;
            return Flow::proceed;
        };
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(admit_calls == 1 && h.rt.bound_index_reported_ == 1);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.rt.copy_cells_calls == 1 && h.req.mount_calls == 1);
        CHECK(h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.bs[2].cells_verified == 8 && h.rt.bs[2].cells_owner_key == Key8);
    }
    {   // Deferred admission in batch slot 2 that fails after the indexed copy into it: the request ends in error,
        // its live state is dropped, and the proof the copy had set on its own slot is cleared.
        Harness h(P);
        open_index(h);
        put_entry(h, 1, 8, 0, P, {}, state_of(0xA2));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        ConvCheckpoint turn;
        turn.ids.assign(P.begin(), P.begin() + 4);
        turn.state_a.assign(64, 4);
        s1.checks = {turn};
        h.rt.admit_slot = 2;
        h.rt.admit_max_new = 8;
        h.rt.active_ = 2;
        h.req.room_admitted_ = false;
        int admit_calls = 0;
        h.req.on_admit = [&] {
            ++admit_calls;
            return Flow::error;
        };
        CHECK(h.req.restore() == Flow::error);
        CHECK(admit_calls == 1 && h.rt.copy_cells_calls == 1 && h.req.mount_calls == 1);
        CHECK(h.req.resume == 0 && h.rt.live.empty());
        CHECK(h.rt.bs[2].cells_verified == 0 && h.rt.bs[2].cells_owner_key == 0);
    }
    {   // A request admitted into batch slot 2 reads there: the boundary is copied from slot 1 into slot 2, the
        // request's own slot is proved to the boundary under the index's key, and slot 1 keeps nothing of the proof.
        Harness h(P);
        open_index(h);
        const auto st = state_of(0xA3);
        put_entry(h, 1, 8, 0, P, {}, st);
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids.assign(P.begin(), P.begin() + 12);
        h.rt.admit_slot = 2;
        h.rt.admit_max_new = 8;
        h.rt.active_ = 2;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.own_slot == 2 && h.req.slot_source == 1);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.req.turn_anchor);
        CHECK(h.rt.copy_cells_calls == 1 && h.rt.last_cells_slot == 1 && h.rt.last_cells_pos == 8);
        CHECK(h.rt.copy_from_calls == 0 && h.req.mount_calls == 1 && h.req.last_mount.state.get() == st.get());
        CHECK(h.rt.live == std::vector<int32_t>(P.begin(), P.begin() + 8));
        CHECK(h.rt.bs[2].cells_verified == 8 && h.rt.bs[2].cells_owner_key == Key8);
        CHECK(h.rt.bs[1].cells_verified == 0 && h.rt.bs[1].cells_owner_key == 0);
    }
    {   // A read admitted into batch slot 2, whose slot the index names and which held a proof of its cells for this
        // very prompt (16 tokens, this prompt's key): binding the slot clears the proof (its ids are the conversation
        // it served before), so the boundary cannot be served in place and the prompt is read from the start.
        Harness h(P);
        open_index(h);
        put_entry(h, 2, 8, 0, P, {}, state_of(0xA4));
        Runtime::BSlot& s2 = h.rt.bs[2];
        s2.ids = diverged(P, 8);
        s2.cells_verified = 16;
        s2.cells_owner_key = Key16;
        h.rt.admit_slot = 2;
        h.rt.admit_max_new = 8;
        h.rt.active_ = 2;
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 0 && !h.req.resumed_index);
        CHECK(h.rt.copy_cells_calls == 0 && h.rt.copy_from_calls == 0 && h.req.mount_calls == 0);
        CHECK(h.rt.bs[2].cells_verified == 0 && h.rt.bs[2].cells_owner_key == 0);
        CHECK(h.req.indexed.tokens == 8 && h.req.indexed.slot == 2 && h.rt.bound_index_reported_ == 1);
    }
    {   // The read plan: an index hit at 8 (stride 8, rows 8) on a prompt with the system root at 22 and more turns
        // after it. The new turn's checkpoint is the prompt's last token (39); the root at 22 is a stop and holds the
        // stride multiples within half a stride of it (24) out, so the stops are those of a resume through the
        // chain's stride checkpoint at 8. The hit carries none of the slot's chain checkpoints.
        const int64_t root_pos = 22;
        const std::vector<int32_t> TP = turn_prompt(40, root_pos, 31);
        Harness h(TP);
        h.opts.turn_token = 11;
        h.opts.prompt_cache_root = 16;
        h.req.stride_rows = kStride;
        open_index(h);
        put_entry(h, 1, 8, 0, TP, {}, state_of(0xB1));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(TP, 8);
        ConvCheckpoint turn;
        turn.ids.assign(TP.begin(), TP.begin() + 4);
        turn.state_a.assign(64, 1);
        s1.checks = {turn};
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 8 && h.req.resumed_index && h.rt.checks.empty());
        CHECK(h.req.read_prompt() == Flow::proceed);
        CHECK(h.req.read_stops == std::vector<int64_t>({16, 22, 32, 39}));
        CHECK(h.req.root_at == root_pos && h.req.turn_at == 39 && h.req.stride_at == std::vector<int64_t>({16, 32}));
    }
    {   // The same prompt resumed at 8 through the chain's own stride checkpoint: the same stops.
        const int64_t root_pos = 22, turn_pos = 31;
        const std::vector<int32_t> TP = turn_prompt(40, root_pos, turn_pos);
        Harness h(TP);
        h.opts.turn_token = 11;
        h.opts.prompt_cache_root = 16;
        TestRequest r(h.rt);
        arm_chain_resume(h, r, TP, ConvCheckpoint::kPeriodic);
        CHECK(r.read_prompt() == Flow::proceed);
        CHECK(r.read_stops == std::vector<int64_t>({16, 22, 32, 39}));
        CHECK(r.root_at == root_pos && r.turn_at == 39 && r.stride_at == std::vector<int64_t>({16, 32}));
    }
    {   // A resume at 8 through a chain checkpoint that is no stride (a turn end) plans differently: no root is
        // found for it, so there is no stop at 22 and every stride multiple (16, 24, 32) stands.
        const int64_t root_pos = 22, turn_pos = 31;
        const std::vector<int32_t> TP = turn_prompt(40, root_pos, turn_pos);
        Harness h(TP);
        h.opts.turn_token = 11;
        h.opts.prompt_cache_root = 16;
        TestRequest r(h.rt);
        arm_chain_resume(h, r, TP, ConvCheckpoint::kTurnEnd);
        CHECK(r.read_prompt() == Flow::proceed);
        CHECK(r.read_stops == std::vector<int64_t>({16, 24, 32, 39}));
        CHECK(r.root_at == -1 && r.turn_at == 39 && r.stride_at == std::vector<int64_t>({16, 24, 32}));
    }
    {   // read_prompt reads resumed_index for that plan: the same index hit with it cleared plans like the non-stride
        // chain resume above, so a restore that stops setting it changes the plan.
        const int64_t root_pos = 22, turn_pos = 31;
        const std::vector<int32_t> TP = turn_prompt(40, root_pos, turn_pos);
        Harness h(TP);
        h.opts.turn_token = 11;
        h.opts.prompt_cache_root = 16;
        h.req.stride_rows = kStride;
        open_index(h);
        put_entry(h, 1, 8, 0, TP, {}, state_of(0xB2));
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.adapter = 0;
        s1.ids = diverged(TP, 8);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resumed_index);
        h.req.resumed_index = false;
        CHECK(h.req.read_prompt() == Flow::proceed);
        CHECK(h.req.read_stops == std::vector<int64_t>({16, 24, 32, 39}));
        CHECK(h.req.root_at == -1 && h.req.turn_at == 39 && h.req.stride_at == std::vector<int64_t>({16, 24, 32}));
    }
    {   // A turn token at the resumed extent, the system root reaching it (prompt_cache_root 8): the chain's stride
        // checkpoint at 8 is retagged the root. With prompt_cache_root 16 the root does not reach it and the
        // checkpoint stays a stride. The new turn's checkpoint is the prompt's last token either way.
        const std::vector<int32_t> TP = turn_prompt(40, 8);
        for (int64_t root_min : {8, 16}) {
            Harness h(TP);
            h.opts.turn_token = 11;
            h.opts.prompt_cache_root = root_min;
            TestRequest r(h.rt);
            arm_chain_resume(h, r, TP, ConvCheckpoint::kPeriodic);
            CHECK(r.read_prompt() == Flow::proceed);
            CHECK(r.read_stops == std::vector<int64_t>({16, 24, 32, 39}));
            CHECK(r.root_at == -1 && r.turn_at == 39 && r.stride_at == std::vector<int64_t>({16, 24, 32}));
            CHECK(h.rt.checks.size() == 1 &&
                  h.rt.checks[0].source == (root_min == 8 ? ConvCheckpoint::kRoot : ConvCheckpoint::kPeriodic));
        }
    }
    {   // A prompt whose last token is the resumed extent (9 tokens, resumed at 8): the new turn's checkpoint is the
        // extent itself, so the chain's stride checkpoint at 8 at the turn end is retagged the turn end. No stride
        // stop is left past the resume, so the read has none.
        std::vector<int32_t> TP(9);
        for (size_t i = 0; i < TP.size(); ++i) TP[i] = int32_t(1 + i % 5);
        Harness h(TP);
        h.opts.turn_token = 11;
        h.opts.prompt_cache_root = 16;
        TestRequest r(h.rt);
        arm_chain_resume(h, r, TP, ConvCheckpoint::kPeriodic);
        CHECK(r.read_prompt() == Flow::proceed);
        CHECK(r.read_stops.empty() && r.stride_at.empty());
        CHECK(r.root_at == -1 && r.turn_at == -1);
        CHECK(h.rt.checks.size() == 1 && h.rt.checks[0].source == ConvCheckpoint::kTurnEnd);
    }

    if (g_fail) return 1;
    std::printf("block_index_restore_test: ok\n");
    return 0;
}
