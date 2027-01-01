// tests/program/preempt_idle_evict_test_harness.inc - fake session/model/harness for preempt_idle_evict_test.cpp.

struct Shared {
    std::vector<std::string> events;
    std::vector<int> parked_slots;
    std::vector<int64_t> preempt_prompt_tokens;
    std::vector<int> preempt_idle_counts;
    int preempt_calls = 0;
    int kv_room_take_calls = 0;
    int kv_back_calls = 0;
    uint64_t total_vram_limit = 0;      // >0: prompt_preempt_wanted fires while live_kv + grow > limit
    uint64_t read_preempt_limit = 0;    // >0: prompt_preempt_wanted(0, tokens) fires while live_kv > limit
    uint64_t ripe_kv_want = 0;          // returned by kv_room_wanted while live_kv > ripe_kv_keep
    uint64_t ripe_kv_keep = 0;
    uint64_t ripe_read_want = 0;        // returned by prompt_room_wanted while live_kv > ripe_read_keep
    uint64_t ripe_read_keep = 0;
    uint64_t refuse_above_kv = 0;       // >0: kv_back refuses while live_kv + grow > limit, and restore_cells a mount that would pass it
    int64_t short_read_threshold = 256; // prompts <= this never trigger preemptive eviction
    std::vector<uint64_t> slot_kv_bytes;
    uint64_t bytes_per_token = 1024;
    bool gives_back = true;             // a refused restore leaves the slot without KV
    bool errs_after_refusal = false;    // the restore after a refused one fails, with nothing backed
    bool refused_once = false;
    bool keep_slot_cells = true;
    bool copies = false;

    uint64_t total_kv() const {
        uint64_t s = 0;
        for (uint64_t b : slot_kv_bytes) s += b;
        return s;
    }
    bool room_for(int slot, uint64_t bytes) const {
        const uint64_t held = slot_kv_bytes[(size_t) slot];
        return refuse_above_kv == 0 || bytes <= held || total_kv() - held + bytes <= refuse_above_kv;
    }
};

struct PreemptSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;
    struct Head { uint64_t hash = 0; int64_t position = 0; } state{};
    std::vector<int32_t> cells;
    bool needs_backing = false;
    bool variable = false;
    int mounts = 0;

    PreemptSession(Shared* s, int b) : sh(s), slot(b) {}

    static uint64_t step(uint64_t h, int32_t tok) { return h * 6364136223846793005ULL + uint32_t(tok) + 1; }

    basalt::model::Result feed(const int32_t* tokens, int n, int64_t pos) {
        if (pos == 0) state = {};
        if (pos != state.position || pos < 0 || (size_t) pos > cells.size())
            return {basalt::model::Status::Error, "bad position"};
        cells.resize((size_t) pos);
        for (int i = 0; i < n; ++i) {
            state.hash = step(state.hash, tokens[i]);
            ++state.position;
            cells.push_back(tokens[i]);
        }
        return {};
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        sh->events.push_back("prefill:" + std::to_string(slot) + ":" + std::to_string(r.n_tokens));
        if (needs_backing && sh->refuse_above_kv && sh->slot_kv_bytes[(size_t) slot] < (uint64_t) (r.pos + r.n_tokens) * sh->bytes_per_token)
            sh->events.push_back("unbacked:" + std::to_string(slot));
        auto res = feed(r.tokens, r.n_tokens, r.pos);
        if (res.ok() && r.progress) r.progress(r.n_tokens);
        return res;
    }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        for (int i = 0; i < r.n_tokens; ++i) {
            auto res = feed(r.tokens + i, 1, r.pos + i);
            if (!res.ok()) return res;
            const int32_t next = (int32_t) (state.hash % 200) + 1;
            if (r.row_tokens) r.row_tokens[i] = next;
            if (r.next_token) *r.next_token = next;
        }
        return {};
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }

    size_t running_bytes() const override { return sizeof(Head) + (variable ? 2 : 0); }
    size_t fixed_running_bytes() const override { return needs_backing ? running_bytes() : 0; }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& out) override {
        if (save && pos != state.position) return {basalt::model::Status::Error, "bad checkpoint pos"};
        if (!save && needs_backing && sh->slot_kv_bytes[slot] < (uint64_t) pos * sh->bytes_per_token)
            return {basalt::model::Status::Error, "slot not backed through position"};
        out = {};
        out.head.resize(sizeof(Head) + (variable && pos > 30000 ? 1 : 0));
        if (save) std::memcpy(out.head.data(), &state, sizeof state);
        return {};
    }
    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override {
        std::memcpy(&state, head, sizeof state);
        if (state.position != pos) return {basalt::model::Status::Error, "bad restored pos"};
        return {};
    }
    size_t cells_bytes(int64_t positions) const override {
        return sh->keep_slot_cells ? (size_t) positions * sizeof(int32_t) + sizeof(basalt::core::ConversationKv) : 0;
    }
    bool copies_cells() const override { return sh->copies; }
    bool can_copy_cells_from(const ModelSession&, int64_t) const override { return false; }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        kv.clear();
        kv.resize(1);
        kv[0].cells = positions;
        kv[0].heads = 1;
        kv[0].head_dim = 2;
        kv[0].page_size = 1;
        kv[0].k.resize_for_overwrite((size_t) positions * sizeof(int32_t));
        const size_t nbytes = (size_t) positions * sizeof(int32_t);
        if ((size_t) positions <= cells.size() && nbytes > 0) {
            kv[0].k.visit(0, nbytes, [&](uint8_t* out, size_t n, size_t off) {
                std::memcpy(out, reinterpret_cast<const uint8_t*>(cells.data()) + off, n);
                return true;
            });
        }
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        if (sh->errs_after_refusal && sh->refused_once) return {basalt::model::Status::Error, "not mounted"};
        if (!sh->room_for(slot, (uint64_t) positions * sh->bytes_per_token)) {
            sh->refused_once = true;
            sh->events.push_back("refused:" + std::to_string(slot));
            if (sh->gives_back) sh->slot_kv_bytes[(size_t) slot] = 0;   // as a model that unmaps a shared prefix first
            return {basalt::model::Status::Refused, "no room"};
        }
        ++mounts;
        if (needs_backing) sh->slot_kv_bytes[slot] = (uint64_t) positions * sh->bytes_per_token;
        if (kv.size() != 1 || kv[0].cells < positions) return {basalt::model::Status::Error, "bad kv"};
        cells.resize((size_t) positions);
        if (positions > 0 && !kv[0].k.read(cells.data(), 0, cells.size() * sizeof(int32_t)))
            return {basalt::model::Status::Error, "short kv"};
        return {};
    }
    std::vector<CardKv> kv_by_card() const override {
        if ((size_t) slot >= sh->slot_kv_bytes.size() || sh->slot_kv_bytes[(size_t) slot] == 0) return {};
        return {{0, sh->slot_kv_bytes[(size_t) slot]}};
    }
    basalt::model::Result kv_back(int64_t positions) override {
        ++sh->kv_back_calls;
        sh->events.push_back("kv_back:" + std::to_string(slot) + ":" + std::to_string(positions));
        const uint64_t need = (uint64_t) positions * sh->bytes_per_token;
        const uint64_t cur = (size_t) slot < sh->slot_kv_bytes.size() ? sh->slot_kv_bytes[(size_t) slot] : 0;
        const uint64_t grow = need > cur ? need - cur : 0;
        if (sh->refuse_above_kv > 0 && sh->total_kv() + grow > sh->refuse_above_kv)
            return {basalt::model::Status::Refused, "pool short"};
        if ((size_t) slot < sh->slot_kv_bytes.size())
            sh->slot_kv_bytes[(size_t) slot] = std::max(cur, need);
        return {};
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0 && (size_t) slot < sh->slot_kv_bytes.size() && sh->slot_kv_bytes[(size_t) slot] > 0) {
            sh->parked_slots.push_back(slot);
            sh->events.push_back("park:" + std::to_string(slot));
            sh->slot_kv_bytes[(size_t) slot] = 0;
        }
    }
    uint64_t kv_room_wanted(int64_t) override {
        return sh->ripe_kv_want > 0 && sh->total_kv() > sh->ripe_kv_keep ? sh->ripe_kv_want : 0;
    }
    uint64_t prompt_room_wanted(int64_t) override {
        return sh->ripe_read_want > 0 && sh->total_kv() > sh->ripe_read_keep ? sh->ripe_read_want : 0;
    }
    uint64_t prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                   const ModelSession* const* idle, int n_idle) override {
        ++sh->preempt_calls;
        sh->preempt_prompt_tokens.push_back(prompt_tokens);
        sh->preempt_idle_counts.push_back(n_idle);
        if (prompt_tokens <= sh->short_read_threshold) return 0;
        uint64_t idle_kv = 0;
        for (int i = 0; i < n_idle; ++i) {
            const auto* s = dynamic_cast<const PreemptSession*>(idle[i]);
            if (s && (size_t) s->slot < sh->slot_kv_bytes.size()) idle_kv += sh->slot_kv_bytes[(size_t) s->slot];
        }
        if (idle_kv == 0) return 0;
        if (positions == 0) {
            if (sh->read_preempt_limit > 0 && sh->total_kv() > sh->read_preempt_limit)
                return sh->total_kv() - sh->read_preempt_limit;
            return 0;
        }
        const uint64_t need_slot = (uint64_t) positions * sh->bytes_per_token;
        const uint64_t cur_slot = (size_t) slot < sh->slot_kv_bytes.size() ? sh->slot_kv_bytes[(size_t) slot] : 0;
        const uint64_t grow = need_slot > cur_slot ? need_slot - cur_slot : 0;
        if (sh->total_vram_limit > 0 && sh->total_kv() + grow > sh->total_vram_limit)
            return sh->total_kv() + grow - sh->total_vram_limit;
        return 0;
    }
    void kv_room_take() override {
        ++sh->kv_room_take_calls;
        sh->events.push_back("room_take:" + std::to_string(slot));
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() { d.arch = "test"; d.n_vocab = 256; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();
    std::vector<PreemptSession*> sessions;

    explicit Harness(int slots, size_t ram_budget = 64ull << 20, int64_t min_tokens = 1, size_t ram_slots = 8) {
        opts.batch = slots;
        opts.max_context = 524288;
        opts.prompt_cache = 6;
        opts.grammar = false;
        opts.suffix_draft = 0;
        opts.conversation_cache_mib = (int64_t) (ram_budget >> 20);
        opts.conversation_cache_slots = (int) ram_slots;
        opts.conversation_cache_min_tokens = min_tokens;
        opts.conversation_cache_min_free_mib = 0;
        opts.conversation_cache_prefault_mib = 0;
        opts.conversation_idle_seconds = 0;
        opts.eos_ids.clear();
        opts.turn_token = -1;
        sh->slot_kv_bytes.assign((size_t) slots, 0);
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b) {
            auto s = std::make_unique<PreemptSession>(sh.get(), b);
            sessions.push_back(s.get());
            started.sessions.push_back(std::move(s));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
        rt->slot_sampling.resize((size_t) slots);
        rt->conversations.emplace(ram_budget, ram_slots);
        rt->check_pool = 64;
        rt->check_bytes = sizeof(PreemptSession::Head);
        rt->policy.emplace(1);
        rt->bpolicy.emplace(1);
        rt->busy_s = 100.0;
    }

    void make_idle(int b, double idle_busy, uint64_t kv_bytes, size_t n_tok = 64) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids.resize(n_tok);
        for (size_t i = 0; i < n_tok; ++i) sl.ids[i] = (int32_t) ((b * 17 + i) % 200) + 1;
        sl.idle_busy = idle_busy;
        sl.idle_decode_busy = rt->decode_busy_s;
        sl.idle_wall = Clock::now();
        sessions[(size_t) b]->cells = sl.ids;
        sessions[(size_t) b]->state = {12345ULL + (uint64_t) b, (int64_t) n_tok};
        sh->slot_kv_bytes[(size_t) b] = kv_bytes;
    }
};

