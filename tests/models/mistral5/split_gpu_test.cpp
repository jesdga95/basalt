// tests/models/mistral5/split_gpu_test.cpp - gpu-mode split on a tiny Mistral 5 pack: the cards divide the blocks, each
// holding its own weights, KV cells, DeltaProduct state and expert tier.  One-card output is the reference: the prompt's
// canonical running state, greedy picks and logits through windows of 1 to 4 rows (with the MTP block on and off), the
// drafter's picks and probabilities, a running-state checkpoint saved and restored, two sessions in one batch window,
// --diag-gpu-same, a three-card split when three sm_120 devices are present, a three-card peer prompt of 352 rows
// (past the 320-row chunk threshold, so it reads as prompt chunks) when three sm_120 devices are present,
// and a picture through the vision tower.
// Needs the pack (argument or BASALT_MISTRAL5_PACK), or generates it with tools/convert/mistral5_tiny_pack.py, and two
// sm_120 GPUs; exits 77 without them.

#include "split_gpu_test_support.hpp"

namespace {

enum class BaselineCase { kDecode, kSpecVerify, kBatch, kChunkedPrompt };

const char* baseline_name(BaselineCase c) {
    switch (c) {
        case BaselineCase::kDecode: return "decode";
        case BaselineCase::kSpecVerify: return "speculative_verify";
        case BaselineCase::kBatch: return "two_slot_batch";
        case BaselineCase::kChunkedPrompt: return "chunked_prompt_352";
    }
    return "unknown";
}

struct BaselineOut {
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
    std::vector<uint64_t> states;
    bool split_same = false;
};

void baseline_prefill(model::ModelSession& s, const std::vector<int32_t>& prompt) {
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = (int) prompt.size() - 1;
    p.total_tokens = p.n_tokens;
    if (const model::Result e = s.prefill_chunk(p); !e.ok()) die("baseline prefill", e.message);
}

uint64_t baseline_state_hash(model::ModelSession& s, int64_t pos) {
    const std::vector<uint8_t> state = canonical_state(s, pos);
    return fnv(state.data(), state.size());
}

BaselineOut baseline_case(const model::ModelAdapter& a, const std::string& pack, const Setup& su,
                          const std::vector<int>& devs, BaselineCase which) {
    cudaSetDevice(devs[0]);
    model::Started started = start_model(a, pack, su, devs, false);
    if ((int) started.sessions.size() < su.slots) die("baseline start", "fewer sessions than asked");
    for (auto& s : started.sessions)
        if (const model::Result e = s->prepare(); !e.ok()) die("baseline prepare", e.message);

    BaselineOut out;
    if (const auto* mm = dynamic_cast<const models::mistral5::Mistral5Model*>(started.model.get()))
        out.split_same = mm->split_same();
    const int V = (int) started.model->desc().n_vocab;
    const int prompt_n = which == BaselineCase::kChunkedPrompt ? 352 : 32;
    std::vector<std::vector<int32_t>> prompts;
    for (size_t slot = 0; slot < started.sessions.size(); ++slot)
        prompts.push_back(make_prompt(prompt_n, 12345u + (uint32_t) slot * 0x9e3779b9u));
    for (size_t slot = 0; slot < started.sessions.size(); ++slot)
        baseline_prefill(*started.sessions[slot], prompts[slot]);
    const std::vector<int32_t>& prompt = prompts[0];
    int64_t pos = (int64_t) prompt.size() - 1;
    if (which == BaselineCase::kChunkedPrompt) {
        const auto* mm = dynamic_cast<const models::mistral5::Mistral5Model*>(started.model.get());
        bool chunked = mm && mm->prompt_count() == su.cards;
        for (int c = 0; mm && c < mm->prompt_count(); ++c)
            chunked = chunked && mm->prompt(c).began() && mm->prompt(c).chunk_rows() > models::mistral5::kRows;
        check(chunked, "baseline 352-row prompt uses prompt chunks on every split card");
    }

    if (which == BaselineCase::kChunkedPrompt) {
        // Save the state at the chunked-prompt boundary before the following decode.
        out.states.push_back(baseline_state_hash(*started.sessions[0], pos));
        int32_t tok = prompt.back();
        window(*started.sessions[0], &tok, 1, pos++, V, out.picks, out.logits);
        out.states.push_back(baseline_state_hash(*started.sessions[0], pos));
        return out;
    }

    if (which == BaselineCase::kBatch) {
        std::vector<int32_t> t0 = make_prompt(4, 777), t1 = make_prompt(4, 778);
        const Saved before0 = save_state(*started.sessions[0], pos);
        const Saved before1 = save_state(*started.sessions[1], pos);
        std::vector<int32_t> rows0(t0.size(), -1), rows1(t1.size(), -1);
        std::vector<float> l0((size_t) V, 0.f), l1((size_t) V, 0.f);
        model::DecodeRequest r[2];
        r[0].tokens = t0.data();
        r[0].n_tokens = (int) t0.size();
        r[0].pos = pos;
        r[0].row_tokens = rows0.data();
        r[0].logits = l0.data();
        r[1].tokens = t1.data();
        r[1].n_tokens = (int) t1.size();
        r[1].pos = pos;
        r[1].row_tokens = rows1.data();
        r[1].logits = l1.data();
        model::ModelSession* peers[2] = {started.sessions[0].get(), started.sessions[1].get()};
        if (const model::Result e = started.sessions[0]->decode_batch(peers, r, 2); !e.ok())
            die("baseline batch", e.message);
        out.picks.insert(out.picks.end(), rows0.begin(), rows0.end());
        out.picks.insert(out.picks.end(), rows1.begin(), rows1.end());
        out.logits.push_back(fnv(l0.data(), (size_t) V * sizeof(float)));
        out.logits.push_back(fnv(l1.data(), (size_t) V * sizeof(float)));
        out.states.push_back(baseline_state_hash(*started.sessions[0], pos + 4));
        out.states.push_back(baseline_state_hash(*started.sessions[1], pos + 4));
        const auto validate_slot = [&](int slot, model::ModelSession& s, const Saved& before,
                                       const model::DecodeRequest& request,
                                       const std::vector<int32_t>& expected_rows, uint64_t expected_logits) {
            restore_state(s, pos, before);
            std::vector<int32_t> ref_rows(request.n_tokens, -1);
            std::vector<float> ref_logits((size_t) V, 0.f);
            model::DecodeRequest ref = request;
            ref.row_tokens = ref_rows.data();
            ref.logits = ref_logits.data();
            if (const model::Result e = s.decode_window(ref); !e.ok())
                die("baseline batch reference", e.message);
            const std::string tag = "baseline batch slot " + std::to_string(slot);
            check(ref_rows == expected_rows, tag + " picks match independent decode");
            check(fnv(ref_logits.data(), (size_t) V * sizeof(float)) == expected_logits,
                  tag + " logits hash matches independent decode");
            check(baseline_state_hash(s, pos + request.n_tokens) == out.states[(size_t) slot],
                  tag + " running-state hash matches independent decode");
        };
        validate_slot(0, *started.sessions[0], before0, r[0], rows0, out.logits[0]);
        validate_slot(1, *started.sessions[1], before1, r[1], rows1, out.logits[1]);
        return out;
    }

    model::ModelSession& s = *started.sessions[0];
    if (which == BaselineCase::kDecode) {
        int32_t tok = prompt.back();
        for (int i = 0; i < 3; ++i) tok = window(s, &tok, 1, pos++, V, out.picks, out.logits);
        out.states.push_back(baseline_state_hash(s, pos));
        return out;
    }

    // Draft after the prompt anchor, then verify the anchor and all draft rows in one window.
    std::vector<int32_t> drafts;
    std::vector<uint32_t> conf;
    capture_drafts(s, prompt.back(), pos, drafts, conf);
    std::vector<int32_t> tokens = {prompt.back()};
    tokens.insert(tokens.end(), drafts.begin(), drafts.end());
    const int T = (int) tokens.size();
    std::vector<int32_t> rows((size_t) T, -1);
    std::vector<float> lg((size_t) V, 0.f);
    model::DecodeRequest r;
    r.tokens = tokens.data();
    r.n_tokens = T;
    r.pos = pos;
    r.row_tokens = rows.data();
    r.logits = lg.data();
    if (const model::Result e = s.decode_window(r); !e.ok()) die("baseline speculative verify", e.message);
    out.picks.insert(out.picks.end(), rows.begin(), rows.end());
    out.logits.push_back(fnv(lg.data(), (size_t) V * sizeof(float)));
    int keep = T;
    for (int i = 0; i + 1 < T; ++i) {
        if (rows[i] != tokens[i + 1]) {
            keep = i + 1;
            break;
        }
    }
    pos += keep;
    out.states.push_back(baseline_state_hash(s, pos));
    return out;
}

void compare_baseline(const BaselineOut& ref, const BaselineOut& got, const std::string& tag) {
    check(ref.picks == got.picks, "baseline greedy picks match (" + tag + ")");
    check(ref.logits == got.logits, "baseline logits hashes match (" + tag + ")");
    check(ref.states == got.states, "baseline running-state hashes match (" + tag + ")");
}

void write_baseline_dump(const std::string& path, const std::vector<BaselineOut>& cases) {
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) die("greedy-dump", "cannot create parent directory for " + path + ": " + ec.message());
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("greedy-dump", "cannot open " + path);
    for (size_t i = 0; i < cases.size(); ++i) {
        const BaselineOut& out = cases[i];
        std::fprintf(f, "case %s\n", baseline_name(static_cast<BaselineCase>(i)));
        std::fprintf(f, "picks:");
        for (int32_t pick : out.picks) std::fprintf(f, " %d", pick);
        std::fprintf(f, "\nlogits_hashes:");
        for (uint64_t h : out.logits) std::fprintf(f, " %016llx", (unsigned long long) h);
        std::fprintf(f, "\nrunning_state_hashes:");
        for (uint64_t h : out.states) std::fprintf(f, " %016llx", (unsigned long long) h);
        std::fprintf(f, "\n");
    }
    if (std::fclose(f) != 0) die("greedy-dump", "cannot close " + path);
    if (!file_nonempty(path)) die("greedy-dump", "empty dump");
}

// One greedy 4-row window after a 32-token prompt, then the exact-logit fallback: copy_logits for every head row
// and row_logprobs over all of them. A greedy window with no r.logits request takes the mx_vhead path (vhead_safe),
// so the fallback is what makes the returned logits exact.
struct VheadOut {
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
    std::vector<uint64_t> logprobs;
    bool vproxy = false;
    bool planned = false;
};

VheadOut vhead_window_run(const model::ModelAdapter& a, const std::string& pack, const Setup& su,
                          const std::vector<int>& devs) {
    model::Started started = start_model(a, pack, su, devs, false);
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) die("vhead prepare", e.message);
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(32);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = (int) prompt.size() - 1;
    p.total_tokens = p.n_tokens;
    if (const model::Result e = s.prefill_chunk(p); !e.ok()) die("vhead prefill", e.message);
    VheadOut out;
    if (const auto* mm = dynamic_cast<const models::mistral5::Mistral5Model*>(started.model.get())) {
        out.vproxy = mm->vproxy() != nullptr;
        out.planned = !mm->split_optional_plan().cards.empty() && mm->split_optional_plan().cards[0].vhead_proxy > 0;
    }
    const std::vector<int32_t> tokens = make_prompt(4, 4242);
    std::vector<int32_t> rows(4, -1);
    model::DecodeRequest r;
    r.tokens = tokens.data();
    r.n_tokens = (int) tokens.size();
    r.pos = (int64_t) prompt.size() - 1;
    r.row_tokens = rows.data();
    if (const model::Result e = s.decode_window(r); !e.ok()) die("vhead decode", e.message);
    out.picks = rows;
    for (int row = 0; row < 4; ++row) {
        std::vector<float> lg((size_t) V, 0.f);
        if (const model::Result e = s.copy_logits(row, lg.data()); !e.ok()) die("vhead copy_logits", e.message);
        out.logits.push_back(fnv(lg.data(), (size_t) V * sizeof(float)));
    }
    std::vector<float> lp((size_t) 4 * basalt::kernels::kLogprobStride, 0.f);
    if (const model::Result e = s.row_logprobs(0, 4, rows.data(), 4, lp.data()); !e.ok())
        die("vhead row_logprobs", e.message);
    out.logprobs.push_back(fnv(lp.data(), lp.size() * sizeof(float)));
    return out;
}

void test_split_vhead_gpu_exact_logits(const model::ModelAdapter& a, const std::string& pack,
                                       const std::vector<int>& devs) {
    Setup ref_su;
    ref_su.mtp = false;
    ref_su.slots = 1;
    ref_su.prompt = 32;
    const VheadOut ref = vhead_window_run(a, pack, ref_su, devs);
    Setup su = ref_su;
    su.cards = 2;
    su.cut = 2;
    const VheadOut got = vhead_window_run(a, pack, su, devs);
    check(got.vproxy && got.planned,
          "split admits and allocates the vhead proxy on card 0 (planned and packed)");
    check(got.picks == ref.picks, "split vhead window picks match the one-card reference");
    check(got.logits == ref.logits,
          "split exact-logit fallback (copy_logits) is bitwise the mx8 reference for every head row");
    check(got.logprobs == ref.logprobs,
          "split exact-logit fallback (row_logprobs) is bitwise the one-card reference");
}

void test_split_baseline_matrix(const model::ModelAdapter& a, const std::string& pack,
                                const std::vector<int>& devs, const std::string& dump) {
    const BaselineCase cases[] = {BaselineCase::kDecode, BaselineCase::kSpecVerify,
                                  BaselineCase::kBatch, BaselineCase::kChunkedPrompt};
    std::vector<BaselineOut> dumped;
    for (BaselineCase c : cases) {
        Setup su;
        su.cards = 2;
        su.cut = 2;
        su.slots = c == BaselineCase::kBatch ? 2 : 1;
        su.mtp = c == BaselineCase::kSpecVerify;
        su.prompt = c == BaselineCase::kChunkedPrompt ? 352 : 32;
        const BaselineOut split = baseline_case(a, pack, su, devs, c);
        const BaselineOut split_repeat = baseline_case(a, pack, su, devs, c);
        Setup same = su;
        same.same = true;
        const BaselineOut serial = baseline_case(a, pack, same, devs, c);
        check(!split.split_same && !split_repeat.split_same && serial.split_same,
              "baseline split and --diag-gpu-same serial modes are distinct (" + std::string(baseline_name(c)) + ")");
        check(!split.picks.empty() && !split.logits.empty() && !split.states.empty(),
              "baseline case produced picks, logits and running-state hashes (" + std::string(baseline_name(c)) + ")");
        compare_baseline(split, split_repeat, std::string(baseline_name(c)) + " repeated split");
        compare_baseline(split, serial, std::string(baseline_name(c)) + " diag-gpu-same");
        dumped.push_back(split);
    }
    if (!dump.empty()) write_baseline_dump(dump, dumped);
}

// One adapted split window on a fresh start: the first decode window stages slot 0 on every card,
// so the third plane of each card's pinned staging must hold the adapter index (0 for the single adapter).
void check_split_first_window_plane(const model::ModelAdapter& a, const std::string& pack, const std::vector<int>& devs) {
    Setup su;
    su.cards = 2;
    su.cut = 2;
    su.slots = 1;
    su.prompt = 32;
    model::Started started = start_model(a, pack, su, devs, true);
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    s->set_adapter(adapter_id_of(*s));
    if (const model::Result e = s->prepare(); !e.ok()) die("plane prepare", e.message);
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(su.prompt);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = su.prompt - 1;
    p.total_tokens = p.n_tokens;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) die("plane prefill", e.message);
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
    int32_t tok = prompt.back();
    (void) window(*s, &tok, 1, su.prompt - 1, V, picks, logits);
    const auto* mm = dynamic_cast<const models::mistral5::Mistral5Model*>(started.model.get());
    check(mm != nullptr && mm->split_shared() != nullptr, "the split model exposes its shared staging");
    if (!mm || !mm->split_shared()) return;
    const models::mistral5::SplitShared* sp = mm->split_shared();
    bool plane_ok = (int) sp->cards.size() == 2;
    for (const auto& card : sp->cards) {
        cudaSetDevice(card.dev);
        if (card.stream && cudaStreamSynchronize(card.stream) != cudaSuccess) plane_ok = false;
        plane_ok = plane_ok && card.io_h != nullptr && card.stage_n >= 1 && card.io_h[2 * (size_t) card.work.R] == 0;
    }
    check(plane_ok, "an adapted split window stages the adapter index in slot 0's third plane on every card");
}

// Adapted windows, then a checkpoint restore and set_adapter(0): the next window must match an
// always-base session's window at the same restored position.
void check_adapted_to_base_reset(const model::ModelAdapter& a, const std::string& pack, const std::vector<int>& devs) {
    Setup su;
    su.cards = 2;
    su.cut = 2;
    su.slots = 1;
    su.prompt = 32;
    model::Started started = start_model(a, pack, su, devs, true);
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    const uint64_t aid = adapter_id_of(*s);
    s->set_adapter(0);
    if (const model::Result e = s->prepare(); !e.ok()) die("reset prepare", e.message);
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(su.prompt);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = su.prompt - 1;
    p.total_tokens = p.n_tokens;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) die("reset prefill", e.message);
    const std::vector<int32_t> tokens = make_prompt(4);
    const int64_t pos = su.prompt - 1;
    const Saved mid = save_state(*s, pos);
    const auto from_mid = [&](uint64_t adapter, std::vector<int32_t>& picks, std::vector<uint64_t>& logits) {
        restore_state(*s, pos, mid);
        s->set_adapter(adapter);
        (void) window(*s, tokens.data(), (int) tokens.size(), pos, V, picks, logits);
    };
    std::vector<int32_t> base_picks, adapted_picks, reset_picks;
    std::vector<uint64_t> base_logits, adapted_logits, reset_logits;
    from_mid(0, base_picks, base_logits);
    from_mid(aid, adapted_picks, adapted_logits);
    from_mid(0, reset_picks, reset_logits);
    check(adapted_picks != base_picks || adapted_logits != base_logits,
          "adapted window differs from the base window from one checkpoint");
    check(reset_picks == base_picks && reset_logits == base_logits,
          "set_adapter(0) restores the base window from the same checkpoint");
}

// Mixed batch (base leader, adapted peer) against independent one-card decode_window references,
// plus the device third plane each card stages: base rows -1, adapted rows the adapter's bank index.
void check_mixed_batch_oracle(const model::ModelAdapter& a, const std::string& pack, const std::vector<int>& devs) {
    constexpr int T = 4;
    const std::vector<int32_t> prompt = make_prompt(32);
    const std::vector<int32_t> tokens = make_prompt(T);
    const int64_t pos = (int64_t) prompt.size() - 1;
    const auto prefill = [&](model::ModelSession& s, std::string& err) {
        model::PrefillRequest p;
        p.tokens = prompt.data();
        p.n_tokens = (int) prompt.size() - 1;
        p.total_tokens = p.n_tokens;
        const model::Result e = s.prefill_chunk(p);
        if (!e.ok()) err = e.message;
        return e.ok();
    };
    struct Ref {
        uint64_t rows = 0;
        uint64_t logits = 0;
    };
    Ref base_ref, adapted_ref;
    {
        Setup refsu;
        refsu.cards = 1;
        refsu.slots = 2;
        refsu.prompt = (int) prompt.size();
        model::Started started = start_model(a, pack, refsu, devs, true);
        std::unique_ptr<model::ModelSession>& s0 = started.sessions[0];
        std::unique_ptr<model::ModelSession>& s1 = started.sessions[1];
        const uint64_t aid = adapter_id_of(*s1);
        s1->set_adapter(aid);
        if (const model::Result e = s0->prepare(); !e.ok()) die("mixed ref prepare", e.message);
        if (const model::Result e = s1->prepare(); !e.ok()) die("mixed ref prepare", e.message);
        std::string err;
        if (!prefill(*s0, err)) die("mixed ref prefill", err);
        if (!prefill(*s1, err)) die("mixed ref prefill", err);
        const int V = (int) started.model->desc().n_vocab;
        const auto reference = [&](model::ModelSession& s) {
            std::vector<int32_t> rows((size_t) T, -1);
            std::vector<float> lg((size_t) V, 0.f);
            model::DecodeRequest r;
            r.tokens = tokens.data();
            r.n_tokens = T;
            r.pos = pos;
            r.row_tokens = rows.data();
            r.logits = lg.data();
            if (const model::Result e = s.decode_window(r); !e.ok()) die("mixed ref decode", e.message);
            return Ref{fnv(rows.data(), rows.size() * sizeof(int32_t)), fnv(lg.data(), (size_t) V * sizeof(float))};
        };
        base_ref = reference(*s0);
        adapted_ref = reference(*s1);
    }
    Setup su;
    su.cards = 2;
    su.cut = 2;
    su.slots = 2;
    su.prompt = (int) prompt.size();
    su.adapter_mode = 2;
    model::Started started = start_model(a, pack, su, devs, true);
    std::unique_ptr<model::ModelSession>& s0 = started.sessions[0];
    std::unique_ptr<model::ModelSession>& s1 = started.sessions[1];
    const uint64_t aid = adapter_id_of(*s1);
    s0->set_adapter(0);
    s1->set_adapter(aid);
    if (const model::Result e = s0->prepare(); !e.ok()) die("mixed prepare", e.message);
    if (const model::Result e = s1->prepare(); !e.ok()) die("mixed prepare", e.message);
    std::string err;
    if (!prefill(*s0, err)) die("mixed prefill", err);
    if (!prefill(*s1, err)) die("mixed prefill", err);
    const int V = (int) started.model->desc().n_vocab;
    const auto* mm = dynamic_cast<const models::mistral5::Mistral5Model*>(started.model.get());
    check(mm != nullptr && mm->adapters() != nullptr, "the mixed batch model exposes its adapter bank");
    if (!mm || !mm->adapters()) return;
    const int adapted_idx = mm->adapters()->by_id(aid);
    models::mistral5::BatchScratch& bs = mm->batch();
    struct Stage {
        int slot = 0;
        int device = 0;
    };
    std::vector<Stage> stages;
    for (models::mistral5::BatchCard& bc : bs.cards) {
        const int slot = (int) (bc.stage_n % (uint64_t) models::mistral5::kStage);
        if (cudaSetDevice(bc.device) != cudaSuccess) die("mixed plane", "cudaSetDevice failed");
        if (cudaDeviceSynchronize() != cudaSuccess) die("mixed plane", "cudaDeviceSynchronize failed");
        std::vector<int32_t> poison((size_t) bc.w.R, adapter::Bank::kUnknown);
        if (cudaMemcpy(bc.w.io + 2 * (size_t) bc.w.R, poison.data(), poison.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess)
            die("mixed plane", "cannot poison the third plane");
        stages.push_back({slot, bc.device});
    }
    if (cudaSetDevice(devs[0]) != cudaSuccess) die("mixed plane", "cudaSetDevice failed");
    std::vector<int32_t> rows0((size_t) T, -1), rows1((size_t) T, -1);
    std::vector<float> l0((size_t) V, 0.f), l1((size_t) V, 0.f);
    model::DecodeRequest r[2];
    for (int i = 0; i < 2; ++i) {
        r[i].tokens = tokens.data();
        r[i].n_tokens = T;
        r[i].pos = pos;
    }
    r[0].row_tokens = rows0.data();
    r[0].logits = l0.data();
    r[1].row_tokens = rows1.data();
    r[1].logits = l1.data();
    model::ModelSession* peers[2] = {s0.get(), s1.get()};
    if (const model::Result e = s0->decode_batch(peers, r, 2); !e.ok()) die("mixed decode_batch", e.message);
    check(fnv(rows0.data(), rows0.size() * sizeof(int32_t)) == base_ref.rows &&
          fnv(l0.data(), (size_t) V * sizeof(float)) == base_ref.logits,
          "mixed batch base segment matches its independent one-card reference");
    check(fnv(rows1.data(), rows1.size() * sizeof(int32_t)) == adapted_ref.rows &&
          fnv(l1.data(), (size_t) V * sizeof(float)) == adapted_ref.logits,
          "mixed batch adapted peer matches its independent one-card reference");
    bool base_plane_ok = (int) bs.cards.size() == su.cards;
    bool adapted_plane_ok = base_plane_ok;
    for (size_t c = 0; c < bs.cards.size(); ++c) {
        models::mistral5::BatchCard& bc = bs.cards[c];
        if (cudaSetDevice(stages[c].device) != cudaSuccess ||
            cudaEventSynchronize(bc.stage_ev[stages[c].slot]) != cudaSuccess) {
            base_plane_ok = adapted_plane_ok = false;
            continue;
        }
        std::vector<int32_t> io((size_t) 3 * (size_t) bc.w.R, 0);
        if (cudaMemcpy(io.data(), bc.w.io, io.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            base_plane_ok = adapted_plane_ok = false;
            continue;
        }
        const int32_t* plane = io.data() + 2 * (size_t) bc.w.R;
        for (int t = 0; t < T; ++t) {
            if (plane[t] != adapter::Bank::kBase) base_plane_ok = false;
            if (plane[T + t] != adapted_idx) adapted_plane_ok = false;
        }
    }
    check(base_plane_ok,
          "mixed batch base segment stages -1 in the device third plane on every card");
    check(adapted_plane_ok,
          "mixed batch adapted peer stages its own adapter index in the device third plane on every card");
}
std::vector<uint8_t> make_bmp(int w, int h) {
    const size_t row = ((size_t) w * 3 + 3) & ~(size_t) 3;
    const size_t bytes = 54 + row * (size_t) h;
    std::vector<uint8_t> b(bytes, 0);
    auto put16 = [&](size_t at, uint16_t v) { b[at] = (uint8_t) v; b[at + 1] = (uint8_t) (v >> 8); };
    auto put32 = [&](size_t at, uint32_t v) {
        for (int i = 0; i < 4; ++i) b[at + (size_t) i] = (uint8_t) (v >> (8 * i));
    };
    b[0] = 'B';
    b[1] = 'M';
    put32(2, (uint32_t) bytes);
    put32(10, 54);
    put32(14, 40);
    put32(18, (uint32_t) w);
    put32(22, (uint32_t) h);
    put16(26, 1);
    put16(28, 24);
    put32(34, (uint32_t) (row * (size_t) h));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = b.data() + 54 + (size_t) y * row + (size_t) x * 3;
            p[0] = (uint8_t) ((x * 7 + y * 3) % 256);
            p[1] = (uint8_t) ((x * x + 5 * y) % 256);
            p[2] = (uint8_t) (((x ^ y) * 11) % 256);
        }
    return b;
}

struct VisionOut {
    int rows = 0;
    uint64_t rows_hash = 0;
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
};

VisionOut vision_run(const model::ModelAdapter& a, const std::string& pack, const Setup& su, const std::vector<int>& devs) {
    cudaSetDevice(devs[0]);
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    req.draft = su.mtp;
    req.spec = su.mtp ? 4 : 0;
    req.vision = true;
    if (su.cards > 1) req.gpus = cards_of(su, devs, program::GpuMode::Split);
    model::Started started;
    if (const model::Result e = a.start(req, started); !e.ok()) die("vision start", e.message);
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (const model::Result e = s->prepare(); !e.ok()) die("vision prepare", e.message);
    const int V = (int) started.model->desc().n_vocab;
    std::vector<int32_t> text(8);
    for (size_t i = 0; i < text.size(); ++i) text[i] = 1000 + (int32_t) ((i * 37) % 256);
    model::PrefillRequest p;
    p.tokens = text.data();
    p.n_tokens = (int) text.size();
    p.total_tokens = p.n_tokens;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) die("vision prefill", e.message);
    const std::vector<uint8_t> bmp = make_bmp(28, 28);
    std::vector<float> rows;
    int n_rows = 0;
    model::ImageGrid grid;
    if (const model::Result e = s->encode_image(bmp.data(), bmp.size(), rows, n_rows, grid); !e.ok())
        die("encode_image", e.message);
    if (const model::Result e = s->prefill_embeddings(rows.data(), n_rows, p.n_tokens, grid); !e.ok())
        die("prefill_embeddings", e.message);
    s->images_done();
    VisionOut o;
    o.rows = n_rows;
    o.rows_hash = fnv(rows.data(), rows.size() * sizeof(float));
    int32_t tok = 1000;
    for (int i = 0; i < 4; ++i) tok = window(*s, &tok, 1, p.n_tokens + n_rows + i, V, o.picks, o.logits);
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    std::string greedy_dump;
    const bool same_only = argc == 2 && std::string(argv[1]) == "--same-device";
    const std::string pack = resolve_pack(same_only ? 1 : argc, argv, &greedy_dump);
    const std::vector<int> devs = sm120_devices();
    if (same_only) {
        if (pack.empty() || devs.empty()) return 77;
        const auto adapter = models::mistral5::make_adapter();
        const std::vector<int> pair = {devs.front(), devs.front()};
        for (bool mtp : {false, true}) {
            Setup su;
            su.mtp = mtp;
            const Out reference = run(*adapter, pack, su, devs);
            su.cards = 2;
            su.same = true;
            for (int cut : {1, 2}) {
                su.cut = cut;
                compare(reference, run(*adapter, pack, su, pair), "same-device split");
            }
        }
        return failures ? 1 : 0;
    }
    if (pack.empty() || devs.size() < 2) {
        std::printf("skip: no Mistral 5 tiny pack (argument, BASALT_MISTRAL5_PACK or tools/convert/mistral5_tiny_pack.py) "
                    "or fewer than two sm_120 GPUs\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::mistral5::make_adapter();
    test_split_baseline_matrix(*a, pack, devs, greedy_dump);

    test_split_vhead_gpu_exact_logits(*a, pack, devs);

    Setup ref_su;
    ref_su.mtp = true;
    const Out ref = run(*a, pack, ref_su, devs);
    {
        Setup su = ref_su;
        su.cards = 2;
        su.cut = 2;
        compare(ref, run(*a, pack, su, devs), "2 cards, cut 2, MTP on");
    }
    {
        Setup su = ref_su;
        su.cards = 2;
        su.cut = 1;
        compare(ref, run(*a, pack, su, devs), "2 cards, cut 1, MTP on");
    }
    {
        Setup su = ref_su;
        su.cards = 2;
        su.same = true;
        su.cut = 2;
        compare(ref, run(*a, pack, su, devs), "--diag-gpu-same, cut 2, MTP on");
    }
    {
        // The tiny pack's fixed bytes dominate its layers, so the shares are set to land the cut on block 2.
        Setup su = ref_su;
        su.cards = 2;
        su.given = true;
        su.shares = {0.505643004832, 0.494356995168};
        compare(ref, run(*a, pack, su, devs), "2 cards from gpu-share, MTP on");
    }
    if (devs.size() >= 3) {
        // The tiny pack's fixed bytes dominate its layers, so the shares are set to land the cuts on blocks 1 and 2.
        Setup su = ref_su;
        su.cards = 3;
        su.given = true;
        su.shares = {0.336, 0.332, 0.332};
        compare(ref, run(*a, pack, su, devs), "3 cards from shares, MTP on");
    } else {
        std::printf("skip: three-card split needs three sm_120 GPUs with room for the tiny model (%d available)\n",
                    (int) devs.size());
    }
    {
        Setup plain = ref_su;
        plain.mtp = false;
        const Out ref_plain = run(*a, pack, plain, devs);
        Setup su = plain;
        su.cards = 2;
        su.cut = 2;
        compare(ref_plain, run(*a, pack, su, devs), "2 cards, cut 2, MTP off");
    }

    {
        // --diag-tier-vram 2 caps each card at the pack's top_k experts a layer: the rest spill off-card, so the split's
        // cards run the doorbell's RAM path beside their own experts.
        Setup spill = ref_su;
        spill.tier_vram = 2;
        const Out ref_spill = run(*a, pack, spill, devs);
        Setup su = spill;
        su.cards = 2;
        su.cut = 2;
        compare(ref_spill, run(*a, pack, su, devs), "2 cards, cut 2, MTP on, experts spilling off-card");
    }
    {
        Setup su = ref_su;
        su.int8 = true;
        const Out ref_int8 = run(*a, pack, su, devs);
        Setup sv = su;
        sv.cards = 2;
        sv.cut = 2;
        compare(ref_int8, run(*a, pack, sv, devs), "2 cards, cut 2, MTP on, int8 KV");
    }
    {
        Setup su = ref_su;
        const VisionOut refv = vision_run(*a, pack, su, devs);
        Setup sv = su;
        sv.cards = 2;
        sv.cut = 2;
        const VisionOut gotv = vision_run(*a, pack, sv, devs);
        check(refv.rows == gotv.rows && refv.rows_hash == gotv.rows_hash,
              "the vision encoder's rows match (" + std::to_string(refv.rows) + " rows)");
        check(refv.picks == gotv.picks && refv.logits == gotv.logits,
              "a picture and the windows after it match on 2 cards");
    }
    if (!adapter_path().empty()) {
        // Adapted parity: one card against a two-card split (this host has no peer access,
        // so the card-aware adapter-table selection is exercised, not masked by peer reads).
        {
            Setup su = ref_su;
            su.adapter_mode = 1;
            const Out ref_ad = run(*a, pack, su, devs);
            Setup sv = su;
            sv.cards = 2;
            sv.cut = 2;
            compare(ref_ad, run(*a, pack, sv, devs), "adapted, 2 cards, cut 2, MTP on");
        }
        // Adapted long prompt with experts spilling off-card (tier_vram 2).
        {
            Setup su = ref_su;
            su.adapter_mode = 1;
            su.tier_vram = 2;
            const Out ref_spill_ad = run(*a, pack, su, devs);
            Setup sv = su;
            sv.cards = 2;
            sv.cut = 2;
            compare(ref_spill_ad, run(*a, pack, sv, devs), "adapted, 2 cards, cut 2, MTP on, experts spilling off-card");
        }
        // Mixed batch: session 0 base, session 1 adapted.
        {
            Setup su = ref_su;
            su.adapter_mode = 2;
            const Out ref_mixed = run(*a, pack, su, devs);
            Setup sv = su;
            sv.cards = 2;
            sv.cut = 2;
            compare(ref_mixed, run(*a, pack, sv, devs), "mixed batch (base leader, adapted peer), 2 cards, cut 2");
        }
        check_split_first_window_plane(*a, pack, devs);
        check_adapted_to_base_reset(*a, pack, devs);
        check_mixed_batch_oracle(*a, pack, devs);
    } else {
        std::printf("skip adapted split cases: no BASALT_MISTRAL5_ADAPTER\n");
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
