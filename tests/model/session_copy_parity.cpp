// Registry-driven positional copy parity, including checkpoints taken before the source continues.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "../common/session_copy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void require(const model::Result& result, const char* what) {
    require(result.ok(), std::string(what) + ": " + result.message);
}

void require(bool ok, const char* what, const std::string& error) {
    require(ok, std::string(what) + ": " + error);
}

int number(const char* word, int lo, int hi) {
    int value = 0;
    const char* end = word + std::strlen(word);
    const auto parsed = std::from_chars(word, end, value);
    require(parsed.ec == std::errc{} && parsed.ptr == end && value >= lo && value <= hi,
            "invalid numeric argument: " + std::string(word));
    return value;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState state;
    require(s.running_state(pos, true, state), "describe checkpoint");
    std::vector<uint8_t> bytes(state.bytes());
    if (!state.head.empty()) std::memcpy(bytes.data(), state.head.data(), state.head.size());
    std::string err;
    require(core::running_copy_out(state, bytes.data(), err), "save checkpoint", err);
    return bytes;
}

void restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, const std::vector<int32_t>& ids) {
    const int64_t pos = (int64_t) ids.size();
    core::RunningState state;
    require(s.running_restore_begin(pos), "begin checkpoint restore");
    require(s.running_state(pos, false, state), "describe restored checkpoint");
    require(state.bytes() == bytes.size(), "checkpoint shape changed");
    std::string err;
    require(core::running_copy_in(state, bytes.data(), err), "restore checkpoint", err);
    require(s.running_restored(pos, bytes.data()), "restore checkpoint head");
    require(s.set_history(ids.data(), pos), "restore token history");
}

void read(model::ModelSession& s, std::vector<int32_t> ids, int64_t pos = 0, bool more = false) {
    model::PrefillRequest r;
    // Keep the prompt prefix for resumed reads and the first decode token for MTP.
    r.n_tokens = r.total_tokens = (int) (ids.size() - pos);
    ids.push_back(0);
    r.tokens = ids.data() + pos;
    r.pos = pos;
    r.rows_after = 0;
    r.more = more;
    require(s.prefill_chunk(r), "read prompt");
    if (!more) s.end_prompt();
}

// A trailing pooled row belongs to the next incomplete group and is not an input to this checkpoint.
void omit_spare_pool(std::vector<core::ConversationKv>& cells, int64_t positions, int64_t row_cells) {
    for (auto& k : cells) {
        if (k.pooled_rows <= 0 || k.pooled.empty()) continue;
        require(row_cells > 0 && k.pooled_rows == positions / row_cells + 1, "unknown pooled-row checkpoint layout");
        require(k.pooled.size() % (size_t) k.pooled_rows == 0, "nonuniform pooled rows");
        k.pooled.resize(k.pooled.size() - k.pooled.size() / (size_t) k.pooled_rows);
        --k.pooled_rows;
    }
}

int probe_drafts(model::ModelSession& s, int32_t anchor, int64_t pos, int64_t vocab) {
    const int want = s.max_window() - 1;
    if (want <= 0) return 0;
    std::vector<int32_t> ids((size_t) want);
    std::vector<float> conf((size_t) want);
    int n = 0;
    require(s.draft_begin(anchor, pos, want), "begin restored draft");
    require(s.draft_end(ids.data(), conf.data(), want, n, [](const float*, int, int) { return true; }), "finish restored draft");
    require(n >= 0 && n <= want, "invalid restored draft length");
    for (int i = 0; i < n; ++i)
        require(ids[(size_t) i] >= 0 && ids[(size_t) i] < vocab && std::isfinite(conf[(size_t) i]),
                "invalid restored draft token or confidence");
    return n;
}

class ForeignSession final : public model::ModelSession {
public:
    model::Result decode_window(const model::DecodeRequest&) override { return {model::Status::Refused, "foreign owner"}; }
    model::Result prefill_chunk(const model::PrefillRequest&) override { return {model::Status::Refused, "foreign owner"}; }
};

void exercise(model::Started& started, int n, bool image, bool drafts, int64_t context) {
    auto& src = *started.sessions[0];
    auto& dst = *started.sessions[1];
    const auto& desc = started.model->desc();
    require(desc.n_vocab > 0 && desc.n_vocab <= std::numeric_limits<int32_t>::max(), "invalid vocabulary");
    std::vector<int32_t> ids((size_t) n);
    for (int i = 0; i < n; ++i) ids[(size_t) i] = (int32_t) ((17ull + (uint64_t) i * 7919) % (uint64_t) desc.n_vocab);
    if (image) {
        require(n >= 25 && desc.n_embd > 0, "the image case needs a text prefix and suffix");
        read(src, {ids.begin(), ids.begin() + 17}, 0, true);
        std::vector<float> rows((size_t) desc.n_embd * 6);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) ((int) (i % 127) - 63) / 512.f;
        require(src.prefill_embeddings(rows.data(), 6, 17, {3, 2}), "read image embeddings");
        std::fill(ids.begin() + 17, ids.begin() + 23, -1);
        read(src, ids, 23);
    } else {
        read(src, ids);
    }
    require(src.set_history(ids.data(), n), "set source history");
    const auto checkpoint = save(src, n);
    std::vector<core::ConversationKv> source_cells, copied_cells;
    require(src.save_cells(source_cells, n), "save source cells at checkpoint");
    read(dst, std::vector<int32_t>(29, (int32_t) (desc.n_vocab - 1)));
    const auto old = save(dst, 29);
    ForeignSession foreign;
    require(src.copies_cells() && dst.copies_cells(), "this mode does not expose positional copies");
    require(!dst.can_copy_cells_from(dst, n) && !dst.can_copy_cells_from(src, -1) &&
            !dst.can_copy_cells_from(src, context + 1) && !dst.can_copy_cells_from(src, n + 4) &&
            !dst.can_copy_cells_from(foreign, n), "ineligible positional copy was accepted");
    require(!dst.copy_cells_from(dst, n).ok() && !dst.copy_cells_from(src, -1).ok() &&
            !dst.copy_cells_from(foreign, n).ok(), "invalid transfer was not refused");
    require(save(dst, 29) == old, "a refused transfer changed destination state");
    auto future = ids;
    future.resize((size_t) n + 4, 0);
    require(src.kv_back(n + 4), "back uncomputed source cells");
    require(src.set_history(future.data(), (int64_t) future.size()), "set history beyond computed cells");
    require(!dst.can_copy_cells_from(src, n + 4), "history advertised uncomputed source cells");
    require(src.set_history(ids.data(), n), "restore source history");
    require(dst.can_copy_cells_from(src, n), "the source prefix is not copyable in this mode");
    require(dst.copy_cells_from(src, n), "copy positional cells");
    restore(dst, checkpoint, ids);
    require(save(dst, n) == checkpoint, "copied checkpoint bytes differ");
    require(dst.save_cells(copied_cells, n), "save copied cells");
    omit_spare_pool(source_cells, n, src.disk_row_cells());
    omit_spare_pool(copied_cells, n, dst.disk_row_cells());
    require(test::same_cells(source_cells, copied_cells), "copied positional rows differ");
    // Advancing the source exercises selection of an earlier saved ring and partial pool.
    const int32_t tail[] = {0, (int32_t) (desc.n_vocab - 1), 0};
    for (int i = 0; i < 3; ++i) {
        model::DecodeRequest r;
        r.tokens = tail + i;
        r.n_tokens = 1;
        r.pos = n + i;
        require(src.decode_window(r), "advance source beyond checkpoint");
        model::ModelSession* one = &src;
        const int kept = 1;
        require(src.decode_kept(&one, &kept, 1), "commit source advance");
    }
    require(dst.can_copy_cells_from(src, n), "an earlier checkpoint prefix is not copyable");
    require(dst.copy_cells_from(src, n), "copy an earlier checkpoint's cells");
    restore(dst, checkpoint, ids);
    require(save(dst, n) == checkpoint, "earlier copied checkpoint bytes differ");
    restore(src, checkpoint, ids);
    double max_logprob_delta = 0;
    std::string err;
    int32_t token = 0;
    int made[2]{};
    const auto before_row = [&](model::ModelSession& s, int32_t anchor, int64_t at, std::string& e) -> bool {
        if (!drafts) return true;
        try {
            made[&s == &dst ? 1 : 0] += probe_drafts(s, anchor, at, desc.n_vocab);
            return true;
        } catch (const std::exception& ex) {
            e = ex.what();
            return false;
        }
    };
    int32_t next = -1;
    require(model::same_continuation(src, dst, token, n, 24, desc.n_vocab, err, true, &max_logprob_delta, &next,
                                     before_row, &ids),
            "continuation", err);
    token = next;
    require(!drafts || (made[0] > 0 && made[1] > 0), "the requested drafter produced no restored drafts");
    model::ModelSession* both[] = {&src, &dst};
    model::DecodeRequest reqs[2];
    for (auto& r : reqs) {
        r.tokens = &token;
        r.n_tokens = 1;
        r.pos = (int64_t) ids.size();
    }
    require(src.decode_batch(both, reqs, 2), "advance both sessions in a batch");
    const int kept[] = {1, 1};
    require(src.decode_kept(both, kept, 2), "commit both batch rows");
    ids.push_back(token);
    const int64_t end = (int64_t) ids.size();
    require(dst.can_copy_cells_from(src, end) && src.can_copy_cells_from(dst, end),
            "a completed batch did not publish every session's cells");
    const auto after_batch = save(src, end);
    require(dst.copy_cells_from(src, end), "copy completed batch cells");
    restore(dst, after_batch, ids);
    double batch_delta = 0;
    require(model::same_continuation(src, dst, token, end, 1, desc.n_vocab, err, true, &batch_delta), "batch continuation", err);
    max_logprob_delta = std::max(max_logprob_delta, batch_delta);
    require(max_logprob_delta == 0, "copied log probabilities differ");
    std::printf("PASS %s positions=%d image=%d: checkpoint and cells identical; 25 greedy/logit rows and batch continuation identical; max |d_logprob|=%.17g (full log-softmax reference)\n",
                desc.arch.c_str(), n, (int) image, max_logprob_delta);
}

int run(int argc, char** argv) {
    if (argc < 2) {
        std::printf("SKIP: supply PACK [TOKENS=8193] [KV=default] [SPEC=0] [MODE=one] [CARDS=1] [IMAGE=0]\n");
        return 77;
    }
    require(argc <= 8, "too many arguments");
    const int tokens = argc > 2 ? number(argv[2], 33, 1 << 20) : 8193;
    const int spec = argc > 4 ? number(argv[4], 0, 32) : 0;
    const std::string mode = argc > 5 ? argv[5] : "one";
    const int cards = argc > 6 ? number(argv[6], 1, 8) : 1;
    const bool image = argc > 7 && number(argv[7], 0, 1) != 0;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device; no parity checks ran\n");
        return 77;
    }
    require(cards <= devices, "requested devices are unavailable");
    core::ModelFile pack;
    std::string err;
    require(pack.open(argv[1], err) && pack.load_meta(err) && pack.register_gguf_view(err), "open pack", err);
    GgufFile meta(argv[1]);
    models::register_builtin_models();
    const auto* adapter = model::adapter_for(meta, err);
    require(adapter != nullptr, err);
    model::LoadRequest request;
    request.paths = {argv[1]};
    request.max_context = (int64_t) tokens + 128;
    request.sessions = 2;
    request.spec = spec;
    request.draft = spec > 1;
    request.vision = image;
    request.profile_dir = BASALT_TEST_PROFILE_DIR;
    request.diag_tier_frozen = true;
    if (argc > 3 && std::string(argv[3]) != "default") request.kv = argv[3];
    require(program::parse_gpu_mode(mode == "one" ? "" : mode, request.gpus.mode, err), err);
    program::GpuChoice choice;
    choice.mode = request.gpus.mode;
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice here(c);
        cudaDeviceProp props{};
        size_t free = 0, total = 0;
        require(cudaGetDeviceProperties(&props, c) == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess,
                "cannot query device");
        model::GpuCards::Card card;
        card.device = card.index = c;
        card.free = free;
        card.info.name = props.name;
        card.info.cc_major = props.major;
        card.info.cc_minor = props.minor;
        card.info.vram = total;
        card.label = "GPU " + std::to_string(c);
        request.gpus.cards.push_back(card);
        choice.cards.push_back(c);
    }
    require((cards == 1) == (choice.mode == program::GpuMode::One), "multiple cards require a supported mode");
    const std::string why = program::check_gpu_modes(choice, adapter->arch(), adapter->gpu_modes());
    require(why.empty(), why);
    require(cudaSetDevice(0) == cudaSuccess, "cannot select the main device");
    model::Started started;
    require(adapter->start(request, started), "start the session adapter");
    require(started.sessions.size() >= 2, "this adapter's start provides one session; run its model-specific copy test");
    for (auto& session : started.sessions) require(session->prepare(), "prepare session");
    if (spec > 1) require(started.sessions[0]->max_window() > 1, "this start has no requested drafter");
    exercise(started, 33, false, spec > 1, request.max_context);
    exercise(started, tokens, image, spec > 1, request.max_context);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& err) {
        std::printf("FAIL: %s\n", err.what());
        return 1;
    }
}
