#include "models/minicpm5/model.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace basalt;

static void require(model::Result result) {
    if (!result.ok()) {
        std::fprintf(stderr, "%s\n", result.message.c_str());
        std::exit(1);
    }
}

static int run(const char* pack, bool int8) {
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = int8 ? 2048 : 8192;
    if (int8) req.kv = "int8";
    req.spec = models::minicpm5::VerifyRows;
    req.draft = true;
    req.diag_tier_frozen = true;  // Keep each expert on the same backend across replays.
    model::Started started;
    require(models::minicpm5::make_adapter()->start(req, started));
    auto& session = *started.sessions.at(0);
    const int32_t prompt[] = {0, 130072, 8448, 220, 2928, 357, 285, 4894, 304, 6918, 52, 130073};
    constexpr int n = (int) std::size(prompt) - 1;
    model::PrefillRequest pre;
    pre.tokens = prompt;
    pre.n_tokens = n;
    require(session.prefill_chunk(pre));
    core::RunningState state;
    std::vector<core::ConversationKv> kv;
    require(session.running_state(n, true, state));
    require(session.save_cells(kv, n));
    const size_t stride = kv.size() * (int8 ? 528 : 1024);
    const auto cards = session.kv_by_card();
    if (cards.size() != 1 || cards[0].bytes != stride * req.max_context || session.cells_bytes(n) != stride * n ||
        session.info_words().find(int8 ? "kv=int8" : "kv=fp16") == std::string::npos) return 1;
    for (const auto& layer : kv)
        if (layer.k.size() != n * (int8 ? 256 : 512) || layer.v.size() != layer.k.size() ||
            layer.k_scale.size() != (int8 ? n * 8 : 0) || layer.v_scale.size() != layer.k_scale.size()) return 1;
    kv.back().format = int8 ? 1 : 2;
    if (session.restore_cells(kv, n).ok()) return 1;
    kv.back().format = int8 ? 2 : 1;
    if (int8) {
        core::ConversationBuffer missing;
        std::swap(missing, kv.back().v_scale);
        if (session.restore_cells(kv, n).ok()) return 1;
        std::swap(missing, kv.back().v_scale);
    }
    auto decode = [&] {
        std::vector<float> logits(started.model->desc().n_vocab);
        model::DecodeRequest row;
        row.tokens = prompt + n;
        row.n_tokens = 1;
        row.pos = n;
        row.logits = logits.data();
        int32_t pick = -1;
        row.next_token = &pick;
        require(session.decode_window(row));
        if (!std::all_of(logits.begin(), logits.end(), [](float f) { return std::isfinite(f); }) ||
            pick != std::max_element(logits.begin(), logits.end()) - logits.begin()) std::exit(1);
        return logits;
    };
    constexpr int width = models::minicpm5::VerifyRows;
    if (session.max_window() != width) return 1;
    const bool neural = kv.size() > models::minicpm5::Layers;
    auto propose = [&] {
        std::array<int32_t, width> block{};
        block[0] = prompt[n];
        if (neural) {
            float conf[width - 1];
            int count = 0;
            require(session.draft_begin(block[0], n, width - 1));
            require(session.draft_end(block.data() + 1, conf, width - 1, count, {}));
            if (count != width - 1) std::exit(1);
            for (float c : conf)
                if (!(c >= 0 && c <= 1)) std::exit(1);
            for (int limit : {0, 2, width - 1}) {
                int32_t prefix[width - 1];
                float scores[width - 1];
                int calls = 0;
                require(session.draft_begin(block[0], n, width - 1));
                require(session.draft_end(prefix, scores, width - 1, count, [&](const float* c, int j, int total) {
                    if (total != width - 1 || j != calls++ || c[j] != conf[j]) std::exit(1);
                    return j < limit;
                }));
                if (count != limit || calls != std::min(limit + 1, width - 1) ||
                    !std::equal(prefix, prefix + count, block.begin() + 1)) std::exit(1);
            }
        } else std::copy_n(prompt, width - 1, block.data() + 1);
        return block;
    };
    const auto block = propose();
    model::DecodeRequest window;
    window.tokens = block.data();
    window.pos = n;
    window.n_tokens = width;
    int32_t picks[width];
    window.row_tokens = picks;
    std::vector<int32_t> history(width * 4096);
    kernels::penalty_rows(prompt, n, block.data(), width, 4096, history.data());
    window.history = history.data();
    window.history_len = 4096;
    require(session.decode_window(window));
    std::vector<std::vector<float>> expected(width, std::vector<float>(started.model->desc().n_vocab));
    for (int i = 0; i < width; ++i) require(session.copy_logits(i, expected[i].data()));
    for (int i = 0; i < width; ++i) {
        std::vector<float> actual(expected[i].size());
        int32_t token;
        model::DecodeRequest row;
        row.tokens = block.data() + i;
        row.pos = n + i;
        row.n_tokens = 1;
        row.next_token = &token;
        row.logits = actual.data();
        require(session.decode_window(row));
        if (token != picks[i] || actual != expected[i]) {
            std::fprintf(stderr, "MiniCPM5 verify mismatch at row %d\n", i);
            return 1;
        }
    }
    // The target samples each row at its absolute draw index, including rows after a rejected proposal.
    for (uint64_t seed : {42, 43, 44}) {
        kernels::SamplerParams sampling;
        sampling.penalty_last_n = 4096;
        sampling.penalty_repeat = 1.2f;
        sampling.seed = seed;
        sampling.counter = 17;
        sampling.temperature = 0.8f;
        window.sampling = &sampling;
        require(session.decode_window(window));
        for (int i = 0; i < width; ++i) {
            model::DecodeRequest single;
            int32_t token = -1;
            single.tokens = block.data() + i;
            single.pos = n + i;
            single.n_tokens = 1;
            single.row_tokens = &token;
            single.history = history.data() + i * window.history_len;
            single.history_len = window.history_len;
            single.sampling = &sampling;
            require(session.decode_window(single));
            if (token != picks[i]) {
                std::fprintf(stderr, "MiniCPM5 sampled verify mismatch at row %d, seed %d\n", i, (int) seed);
                return 1;
            }
            ++sampling.counter;
        }
        window.sampling = nullptr;
    }
    const auto before = decode();
    int32_t pick = (int32_t) (std::max_element(before.begin(), before.end()) - before.begin());
    float lp[kernels::kLogprobStride];
    require(session.row_logprobs(0, 1, &pick, 1, lp));
    if (!std::isfinite(lp[0]) || lp[0] > 0 || std::bit_cast<int32_t>(lp[2]) != pick || lp[0] != lp[3]) return 1;
    const int32_t forced = pick == 1 ? 2 : 1;
    std::vector<uint32_t> mask((before.size() + 31) / 32);
    mask[0] = 1u << forced;
    require(session.resample_row(0, mask.data(), nullptr, pick));
    if (pick != forced) return 1;
    std::vector<float> bias(before.size());
    bias[forced] = 1000.f;
    require(session.set_logit_bias(bias.data()));
    require(session.resample_row(0, nullptr, nullptr, pick));
    if (pick != forced) return 1;
    require(session.set_logit_bias(nullptr));
    pre.tokens = prompt + 1;
    require(session.prefill_chunk(pre));
    if (decode() == before) return 1;
    if (session.running_restored(n + 1, state.head.data()).ok() || session.restore_cells(kv, n + 1).ok()) return 1;
    require(session.restore_cells(kv, n));
    core::RunningState probe;
    if (session.running_state(n, true, probe).ok()) return 1;
    auto foreign = state.head;
    foreign.back() ^= 1;  // Pack fingerprint, with the same position and KV layout.
    if (session.running_restored(n, foreign.data()).ok() || session.running_state(n, true, probe).ok() ||
        session.running_restored(n, state.head.data()).ok()) return 1;
    require(session.restore_cells(kv, n));
    require(session.running_state(n, false, probe));
    require(session.running_restored(n, state.head.data()));
    if (propose() != block) return 1;
    if (decode() != before) {
        std::fprintf(stderr, "MiniCPM5 logits changed after KV restore\n");
        return 1;
    }
    // Rewinding without writing must invalidate both old logits and the suffix.
    model::PrefillRequest rewind;
    rewind.pos = 4;
    require(session.prefill_chunk(rewind));
    require(session.running_state(4, true, probe));
    if (session.running_state(5, true, probe).ok() || session.running_restored(n, state.head.data()).ok() ||
        session.decode_window(window).ok() || session.copy_logits(0, bias.data()).ok()) return 1;
    rewind.pos = 0;
    rewind.tokens = prompt;
    rewind.n_tokens = n;
    rewind.stop = [] { return true; };
    require(session.prefill_chunk(rewind));
    require(session.running_state(0, true, probe));
    if (session.running_state(1, true, probe).ok()) return 1;
    pre.tokens = prompt;
    pre.n_tokens = 4;
    require(session.prefill_chunk(pre));
    pre.pos = 5;
    if (session.prefill_chunk(pre).ok()) return 1;
    pre.pos = 4;
    pre.tokens = prompt + 4;
    pre.n_tokens = n - 4;
    require(session.prefill_chunk(pre));
    if (decode() != before) return 1;
    pre.pos = n;
    pre.n_tokens = (int) req.max_context;
    if (session.prefill_chunk(pre).ok()) return 1;
    return 0;
}

int main(int argc, char** argv) {
    const char* pack = argc > 1 ? argv[1] : std::getenv("BASALT_MINICPM5_PACK");
    int devices = 0;
    if (!pack || !*pack || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;

    if (run(pack, false)) return 1;
    return run(pack, true);
}
