// tests/models/museglimmer/forward_test.cpp - the text model end to end on a pack: the greedy tokens of a short prompt
// as Meta's weights in float pick them, and the same logits bits when the window is run again or the prompt is read in
// two calls cut inside a chunk. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77
// without either. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/prompt.hpp"
#include "models/museglimmer/split.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    // Counting the shared workspace queries the device's window GEMM occupancy.
    {
        mg::Pack synthetic;
        mg::Geometry& g = synthetic.geo;
        g.n_layers = 52, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968;
        g.n_head = 32, g.n_kv = 2, g.hd = 256, g.window = 2048;
        g.draft.layers = 5, g.draft.block = 16, g.draft.n_head = 32, g.draft.n_kv = 2, g.draft.hd = 256;
        g.draft.n_ff = 19968, g.draft.window = 2048, g.draft.conv_group = 64, g.draft.rank = 64, g.draft.top_k = 16;
        model::LoadRequest one;
        one.sessions = 1, one.spec = mg::kRows, one.draft = true;
        const int wide = mg::verify_rows(synthetic, one, false);
        check(wide == mg::kBatchRows && mg::verify_rows(synthetic, one, true) == mg::kRows, "one card expands lookup, a split needs a device pair");
        check(mg::pool_fixed_bytes(g, true, wide) - mg::pool_fixed_bytes(g, true) ==
                  (uint64_t) (wide - mg::kRows) * g.n_vocab * sizeof(float), "extra lookup logits fit beside the same draft rings");
        g.native = true;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "native lookup fits the Q8_1 projection workspace");
        g.native = false;
        one.sessions = 2;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "batch slots keep the block width");
        one.sessions = 1, one.spec = 8;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "a shorter draft keeps the block width");
        one.spec = mg::kRows, synthetic.has_stq = true;
        check(mg::verify_rows(synthetic, one, false) == 2 * mg::kRows, "STQ checks two blocks of lookup");
        check(mg::pool_fixed_bytes(g, true, 2 * mg::kRows) - mg::pool_fixed_bytes(g, true) ==
                  (uint64_t) mg::kRows * g.n_vocab * sizeof(float), "STQ lookup reserves one more block of logits");
        one.sessions = 2;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "STQ batch slots keep the block width");
        one.sessions = 1;
        synthetic.has_stq = false, synthetic.mx8 = true;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "an 8-bit pack keeps the block width");
        synthetic.mx8 = false;
        const uint64_t pp_off = mg::PromptPath::bytes(g, false);
        const uint64_t pp_on = mg::PromptPath::bytes(g, true);
        const uint64_t pp_split = mg::PromptPath::bytes(g, true, false, 0, false, 0, true);
        const uint64_t att_off = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false);
        const uint64_t att_on = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true, wide);
        const uint64_t att_short = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true);
        std::printf("attach MiB, plain %.2f, short %.2f, full %.2f\n", att_off / 1048576., att_short / 1048576., att_on / 1048576.);
        check(att_on > att_short && att_short - att_off > pp_on - pp_off && att_short > att_off,
              "the drafter has scratch beyond its prompt buffers and wide lookup reserves more rows");
        const uint64_t lat_off = mg::later_card_bytes(g, 1, false);
        const uint64_t lat_on = mg::later_card_bytes(g, 1, true);
        check(pp_off < pp_split && (pp_split - pp_off) > (190ull << 20),
              "PromptPath::bytes skips drafter and cuBLAS buffers when drafting is off");
        check(pp_off < pp_on && pp_on + (100ull << 20) < pp_split,
              "on one card the drafter's matrix, workspace and activation sit in the attention's rows");
        check(att_off < att_on && att_on - att_off > pp_on - pp_off,
              "attach_bytes skips drafter scratch and session buffers when drafting is off");
        // A lone session can verify wide but drafts one block. Four sessions draft a full batch.
        for (int sessions : {1, 4}) {
            const int verify = sessions == 1 ? wide : mg::kRows;
            const int draft = sessions == 1 ? mg::kRows : mg::kBatchRows;
            const uint64_t single = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, sessions, true, verify);
            const uint64_t split = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, sessions, true, verify, false, -1, false, true);
            const uint64_t target = core::cuda_malloc_bytes(mg::attn_scratch_floats(mg::kRows, g.n_head, g.hd) * 4);
            const uint64_t block = core::cuda_malloc_bytes((uint64_t) mg::draft_attn_floats(g.draft, draft) * 4);
            const uint64_t head = core::cuda_malloc_bytes((uint64_t) mg::kBatchRows * g.vocab_rows() * 4);
            const uint64_t saved = target + block + head - std::max({target, block, head});
            check(sessions == 1 ? head > std::max(target, block) : block > std::max(target, head),
                  "the sizing cases exercise both head-dominated and drafter-dominated scratch");
            const uint64_t dev_segs = sessions > 1 ? core::cuda_malloc_bytes(mg::batch_dev_bytes(g, true, sessions)) : 0;
            check(split + dev_segs == single + saved + core::cuda_malloc_bytes(pp_split) - core::cuda_malloc_bytes(pp_on),
                  sessions == 1 ? "one session shares both attention buffers with the head"
                                : "four sessions share full-batch drafter scratch with the head");
        }
        check(lat_off < lat_on, "later_card_bytes skips drafter prompt buffers when drafting is off");
        mg::Geometry native = g;
        native.native = true;
        native.hd = native.draft.hd = 128;
        native.draft.n_kv = 8;
        const uint64_t mixed = mg::PromptPath::bytes(native, true);
        native.n_head /= 2;
        check(mg::PromptPath::bytes(native, true) == mixed,
              "native attention fits inside the gate and up buffers even at full width");
        {
            mg::Pack stq_draft = synthetic;
            stq_draft.has_stq = stq_draft.has_stq_drafter = true;
            stq_draft.has_stq_trunk = false;
            stq_draft.drafter_blas = false;
            check(mg::attach_bytes(stq_draft, 16384, mg::KvType::I8, 1, false) ==
                      mg::attach_bytes(synthetic, 16384, mg::KvType::I8, 1, false),
                  "STQ drafter costs zero extra attach_bytes when drafting is off");
            check(mg::split_pipe_bytes(g, 2, true, false, true) > mg::split_pipe_bytes(g, 2, true, false, false),
                  "split_pipe_bytes accounts for head_stq when drafter uses STQ");
            check(mg::later_card_bytes(g, 1, true, false, false, mg::kRows, 0, 0, 2, true, false) ==
                      mg::later_card_bytes(g, 1, true, false, false, mg::kRows, 0, 0, 2, false, false),
                  "later_card_bytes skips drafter STQ prompt scratch on later split cards");
        }
        g.draft.layers = 0;
        check(mg::PromptPath::bytes(g, false) == mg::PromptPath::bytes(g, true) &&
                  mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false) ==
                      mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true),
              "packs without a drafter match regardless of the drafter flag");
        // Device-dependent single-card placement (shared_bytes -> window GEMM occupancy)
        {
            g.swa.assign((size_t) g.n_layers, true);
            for (int l = 3; l < g.n_layers; l += 4) g.swa[(size_t) l] = false;
            const uint64_t te_bytes = (uint64_t) kernels::nvfp4p::bytes(g.vocab_rows(), g.n_embd);
            mg::TensorRef te;
            te.name = "token_embd.weight";
            te.type = 45;
            te.bytes = te_bytes;
            synthetic.tensors[te.name] = te;
            model::LoadRequest pl_req;
            pl_req.sessions = 1;
            pl_req.draft = false;
            const int64_t pl_ctx = 8192;
            const uint64_t w_all = mg::packed_card_weight_bytes(synthetic, pl_req, pl_ctx);
            const uint64_t embd_vram = core::cuda_malloc_bytes(te_bytes);
            const mg::SingleCardPlacement fit =
                mg::plan_single_card_placement(synthetic, pl_req, pl_ctx, mg::KvType::I8, 64ull << 30, true, te_bytes * 2);
            const uint64_t need = w_all + fit.workspace + fit.reserve + fit.conv;
            check(!fit.map_embd_host && fit.workspace > 0 && fit.gpu_weights == w_all,
                  "plan_single_card_placement keeps token_embd on GPU when card fits");
            const mg::SingleCardPlacement tight_ok =
                mg::plan_single_card_placement(synthetic, pl_req, pl_ctx, mg::KvType::I8, need - 1, true, te_bytes);
            check(tight_ok.map_embd_host && tight_ok.host_embedding == te_bytes &&
                      tight_ok.gpu_weights == w_all - embd_vram,
                  "plan_single_card_placement maps token_embd on tight card at pinnable cutoff");
            const mg::SingleCardPlacement tight_zero =
                mg::plan_single_card_placement(synthetic, pl_req, pl_ctx, mg::KvType::I8, need - 1, true, uint64_t{0});
            check(!tight_zero.map_embd_host && tight_zero.host_embedding == 0 && tight_zero.gpu_weights == w_all,
                  "plan_single_card_placement respects known-zero pinnable budget on tight card");
        }
    }
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    bool own_rounding = false;   // an STQ or 8-bit pack: its own rounding, not the frozen tokens' NVFP4
    {
        mg::Pack pk;
        std::string perr;
        if (mg::open_pack(pack, pk, perr)) own_rounding = pk.has_stq || pk.mx8;
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        return 1;
    }
    const int64_t nv = started.model->desc().n_vocab;
    // "The capital of France is": the float reference picks " Paris", then ".", " The", " capital"
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    const auto window = [&](const int32_t* tokens, int n, int64_t pos, int32_t& next, std::vector<float>* logits) {
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = n, r.pos = pos, r.next_token = &next;
        if (logits) logits->resize((size_t) nv), r.logits = logits->data();
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    int32_t next = -1;
    std::vector<float> first, again;
    window(prompt, 5, 0, next, &first);
    check(next == 13796, "the prompt's last row picks 13796 (Paris)");
    bool finite = !first.empty();
    for (float v : first)
        if (!std::isfinite(v)) { finite = false; break; }
    check(finite, "every logit is finite");
    const int32_t want[3] = {26, 589, 7963};
    int32_t tok = next;
    for (int i = 0; i < 3; ++i) {
        int32_t n2 = -1;
        window(&tok, 1, 5 + i, n2, nullptr);
        if (!own_rounding) check(n2 == want[i], "token " + std::to_string(i + 2) + " is " + std::to_string(want[i]));
        else check(n2 >= 0 && n2 < nv, "STQ or 8-bit token " + std::to_string(i + 2) + " is valid (" + std::to_string(n2) + ")");
        tok = n2;
    }
    int32_t n3 = -1;
    window(prompt, 5, 0, n3, &again);
    check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
          "the window again from position 0: the same logits bits");
    // a prompt read in one call, or cut inside a chunk with a call for the rest (the server's turn checkpoint): the
    // same logits bits for the window after it
    std::vector<int32_t> text(40);
    for (size_t i = 0; i < text.size(); ++i) text[i] = prompt[i % 5];
    const auto read = [&](int64_t pos, int n) {
        model::PrefillRequest r;
        r.tokens = text.data() + pos, r.n_tokens = n, r.pos = pos;
        if (const model::Result e = s.prefill_chunk(r); !e.ok()) {
            std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    const auto save_state = [&](int64_t pos) {
        core::RunningState rs;
        if (const model::Result e = s.running_state(pos, true, rs); !e.ok()) {
            std::fprintf(stderr, "running_state: %s\n", e.message.c_str());
            std::exit(1);
        }
        std::vector<uint8_t> bytes(rs.bytes());
        std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!core::running_copy_out(rs, bytes.data(), e)) {
            std::fprintf(stderr, "copy out: %s\n", e.c_str());
            std::exit(1);
        }
        return bytes;
    };
    std::vector<float> whole, cut;
    read(0, 39);
    const std::vector<uint8_t> at_whole = save_state(38);
    window(text.data() + 39, 1, 39, n3, &whole);
    read(0, 38);
    const std::vector<uint8_t> at_cut = save_state(38);
    check(at_whole == at_cut,
          "a checkpoint saved one row behind a one-call read has the bytes of the one at the cut");
    read(38, 1);
    check(save_state(38) == at_cut,
          "a checkpoint saved one row behind the read end has the bytes of the one at the cut");
    window(text.data() + 39, 1, 39, n3, &cut);
    check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
          "a prompt cut one row before its end: the same logits bits as in one call");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
