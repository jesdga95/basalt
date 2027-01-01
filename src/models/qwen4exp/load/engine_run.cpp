// The whole start of a Flash-Next engine, in order: its stack frames hold the resources while the server runs.
#include <cuda_runtime.h>
#include <future>

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/prompt_stage.hpp"
#include "basalt/core/shipped_profiles.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include "context.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "dense_i8.hpp"
#include "dense_stq.hpp"
#include "pipe_batch_gate.hpp"
#include "../../../program/generate/run.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/cli/default_profile.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "models/qwen4exp/meta.hpp"

namespace basalt::models::qwen4exp {

int run_engine(Options& o, std::vector<program::GpuCard>& chosen_cards) {
    using namespace basalt::models::qwen4exp::generate;
    Context context;
    std::string& ppl_base = o.ppl_base;
    std::string& ppl_out = o.ppl_out;
    basalt::core::ModelSources srcs;
    basalt::core::ModelFile model_file;
    bool dense_pack = false;   // no routed experts: none of the expert tiers, cache, pool or peers exist
    std::string shipped_key;   // the pack's profile key when the start reads the engine's own expert profile
    bool a3b_pack = false;     // Qwen4-35B-A3B's shape: its own default VRAM reserve
    {
        std::string merr;
        if (!model_file.open(o.model, merr) || !model_file.load_meta(merr) || !model_file.register_gguf_view(merr)) {
            return fatal_start_error("--model: " + merr);
        }
        basalt::core::model_sources(model_file, srcs);
        // the source tensors (embedding, PLE table, native projections, head) are served through the GGUF view of the file
        o.native_shards = {o.model};
        // a dense model (no qwen4exp.expert_count) has no experts section; the pack's metadata says which it is
        {
            basalt::core::ModelGeometry gm;
            int64_t n_vocab = 0;   // the vocabulary: the embedding's rows
            try {
                const basalt::GgufFile pack_meta(o.native_shards.front());
                if (const std::string refused = geometry_from_meta(pack_meta, gm); !refused.empty())
                    return fatal_start_error(o.model + ": " + refused);
                const basalt::TensorInfo* embd = pack_meta.find("token_embd.weight");
                if (embd != nullptr && embd->shape.size() == 2) n_vocab = (int64_t) embd->shape[1];
            } catch (const std::exception& e) {
                return fatal_start_error(o.model + ": " + e.what());
            }
            dense_pack = gm.dense();
            a3b_pack = shape_of(gm) == kA3bShape;
            // --draft-vocab FILE: read and checked once, whether or not a drafter runs; the drafters read these bytes
            // where they would read the pack's mtp/draft_vocab section
            if (!o.draft_vocab.empty()) {
                std::string verr = n_vocab > 0 ? "" : "the pack has no token_embd.weight to size the vocabulary";
                if (verr.empty() && !basalt::core::draft_list_read(o.draft_vocab, n_vocab, srcs.mtp_draft_vocab, verr))
                    verr = verr.empty() ? "cannot be read" : verr;
                if (!verr.empty()) return fatal_start_error("--draft-vocab " + o.draft_vocab + ": " + verr);
                basalt::log::info("basalt generate", "draft vocabulary: %llu tokens from %s",
                                  (unsigned long long) (srcs.mtp_draft_vocab.size() / 4), o.draft_vocab.c_str());
            }
            if (dense_pack) {   // nothing of the expert machinery exists: its options mean nothing
                o.expert_cache = 0;
                o.no_pool = true;
                o.resident_cpu_experts = false;
                o.mmap_experts = false;
                o.adapt_every = 0;
                o.expert_profile_save.clear();
            }
        }
        // the hyper-connection matrices' copies: the 2048-wide shape's FP8 rows (hc_fp8, their only form), else the
        // 8-bit copies (hc8)
        if (!basalt::core::hc_fp8_read(model_file, merr)) return fatal_start_error(o.model + ": " + merr);
        const bool hc_fp8 = basalt::core::hc_fp8_loaded();
        if (srcs.dense.empty() || srcs.dense_index.empty() || (!hc_fp8 && srcs.hc8.empty()) ||
            (!dense_pack && (srcs.experts.empty() || srcs.experts_layout.empty()))) {
            return fatal_start_error(o.model + (dense_pack ? " lacks the dense, dense.index or hc8 section"
                                                           : " lacks the dense, dense.index, experts, experts.layout or hc8 section"));
        }
        if (dense_pack && !srcs.experts.empty())
            return fatal_start_error(o.model + " is a dense model (no expert_count) and has an experts section");
        const bool has_mtp = !srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() && !srcs.mtp_experts.empty();
        // the DMTP drafter: the MTP proposes T1 and the pack's dmtp section drafts T2..T7 behind it; it takes precedence
        // over the plain block drafter's auto-pick (the taps are read on the card that runs the whole stack, so no split/tensor)
        const bool has_dmtp = !srcs.dmtp.empty();
        // CUDA0 runs the whole stack on one card and beside a peer (the peer holds expert copies only), so the block
        // drafters' taps are read there in both; a layer split puts the stack on several cards
        const bool whole_stack = o.gpus.mode == basalt::program::GpuMode::One || o.gpus.mode == basalt::program::GpuMode::Peer;
        const bool dmtp_on = has_dmtp && has_mtp &&
                             o.gpus.mode != basalt::program::GpuMode::Split &&
                             o.gpus.mode != basalt::program::GpuMode::Tensor &&
                             (o.drafter == "dmtp" || (o.drafter.empty() && whole_stack));
        // the pack's plain block drafter (one card, beside a peer, TP=2, or across a layer split), or the MTP when --drafter mtp asks for it
        const bool block = !dmtp_on && !srcs.dflash2.empty() &&
                           (o.drafter == "dflash2" || o.drafter.empty());
        if (o.drafter == "dflash2" && !block)
            return fatal_start_error(o.model + (srcs.dflash2.empty() ? " has no dflash2 section" : ": --drafter dflash2 is unavailable"));
        if (o.drafter == "dmtp") {
            if (!has_dmtp) return fatal_start_error(o.model + " has no dmtp section");
            if (!has_mtp) return fatal_start_error(o.model + " has no MTP drafter: the dmtp drafter needs it for its first token");
            if (o.gpus.mode == basalt::program::GpuMode::Split) return fatal_start_error("--drafter dmtp runs without a layer split");
            if (o.gpus.mode == basalt::program::GpuMode::Tensor) return fatal_start_error("--drafter dmtp runs without gpu-mode tensor");
        }
        if (o.drafter == "mtp" && !has_mtp) return fatal_start_error(o.model + " has no MTP drafter");
        if (dmtp_on) {
            o.dmtp = o.model;
            o.mtp = o.model;   // the DMTP round runs the MTP for T1 beside the block
        }
        else if (block) o.dflash2 = o.model;
        else if (has_mtp) o.mtp = o.model;
        // the expert profile: the one --expert-profile names, else the engine's for this model when it has one
        uint64_t prof_bytes = 0;
        if (dense_pack) {
            o.expert_profile.clear();
        } else if (!o.expert_profile.empty()) {
            if (!basalt::platform::file_size(o.expert_profile, prof_bytes) || prof_bytes == 0) {
                return fatal_start_error("--expert-profile " + o.expert_profile + ": no such file, or it is empty");
            }
        } else {
            const std::string key = cli::profile_key(model_file.meta());
            const std::string miss = basalt::core::missing_shipped_profile(basalt::platform::install_root() + "/data/profiles", cli::shipped_profiles(key));
            if (!miss.empty()) return fatal_start_error(miss);
            const std::string prof = basalt::platform::install_root() + "/data/profiles/" + key + ".prof";
            if (!key.empty() && basalt::platform::file_size(prof, prof_bytes) && prof_bytes > 0) {
                o.expert_profile = prof;
                shipped_key = key;
            } else {
                // serving runs every window through the verifier, which reads the VRAM expert tier the profile fills
                if (o.serve)
                    return fatal_start_error("no expert profile for " + (key.empty() ? std::string("this model") : key + " (" + prof + ")") +
                                             ": serving fills the VRAM expert tier from one; pass --expert-profile FILE");
                basalt::log::info("basalt generate", "no expert profile for %s", key.empty() ? "this model" : key.c_str());
                if (o.resident_cpu_experts) {
                    basalt::log::error("basalt generate", "expert profile not found: %s; ship data/profiles with the engine "
                                       "(or pass --mmap-experts without --resident-experts)",
                                       key.empty() ? "the model names no architecture or layer and expert counts" : prof.c_str());
                    return 2;
                }
            }
        }
        if (!hc_fp8) {   // the 8-bit hyper-connection copies
            std::map<std::string, basalt::core::Hc8Copy> table;
            if (!basalt::core::hc8_read(srcs.hc8, table, merr)) {
                return fatal_start_error(o.model + ": " + merr);
            }
            basalt::core::hc8_set_table(std::move(table));
        }
        // the projections the pack holds as int8 copies (meta.dense_i8) or dense STQ-Trellis copies (meta.dense_stq)
        // are served from those, never from their GGUF blocks; a tensor holds one form, never both
        std::set<std::string> i8_names;
        if (const basalt::core::Json* di = model_file.meta().get("dense_i8"))
            if (const basalt::core::Json* t = di->get("tensors"))
                for (const auto& kv : t->members) i8_names.insert(kv.first);
        std::set<std::string> stq_names;
        if (const basalt::core::Json* ds = model_file.meta().get("dense_stq"))
            if (const basalt::core::Json* t = ds->get("tensors"))
                for (const auto& kv : t->members) {
                    if (i8_names.count(kv.first) != 0)
                        return fatal_start_error(o.model + ": " + kv.first +
                                                 " is in both meta.dense_i8 and meta.dense_stq; a projection holds one form");
                    stq_names.insert(kv.first);
                }
        std::set<std::string> served_names = i8_names;
        served_names.insert(stq_names.begin(), stq_names.end());
        // the prompt path's readers follow the forms the pack holds: int8 rows (dense_i8), dense STQ-Trellis rows
        // (dense_stq) or native GGUF blocks for the dense projections; FP8 rows (hc_fp8), int8 rows or BF16 matrices
        // for the hyper-connections
        const auto holds = [&](const char* tail) {
            for (const std::string& n : served_names)
                if (n.ends_with(tail)) return true;
            return false;
        };
        o.native_dense = !holds("attn_output.weight") && !holds("ssm_out.weight");
        o.hc_bf16 = !hc_fp8 && !holds("hc_attn_down.weight");
        basalt::core::NativeDense::set_served_elsewhere(std::move(served_names));
    }
    const basalt::core::PackFiles pack_files = basalt::core::PackFiles::from(srcs);
    const basalt::core::ExpertFiles expert_files = basalt::core::ExpertFiles::from(srcs);
    // the int8 projections by layer: each card holds its own layers' (the main load and each split stage place theirs);
    // the dense STQ-Trellis projections (meta.dense_stq) the same
    DenseI8 dense_i8;
    DenseStq dense_stq;
    {
        std::set<std::string> index_names;
        for_each_index_name(pack_files.index, [&](const std::string& n) { index_names.insert(n); });
        std::string i8err;
        if (!dense_i8.open(model_file.meta().get("dense_i8"), index_names, i8err)) return fatal_start_error(o.model + ": " + i8err);
        std::string stqerr;
        if (!dense_stq.open(model_file.meta().get("dense_stq"), index_names, stqerr)) return fatal_start_error(o.model + ": " + stqerr);
        o.dense_stq = !dense_stq.empty();
        if (o.dense_stq)
            dense_stq.prompt_bounds(0, INT64_MAX, true, o.dense_stq_max_in, o.dense_stq_max_out, o.dense_stq_max_ff);
    }
    // ---- two or more cards: what they do together is the user's gpu-mode (one card: nothing to choose, and no other card is
    // touched). Peer: the cards after the main one hold the expert tier and read prompt stages; split: they run the later
    // layers, cut by the shares once the weights' sizes are known (layer_plan).
    const bool split_mode = o.gpus.mode == basalt::program::GpuMode::Split;
    const bool tensor_mode = o.gpus.mode == basalt::program::GpuMode::Tensor;
    engine_local::TpPeer tp;
    if (dense_pack && o.gpus.mode != basalt::program::GpuMode::One)
        return fatal_start_error(o.model + " is a dense model: it runs on one GPU (--gpu-mode peer places experts, and layer split is not built for it yet)");
    if (tensor_mode) {
        if (o.gpus.cards.size() != 2)
            return fatal_start_error("gpu-mode tensor requires exactly 2 GPUs");
        if (!o.serve)
            return fatal_start_error("gpu-mode tensor runs Qwen4 with --serve");
        if (dense_i8.empty() || !basalt::core::hc_fp8_loaded())
            return fatal_start_error("gpu-mode tensor requires a pack with dense_i8 and hc_fp8 (e.g. Qwen4-35B-A3B-NVFP4)");
        if (!dense_stq.empty())
            return fatal_start_error("gpu-mode tensor does not support meta.dense_stq packs yet");
        tp.active = true;
        tp.dev = o.gpus.cards[1].device;
        // both halves run the main card's kernels: any two cards of the build's architecture
        for (const int d : {0, tp.dev}) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess ||
                !basalt::core::cuda_cc_is_ours(major, minor))
                return fatal_start_error("gpu-mode tensor: CUDA" + std::to_string(d) + " is sm_" +
                                         std::to_string(major * 10 + minor) + ", the build's kernels are " +
                                         basalt::core::cuda_cc_name() + " only");
        }
        // TP=2 holds 100% of experts across the 2 GPUs (50% each): adaptive swaps are not needed
        o.adapt_every = 0;
        o.adapt_swaps = 0;
        o.peer_adapt_swaps = 0;
    }
    // --diag-main-card-bits (the bitwise A/B against one card): a split card divides its kernels' work as the main card
    // (CUDA0) does, so a stage on a smaller card computes its bits. Otherwise every card plans by its own SM count
    if (split_mode && basalt::core::diagnostics().main_card_bits) basalt::core::plan_sms_device(0);
    if (o.gpus.mode == basalt::program::GpuMode::Peer) {
        o.peer_devices = o.gpus.peers();
        o.peer_device = o.peer_devices.front();
    }
    // the prompt-time layer split over the expert tier cards (PromptStage), every card a stage; with slots a read splits
    // only while no slot decodes
    bool split_want = o.serve && o.peer_device >= 1;
    // a stage reads its layers with the prompt kernels of the main card: a PEER_ADA build has an older card's kernels only for
    // the expert tier, so such a peer holds experts and no prompt layers
    for (const int d : o.peer_devices) {
        int major = 0, minor = 0;
        if (split_want && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
            !basalt::core::cuda_cc_is_ours(major, minor)) {
            basalt::core::log_prompt_split_off("basalt generate", "CUDA" + std::to_string(d) + " is sm_" +
                                                                      std::to_string(major * 10 + minor) +
                                                                      ", the prompt layers' kernels are " +
                                                                      basalt::core::cuda_cc_name() + " only");
            split_want = false;
        }
    }
    basalt::core::PeerExperts::set_min_scratch((size_t) basalt::kernels::moe_hit_grouped_scratch_bytes(basalt::kernels::cpu::MAXT * 10, basalt::kernels::cpu::H, basalt::kernels::cpu::FF));
    basalt::core::PeerExperts::set_capacity(64 * 10);   // a wide window's peer entries (64 rows of 10 routed experts)
    basalt::core::set_peer_portable(o.peer_device >= 1 || split_mode || tensor_mode);   // multi-GPU: the Portable flag on mapped host buffers only with a peer device (before any allocation)
    // the prompt chunk size from which every expert streams: a second card keeps its share of the shorter chunks.
    // TP=2 holds 100% of half-experts VRAM-resident on both GPUs (no peer streaming), so use 1024 (FP4_MIN_TOKENS)
    // to unlock the GPU-grouped TMA NVFP4 prefill kernel on every chunk >= 1024.
    basalt::prefill::Prefill::set_stream_all_min(tensor_mode ? 1024
                                                             : (o.peer_device >= 1 || split_mode ? basalt::prefill::Prefill::kStreamAllMinPeer
                                                                                                 : basalt::prefill::Prefill::kStreamAllMinDefault));
    if (o.serve && o.conversation_cache_disk_mib > 0 && o.conversation_cache_dir.empty()) {
        basalt::log::error("basalt", "--conversation-cache-disk-mib needs --conversation-cache-dir");
        return 2;
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        basalt::log::warn("basalt serve", "conversation caching is disabled by %s",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");
    // Layer split (gpu-mode split): the later stages run layers [K_i, K_i+1) on the cards after the main one, cut by the shared
    // driver (LayerSplit, model::SplitHooks) once the weights are sized (layer_plan), which also gives their devices.  KV
    // streaming and images run across a split, also with parking and slots: the in-engine encoder (--vision) lends the
    // main card's cache slots and gives them back before a window reads.  Parking saves every stage
    // (SavedConversation::stage_images).
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    LayerSplit split;
    bool split_same = false;   // both stages on one GPU, sharing everything: the hand-off's bit-exact A/B (--diag-gpu-same)
    if (o.gpus.diag_same && !split_mode) {
        basalt::log::error("basalt generate", "--diag-gpu-same needs gpu-mode split (and --diag-gpu-cut L, the layer the second stage starts at)");
        return 2;
    }
    if (split_mode) {
        if (!o.serve) {
            basalt::log::error("basalt generate", "gpu-mode split runs Qwen3.8-Flash-Next with --serve");
            return 2;
        }
        if (o.gpus.diag_same) {   // the split's reference: the same cut, the second stage on CUDA0 too, the second card untouched
            if (o.gpus.diag_cut < 2) {
                basalt::log::error("basalt generate", "--diag-gpu-same takes its cut from --diag-gpu-cut L, a layer from 2");
                return 2;
            }
            if (o.conversation_cache_mib > 0 && o.conversation_cache_slots > 0 && o.prompt_cache > 0) {
                basalt::log::error("basalt serve", "conversation parking does not support a layer split on one GPU (--diag-gpu-same); "
                                   "disable parking with --conversation-cache-mib 0");
                return 2;
            }
            split_same = true;
        }
    }
    bool multi_gpu = split_mode && !split_same;
    constexpr int kPairMib0 = serve::kPipeReserveMib;
    {   // the unset value is the model's default spare: Qwen4-35B-A3B's own where a full card fails an allocation (a
        // driver that pages device memory stalls well above the floor, so it keeps qwen4exp's)
        const bool a3b_default = a3b_pack && !basalt::platform::gpu_memory_pages();
        const basalt::program::VramReserve reserve = basalt::program::resolve_vram_reserve(
            o.vram_reserve_given, o.vram_reserve_mib,
            a3b_default ? basalt::models::kQwen4A3bReserve.mib : basalt::models::kQwen4expReserve.mib, vram_floor_mib());
        basalt::program::log_vram_reserve("basalt generate", reserve);
        o.vram_reserve_mib = reserve.mib;
    }
    if (const auto code = cli::resolve_model_options(o, multi_gpu)) return *code;
    // chain B for batch windows (batch > 1 takes no pair): on by rule, no flag. The first-card reserve is added here
    // and taken back by chain_b_off when the experts would not fit beside it.
    const PipeBatchStart pipe_start{o.serve, multi_gpu, o.gpus.cards.size(), o.batch, !o.mtp.empty() || !o.dflash2.empty(), !o.dmtp.empty(),
                                    o.reproducible, o.vision_in_engine, cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident)};
    bool pipe_batch_want = pipe_batch_wanted(pipe_start);
    if (const char* why = pipe_batch_off_reason(pipe_start)) basalt::log::info("basalt generate", "pipe batch: off: %s", why);
    if (pipe_batch_want) o.vram_reserve_mib += kPairMib0;
    if (o.serve) basalt::platform::watch_resident_ram(o.resident_cpu_experts, 0);
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            basalt::log::error("basalt generate", "a layer split across GPUs needs a model with an expert profile");
            return 2;
        }
        // A stage's prompt path borrows from that stage's own expert cache: the loan is the tail of the stage's own
        // cache (see `PfPart` in the serve block), and outside the prompt that tail is expert cache, so a large chunk
        // costs a stage nothing permanent.
    }
    if (const auto code = cli::prepare_input_options(o)) return *code;
    basalt::core::qsa_set_kv_int8(o.kv == "int8");
    basalt::core::qsa_set_kv_fp4(o.kv == "nvfp4");
    basalt::core::qsa_set_kv_hybrid(o.kv == "k8v4");   // K8V4: INT8 K + rotated Q4_0 V, 816 B/cell
    basalt::core::qsa_set_kv_k8v5(o.kv == "k8v5");     // K8V5: rotated Q8_0 K + rotated Q5_1 V, 928 B/cell
    // --spec past the window's rows is refused here, before prompt lookup's bonus and the auto-sized cache rewrite
    // o.spec: validate_generation_options alone would read the already-narrowed value and pass --spec 100.
    if (const char* reason = cli::spec_window_error(o)) {
        basalt::log::error("basalt generate", "%s", reason);
        return 2;
    }
    // streamed KV (resident minimum, --kv-disk staging) sizes on the windows the verifier will run, so set the
    // width before the flags that quote its minimum are validated.  The width is this engine pass's configuration:
    // the guard hands it back to the default for whatever starts next in the process, as memory_plan's does.
    basalt::core::qsa_set_kv_window_rows(cli::kv_stream_window_rows(o));
    struct KvWindowGuard {
        ~KvWindowGuard() { basalt::core::qsa_set_kv_window_rows(0); }
    } kv_window_guard;
    if (const auto code = cli::validate_kv_streaming(o)) return *code;
    if (const auto code = cli::validate_kv_disk(o, split_mode)) return *code;
    if (!o.kv_disk.empty()) o.conversation_cache_slots = 0;
    basalt::core::qsa_set_kv_resident(o.kv_resident);
    // a streamed context under the widened minimum still runs: the plan keeps the minimum, and the run says so once
    if (o.kv_resident > 0 && o.kv_resident < basalt::core::qsa_kv_resident_min())
        basalt::log::info("basalt generate", "--kv-resident %lld cells is under the %d-row window's %lld: the "
                                             "streamed layers keep %lld resident", (long long) o.kv_resident,
                          basalt::core::qsa_kv_window_rows(), (long long) basalt::core::qsa_kv_resident_min(),
                          (long long) basalt::core::qsa_kv_resident_min());
    basalt::core::qsa_set_kv_disk_dir(o.kv_disk);
    struct KvDiskDirGuard {
        ~KvDiskDirGuard() { basalt::core::qsa_set_kv_disk_dir(""); }
    } kv_disk_dir_guard;
    const bool no_spec = cli::normalize_speculation_options(o);
    basalt::core::layer_set_shared_early(true);
    {
        // the source tensors hold the PLE table (a pack without per-layer embeddings has neither it nor the layer's weights)
        try {
            const basalt::GgufModel model(o.native_shards);
            if (model.find("per_layer_token_embd.weight") == nullptr && model.find("blk.1.ple_key.weight") != nullptr) {
                basalt::log::error("basalt generate", "%s has no per_layer_token_embd.weight", o.model.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            basalt::log::error("basalt generate", "%s: %s", o.model.c_str(), e.what());
            return 2;
        }
    }
    basalt::kernels::RopeScaling rope_cfg;
    if (const auto code = cli::validate_generation_options(o, multi_gpu)) return *code;

    // **BEFORE ANYTHING ELSE.**  The CPU expert kernel is AVX-512 (VNNI + VBMI), so on a CPU without those features it
    // does not fail - it executes an illegal instruction at some unpredictable token.  Refusing at second zero is the
    // whole point of this check.
    // ... and nothing runs on a CPU without AVX2: every CPU expert kernel is AVX2 at least (the AVX-512 ones are
    // chosen above it), and so is ggml-cpu, which the native pack's layout load initializes next.  Refused here, by name, rather than an illegal instruction in the first expert.
    if (!basalt::kernels::cpu::cpu_kernels_ok()) {
        basalt::log::error("basalt generate", "this CPU (%s) does not support %s, which this engine's "
                             "CPU expert kernels need",
                     basalt::kernels::cpu::cpu_name().c_str(),
                     basalt::platform::kArm64 ? "NEON with the Armv8.2 dot product" : "AVX2 with FMA and F16C");
        return 2;
    }

    std::string err;
    // Where the experts live.  The model keeps every quantized tensor in its GGUF form, so its experts run in verify
    // windows only (--spec) and its dense projections, head and embedding come from the source tensors.
    {
        basalt::core::ModelGeometry g0;
        try {
            const basalt::GgufFile pack_meta(o.native_shards.front());
            const std::string refused = geometry_from_meta(pack_meta, g0);
            if (!refused.empty()) return fatal_start_error(o.model + ": " + refused);
            select_shape(g0);
        } catch (const std::exception& e) {
            return fatal_start_error(o.model + ": " + e.what());
        }
        if (g0.dense()) {   // no experts: an empty layout, and none of the checks and the report below
            basalt::kernels::cpu::expert_layout_none(g0.n_layers);
            basalt::log::info("basalt generate", "dense model: %lld layers, feed-forward width %lld, no experts", (long long) g0.n_layers,
                              (long long) g0.n_ff);
        }
        std::vector<uint8_t> text;
        bool layout_ok = g0.dense() || (basalt::core::read_range(srcs.experts_layout, text, err) &&
                         basalt::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), g0.n_layers,
                                                                       g0.n_expert, err, g0.n_embd, g0.n_ff));
        if (!layout_ok) {
            return fatal_start_error(err);
        }
        if (!shipped_key.empty())
            o.expert_profile = basalt::platform::install_root() + "/data/profiles/" +
                               cli::default_profile(shipped_key, o.gpus.mode == basalt::program::GpuMode::One,
                                                    basalt::kernels::cpu::expert_layout());
        // Every layer's formats must have GPU expert kernels and a prompt-path dequantizer, checked here, before
        // anything is allocated: an unsupported type would otherwise fail from inside the first verify window or leave
        // the prompt path's fp16 buffer unwritten.
        const auto& lay = basalt::kernels::cpu::expert_layout();
        auto is_exl3_fam = [](int t) {
            return basalt::kernels::cpu::exl3_supported(t) || basalt::kernels::cpu::stq_pair_supported(t);
        };
        bool exl3_peer = false;   // an EXL3/STQ pack beside a peer: said once after the loop
        bool exl3_mixed_peer = false;   // a mixed-rate EXL3/STQ pack beside a peer: its decode stays host-planned
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            // the EXL3 / STQ-PAIR1 types are covered by exl3_expert_supported only: the other models' checks must not
            // accept them (native_fmt: gate, up and down are all EXL3/STQ or none)
            const bool exl3 = is_exl3_fam(f.gu_type);
            if (!(exl3 ? basalt::kernels::exl3_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                       : basalt::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type))) {
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s%s%s/%s (ggml types %d/%d/%d), which "
                                               "this engine has no GPU kernels for: format not supported for decode",
                              (long long) l, basalt::ggml_type_name((uint32_t) f.gu_type),
                              f.up_type != f.gu_type ? "+" : "",
                              f.up_type != f.gu_type ? basalt::ggml_type_name((uint32_t) f.up_type) : "",
                              basalt::ggml_type_name((uint32_t) f.d_type), f.gu_type, f.up_type, f.d_type);
                return fatal_start_error(msg);
            }
            if (lay.has_per_expert(l)) {
                // v8: per-expert mixed rates in qwen4exp require all experts on that layer to be STQ-PAIR1
                // (covered by exl3_expert_grouped_v8_dev) or uniform plain types matching the layer line.
                for (int64_t e = 0; e < lay.n_expert; ++e) {
                    const int gt = lay.gu_type(l, e), dt = lay.d_type(l, e), ut = lay.up_type(l, e);
                    if (exl3) {
                        if (!basalt::kernels::cpu::stq_pair_supported(gt) || !basalt::kernels::cpu::stq_pair_supported(dt) ||
                            ut != gt || !basalt::kernels::exl3_expert_supported(gt, dt, f.n_embd, f.n_ff)) {
                            char msg[224];
                            std::snprintf(msg, sizeof msg,
                                          "layer %lld expert %lld: v8 per-expert EXL3/STQ layers require STQ-PAIR1 rates "
                                          "(got %s/%s, up %s)",
                                          (long long) l, (long long) e, basalt::ggml_type_name((uint32_t) gt),
                                          basalt::ggml_type_name((uint32_t) dt), basalt::ggml_type_name((uint32_t) ut));
                            return fatal_start_error(msg);
                        }
                    } else if (gt != f.gu_type || dt != f.d_type || ut != f.up_type ||
                               lay.blob_size(l, e) != lay.blob_bytes(l)) {
                        char msg[224];
                        std::snprintf(msg, sizeof msg,
                                      "layer %lld expert %lld: non-STQ v8 per-expert types or blob sizes must match the layer line",
                                      (long long) l, (long long) e);
                        return fatal_start_error(msg);
                    }
                }
            }
            if ((split_mode || tensor_mode) && exl3) {   // peer decode runs the v8 dispatch; split and tensor have no EXL3 path yet
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s/%s: EXL3/STQ experts do not run in a layer "
                                               "split or tensor mode (use --gpu-mode peer instead)",
                              (long long) l, basalt::ggml_type_name((uint32_t) f.gu_type),
                              basalt::ggml_type_name((uint32_t) f.d_type));
                return fatal_start_error(msg);
            }
            if (o.peer_device >= 1 && exl3) {
                exl3_peer = true;
                exl3_mixed_peer = exl3_mixed_peer || lay.has_per_expert((int) l);
            }
            if (split_mode && f.gu_type == 46) {   // peer mode covers decode; layer split still requires one GPU
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are MXFP8: layer split runs on one GPU only "
                                               "(use --gpu-mode peer instead of split)", (long long) l);
                return fatal_start_error(msg);
            }
            // Q6_K experts run on the fast kernels only (decode-once grouped / device-planned tail, MMQ prefill, CPU
            // dot): a pair or shape outside them is refused rather than routed to a general path.
            if ((f.gu_type == 14 || f.d_type == 14) &&
                (!basalt::kernels::dec_moe_formats_ok(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type,
                                                      o.peer_device >= 1 || split_mode) ||
                 !basalt::prefill::mmq::fits(f.gu_type, 2 * f.n_ff) || !basalt::prefill::mmq::fits(f.d_type, f.n_embd))) {
                char msg[224];
                std::snprintf(msg, sizeof msg, "layer %lld's experts are %s/%s: Q6_K experts have fast kernels only "
                                               "for the covered pairs and shapes",
                              (long long) l, basalt::ggml_type_name((uint32_t) f.gu_type),
                              basalt::ggml_type_name((uint32_t) f.d_type));
                return fatal_start_error(msg);
            }
        }
        if (exl3_peer) {
            if (exl3_mixed_peer)
                basalt::log::info("basalt generate", "EXL3/STQ mixed-rate experts with a peer: the device-planned MoE tail "
                                     "is off, so decode runs the host-planned tail and the peer computes its experts");
            // a split's stages compute their layers on the tier cards, which have no prompt path for EXL3/STQ experts:
            // the prompt stays whole on the main card
            if (split_want) {
                basalt::core::log_prompt_split_off("basalt generate", "EXL3/STQ experts have no prompt path on the tier cards");
                split_want = false;
            }
        }
        // one line per run of layers with the same formats: the kernels each decode and prefill path uses
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size();) {
            const auto& f = lay.fmt[(size_t) l];
            int64_t e = l;
            while (e + 1 < (int64_t) lay.fmt.size() && lay.fmt[(size_t) e + 1].gu_type == f.gu_type &&
                   lay.fmt[(size_t) e + 1].up_type == f.up_type && lay.fmt[(size_t) e + 1].d_type == f.d_type)
                ++e;
            // a layer whose up rows have their own type shows both: gate+up/down
            const bool mixed = f.up_type != f.gu_type;
            // MXFP8 at 2048 x 512: the tensor-core tiles on the GPU in every window, the FP8 block-scaled products in
            // the prompt path
            const bool mx8 = f.gu_type == 46 && f.up_type == 46 && f.d_type == 46 && f.n_embd == 2048 && f.n_ff == 512;
            const bool stq_pf = basalt::kernels::cpu::stq_pair_supported(f.gu_type) &&
                                basalt::kernels::cpu::stq_pair_supported(f.up_type) &&
                                basalt::kernels::cpu::stq_pair_supported(f.d_type) &&
                                f.n_embd % 128 == 0 && f.n_ff % 128 == 0;
            const bool xl_mixed = lay.has_per_expert((int) l) && (o.peer_device >= 1 || split_mode);
            const bool tail = basalt::kernels::dec_moe_layer_ok(f, o.peer_device >= 1 || split_mode) && !xl_mixed;
            basalt::log::info("basalt generate", "experts %s%s%s/%s, layers %lld-%lld: decode %s, prefill %s, CPU tier dot",
                         basalt::ggml_type_name((uint32_t) f.gu_type), mixed ? "+" : "",
                         mixed ? basalt::ggml_type_name((uint32_t) f.up_type) : "",
                         basalt::ggml_type_name((uint32_t) f.d_type), (long long) l, (long long) e,
                         mx8 ? (tail ? "device-planned tail + tensor-core tiles" : "tensor-core tiles")
                             : tail ? "device-planned tail + grouped kernels" : "grouped kernels",
                         mx8 ? "MXFP8 tensor cores"
                             : stq_pf ? "fused FP16 block-MMA"
                             : basalt::prefill::mmq::fits(f.gu_type, 2 * f.n_ff) && basalt::prefill::mmq::fits(f.up_type, 2 * f.n_ff) &&
                                       basalt::prefill::mmq::fits(f.d_type, f.n_embd)
                                   ? "MMQ" : "dequant GEMM");
            l = e + 1;
        }
    }
    // The PCIe share of the missed experts.  The GPU's SMs read that share over the link (the copy kernel), so on a
    // slower link it must shrink or the window waits for it.  The real H2D bandwidth is probed once; at x16 rates
    // the default stays.
    double main_link_gbps = 0;   // the probed host->device bandwidth
    if (o.diag_fixed_experts) {   // a prompt's missed experts over PCIe on the GPU, no CPU rows (the windows: serve/verify)
        o.pcie_frac = 1.0;
        o.prefill_cpu_share = 0.0;
    }
    if (dense_pack) o.pcie_frac = 0.0;   // no experts to share over the link
    if (o.pcie_frac < 0.0) {
        // The probe needs an idle H2D link. Read the block drafter into ordinary host
        // memory beside it, before any device uploads or free-VRAM measurements.
        std::future<bool> read;
        if (!o.dmtp.empty() && o.spec >= 2 && !o.reproducible) {
            read = std::async([&] {
                auto data = std::make_shared<std::vector<uint8_t>>();
                if (!basalt::core::read_range(srcs.dmtp, *data, err)) return false;
                srcs.dmtp.held = std::move(data);
                return true;
            });
        }
        const double base = 0.55;
        std::string how;
        // Host reads also consume memory bandwidth. Keep the final sample uncontended.
        const double bw = read.valid() ? link_gbps(false, &how, [&] { read.wait(); }) : link_gbps(o.reproducible, &how);
        if (read.valid() && !read.get()) return fatal_start_error(err);
        main_link_gbps = bw;
        if (bw > 0.0) {
            o.pcie_frac = pcie_frac_for_gbps(bw, base);
            basalt::log::info("basalt generate", "PCIe probe: %.1f GB/s host->device (%s) -> pcie_frac %.2f "
                                 "(default %.2f)", bw, how.c_str(), o.pcie_frac, base);
        } else {
            o.pcie_frac = base;
            basalt::log::warn("basalt generate", "PCIe probe failed -> pcie_frac default %.2f", base);
        }
    }
    // a server on one card: the adaptive round's swaps follow the probed link (their copies share it with the windows)
    if (o.serve && !o.adapt_swaps_given && !(o.peer_device >= 1 || split_mode || tensor_mode) && main_link_gbps > 0.0) {
        const int swaps = adapt_swaps_for_gbps(main_link_gbps, o.adapt_swaps, 8);
        if (swaps != o.adapt_swaps)
            basalt::log::info("basalt generate", "adaptive tier: at most %d swaps a round (%.1f GB/s link)", swaps, main_link_gbps);
        o.adapt_swaps = swaps;
    }
    // one card: the chunk size from which every expert streams follows the probed link (a second card keeps its own)
    if (!(o.peer_device >= 1 || split_mode || tensor_mode) && main_link_gbps > 0.0) {
        const int64_t sam = stream_all_min_for_gbps(main_link_gbps, basalt::prefill::Prefill::kStreamAllMinDefault,
                                                    basalt::prefill::Prefill::kStreamAllMinCap);
        basalt::prefill::Prefill::set_stream_all_min(sam);
        if (sam != basalt::prefill::Prefill::kStreamAllMinDefault)
            basalt::log::info("basalt generate", "prompt chunks stream every expert from %lld tokens on (%.1f GB/s link)",
                              (long long) sam, main_link_gbps);
    }
    if (!dense_pack && basalt::platform::kX86 && !basalt::kernels::cpu::cpu_avx512_ok())
        basalt::log::warn("basalt generate", "full AVX-512 expert support is unavailable (requires VNNI and VBMI among "
                          "other extensions). CPU experts default to %s. Some kernels may still use AVX-512",
                          basalt::kernels::cpu::cpu_avx2_ok() ? "AVX2" : "ggml-cpu vec_dot (no AVX2)");

    context.o = &o;
    context.ppl_base = &ppl_base;
    context.ppl_out = &ppl_out;
    context.chosen_cards = &chosen_cards;
    context.srcs = &srcs;
    context.model_file = &model_file;
    context.pack_files = &pack_files;
    context.expert_files = &expert_files;
    context.split_want = &split_want;
    context.split_at = &split_at;
    context.split_devs = &split_devs;
    context.split_same = &split_same;
    context.split = &split;
    context.tp = &tp;
    context.dense_i8 = &dense_i8;
    context.dense_stq = &dense_stq;
    context.multi_gpu = &multi_gpu;
    context.pipe_batch_want = &pipe_batch_want;
    context.kPairMib0 = &kPairMib0;
    context.no_spec = &no_spec;
    context.rope_cfg = &rope_cfg;
    context.err = &err;
    context.main_link_gbps = &main_link_gbps;
    return basalt::models::qwen4exp::generate::model(context);
}

}  // namespace basalt::models::qwen4exp
