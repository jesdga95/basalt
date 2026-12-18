// tests/program/flag_dump.cpp - what an argument list parses to: `flag_dump ARCH [args...]` runs the engine's argument
// parser for the model ARCH (`-`: no model) and prints its exit code and every option field, one `name=value` line
// each, so two builds of the parser can be compared on the same arguments. A value the parser refuses ends the
// process the way the engine's start would (an error line on stderr and exit code 2).
#include "arguments.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"
#if BASALT_MODEL_QWEN4EXP
#include "basalt/models/qwen4exp/options.hpp"
#endif
#if BASALT_MODEL_INKLING2
#include "models/inkling2/dflash2.hpp"
#endif

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using basalt::program::CommonOptions;

[[maybe_unused]] void put(const char* name, bool v) { std::printf("%s=%s\n", name, v ? "true" : "false"); }
[[maybe_unused]] void put(const char* name, int v) { std::printf("%s=%d\n", name, v); }
[[maybe_unused]] void put(const char* name, int64_t v) { std::printf("%s=%" PRId64 "\n", name, v); }
[[maybe_unused]] void put(const char* name, uint64_t v) { std::printf("%s=%" PRIu64 "\n", name, v); }
[[maybe_unused]] void put(const char* name, float v) { std::printf("%s=%.9g\n", name, (double) v); }
[[maybe_unused]] void put(const char* name, double v) { std::printf("%s=%.17g\n", name, v); }
[[maybe_unused]] void put(const char* name, const std::string& v) { std::printf("%s=\"%s\"\n", name, v.c_str()); }
[[maybe_unused]] void put(const char* name, basalt::kernels::cpu::PoolAffinity v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, CommonOptions::ScriptFilter v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, CommonOptions::ConversationEviction v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, CommonOptions::ConversationParkMode v) { put(name, (int) v); }
[[maybe_unused]] void put(const char* name, const std::pair<std::string, float>& v) {
    put((std::string(name) + ".file").c_str(), v.first);
    put((std::string(name) + ".scale").c_str(), v.second);
}
template <class T>
[[maybe_unused]] void put(const char* name, const std::vector<T>& v) {
    std::printf("%s=[%zu]\n", name, v.size());
    for (size_t i = 0; i < v.size(); ++i) put((std::string(name) + "." + std::to_string(i)).c_str(), v[i]);
}
[[maybe_unused]] void put(const char* name, const std::map<std::string, double>& v) {
    std::printf("%s=[%zu]\n", name, v.size());
    for (const auto& [key, value] : v) put((std::string(name) + "." + key).c_str(), value);
}

void dump_common(const CommonOptions& o) {
    put("model", o.model); put("tokens", o.tokens); put("max_new", o.max_new);
    put("max_context", o.max_context); put("stall_seconds", o.stall_seconds); put("greedy", o.greedy);
    put("seed", o.seed); put("top_k", o.top_k); put("top_p", o.top_p);
    put("temperature", o.temperature); put("native_shards", o.native_shards); put("pool_workers", o.pool_workers);
    put("pool_affinity", o.pool_affinity); put("resident_budget", o.resident_budget); put("expert_cache", o.expert_cache);
    put("peer_reserve_mib", o.peer_reserve_mib); put("no_prompt_skip", o.no_prompt_skip); put("kv", o.kv);
    put("peer_reserve_given", o.peer_reserve_given);
    put("kv_resident", o.kv_resident); put("ple_io", o.ple_io); put("diag_rows", o.diag_rows);
    put("diag_gpu_cut", o.diag_gpu_cut); put("expert_profile", o.expert_profile); put("vram_reserve_mib", o.vram_reserve_mib);
    put("vram_reserve_given", o.vram_reserve_given); put("grammar", o.grammar); put("script_filter", o.script_filter);
    put("more_samplers", o.more_samplers); put("kv_floor", o.kv_floor); put("batch", o.batch);
    put("max_running", o.max_running); put("resident_budget_given", o.resident_budget_given); put("pool_affinity_given", o.pool_affinity_given);
    put("pool_workers_given", o.pool_workers_given); put("stop_eos", o.stop_eos); put("ram_reserve_mib", o.ram_reserve_mib);
    put("eos_ids", o.eos_ids); put("gpu", o.gpu); put("gpu_mode", o.gpu_mode);
    put("gpu_share", o.gpu_share); put("gpu_plan", o.gpu_plan); put("arch", o.arch);
    put("ppl_base", o.ppl_base); put("ppl_out", o.ppl_out); put("spec", o.spec);
    put("spec_given", o.spec_given); put("suffix_draft", o.suffix_draft); put("mtp_max_t", o.mtp_max_t);
    put("reproducible", o.reproducible); put("spec_oracle", o.spec_oracle); put("draft_experts", o.draft_experts);
    put("drafter_device", o.drafter_device); put("diag_teacher", o.diag_teacher); put("diag_tier_frozen", o.diag_tier_frozen);
    put("diag_sleep_refuse", o.diag_sleep_refuse);
    put("diag_dump", o.diag_dump); put("diag_tier_ram", o.diag_tier_ram); put("diag_tier_vram", o.diag_tier_vram);
    put("diag_serial_prompt", o.diag_serial_prompt); put("diag_logits", o.diag_logits); put("diag_batch_check", o.diag_batch_check);
    put("diag_gpu_check", o.diag_gpu_check); put("diag_gpu_same", o.diag_gpu_same); put("diag_gpu_trace", o.diag_gpu_trace);
    put("diag_gpu_ref", o.diag_gpu_ref); put("images", o.images); put("image_at", o.image_at);
    put("image_pad_given", o.image_pad_given); put("image_pad_id", o.image_pad_id); put("video_pad_id", o.video_pad_id);
    put("serve", o.serve); put("generates", o.generates); put("vision", o.vision);
    put("vision_in_engine", o.vision_in_engine); put("prompt_cache", o.prompt_cache); put("checkpoint_pool_mib", o.checkpoint_pool_mib);
    put("conversation_cache_prefault_mib", o.conversation_cache_prefault_mib); put("conversation_cache_mib", o.conversation_cache_mib); put("conversation_cache_slots", o.conversation_cache_slots);
    put("conversation_cache_min_free_mib", o.conversation_cache_min_free_mib); put("conversation_cache_min_tokens", o.conversation_cache_min_tokens); put("conversation_cache_disk_min_tokens", o.conversation_cache_disk_min_tokens);
    put("conversation_cache_dir", o.conversation_cache_dir); put("conversation_cache_disk_mib", o.conversation_cache_disk_mib); put("conversation_cache_disk_queue_mib", o.conversation_cache_disk_queue_mib);
    put("conversation_cache_eviction", o.conversation_cache_eviction); put("conversation_cache_park_mode", o.conversation_cache_park_mode); put("prompt_cache_root", o.prompt_cache_root); put("turn_token", o.turn_token);
    put("turn_token_given", o.turn_token_given); put("reply_role_token", o.reply_role_token); put("system_role_token", o.system_role_token);
    put("tail_role_token", o.tail_role_token);
    put("rope.type", o.rope.type); put("rope.scale", o.rope.scale); put("rope.freq_base", o.rope.freq_base);
    put("rope.freq_scale", o.rope.freq_scale); put("rope.orig_ctx", o.rope.orig_ctx); put("rope.ext_factor", o.rope.ext_factor);
    put("rope.attn_factor", o.rope.attn_factor); put("rope.beta_fast", o.rope.beta_fast); put("rope.beta_slow", o.rope.beta_slow);
    put("route.tail_skip", o.route.tail_skip); put("route.prior", o.route.prior);
    std::printf("lossy=[%zu]\n", o.lossy.size());
    for (size_t i = 0; i < o.lossy.size(); ++i)
        std::printf("lossy.%zu=\"%s\" \"%s\"\n", i, o.lossy[i].flag.c_str(), o.lossy[i].effect.c_str());
}

#if BASALT_MODEL_QWEN4EXP
void dump_qwen4exp(const basalt::models::qwen4exp::Options& o) {
    put("qwen4exp.native_dense", o.native_dense); put("qwen4exp.hc_bf16", o.hc_bf16); put("qwen4exp.window_rows", o.window_rows);
    put("qwen4exp.window_graph_bytes", o.window_graph_bytes); put("qwen4exp.first_request_bytes", o.first_request_bytes); put("qwen4exp.ple_row_cache", o.ple_row_cache);
    put("qwen4exp.ple_inflight", o.ple_inflight); put("qwen4exp.ple_delay_us", o.ple_delay_us); put("qwen4exp.dump_residual", o.dump_residual);
    put("qwen4exp.dump_mixed", o.dump_mixed); put("qwen4exp.dump_routing", o.dump_routing); put("qwen4exp.no_capture", o.no_capture);
    put("qwen4exp.no_pool", o.no_pool); put("qwen4exp.stage_timing", o.stage_timing); put("qwen4exp.graph_only", o.graph_only);
    put("qwen4exp.gpu_only_full", o.gpu_only_full); put("qwen4exp.mmap_experts", o.mmap_experts); put("qwen4exp.shared_expert_arena", o.shared_expert_arena);
    put("qwen4exp.resident_cpu_experts", o.resident_cpu_experts); put("qwen4exp.resident_pin", o.resident_pin); put("qwen4exp.resident_headroom", o.resident_headroom);
    put("qwen4exp.resident_soft", o.resident_soft); put("qwen4exp.resident_cpu_explicit", o.resident_cpu_explicit); put("qwen4exp.peer_adapt_swaps", o.peer_adapt_swaps);
    put("qwen4exp.peer_exclusive", o.peer_exclusive); put("qwen4exp.expert_profile_save", o.expert_profile_save); put("qwen4exp.expert_profile_save_min", o.expert_profile_save_min);
    put("qwen4exp.gpu_stages", o.gpu_stages); put("qwen4exp.stats", o.stats); put("qwen4exp.vram_elastic", o.vram_elastic);
    put("qwen4exp.vram_segment_mib", o.vram_segment_mib); put("qwen4exp.prefill_chunk", o.prefill_chunk); put("qwen4exp.prefill_auto", o.prefill_auto);
    put("qwen4exp.prefill_given", o.prefill_given); put("qwen4exp.prefill_auto_max", o.prefill_auto_max); put("qwen4exp.prefill_auto_fit", o.prefill_auto_fit);
    put("qwen4exp.prefill_until", o.prefill_until); put("qwen4exp.dump_final_r", o.dump_final_r); put("qwen4exp.relaxed_drafting", o.relaxed_drafting);
    put("qwen4exp.relax_special_from", o.relax_special_from); put("qwen4exp.relax_call_open", o.relax_call_open); put("qwen4exp.relax_call_close", o.relax_call_close);
    put("qwen4exp.spec_corrupt", o.spec_corrupt); put("qwen4exp.mtp", o.mtp); put("qwen4exp.dflash2", o.dflash2);
    put("qwen4exp.dmtp", o.dmtp); put("qwen4exp.drafter", o.drafter); put("qwen4exp.dmtp_weights", o.dmtp_weights);
    put("qwen4exp.mtp_window", o.mtp_window); put("qwen4exp.pcie_frac", o.pcie_frac); put("qwen4exp.adapt_every", o.adapt_every);
    put("qwen4exp.adapt_every_given", o.adapt_every_given); put("qwen4exp.peer_exclusive_given", o.peer_exclusive_given); put("qwen4exp.adapt_decay", o.adapt_decay);
    put("qwen4exp.adapt_decay_set", o.adapt_decay_set); put("qwen4exp.prefill_cpu_share", o.prefill_cpu_share); put("qwen4exp.diag_fixed_experts", o.diag_fixed_experts);
    put("qwen4exp.peer_device", o.peer_device); put("qwen4exp.peer_devices", o.peer_devices); put("qwen4exp.adapt_swaps", o.adapt_swaps);
    put("qwen4exp.adapt_swaps_given", o.adapt_swaps_given); put("qwen4exp.short_read", o.short_read); put("qwen4exp.cvec_files", o.cvec_files);
    put("qwen4exp.cvec_first", o.cvec_first); put("qwen4exp.cvec_last", o.cvec_last); put("qwen4exp.cvec_mode", o.cvec_mode);
    put("qwen4exp.cvec_single", o.cvec_single); put("qwen4exp.decensor.spec", o.decensor.spec);
    put("qwen4exp.decensor.cache_dir", o.decensor.cache_dir); put("qwen4exp.decensor.strength", o.decensor.strength);
    put("qwen4exp.decensor.layer_start", o.decensor.layer_start); put("qwen4exp.decensor.layer_end", o.decensor.layer_end);
    put("qwen4exp.prompt_cache_every", o.prompt_cache_every);
}
#endif

void dump_globals() {
    const basalt::core::Diag& d = basalt::core::diagnostics();
    put("diag.profile", d.profile); put("diag.wait_stats", d.wait_stats); put("diag.decode_timing", d.decode_timing);
    put("diag.gap_warnings", d.gap_warnings); put("diag.gap_warnings_bar_ms", d.gap_warnings_bar_ms); put("diag.gap_warnings_all", d.gap_warnings_all);
    put("diag.trace_ring_s", d.trace_ring_s); put("diag.trace_dir", d.trace_dir); put("diag.trace_gap_ms", d.trace_gap_ms);
    put("diag.draft_log", d.draft_log); put("diag.zero_doorbell", d.zero_doorbell); put("diag.main_card_bits", d.main_card_bits);
    put("diag.exp", d.exp); put("diag.exp_case", d.exp_case);
#if BASALT_MODEL_INKLING2
    put("inkling2.draft_vocab", basalt::models::inkling2::dflash2_vocab_file());
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: flag_dump ARCH|- [engine arguments...]\n");
        return 64;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    basalt::models::register_builtin_models();
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (std::strcmp(argv[1], "-") != 0) {
        adapter = basalt::model::find_adapter(argv[1]);
        if (adapter == nullptr) {
            std::fprintf(stderr, "flag_dump: this build has no model %s\n", argv[1]);
            return 64;
        }
    }
    std::unique_ptr<CommonOptions> o = adapter != nullptr ? adapter->make_options() : std::make_unique<CommonOptions>();
    if (adapter != nullptr) o->arch = adapter->arch();
    std::vector<char*> args = {argv[0]};
    for (int i = 2; i < argc; ++i) args.push_back(argv[i]);
    const std::optional<int> code = basalt::program::cli::parse_options((int) args.size(), args.data(), *o, adapter);
    if (code) std::printf("code=%d\n", *code);
    else std::printf("code=none\n");
    dump_common(*o);
#if BASALT_MODEL_QWEN4EXP
    if (const auto* q = dynamic_cast<const basalt::models::qwen4exp::Options*>(o.get())) dump_qwen4exp(*q);
#endif
    dump_globals();
    return code ? *code : 0;
}
