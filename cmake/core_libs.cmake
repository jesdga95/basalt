# cmake/core_libs.cmake - the planner, the GPU runtime (core), the shared kernels, the expert tiers and the engine tests beside them.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- plan ----------------------------------------------------------
# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand. `platform` prints its refusals.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE platform warnings)

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-plan src/models/qwen4exp/plan/plan_main.cpp)
target_link_libraries(basalt-plan PRIVATE plan)
endif()

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- trace (profiler ranges) ------------------------------------------
# The one file with the NVTX headers, which compile the whole library into every file that includes them.
add_library(trace STATIC src/core/trace.cpp)
target_include_directories(trace PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(trace PUBLIC warnings ${CMAKE_DL_LIBS})
if(BASALT_NVTX AND BASALT_NVTX_INCLUDE_DIR)
  target_compile_definitions(trace PRIVATE BASALT_NVTX=1)
  target_include_directories(trace SYSTEM PRIVATE ${BASALT_NVTX_INCLUDE_DIR})
  if(WIN32)   # the NVTX headers include <windows.h>
    target_compile_definitions(trace PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
endif()

# ---- core_host (the parts of core that need no GPU runtime) -----------
add_library(core_host STATIC src/core/conversation_buffer.cpp src/core/conversation_cache.cpp src/core/conversation_memory.cpp
                             src/core/conversation_pool.cpp src/core/conversation_prefault.cpp src/core/diag.cpp
                             src/core/kv_floor.cpp src/core/load_progress.cpp src/core/protocol.cpp src/core/tier_policy.cpp)
target_include_directories(core_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(core_host PUBLIC platform warnings)

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/card_link_probe.cu src/core/ram_load.cpp src/core/shared_ram.cpp src/core/ram_table.cpp src/core/vmm.cpp src/core/kv_reservoir.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/file_reads.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/host_range_lock.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp
                             src/core/cell_copy.cpp src/core/gpu_mem_info.cpp src/core/pdl.cpp src/core/window_sync.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC core_host model_file artifact platform trace warnings ${_gpu_runtime_target})

add_executable(basalt-device src/models/qwen4exp/plan/device_main.cpp)
target_link_libraries(basalt-device PRIVATE core)
basalt_ship_to_bin(basalt-device)   # basalt-bench measures host-to-device speed through it; an unpacked release needs it beside the bench

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-load src/models/qwen4exp/plan/load_main.cpp)
target_link_libraries(basalt-load PRIVATE core kernels)
basalt_embed_manifest(basalt-load)
endif()

# Peer-tier compilation: the expert-window decode kernels, the peer prefill mmq/iota kernels and the
# small utility kernels that run on the peer card additionally compile for sm_89 (Ada) or sm_86/sm_80 (Ampere),
# so a non-Blackwell card can serve as the expert tier. Both options may be on at once. Must be set
# BEFORE the targets that compile these files are defined.
set(BASALT_PEER_ARCH_FLAGS "")
if(PEER_ADA)
  add_compile_definitions(BASALT_PEER_ADA=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_89,code=sm_89")
endif()
if(PEER_AMPERE)
  add_compile_definitions(BASALT_PEER_AMPERE=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")
endif()
if(BASALT_PEER_ARCH_FLAGS)
  set_source_files_properties(
    src/core/device.cu
    src/core/region_copy.cu
    src/core/card_link_probe.cu
    src/prefill/mmq/quantize_swiglu.cu
    src/models/qwen4exp/kernels/dec_moe.cu
    src/models/qwen4exp/kernels/dec_moe_peer.cu
    src/models/qwen4exp/kernels/dec_moe_peer_mix.cu
    src/models/qwen4exp/kernels/dec_moe_peer_exl3.cu
    tests/models/qwen4exp/kernels/dec_moe_peer_math.cu
    src/prefill/moe_mmq.cu
    src/prefill/mmq/mmq_host.cu
    src/prefill/mmq/mmq_fixup.cu
    src/prefill/mmq/quantize.cu
    src/prefill/mmq/instances/mmq_q2_0.cu
    src/prefill/mmq/instances/mmq_iq1_s.cu
    src/prefill/mmq/instances/mmq_iq1_m.cu
    src/prefill/mmq/instances/mmq_iq2_xxs.cu
    src/prefill/mmq/instances/mmq_iq2_xs.cu
    src/prefill/mmq/instances/mmq_iq2_s.cu
    src/prefill/mmq/instances/mmq_iq3_xxs.cu
    src/prefill/mmq/instances/mmq_iq3_s.cu
    src/prefill/mmq/instances/mmq_iq4_nl.cu
    src/prefill/mmq/instances/mmq_mxfp4.cu
    src/prefill/mmq/instances/mmq_iq4_xs.cu
    src/prefill/mmq/instances/mmq_q8_0.cu
    src/prefill/mmq/instances/mmq_q5_0.cu
    src/prefill/mmq/instances/mmq_q5_1.cu
    src/prefill/mmq/instances/mmq_q2_k.cu
    src/prefill/mmq/instances/mmq_q3_k.cu
    src/prefill/mmq/instances/mmq_q4_k.cu
    src/prefill/mmq/instances/mmq_q5_k.cu
    src/prefill/mmq/instances/mmq_q6_k.cu
    src/prefill/mmq/instances/mmq_nvfp4.cu   # NVFP4 experts on the peer (integer per-16-scale dot, no FP4 tensor cores)
    src/kernels/cuda/iq_kernels.cu
    src/kernels/cuda/iq_grouped_down.cu
    src/kernels/cuda/iq_mmvq.cu
    src/kernels/cuda/expert_plan.cu
    src/models/mistral5/kernels/peer.cu   # a decode window's exchange with a second card, whose chain runs these
    src/kernels/cuda/exl3_kernels.cu
    src/kernels/cuda/exl3_pair_rates.cu
    src/kernels/cuda/exl3_pair_w4.cu
    src/kernels/cuda/exl3_pair_w5.cu
    src/kernels/cuda/exl3_pair_w6.cu
    src/kernels/cuda/exl3_pair_w8.cu
    src/kernels/cuda/quantize_act.cu
    src/kernels/cuda/wait_abort.cu
    src/kernels/cuda/sampler.cu
    src/kernels/cuda/elementwise.cu
    src/models/deepseek41/prefill_ffn.cu   # swiglu_split_clamped: the activation of DeepSeek's peer prompt share
    src/models/hy4flash/kernels/ops.cu     # swiglu_split_clamped: the activation of Hy4-flash's peer prompt share
    PROPERTIES COMPILE_OPTIONS "${BASALT_PEER_ARCH_FLAGS}")
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/expert_plan.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_mmvq_kquant.cu
                        src/kernels/cuda/native_mmvq_mx.cu
                        src/kernels/cuda/native_mmvq_wide_q80.cu
                        src/kernels/cuda/native_mmvq_wide_kquant.cu
                        src/kernels/cuda/q6k_vhead.cu
                        src/kernels/cuda/q80_screen.cu
                        src/kernels/cuda/mx_screen.cu
                        src/kernels/cuda/mx_vhead.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/iq_grouped_down.cu
                        src/kernels/cuda/iq_mmvq.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_window_seg.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/moe_ffn.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/mhc.cu
                        src/kernels/cuda/mhc_plain.cu
                        src/kernels/cuda/router.cu
                        src/kernels/cuda/route_tail_skip.cu
                        src/kernels/cuda/row_norm.cu
                        src/kernels/cuda/exl3_kernels.cu
                        src/kernels/cuda/exl3_pair_rates.cu
                        src/kernels/cuda/exl3_pair_w4.cu
                        src/kernels/cuda/exl3_pair_w5.cu
                        src/kernels/cuda/exl3_pair_w6.cu
                        src/kernels/cuda/exl3_pair_w8.cu
                        src/kernels/cuda/tp_allreduce.cu
                        src/kernels/cuda/tp_allreduce_fp8.cu
                        src/kernels/cuda/tp_rows.cu
                        src/kernels/cuda/tp_packed.cu
                        src/kernels/cuda/tp_head.cu
                        src/kernels/cuda/adapter.cu
                        src/kernels/cuda/adapter_experts.cu
                        src/ngram/ple_reader.cpp)
# Tensor-core tiles and GQA's packed E2M1 KV conversion require architecture-specific instructions.
add_library(kernels_tile STATIC src/kernels/cuda/moe_tile.cu src/kernels/cuda/head_topk.cu
  src/kernels/cuda/head_topk_screen.cu src/kernels/cuda/q8_mma.cu src/kernels/cuda/gqa_attn.cu)
set_target_properties(kernels_tile PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core artifact kernels_tile)
# Dense STQ-Trellis (PAIR1) decode and prompt kernels: mma tiles and block-scaled MXFP8 mma require
# architecture-specific instructions.
add_library(stq_dense_kernels STATIC src/kernels/cuda/stq_dense.cu src/kernels/cuda/stq_dense_ws.cu
  src/kernels/cuda/stq_prompt.cu src/kernels/cuda/stq_prompt_mxfp8.cu)
set_target_properties(stq_dense_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(stq_dense_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(stq_dense_kernels PUBLIC $<LINK_ONLY:core> ${_gpu_runtime_target})
# the session core: what every model's session answers the same way (a head row's requests)
add_library(session_core STATIC src/core/head_draws.cpp)
target_include_directories(session_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(session_core PUBLIC kernels core warnings ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
# the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
if(BUILD_TESTING)
  add_executable(qsa_prompt_attn_parity tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp)
  target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_attn_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity 32768 2048 1)
  set_tests_properties(qsa_prompt_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the block-union prompt attention's union and split-D tiles vs FP64 (GPU, synthetic); --dump --bench: the microbench
  add_executable(qsa_prompt_union_parity tests/models/qwen4exp/kernels/qsa_prompt_union_parity.cpp)
  target_include_directories(qsa_prompt_union_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_union_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_prompt_union_parity COMMAND qsa_prompt_union_parity)
  set_tests_properties(qsa_prompt_union_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# the top-k's active-block bound against
# the capacity rule, selected ids bitwise
if(BUILD_TESTING)
  add_executable(qsa_topk_active_parity tests/models/qwen4exp/kernels/qsa_topk_active_parity.cpp)
  target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_topk_active_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
  set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
endif()
# Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu
    src/kernels/cuda/native_mmvq_kquant.cu
    src/kernels/cuda/native_mmvq_wide_q80.cu
    src/kernels/cuda/native_mmvq_wide_kquant.cu
    src/kernels/cuda/native_bf16.cu
    src/kernels/cuda/q6k_vhead.cu
    src/kernels/cuda/q80_screen.cu
    src/models/qwen4exp/kernels/native_gr_norm.cu
    src/models/qwen4exp/kernels/native_moe.cu
    src/models/qwen4exp/kernels/native_gdn.cu
    src/models/qwen4exp/kernels/native_gr_postops.cu
    src/models/qwen4exp/kernels/native_router.cu
    src/models/qwen4exp/kernels/native_gdn_preprocess.cu
    src/models/qwen4exp/kernels/native_qsa.cu
    src/models/qwen4exp/kernels/native_rope.cu
    src/models/qwen4exp/kernels/native_ple_postops.cu
    src/models/qwen4exp/kernels/native_qsa_indexer.cu
    src/models/qwen4exp/kernels/qsa_dec_fused.cu
    src/models/qwen4exp/kernels/q5k_head.cu
    src/models/qwen4exp/kernels/q6k_head.cu
    src/models/qwen4exp/kernels/q80_proxy.cu
    src/models/qwen4exp/kernels/q80_vhead.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# The peer serves its share of the LM head: with two cards the head is split by vocabulary
# (src/models/qwen4exp/decode/verify/head_split.cpp) whenever the peer bandwidth earns a share - in the
# expert-tier mechanism too, not only a layer split - so these kernels need the peer architecture as
# well.  APPEND, and after the block above: COMPILE_OPTIONS is a single property, and a second
# set_source_files_properties on the same source replaces whatever the first one set.
if(BASALT_PEER_ARCH_FLAGS)
  set_property(SOURCE
      src/models/qwen4exp/kernels/q5k_head.cu
      src/models/qwen4exp/kernels/q80_vhead.cu
      src/kernels/cuda/native_mmvq.cu
      src/kernels/cuda/native_mmvq_kquant.cu
      src/kernels/cuda/native_mmvq_mx.cu
      src/kernels/cuda/native_mmvq_wide_q80.cu   # wide (ncols > 8) MMVQ windows the peer's head split dispatches to
      src/kernels/cuda/native_mmvq_wide_kquant.cu
      APPEND PROPERTY COMPILE_OPTIONS ${BASALT_PEER_ARCH_FLAGS})
endif()

# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_source_complement.cpp src/core/expert_source_homes.cpp src/core/arena_expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/peer_experts_run.cpp src/core/conversation_store.cpp src/core/conversation_store_format.cpp src/core/conversation_store_load.cpp src/core/conversation_store_write.cpp src/core/conversation_kv_stream.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
# the routed-expert tier: slots, per-layer LRU, RAM tier with CPU compute, file reads, second cards
add_library(expert_tier STATIC src/core/expert_tier.cpp src/core/expert_tier_direct.cpp src/core/expert_tier_ext.cpp src/core/expert_tier_fetch.cpp
  src/core/expert_tier_lend.cpp src/core/expert_tier_lookup.cpp src/core/expert_tier_cpu.cpp src/core/ready_experts.cpp src/core/expert_tier_peer.cpp
  src/core/expert_tier_places.cpp src/core/expert_tier_plan.cpp src/core/expert_tier_promo_stage.cpp
  src/core/expert_tier_ram.cpp src/core/expert_tier_restore.cpp src/core/expert_tier_share.cpp
  src/core/expert_tier_shared_ram.cpp src/core/expert_tier_split.cpp src/core/ram_classes.cpp
  src/core/tier_reports.cpp)
target_include_directories(expert_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(expert_tier PUBLIC model tiers peer_share mmq core kernels kernels_cpu platform ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
include(src/models/qwen4exp/qwen4exp.cmake)
endif()
if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
  target_link_libraries(file_expert_source_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(file_expert_source_test)
  basalt_cpu_test(NAME file_expert_source_test COMMAND file_expert_source_test)
  set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  # both expert sources count every blob() call made from several threads (GPU)
  add_executable(expert_source_reads_test tests/core/expert_source_reads_test.cpp)
  target_link_libraries(expert_source_reads_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(expert_source_reads_test)
  basalt_gpu_test(NAME expert_source_reads_test COMMAND expert_source_reads_test)
  set_tests_properties(expert_source_reads_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # the victim quota reserve: prompt-lend experts left unbacked stay promotion victims (GPU)
  add_executable(victim_quota_test tests/core/victim_quota_test.cpp)
  target_link_libraries(victim_quota_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(victim_quota_test)
  basalt_gpu_test(NAME victim_quota_test COMMAND victim_quota_test)
  set_tests_properties(victim_quota_test PROPERTIES TIMEOUT 60)
  # an arena's blob addresses after the global expert layout changes (GPU)
  add_executable(arena_opening_layout_test tests/core/arena_opening_layout_test.cpp)
  target_link_libraries(arena_opening_layout_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(arena_opening_layout_test)
  basalt_gpu_test(NAME arena_opening_layout_test COMMAND arena_opening_layout_test)
  set_tests_properties(arena_opening_layout_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()

  add_executable(peer_mapped_input_test tests/core/peer_mapped_input_test.cpp)
  target_link_libraries(peer_mapped_input_test PRIVATE tiers)
  basalt_embed_manifest(peer_mapped_input_test)
  basalt_gpu_test(NAME peer_mapped_input_test COMMAND peer_mapped_input_test)
  set_tests_properties(peer_mapped_input_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

  add_executable(peer_adapters_test tests/core/peer_adapters_test.cpp)
  target_link_libraries(peer_adapters_test PRIVATE tiers)
  basalt_embed_manifest(peer_adapters_test)
  basalt_gpu_test(NAME peer_adapters_test COMMAND peer_adapters_test)
  set_tests_properties(peer_adapters_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(peer_reassign_test tests/core/peer_reassign_test.cpp)
  target_link_libraries(peer_reassign_test PRIVATE tiers)
  basalt_embed_manifest(peer_reassign_test)
  basalt_gpu_test(NAME peer_reassign_test COMMAND peer_reassign_test)
  set_tests_properties(peer_reassign_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

  add_executable(peer_capacity_test tests/core/peer_capacity_test.cpp)
  target_link_libraries(peer_capacity_test PRIVATE tiers)
  basalt_embed_manifest(peer_capacity_test)
  basalt_cpu_test(NAME peer_capacity_test COMMAND peer_capacity_test)
  set_tests_properties(peer_capacity_test PROPERTIES TIMEOUT 60)

  add_executable(deferred_restore_test tests/core/deferred_restore_test.cpp)
  target_include_directories(deferred_restore_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(deferred_restore_test PRIVATE warnings)
  basalt_embed_manifest(deferred_restore_test)
  basalt_cpu_test(NAME deferred_restore_test COMMAND deferred_restore_test)
  set_tests_properties(deferred_restore_test PROPERTIES TIMEOUT 60)

  add_executable(host_registration_test tests/core/host_registration_test.cpp)
  target_link_libraries(host_registration_test PRIVATE tiers)
  basalt_embed_manifest(host_registration_test)
  basalt_gpu_test(NAME host_registration_test COMMAND host_registration_test)
  set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  # a record whose body throws must not leave the stream in capture (GPU)
  add_executable(graph_capture_exception_test tests/core/graph_capture_exception_test.cpp)
  target_link_libraries(graph_capture_exception_test PRIVATE core)
  basalt_gpu_test(NAME graph_capture_exception_test COMMAND graph_capture_exception_test)
  set_tests_properties(graph_capture_exception_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(BASALT_MODEL_QWEN4EXP)
# the learned expert profile (--expert-profile-save): its order and file format (CPU only)
if(BUILD_TESTING)
  add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
  target_include_directories(expert_profile_save_test PRIVATE src/models/qwen4exp/serve)
  target_link_libraries(expert_profile_save_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(expert_profile_save_test)
  basalt_cpu_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
  set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
endif()
endif()
if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  # the shape check over a synthetic weight table: the canonical shapes pass, one wrong dimension or form fails
  add_executable(layout_check_test tests/core/layout_check_test.cpp)
  target_link_libraries(layout_check_test PRIVATE model_qwen4exp_engine core)
  basalt_cpu_test(NAME layout_check_test COMMAND layout_check_test)
  # the expert layout text: real models' layouts and the refusals
  add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
  target_link_libraries(expert_layout_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
  set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
  endif()
  # core sizing/retention tests (CPU, no GPU, no file)
  add_executable(core_header_tests
    tests/core/core_header_suite_main.cpp
    tests/core/draft_cum_test.cpp
    tests/core/conversation_cache_test.cpp
    tests/core/conversation_cache_slots_test.cpp
    tests/core/host_vmm_limit_test.cpp
    tests/core/cell_copy_layout_test.cpp
    tests/core/resident_pack_room_test.cpp
    tests/core/route_ssd_tail_test.cpp)
  target_link_libraries(core_header_tests PRIVATE core_host)
  basalt_cpu_test(NAME core_header_tests COMMAND core_header_tests)
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp)
  target_link_libraries(conversation_memory_test PRIVATE core_host)
  basalt_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(checkpoint_pool_states_test tests/core/checkpoint_pool_states_test.cpp)
  target_link_libraries(checkpoint_pool_states_test PRIVATE core_host warnings)
  basalt_cpu_test(NAME checkpoint_pool_states_test COMMAND checkpoint_pool_states_test)
  add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
  target_link_libraries(checkpoint_transfer_test PRIVATE core)
  basalt_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
  set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(region_copy_test tests/core/region_copy_test.cpp)
  target_link_libraries(region_copy_test PRIVATE core)
  basalt_gpu_test(NAME region_copy_test COMMAND region_copy_test)
  set_tests_properties(region_copy_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the shared streamed K/V restore driver: geometry, strided landing, mid-delivery failure, device guards
  add_executable(conversation_kv_stream_test tests/core/conversation_kv_stream_test.cpp)
  target_link_libraries(conversation_kv_stream_test PRIVATE tiers)
  basalt_gpu_test(NAME conversation_kv_stream_test COMMAND conversation_kv_stream_test)
  set_tests_properties(conversation_kv_stream_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the driver's validation-before-first-write, checkable with no device present
  add_executable(conversation_kv_stream_geometry_test tests/core/conversation_kv_stream_geometry_test.cpp)
  target_link_libraries(conversation_kv_stream_geometry_test PRIVATE tiers)
  basalt_cpu_test(NAME conversation_kv_stream_geometry_test COMMAND conversation_kv_stream_geometry_test)
  set_tests_properties(conversation_kv_stream_geometry_test PROPERTIES TIMEOUT 60)
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(conversation_validation_test tests/core/conversation_validation_test.cpp)
  target_link_libraries(conversation_validation_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME conversation_validation_test COMMAND conversation_validation_test)
  set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # the disk tier: write, match, cut reads (queued and from the file, in a fresh store), corruption, identity, budget
  add_executable(conversation_store_test
    tests/core/conversation_store_test.cpp
    tests/core/conversation_store_write_cases.cpp
    tests/core/conversation_store_tier_cases.cpp
    tests/core/conversation_store_lock_cases.cpp)
  target_link_libraries(conversation_store_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME conversation_store_test COMMAND conversation_store_test)
  # The tier and write cases do real file I/O. CI: 23 s on ubuntu-24.04, 27 s on windows-11-arm, and over the
  # two minutes this used to allow on the windows-2022 runner, which is the slowest of the three at new small files.
  set_tests_properties(conversation_store_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 600)
  # The transfer-failure paths are reached by GNU ld's --wrap, which symbolizes the runtime calls. The Windows
  # linker has no equivalent, so that one program is not built here; the same source builds the ordinary snapshot
  # test above, which does port.
  if(NOT WIN32)
    add_executable(conversation_transfer_test tests/core/conversation_validation_test.cpp)
    target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
    target_link_options(conversation_transfer_test PRIVATE
      -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
      -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
    target_link_libraries(conversation_transfer_test PRIVATE model_qwen4exp_engine)
    basalt_cpu_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
    set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  endif()
  add_executable(conversation_snapshot_test tests/core/conversation_snapshot_test.cpp)
  target_link_libraries(conversation_snapshot_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
  set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt-time layer split's state moves (a layer range into a prompt session, back, into a checkpoint)
  add_executable(prompt_split_state_test tests/core/prompt_split_state_test.cpp)
  target_link_libraries(prompt_split_state_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME prompt_split_state_test COMMAND prompt_split_state_test)
  set_tests_properties(prompt_split_state_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the .basalt reader: table, meta JSON, the GGUF view of the source tensors, the layout text, the hc8 table
  add_executable(model_file_test tests/core/model_file_test.cpp)
  target_link_libraries(model_file_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(model_file_test)
  basalt_cpu_test(NAME model_file_test COMMAND model_file_test)
  set_tests_properties(model_file_test PROPERTIES TIMEOUT 60)
  # a PLE key held unquantized in the dense index stays in the arena; a quantized key row loads as before
  add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
  target_link_libraries(native_dense_ple_key_test PRIVATE model_qwen4exp_engine models)
  basalt_embed_manifest(native_dense_ple_key_test)
  basalt_gpu_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
  set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # per-layer admission on a sized cache starts each layer in its own range
  add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
  target_link_libraries(expert_cache_per_layer_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
  set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(expert_cache_zero_order_test tests/core/expert_cache_zero_order_test.cpp)
  target_link_libraries(expert_cache_zero_order_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME expert_cache_zero_order_test COMMAND expert_cache_zero_order_test)
  set_tests_properties(expert_cache_zero_order_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # a refill of many slots from the mapped file, its pages in memory or not
  add_executable(expert_cache_refill_test tests/core/expert_cache_refill_test.cpp)
  target_link_libraries(expert_cache_refill_test PRIVATE model_qwen4exp_engine)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(expert_cache_refill_test PRIVATE BASALT_TEST_REFILL_FAILURE=1)
    target_link_options(expert_cache_refill_test PRIVATE
      -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize -Wl,--wrap=cudaDeviceSynchronize)
  endif()
  basalt_gpu_test(NAME expert_cache_refill_test COMMAND expert_cache_refill_test)
  set_tests_properties(expert_cache_refill_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
  target_link_libraries(expert_cache_segmented_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
  set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # the window dispatch's exit hygiene: job_of reset on every return, and a plan branch without a residency table
  add_executable(expert_dispatch_test tests/core/expert_dispatch_test.cpp)
  target_link_libraries(expert_dispatch_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME expert_dispatch_test COMMAND expert_dispatch_test)
  set_tests_properties(expert_dispatch_test PROPERTIES TIMEOUT 60)
  # seg_start_below: the boundary kv_fit's retry shrinks to, pinned against shrink and slots_after_shrink
  add_executable(expert_cache_seg_start_test tests/core/expert_cache_seg_start_test.cpp)
  target_link_libraries(expert_cache_seg_start_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME expert_cache_seg_start_test COMMAND expert_cache_seg_start_test)
  set_tests_properties(expert_cache_seg_start_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(file_expert_homes_test tests/core/file_expert_homes_test.cpp)
  target_link_libraries(file_expert_homes_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(file_expert_homes_test)
  basalt_gpu_test(NAME file_expert_homes_test COMMAND file_expert_homes_test)
  set_tests_properties(file_expert_homes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(file_expert_repin_test tests/core/file_expert_repin_test.cpp)
  target_link_libraries(file_expert_repin_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(file_expert_repin_test)
  basalt_gpu_test(NAME file_expert_repin_test COMMAND file_expert_repin_test)
  set_tests_properties(file_expert_repin_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(kv_arena_test tests/core/kv_arena_test.cpp)
  target_link_libraries(kv_arena_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME kv_arena_test COMMAND kv_arena_test)
  set_tests_properties(kv_arena_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
endif()
