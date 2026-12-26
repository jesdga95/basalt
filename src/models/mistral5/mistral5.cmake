# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(mistral5_kernels STATIC src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/moe_ring.cu src/models/mistral5/kernels/peer.cu
  src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/streams.cu src/models/mistral5/kernels/vision.cu
  src/models/mistral5/kernels/tp_ops.cu src/models/mistral5/kernels/prefill_tp2_ops.cu
  src/models/mistral5/kernels/gdp_scan_tc.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC kernels ${_gpu_runtime_target})
set_target_properties(mistral5_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the indexer's block-scaled mma
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/places.cpp src/models/mistral5/pack.cpp src/models/mistral5/model.cpp
  src/models/mistral5/model_tier.cpp
  src/models/mistral5/model_tp2.cpp
  src/models/mistral5/prompt.cpp src/models/mistral5/prompt_tp2.cpp
  src/models/mistral5/experts.cpp src/models/mistral5/tp_experts.cpp src/models/mistral5/peer_direct.cpp
  src/models/mistral5/session.cpp src/models/mistral5/session_decode.cpp
  src/models/mistral5/session_tp2.cpp src/models/mistral5/session_tp2_forward.cpp
  src/models/mistral5/session_tp2_draft.cpp
  src/models/mistral5/session_forward.cpp src/models/mistral5/session_mtp.cpp src/models/mistral5/session_batch.cpp
  src/models/mistral5/session_state.cpp src/models/mistral5/session_prompt.cpp src/models/mistral5/memory_plan.cpp
  src/models/mistral5/split_plan.cpp src/models/mistral5/split_run.cpp src/models/mistral5/vision.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC adapter_bank model tokenizer spec engine_session mistral5_kernels expert_tier tiers session_core kernels
  kernels_cpu prefill_mxfp8 core vision_core cublas_library ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity src/models/mistral5/kernels/kernels_parity.cpp
    src/models/mistral5/kernels/bench_mma_peak.cu)
  set_target_properties(mistral5_kernels_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  add_executable(mistral5_tp_ops_test src/models/mistral5/kernels/tp_ops_test.cpp)
  target_include_directories(mistral5_tp_ops_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_tp_ops_test PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_tp_ops_test COMMAND mistral5_tp_ops_test)
  set_tests_properties(mistral5_tp_ops_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  add_executable(mistral5_prefill_tp2_ops_test src/models/mistral5/kernels/prefill_tp2_ops_test.cpp)
  target_include_directories(mistral5_prefill_tp2_ops_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_prefill_tp2_ops_test PRIVATE mistral5_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_prefill_tp2_ops_test COMMAND mistral5_prefill_tp2_ops_test)
  set_tests_properties(mistral5_prefill_tp2_ops_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  add_executable(mistral5_sdsa_parity src/models/mistral5/kernels/sdsa_parity.cpp)
  target_include_directories(mistral5_sdsa_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_sdsa_parity PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_sdsa_parity COMMAND mistral5_sdsa_parity)
  add_executable(mistral5_peer_exchange_parity src/models/mistral5/kernels/peer_exchange_parity.cpp)
  target_include_directories(mistral5_peer_exchange_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_peer_exchange_parity PRIVATE mistral5_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_peer_exchange_parity COMMAND mistral5_peer_exchange_parity)
  set_tests_properties(mistral5_peer_exchange_parity PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(mistral5_memory_plan_test tests/models/mistral5/memory_plan_test.cpp
    src/models/mistral5/memory_plan.cpp src/models/mistral5/places.cpp src/models/mistral5/split_plan.cpp)
  target_include_directories(mistral5_memory_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(mistral5_memory_plan_test PRIVATE model adapter_files)
  basalt_cpu_test(NAME mistral5_memory_plan_test COMMAND mistral5_memory_plan_test)
  add_executable(mistral5_vision_test src/models/mistral5/vision_test.cpp)
  target_link_libraries(mistral5_vision_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_vision_test COMMAND mistral5_vision_test)
  add_executable(mistral5_places_test tests/models/mistral5/places_test.cpp)   # the places an adapter may change (CPU)
  target_link_libraries(mistral5_places_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_places COMMAND mistral5_places_test)
  add_executable(mistral5_tp_limits_test src/models/mistral5/tp_limits_test.cpp)
  target_include_directories(mistral5_tp_limits_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME mistral5_tp_limits_test COMMAND mistral5_tp_limits_test)
  add_executable(mistral5_pass_plan_test src/models/mistral5/pass_plan_test.cpp)
  target_include_directories(mistral5_pass_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME mistral5_pass_plan_test COMMAND mistral5_pass_plan_test)
  add_executable(mistral5_kv_ensure_test src/models/mistral5/kv_ensure_test.cpp)
  target_include_directories(mistral5_kv_ensure_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME mistral5_kv_ensure_test COMMAND mistral5_kv_ensure_test)
  add_executable(mistral5_vision_tp2_test src/models/mistral5/vision_tp2_test.cpp)
  target_include_directories(mistral5_vision_tp2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(mistral5_vision_tp2_test PRIVATE warnings)
  basalt_embed_manifest(mistral5_vision_tp2_test)
  basalt_cpu_test(NAME mistral5_vision_tp2_test COMMAND mistral5_vision_tp2_test)
  add_executable(mistral5_session_helpers_test src/models/mistral5/session_helpers_test.cpp)
  target_include_directories(mistral5_session_helpers_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_session_helpers_test PRIVATE warnings)
  basalt_embed_manifest(mistral5_session_helpers_test)
  basalt_cpu_test(NAME mistral5_session_helpers_test COMMAND mistral5_session_helpers_test)
  add_executable(mistral5_residency_test src/models/mistral5/residency_test.cpp)
  target_include_directories(mistral5_residency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(mistral5_residency_test PRIVATE core)  # split_graph.hpp keys/caches (CapturedGraph in core)
  basalt_cpu_test(NAME mistral5_residency_test COMMAND mistral5_residency_test)
  add_executable(mistral5_experts_learn_test src/models/mistral5/experts_learn_test.cpp)
  target_include_directories(mistral5_experts_learn_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(mistral5_experts_learn_test PRIVATE warnings)
  basalt_embed_manifest(mistral5_experts_learn_test)
  basalt_cpu_test(NAME mistral5_experts_learn_test COMMAND mistral5_experts_learn_test)
  add_executable(mistral5_peer_graph_cache_test src/models/mistral5/peer_graph_cache_test.cpp)
  target_include_directories(mistral5_peer_graph_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(mistral5_peer_graph_cache_test PRIVATE warnings)
  basalt_embed_manifest(mistral5_peer_graph_cache_test)
  basalt_cpu_test(NAME mistral5_peer_graph_cache_test COMMAND mistral5_peer_graph_cache_test)
  add_executable(mistral5_prompt_peer_ping_test src/models/mistral5/prompt_peer_ping_test.cpp)
  target_include_directories(mistral5_prompt_peer_ping_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(mistral5_prompt_peer_ping_test PRIVATE warnings)
  basalt_embed_manifest(mistral5_prompt_peer_ping_test)
  basalt_cpu_test(NAME mistral5_prompt_peer_ping_test COMMAND mistral5_prompt_peer_ping_test)
  add_executable(mistral5_vision_parity src/models/mistral5/vision_parity.cpp)
  target_link_libraries(mistral5_vision_parity PRIVATE model_mistral5)
  add_executable(mistral5_split_test src/models/mistral5/split_test.cpp)
  target_link_libraries(mistral5_split_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_split_test COMMAND mistral5_split_test)
  add_executable(mistral5_split_gpu_test tests/models/mistral5/split_gpu_test.cpp)
  target_include_directories(mistral5_split_gpu_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_split_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  target_compile_definitions(mistral5_split_gpu_test PRIVATE MISTRAL5_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME mistral5_split_gpu_test COMMAND mistral5_split_gpu_test)
  set_tests_properties(mistral5_split_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_executable(mistral5_tp2_parity src/models/mistral5/tp2_parity.cpp)
  target_include_directories(mistral5_tp2_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_tp2_parity PRIVATE model_mistral5 ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_tp2_parity COMMAND mistral5_tp2_parity)
  set_tests_properties(mistral5_tp2_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()
