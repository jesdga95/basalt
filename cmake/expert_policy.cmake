add_library(expert_policy STATIC src/core/expert_policy_package.cpp src/core/prompt_features.cpp)
target_include_directories(expert_policy PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(expert_policy PUBLIC model_file platform warnings)

add_library(basalt_expert_policy_gru_residual SHARED policies/gru_residual/model.cpp policies/gru_residual/entry.cpp)
target_include_directories(basalt_expert_policy_gru_residual PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(basalt_expert_policy_gru_residual PRIVATE warnings)
set_target_properties(basalt_expert_policy_gru_residual PROPERTIES PREFIX "")
install(TARGETS basalt_expert_policy_gru_residual LIBRARY DESTINATION lib/basalt/expert_policy/gru-residual-v1
  RUNTIME DESTINATION lib/basalt/expert_policy/gru-residual-v1)
install(FILES policies/gru_residual/package/policy.json policies/gru_residual/package/architecture.json
  policies/gru_residual/package/training.json policies/gru_residual/package/training.py
  policies/gru_residual/package/weights.rmodel DESTINATION lib/basalt/expert_policy/gru-residual-v1)

if(BUILD_TESTING)
  add_executable(expert_policy_package_test tests/core/expert_policy_package_test.cpp)
  target_compile_definitions(expert_policy_package_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}"
    BASALT_EXPERT_POLICY_LIBRARY="$<TARGET_FILE:basalt_expert_policy_gru_residual>")
  target_link_libraries(expert_policy_package_test PRIVATE expert_policy)
  add_dependencies(expert_policy_package_test basalt_expert_policy_gru_residual)
  basalt_embed_manifest(expert_policy_package_test)
  basalt_cpu_test(NAME expert_policy_package_test COMMAND expert_policy_package_test)

  add_executable(prompt_features_test tests/core/prompt_features_test.cpp)
  target_link_libraries(prompt_features_test PRIVATE expert_policy)
  basalt_embed_manifest(prompt_features_test)
  basalt_cpu_test(NAME prompt_features_test COMMAND prompt_features_test)

  add_executable(policy_guard_test tests/core/policy_guard_test.cpp)
  target_link_libraries(policy_guard_test PRIVATE expert_policy)
  basalt_embed_manifest(policy_guard_test)
  basalt_cpu_test(NAME policy_guard_test COMMAND policy_guard_test)

  add_executable(router_score_trace_test tests/core/router_score_trace_test.cpp src/models/deepseek41/router_trace.cpp)
  target_compile_definitions(router_score_trace_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_include_directories(router_score_trace_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(router_score_trace_test PRIVATE platform)
  basalt_embed_manifest(router_score_trace_test)
  basalt_cpu_test(NAME router_score_trace_test COMMAND router_score_trace_test)

  add_executable(expert_policy_parity_test tests/core/expert_policy_parity_test.cpp)
  target_link_libraries(expert_policy_parity_test PRIVATE expert_policy)
  add_dependencies(expert_policy_parity_test basalt_expert_policy_gru_residual)
  basalt_embed_manifest(expert_policy_parity_test)

  basalt_cpu_test(NAME expert_policy_tools_test COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
    ${BASALT_UV} run --no-sync --project ${CMAKE_CURRENT_SOURCE_DIR}
    python ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_expert_policy.py)
endif()
