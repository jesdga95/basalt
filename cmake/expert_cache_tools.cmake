if(BUILD_TESTING)
  add_executable(router_score_trace_test tests/core/router_score_trace_test.cpp src/models/deepseek41/router_trace.cpp)
  target_compile_definitions(router_score_trace_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_include_directories(router_score_trace_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(router_score_trace_test PRIVATE platform)
  basalt_embed_manifest(router_score_trace_test)
  basalt_cpu_test(NAME router_score_trace_test COMMAND router_score_trace_test)

  basalt_cpu_test(NAME expert_policy_tools_test COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
    ${BASALT_UV} run --no-sync --project ${CMAKE_CURRENT_SOURCE_DIR}
    python ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_expert_policy.py)
endif()
