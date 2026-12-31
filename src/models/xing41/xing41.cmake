# src/models/xing41/xing41.cmake - Xing4.1-Flash model library, CUDA kernels, and unit tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_XING41)`.

add_library(xing41_kernels STATIC
    src/models/xing41/kernels/ops.cu
    src/models/xing41/kernels/mla_dsa.cu
    src/models/xing41/kernels/q8x.cu
)
target_include_directories(xing41_kernels
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(xing41_kernels PUBLIC kernels ${_gpu_runtime_target})

add_library(model_xing41 STATIC
    src/models/xing41/adapter.cpp
    src/models/xing41/pack.cpp
    src/models/xing41/cache.cpp
    src/models/xing41/model.cpp
    src/models/xing41/memory_plan.cpp
    src/models/xing41/prompt_moe.cpp
    src/models/xing41/prompt_moe_stq.cpp
    src/models/xing41/stq_peer_prefill.cpp
    src/models/xing41/forward.cpp
    src/models/xing41/forward_attn.cpp
    src/models/xing41/forward_batch.cpp
    src/models/xing41/forward_mlp.cpp
    src/models/xing41/forward_mtp.cpp
    src/models/xing41/session.cpp
    src/models/xing41/session_batch.cpp
    src/models/xing41/session_state.cpp
)
target_include_directories(model_xing41
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${_gpu_include_directories}
)
target_link_libraries(model_xing41 PUBLIC
    model
    tokenizer
    xing41_kernels
    core
    kernels
    stq_dense_kernels
    mmq
    expert_tier
    cublas_library
    warnings
    ${_gpu_runtime_target}
)

if(BUILD_TESTING)
    add_executable(xing41_pack_test
        src/models/xing41/pack_test.cpp
        src/models/xing41/pack.cpp
    )
    target_include_directories(xing41_pack_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(xing41_pack_test PRIVATE model_file artifact warnings)
    basalt_cpu_test(NAME xing41_pack_test COMMAND xing41_pack_test)

    add_executable(xing41_adapter_test
        src/models/xing41/adapter_test.cpp
    )
    target_include_directories(xing41_adapter_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories}
    )
    target_link_libraries(xing41_adapter_test PRIVATE model_xing41 model_file grammar warnings ${_gpu_runtime_target})
    basalt_cpu_test(NAME xing41_adapter_test COMMAND xing41_adapter_test)

    add_executable(xing41_kernels_parity
        src/models/xing41/kernels/kernels_parity.cpp
    )
    target_include_directories(xing41_kernels_parity
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories}
    )
    target_link_libraries(xing41_kernels_parity PRIVATE xing41_kernels kernels cublas_library warnings ${_gpu_runtime_target})
    basalt_gpu_test(NAME xing41_kernels_parity COMMAND xing41_kernels_parity)
    set_tests_properties(xing41_kernels_parity PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(xing41_forward_test
        src/models/xing41/forward_test.cpp
    )
    target_include_directories(xing41_forward_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories}
    )
    target_link_libraries(xing41_forward_test PRIVATE model_xing41 warnings ${_gpu_runtime_target})
    basalt_gpu_test(NAME xing41_forward_test COMMAND xing41_forward_test)
endif()
