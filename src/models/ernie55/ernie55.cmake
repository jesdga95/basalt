# src/models/ernie55/ernie55.cmake - ERNIE-5.5-Flash model library, CUDA kernels, and unit tests.
# Included from CMakeLists.txt under `if(BASALT_MODEL_ERNIE55)`.

add_library(ernie55_kernels STATIC
    src/models/ernie55/kernels/ops.cu
    src/models/ernie55/kernels/hca.cu
    src/models/ernie55/kernels/mla_dsa.cu
    src/models/ernie55/kernels/dspark.cu
    src/models/ernie55/kernels/q8x.cu
)
set_target_properties(ernie55_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # packed E2M1 indexer decode
target_include_directories(ernie55_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ernie55_kernels PUBLIC $<LINK_ONLY:kernels> ${_gpu_runtime_target})

add_library(model_ernie55 STATIC
    src/models/ernie55/adapter.cpp
    src/models/ernie55/pack.cpp
    src/models/ernie55/dspark.cpp
    src/models/ernie55/dspark_draft.cpp
    src/models/ernie55/model.cpp
    src/models/ernie55/memory_plan.cpp
    src/models/ernie55/session.cpp
    src/models/ernie55/session_decode.cpp
    src/models/ernie55/session_forward.cpp
    src/models/ernie55/session_moe.cpp
    src/models/ernie55/session_moe_prompt.cpp
    src/models/ernie55/session_moe_prompt_stq.cpp
    src/models/ernie55/session_prompt.cpp
    src/models/ernie55/session_ring.cpp
    src/models/ernie55/session_state.cpp
    src/models/ernie55/stq_peer_prefill.cpp
    src/models/ernie55/tokenizer/pretok_ernie55.cpp
)
target_include_directories(model_ernie55
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer
)
target_link_libraries(model_ernie55 PUBLIC
    model
    tokenizer
    engine_session
    ernie55_kernels
    expert_tier
    tiers
    kernels
    kernels_cpu
    mmq
    prefill_stq
    core
    cublas_library
    ${_gpu_runtime_target}
)

if(BUILD_TESTING)
    add_executable(ernie55_pretok_test
        src/models/ernie55/pretok_test.cpp
        src/models/ernie55/tokenizer/pretok_ernie55.cpp
    )
    target_include_directories(ernie55_pretok_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(ernie55_pretok_test PRIVATE tokenizer)
    basalt_cpu_test(NAME ernie55_pretok_test COMMAND ernie55_pretok_test)

    add_executable(ernie55_pack_test
        src/models/ernie55/pack_test.cpp
        src/models/ernie55/pack.cpp
    )
    target_include_directories(ernie55_pack_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(ernie55_pack_test PRIVATE model_file kernels_cpu platform)
    basalt_cpu_test(NAME ernie55_pack_test COMMAND ernie55_pack_test)

    add_executable(ernie55_context_policy_test
        src/models/ernie55/context_policy_test.cpp
    )
    target_include_directories(ernie55_context_policy_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    basalt_cpu_test(NAME ernie55_context_policy_test COMMAND ernie55_context_policy_test)

    add_executable(ernie55_kernels_parity
        src/models/ernie55/kernels/kernels_parity.cpp
        src/models/ernie55/kernels/kernels_parity_hca.cpp
        src/models/ernie55/kernels/kernels_parity_dsa.cpp
        src/models/ernie55/kernels/kernels_parity_prefill.cpp
        src/models/ernie55/kernels/kernels_parity_long_ctx.cpp
    )
    target_include_directories(ernie55_kernels_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(ernie55_kernels_parity PRIVATE ernie55_kernels kernels cublas_library ${_gpu_runtime_target})
    basalt_gpu_test(NAME ernie55_kernels_parity COMMAND ernie55_kernels_parity)

    add_executable(ernie55_dspark_parity
        src/models/ernie55/kernels/dspark_parity.cpp
    )
    target_include_directories(ernie55_dspark_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(ernie55_dspark_parity PRIVATE ernie55_kernels ${_gpu_runtime_target})
    basalt_gpu_test(NAME ernie55_dspark_parity COMMAND ernie55_dspark_parity)
endif()
