# src/models/xing41/xing41.cmake - Xing4.1-Flash model library, CUDA kernels, and unit tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_XING41)`.

add_library(model_xing41 STATIC
    src/models/xing41/adapter.cpp
    src/models/xing41/pack.cpp
    src/models/xing41/model.cpp
)
target_include_directories(model_xing41
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${_gpu_include_directories}
)
target_link_libraries(model_xing41 PUBLIC
    model
    tokenizer
    core
    kernels
    expert_tier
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
endif()
