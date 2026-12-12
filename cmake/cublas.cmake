# cmake/cublas.cmake - `cublas_library`, the one way Basalt code reaches cuBLAS and cuBLASLt, read by the root project and
# by the standalone `tools/vision` configuration.
#
# Nothing links cuBLAS itself. The library defines the cuBLAS and cuBLASLt functions Basalt calls, each forwarding through
# a table that src/platform/cublas_library.cpp fills from the shared libraries the first time one is called (the system
# loader's search on Linux, the executable's folder and PATH on Windows). A program therefore starts on a machine without
# cuBLAS, `basalt doctor` can say so, and a call made without it stops the process with one line naming the fix.
# Needs CUDAToolkit (for the headers alone) and the `platform` target.
add_library(cublas_library STATIC ${BASALT_CMAKE_ROOT}/src/platform/cublas_library.cpp)
# PUBLIC: the code that calls cuBLAS reads its headers through this target
target_include_directories(cublas_library PUBLIC ${BASALT_CMAKE_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(cublas_library PUBLIC platform warnings)
