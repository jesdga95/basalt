# cmake/precompiled_header.cmake - src/platform/std_pch.hpp parsed once and loaded by every C++ source, instead of the
# standard library parsed again in each. One header serves all targets, because they share one set of compile flags; a
# source with instruction-set flags of its own is compiled without it (GCC refuses a header built with other flags).
#
# GCC only, and off with a compiler launcher: ccache keys an object by its preprocessed text, which a precompiled header
# hides. CI builds with ccache, so there every file is compiled from its own includes and a missing one fails.
# Included last from the top-level CMakeLists.txt, when all targets are known.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_LAUNCHER OR CMAKE_CXX_COMPILER MATCHES "ccache" OR BASALT_PGO)
  return()
endif()

add_library(std_pch OBJECT src/platform/std_pch.cpp)
target_include_directories(std_pch PRIVATE include)
target_include_directories(std_pch SYSTEM PRIVATE ${_gpu_include_directories})
target_link_libraries(std_pch PRIVATE warnings)
target_precompile_headers(std_pch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/std_pch.hpp)

function(_basalt_load_std_pch dir)
  get_property(targets DIRECTORY ${dir} PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(target STREQUAL "std_pch" OR NOT type MATCHES "^(STATIC_LIBRARY|OBJECT_LIBRARY|EXECUTABLE)$")
      continue()
    endif()
    get_target_property(sources ${target} SOURCES)
    set(cxx ${sources})
    list(FILTER cxx INCLUDE REGEX "\\.cpp$")
    get_target_property(definitions ${target} COMPILE_DEFINITIONS)
    if(NOT cxx OR definitions MATCHES "_GLIBCXX_")   # a library switch changes what the header would have held
      continue()
    endif()
    foreach(source IN LISTS cxx)
      get_source_file_property(options ${source} TARGET_DIRECTORY ${target} COMPILE_OPTIONS)
      if(options)
        set_property(SOURCE ${source} TARGET_DIRECTORY ${target} PROPERTY SKIP_PRECOMPILE_HEADERS ON)
      endif()
    endforeach()
    target_precompile_headers(${target} REUSE_FROM std_pch)
  endforeach()
endfunction()
_basalt_load_std_pch(${CMAKE_CURRENT_SOURCE_DIR})
_basalt_load_std_pch(${CMAKE_CURRENT_SOURCE_DIR}/tools/vision)
