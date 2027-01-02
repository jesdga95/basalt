# cmake/mongrelkv.cmake - discovers the canonical MongrelKV C11/C++17 header (mongrelkv.h) and builds
# the zero-duplication `mongrelkv_core` static library consumed by Basalt's engine and model sessions.

set(MONGRELKV_INCLUDE_DIR "" CACHE PATH "Directory containing canonical MongrelKV c/mongrelkv.h")
set(MONGRELKV_CONFORMANCE_DIR "" CACHE PATH "Directory containing canonical MongrelKV conformance fixtures")
option(BASALT_FETCH_MONGRELKV "Allow CMake FetchContent to download MongrelKV when no local checkout is found" ON)

find_path(_basalt_mongrelkv_inc
  NAMES mongrelkv.h
  HINTS
    "${MONGRELKV_INCLUDE_DIR}"
    "${FETCHCONTENT_SOURCE_DIR_MONGRELKV}/c"
    "$ENV{MONGRELKV_INCLUDE_DIR}"
    "$ENV{MONGRELKV_DIR}/c"
    "${CMAKE_CURRENT_SOURCE_DIR}/../mongrelkv/c"
    "${CMAKE_CURRENT_SOURCE_DIR}/../MongrelKV/c"
  PATH_SUFFIXES
    c
    include
    include/mongrelkv
)

if(NOT _basalt_mongrelkv_inc AND BASALT_FETCH_MONGRELKV AND NOT FETCHCONTENT_FULLY_DISCONNECTED)
  include(FetchContent)
  FetchContent_Declare(
    mongrelkv
    GIT_REPOSITORY https://github.com/visorcraft/MongrelKV.git
    GIT_TAG 9db12b6f6bd7d429a00fa457e7c02799057053e2
  )
  FetchContent_MakeAvailable(mongrelkv)
  find_path(_basalt_mongrelkv_inc NAMES mongrelkv.h HINTS "${mongrelkv_SOURCE_DIR}/c" NO_DEFAULT_PATH)
endif()

if(NOT _basalt_mongrelkv_inc)
  message(FATAL_ERROR
    "MongrelKV header mongrelkv.h not found. Set -DMONGRELKV_INCLUDE_DIR=/path/to/mongrelkv/c, "
    "place the canonical MongrelKV checkout alongside basalt (../mongrelkv/c), "
    "or enable network fetch with -DBASALT_FETCH_MONGRELKV=ON.")
endif()

set(MONGRELKV_INCLUDE_DIR "${_basalt_mongrelkv_inc}" CACHE PATH "Directory containing canonical MongrelKV c/mongrelkv.h" FORCE)
message(STATUS "basalt: MongrelKV header ${MONGRELKV_INCLUDE_DIR}/mongrelkv.h")

if(NOT EXISTS "${MONGRELKV_CONFORMANCE_DIR}/vectors.json")
  foreach(_mk_conf_cand
      "${MONGRELKV_CONFORMANCE_DIR}"
      "$ENV{MONGRELKV_CONFORMANCE_DIR}"
      "${MONGRELKV_INCLUDE_DIR}/../conformance"
      "${mongrelkv_SOURCE_DIR}/conformance"
      "${FETCHCONTENT_SOURCE_DIR_MONGRELKV}/conformance"
      "$ENV{MONGRELKV_DIR}/conformance"
      "${CMAKE_CURRENT_SOURCE_DIR}/../mongrelkv/conformance"
      "${CMAKE_CURRENT_SOURCE_DIR}/../MongrelKV/conformance")
    if(_mk_conf_cand AND EXISTS "${_mk_conf_cand}/vectors.json")
      get_filename_component(_mk_conf_abs "${_mk_conf_cand}" ABSOLUTE)
      set(MONGRELKV_CONFORMANCE_DIR "${_mk_conf_abs}" CACHE PATH "Directory containing canonical MongrelKV conformance fixtures" FORCE)
      break()
    endif()
  endforeach()
endif()
if(MONGRELKV_CONFORMANCE_DIR)
  message(STATUS "basalt: MongrelKV conformance fixtures ${MONGRELKV_CONFORMANCE_DIR}")
endif()
include_directories(SYSTEM "${MONGRELKV_INCLUDE_DIR}")

add_library(mongrelkv_codec STATIC src/core/mongrelkv_codec.c)
set_target_properties(mongrelkv_codec PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_include_directories(mongrelkv_codec PUBLIC "${MONGRELKV_INCLUDE_DIR}")
if(NOT MSVC)
  target_compile_options(mongrelkv_codec PRIVATE -Wall -Wextra)
  if(WERROR)
    target_compile_options(mongrelkv_codec PRIVATE -Werror)
  endif()
  target_link_libraries(mongrelkv_codec PUBLIC m)
endif()

add_library(mongrelkv_core STATIC
  src/core/mongrelkv.cpp
  src/core/mongrelkv_ops.cpp
  src/core/mongrelkv_layouts.cpp
  src/core/mongrelkv_qwen4_layouts.cpp
)
target_include_directories(mongrelkv_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include "${MONGRELKV_INCLUDE_DIR}")
target_link_libraries(mongrelkv_core PUBLIC mongrelkv_codec model_file platform warnings)
