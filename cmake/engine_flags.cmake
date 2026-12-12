# The long flags the `basalt` program can accept, one string literal each, for `basalt --list-flags`: the server asks the
# binary for them instead of reading it. The names are the "--flag" literals of the command-line and model sources this
# build contains (a model left out of BASALT_MODELS adds none), so a new flag is listed by being written once, where it
# is parsed. Test, parity, bench and tool-main sources are other programs' and are left out, and so are the words
# `basalt serve` and `basalt doctor` read for or hand to the Python server (the server's flags, not the engine's).
set(_flag_dirs src/program/cli src/program/generate src/program/serve src/model)
foreach(_m IN LISTS BASALT_MODELS)
  # qwen35moe has no sources of its own: it is the qwen35 library's second architecture id
  if(_m STREQUAL "qwen35moe")
    set(_m qwen35)
  endif()
  list(APPEND _flag_dirs src/models/${_m})
endforeach()
list(REMOVE_DUPLICATES _flag_dirs)
set(_flag_sources "")
foreach(_d IN LISTS _flag_dirs)
  file(GLOB_RECURSE _found CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${_d}/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/${_d}/*.hpp)
  list(APPEND _flag_sources ${_found})
endforeach()
list(FILTER _flag_sources EXCLUDE REGEX "(_test|_parity|_bench|_main)\\.[ch]pp$|cli/(serve|doctor_run)\\.cpp$|hy4flash/dfly_real\\.cpp$")
set(_flag_names "")
foreach(_f IN LISTS _flag_sources)
  file(READ ${_f} _text)
  string(REGEX MATCHALL "\"--[a-z0-9][a-z0-9-]*\"" _hits "${_text}")
  list(APPEND _flag_names ${_hits})
endforeach()
list(REMOVE_DUPLICATES _flag_names)
list(SORT _flag_names)
string(REPLACE ";" ",\n" _flag_lines "${_flag_names}")
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/engine_flags.inc CONTENT "${_flag_lines}\n" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_flag_sources})
