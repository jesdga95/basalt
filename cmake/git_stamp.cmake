# Writes the generated version/build header OUT and the benchmark commit stamp GIT_OUT from the checkout's metadata:
# the release version comes from CMake's project(), the commit and tracked-file dirty state from Git at build time.
# Each file is only rewritten when its content changes, so an unchanged build recompiles nothing.

set(_has_git FALSE)
set(_git "unknown")
set(_dirty 0)
set(_release FALSE)
if(EXISTS "${SRC}/.git")
  execute_process(COMMAND git -C "${SRC}" rev-parse HEAD
                  OUTPUT_VARIABLE _head OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _head_rc)
  if(_head_rc STREQUAL "0" AND NOT _head STREQUAL "")
    execute_process(COMMAND git -C "${SRC}" rev-parse --short HEAD
                    OUTPUT_VARIABLE _short OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _short_rc)
    execute_process(COMMAND git -C "${SRC}" rev-parse --short=10 HEAD
                    OUTPUT_VARIABLE _bench_git OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _bench_rc)
    if(_short_rc STREQUAL "0" AND NOT _short STREQUAL "" AND _bench_rc STREQUAL "0" AND NOT _bench_git STREQUAL "")
      set(_has_git TRUE)
      set(_git "${_bench_git}")
      execute_process(COMMAND git -C "${SRC}" status --porcelain --untracked-files=no
                      OUTPUT_VARIABLE _status OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _status_rc)
      if(_status_rc STREQUAL "0" AND NOT _status STREQUAL "")
        set(_dirty 1)
      endif()
      execute_process(COMMAND git -C "${SRC}" rev-parse -q --verify "refs/tags/v${VERSION}^{commit}"
                      OUTPUT_VARIABLE _tag OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _tag_rc)
      if(_tag_rc STREQUAL "0" AND _tag STREQUAL _head)
        set(_release TRUE)
      endif()
    endif()
  endif()
endif()

if(_has_git)
  if(_release AND _dirty EQUAL 0)
    set(_ident "Basalt v${VERSION} (${_short})")
  else()
    set(_mark "${_short}")
    if(_dirty EQUAL 1)
      string(APPEND _mark "-dirty")
    endif()
    set(_ident "Basalt v${VERSION}-dev (${_mark})")
  endif()
else()
  set(_ident "Basalt v${VERSION}")
endif()

set(_version_text "#define BASALT_VERSION \"${VERSION}\"\n#define BASALT_BUILD_ID \"${_ident}\"\n")
set(_git_text "#define BASALT_BENCH_GIT \"${_git}\"\n#define BASALT_BENCH_DIRTY ${_dirty}\n")

function(_write_if_changed path text)
  get_filename_component(_dir "${path}" DIRECTORY)
  if(_dir)
    file(MAKE_DIRECTORY "${_dir}")
  endif()
  set(_old "")
  if(EXISTS "${path}")
    file(READ "${path}" _old)
  endif()
  if(NOT _old STREQUAL "${text}")
    file(WRITE "${path}" "${text}")
  endif()
endfunction()

_write_if_changed("${OUT}" "${_version_text}")
if(DEFINED GIT_OUT AND NOT GIT_OUT STREQUAL "")
  _write_if_changed("${GIT_OUT}" "${_git_text}")
endif()
