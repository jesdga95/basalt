# data/flags.toml declares every flag once. tools/flags/gen.py writes the engine's rows and help text from it
# (include/basalt/model/flag_table.inc, src/program/cli/flag_help.inc) and they are committed, so the build needs no
# Python. An engine built from rows older than the table would disagree with the server, which reads the table itself:
# the rows carry the byte count and checksum of each section. Hash the hex representation since file(READ) in
# text mode converts CRLF to LF. Only the generator needs to know where each section starts.
set(_flag_table ${CMAKE_CURRENT_SOURCE_DIR}/data/flags.toml)
set(_flag_rows ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/model/flag_table.inc)
file(SIZE ${_flag_table} _flag_size)
file(STRINGS ${_flag_rows} _flag_stamps REGEX "^// table ")
set(_flag_offset 0)
set(_flag_fix "run python3 tools/flags/gen.py and commit what it writes")
foreach(_section preamble engine server bench launcher)
  list(POP_FRONT _flag_stamps _stamp)
  if(NOT _stamp MATCHES "^// table ${_section} (0|[1-9][0-9]*) sha256 ([0-9a-f]+)$" OR CMAKE_MATCH_1 GREATER _flag_size)
    message(FATAL_ERROR "Missing or invalid ${_section} stamp in flag_table.inc: ${_flag_fix}")
  endif()
  file(READ ${_flag_table} _flag_hex OFFSET ${_flag_offset} LIMIT ${CMAKE_MATCH_1} HEX)
  string(SHA256 _flag_sha "${_flag_hex}")
  if(NOT _flag_sha STREQUAL CMAKE_MATCH_2)
    message(FATAL_ERROR "flag_table.inc was not written from this data/flags.toml (${_section}): ${_flag_fix}")
  endif()
  math(EXPR _flag_offset "${_flag_offset} + ${CMAKE_MATCH_1}")
endforeach()
if(_flag_stamps OR NOT _flag_offset EQUAL _flag_size)
  message(FATAL_ERROR "flag_table.inc does not cover exactly data/flags.toml: ${_flag_fix}")
endif()
# a row's masks hold a bit per model in the order of BASALT_BUILTIN_MODELS: rows written for another list are stale too
string(REPLACE ";" "," _flag_models "${BASALT_BUILTIN_MODELS}")
string(SHA256 _flag_models_sha "${_flag_models}")
file(STRINGS ${_flag_rows} _flag_models_stamp REGEX "^// models sha256 " LIMIT_COUNT 1)
if(NOT _flag_models_stamp STREQUAL "// models sha256 ${_flag_models_sha}")
  message(FATAL_ERROR "include/basalt/model/flag_table.inc was written for another list of models than "
                      "cmake/models.cmake's: ${_flag_fix}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_flag_table} ${_flag_rows})
