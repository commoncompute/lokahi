# Writes binary INPUT as a C++ byte array named SYMBOL (+ SYMBOL_size) into OUTPUT.
file(READ "${INPUT}" HEX_CONTENT HEX)
string(LENGTH "${HEX_CONTENT}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTE_LIST "${HEX_CONTENT}")
get_filename_component(OUTPUT_DIR "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${OUTPUT_DIR}")
file(WRITE "${OUTPUT}"
  "// Generated from ${INPUT}; do not edit.\n#pragma once\n#include <cstddef>\n"
  "static const unsigned char ${SYMBOL}[] = {${BYTE_LIST}};\n"
  "static const size_t ${SYMBOL}_size = ${BYTE_LEN};\n")
