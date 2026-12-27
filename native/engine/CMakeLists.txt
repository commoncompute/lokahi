cmake_minimum_required(VERSION 3.20)
if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS deployment target")
endif()
project(lokahi_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(APPLE)
  set(LOKAHI_METAL_DEFAULT ON)
else()
  set(LOKAHI_METAL_DEFAULT OFF)
endif()
option(LOKAHI_METAL "Build the Metal GPU backend (macOS only)" ${LOKAHI_METAL_DEFAULT})
option(LOKAHI_CHECK_METAL_SHADERS "Compile shaders with xcrun metal at build time as a syntax check" OFF)
option(LOKAHI_PRECOMPILE_METALLIB "Precompile Metal shaders into embedded .metallib when xcrun metal is available" ON)

add_compile_options(-Wall -Wextra -Wno-unused-parameter)

set(LOKAHI_CORE_SOURCES
  src/c_api.cpp
  src/chat_template.cpp
  src/conversation_cache.cpp
  src/decoder.cpp
  src/gemma4_unified_vision.cpp
  src/gemma4_vision.cpp
  src/glm_ocr_vision.cpp
  src/json.cpp
  src/governor.cpp
  src/kv_paged.cpp
  src/kv_spill.cpp
  src/model.cpp
  src/quant.cpp
  src/qwen3_5_vision.cpp
  src/regex.cpp
  src/safetensors.cpp
  src/sampling.cpp
  src/speculation.cpp
  src/siglip.cpp
  src/service.cpp
  src/text_stream.cpp
  src/thread_pool.cpp
  src/tokenizer.cpp
  src/turboquant.cpp
  src/unicode.cpp
  src/vision.cpp
  src/weight_streamer.cpp
  src/wire.cpp
)

if(LOKAHI_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "LOKAHI_METAL requires macOS")
  endif()
  enable_language(OBJCXX)
  # Embed the Metal source so the library has no build-time dependency on the
  # Metal toolchain; pipelines are compiled once at model load.
  set(LOKAHI_SHADER ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/decoder_kernels.metal)
  set(LOKAHI_SHADER_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/decoder_kernels_source.h)
  set(LOKAHI_PAGED_SHADER ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/turboquant_attention.metal)
  set(LOKAHI_PAGED_SHADER_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/turboquant_attention_source.h)
  add_custom_command(
    OUTPUT ${LOKAHI_SHADER_HEADER}
    COMMAND ${CMAKE_COMMAND} -DINPUT=${LOKAHI_SHADER} -DOUTPUT=${LOKAHI_SHADER_HEADER}
            -DSYMBOL=kDecoderKernelSource -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake
    DEPENDS ${LOKAHI_SHADER} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake
    COMMENT "Embedding Metal kernels")
  add_custom_command(
    OUTPUT ${LOKAHI_PAGED_SHADER_HEADER}
    COMMAND ${CMAKE_COMMAND} -DINPUT=${LOKAHI_PAGED_SHADER} -DOUTPUT=${LOKAHI_PAGED_SHADER_HEADER}
            -DSYMBOL=kTurboQuantAttentionSource -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake
    DEPENDS ${LOKAHI_PAGED_SHADER} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake
    COMMENT "Embedding Metal paged attention")
  list(APPEND LOKAHI_CORE_SOURCES src/governor_darwin.mm src/video_ingest.mm src/metal/metal_decoder.mm src/metal/metal_paged_kv.mm src/metal/metal_vision.mm src/metal/metal_weight_io.mm
       src/metal/gpu_cores.cpp ${LOKAHI_SHADER_HEADER} ${LOKAHI_PAGED_SHADER_HEADER})
  set(LOKAHI_HAS_PRECOMPILED_METALLIB OFF)
  if(LOKAHI_PRECOMPILE_METALLIB)
    execute_process(COMMAND xcrun -sdk macosx metal --version
                    RESULT_VARIABLE LOKAHI_METAL_RC OUTPUT_QUIET ERROR_QUIET)
    execute_process(COMMAND xcrun -sdk macosx metallib --version
                    RESULT_VARIABLE LOKAHI_METALLIB_RC OUTPUT_QUIET ERROR_QUIET)
    if(LOKAHI_METAL_RC EQUAL 0 AND LOKAHI_METALLIB_RC EQUAL 0)
      set(LOKAHI_HAS_PRECOMPILED_METALLIB ON)
      set(LOKAHI_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
      add_custom_command(
        OUTPUT ${LOKAHI_GEN_DIR}/decoder_kernels_30.metallib ${LOKAHI_GEN_DIR}/decoder_kernels_30_metallib.h
        COMMAND xcrun -sdk macosx metal -std=metal3.0 -O2 -c ${LOKAHI_SHADER} -o ${LOKAHI_GEN_DIR}/decoder_kernels_30.air
        COMMAND xcrun -sdk macosx metallib ${LOKAHI_GEN_DIR}/decoder_kernels_30.air -o ${LOKAHI_GEN_DIR}/decoder_kernels_30.metallib
        COMMAND ${CMAKE_COMMAND} -DINPUT=${LOKAHI_GEN_DIR}/decoder_kernels_30.metallib
                -DOUTPUT=${LOKAHI_GEN_DIR}/decoder_kernels_30_metallib.h
                -DSYMBOL=kDecoderMetallib30 -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake
        DEPENDS ${LOKAHI_SHADER} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake
        COMMENT "Precompiling Metal 3.0 decoder kernels (.metallib)")
      add_custom_command(
        OUTPUT ${LOKAHI_GEN_DIR}/decoder_kernels_31.metallib ${LOKAHI_GEN_DIR}/decoder_kernels_31_metallib.h
        COMMAND xcrun -sdk macosx metal -std=metal3.1 -O2 -c ${LOKAHI_SHADER} -o ${LOKAHI_GEN_DIR}/decoder_kernels_31.air
        COMMAND xcrun -sdk macosx metallib ${LOKAHI_GEN_DIR}/decoder_kernels_31.air -o ${LOKAHI_GEN_DIR}/decoder_kernels_31.metallib
        COMMAND ${CMAKE_COMMAND} -DINPUT=${LOKAHI_GEN_DIR}/decoder_kernels_31.metallib
                -DOUTPUT=${LOKAHI_GEN_DIR}/decoder_kernels_31_metallib.h
                -DSYMBOL=kDecoderMetallib31 -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake
        DEPENDS ${LOKAHI_SHADER} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake
        COMMENT "Precompiling Metal 3.1 decoder kernels (.metallib)")
      add_custom_command(
        OUTPUT ${LOKAHI_GEN_DIR}/turboquant_attention_30.metallib ${LOKAHI_GEN_DIR}/turboquant_attention_30_metallib.h
        COMMAND xcrun -sdk macosx metal -std=metal3.0 -O2 -c ${LOKAHI_PAGED_SHADER} -o ${LOKAHI_GEN_DIR}/turboquant_attention_30.air
        COMMAND xcrun -sdk macosx metallib ${LOKAHI_GEN_DIR}/turboquant_attention_30.air -o ${LOKAHI_GEN_DIR}/turboquant_attention_30.metallib
        COMMAND ${CMAKE_COMMAND} -DINPUT=${LOKAHI_GEN_DIR}/turboquant_attention_30.metallib
                -DOUTPUT=${LOKAHI_GEN_DIR}/turboquant_attention_30_metallib.h
                -DSYMBOL=kTurboQuantMetallib30 -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake
        DEPENDS ${LOKAHI_PAGED_SHADER} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake
        COMMENT "Precompiling Metal 3.0 paged attention kernels (.metallib)")
      list(APPEND LOKAHI_CORE_SOURCES
           ${LOKAHI_GEN_DIR}/decoder_kernels_30_metallib.h
           ${LOKAHI_GEN_DIR}/decoder_kernels_31_metallib.h
           ${LOKAHI_GEN_DIR}/turboquant_attention_30_metallib.h)
    endif()
  endif()
  if(LOKAHI_CHECK_METAL_SHADERS)
    add_custom_target(lokahi_shader_check ALL
      COMMAND xcrun -sdk macosx metal -std=metal3.0 -Werror -c ${LOKAHI_SHADER}
              -o ${CMAKE_CURRENT_BINARY_DIR}/decoder_kernels.air
      COMMAND xcrun -sdk macosx metal -std=metal3.0 -Werror -c ${LOKAHI_PAGED_SHADER}
              -o ${CMAKE_CURRENT_BINARY_DIR}/turboquant_attention.air
      COMMAND xcrun -sdk macosx metal -std=metal3.0 -Werror -DLOKAHI_PAGED_MATRIX=1 -DLOKAHI_PAIRED_HEADS=1 -c ${LOKAHI_PAGED_SHADER}
              -o ${CMAKE_CURRENT_BINARY_DIR}/turboquant_matrix_attention.air
      COMMAND xcrun -sdk macosx metal -std=metal3.0 -Werror -DLOKAHI_CHANNEL_KEYS=1 -DLOKAHI_PAIRED_HEADS=1
              -DLOKAHI_VALUE_CORRECTION=1 -DLOKAHI_PACKED_HEAD_WIDTH=512 -fno-fast-math -c ${LOKAHI_PAGED_SHADER}
              -o ${CMAKE_CURRENT_BINARY_DIR}/turboquant_paired_channel_attention.air
      DEPENDS ${LOKAHI_SHADER} ${LOKAHI_PAGED_SHADER}
      COMMENT "Checking Metal kernels with xcrun metal")
  endif()
endif()

add_library(lokahi_core STATIC ${LOKAHI_CORE_SOURCES})
target_include_directories(lokahi_core
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
find_package(Threads REQUIRED)
target_link_libraries(lokahi_core PUBLIC Threads::Threads)
if(APPLE)
  target_link_libraries(lokahi_core PUBLIC "-framework Accelerate")
endif()
if(LOKAHI_METAL)
  target_compile_definitions(lokahi_core PUBLIC LOKAHI_WITH_METAL=1)
  if(LOKAHI_HAS_PRECOMPILED_METALLIB)
    target_compile_definitions(lokahi_core PRIVATE LOKAHI_HAS_PRECOMPILED_METALLIB=1)
  endif()
  set_source_files_properties(src/governor_darwin.mm src/video_ingest.mm src/metal/metal_decoder.mm src/metal/metal_paged_kv.mm src/metal/metal_vision.mm src/metal/metal_weight_io.mm
                              PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  target_link_libraries(lokahi_core PUBLIC "-framework Foundation" "-framework Metal" "-framework IOKit"
                        "-framework CoreFoundation" "-framework AVFoundation" "-framework VideoToolbox" "-framework CoreVideo"
                        "-framework CoreMedia" "-framework CoreGraphics")
endif()

# Shared library exposing the C ABI (include/lokahi/lokahi.h).
add_library(lokahi SHARED src/c_api_export.cpp)
target_link_libraries(lokahi PRIVATE lokahi_core)
if(APPLE)
  target_link_options(lokahi PRIVATE -Wl,-all_load)
else()
  target_link_options(lokahi PRIVATE -Wl,--whole-archive $<TARGET_FILE:lokahi_core> -Wl,--no-whole-archive)
endif()

add_executable(lokahi_cli tools/lokahi_cli.cpp)
set_target_properties(lokahi_cli PROPERTIES OUTPUT_NAME lokahi)
target_link_libraries(lokahi_cli PRIVATE lokahi_core)

add_executable(lokahi_kv_retrieval_probe EXCLUDE_FROM_ALL tools/kv_retrieval_probe.cpp)
target_link_libraries(lokahi_kv_retrieval_probe PRIVATE lokahi_core)

enable_testing()
add_executable(lokahi_engine_tests tests/engine_tests.cpp)
target_link_libraries(lokahi_engine_tests PRIVATE lokahi_core)
add_test(NAME lokahi_engine_tests COMMAND lokahi_engine_tests)
add_executable(lokahi_kv_paged_tests tests/kv_paged_tests.cpp)
target_link_libraries(lokahi_kv_paged_tests PRIVATE lokahi_core)
add_test(NAME lokahi_kv_paged_tests COMMAND lokahi_kv_paged_tests)
if(APPLE)
  add_executable(lokahi_kv_spill_tests tests/kv_spill_tests.cpp)
  target_link_libraries(lokahi_kv_spill_tests PRIVATE lokahi_core)
  add_test(NAME lokahi_kv_spill_tests COMMAND lokahi_kv_spill_tests)
  set_tests_properties(lokahi_kv_spill_tests PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(lokahi_kv_checkpoint_bench tools/kv_checkpoint_bench.cpp)
  target_link_libraries(lokahi_kv_checkpoint_bench PRIVATE lokahi_core)
  add_executable(lokahi_kv_checkpoint_attention EXCLUDE_FROM_ALL tools/kv_checkpoint_attention.cpp)
  target_link_libraries(lokahi_kv_checkpoint_attention PRIVATE lokahi_core)
endif()
if(LOKAHI_METAL)
  add_executable(lokahi_kv_restore_bench tools/kv_restore_bench.cpp)
  target_link_libraries(lokahi_kv_restore_bench PRIVATE lokahi_core)
  add_executable(lokahi_kv_decode_bench EXCLUDE_FROM_ALL tools/kv_decode_bench.mm)
  target_link_libraries(lokahi_kv_decode_bench PRIVATE lokahi_core)
  add_executable(lokahi_kv_paged_metal_tests tests/kv_paged_metal_tests.mm)
  set_source_files_properties(tests/kv_paged_metal_tests.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  target_link_libraries(lokahi_kv_paged_metal_tests PRIVATE lokahi_core)
  add_test(NAME lokahi_kv_paged_metal_tests COMMAND lokahi_kv_paged_metal_tests)
  set_tests_properties(lokahi_kv_paged_metal_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
