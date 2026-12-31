cmake_minimum_required(VERSION 3.22)
project(GlacierEngine VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(APPLE)
    option(STRIX_ENABLE_VULKAN "Enable Vulkan backend" OFF)
    option(STRIX_ENABLE_METAL "Enable Apple Metal 4 backend" ON)
else()
    option(STRIX_ENABLE_VULKAN "Enable Vulkan backend" ON)
    option(STRIX_ENABLE_METAL "Enable Apple Metal 4 backend" OFF)
endif()

if(WIN32 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    option(STRIX_NATIVE_ZNVER5 "Compile CPU kernels with Zen 5 AVX-512" OFF)
else()
    option(STRIX_NATIVE_ZNVER5 "Compile CPU kernels with -march=znver5 (AMD Zen 5 AVX-512)" ON)
endif()
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(STRIX_NATIVE_ZNVER5 OFF CACHE BOOL "Compile CPU kernels with Zen 5 AVX-512" FORCE)
endif()

set(STRIX_PRECOMPILED_SHADER_DIR "" CACHE PATH "Optional directory with precompiled *.spv shaders (fallback when glslc is unavailable)")

find_package(Threads REQUIRED)
find_package(OpenMP)

set(STRIX_GLSLC "")
if(STRIX_ENABLE_VULKAN)
    find_package(Vulkan REQUIRED)

    # Locate glslc: explicit GLSLC_EXECUTABLE > Vulkan::glslc > VULKAN_SDK / PATH
    if(GLSLC_EXECUTABLE AND EXISTS "${GLSLC_EXECUTABLE}")
        set(STRIX_GLSLC "${GLSLC_EXECUTABLE}")
    elseif(TARGET Vulkan::glslc)
        get_target_property(_vk_glslc Vulkan::glslc IMPORTED_LOCATION)
        if(_vk_glslc AND EXISTS "${_vk_glslc}")
            set(STRIX_GLSLC "${_vk_glslc}")
        endif()
    endif()
    if(NOT STRIX_GLSLC)
        find_program(GLSLC_EXECUTABLE
            NAMES glslc glslc.exe
            HINTS
                "$ENV{VULKAN_SDK}/Bin"
                "$ENV{VULKAN_SDK}/bin"
                "${Vulkan_INCLUDE_DIR}/../Bin"
                "${Vulkan_INCLUDE_DIR}/../bin"
        )
        if(GLSLC_EXECUTABLE)
            set(STRIX_GLSLC "${GLSLC_EXECUTABLE}")
        endif()
    endif()
endif()

# Common optimization flags
set(STRIX_SIMD_EXTRA_FLAGS "")
if(MSVC)
    set(STRIX_CXX_FLAGS $<$<NOT:$<CONFIG:Debug>>:/O2> /W3 /bigobj /EHsc)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        if(STRIX_NATIVE_ZNVER5)
            list(APPEND STRIX_CXX_FLAGS /arch:AVX512)
        else()
            list(APPEND STRIX_CXX_FLAGS /arch:AVX2)
        endif()
    endif()
else()
    set(STRIX_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter -fPIC)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        if(STRIX_NATIVE_ZNVER5)
            list(APPEND STRIX_CXX_FLAGS -march=znver5 -mtune=znver5)
        else()
            list(APPEND STRIX_CXX_FLAGS -march=native)
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        if(NOT APPLE)
            list(APPEND STRIX_CXX_FLAGS -mcpu=native)
        endif()
    endif()
    set(STRIX_SIMD_EXTRA_FLAGS -funroll-loops)
endif()

# ---------------------------------------------------------------------------
# Shader compilation (GLSL 460 -> SPIR-V 1.6 / Vulkan 1.3)
# ---------------------------------------------------------------------------
set(STRIX_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
if(STRIX_ENABLE_VULKAN)
    file(GLOB STRIX_SHADER_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
    file(MAKE_DIRECTORY "${STRIX_SPV_DIR}")

    set(STRIX_NOCOOP_SHADERS
        moe_fused_down_combine
        moe_fused_gate_up_swiglu
    )

    set(STRIX_SPV_OUTPUTS "")
    if(STRIX_GLSLC)
        message(STATUS "Glacier.Engine: compiling shaders with ${STRIX_GLSLC}")
        foreach(SHADER_SRC ${STRIX_SHADER_SOURCES})
            get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME_WE)
            set(SPV_OUT "${STRIX_SPV_DIR}/${SHADER_NAME}.spv")
            add_custom_command(
                OUTPUT "${SPV_OUT}"
                COMMAND "${STRIX_GLSLC}" --target-env=vulkan1.3 -O "${SHADER_SRC}" -o "${SPV_OUT}"
                DEPENDS "${SHADER_SRC}"
                COMMENT "Compiling GLSL shader ${SHADER_NAME}.comp -> ${SHADER_NAME}.spv"
                VERBATIM
            )
            list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
        endforeach()
        foreach(NOCOOP_NAME ${STRIX_NOCOOP_SHADERS})
            set(SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${NOCOOP_NAME}.comp")
            if(EXISTS "${SHADER_SRC}")
                set(SPV_OUT "${STRIX_SPV_DIR}/${NOCOOP_NAME}_nocoop.spv")
                add_custom_command(
                    OUTPUT "${SPV_OUT}"
                    COMMAND "${STRIX_GLSLC}" --target-env=vulkan1.3 -O -DSTRIX_NO_COOPMAT=1 "${SHADER_SRC}" -o "${SPV_OUT}"
                    DEPENDS "${SHADER_SRC}"
                    COMMENT "Compiling non-coopmat GLSL shader ${NOCOOP_NAME}.comp -> ${NOCOOP_NAME}_nocoop.spv"
                    VERBATIM
                )
                list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
            endif()
        endforeach()
    elseif(STRIX_PRECOMPILED_SHADER_DIR AND EXISTS "${STRIX_PRECOMPILED_SHADER_DIR}")
        message(STATUS "Glacier.Engine: glslc not found; copying precompiled shaders from ${STRIX_PRECOMPILED_SHADER_DIR}")
        foreach(SHADER_SRC ${STRIX_SHADER_SOURCES})
            get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME_WE)
            set(SPV_SRC "${STRIX_PRECOMPILED_SHADER_DIR}/${SHADER_NAME}.spv")
            set(SPV_OUT "${STRIX_SPV_DIR}/${SHADER_NAME}.spv")
            if(NOT EXISTS "${SPV_SRC}")
                message(FATAL_ERROR "Missing precompiled shader ${SPV_SRC} for ${SHADER_NAME}.comp")
            endif()
            add_custom_command(
                OUTPUT "${SPV_OUT}"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SPV_SRC}" "${SPV_OUT}"
                DEPENDS "${SPV_SRC}"
                COMMENT "Copying precompiled shader ${SHADER_NAME}.spv"
                VERBATIM
            )
            list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
        endforeach()
        foreach(NOCOOP_NAME ${STRIX_NOCOOP_SHADERS})
            set(SPV_SRC "${STRIX_PRECOMPILED_SHADER_DIR}/${NOCOOP_NAME}_nocoop.spv")
            set(SPV_OUT "${STRIX_SPV_DIR}/${NOCOOP_NAME}_nocoop.spv")
            if(EXISTS "${SPV_SRC}")
                add_custom_command(
                    OUTPUT "${SPV_OUT}"
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SPV_SRC}" "${SPV_OUT}"
                    DEPENDS "${SPV_SRC}"
                    COMMENT "Copying precompiled shader ${NOCOOP_NAME}_nocoop.spv"
                    VERBATIM
                )
                list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
            endif()
        endforeach()
    else()
        message(FATAL_ERROR "glslc not found! Install Vulkan SDK (glslc) or pass -DSTRIX_PRECOMPILED_SHADER_DIR=<dir>.")
    endif()

    add_custom_target(strix_shaders ALL DEPENDS ${STRIX_SPV_OUTPUTS})
endif()

# ---------------------------------------------------------------------------
# Core runtime library (owned by core-arch: gguf, vk_runtime, ple_engram, tokenizer)
# ---------------------------------------------------------------------------
set(STRIX_CORE_SOURCES
    src/gguf_loader.cpp
    src/vk_runtime.cpp
    src/ple_engram.cpp
    src/tokenizer.cpp
    src/grammar.cpp
    src/expert_memory_manager.cpp
    src/exact_bithead.cpp
    src/suffix_decoder.cpp
    src/eora_sidecar.cpp
    src/horizon_kv.cpp
)

add_library(strix_core STATIC ${STRIX_CORE_SOURCES})
target_include_directories(strix_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(strix_core PRIVATE ${STRIX_CXX_FLAGS})
if(WIN32)
    target_compile_definitions(strix_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
endif()
if(STRIX_ENABLE_VULKAN)
    target_compile_definitions(strix_core PUBLIC STRIX_HAS_VULKAN=1 STRIX_DEFAULT_SHADER_DIR="${STRIX_SPV_DIR}")
    target_link_libraries(strix_core PUBLIC Vulkan::Vulkan Threads::Threads)
else()
    target_compile_definitions(strix_core PUBLIC STRIX_HAS_VULKAN=0 STRIX_DEFAULT_SHADER_DIR="")
    target_link_libraries(strix_core PUBLIC Threads::Threads)
endif()
if(UNIX)
    target_link_libraries(strix_core PUBLIC ${CMAKE_DL_LIBS})
endif()
if(STRIX_ENABLE_METAL)
    target_compile_definitions(strix_core PUBLIC STRIX_HAS_METAL=1)
else()
    target_compile_definitions(strix_core PUBLIC STRIX_HAS_METAL=0)
endif()

# ---------------------------------------------------------------------------
# AVX-512 / AVX2 SIMD kernels library (owned by cpu-avx512-bridge)
# ---------------------------------------------------------------------------
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/avx512_kernels.cpp")
    add_library(strix_avx512 STATIC src/avx512_kernels.cpp)
    target_include_directories(strix_avx512 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_avx512 PRIVATE ${STRIX_CXX_FLAGS} ${STRIX_SIMD_EXTRA_FLAGS})
    target_link_libraries(strix_avx512 PUBLIC strix_core)
    if(WIN32)
        target_link_libraries(strix_avx512 PUBLIC Synchronization)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(strix_avx512 PUBLIC OpenMP::OpenMP_CXX)
    endif()
    set(STRIX_HAS_AVX512 TRUE)
else()
    set(STRIX_HAS_AVX512 FALSE)
endif()

# ---------------------------------------------------------------------------
# Apple Silicon (ARM64 NEON / scalar parity + Metal 4 backend)
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/backends/apple/CMakeLists.apple.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/backends/apple/CMakeLists.apple.cmake")
endif()
if(STRIX_HAS_AVX512 AND TARGET strix_neon)
    target_compile_definitions(strix_neon PRIVATE STRIX_DISABLE_AVX512_NEON_BRIDGE=1)
endif()

# ---------------------------------------------------------------------------
# Vulkan kernel dispatch library (owned by vk-kernels)
# ---------------------------------------------------------------------------
if(STRIX_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk_kernels.cpp")
    add_library(strix_vk_kernels STATIC src/vk_kernels.cpp)
    target_include_directories(strix_vk_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_vk_kernels PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix_vk_kernels PUBLIC strix_core)
    add_dependencies(strix_vk_kernels strix_shaders)
    set(STRIX_HAS_VK_KERNELS TRUE)
else()
    set(STRIX_HAS_VK_KERNELS FALSE)
endif()

# ---------------------------------------------------------------------------
# Full inference engine library (owned by engine-spec)
# ---------------------------------------------------------------------------
set(STRIX_ENGINE_SOURCES "")
foreach(ENG_SRC
    src/qwen4_runner.cpp
    src/nemochonk_runner.cpp
    src/nemochonk_moe.cpp
    src/mtp_speculator.cpp
    src/csv_svd_lmhead.cpp
    src/dflash2_drafter.cpp
    src/speculative_drafter.cpp
    src/gemma4_runner.cpp
    src/gemma4_multimodal.cpp
    src/muse_glimmer_vision.cpp
    src/dory2_runner.cpp
    src/nemotron_h_runner.cpp
    src/dense_gqa_runner.cpp)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${ENG_SRC}")
        list(APPEND STRIX_ENGINE_SOURCES "${ENG_SRC}")
    endif()
endforeach()

if(STRIX_ENGINE_SOURCES AND (STRIX_HAS_AVX512 OR STRIX_HAS_NEON))
    add_library(strix_engine STATIC ${STRIX_ENGINE_SOURCES})
    add_library(Glacier::Engine ALIAS strix_engine)
    target_include_directories(strix_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_engine PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix_engine PUBLIC strix_core)
    if(STRIX_HAS_AVX512)
        target_link_libraries(strix_engine PUBLIC strix_avx512)
    endif()
    if(STRIX_HAS_NEON)
        target_link_libraries(strix_engine PUBLIC strix_neon)
    endif()
    if(STRIX_HAS_METAL_BACKEND)
        target_link_libraries(strix_engine PUBLIC strix_metal)
    endif()
    if(STRIX_HAS_VK_KERNELS)
        target_link_libraries(strix_engine PUBLIC strix_vk_kernels)
    endif()

    # Shared library C ABI (libglacier_strix.so / glacier_strix.dll) for Glacier.Inference P/Invoke
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_c_api.cpp")
        add_library(glacier_strix SHARED
            src/strix_c_api.cpp
        )
        if(WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk_moe.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/glacier_strix.def")
            target_sources(glacier_strix PRIVATE src/glacier_strix.def)
        endif()
        target_include_directories(glacier_strix PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_options(glacier_strix PRIVATE ${STRIX_CXX_FLAGS} ${STRIX_SIMD_EXTRA_FLAGS})
        target_compile_definitions(glacier_strix PRIVATE STRIX_BUILD_SHARED)
        target_link_libraries(glacier_strix PRIVATE strix_engine Threads::Threads)
        set_target_properties(glacier_strix PROPERTIES
            OUTPUT_NAME "glacier_strix"
            CXX_VISIBILITY_PRESET default
        )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c_api.cpp")
            enable_testing()
            add_executable(test_c_api tests/test_c_api.cpp)
            target_include_directories(test_c_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            target_compile_options(test_c_api PRIVATE ${STRIX_CXX_FLAGS})
            if(WIN32)
                target_compile_definitions(test_c_api PRIVATE STRIX_USE_SHARED)
                add_custom_command(TARGET test_c_api POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:glacier_strix> $<TARGET_FILE_DIR:test_c_api>)
            endif()
            target_link_libraries(test_c_api PRIVATE glacier_strix)
            add_test(NAME test_c_api COMMAND test_c_api)
        endif()
    endif()

    # Standalone benchmark & parity verification CLI
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_main.cpp")
        add_executable(strix-bench src/strix_main.cpp)
        target_compile_options(strix-bench PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(strix-bench PRIVATE strix_engine)
    endif()

    # Nemochonk Variable-Quant sensitivity profiler & Core GGUF repacker (requires Vulkan)
    if(STRIX_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_nemochonk_varquant.cpp")
        add_executable(strix-nemochonk-varquant src/strix_nemochonk_varquant.cpp)
        target_compile_options(strix-nemochonk-varquant PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(strix-nemochonk-varquant PRIVATE strix_engine Threads::Threads)
    endif()

    # OpenAI-compatible HTTP + StrixLink-PQ v1 server for eval_bench + multi-agent --team/--swarm router
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_server.cpp")
        add_executable(strix-serve
            src/strix_server.cpp
            src/team_router.cpp
            src/strix_link.cpp
            src/neuralese.cpp
        )
        target_compile_options(strix-serve PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(strix-serve PRIVATE strix_engine Threads::Threads)
        if(WIN32)
            target_link_libraries(strix-serve PRIVATE ws2_32 bcrypt)
        endif()
    endif()
endif()

# Standalone StrixLink-PQ v1 sidecar reverse proxy + lazy model supervisor (zero Vulkan/engine deps)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link_proxy_main.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/lazy_model_supervisor.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link.cpp")
    add_executable(strix-link-proxy
        src/strix_link_proxy_main.cpp
        src/lazy_model_supervisor.cpp
        src/strix_link.cpp
    )
    target_include_directories(strix-link-proxy PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix-link-proxy PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(strix-link-proxy PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(strix-link-proxy PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(strix-link-proxy PRIVATE Threads::Threads)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lazy_model_supervisor.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lazy_mock_child.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/lazy_model_supervisor.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link.cpp")
    enable_testing()
    add_executable(test_lazy_mock_child tests/test_lazy_mock_child.cpp)
    target_compile_options(test_lazy_mock_child PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_lazy_mock_child PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(test_lazy_mock_child PRIVATE ws2_32)
    endif()
    target_link_libraries(test_lazy_mock_child PRIVATE Threads::Threads)

    add_executable(test_lazy_model_supervisor
        tests/test_lazy_model_supervisor.cpp
        src/lazy_model_supervisor.cpp
        src/strix_link.cpp
    )
    target_include_directories(test_lazy_model_supervisor PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_lazy_model_supervisor PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_lazy_model_supervisor PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(test_lazy_model_supervisor PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(test_lazy_model_supervisor PRIVATE Threads::Threads)
    if(TARGET strix-link-proxy)
        add_dependencies(test_lazy_model_supervisor test_lazy_mock_child strix-link-proxy)
        add_test(NAME test_lazy_model_supervisor
                 COMMAND test_lazy_model_supervisor $<TARGET_FILE:test_lazy_mock_child> $<TARGET_FILE:strix-link-proxy>)
    else()
        add_dependencies(test_lazy_model_supervisor test_lazy_mock_child)
        add_test(NAME test_lazy_model_supervisor
                 COMMAND test_lazy_model_supervisor $<TARGET_FILE:test_lazy_mock_child>)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strix_link.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link.cpp")
    enable_testing()
    add_executable(test_strix_link tests/test_strix_link.cpp src/strix_link.cpp)
    target_include_directories(test_strix_link PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_strix_link PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_strix_link PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(test_strix_link PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(test_strix_link PRIVATE Threads::Threads)
    add_test(NAME test_strix_link COMMAND test_strix_link)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_neuralese.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/neuralese.cpp")
    enable_testing()
    add_executable(test_neuralese tests/test_neuralese.cpp src/neuralese.cpp)
    target_include_directories(test_neuralese PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_neuralese PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_neuralese PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_neuralese PRIVATE Threads::Threads)
    add_test(NAME test_neuralese COMMAND test_neuralese)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_team_router.cpp")
    enable_testing()
    add_executable(test_team_router
        tests/test_team_router.cpp
        src/team_router.cpp
        src/strix_link.cpp
        src/neuralese.cpp
    )
    target_include_directories(test_team_router PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_team_router PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_team_router PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(test_team_router PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(test_team_router PRIVATE Threads::Threads)
    add_test(NAME test_team_router COMMAND test_team_router)
endif()

if((STRIX_HAS_AVX512 OR STRIX_HAS_NEON) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hybrid_router.cpp")
    enable_testing()
    add_executable(strix-hybrid-router-tests tests/test_hybrid_router.cpp)
    target_compile_options(strix-hybrid-router-tests PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix-hybrid-router-tests PRIVATE strix_core)
    add_test(NAME strix_hybrid_router_tests COMMAND strix-hybrid-router-tests)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemochonk_moe.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk_moe.cpp")
    enable_testing()
    add_executable(test_nemochonk_moe tests/test_nemochonk_moe.cpp src/nemochonk_moe.cpp)
    target_include_directories(test_nemochonk_moe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_nemochonk_moe PRIVATE ${STRIX_CXX_FLAGS} ${STRIX_SIMD_EXTRA_FLAGS})
    if(WIN32)
        target_compile_definitions(test_nemochonk_moe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_nemochonk_moe PRIVATE Threads::Threads)
    add_test(NAME test_nemochonk_moe COMMAND test_nemochonk_moe)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_eora_sidecar.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/eora_sidecar.cpp")
    enable_testing()
    add_executable(test_eora_sidecar tests/test_eora_sidecar.cpp)
    target_include_directories(test_eora_sidecar PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_eora_sidecar PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_eora_sidecar PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_eora_sidecar PRIVATE strix_core Threads::Threads)
    if(STRIX_ENABLE_VULKAN)
        add_dependencies(test_eora_sidecar strix_shaders)
    endif()
    add_test(NAME test_eora_sidecar COMMAND test_eora_sidecar)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parser_regressions.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk_moe.cpp")
    enable_testing()
    add_executable(test_parser_regressions tests/test_parser_regressions.cpp src/nemochonk_moe.cpp)
    target_include_directories(test_parser_regressions PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_parser_regressions PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(test_parser_regressions PRIVATE strix_core Threads::Threads)
    add_test(NAME test_parser_regressions COMMAND test_parser_regressions)
endif()

if(STRIX_ENABLE_VULKAN AND TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemochonk_runner.cpp")
    enable_testing()
    add_executable(test_nemochonk_runner tests/test_nemochonk_runner.cpp)
    target_include_directories(test_nemochonk_runner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_nemochonk_runner PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_nemochonk_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_nemochonk_runner PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_nemochonk_runner strix_shaders)
    endif()
    add_test(NAME test_nemochonk_runner COMMAND test_nemochonk_runner)
endif()

if((STRIX_HAS_AVX512 OR STRIX_HAS_NEON) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_simd_parity.cpp")
    enable_testing()
    add_executable(test_simd_parity tests/test_simd_parity.cpp)
    target_compile_options(test_simd_parity PRIVATE ${STRIX_CXX_FLAGS})
    if(STRIX_HAS_AVX512)
        target_link_libraries(test_simd_parity PRIVATE strix_avx512)
    endif()
    if(STRIX_HAS_NEON)
        target_link_libraries(test_simd_parity PRIVATE strix_neon)
    endif()
    add_test(NAME test_simd_parity COMMAND test_simd_parity)
endif()

if((STRIX_HAS_AVX512 OR STRIX_HAS_NEON) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_expert_memory_manager.cpp")
    enable_testing()
    add_executable(test_expert_memory_manager tests/test_expert_memory_manager.cpp)
    target_include_directories(test_expert_memory_manager PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_expert_memory_manager PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_expert_memory_manager PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_expert_memory_manager PRIVATE strix_core Threads::Threads)
    if(STRIX_HAS_AVX512)
        target_link_libraries(test_expert_memory_manager PRIVATE strix_avx512)
    endif()
    if(STRIX_HAS_NEON)
        target_link_libraries(test_expert_memory_manager PRIVATE strix_neon)
    endif()
    add_test(NAME test_expert_memory_manager COMMAND test_expert_memory_manager)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_expert_slab_cache.cpp")
    enable_testing()
    add_executable(test_expert_slab_cache tests/test_expert_slab_cache.cpp)
    target_include_directories(test_expert_slab_cache PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_expert_slab_cache PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_expert_slab_cache PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_expert_slab_cache PRIVATE strix_core Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_expert_slab_cache strix_shaders)
    endif()
    add_test(NAME test_expert_slab_cache COMMAND test_expert_slab_cache)
endif()

if(TARGET strix_engine AND STRIX_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_flatquant_htq2_vk.cpp")
    enable_testing()
    add_executable(test_flatquant_htq2_vk tests/test_flatquant_htq2_vk.cpp)
    target_include_directories(test_flatquant_htq2_vk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_flatquant_htq2_vk PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_flatquant_htq2_vk PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_flatquant_htq2_vk PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_flatquant_htq2_vk strix_shaders)
    endif()
    add_test(NAME test_flatquant_htq2_vk COMMAND test_flatquant_htq2_vk)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_dispatch_policy.cpp")
    enable_testing()
    add_executable(test_vk_dispatch_policy tests/test_vk_dispatch_policy.cpp)
    target_include_directories(test_vk_dispatch_policy PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_vk_dispatch_policy PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_vk_dispatch_policy PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_vk_dispatch_policy PRIVATE strix_core Threads::Threads)
    add_test(NAME test_vk_dispatch_policy COMMAND test_vk_dispatch_policy)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pr1_upgrades.cpp")
    enable_testing()
    add_executable(test_pr1_upgrades tests/test_pr1_upgrades.cpp)
    target_include_directories(test_pr1_upgrades PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_pr1_upgrades PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_pr1_upgrades PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_pr1_upgrades PRIVATE strix_core Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_pr1_upgrades strix_shaders)
    endif()
    add_test(NAME test_pr1_upgrades COMMAND test_pr1_upgrades)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_beta2_upgrades.cpp")
    enable_testing()
    add_executable(test_beta2_upgrades tests/test_beta2_upgrades.cpp)
    target_include_directories(test_beta2_upgrades PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_beta2_upgrades PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_beta2_upgrades PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_beta2_upgrades PRIVATE strix_core Threads::Threads)
    add_test(NAME test_beta2_upgrades COMMAND test_beta2_upgrades)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wave2_upgrades.cpp")
    enable_testing()
    add_executable(test_wave2_upgrades tests/test_wave2_upgrades.cpp)
    target_include_directories(test_wave2_upgrades PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_wave2_upgrades PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_wave2_upgrades PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_wave2_upgrades PRIVATE strix_core Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_wave2_upgrades strix_shaders)
    endif()
    add_test(NAME test_wave2_upgrades COMMAND test_wave2_upgrades)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_draft_tree_speculation.cpp")
    enable_testing()
    add_executable(test_draft_tree_speculation tests/test_draft_tree_speculation.cpp)
    target_include_directories(test_draft_tree_speculation PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_draft_tree_speculation PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_draft_tree_speculation PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_draft_tree_speculation PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_draft_tree_speculation strix_shaders)
    endif()
    add_test(NAME test_draft_tree_speculation COMMAND test_draft_tree_speculation)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_grammar_decoding.cpp")
    enable_testing()
    add_executable(test_grammar_decoding tests/test_grammar_decoding.cpp)
    target_include_directories(test_grammar_decoding PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_grammar_decoding PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_grammar_decoding PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_grammar_decoding PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_grammar_decoding strix_shaders)
    endif()
    add_test(NAME test_grammar_decoding COMMAND test_grammar_decoding)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gemma4_runner.cpp")
    enable_testing()
    add_executable(test_gemma4_runner tests/test_gemma4_runner.cpp)
    target_include_directories(test_gemma4_runner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_gemma4_runner PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_gemma4_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_gemma4_runner PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_gemma4_runner strix_shaders)
    endif()
    add_test(NAME test_gemma4_runner COMMAND test_gemma4_runner)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gemma4_multimodal.cpp")
    enable_testing()
    add_executable(test_gemma4_multimodal tests/test_gemma4_multimodal.cpp)
    target_include_directories(test_gemma4_multimodal PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_gemma4_multimodal PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_gemma4_multimodal PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_gemma4_multimodal PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_gemma4_multimodal strix_shaders)
    endif()
    add_test(NAME test_gemma4_multimodal COMMAND test_gemma4_multimodal)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_glimmer_vision.cpp")
    enable_testing()
    add_executable(test_muse_glimmer_vision tests/test_muse_glimmer_vision.cpp)
    target_include_directories(test_muse_glimmer_vision PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_muse_glimmer_vision PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_muse_glimmer_vision PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_muse_glimmer_vision PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_muse_glimmer_vision strix_shaders)
    endif()
    add_test(NAME test_muse_glimmer_vision COMMAND test_muse_glimmer_vision)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_h_runner.cpp")
    enable_testing()
    add_executable(test_nemotron_h_runner tests/test_nemotron_h_runner.cpp)
    target_include_directories(test_nemotron_h_runner PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_options(test_nemotron_h_runner PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_nemotron_h_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_nemotron_h_runner PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_nemotron_h_runner strix_shaders)
    endif()
    add_test(NAME test_nemotron_h_runner COMMAND test_nemotron_h_runner)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dory2_runner.cpp")
    enable_testing()
    add_executable(test_dory2_runner tests/test_dory2_runner.cpp)
    target_include_directories(test_dory2_runner PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_options(test_dory2_runner PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_dory2_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_dory2_runner PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_dory2_runner strix_shaders)
    endif()
    add_test(NAME test_dory2_runner COMMAND test_dory2_runner)
endif()

if(TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dense_gqa_runner.cpp")
    enable_testing()
    add_executable(test_dense_gqa_runner tests/test_dense_gqa_runner.cpp)
    target_include_directories(test_dense_gqa_runner PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_options(test_dense_gqa_runner PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_dense_gqa_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_dense_gqa_runner PRIVATE strix_engine Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(test_dense_gqa_runner strix_shaders)
    endif()
    add_test(NAME test_dense_gqa_runner COMMAND test_dense_gqa_runner)
endif()

# Stage 2A HTQ2 Vulkan benchmark & 3-node StrixLink-PQ pipeline ring benchmark
if(STRIX_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_htq2_vk_bench.cpp")
    add_executable(strix-htq2-vk-bench src/strix_htq2_vk_bench.cpp)
    target_compile_options(strix-htq2-vk-bench PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix-htq2-vk-bench PRIVATE strix_core)
    add_dependencies(strix-htq2-vk-bench strix_shaders)
endif()

if(STRIX_ENABLE_VULKAN AND STRIX_HAS_AVX512 AND TARGET strix_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_nemochonk_shader_probe.cpp")
    add_executable(strix-nemochonk-shader-probe src/strix_nemochonk_shader_probe.cpp)
    target_include_directories(strix-nemochonk-shader-probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix-nemochonk-shader-probe PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix-nemochonk-shader-probe PRIVATE strix_core strix_avx512 strix_engine Threads::Threads)
    add_dependencies(strix-nemochonk-shader-probe strix_shaders)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_pipe_bench.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link.cpp")
    add_executable(strix-pipe-bench src/strix_pipe_bench.cpp src/strix_link.cpp)
    target_include_directories(strix-pipe-bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix-pipe-bench PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(strix-pipe-bench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(strix-pipe-bench PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(strix-pipe-bench PRIVATE Threads::Threads)
endif()

# Stage 2C DeepSeek-V4.1-Flash-1214 runtime foundation library & tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ds41_loader.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ds41_ops.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ds41_pipeline.cpp")
    add_library(strix_ds41 STATIC
        src/ds41_loader.cpp
        src/ds41_ops.cpp
        src/ds41_ops_avx512.cpp
        src/ds41_pipeline.cpp
        src/ds41_runner.cpp
        src/ds41_dspark.cpp
        src/ds41_tokenizer.cpp
        src/ds41_engram.cpp
        src/ds41_gpu_moe.cpp
        src/ds41_vk_moe.cpp
        src/strix_link.cpp
    )
    if(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        set_source_files_properties(src/ds41_ops_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    elseif(NOT STRIX_NATIVE_ZNVER5 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
        set_source_files_properties(src/ds41_ops_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512bf16;-mf16c")
    endif()
    target_include_directories(strix_ds41 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_ds41 PRIVATE ${STRIX_CXX_FLAGS} ${STRIX_SIMD_EXTRA_FLAGS})
    target_link_libraries(strix_ds41 PUBLIC strix_core Threads::Threads)
    if(TARGET strix_shaders)
        add_dependencies(strix_ds41 strix_shaders)
    endif()
    if(OpenMP_CXX_FOUND)
        if(MSVC)
            target_compile_options(strix_ds41 PRIVATE /openmp:llvm)
            target_link_libraries(strix_ds41 PUBLIC libomp)
        else()
            target_link_libraries(strix_ds41 PUBLIC OpenMP::OpenMP_CXX)
        endif()
    endif()
    if(UNIX)
        target_link_libraries(strix_ds41 PUBLIC ${CMAKE_DL_LIBS})
    endif()
    if(WIN32)
        target_compile_definitions(strix_ds41 PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(strix_ds41 PUBLIC ws2_32 bcrypt)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_ds41_verify.cpp")
        add_executable(strix-ds41-verify src/strix_ds41_verify.cpp)
        target_compile_options(strix-ds41-verify PRIVATE ${STRIX_CXX_FLAGS})
        if(MSVC AND OpenMP_CXX_FOUND)
            target_compile_options(strix-ds41-verify PRIVATE /openmp:llvm)
        endif()
        target_link_libraries(strix-ds41-verify PRIVATE strix_ds41)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_ds41_repack.cpp")
        add_executable(strix-ds41-repack src/strix_ds41_repack.cpp)
        target_compile_options(strix-ds41-repack PRIVATE ${STRIX_CXX_FLAGS})
        if(MSVC AND OpenMP_CXX_FOUND)
            target_compile_options(strix-ds41-repack PRIVATE /openmp:llvm)
        endif()
        target_link_libraries(strix-ds41-repack PRIVATE strix_ds41)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_ds41_worker.cpp")
        add_executable(strix-ds41-worker src/strix_ds41_worker.cpp)
        target_compile_options(strix-ds41-worker PRIVATE ${STRIX_CXX_FLAGS})
        if(MSVC AND OpenMP_CXX_FOUND)
            target_compile_options(strix-ds41-worker PRIVATE /openmp:llvm)
        endif()
        target_link_libraries(strix-ds41-worker PRIVATE strix_ds41)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_ds41_server.cpp")
        add_executable(strix-ds41-server src/strix_ds41_server.cpp)
        target_compile_options(strix-ds41-server PRIVATE ${STRIX_CXX_FLAGS})
        if(UNIX)
            target_compile_options(strix-ds41-server PRIVATE -g)
            target_link_options(strix-ds41-server PRIVATE -rdynamic)
        endif()
        if(MSVC AND OpenMP_CXX_FOUND)
            target_compile_options(strix-ds41-server PRIVATE /openmp:llvm)
        endif()
        target_link_libraries(strix-ds41-server PRIVATE strix_ds41)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_runtime.cpp")
        enable_testing()
        add_executable(test_ds41_runtime tests/test_ds41_runtime.cpp)
        target_compile_options(test_ds41_runtime PRIVATE ${STRIX_CXX_FLAGS})
        if(MSVC AND OpenMP_CXX_FOUND)
            target_compile_options(test_ds41_runtime PRIVATE /openmp:llvm)
        endif()
        target_link_libraries(test_ds41_runtime PRIVATE strix_ds41)
        add_test(NAME test_ds41_runtime COMMAND test_ds41_runtime)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_horizon_moe_streaming.cpp")
        enable_testing()
        add_executable(test_horizon_moe_streaming tests/test_horizon_moe_streaming.cpp)
        target_compile_options(test_horizon_moe_streaming PRIVATE ${STRIX_CXX_FLAGS})
        if(MSVC AND OpenMP_CXX_FOUND)
            target_compile_options(test_horizon_moe_streaming PRIVATE /openmp:llvm)
        endif()
        target_link_libraries(test_horizon_moe_streaming PRIVATE strix_ds41)
        add_test(NAME test_horizon_moe_streaming COMMAND test_horizon_moe_streaming)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_horizon_kv.cpp")
    enable_testing()
    add_executable(test_horizon_kv tests/test_horizon_kv.cpp)
    target_include_directories(test_horizon_kv PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_horizon_kv PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_horizon_kv PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_horizon_kv PRIVATE strix_core Threads::Threads)
    add_test(NAME test_horizon_kv COMMAND test_horizon_kv)
endif()

if(TARGET strix_engine
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strix_server_grammar_horizon.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/team_router.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/neuralese.cpp")
    enable_testing()
    add_executable(test_strix_server_grammar_horizon
        tests/test_strix_server_grammar_horizon.cpp
        src/team_router.cpp
        src/strix_link.cpp
        src/neuralese.cpp
    )
    target_include_directories(test_strix_server_grammar_horizon PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_strix_server_grammar_horizon PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_strix_server_grammar_horizon PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(test_strix_server_grammar_horizon PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(test_strix_server_grammar_horizon PRIVATE strix_engine Threads::Threads)
    add_test(NAME test_strix_server_grammar_horizon COMMAND test_strix_server_grammar_horizon)
endif()
