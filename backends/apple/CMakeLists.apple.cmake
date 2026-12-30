# Apple Silicon (Metal 4 + ARM64 NEON) CMake Module for Glacier.Engine
# Included by Glacier.Engine/CMakeLists.txt.

set(STRIX_APPLE_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(STRIX_METAL_SHADER_SRC_DIR "${STRIX_APPLE_DIR}/shaders")
set(STRIX_METAL_SHADER_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/metal_shaders")

# ---------------------------------------------------------------------------
# 1. strix_neon (namespace strix::neon) — Unconditional across all platforms
#    On x86_64/MSVC: compiles portable scalar fallback for test_simd_parity
#    without ODR collision with strix::avx512.
#    On ARM64: compiles hardware NEON/DotProd kernels + strix::avx512 bridge.
# ---------------------------------------------------------------------------
add_library(strix_neon STATIC
    "${STRIX_APPLE_DIR}/arm64_neon_kernels.cpp"
)
target_include_directories(strix_neon PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${STRIX_APPLE_DIR}"
)
if(DEFINED STRIX_CXX_FLAGS)
    target_compile_options(strix_neon PRIVATE ${STRIX_CXX_FLAGS})
endif()
if(DEFINED STRIX_SIMD_EXTRA_FLAGS)
    target_compile_options(strix_neon PRIVATE ${STRIX_SIMD_EXTRA_FLAGS})
endif()
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    target_compile_options(strix_neon PRIVATE -mcpu=apple-m1)
endif()
target_link_libraries(strix_neon PUBLIC strix_core Threads::Threads)
set(STRIX_HAS_NEON TRUE)

# ---------------------------------------------------------------------------
# 2. strix_metal (Metal 3/4 Objective-C++20 runtime) — Apple only
# ---------------------------------------------------------------------------
set(STRIX_HAS_METAL_BACKEND FALSE)
if(APPLE AND STRIX_ENABLE_METAL)
    enable_language(OBJCXX)

    find_library(STRIX_METAL_FRAMEWORK Metal REQUIRED)
    find_library(STRIX_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(STRIX_IOKIT_FRAMEWORK IOKit REQUIRED)
    find_library(STRIX_COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)

    file(GLOB STRIX_METAL_SHADERS CONFIGURE_DEPENDS "${STRIX_METAL_SHADER_SRC_DIR}/*.metal")
    file(MAKE_DIRECTORY "${STRIX_METAL_SHADER_BIN_DIR}")

    set(STRIX_METAL_COPIED_SHADERS "")
    foreach(MSL_SRC ${STRIX_METAL_SHADERS})
        get_filename_component(MSL_NAME "${MSL_SRC}" NAME)
        set(MSL_DST "${STRIX_METAL_SHADER_BIN_DIR}/${MSL_NAME}")
        add_custom_command(
            OUTPUT "${MSL_DST}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MSL_SRC}" "${MSL_DST}"
            DEPENDS "${MSL_SRC}"
            COMMENT "Staging Metal MSL shader ${MSL_NAME}"
            VERBATIM
        )
        list(APPEND STRIX_METAL_COPIED_SHADERS "${MSL_DST}")
    endforeach()

    add_custom_target(strix_metal_msl_stage ALL DEPENDS ${STRIX_METAL_COPIED_SHADERS})

    # Optional offline .metallib compilation ONLY when `xcrun -f metal` is available
    # (Xcode CLT-only hosts default to runtime MSL via newLibraryWithSource:options:error:).
    set(STRIX_METAL_CC "")
    set(STRIX_METALLIB_TOOL "")
    find_program(STRIX_XCRUN xcrun)
    if(STRIX_XCRUN)
        execute_process(
            COMMAND "${STRIX_XCRUN}" -sdk macosx -f metal
            OUTPUT_VARIABLE _strix_metal_cc
            RESULT_VARIABLE _strix_metal_cc_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        execute_process(
            COMMAND "${STRIX_XCRUN}" -sdk macosx -f metallib
            OUTPUT_VARIABLE _strix_metallib_tool
            RESULT_VARIABLE _strix_metallib_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_strix_metal_cc_rc EQUAL 0 AND _strix_metallib_rc EQUAL 0 AND
           EXISTS "${_strix_metal_cc}" AND EXISTS "${_strix_metallib_tool}")
            set(STRIX_METAL_CC "${_strix_metal_cc}")
            set(STRIX_METALLIB_TOOL "${_strix_metallib_tool}")
        endif()
    endif()

    set(STRIX_METALLIB_PATH "")
    if(STRIX_METAL_CC AND STRIX_METALLIB_TOOL AND STRIX_METAL_SHADERS)
        message(STATUS "Glacier.Engine: precompiling optional Metal library with ${STRIX_METAL_CC}")
        set(STRIX_METAL_AIRS "")
        foreach(MSL_SRC ${STRIX_METAL_SHADERS})
            get_filename_component(MSL_WE "${MSL_SRC}" NAME_WE)
            set(AIR_OUT "${STRIX_METAL_SHADER_BIN_DIR}/${MSL_WE}.air")
            add_custom_command(
                OUTPUT "${AIR_OUT}"
                COMMAND "${STRIX_METAL_CC}" -std=metal3.1 -O2 -c "${MSL_SRC}" -o "${AIR_OUT}"
                DEPENDS "${MSL_SRC}"
                COMMENT "Compiling Metal shader ${MSL_WE}.metal -> ${MSL_WE}.air"
                VERBATIM
            )
            list(APPEND STRIX_METAL_AIRS "${AIR_OUT}")
        endforeach()
        set(STRIX_METALLIB_PATH "${STRIX_METAL_SHADER_BIN_DIR}/strix_kernels.metallib")
        add_custom_command(
            OUTPUT "${STRIX_METALLIB_PATH}"
            COMMAND "${STRIX_METALLIB_TOOL}" ${STRIX_METAL_AIRS} -o "${STRIX_METALLIB_PATH}"
            DEPENDS ${STRIX_METAL_AIRS}
            COMMENT "Linking strix_kernels.metallib"
            VERBATIM
        )
        add_custom_target(strix_metallib ALL DEPENDS "${STRIX_METALLIB_PATH}")
    else()
        message(STATUS "Glacier.Engine: xcrun metal not found; using runtime MSL compilation via newLibraryWithSource")
    endif()

    set(STRIX_METAL_SOURCES
        "${STRIX_APPLE_DIR}/metal_runtime.mm"
    )
    set(STRIX_HAS_DENSE_GQA_METAL FALSE)
    if(EXISTS "${STRIX_APPLE_DIR}/metal_dense_gqa.mm" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/strix/dense_gqa_model.h")
        list(APPEND STRIX_METAL_SOURCES "${STRIX_APPLE_DIR}/metal_dense_gqa.mm")
        set(STRIX_HAS_DENSE_GQA_METAL TRUE)
    endif()

    add_library(strix_metal STATIC ${STRIX_METAL_SOURCES})
    add_dependencies(strix_metal strix_metal_msl_stage)
    if(TARGET strix_metallib)
        add_dependencies(strix_metal strix_metallib)
    endif()
    target_include_directories(strix_metal PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${STRIX_APPLE_DIR}"
    )
    set_source_files_properties("${STRIX_APPLE_DIR}/metal_runtime.mm" PROPERTIES
        COMPILE_OPTIONS "-ObjC++;-fobjc-arc;-std=c++20;-O3;-Wall;-Wextra;-Wno-unused-parameter"
    )
    if(STRIX_HAS_DENSE_GQA_METAL)
        set_source_files_properties("${STRIX_APPLE_DIR}/metal_dense_gqa.mm" PROPERTIES
            COMPILE_OPTIONS "-ObjC++;-fobjc-arc;-std=c++20;-O3;-Wall;-Wextra;-Wno-unused-parameter"
        )
        target_compile_definitions(strix_metal PUBLIC STRIX_HAS_DENSE_GQA_METAL=1)
    endif()
    target_compile_definitions(strix_metal PUBLIC
        STRIX_HAS_METAL=1
        STRIX_DEFAULT_METAL_SHADER_DIR="${STRIX_METAL_SHADER_BIN_DIR}"
        STRIX_DEFAULT_METALLIB_PATH="${STRIX_METALLIB_PATH}"
    )
    target_link_libraries(strix_metal PUBLIC
        strix_core
        strix_neon
        Threads::Threads
        "${STRIX_METAL_FRAMEWORK}"
        "${STRIX_FOUNDATION_FRAMEWORK}"
        "${STRIX_IOKIT_FRAMEWORK}"
        "${STRIX_COREFOUNDATION_FRAMEWORK}"
    )
    set(STRIX_HAS_METAL_BACKEND TRUE)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_metal_runtime.cpp")
        enable_testing()
        add_executable(test_metal_runtime "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_metal_runtime.cpp")
        target_include_directories(test_metal_runtime PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${STRIX_APPLE_DIR}"
        )
        if(DEFINED STRIX_CXX_FLAGS)
            target_compile_options(test_metal_runtime PRIVATE ${STRIX_CXX_FLAGS})
        endif()
        target_link_libraries(test_metal_runtime PRIVATE strix_metal strix_core Threads::Threads)
        add_test(NAME test_metal_runtime COMMAND test_metal_runtime)
    endif()
endif()
