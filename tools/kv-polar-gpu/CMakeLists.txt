# SPDX-License-Identifier: MIT
# Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_gpu; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
# Origin: standard-engineering (Vulkan compute decoder tool for the PTQ v1 wire).
# Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
# Provenance note: author declaration observed on disk; not an independent legal attestation.
# Self-contained build for the PTQ v1 Vulkan compute tool.
#
# Registered from tools/CMakeLists.txt (non-EMSCRIPTEN branch). It builds the
# host tool plus the read-only PTQ codec source, compiles the GLSL compute
# shaders with glslc (same flags as the private Makefile) and embeds the
# SPIR-V blobs as C headers with xxd, exactly like `make OUT=...`.
#
# If Vulkan, glslc or xxd are unavailable the tool is skipped with a STATUS
# message instead of breaking the configure.

find_package(Vulkan QUIET)
find_program(GLSLC glslc)
find_program(XXD xxd)
if (NOT Vulkan_FOUND OR NOT GLSLC OR NOT XXD)
    message(STATUS "kv-polar-gpu: Vulkan/glslc/xxd not found - skipping the tool")
    return()
endif()

set(KVPG_SPV_DIR ${CMAKE_CURRENT_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${KVPG_SPV_DIR})

# "embed_name|shader_source|extra glslc args"
# The tiled rotate shader is one source built at several (local size, row
# tile) combinations; shared staging is a runtime push constant.
set(KVPG_SHADERS
    "ptq_dequant|ptq_dequant.comp|"
    "ptq_rotate|ptq_rotate.comp|"
    "ptq_attention|ptq_attention.comp|"
    "ptq_rotate_tiled_64_1|ptq_rotate_tiled.comp|-DROT_LS=64 -DROT_M=1"
    "ptq_rotate_tiled_64_4|ptq_rotate_tiled.comp|-DROT_LS=64 -DROT_M=4"
    "ptq_rotate_tiled_64_8|ptq_rotate_tiled.comp|-DROT_LS=64 -DROT_M=8"
    "ptq_rotate_tiled_128_1|ptq_rotate_tiled.comp|-DROT_LS=128 -DROT_M=1"
    "ptq_rotate_tiled_128_4|ptq_rotate_tiled.comp|-DROT_LS=128 -DROT_M=4"
    "ptq_rotate_tiled_128_8|ptq_rotate_tiled.comp|-DROT_LS=128 -DROT_M=8")

set(KVPG_SPV_FILES "")
set(KVPG_EMBED_NAMES "")
foreach(entry IN LISTS KVPG_SHADERS)
    string(REPLACE "|" ";" parts "${entry}")
    list(GET parts 0 name)
    list(GET parts 1 src)
    list(GET parts 2 defs)
    set(spv ${KVPG_SPV_DIR}/${name}.comp.spv)
    separate_arguments(defs_list UNIX_COMMAND "${defs}")
    add_custom_command(
        OUTPUT ${spv}
        COMMAND ${GLSLC} -O --target-env=vulkan1.1 ${defs_list} -o ${spv}
                ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src}
        COMMENT "glslc ${name}")
    list(APPEND KVPG_SPV_FILES ${spv})
    list(APPEND KVPG_EMBED_NAMES ${name})
endforeach()
string(REPLACE ";" "," KVPG_EMBED_NAMES_CSV "${KVPG_EMBED_NAMES}")

set(KVPG_EMBED ${CMAKE_CURRENT_BINARY_DIR}/spv_embed.h)
add_custom_command(
    OUTPUT ${KVPG_EMBED}
    COMMAND ${CMAKE_COMMAND}
            -DSPV_DIR=${KVPG_SPV_DIR}
            -DEMBED=${KVPG_EMBED}
            -DXXD=${XXD}
            -DNAMES_CSV=${KVPG_EMBED_NAMES_CSV}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/embed_spv.cmake
    DEPENDS ${KVPG_SPV_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/embed_spv.cmake
    COMMENT "embedding PTQ SPIR-V")
add_custom_target(kv-polar-gpu-spv DEPENDS ${KVPG_EMBED})

add_executable(kv-polar-gpu
    kv_polar_gpu.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/kv_polar_codec.cpp)
target_include_directories(kv-polar-gpu PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR})
target_compile_features(kv-polar-gpu PRIVATE cxx_std_17)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Vulkan structs are zero-initialized by sType; the aggregate warnings are noise.
    target_compile_options(kv-polar-gpu PRIVATE -Wno-missing-field-initializers)
endif()
target_link_libraries(kv-polar-gpu PRIVATE Vulkan::Vulkan)
add_dependencies(kv-polar-gpu kv-polar-gpu-spv)
