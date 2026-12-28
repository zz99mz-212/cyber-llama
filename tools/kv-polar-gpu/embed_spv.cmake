# SPDX-License-Identifier: MIT
# Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_gpu; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
# Origin: standard-engineering (Vulkan compute decoder tool for the PTQ v1 wire).
# Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
# Provenance note: author declaration observed on disk; not an independent legal attestation.
# Runs `xxd -i` on every compiled SPIR-V blob and concatenates the results
# into spv_embed.h (the same header the private Makefile generates).
# Expected -D variables: SPV_DIR, EMBED, XXD, NAMES_CSV.

string(REPLACE "," ";" NAMES "${NAMES_CSV}")
file(WRITE ${EMBED} "")
foreach(name IN LISTS NAMES)
    execute_process(
        COMMAND ${XXD} -i ${name}.comp.spv
        WORKING_DIRECTORY ${SPV_DIR}
        OUTPUT_VARIABLE blob
        RESULT_VARIABLE rc)
    if (NOT rc EQUAL 0)
        message(FATAL_ERROR "xxd failed for ${name}.comp.spv (rc=${rc})")
    endif()
    file(APPEND ${EMBED} "${blob}\n")
endforeach()
