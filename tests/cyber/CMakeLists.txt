# cyber-llama-specific tests and the live self-check tool.
#
# This directory is added from the top-level CMakeLists.txt when
# CYBER_LLAMA_BUILD_CYBER_TESTS and LLAMA_BUILD_TESTS are both ON. Every target
# here is additive: no upstream llama.cpp/ggml target is modified.
#
# The cyber sources (src/cyber/*.cpp) are compiled into libllama by
# src/CMakeLists.txt, so the tests link `llama` instead of recompiling them.
# Verified for the shared build with:
#   nm -D build/bin/libllama.so | c++filt | grep mps_kv
# which resolves cyber_llama::mps::mps_kv_* as global (T) symbols. For a static
# build the same symbols come from the static archive. No source duplicate is
# compiled here (that would break static builds with multiple definitions).

set(CYBER_TEST_INCLUDE_DIRS
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)

# Small helper: C++17 executable linked against the in-tree llama + ggml.
function(cyber_llama_test target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE ${CYBER_TEST_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE llama ggml ${CMAKE_DL_LIBS})
    target_compile_features(${target} PRIVATE cxx_std_17)
    # Run directly from build/bin next to libllama.so.
    set_target_properties(${target} PROPERTIES BUILD_RPATH "$ORIGIN")
endfunction()

cyber_llama_test(test_cyber_llama_suite  test_cyber_llama_suite.cpp)
cyber_llama_test(test_looped_transformer test_looped_transformer.cpp)
cyber_llama_test(test_long_horizon_kv   test_long_horizon_kv.cpp)
cyber_llama_test(test_vulkan_scheduler  test_vulkan_scheduler.cpp)
cyber_llama_test(test_session_fabric  test_session_fabric.cpp)
cyber_llama_test(test_mps_kv            test_mps_kv.cpp)
cyber_llama_test(test_plan41_abi_kv     test_plan41_abi_kv.cpp)
cyber_llama_test(test_latent_geometry   test_latent_geometry.cpp)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_final_pass_commit.cpp")
    cyber_llama_test(test_final_pass_commit test_final_pass_commit.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_looped_transformer_v2.cpp")
    cyber_llama_test(test_looped_transformer_v2 test_looped_transformer_v2.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_ckv2_mps_integration.cpp")
    cyber_llama_test(test_ckv2_mps_integration test_ckv2_mps_integration.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_plan47_steer_ckv.cpp")
    cyber_llama_test(test_plan47_steer_ckv test_plan47_steer_ckv.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_mps_kv_abi_v8.cpp")
    # ABI v8 dlopen suite: takes the library path as argv[1].
    cyber_llama_test(test_mps_kv_abi_v8 test_mps_kv_abi_v8.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_mps_kv_context.cpp")
    # Live llama_context -> KV post_compute canary; default-off outside this test.
    cyber_llama_test(test_mps_kv_context test_mps_kv_context.cpp)
endif()

# Next-generation cyber prototype tests. Each test source matches a
# src/cyber/<name>.cpp compiled into libllama above (R135 integration;
# resource_planner is covered by test_dynamic_arch). All standalone C++17,
# synthetic fixtures only. Kept conditional on disk presence like the
# prototype entries above.
set(CYBER_LLAMA_PROTO_TESTS
    activation_patch
    activation_pruning
    adapter_runtime
    adaptive_halt
    attribution
    autotuner
    cache_policy
    calibration
    chat_template
    compressed_attention
    compressed_multihop_runner
    context_compiler
    context_selector
    decode_stack
    distill_loader
    distill_trainer
    dynamic_arch
    embedding_bridge
    episodic_memory
    eval_runner
    eval_tasks
    experience_store
    expert_router
    floquet_scheduler
    full_weight_loop_controller
    full_weight_multihop_stage
    fuzzy_prefix_cache
    gguf_probe
    grammar_guard
    hop_compiler
    hybrid_state
    inference_trace
    interference_attention
    knowledge_router
    kv_arena
    kv_attention_eval
    kv_autoencoder
    kv_bridge
    kv_cache_integrated
    kv_cache_store
    kv_capture_adapter
    kv_codec_guard
    kv_codec_registry
    kv_codec_showdown
    kv_codec_timing
    kv_compressed_dot
    kv_compression_stack
    kv_compression_tuner
    kv_delta_codec
    kv_dictionary_codec
    kv_entropy_codec
    kv_error_compensation
    kv_geometry_planner
    kv_head_sharing
    kv_joint_policy
    kv_lattice_codec
    kv_mixed_precision_codec
    kv_outlier_codec
    kv_polar_codec
    kv_policy_classifier
    kv_pq_codec
    kv_quality_eval
    kv_quant_ladder
    kv_recompute
    kv_rot_entropy_codec
    kv_rotation_calibrator
    kv_sensitivity_allocator
    kv_session_isolator
    kv_tensor_train_codec
    kvmp_v2_cross_module
    latent_search
    layer_skip
    lifecycle
    load_simulator
    logit_pipeline
    long_context_eval
    lora_delta
    metrics
    model_adapter
    model_catalog
    model_ensemble
    model_file_guard
    model_hot_reload
    model_onboarding
    model_provenance
    model_registry_runtime
    model_tier_router
    multi_hop
    multimodal_bridge
    native_reasoner
    nextgen_eval
    nextgen_orchestrator
    physics_steer
    plasma_scheduler
    prefix_tree
    prompt_firewall
    qmatvec
    reason_core
    reason_modes
    reasoning_protocol
    refinement_loop
    request_queue
    roofline
    rope_context
    runtime_profiles
    sampling_policy
    scientific_discovery
    search_planner
    self_consistency
    semantic_cache
    server_kv_options
    shard_kv
    sheaf_evidence
    spectral_kernels
    spectral_tensor_kv
    sptk_codec
    ssm_kernel
    str_kv_codec
    kv_cache_seam
    strategy_bench
    thermal_power_governor
    token_codec
    tool_call_parser
    tool_loop
    tool_sandbox
    tunneling_search
    verifier_cascade
    web_evidence
    weight_merge
    weight_mobilizer
    working_memory
    workspace_distill
    draft_speculator
    embedding_compress
    http_stream
    model_shard_plan
    pipeline_parallel
    privacy_filter
    program_synthesis
    query_planner
    receipt_ledger
    session_snapshot
    weight_codec
    fleet_conformance
    full_reasoning_pipeline
    gguf_vocab
    inference_engine
    kv_attention_policy
    kv_codec_fuzz
    kv_feature_extractor
    kv_feature_policy_bridge
    kv_fp8_codec
    kv_lloyd_max_codec
    kv_paged_compressed
    long_horizon_kv_rot_mixed
    weight_quant_calibrator
    implicit_loop_solver
    kv_attention_runtime
    kv_rvq_codec
    latent_loop_search
    multi_timescale_loop
    loop_latent_steer
    loop_kv_memory_bus
    kv_calibrated_hybrid
    server_scheduler_adapter
    server_reasoning_adapter
    loop_lowrank_modulator
    loop_adapter_bank
    loop_adapter_production
    loop_aware_distill
    loop_stability_analyzer
    loop_architecture_benchmark
    adaptive_loop_policy
    loop_layer_allocator
    kv_direct_attention_adapters
    long_horizon_kv_adaptive_auto
    server_kv_runtime_bridge
    nextgen_loop_orchestrator
    loop_speculative_depth
    beyond_ar
    cognitive_control_phase2
    cognitive_control_phase2_c2
    cognitive_control_phase2_c3
    cognitive_control_plane
    homeostatic_arch_controller
    homeostatic_arch_controller_p2
    homeostatic_arch_controller_p2h2
    homeostatic_arch_controller_runtime
    hpc_vulkan
    implicit_loop_solver_phase2
    kv_cross_layer
    loopfree_multihop_runtime
    memory_chain_router
    memory_chain_router_mr2
    memory_chain_router_mr3
    memory_chain_router_production
    memory_chain_router_real_corpus
    native_physics
    resource_planner
    tool_loop_exec_runtime
    tool_scratchpad_runtime)
foreach(_cyber_proto IN LISTS CYBER_LLAMA_PROTO_TESTS)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_${_cyber_proto}.cpp")
        cyber_llama_test(test_${_cyber_proto} test_${_cyber_proto}.cpp)
    endif()
endforeach()

# Pairs whose test name differs from the prototype source basename:
# test_kv_layer_prediction exercises src/cyber/kv_cross_layer.cpp and
# test_scheduler_nextgen exercises src/cyber/vulkan_scheduler.cpp (helper
# planner/scheduler TUs also come from libllama).
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_kv_layer_prediction.cpp")
    cyber_llama_test(test_kv_layer_prediction test_kv_layer_prediction.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_scheduler_nextgen.cpp")
    cyber_llama_test(test_scheduler_nextgen test_scheduler_nextgen.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_native_reasoner_modes.cpp")
    cyber_llama_test(test_native_reasoner_modes test_native_reasoner_modes.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_long_horizon_kv_composed_stack.cpp")
    cyber_llama_test(test_long_horizon_kv_composed_stack test_long_horizon_kv_composed_stack.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_server_prompt_cache_codec.cpp")
    cyber_llama_test(test_server_prompt_cache_codec test_server_prompt_cache_codec.cpp)
    # The test compiles the standalone codec wrapper section of
    # tools/server/server-context.cpp; it links only llama/ggml like the other
    # cyber tests but needs the server/common header include paths to compile.
    target_include_directories(test_server_prompt_cache_codec PRIVATE
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_server_kv_cache_fuzz.cpp")
    cyber_llama_test(test_server_kv_cache_fuzz test_server_kv_cache_fuzz.cpp)
    # Standalone fuzz harness includes the wrapper section of
    # tools/server/server-context.cpp; it needs the server/common header
    # include paths. The typed adapter/guard/entropy helpers resolve through
    # libllama (already compiled into it).
    target_include_directories(test_server_kv_cache_fuzz PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_server_kv_options_wiring.cpp")
    cyber_llama_test(test_server_kv_options_wiring test_server_kv_options_wiring.cpp)
    target_include_directories(test_server_kv_options_wiring PRIVATE
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_server_exception_response.cpp")
    cyber_llama_test(test_server_exception_response test_server_exception_response.cpp)
    # Includes tools/server/server-common.h (json + common/chat/mtmd headers) and
    # exercises the inline error_type_from_exception() mapping used by ex_wrapper.
    target_include_directories(test_server_exception_response PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_server_loop_dola_controls.cpp")
    cyber_llama_test(test_server_loop_dola_controls test_server_loop_dola_controls.cpp)
    target_include_directories(test_server_loop_dola_controls PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_loop_mode3_telemetry.cpp")
    cyber_llama_test(test_loop_mode3_telemetry test_loop_mode3_telemetry.cpp)
    target_include_directories(test_loop_mode3_telemetry PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/server
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_common_chat_gemma4.cpp" AND TARGET llama-common)
    cyber_llama_test(test_common_chat_gemma4 test_common_chat_gemma4.cpp)
    target_include_directories(test_common_chat_gemma4 PRIVATE
        ${PROJECT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/vendor)
    target_link_libraries(test_common_chat_gemma4 PRIVATE llama-common)
endif()

if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_server_reasoning_runtime.cpp")
    cyber_llama_test(test_server_reasoning_runtime test_server_reasoning_runtime.cpp)
endif()

if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_long_horizon_kv_codecs.cpp")
    cyber_llama_test(test_long_horizon_kv_codecs test_long_horizon_kv_codecs.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_self_check_nextgen.cpp")
    cyber_llama_test(test_self_check_nextgen test_self_check_nextgen.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_long_horizon_kv_shard_astr.cpp")
    cyber_llama_test(test_long_horizon_kv_shard_astr test_long_horizon_kv_shard_astr.cpp)
endif()

if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_sleep_gate.cpp")
    cyber_llama_test(test_sleep_gate test_sleep_gate.cpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_sleep_model_scheduler.cpp")
    cyber_llama_test(test_sleep_model_scheduler test_sleep_model_scheduler.cpp)
endif()

# The live self-check has no CMakeLists.txt in its own directory, so it is
# built here. It needs llama.h plus every cyber header and uses C++23.
add_executable(cyber-llama-self-check
    ${PROJECT_SOURCE_DIR}/tools/cyber-llama-self-check/cyber_llama_self_check.cpp)
target_include_directories(cyber-llama-self-check PRIVATE ${CYBER_TEST_INCLUDE_DIRS})
target_link_libraries(cyber-llama-self-check PRIVATE llama ggml ${CMAKE_DL_LIBS})
target_compile_features(cyber-llama-self-check PRIVATE cxx_std_23)
set_target_properties(cyber-llama-self-check PROPERTIES BUILD_RPATH "$ORIGIN")

# ctest entries. The two ABI dlopen suites take --lib; the rest resolve the
# library through the link/rpath above. All run from build/bin so the default
# "build/bin/libllama.so"-style relative lookup also works.
add_test(NAME test_cyber_llama_suite
         COMMAND test_cyber_llama_suite --lib $<TARGET_FILE:llama>)
add_test(NAME test_looped_transformer
         COMMAND test_looped_transformer --lib $<TARGET_FILE:llama>)
add_test(NAME test_long_horizon_kv
         COMMAND test_long_horizon_kv)
add_test(NAME test_vulkan_scheduler
         COMMAND test_vulkan_scheduler)
add_test(NAME test_session_fabric
         COMMAND test_session_fabric)
add_test(NAME test_mps_kv
         COMMAND test_mps_kv)
add_test(NAME test_plan41_abi_kv
         COMMAND test_plan41_abi_kv)
add_test(NAME test_latent_geometry
         COMMAND test_latent_geometry)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_final_pass_commit.cpp")
    add_test(NAME test_final_pass_commit
             COMMAND test_final_pass_commit)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_looped_transformer_v2.cpp")
    add_test(NAME test_looped_transformer_v2
             COMMAND test_looped_transformer_v2)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_ckv2_mps_integration.cpp")
    add_test(NAME test_ckv2_mps_integration
             COMMAND test_ckv2_mps_integration)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_plan47_steer_ckv.cpp")
    add_test(NAME test_plan47_steer_ckv
             COMMAND test_plan47_steer_ckv)
endif()
if (TARGET test_mps_kv_abi_v8)
    add_test(NAME test_mps_kv_abi_v8
             COMMAND test_mps_kv_abi_v8 $<TARGET_FILE:llama>)
endif()
if (TARGET test_mps_kv_context)
    add_test(NAME test_mps_kv_context
             COMMAND test_mps_kv_context)
endif()

foreach(_cyber_proto IN LISTS CYBER_LLAMA_PROTO_TESTS)
    if (TARGET test_${_cyber_proto})
        add_test(NAME test_${_cyber_proto}
                 COMMAND test_${_cyber_proto})
    endif()
endforeach()
if (TARGET test_server_reasoning_runtime)
    add_test(NAME test_server_reasoning_runtime
             COMMAND test_server_reasoning_runtime)
endif()
if (TARGET test_long_horizon_kv_codecs)
    add_test(NAME test_long_horizon_kv_codecs
             COMMAND test_long_horizon_kv_codecs)
endif()
if (TARGET test_self_check_nextgen)
    add_test(NAME test_self_check_nextgen
             COMMAND test_self_check_nextgen)
endif()
if (TARGET test_long_horizon_kv_shard_astr)
    add_test(NAME test_long_horizon_kv_shard_astr
             COMMAND test_long_horizon_kv_shard_astr)
endif()
if (TARGET test_sleep_gate)
    add_test(NAME test_sleep_gate
             COMMAND test_sleep_gate --lib $<TARGET_FILE:llama>)
endif()
if (TARGET test_sleep_model_scheduler)
    add_test(NAME test_sleep_model_scheduler
             COMMAND test_sleep_model_scheduler --lib $<TARGET_FILE:llama>)
endif()
if (TARGET test_kv_layer_prediction)
    add_test(NAME test_kv_layer_prediction
             COMMAND test_kv_layer_prediction)
endif()
if (TARGET test_scheduler_nextgen)
    add_test(NAME test_scheduler_nextgen
             COMMAND test_scheduler_nextgen)
endif()
if (TARGET test_native_reasoner_modes)
    add_test(NAME test_native_reasoner_modes
             COMMAND test_native_reasoner_modes)
endif()
if (TARGET test_long_horizon_kv_composed_stack)
    add_test(NAME test_long_horizon_kv_composed_stack
             COMMAND test_long_horizon_kv_composed_stack)
endif()
if (TARGET test_server_prompt_cache_codec)
    add_test(NAME test_server_prompt_cache_codec
             COMMAND test_server_prompt_cache_codec)
endif()
if (TARGET test_server_kv_cache_fuzz)
    add_test(NAME test_server_kv_cache_fuzz
             COMMAND test_server_kv_cache_fuzz)
endif()
if (TARGET test_server_kv_options_wiring)
    add_test(NAME test_server_kv_options_wiring
             COMMAND test_server_kv_options_wiring)
endif()
if (TARGET test_server_exception_response)
    add_test(NAME test_server_exception_response
             COMMAND test_server_exception_response)
endif()
if (TARGET test_server_loop_dola_controls)
    add_test(NAME test_server_loop_dola_controls
             COMMAND test_server_loop_dola_controls)
endif()
if (TARGET test_loop_mode3_telemetry)
    add_test(NAME test_loop_mode3_telemetry
             COMMAND test_loop_mode3_telemetry)
endif()
if (TARGET test_common_chat_gemma4)
    add_test(NAME test_common_chat_gemma4
             COMMAND test_common_chat_gemma4
                     ${PROJECT_SOURCE_DIR}/models/templates/google-gemma-4-31B-it.jinja)
endif()

set(CYBER_LLAMA_TESTS
    test_cyber_llama_suite
    test_looped_transformer
    test_long_horizon_kv
    test_vulkan_scheduler
    test_session_fabric
    test_mps_kv
    test_plan41_abi_kv
    test_latent_geometry)
if (TARGET test_final_pass_commit)
    list(APPEND CYBER_LLAMA_TESTS test_final_pass_commit)
endif()
if (TARGET test_looped_transformer_v2)
    list(APPEND CYBER_LLAMA_TESTS test_looped_transformer_v2)
endif()
if (TARGET test_ckv2_mps_integration)
    list(APPEND CYBER_LLAMA_TESTS test_ckv2_mps_integration)
endif()
if (TARGET test_plan47_steer_ckv)
    list(APPEND CYBER_LLAMA_TESTS test_plan47_steer_ckv)
endif()
if (TARGET test_mps_kv_abi_v8)
    list(APPEND CYBER_LLAMA_TESTS test_mps_kv_abi_v8)
endif()
if (TARGET test_mps_kv_context)
    list(APPEND CYBER_LLAMA_TESTS test_mps_kv_context)
endif()
foreach(_cyber_proto IN LISTS CYBER_LLAMA_PROTO_TESTS)
    if (TARGET test_${_cyber_proto})
        list(APPEND CYBER_LLAMA_TESTS test_${_cyber_proto})
    endif()
endforeach()
if (TARGET test_long_horizon_kv_codecs)
    list(APPEND CYBER_LLAMA_TESTS test_long_horizon_kv_codecs)
endif()
if (TARGET test_self_check_nextgen)
    list(APPEND CYBER_LLAMA_TESTS test_self_check_nextgen)
endif()
if (TARGET test_long_horizon_kv_shard_astr)
    list(APPEND CYBER_LLAMA_TESTS test_long_horizon_kv_shard_astr)
endif()
if (TARGET test_sleep_gate)
    list(APPEND CYBER_LLAMA_TESTS test_sleep_gate)
endif()
if (TARGET test_sleep_model_scheduler)
    list(APPEND CYBER_LLAMA_TESTS test_sleep_model_scheduler)
endif()
if (TARGET test_kv_layer_prediction)
    list(APPEND CYBER_LLAMA_TESTS test_kv_layer_prediction)
endif()
if (TARGET test_scheduler_nextgen)
    list(APPEND CYBER_LLAMA_TESTS test_scheduler_nextgen)
endif()
if (TARGET test_native_reasoner_modes)
    list(APPEND CYBER_LLAMA_TESTS test_native_reasoner_modes)
endif()
if (TARGET test_long_horizon_kv_composed_stack)
    list(APPEND CYBER_LLAMA_TESTS test_long_horizon_kv_composed_stack)
endif()
if (TARGET test_server_prompt_cache_codec)
    list(APPEND CYBER_LLAMA_TESTS test_server_prompt_cache_codec)
endif()
if (TARGET test_server_kv_cache_fuzz)
    list(APPEND CYBER_LLAMA_TESTS test_server_kv_cache_fuzz)
endif()
if (TARGET test_server_reasoning_runtime)
    list(APPEND CYBER_LLAMA_TESTS test_server_reasoning_runtime)
endif()
if (TARGET test_server_loop_dola_controls)
    list(APPEND CYBER_LLAMA_TESTS test_server_loop_dola_controls)
endif()
if (TARGET test_server_exception_response)
    list(APPEND CYBER_LLAMA_TESTS test_server_exception_response)
endif()
if (TARGET test_loop_mode3_telemetry)
    list(APPEND CYBER_LLAMA_TESTS test_loop_mode3_telemetry)
endif()
if (TARGET test_server_kv_options_wiring)
    list(APPEND CYBER_LLAMA_TESTS test_server_kv_options_wiring)
endif()
if (TARGET test_common_chat_gemma4)
    list(APPEND CYBER_LLAMA_TESTS test_common_chat_gemma4)
endif()

set_tests_properties(
    ${CYBER_LLAMA_TESTS}
    PROPERTIES
        LABELS "cyber"
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if (TARGET test_eval_runner)
    # test_eval_runner loads benchmarks/nextgen_tasks.jsonl relative to the repo root.
    set_tests_properties(test_eval_runner PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
endif()

if (TARGET test_kv_codec_showdown)
    # test_kv_codec_showdown probes source/header availability under "."
    # (codec_sources("."), make_showdown_registry(".")).
    set_tests_properties(test_kv_codec_showdown PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
endif()

if (TARGET test_eval_tasks)
    # test_eval_tasks loads benchmarks/nextgen_tasks.jsonl relative to the repo
    # root (same pattern as test_eval_runner / test_kv_codec_showdown). Run it
    # from the source tree, and embed the source root so a direct invocation
    # from an arbitrary CWD can still resolve the fixture. When neither the CWD
    # nor the embedded root has the fixture the test fails closed with a typed
    # NODATA token instead of dereferencing empty load data.
    set_tests_properties(test_eval_tasks PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
    target_compile_definitions(test_eval_tasks PRIVATE
        CYBER_LLAMA_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
endif()
