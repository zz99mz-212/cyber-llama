# Additive, self-contained build for the PTQ benchmark.
#
# This directory is intentionally NOT wired into tools/CMakeLists.txt: other
# lanes edit shared build files concurrently. Register it later with one line
# in tools/CMakeLists.txt (inside the non-EMSCRIPTEN branch):
#
#   add_subdirectory(kv-polar-bench)
#
# The bench compiles the PTQ codec plus the read-only baseline codecs from
# their own sources and links nothing from the shared build tree.

set(KV_POLAR_BENCH_SOURCES
    kv_polar_bench.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/kv_polar_codec.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/kv_quant_ladder.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/kv_mixed_precision_codec.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/kv_rot_entropy_codec.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/kv_tensor_train_codec.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/kv_sensitivity_allocator.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/spectral_kernels.cpp
    ${PROJECT_SOURCE_DIR}/src/cyber/str_kv_codec.cpp)

add_executable(kv-polar-bench ${KV_POLAR_BENCH_SOURCES})
target_include_directories(kv-polar-bench PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(kv-polar-bench PRIVATE cxx_std_17)
