// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module test_loop_mode3_telemetry; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the server loop telemetry mapping (R329/R354).
//
// The macro compiles only the pure helper section of server-context.cpp, so
// this test needs no model, server, network or llama library. It pins the
// configured core-evaluation mapping for every loop mode 0..5 across all
// bounded n_loops values [1, 8], clamping behavior, and fail-closed handling
// of unknown modes, cross-checked against cyber_llama::loop's canonical
// total_core_evaluations().

#define CYBER_LLAMA_SERVER_LOOP_DOLA_STANDALONE_TEST 1
#include "../../tools/server/server-context.cpp"

#include "cyber_llama/looped_transformer.hpp"

#include <cstdio>
#include <cstdint>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr);
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)

void test_mode_mapping_bounded() {
    // mode 0 (OFF): always one ordinary core traversal.
    for (int32_t n = 1; n <= 8; ++n) {
        CHECK(cyber_loop_core_evaluations(0, n) == 1);
    }

    // mode 1 (ANCHORED_BANACH_CORE): one evaluation per pass.
    for (int32_t n = 1; n <= 8; ++n) {
        CHECK(cyber_loop_core_evaluations(1, n) == n);
    }

    // mode 2 (HEUN_RK2_MIDPOINT): two evaluations per pass once n >= 2;
    // n == 1 collapses to the single core traversal.
    CHECK(cyber_loop_core_evaluations(2, 1) == 1);
    for (int32_t n = 2; n <= 8; ++n) {
        CHECK(cyber_loop_core_evaluations(2, n) == 2 * n);
    }

    // mode 3 (ACCELERATED_FIXED_POINT): one evaluation per pass, n_loops total.
    for (int32_t n = 1; n <= 8; ++n) {
        CHECK(cyber_loop_core_evaluations(3, n) == n);
    }

    // mode 4 (RK4_RESIDUAL): four evaluations per pass once n >= 2;
    // n == 1 collapses to the single core traversal.
    CHECK(cyber_loop_core_evaluations(4, 1) == 1);
    for (int32_t n = 2; n <= 8; ++n) {
        CHECK(cyber_loop_core_evaluations(4, n) == 4 * n);
    }

    // mode 5 (ADAPTIVE_TRUST_REGION): one evaluation per pass, n_loops total.
    for (int32_t n = 1; n <= 8; ++n) {
        CHECK(cyber_loop_core_evaluations(5, n) == n);
    }
}

void test_matches_canonical_total() {
    using cyber_llama::loop::total_core_evaluations;

    for (int32_t mode = 0; mode <= 5; ++mode) {
        for (int32_t n = 1; n <= 8; ++n) {
            CHECK(static_cast<uint64_t>(cyber_loop_core_evaluations(mode, n)) ==
                  total_core_evaluations(mode, n));
        }
    }

    // Clamping to [1, 8] and unknown-mode fail-closed behavior must agree
    // with the canonical helper.
    const int32_t loops[] = {-3, 0, 1, 2, 8, 9, 99};
    const int32_t modes[] = {-1, 0, 1, 2, 3, 4, 5, 7};
    for (int32_t mode : modes) {
        for (int32_t n : loops) {
            CHECK(static_cast<uint64_t>(cyber_loop_core_evaluations(mode, n)) ==
                  total_core_evaluations(mode, n));
        }
    }

    // Explicitly pin the mode-3 regression that R329 fixes, the mode-4
    // mapping that R354 adds, and the mode-5 mapping (one eval per pass).
    CHECK(cyber_loop_core_evaluations(3, 2) == 2);
    CHECK(cyber_loop_core_evaluations(3, 8) == 8);
    CHECK(cyber_loop_core_evaluations(4, 2) == 8);
    CHECK(cyber_loop_core_evaluations(4, 8) == 32);
    CHECK(cyber_loop_core_evaluations(5, 2) == 2);
    CHECK(cyber_loop_core_evaluations(5, 8) == 8);
}

} // namespace

int main() {
    test_mode_mapping_bounded();
    test_matches_canonical_total();

    if (g_tr.failed > 0) {
        std::fprintf(stderr, "FAIL: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
        return 1;
    }
    std::printf("PASS: %d checks\n", g_tr.passed);
    return 0;
}
