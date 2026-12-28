// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module test_server_loop_dola_controls; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the server loop/DoLa control helpers in
// tools/server/server-context.cpp (R293).
//
// The macro compiles only the pure helper section of server-context.cpp: the
// KV storage codec and the server_context implementation are excluded, so this
// test needs no model, server, network or llama library. It pins:
//   - the DoLa gate contract (K=1 has no cross-pass contrast -> typed status,
//     semantics unchanged),
//   - configured core evaluations per decode (mode 2 K=2 -> 4; mode 5 -> K),
//   - bounded adaptive-depth statistics,
//   - bounded DoLa float parsing,
//   - strict UTF-8 repair used at the final non-stream response boundary.

#define CYBER_LLAMA_SERVER_LOOP_DOLA_STANDALONE_TEST 1
#include "../../tools/server/server-context.cpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

void test_utf8_sanitize() {
    size_t replaced = 999;

    const std::string ascii = "hello world";
    CHECK(cyber_utf8_sanitize(ascii, &replaced) == ascii);
    CHECK(replaced == 0);

    // Valid 2/3/4-byte sequences are preserved byte-identically.
    const std::string valid = "A\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80Z";
    CHECK(cyber_utf8_sanitize(valid, &replaced) == valid);
    CHECK(replaced == 0);

    // Embedded NUL is valid UTF-8 (U+0000) and must be preserved.
    const std::string with_nul("A\0B", 3);
    CHECK(cyber_utf8_sanitize(with_nul, &replaced) == with_nul);
    CHECK(replaced == 0);

    // Lone continuation byte.
    CHECK(cyber_utf8_sanitize("\x80", &replaced) == "\xEF\xBF\xBD");
    CHECK(replaced == 1);

    // Truncated 3-byte sequence: byte-wise repair (one U+FFFD per bad byte).
    CHECK(cyber_utf8_sanitize("\xE2\x82", &replaced) == "\xEF\xBF\xBD\xEF\xBF\xBD");
    CHECK(replaced == 2);

    // Overlong encoding of '/' (C0 AF) is invalid.
    CHECK(cyber_utf8_sanitize("\xC0\xAF", &replaced) == "\xEF\xBF\xBD\xEF\xBF\xBD");
    CHECK(replaced == 2);

    // UTF-16 surrogate half (ED A0 80) is invalid.
    CHECK(cyber_utf8_sanitize("\xED\xA0\x80", &replaced) ==
          "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    CHECK(replaced == 3);

    // Mixed valid/invalid: only the bad byte is replaced.
    CHECK(cyber_utf8_sanitize("A\xFF" "B", &replaced) == "A\xEF\xBF\xBD" "B");
    CHECK(replaced == 1);

    // Out-of-range 4-byte form (F4 90 80 80 > U+10FFFF) is invalid.
    CHECK(cyber_utf8_sanitize("\xF4\x90\x80\x80", &replaced) ==
          "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    CHECK(replaced == 4);

    // Empty input.
    CHECK(cyber_utf8_sanitize("", &replaced).empty());
    CHECK(replaced == 0);
}

void test_dola_gate_contract() {
    using G = cyber_dola_gate_status;

    // K=1 (or loop off / unsupported arch) cannot do cross-pass contrast.
    CHECK(cyber_dola_gate(0, 2, 1, 1) == G::RequiresNativeMultiPassLoop);
    CHECK(cyber_dola_gate(2, 1, 1, 1) == G::RequiresNativeMultiPassLoop);
    CHECK(cyber_dola_gate(2, 2, 0, 1) == G::RequiresNativeMultiPassLoop);
    CHECK(cyber_dola_gate(1, 1, 1, 1) == G::RequiresNativeMultiPassLoop);

    // Armed only when the shallow pass is a strict prefix of the loop.
    CHECK(cyber_dola_gate(2, 2, 1, 1) == G::Armed);
    CHECK(cyber_dola_gate(1, 3, 1, 2) == G::Armed);
    CHECK(cyber_dola_gate(2, 2, 1, 2) == G::ShallowPassExceedsLoops);
    CHECK(cyber_dola_gate(2, 2, 1, 0) == G::ShallowPassExceedsLoops);
    CHECK(cyber_dola_gate(2, 8, 1, 7) == G::Armed);
    CHECK(cyber_dola_gate(2, 8, 1, 8) == G::ShallowPassExceedsLoops);

    // The K=1 reason is the exact typed token receipts already record.
    CHECK(std::string(cyber_dola_gate_reason(G::RequiresNativeMultiPassLoop)) ==
          "NODATA:dola-requires-enabled-native-multi-pass-loop");
    CHECK(std::string(cyber_dola_gate_reason(G::Armed)) == "OK:armed");
    CHECK(std::string(cyber_dola_gate_reason(G::ShallowPassExceedsLoops)) ==
          "NODATA:dola-shallow-pass-exceeds-n-loops");
    CHECK(std::string(cyber_dola_gate_reason(G::InvalidEnv)) ==
          "NODATA:dola-invalid-env");
}

void test_loop_core_evaluations() {
    // mode 0 (off) is always one core evaluation.
    CHECK(cyber_loop_core_evaluations(0, 1) == 1);
    CHECK(cyber_loop_core_evaluations(0, 4) == 1);

    // mode 1 (anchored Banach): one evaluation per pass.
    CHECK(cyber_loop_core_evaluations(1, 1) == 1);
    CHECK(cyber_loop_core_evaluations(1, 2) == 2);

    // mode 2 (HEUN_RK2_MIDPOINT): two evaluations per pass once K >= 2.
    // K=1 collapses to one core evaluation (matched receipt: K1=1, K2=4).
    CHECK(cyber_loop_core_evaluations(2, 1) == 1);
    CHECK(cyber_loop_core_evaluations(2, 2) == 4);

    // mode 5 (ADAPTIVE_TRUST_REGION): one evaluation per pass.
    CHECK(cyber_loop_core_evaluations(5, 1) == 1);
    CHECK(cyber_loop_core_evaluations(5, 2) == 2);

    // Bounded to [1, 8] passes.
    CHECK(cyber_loop_core_evaluations(1, 99) == 8);
    CHECK(cyber_loop_core_evaluations(2, 99) == 16);
    CHECK(cyber_loop_core_evaluations(5, 99) == 8);
    CHECK(cyber_loop_core_evaluations(1, -3) == 1);
}

void test_adaptive_stats() {
    // Uniform distribution over 4: H = ln 4, flatness = 1, margin = 0.
    {
        const float logits[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const auto st = cyber_compute_adaptive_stats(logits, 4);
        CHECK(st.valid);
        CHECK(std::fabs(st.entropy - std::log(4.0)) < 1e-6);
        CHECK(std::fabs(st.flatness - 1.0) < 1e-6);
        CHECK(std::fabs(st.margin) < 1e-6);
    }

    // One finite entry (rest masked) is degenerate: fail closed.
    {
        const float logits[4] = {10.0f, -INFINITY, -INFINITY, -INFINITY};
        CHECK(!cyber_compute_adaptive_stats(logits, 4).valid);
    }

    // Dominant but non-degenerate: margin approaches 1.
    {
        const float logits[4] = {10.0f, 0.0f, 0.0f, 0.0f};
        const auto st = cyber_compute_adaptive_stats(logits, 4);
        CHECK(st.valid);
        CHECK(st.margin > 0.999);
    }

    // Two-way: top prob is exp(1)/(1+exp(1)), so margin = (e - 1)/(e + 1).
    {
        const float logits[2] = {0.0f, 1.0f};
        const auto st = cyber_compute_adaptive_stats(logits, 2);
        const double e = std::exp(1.0);
        CHECK(st.valid);
        CHECK(std::fabs(st.margin - (e - 1.0) / (e + 1.0)) < 1e-6);
    }

    // Fail closed on NaN, all-masked and degenerate vocab.
    {
        const float nan_logits[2] = {0.0f, NAN};
        CHECK(!cyber_compute_adaptive_stats(nan_logits, 2).valid);
        const float masked[2] = {-INFINITY, -INFINITY};
        CHECK(!cyber_compute_adaptive_stats(masked, 2).valid);
        const float one[1] = {0.0f};
        CHECK(!cyber_compute_adaptive_stats(one, 1).valid);
        CHECK(!cyber_compute_adaptive_stats(nullptr, 4).valid);
    }
}

void test_dola_parse_double() {
    double v = 0.0;
    CHECK(cyber_dola_parse_double("0.5", v));
    CHECK(v == 0.5);
    CHECK(cyber_dola_parse_double("-1", v));
    CHECK(v == -1.0);
    CHECK(!cyber_dola_parse_double("", v));
    CHECK(!cyber_dola_parse_double(nullptr, v));
    CHECK(!cyber_dola_parse_double("1.0x", v));
    CHECK(!cyber_dola_parse_double("nan", v));
    CHECK(!cyber_dola_parse_double("inf", v));
}

} // namespace

int main() {
    test_utf8_sanitize();
    test_dola_gate_contract();
    test_loop_core_evaluations();
    test_adaptive_stats();
    test_dola_parse_double();

    if (g_tr.failed > 0) {
        std::fprintf(stderr, "FAIL: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
        return 1;
    }
    std::printf("PASS: %d checks\n", g_tr.passed);
    return 0;
}
