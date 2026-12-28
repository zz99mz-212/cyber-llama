// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module looped_transformer_v2; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method (test for the adaptive trust-region/Aitken v2 loop controller (matches looped_transformer)).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the mode-5 ADAPTIVE_TRUST_REGION (v2) loop
// controller in looped_transformer. Zero external test framework dependencies;
// links nothing but the looped_transformer objects.
//
// Coverage: trust-region ratio/weight update bounds and monotonicity, Aitken
// delta^2 exactness on linear contractions and denominator safeguards,
// per-row pass reference (fixed-point preservation, alpha -> 0 limit,
// divergence rollback, cut-wire control with the gate disabled, determinism,
// failure disposition), mode-5 plan/commit/KV invariants and the final-pass
// commit contract.

#include "cyber_llama/looped_transformer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line, const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))
#define CHECK_NEAR(a, b, tol) \
    g_tr.check(std::fabs((double)(a) - (double)(b)) <= (tol), #a " ~= " #b, __FILE__, __LINE__)

using namespace cyber_llama::loop;

// ---------------------------------------------------------------------------
// Trust-region step
// ---------------------------------------------------------------------------

void test_trust_region_step() {
    // No information (infinite previous energy): accept with rho = 1.
    {
        const TrustRegionStep t = trust_region_step(
                std::numeric_limits<float>::infinity(), 0.5f, 0.5f, 1.0f, 0.01f);
        CHECK(!t.reset);
        CHECK_NEAR(t.weight, 0.5f, 1e-6);
        CHECK_NEAR(t.rho, 1.0f, 1e-6);
        CHECK_NEAR(t.gate, 1.0f, 1e-6);
    }
    // Perfect model match: e_cur = 0.25, e_prev = 1, w = 0.5
    //   pred = (1 - 0.25) * 1 = 0.75, rho = 1, factor = 1.5, w' = 0.75.
    {
        const TrustRegionStep t = trust_region_step(1.0f, 0.25f, 0.5f, 1.0f, 0.01f);
        CHECK(!t.reset);
        CHECK_NEAR(t.predicted, 0.75f, 1e-6);
        CHECK_NEAR(t.rho, 1.0f, 1e-5);
        CHECK_NEAR(t.weight, 0.75f, 1e-5);
        CHECK_NEAR(t.gate, 1.0f, 1e-6);
    }
    // Energy growth: rho < 0 -> gate 0 and the weight can only shrink.
    {
        const TrustRegionStep t = trust_region_step(1.0f, 4.0f, 0.5f, 1.0f, 0.01f);
        CHECK(!t.reset);
        CHECK(t.rho < 0.0f);
        CHECK_NEAR(t.gate, 0.0f, 1e-6);
        CHECK(t.weight < 0.5f);
    }
    // Weight is always inside [w_min, base_step].
    for (float e_prev : {0.5f, 1.0f, 3.0f}) {
        for (float e_cur : {0.0f, 0.1f, 1.0f, 10.0f}) {
            const TrustRegionStep t = trust_region_step(e_prev, e_cur, 0.7f, 0.3f, 0.05f);
            CHECK(!t.reset);
            CHECK(t.weight >= 0.05f - 1e-6f);
            CHECK(t.weight <= 0.3f + 1e-6f);
            CHECK(std::isfinite(t.weight));
            CHECK(t.gate >= 0.0f && t.gate <= 1.0f);
        }
    }
    // w_min above the base step is clamped down: the alpha bound always wins.
    {
        const TrustRegionStep t = trust_region_step(1.0f, 1.0f, 0.5f, 0.01f, 0.5f);
        CHECK(!t.reset);
        CHECK(t.weight <= 0.01f + 1e-6f);
    }
    // Non-finite current energy fails closed to the floor.
    {
        const TrustRegionStep t = trust_region_step(
                1.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 1.0f, 0.01f);
        CHECK(t.reset);
        CHECK_NEAR(t.weight, 0.01f, 1e-6);
    }
    // Negative energy is rejected like a non-finite one.
    {
        const TrustRegionStep t = trust_region_step(1.0f, -0.5f, 0.5f, 1.0f, 0.01f);
        CHECK(t.reset);
    }
    // Determinism.
    {
        const TrustRegionStep a = trust_region_step(2.0f, 0.5f, 0.4f, 0.9f, 0.02f);
        const TrustRegionStep b = trust_region_step(2.0f, 0.5f, 0.4f, 0.9f, 0.02f);
        CHECK(a.weight == b.weight);
        CHECK(a.rho == b.rho);
        CHECK(a.gate == b.gate);
    }
    std::printf("test_trust_region_step done\n");
}

// ---------------------------------------------------------------------------
// Aitken delta^2
// ---------------------------------------------------------------------------

void test_aitken_delta2() {
    // Fixed point: identical iterates give exactly zero correction.
    {
        const AitkenDelta2Step a = aitken_delta2_step(1.5f, 1.5f, 1.5f, 10.0f);
        CHECK(!a.reset);
        CHECK(a.correction == 0.0f);
        CHECK_NEAR(a.extrapolated, 1.5f, 1e-7);
    }
    // F(h) = 0.5 h + 1 has h* = 2. Iterates 0, 1, 1.5 -> Aitken lands on 2.
    {
        const AitkenDelta2Step a = aitken_delta2_step(0.0f, 1.0f, 1.5f, 10.0f);
        CHECK(!a.reset);
        CHECK_NEAR(a.extrapolated, 2.0f, 1e-6);
        CHECK_NEAR(a.correction, 0.5f, 1e-6);
        CHECK(!a.clamped);
    }
    // The correction is capped (trust region) and reports clamping.
    {
        const AitkenDelta2Step a = aitken_delta2_step(0.0f, 1.0f, 1.5f, 0.1f);
        CHECK(!a.reset);
        CHECK_NEAR(a.correction, 0.1f, 1e-6);
        CHECK(a.clamped);
    }
    // Vanishing denominator is lifted, never divides by zero.
    {
        const AitkenDelta2Step a = aitken_delta2_step(0.0f, 1.0f, 2.0f, 5.0f);
        CHECK(!a.reset);
        CHECK(std::isfinite(a.extrapolated));
        CHECK(std::isfinite(a.correction));
        CHECK(std::fabs(a.denominator) >= 1e-6f - 1e-12f);
        CHECK_NEAR(a.correction, -5.0f, 1e-6); // capped, not the raw -1e6
    }
    // Non-finite inputs fail closed with a zero correction.
    {
        const AitkenDelta2Step a = aitken_delta2_step(
                0.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f, 5.0f);
        CHECK(a.reset);
        CHECK(a.correction == 0.0f);
    }
    // A negative max_correction means "no extrapolation", never a sign flip.
    {
        const AitkenDelta2Step a = aitken_delta2_step(0.0f, 1.0f, 1.5f, -2.0f);
        CHECK(!a.reset);
        CHECK(a.correction == 0.0f);
    }
    std::printf("test_aitken_delta2 done\n");
}

// ---------------------------------------------------------------------------
// Per-row pass reference
// ---------------------------------------------------------------------------

struct RowRun {
    std::vector<float> h;
    std::vector<float> energies;
    std::vector<float> weights;
    std::vector<float> rhos;
    LoopStateStatus status = LoopStateStatus::OK;
};

// Runs `passes` passes of the v2 row reference on F(h)_i = a * h_i + b
// (elementwise affine map, same coefficients for every coordinate).
RowRun run_affine_row(float a, float b, const std::vector<float> & h0, int passes,
                      bool use_trust, bool use_aitken, float base_step,
                      float w_min = 0.01f, float kappa = 1.0f) {
    RowRun out;
    out.h = h0;
    const int64_t n = static_cast<int64_t>(h0.size());
    std::vector<float> eval(h0.size());
    std::vector<float> h_prev1 = h0;
    std::vector<float> h_prev2 = h0;
    std::vector<float> h_next(h0.size());
    float e_prev = std::numeric_limits<float>::infinity();
    float weight = base_step;
    for (int p = 0; p < passes; ++p) {
        for (int64_t i = 0; i < n; ++i) {
            eval[static_cast<size_t>(i)] = a * out.h[static_cast<size_t>(i)] + b;
        }
        float e_cur = 0.0f;
        float rho = 0.0f;
        float gate = 0.0f;
        out.status = trust_region_pass_row(
                h0.data(), h_prev2.data(), h_prev1.data(), out.h.data(), eval.data(),
                n, &e_prev, &weight, base_step, w_min, kappa,
                use_trust, use_aitken, false, 1e-12f, 0.5f, 2.0f,
                h_next.data(), &e_cur, &rho, &gate);
        if (out.status != LoopStateStatus::OK) {
            break;
        }
        h_prev2 = h_prev1;
        h_prev1 = out.h;
        out.h = h_next;
        out.energies.push_back(e_cur);
        out.weights.push_back(weight);
        out.rhos.push_back(rho);
    }
    return out;
}

void test_best_iterate_blend() {
    const float inf = std::numeric_limits<float>::infinity();
    // No observation yet: any finite candidate is an improvement.
    CHECK(best_iterate_blend(inf, 1.0f) == 1.0f);
    // Strict improvement only: equal energies never select.
    CHECK(best_iterate_blend(1.0f, 1.0f) == 0.0f);
    CHECK(best_iterate_blend(1.0f, 0.5f) == 1.0f);
    CHECK(best_iterate_blend(1.0f, 2.0f) == 0.0f);
    // Non-finite candidates never select; NaN best never selects.
    CHECK(best_iterate_blend(1.0f, std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(best_iterate_blend(std::numeric_limits<float>::quiet_NaN(), 0.5f) == 0.0f);
    CHECK(best_iterate_blend(1.0f, -0.5f) == 0.0f);
    // Determinism.
    CHECK(best_iterate_blend(2.0f, 1.5f) == best_iterate_blend(2.0f, 1.5f));
    std::printf("test_best_iterate_blend done\n");
}

void test_trust_region_pass_row_fixed_point() {
    const std::vector<float> v = {0.5f, -1.25f, 3.0f, 0.0f, 2.25f, -0.75f, 1.0f, 4.5f};
    RowRun r;
    r.h = v;
    const int64_t n = static_cast<int64_t>(v.size());
    std::vector<float> h_next(v.size());
    float e_prev = std::numeric_limits<float>::infinity();
    float weight = 0.5f;
    float e_cur = -1.0f;
    float rho = -1.0f;
    float gate = -1.0f;
    const LoopStateStatus st = trust_region_pass_row(
            v.data(), v.data(), v.data(), v.data(), v.data(), n,
            &e_prev, &weight, 0.35f, 0.01f, 1.0f,
            true, true, false, 1e-12f, 0.5f, 2.0f,
            h_next.data(), &e_cur, &rho, &gate);
    CHECK(st == LoopStateStatus::OK);
    CHECK_NEAR(e_cur, 0.0f, 1e-12);
    for (int64_t i = 0; i < n; ++i) {
        CHECK(h_next[static_cast<size_t>(i)] == v[static_cast<size_t>(i)]);
    }
    std::printf("test_trust_region_pass_row_fixed_point done\n");
}

void test_trust_region_pass_row_alpha_limit() {
    // Divergent affine map with no fixed point reachable from the anchor:
    // F(h) = h + 10. A tiny base step must keep the iterate within O(alpha)
    // of the anchor for a bounded number of passes.
    const std::vector<float> h0(16, 0.0f);
    const RowRun r = run_affine_row(1.0f, 10.0f, h0, 6, true, true, 0.01f);
    CHECK(r.status == LoopStateStatus::OK);
    CHECK(!r.h.empty());
    for (float x : r.h) {
        CHECK(std::isfinite(x));
        CHECK(std::fabs(x) <= 6.0f * 0.01f * 10.0f * (1.0f + 1.0f) + 1e-3f);
    }
    std::printf("test_trust_region_pass_row_alpha_limit done\n");
}

void test_trust_region_pass_row_rollback() {
    // F(h) = 2h + 1 diverges from h0 = 0. With the trust region enabled the
    // weight must shrink after the first non-descending pass, and the final
    // iterate must stay below the ungated (trust disabled) iterate.
    const std::vector<float> h0(8, 0.0f);
    const RowRun gated   = run_affine_row(2.0f, 1.0f, h0, 6, true, false, 1.0f);
    const RowRun ungated = run_affine_row(2.0f, 1.0f, h0, 6, false, false, 1.0f);
    CHECK(gated.status == LoopStateStatus::OK);
    CHECK(ungated.status == LoopStateStatus::OK);
    CHECK(!gated.weights.empty());
    CHECK(!ungated.weights.empty());
    // The gate can only shrink the weight below the base step.
    CHECK(gated.weights.back() <= 1.0f + 1e-6f);
    CHECK(gated.weights.back() < ungated.weights.back() + 1e-6f);
    const float gated_norm = std::fabs(gated.h[0]);
    const float ungated_norm = std::fabs(ungated.h[0]);
    CHECK(gated_norm < ungated_norm);
    CHECK(std::isfinite(gated_norm));
    std::printf("test_trust_region_pass_row_rollback done\n");
}

void test_trust_region_pass_row_aitken_speedup() {
    // F(h) = 0.5 h + 1, h* = 2. Aitken must be at least as close after 4 passes
    // (it extrapolates exactly on the linear map once three iterates exist).
    const std::vector<float> h0(4, 0.0f);
    const RowRun with_a = run_affine_row(0.5f, 1.0f, h0, 5, true, true, 0.5f, 0.01f, 4.0f);
    const RowRun without = run_affine_row(0.5f, 1.0f, h0, 5, true, false, 0.5f);
    CHECK(with_a.status == LoopStateStatus::OK);
    CHECK(without.status == LoopStateStatus::OK);
    const float err_a = std::fabs(with_a.h[0] - 2.0f);
    const float err_p = std::fabs(without.h[0] - 2.0f);
    CHECK(err_a <= err_p + 1e-6f);
    std::printf("test_trust_region_pass_row_aitken_speedup done\n");
}

void test_trust_region_pass_row_energy_monotone() {
    // On a contraction the gated energy sequence must be non-increasing after
    // the first measured pass (the weight shrinks whenever it increases).
    const std::vector<float> h0 = {1.0f, -2.0f, 0.5f, 3.0f, -0.25f, 0.75f, 1.5f, -1.0f};
    const RowRun r = run_affine_row(0.6f, 0.3f, h0, 6, true, false, 0.8f);
    CHECK(r.status == LoopStateStatus::OK);
    CHECK(r.energies.size() >= 3);
    for (size_t i = 2; i < r.energies.size(); ++i) {
        CHECK(r.energies[i] <= r.energies[i - 1] * (1.0f + 1e-6f) + 1e-12f);
    }
    std::printf("test_trust_region_pass_row_energy_monotone done\n");
}

void test_trust_region_pass_row_determinism() {
    const std::vector<float> h0 = {1.0f, -2.0f, 0.5f, 3.0f};
    const RowRun a = run_affine_row(0.7f, 0.4f, h0, 5, true, true, 0.6f);
    const RowRun b = run_affine_row(0.7f, 0.4f, h0, 5, true, true, 0.6f);
    CHECK(a.h == b.h);
    CHECK(a.energies == b.energies);
    CHECK(a.weights == b.weights);
    std::printf("test_trust_region_pass_row_determinism done\n");
}

void test_trust_region_pass_row_failure() {
    const std::vector<float> v(4, 1.0f);
    std::vector<float> out(4, 0.0f);
    float e_prev = 1.0f;
    float weight = 0.5f;
    // Null pointers.
    CHECK(trust_region_pass_row(nullptr, v.data(), v.data(), v.data(), v.data(), 4,
                                &e_prev, &weight, 0.5f, 0.01f, 1.0f, true, true, false,
                                1e-12f, 0.5f, 2.0f, out.data()) == LoopStateStatus::INVALID_ARGS);
    // Non-positive length.
    CHECK(trust_region_pass_row(v.data(), v.data(), v.data(), v.data(), v.data(), 0,
                                &e_prev, &weight, 0.5f, 0.01f, 1.0f, true, true, false,
                                1e-12f, 0.5f, 2.0f, out.data()) == LoopStateStatus::INVALID_ARGS);
    // Non-finite eval fails closed to the anchor with a typed status.
    std::vector<float> bad = v;
    bad[2] = std::numeric_limits<float>::quiet_NaN();
    e_prev = 1.0f;
    weight = 0.5f;
    const LoopStateStatus st = trust_region_pass_row(
            v.data(), v.data(), v.data(), v.data(), bad.data(), 4,
            &e_prev, &weight, 0.5f, 0.01f, 1.0f, true, true, false,
            1e-12f, 0.5f, 2.0f, out.data());
    CHECK(st == LoopStateStatus::NON_FINITE_STATE);
    for (float x : out) {
        CHECK(std::isfinite(x));
        CHECK_NEAR(x, 1.0f, 1e-6);
    }
    std::printf("test_trust_region_pass_row_failure done\n");
}

// ---------------------------------------------------------------------------
// Mode-5 plans, commit and KV invariants
// ---------------------------------------------------------------------------

void test_mode5_plans() {
    CHECK(static_cast<int32_t>(LoopMode::ADAPTIVE_TRUST_REGION) == 5);
    CHECK(std::strcmp(loop_mode_name(LoopMode::ADAPTIVE_TRUST_REGION), "ADAPTIVE_TRUST_REGION") == 0);
    CHECK(core_evaluations_per_step(5) == 1);
    CHECK(total_core_evaluations(5, 1) == 1);
    CHECK(total_core_evaluations(5, 3) == 3);
    CHECK(total_core_evaluations(5, 8) == 8);
    CHECK(loop_output_stage(5) == 0);

    CHECK(loop_should_commit_state(5, 3, 0, 0) == false);
    CHECK(loop_should_commit_state(5, 3, 1, 0) == false);
    CHECK(loop_should_commit_state(5, 3, 2, 0) == true);

    LoopCommitStep steps[16];
    const int32_t n = loop_commit_plan(5, 3, steps, 16);
    CHECK(n == 3);
    int commits = 0;
    for (int32_t i = 0; i < n; ++i) {
        CHECK(steps[i].pass == i);
        CHECK(steps[i].stage == 0);
        CHECK(steps[i].final_pass == (i == n - 1));
        if (steps[i].commit_state) {
            ++commits;
            CHECK(i == n - 1);
        }
    }
    CHECK(commits == 1);
    // Short buffer fails closed with zero written.
    CHECK(loop_commit_plan(5, 3, steps, 2) == 0);
    // Invalid mode fails closed.
    CHECK(loop_commit_plan(6, 3, steps, 16) == 0);

    // Hybrid eval plan: every layer always evaluates; only state writes gate.
    for (int32_t pass = 0; pass < 3; ++pass) {
        const HybridLoopEvalPlan plan = hybrid_loop_eval_plan(true, true, 5, 3, pass, 0);
        CHECK(plan.evaluate);
        CHECK(plan.write_state == loop_should_commit_state(5, 3, pass, 0));
    }

    // Validation accepts 5 and rejects 6.
    const LoopConfigValidation ok = validate_loop_config(5, 3, -1, -1, 0.35f, 0.9f, 32, true);
    CHECK(ok.ok());
    const LoopConfigValidation bad = validate_loop_config(6, 3, -1, -1, 0.35f, 0.9f, 32, true);
    CHECK(!bad.ok());
    CHECK(bad.error == LoopConfigError::INVALID_MODE);
    // Same fail-closed behaviour as every other mode for bad params.
    CHECK(!validate_loop_config(5, 3, -1, -1,
                                std::numeric_limits<float>::quiet_NaN(), 0.9f, 32, true).ok());
    CHECK(!validate_loop_config(5, 3, 0, -1, 0.35f, 0.9f, 32, true).ok());
    CHECK(!validate_loop_config(5, 3, -1, -1, 0.35f, 0.9f, 32, false).ok());
    std::printf("test_mode5_plans done\n");
}

void test_mode5_kv_and_state() {
    // Shared KV: O(1) depth overhead -> ratio exactly 1.0, within the 1.25 cap.
    const uint64_t base = 66928;
    CHECK(modelled_looped_kv_bytes(base, 3, true) == base);
    const LoopKvBudget b = evaluate_loop_kv_budget(base, modelled_looped_kv_bytes(base, 3, true));
    CHECK(b.within_budget);
    CHECK_NEAR(b.ratio, 1.0, 1e-12);
    CHECK(b.status == LoopStateStatus::OK);
    // Unshared control exceeds the cap for 2+ passes.
    CHECK(!evaluate_loop_kv_budget(base, modelled_looped_kv_bytes(base, 2, false)).within_budget);

    // Shadow commit: every pass reads the initial state; only the final
    // evaluation is committed (mode 5 commit plan has exactly one commit).
    const float initial[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float tokens[3][4] = {{10.0f, 11.0f, 12.0f, 13.0f},
                               {20.0f, 21.0f, 22.0f, 23.0f},
                               {30.0f, 31.0f, 32.0f, 33.0f}};
    float committed[4] = {0, 0, 0, 0};
    float shadows[3][4] = {};
    const LoopStateStatus st = simulate_shadow_state_commit(
            initial, &tokens[0][0], 3, 4, committed, &shadows[0][0]);
    CHECK(st == LoopStateStatus::OK);
    CHECK(committed[0] == 30.0f);
    for (int i = 1; i < 4; ++i) {
        CHECK(committed[i] == initial[i - 1]);
    }
    for (int e = 0; e < 3; ++e) {
        CHECK(shadows[e][0] == tokens[e][0]);
        for (int i = 1; i < 4; ++i) {
            CHECK(shadows[e][i] == initial[i - 1]);
        }
    }
    std::printf("test_mode5_kv_and_state done\n");
}

void test_mode5_schedule_and_contract() {
    // Pass schedule preserves the alpha -> 0 limit and is monotone for
    // gamma < 1; the base step is always in [0.01, 1].
    float prev = 2.0f;
    for (int32_t p = 1; p <= 8; ++p) {
        const float a = pass_alpha(0.35f, 0.65f, p);
        CHECK(a >= 0.01f && a <= 1.0f);
        CHECK(a <= prev + 1e-7f);
        prev = a;
    }
    // A fixed point of the residual map is preserved by the scalar Aitken +
    // trust step: F(h*) = h* -> no displacement.
    {
        const float h = 1.25f;
        const AitkenDelta2Step a = aitken_delta2_step(h, h, h, 1.0f);
        CHECK(a.correction == 0.0f);
        const TrustRegionStep t = trust_region_step(0.0f, 0.0f, 0.5f, 0.5f, 0.01f);
        CHECK(t.weight <= 0.5f);
    }
    // Norm-match policy: pass 0 is never rescaled.
    CHECK(!loop_norm_match_applies(0));
    CHECK(loop_norm_match_applies(1));
    CHECK(loop_norm_match_applies(7));
    std::printf("test_mode5_schedule_and_contract done\n");
}

// ---------------------------------------------------------------------------
// Mode-5 through the scalar accelerated reference for regression parity
// ---------------------------------------------------------------------------

void test_mode5_scalar_reference_regression() {
    // The mode-3 scalar reference must remain untouched by the v2 additions.
    const AcceleratedFixedPointStep a = accelerated_fixed_point_update(
            1.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.0f, 0.0f);
    CHECK(!a.reset);
    CHECK_NEAR(a.h_next, 1.0f, 1e-7);
    CHECK_NEAR(a.v_next, 0.0f, 1e-7);
    // Mode-4 weights remain the RK4 tableau.
    const Rk4ResidualStepWeights w = rk4_residual_weights(1.0f);
    CHECK_NEAR(w.k_weight1, 1.0 / 6.0, 1e-6);
    CHECK_NEAR(w.k_weight2, 1.0 / 3.0, 1e-6);
    // Modes 0-4 dispatch is unchanged.
    for (int32_t m = 0; m <= 4; ++m) {
        CHECK(core_evaluations_per_step(m) >= 0);
    }
    CHECK(core_evaluations_per_step(0) == 0);
    CHECK(total_core_evaluations(0, 4) == 1);
    std::printf("test_mode5_scalar_reference_regression done\n");
}

} // namespace

int main() {
    test_trust_region_step();
    test_aitken_delta2();
    test_best_iterate_blend();
    test_trust_region_pass_row_fixed_point();
    test_trust_region_pass_row_alpha_limit();
    test_trust_region_pass_row_rollback();
    test_trust_region_pass_row_aitken_speedup();
    test_trust_region_pass_row_energy_monotone();
    test_trust_region_pass_row_determinism();
    test_trust_region_pass_row_failure();
    test_mode5_plans();
    test_mode5_kv_and_state();
    test_mode5_schedule_and_contract();
    test_mode5_scalar_reference_regression();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
