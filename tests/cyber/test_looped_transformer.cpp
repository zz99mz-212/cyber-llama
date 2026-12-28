// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module looped_transformer; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit + ABI v7 contract test for looped_transformer,
// VRAM parallel capacity scaling, and native sleep-window admission gating.
// Zero external test framework dependencies.

#include "cyber_llama/looped_transformer.hpp"
#include "cyber_llama/vulkan_scheduler.hpp"
#include "cyber_llama_ext.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace beyond_ar {

// Internal helpers defined in src/cyber/beyond_ar.cpp (not exported C ABI).
int32_t apply_loop_contrast_guarded(
        const float * logits_deep,
        const float * logits_shallow,
        int32_t       n_vocab,
        double        contrast_beta,
        double        plausibility_alpha,
        double        kl_max,
        float       * out_logits,
        double      * out_kl,
        double      * out_entropy_after,
        int32_t     * out_top_changed);

int32_t orthogonal_cvec_build_dense(
        const float        * specialist_vec,
        const float        * base_hidden,
        size_t               len,
        int32_t              n_embd,
        int32_t              il_start,
        int32_t              il_end,
        double               max_norm_ratio,
        std::vector<float> & dense,
        double             * out_ortho_cosine,
        double             * out_applied_norm);

} // namespace beyond_ar
} // namespace cyber_llama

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

class ScopedEnv {
public:
    explicit ScopedEnv(const char * name) : name_(name) {
        if (const char * v = std::getenv(name)) {
            had_prev_ = true;
            prev_ = v;
        }
    }
    void set(const char * val) const {
        if (val) {
            setenv(name_.c_str(), val, 1);
        } else {
            unsetenv(name_.c_str());
        }
    }
    ~ScopedEnv() {
        if (had_prev_) {
            setenv(name_.c_str(), prev_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    bool        had_prev_ = false;
    std::string prev_;
};

void test_core_bounds() {
    std::printf("[SECTION] compute_core_bounds\n");

    const auto d16 = cyber_llama::loop::compute_core_bounds(16, -1, -1);
    CHECK(d16.valid && d16.start == 4 && d16.end == 12);

    const auto d32 = cyber_llama::loop::compute_core_bounds(32, -1, -1);
    CHECK(d32.valid && d32.start == 8 && d32.end == 24);

    const auto custom = cyber_llama::loop::compute_core_bounds(24, 6, 18);
    CHECK(custom.valid && custom.start == 6 && custom.end == 18);

    // Fail closed on invalid ranges or tiny networks.
    CHECK(!cyber_llama::loop::compute_core_bounds(3, -1, -1).valid);
    CHECK(!cyber_llama::loop::compute_core_bounds(16, 12, 12).valid);
    CHECK(!cyber_llama::loop::compute_core_bounds(16, 14, 10).valid);
    CHECK(!cyber_llama::loop::compute_core_bounds(16, 2, 17).valid);

    // Mixed explicit/default bounds and negative sentinels other than -1 must
    // fail closed instead of silently resetting to the default split.
    CHECK(!cyber_llama::loop::compute_core_bounds(16, 100, -1).valid);
    CHECK(!cyber_llama::loop::compute_core_bounds(16, 5, -1).valid);
    CHECK(!cyber_llama::loop::compute_core_bounds(16, -1, 10).valid);
    CHECK(!cyber_llama::loop::compute_core_bounds(16, -2, -2).valid);
    CHECK(!cyber_llama::loop::compute_core_bounds(16, -1, -2).valid);
}

void test_loop_config_validation() {
    std::printf("[SECTION] validate_loop_config\n");

    using cyber_llama::loop::LoopConfigError;
    using cyber_llama::loop::validate_loop_config;

    const auto ok_default = validate_loop_config(1, 3, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(ok_default.ok());
    CHECK(ok_default.bounds.valid && ok_default.bounds.start == 4 && ok_default.bounds.end == 12);
    CHECK(std::strcmp(cyber_llama::loop::loop_config_error_reason(ok_default.error), "OK") == 0);

    const auto ok_custom = validate_loop_config(1, 3, 6, 18, 0.35f, 0.65f, 24, true);
    CHECK(ok_custom.ok() && ok_custom.bounds.start == 6 && ok_custom.bounds.end == 18);

    // Mixed / invalid bounds fail closed with typed reasons.
    const auto mixed_a = validate_loop_config(1, 2, 5, -1, 0.35f, 0.65f, 16, true);
    const auto mixed_b = validate_loop_config(1, 2, -1, 10, 0.35f, 0.65f, 16, true);
    CHECK(!mixed_a.ok() && mixed_a.error == LoopConfigError::MIXED_CORE_BOUNDS);
    CHECK(!mixed_b.ok() && mixed_b.error == LoopConfigError::MIXED_CORE_BOUNDS);
    CHECK(std::strstr(cyber_llama::loop::loop_config_error_reason(mixed_a.error), "mixed") != nullptr);

    const auto bad_range = validate_loop_config(1, 2, 14, 10, 0.35f, 0.65f, 16, true);
    const auto bad_neg   = validate_loop_config(1, 2, -2, -2, 0.35f, 0.65f, 16, true);
    CHECK(!bad_range.ok() && bad_range.error == LoopConfigError::INVALID_CORE_BOUNDS);
    CHECK(!bad_neg.ok() && bad_neg.error == LoopConfigError::INVALID_CORE_BOUNDS);

    // Loop requested on unsupported architecture fails closed; OFF is allowed.
    const auto unsupported = validate_loop_config(1, 2, -1, -1, 0.35f, 0.65f, 16, false);
    CHECK(!unsupported.ok() && unsupported.error == LoopConfigError::UNSUPPORTED_ARCH);
    CHECK(std::strstr(cyber_llama::loop::loop_config_error_reason(unsupported.error), "unsupported") != nullptr);
    const auto off_unsupported = validate_loop_config(0, 1, -1, -1, 0.35f, 0.65f, 16, false);
    CHECK(off_unsupported.ok());

    const auto bad_mode = validate_loop_config(9, 2, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(!bad_mode.ok() && bad_mode.error == LoopConfigError::INVALID_MODE);
    const auto bad_alpha = validate_loop_config(1, 2, -1, -1,
            std::numeric_limits<float>::quiet_NaN(), 0.65f, 16, true);
    CHECK(!bad_alpha.ok() && bad_alpha.error == LoopConfigError::INVALID_PARAMS);

    // Mode 2 is the genuine two-evaluation HEUN_RK2_MIDPOINT integrator.
    const auto ok_heun = validate_loop_config(2, 3, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(ok_heun.ok() && ok_heun.bounds.valid);
    CHECK(static_cast<int32_t>(cyber_llama::loop::LoopMode::HEUN_RK2_MIDPOINT) == 2);
    CHECK(static_cast<int32_t>(cyber_llama::loop::LoopMode::RK2_HEUN_MIDPOINT) == 2);
    const char * mid_name = cyber_llama::loop::loop_mode_name(
            cyber_llama::loop::LoopMode::HEUN_RK2_MIDPOINT);
    CHECK(std::strcmp(mid_name, "HEUN_RK2_MIDPOINT") == 0);

    // Typed negative ABI error codes are distinct and match LoopConfigError.
    CHECK(static_cast<int32_t>(LoopConfigError::INVALID_MODE) == -2);
    CHECK(static_cast<int32_t>(LoopConfigError::MIXED_CORE_BOUNDS) == -3);
    CHECK(static_cast<int32_t>(LoopConfigError::INVALID_CORE_BOUNDS) == -4);
    CHECK(static_cast<int32_t>(LoopConfigError::UNSUPPORTED_ARCH) == -5);
    CHECK(static_cast<int32_t>(LoopConfigError::INVALID_PARAMS) == -6);
    CHECK(std::strcmp(cyber_llama::loop::loop_config_error_reason(
            LoopConfigError::INVALID_MODE), "NODATA:loop-invalid-mode") == 0);
    CHECK(std::strcmp(cyber_llama::loop::loop_config_error_reason(
            LoopConfigError::MIXED_CORE_BOUNDS), "NODATA:loop-mixed-core-bounds") == 0);
    CHECK(std::strcmp(cyber_llama::loop::loop_config_error_reason(
            LoopConfigError::INVALID_CORE_BOUNDS), "NODATA:loop-core-bounds-invalid") == 0);
    CHECK(std::strcmp(cyber_llama::loop::loop_config_error_reason(
            LoopConfigError::UNSUPPORTED_ARCH), "NODATA:loop-unsupported-arch") == 0);
    CHECK(std::strcmp(cyber_llama::loop::loop_config_error_reason(
            LoopConfigError::INVALID_PARAMS), "NODATA:loop-invalid-params") == 0);

    // Compiled defaults: norm_match is OFF (measured worse for integrator
    // modes when ON) and hybrid_attn_only is retained but inert.
    const cyber_llama::loop::LoopConfig defaults{};
    CHECK(!defaults.norm_match);
    CHECK(defaults.hybrid_attn_only);
    CHECK(defaults.mode == cyber_llama::loop::LoopMode::OFF);
    CHECK(defaults.n_loops == 1);
    // Quality-safe dial: alpha 0.01 was matched-baseline parity, the shipped
    // 0.35 was worse than baseline for modes 2/3/4 (R413, descriptive only).
    CHECK(defaults.alpha_0 == 0.01f);
    CHECK(defaults.decay_gamma == 0.9f);
}

void test_norm_match_control() {
    std::printf("[SECTION] norm_match matched control\n");

    using cyber_llama::loop::compute_rms_match_scale;

    // Anchor RMS = 1.0, source RMS = 1.5 => ratio 2/3 (inside clamp [0.5, 2.0]).
    const std::vector<float> anchor = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
    const std::vector<float> source = { 1.5f, -1.5f, 1.5f, -1.5f, 1.5f, -1.5f, 1.5f, -1.5f };
    const float scale = compute_rms_match_scale(
            anchor.data(), source.data(), static_cast<int64_t>(anchor.size()), 1e-6f, 0.5f, 2.0f);
    CHECK(std::isfinite(scale));
    CHECK(std::fabs(scale - (2.0f / 3.0f)) < 1e-4f);

    const float alpha = 0.5f;
    const float w = 0.5f * alpha; // bounded HEUN_RK2_MIDPOINT stage-1 blend weight
    double diff_max = 0.0;
    double rms_err_off = 0.0;
    double rms_err_on = 0.0;
    const double anchor_rms = 1.0;
    for (size_t i = 0; i < anchor.size(); ++i) {
        const float off = (1.0f - w) * anchor[i] + w * source[i];
        const float on  = (1.0f - w) * anchor[i] + w * (source[i] * scale);
        diff_max = std::max(diff_max, std::fabs(double(on - off)));
        rms_err_off += double(off) * double(off);
        rms_err_on  += double(on)  * double(on);
    }
    rms_err_off = std::fabs(std::sqrt(rms_err_off / anchor.size()) - anchor_rms);
    rms_err_on  = std::fabs(std::sqrt(rms_err_on  / anchor.size()) - anchor_rms);
    CHECK_MSG(diff_max > 1e-3, "norm_match=1 must differ observably from norm_match=0");
    CHECK_MSG(rms_err_on < rms_err_off, "norm_match=1 must move mixed RMS closer to anchor");

    // Clamp and fail-closed behavior.
    std::vector<float> huge(source.size(), 100.0f);
    std::vector<float> tiny(source.size(), 1e-4f);
    CHECK(std::fabs(compute_rms_match_scale(anchor.data(), huge.data(), 8, 1e-6f, 0.5f, 2.0f) - 0.5f) < 1e-4f);
    CHECK(std::fabs(compute_rms_match_scale(anchor.data(), tiny.data(), 8, 1e-6f, 0.5f, 2.0f) - 2.0f) < 1e-4f);
    CHECK(compute_rms_match_scale(nullptr, source.data(), 8, 1e-6f, 0.5f, 2.0f) == 1.0f);
    CHECK(compute_rms_match_scale(anchor.data(), source.data(), 0, 1e-6f, 0.5f, 2.0f) == 1.0f);
    std::vector<float> bad = source;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(compute_rms_match_scale(anchor.data(), bad.data(), 8, 1e-6f, 0.5f, 2.0f) == 1.0f);
}

void test_pass_alpha() {
    std::printf("[SECTION] pass_alpha\n");

    const float p1 = cyber_llama::loop::pass_alpha(0.40f, 0.50f, 1);
    const float p2 = cyber_llama::loop::pass_alpha(0.40f, 0.50f, 2);
    const float p3 = cyber_llama::loop::pass_alpha(0.40f, 0.50f, 3);
    CHECK(std::fabs(p1 - 0.40f) < 1e-6f);
    CHECK(std::fabs(p2 - 0.20f) < 1e-6f);
    CHECK(std::fabs(p3 - 0.10f) < 1e-6f);
    CHECK(p1 > p2 && p2 > p3);

    // Clamping and non-finite fail-closed behavior.
    CHECK(cyber_llama::loop::pass_alpha(0.0f, 0.5f, 1) == 0.01f);
    CHECK(cyber_llama::loop::pass_alpha(std::numeric_limits<float>::quiet_NaN(), 0.5f, 1) == 0.01f);
    CHECK(cyber_llama::loop::pass_alpha(0.5f, 0.0f, 3) == 0.01f);
    CHECK(cyber_llama::loop::pass_alpha(2.0f, 1.0f, 1) == 1.0f);
}

void test_heun_rk2_midpoint() {
    std::printf("[SECTION] HEUN_RK2_MIDPOINT two-evaluation RK2\n");

    using cyber_llama::loop::LoopMode;
    using cyber_llama::loop::core_evaluations_per_step;
    using cyber_llama::loop::total_core_evaluations;
    using cyber_llama::loop::heun_rk2_midpoint_weights;
    using cyber_llama::loop::heun_rk2_midpoint_update;
    using cyber_llama::loop::pass_alpha;

    // Cut-wire: mode 2 performs two core evaluations per pass; telemetry core
    // pass counts must be 2*n_loops (not n_loops and not a single eval blend).
    CHECK(core_evaluations_per_step(static_cast<int32_t>(LoopMode::OFF)) == 0);
    CHECK(core_evaluations_per_step(static_cast<int32_t>(LoopMode::ANCHORED_BANACH_CORE)) == 1);
    CHECK(core_evaluations_per_step(static_cast<int32_t>(LoopMode::HEUN_RK2_MIDPOINT)) == 2);
    CHECK(total_core_evaluations(0, 3) == 1);
    CHECK(total_core_evaluations(1, 1) == 1);
    CHECK(total_core_evaluations(1, 3) == 3);
    CHECK(total_core_evaluations(2, 3) == 6);
    CHECK(total_core_evaluations(2, 8) == 16);
    CHECK(core_evaluations_per_step(4) == 4);
    CHECK(total_core_evaluations(4, 1) == 1);
    CHECK(total_core_evaluations(4, 3) == 12);
    CHECK(total_core_evaluations(4, 8) == 32);
    // Mode 5 (ADAPTIVE_TRUST_REGION, v2) is one evaluation per pass.
    CHECK(core_evaluations_per_step(5) == 1);
    CHECK(total_core_evaluations(5, 3) == 3);

    // Bounded step and stage blend weights for s in [0.01, 1].
    const float s = 0.5f;
    const auto w = heun_rk2_midpoint_weights(s);
    CHECK(std::fabs(w.s - s) < 1e-6f);
    CHECK(std::fabs(w.mid_weight_h - 0.75f) < 1e-6f);
    CHECK(std::fabs(w.mid_weight_eval1 - 0.25f) < 1e-6f);
    CHECK(std::fabs(w.mid_weight_h + w.mid_weight_eval1 - 1.0f) < 1e-6f);
    CHECK(w.mid_weight_h >= 0.5f && w.mid_weight_h <= 1.0f);
    CHECK(w.mid_weight_eval1 >= 0.0f && w.mid_weight_eval1 <= 0.5f);
    CHECK(std::fabs(w.out_weight_h - (1.0f - s + 0.5f * s * s)) < 1e-6f);
    CHECK(std::fabs(w.out_weight_eval1 - (-0.5f * s * s)) < 1e-6f);
    CHECK(std::fabs(w.out_weight_eval2 - s) < 1e-6f);
    CHECK(std::fabs(w.out_weight_h + w.out_weight_eval1 + w.out_weight_eval2 - 1.0f) < 1e-6f);
    CHECK(w.out_weight_h >= 0.5f && w.out_weight_h <= 1.0f);
    CHECK(w.out_weight_eval1 >= -0.5f && w.out_weight_eval1 <= 0.0f);
    CHECK(w.out_weight_eval2 >= 0.01f && w.out_weight_eval2 <= 1.0f);
    CHECK(heun_rk2_midpoint_weights(std::numeric_limits<float>::quiet_NaN()).s == 0.01f);
    CHECK(heun_rk2_midpoint_weights(2.0f).s == 1.0f);

    // Fixed point h* = F(h*) is preserved exactly.
    for (float ap : { 0.01f, 0.35f, 0.65f, 1.0f }) {
        const float fp = heun_rk2_midpoint_update(1.5f, 1.5f, 1.5f, ap);
        CHECK(std::fabs(fp - 1.5f) < 1e-6f);
    }

    // Second-order convergence on dh/ds = F(h) - h with F(h) = 0,
    // exact solution h(1) = h(0) * exp(-1).
    auto integrate_zero_F = [&](int n_steps) {
        const float dt = 1.0f / static_cast<float>(n_steps);
        float h = 1.0f;
        for (int i = 0; i < n_steps; ++i) {
            h = heun_rk2_midpoint_update(h, 0.0f, 0.0f, dt);
        }
        return h;
    };
    const double exact = std::exp(-1.0);
    const double err16 = std::fabs(integrate_zero_F(16) - exact);
    const double err32 = std::fabs(integrate_zero_F(32) - exact);
    CHECK(err16 > 0.0 && err32 > 0.0);
    const double ratio = err16 / err32;
    CHECK_MSG(ratio > 3.5 && ratio < 4.5,
            "explicit midpoint RK2 must converge at second order (error ratio ~4)");

    // Cut-wire vs the removed single-evaluation damped blend:
    // F(h)=0.8*h+0.4, h0=1, alpha=0.5. True RK2 evaluates F at h_mid and
    // advances by s*(F(h_mid)-h_mid), which differs from any one-eval blend.
    const float alpha = 0.5f;
    const float h0 = 1.0f;
    const float f1 = 0.8f * h0 + 0.4f;
    const float mid = (1.0f - 0.5f * alpha) * h0 + 0.5f * alpha * f1;
    const float f2 = 0.8f * mid + 0.4f;
    const float rk2 = heun_rk2_midpoint_update(h0, f1, f2, alpha);
    const float single_eval_blend = (1.0f - alpha) * h0 + alpha * f1;
    const float old_damped_blend = (1.0f - 0.5f * alpha) * h0 + 0.5f * alpha * f1;
    CHECK_MSG(std::fabs(rk2 - single_eval_blend) > 1e-3f,
            "mode 2 RK2 step must not collapse to a single-eval blend");
    CHECK_MSG(std::fabs(rk2 - old_damped_blend) > 1e-3f,
            "mode 2 RK2 step must not match the old 0.5*alpha blend");
    CHECK_MSG(std::fabs(rk2 - f1) > 1e-3f,
            "mode 2 must evaluate the second stage, not reuse eval 1");

    // Simulated loop counting: every pass invokes the core twice and applies
    // pass_alpha decay per step.
    int eval_calls = 0;
    float h = h0;
    const float a0 = 0.4f, gamma = 0.5f;
    const int n_loops = 3;
    for (int pass = 0; pass < n_loops; ++pass) {
        const float sp = pass_alpha(a0, gamma, pass + 1);
        auto F = [](float x) { return 0.8f * x + 0.4f; };
        const float e1 = F(h); ++eval_calls;
        const float hm = (1.0f - 0.5f * sp) * h + 0.5f * sp * e1;
        const float e2 = F(hm); ++eval_calls;
        h = heun_rk2_midpoint_update(h, e1, e2, sp);
    }
    CHECK(eval_calls == 6);
    CHECK(eval_calls == static_cast<int>(total_core_evaluations(2, n_loops)));

    // Non-finite fail-closed behavior.
    CHECK(heun_rk2_midpoint_update(2.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.5f) == 2.0f);
    CHECK(heun_rk2_midpoint_update(2.0f, 1.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()) == 2.0f);
}

void test_rk4_residual() {
    std::printf("[SECTION] RK4_RESIDUAL mode 4 explicit RK4\n");

    using cyber_llama::loop::LoopMode;
    using cyber_llama::loop::LoopCommitStep;
    using cyber_llama::loop::LoopConfigError;
    using cyber_llama::loop::LoopStateStatus;
    using cyber_llama::loop::Rk4ResidualStepWeights;
    using cyber_llama::loop::Rk4ResidualScalarStep;
    using cyber_llama::loop::core_evaluations_per_step;
    using cyber_llama::loop::total_core_evaluations;
    using cyber_llama::loop::rk4_residual_weights;
    using cyber_llama::loop::rk4_residual_update;
    using cyber_llama::loop::rk4_residual_scalar_update;
    using cyber_llama::loop::loop_mode_name;
    using cyber_llama::loop::validate_loop_config;
    using cyber_llama::loop::loop_should_commit_state;
    using cyber_llama::loop::loop_commit_plan;
    using cyber_llama::loop::pass_alpha;
    using cyber_llama::loop::heun_rk2_midpoint_update;
    using cyber_llama::loop::compute_rms_match_scale;

    // Enum, validation, name, and cut-wire counts: four evals per pass.
    CHECK(static_cast<int32_t>(LoopMode::RK4_RESIDUAL) == 4);
    CHECK(std::strcmp(loop_mode_name(LoopMode::RK4_RESIDUAL), "RK4_RESIDUAL") == 0);
    const auto ok4 = validate_loop_config(4, 3, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(ok4.ok() && ok4.bounds.valid && ok4.bounds.start == 4 && ok4.bounds.end == 12);
    // Mode 5 (ADAPTIVE_TRUST_REGION, v2) is valid; 6 is the first invalid mode.
    const auto ok5 = validate_loop_config(5, 3, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(ok5.ok() && ok5.bounds.valid && ok5.bounds.start == 4 && ok5.bounds.end == 12);
    const auto bad6 = validate_loop_config(6, 3, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(!bad6.ok() && bad6.error == LoopConfigError::INVALID_MODE);
    const auto unsup4 = validate_loop_config(4, 3, -1, -1, 0.35f, 0.65f, 16, false);
    CHECK(!unsup4.ok() && unsup4.error == LoopConfigError::UNSUPPORTED_ARCH);
    CHECK(core_evaluations_per_step(4) == 4);
    CHECK(total_core_evaluations(4, 1) == 1); // single pass is ordinary traversal
    CHECK(total_core_evaluations(4, 2) == 8);
    CHECK(total_core_evaluations(4, 3) == 12);
    CHECK(total_core_evaluations(4, 8) == 32);

    // Weights: clamped step, quadrature weights, bounded non-negative final
    // weights summing to 1, and bounded stage affine coefficients.
    for (float ap : { 0.01f, 0.35f, 0.5f, 0.65f, 1.0f }) {
        const Rk4ResidualStepWeights w = rk4_residual_weights(ap);
        CHECK(std::fabs(w.s - ap) < 1e-6f);
        CHECK(std::fabs(w.k_weight1 - ap / 6.0f) < 1e-6f);
        CHECK(std::fabs(w.k_weight2 - ap / 3.0f) < 1e-6f);
        CHECK(std::fabs(w.k_weight3 - ap / 3.0f) < 1e-6f);
        CHECK(std::fabs(w.k_weight4 - ap / 6.0f) < 1e-6f);
        CHECK(std::fabs(w.k_weight1 + w.k_weight2 + w.k_weight3 + w.k_weight4 - ap) < 1e-6f);
        CHECK(w.out_weight_h >= 0.0f && w.out_weight_h <= 1.0f);
        CHECK(w.out_weight_h >= 0.375f && w.out_weight_h <= 1.0f);
        CHECK(w.out_weight_eval1 >= 0.0f && w.out_weight_eval1 <= 0.25f);
        CHECK(w.out_weight_eval2 >= 0.0f && w.out_weight_eval2 <= 0.25f);
        CHECK(w.out_weight_eval3 >= 0.0f && w.out_weight_eval3 <= 0.25f);
        CHECK(w.out_weight_eval4 >= 0.0f && w.out_weight_eval4 <= 0.25f);
        const float sum_out = w.out_weight_h + w.out_weight_eval1 +
                              w.out_weight_eval2 + w.out_weight_eval3 + w.out_weight_eval4;
        CHECK(std::fabs(sum_out - 1.0f) < 1e-5f);
        CHECK(w.stage3_weight_h > 0.0f && w.stage3_weight_h <= 1.0f);
        CHECK(w.stage3_weight_eval1 <= 0.0f && w.stage3_weight_eval1 >= -0.25f);
        CHECK(w.stage3_weight_eval2 >= 0.0f && w.stage3_weight_eval2 <= 0.5f);
        CHECK(w.stage4_weight_h > 0.0f && w.stage4_weight_h <= 1.0f);
        CHECK(w.stage4_weight_eval1 >= 0.0f && w.stage4_weight_eval1 <= 0.25f);
        CHECK(w.stage4_weight_eval2 <= 0.0f && w.stage4_weight_eval2 >= -0.5f);
        CHECK(w.stage4_weight_eval3 >= 0.0f && w.stage4_weight_eval3 <= 1.0f);
    }
    CHECK(rk4_residual_weights(std::numeric_limits<float>::quiet_NaN()).s == 0.01f);
    CHECK(rk4_residual_weights(-1.0f).s == 0.01f);
    CHECK(rk4_residual_weights(2.0f).s == 1.0f);

    // Fixed point exactness: F(h*) = h* on every stage preserves h*.
    for (float ap : { 0.01f, 0.35f, 0.5f, 0.65f, 1.0f }) {
        const float fp = rk4_residual_update(1.5f, 1.5f, 1.5f, 1.5f, 1.5f, ap);
        CHECK(fp == 1.5f);
        const Rk4ResidualScalarStep st =
                rk4_residual_scalar_update(1.5f, -9.0f, 1.5f, 1.5f, 1.5f, 1.5f, ap);
        CHECK(!st.reset && st.status == LoopStateStatus::OK && st.h_next == 1.5f);
    }
    // Norm-match applied to each F evaluation is an identity at the anchor
    // fixed point (rms(anchor)/rms(eval) == 1), so the fixed point survives.
    {
        const std::vector<float> hstar = { 1.5f, -1.5f, 1.5f, -1.5f };
        const float scale = compute_rms_match_scale(
                hstar.data(), hstar.data(), static_cast<int64_t>(hstar.size()),
                1e-6f, 0.5f, 2.0f);
        CHECK(std::fabs(scale - 1.0f) < 1e-6f);
        const float matched = hstar[0] * scale;
        for (float ap : { 0.01f, 0.35f, 0.65f, 1.0f }) {
            CHECK(rk4_residual_update(hstar[0], matched, matched, matched, matched, ap) ==
                  hstar[0]);
        }
    }

    // Constant residual (degree-0 polynomial) is integrated exactly:
    // dh/ds = c with F(h) = h + c.
    for (float s : { 0.01f, 0.35f, 0.7f, 1.0f }) {
        const float h = -0.25f;
        const float c = 1.75f;
        const float f1 = h + c;
        const float h2 = h + 0.5f * s * (f1 - h);
        const float f2 = h2 + c;
        const float h3 = h + 0.5f * s * (f2 - h2);
        const float f3 = h3 + c;
        const float h4 = h + s * (f3 - h3);
        const float f4 = h4 + c;
        const float got = rk4_residual_update(h, f1, f2, f3, f4, s);
        CHECK(std::fabs(got - (h + s * c)) < 1e-5f);
    }

    // Cubic polynomial residual quadrature exactness (Simpson weights):
    // force k_i = p(stage_i) with p degree 3 and compare against the exact
    // integral of p over [0, s].
    {
        const double s = 0.7;
        const double h = 0.3;
        auto p = [](double u) { return 1.0 + 2.0 * u + 3.0 * u * u + 4.0 * u * u * u; };
        const double e1 = h + p(0.0);
        const double h2 = h + 0.5 * s * (e1 - h);
        const double e2 = h2 + p(0.5 * s);
        const double h3 = h + 0.5 * s * (e2 - h2);
        const double e3 = h3 + p(0.5 * s);
        const double h4 = h + s * (e3 - h3);
        const double e4 = h4 + p(s);
        const float got = rk4_residual_update(
                static_cast<float>(h), static_cast<float>(e1), static_cast<float>(e2),
                static_cast<float>(e3), static_cast<float>(e4), static_cast<float>(s));
        const double exact = h + s + s * s + s * s * s + s * s * s * s;
        CHECK(std::fabs(static_cast<double>(got) - exact) < 1e-5);
    }

    // Contractive ODE dh/ds = -h (F = 0), exact h(1) = exp(-1): fourth-order
    // convergence error ratio ~16 and much smaller than Heun RK2 and Banach.
    auto integrate_zero_F = [&](int n_steps) {
        const float dt = 1.0f / static_cast<float>(n_steps);
        float h = 1.0f;
        for (int i = 0; i < n_steps; ++i) {
            h = rk4_residual_update(h, 0.0f, 0.0f, 0.0f, 0.0f, dt);
        }
        return h;
    };
    auto integrate_zero_F_heun = [&](int n_steps) {
        const float dt = 1.0f / static_cast<float>(n_steps);
        float h = 1.0f;
        for (int i = 0; i < n_steps; ++i) {
            h = heun_rk2_midpoint_update(h, 0.0f, 0.0f, dt);
        }
        return h;
    };
    const double exact_e = std::exp(-1.0);
    const double err2  = std::fabs(integrate_zero_F(2)  - exact_e);
    const double err4  = std::fabs(integrate_zero_F(4)  - exact_e);
    const double err8  = std::fabs(integrate_zero_F(8)  - exact_e);
    const double err32 = std::fabs(integrate_zero_F(32) - exact_e);
    CHECK(err2 > 0.0 && err4 > 0.0 && err8 > 0.0 && err32 > 0.0);
    const double ratio1 = err4 / err8;
    const double ratio2 = err2 / err4;
    // Float rounding floor appears past n=16; use the clean refinement window.
    CHECK_MSG(ratio1 > 12.0 && ratio1 < 20.0,
              "explicit RK4 must converge at fourth order (error ratio ~16)");
    CHECK_MSG(ratio2 > 12.0 && ratio2 < 25.0,
              "explicit RK4 fourth-order ratio must persist on refinement");
    const double heun_err = std::fabs(integrate_zero_F_heun(32) - exact_e);
    CHECK(heun_err > 0.0);
    CHECK_MSG(err32 < heun_err * 0.05,
              "RK4 must beat two-eval Heun RK2 on the contractive ODE");
    // Anchored Banach mode 1 with F=0 oscillates to 0 on pass 0 -> error exp(-1).
    const double banach_err = exact_e;
    CHECK_MSG(err32 < banach_err * 1e-2,
              "RK4 must beat single-eval Banach on the contractive ODE");

    // One-step cut-wire vs Heun and Banach on dh/ds = -h, s = 0.5.
    {
        const float s = 0.5f;
        const float rk4 = rk4_residual_update(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, s);
        const float heun = heun_rk2_midpoint_update(1.0f, 0.0f, 0.0f, s);
        const float banach = 1.0f - s; // (1-s)*anchor + s*F with F=0
        const double exact = std::exp(-static_cast<double>(s));
        CHECK_MSG(std::fabs(rk4 - heun) > 1e-3f, "mode 4 must differ from mode 2 Heun");
        CHECK_MSG(std::fabs(rk4 - banach) > 1e-3f, "mode 4 must differ from mode 1 Banach");
        CHECK_MSG(std::fabs(static_cast<double>(rk4) - exact) <
                  std::fabs(static_cast<double>(heun) - exact),
                  "one RK4 step must be closer than Heun on exp(-s)");
        CHECK_MSG(std::fabs(static_cast<double>(rk4) - exact) <
                  std::fabs(static_cast<double>(banach) - exact),
                  "one RK4 step must be closer than Banach on exp(-s)");
    }

    // Contractive affine ODE dh/ds = 0.8*h + 0.4 - h = -0.2*(h - 2),
    // fixed point 2, exact closed form; RK4 beats Heun at equal one-pass step.
    {
        auto F = [](float x) { return 0.8f * x + 0.4f; };
        auto rk4_one = [&](float h, float s) {
            const float f1 = F(h);
            const float h2 = h + 0.5f * s * (f1 - h);
            const float f2 = F(h2);
            const float h3 = h + 0.5f * s * (f2 - h2);
            const float f3 = F(h3);
            const float h4 = h + s * (f3 - h3);
            const float f4 = F(h4);
            return rk4_residual_update(h, f1, f2, f3, f4, s);
        };
        const float s = 0.5f;
        const float h0 = 1.0f;
        const float rk4 = rk4_one(h0, s);
        const float f1 = F(h0);
        const float hmid = h0 + 0.5f * s * (f1 - h0);
        const float heun = heun_rk2_midpoint_update(h0, f1, F(hmid), s);
        const double exact = 2.0 + (static_cast<double>(h0) - 2.0) * std::exp(-0.2 * s);
        CHECK_MSG(std::fabs(static_cast<double>(rk4) - exact) <
                  std::fabs(static_cast<double>(heun) - exact) * 0.1,
                  "RK4 must be at least 10x more accurate than Heun on affine contraction");
        CHECK(std::fabs(rk4 - heun) > 1e-4f);
    }

    // Simulated loop counting: 4 evaluations per pass => 4*n_loops total.
    {
        int eval_calls = 0;
        float h = 1.0f;
        const float a0 = 0.4f;
        const float gamma = 0.5f;
        const int n_loops = 3;
        auto F = [&](float x) {
            ++eval_calls;
            return 0.8f * x + 0.4f;
        };
        for (int pass = 0; pass < n_loops; ++pass) {
            const float s = pass_alpha(a0, gamma, pass + 1);
            const float f1 = F(h);
            const float h2 = h + 0.5f * s * (f1 - h);
            const float f2 = F(h2);
            const float h3 = h + 0.5f * s * (f2 - h2);
            const float f3 = F(h3);
            const float h4 = h + s * (f3 - h3);
            const float f4 = F(h4);
            h = rk4_residual_update(h, f1, f2, f3, f4, s);
        }
        CHECK(eval_calls == 12);
        CHECK(eval_calls == static_cast<int>(total_core_evaluations(4, n_loops)));
    }

    // Non-finite / overflow fail-closed guards (untyped scalar returns h_n).
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        CHECK(rk4_residual_update(2.0f, nan, 1.0f, 1.0f, 1.0f, 0.5f) == 2.0f);
        CHECK(rk4_residual_update(2.0f, 1.0f, nan, 1.0f, 1.0f, 0.5f) == 2.0f);
        CHECK(rk4_residual_update(2.0f, 1.0f, 1.0f, inf, 1.0f, 0.5f) == 2.0f);
        CHECK(rk4_residual_update(2.0f, 1.0f, 1.0f, 1.0f, nan, 0.5f) == 2.0f);
        CHECK(rk4_residual_update(2.0f, 1.0f, 1.0f, 1.0f, 1.0f, nan) == 2.0f);
        CHECK(std::isnan(rk4_residual_update(nan, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f))); // returns h_n verbatim
        CHECK(rk4_residual_update(2.0f, 1.0f, 1.0f, 1.0f, 1.0f, inf) == 2.0f);

        // Typed scalar guard: resets to finite anchor, else h, else 0.
        const Rk4ResidualScalarStep bad_eval =
                rk4_residual_scalar_update(2.0f, 7.0f, 1.0f, 1.0f, nan, 1.0f, 0.5f);
        CHECK(bad_eval.reset && bad_eval.status == LoopStateStatus::NON_FINITE_STATE);
        CHECK(bad_eval.h_next == 7.0f);
        const Rk4ResidualScalarStep bad_inf =
                rk4_residual_scalar_update(2.0f, 7.0f, 1.0f, 1.0f, 1.0f, inf, 0.5f);
        CHECK(bad_inf.reset && bad_inf.status == LoopStateStatus::NON_FINITE_STATE);
        CHECK(bad_inf.h_next == 7.0f);
        const Rk4ResidualScalarStep bad_h =
                rk4_residual_scalar_update(nan, 7.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f);
        CHECK(bad_h.reset && bad_h.status == LoopStateStatus::NON_FINITE_STATE);
        CHECK(bad_h.h_next == 7.0f);
        const Rk4ResidualScalarStep bad_anchor =
                rk4_residual_scalar_update(2.0f, nan, 1.0f, 1.0f, 1.0f, nan, 0.5f);
        CHECK(bad_anchor.reset && bad_anchor.status == LoopStateStatus::NON_FINITE_STATE);
        CHECK(bad_anchor.h_next == 2.0f);
        const Rk4ResidualScalarStep bad_all =
                rk4_residual_scalar_update(nan, nan, 1.0f, 1.0f, 1.0f, nan, 0.5f);
        CHECK(bad_all.reset && bad_all.status == LoopStateStatus::NON_FINITE_STATE);
        CHECK(bad_all.h_next == 0.0f);
        // Non-finite alpha is clamped by weights, not propagated as a reset.
        const Rk4ResidualScalarStep bad_alpha =
                rk4_residual_scalar_update(1.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, nan);
        CHECK(!bad_alpha.reset && bad_alpha.status == LoopStateStatus::OK);
        CHECK(std::isfinite(bad_alpha.h_next) && bad_alpha.h_next < 1.0f);
        const float alpha_min_step = rk4_residual_update(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.01f);
        CHECK(std::fabs(bad_alpha.h_next - alpha_min_step) < 1e-6f);
    }

    // Final-pass-only commit: only pass n_loops-1 stage 3 commits.
    {
        CHECK(!loop_should_commit_state(4, 3, 0, 0));
        CHECK(!loop_should_commit_state(4, 3, 0, 3));
        CHECK(!loop_should_commit_state(4, 3, 1, 3));
        CHECK(!loop_should_commit_state(4, 3, 2, 0));
        CHECK(!loop_should_commit_state(4, 3, 2, 2));
        CHECK(loop_should_commit_state(4, 3, 2, 3));
        CHECK(!loop_should_commit_state(4, 3, 2, 4));
        CHECK(!loop_should_commit_state(4, 3, 3, 3));
        CHECK(!loop_should_commit_state(4, 1, 0, 0));
        CHECK(loop_should_commit_state(4, 1, 0, 3));

        LoopCommitStep plan[40];
        const int32_t n_plan = loop_commit_plan(4, 3, plan, 40);
        CHECK(n_plan == 12);
        int32_t commits = 0;
        for (int32_t i = 0; i < n_plan; ++i) {
            CHECK(plan[i].pass == i / 4);
            CHECK(plan[i].stage == i % 4);
            CHECK(plan[i].final_pass == (i / 4 == 2));
            commits += plan[i].commit_state ? 1 : 0;
        }
        CHECK(commits == 1);
        CHECK(plan[11].commit_state && plan[11].pass == 2 && plan[11].stage == 3);

        const int32_t n_plan8 = loop_commit_plan(4, 8, plan, 40);
        CHECK(n_plan8 == 32);
        CHECK(plan[31].commit_state && plan[31].pass == 7 && plan[31].stage == 3);
        for (int32_t i = 0; i < 31; ++i) {
            CHECK(!plan[i].commit_state);
        }

        LoopCommitStep sentinel;
        sentinel.pass = -123;
        plan[0] = sentinel;
        CHECK(loop_commit_plan(4, 3, plan, 11) == 0);
        CHECK(plan[0].pass == -123);
        CHECK(loop_commit_plan(4, 3, nullptr, 40) == 0);
    }
}

void test_accelerated_fixed_point() {
    std::printf("[SECTION] ACCELERATED_FIXED_POINT mode 3\n");

    using cyber_llama::loop::LoopMode;
    using cyber_llama::loop::LoopCommitStep;
    using cyber_llama::loop::LoopStateStatus;
    using cyber_llama::loop::AcceleratedFixedPointStep;
    using cyber_llama::loop::accelerated_momentum;
    using cyber_llama::loop::accelerated_fixed_point_update;
    using cyber_llama::loop::accelerated_fixed_point_step;
    using cyber_llama::loop::core_evaluations_per_step;
    using cyber_llama::loop::total_core_evaluations;
    using cyber_llama::loop::loop_should_commit_state;
    using cyber_llama::loop::loop_commit_plan;
    using cyber_llama::loop::loop_mode_name;
    using cyber_llama::loop::validate_loop_config;
    using cyber_llama::loop::pass_alpha;

    // Mode 3 is the opt-in accelerated fixed-point integrator: one core
    // evaluation per pass, accepted by validation, named, and range-checked.
    CHECK(static_cast<int32_t>(LoopMode::ACCELERATED_FIXED_POINT) == 3);
    CHECK(std::strcmp(loop_mode_name(LoopMode::ACCELERATED_FIXED_POINT),
                      "ACCELERATED_FIXED_POINT") == 0);
    const auto ok3 = validate_loop_config(3, 3, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(ok3.ok() && ok3.bounds.valid && ok3.bounds.start == 4 && ok3.bounds.end == 12);
    const auto bad_mode6 = validate_loop_config(6, 3, -1, -1, 0.35f, 0.65f, 16, true);
    CHECK(!bad_mode6.ok() &&
          bad_mode6.error == cyber_llama::loop::LoopConfigError::INVALID_MODE);
    CHECK(validate_loop_config(3, 3, -1, -1, 0.35f, 0.65f, 16, false).error ==
          cyber_llama::loop::LoopConfigError::UNSUPPORTED_ARCH);

    // Telemetry: mode 3 is one evaluation per pass (n_loops total), unlike the
    // two-evaluation Heun/RK2 mode 2.
    CHECK(core_evaluations_per_step(3) == 1);
    CHECK(total_core_evaluations(3, 1) == 1);
    CHECK(total_core_evaluations(3, 3) == 3);
    CHECK(total_core_evaluations(3, 8) == 8);
    CHECK(core_evaluations_per_step(5) == 1);

    // Safe momentum bound derived from the existing decay_gamma config.
    CHECK(std::fabs(accelerated_momentum(0.65f) - 0.65f) < 1e-6f);
    CHECK(accelerated_momentum(1.0f) == 0.9f);
    CHECK(accelerated_momentum(9.0f) == 0.9f);
    CHECK(accelerated_momentum(-1.0f) == 0.0f);
    CHECK(accelerated_momentum(std::numeric_limits<float>::quiet_NaN()) == 0.0f);

    // Final-pass-only commit: exactly one committing step at pass n_loops-1,
    // stage 0 (single evaluation per pass).
    CHECK(!loop_should_commit_state(3, 3, 0, 0));
    CHECK(!loop_should_commit_state(3, 3, 1, 0));
    CHECK(loop_should_commit_state(3, 3, 2, 0));
    CHECK(!loop_should_commit_state(3, 3, 3, 0));
    LoopCommitStep plan[16];
    const int32_t n_plan = loop_commit_plan(3, 3, plan, 16);
    CHECK(n_plan == 3);
    int32_t commits = 0;
    for (int32_t i = 0; i < n_plan; ++i) {
        commits += plan[i].commit_state ? 1 : 0;
        CHECK(plan[i].stage == 0);
        CHECK(plan[i].final_pass == (i == n_plan - 1));
    }
    CHECK(commits == 1 && plan[2].commit_state);

    // Fixed point h* = F(h*) with zero velocity is preserved exactly.
    {
        const AcceleratedFixedPointStep fp =
                accelerated_fixed_point_update(1.5f, 0.0f, 1.5f, 0.35f, 0.65f, 1.5f, 0.0f);
        CHECK(fp.h_next == 1.5f && fp.v_next == 0.0f && !fp.reset);
    }

    // Hand case: h=1, v=0, eval=0.8, s=0.5, mu=0.5 ->
    //   v' = 0.5*0 + 0.5*(-0.2) = -0.1; h' = 0.9
    {
        const AcceleratedFixedPointStep st =
                accelerated_fixed_point_update(1.0f, 0.0f, 0.8f, 0.5f, 0.5f, 1.0f, 0.0f);
        CHECK(std::fabs(st.v_next - (-0.1f)) < 1e-6f);
        CHECK(std::fabs(st.h_next - 0.9f) < 1e-6f);
        CHECK(!st.reset);
        // Second step: v' = 0.5*(-0.1) + 0.5*(0.8-0.9) = -0.1; h' = 0.8
        const AcceleratedFixedPointStep st2 =
                accelerated_fixed_point_update(st.h_next, st.v_next, 0.8f, 0.5f, 0.5f, 1.0f, 0.0f);
        CHECK(std::fabs(st2.v_next - (-0.1f)) < 1e-6f);
        CHECK(std::fabs(st2.h_next - 0.8f) < 1e-6f);
    }

    // Inertia: a zero residual keeps the velocity (mu * v), while a fresh
    // residual adds to it.
    {
        const AcceleratedFixedPointStep inertia =
                accelerated_fixed_point_update(0.0f, 2.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f);
        CHECK(std::fabs(inertia.v_next - 1.0f) < 1e-6f);
        CHECK(std::fabs(inertia.h_next - 1.0f) < 1e-6f);
    }

    // Velocity clamp keeps the step bounded.
    {
        const AcceleratedFixedPointStep st =
                accelerated_fixed_point_update(0.0f, 100.0f, 1.0f, 1.0f, 1.0f, 0.0f, 3.0f);
        CHECK(st.v_next == 3.0f);
        CHECK(st.h_next == 3.0f);
    }

    // Non-finite fail-closed reset, never a NaN propagation.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const AcceleratedFixedPointStep bad_eval =
                accelerated_fixed_point_update(2.0f, 0.0f, nan, 0.5f, 0.5f, 5.0f, 0.0f);
        CHECK(bad_eval.reset && bad_eval.h_next == 5.0f && bad_eval.v_next == 0.0f);
        const AcceleratedFixedPointStep bad_anchor =
                accelerated_fixed_point_update(2.0f, 0.0f, 1.0f, 0.5f, 0.5f, nan, 0.0f);
        // The anchor is only the reset fallback, never arithmetic input: a bad
        // anchor does not poison a finite step.
        CHECK(!bad_anchor.reset);
        CHECK(std::fabs(bad_anchor.h_next - 1.5f) < 1e-6f);
        CHECK(std::fabs(bad_anchor.v_next - (-0.5f)) < 1e-6f);
        const AcceleratedFixedPointStep bad_both =
                accelerated_fixed_point_update(2.0f, 0.0f, nan, 0.5f, 0.5f, nan, 0.0f);
        CHECK(bad_both.reset && bad_both.h_next == 2.0f && bad_both.v_next == 0.0f);
        const AcceleratedFixedPointStep bad_h =
                accelerated_fixed_point_update(nan, 0.0f, 1.0f, 0.5f, 0.5f, 5.0f, 0.0f);
        CHECK(bad_h.reset && bad_h.h_next == 5.0f && bad_h.v_next == 0.0f);
    }

    // Row-wise reference: fixed point exactness under norm_match.
    {
        const std::vector<float> anchor = { 1.0f, -2.0f, 3.0f, -4.0f };
        const std::vector<float> zero(anchor.size(), 0.0f);
        std::vector<float> h_out(anchor.size(), 0.0f);
        std::vector<float> v_out(anchor.size(), 0.0f);
        CHECK(accelerated_fixed_point_step(
                anchor.data(), anchor.data(), zero.data(), anchor.data(),
                static_cast<int64_t>(anchor.size()), 0.35f, 0.65f, true,
                1e-6f, 0.5f, 2.0f, 2.0f, h_out.data(), v_out.data()) == LoopStateStatus::OK);
        CHECK(std::memcmp(h_out.data(), anchor.data(), anchor.size() * sizeof(float)) == 0);
        for (float vv : v_out) {
            CHECK(vv == 0.0f);
        }
    }

    // Row-wise reference: velocity trust region bounds an oversized velocity
    // relative to the current state and evaluation.
    {
        const std::vector<float> anchor = { 1.0f, 1.0f, 1.0f, 1.0f };
        const std::vector<float> h = { 1.0f, 1.0f, 1.0f, 1.0f };
        const std::vector<float> v = { 1e30f, 1e30f, 1e30f, 1e30f };
        const std::vector<float> eval = { 1.0f, 1.0f, 1.0f, 1.0f };
        std::vector<float> h_out(4, 0.0f);
        std::vector<float> v_out(4, 0.0f);
        CHECK(accelerated_fixed_point_step(
                anchor.data(), h.data(), v.data(), eval.data(), 4,
                1.0f, 0.9f, false, 1e-6f, 0.5f, 2.0f, 2.0f,
                h_out.data(), v_out.data()) == LoopStateStatus::OK);
        for (int i = 0; i < 4; ++i) {
            CHECK(std::isfinite(v_out[i]));
            CHECK(std::fabs(v_out[i]) < 5.0f);
            CHECK(std::fabs(h_out[i] - 1.0f) < 5.0f);
        }
    }

    // Row-wise reference: norm_match is a real, observable correction and the
    // result is deterministic.
    {
        const std::vector<float> anchor = { 1.0f, -1.0f, 1.0f, -1.0f };
        const std::vector<float> h = { 0.5f, 0.5f, 0.5f, 0.5f };
        const std::vector<float> v(4, 0.0f);
        const std::vector<float> eval = { 4.0f, 4.0f, 4.0f, 4.0f };
        std::vector<float> h_on(4, 0.0f), v_on(4, 0.0f);
        std::vector<float> h_off(4, 0.0f), v_off(4, 0.0f);
        CHECK(accelerated_fixed_point_step(
                anchor.data(), h.data(), v.data(), eval.data(), 4,
                0.5f, 0.65f, true, 1e-6f, 0.5f, 2.0f, 2.0f,
                h_on.data(), v_on.data()) == LoopStateStatus::OK);
        CHECK(accelerated_fixed_point_step(
                anchor.data(), h.data(), v.data(), eval.data(), 4,
                0.5f, 0.65f, false, 1e-6f, 0.5f, 2.0f, 2.0f,
                h_off.data(), v_off.data()) == LoopStateStatus::OK);
        CHECK(std::fabs(h_on[0] - h_off[0]) > 1e-3f);
        std::vector<float> h_again(4, 0.0f), v_again(4, 0.0f);
        CHECK(accelerated_fixed_point_step(
                anchor.data(), h.data(), v.data(), eval.data(), 4,
                0.5f, 0.65f, true, 1e-6f, 0.5f, 2.0f, 2.0f,
                h_again.data(), v_again.data()) == LoopStateStatus::OK);
        CHECK(std::memcmp(h_on.data(), h_again.data(), h_on.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(v_on.data(), v_again.data(), v_on.size() * sizeof(float)) == 0);
    }

    // Row-wise reference: non-finite input and invalid arguments.
    {
        const std::vector<float> anchor = { 1.0f, 2.0f, 3.0f, 4.0f };
        const std::vector<float> h = { 0.1f, 0.2f, 0.3f, 0.4f };
        const std::vector<float> v(4, 0.0f);
        std::vector<float> eval = { 1.0f, 2.0f, 3.0f, 4.0f };
        eval[2] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_out(4, -7.0f);
        std::vector<float> v_out(4, -7.0f);
        CHECK(accelerated_fixed_point_step(
                anchor.data(), h.data(), v.data(), eval.data(), 4,
                0.5f, 0.65f, true, 1e-6f, 0.5f, 2.0f, 2.0f,
                h_out.data(), v_out.data()) == LoopStateStatus::NON_FINITE_STATE);
        CHECK(std::memcmp(h_out.data(), anchor.data(), anchor.size() * sizeof(float)) == 0);
        for (float vv : v_out) {
            CHECK(vv == 0.0f);
        }
        CHECK(accelerated_fixed_point_step(
                nullptr, h.data(), v.data(), eval.data(), 4,
                0.5f, 0.65f, true, 1e-6f, 0.5f, 2.0f, 2.0f,
                h_out.data(), v_out.data()) == LoopStateStatus::INVALID_ARGS);
        CHECK(accelerated_fixed_point_step(
                anchor.data(), h.data(), v.data(), eval.data(), 0,
                0.5f, 0.65f, true, 1e-6f, 0.5f, 2.0f, 2.0f,
                h_out.data(), v_out.data()) == LoopStateStatus::INVALID_ARGS);
    }

    // Acceleration on a contraction at EQUAL core evaluations. Mode 1 is the
    // real graph iteration: h_in = (1-a)*anchor + a*h for pass > 0, h = F(h_in).
    // Mode 3 runs the scalar row-wise reference with one element.
    auto run_mode1 = [](float c, float b, float a0, float g, int n) {
        float h = 0.0f;
        const float anchor = 0.0f;
        for (int p = 0; p < n; ++p) {
            const float a = pass_alpha(a0, g, p + 1);
            const float h_in = (p == 0) ? h : (1.0f - a) * anchor + a * h;
            h = c * h_in + b;
        }
        return h;
    };
    auto run_mode3 = [](float c, float b, float a0, float g, int n) {
        const float anchor[1] = { 0.0f };
        float h[1] = { 0.0f };
        float v[1] = { 0.0f };
        const float mu = accelerated_momentum(g);
        for (int p = 0; p < n; ++p) {
            const float a = pass_alpha(a0, g, p + 1);
            const float eval[1] = { c * h[0] + b };
            float h_out[1] = { 0.0f };
            float v_out[1] = { 0.0f };
            CHECK(accelerated_fixed_point_step(
                    anchor, h, v, eval, 1, a, mu, false, 1e-6f, 0.5f, 2.0f, 2.0f,
                    h_out, v_out) == LoopStateStatus::OK);
            h[0] = h_out[0];
            v[0] = v_out[0];
        }
        return h[0];
    };
    // c=0.9 (ill-conditioned contraction), fixed point 1.0.
    {
        const float star = 0.1f / (1.0f - 0.9f);
        const float e1 = std::fabs(run_mode1(0.9f, 0.1f, 0.5f, 0.9f, 8) - star);
        const float e3 = std::fabs(run_mode3(0.9f, 0.1f, 0.5f, 0.9f, 8) - star);
        CHECK_MSG(e3 < e1, "mode 3 must beat mode 1 on an ill-conditioned contraction at equal evals");
        CHECK(e3 < 0.5f * e1);
    }
    // c=0.5, fixed point 1.0, default-like alpha/gamma.
    {
        const float star = 0.5f / (1.0f - 0.5f);
        const float e1 = std::fabs(run_mode1(0.5f, 0.5f, 0.35f, 0.65f, 8) - star);
        const float e3 = std::fabs(run_mode3(0.5f, 0.5f, 0.35f, 0.65f, 8) - star);
        CHECK_MSG(e3 < e1, "mode 3 must beat mode 1 on a well-conditioned contraction");
    }
    // Determinism of the full accelerated run.
    CHECK(run_mode3(0.9f, 0.1f, 0.5f, 0.9f, 8) == run_mode3(0.9f, 0.1f, 0.5f, 0.9f, 8));
}

void test_adaptive_depth() {
    std::printf("[SECTION] decide_adaptive_depth\n");

    const int32_t easy = cyber_llama::loop::decide_adaptive_depth(0.2, 0.1, 0.9, 1, 5);
    const int32_t mid  = cyber_llama::loop::decide_adaptive_depth(1.8, 0.35, 0.25, 1, 5);
    const int32_t hard = cyber_llama::loop::decide_adaptive_depth(3.5, 0.85, 0.02, 1, 5);
    CHECK(easy == 1);
    CHECK(mid >= easy && mid <= hard);
    CHECK(hard == 5);

    // Differential sensitivity: raising entropy must not reduce depth.
    CHECK(cyber_llama::loop::decide_adaptive_depth(2.8, 0.2, 0.5, 1, 6) >
          cyber_llama::loop::decide_adaptive_depth(0.3, 0.2, 0.5, 1, 6));

    // NaN/Inf fail closed to clamped min_loops; out-of-range bounds clamp to [1, 8].
    CHECK(cyber_llama::loop::decide_adaptive_depth(std::numeric_limits<double>::quiet_NaN(), 0.5, 0.1, 2, 6) == 2);
    CHECK(cyber_llama::loop::decide_adaptive_depth(0.5, std::numeric_limits<double>::infinity(), 0.1, 0, 12) == 1);
    CHECK(cyber_llama::loop::decide_adaptive_depth(5.0, 1.0, 0.0, 0, 12) == 8);

    // Non-finite guards apply to every statistic (NaN / +-Inf), and fall back
    // to the clamped minimum loop bound deterministically.
    CHECK(cyber_llama::loop::decide_adaptive_depth(0.1, 0.1, std::numeric_limits<double>::quiet_NaN(), 2, 7) == 2);
    CHECK(cyber_llama::loop::decide_adaptive_depth(std::numeric_limits<double>::infinity(), 0.1, 0.9, 2, 7) == 2);
    CHECK(cyber_llama::loop::decide_adaptive_depth(-std::numeric_limits<double>::infinity(), 0.1, 0.9, 2, 7) == 2);
    CHECK(cyber_llama::loop::decide_adaptive_depth(0.1, -std::numeric_limits<double>::infinity(), 0.9, 2, 7) == 2);
    CHECK(cyber_llama::loop::decide_adaptive_depth(0.1, 0.1, -std::numeric_limits<double>::infinity(), 2, 7) == 2);

    // Deterministic routing: identical stats always produce the identical
    // depth, and the result always lies inside [min_loops, max_loops].
    const double entropy_grid[] = {0.0, 0.2, 0.8, 1.5, 3.0, 6.0};
    const double flatness_grid[] = {0.0, 0.1, 0.25, 0.5, 1.0};
    const double margin_grid[] = {0.0, 0.1, 0.45, 0.7, 1.0};
    for (double h : entropy_grid) {
        for (double f : flatness_grid) {
            for (double m : margin_grid) {
                const int32_t a = cyber_llama::loop::decide_adaptive_depth(h, f, m, 2, 6);
                const int32_t b = cyber_llama::loop::decide_adaptive_depth(h, f, m, 2, 6);
                CHECK(a == b);
                CHECK(a >= 2 && a <= 6);
            }
        }
    }

    // Equal bounds collapse to that bound regardless of statistics.
    CHECK(cyber_llama::loop::decide_adaptive_depth(5.0, 1.0, 0.0, 3, 3) == 3);
    CHECK(cyber_llama::loop::decide_adaptive_depth(0.0, 0.0, 1.0, 3, 3) == 3);

    // Differential sensitivity: higher flatness with low entropy/margin
    // escalates depth; lower margin at fixed entropy/flatness escalates depth.
    CHECK(cyber_llama::loop::decide_adaptive_depth(0.1, 0.9, 0.9, 1, 5) >
          cyber_llama::loop::decide_adaptive_depth(0.1, 0.1, 0.9, 1, 5));
    CHECK(cyber_llama::loop::decide_adaptive_depth(0.5, 0.1, 0.0, 1, 5) >
          cyber_llama::loop::decide_adaptive_depth(0.5, 0.1, 1.0, 1, 5));

    // Inverted bounds clamp consistently (max is raised to clamped min).
    CHECK(cyber_llama::loop::decide_adaptive_depth(5.0, 1.0, 0.0, 5, 2) == 5);
}

void test_sample_loop_contrast() {
    std::printf("[SECTION] sample_loop_contrast\n");

    const std::vector<float> deep    = { 4.2f, 3.8f, 1.5f, -0.5f, -std::numeric_limits<float>::infinity() };
    const std::vector<float> shallow = { 4.0f, 1.0f, 1.6f,  0.0f,  0.2f };
    std::vector<float> out(deep.size(), 0.0f);

    // Zero contrast_beta must be exact identity.
    double kl0 = -1.0, ent0 = -1.0;
    int32_t chg0 = -1;
    CHECK(cyber_llama::loop::sample_loop_contrast(
            deep.data(), shallow.data(), static_cast<int32_t>(deep.size()),
            0.0, 0.05, 0.25, out.data(), &kl0, &ent0, &chg0) == 0);
    CHECK(kl0 == 0.0 && chg0 == 0);
    CHECK(out[0] == deep[0] && out[1] == deep[1] && std::isinf(out[4]) && out[4] < 0.0f);

    // Positive contrast_beta lifts token 1 (deep > shallow) under strict KL budget.
    double kl1 = -1.0, ent1 = -1.0;
    int32_t chg1 = -1;
    const double kl_max = 0.20;
    CHECK(cyber_llama::loop::sample_loop_contrast(
            deep.data(), shallow.data(), static_cast<int32_t>(deep.size()),
            1.5, 0.05, kl_max, out.data(), &kl1, &ent1, &chg1) == 0);
    CHECK(std::isfinite(kl1) && kl1 >= 0.0 && kl1 <= kl_max + 1e-6);
    CHECK(std::isfinite(ent1) && ent1 >= 0.0);
    CHECK_MSG(out[1] > deep[1], "Token favored by deep pass must be lifted");
    CHECK_MSG(std::isinf(out[4]) && out[4] < 0.0f, "-inf masked logit must remain -inf");

    // Fail-closed invalid / NaN / +Inf checks.
    CHECK(cyber_llama::loop::sample_loop_contrast(
            nullptr, shallow.data(), 5, 0.5, 0.05, 0.2, out.data(), &kl1, &ent1, &chg1) < 0);
    CHECK(cyber_llama::loop::sample_loop_contrast(
            deep.data(), shallow.data(), 5, -0.1, 0.05, 0.2, out.data(), &kl1, &ent1, &chg1) < 0);
    CHECK(cyber_llama::loop::sample_loop_contrast(
            deep.data(), shallow.data(), 5, 0.5, 1.5, 0.2, out.data(), &kl1, &ent1, &chg1) < 0);
    std::vector<float> bad = deep;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(cyber_llama::loop::sample_loop_contrast(
            bad.data(), shallow.data(), 5, 0.5, 0.05, 0.2, out.data(), &kl1, &ent1, &chg1) < 0);
}

void test_dola_guarded_helper() {
    std::printf("[SECTION] dola_guarded_helper\n");

    const float inf = std::numeric_limits<float>::infinity();
    const float deep[4]    = { 4.0f, 3.0f, 1.0f, -inf };
    const float shallow[4] = { 2.0f, 1.0f, 1.0f, 0.0f };
    const float sentinel = 12345.0f;
    float out[4] = { sentinel, sentinel, sentinel, sentinel };
    double kl = -1.0, ent = -1.0;
    int32_t changed = -1;

    // Invalid args/config fail closed.
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            nullptr, shallow, 4, 0.5, 0.1, 0.35, out, &kl, &ent, &changed) == -1);
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 4, -0.1, 0.1, 0.35, out, &kl, &ent, &changed) == -1);
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 4, 0.5, 1.5, 0.35, out, &kl, &ent, &changed) == -1);
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 4, 0.5, 0.1, -0.2, out, &kl, &ent, &changed) == -1);

    // Missing shallow logits: typed unavailable, out untouched.
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, nullptr, 4, 0.5, 0.1, 0.35, out, &kl, &ent, &changed) == -2);
    CHECK(out[0] == sentinel && out[1] == sentinel);

    // beta == 0 must be exact identity and preserve -inf masks.
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 4, 0.0, 0.1, 0.35, out, &kl, &ent, &changed) == 0);
    CHECK(out[0] == deep[0] && out[1] == deep[1] && out[2] == deep[2]);
    CHECK(std::isinf(out[3]) && out[3] < 0.0f);
    CHECK(kl == 0.0 && changed == 0 && std::isfinite(ent) && ent >= 0.0);

    // Positive beta: finite, KL within cap, mask preserved, deterministic.
    float out2[4] = {};
    double kl2 = -1.0, ent2 = -1.0;
    int32_t changed2 = -1;
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 4, 1.0, 0.1, 0.35, out, &kl, &ent, &changed) == 0);
    CHECK(std::isfinite(kl) && kl >= 0.0 && kl <= 0.35 + 1e-5);
    CHECK(std::isfinite(ent) && ent >= 0.0);
    CHECK_MSG(out[1] > deep[1], "deep-favored token must be lifted under positive beta");
    CHECK(std::isinf(out[3]) && out[3] < 0.0f);
    CHECK(changed == 0 || changed == 1);
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 4, 1.0, 0.1, 0.35, out2, &kl2, &ent2, &changed2) == 0);
    CHECK(std::memcmp(out, out2, sizeof(out)) == 0 && kl == kl2 && changed == changed2);

    // kl_max == 0 must fall back to exact deep logits.
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 4, 1.0, 0.1, 0.0, out, &kl, &ent, &changed) == 0);
    CHECK(std::memcmp(out, deep, sizeof(deep)) == 0 && kl == 0.0 && changed == 0);

    // NaN/+Inf deep logits rejected by the engine.
    float bad[4] = { 4.0f, 3.0f, 1.0f, std::numeric_limits<float>::quiet_NaN() };
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            bad, shallow, 4, 1.0, 0.1, 0.35, out, &kl, &ent, &changed) == -3);
    float bad_inf[4] = { inf, 3.0f, 1.0f, 0.0f };
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            bad_inf, shallow, 4, 1.0, 0.1, 0.35, out, &kl, &ent, &changed) == -3);
}

void test_orthogonal_cvec_dense_builder() {
    std::printf("[SECTION] orthogonal_cvec_dense_builder\n");

    constexpr int32_t W = 8;
    constexpr int32_t il_start = 4;
    constexpr int32_t il_end = 8;
    constexpr double kMaxRatio = 0.15;
    const std::vector<float> base = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    double h_sq = 0.0;
    for (float v : base) h_sq += static_cast<double>(v) * v;
    const double h_norm = std::sqrt(h_sq);
    const double cap = kMaxRatio * h_norm;

    // Single-slice broadcast path (matches self-check: len == n_embd, layers 4..8).
    std::vector<float> spec_single(W);
    for (int32_t i = 0; i < W; ++i) {
        spec_single[i] = base[i] + 0.3f * std::sin(0.5f * static_cast<float>(i) + 1.0f);
    }
    std::vector<float> dense;
    double cos = -1.0, applied = -1.0;
    CHECK(cyber_llama::beyond_ar::orthogonal_cvec_build_dense(
            spec_single.data(), base.data(), spec_single.size(), W,
            il_start, il_end, kMaxRatio, dense, &cos, &applied) == 0);
    CHECK(dense.size() == static_cast<size_t>(il_end) * W);
    CHECK(applied > 0.0 && applied <= cap + 1e-4);
    CHECK(std::isfinite(cos) && cos <= 1e-6);

    // Layers 1..3 (offsets 0..2*W) must be zero; layers 4..8 must be nonzero
    // and identical for the broadcast path.
    for (int32_t il = 1; il < il_start; ++il) {
        for (int32_t i = 0; i < W; ++i) {
            CHECK(dense[static_cast<size_t>(il - 1) * W + i] == 0.0f);
        }
    }
    for (int32_t il = il_start; il <= il_end; ++il) {
        double n_sq = 0.0, dot = 0.0;
        for (int32_t i = 0; i < W; ++i) {
            const double v = dense[static_cast<size_t>(il - 1) * W + i];
            n_sq += v * v;
            dot += v * static_cast<double>(base[i]);
        }
        const double n = std::sqrt(n_sq);
        CHECK_MSG(n > 1e-4, "each steered layer must receive a nonzero cvec");
        CHECK(std::fabs(dot) / (std::max(n, 1e-12) * h_norm) <= 1e-6);
        for (int32_t i = 0; i < W; ++i) {
            CHECK(dense[static_cast<size_t>(il - 1) * W + i] ==
                  dense[static_cast<size_t>(il_start - 1) * W + i]);
        }
    }

    // One-slice-per-layer path: slice s maps to layer il_start + s and keeps a
    // differential magnitude across layers (no mis-indexing/zeroing).
    const int32_t n_slices = il_end - il_start + 1;
    std::vector<float> base_multi(static_cast<size_t>(n_slices) * W);
    std::vector<float> spec_multi(static_cast<size_t>(n_slices) * W);
    for (int32_t s = 0; s < n_slices; ++s) {
        for (int32_t i = 0; i < W; ++i) {
            const size_t idx = static_cast<size_t>(s) * W + i;
            base_multi[idx] = base[i];
            spec_multi[idx] = base[i] + static_cast<float>(0.1 * (s + 1)) *
                    std::sin(0.4f * static_cast<float>(i) + static_cast<float>(s));
        }
    }
    std::vector<float> dense_multi;
    double cos_m = -1.0, applied_m = -1.0;
    CHECK(cyber_llama::beyond_ar::orthogonal_cvec_build_dense(
            spec_multi.data(), base_multi.data(), spec_multi.size(), W,
            il_start, il_end, kMaxRatio, dense_multi, &cos_m, &applied_m) == 0);
    CHECK(dense_multi.size() == static_cast<size_t>(il_end) * W);
    CHECK(std::isfinite(cos_m) && cos_m <= 1e-6 && applied_m > 0.0 && applied_m <= cap + 1e-4);
    double layer_norm[5] = {};
    for (int32_t s = 0; s < n_slices; ++s) {
        double n_sq = 0.0;
        for (int32_t i = 0; i < W; ++i) {
            const double v = dense_multi[static_cast<size_t>(il_start + s - 1) * W + i];
            n_sq += v * v;
        }
        layer_norm[s] = std::sqrt(n_sq);
        CHECK_MSG(layer_norm[s] > 1e-4, "per-layer mapped slice must be nonzero");
    }
    CHECK_MSG(layer_norm[4] > layer_norm[0], "per-layer slices must not collapse to one slice");

    // Invalid slice count (2 slices for 5-layer range) fails closed.
    std::vector<float> two(static_cast<size_t>(2) * W, 0.5f);
    std::vector<float> dense_bad;
    CHECK(cyber_llama::beyond_ar::orthogonal_cvec_build_dense(
            two.data(), base_multi.data(), two.size(), W,
            il_start, il_end, kMaxRatio, dense_bad, &cos, &applied) == -2);

    // Degenerate specialist == base_hidden (fully orthogonalized away) -> -4.
    CHECK(cyber_llama::beyond_ar::orthogonal_cvec_build_dense(
            base.data(), base.data(), base.size(), W,
            il_start, il_end, kMaxRatio, dense_bad, &cos, &applied) == -4);

    // Zero baseline -> -4; NaN input -> -2.
    std::vector<float> zero(W, 0.0f);
    CHECK(cyber_llama::beyond_ar::orthogonal_cvec_build_dense(
            spec_single.data(), zero.data(), W, W,
            il_start, il_end, kMaxRatio, dense_bad, &cos, &applied) == -4);
    std::vector<float> nan_spec = spec_single;
    nan_spec[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(cyber_llama::beyond_ar::orthogonal_cvec_build_dense(
            nan_spec.data(), base.data(), W, W,
            il_start, il_end, kMaxRatio, dense_bad, &cos, &applied) == -2);
}

void test_orthogonal_cvec_live_differential() {
    std::printf("[SECTION] orthogonal_cvec_live_differential\n");

    const char * flag = std::getenv("CYBER_LLAMA_TEST_LIVE_CVEC");
    if (!flag || std::strcmp(flag, "1") != 0) {
        std::printf("  [SKIP] set CYBER_LLAMA_TEST_LIVE_CVEC=1 to run live model cvec test\n");
        return;
    }

    std::string model_path;
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_MODEL")) {
        if (*env != '\0') model_path = env;
    }
    if (model_path.empty()) {
        model_path = "/home/mike/.lmstudio/models/lmstudio-community/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";
    }
    {
        std::ifstream f(model_path, std::ios::binary);
        if (!f.good()) {
            std::printf("  [SKIP] model not found at %s\n", model_path.c_str());
            return;
        }
    }

    int32_t ngl = 99;
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_NGL")) {
        ngl = std::atoi(env);
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    CHECK(model != nullptr);
    if (!model) {
        llama_backend_free();
        return;
    }

    const int32_t n_embd = llama_model_n_embd(model);
    const int32_t n_layer = llama_model_n_layer(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    CHECK(n_embd > 0);
    CHECK(n_layer > 8);
    if (n_embd <= 0 || n_layer <= 8) {
        llama_model_free(model);
        llama_backend_free();
        return;
    }

    std::vector<llama_token> toks;
    llama_token bos = llama_vocab_bos(vocab);
    if (bos < 0) bos = 1;
    toks.push_back(bos);
    for (int i = 0; i < 16; ++i) toks.push_back(30 + i);
    for (int i = 11; i <= 26; ++i) toks.push_back(i);

    auto make_ctx = [&]() -> llama_context * {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_batch = 128;
        cp.n_ubatch = 128;
        cp.n_seq_max = 2;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.embeddings = true;
        cp.offload_kqv = true;
        cp.op_offload = true;
        llama_context * c = llama_init_from_model(model, cp);
        if (c) llama_set_embeddings(c, true);
        return c;
    };
    auto decode = [&](llama_context * ctx) -> int32_t {
        const int32_t n = static_cast<int32_t>(toks.size());
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int32_t i = 0; i < n; ++i) {
            b.token[i] = toks[static_cast<size_t>(i)];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (i == n - 1) ? 1 : 0;
        }
        const int32_t rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc;
    };
    auto last_embd = [&](llama_context * ctx, std::vector<float> & h) -> bool {
        const float * e = llama_get_embeddings_ith(ctx, static_cast<int32_t>(toks.size()) - 1);
        if (!e) e = llama_get_embeddings(ctx);
        if (!e) return false;
        h.assign(e, e + n_embd);
        return true;
    };

    std::vector<float> h0;
    {
        llama_context * c0 = make_ctx();
        CHECK(c0 != nullptr);
        if (!c0) { llama_model_free(model); llama_backend_free(); return; }
        CHECK(decode(c0) == 0);
        CHECK(last_embd(c0, h0));
        llama_free(c0);
    }
    CHECK(h0.size() == static_cast<size_t>(n_embd));

    constexpr int32_t il_start = 4;
    constexpr int32_t il_end = 8;
    constexpr double kMaxRatio = 0.15;
    const int32_t n_slices = il_end - il_start + 1;
    double h_sq = 0.0;
    for (float v : h0) h_sq += static_cast<double>(v) * v;
    const double h_norm = std::sqrt(h_sq);

    // Exact self-check layout: single slice (len == n_embd) broadcast to [4,8].
    {
        std::vector<float> spec(static_cast<size_t>(n_embd));
        for (int32_t i = 0; i < n_embd; ++i) {
            spec[static_cast<size_t>(i)] = h0[static_cast<size_t>(i)] +
                    0.3f * std::sin(0.1f * static_cast<float>(i));
        }
        llama_context * c = make_ctx();
        CHECK(c != nullptr);
        if (c) {
            double cos = -1.0, applied = -1.0;
            CHECK(cyber_llama_apply_orthogonal_cvec(
                    c, spec.data(), h0.data(), static_cast<size_t>(n_embd),
                    n_embd, il_start, il_end, kMaxRatio, &cos, &applied) == 0);
            CHECK(std::isfinite(cos) && cos <= 1e-6);
            CHECK(std::isfinite(applied) && applied > 0.0 &&
                  applied <= kMaxRatio * h_norm + 1e-4);
            CHECK(decode(c) == 0);
            std::vector<float> hs;
            CHECK(last_embd(c, hs));
            double shift = 0.0;
            for (int32_t i = 0; i < n_embd && hs.size() == h0.size(); ++i) {
                const double d = static_cast<double>(hs[static_cast<size_t>(i)]) - h0[static_cast<size_t>(i)];
                shift += d * d;
            }
            shift = std::sqrt(shift);
            CHECK_MSG(shift > 1e-3, "single-slice orthogonal cvec must shift hidden state (self-check path)");
            CHECK(cyber_llama_apply_orthogonal_cvec(
                    c, nullptr, nullptr, 0, n_embd, il_start, il_end, 0.0, nullptr, nullptr) == 0);
            // Degenerate specialist == base must fail closed with -4.
            double cos_bad = -1.0, applied_bad = -1.0;
            CHECK(cyber_llama_apply_orthogonal_cvec(
                    c, h0.data(), h0.data(), static_cast<size_t>(n_embd),
                    n_embd, il_start, il_end, kMaxRatio, &cos_bad, &applied_bad) == -4);
            llama_free(c);
        }
    }

    // One slice per layer over [4,8] (tier_a live bench layout).
    {
        std::vector<float> base(static_cast<size_t>(n_slices) * n_embd);
        std::vector<float> spec(static_cast<size_t>(n_slices) * n_embd);
        for (int32_t l = 0; l < n_slices; ++l) {
            for (int32_t i = 0; i < n_embd; ++i) {
                const size_t idx = static_cast<size_t>(l) * n_embd + i;
                base[idx] = h0[static_cast<size_t>(i)];
                spec[idx] = h0[static_cast<size_t>(i)] +
                        0.3f * std::sin(0.17f * static_cast<float>(idx) + 0.31f * static_cast<float>(l));
            }
        }
        llama_context * c = make_ctx();
        CHECK(c != nullptr);
        if (c) {
            double cos = -1.0, applied = -1.0;
            CHECK(cyber_llama_apply_orthogonal_cvec(
                    c, spec.data(), base.data(), spec.size(),
                    n_embd, il_start, il_end, kMaxRatio, &cos, &applied) == 0);
            CHECK(std::isfinite(cos) && cos <= 1e-6);
            CHECK(std::isfinite(applied) && applied > 0.0 &&
                  applied <= kMaxRatio * h_norm + 1e-4);
            CHECK(decode(c) == 0);
            std::vector<float> hs;
            CHECK(last_embd(c, hs));
            double shift = 0.0;
            for (int32_t i = 0; i < n_embd && hs.size() == h0.size(); ++i) {
                const double d = static_cast<double>(hs[static_cast<size_t>(i)]) - h0[static_cast<size_t>(i)];
                shift += d * d;
            }
            shift = std::sqrt(shift);
            CHECK_MSG(shift > 1e-3, "multi-slice orthogonal cvec must shift hidden state");
            CHECK(cyber_llama_apply_orthogonal_cvec(
                    c, nullptr, nullptr, 0, n_embd, il_start, il_end, 0.0, nullptr, nullptr) == 0);
            llama_free(c);
        }
    }

    llama_model_free(model);
    llama_backend_free();
}

void test_vram_cap_scaling() {
    std::printf("[SECTION] compute_parallel_cap scaling\n");

    cyber_llama::sched::SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.kv_bytes_per_token    = 512ULL;
    const cyber_llama::sched::VulkanContinuousScheduler sched(cfg);

    const uint64_t weights = 1280ULL * 1024ULL * 1024ULL;
    const uint32_t ctx_len = 8192u;
    CHECK(sched.compute_parallel_cap(weights, 7ULL * 1024ULL * 1024ULL * 1024ULL, ctx_len) == 8u);
    CHECK(sched.compute_parallel_cap(weights, 1024ULL * 1024ULL * 1024ULL, ctx_len) == 0u);
    CHECK(sched.compute_parallel_cap(weights, 0ULL, ctx_len) == 0u);
    CHECK(sched.compute_parallel_cap(weights, 7ULL * 1024ULL * 1024ULL * 1024ULL, 0u) == 0u);
}

void test_abi_v7_c_surface(const std::string & explicit_lib_path) {
    std::printf("[SECTION] C ABI v7 (dlopen)\n");

    const std::string lib_path = explicit_lib_path.empty()
        ? std::string("build/bin/libllama.so")
        : explicit_lib_path;

    void * handle = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        if (!explicit_lib_path.empty()) {
            CHECK_MSG(false, std::string("dlopen failed for ") + lib_path + ": " + dlerror());
        } else {
            std::printf("  [SKIP] %s not found; pass --lib <path> once ABI v7 is built.\n", lib_path.c_str());
        }
        return;
    }

    using AbiFn = int32_t (*)(void);
    auto abi_fn = reinterpret_cast<AbiFn>(dlsym(handle, "cyber_llama_ext_abi_version"));
    // The v7 loop surface is additive: later ABI versions (v8 MPS-KV, ...) keep
    // every v7 symbol and contract, so require >= 7 rather than an exact pin.
    CHECK_MSG(abi_fn != nullptr && abi_fn() >= 7, "cyber_llama_ext_abi_version() must be >= 7");

    // Typed loop-config ABI surface: null context fails closed with -1; the
    // validation codes (-2..-6) match LoopConfigError in looped_transformer.hpp.
    using SetLoopFn = int32_t (*)(struct llama_context *, int32_t, int32_t, int32_t, int32_t, float, float, int32_t, int32_t);
    using GetLoopFn = int32_t (*)(struct llama_context *, int32_t *, int32_t *, int32_t *, int32_t *, int32_t *, uint64_t *);
    auto set_loop_fn = reinterpret_cast<SetLoopFn>(dlsym(handle, "cyber_llama_set_loop_config"));
    auto get_loop_fn = reinterpret_cast<GetLoopFn>(dlsym(handle, "cyber_llama_get_loop_telemetry"));
    CHECK(set_loop_fn != nullptr);
    CHECK(get_loop_fn != nullptr);
    if (set_loop_fn) {
        CHECK(set_loop_fn(nullptr, 0, 1, -1, -1, 0.35f, 0.65f, 1, 1) == -1);
    }
    if (get_loop_fn) {
        CHECK(get_loop_fn(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == -1);
    }

    using SleepFn = int32_t (*)(int32_t, int32_t, int32_t, int32_t *, int32_t *, char *, size_t);
    auto sleep_fn = reinterpret_cast<SleepFn>(dlsym(handle, "cyber_llama_check_sleep_window"));
    CHECK(sleep_fn != nullptr);
    if (sleep_fn) {
        ScopedEnv env_hr("CYBER_LLAMA_TEST_HOUR");
        ScopedEnv env_allow("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
        ScopedEnv env_dev("CYBER_LLAMA_DEV_MODE");
        ScopedEnv env_dev_file("CYBER_LLAMA_DEV_MODE_FILE");
        env_allow.set(nullptr);
        env_dev.set(nullptr);
        const char * dev_file = "/tmp/opencode/cyber_llama_dev_mode_test";
        std::remove(dev_file);
        env_dev_file.set(dev_file);

        int32_t hr = -1, in_win = 0;
        char reason[128] = {};

        // Midnight-wrap quiet hours [21, 9).
        env_hr.set("21");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        CHECK(hr == 21 && in_win == 1 && std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);

        env_hr.set("3");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        CHECK(hr == 3 && in_win == 1);

        // Quiet-hours development toggle: explicit env on/off switch.
        env_dev.set("1");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 3 && in_win == 1 && std::strcmp(reason, "OK:dev-mode") == 0);
        env_dev.set("off");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        CHECK(hr == 3 && in_win == 1 && std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);
        env_dev.set(nullptr);

        // Quiet-hours development toggle: on-disk ON/OFF switch (and env=0 overrides file).
        {
            std::ofstream f(dev_file, std::ios::trunc);
            f << "ON 2026-01-01T00:00:00Z test-model-dev\n";
        }
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 3 && in_win == 1 && std::strcmp(reason, "OK:dev-mode") == 0);
        env_dev.set("0");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        env_dev.set(nullptr);
        {
            std::ofstream f(dev_file, std::ios::trunc);
            f << "OFF 2026-01-01T00:05:00Z operator-off\n";
        }
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        std::remove(dev_file);
        env_dev_file.set(nullptr);

        // Explicit force override and env override.
        CHECK(sleep_fn(-1, -1, 1, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 3 && in_win == 1 && std::strcmp(reason, "OK:sleep-window-override") == 0);
        env_allow.set("1");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 3 && in_win == 1 && std::strcmp(reason, "OK:sleep-window-override") == 0);
        env_allow.set(nullptr);

        // Daytime hours permitted without override.
        env_hr.set("9");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 9 && in_win == 0 && std::strcmp(reason, "OK") == 0);

        env_hr.set("20");
        CHECK(sleep_fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
        CHECK(hr == 20 && in_win == 0 && std::strcmp(reason, "OK") == 0);

        // Non-wrapping interval [2, 6) and disabled interval start == end.
        env_hr.set("4");
        CHECK(sleep_fn(2, 6, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
        CHECK(sleep_fn(4, 4, 0, &hr, &in_win, reason, sizeof(reason)) == 0 && in_win == 0);

        // Invalid explicit hours fail closed.
        CHECK(sleep_fn(24, 9, 0, &hr, &in_win, reason, sizeof(reason)) < 0);
        CHECK(sleep_fn(21, 25, 0, &hr, &in_win, reason, sizeof(reason)) < 0);
    }

    dlclose(handle);
}

} // namespace

void test_dola_shallow_tap_contract() {
    std::printf("[SECTION] dola_shallow_tap_contract\n");

    // Internal C++ seam (not frozen ABI): fail closed on null context.
    CHECK(llama_cyber_internal::dola_shallow_configure(nullptr, 1, 1) == -1);
    CHECK(llama_cyber_internal::dola_shallow_status(nullptr) == -1);
    CHECK(llama_cyber_internal::dola_shallow_logits_ith(nullptr, 0) == nullptr);

    // Empty/invalid logits layouts for the guarded contrast helper remain
    // fail-closed and beta=0 is bit-identical.
    const float deep[3]    = { 2.0f, 1.0f, -std::numeric_limits<float>::infinity() };
    const float shallow[3] = { 0.5f, 1.5f, 0.0f };
    float out[3] = { 7.0f, 7.0f, 7.0f };
    double kl = -1.0, ent = -1.0;
    int32_t changed = -1;
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 0, 0.5, 0.1, 0.35, out, &kl, &ent, &changed) == -1);
    CHECK(out[0] == 7.0f);
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, shallow, 3, 0.0, 0.1, 0.35, out, &kl, &ent, &changed) == 0);
    CHECK(std::memcmp(out, deep, sizeof(deep)) == 0);
    CHECK(kl == 0.0 && changed == 0);

    // Non-finite shallow logits must fail closed (deep logits untouched).
    float bad_shallow[3] = { 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.0f };
    float sentinel[3] = { 9.0f, 9.0f, 9.0f };
    CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
            deep, bad_shallow, 3, 0.5, 0.1, 0.35, sentinel, &kl, &ent, &changed) != 0);
    CHECK(sentinel[0] == 9.0f && sentinel[1] == 9.0f && sentinel[2] == 9.0f);
}

static uint64_t test_fnv1a(const void * data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

void test_dola_shallow_tap_live() {
    std::printf("[SECTION] dola_shallow_tap_live\n");

    const char * flag = std::getenv("CYBER_LLAMA_TEST_LIVE_DOLA");
    if (!flag || std::strcmp(flag, "1") != 0) {
        std::printf("  [SKIP] set CYBER_LLAMA_TEST_LIVE_DOLA=1 to run live shallow tap test\n");
        return;
    }

    std::string model_path;
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_MODEL")) {
        if (*env != '\0') model_path = env;
    }
    if (model_path.empty()) {
        model_path = "/home/mike/.lmstudio/models/lmstudio-community/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";
    }
    {
        std::ifstream f(model_path, std::ios::binary);
        if (!f.good()) {
            std::printf("  [SKIP] model not found at %s\n", model_path.c_str());
            return;
        }
    }

    int32_t ngl = 99;
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_NGL")) {
        ngl = std::atoi(env);
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    CHECK(model != nullptr);
    if (!model) {
        llama_backend_free();
        return;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    CHECK(n_vocab > 0);

    std::vector<llama_token> toks;
    llama_token bos = llama_vocab_bos(vocab);
    if (bos < 0) bos = 1;
    toks.push_back(bos);
    for (int i = 0; i < 15; ++i) toks.push_back(30 + i);

    auto make_ctx = [&]() -> llama_context * {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_batch = 64;
        cp.n_ubatch = 64;
        cp.n_seq_max = 2;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.offload_kqv = true;
        cp.op_offload = true;
        return llama_init_from_model(model, cp);
    };
    auto decode_tokens = [&](llama_context * ctx, const std::vector<llama_token> & t, int32_t pos_start) -> int32_t {
        const int32_t n = static_cast<int32_t>(t.size());
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int32_t i = 0; i < n; ++i) {
            b.token[i] = t[static_cast<size_t>(i)];
            b.pos[i] = pos_start + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (i == n - 1) ? 1 : 0;
        }
        const int32_t rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc;
    };
    auto read_logits = [&](llama_context * ctx, int32_t idx, std::vector<float> & out) -> bool {
        const float * p = llama_get_logits_ith(ctx, idx);
        if (!p) return false;
        out.assign(p, p + n_vocab);
        return true;
    };
    auto state_hash = [&](llama_context * ctx) -> uint64_t {
        const size_t sz = llama_state_seq_get_size(ctx, 0);
        if (sz == 0) return 0;
        std::vector<uint8_t> buf(sz, 0);
        const size_t got = llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0);
        if (got != sz) return 0;
        return test_fnv1a(buf.data(), buf.size());
    };
    auto hash_floats = [&](const std::vector<float> & v) -> uint64_t {
        return v.empty() ? 0 : test_fnv1a(v.data(), v.size() * sizeof(float));
    };
    auto all_valid_logits = [&](const std::vector<float> & v) -> bool {
        for (float x : v) {
            if (std::isnan(x) || (std::isinf(x) && x > 0.0f)) return false;
        }
        return true;
    };

    {
        ScopedEnv env_mode("CYBER_LLAMA_LOOP_MODE");
        ScopedEnv env_passes("CYBER_LLAMA_LOOP_PASSES");
        env_mode.set("1");
        env_passes.set("2");

        // Capture-off baseline vs capture-on parity (deep logits + full seq
        // state hash), shallow logits layout, no KV/recurrent corruption.
        llama_context * c_base = make_ctx();
        llama_context * c_dola = make_ctx();
        CHECK(c_base != nullptr && c_dola != nullptr);
        if (c_base && c_dola) {
            // Fail-closed config validation on a live looped context.
            CHECK(llama_cyber_internal::dola_shallow_configure(c_dola, 1, 0) == -3);
            CHECK(llama_cyber_internal::dola_shallow_configure(c_dola, 1, 2) == -3);
            CHECK(llama_cyber_internal::dola_shallow_configure(c_dola, 1, 1) == 0);
            CHECK(llama_cyber_internal::dola_shallow_logits_ith(c_dola, 0) == nullptr); // before decode
            CHECK(decode_tokens(c_base, toks, 0) == 0);
            CHECK(decode_tokens(c_dola, toks, 0) == 0);

            std::vector<float> deep_base, deep_dola, shallow, next_base, next_dola;
            CHECK(read_logits(c_base, static_cast<int32_t>(toks.size()) - 1, deep_base));
            CHECK(read_logits(c_dola, static_cast<int32_t>(toks.size()) - 1, deep_dola));
            CHECK(deep_base.size() == static_cast<size_t>(n_vocab));
            CHECK(deep_dola.size() == static_cast<size_t>(n_vocab));
            CHECK_MSG(hash_floats(deep_base) == hash_floats(deep_dola),
                    "deep logits must be bit-identical with capture on/off (P=1 parity)");
            CHECK_MSG(state_hash(c_base) == state_hash(c_dola),
                    "KV/recurrent state must be unchanged by shallow capture");

            CHECK(llama_cyber_internal::dola_shallow_status(c_dola) == 0);
            const float * sp = llama_cyber_internal::dola_shallow_logits_ith(
                    c_dola, static_cast<int32_t>(toks.size()) - 1);
            CHECK_MSG(sp != nullptr, "shallow logits must materialize for looped LFM2");
            if (sp) {
                shallow.assign(sp, sp + n_vocab);
                CHECK(all_valid_logits(shallow));
                CHECK(shallow.data() != deep_dola.data());
                double max_diff = 0.0;
                for (int32_t i = 0; i < n_vocab; ++i) {
                    max_diff = std::max(max_diff, std::fabs(double(shallow[i]) - deep_dola[i]));
                }
                CHECK_MSG(max_diff > 1e-6, "shallow logits must be a real shallow-pass distribution");

                // Guarded contrast (KL cap, finite guards, feasibility mask).
                std::vector<float> cont(n_vocab, 0.0f);
                double kl = -1.0, ent = -1.0;
                int32_t changed = -1;
                CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
                        deep_dola.data(), shallow.data(), n_vocab,
                        1.0, 0.1, 0.35, cont.data(), &kl, &ent, &changed) == 0);
                CHECK(std::isfinite(kl) && kl >= 0.0 && kl <= 0.35 + 1e-5);
                CHECK(std::isfinite(ent) && ent >= 0.0);
                CHECK(all_valid_logits(cont));

                // beta=0 identity on live logits.
                std::vector<float> id(n_vocab, 0.0f);
                double kl0 = -1.0, ent0 = -1.0;
                int32_t changed0 = -1;
                CHECK(cyber_llama::beyond_ar::apply_loop_contrast_guarded(
                        deep_dola.data(), shallow.data(), n_vocab,
                        0.0, 0.1, 0.35, id.data(), &kl0, &ent0, &changed0) == 0);
                CHECK(std::memcmp(id.data(), deep_dola.data(), id.size() * sizeof(float)) == 0);
                CHECK(kl0 == 0.0 && changed0 == 0);
            }

            // Second decode step: deep logits + state hash parity persists.
            llama_token next = 0;
            for (int32_t i = 1; i < n_vocab; ++i) {
                if (deep_base[static_cast<size_t>(i)] > deep_base[static_cast<size_t>(next)]) next = i;
            }
            std::vector<llama_token> step2 = { next };
            CHECK(decode_tokens(c_base, step2, static_cast<int32_t>(toks.size())) == 0);
            CHECK(decode_tokens(c_dola, step2, static_cast<int32_t>(toks.size())) == 0);
            CHECK(read_logits(c_base, 0, next_base));
            CHECK(read_logits(c_dola, 0, next_dola));
            CHECK_MSG(hash_floats(next_base) == hash_floats(next_dola),
                    "second decode deep logits must remain bit-identical");
            CHECK_MSG(state_hash(c_base) == state_hash(c_dola),
                    "second decode KV/recurrent state must remain unchanged");
            CHECK(llama_cyber_internal::dola_shallow_logits_ith(c_dola, 0) != nullptr);

            // Disabling capture restores default fail-closed unavailability.
            CHECK(llama_cyber_internal::dola_shallow_configure(c_dola, 0, 1) == 0);
            CHECK(llama_cyber_internal::dola_shallow_logits_ith(c_dola, 0) == nullptr);
            CHECK(llama_cyber_internal::dola_shallow_status(c_dola) == -1);
        }
        llama_free(c_base);
        llama_free(c_dola);

        // P=1 (n_loops=1): capture request must fail closed (-2) and deep
        // logits/state remain identical to baseline.
        env_passes.set("1");
        llama_context * c_p1_base = make_ctx();
        llama_context * c_p1_cap  = make_ctx();
        CHECK(c_p1_base != nullptr && c_p1_cap != nullptr);
        if (c_p1_base && c_p1_cap) {
            CHECK(llama_cyber_internal::dola_shallow_configure(c_p1_cap, 1, 1) == -2);
            CHECK(decode_tokens(c_p1_base, toks, 0) == 0);
            CHECK(decode_tokens(c_p1_cap, toks, 0) == 0);
            std::vector<float> l_base, l_cap;
            CHECK(read_logits(c_p1_base, static_cast<int32_t>(toks.size()) - 1, l_base));
            CHECK(read_logits(c_p1_cap, static_cast<int32_t>(toks.size()) - 1, l_cap));
            CHECK(hash_floats(l_base) == hash_floats(l_cap));
            CHECK(state_hash(c_p1_base) == state_hash(c_p1_cap));
            CHECK(llama_cyber_internal::dola_shallow_logits_ith(c_p1_cap, 0) == nullptr);
        }
        llama_free(c_p1_base);
        llama_free(c_p1_cap);
    }

    llama_model_free(model);
    llama_backend_free();
}

void test_loop_output_contract() {
    std::printf("[SECTION] loop output contract: committing eval + baseline limit\n");
    using cyber_llama::loop::core_evaluations_per_step;
    using cyber_llama::loop::loop_norm_match_applies;
    using cyber_llama::loop::loop_output_stage;
    using cyber_llama::loop::loop_should_commit_state;

    // The returned hidden state is the one and only committing evaluation of
    // the final pass, so state and output cannot disagree.
    for (int mode = 1; mode <= 4; ++mode) {
        const int32_t stages = core_evaluations_per_step(mode);
        CHECK(loop_output_stage(mode) >= 0 && loop_output_stage(mode) < stages);
        for (int n = 1; n <= 8; ++n) {
            CHECK(loop_should_commit_state(mode, n, n - 1, loop_output_stage(mode)));
        }
    }
    CHECK(loop_output_stage(0) == 0);
    CHECK(loop_output_stage(1) == 0);
    CHECK(loop_output_stage(2) == 1);
    CHECK(loop_output_stage(3) == 0);
    CHECK(loop_output_stage(4) == 3);
    CHECK(loop_output_stage(99) == 0); // fail closed

    // Norm match never rescales pass 0 (the baseline evaluation).
    CHECK(!loop_norm_match_applies(0));
    CHECK(!loop_norm_match_applies(-3));
    CHECK(loop_norm_match_applies(1));
    CHECK(loop_norm_match_applies(5));

    // Scalar pass simulation for F(h) = a*h + b with anchor A. The committing
    // evaluation of pass 0 converges to F(A), the baseline core output, as the
    // step alpha -> 0.
    const float a = 0.8f;
    const float b = 0.4f;
    const float A = 1.0f;
    const float F_A = a * A + b;
    for (float s : { 0.5f, 0.1f, 0.01f }) {
        // mode 2: h_mid = (1 - s/2) h + (s/2) F(h); output = F(h_mid).
        const float f1   = a * A + b;
        const float hmid = (1.0f - 0.5f * s) * A + 0.5f * s * f1;
        const float out2 = a * hmid + b;
        CHECK(std::fabs(out2 - F_A) <= a * 0.5f * s * std::fabs(f1 - A) + 1e-6f);

        // mode 4: RK4 stages from h; output = F(h4).
        const float k1 = f1 - A;
        const float h2 = A + 0.5f * s * k1;
        const float k2 = (a * h2 + b) - h2;
        const float h3 = A + 0.5f * s * k2;
        const float k3 = (a * h3 + b) - h3;
        const float h4 = A + s * k3;
        const float out4 = a * h4 + b;
        CHECK(std::fabs(out4 - F_A) <= a * s * std::fabs(k3) + 1e-6f);
    }

    // A fixed point h* = F(h*) is preserved exactly by the committing eval.
    const float hstar = 2.0f; // F(h) = 0.5 h + 1, h* = 2
    {
        const float s = 1.0f;
        const float f1 = 0.5f * hstar + 1.0f;
        const float hmid = (1.0f - 0.5f * s) * hstar + 0.5f * s * f1;
        CHECK((0.5f * hmid + 1.0f) == hstar);
        const float k1 = f1 - hstar;
        const float h2 = hstar + 0.5f * s * k1;
        const float k2 = (0.5f * h2 + 1.0f) - h2;
        const float h3 = hstar + 0.5f * s * k2;
        const float k3 = (0.5f * h3 + 1.0f) - h3;
        const float h4 = hstar + s * k3;
        CHECK((0.5f * h4 + 1.0f) == hstar);
    }

    // Cut-wire: the post-update iterate (the pre-fix returned value) stays near
    // the anchor at small alpha and does NOT have the baseline limit. If the
    // graph ever returns the iterate again, the live near-zero rows regress to
    // ~9 nats (R413 receipt).
    {
        const float s = 0.01f;
        const float f1 = a * A + b;
        const float hmid = (1.0f - 0.5f * s) * A + 0.5f * s * f1;
        const float f2 = a * hmid + b;
        const float iterate = A + s * (f2 - hmid);
        CHECK(std::fabs(iterate - A) < 0.01f);
        CHECK(std::fabs(iterate - F_A) > 0.1f);
    }
}

void test_loop_output_selection_v3() {
    std::printf("[SECTION] v3 output selection: ensemble mean + energy fallback\n");
    using cyber_llama::loop::loop_energy_fallback_gate;
    using cyber_llama::loop::loop_row_energy;

    // Row energy is the double-precision mean of squares.
    CHECK(loop_row_energy(nullptr, 4) == 0.0f);
    CHECK(loop_row_energy(nullptr, 0) == 0.0f);
    const float x1[] = { 1.0f, 2.0f, 2.0f };
    CHECK(std::fabs(loop_row_energy(x1, 3) - 3.0f) < 1e-6f);
    const float x0[] = { 0.0f, 0.0f };
    CHECK(loop_row_energy(x0, 2) == 0.0f);
    const float xnan[] = { 1.0f, std::numeric_limits<float>::quiet_NaN() };
    CHECK(loop_row_energy(xnan, 2) == 0.0f); // fail closed, never NaN

    // Fallback gate: strict improvement only, non-finite keeps the reference.
    CHECK(loop_energy_fallback_gate(1.0f, 0.5f) == 1.0f);
    CHECK(loop_energy_fallback_gate(1.0f, 1.0f) == 0.0f);
    CHECK(loop_energy_fallback_gate(1.0f, 2.0f) == 0.0f);
    CHECK(loop_energy_fallback_gate(0.0f, -1.0f) == 0.0f); // energies are >= 0
    CHECK(loop_energy_fallback_gate(std::numeric_limits<float>::quiet_NaN(), 0.5f) == 0.0f);
    CHECK(loop_energy_fallback_gate(1.0f, std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(loop_energy_fallback_gate(std::numeric_limits<float>::infinity(), 1.0f) == 1.0f);
    CHECK(loop_energy_fallback_gate(1.0f, std::numeric_limits<float>::infinity()) == 0.0f);

    // Ensemble mean scalar reference: the mean of n equal evaluations is the
    // evaluation itself (fixed-point preservation), and the mean of
    // [F(A), F(A)] stays at the baseline for alpha -> 0.
    for (int n = 1; n <= 8; ++n) {
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            acc += 2.0f;
        }
        CHECK(std::fabs(acc / static_cast<float>(n) - 2.0f) < 1e-6f);
    }
}

int main(int argc, char ** argv) {
    std::string lib_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib_path = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--lib <path/to/libllama.so>]\n", argv[0]);
            return 0;
        }
    }

    test_core_bounds();
    test_loop_config_validation();
    test_norm_match_control();
    test_pass_alpha();
    test_heun_rk2_midpoint();
    test_rk4_residual();
    test_accelerated_fixed_point();
    test_loop_output_contract();
    test_loop_output_selection_v3();
    test_adaptive_depth();
    test_sample_loop_contrast();
    test_dola_guarded_helper();
    test_orthogonal_cvec_dense_builder();
    test_orthogonal_cvec_live_differential();
    test_dola_shallow_tap_contract();
    test_dola_shallow_tap_live();
    test_vram_cap_scaling();
    test_abi_v7_c_surface(lib_path);

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
