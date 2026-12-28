// Standalone C++17 unit test for cyber_llama::autotune (R110 clean-room
// online autotuner prototype). Zero external test framework dependencies.
//
// IMPORTANT: every telemetry value in this test comes from a clearly synthetic
// scripted response surface. This is NOT a live benchmark, hardware measurement
// or claim about model/runtime performance. It only exercises deterministic
// policy behavior (convergence, safety filtering, hysteresis, receipts).

#include "cyber_llama/autotuner.hpp"

#include <algorithm>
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

using namespace cyber_llama::autotune;

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// Clearly synthetic fixture: deterministic response surface over parameters.
Telemetry synthetic_telemetry(const TunerParams & p) {
    const double parallel = static_cast<double>(p.max_parallel);
    const double threads = static_cast<double>(p.threads);
    const double ctx = static_cast<double>(p.context_tokens);
    const double loops = static_cast<double>(p.loop_passes);
    const double hop = static_cast<double>(p.hop_budget);
    const double codec_bonus = (p.kv_codec == KvCodec::MpsLowRank) ? 4.0 : 0.0;
    const double tps = 100.0 + 30.0 * std::sqrt(parallel) +
                       1.5 * std::min(threads, 16.0) -
                       0.002 * ctx -
                       8.0 * std::max(0.0, loops - 2.0) -
                       2.0 * hop + codec_bonus +
                       2.0 * static_cast<double>(p.ccx_hint);
    double p95 = 60.0 + 0.014 * ctx + 12.0 * parallel + 18.0 * loops +
                 10.0 * hop - 0.8 * std::min(threads, 24.0) +
                 ((p.kv_codec == KvCodec::MpsLowRank) ? 2.0 : 0.0);
    if (p95 < 20.0) p95 = 20.0;

    Telemetry t;
    t.present = true;
    t.sample_count = 8;
    t.latency_p50_ms = p95 * 0.6;
    t.latency_p95_ms = p95;
    t.tokens_per_sec = std::max(1.0, tps);
    t.vram_headroom_bytes = 2ULL * kGiB;
    t.ram_headroom_bytes = 2ULL * kGiB;
    t.kv_ratio = 0.25 + 0.00001 * ctx + 0.02 * parallel;
    t.loop_depth = p.loop_passes;
    t.hop_depth = p.hop_budget;
    t.queue_depth = 2;
    t.error_count = 0;
    t.nodata_count = 0;
    t.safety_violations = 0;
    return t;
}

Telemetry base_valid_telemetry() {
    Telemetry t;
    t.present = true;
    t.sample_count = 8;
    t.latency_p50_ms = 60.0;
    t.latency_p95_ms = 100.0;
    t.tokens_per_sec = 120.0;
    t.vram_headroom_bytes = 2ULL * kGiB;
    t.ram_headroom_bytes = 2ULL * kGiB;
    t.kv_ratio = 0.35;
    t.loop_depth = 2;
    t.hop_depth = 2;
    t.queue_depth = 2;
    t.error_count = 0;
    t.nodata_count = 0;
    t.safety_violations = 0;
    return t;
}

void test_config_bounds_and_tag() {
    TunerConfig cfg;
    OnlineAutotuner tuner(cfg);
    CHECK(tuner.config_valid());
    CHECK(std::strcmp(tuner.config_error(), "OK") == 0);
    CHECK(tuner.candidates().size() >= 8u);
    CHECK(tuner.conservative_arm() == 0u);
    CHECK(params_within_bounds(tuner.conservative_params(), cfg.bounds));
    for (const TunerParams & p : tuner.candidates()) {
        CHECK_MSG(params_within_bounds(p, cfg.bounds), "candidate must stay in safe bounds");
    }

    const char * tag = autotune_execution_class();
    CHECK(std::strcmp(tag, "classical-cpu-deterministic") == 0);
    CHECK(std::string(tag).find("classical") != std::string::npos);
    CHECK(std::string(tag).find("quantum") == std::string::npos);

    // Invalid config fails closed with typed reason.
    TunerConfig bad;
    bad.bounds.min_slots = 0;
    OnlineAutotuner bad_tuner(bad);
    CHECK(!bad_tuner.config_valid());
    Decision d = bad_tuner.decide(base_valid_telemetry());
    CHECK(d.status == AutotuneStatus::InvalidConfig);
    CHECK(!d.allowed);
    CHECK(std::string(d.reason).rfind("NODATA:", 0) == 0);
    CHECK(tuner.step_count() == 0u);
}

void test_nodata_rejections() {
    OnlineAutotuner tuner;
    const uint64_t before_step = tuner.step_count();

    Telemetry missing = base_valid_telemetry();
    missing.present = false;
    Decision d = tuner.decide(missing);
    CHECK(d.status == AutotuneStatus::NoDataMissing);
    CHECK(!d.allowed && !d.accepted_telemetry);
    CHECK(std::string(d.reason).rfind("NODATA:", 0) == 0);

    Telemetry zero_samples = base_valid_telemetry();
    zero_samples.sample_count = 0;
    d = tuner.decide(zero_samples);
    CHECK(d.status == AutotuneStatus::NoDataMissing);
    CHECK(!d.allowed);

    Telemetry nan_tel = base_valid_telemetry();
    nan_tel.tokens_per_sec = std::numeric_limits<double>::quiet_NaN();
    d = tuner.decide(nan_tel);
    CHECK(d.status == AutotuneStatus::NoDataNonFinite);
    CHECK(!d.allowed);
    CHECK(std::strcmp(d.reason, "NODATA:nonfinite-telemetry") == 0);

    Telemetry inf_tel = base_valid_telemetry();
    inf_tel.latency_p95_ms = std::numeric_limits<double>::infinity();
    d = tuner.decide(inf_tel);
    CHECK(d.status == AutotuneStatus::NoDataNonFinite);
    CHECK(!d.allowed);

    Telemetry short_tel = base_valid_telemetry();
    short_tel.sample_count = 1; // below min_samples = 2
    d = tuner.decide(short_tel);
    CHECK(d.status == AutotuneStatus::NoDataInsufficient);
    CHECK(!d.allowed);
    CHECK(std::strcmp(d.reason, "NODATA:insufficient-telemetry") == 0);

    Telemetry tainted = base_valid_telemetry();
    tainted.nodata_count = 1; // above max_nodata_count = 0
    d = tuner.decide(tainted);
    CHECK(d.status == AutotuneStatus::NoDataTainted);
    CHECK(!d.allowed);

    Telemetry unsafe = base_valid_telemetry();
    unsafe.kv_ratio = -0.1; // out-of-domain / structurally unsafe
    d = tuner.decide(unsafe);
    CHECK(d.status == AutotuneStatus::NoDataUnsafe);
    CHECK(!d.allowed);
    CHECK(std::strcmp(d.reason, "NODATA:unsafe-telemetry") == 0);

    Telemetry bad_order = base_valid_telemetry();
    bad_order.latency_p50_ms = 200.0;
    bad_order.latency_p95_ms = 100.0;
    d = tuner.decide(bad_order);
    CHECK(d.status == AutotuneStatus::NoDataUnsafe);
    CHECK(!d.allowed);

    // Rejections must not mutate learning state or advance the step.
    CHECK(tuner.step_count() == before_step);
    CHECK(tuner.accepted_count() == 0u);
    CHECK(tuner.rejected_count() == 8u);
    CHECK(!tuner.has_active_arm());
}

void test_synthetic_convergence_vs_static_control() {
    // Synthetic fixture only: compare online autotuner against a matched static
    // control that always executes the same default parameters.
    TunerConfig cfg;
    cfg.epsilon0 = 0.05;
    cfg.exploration_c = 0.25;
    cfg.hysteresis_margin = 0.02;
    cfg.dwell_steps = 2;
    cfg.safety_cooldown = 2;
    OnlineAutotuner tuner(cfg);
    StaticControlBaseline baseline(TunerParams{});

    const TunerParams * cands = tuner.candidates().data();
    const size_t n_cands = tuner.candidates().size();
    double best_synth_score = -1.0;
    uint32_t best_arm = 0;
    for (size_t i = 0; i < n_cands; ++i) {
        const double sc = telemetry_score(synthetic_telemetry(cands[i]));
        if (sc > best_synth_score) {
            best_synth_score = sc;
            best_arm = static_cast<uint32_t>(i);
        }
    }
    const double baseline_score =
            telemetry_score(synthetic_telemetry(baseline.params()));

    double tuner_total = 0.0;
    double control_total = 0.0;
    uint32_t last_arm = 0;
    uint32_t tail_matches_best = 0;
    const uint64_t steps = 160;
    const Telemetry first_tel = base_valid_telemetry();
    Decision d = tuner.decide(first_tel);
    for (uint64_t i = 0; i < steps; ++i) {
        CHECK(d.allowed);
        CHECK(d.status == AutotuneStatus::Ok);
        CHECK(d.execution_class != nullptr);
        const Telemetry produced = synthetic_telemetry(d.params);
        tuner_total += telemetry_score(produced);
        last_arm = d.arm;
        if (i >= steps - 12) {
            if (telemetry_score(produced) >= best_synth_score - 1.0e-9) {
                ++tail_matches_best;
            }
        }

        Decision bd = baseline.decide(first_tel, cfg);
        CHECK(bd.allowed);
        control_total += telemetry_score(synthetic_telemetry(bd.params));

        if (i + 1 < steps) {
            // Feed the telemetry produced by the just-executed arm.
            d = tuner.decide(produced);
        }
    }
    CHECK_MSG(best_synth_score > baseline_score + 1.0,
              "fixture must have a better arm than static control");
    CHECK_MSG(tuner_total > control_total * 1.03,
              "online tuner should beat static control on synthetic surface");
    CHECK_MSG(tail_matches_best == 12u,
              "tuner should settle on the best synthetic arm");
    CHECK(last_arm == best_arm);
    CHECK(tuner.step_count() == steps);
    CHECK(tuner.safety_fallbacks() == 0u);
}

void test_never_selects_unsafe_under_constraints() {
    TunerConfig cfg;
    cfg.epsilon0 = 0.25;
    OnlineAutotuner tuner(cfg);
    const SafeBounds & b = cfg.bounds;

    Telemetry constrained = base_valid_telemetry();
    constrained.vram_headroom_bytes = 400ULL * 1024ULL * 1024ULL;
    constrained.ram_headroom_bytes = 400ULL * 1024ULL * 1024ULL;

    bool pool_has_unsafe = false;
    for (const TunerParams & p : tuner.candidates()) {
        if (!params_safe_for_telemetry(p, constrained, b)) pool_has_unsafe = true;
    }
    CHECK_MSG(pool_has_unsafe, "fixture must contain at least one filtered arm");

    size_t allowed_count = 0;
    for (int i = 0; i < 100; ++i) {
        Decision d = tuner.decide(constrained);
        CHECK(d.allowed);
        CHECK(params_within_bounds(d.params, b));
        CHECK_MSG(params_safe_for_telemetry(d.params, constrained, b),
                  "selected params must satisfy resource safety");
        const ResourceEstimate est = estimate_resources(d.params);
        CHECK(est.vram_bytes + b.min_vram_headroom_bytes <= constrained.vram_headroom_bytes);
        CHECK(est.ram_bytes + b.min_ram_headroom_bytes <= constrained.ram_headroom_bytes);
        ++allowed_count;
    }
    CHECK(allowed_count == 100u);

    // Statically verify the constraining filter itself.
    TunerParams large{8, 4, 16384, 2, KvCodec::LosslessCkv2, 16, 1, 3};
    CHECK(!params_safe_for_telemetry(large, constrained, b));
    TunerParams small{2, 1, 2048, 1, KvCodec::LosslessCkv2, 4, 0, 1};
    CHECK(params_safe_for_telemetry(small, constrained, b));
}

void test_e_process_safety_breach_fallback() {
    TunerConfig cfg;
    cfg.epsilon0 = 0.0;
    cfg.safety_cooldown = 3;
    OnlineAutotuner tuner(cfg);
    const TunerParams conservative = tuner.conservative_params();

    // Warm up into a non-conservative arm if UCB chooses one.
    Decision d;
    for (int i = 0; i < 8; ++i) {
        d = tuner.decide(base_valid_telemetry());
    }
    const uint64_t fallbacks_before = tuner.safety_fallbacks();

    Telemetry breach = base_valid_telemetry();
    breach.latency_p95_ms = 4000.0; // exceeds max_p95_latency_ms = 1500
    breach.safety_violations = 1;
    breach.error_count = 2;
    d = tuner.decide(breach);
    CHECK(d.status == AutotuneStatus::FallbackSafety);
    CHECK(d.allowed);
    CHECK(d.used_fallback);
    CHECK(d.arm == tuner.conservative_arm());
    CHECK(d.params == conservative);
    CHECK(std::strcmp(d.reason, "FALLBACK:safety-breach") == 0);
    CHECK(tuner.safety_fallbacks() == fallbacks_before + 1u);
    CHECK(tuner.cooldown_remaining() > 0u);
    CHECK(std::string(d.receipt_digest).rfind("fnv1a64:", 0) == 0);

    // At least one arm's e-process must have collapsed and be quarantined.
    bool quarantined_seen = false;
    for (const ArmSnapshot & s : tuner.snapshot()) {
        if (s.safety_breaches > 0 && s.e_value < cfg.e_fallback_threshold) {
            quarantined_seen = true;
        }
    }
    CHECK(quarantined_seen);

    // Cooldown holds conservative fallback on the next safe telemetry.
    d = tuner.decide(base_valid_telemetry());
    CHECK(d.allowed);
    CHECK(d.status == AutotuneStatus::Ok);
    CHECK(d.used_fallback);
    CHECK(d.params == conservative);
    CHECK(std::strcmp(d.reason, "OK:safety-cooldown") == 0);

    // After cooldown the tuner can resume normal deterministic operation.
    bool resumed = false;
    for (int i = 0; i < 12; ++i) {
        d = tuner.decide(synthetic_telemetry(d.params));
        if (d.status == AutotuneStatus::Ok && !d.used_fallback) resumed = true;
    }
    CHECK(resumed);
}

void test_hysteresis_and_determinism() {
    TunerConfig cfg;
    cfg.epsilon0 = 0.0;
    cfg.dwell_steps = 4;
    cfg.hysteresis_margin = 0.5;
    cfg.exploration_c = 0.2;
    OnlineAutotuner a(cfg);
    OnlineAutotuner b(cfg);

    // Constant telemetry independent of the selected arm => all arms tied.
    // Hysteresis should prevent oscillation after the initial exploration.
    const Telemetry flat = base_valid_telemetry();
    uint32_t switches_after_warmup = 0;
    uint32_t prev_arm = 0;
    bool have_prev = false;
    for (int i = 0; i < 90; ++i) {
        Decision da = a.decide(flat);
        Decision db = b.decide(flat);
        CHECK(da.status == AutotuneStatus::Ok);
        CHECK(da.arm == db.arm);
        CHECK(da.params == db.params);
        CHECK(da.config_digest == db.config_digest);
        CHECK(da.receipt_digest == db.receipt_digest);
        CHECK(da.step == db.step);
        CHECK(da.execution_class == db.execution_class);
        if (i >= 30) {
            if (have_prev && da.arm != prev_arm) ++switches_after_warmup;
            prev_arm = da.arm;
            have_prev = true;
        }
    }
    CHECK_MSG(switches_after_warmup == 0u,
              "hysteresis must hold the arm on tied telemetry");
    CHECK(a.step_count() == 90u);
    CHECK(b.step_count() == 90u);

    // Lockstep determinism with arm-dependent synthetic telemetry.
    TunerConfig dcfg;
    OnlineAutotuner d1(dcfg);
    OnlineAutotuner d2(dcfg);
    Decision x1;
    Decision x2;
    for (int i = 0; i < 60; ++i) {
        const Telemetry t1 = (i == 0) ? base_valid_telemetry()
                                      : synthetic_telemetry(x1.params);
        const Telemetry t2 = (i == 0) ? base_valid_telemetry()
                                      : synthetic_telemetry(x2.params);
        x1 = d1.decide(t1);
        x2 = d2.decide(t2);
        CHECK(x1.status == x2.status);
        CHECK(x1.arm == x2.arm);
        CHECK(x1.params == x2.params);
        CHECK(x1.receipt_digest == x2.receipt_digest);
        CHECK(x1.config_digest == x2.config_digest);
    }
    // Digest helper stability and sensitivity.
    const std::string h0 = OnlineAutotuner::canonical_digest_hex("abc");
    const std::string h1 = OnlineAutotuner::canonical_digest_hex("abc");
    const std::string h2 = OnlineAutotuner::canonical_digest_hex("abd");
    CHECK(h0 == h1);
    CHECK(h0 != h2);
    CHECK(h0.rfind("fnv1a64:", 0) == 0);
}

void test_static_baseline_nodata_parity() {
    StaticControlBaseline baseline(TunerParams{});
    TunerConfig cfg;
    Telemetry bad = base_valid_telemetry();
    bad.tokens_per_sec = std::numeric_limits<double>::quiet_NaN();
    Decision d = baseline.decide(bad, cfg);
    CHECK(d.status == AutotuneStatus::NoDataNonFinite);
    CHECK(!d.allowed);
    CHECK(std::string(d.reason).rfind("NODATA:", 0) == 0);
    Decision ok = baseline.decide(base_valid_telemetry(), cfg);
    CHECK(ok.status == AutotuneStatus::Ok);
    CHECK(ok.allowed);
    CHECK(ok.params == baseline.params());
    CHECK(std::strcmp(ok.reason, "OK:static-control") == 0);
    CHECK(std::string(ok.execution_class).find("quantum") == std::string::npos);
}

void test_telemetry_score_formula_and_bounds() {
    Telemetry t = base_valid_telemetry();
    t.latency_p95_ms = 480.0;
    t.queue_depth = 7;
    t.error_count = 3;
    t.safety_violations = 2;
    t.kv_ratio = 0.6;
    t.tokens_per_sec = 85.0;
    const double latency_factor = 1.0 / (1.0 + t.latency_p95_ms / 1000.0);
    const double queue_factor = 1.0 / (1.0 + 0.02 * static_cast<double>(t.queue_depth));
    const double error_factor = 1.0 / (1.0 + 2.0 * static_cast<double>(t.error_count) +
                                       4.0 * static_cast<double>(t.safety_violations));
    const double kv_factor = 1.0 - 0.25 * t.kv_ratio;
    const double expected = std::min(1.0e6, t.tokens_per_sec * latency_factor *
                                                 queue_factor * error_factor * kv_factor);
    CHECK(std::fabs(telemetry_score(t) - expected) < 1.0e-9);

    Telemetry clamped = t;
    clamped.kv_ratio = 2.5;
    const double kv_clamped = 1.0 - 0.25 * 1.0;
    const double expected_clamped =
        std::min(1.0e6, clamped.tokens_per_sec * latency_factor * queue_factor *
                            error_factor * kv_clamped);
    CHECK(std::fabs(telemetry_score(clamped) - expected_clamped) < 1.0e-9);

    Telemetry negative = t;
    negative.tokens_per_sec = -5.0;
    CHECK(telemetry_score(negative) == 0.0);

    Telemetry nonfinite = t;
    nonfinite.latency_p95_ms = std::numeric_limits<double>::quiet_NaN();
    CHECK(telemetry_score(nonfinite) == 0.0);

    Telemetry huge = t;
    huge.tokens_per_sec = 1.0e9;
    CHECK(telemetry_score(huge) == 1.0e6);
}

} // namespace

int main() {
    std::printf("R110 autotuner tests (SYNTHETIC fixture only; not a live benchmark)\n");
    test_config_bounds_and_tag();
    test_nodata_rejections();
    test_synthetic_convergence_vs_static_control();
    test_never_selects_unsafe_under_constraints();
    test_e_process_safety_breach_fallback();
    test_hysteresis_and_determinism();
    test_static_baseline_nodata_parity();
    test_telemetry_score_formula_and_bounds();
    std::printf("passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
