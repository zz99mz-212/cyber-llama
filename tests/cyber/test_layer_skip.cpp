// Standalone C++17 unit test for cyber_llama::layer_skip (R219).
// Zero external test framework dependencies.
//
// SYNTHETIC / MODEL FIXTURE ONLY: every signal, correctness label, layer cost,
// accuracy gain, and skip penalty below is synthetic and deterministic. This is
// NOT a live model evaluation, NOT a benchmark, and NOT evidence of production
// accuracy or throughput. Classical CPU scalar prototype; no quantum algorithm
// or quantum speedup claim.

#include "cyber_llama/layer_skip.hpp"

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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::layer_skip;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

bool near(double a, double b, double eps = 1.0e-12) {
    return std::fabs(a - b) <= eps;
}

Signals confident_signals() {
    Signals s;
    s.hidden_norm = 1.0;
    s.residual = 0.0005;
    s.entropy = 0.02;
    s.margin = 0.98;
    s.verifier = 0.99;
    s.calibration = 0.98;
    return s;
}

Signals risky_signals() {
    Signals s;
    s.hidden_norm = 5.0;
    s.residual = 2.0;
    s.entropy = 0.90;
    s.margin = 0.10;
    s.verifier = 0.10;
    s.calibration = 0.10;
    return s;
}

// Parameterized synthetic signal; higher q is more confident.
Signals scalar_signals(double q) {
    const double c = std::max(0.0, std::min(1.0, q));
    Signals s;
    s.hidden_norm = 1.0;
    s.residual = (1.0 - c) * 0.2;
    s.entropy = 1.0 - c;
    s.margin = c;
    s.verifier = c;
    s.calibration = c;
    return s;
}

ControllerConfig adaptive_config() {
    ControllerConfig cfg;
    cfg.policy = Policy::Adaptive;
    cfg.max_skip_risk = 0.10;
    cfg.min_skip_confidence = 0.85;
    cfg.risk_hysteresis = 0.04;
    cfg.max_skips_per_token = 4;
    cfg.max_consecutive_skips = 4;
    cfg.skip_cooldown_layers = 0;
    cfg.max_skip_fraction = 0.60;
    cfg.enable_early_exit = false;
    cfg.critical_layers = {2, 7};
    return cfg;
}

// Deterministic SYNTHETIC calibration fixture. High-confidence signals are
// labeled correct; low-confidence signals are labeled incorrect; a small
// medium set adds label noise. Labels are fabricated for unit testing only.
bool train_synthetic(LayerSkipController & ctrl) {
    bool ok = true;
    for (int i = 0; i < 400; ++i) {
        if (ctrl.observe_calibration(confident_signals(), true) != CalibrationStatus::Ok) {
            ok = false;
        }
    }
    for (int i = 0; i < 100; ++i) {
        if (ctrl.observe_calibration(risky_signals(), false) != CalibrationStatus::Ok) {
            ok = false;
        }
    }
    for (int i = 0; i < 20; ++i) {
        const double q = 0.45 + 0.10 * static_cast<double>(i % 5);
        if (ctrl.observe_calibration(scalar_signals(q), (i % 2) == 0) != CalibrationStatus::Ok) {
            ok = false;
        }
    }
    return ok;
}

StepContext ctx_for(uint64_t token, uint32_t layer, uint32_t count,
                    bool pinned = false, bool critical = false) {
    StepContext c;
    c.token_id = token;
    c.layer = layer;
    c.layer_count = count;
    c.token_pinned = pinned;
    c.layer_critical = critical;
    return c;
}

void test_labels_sha_and_config_digest() {
    std::printf("[SECTION] synthetic labels, SHA-256, status tokens\n");
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    const std::string claim = claim_notice();
    CHECK(claim.find("SYNTHETIC") != std::string::npos);
    CHECK(claim.find("CLASSICAL-CPU") != std::string::npos);
    CHECK(claim.find("no quantum") != std::string::npos);

    CHECK(std::string(policy_name(Policy::Adaptive)) == "adaptive");
    CHECK(std::string(policy_name(Policy::NoSkip)) == "no-skip");
    CHECK(std::string(policy_name(Policy::FixedSkip)) == "fixed-skip");
    CHECK(std::string(policy_name(Policy::RandomSkip)) == "random-skip");
    CHECK(!policy_is_control(Policy::Adaptive));
    CHECK(policy_is_control(Policy::NoSkip));
    CHECK(policy_is_control(Policy::FixedSkip));
    CHECK(policy_is_control(Policy::RandomSkip));

    CHECK(std::string(action_name(Action::ExecuteLayer)) == "execute-layer");
    CHECK(std::string(action_name(Action::SkipLayer)) == "skip-layer");
    CHECK(std::string(action_name(Action::EarlyExit)) == "early-exit");
    CHECK(std::string(status_reason(Status::Ok)) == "OK");
    CHECK(std::strcmp(status_reason(Status::NodataMissingSignal),
                      "NODATA:missing-signal") == 0);
    CHECK(std::strcmp(status_reason(Status::RedBudgetExhausted),
                      "RED:skip-budget-exhausted") == 0);
    CHECK(std::string(status_reason(Status::RedTamperDetected)) == "RED:tamper");
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NodataNonFinite));
    CHECK(status_is_red(Status::RedSkipCapExceeded));
    CHECK(!status_is_nodata(Status::RedBudgetExhausted));
    CHECK(!status_is_red(Status::NodataInvalidConfig));

    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(sha256_hex(nullptr, 0) == sha256_hex(std::string()));
    const std::string big(1000, 'a');
    CHECK(sha256_hex(big) == sha256_hex(big.data(), big.size()));
    CHECK(sha256_hex(big).size() == 64u);

    ControllerConfig cfg = adaptive_config();
    CHECK(config_valid(cfg));
    CHECK(std::string(config_error(cfg)) == "OK");
    CHECK(config_sha256(cfg).size() == 64u);
    CHECK(config_sha256(cfg) == config_sha256(cfg));
    ControllerConfig cfg2 = cfg;
    cfg2.max_skips_per_token += 1u;
    CHECK(config_sha256(cfg2) != config_sha256(cfg));
    const StepContext c = ctx_for(7, 3, 10);
    const Signals s = confident_signals();
    CHECK(step_sha256(c, s).size() == 64u);
    CHECK(step_sha256(c, s) == step_sha256(c, s));
    Signals s2 = s;
    s2.entropy += 0.001;
    CHECK(step_sha256(c, s2) != step_sha256(c, s));
}

void test_config_and_signal_guards() {
    std::printf("[SECTION] config, signal, and calibration guards\n");
    const ControllerConfig good = adaptive_config();
    std::vector<ControllerConfig> bad;
    {
        ControllerConfig c = good; c.policy = static_cast<Policy>(99); bad.push_back(c);
        c = good; c.max_skip_risk = 0.0; bad.push_back(c);
        c = good; c.max_skip_risk = 1.0; bad.push_back(c);
        c = good; c.max_skip_risk = kNaN; bad.push_back(c);
        c = good; c.min_skip_confidence = 0.0; bad.push_back(c);
        c = good; c.risk_hysteresis = 0.6; bad.push_back(c);
        c = good; c.risk_hysteresis = 0.2; // enter = 0.0
        c.max_skip_risk = 0.10; bad.push_back(c);
        c = good; c.calibration_learning_rate = 0.0; bad.push_back(c);
        c = good; c.calibration_grad_clip = 0.0; bad.push_back(c);
        c = good; c.calibration_slope_min = 2.0; c.calibration_slope_max = 2.0; bad.push_back(c);
        c = good; c.calibration_slope_init = 100.0; bad.push_back(c);
        c = good; c.calibration_max_slope_step = 0.0; bad.push_back(c);
        c = good; c.calibration_bias_min = 1.0; c.calibration_bias_max = 1.0; bad.push_back(c);
        c = good; c.calibration_bias_init = 99.0; bad.push_back(c);
        c = good; c.calibration_max_bias_step = 0.0; bad.push_back(c);
        c = good; c.min_calibration_samples = 0; bad.push_back(c);
        c = good; c.max_calibration_samples = kHardMaxCalibrationSamples + 1u; bad.push_back(c);
        c = good; c.min_calibration_samples = 100; c.max_calibration_samples = 50; bad.push_back(c);
        c = good; c.min_accepted_calibration_samples = 0; bad.push_back(c);
        c = good; c.min_calibration_coverage = 1.1; bad.push_back(c);
        c = good; c.calibration_risk_delta = 1.0; bad.push_back(c);
        c = good; c.max_skips_per_token = 0; bad.push_back(c);
        c = good; c.max_skips_per_token = kHardMaxSkips + 1u; bad.push_back(c);
        c = good; c.max_consecutive_skips = 0; bad.push_back(c);
        c = good; c.skip_cooldown_layers = kHardMaxLayers + 1u; bad.push_back(c);
        c = good; c.max_skip_fraction = 0.0; bad.push_back(c);
        c = good; c.max_skip_fraction = 1.1; bad.push_back(c);
        c = good; c.max_tracked_tokens = 0; bad.push_back(c);
        c = good; c.early_exit_max_risk = 0.0; bad.push_back(c);
        c = good; c.early_exit_max_risk = good.max_skip_risk + 0.01; bad.push_back(c);
        c = good; c.early_exit_min_confidence = 0.0; bad.push_back(c);
        c = good; c.early_exit_min_remaining_layers = 0; bad.push_back(c);
        c = good; c.critical_layers = {1, 1}; bad.push_back(c);
        c = good; c.critical_layers = {kHardMaxLayers}; bad.push_back(c);
        c = good; c.fixed_skip_layers = {4, 4}; bad.push_back(c);
        c = good; c.random_skip_probability = 0.0; bad.push_back(c);
        c = good; c.random_skip_probability = 1.1; bad.push_back(c);
        c = good; c.weights.entropy = -0.1; bad.push_back(c);
        c = good; c.weights = SignalWeights{0, 0, 0, 0, 0, 0, 1, 1, 0.05}; bad.push_back(c);
        c = good; c.weights.norm_scale = 0.0; bad.push_back(c);
        c = good; c.weights.residual_scale = 0.0; bad.push_back(c);
        c = good; c.weights.hidden_norm = kInf; bad.push_back(c);
    }
    for (size_t i = 0; i < bad.size(); ++i) {
        CHECK_MSG(!config_valid(bad[i]), "bad config #" + std::to_string(i));
        CHECK_MSG(std::strncmp(config_error(bad[i]), "NODATA:", 7) == 0,
                  "bad config token #" + std::to_string(i));
    }

    LayerSkipController invalid_ctrl(bad[0]);
    CHECK(!invalid_ctrl.config_valid());
    const Decision d = invalid_ctrl.decide(ctx_for(1, 0, 4), confident_signals());
    CHECK(d.status == Status::NodataInvalidConfig);
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(!d.skipped);
    CHECK(d.reason == "NODATA:invalid-config");
    CHECK(d.receipt_sha256.size() == 64u);
    CHECK(verify_decision(d) == Status::Ok);

    Signals ok = confident_signals();
    CHECK(validate_signals(ok) == Status::Ok);
    Signals missing = ok; missing.residual_present = false;
    CHECK(validate_signals(missing) == Status::NodataMissingSignal);
    missing = ok; missing.verifier_present = false;
    CHECK(validate_signals(missing) == Status::NodataMissingSignal);
    missing = ok; missing.calibration_present = false;
    CHECK(validate_signals(missing) == Status::NodataMissingSignal);
    Signals nonfinite = ok; nonfinite.entropy = kNaN;
    CHECK(validate_signals(nonfinite) == Status::NodataNonFinite);
    nonfinite = ok; nonfinite.hidden_norm = kInf;
    CHECK(validate_signals(nonfinite) == Status::NodataNonFinite);
    Signals range = ok; range.hidden_norm = -0.001;
    CHECK(validate_signals(range) == Status::NodataOutOfRange);
    range = ok; range.residual = -0.001;
    CHECK(validate_signals(range) == Status::NodataOutOfRange);
    range = ok; range.entropy = 1.01;
    CHECK(validate_signals(range) == Status::NodataOutOfRange);
    range = ok; range.margin = -0.01;
    CHECK(validate_signals(range) == Status::NodataOutOfRange);
    range = ok; range.verifier = 1.01;
    CHECK(validate_signals(range) == Status::NodataOutOfRange);
    range = ok; range.calibration = -0.01;
    CHECK(validate_signals(range) == Status::NodataOutOfRange);

    const double ev_hi = evidence_score(confident_signals(), good.weights);
    const double ev_lo = evidence_score(risky_signals(), good.weights);
    CHECK(ev_hi > ev_lo);
    CHECK(ev_hi >= 0.0 && ev_hi <= 1.0);
    CHECK(ev_lo >= 0.0 && ev_lo <= 1.0);
    Signals nan_sig = confident_signals(); nan_sig.entropy = kNaN;
    CHECK(std::isnan(evidence_score(nan_sig, good.weights)));
    CHECK(near(sigmoid_clamped(0.0), 0.5, 1e-12));
    CHECK(sigmoid_clamped(1000.0) <= 1.0 - 1.0e-6 + 1e-12);
    CHECK(sigmoid_clamped(-1000.0) >= 1.0e-6 - 1e-12);
}

void test_context_guards_and_calibration() {
    std::printf("[SECTION] context guards and calibration certification\n");
    ControllerConfig cfg = adaptive_config();
    LayerSkipController ctrl(cfg);
    CHECK(ctrl.config_valid());
    CHECK(ctrl.config_sha256() == config_sha256(cfg));

    // Context guard errors are fail-closed and do not consume token state.
    CHECK(ctrl.decide(ctx_for(1, 0, 0), confident_signals()).status ==
          Status::NodataInvalidContext);
    CHECK(ctrl.decide(ctx_for(1, 4, 4), confident_signals()).status ==
          Status::NodataInvalidContext);
    CHECK(ctrl.decide(ctx_for(1, 0, kHardMaxLayers + 1u), confident_signals()).status ==
          Status::NodataInvalidContext);
    // Missing/nonfinite/range errors do not mutate state: retry same layer works.
    Signals missing = confident_signals(); missing.entropy_present = false;
    Decision d = ctrl.decide(ctx_for(1, 0, 4), missing);
    CHECK(d.status == Status::NodataMissingSignal);
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(!d.skipped);
    CHECK(verify_decision(d) == Status::Ok);

    // Untrained adaptive controller fails closed with typed NODATA and full compute.
    d = ctrl.decide(ctx_for(1, 0, 4), confident_signals());
    CHECK(d.status == Status::NodataCalibrationInsufficient);
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(d.fallback_full_compute);
    CHECK(d.reason == "NODATA:calibration-insufficient");
    CHECK(d.receipt_sha256.size() == 64u);
    CHECK(verify_decision(d) == Status::Ok);
    // Invalid layer order on existing token.
    d = ctrl.decide(ctx_for(1, 0, 4), confident_signals());
    CHECK(d.status == Status::NodataInvalidLayerOrder);
    d = ctrl.decide(ctx_for(1, 1, 5), confident_signals());
    CHECK(d.status == Status::NodataInvalidLayerOrder);
    d = ctrl.decide(ctx_for(1, 1, 4), confident_signals());
    CHECK(d.status == Status::NodataCalibrationInsufficient);
    CHECK(d.action == Action::ExecuteLayer); // sticky full-compute fallback
    CHECK(d.fallback_full_compute);

    CalibrationStatus cs = ctrl.observe_calibration(missing, true);
    CHECK(cs == CalibrationStatus::MissingSignal);
    Signals nan_sig = confident_signals(); nan_sig.margin = kNaN;
    CHECK(ctrl.observe_calibration(nan_sig, true) == CalibrationStatus::NonFinite);
    Signals bad_range = confident_signals(); bad_range.entropy = 2.0;
    CHECK(ctrl.observe_calibration(bad_range, true) == CalibrationStatus::OutOfRange);
    CalibrationSnapshot before = ctrl.calibration_snapshot();
    CHECK(before.samples == 0u);
    CHECK(!before.certified);

    // Few samples -> insufficient; many high samples but tiny accepted count or
    // high slack -> uncertified rather than falsely certified.
    LayerSkipController few(cfg);
    for (int i = 0; i < 10; ++i) {
        CHECK(few.observe_calibration(confident_signals(), true) == CalibrationStatus::Ok);
    }
    CalibrationSnapshot s = few.calibration_snapshot();
    CHECK(s.samples == 10u);
    CHECK(!s.certified);
    CHECK(s.updates == 10u);
    CHECK(few.decide(ctx_for(2, 0, 4), confident_signals()).status ==
          Status::NodataCalibrationInsufficient);

    ControllerConfig uncert_cfg = cfg;
    uncert_cfg.min_calibration_samples = 64u;
    uncert_cfg.min_accepted_calibration_samples = 16u;
    uncert_cfg.calibration_risk_delta = 0.10;
    LayerSkipController uncert(uncert_cfg);
    for (int i = 0; i < 100; ++i) {
        CHECK(uncert.observe_calibration(confident_signals(), true) == CalibrationStatus::Ok);
    }
    s = uncert.calibration_snapshot();
    CHECK(s.samples == 100u);
    CHECK(s.accepted_samples > 0u);
    CHECK(s.risk_upper > uncert_cfg.max_skip_risk);
    CHECK(!s.certified);
    Decision ud = uncert.decide(ctx_for(3, 0, 4), confident_signals());
    CHECK(ud.status == Status::NodataCalibrationUncertified);
    CHECK(ud.reason == "NODATA:calibration-uncertified");
    CHECK(ud.action == Action::ExecuteLayer);
    CHECK(ud.fallback_full_compute);

    // Trained controller certifies its threshold.
    LayerSkipController trained(cfg);
    CHECK(train_synthetic(trained));
    s = trained.calibration_snapshot();
    CHECK(s.samples == 520u);
    CHECK(s.certified);
    CHECK(s.accepted_samples >= cfg.min_accepted_calibration_samples);
    CHECK(s.risk_upper <= cfg.max_skip_risk);
    CHECK(s.calibration_coverage >= cfg.min_calibration_coverage);
    CHECK(s.empirical_risk_at_threshold <= cfg.max_skip_risk);
    CHECK(s.slope >= cfg.calibration_slope_min && s.slope <= cfg.calibration_slope_max);
    CHECK(s.bias >= cfg.calibration_bias_min && s.bias <= cfg.calibration_bias_max);

    trained.reset_calibration();
    s = trained.calibration_snapshot();
    CHECK(s.samples == 0u);
    CHECK(s.updates == 0u);
    CHECK(!s.certified);
    CHECK(trained.decide(ctx_for(4, 0, 4), confident_signals()).status ==
          Status::NodataCalibrationInsufficient);
}

void test_adaptive_skip_protection_budget_and_fallback() {
    std::printf("[SECTION] adaptive skip, critical/pinned protection, budget/caps\n");
    ControllerConfig cfg = adaptive_config();
    cfg.max_skip_fraction = 0.80;
    cfg.max_skips_per_token = 4;
    cfg.max_consecutive_skips = 1;
    cfg.skip_cooldown_layers = 1;
    cfg.enable_early_exit = false;
    cfg.critical_layers = {2, 7};
    LayerSkipController ctrl(cfg);
    CHECK(train_synthetic(ctrl));

    const Signals hi = confident_signals();
    const Signals lo = risky_signals();
    Decision d;
    uint32_t skips = 0;
    uint32_t critical_exec = 0;
    bool critical_skipped = false;
    for (uint32_t layer = 0; layer < 10; ++layer) {
        const bool is_crit = (layer == 2 || layer == 7);
        d = ctrl.decide(ctx_for(10, layer, 10, false, false), hi);
        CHECK(d.status == Status::Ok);
        CHECK(verify_decision(d) == Status::Ok);
        if (is_crit) {
            CHECK(d.layer_critical);
            CHECK(d.action == Action::ExecuteLayer);
            CHECK(d.reason == "OK:protected-critical-layer");
            ++critical_exec;
            if (d.skipped) critical_skipped = true;
        } else if (d.action == Action::SkipLayer) {
            ++skips;
        }
        CHECK(d.skips_used <= cfg.max_skips_per_token);
        CHECK(d.skips_used <= d.layer_skip_cap);
    }
    CHECK(critical_exec == 2u);
    CHECK(!critical_skipped);
    CHECK(skips > 0u);
    CHECK(skips <= cfg.max_skips_per_token);
    CHECK(skips <= 4u);
    d = ctrl.decide(ctx_for(10, 10, 10), hi);
    CHECK(d.status == Status::NodataInvalidContext);

    // Pinned token always executes and does not consume skip budget.
    bool pinned_skipped = false;
    for (uint32_t layer = 0; layer < 10; ++layer) {
        d = ctrl.decide(ctx_for(11, layer, 10, true, false), hi);
        CHECK(d.status == Status::Ok);
        CHECK(d.token_pinned);
        CHECK(d.action == Action::ExecuteLayer);
        CHECK(d.skips_used == 0u);
        CHECK(d.fallback_full_compute);
        if (d.skipped) pinned_skipped = true;
    }
    CHECK(!pinned_skipped);

    // Low confidence at any layer forces full compute for the rest of the token.
    LayerSkipController fb(cfg);
    CHECK(train_synthetic(fb));
    d = fb.decide(ctx_for(12, 0, 10), lo);
    CHECK(d.status == Status::Ok);
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(d.fallback_full_compute);
    CHECK(!d.skipped);
    CHECK(d.reason == "OK:low-confidence-fallback");
    for (uint32_t layer = 1; layer < 10; ++layer) {
        d = fb.decide(ctx_for(12, layer, 10), hi);
        CHECK(d.status == Status::Ok);
        CHECK(d.action == Action::ExecuteLayer);
        CHECK(!d.skipped);
        CHECK(d.fallback_full_compute);
        if (layer == 2u || layer == 7u) {
            CHECK(d.layer_critical);
            CHECK(d.reason == "OK:protected-critical-layer");
        } else {
            CHECK(d.reason == "OK:fallback-full-compute");
        }
        CHECK(d.skips_used == 0u);
    }

    // Budget exhaustion surfaces as typed RED while safely executing.
    ControllerConfig bcfg = cfg;
    bcfg.max_skips_per_token = 2;
    bcfg.max_consecutive_skips = 1;
    bcfg.skip_cooldown_layers = 0;
    bcfg.max_skip_fraction = 1.0;
    bcfg.enable_early_exit = false;
    bcfg.critical_layers.clear();
    LayerSkipController budgeted(bcfg);
    CHECK(train_synthetic(budgeted));
    d = budgeted.decide(ctx_for(13, 0, 8), hi);
    CHECK(d.action == Action::SkipLayer);
    d = budgeted.decide(ctx_for(13, 1, 8), hi);
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(d.reason == "OK:consecutive-cap");
    d = budgeted.decide(ctx_for(13, 2, 8), hi);
    CHECK(d.action == Action::SkipLayer);
    CHECK(d.skips_used == 2u);
    d = budgeted.decide(ctx_for(13, 3, 8), hi);
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(d.reason == "OK:consecutive-cap");
    d = budgeted.decide(ctx_for(13, 4, 8), hi);
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(d.status == Status::RedBudgetExhausted);
    CHECK(d.reason == "RED:skip-budget-exhausted");
    CHECK(d.skips_used == 2u);
    CHECK(d.skips_remaining == 0u);

    // Fraction cap surfaces as typed RED and is never exceeded.
    ControllerConfig fcfg = cfg;
    fcfg.max_skips_per_token = 10;
    fcfg.max_consecutive_skips = 10;
    fcfg.skip_cooldown_layers = 0;
    fcfg.max_skip_fraction = 0.30;
    fcfg.critical_layers.clear();
    LayerSkipController capped(fcfg);
    CHECK(train_synthetic(capped));
    uint32_t seen_skips = 0;
    bool saw_cap_red = false;
    for (uint32_t layer = 0; layer < 10; ++layer) {
        d = capped.decide(ctx_for(14, layer, 10), hi);
        CHECK(d.layer_skip_cap == 3u);
        if (d.action == Action::SkipLayer) ++seen_skips;
        if (d.status == Status::RedSkipCapExceeded) {
            saw_cap_red = true;
            CHECK(d.action == Action::ExecuteLayer);
            CHECK(d.reason == "RED:skip-cap-exceeded");
        }
        CHECK(d.skips_used <= 3u);
    }
    CHECK(seen_skips == 3u);
    CHECK(saw_cap_red);
}

void test_hysteresis_and_early_exit() {
    std::printf("[SECTION] deterministic hysteresis and early-exit guards\n");
    ControllerConfig hcfg = adaptive_config();
    hcfg.max_skip_risk = 0.10;
    hcfg.risk_hysteresis = 0.04;
    hcfg.min_skip_confidence = 0.85;
    hcfg.max_skips_per_token = 2;
    hcfg.max_consecutive_skips = 4;
    hcfg.skip_cooldown_layers = 0;
    hcfg.max_skip_fraction = 0.5;
    hcfg.enable_early_exit = false;
    hcfg.critical_layers.clear();
    LayerSkipController hctrl(hcfg);
    CHECK(train_synthetic(hctrl));

    LayerSkipController probe(hcfg);
    CHECK(train_synthetic(probe));
    const double enter = 0.10 - 0.02;
    const double stay = 0.10 + 0.02;
    double band_q = -1.0;
    for (int i = 0; i <= 1000; ++i) {
        const double q = static_cast<double>(i) / 1000.0;
        probe.reset_runtime_state();
        const Decision pd = probe.decide(ctx_for(90000u + static_cast<uint64_t>(i), 0, 10),
                                         scalar_signals(q));
        if (pd.status == Status::Ok && !std::isnan(pd.calibrated_risk) &&
            pd.calibrated_risk > enter + 0.002 && pd.calibrated_risk < stay - 0.002) {
            band_q = q;
            break;
        }
    }
    CHECK(band_q >= 0.0);
    if (band_q >= 0.0) {
        const Signals band = scalar_signals(band_q);
        const Signals hi = confident_signals();
        // Fresh token: enter threshold not met -> hysteresis hold (not skip).
        Decision fresh = hctrl.decide(ctx_for(20, 0, 10), band);
        CHECK(fresh.status == Status::Ok);
        CHECK(fresh.action == Action::ExecuteLayer);
        CHECK(fresh.reason == "OK:hysteresis-hold");
        CHECK(!fresh.fallback_full_compute);
        // Already in skip mode: stay threshold permits skipping the same band.
        Decision first = hctrl.decide(ctx_for(21, 0, 10), hi);
        CHECK(first.action == Action::SkipLayer);
        Decision second = hctrl.decide(ctx_for(21, 1, 10), band);
        CHECK(second.status == Status::Ok);
        CHECK(second.action == Action::SkipLayer);
        CHECK(second.skips_used == 2u);
    }

    // Early exit only when the whole tail fits budget/cap and no critical layer
    // remains; an early-exited token reports EarlyExit for later layer calls.
    ControllerConfig ecfg = adaptive_config();
    ecfg.max_skips_per_token = 5;
    ecfg.max_consecutive_skips = 10;
    ecfg.skip_cooldown_layers = 0;
    ecfg.max_skip_fraction = 1.0;
    ecfg.enable_early_exit = true;
    ecfg.early_exit_max_risk = 0.07;
    ecfg.early_exit_min_confidence = 0.93;
    ecfg.critical_layers = {0, 1, 2};
    LayerSkipController ectrl(ecfg);
    CHECK(train_synthetic(ectrl));
    Decision d;
    for (uint32_t layer = 0; layer < 3; ++layer) {
        d = ectrl.decide(ctx_for(30, layer, 8), confident_signals());
        CHECK(d.action == Action::ExecuteLayer);
        CHECK(d.layer_critical);
    }
    d = ectrl.decide(ctx_for(30, 3, 8), confident_signals());
    CHECK(d.status == Status::Ok);
    CHECK(d.action == Action::EarlyExit);
    CHECK(d.skipped);
    CHECK(d.early_exited);
    CHECK(d.reason == "OK:early-exit");
    CHECK(d.skips_used == 5u);
    CHECK(d.skips_remaining == 0u);
    for (uint32_t layer = 4; layer < 8; ++layer) {
        d = ectrl.decide(ctx_for(30, layer, 8), confident_signals());
        CHECK(d.status == Status::Ok);
        CHECK(d.action == Action::EarlyExit);
        CHECK(d.early_exited);
        CHECK(d.skips_used == 5u);
        CHECK(d.reason == "OK:early-exit-already");
    }

    // Configured critical layer in the tail blocks early exit until it passes.
    ControllerConfig bcfg = ecfg;
    bcfg.max_skips_per_token = 6;
    bcfg.critical_layers = {0, 1, 2, 6};
    LayerSkipController bctrl(bcfg);
    CHECK(train_synthetic(bctrl));
    for (uint32_t layer = 0; layer < 3; ++layer) {
        d = bctrl.decide(ctx_for(31, layer, 8), confident_signals());
        CHECK(d.action == Action::ExecuteLayer);
    }
    d = bctrl.decide(ctx_for(31, 3, 8), confident_signals());
    CHECK(d.action == Action::SkipLayer); // tail critical layer 6 blocks early exit
    d = bctrl.decide(ctx_for(31, 6, 8), confident_signals());
    CHECK(d.action == Action::ExecuteLayer);
    CHECK(d.layer_critical);
    CHECK(d.reason == "OK:protected-critical-layer");
    d = bctrl.decide(ctx_for(31, 7, 8), confident_signals());
    CHECK(d.action == Action::EarlyExit); // only the final layer remains
    CHECK(d.skips_used == 2u); // layer 3 + tail layer 7 (layers 4,5 not called)
}

void test_controls_determinism_and_tamper() {
    std::printf("[SECTION] controls, determinism, receipts, tamper (synthetic)\n");
    ControllerConfig cfg = adaptive_config();
    cfg.max_skips_per_token = 4;
    cfg.max_consecutive_skips = 10;
    cfg.skip_cooldown_layers = 0;
    cfg.max_skip_fraction = 1.0;
    cfg.enable_early_exit = false;
    cfg.critical_layers = {2, 7};
    const Signals hi = confident_signals();

    // Determinism across two independently constructed/calibrated controllers.
    LayerSkipController a(cfg), b(cfg);
    CHECK(train_synthetic(a));
    CHECK(train_synthetic(b));
    CHECK(a.calibration_snapshot().slope == b.calibration_snapshot().slope);
    CHECK(a.calibration_snapshot().bias == b.calibration_snapshot().bias);
    std::vector<Decision> seq_a;
    bool tampered_checked = false;
    for (uint32_t layer = 0; layer < 10; ++layer) {
        Decision da = a.decide(ctx_for(40, layer, 10), hi);
        Decision db = b.decide(ctx_for(40, layer, 10), hi);
        CHECK(da.receipt_sha256 == db.receipt_sha256);
        CHECK(da.action == db.action);
        CHECK(da.status == db.status);
        CHECK(da.config_sha256 == db.config_sha256);
        CHECK(verify_decision(da) == Status::Ok);
        seq_a.push_back(da);
    }

    // Decision tamper detection across action, risk, counters, and receipt.
    for (size_t i = 0; i < seq_a.size(); ++i) {
        if (seq_a[i].action != Action::ExecuteLayer) {
            tampered_checked = true;
            Decision t = seq_a[i];
            t.action = Action::ExecuteLayer;
            CHECK(verify_decision(t) == Status::RedTamperDetected);
            CHECK(std::string(status_reason(Status::RedTamperDetected)) == "RED:tamper");
            t = seq_a[i];
            t.calibrated_risk += 0.001;
            CHECK(!verify_decision_sha256(t));
            t = seq_a[i];
            t.skips_used += 1u;
            CHECK(verify_decision(t) == Status::RedTamperDetected);
            t = seq_a[i];
            t.receipt_sha256[0] = (t.receipt_sha256[0] == '0') ? '1' : '0';
            CHECK(verify_decision(t) == Status::RedTamperDetected);
            break;
        }
    }
    CHECK(tampered_checked);
    Decision truncated = seq_a[0];
    truncated.receipt_sha256.clear();
    CHECK(verify_decision(truncated) == Status::RedTamperDetected);

    // Score-blind controls take their policy path and never skip critical layers.
    ControllerConfig ncfg = cfg;
    ncfg.policy = Policy::NoSkip;
    LayerSkipController nctrl(ncfg);
    Decision nd = nctrl.decide(ctx_for(41, 0, 10), hi);
    CHECK(nd.status == Status::Ok);
    CHECK(nd.action == Action::ExecuteLayer);
    CHECK(!nd.skipped);

    ControllerConfig fcfg = cfg;
    fcfg.policy = Policy::FixedSkip;
    fcfg.fixed_skip_layers = {1, 4, 6, 7};
    LayerSkipController fctrl(fcfg);
    uint32_t fixed_skips = 0;
    for (uint32_t layer = 0; layer < 10; ++layer) {
        const Decision fd = fctrl.decide(ctx_for(42, layer, 10), hi);
        CHECK(fd.status == Status::Ok);
        CHECK(verify_decision(fd) == Status::Ok);
        if (layer == 7) {
            CHECK(fd.layer_critical);
            CHECK(fd.action == Action::ExecuteLayer);
        } else if (fd.action == Action::SkipLayer) {
            ++fixed_skips;
        }
    }
    CHECK(fixed_skips == 3u);

    ControllerConfig rcfg = cfg;
    rcfg.policy = Policy::RandomSkip;
    rcfg.random_skip_seed = 0x123456789abcdef0ULL;
    rcfg.random_skip_probability = 0.5;
    LayerSkipController r1(rcfg), r2(rcfg);
    uint32_t rnd_skips = 0;
    for (uint32_t layer = 0; layer < 10; ++layer) {
        const Decision d1 = r1.decide(ctx_for(43, layer, 10), hi);
        const Decision d2 = r2.decide(ctx_for(43, layer, 10), hi);
        CHECK(d1.receipt_sha256 == d2.receipt_sha256);
        CHECK(d1.action == d2.action);
        if (layer == 2 || layer == 7) CHECK(d1.action == Action::ExecuteLayer);
        if (d1.action == Action::SkipLayer) ++rnd_skips;
    }
    CHECK(rnd_skips > 0u);
    CHECK(rnd_skips <= cfg.max_skips_per_token);
}

// Synthetic model builder for matched quality-vs-compute checks.
SyntheticModel make_synthetic_model(uint32_t normal_tokens, uint32_t layers,
                                    bool include_pinned_token) {
    SyntheticModel model;
    model.base_accuracy = 0.30;
    const uint32_t total = normal_tokens + (include_pinned_token ? 1u : 0u);
    for (uint32_t t = 0; t < total; ++t) {
        SyntheticToken tok;
        tok.token_id = 500u + t;
        tok.pinned = include_pinned_token && t + 1u == total;
        for (uint32_t i = 0; i < layers; ++i) {
            SyntheticLayerEffect e;
            e.layer = i;
            e.compute_cost = 1.0;
            const bool critical = (i == 2u || i == 7u);
            const bool important = (i == 6u || i == 9u);
            const bool easy = !critical && !important;
            e.critical = critical;
            if (critical || important) {
                e.accuracy_gain = 0.15;
                e.skip_penalty = 0.12;
            } else if (easy) {
                e.accuracy_gain = 0.01;
                e.skip_penalty = 0.0;
            }
            tok.layers.push_back(e);
            if (critical) {
                tok.signals.push_back(confident_signals());
            } else if (important) {
                tok.signals.push_back(risky_signals());
            } else {
                tok.signals.push_back(confident_signals());
            }
        }
        model.tokens.push_back(tok);
    }
    return model;
}

SyntheticMetrics evaluate_policy(const SyntheticModel & model, const ControllerConfig & cfg) {
    LayerSkipController ctrl(cfg);
    if (cfg.policy == Policy::Adaptive) {
        if (!train_synthetic(ctrl)) {
            SyntheticMetrics bad;
            bad.status = Status::NodataCalibrationInsufficient;
            bad.reason = status_reason(bad.status);
            return bad;
        }
    }
    if (cfg.policy == Policy::FixedSkip) {
        ctrl.reset_runtime_state();
    }
    return evaluate_synthetic_model(model, ctrl);
}

void test_synthetic_curve_and_controls() {
    std::printf("[SECTION] SYNTHETIC quality-vs-compute curve and controls\n");
    const SyntheticModel model = make_synthetic_model(7, 10, true);
    CHECK(validate_synthetic_model(model) == Status::Ok);

    ControllerConfig base = adaptive_config();
    base.max_consecutive_skips = 10;
    base.skip_cooldown_layers = 0;
    base.max_skips_per_token = 4;
    base.max_skip_fraction = 0.60;
    base.enable_early_exit = false;
    base.critical_layers = {2, 7};

    // Primary matched point at the same budget cap.
    ControllerConfig acfg = base;
    ControllerConfig fcfg = base;
    fcfg.policy = Policy::FixedSkip;
    fcfg.fixed_skip_layers = {1, 5, 6, 8};
    ControllerConfig rcfg = base;
    rcfg.policy = Policy::RandomSkip;
    rcfg.random_skip_seed = 0x55aa55aa11223344ULL;
    rcfg.random_skip_probability = 0.30;
    ControllerConfig ncfg = base;
    ncfg.policy = Policy::NoSkip;

    const SyntheticMetrics adm = evaluate_policy(model, acfg);
    const SyntheticMetrics fix = evaluate_policy(model, fcfg);
    const SyntheticMetrics rnd = evaluate_policy(model, rcfg);
    const SyntheticMetrics nos = evaluate_policy(model, ncfg);

    CHECK(adm.status == Status::Ok);
    CHECK(fix.status == Status::Ok);
    CHECK(rnd.status == Status::Ok);
    CHECK(nos.status == Status::Ok);
    CHECK(verify_synthetic_metrics(adm) == Status::Ok);
    CHECK(verify_synthetic_metrics(fix) == Status::Ok);
    CHECK(verify_synthetic_metrics(rnd) == Status::Ok);
    CHECK(verify_synthetic_metrics(nos) == Status::Ok);
    CHECK(adm.receipt_sha256.size() == 64u);
    CHECK(adm.execution_class == "classical-cpu-deterministic");

    std::printf("  [SYNTHETIC] policy      compute_fraction accuracy_proxy retention\n");
    std::printf("  [SYNTHETIC] adaptive    %.4f           %.4f       %.4f\n",
                adm.compute_fraction, adm.accuracy_proxy, adm.accuracy_retention);
    std::printf("  [SYNTHETIC] no-skip     %.4f           %.4f       %.4f\n",
                nos.compute_fraction, nos.accuracy_proxy, nos.accuracy_retention);
    std::printf("  [SYNTHETIC] fixed-skip  %.4f           %.4f       %.4f\n",
                fix.compute_fraction, fix.accuracy_proxy, fix.accuracy_retention);
    std::printf("  [SYNTHETIC] random-skip %.4f           %.4f       %.4f\n",
                rnd.compute_fraction, rnd.accuracy_proxy, rnd.accuracy_retention);

    CHECK(nos.compute_fraction == 1.0);
    CHECK(adm.compute_fraction < 0.80);
    CHECK(adm.skipped_layers > 0u);
    CHECK(adm.accuracy_retention >= 0.93);
    CHECK(adm.accuracy_proxy >= nos.accuracy_proxy - 0.05);
    CHECK(adm.accuracy_proxy > fix.accuracy_proxy + 0.15);
    CHECK(adm.compute_fraction <= fix.compute_fraction + 1.0e-12);
    CHECK(adm.accuracy_proxy > rnd.accuracy_proxy + 0.05);
    CHECK(adm.compute_fraction <= rnd.compute_fraction + 0.05);
    CHECK(adm.critical_layers == 16u);
    CHECK(adm.critical_executed == adm.critical_layers);
    CHECK(fix.critical_executed == fix.critical_layers);
    CHECK(rnd.critical_executed == rnd.critical_layers);
    CHECK(nos.critical_executed == nos.critical_layers);
    CHECK(adm.fallback_tokens > 0u);
    CHECK(adm.skipped_layers < nos.skipped_layers + nos.total_layers);

    // Synthetic quality-vs-compute curve over increasing skip budgets.
    std::printf("  [SYNTHETIC] budget  adaptive(q,c)      fixed(q,c)       random(q,c)      no-skip(q,c)\n");
    double prev_cost = 2.0;
    double prev_quality = 2.0;
    uint32_t points = 0;
    for (uint32_t budget = 1; budget <= 5; ++budget) {
        ControllerConfig c = base;
        c.max_skips_per_token = budget;
        c.max_skip_fraction = 1.0;
        ControllerConfig fc = c;
        fc.policy = Policy::FixedSkip;
        fc.fixed_skip_layers = {1, 3, 6, 8, 9};
        ControllerConfig rc = c;
        rc.policy = Policy::RandomSkip;
        rc.random_skip_seed = 0x55aa55aa11223344ULL;
        rc.random_skip_probability = 0.30;
        ControllerConfig nc = c;
        nc.policy = Policy::NoSkip;
        const SyntheticMetrics a = evaluate_policy(model, c);
        const SyntheticMetrics f = evaluate_policy(model, fc);
        const SyntheticMetrics r = evaluate_policy(model, rc);
        const SyntheticMetrics n = evaluate_policy(model, nc);
        CHECK(a.status == Status::Ok);
        CHECK(f.status == Status::Ok);
        CHECK(r.status == Status::Ok);
        CHECK(n.status == Status::Ok);
        CHECK(verify_synthetic_metrics(a) == Status::Ok);
        CHECK(a.compute_fraction < n.compute_fraction + 1.0e-12);
        CHECK(a.accuracy_retention >= 0.93);
        CHECK(a.accuracy_proxy >= 0.90);
        CHECK(a.accuracy_proxy > r.accuracy_proxy + 0.02);
        if (budget >= 3u) {
            CHECK(a.accuracy_proxy > f.accuracy_proxy + 0.10);
        } else {
            CHECK(a.accuracy_proxy >= f.accuracy_proxy - 1.0e-12);
        }
        CHECK(a.compute_fraction <= prev_cost + 1.0e-12);
        // More skip budget may trade a little proxy quality for less compute.
        CHECK(a.accuracy_proxy <= prev_quality + 1.0e-12);
        std::printf("  [SYNTHETIC] %u       (%.3f,%.3f)     (%.3f,%.3f)     (%.3f,%.3f)     (%.3f,%.3f)\n",
                    budget, a.accuracy_proxy, a.compute_fraction,
                    f.accuracy_proxy, f.compute_fraction,
                    r.accuracy_proxy, r.compute_fraction,
                    n.accuracy_proxy, n.compute_fraction);
        prev_cost = a.compute_fraction;
        prev_quality = a.accuracy_proxy;
        ++points;
    }
    CHECK(points == 5u);

    // Synthetic model validation and metric tamper guards.
    SyntheticModel bad = model;
    bad.tokens.clear();
    CHECK(validate_synthetic_model(bad) == Status::NodataInvalidContext);
    bad = model;
    bad.base_accuracy = 1.2;
    CHECK(validate_synthetic_model(bad) == Status::NodataOutOfRange);
    bad = model;
    bad.tokens[0].layers[0].compute_cost = 0.0;
    CHECK(validate_synthetic_model(bad) == Status::NodataOutOfRange);
    bad = model;
    bad.tokens[0].layers[0].accuracy_gain = kNaN;
    CHECK(validate_synthetic_model(bad) == Status::NodataNonFinite);
    bad = model;
    bad.tokens[0].layers[0].layer = 3;
    CHECK(validate_synthetic_model(bad) == Status::NodataInvalidLayerOrder);
    bad = model;
    bad.tokens[0].signals.pop_back();
    CHECK(validate_synthetic_model(bad) == Status::NodataInvalidContext);
    bad = model;
    bad.tokens[0].signals[0].margin_present = false;
    CHECK(validate_synthetic_model(bad) == Status::NodataMissingSignal);
    bad = model;
    bad.tokens[1].token_id = bad.tokens[0].token_id;
    CHECK(validate_synthetic_model(bad) == Status::NodataInvalidContext);

    SyntheticMetrics tampered = adm;
    tampered.compute_cost += 0.01;
    CHECK(verify_synthetic_metrics(tampered) == Status::RedTamperDetected);
    tampered = adm;
    tampered.skipped_layers += 1u;
    CHECK(!verify_synthetic_metrics_sha256(tampered));
    tampered = adm;
    tampered.receipt_sha256[3] = (tampered.receipt_sha256[3] == 'a') ? 'b' : 'a';
    CHECK(verify_synthetic_metrics(tampered) == Status::RedTamperDetected);
    tampered = adm;
    tampered.status = Status::NodataInvalidConfig;
    CHECK(verify_synthetic_metrics(tampered) == Status::RedTamperDetected);

    // Deterministic evaluation repeat.
    const SyntheticMetrics adm2 = evaluate_policy(model, acfg);
    CHECK(adm2.receipt_sha256 == adm.receipt_sha256);
    CHECK(adm2.accuracy_proxy == adm.accuracy_proxy);
    CHECK(adm2.compute_cost == adm.compute_cost);
}

} // namespace

int main() {
    std::printf("SYNTHETIC-ONLY R219 layer_skip test (classical CPU; no quantum claim)\n");
    test_labels_sha_and_config_digest();
    test_config_and_signal_guards();
    test_context_guards_and_calibration();
    test_adaptive_skip_protection_budget_and_fallback();
    test_hysteresis_and_early_exit();
    test_controls_determinism_and_tamper();
    test_synthetic_curve_and_controls();
    std::printf("RESULT passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
