// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module adaptive_loop_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::adaptive_loop_policy (R358).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: every feature vector below is a hand-written
// deterministic fixture (easy/medium/hard tokens with distinct convergence
// rates and residuals, one oscillatory group). Scores use the documented
// synthetic reference residual model shared with the oracle control.
// Classical CPU arithmetic only: no quantum algorithm or speedup claim.
// A green test is not a live-model accuracy claim and this prototype has no
// production call path.

#include "cyber_llama/adaptive_loop_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::adaptive_loop_policy;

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

bool near(double a, double b, double eps) { return std::fabs(a - b) <= eps; }
bool finite_num(double v) { return std::isfinite(v); }

TokenFeatures make_token(double residual, double decay, double contraction,
                         double osc, double entropy, double margin,
                         double confidence) {
    TokenFeatures f;
    f.residual = residual;
    f.residual_decay = decay;
    f.contraction = contraction;
    f.oscillation = osc;
    f.entropy = entropy;
    f.margin = margin;
    f.confidence = confidence;
    return f;
}

PolicyConfig experiment_config() {
    PolicyConfig cfg = default_config();
    cfg.min_depth = 1;
    cfg.max_depth = 8;
    cfg.eval_budget = 64;
    cfg.bytes_per_eval = 4096;
    cfg.byte_budget = 64 * 4096;
    cfg.target_residual = 0.5;
    cfg.hysteresis_increase = 0.45;
    cfg.hysteresis_decrease = 0.20;
    cfg.fixed_depth = 2;
    cfg.fixed_mode = 1;
    return cfg;
}

// 24 heterogeneous tokens: 8 easy, 8 medium, 8 hard. Entropy is deliberately
// a noisy proxy: half of the hard tokens report low entropy and half of the
// easy tokens report high entropy, so an entropy-only control misallocates.
std::vector<TokenFeatures> heterogeneous_fixture() {
    std::vector<TokenFeatures> rows;
    rows.reserve(24);
    for (int32_t i = 0; i < 8; ++i) {
        TokenFeatures f = make_token(0.4, 0.35, 0.35, 0.0,
                                     (i % 2 == 0) ? 0.15 : 0.70, 0.8, 0.85);
        f.reference_gain = 0.9 + 0.05 * static_cast<double>(i % 5);
        rows.push_back(f);
    }
    for (int32_t i = 0; i < 8; ++i) {
        TokenFeatures f = make_token(1.0, 0.65, 0.65, 0.0,
                                     (i % 2 == 0) ? 0.45 : 0.30, 0.5, 0.5);
        f.reference_gain = 0.9 + 0.05 * static_cast<double>((i + 2) % 5);
        rows.push_back(f);
    }
    for (int32_t i = 0; i < 8; ++i) {
        TokenFeatures f = make_token(2.0, 0.85, 0.85, 0.0,
                                     (i % 2 == 0) ? 0.85 : 0.05, 0.2, 0.25);
        f.reference_gain = 0.9 + 0.05 * static_cast<double>((i + 4) % 5);
        rows.push_back(f);
    }
    return rows;
}

struct Score {
    double mean_residual = 0.0;
    double mean_retention = 0.0;
    int32_t converged = 0;
};

Score score(const std::vector<TokenFeatures> & fx, const BatchDecision & d,
            double target) {
    Score s;
    if (fx.empty()) return s;
    double sum = 0.0;
    double ret = 0.0;
    for (size_t i = 0; i < fx.size() && i < d.rows.size(); ++i) {
        const TokenDecision & td = d.rows[i];
        const double r0 = fx[i].residual;
        double rf = r0;
        if (td.allocated && td.core_evaluations > 0) {
            const double v = reference_model_residual(fx[i], td.mode, td.depth);
            if (finite_num(v)) rf = v;
        }
        sum += rf;
        if (r0 > 0.0) ret += std::max(0.0, std::min(1.0, 1.0 - rf / r0));
        if (rf <= target) ++s.converged;
    }
    s.mean_residual = sum / static_cast<double>(fx.size());
    s.mean_retention = ret / static_cast<double>(fx.size());
    return s;
}

double decision_mean_residual(const std::vector<TokenFeatures> & fx,
                              const BatchDecision & d) {
    return score(fx, d, -1.0).mean_residual;
}

void print_comparison(const char * name, const Score & s, const BatchDecision & d) {
    std::printf("  %-18s mean_residual=%.6f retention=%.4f converged=%2d "
                "evals=%lld bytes=%lld status=%s\n",
                name, s.mean_residual, s.mean_retention, s.converged,
                static_cast<long long>(d.evaluations_used),
                static_cast<long long>(d.bytes_used), status_reason(d.status));
}

std::string flip_char(std::string s, size_t idx) {
    if (idx < s.size()) s[idx] = (s[idx] == 'a') ? 'b' : 'a';
    return s;
}

// ---------------------------------------------------------------------------
// Basic surface
// ---------------------------------------------------------------------------

void test_surface() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(claim()).find("no quantum") != std::string::npos);
    CHECK(std::string(scope_note()).find("SYNTHETIC") != std::string::npos);

    CHECK(std::string(mode_name(Mode::Banach)) == "banach");
    CHECK(std::string(mode_name(Mode::Heun)) == "heun");
    CHECK(std::string(mode_name(Mode::Accelerated)) == "accelerated");
    CHECK(std::string(mode_name(Mode::Rk4Lite)) == "rk4-lite");
    CHECK(mode_valid(1) && mode_valid(4));
    CHECK(!mode_valid(0) && !mode_valid(5));
    CHECK(mode_from_looped_transformer(0) == Mode::Banach);
    CHECK(mode_from_looped_transformer(2) == Mode::Heun);
    CHECK(mode_from_looped_transformer(3) == Mode::Accelerated);
    CHECK(mode_from_looped_transformer(4) == Mode::Rk4Lite);
    CHECK(mode_to_looped_transformer(Mode::Rk4Lite) == 4);
    CHECK(mode_core_evaluations(Mode::Banach) == 1);
    CHECK(mode_core_evaluations(Mode::Heun) == 2);
    CHECK(mode_core_evaluations(Mode::Accelerated) == 1);
    CHECK(mode_core_evaluations(Mode::Rk4Lite) == 4);

    CHECK(status_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NoDataBudgetExhausted));
    CHECK(status_is_nodata(Status::NoDataRowBudgetExhausted));
    CHECK(status_is_red(Status::RedDivergence));
    CHECK(status_is_red(Status::RedNonContractive));
    CHECK(!status_is_red(Status::NoDataNonFinite));
    CHECK(std::string(status_reason(Status::RedDivergence)) ==
          "RED:divergence-detected");
    CHECK(std::string(status_reason(Status::NoDataBudgetExhausted)) ==
          "NODATA:budget-exhausted");
}

void test_config() {
    const PolicyConfig def = default_config();
    CHECK(config_valid(def));
    CHECK(std::string(config_reason(def)) == "OK");

    PolicyConfig bad = def;
    bad.min_depth = 0;
    CHECK(!config_valid(bad));
    CHECK(std::string(config_reason(bad)).find("min-depth") != std::string::npos);

    bad = def;
    bad.max_depth = 9;
    CHECK(!config_valid(bad));

    bad = def;
    bad.hysteresis_decrease = 0.8;
    bad.hysteresis_increase = 0.2;
    CHECK(!config_valid(bad));

    bad = def;
    bad.bytes_per_eval = 0;
    CHECK(!config_valid(bad));

    bad = def;
    bad.target_residual = std::numeric_limits<double>::quiet_NaN();
    CHECK(!config_valid(bad));

    bad = def;
    bad.fixed_mode = 7;
    CHECK(!config_valid(bad));

    PolicyConfig messy = def;
    messy.min_depth = -3;
    messy.max_depth = 99;
    messy.eval_budget = -5;
    messy.bytes_per_eval = 0;
    messy.target_residual = -1.0;
    messy.hysteresis_increase = 2.0;
    messy.hysteresis_decrease = 2.0;
    messy.fixed_depth = 99;
    messy.fixed_mode = -2;
    const PolicyConfig clean = sanitize_config(messy);
    CHECK(config_valid(clean));
    CHECK(clean.min_depth == 1 && clean.max_depth == 8);
    CHECK(clean.eval_budget == 0);
    CHECK(clean.bytes_per_eval == 1);
    CHECK(clean.fixed_depth == 8);
    CHECK(clean.fixed_mode == 1);
}

void test_features() {
    std::string reason;
    const TokenFeatures good = make_token(1.0, 0.5, 0.5, 0.1, 0.2, 0.7, 0.8);
    CHECK(features_valid(good, &reason));
    CHECK(reason == "OK");

    TokenFeatures bad = good;
    bad.entropy = std::numeric_limits<double>::quiet_NaN();
    CHECK(!features_valid(bad, &reason));
    CHECK(reason == "NODATA:non-finite");

    bad = good;
    bad.oscillation = 1.5;
    CHECK(!features_valid(bad, &reason));
    CHECK(reason == "NODATA:invalid-config");

    bad = good;
    bad.prior_loops = 9;
    CHECK(!features_valid(bad));

    bad = good;
    bad.row_budget = -1;
    CHECK(!features_valid(bad));

    TokenFeatures absent = good;
    absent.verification_present = false;
    absent.verification = std::numeric_limits<double>::quiet_NaN();
    CHECK(features_valid(absent));

    TokenFeatures clamped = good;
    clamped.entropy = 3.0;
    clamped.prior_loops = 99;
    clamped.row_budget = -4;
    const TokenFeatures s = sanitize_features(clamped);
    CHECK(near(s.entropy, 1.0, 1e-12));
    CHECK(s.prior_loops == 8);
    CHECK(s.row_budget == 0);
}

// ---------------------------------------------------------------------------
// Signal composition / hysteresis / modes
// ---------------------------------------------------------------------------

void test_need_and_hysteresis() {
    const PolicyConfig cfg = experiment_config();
    const TokenFeatures easy = make_token(0.4, 0.35, 0.35, 0.0, 0.15, 0.8, 0.85);
    const TokenFeatures hard = make_token(2.0, 0.85, 0.85, 0.0, 0.8, 0.2, 0.25);
    const double n_easy = need_score(easy, cfg);
    const double n_hard = need_score(hard, cfg);
    CHECK(n_easy >= 0.0 && n_easy <= 1.0);
    CHECK(n_hard >= 0.0 && n_hard <= 1.0);
    CHECK(n_hard > n_easy + 0.2);

    TokenFeatures f = make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5);
    bool adj = false;
    f.prior_loops = 6;
    const int32_t d_sticky_hi = choose_depth(f, cfg, 0.30, &adj);
    CHECK(d_sticky_hi == 6);
    CHECK(adj);
    f.prior_loops = 2;
    const int32_t d_sticky_lo = choose_depth(f, cfg, 0.30, &adj);
    CHECK(d_sticky_lo == 2);
    CHECK(adj);
    f.prior_loops = 6;
    const int32_t d_down = choose_depth(f, cfg, 0.10, &adj);
    CHECK(d_down < 6);
    f.prior_loops = 2;
    const int32_t d_up = choose_depth(f, cfg, 0.90, &adj);
    CHECK(d_up > 2);
    f.prior_loops = 0;
    const int32_t d_raw = choose_depth(f, cfg, 0.50, &adj);
    CHECK(!adj);
    CHECK(d_raw >= 1 && d_raw <= 8);
}

void test_mode_selection() {
    const PolicyConfig cfg = experiment_config();

    TokenFeatures osc = make_token(1.0, 0.8, 0.95, 0.9, 0.6, 0.3, 0.4);
    CHECK(choose_mode(osc, cfg, 0.7, 8) == Mode::Heun);

    TokenFeatures well = make_token(1.0, 0.5, 0.4, 0.0, 0.4, 0.5, 0.5);
    CHECK(choose_mode(well, cfg, 0.8, 8) == Mode::Accelerated);

    TokenFeatures uncertain =
            make_token(2.0, 0.9, 0.8, 0.0, 0.95, 0.1, 0.1);
    uncertain.verification_present = true;
    uncertain.verification = 0.1;
    CHECK(choose_mode(uncertain, cfg, 0.9, 8) == Mode::Rk4Lite);
    CHECK(choose_mode(uncertain, cfg, 0.9, 2) != Mode::Rk4Lite);

    TokenFeatures prior = osc;
    prior.prior_mode = 3; // Accelerated
    CHECK(choose_mode(prior, cfg, 0.30, 8) == Mode::Accelerated);
    CHECK(choose_mode(prior, cfg, 0.90, 8) == Mode::Heun);

    PolicyConfig no_modes = cfg;
    no_modes.allow_heun = false;
    no_modes.allow_accelerated = false;
    no_modes.allow_rk4_lite = false;
    CHECK(choose_mode(osc, no_modes, 0.7, 8) == Mode::Banach);
}

void test_legacy_control_formula() {
    // The reproduced heuristic is bounded and escalates with entropy.
    const int32_t low = legacy_decide_adaptive_depth(0.1, 0.1, 0.9, 1, 8);
    const int32_t high = legacy_decide_adaptive_depth(10.0, 1.0, 0.0, 1, 8);
    CHECK(low == 1);
    CHECK(high == 8);
    CHECK(high > low);
    CHECK(legacy_decide_adaptive_depth(std::numeric_limits<double>::quiet_NaN(),
                                      0.0, 0.0, 3, 8) == 3);
    CHECK(legacy_decide_adaptive_depth(0.5, 0.5, 0.5, 4, 2) == 4);
}

// ---------------------------------------------------------------------------
// Guards / budgets / fail-closed
// ---------------------------------------------------------------------------

void test_guards_and_budgets() {
    PolicyConfig cfg = experiment_config();
    cfg.eval_budget = 4;
    cfg.byte_budget = 4 * 4096;
    std::vector<TokenFeatures> rows(8, make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    BatchDecision d = decide_batch(rows, cfg);
    CHECK(d.rows.size() == 8);
    CHECK(d.evaluations_used <= 4);
    CHECK(d.budget_respected);
    CHECK(d.status == Status::NoDataBudgetExhausted);
    CHECK(d.rows_nodata > 0);

    // Per-row evaluation cap.
    cfg = experiment_config();
    rows.clear();
    TokenFeatures capped = make_token(2.0, 0.9, 0.9, 0.0, 0.8, 0.1, 0.1);
    capped.row_budget = 2;
    rows.push_back(capped);
    rows.push_back(make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    d = decide_batch(rows, cfg);
    CHECK(d.rows[0].core_evaluations <= 2);
    CHECK(d.budget_respected);

    // Per-row byte cap smaller than one evaluation -> typed row-budget NODATA.
    cfg = experiment_config();
    rows.clear();
    TokenFeatures byte_tight = make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5);
    byte_tight.row_byte_budget = 1;
    rows.push_back(byte_tight);
    rows.push_back(make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    d = decide_batch(rows, cfg);
    CHECK(d.rows[0].core_evaluations == 0);
    CHECK(d.rows[0].status == Status::NoDataRowBudgetExhausted);
    CHECK(d.status == Status::NoDataRowBudgetExhausted);
    CHECK(d.budget_respected);

    // Global byte budget limits evaluations even when the eval budget is large.
    cfg = experiment_config();
    cfg.byte_budget = 3 * 4096;
    rows.assign(6, make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    d = decide_batch(rows, cfg);
    CHECK(d.bytes_used <= cfg.byte_budget);
    CHECK(d.evaluations_used <= 3);
    CHECK(d.budget_respected);

    // Non-finite feature -> typed NODATA with a safe Banach depth-1 fallback.
    cfg = experiment_config();
    rows.clear();
    TokenFeatures bad = make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5);
    bad.margin = std::numeric_limits<double>::quiet_NaN();
    rows.push_back(bad);
    rows.push_back(make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    d = decide_batch(rows, cfg);
    CHECK(d.rows[0].status == Status::NoDataNonFinite);
    CHECK(d.rows[0].fallback);
    CHECK(d.rows[0].mode == Mode::Banach);
    CHECK(d.rows[0].depth == 1);
    CHECK(d.status == Status::NoDataNonFinite);
    CHECK(d.budget_respected);

    // Divergence -> RED and safe fallback.
    rows.clear();
    TokenFeatures diverging = make_token(10.0, 1.5, 1.1, 0.0, 0.5, 0.5, 0.5);
    rows.push_back(diverging);
    rows.push_back(make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    d = decide_batch(rows, cfg);
    CHECK(d.rows[0].status == Status::RedDivergence);
    CHECK(d.rows[0].fallback);
    CHECK(d.rows[0].mode == Mode::Banach);
    CHECK(d.rows[0].depth == 1);
    CHECK(d.status == Status::RedDivergence);
    CHECK(d.reason.find("row=0") != std::string::npos);

    // Non-contractive, non-oscillatory -> RED.
    rows.clear();
    TokenFeatures noncon = make_token(1.0, 1.0, 1.2, 0.0, 0.5, 0.5, 0.5);
    rows.push_back(noncon);
    d = decide_batch(rows, cfg);
    CHECK(d.rows[0].status == Status::RedNonContractive);
    CHECK(d.status == Status::RedNonContractive);

    // Rotation-like contraction with oscillation is NOT RED and picks Heun.
    rows.clear();
    TokenFeatures osc = make_token(1.0, 0.98, 0.98, 0.9, 0.6, 0.3, 0.4);
    rows.push_back(osc);
    d = decide_batch(rows, cfg);
    CHECK(d.rows[0].status == Status::Ok);
    CHECK(d.rows[0].mode == Mode::Heun);
    CHECK(d.rows[0].core_evaluations % 2 == 0);

    // Uniform control never exceeds the budget; when no row can afford one
    // evaluation every row is typed NODATA instead of silently running.
    cfg = experiment_config();
    cfg.eval_budget = 3;
    cfg.byte_budget = 3 * 4096;
    rows.assign(4, make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    d = decide_uniform(rows, cfg, 8, 1);
    CHECK(d.evaluations_used <= 3);
    CHECK(d.budget_respected);
    CHECK(d.rows_nodata > 0);
    CHECK(d.status == Status::NoDataBudgetExhausted);

    // A large fixed depth is reduced to the largest depth that fits.
    cfg = experiment_config();
    rows = heterogeneous_fixture();
    d = decide_uniform(rows, cfg, 8, 1);
    CHECK(d.budget_respected);
    for (const TokenDecision & td : d.rows) {
        CHECK(td.depth == 2);
        CHECK(td.core_evaluations == 2);
    }
    CHECK(d.evaluations_used == 48);

    // Empty and invalid inputs are typed, sealed and tamper-verifiable.
    d = decide_batch({}, experiment_config());
    CHECK(d.status == Status::NoDataEmpty);
    CHECK(verify_receipt(d));
    PolicyConfig invalid = experiment_config();
    invalid.max_depth = 99;
    d = decide_batch(rows, invalid);
    CHECK(d.status == Status::NoDataInvalidConfig);
    CHECK(d.rows.empty());
    CHECK(d.reason.find("max-depth") != std::string::npos);
    CHECK(verify_receipt(d));

    // Row-count cap.
    std::vector<TokenFeatures> many(
            static_cast<size_t>(kMaxRows) + 1,
            make_token(1.0, 0.6, 0.6, 0.0, 0.4, 0.5, 0.5));
    d = decide_batch(many, experiment_config());
    CHECK(d.status == Status::NoDataInvalidConfig);
    CHECK(d.reason.find("rows") != std::string::npos);
}

void test_decide_token() {
    const PolicyConfig cfg = experiment_config();
    TokenFeatures f = make_token(2.0, 0.9, 0.9, 0.0, 0.8, 0.1, 0.1);
    const TokenDecision d2 = decide_token(f, cfg, 2);
    CHECK(d2.core_evaluations <= 2);
    CHECK(d2.depth * mode_core_evaluations(d2.mode) <= 2);
    const TokenDecision d8 = decide_token(f, cfg, 8);
    CHECK(d8.core_evaluations <= 8);
    CHECK(d8.depth >= d2.depth);
}

// ---------------------------------------------------------------------------
// Matched controls + synthetic experiment
// ---------------------------------------------------------------------------

void test_heterogeneous_experiment() {
    const PolicyConfig cfg = experiment_config();
    const std::vector<TokenFeatures> fx = heterogeneous_fixture();

    const BatchDecision adaptive = decide_batch(fx, cfg);
    const BatchDecision uniform = decide_uniform(fx, cfg, 2, 1);
    const BatchDecision entropy_only = decide_entropy_only(fx, cfg);
    const BatchDecision random_a = decide_random(fx, cfg);
    PolicyConfig random_cfg = cfg;
    random_cfg.random_seed ^= 0x123456789abcdefull;
    const BatchDecision random_b = decide_random(fx, random_cfg);
    const BatchDecision legacy = decide_legacy_heuristic(fx, cfg);
    const BatchDecision static_mode = decide_static_mode(fx, cfg);
    const BatchDecision oracle = decide_oracle(fx, cfg);

    const Score s_adaptive = score(fx, adaptive, cfg.target_residual);
    const Score s_uniform = score(fx, uniform, cfg.target_residual);
    const Score s_entropy = score(fx, entropy_only, cfg.target_residual);
    const Score s_random = score(fx, random_a, cfg.target_residual);
    const Score s_legacy = score(fx, legacy, cfg.target_residual);
    const Score s_static = score(fx, static_mode, cfg.target_residual);
    const Score s_oracle = score(fx, oracle, cfg.target_residual);

    std::printf("SYNTHETIC heterogeneous fixture (24 tokens, eval_budget=%lld):\n",
                static_cast<long long>(cfg.eval_budget));
    print_comparison("adaptive", s_adaptive, adaptive);
    print_comparison("uniform(fixed)", s_uniform, uniform);
    print_comparison("entropy-only", s_entropy, entropy_only);
    print_comparison("random", s_random, random_a);
    print_comparison("legacy-heuristic", s_legacy, legacy);
    print_comparison("static-mode", s_static, static_mode);
    print_comparison("oracle(reference)", s_oracle, oracle);

    for (const BatchDecision * d : {&adaptive, &uniform, &entropy_only, &random_a,
                                    &legacy, &static_mode, &oracle}) {
        CHECK(d->budget_respected);
        CHECK(d->evaluations_used <= cfg.eval_budget);
        CHECK(d->bytes_used <= cfg.byte_budget);
        CHECK(verify_receipt(*d));
    }

    // The adaptive policy meets the budget and improves on a uniform fixed
    // loop count at the same budget.
    CHECK(adaptive.evaluations_used <= cfg.eval_budget);
    CHECK(s_adaptive.mean_residual < s_uniform.mean_residual - 0.02);
    CHECK(s_adaptive.mean_retention > s_uniform.mean_retention);

    // Honest comparison with the noisy entropy-only control: the fixture is
    // built so that entropy alone misallocates, and the adaptive policy is
    // strictly better here (a parity assertion would also be acceptable).
    CHECK_MSG(s_adaptive.mean_residual < s_entropy.mean_residual,
              "adaptive should beat noise-limited entropy-only on this fixture");

    // Honest comparison with the oracle: adaptive is never claimed to beat it.
    CHECK_MSG(s_adaptive.mean_residual >= s_oracle.mean_residual - 1e-9,
              "adaptive must not beat the oracle reference");

    // The main fixture is non-oscillatory, so a static Banach mode must match
    // the adaptive mode choice exactly (honest parity).
    CHECK(near(s_adaptive.mean_residual, s_static.mean_residual, 1e-12));

    // Random control is deterministic for a fixed seed and changes with it.
    const BatchDecision random_a2 = decide_random(fx, cfg);
    CHECK(random_a.canonical_json == random_a2.canonical_json);
    CHECK(random_a.receipt_sha256 == random_a2.receipt_sha256);
    CHECK(random_a.canonical_json != random_b.canonical_json);

    // Determinism of the adaptive policy itself.
    const BatchDecision adaptive2 = decide_batch(fx, cfg);
    CHECK(adaptive.canonical_json == adaptive2.canonical_json);
    CHECK(adaptive.receipt_sha256 == adaptive2.receipt_sha256);
    CHECK(verify_receipt(adaptive2));

    // Depth histogram and mode histogram are internally consistent.
    int32_t depth_count = 0;
    for (int32_t v : adaptive.depth_histogram) depth_count += v;
    CHECK(depth_count == adaptive.rows_total);
    int32_t mode_count = 0;
    for (int32_t v : adaptive.mode_histogram) mode_count += v;
    CHECK(mode_count == adaptive.rows_total);
    CHECK(adaptive.max_depth >= 1 && adaptive.max_depth <= 8);
}

void test_oscillatory_mode_advantage() {
    PolicyConfig cfg = experiment_config();
    cfg.eval_budget = 16;
    cfg.byte_budget = 16 * 4096;
    std::vector<TokenFeatures> rows;
    for (int32_t i = 0; i < 4; ++i) {
        TokenFeatures f = make_token(1.0, 0.80, 0.95, 0.90, 0.6, 0.3, 0.4);
        f.reference_gain = 1.0;
        rows.push_back(f);
    }
    const BatchDecision adaptive = decide_batch(rows, cfg);
    const BatchDecision static_mode = decide_static_mode(rows, cfg);
    CHECK(adaptive.budget_respected);
    CHECK(static_mode.budget_respected);
    for (const TokenDecision & d : adaptive.rows) {
        CHECK(d.allocated);
        CHECK(d.mode == Mode::Heun);
        CHECK(d.core_evaluations == 2 * d.depth);
    }
    const double r_adaptive = decision_mean_residual(rows, adaptive);
    const double r_static = decision_mean_residual(rows, static_mode);
    std::printf("  oscillatory group: adaptive=%.6f static-banach=%.6f\n",
                r_adaptive, r_static);
    CHECK(r_adaptive < r_static);

    // Uniform Heun and Banach at the same budget for a fair mode comparison.
    const BatchDecision uniform_heun = decide_uniform(rows, cfg, 2, 2);
    CHECK(uniform_heun.budget_respected);
    CHECK(uniform_heun.evaluations_used <= cfg.eval_budget);
}

void test_rk4_lite_selection() {
    PolicyConfig cfg = experiment_config();
    cfg.eval_budget = 32;
    cfg.byte_budget = 32 * 4096;
    std::vector<TokenFeatures> rows;
    TokenFeatures f = make_token(2.0, 0.9, 0.8, 0.0, 0.95, 0.1, 0.1);
    f.verification_present = true;
    f.verification = 0.1;
    rows.push_back(f);
    const BatchDecision d = decide_batch(rows, cfg);
    CHECK(d.rows.size() == 1);
    CHECK(d.rows[0].mode == Mode::Rk4Lite);
    CHECK(d.rows[0].core_evaluations % 4 == 0);
    CHECK(d.rows[0].core_evaluations <= cfg.eval_budget);
}

// ---------------------------------------------------------------------------
// Banked priors
// ---------------------------------------------------------------------------

void test_banked_priors() {
    const PolicyConfig cfg = experiment_config();
    std::vector<TokenFeatures> rows = heterogeneous_fixture();
    const BatchDecision first = decide_batch(rows, cfg);
    const std::vector<BankedPrior> bank = bank_priors(first);
    CHECK(bank.size() == rows.size());
    for (size_t i = 0; i < bank.size(); ++i) {
        CHECK(bank[i].prior_loops == (first.rows[i].allocated ? first.rows[i].depth : 0));
        CHECK(bank[i].prior_mode ==
              (first.rows[i].allocated ? first.rows[i].looped_transformer_mode : 0));
    }
    apply_bank(rows, bank);
    for (size_t i = 0; i < rows.size(); ++i) {
        CHECK(rows[i].prior_loops == bank[i].prior_loops);
        CHECK(rows[i].prior_mode == bank[i].prior_mode);
    }
    const BatchDecision second = decide_batch(rows, cfg);
    CHECK(second.budget_respected);
    CHECK(verify_receipt(second));
    CHECK(second.canonical_json == decide_batch(rows, cfg).canonical_json);
}

// ---------------------------------------------------------------------------
// Receipt / tamper
// ---------------------------------------------------------------------------

void test_receipt_tamper() {
    // FIPS 180-4 known-answer vector.
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const PolicyConfig cfg = experiment_config();
    const std::vector<TokenFeatures> fx = heterogeneous_fixture();
    const BatchDecision d = decide_batch(fx, cfg);
    CHECK(verify_receipt(d));
    CHECK(d.receipt_sha256 == receipt_sha256(d));
    CHECK(d.receipt_sha256.size() == 64);
    CHECK(d.canonical_json.find("SYNTHETIC") != std::string::npos);
    CHECK(d.canonical_json.find("adaptive-loop-policy") != std::string::npos);
    CHECK(d.canonical_json.find("no quantum speedup claim") != std::string::npos);
    CHECK(std::string(execution_class()).find("quantum") == std::string::npos);

    BatchDecision tampered_field = d;
    tampered_field.rows[0].depth += 1;
    CHECK(!verify_receipt(tampered_field));

    BatchDecision tampered_json = d;
    tampered_json.canonical_json = flip_char(tampered_json.canonical_json, 10);
    CHECK(!verify_receipt(tampered_json));

    BatchDecision tampered_sha = d;
    tampered_sha.receipt_sha256 = flip_char(tampered_sha.receipt_sha256, 5);
    CHECK(!verify_receipt(tampered_sha));

    BatchDecision tampered_budget = d;
    tampered_budget.evaluations_used += 1;
    CHECK(!verify_receipt(tampered_budget));

    BatchDecision tampered_row = d;
    tampered_row.rows[0].need += 0.25;
    CHECK(!verify_receipt(tampered_row));
}

} // namespace

int main() {
    test_surface();
    test_config();
    test_features();
    test_need_and_hysteresis();
    test_mode_selection();
    test_legacy_control_formula();
    test_guards_and_budgets();
    test_decide_token();
    test_heterogeneous_experiment();
    test_oscillatory_mode_advantage();
    test_rk4_lite_selection();
    test_banked_priors();
    test_receipt_tamper();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
