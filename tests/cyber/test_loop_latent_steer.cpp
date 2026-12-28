// Standalone unit test for the goal/evidence-steered per-loop latent
// modulation prototype (cyber-llama, clean-room).
//
// SYNTHETIC fixtures only: the tasks and the looped core are deterministic
// test scaffolding, not live-model accuracy evidence. Classical CPU arithmetic,
// no quantum/consciousness claim, no production call path.

#include "cyber_llama/loop_latent_steer.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace cyber_llama::loop_steer;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                     \
    do {                                                                         \
        ++g_checks;                                                              \
        const double va_ = (a);                                                  \
        const double vb_ = (b);                                                  \
        if (!(std::fabs(va_ - vb_) <= (eps))) {                                   \
            ++g_failures;                                                        \
            std::printf("FAIL %s:%d: |%s - %s| = %.17g > %.3g\n", __FILE__,       \
                        __LINE__, #a, #b, std::fabs(va_ - vb_), (double)(eps));   \
        }                                                                        \
    } while (0)

static bool same_vec(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

static bool has_note(const Result & r, const std::string & needle) {
    for (const std::string & n : r.nodata) {
        if (n.find(needle) != std::string::npos) return true;
    }
    return false;
}

static bool has_note(const EvidenceSummary & s, const std::string & needle) {
    for (const std::string & n : s.notes) {
        if (n.find(needle) != std::string::npos) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Synthetic fixtures
// ---------------------------------------------------------------------------

static const std::vector<double> kTruth = {0.8, -0.6, 0.4, 0.2, -0.3, 0.5, 0.1, -0.2};

static EvidenceClaim claim(uint64_t key, double value, double confidence) {
    EvidenceClaim c;
    c.key = key;
    c.value = value;
    c.confidence = confidence;
    c.content_sha256 = 0xabc000ull + key * 7ull;
    c.claimed_sha256 = c.content_sha256;
    return c;
}

// Goal-directed retrieval: sparse grounded evidence over the target.
static TaskConfig retrieval_task() {
    TaskConfig c;
    c.dim = 8;
    c.loops = 12;
    c.alpha = 0.5;
    c.tol = 0.4;
    c.constraint_tol = 1e-3;
    c.goal.target = kTruth;
    c.evidence = {claim(0, kTruth[0] + 0.05, 0.9), claim(2, kTruth[2] - 0.05, 0.9),
                  claim(4, kTruth[4] + 0.05, 0.9), claim(6, kTruth[6] - 0.05, 0.9)};
    c.verifier_present = true;
    c.verifier_score = 0.8;
    c.trust_radius = 0.5;
    c.trust_decay = 0.97;
    c.momentum = 0.5;
    c.warmup = 1;
    c.require_evidence = true;
    return c;
}

// Constraint satisfaction: three linear constraints, no goal target.
static TaskConfig constraint_task() {
    TaskConfig c;
    c.dim = 6;
    c.loops = 40;
    c.alpha = 0.7;
    c.tol = 10.0; // the constraint violation is the success metric here
    c.constraint_tol = 0.1;
    c.require_evidence = false;
    c.goal.constraint_rows = 3;
    c.goal.constraint_matrix = {1, 0, 0, 0, 0, 0,
                                0, 1, 0, 0, 0, 0,
                                0, 0, 0.7071067811865476, 0.7071067811865476, 0, 0};
    c.goal.constraint_rhs = {0.5, -0.4, 0.2};
    c.trust_radius = 1.0;
    c.min_trust_radius = 0.2;
    c.trust_decay = 0.99;
    c.constraint_weight = 5.0;
    return c;
}

// Optimization: preconditioned quadratic around the target.
static TaskConfig optimization_task() {
    TaskConfig c;
    c.dim = 8;
    c.loops = 12;
    c.alpha = 0.5;
    c.tol = 0.5;
    c.goal.target = kTruth;
    c.goal.curvature = {0.2, 0.5, 1.0, 2.0, 3.0, 0.4, 1.5, 0.8};
    c.require_evidence = false;
    c.trust_radius = 0.5;
    return c;
}

// Honest negative control: noisy evidence, no clean goal target. The core is
// centred on the ground truth, so steering on the noise should hurt.
static TaskConfig evidence_noise_task() {
    TaskConfig c = retrieval_task();
    c.goal.target.clear();
    c.eval_target = kTruth;
    c.evidence = {claim(0, kTruth[0] + 1.2, 0.9),
                  claim(2, kTruth[2] - 1.0, 0.9),
                  claim(4, kTruth[4] + 1.4, 0.9),
                  claim(6, kTruth[6] - 1.1, 0.9)};
    c.verifier_present = false;
    c.tol = 0.3;
    return c;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

static void test_metadata() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    const std::string scope = claim();
    CHECK(scope.find("no quantum") != std::string::npos);
    CHECK(scope.find("no consciousness") != std::string::npos);
    CHECK(std::string(status_reason(Status::Ok)) == "OK");
    CHECK(std::string(status_reason(Status::RedEvidenceConflict)) ==
          "RED:evidence-conflict");
    CHECK(std::string(status_reason(Status::NoDataEvidenceMissing)) ==
          "NODATA:evidence-missing");
    CHECK(status_ok(Status::Ok));
    CHECK(!status_ok(Status::NoDataNotConverged));
    CHECK(status_red(Status::RedDiverged));
    CHECK(!status_red(Status::NoDataNotConverged));
    CHECK(std::string(mode_name(Mode::Steered)) == "steered");
    CHECK(std::string(mode_name(Mode::HeunPlain)) == "heun-plain");
    CHECK(std::string(verdict_name(Verdict::Improved)) == "improved");
}

static void test_sha256() {
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("").size() == 64);
    const std::vector<double> v = {1.0, 2.0, 3.0};
    const std::string a = sha256_hex(v.data(), v.size() * sizeof(double));
    const std::string b = sha256_hex(v.data(), v.size() * sizeof(double));
    CHECK(a == b);
    CHECK(a != sha256_hex("abc"));
}

static void test_determinism_and_receipt() {
    const TaskConfig cfg = retrieval_task();
    const Result r1 = run_loop(cfg);
    const Result r2 = run_loop(cfg);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.receipt_sha256.size() == 64);
    CHECK(same_vec(r1.h, r2.h));
    CHECK(same_vec(r1.steer_norm_per_loop, r2.steer_norm_per_loop));
    CHECK(verify_receipt(r1));
    CHECK(verify_receipt(r2));
    CHECK(r1.receipt_sha256 == receipt_sha256(r1));
}

static void test_tamper_detection() {
    Result r = run_loop(retrieval_task());
    CHECK(verify_receipt(r));
    const double saved_h = r.h[0];
    r.h[0] += 1.0;
    CHECK(!verify_receipt(r));
    r.h[0] = saved_h;
    CHECK(verify_receipt(r));
    const double saved_res = r.stats.final_residual;
    r.stats.final_residual += 0.25;
    CHECK(!verify_receipt(r));
    r.stats.final_residual = saved_res;
    CHECK(verify_receipt(r));
    r.receipt_sha256[0] = (r.receipt_sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_receipt(r));
    Result r2 = run_loop(retrieval_task());
    r2.config.loops += 1;
    CHECK(!verify_receipt(r2));
}

static void test_retrieval_improves() {
    const TaskConfig cfg = retrieval_task();
    const ModeComparison cmp = compare_modes(cfg, Mode::PlainLoop, Mode::Steered);
    CHECK(cmp.verdict == Verdict::Improved);
    CHECK(cmp.success_improved);
    CHECK(cmp.candidate_result.stats.success);
    CHECK(!cmp.reference_result.stats.success);
    CHECK(cmp.residual_delta > 0.15);
    CHECK(cmp.candidate_result.stats.final_residual <
          0.75 * cmp.reference_result.stats.final_residual);
    CHECK(status_ok(cmp.candidate_result.status));
    CHECK(cmp.candidate_result.steering_applied);
    CHECK(cmp.summary.find("verdict=improved") != std::string::npos);
    CHECK(cmp.summary.find("reference=plain-loop") != std::string::npos);
}

static void test_matched_controls() {
    const TaskConfig cfg = retrieval_task();
    TaskConfig plain_cfg = cfg;
    plain_cfg.mode = Mode::PlainLoop;
    const Result plain = run_loop(plain_cfg);
    TaskConfig zero_cfg = cfg;
    zero_cfg.mode = Mode::ZeroSteer;
    const Result zero = run_loop(zero_cfg);
    CHECK(same_vec(zero.h, plain.h));
    CHECK_NEAR(zero.stats.final_residual, plain.stats.final_residual, 1e-15);
    CHECK(!zero.steering_applied);
    CHECK(zero.stats.steered_loops == 0);

    const Result steered = run_loop(cfg);
    TaskConfig rand_cfg = cfg;
    rand_cfg.mode = Mode::RandomSteer;
    const Result random = run_loop(rand_cfg);
    CHECK(steered.stats.final_residual < random.stats.final_residual);
    CHECK(random.steering_applied);

    TaskConfig phase_cfg = cfg;
    phase_cfg.mode = Mode::PhaseOnly;
    const Result phase = run_loop(phase_cfg);
    CHECK(phase.stats.final_residual < plain.stats.final_residual);
    CHECK(phase.stats.final_residual > steered.stats.final_residual);

    TaskConfig only_cfg = cfg;
    only_cfg.mode = Mode::SteerOnly;
    const Result only = run_loop(only_cfg);
    CHECK(only.stats.final_residual < plain.stats.final_residual);
}

static void test_random_steer_norm_matched() {
    const TaskConfig cfg = retrieval_task();
    TaskConfig rand_cfg = cfg;
    rand_cfg.mode = Mode::RandomSteer;
    const Result steered = run_loop(cfg);
    const Result random = run_loop(rand_cfg);
    CHECK(steered.steer_norm_per_loop.size() == random.steer_norm_per_loop.size());
    for (size_t i = 0; i < steered.steer_norm_per_loop.size(); ++i) {
        CHECK_NEAR(steered.steer_norm_per_loop[i], random.steer_norm_per_loop[i], 1e-12);
    }
    CHECK(!same_vec(steered.h, random.h));
}

static void test_gate_ablations() {
    const TaskConfig cfg = retrieval_task();
    const Result full = run_loop(cfg);
    TaskConfig no_phase = cfg;
    no_phase.enable_phase = false;
    TaskConfig no_momentum = cfg;
    no_momentum.enable_momentum = false;
    TaskConfig no_residual = cfg;
    no_residual.enable_residual = false;
    const Result a = run_loop(no_phase);
    const Result b = run_loop(no_momentum);
    const Result c = run_loop(no_residual);
    CHECK(verify_receipt(a) && verify_receipt(b) && verify_receipt(c));
    CHECK(a.receipt_sha256 != full.receipt_sha256);
    CHECK(b.receipt_sha256 != full.receipt_sha256);
    CHECK(c.receipt_sha256 != full.receipt_sha256);
    CHECK(full.stats.gated_off > 0); // warmup loop is gated off
    CHECK(a.stats.steered_loops == cfg.loops);

    // A residual gate above any possible residual disables steering entirely.
    TaskConfig gated = cfg;
    gated.residual_gate = 1e9;
    const Result g = run_loop(gated);
    TaskConfig plain_cfg = cfg;
    plain_cfg.mode = Mode::PlainLoop;
    const Result plain = run_loop(plain_cfg);
    CHECK(!g.steering_applied);
    CHECK(g.stats.steered_loops == 0);
    CHECK(same_vec(g.h, plain.h));
}

static void test_trust_region() {
    TaskConfig cfg = retrieval_task();
    const Result r = run_loop(cfg);
    CHECK(r.steer_norm_per_loop.size() == static_cast<size_t>(cfg.loops));
    for (int32_t p = 0; p < cfg.loops; ++p) {
        const double expected =
            std::min(cfg.trust_radius * std::pow(cfg.trust_decay, p), cfg.max_steer_norm);
        CHECK(r.steer_norm_per_loop[static_cast<size_t>(p)] <= expected + 1e-12);
    }
    TaskConfig capped = cfg;
    capped.max_steer_norm = 0.01;
    const Result c = run_loop(capped);
    for (double n : c.steer_norm_per_loop) CHECK(n <= 0.01 + 1e-12);
    CHECK(c.stats.max_steer_norm <= 0.01 + 1e-12);
}

static void test_commit_rules() {
    for (int32_t loops = 1; loops <= 8; ++loops) {
        CHECK(!loop_commits_state(-1, loops));
        for (int32_t p = 0; p < loops; ++p) {
            CHECK(loop_commits_state(p, loops) == (p == loops - 1));
        }
        CHECK(!loop_commits_state(loops, loops));
    }
    CHECK(!loop_safe_for_steering(-1, 4));
    CHECK(loop_safe_for_steering(0, 4));
    CHECK(loop_safe_for_steering(3, 4));
    CHECK(!loop_safe_for_steering(4, 4));

    const TaskConfig cfg = retrieval_task();
    const Result r = run_loop(cfg);
    CHECK(r.commit_loops.size() == 1);
    CHECK(r.commit_loops[0] == cfg.loops - 1);
    CHECK(r.stats.commits == 1);
    CHECK(r.stats.post_commit_mutations == 0);
    CHECK(same_vec(r.persistent, r.h));
}

static void test_unsafe_commit_refused() {
    TaskConfig cfg = retrieval_task();
    cfg.commit_at_final_only = false;
    const Result r = run_loop(cfg);
    CHECK(r.status == Status::RedUnsafeCommit);
    CHECK(r.stats.commits == 0);
    CHECK(r.commit_loops.empty());
    CHECK(!r.steering_applied);
    CHECK(same_vec(r.persistent, std::vector<double>(static_cast<size_t>(cfg.dim), 0.0)));
    CHECK(verify_receipt(r));
}

static void test_constraint_satisfaction() {
    const TaskConfig cfg = constraint_task();
    const ModeComparison cmp = compare_modes(cfg, Mode::PlainLoop, Mode::Steered);
    CHECK(cmp.verdict == Verdict::Improved);
    CHECK(cmp.success_improved);
    CHECK(cmp.constraint_delta > 0.5);
    CHECK(cmp.candidate_result.stats.constraint_violation <= cfg.constraint_tol);
    CHECK(cmp.reference_result.stats.constraint_violation > cfg.constraint_tol);
}

static void test_optimization() {
    const TaskConfig cfg = optimization_task();
    const ModeComparison cmp = compare_modes(cfg, Mode::PlainLoop, Mode::Steered);
    CHECK(cmp.verdict == Verdict::Improved);
    CHECK(cmp.success_improved);
    CHECK(cmp.objective_delta > 0.5);
    CHECK(cmp.candidate_result.stats.objective <
          0.5 * cmp.reference_result.stats.objective);
}

static void test_heun_control() {
    const TaskConfig cfg = retrieval_task();
    TaskConfig heun_cfg = cfg;
    heun_cfg.mode = Mode::HeunPlain;
    TaskConfig plain_cfg = cfg;
    plain_cfg.mode = Mode::PlainLoop;
    const Result heun = run_loop(heun_cfg);
    const Result plain = run_loop(plain_cfg);
    CHECK(heun.stats.core_evals == 2 * cfg.loops);
    CHECK(plain.stats.core_evals == cfg.loops);
    CHECK(!heun.steering_applied);
    CHECK(heun.stats.steered_loops == 0);
    CHECK(verify_receipt(heun));
    CHECK(verify_receipt(plain));
    // Honest parity: no claim that either integrator wins on this fixture.
    const ModeComparison cmp = compare_modes(cfg, Mode::PlainLoop, Mode::HeunPlain);
    CHECK(cmp.verdict == Verdict::Improved || cmp.verdict == Verdict::Parity ||
          cmp.verdict == Verdict::Regressed || cmp.verdict == Verdict::Mixed);
}

static void test_noisy_evidence_regresses() {
    const TaskConfig cfg = evidence_noise_task();
    const ModeComparison cmp = compare_modes(cfg, Mode::PlainLoop, Mode::Steered);
    CHECK(cmp.verdict == Verdict::Regressed);
    CHECK(cmp.residual_delta < 0.0);
    CHECK(!cmp.candidate_not_worse);
    CHECK(!cmp.candidate_result.stats.success);
    CHECK(cmp.summary.find("verdict=regressed") != std::string::npos);
}

static void test_noisy_goal_is_weaker_than_clean() {
    const TaskConfig clean = retrieval_task();
    const ModeComparison clean_cmp = compare_modes(clean, Mode::PlainLoop, Mode::Steered);

    TaskConfig noisy = clean;
    const std::vector<double> noise = {0.9, -1.2, 0.7, -0.8, 1.1, -0.6, 0.5, 1.3};
    for (size_t i = 0; i < noisy.goal.target.size(); ++i) {
        noisy.goal.target[i] += noise[i];
    }
    noisy.eval_target = kTruth;
    noisy.verifier_present = false;
    const ModeComparison noisy_cmp = compare_modes(noisy, Mode::PlainLoop, Mode::Steered);
    CHECK(noisy_cmp.residual_delta < clean_cmp.residual_delta);
    CHECK(!noisy_cmp.candidate_result.stats.success);
}

static void test_evidence_conflict() {
    std::vector<EvidenceClaim> ev = {claim(3, 0.2, 0.9), claim(3, 0.9, 0.9)};
    const EvidenceSummary s = summarize_evidence(ev);
    CHECK(s.status == Status::RedEvidenceConflict);
    CHECK(s.conflicts == 1);
    CHECK(has_note(s, "RED:evidence-conflict"));

    TaskConfig cfg = retrieval_task();
    cfg.evidence = ev;
    const Result r = run_loop(cfg);
    CHECK(r.status == Status::RedEvidenceConflict);
    CHECK(!r.steering_applied);
    CHECK(r.stats.steered_loops == 0);
    for (double n : r.steer_norm_per_loop) CHECK(n == 0.0);
    TaskConfig plain_cfg = cfg;
    plain_cfg.mode = Mode::PlainLoop;
    const Result plain = run_loop(plain_cfg);
    CHECK(same_vec(r.h, plain.h));
    CHECK(verify_receipt(r));
}

static void test_evidence_missing() {
    TaskConfig cfg = retrieval_task();
    cfg.evidence.clear();
    const Result required = run_loop(cfg);
    CHECK(required.status == Status::NoDataEvidenceMissing);
    CHECK(!required.steering_applied);
    CHECK(has_note(required, "NODATA:evidence-missing"));

    cfg.require_evidence = false;
    const Result optional = run_loop(cfg);
    CHECK(!status_red(optional.status));
    CHECK(has_note(optional, "NODATA:evidence-missing"));
    CHECK(optional.steering_applied); // goal steering continues, honestly labelled

    TaskConfig empty = cfg;
    empty.goal.target.clear();
    empty.require_evidence = false;
    const Result nothing = run_loop(empty);
    CHECK(nothing.status == Status::NoDataEvidenceMissing);
}

static void test_evidence_quarantined() {
    TaskConfig cfg = retrieval_task();
    cfg.evidence = {claim(0, 0.5, 0.9)};
    cfg.evidence[0].quarantined = true;
    const EvidenceSummary s = summarize_evidence(cfg.evidence);
    CHECK(s.status == Status::NoDataEvidenceQuarantined);
    CHECK(s.quarantined == 1);
    CHECK(s.accepted == 0);
    const Result r = run_loop(cfg);
    CHECK(r.status == Status::NoDataEvidenceQuarantined);
    CHECK(!r.steering_applied);
}

static void test_evidence_poisoned() {
    EvidenceClaim bad = claim(0, 0.5, 0.9);
    bad.claimed_sha256 ^= 0x1ull;
    const EvidenceSummary s = summarize_evidence({bad});
    CHECK(s.status == Status::RedEvidencePoisoned);
    CHECK(s.poisoned == 1);

    TaskConfig cfg = retrieval_task();
    cfg.evidence = {bad};
    const Result r = run_loop(cfg);
    CHECK(r.status == Status::RedEvidencePoisoned);
    CHECK(!r.steering_applied);
    CHECK(verify_receipt(r));

    EvidenceClaim nan_claim = claim(1, 0.5, 0.9);
    nan_claim.value = std::nan("");
    CHECK(summarize_evidence({nan_claim}).status == Status::RedEvidencePoisoned);
    cfg.evidence = {nan_claim};
    const Result n = run_loop(cfg);
    CHECK(n.status == Status::NoDataNonFinite); // config validation fails closed
    CHECK(verify_receipt(n));
}

static void test_evidence_digest_sensitivity() {
    const EvidenceClaim a = claim(1, 0.25, 0.5);
    EvidenceClaim b = a;
    const std::string da = summarize_evidence({a}).digest;
    CHECK(da == summarize_evidence({a}).digest);
    b.value = 0.2500001;
    CHECK(da != summarize_evidence({b}).digest);
    b = a;
    b.quarantined = true;
    CHECK(da != summarize_evidence({b}).digest);
}

static void test_invalid_configs() {
    struct Case {
        const char * name;
        Status expected;
        TaskConfig cfg;
    };
    std::vector<Case> cases;
    {
        TaskConfig c = retrieval_task();
        c.dim = 0;
        cases.push_back({"dim-zero", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.loops = 0;
        cases.push_back({"loops-zero", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.dim = kHardMaxDim + 1;
        cases.push_back({"dim-too-big", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.loops = kHardMaxLoops + 1;
        cases.push_back({"loops-too-big", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.alpha = 0.0;
        cases.push_back({"alpha-zero", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.momentum = 1.0;
        cases.push_back({"momentum-one", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.trust_radius = 0.0;
        cases.push_back({"trust-zero", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.goal.curvature = std::vector<double>(static_cast<size_t>(c.dim), 0.0);
        cases.push_back({"curvature-zero", Status::NoDataInvalidConfig, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.initial = {1.0};
        cases.push_back({"initial-shape", Status::NoDataShapeMismatch, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.goal.target = {1.0, 2.0};
        cases.push_back({"target-shape", Status::NoDataShapeMismatch, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.goal.constraint_rows = 2;
        c.goal.constraint_matrix = {1.0};
        cases.push_back({"constraint-shape", Status::NoDataShapeMismatch, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.goal.target[0] = std::nan("");
        cases.push_back({"target-nan", Status::NoDataNonFinite, c});
    }
    {
        TaskConfig c = retrieval_task();
        c.evidence.resize(static_cast<size_t>(kMaxEvidence) + 1);
        cases.push_back({"evidence-too-many", Status::NoDataInvalidConfig, c});
    }

    for (const Case & tc : cases) {
        const Result r = run_loop(tc.cfg);
        if (r.status != tc.expected) {
            std::printf("  case %s: got %s expected %s\n", tc.name,
                        status_reason(r.status), status_reason(tc.expected));
        }
        CHECK(r.status == tc.expected);
        CHECK(r.stats.loops == 0);
        CHECK(r.commit_loops.empty());
        CHECK(verify_receipt(r));
        CHECK(same_vec(r.h, r.persistent));
    }
}

static void test_sanitize_and_limits() {
    TaskConfig c = retrieval_task();
    c.loops = 1000;
    c.dim = 0;
    c.momentum = 5.0;
    c.alpha = -1.0;
    c.trust_radius = 0.0;
    c.commit_at_final_only = false;
    const TaskConfig s = sanitize_config(c);
    CHECK(s.loops == kHardMaxLoops);
    CHECK(s.dim == 1);
    CHECK(s.momentum <= 0.999);
    CHECK(s.alpha > 0.0);
    CHECK(s.trust_radius > 0.0);
    CHECK(s.commit_at_final_only);
    CHECK(s.min_trust_radius <= s.trust_radius);

    TaskConfig v = retrieval_task();
    CHECK(validate_config(v) == Status::Ok);
    CHECK(std::string(config_reason(v)) == "OK");
    v.loops = 0;
    CHECK(validate_config(v) == Status::NoDataInvalidConfig);
}

static void test_verifier_absence_note() {
    TaskConfig cfg = retrieval_task();
    cfg.verifier_present = false;
    const Result r = run_loop(cfg);
    CHECK(has_note(r, "NODATA:verifier-missing"));
    CHECK(!status_red(r.status));

    TaskConfig plain_cfg = cfg;
    plain_cfg.mode = Mode::PlainLoop;
    const Result plain = run_loop(plain_cfg);
    CHECK(!has_note(plain, "NODATA:verifier-missing"));
}

static void test_phase_period_and_warmup() {
    TaskConfig cfg = retrieval_task();
    cfg.warmup = 2;
    cfg.phase_period = 3;
    const Result r = run_loop(cfg);
    CHECK(r.stats.steered_loops == 4); // p = 2, 5, 8, 11
    for (int32_t p = 0; p < cfg.loops; ++p) {
        const bool active = p >= 2 && ((p - 2) % 3) == 0;
        if (!active) CHECK(r.steer_norm_per_loop[static_cast<size_t>(p)] == 0.0);
        else CHECK(r.steer_norm_per_loop[static_cast<size_t>(p)] > 0.0);
    }
}

static void test_phase_only_is_content_free() {
    TaskConfig cfg = retrieval_task();
    cfg.mode = Mode::PhaseOnly;
    const Result r = run_loop(cfg);
    CHECK(verify_receipt(r));
    for (int32_t p = 0; p < cfg.loops; ++p) {
        const double radius =
            std::min(cfg.trust_radius * std::pow(cfg.trust_decay, p), cfg.max_steer_norm);
        if (p < cfg.warmup) CHECK(r.steer_norm_per_loop[static_cast<size_t>(p)] == 0.0);
        else CHECK_NEAR(r.steer_norm_per_loop[static_cast<size_t>(p)], radius, 1e-12);
    }
    TaskConfig plain_cfg = cfg;
    plain_cfg.mode = Mode::PlainLoop;
    const Result plain = run_loop(plain_cfg);
    CHECK(!same_vec(r.h, plain.h));
}

static void test_divergence_guard() {
    TaskConfig cfg = retrieval_task();
    cfg.divergence_limit = 1.0; // h grows past 1 quickly under steering
    cfg.max_steer_norm = 100.0;
    cfg.trust_radius = 50.0;
    cfg.min_trust_radius = 10.0;
    cfg.trust_decay = 1.0;
    const Result r = run_loop(cfg);
    CHECK(r.status == Status::RedDiverged);
    CHECK(has_note(r, "RED:diverged"));
    CHECK(r.commit_loops.empty());
    CHECK(r.stats.commits == 0);
    CHECK(verify_receipt(r));
}

static void test_modes_change_receipts() {
    const TaskConfig cfg = retrieval_task();
    const Result steered = run_loop(cfg);
    TaskConfig other = cfg;
    other.mode = Mode::RandomSteer;
    const Result random = run_loop(other);
    CHECK(steered.receipt_sha256 != random.receipt_sha256);
    CHECK(verify_receipt(steered));
    CHECK(verify_receipt(random));
}

int main() {
    test_metadata();
    test_sha256();
    test_determinism_and_receipt();
    test_tamper_detection();
    test_retrieval_improves();
    test_matched_controls();
    test_random_steer_norm_matched();
    test_gate_ablations();
    test_trust_region();
    test_commit_rules();
    test_unsafe_commit_refused();
    test_constraint_satisfaction();
    test_optimization();
    test_heun_control();
    test_noisy_evidence_regresses();
    test_noisy_goal_is_weaker_than_clean();
    test_evidence_conflict();
    test_evidence_missing();
    test_evidence_quarantined();
    test_evidence_poisoned();
    test_evidence_digest_sensitivity();
    test_invalid_configs();
    test_sanitize_and_limits();
    test_verifier_absence_note();
    test_phase_period_and_warmup();
    test_phase_only_is_content_free();
    test_divergence_guard();
    test_modes_change_receipts();

    std::printf("loop_latent_steer checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
