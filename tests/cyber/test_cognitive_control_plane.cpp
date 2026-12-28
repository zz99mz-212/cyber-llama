// Standalone C++17 unit tests for cyber_llama::cognitive_control.
// SYNTHETIC fixtures only: mock mechanisms/verifiers exercise deterministic
// controller logic, not live models. Classical CPU prototype; no quantum claim.

#include "cyber_llama/cognitive_control_plane.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <utility>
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

using namespace cyber_llama;
using namespace cyber_llama::cognitive_control;

verifier_cascade::VerifierDescriptor make_desc(const std::string & id,
                                               const std::string & plane,
                                               const std::string & owner,
                                               double cost,
                                               verifier_cascade::IndependenceClass ind,
                                               uint32_t det, uint32_t spec,
                                               uint32_t trials) {
    verifier_cascade::VerifierDescriptor d;
    d.id = id;
    d.plane = plane;
    d.code_sha256 = verifier_cascade::sha256_hex("synthetic-code:" + id);
    d.owner_id = owner;
    d.independence = ind;
    d.cost = cost;
    d.detection = static_cast<double>(det) / static_cast<double>(trials);
    d.specificity = static_cast<double>(spec) / static_cast<double>(trials);
    d.calibration.positive_trials = trials;
    d.calibration.detected_positives = det;
    d.calibration.negative_trials = trials;
    d.calibration.true_negatives = spec;
    d.pass_threshold = 0.5;
    return d;
}

verifier_cascade::CascadePolicy make_policy() {
    verifier_cascade::CascadePolicy p;
    p.prefilter_ids = {"pre.syntax"};
    p.judge_id = "judge.semantic";
    p.require_independent_judge = true;
    p.min_judge_independence = verifier_cascade::IndependenceClass::Independent;
    p.min_calibration_trials = 200;
    p.min_detection = 0.60;
    p.min_specificity = 0.80;
    p.ambiguity_margin = 0.05;
    p.family_alpha = 0.05;
    p.max_false_alarm_budget = 0.30;
    p.miss_budget = 0.10;
    p.dependency_penalty = 0.75;
    p.max_total_cost = 5.0;
    p.error_control = verifier_cascade::ErrorControl::ClopperPearsonBonferroni;
    return p;
}

struct MockCtx {
    std::map<Mechanism, MechanismOutput> first;
    std::map<std::pair<Mechanism, uint32_t>, MechanismOutput> by_attempt;
    std::string right_answer = "right";
    bool judge_accept_all = false;
    bool judge_reject_all = false;
    bool judge_self_owned = false;
    bool verify_fail = false;
    bool selfgrade_fail = false;
    double self_score = 0.9;
    bool self_use_independent = false;
    uint32_t mechanism_calls = 0;
    uint32_t verify_calls = 0;
    uint32_t selfgrade_calls = 0;
    uint32_t tool_mechanism_calls = 0;
    bool over_budget_output = false;
    bool invalid_confidence = false;
    bool tool_use_on_direct = false;
    uint64_t next_bytes = 0;
};

bool mock_mechanism(void * user, const MechanismRequest & in,
                    MechanismOutput & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->mechanism_calls += 1u;
    if (in.mechanism == Mechanism::AcquireEvidence) {
        c->tool_mechanism_calls += 1u;
    }
    auto it = c->by_attempt.find({in.mechanism, in.attempt});
    if (it != c->by_attempt.end()) {
        out = it->second;
    } else {
        auto it2 = c->first.find(in.mechanism);
        if (it2 != c->first.end()) {
            out = it2->second;
        } else {
            out = MechanismOutput{};
            out.kind = OutcomeKind::NoData;
            out.status_token = "NODATA:mechanism-unavailable";
            return true;
        }
    }
    if (c->over_budget_output) out.cost_units = 999.0;
    if (c->invalid_confidence) out.confidence = std::numeric_limits<double>::quiet_NaN();
    if (c->tool_use_on_direct && in.mechanism == Mechanism::Direct) {
        out.tool_calls = 1u;
        out.tool_used = true;
    }
    return true;
}

bool mock_verify(void * user, const VerifyRequest & in, VerifyResult & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->verify_calls += 1u;
    if (c->verify_fail) return false;
    const uint32_t trials = 400u;
    auto pre = make_desc("pre.syntax", "syntax", "judge.prefilter", 0.25,
                         verifier_cascade::IndependenceClass::SharedPipeline,
                         328u, 368u, trials);
    auto judge = make_desc(
        "judge.semantic", "semantic",
        c->judge_self_owned ? in.producer_id : "judge.independent", 0.5,
        verifier_cascade::IndependenceClass::Independent, 352u, 380u, trials);
    out.descriptors = {pre, judge};
    out.policy = make_policy();
    double pre_score = 0.9;
    double judge_score = 0.08;
    if (c->judge_accept_all) judge_score = 0.92;
    if (c->judge_reject_all) judge_score = 0.08;
    if (!c->judge_accept_all && !c->judge_reject_all) {
        judge_score = in.answer == c->right_answer ? 0.92 : 0.08;
    }
    const std::string cand_sha = verifier_cascade::sha256_hex(in.answer);
    verifier_cascade::Observation op;
    op.verifier_id = pre.id;
    op.candidate_sha256 = cand_sha;
    op.code_sha256 = pre.code_sha256;
    op.status = verifier_cascade::ObservationStatus::Scored;
    op.score = pre_score;
    verifier_cascade::Observation oj;
    oj.verifier_id = judge.id;
    oj.candidate_sha256 = cand_sha;
    oj.code_sha256 = judge.code_sha256;
    oj.status = verifier_cascade::ObservationStatus::Scored;
    oj.score = judge_score;
    out.observations = {op, oj};
    out.bytes = 32u;
    return true;
}

bool mock_self_grade(void * user, const VerifyRequest & in,
                     SelfGradeResult & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->selfgrade_calls += 1u;
    out = SelfGradeResult{};
    if (c->selfgrade_fail) return false;
    out.ok = true;
    out.score = c->self_score;
    out.cost_units = 0.5;
    out.bytes = 16u;
    out.reason = "synthetic-self-grade";
    (void)in;
    return true;
}

MechanismOutput ans(const std::string & answer, double conf, double cost) {
    MechanismOutput o;
    o.kind = OutcomeKind::Answer;
    o.status_token = "OK:answer";
    o.answer = answer;
    o.confidence = conf;
    o.cost_units = cost;
    o.bytes = 48u;
    return o;
}

MechanismOutput abstain(const std::string & token, double cost) {
    MechanismOutput o;
    o.kind = OutcomeKind::Abstain;
    o.status_token = token;
    o.confidence = 0.2;
    o.cost_units = cost;
    o.bytes = 40u;
    return o;
}

MockCtx base_ctx() {
    MockCtx c;
    c.first[Mechanism::Direct] = ans("wrong", 0.88, 1.0);
    c.first[Mechanism::SymbolicDeduce] = ans("right", 0.90, 3.0);
    c.first[Mechanism::AcquireEvidence] = abstain("ABSTAIN:conflict", 3.0);
    c.first[Mechanism::Consensus] = ans("right", 0.70, 2.0);
    c.first[Mechanism::Refine] = ans("right", 0.80, 2.0);
    return c;
}

TaskRequest make_req(const std::string & id, const std::string & fam,
                     uint32_t diff) {
    TaskRequest r;
    r.task_id = id;
    r.family_hint = fam;
    r.difficulty = diff;
    r.question = "synthetic question for " + id;
    return r;
}

HaltCalibrationSample hs(double u, bool correct) {
    HaltCalibrationSample s;
    s.signals.entropy = 0.1;
    s.signals.margin = 0.9;
    s.signals.flatness = 0.1;
    s.signals.residual = 0.0;
    s.signals.verifier = 0.9;
    s.signals.verifier_present = true;
    if (!correct) {
        s.signals.entropy = 0.9;
        s.signals.margin = 0.1;
        s.signals.flatness = 0.9;
        s.signals.residual = 0.0;
        s.signals.verifier = 0.1;
    }
    (void)u;
    s.correct = correct;
    return s;
}

void test_labels_and_config() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(scope_note()).find("synthetic") != std::string::npos);
    CHECK(std::string(scope_note()).find("no ") != std::string::npos);
    CHECK(std::string(policy_name(Policy::AdaptiveVerifierGated)) ==
          "adaptive_verifier_gated");
    CHECK(std::string(mechanism_name(Mechanism::SymbolicDeduce)) ==
          "symbolic_deduce");
    CHECK(!policy_valid(static_cast<Policy>(99)));
    CHECK(!mechanism_valid(static_cast<Mechanism>(99)));
    CHECK(!outcome_kind_valid(static_cast<OutcomeKind>(99)));

    Config c = default_config();
    std::string why;
    CHECK(validate_config(c, &why));
    const std::string d1 = config_digest(c);
    const std::string d2 = config_digest(c);
    CHECK(d1 == d2);
    CHECK(d1.size() == 64u);
    Config c2 = c;
    c2.policy = Policy::AlwaysPass;
    CHECK(config_digest(c2) != d1);

    Config bad = default_config();
    bad.policy = static_cast<Policy>(99);
    CHECK(!validate_config(bad, &why));
    bad = default_config();
    bad.budget.max_cost_units = 0.0;
    CHECK(!validate_config(bad, &why));
    bad = default_config();
    bad.policy = Policy::StaticPolicy;
    bad.static_order.clear();
    CHECK(!validate_config(bad, &why));
    bad = default_config();
    bad.policy = Policy::BudgetMatchedNoToolNoVerifier;
    bad.no_tool_order.clear();
    CHECK(!validate_config(bad, &why));
    bad = default_config();
    bad.producer_id.clear();
    CHECK(!validate_config(bad, &why));
    bad = default_config();
    bad.use_adaptive_halt = true;
    bad.halt_config.max_hops = 2;
    CHECK(!validate_config(bad, &why));
    bad = default_config();
    bad.adaptive_order.push_back(static_cast<Mechanism>(77));
    CHECK(!validate_config(bad, &why));
}

void test_adaptive_escalation_and_receipt() {
    Config cfg = default_config();
    cfg.adaptive_order = {Mechanism::Direct, Mechanism::SymbolicDeduce};
    cfg.budget.max_cost_units = 6.0;
    CHECK(validate_config(cfg));
    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    cb.self_grade = &mock_self_grade;
    const TaskRequest req = make_req("adaptive-1", "multi_hop", 2u);

    MockCtx ctx = base_ctx();
    cb.user = &ctx;
    Result r = run_controller(req, cfg, cb);
    CHECK(r.accepted && !r.abstained);
    CHECK(r.answer == "right");
    CHECK(r.status_token == "OK:verified-judge");
    CHECK(r.mechanism_calls == 2u);
    CHECK(r.verifier_calls == 2u);
    CHECK(r.tool_calls == 0u);
    CHECK(std::fabs(r.total_cost_units - 5.5) < 1.0e-9);
    CHECK(r.total_bytes == 160u);
    CHECK(r.steps.size() == 2u);
    CHECK(r.steps[0].mechanism == Mechanism::Direct);
    CHECK(!r.steps[0].verified_ok && !r.steps[0].accepted);
    CHECK(r.steps[0].gate_status.find("RED") != std::string::npos);
    CHECK(r.steps[0].cascade_receipt_sha256.size() == 64u);
    CHECK(r.steps[1].mechanism == Mechanism::SymbolicDeduce);
    CHECK(r.steps[1].verified_ok && r.steps[1].accepted);
    CHECK(r.steps[1].independent_judge_gate_passed);
    CHECK(verify_result_receipt(r));

    MockCtx ctx2 = base_ctx();
    cb.user = &ctx2;
    Result r2 = run_controller(req, cfg, cb);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(r2.receipt_canonical == r.receipt_canonical);
    CHECK(verify_result_receipt(r2));

    // Selective verification: high-confidence SymbolicDeduce skips cascade.
    {
        Config skip_cfg = cfg;
        skip_cfg.verify_skip_thresholds[Mechanism::SymbolicDeduce] = 0.85;
        MockCtx sctx = base_ctx();
        Callbacks scb = cb;
        scb.user = &sctx;
        const Result sr = run_controller(req, skip_cfg, scb);
        CHECK(sr.accepted && sr.answer == "right");
        CHECK(sr.status_token == "OK:confidence-certified-skip");
        CHECK(sr.verifier_calls == 1u); // direct was still cascade-gated
        CHECK(sr.steps.size() == 2u);
        CHECK(sr.steps[1].gate_kind == "confidence_skip");
        CHECK(!sr.steps[1].gate_called);
        CHECK(!sr.steps[1].independent_judge_gate_passed);
        CHECK(sr.steps[1].accepted);
        CHECK(verify_result_receipt(sr));
    }

    Result tampered = r;
    tampered.answer = "tampered";
    std::string why;
    CHECK(!verify_result_receipt(tampered, &why));
    tampered = r;
    tampered.total_cost_units += 1.0;
    CHECK(!verify_result_receipt(tampered, &why));
    tampered = r;
    tampered.receipt_sha256[0] = tampered.receipt_sha256[0] == 'a' ? 'b' : 'a';
    CHECK(!verify_result_receipt(tampered, &why));
}

void test_independence_tamper_fail_closed() {
    Config cfg = default_config();
    cfg.adaptive_order = {Mechanism::Direct};
    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    MockCtx ctx = base_ctx();
    ctx.judge_self_owned = true;
    cb.user = &ctx;
    const Result r = run_controller(make_req("tamper-1", "multi_hop", 1u), cfg, cb);
    CHECK(!r.accepted && r.abstained);
    CHECK(r.answer.empty());
    CHECK(r.status_token == "ABSTAIN:no-verified-answer");
    CHECK(r.steps.size() == 1u);
    CHECK(!r.steps[0].independent_judge_gate_passed);
    CHECK_MSG(r.steps[0].gate_status.find("TAMPER:producer-is-judge") !=
                  std::string::npos,
              r.steps[0].gate_status);
    CHECK(!r.steps[0].accepted);
    CHECK(verify_result_receipt(r));
}

void test_controls_plain_always_selfgrade() {
    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    cb.self_grade = &mock_self_grade;
    const TaskRequest req = make_req("controls-1", "tool_evidence", 2u);

    {
        Config cfg = default_config();
        cfg.policy = Policy::PlainSinglePass;
        MockCtx ctx = base_ctx();
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(r.accepted && r.answer == "wrong");
        CHECK(r.status_token == "OK:single-pass-unverified");
        CHECK(r.verifier_calls == 0u);
        CHECK(ctx.verify_calls == 0u);
        CHECK(std::fabs(r.total_cost_units - 1.0) < 1.0e-9);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.policy = Policy::AlwaysPass;
        cfg.adaptive_order = {Mechanism::Direct, Mechanism::SymbolicDeduce};
        MockCtx ctx = base_ctx();
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(r.accepted && r.answer == "wrong");
        CHECK(r.status_token == "OK:always-pass-unverified");
        CHECK(r.verifier_calls == 0u);
        CHECK(ctx.verify_calls == 0u);
        CHECK(r.steps.size() == 1u);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.policy = Policy::SelfGradedVerifier;
        cfg.adaptive_order = {Mechanism::Direct, Mechanism::SymbolicDeduce};
        MockCtx ctx = base_ctx();
        ctx.self_score = 0.9;
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(r.accepted && r.answer == "wrong");
        CHECK(r.status_token == "OK:self-graded");
        CHECK(r.verifier_calls == 1u);
        CHECK(ctx.verify_calls == 0u);
        CHECK(ctx.selfgrade_calls == 1u);
        CHECK(!r.steps[0].independent_judge_gate_passed);
        CHECK(r.steps[0].gate_kind == "self_grade");
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.policy = Policy::SelfGradedVerifier;
        cfg.adaptive_order = {Mechanism::Direct, Mechanism::SymbolicDeduce};
        MockCtx ctx = base_ctx();
        ctx.self_score = 0.1;
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.mechanism_calls == 2u);
        CHECK(r.verifier_calls == 2u);
        CHECK(ctx.verify_calls == 0u);
        CHECK(verify_result_receipt(r));
    }
}

void test_explicit_abstain_and_budget() {
    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    {
        Config cfg = default_config();
        cfg.adaptive_order = {Mechanism::Direct, Mechanism::AcquireEvidence};
        MockCtx ctx = base_ctx();
        cb.user = &ctx;
        const Result r =
            run_controller(make_req("abstain-1", "contradiction_abstention", 2u),
                           cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.answer.empty());
        CHECK(r.status_token == "ABSTAIN:conflict");
        CHECK(r.mechanism_calls == 2u);
        CHECK(r.verifier_calls == 1u);
        CHECK(std::fabs(r.total_cost_units - 4.75) < 1.0e-9);
        CHECK(r.steps.size() == 2u);
        CHECK(r.steps[1].outcome == OutcomeKind::Abstain);
        CHECK(r.steps[1].abstained);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.adaptive_order = {Mechanism::Direct, Mechanism::SymbolicDeduce};
        MockCtx ctx = base_ctx();
        ctx.over_budget_output = true;
        cb.user = &ctx;
        const Result r = run_controller(make_req("budget-1", "multi_hop", 1u),
                                        cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.budget_exhausted);
        CHECK(r.status_token == "NODATA:budget-exhausted");
        CHECK(std::fabs(r.total_cost_units) < 1.0e-12);
        CHECK(r.steps.size() == 1u);
        CHECK(r.steps[0].status_token == "RED:budget-violation");
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.adaptive_order = {Mechanism::Direct};
        cfg.budget.max_bytes = 50u;
        MockCtx ctx = base_ctx();
        cb.user = &ctx;
        const Result r = run_controller(make_req("bytes-1", "multi_hop", 1u),
                                        cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.budget_exhausted);
        CHECK(r.total_bytes <= cfg.budget.max_bytes);
        CHECK(r.steps.size() == 1u);
        CHECK(r.steps[0].gate_status == "RED:verifier-bytes-over-budget");
        CHECK(verify_result_receipt(r));
    }
}

void test_best_safe_loop_and_budget_matched() {
    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    const TaskRequest req = make_req("loop-1", "long_horizon_state", 2u);
    {
        Config cfg = default_config();
        cfg.policy = Policy::BestSafeLoop;
        cfg.budget.max_loop_rounds = 3u;
        MockCtx ctx = base_ctx();
        ctx.by_attempt[{Mechanism::Refine, 0u}] = ans("wrong", 0.3, 1.0);
        ctx.by_attempt[{Mechanism::Refine, 1u}] = ans("right", 0.8, 1.0);
        ctx.by_attempt[{Mechanism::Refine, 2u}] = ans("wrong2", 0.4, 1.0);
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(r.accepted && r.answer == "right");
        CHECK(r.status_token == "OK:best-safe-loop-unverified");
        CHECK(r.loop_rounds == 3u);
        CHECK(r.mechanism_calls == 3u);
        CHECK(r.verifier_calls == 0u);
        CHECK(ctx.verify_calls == 0u);
        CHECK(std::fabs(r.total_cost_units - 3.0) < 1.0e-9);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.policy = Policy::BudgetMatchedNoToolNoVerifier;
        cfg.no_tool_order = {Mechanism::Direct, Mechanism::Consensus,
                             Mechanism::Refine};
        MockCtx ctx = base_ctx();
        ctx.first[Mechanism::Direct] = ans("wrong", 0.88, 1.0);
        ctx.first[Mechanism::Consensus] = ans("right", 0.70, 2.0);
        ctx.first[Mechanism::Refine] = ans("right", 0.80, 2.0);
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(r.accepted);
        CHECK(r.answer == "wrong"); // highest confidence, no judge
        CHECK(r.status_token == "OK:budget-matched-unverified");
        CHECK(r.verifier_calls == 0u);
        CHECK(r.tool_calls == 0u);
        CHECK(ctx.tool_mechanism_calls == 0u);
        CHECK(ctx.verify_calls == 0u);
        CHECK(r.total_cost_units <= cfg.budget.max_cost_units + 1.0e-9);
        CHECK(r.mechanism_calls == 4u);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.policy = Policy::BudgetMatchedNoToolNoVerifier;
        cfg.no_tool_order = {Mechanism::Direct};
        MockCtx ctx = base_ctx();
        ctx.tool_use_on_direct = true;
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.status_token == "RED:tool-use-forbidden");
        CHECK(verify_result_receipt(r));
    }
}

void test_adaptive_halt_gate() {
    Config cfg = default_config();
    cfg.policy = Policy::AdaptiveVerifierGated;
    cfg.adaptive_order = {Mechanism::SymbolicDeduce};
    cfg.budget.max_mechanism_calls = 8u;
    cfg.use_adaptive_halt = true;
    cfg.halt_config.min_hops = 1u;
    cfg.halt_config.max_hops = 8u;
    cfg.halt_config.target_risk = 0.10;
    cfg.halt_config.risk_delta = 0.5;
    cfg.halt_config.min_calibration_samples = 128u;
    cfg.halt_config.max_calibration_samples = 256u;
    cfg.halt_config.min_accepted_samples = 8u;
    cfg.halt_config.min_calibration_coverage = 0.3;
    cfg.halt_config.learning_rate = 1.0e-4;
    cfg.halt_config.max_temperature_step = 1.0e-4;
    cfg.halt_config.max_bias_step = 1.0e-4;
    cfg.halt_config.weights.input_gain = 8.0;
    for (int i = 0; i < 200; ++i) {
        cfg.halt_calibration.push_back(hs(0.0, i < 120));
    }
    CHECK(validate_config(cfg));

    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    const TaskRequest req = make_req("halt-1", "multi_hop", 2u);
    {
        MockCtx ctx = base_ctx();
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(r.halt_gate_enabled);
        CHECK(r.halt_gate_calibrated);
        CHECK(r.accepted && r.answer == "right");
        CHECK(r.status_token == "OK:verified-judge-halted");
        CHECK(r.steps.size() == 1u);
        CHECK(r.steps[0].gate_kind == "cascade+halt");
        CHECK(verify_result_receipt(r));
    }
    {
        Config uncal = cfg;
        uncal.halt_calibration.clear();
        MockCtx ctx = base_ctx();
        cb.user = &ctx;
        const Result r = run_controller(req, uncal, cb);
        CHECK(r.halt_gate_enabled);
        CHECK(!r.halt_gate_calibrated);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps.size() == 1u);
        CHECK(r.steps[1 - 1].gate_status.find("NODATA:halt-uncalibrated") !=
              std::string::npos);
        CHECK(verify_result_receipt(r));
    }
}

void test_static_random_and_invalid_outputs() {
    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    const TaskRequest req = make_req("mix-1", "multi_hop", 2u);
    {
        Config cfg = default_config();
        cfg.policy = Policy::StaticPolicy;
        cfg.adaptive_order = {Mechanism::Direct};
        cfg.family_orders["multi_hop"] = {Mechanism::Direct};
        cfg.static_order = {Mechanism::Consensus, Mechanism::Direct};
        MockCtx ctx = base_ctx();
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(r.accepted && r.answer == "right");
        CHECK(r.steps.size() == 1u);
        CHECK(r.steps[0].mechanism == Mechanism::Consensus);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.policy = Policy::RandomSeeded;
        cfg.seed = 0x123456789abcdef0ULL;
        cfg.budget.max_cost_units = 4.0;
        MockCtx ctx1 = base_ctx();
        cb.user = &ctx1;
        const Result r1 = run_controller(req, cfg, cb);
        MockCtx ctx2 = base_ctx();
        cb.user = &ctx2;
        const Result r2 = run_controller(req, cfg, cb);
        CHECK(r1.receipt_sha256 == r2.receipt_sha256);
        CHECK(r1.mechanism_calls <= cfg.budget.max_mechanism_calls);
        CHECK(r1.total_cost_units <= cfg.budget.max_cost_units + 1.0e-9);
        CHECK(verify_result_receipt(r1));
    }
    {
        Config cfg = default_config();
        cfg.adaptive_order = {Mechanism::Direct, Mechanism::SymbolicDeduce};
        MockCtx ctx = base_ctx();
        ctx.invalid_confidence = true;
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps.size() == 2u);
        CHECK(r.steps[0].status_token == "RED:invalid-confidence");
        CHECK(r.steps[1].status_token == "RED:invalid-confidence");
        CHECK(std::fabs(r.total_cost_units) < 1.0e-12);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        cfg.adaptive_order = {Mechanism::Direct, Mechanism::SymbolicDeduce};
        MockCtx ctx = base_ctx();
        ctx.verify_fail = true;
        cb.user = &ctx;
        const Result r = run_controller(req, cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.verifier_calls == 2u);
        CHECK(r.steps.size() == 2u);
        CHECK(r.steps[0].gate_status == "NODATA:verify-callback-failed");
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = default_config();
        Callbacks nocb;
        nocb.mechanism = nullptr;
        const Result r = run_controller(req, cfg, nocb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.status_token == "NODATA:mechanism-callback-missing");
        CHECK(verify_result_receipt(r));
    }
}

} // namespace

int main() {
    test_labels_and_config();
    test_adaptive_escalation_and_receipt();
    test_independence_tamper_fail_closed();
    test_controls_plain_always_selfgrade();
    test_explicit_abstain_and_budget();
    test_best_safe_loop_and_budget_matched();
    test_adaptive_halt_gate();
    test_static_random_and_invalid_outputs();
    std::printf("cognitive_control_plane tests: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
