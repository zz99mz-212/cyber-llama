// Standalone C++17 unit tests / cutwires for Phase-2 cognitive control plane.
// SYNTHETIC fixtures only; deterministic classical CPU; no live-model claim.

#include "cyber_llama/cognitive_control_phase2.hpp"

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
using namespace cyber_llama::cognitive_control_phase2;

struct MockCtx {
    std::map<Mechanism, MechanismOutput> first;
    std::map<std::pair<Mechanism, uint32_t>, MechanismOutput> by_attempt;
    std::map<std::string, double> verify_score{{"pre.verifier", 0.9},
                                               {"judge.verifier", 0.9},
                                               {"deep.verifier", 0.9}};
    std::map<std::string, double> verify_cost{{"pre.verifier", 0.2},
                                              {"judge.verifier", 0.5},
                                              {"deep.verifier", 0.7}};
    std::map<std::string, double> verify_owner_mode; // 0 default
    bool verify_fail = false;
    bool verify_abstain = false;
    bool verify_bad_id = false;
    bool verify_bad_score = false;
    bool verify_bad_cost = false;
    bool verify_shared_owner = false;
    uint8_t verify_rank = 2;
    bool self_fail = false;
    double self_score = 0.9;
    double self_cost = 0.2;
    bool self_bad_score = false;
    bool self_ok = true;
    uint32_t mechanism_calls = 0;
    uint32_t verify_calls = 0;
    uint32_t self_calls = 0;
    bool mechanism_cb_fail = false;
    bool mechanism_invalid_kind = false;
    bool mechanism_invalid_conf = false;
    bool mechanism_tool_on_direct = false;
    bool mechanism_over_budget = false;
    std::string verify_score_status;
};

MechanismOutput answer_out(const std::string & ans = "right",
                           double conf = 0.9, double cost = 1.0,
                           uint64_t bytes = 64) {
    MechanismOutput o;
    o.kind = OutcomeKind::Answer;
    o.status_token = "OK:synthetic";
    o.answer = ans;
    o.confidence = conf;
    o.cost_units = cost;
    o.bytes = bytes;
    return o;
}

MechanismOutput nodata_out() {
    MechanismOutput o;
    o.kind = OutcomeKind::NoData;
    o.status_token = "NODATA:synthetic-unavailable";
    return o;
}

bool mock_mechanism(void * user, const MechanismRequest & in,
                    MechanismOutput & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->mechanism_calls += 1u;
    if (c->mechanism_cb_fail) return false;
    auto it = c->by_attempt.find({in.mechanism, in.attempt});
    if (it != c->by_attempt.end()) {
        out = it->second;
    } else {
        auto it2 = c->first.find(in.mechanism);
        if (it2 != c->first.end()) out = it2->second;
        else out = nodata_out();
    }
    if (c->mechanism_invalid_kind) {
        out.kind = static_cast<OutcomeKind>(99);
    }
    if (c->mechanism_invalid_conf) out.confidence = 1.5;
    if (c->mechanism_over_budget) out.cost_units = 999.0;
    if (c->mechanism_tool_on_direct && in.mechanism == Mechanism::Direct) {
        out.tool_calls = 1u;
        out.tool_used = true;
    }
    return true;
}

bool mock_verify(void * user, const VerifyRequest & in, VerifyResult & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->verify_calls += 1u;
    if (c->verify_fail) return false;
    out = VerifyResult{};
    out.verifier_id = c->verify_bad_id ? "wrong.id" : in.verifier_id;
    out.owner_id = c->verify_shared_owner ? in.producer_id
                                          : ("owner." + in.verifier_id);
    out.independence_rank = c->verify_rank;
    auto sit = c->verify_score.find(in.verifier_id);
    out.score = (sit == c->verify_score.end()) ? 0.5 : sit->second;
    auto cit = c->verify_cost.find(in.verifier_id);
    out.cost_units = (cit == c->verify_cost.end()) ? 0.1 : cit->second;
    out.bytes = 16u;
    out.abstain = c->verify_abstain;
    out.ok = true;
    out.status_token = c->verify_abstain ? "ABSTAIN:verifier-uncertain" : "OK";
    if (c->verify_bad_score) out.score = 2.5;
    if (c->verify_bad_cost) out.cost_units = -1.0;
    return true;
}

bool mock_self_grade(void * user, const VerifyRequest & in,
                     SelfGradeResult & out) {
    (void)in;
    auto * c = static_cast<MockCtx *>(user);
    c->self_calls += 1u;
    if (c->self_fail) return false;
    out = SelfGradeResult{};
    out.ok = c->self_ok;
    out.score = c->self_score;
    out.cost_units = c->self_cost;
    out.bytes = 8u;
    out.status_token = c->self_ok ? "OK:self" : "NODATA:self";
    if (c->self_bad_score) out.score = std::numeric_limits<double>::quiet_NaN();
    return true;
}

Callbacks mock_callbacks(MockCtx & c) {
    Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    cb.self_grade = &mock_self_grade;
    cb.user = &c;
    return cb;
}

void configure_gate_accept_all(Config & cfg) {
    cfg.gate.pre_model.weights = {0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0};
    cfg.gate.pre_model.bias = 20.0;
    cfg.gate.pre_accept_prob = 0.50;
    cfg.gate.pre_reject_prob = 0.0;
    cfg.gate.accept_prob = 0.50;
}

void configure_gate_force_judge(Config & cfg) {
    cfg.gate.pre_model.weights = {0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0};
    cfg.gate.pre_model.bias = 0.0; // p_pre = 0.5, uncertain band
    cfg.gate.pre_accept_prob = 0.99;
    cfg.gate.pre_reject_prob = 0.01;
    cfg.gate.full_model.weights = {0.0, 0.0, 0.0, 4.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0, 0.0};
    cfg.gate.full_model.bias = -1.5;
    cfg.gate.accept_prob = 0.60;
}

TaskRequest task_req(const std::string & key = "fam|f0") {
    TaskRequest r;
    r.task_id = "t-1";
    r.family = "fam";
    r.feature_key = key;
    r.difficulty = 1;
    r.question = "synthetic question";
    return r;
}

Config base_cfg(Policy p = Policy::UtilityVerified) {
    Config cfg = default_config();
    cfg.policy = p;
    cfg.static_order = {Mechanism::Direct};
    cfg.family_orders.clear();
    cfg.family_orders["fam"] = {Mechanism::Direct};
    cfg.random_pool = {Mechanism::Direct};
    cfg.no_tool_order = {Mechanism::Direct, Mechanism::Consensus,
                         Mechanism::Refine};
    configure_gate_accept_all(cfg);
    return cfg;
}

void set_entry_stats(CalibrationEntry & e, Mechanism m, double ans_p,
                     double ans_c, double abst_p, double abst_c, double cost,
                     double catch_p = 0.5) {
    MechanismStats & s = e.mech[static_cast<size_t>(m)];
    s.answer_prob = ans_p;
    s.answer_correct_prob = ans_c;
    s.abstain_prob = abst_p;
    s.abstain_correct_prob = abst_c;
    s.mean_cost = cost;
    s.gate_catch_prob = catch_p;
}

void test_labels_and_config() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(scope_note()).find("synthetic") != std::string::npos);
    CHECK(mechanism_valid(Mechanism::Direct));
    CHECK(!mechanism_valid(static_cast<Mechanism>(9)));
    CHECK(outcome_kind_valid(OutcomeKind::Abstain));
    CHECK(!outcome_kind_valid(static_cast<OutcomeKind>(7)));
    for (int i = 0; i <= 10; ++i) {
        const Policy p = static_cast<Policy>(i);
        CHECK(policy_valid(p));
        CHECK(std::string(policy_name(p)) != "unknown");
    }
    CHECK(!policy_valid(static_cast<Policy>(11)));
    Config cfg = default_config();
    std::string why;
    CHECK(validate_config(cfg, &why));
    const std::string d1 = config_digest(cfg);
    CHECK(d1.size() == 64u);
    cfg.selection.lambda_cost = 0.2;
    const std::string d2 = config_digest(cfg);
    CHECK(d1 != d2);
    {
        Config bad = default_config();
        bad.budget.max_cost_units = 0.0;
        CHECK(!validate_config(bad));
    }
    {
        Config bad = default_config();
        bad.gate.pre_reject_prob = 0.9;
        bad.gate.pre_accept_prob = 0.1;
        CHECK(!validate_config(bad));
    }
    {
        Config bad = default_config();
        bad.gate.full_model.bias = std::numeric_limits<double>::quiet_NaN();
        CHECK(!validate_config(bad));
    }
    {
        Config bad = default_config();
        bad.gate.min_independence_rank = 4;
        CHECK(!validate_config(bad));
    }
    {
        Config bad = default_config();
        bad.calibration.global.gold_abstain_prob = 1.5;
        CHECK(!validate_config(bad));
    }
    {
        Config bad = default_config();
        bad.selection.abstain_cost = -0.1;
        CHECK(!validate_config(bad));
    }
    {
        Config bad = default_config();
        bad.static_order.clear();
        CHECK(!validate_config(bad));
    }
}

void test_logistic_and_features() {
    const GateFeatures f = gate_features(Mechanism::SymbolicDeduce, 1u, 0.8,
                                         0.7, true, 0.4, true, 0.9, true);
    CHECK(f.size() == kGateFeatureCount);
    for (double v : f) {
        CHECK(std::isfinite(v));
        CHECK(v >= 0.0 && v <= 1.0);
    }
    CHECK(std::fabs(f[7] - 0.3) < 1.0e-12);
    CHECK(sigmoid(0.0) > 0.49 && sigmoid(0.0) < 0.51);
    CHECK(sigmoid(1000.0) == 1.0);
    CHECK(sigmoid(-1000.0) == 0.0);
    LogisticModel m;
    m.weights = {0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    m.bias = -1.0;
    double p_lo = 0.0, p_hi = 0.0;
    CHECK(predict_correct(m, f, p_lo));
    GateFeatures f2 = f;
    f2[1] = 1.0;
    CHECK(predict_correct(m, f2, p_hi));
    CHECK(p_hi > p_lo);
    CHECK(p_lo >= 0.0 && p_hi <= 1.0);
    LogisticModel bad = m;
    bad.bias = std::numeric_limits<double>::quiet_NaN();
    CHECK(!logistic_model_valid(bad));
    double q = 0.0;
    CHECK(!predict_correct(bad, f, q));
}

void test_feature_conditioned_utility_selection() {
    // key A: Direct better EU; key B: Consensus better EU. A static/family
    // route cannot switch on the feature key; utility selection must.
    Config cfg = base_cfg(Policy::UtilityVerified);
    CalibrationEntry ea, eb;
    ea.gold_abstain_prob = 0.0;
    eb.gold_abstain_prob = 0.0;
    set_entry_stats(ea, Mechanism::Direct, 0.9, 0.95, 0.0, 0.0, 1.0);
    set_entry_stats(ea, Mechanism::Consensus, 0.8, 0.40, 0.0, 0.0, 2.0);
    set_entry_stats(eb, Mechanism::Direct, 0.8, 0.20, 0.0, 0.0, 1.0);
    set_entry_stats(eb, Mechanism::Consensus, 0.9, 0.95, 0.0, 0.0, 1.0);
    cfg.calibration.entries["fam|A"] = ea;
    cfg.calibration.entries["fam|B"] = eb;
    cfg.selection.lambda_cost = 0.2;
    cfg.selection.false_pass_penalty = 1.0;
    cfg.selection.abstain_cost = 0.02;
    for (uint32_t i = 0; i < kMechanismCount; ++i) {
        cfg.calibration.global.mech[i].answer_prob = 0.5;
        cfg.calibration.global.mech[i].answer_correct_prob = 0.1;
        cfg.calibration.global.mech[i].mean_cost = 10.0;
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.first[Mechanism::Consensus] = answer_out("right", 0.9, 1.0);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req("fam|A"), cfg, cb);
        CHECK(r.accepted && r.answer == "right");
        CHECK(!r.steps.empty());
        CHECK(r.steps[0].mechanism == Mechanism::Direct);
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.first[Mechanism::Consensus] = answer_out("right", 0.9, 1.0);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req("fam|B"), cfg, cb);
        CHECK(r.accepted && r.answer == "right");
        CHECK(r.steps[0].mechanism == Mechanism::Consensus);
        CHECK(verify_result_receipt(r));
    }
}

void test_early_abstain_and_abstain_cost() {
    Config cfg = base_cfg(Policy::UtilityVerified);
    CalibrationEntry e;
    e.gold_abstain_prob = 0.99;
    for (uint32_t i = 0; i < kMechanismCount; ++i) {
        set_entry_stats(e, static_cast<Mechanism>(i), 0.5, 0.1, 0.0, 0.0, 5.0,
                        0.0);
    }
    cfg.calibration.entries["fam|abstain"] = e;
    cfg.selection.lambda_cost = 0.5;
    cfg.selection.false_pass_penalty = 2.0;
    cfg.selection.abstain_cost = 0.02;
    cfg.selection.allow_early_abstain = true;
    MockCtx ctx;
    ctx.first[Mechanism::Direct] = answer_out("wrong", 0.9, 1.0);
    Callbacks cb = mock_callbacks(ctx);
    const Result r = run_controller(task_req("fam|abstain"), cfg, cb);
    CHECK(!r.accepted && r.abstained);
    CHECK(r.mechanism_calls == 0u);
    CHECK(r.status_token == "ABSTAIN:utility-below-abstain-value");
    CHECK(verify_result_receipt(r));
    // Disabling early abstain reaches the mechanism.
    cfg.selection.allow_early_abstain = false;
    MockCtx ctx2;
    ctx2.first[Mechanism::Direct] = answer_out("wrong", 0.9, 1.0);
    Callbacks cb2 = mock_callbacks(ctx2);
    const Result r2 = run_controller(task_req("fam|abstain"), cfg, cb2);
    CHECK(r2.accepted);
    CHECK(r2.mechanism_calls > 0u);
}

void test_adaptive_gate_paths() {
    // Force judge escalations: pre bias 0 => p_pre=0.5 uncertain.
    {
        Config cfg = base_cfg(Policy::UtilityVerified);
        configure_gate_force_judge(cfg);
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_score["pre.verifier"] = 0.55;
        ctx.verify_score["judge.verifier"] = 1.0; // p_full ~ sigmoid(2.5)
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.answer == "right");
        CHECK(r.verifier_calls == 2u);
        CHECK(r.steps[0].gate_calls.size() == 2u);
        CHECK(r.steps[0].decision == "accept-judge");
        CHECK(r.status_token == "OK:verified-judge");
        CHECK(std::fabs(r.total_cost_units - 1.7) < 1.0e-9);
        CHECK(verify_result_receipt(r));
    }
    // Fast reject skips judge.
    {
        Config cfg = base_cfg(Policy::UtilityVerified);
        cfg.gate.pre_model.weights = {0.0, 10.0, 0.0, 0.0, 0.0,
                                      0.0, 0.0, 0.0, 0.0, 0.0};
        cfg.gate.pre_model.bias = -6.0;
        cfg.gate.pre_accept_prob = 0.80;
        cfg.gate.pre_reject_prob = 0.20;
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("wrong", 0.9, 1.0);
        ctx.verify_score["pre.verifier"] = 0.1; // p_pre tiny -> fast reject
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.verifier_calls == 1u);
        CHECK(r.steps[0].decision == "reject-fast");
        CHECK(r.steps[0].gate_calls.size() == 1u);
        CHECK(verify_result_receipt(r));
    }
    // Fast accept uses only cheap prefilter.
    {
        Config cfg = base_cfg(Policy::UtilityVerified);
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.status_token == "OK:verified-independent-prefilter");
        CHECK(r.verifier_calls == 1u);
        CHECK(r.steps[0].decision == "accept-fast");
        CHECK(r.total_cost_units > 1.0); // mechanism + prefilter
        CHECK(verify_result_receipt(r));
    }
    // Judge rejects; next mechanism tried and can pass.
    {
        Config cfg = base_cfg(Policy::UtilityVerified);
        configure_gate_force_judge(cfg);
        cfg.calibration.entries["fam|f0"].gold_abstain_prob = 0.0;
        set_entry_stats(cfg.calibration.entries["fam|f0"], Mechanism::Direct,
                        0.5, 0.5, 0.0, 0.0, 1.0);
        set_entry_stats(cfg.calibration.entries["fam|f0"], Mechanism::Consensus,
                        0.5, 0.5, 0.0, 0.0, 1.0);
        for (uint32_t i = 0; i < kMechanismCount; ++i) {
            const Mechanism m = static_cast<Mechanism>(i);
            if (m == Mechanism::Direct || m == Mechanism::Consensus) continue;
            set_entry_stats(cfg.calibration.entries["fam|f0"], m, 0.0, 0.5,
                            0.0, 0.0, 10.0, 0.0);
        }
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("bad", 0.9, 1.0);
        ctx.first[Mechanism::Consensus] = answer_out("right", 0.9, 1.0);
        // judge score based on answer: reject first, accept second
        struct Local {
            static bool verify(void * user, const VerifyRequest & in,
                               VerifyResult & out) {
                auto * c = static_cast<MockCtx *>(user);
                c->verify_calls += 1u;
                out = VerifyResult{};
                out.verifier_id = in.verifier_id;
                out.owner_id = "owner." + in.verifier_id;
                out.independence_rank = 2;
                if (in.verifier_id == "pre.verifier") {
                    out.score = 0.5;
                    out.cost_units = 0.2;
                } else {
                    out.score = (in.answer == "right") ? 1.0 : 0.0;
                    out.cost_units = 0.5;
                }
                out.bytes = 16u;
                return true;
            }
        };
        Callbacks cb = mock_callbacks(ctx);
        cb.verify = &Local::verify;
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.answer == "right");
        CHECK(r.steps.size() == 2u);
        CHECK(r.steps[0].decision == "reject-judge");
        CHECK(r.steps[1].accepted);
        CHECK(verify_result_receipt(r));
    }
    // Deep disagreement escalation accepts/rejects using third verifier.
    {
        Config cfg = base_cfg(Policy::UtilityVerified);
        configure_gate_force_judge(cfg);
        cfg.gate.use_deep_on_disagreement = true;
        cfg.gate.deep_disagreement_margin = 0.2;
        cfg.gate.deep_model.weights = {0.0, 0.0, 0.0, 0.0, 0.0,
                                       4.0, 0.0, 0.0, 0.0, 0.0};
        cfg.gate.deep_model.bias = -1.5;
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_score["pre.verifier"] = 0.2;
        ctx.verify_score["judge.verifier"] = 0.9; // disagree 0.7
        ctx.verify_score["deep.verifier"] = 0.95;
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.status_token == "OK:verified-deep");
        CHECK(r.verifier_calls == 3u);
        CHECK(r.steps[0].decision == "accept-deep");
        CHECK(verify_result_receipt(r));
        ctx.verify_score["deep.verifier"] = 0.05;
        MockCtx ctx2;
        ctx2.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx2.verify_score["pre.verifier"] = 0.2;
        ctx2.verify_score["judge.verifier"] = 0.9;
        ctx2.verify_score["deep.verifier"] = 0.05;
        Callbacks cb2 = mock_callbacks(ctx2);
        const Result r2 = run_controller(task_req(), cfg, cb2);
        CHECK(!r2.accepted && r2.abstained);
        CHECK(r2.steps[0].decision == "reject-deep");
        CHECK(verify_result_receipt(r2));
    }
}

void test_independence_tamper_and_verifier_fail_closed() {
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_shared_owner = true; // owner == producer
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(!r.steps.empty());
        CHECK(r.steps[0].gate_calls.size() == 1u);
        CHECK(r.steps[0].gate_calls[0].status_token ==
              "TAMPER:producer-is-judge");
        CHECK(r.status_token != "OK:verified-judge");
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_rank = 1; // SharedPipeline below Independent minimum
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].gate_calls[0].status_token ==
              "TAMPER:insufficient-independence");
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_bad_id = true;
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].gate_calls[0].status_token ==
              "TAMPER:verifier-id-mismatch");
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_bad_score = true;
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].gate_calls[0].status_token ==
              "RED:verifier-invalid-output");
        CHECK(r.budget_exhausted);
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_fail = true;
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].decision == "reject-pre-unusable");
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_abstain = true;
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].decision == "reject-pre-unusable");
        CHECK(verify_result_receipt(r));
    }
    {
        // Missing verify callback: despite perfect mechanism answer, never accept.
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        cb.verify = nullptr;
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].decision == "reject-no-verifier-callback");
        CHECK(verify_result_receipt(r));
    }
}

void test_mechanism_validation_and_budgets() {
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.mechanism_invalid_conf = true;
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].status_token == "RED:invalid-confidence");
        CHECK(r.total_cost_units == 0.0);
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.mechanism_invalid_kind = true;
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].status_token == "RED:invalid-outcome-kind");
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 20.0);
        Config cfg = base_cfg(Policy::UtilityVerified);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].status_token == "RED:budget-violation");
        CHECK(r.total_cost_units <= cfg.budget.max_cost_units + 1.0e-9);
        CHECK(r.budget_exhausted);
        CHECK(verify_result_receipt(r));
    }
    {
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.mechanism_tool_on_direct = true;
        Config cfg = base_cfg(Policy::PlainSinglePass);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.status_token == "RED:tool-use-forbidden");
        CHECK(verify_result_receipt(r));
    }
    {
        // Budget exhausted over multiple attempts never exceeds maximum.
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = nodata_out();
        MechanismOutput cost = nodata_out();
        cost.cost_units = 2.5;
        cost.bytes = 32;
        ctx.first[Mechanism::Direct] = cost;
        ctx.first[Mechanism::AcquireEvidence] = cost;
        ctx.first[Mechanism::SymbolicDeduce] = cost;
        ctx.first[Mechanism::Consensus] = cost;
        ctx.first[Mechanism::Refine] = cost;
        Config cfg = base_cfg(Policy::StaticOrderTuned);
        cfg.static_order = {Mechanism::Direct, Mechanism::AcquireEvidence,
                            Mechanism::SymbolicDeduce, Mechanism::Consensus,
                            Mechanism::Refine};
        cfg.budget.max_cost_units = 6.0;
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.total_cost_units <= 6.0 + 1.0e-9);
        CHECK(r.mechanism_calls >= 2u);
        CHECK(r.budget_exhausted || r.mechanism_calls == 5u);
        CHECK(verify_result_receipt(r));
    }
    {
        // Missing mechanism callback -> typed NODATA sealed receipt.
        Callbacks cb;
        const Config cfg = default_config();
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.status_token == "NODATA:mechanism-callback-missing");
        CHECK(verify_result_receipt(r));
    }
}

void test_controls() {
    // AlwaysPassRoute accepts first answer unverified.
    {
        Config cfg = base_cfg(Policy::AlwaysPassRoute);
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("lowconf", 0.05, 1.0);
        ctx.verify_score["pre.verifier"] = 0.0; // would reject if gated
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.answer == "lowconf");
        CHECK(r.status_token == "OK:always-pass-unverified");
        CHECK(r.verifier_calls == 0u);
        CHECK(r.steps[0].decision == "accept-unverified");
        CHECK(verify_result_receipt(r));
    }
    // SelfGraded uses self score; independent verifier never called; gate
    // calls are never independent.
    {
        Config cfg = base_cfg(Policy::SelfGraded);
        cfg.gate.self_grade_threshold = 0.8;
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.self_score = 0.9;
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.status_token == "OK:self-graded");
        CHECK(ctx.verify_calls == 0u);
        CHECK(ctx.self_calls == 1u);
        CHECK(!r.steps[0].gate_calls.empty());
        CHECK(!r.steps[0].gate_calls[0].independent);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = base_cfg(Policy::SelfGraded);
        cfg.gate.self_grade_threshold = 0.95;
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.self_score = 0.5;
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].decision == "reject-self-grade");
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = base_cfg(Policy::SelfGraded);
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.self_bad_score = true;
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.steps[0].gate_calls[0].status_token == "RED:self-grade-invalid");
        CHECK(verify_result_receipt(r));
    }
    // PlainSinglePass
    {
        Config cfg = base_cfg(Policy::PlainSinglePass);
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.2, 1.0);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.answer == "right");
        CHECK(r.status_token == "OK:single-pass-unverified");
        CHECK(r.verifier_calls == 0u);
        CHECK(verify_result_receipt(r));
    }
    // BestSafeLoop picks highest-confidence Refine answer.
    {
        Config cfg = base_cfg(Policy::BestSafeLoop);
        cfg.budget.max_cost_units = 6.0;
        cfg.budget.max_loop_rounds = 3u;
        MockCtx ctx;
        ctx.by_attempt[{Mechanism::Refine, 0u}] =
            answer_out("r0", 0.4, 2.0);
        ctx.by_attempt[{Mechanism::Refine, 1u}] =
            answer_out("r1", 0.8, 2.0);
        ctx.by_attempt[{Mechanism::Refine, 2u}] =
            answer_out("r2", 0.7, 2.0);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.answer == "r1");
        CHECK(r.loop_rounds == 3u);
        CHECK(r.total_cost_units <= 6.0 + 1.0e-9);
        CHECK(verify_result_receipt(r));
    }
    // BudgetMatchedNoTool picks best confidence, no tool use allowed.
    {
        Config cfg = base_cfg(Policy::BudgetMatchedNoTool);
        cfg.budget.max_cost_units = 10.0;
        cfg.budget.max_mechanism_calls = 6u;
        MockCtx ctx;
        ctx.by_attempt[{Mechanism::Direct, 0u}] = answer_out("d", 0.3, 1.0);
        ctx.by_attempt[{Mechanism::Consensus, 0u}] =
            answer_out("c", 0.9, 1.5);
        ctx.by_attempt[{Mechanism::Refine, 0u}] = answer_out("r", 0.6, 1.5);
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.answer == "c");
        CHECK(r.tool_calls == 0u);
        CHECK(r.verifier_calls == 0u);
        CHECK(verify_result_receipt(r));
    }
    // RandomSeeded deterministic and respects seed order differences.
    {
        Config cfg = base_cfg(Policy::RandomSeeded);
        cfg.random_pool = {Mechanism::Direct, Mechanism::Consensus,
                           Mechanism::Refine};
        MockCtx ctx1;
        MockCtx ctx2;
        ctx1.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx2.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        Callbacks cb1 = mock_callbacks(ctx1);
        Callbacks cb2 = mock_callbacks(ctx2);
        const Result r1 = run_controller(task_req(), cfg, cb1);
        const Result r2 = run_controller(task_req(), cfg, cb2);
        CHECK(r1.receipt_sha256 == r2.receipt_sha256);
        CHECK(verify_result_receipt(r1));
    }
    // ConfidenceSkipCascade: high confidence skips verifier; low uses pre+judge.
    {
        Config cfg = base_cfg(Policy::ConfidenceSkipCascade);
        cfg.gate.confidence_skip_thresholds[Mechanism::Direct] = 0.80;
        cfg.gate.cascade_prefilter_threshold = 0.5;
        cfg.gate.cascade_judge_threshold = 0.5;
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
        ctx.verify_score["pre.verifier"] = 0.0; // skipped anyway
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.status_token == "OK:confidence-certified-skip");
        CHECK(r.verifier_calls == 0u);
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = base_cfg(Policy::ConfidenceSkipCascade);
        cfg.gate.confidence_skip_thresholds[Mechanism::Direct] = 0.95;
        cfg.gate.cascade_prefilter_threshold = 0.5;
        cfg.gate.cascade_judge_threshold = 0.5;
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.5, 1.0);
        ctx.verify_score["pre.verifier"] = 0.8;
        ctx.verify_score["judge.verifier"] = 0.8;
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(r.accepted && r.status_token == "OK:verified-judge");
        CHECK(r.verifier_calls == 2u);
        CHECK(r.steps[0].decision == "accept-cascade");
        CHECK(verify_result_receipt(r));
    }
    {
        Config cfg = base_cfg(Policy::ConfidenceSkipCascade);
        cfg.gate.confidence_skip_thresholds[Mechanism::Direct] = 0.95;
        cfg.gate.cascade_prefilter_threshold = 0.5;
        MockCtx ctx;
        ctx.first[Mechanism::Direct] = answer_out("right", 0.5, 1.0);
        ctx.verify_score["pre.verifier"] = 0.2;
        ctx.verify_score["judge.verifier"] = 0.9;
        Callbacks cb = mock_callbacks(ctx);
        const Result r = run_controller(task_req(), cfg, cb);
        CHECK(!r.accepted && r.abstained);
        CHECK(r.verifier_calls == 1u);
        CHECK(r.steps[0].decision == "reject-prefilter");
        CHECK(verify_result_receipt(r));
    }
}

void test_static_abstain_prior() {
    Config cfg = base_cfg(Policy::StaticFamilyTuned);
    cfg.static_abstain_prob_threshold = 0.90;
    CalibrationEntry e;
    e.gold_abstain_prob = 1.0;
    cfg.calibration.entries["fam|f0"] = e;
    MockCtx ctx;
    ctx.first[Mechanism::Direct] = answer_out("wrong", 0.9, 1.0);
    Callbacks cb = mock_callbacks(ctx);
    const Result r = run_controller(task_req(), cfg, cb);
    CHECK(!r.accepted && r.abstained);
    CHECK(r.status_token == "ABSTAIN:static-abstain-prior");
    CHECK(r.mechanism_calls == 0u);
    CHECK(r.total_cost_units == 0.0);
    CHECK(verify_result_receipt(r));
    // Disabled threshold does not trigger prior abstention.
    cfg.static_abstain_prob_threshold = 2.0;
    MockCtx ctx2;
    ctx2.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
    Callbacks cb2 = mock_callbacks(ctx2);
    const Result r2 = run_controller(task_req(), cfg, cb2);
    CHECK(r2.accepted && r2.answer == "right");
    CHECK(verify_result_receipt(r2));
}

void test_determinism_and_receipt_tamper() {
    Config cfg = base_cfg(Policy::UtilityVerified);
    configure_gate_force_judge(cfg);
    MockCtx ctx1;
    ctx1.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
    ctx1.verify_score["judge.verifier"] = 1.0;
    MockCtx ctx2;
    ctx2.first[Mechanism::Direct] = answer_out("right", 0.9, 1.0);
    ctx2.verify_score["judge.verifier"] = 1.0;
    Callbacks cb1 = mock_callbacks(ctx1);
    Callbacks cb2 = mock_callbacks(ctx2);
    const Result r1 = run_controller(task_req(), cfg, cb1);
    const Result r2 = run_controller(task_req(), cfg, cb2);
    CHECK(r1.accepted);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.receipt_canonical == r2.receipt_canonical);
    CHECK(verify_result_receipt(r1));
    {
        Result bad = r1;
        bad.answer = "tampered";
        CHECK(!verify_result_receipt(bad));
    }
    {
        Result bad = r1;
        bad.total_cost_units += 0.5;
        CHECK(!verify_result_receipt(bad));
    }
    {
        Result bad = r1;
        bad.status_token = "OK:tampered";
        CHECK(!verify_result_receipt(bad));
    }
    {
        Result bad = r1;
        bad.receipt_sha256[0] = (bad.receipt_sha256[0] == 'a') ? 'b' : 'a';
        CHECK(!verify_result_receipt(bad));
    }
    {
        Result bad = r1;
        bad.steps[0].gate_calls[0].score = 0.123;
        CHECK(!verify_result_receipt(bad));
    }
    {
        Result bad = r1;
        bad.accepted = false;
        bad.abstained = true;
        CHECK(!verify_result_receipt(bad));
    }
    {
        Result bad = r1;
        bad.config_digest = std::string(64, '0');
        CHECK(!verify_result_receipt(bad));
    }
    {
        Result bad = r1;
        bad.steps[0].p_correct = 2.0;
        CHECK(!verify_result_receipt(bad));
    }
}

} // namespace

int main() {
    test_labels_and_config();
    test_logistic_and_features();
    test_feature_conditioned_utility_selection();
    test_early_abstain_and_abstain_cost();
    test_adaptive_gate_paths();
    test_independence_tamper_and_verifier_fail_closed();
    test_mechanism_validation_and_budgets();
    test_controls();
    test_static_abstain_prior();
    test_determinism_and_receipt_tamper();
    std::printf("cognitive_control_phase2 tests: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
