// Standalone C++17 unit tests / cutwires for P2-C2 cognitive control extension.
// SYNTHETIC fixtures only; deterministic classical CPU; no live-model claim.

#include "cyber_llama/cognitive_control_phase2_c2.hpp"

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
namespace p2 = cyber_llama::cognitive_control_phase2;
namespace c2 = cyber_llama::cognitive_control_phase2_c2;

struct MockCtx {
    std::map<std::pair<p2::Mechanism, uint32_t>, p2::MechanismOutput> by_attempt;
    p2::MechanismOutput fallback;
    std::map<std::string, double> vscore{{"pre.verifier", 0.9},
                                         {"judge.verifier", 0.9},
                                         {"deep.verifier", 0.9},
                                         {"tool.verifier", 0.9}};
    std::map<std::string, double> vcost{{"pre.verifier", 0.2},
                                        {"judge.verifier", 0.5},
                                        {"deep.verifier", 0.7},
                                        {"tool.verifier", 0.45}};
    std::map<std::string, std::string> vowner{
        {"pre.verifier", "owner.prefilter"},
        {"judge.verifier", "owner.judge"},
        {"deep.verifier", "owner.crosscheck"},
        {"tool.verifier", "owner.tool"}};
    std::map<std::string, std::string> vchannel{
        {"pre.verifier", "structural.prefilter"},
        {"judge.verifier", "semantic.judge"},
        {"deep.verifier", "crosscheck.deep"},
        {"tool.verifier", "tool.evidence"}};
    std::string shared_owner;
    bool verify_fail = false;
    bool verify_abstain = false;
    bool verify_bad_id = false;
    bool verify_bad_channel = false;
    bool verify_bad_score = false;
    bool verify_bad_cost = false;
    bool verify_empty_owner = false;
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
    std::map<std::string, int> verify_called_n;
};

p2::MechanismOutput answer_out(const std::string & ans = "right",
                               double conf = 0.9, double cost = 1.0,
                               uint64_t bytes = 64) {
    p2::MechanismOutput o;
    o.kind = p2::OutcomeKind::Answer;
    o.status_token = "OK:synthetic";
    o.answer = ans;
    o.confidence = conf;
    o.cost_units = cost;
    o.bytes = bytes;
    return o;
}

p2::MechanismOutput nodata_out() {
    p2::MechanismOutput o;
    o.kind = p2::OutcomeKind::NoData;
    o.status_token = "NODATA:synthetic-unavailable";
    return o;
}

bool mock_mechanism(void * user, const p2::MechanismRequest & in,
                    p2::MechanismOutput & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->mechanism_calls += 1u;
    if (c->mechanism_cb_fail) return false;
    auto it = c->by_attempt.find({in.mechanism, in.attempt});
    if (it != c->by_attempt.end()) {
        out = it->second;
    } else if (c->fallback.kind != p2::OutcomeKind::NoData ||
               !c->fallback.answer.empty() ||
               c->fallback.status_token != "NODATA:not-run") {
        out = c->fallback;
    } else {
        out = nodata_out();
    }
    if (c->mechanism_invalid_kind) out.kind = static_cast<p2::OutcomeKind>(99);
    if (c->mechanism_invalid_conf) out.confidence = 1.5;
    if (c->mechanism_tool_on_direct && in.mechanism == p2::Mechanism::Direct) {
        out.tool_calls = 1u;
        out.tool_used = true;
    }
    return true;
}

bool mock_verify(void * user, const c2::C2VerifyRequest & in,
                 c2::C2VerifyResult & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->verify_calls += 1u;
    c->verify_called_n[in.verifier_id] += 1;
    if (c->verify_fail) return false;
    out = c2::C2VerifyResult{};
    out.ok = true;
    out.verifier_id = c->verify_bad_id ? "wrong.id" : in.verifier_id;
    if (!c->shared_owner.empty()) out.owner_id = c->shared_owner;
    else if (c->verify_empty_owner) out.owner_id.clear();
    else out.owner_id = c->vowner[in.verifier_id];
    out.channel_id = c->verify_bad_channel
                         ? "wrong.channel"
                         : c->vchannel[in.verifier_id];
    out.independence_rank = c->verify_rank;
    auto sit = c->vscore.find(in.verifier_id);
    out.score = (sit == c->vscore.end()) ? 0.5 : sit->second;
    auto cit = c->vcost.find(in.verifier_id);
    out.cost_units = (cit == c->vcost.end()) ? 0.1 : cit->second;
    out.bytes = 16u;
    out.abstain = c->verify_abstain;
    out.status_token = c->verify_abstain ? "ABSTAIN:verifier-uncertain" : "OK";
    if (c->verify_bad_score) out.score = 2.5;
    if (c->verify_bad_cost) out.cost_units = -1.0;
    return true;
}

bool mock_self_grade(void * user, const p2::VerifyRequest & in,
                     p2::SelfGradeResult & out) {
    (void)in;
    auto * c = static_cast<MockCtx *>(user);
    c->self_calls += 1u;
    if (c->self_fail) return false;
    out = p2::SelfGradeResult{};
    out.ok = c->self_ok;
    out.score = c->self_score;
    out.cost_units = c->self_cost;
    out.bytes = 8u;
    out.status_token = "OK:synthetic-self-grade";
    if (c->self_bad_score) out.score = 2.0;
    return true;
}

c2::C2Config base_cfg() {
    c2::C2Config c = c2::default_config();
    c.policy = c2::Policy::StaticUtilityDiverse;
    c.selection.allow_early_abstain = false;
    for (uint32_t i = 0; i < 5u; ++i) {
        p2::MechanismStats & s = c.calibration.global.mech[i];
        s.answer_prob = 0.9;
        s.answer_correct_prob = 0.5;
        s.abstain_prob = 0.0;
        s.abstain_correct_prob = 0.0;
        s.mean_cost = 1.0;
        s.mean_tool_calls = 0.0;
        s.gate_catch_prob = 0.7;
    }
    c.calibration.global.gold_abstain_prob = 0.0;
    return c;
}

p2::TaskRequest treq(const std::string & fam = "factual") {
    p2::TaskRequest r;
    r.task_id = "t1";
    r.family = fam;
    r.feature_key = fam + "|d1";
    r.difficulty = 1;
    r.question = "synthetic";
    return r;
}

c2::Callbacks cbs(MockCtx & ctx) {
    c2::Callbacks cb;
    cb.mechanism = &mock_mechanism;
    cb.verify = &mock_verify;
    cb.self_grade = &mock_self_grade;
    cb.user = &ctx;
    return cb;
}

void test_config_validation() {
    c2::C2Config c = base_cfg();
    std::string why;
    CHECK(c2::validate_config(c, &why));
    CHECK_MSG(why.empty(), why);
    const std::string d = c2::config_digest(c);
    CHECK(d.size() == 64u);
    CHECK(c2::config_digest(c) == d);
    CHECK(std::string(c2::policy_name(c2::Policy::AdaptiveOnline)) ==
          "adaptive_online_diverse");
    CHECK(c2::policy_uses_diverse_verifier(c2::Policy::AdaptiveOnline));
    CHECK(!c2::policy_uses_diverse_verifier(c2::Policy::PlainSinglePass));
    CHECK(c2::policy_valid(c2::Policy::BestSafeLoop));
    CHECK(!c2::policy_valid(static_cast<c2::Policy>(99)));
    CHECK(std::string(c2::execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(c2::scope_note()).find("synthetic") != std::string::npos);

    {
        c2::C2Config x = c;
        x.policy = static_cast<c2::Policy>(77);
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.budget.max_cost_units = 0.0;
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.channels[1].verifier_id = x.channels[0].verifier_id;
        CHECK(!c2::validate_config(x, &why));
        CHECK(why == "duplicate-verifier-id");
    }
    {
        c2::C2Config x = c;
        x.channels[1].channel_id = x.channels[0].channel_id;
        CHECK(!c2::validate_config(x, &why));
        CHECK(why == "duplicate-channel-id");
    }
    {
        c2::C2Config x = c;
        x.channels[0].verifier_id.clear();
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.channels[0].enabled = false;
        CHECK(!c2::validate_config(x, &why));
        CHECK(why == "pre-and-judge-channels-required");
    }
    {
        c2::C2Config x = c;
        x.min_distinct_channels = 5;
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.min_distinct_channels = 4;
        CHECK(!c2::validate_config(x, &why));
        CHECK(why == "diversity-min-exceeds-enabled-channels");
    }
    {
        c2::C2Config x = c;
        x.ewma_alpha = 0.0;
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.ewma_alpha = 1.5;
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.shift_model.weights[3] = std::numeric_limits<double>::quiet_NaN();
        CHECK(!c2::validate_config(x, &why));
        CHECK(why == "invalid-shift-model");
    }
    {
        c2::C2Config x = c;
        x.baseline_means[2] = std::numeric_limits<double>::infinity();
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.tool_weight = 1.2;
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.enable_tool_channel = true;
        CHECK(!c2::validate_config(x, &why));
        CHECK(why == "tool-enabled-without-channel");
        x.channels[3].enabled = true;
        CHECK(c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.accept_shift = 2.0;
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.shift_deadzone = 1.0;
        CHECK(!c2::validate_config(x, &why));
        CHECK(why == "invalid-shift-deadzone");
        x.shift_deadzone = 0.5;
        CHECK(c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.gate.accept_prob = 1.5;
        CHECK(!c2::validate_config(x, &why));
    }
    {
        c2::C2Config x = c;
        x.channels[0].channel_id = "other";
        CHECK(c2::config_digest(x) != d);
    }
    {
        c2::C2Config x = c;
        x.accept_shift = 0.3;
        CHECK(c2::config_digest(x) != d);
    }
}

void test_basic_diverse_gate() {
    MockCtx ctx;
    ctx.fallback = answer_out();
    c2::C2Config c = base_cfg();
    c.gate.pre_accept_prob = 0.98;
    c.gate.pre_reject_prob = 0.30;
    c.gate.accept_prob = 0.65;
    c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
    CHECK(r.accepted);
    CHECK(!r.abstained);
    CHECK(r.steps.size() == 1u);
    CHECK(r.steps[0].accepted);
    CHECK(r.steps[0].gate_calls.size() == 2u);
    CHECK(r.steps[0].gate_calls[0].verifier_id == "pre.verifier");
    CHECK(r.steps[0].gate_calls[1].verifier_id == "judge.verifier");
    CHECK(r.steps[0].gate_calls[0].owner_id != r.steps[0].gate_calls[1].owner_id);
    CHECK(r.steps[0].gate_calls[0].channel_id != r.steps[0].gate_calls[1].channel_id);
    CHECK(r.steps[0].decision == "accept-judge");
    CHECK(r.status_token == "OK:verified-judge-diverse");
    CHECK(r.total_cost_units >= 1.7);
    CHECK(r.total_cost_units <= 2.0);
    CHECK(r.policy_uses_verifier);
    CHECK(r.min_distinct_owners_required == 2u);
    CHECK(r.min_distinct_channels_required == 2u);
    std::string why;
    CHECK_MSG(c2::verify_result_receipt(r, &why), why);
    // Determinism.
    c2::Result r2 = c2::run_controller(treq(), c, nullptr, cbs(ctx));
    CHECK(r2.receipt_sha256 == r.receipt_sha256);

    // Single-channel min allows pre fast accept.
    c2::C2Config one = c;
    one.min_distinct_owners = 1u;
    one.min_distinct_channels = 1u;
    one.gate.pre_accept_prob = 0.50;
    MockCtx ctx1;
    ctx1.fallback = answer_out();
    c2::Result r3 = c2::run_controller(treq(), one, nullptr, cbs(ctx1));
    CHECK(r3.accepted);
    CHECK(r3.steps[0].gate_calls.size() == 1u);
    CHECK(r3.steps[0].decision == "accept-fast");
    CHECK(c2::verify_result_receipt(r3, &why));

    // Acceptance requires 2 distinct channels when configured.
    c2::C2Config two = c;
    two.min_distinct_channels = 2u;
    two.min_distinct_owners = 1u;
    two.gate.pre_accept_prob = 0.50;
    MockCtx ctx2;
    ctx2.fallback = answer_out();
    ctx2.vowner["judge.verifier"] = "owner.other";
    c2::Result r4 = c2::run_controller(treq(), two, nullptr, cbs(ctx2));
    CHECK(r4.accepted);
    CHECK(r4.steps[0].gate_calls.size() == 2u);
}

void test_fail_closed_tamper() {
    c2::C2Config c = base_cfg();
    c.gate.pre_accept_prob = 0.98;
    c.gate.pre_reject_prob = 0.30;
    c.gate.accept_prob = 0.65;
    std::string why;

    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.shared_owner = "owner.shared";
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.abstained);
        CHECK(r.status_token == "TAMPER:diversity-owner-collision");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_bad_id = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "TAMPER:verifier-id-mismatch");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_bad_channel = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "TAMPER:verifier-channel-mismatch");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_empty_owner = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "TAMPER:producer-is-judge");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.vowner["pre.verifier"] = c.producer_id;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "TAMPER:producer-is-judge");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_rank = 1;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "TAMPER:insufficient-independence");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_bad_score = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "RED:verifier-invalid-output");
        CHECK(r.budget_exhausted);
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_bad_cost = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "RED:verifier-invalid-output");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_fail = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.steps[0].decision == "reject-pre-unusable");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.verify_abstain = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.steps[0].decision == "reject-pre-unusable");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::Callbacks cb = cbs(ctx);
        cb.verify = nullptr;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cb);
        CHECK(!r.accepted);
        CHECK(r.steps[0].decision == "reject-no-verifier-callback");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config tight = c;
        tight.budget.max_cost_units = 1.5;
        c2::Result r = c2::run_controller(treq(), tight, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.budget_exhausted);
        CHECK(r.total_cost_units <= 1.5 + 1e-9);
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out("right", 0.9, 99.0);
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "RED:budget-violation");
        CHECK(c2::verify_result_receipt(r, &why));
    }
}

void test_deep_and_tool_escalation() {
    std::string why;
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        ctx.vscore["pre.verifier"] = 0.52;
        ctx.vscore["judge.verifier"] = 0.95;
        ctx.vscore["deep.verifier"] = 0.95;
        c2::C2Config c = base_cfg();
        c.gate.pre_accept_prob = 0.995;
        c.gate.pre_reject_prob = 0.05;
        c.gate.accept_prob = 0.62;
        c.gate.use_deep_on_disagreement = true;
        c.gate.deep_disagreement_margin = 0.10;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r.steps[0].gate_calls.size() == 3u);
        CHECK(r.steps[0].gate_calls[2].verifier_id == "deep.verifier");
        CHECK(r.steps[0].decision == "accept-deep");
        CHECK(r.status_token == "OK:verified-deep-diverse");
        CHECK(ctx.verify_called_n["deep.verifier"] == 1);
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.gate.pre_accept_prob = 0.995;
        c.gate.pre_reject_prob = 0.30;
        c.gate.accept_prob = 0.65;
        c.gate.use_deep_on_disagreement = false;
        c.shift_deep_trigger = 0.0; // always escalate for test
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r.steps[0].gate_calls.size() == 3u);
        CHECK(ctx.verify_called_n["deep.verifier"] == 1);
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.gate.pre_accept_prob = 0.995;
        c.gate.pre_reject_prob = 0.30;
        c.gate.accept_prob = 0.65;
        c.enable_tool_channel = true;
        c.channels[3].enabled = true;
        c.tool_weight = 0.5;
        c2::Result r = c2::run_controller(treq("tool_evidence"), c, nullptr,
                                          cbs(ctx));
        CHECK(r.steps[0].gate_calls.size() == 3u);
        CHECK(r.steps[0].gate_calls[2].verifier_id == "tool.verifier");
        CHECK(r.steps[0].decision == "accept-tool");
        CHECK(ctx.verify_called_n["tool.verifier"] == 1);
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        // Uncertainty-band deep escalation.
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.gate.pre_accept_prob = 0.995;
        c.gate.pre_reject_prob = 0.10;
        c.gate.accept_prob = 0.80;
        c.deep_uncertainty_margin = 0.50;
        c.gate.use_deep_on_disagreement = false;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r.steps[0].gate_calls.size() == 3u);
        CHECK(ctx.verify_called_n["deep.verifier"] == 1);
        CHECK(c2::verify_result_receipt(r, &why));
    }
}

void test_online_detector_and_adaptation() {
    c2::C2Config c = c2::default_config();
    c2::StreamState s;
    CHECK(!s.initialized);
    CHECK(s.chain_sha256.empty());
    CHECK(c2::stream_state_digest(s).size() == 64u);
    std::array<double, 20> f = c2::detector_features(
        c.baseline_means, c.baseline_means);
    for (double v : f) CHECK(std::fabs(v) < 1e-12);
    {
        auto e = c.baseline_means;
        e[0] += 0.1;
        const auto f2 = c2::detector_features(e, c.baseline_means);
        CHECK(std::fabs(f2[0] - 0.1) < 1e-9);
        CHECK(std::fabs(f2[10] - 0.1) < 1e-9);
    }
    double p = 0.0;
    CHECK(c2::predict_shift_probability(c, c.baseline_means, p));
    CHECK(p > 0.0 && p < 1.0);
    {
        c2::C2Config x = c;
        x.shift_model.weights[0] = 4.0;
        x.shift_model.bias = -1.0;
        auto e = c.baseline_means;
        e[0] += 0.5;
        double ph = 0.0;
        CHECK(c2::predict_shift_probability(x, e, ph));
        CHECK(ph > 0.7);
        double pl = 0.0;
        CHECK(c2::predict_shift_probability(x, x.baseline_means, pl));
        CHECK(pl < 0.4);
    }
    // State update determinism / chain / tamper.
    std::array<double, 10> obs{};
    for (size_t i = 0; i < obs.size(); ++i) obs[i] = 0.1 * (i + 1);
    std::vector<c2::Step> steps;
    c2::Step st;
    st.invoked = true;
    st.mechanism = p2::Mechanism::Direct;
    st.outcome = p2::OutcomeKind::Answer;
    st.accepted = true;
    c2::GateCall g;
    g.invoked = true;
    g.independent = true;
    g.status_token = "OK";
    g.owner_id = "owner.prefilter";
    g.channel_id = c.channels[0].channel_id;
    g.score = 0.8;
    g.cost_units = 0.2;
    g.bytes = 16;
    st.gate_calls.push_back(g);
    steps.push_back(st);
    c2::StreamState s1 = s, s2 = s;
    std::string d1, d2;
    CHECK(c2::update_stream_state(c, s1, obs, 0.7, true, steps, d1));
    CHECK(c2::update_stream_state(c, s2, obs, 0.7, true, steps, d2));
    CHECK(d1 == d2);
    CHECK(d1.size() == 64u);
    CHECK(s1.initialized);
    CHECK(s1.tasks_seen == 1u);
    CHECK(s1.shift_detections == 1u);
    CHECK(s1.chain_sha256.size() == 64u);
    CHECK(s1.chain_sha256 == s2.chain_sha256);
    CHECK(s1.mech[0].n > 0.9);
    CHECK(c2::stream_state_digest(s1) == c2::stream_state_digest(s2));
    {
        c2::StreamState tampered = s1;
        tampered.ewma[0] += 0.01;
        CHECK(c2::stream_state_digest(tampered) != c2::stream_state_digest(s1));
    }
    {
        c2::StreamState bad = s;
        auto obs_bad = obs;
        obs_bad[0] = std::numeric_limits<double>::quiet_NaN();
        std::string d;
        CHECK(!c2::update_stream_state(c, bad, obs_bad, 0.3, false, steps, d));
    }
    {
        c2::StreamState bad = s;
        std::string d;
        CHECK(!c2::update_stream_state(c, bad, obs, 1.5, false, steps, d));
    }

    // Adaptive online controller: high-shift state -> lower effective accept.
    MockCtx ctx;
    ctx.fallback = answer_out();
    c2::C2Config ac = base_cfg();
    ac.policy = c2::Policy::AdaptiveOnline;
    ac.detect_shift = true;
    ac.warmup_tasks = 0u;
    ac.adapt_gate = true;
    ac.accept_shift = 0.30;
    ac.pre_accept_shift = 0.10;
    ac.fp_penalty_boost = 1.0;
    ac.shift_deep_trigger = 1.0;
    ac.gate.pre_accept_prob = 0.995;
    ac.gate.pre_reject_prob = 0.30;
    ac.gate.accept_prob = 0.75;
    for (uint32_t i = 0; i < 20u; ++i) ac.shift_model.weights[i] = 0.0;
    ac.shift_model.weights[0] = 8.0;
    ac.shift_model.weights[10] = 8.0;
    ac.shift_model.bias = -0.5;
    c2::StreamState st0;
    st0.initialized = true;
    st0.tasks_seen = 50u;
    st0.ewma = ac.baseline_means;
    st0.ewma[0] += 0.15;
    st0.shift_prob_ewma = 0.5;
    double pchk = 0.0;
    CHECK(c2::predict_shift_probability(ac, st0.ewma, pchk));
    CHECK(pchk > 0.5);
    c2::StreamState st_before = st0;
    c2::Result r = c2::run_controller(treq(), ac, &st0, cbs(ctx));
    CHECK(r.online_adapted);
    CHECK(r.shift_prob > 0.5);
    CHECK(r.effective_accept_prob > ac.gate.accept_prob);
    CHECK(r.effective_pre_accept_prob > ac.gate.pre_accept_prob);
    CHECK(r.state_digest_before == st_before.chain_sha256);
    CHECK(r.state_digest_after == st0.chain_sha256);
    CHECK(r.state_digest_after != r.state_digest_before);
    CHECK(st0.tasks_seen == 51u);
    std::string why;
    CHECK_MSG(c2::verify_result_receipt(r, &why), why);

    // AdaptiveOnline requires a stream state.
    MockCtx ctx_ns;
    ctx_ns.fallback = answer_out();
    c2::Result r_ns = c2::run_controller(treq(), ac, nullptr, cbs(ctx_ns));
    CHECK(!r_ns.accepted);
    CHECK(r_ns.status_token == "NODATA:missing-stream-state");
    CHECK(c2::verify_result_receipt(r_ns, &why));

    // Warmup suppresses shift probability even if state deviates.
    c2::StreamState st_w = st_before;
    ac.warmup_tasks = 100u;
    c2::Result r_w = c2::run_controller(treq(), ac, &st_w, cbs(ctx));
    CHECK(r_w.shift_prob == 0.0);
    CHECK(r_w.effective_accept_prob == ac.gate.accept_prob);

    // Dead-zone suppresses adaptation despite non-zero raw shift probability.
    {
        MockCtx dc;
        dc.fallback = answer_out();
        c2::C2Config dz = ac;
        dz.warmup_tasks = 0u;
        dz.shift_deadzone = 0.95;
        c2::StreamState st_d = st_before;
        c2::Result r_d = c2::run_controller(treq(), dz, &st_d, cbs(dc));
        CHECK(r_d.shift_prob > 0.5);
        CHECK(r_d.adapt_shift_prob == 0.0);
        CHECK(!r_d.online_adapted);
        CHECK(r_d.effective_accept_prob == dz.gate.accept_prob);
        CHECK(c2::verify_result_receipt(r_d, &why));
        // Tamper adapt_shift_prob -> canonical mismatch fails.
        c2::Result t = r_d;
        t.adapt_shift_prob = 0.5;
        CHECK(!c2::verify_result_receipt(t, &why));
    }

    // Adaptive halt: after first answer rejected, high shift + risk penalty
    // halts before trying the second mechanism.
    {
        MockCtx hc;
        hc.fallback = answer_out();
        hc.vscore["pre.verifier"] = 0.5;
        hc.vscore["judge.verifier"] = 0.2;
        c2::C2Config hcfg = base_cfg();
        hcfg.policy = c2::Policy::AdaptiveOnline;
        hcfg.warmup_tasks = 0u;
        hcfg.adapt_gate = false;
        hcfg.adapt_halt = true;
        hcfg.halt_risk_penalty = 2.0;
        hcfg.selection.allow_early_abstain = false;
        hcfg.gate.pre_accept_prob = 0.995;
        hcfg.gate.pre_reject_prob = 0.05;
        hcfg.gate.accept_prob = 0.95;
        for (uint32_t i = 0; i < 20u; ++i)
            hcfg.shift_model.weights[i] = 0.0;
        hcfg.shift_model.weights[10] = 10.0;
        hcfg.shift_model.bias = 0.0;
        c2::StreamState hs;
        hs.initialized = true;
        hs.tasks_seen = 50u;
        hs.ewma = hcfg.baseline_means;
        hs.ewma[0] += 0.2;
        c2::Result hr = c2::run_controller(treq(), hcfg, &hs, cbs(hc));
        CHECK(!hr.accepted);
        CHECK(hr.adaptive_halt_triggered);
        CHECK(hr.halt_decision.find("adaptive-halt") == 0u);
        CHECK(hr.steps.size() == 1u);
        CHECK(hr.status_token == "ABSTAIN:adaptive-halt");
        CHECK(c2::verify_result_receipt(hr, &why));
    }

    // Route adaptation: online proxy flips first choice from Direct to Refine.
    {
        MockCtx rc;
        rc.fallback = answer_out();
        c2::C2Config rcfg = base_cfg();
        rcfg.policy = c2::Policy::AdaptiveOnline;
        rcfg.warmup_tasks = 0u;
        rcfg.adapt_route = true;
        rcfg.route_blend_max = 1.0;
        rcfg.selection.allow_early_abstain = false;
        rcfg.gate.pre_accept_prob = 0.995;
        rcfg.gate.pre_reject_prob = 0.05;
        rcfg.gate.accept_prob = 0.10; // reject to see route? accept fine
        // Frozen stats same across mechanisms; tie-break picks Direct.
        for (uint32_t i = 0; i < 5u; ++i) {
            rcfg.calibration.global.mech[i].answer_correct_prob = 0.5;
        }
        // Make Refine (4) online proxy high and Direct (0) low.
        rcfg.calibration.global.mech[4].answer_correct_prob = 0.4;
        for (uint32_t i = 0; i < 20u; ++i)
            rcfg.shift_model.weights[i] = 0.0;
        rcfg.shift_model.weights[10] = 10.0;
        rcfg.shift_model.bias = 0.0;
        c2::StreamState rs;
        rs.initialized = true;
        rs.tasks_seen = 50u;
        rs.ewma = rcfg.baseline_means;
        rs.ewma[0] += 0.2;
        for (uint32_t i = 0; i < 5u; ++i) {
            rs.mech[i].n = 10.0;
            rs.mech[i].ans = 9.0;
            rs.mech[i].pre_n = 10.0;
            rs.mech[i].judge_n = 10.0;
        }
        rs.mech[0].pre_sum = 3.0;
        rs.mech[0].judge_sum = 3.0;
        rs.mech[4].pre_sum = 9.0;
        rs.mech[4].judge_sum = 9.0;
        c2::Result rr = c2::run_controller(treq(), rcfg, &rs, cbs(rc));
        CHECK(!rr.steps.empty());
        CHECK(rr.steps[0].mechanism == p2::Mechanism::Refine);
        CHECK(c2::verify_result_receipt(rr, &why));
    }
}

void test_policies_and_controls() {
    std::string why;
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.policy = c2::Policy::AlwaysPassRoute;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r.accepted);
        CHECK(r.verifier_calls == 0u);
        CHECK(r.status_token == "OK:always-pass-unverified");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.policy = c2::Policy::SelfGraded;
        c.gate.self_grade_threshold = 0.55;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r.accepted);
        CHECK(ctx.self_calls == 1u);
        CHECK(r.status_token == "OK:self-graded");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.policy = c2::Policy::PlainSinglePass;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r.verifier_calls == 0u);
        CHECK(r.status_token == "OK:single-pass-unverified");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.policy = c2::Policy::BestSafeLoop;
        c.budget.max_loop_rounds = 2u;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r.accepted);
        CHECK(r.loop_rounds == 2u);
        CHECK(r.status_token == "OK:best-safe-loop-unverified");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.policy = c2::Policy::RandomSeeded;
        c.seed = 1234u;
        c.gate.pre_accept_prob = 0.995;
        c.gate.pre_reject_prob = 0.05;
        c.gate.accept_prob = 0.10; // reject all to observe order? still records first
        c2::Result r1 = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        c2::Result r2 = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(r1.receipt_sha256 == r2.receipt_sha256);
        CHECK(c2::verify_result_receipt(r1, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.policy = c2::Policy::StaticFamilyOrder;
        c.family_orders["factual"] = {p2::Mechanism::Refine,
                                      p2::Mechanism::Direct,
                                      p2::Mechanism::Consensus,
                                      p2::Mechanism::AcquireEvidence,
                                      p2::Mechanism::SymbolicDeduce};
        c.static_order = c.family_orders["factual"];
        c.static_abstain_prob_threshold = 0.5;
        c.calibration.entries["factual|d1"] =
            c.calibration.global;
        c.calibration.entries["factual|d1"].gold_abstain_prob = 0.9;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.abstained);
        CHECK(r.status_token == "ABSTAIN:static-abstain-prior");
        CHECK(r.mechanism_calls == 0u);
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out();
        c2::C2Config c = base_cfg();
        c.policy = c2::Policy::StaticUtilityDiverse;
        ctx.mechanism_invalid_kind = true;
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "RED:invalid-outcome-kind");
        CHECK(c2::verify_result_receipt(r, &why));
    }
    {
        MockCtx ctx;
        ctx.fallback = answer_out("right", 0.9, 1.0);
        ctx.mechanism_invalid_conf = true;
        c2::C2Config c = base_cfg();
        c2::Result r = c2::run_controller(treq(), c, nullptr, cbs(ctx));
        CHECK(!r.accepted);
        CHECK(r.status_token == "RED:invalid-confidence");
        CHECK(c2::verify_result_receipt(r, &why));
    }
}

void test_stream_continuity_and_receipt_tamper() {
    std::string why;
    MockCtx ctx;
    ctx.fallback = answer_out();
    c2::C2Config c = base_cfg();
    c.policy = c2::Policy::AdaptiveOnline;
    c.warmup_tasks = 0u;
    c.adapt_gate = true;
    c.accept_shift = 0.2;
    c.gate.pre_accept_prob = 0.995;
    c.gate.pre_reject_prob = 0.30;
    c.gate.accept_prob = 0.65;
    c2::StreamState s;
    c2::Result r1 = c2::run_controller(treq(), c, &s, cbs(ctx));
    CHECK(r1.accepted);
    CHECK(r1.state_digest_before.empty());
    CHECK(!r1.state_digest_after.empty());
    CHECK(r1.state_digest_after == s.chain_sha256);
    c2::Result r2 = c2::run_controller(treq(), c, &s, cbs(ctx));
    CHECK(r2.state_digest_before == r1.state_digest_after);
    CHECK(r2.state_digest_after != r2.state_digest_before);
    CHECK(r2.state_digest_after == s.chain_sha256);
    CHECK(c2::verify_result_receipt(r2, &why));
    CHECK(s.tasks_seen == 2u);
    // Same deterministic sequence in fresh state.
    c2::StreamState s_alt;
    MockCtx ctx_alt;
    ctx_alt.fallback = answer_out();
    c2::Result a1 = c2::run_controller(treq(), c, &s_alt, cbs(ctx_alt));
    c2::Result a2 = c2::run_controller(treq(), c, &s_alt, cbs(ctx_alt));
    CHECK(a1.receipt_sha256 == r1.receipt_sha256);
    CHECK(a2.receipt_sha256 == r2.receipt_sha256);

    {
        c2::Result t = r2;
        t.total_cost_units += 0.01;
        CHECK(!c2::verify_result_receipt(t, &why));
        CHECK(why == "cost-accounting-mismatch" || why == "canonical-mismatch");
    }
    {
        c2::Result t = r2;
        t.receipt_canonical += " ";
        CHECK(!c2::verify_result_receipt(t, &why));
    }
    {
        c2::Result t = r2;
        t.state_digest_after = std::string(64u, '0');
        CHECK(!c2::verify_result_receipt(t, &why));
        CHECK(why == "canonical-mismatch" || why == "state-chain-mismatch");
    }
    {
        c2::Result t = r2;
        t.observations[0] += 0.01;
        // Re-seal maliciously: verify should still catch state chain mismatch.
        t.receipt_canonical = c2::canonical_result_json(t);
        t.receipt_sha256 = c2::sha256_hex(t.receipt_canonical);
        CHECK(!c2::verify_result_receipt(t, &why));
        CHECK(why == "update-digest-mismatch");
    }
    {
        c2::Result t = r2;
        t.budget_max_cost_units = 0.1;
        t.receipt_canonical = c2::canonical_result_json(t);
        t.receipt_sha256 = c2::sha256_hex(t.receipt_canonical);
        CHECK(!c2::verify_result_receipt(t, &why));
        CHECK(why == "hard-cost-budget-exceeded");
    }
    {
        c2::Result t = r2;
        t.min_distinct_channels_required = 3u;
        t.receipt_canonical = c2::canonical_result_json(t);
        t.receipt_sha256 = c2::sha256_hex(t.receipt_canonical);
        CHECK(!c2::verify_result_receipt(t, &why));
        CHECK(why == "accepted-diversity-insufficient");
    }
    {
        c2::Result t = r2;
        t.steps[0].gate_calls[1].owner_id = t.steps[0].gate_calls[0].owner_id;
        t.receipt_canonical = c2::canonical_result_json(t);
        t.receipt_sha256 = c2::sha256_hex(t.receipt_canonical);
        CHECK(!c2::verify_result_receipt(t, &why));
        CHECK(why == "update-digest-mismatch");
    }
    {
        c2::Result t = r2;
        t.steps[0].gate_calls[1].owner_id = t.steps[0].gate_calls[0].owner_id;
        t.stream_update_digest = c2::build_update_digest(
            t.observations, t.shift_prob, t.accepted, t.steps);
        const std::string prev = t.state_digest_before.empty()
                                     ? std::string("p2c2-genesis")
                                     : t.state_digest_before;
        t.state_digest_after =
            c2::sha256_hex(c2::sha256_hex(prev) + "\n" + t.stream_update_digest);
        t.receipt_canonical = c2::canonical_result_json(t);
        t.receipt_sha256 = c2::sha256_hex(t.receipt_canonical);
        CHECK(!c2::verify_result_receipt(t, &why));
        CHECK(why == "accepted-duplicate-owner");
    }
}

} // namespace

int main() {
    test_config_validation();
    test_basic_diverse_gate();
    test_fail_closed_tamper();
    test_deep_and_tool_escalation();
    test_online_detector_and_adaptation();
    test_policies_and_controls();
    test_stream_continuity_and_receipt_tamper();
    std::printf("P2C2_TEST passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
