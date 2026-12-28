// Standalone C++17 unit tests / cutwires for P2-C3 cognitive control extension.
// SYNTHETIC fixtures only; deterministic classical CPU; no live-model claim.

#include "cyber_llama/cognitive_control_phase2_c3.hpp"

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
namespace c3 = cyber_llama::cognitive_control_phase2_c3;

struct MockCtx {
    std::map<std::pair<p2::Mechanism, uint32_t>, p2::MechanismOutput> by_attempt;
    p2::MechanismOutput fallback;
    std::map<std::string, double> vscore;
    std::map<std::string, double> vcost;
    std::map<std::string, std::string> vowner;
    std::map<std::string, std::string> vchannel;
    std::string shared_owner;
    bool verify_fail = false;
    bool verify_bad_id = false;
    bool verify_bad_channel = false;
    bool verify_bad_score = false;
    bool verify_bad_cost = false;
    uint8_t verify_rank = 2;
    bool self_fail = false;
    double self_score = 0.9;
    double self_cost = 0.2;
    uint32_t mechanism_calls = 0;
    uint32_t verify_calls = 0;
    uint32_t self_calls = 0;
};

p2::MechanismOutput answer_out(const std::string & ans = "right",
                               double conf = 0.9, double cost = 0.5,
                               uint64_t bytes = 32) {
    p2::MechanismOutput o;
    o.kind = p2::OutcomeKind::Answer;
    o.status_token = "OK:synthetic";
    o.answer = ans;
    o.confidence = conf;
    o.cost_units = cost;
    o.bytes = bytes;
    return o;
}

bool mock_mechanism(void * user, const p2::MechanismRequest & in,
                    p2::MechanismOutput & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->mechanism_calls += 1u;
    auto it = c->by_attempt.find({in.mechanism, in.attempt});
    if (it != c->by_attempt.end()) out = it->second;
    else if (c->fallback.kind != p2::OutcomeKind::NoData ||
             !c->fallback.answer.empty())
        out = c->fallback;
    else {
        out = p2::MechanismOutput{};
        out.kind = p2::OutcomeKind::NoData;
        out.status_token = "NODATA:synthetic-unavailable";
    }
    return true;
}

bool mock_verify(void * user, const c2::C2VerifyRequest & in,
                 c2::C2VerifyResult & out) {
    auto * c = static_cast<MockCtx *>(user);
    c->verify_calls += 1u;
    if (c->verify_fail) return false;
    out = c2::C2VerifyResult{};
    out.ok = true;
    out.verifier_id = c->verify_bad_id ? "wrong.id" : in.verifier_id;
    if (!c->shared_owner.empty()) out.owner_id = c->shared_owner;
    else {
        auto oit = c->vowner.find(in.verifier_id);
        out.owner_id = (oit == c->vowner.end())
                           ? ("owner." + in.verifier_id)
                           : oit->second;
    }
    auto cit = c->vchannel.find(in.verifier_id);
    std::string def_channel = "channel." + in.verifier_id;
    if (in.verifier_id == "pre.verifier") def_channel = "channel.pre";
    else if (in.verifier_id == "judge.verifier") def_channel = "channel.judge";
    else if (in.verifier_id == "deep.verifier") def_channel = "channel.deep";
    else if (in.verifier_id == "tool.verifier") def_channel = "channel.tool";
    out.channel_id = c->verify_bad_channel
                         ? "wrong.channel"
                         : ((cit == c->vchannel.end()) ? def_channel
                                                       : cit->second);
    out.independence_rank = c->verify_rank;
    auto sit = c->vscore.find(in.verifier_id);
    out.score = (sit == c->vscore.end()) ? 0.5 : sit->second;
    auto coit = c->vcost.find(in.verifier_id);
    out.cost_units = (coit == c->vcost.end()) ? 0.1 : coit->second;
    out.bytes = 16u;
    out.abstain = false;
    out.status_token = "OK";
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
    out.ok = true;
    out.score = c->self_score;
    out.cost_units = c->self_cost;
    out.bytes = 8u;
    out.status_token = "OK:synthetic-self-grade";
    return true;
}

c2::C2Config base_c2_cfg() {
    c2::C2Config c = c2::default_config();
    c.policy = c2::Policy::StaticUtilityDiverse;
    c.selection.allow_early_abstain = false;
    c.budget.max_cost_units = 6.0;
    c.budget.max_bytes = 4096u;
    c.budget.max_mechanism_calls = 8u;
    c.budget.max_verifier_calls = 8u;
    c.budget.max_tool_calls = 2u;
    for (uint32_t i = 0; i < 5u; ++i) {
        p2::MechanismStats & s = c.calibration.global.mech[i];
        s.answer_prob = 0.9;
        s.answer_correct_prob = 0.5;
        s.abstain_prob = 0.0;
        s.abstain_correct_prob = 0.0;
        s.mean_cost = 0.5;
        s.mean_tool_calls = 0.0;
        s.gate_catch_prob = 0.7;
    }
    c.calibration.global.gold_abstain_prob = 0.0;
    c.channels[0].enabled = true;
    c.channels[0].verifier_id = "pre.verifier";
    c.channels[0].channel_id = "channel.pre";
    c.channels[1].enabled = true;
    c.channels[1].verifier_id = "judge.verifier";
    c.channels[1].channel_id = "channel.judge";
    c.channels[2].enabled = true;
    c.channels[2].verifier_id = "deep.verifier";
    c.channels[2].channel_id = "channel.deep";
    c.channels[3].enabled = false;
    c.channels[3].verifier_id = "tool.verifier";
    c.channels[3].channel_id = "channel.tool";
    c.min_distinct_owners = 2u;
    c.min_distinct_channels = 2u;
    return c;
}

c3::C3Config base_c3_cfg() {
    c3::C3Config c = c3::default_config();
    c.base = base_c2_cfg();
    c.detector_enabled = false;
    c.feedback_enabled = false;
    c.channel_calibration_enabled = false;
    c.safety_guard_enabled = false;
    c.route_feedback_enabled = false;
    c.active_audit_enabled = false;
    c.detector_warmup = 0u;
    c.slow_alpha = 0.25;
    c.fast_alpha = 0.50;
    c.det_weights.fill(0.0);
    c.det_bias = -4.0;
    c.baseline_means.fill(0.5);
    c.baseline_std.fill(0.25);
    return c;
}

p2::TaskRequest treq(const std::string & fam = "factual",
                     const std::string & id = "t1") {
    p2::TaskRequest r;
    r.task_id = id;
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
    c3::C3Config c = c3::default_config();
    std::string why;
    CHECK(c3::validate_config(c, &why));
    CHECK_MSG(why.empty(), why);
    const std::string d = c3::config_digest(c);
    CHECK(d.size() == 64u);
    CHECK(c3::config_digest(c) == d);
    CHECK(std::string(c3::execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(c3::scope_note()).find("synthetic") != std::string::npos);
    CHECK(c3::is_stateful(c));
    c3::C3Config stat = base_c3_cfg();
    CHECK(!c3::is_stateful(stat));
    {
        c3::C3Config x = c;
        x.slow_alpha = 0.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.slow_alpha = 1.2;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.fast_alpha = 0.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.cusum_k = -0.1;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.ph_delta = -0.1;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.detector_warmup = 1000001u;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.det_weights[3] = std::numeric_limits<double>::quiet_NaN();
        CHECK(!c3::validate_config(x, &why));
        CHECK(why == "invalid-detector-model");
    }
    {
        c3::C3Config x = c;
        x.det_bias = std::numeric_limits<double>::infinity();
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.baseline_std[0] = 0.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.det_prob_scale = 0.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.det_prob_scale = 5.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.channel_ref_correct[0] = 1.5;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.cal_decay = 0.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.cal_decay = 1.2;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.cal_max_offset = -0.1;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.safety_fp_target = 1.5;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.safety_gain = 11.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.route_max_delta = 1.5;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.audit_max_per_task = 17u;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.policy_version.clear();
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.feedback_min_det_prob = -0.1;
        CHECK(!c3::validate_config(x, &why));
        x.feedback_min_det_prob = 1.5;
        CHECK(!c3::validate_config(x, &why));
        x.feedback_min_det_prob = 0.5;
        CHECK(c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.feedback_enabled = true;
        CHECK(!c3::validate_config(x, &why));
        x.active_audit_enabled = true;
        CHECK(c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.base.budget.max_cost_units = 0.0;
        CHECK(!c3::validate_config(x, &why));
    }
    {
        c3::C3Config x = c;
        x.det_weights[0] = 0.5;
        CHECK(c3::config_digest(x) != d);
    }
    {
        c3::C3Config x = c;
        x.feedback_enabled = true;
        x.channel_calibration_enabled = true;
        CHECK(c3::config_digest(x) != d);
    }
    {
        c3::C3Config x = c;
        x.slow_alpha = 0.11;
        CHECK(c3::config_digest(x) != d);
    }
}

void test_c3_basic_and_static_wrapper() {
    MockCtx ctx;
    ctx.fallback = answer_out();
    ctx.vscore["pre.verifier"] = 0.9;
    ctx.vscore["judge.verifier"] = 0.9;
    c3::C3Config c = base_c3_cfg();
    c.base.gate.pre_accept_prob = 0.99;
    c.base.gate.pre_reject_prob = 0.30;
    c.base.gate.accept_prob = 0.65;
    c3::Result r = c3::run_controller(treq(), c, nullptr, cbs(ctx));
    CHECK(r.inner.accepted);
    CHECK(r.inner.steps.size() == 1u);
    CHECK(r.inner.steps[0].gate_calls.size() == 2u);
    CHECK(r.inner.steps[0].gate_calls[0].owner_id !=
          r.inner.steps[0].gate_calls[1].owner_id);
    CHECK(r.inner.steps[0].gate_calls[0].channel_id !=
          r.inner.steps[0].gate_calls[1].channel_id);
    CHECK(r.raw_gate_scores.size() == r.inner.steps.size());
    CHECK(r.raw_gate_scores[0].size() == 2u);
    std::string why;
    CHECK_MSG(c3::verify_result_receipt(r, &why), why);
    // Determinism.
    c3::Result r2 = c3::run_controller(treq(), c, nullptr, cbs(ctx));
    CHECK(r2.receipt_sha256 == r.receipt_sha256);

    // Invalid config fail-closed + valid sealed receipt.
    {
        c3::C3Config x = c;
        x.slow_alpha = -1.0;
        MockCtx ic;
        ic.fallback = answer_out();
        c3::Result bad = c3::run_controller(treq(), x, nullptr, cbs(ic));
        CHECK(!bad.inner.accepted);
        CHECK(bad.inner.status_token == "NODATA:invalid-c3-config");
        CHECK(c3::verify_result_receipt(bad, &why));
        CHECK(ic.mechanism_calls == 0u);
    }
    // Missing state for stateful config.
    {
        c3::C3Config x = base_c3_cfg();
        x.detector_enabled = true;
        MockCtx ns;
        ns.fallback = answer_out();
        c3::Result bad = c3::run_controller(treq(), x, nullptr, cbs(ns));
        CHECK(!bad.inner.accepted);
        CHECK(bad.inner.status_token == "NODATA:missing-c3-stream-state");
        CHECK(c3::verify_result_receipt(bad, &why));
    }
    // Static controls through C3 wrapper: AlwaysPass, Plain, SelfGrade, Loop.
    {
        MockCtx ac;
        ac.fallback = answer_out();
        c3::C3Config ap = base_c3_cfg();
        ap.base.policy = c2::Policy::AlwaysPassRoute;
        c3::Result ra = c3::run_controller(treq(), ap, nullptr, cbs(ac));
        CHECK(ra.inner.accepted);
        CHECK(ra.inner.verifier_calls == 0u);
        CHECK(c3::verify_result_receipt(ra, &why));
    }
    {
        MockCtx pc;
        pc.fallback = answer_out();
        c3::C3Config pl = base_c3_cfg();
        pl.base.policy = c2::Policy::PlainSinglePass;
        c3::Result rp = c3::run_controller(treq(), pl, nullptr, cbs(pc));
        CHECK(rp.inner.accepted);
        CHECK(rp.inner.verifier_calls == 0u);
        CHECK(c3::verify_result_receipt(rp, &why));
    }
    {
        MockCtx sc;
        sc.fallback = answer_out();
        sc.self_score = 0.9;
        c3::C3Config sg = base_c3_cfg();
        sg.base.policy = c2::Policy::SelfGraded;
        sg.base.gate.self_grade_threshold = 0.55;
        c3::Result rs = c3::run_controller(treq(), sg, nullptr, cbs(sc));
        CHECK(rs.inner.accepted);
        CHECK(sc.self_calls > 0u);
        CHECK(c3::verify_result_receipt(rs, &why));
    }
    {
        MockCtx bc;
        bc.fallback = answer_out();
        c3::C3Config bs = base_c3_cfg();
        bs.base.policy = c2::Policy::BestSafeLoop;
        c3::Result rb = c3::run_controller(treq(), bs, nullptr, cbs(bc));
        CHECK(rb.inner.accepted);
        CHECK(rb.inner.loop_rounds >= 1u);
        CHECK(c3::verify_result_receipt(rb, &why));
    }
    // Hard budget respected: answer cost > budget -> not accepted.
    {
        MockCtx hc;
        hc.fallback = answer_out("right", 0.9, 10.0, 64);
        c3::C3Config hb = base_c3_cfg();
        hb.base.budget.max_cost_units = 0.5;
        c3::Result rh = c3::run_controller(treq(), hb, nullptr, cbs(hc));
        CHECK(!rh.inner.accepted);
        CHECK(rh.inner.total_cost_units <= 0.5 + 1e-9);
        CHECK(c3::verify_result_receipt(rh, &why));
    }
    // Fail-closed owner/channel diversity.
    {
        MockCtx tc;
        tc.fallback = answer_out();
        tc.vscore["pre.verifier"] = 0.9;
        tc.vscore["judge.verifier"] = 0.9;
        tc.shared_owner = "same.owner";
        c3::C3Config x = base_c3_cfg();
        x.base.gate.pre_accept_prob = 0.99;
        x.base.min_distinct_owners = 2u;
        c3::Result rt = c3::run_controller(treq(), x, nullptr, cbs(tc));
        CHECK(!rt.inner.accepted);
        CHECK(c3::verify_result_receipt(rt, &why));
    }
    {
        MockCtx tc;
        tc.fallback = answer_out();
        tc.verify_bad_channel = true;
        c3::C3Config x = base_c3_cfg();
        c3::Result rt = c3::run_controller(treq(), x, nullptr, cbs(tc));
        CHECK(!rt.inner.accepted);
        CHECK(rt.inner.status_token.find("TAMPER") != std::string::npos);
        CHECK(c3::verify_result_receipt(rt, &why));
    }
}

void test_detector_state_and_probability() {
    c3::C3Config c = base_c3_cfg();
    c.detector_enabled = true;
    c.slow_alpha = 0.1;
    c.fast_alpha = 0.5;
    c.cusum_k = 0.5;
    c.ph_delta = 0.25;
    c.baseline_means.fill(0.5);
    c.baseline_std.fill(0.25);
    c.det_weights.fill(0.0);
    c.det_bias = -1.0;
    c.det_weights[0] = 2.0;
    c3::StreamState s;
    CHECK(!s.detector_initialized);
    CHECK(c3::stream_state_digest(s).size() == 64u);
    std::array<double, c3::kObsDim> obs{};
    obs.fill(0.5);
    CHECK(c3::advance_detector_state(c, s, obs));
    CHECK(s.detector_initialized);
    CHECK(s.slow[0] == 0.5);
    CHECK(s.fast[0] == 0.5);
    // features baseline at steady state are zero.
    auto f0 = c3::detector_features(c, s);
    for (size_t i = 0; i < c3::kC3FeatureDim; ++i)
        CHECK(std::fabs(f0[i]) < 1e-12);
    // deviation pushes slow/fast and CUSUM/PH upward.
    std::array<double, c3::kObsDim> hi = obs;
    hi[0] = 0.9;
    for (int i = 0; i < 12; ++i)
        CHECK(c3::advance_detector_state(c, s, hi));
    auto f1 = c3::detector_features(c, s);
    CHECK(f1[0] > 1.0);
    CHECK(f1[10] > 1.0);
    CHECK(f1[30] > 0.0);
    CHECK(f1[42] > 0.0);
    double p0 = 0.0, p1 = 0.0;
    CHECK(c3::predict_shift_probability(c, s, p0));
    CHECK(p0 > 0.5);
    c3::StreamState s_low;
    s_low.detector_initialized = true;
    s_low.slow.fill(0.5);
    s_low.fast.fill(0.5);
    CHECK(c3::predict_shift_probability(c, s_low, p1));
    CHECK(p1 < 0.35);
    // deterministic update and nan rejection.
    c3::StreamState a = s, b = s;
    std::array<double, c3::kObsDim> obs2 = obs;
    obs2[1] = 0.7;
    CHECK(c3::advance_detector_state(c, a, obs2));
    CHECK(c3::advance_detector_state(c, b, obs2));
    CHECK(c3::stream_state_digest(a) == c3::stream_state_digest(b));
    std::array<double, c3::kObsDim> bad = obs;
    bad[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!c3::advance_detector_state(c, a, bad));
    // Detector probability injection / warmup and tamper.
    c3::C3Config cfg = base_c3_cfg();
    cfg.detector_enabled = true;
    cfg.detector_warmup = 0u;
    cfg.base.policy = c2::Policy::AdaptiveOnline;
    cfg.base.detect_shift = true;
    cfg.base.warmup_tasks = 0u;
    cfg.det_weights.fill(0.0);
    cfg.det_weights[0] = 4.0;
    cfg.det_bias = -1.0;
    c3::StreamState st;
    st.detector_initialized = true;
    st.tasks_seen = 10u;
    st.slow.fill(0.5);
    st.fast.fill(0.5);
    st.slow[0] = 0.9;
    st.fast[0] = 0.9;
    st.c3_chain_sha256 = "abc";
    st.inner.initialized = true;
    st.inner.tasks_seen = 10u;
    st.inner.shift_prob_ewma = 0.0;
    MockCtx ctx;
    ctx.fallback = answer_out();
    ctx.vscore["pre.verifier"] = 0.9;
    ctx.vscore["judge.verifier"] = 0.9;
    c3::Result r = c3::run_controller(treq(), cfg, &st, cbs(ctx));
    CHECK(r.detector_active);
    CHECK(r.det_prob > 0.5);
    CHECK(std::fabs(r.injected_shift_prob - r.det_prob) < 1e-9);
    std::string why;
    CHECK_MSG(c3::verify_result_receipt(r, &why), why);
    c3::Result t = r;
    t.det_prob += 0.01;
    CHECK(!c3::verify_result_receipt(t, &why));
    t = r;
    t.inner.shift_prob = 0.0;
    CHECK(!c3::verify_result_receipt(t, &why));
    // Warmup suppresses detector active.
    cfg.detector_warmup = 100u;
    c3::StreamState st2;
    st2.detector_initialized = true;
    st2.tasks_seen = 2u;
    st2.slow.fill(0.5);
    st2.fast.fill(0.5);
    c3::Result rw = c3::run_controller(treq(), cfg, &st2, cbs(ctx));
    CHECK(!rw.detector_active);
    CHECK(rw.det_prob == 0.0);
    CHECK(rw.injected_shift_prob == 0.0);
    CHECK(c3::verify_result_receipt(rw, &why));
}

void test_channel_calibration_feedback() {
    c3::C3Config c = base_c3_cfg();
    c.detector_enabled = true;
    c.detector_warmup = 100u; // detector active suppressed, state still updates
    c.feedback_enabled = true;
    c.channel_calibration_enabled = true;
    c.cal_decay = 0.97;
    c.cal_shrink = 4.0;
    c.cal_min_labels = 4.0;
    c.cal_max_offset = 0.30;
    c.base.channels[0].verifier_id = "pre.verifier";
    c.base.channels[0].channel_id = "channel.pre";
    c.base.channels[1].verifier_id = "judge.verifier";
    c.base.channels[1].channel_id = "channel.judge";
    c.channel_ref_correct = {0.68, 0.78, 0.80, 0.80};
    c.channel_ref_wrong = {0.32, 0.22, 0.18, 0.20};
    c.base.gate.pre_accept_prob = 0.99;
    c.base.gate.pre_reject_prob = 0.30;
    c.base.gate.accept_prob = 0.65;
    c.base.budget.max_cost_units = 6.0;
    c3::StreamState st;
    MockCtx ctx;
    ctx.fallback = answer_out("right");
    ctx.vscore["pre.verifier"] = 0.90;
    ctx.vscore["judge.verifier"] = 0.90;
    c3::Callbacks cb = cbs(ctx);
    c3::Result last;
    for (int i = 0; i < 12; ++i) {
        p2::TaskRequest rq = treq("factual", "cal" + std::to_string(i));
        c3::Result r = c3::run_controller(rq, c, &st, cb);
        std::string why;
        CHECK_MSG(c3::verify_result_receipt(r, &why), why);
        if (r.inner.accepted) {
            c3::FeedbackPacket fb;
            fb.has_final_label = true;
            fb.final_correct = true;
            std::string fd;
            CHECK(c3::apply_feedback(c, st, r, fb, &fd));
            CHECK(fd == st.c3_chain_sha256);
        }
        last = r;
    }
    CHECK(st.channels[0].bias_estimate > 0.1);
    CHECK(st.channels[0].n_correct > 1.0);
    // Next task applies negative offset to pre channel.
    c3::Result r_next =
        c3::run_controller(treq("factual", "cal_next"), c, &st, cb);
    CHECK(r_next.applied_channel_offsets[0] < -0.05);
    CHECK(r_next.inner.steps.size() == 1u);
    CHECK(!r_next.inner.steps[0].gate_calls.empty());
    // Raw gate score recorded is pre-calibration 0.90; adjusted score lower.
    CHECK(std::fabs(r_next.raw_gate_scores[0][0] - 0.90) < 1e-9);
    const double adj = r_next.inner.steps[0].gate_calls[0].score;
    CHECK(adj < 0.90);
    CHECK(std::fabs(adj - (0.90 + r_next.applied_channel_offsets[0])) < 1e-9);
    std::string why;
    CHECK_MSG(c3::verify_result_receipt(r_next, &why), why);
    // Tamper applied offset / raw score fails verification.
    {
        c3::Result t = r_next;
        t.applied_channel_offsets[0] += 0.05;
        CHECK(!c3::verify_result_receipt(t, &why));
        t = r_next;
        t.receipt_canonical = c3::canonical_result_json(t);
        t.receipt_sha256 = c3::sha256_hex(t.receipt_canonical);
        CHECK(c3::verify_result_receipt(t, &why));
    }
    {
        c3::Result t = r_next;
        t.raw_gate_scores[0][0] = 0.1;
        CHECK(!c3::verify_result_receipt(t, &why));
    }
    // Stale result rejected by apply_feedback.
    {
        c3::FeedbackPacket fb;
        fb.has_final_label = true;
        fb.final_correct = true;
        std::string fd;
        CHECK(!c3::apply_feedback(c, st, last, fb, &fd));
        CHECK(c3::apply_feedback(c, st, r_next, fb, &fd));
        CHECK(!c3::apply_feedback(c, st, r_next, fb, &fd));
    }
    // Detector-gated feedback application: closed gate applies zero offset
    // even when learned channel bias exists; state chain remains valid.
    {
        c3::C3Config gc = c;
        gc.feedback_min_det_prob = 0.50;
        // Detector is warmup-suppressed here (detector_warmup=100), so the
        // feedback application gate must stay closed.
        c3::Result gr = c3::run_controller(
            treq("factual", "gated"), gc, &st, cb);
        CHECK(gr.inner.accepted);
        CHECK(gr.applied_channel_offsets[0] == 0.0);
        CHECK(gr.applied_channel_offsets[1] == 0.0);
        CHECK(!gr.detector_active);
        std::string gwhy;
        CHECK_MSG(c3::verify_result_receipt(gr, &gwhy), gwhy);
    }
    // Wrong-label calibration uses wrong-reference anchor and updates state.
    {
        c3::C3Config wc = c;
        c3::StreamState ws;
        MockCtx wctx;
        wctx.fallback = answer_out("right");
        wctx.vscore["pre.verifier"] = 0.90;
        wctx.vscore["judge.verifier"] = 0.90;
        c3::Callbacks wcb = cbs(wctx);
        for (int i = 0; i < 6; ++i) {
            c3::Result wr = c3::run_controller(
                treq("factual", "wcal" + std::to_string(i)), wc, &ws, wcb);
            if (wr.inner.accepted) {
                c3::FeedbackPacket wfb;
                wfb.has_final_label = true;
                wfb.final_correct = false;
                std::string wfd;
                CHECK(c3::apply_feedback(wc, ws, wr, wfb, &wfd));
            }
        }
        CHECK(ws.channels[0].n_wrong > 1.0);
        CHECK(ws.channels[0].sum_wrong > 0.0);
        CHECK(ws.channels[0].bias_estimate > 0.05);
        CHECK(c3::stream_state_digest(ws) != c3::stream_state_digest(st));
    }
    // Feedback disabled master switch fails closed.
    {
        c3::C3Config off = c;
        off.feedback_enabled = false;
        off.channel_calibration_enabled = false;
        off.route_feedback_enabled = false;
        off.safety_guard_enabled = false;
        off.active_audit_enabled = false;
        c3::FeedbackPacket fb;
        fb.has_final_label = true;
        fb.final_correct = true;
        std::string fd;
        CHECK(!c3::apply_feedback(off, st, r_next, fb, &fd));
        c3::FeedbackPacket empty;
        CHECK(!c3::apply_feedback(c, st, r_next, empty, &fd));
    }
}

void test_safety_guard_and_route_feedback() {
    // Safety guard: repeated accepted false-pass raises threshold.
    c3::C3Config c = base_c3_cfg();
    c.detector_enabled = true;
    c.detector_warmup = 100u;
    c.feedback_enabled = true;
    c.safety_guard_enabled = true;
    c.safety_fp_target = 0.06;
    c.safety_gain = 0.5;
    c.safety_min_labels = 8.0;
    c.safety_max_delta = 0.05;
    c.safety_decay = 0.98;
    c.base.gate.pre_accept_prob = 0.99;
    c.base.gate.accept_prob = 0.65;
    c.base.budget.max_cost_units = 6.0;
    c3::StreamState st;
    MockCtx ctx;
    ctx.fallback = answer_out("right");
    ctx.vscore["pre.verifier"] = 0.9;
    ctx.vscore["judge.verifier"] = 0.9;
    c3::Callbacks cb = cbs(ctx);
    c3::Result last;
    for (int i = 0; i < 14; ++i) {
        c3::Result r = c3::run_controller(
            treq("factual", "sf" + std::to_string(i)), c, &st, cb);
        if (r.inner.accepted) {
            c3::FeedbackPacket fb;
            fb.has_final_label = true;
            fb.final_correct = false; // simulated false pass
            std::string fd;
            CHECK(c3::apply_feedback(c, st, r, fb, &fd));
        }
        last = r;
    }
    CHECK(st.accepted_den >= 8.0);
    CHECK(st.safety_accept_delta > 0.0);
    c3::Result next = c3::run_controller(treq("factual", "sf_next"), c, &st, cb);
    CHECK(next.applied_safety_delta > 0.0);
    CHECK(next.inner.effective_accept_prob >
          c.base.gate.accept_prob + 0.01);
    std::string why;
    CHECK_MSG(c3::verify_result_receipt(next, &why), why);
    {
        c3::Result t = next;
        t.applied_safety_delta = 0.0;
        CHECK(!c3::verify_result_receipt(t, &why));
    }
    // Correct feedback lowers safe delta (or keeps <= target).
    c3::StreamState st2 = st;
    {
        c3::FeedbackPacket fb;
        fb.has_final_label = true;
        fb.final_correct = true;
        std::string fd;
        CHECK(c3::apply_feedback(c, st2, next, fb, &fd));
        CHECK(st2.c3_chain_sha256 != st.c3_chain_sha256);
        // stale chain no longer accepts old result
        CHECK(!c3::apply_feedback(c, st2, next, fb, &fd));
    }

    // Mechanism residual routing feedback.
    c3::C3Config rcfg = base_c3_cfg();
    rcfg.detector_enabled = true;
    rcfg.detector_warmup = 100u;
    rcfg.feedback_enabled = true;
    rcfg.route_feedback_enabled = true;
    rcfg.route_residual_gain = 1.0;
    rcfg.route_residual_shrink = 4.0;
    rcfg.route_max_delta = 0.25;
    rcfg.base.gate.pre_accept_prob = 0.99;
    rcfg.base.gate.accept_prob = 0.65;
    rcfg.base.budget.max_cost_units = 6.0;
    c3::StreamState rst;
    MockCtx rctx;
    rctx.fallback = answer_out("right");
    rctx.vscore["pre.verifier"] = 0.9;
    rctx.vscore["judge.verifier"] = 0.9;
    c3::Callbacks rcb = cbs(rctx);
    for (int i = 0; i < 12; ++i) {
        c3::Result r = c3::run_controller(
            treq("factual", "rt" + std::to_string(i)), rcfg, &rst, rcb);
        if (r.inner.accepted) {
            const size_t mi = static_cast<size_t>(
                r.inner.steps.back().mechanism);
            const p2::CalibrationEntry * ent =
                nullptr;
            (void)ent;
            const double base_p =
                rcfg.base.calibration.global.mech[mi].answer_correct_prob;
            (void)base_p;
            c3::FeedbackPacket fb;
            fb.has_final_label = true;
            fb.final_correct = true;
            std::string fd;
            CHECK(c3::apply_feedback(rcfg, rst, r, fb, &fd));
        }
    }
    bool any_res = false;
    for (const auto & m : rst.mech)
        if (m.residual_est > 0.01) any_res = true;
    CHECK(any_res);
    c3::Result rnext =
        c3::run_controller(treq("factual", "rt_next"), rcfg, &rst, rcb);
    bool any_applied = false;
    for (double v : rnext.applied_mech_residuals)
        if (v > 0.01) any_applied = true;
    CHECK(any_applied);
    CHECK_MSG(c3::verify_result_receipt(rnext, &why), why);
    {
        c3::Result t = rnext;
        t.applied_mech_residuals[0] = 0.2;
        if (std::fabs(t.applied_mech_residuals[0] -
                      rnext.applied_mech_residuals[0]) < 1e-9)
            t.applied_mech_residuals[0] = 0.21;
        CHECK(!c3::verify_result_receipt(t, &why));
    }
}

void test_active_audit_and_chain() {
    c3::C3Config c = base_c3_cfg();
    c.detector_enabled = true;
    c.detector_warmup = 100u;
    c.feedback_enabled = true;
    c.active_audit_enabled = true;
    c.channel_calibration_enabled = true;
    c.audit_max_per_task = 1u;
    c.base.budget.max_mechanism_calls = 1u;
    c.base.budget.max_cost_units = 1.5;
    c.base.selection.allow_early_abstain = false;
    c.base.gate.pre_accept_prob = 0.99;
    c.base.gate.pre_reject_prob = 0.05;
    c.base.gate.accept_prob = 0.99;
    c3::StreamState st;
    MockCtx ctx;
    ctx.fallback = answer_out("wrong_answer");
    ctx.vscore["pre.verifier"] = 0.20;
    ctx.vscore["judge.verifier"] = 0.20;
    c3::Callbacks cb = cbs(ctx);
    c3::Result r = c3::run_controller(treq("factual", "audit1"), c, &st, cb);
    CHECK(!r.inner.accepted);
    CHECK(r.audit_requested);
    CHECK(r.audit_step_index < r.inner.steps.size());
    CHECK(!r.inner.steps[r.audit_step_index].accepted);
    CHECK(r.audit_mechanism ==
          p2::mechanism_name(r.inner.steps[r.audit_step_index].mechanism));
    CHECK(r.audit_uncertainty >= 0.0);
    std::string why;
    CHECK_MSG(c3::verify_result_receipt(r, &why), why);
    // Audit label mismatch fail-closed.
    {
        c3::FeedbackPacket fb;
        fb.has_audit_label = true;
        fb.has_final_label = true; // not accepted -> fail
        fb.audit_step_index = r.audit_step_index;
        fb.audit_correct = true;
        std::string fd;
        CHECK(!c3::apply_feedback(c, st, r, fb, &fd));
        c3::FeedbackPacket fb2;
        fb2.has_audit_label = true;
        fb2.audit_step_index = r.audit_step_index + 1u;
        fb2.audit_correct = true;
        CHECK(!c3::apply_feedback(c, st, r, fb2, &fd));
        CHECK(st.c3_chain_sha256 == r.state_digest_after);
    }
    // Correct audit feedback applied; chain advances and continuity holds.
    {
        c3::FeedbackPacket fb;
        fb.has_audit_label = true;
        fb.audit_step_index = r.audit_step_index;
        fb.audit_correct = true;
        std::string fd;
        const std::string prev = st.c3_chain_sha256;
        CHECK(c3::apply_feedback(c, st, r, fb, &fd));
        CHECK(fd == st.c3_chain_sha256);
        CHECK(fd != prev);
        CHECK(st.last_feedback_digest.size() == 64u);
        bool labelled = false;
        for (const auto & m : st.mech)
            if (m.labelled > 0.0) labelled = true;
        CHECK(labelled);
    }
    const std::string chain_before_r2 = st.c3_chain_sha256;
    c3::Result r2 =
        c3::run_controller(treq("factual", "audit2"), c, &st, cb);
    CHECK(r2.state_digest_before == chain_before_r2);
    CHECK_MSG(c3::verify_result_receipt(r2, &why), why);

    // Receipt tamper: audit fields, state chain, inner receipt, canonical.
    {
        c3::Result t = r;
        t.audit_mechanism = "bogus";
        t.receipt_canonical = c3::canonical_result_json(t);
        t.receipt_sha256 = c3::sha256_hex(t.receipt_canonical);
        CHECK(!c3::verify_result_receipt(t, &why));
        t = r2;
        t.state_digest_after = std::string(64u, '0');
        t.receipt_canonical = c3::canonical_result_json(t);
        t.receipt_sha256 = c3::sha256_hex(t.receipt_canonical);
        CHECK(!c3::verify_result_receipt(t, &why));
        t = r2;
        t.inner.receipt_canonical += " ";
        t.receipt_canonical = c3::canonical_result_json(t);
        t.receipt_sha256 = c3::sha256_hex(t.receipt_canonical);
        CHECK(!c3::verify_result_receipt(t, &why));
        t = r2;
        t.receipt_sha256[0] = 'f';
        CHECK(!c3::verify_result_receipt(t, &why));
    }

    // Multi-task determinism + continuity with detector + feedback chain.
    {
        c3::C3Config cfg = base_c3_cfg();
        cfg.detector_enabled = true;
        cfg.detector_warmup = 1u;
        cfg.slow_alpha = 0.2;
        cfg.fast_alpha = 0.5;
        cfg.baseline_means.fill(0.5);
        cfg.baseline_std.fill(0.25);
        cfg.det_weights.fill(0.0);
        cfg.det_weights[0] = 1.0;
        cfg.det_bias = -2.0;
        cfg.feedback_enabled = true;
        cfg.channel_calibration_enabled = true;
        cfg.safety_guard_enabled = true;
        cfg.active_audit_enabled = true;
        cfg.base.policy = c2::Policy::AdaptiveOnline;
        cfg.base.detect_shift = true;
        cfg.base.warmup_tasks = 0u;
        cfg.base.adapt_gate = true;
        cfg.base.accept_shift = 0.1;
        cfg.base.gate.pre_accept_prob = 0.99;
        cfg.base.gate.accept_prob = 0.65;
        cfg.base.budget.max_cost_units = 6.0;
        c3::StreamState s1, s2;
        MockCtx w1, w2;
        w1.fallback = answer_out("right");
        w2.fallback = answer_out("right");
        w1.vscore["pre.verifier"] = 0.9;
        w2.vscore["pre.verifier"] = 0.9;
        w1.vscore["judge.verifier"] = 0.9;
        w2.vscore["judge.verifier"] = 0.9;
        std::string last_chain;
        for (int i = 0; i < 6; ++i) {
            p2::TaskRequest rq = treq("factual", "det" + std::to_string(i));
            c3::Result a = c3::run_controller(rq, cfg, &s1, cbs(w1));
            c3::Result b = c3::run_controller(rq, cfg, &s2, cbs(w2));
            CHECK(a.receipt_sha256 == b.receipt_sha256);
            CHECK(c3::verify_result_receipt(a, &why));
            CHECK(a.state_digest_before == last_chain);
            CHECK(a.state_digest_after.size() == 64u);
            CHECK(a.state_digest_after == s1.c3_chain_sha256);
            // Deterministic evaluator feedback on both states.
            c3::FeedbackPacket fb;
            if (a.inner.accepted) {
                fb.has_final_label = true;
                fb.final_correct = true;
            }
            if (a.audit_requested) {
                fb.has_audit_label = true;
                fb.audit_step_index = a.audit_step_index;
                fb.audit_correct = false;
            }
            if (fb.has_final_label || fb.has_audit_label) {
                std::string fd1, fd2;
                CHECK(c3::apply_feedback(cfg, s1, a, fb, &fd1));
                CHECK(c3::apply_feedback(cfg, s2, b, fb, &fd2));
                CHECK(fd1 == fd2);
                last_chain = fd1;
            } else {
                last_chain = a.state_digest_after;
            }
        }
        CHECK(s1.c3_chain_sha256 == s2.c3_chain_sha256);
        CHECK(s1.tasks_seen == 6u);
    }
}

} // namespace

int main() {
    test_config_validation();
    test_c3_basic_and_static_wrapper();
    test_detector_state_and_probability();
    test_channel_calibration_feedback();
    test_safety_guard_and_route_feedback();
    test_active_audit_and_chain();
    std::printf("P2C3_TEST passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
