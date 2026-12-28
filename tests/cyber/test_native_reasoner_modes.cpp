// Synthetic tests for R271 non-deductive mode routing in cyber_llama::reasoner.
// Clean-room C++17, classical CPU only, no model/network/filesystem access.
// Every fixture below is SYNTHETIC and exercises the bounded API contract, not
// open-domain reasoning competence.

#include "cyber_llama/native_reasoner.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::reasoner;
namespace rm = cyber_llama::reason_modes;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char* expr, const char* file, int line,
               const std::string& msg = "") {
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
#define CHECK_MSG(expr, msg) \
    g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

struct JudgeCtx {
    std::string judge_id = "judge-independent";
    JudgeVerdict verdict = JudgeVerdict::Approved;
    int calls = 0;
    JudgeRequest last;
};

JudgeResponse judge_cb(void* raw, const JudgeRequest& req) {
    JudgeCtx* ctx = static_cast<JudgeCtx*>(raw);
    ctx->calls++;
    ctx->last = req;
    JudgeResponse out;
    out.judge_id = ctx->judge_id;
    out.verdict = ctx->verdict;
    out.reason = "synthetic-judge";
    return out;
}

struct ClockCtx {
    uint64_t calls = 0;
    uint64_t base = 0;
    uint64_t step_us = 0;
};

uint64_t clock_cb(void* raw) {
    ClockCtx* ctx = static_cast<ClockCtx*>(raw);
    const uint64_t value = ctx->base + ctx->calls * ctx->step_us;
    ctx->calls++;
    return value;
}

ReasonGraph sealed_graph() {
    ReasonGraph g;
    (void)g.seal(nullptr);
    return g;
}

bool contains(const std::vector<std::string>& v, const std::string& s) {
    for (const std::string& x : v) {
        if (x == s) {
            return true;
        }
    }
    return false;
}

bool has_witness_kind(const std::vector<rm::Witness>& ws,
                      const std::string& kind) {
    for (const rm::Witness& w : ws) {
        if (w.kind == kind) {
            return true;
        }
    }
    return false;
}

rm::Provenance prov(const std::string& source, const std::string& anchor) {
    rm::Provenance p;
    p.source = source;
    p.anchor = anchor;
    return p;
}

void bind_judge(ReasonerRequest& req, JudgeCtx& jc) {
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;
}

// -----------------------------------------------------------------------------
// Shared API / mode names / unsupported / graph safety
// -----------------------------------------------------------------------------
void test_shared_api() {
    CHECK(std::string(reasoning_mode_name(ReasoningMode::Deduction)) ==
          "deduction");
    CHECK(std::string(reasoning_mode_name(ReasoningMode::Abduction)) ==
          "abduction");
    CHECK(std::string(reasoning_mode_name(ReasoningMode::Counterfactual)) ==
          "counterfactual");
    CHECK(std::string(reasoning_mode_name(ReasoningMode::Analogy)) == "analogy");
    CHECK(std::string(reasoning_mode_name(ReasoningMode::Defeasible)) ==
          "defeasible");
    CHECK(std::string(reasoning_mode_name(ReasoningMode::Temporal)) ==
          "temporal");
    CHECK(std::string(epistemic_class_name(
              EpistemicClass::CounterfactualEvaluated)) ==
          "counterfactual-evaluated");
    CHECK(std::string(epistemic_class_name(EpistemicClass::AnalogyMapped)) ==
          "analogy-mapped");
    CHECK(std::string(epistemic_class_name(EpistemicClass::DefeasibleConcluded)) ==
          "defeasible-concluded");
    CHECK(std::string(epistemic_class_name(EpistemicClass::TemporalEvaluated)) ==
          "temporal-evaluated");

    // Unsupported mode value fails closed with typed NODATA.
    ReasonerRequest bad;
    bad.mode = static_cast<ReasoningMode>(99);
    bad.goal_claim = "G";
    const ReasoningResult r = run_reasoner(bad);
    CHECK(r.status == RunStatus::InvalidArgument);
    CHECK(r.reason == "NODATA:unsupported-mode");
    CHECK(r.answer.epistemic == EpistemicClass::Invalid);
    CHECK(r.answer.uncertainty == Uncertainty::Invalid);
    CHECK(!r.answer.verified);
    CHECK(r.answer.text == "NODATA:unsupported-mode");
    CHECK(!verify_reasoning_result(r));

    // Mode path rejects a supplied sealed-then-tampered graph.
    ReasonGraph g;
    const uint32_t n = g.add_node(NodeKind::Claim, "seed", "test", "t#seed");
    CHECK(g.seal(nullptr));
    g.mutable_node(n)->text = "seed-tampered";
    ReasonerRequest tamper;
    tamper.mode = ReasoningMode::Abduction;
    tamper.goal_claim = "G";
    tamper.graph = g;
    JudgeCtx jc;
    bind_judge(tamper, jc);
    const ReasoningResult rt = run_reasoner(tamper);
    CHECK(rt.status == RunStatus::TamperRejected);
    CHECK(rt.reason == "RED:tamper-graph");
    CHECK(rt.answer.epistemic == EpistemicClass::TamperRejected);
    CHECK(rt.answer.uncertainty == Uncertainty::Integrity);
    CHECK(rt.metrics.tamper_rejections == 1u);
    CHECK(jc.calls == 0);
    CHECK(!verify_reasoning_result(rt));

    // Non-empty unsealed graph is rejected; empty unsealed default is allowed
    // for mode requests and is returned sealed.
    ReasonGraph unsealed;
    (void)unsealed.add_node(NodeKind::Claim, "X", "test", "t#x");
    ReasonerRequest ug;
    ug.mode = ReasoningMode::Abduction;
    ug.goal_claim = "G";
    ug.graph = unsealed;
    const ReasoningResult rug = run_reasoner(ug);
    CHECK(rug.status == RunStatus::InvalidArgument);
    CHECK(rug.reason == "NODATA:invalid-request:graph-not-sealed");
    CHECK(!rug.answer.verified);

    ReasonerRequest fresh;
    fresh.mode = ReasoningMode::Abduction;
    fresh.goal_claim = "street_wet";
    fresh.abduction.observations.push_back(
        {"street_wet", prov("sensor", "rain#1")});
    fresh.abduction.abducibles.push_back(
        {"rain", 1, 600000, prov("prior", "rain#p")});
    rm::AbductionRule rule{"r_rain", {"rain"}, "street_wet", 1000000,
                           prov("rule-store", "r_rain#1")};
    fresh.abduction.rules.push_back(rule);
    fresh.abduction_config.max_assumptions = 1;
    fresh.require_independent_judge = false;
    const ReasoningResult rf = run_reasoner(fresh);
    CHECK(rf.status == RunStatus::Ok);
    CHECK(rf.graph.sealed);
    CHECK(rf.graph.verify_integrity());
    CHECK(verify_reasoning_result(rf));
    CHECK(rf.mode == ReasoningMode::Abduction);
    CHECK(rf.mode_status == rm::Status::Ok);
}

// -----------------------------------------------------------------------------
// 1. Abduction
// -----------------------------------------------------------------------------
rm::AbductionProblem abduction_fixture() {
    rm::AbductionProblem p;
    p.observations.push_back({"street_wet", prov("sensor", "rain#1")});
    p.abducibles.push_back(
        {"a_low", 1, 100000, prov("prior", "a_low#p")});
    p.abducibles.push_back(
        {"z_high", 1, 900000, prov("prior", "z_high#p")});
    rm::AbductionRule ra;
    ra.id = "r_low";
    ra.premises = {"a_low"};
    ra.conclusion = "street_wet";
    ra.strength_ppm = 800000;
    ra.provenance = prov("rule-store", "r_low#1");
    p.rules.push_back(ra);
    rm::AbductionRule rz;
    rz.id = "r_high";
    rz.premises = {"z_high"};
    rz.conclusion = "street_wet";
    rz.strength_ppm = 700000;
    rz.provenance = prov("rule-store", "r_high#1");
    p.rules.push_back(rz);
    return p;
}

void test_abduction_mode() {
    ReasonerRequest req;
    req.mode = ReasoningMode::Abduction;
    req.question = "synthetic abduction";
    req.goal_claim = "street_wet";
    req.graph = sealed_graph();
    req.abduction = abduction_fixture();
    req.abduction_config.max_assumptions = 2;
    JudgeCtx jc;
    jc.judge_id = "judge-abduction";
    bind_judge(req, jc);

    const ReasoningResult r = run_abduction_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:abduction");
    CHECK(r.mode == ReasoningMode::Abduction);
    CHECK(r.mode_status == rm::Status::Ok);
    CHECK(r.answer.epistemic == EpistemicClass::HypothesisVerified);
    CHECK(r.answer.uncertainty == Uncertainty::Abduced);
    CHECK(r.answer.verified);
    CHECK(r.answer.judge_approved);
    CHECK(r.answer.statement.find("unique best bounded explanation") !=
          std::string::npos);
    CHECK(r.answer.text.find("[mode: abduction, receipt: ") !=
          std::string::npos);
    CHECK(r.answer.statement.find("assumptions=[z_high]") != std::string::npos);
    CHECK(contains(r.answer.citations, "rain#1"));
    CHECK(contains(r.answer.citations, "z_high#p"));
    CHECK(contains(r.answer.citations, "r_high#1"));
    CHECK(contains(r.answer.citations, "receipt:sha256:" + r.receipt.sha256));
    CHECK(r.certificate.mode == "abduction");
    CHECK(r.certificate.finite_domain_only);
    CHECK(!r.certificate.unbounded_claim);
    CHECK(has_witness_kind(r.witnesses, "selected-explanation"));
    CHECK(r.witnesses.size() == r.certificate.witnesses.size());
    CHECK(!r.receipt.canonical_json.empty());
    CHECK(r.receipt.sha256.size() == 64u);
    CHECK(rm::verify_receipt(r.receipt));
    CHECK(verify_reasoning_result(r));
    CHECK(r.metrics.steps == 1u);
    CHECK(r.metrics.evidence_spans ==
          static_cast<uint32_t>(r.witnesses.size()));
    CHECK(r.metrics.evidence_requests == 0u);
    CHECK(r.metrics.web_requests == 0u);
    CHECK(r.metrics.judge_calls == 1u);
    CHECK(jc.calls == 1);
    CHECK(jc.last.producer_id == std::string(kProducerId));
    CHECK(jc.last.claim == r.answer.statement);
    CHECK(r.control.enabled);
    CHECK(r.control.baseline_ran);
    CHECK(r.control.baseline_would_accept);
    CHECK(!r.control.baseline_agrees);
    CHECK(r.graph.verify_integrity());
    const Node* goal = r.graph.find_node(NodeKind::Claim, "street_wet");
    CHECK(goal != nullptr && goal->status == NodeStatus::Supported);
    bool has_support_edge = false;
    for (const Edge& e : r.graph.edges) {
        if (e.kind == EdgeKind::Supports &&
            e.anchor.rfind("receipt:sha256:", 0u) == 0u) {
            has_support_edge = true;
        }
    }
    CHECK(has_support_edge);
    // Wrapper does not mutate caller's request copy.
    CHECK(req.mode == ReasoningMode::Abduction);

    // Determinism of receipt/certificate/trace across fresh runs.
    JudgeCtx jc2;
    jc2.judge_id = "judge-abduction";
    ReasonerRequest req2 = req;
    bind_judge(req2, jc2);
    const ReasoningResult r2 = run_abduction_reasoner(req2);
    CHECK(r2.receipt.sha256 == r.receipt.sha256);
    CHECK(r2.certificate_digest == r.certificate_digest);
    CHECK(r2.trace_digest == r.trace_digest);
    CHECK(r2.graph.seal_digest == r.graph.seal_digest);

    // Input digest tamper guard.
    ReasonerRequest bad = req;
    bad.abduction_config.expected_input_sha256 = "deadbeef";
    JudgeCtx jct;
    bind_judge(bad, jct);
    const ReasoningResult rt = run_abduction_reasoner(bad);
    CHECK(rt.status == RunStatus::TamperRejected);
    CHECK(rt.reason == "NODATA:tampered");
    CHECK(rt.answer.epistemic == EpistemicClass::TamperRejected);
    CHECK(rt.answer.uncertainty == Uncertainty::Integrity);
    CHECK(!rt.answer.verified);
    CHECK(rt.metrics.tamper_rejections >= 1u);
    CHECK(jct.calls == 0);
    CHECK(has_witness_kind(rt.witnesses, "tamper"));
    CHECK(rm::verify_receipt(rt.receipt));
    CHECK(verify_reasoning_result(rt));
    // Valid expected digest is accepted.
    ReasonerRequest good = req;
    good.abduction_config.expected_input_sha256 = r.input_sha256;
    JudgeCtx jcg;
    bind_judge(good, jcg);
    const ReasoningResult rg = run_abduction_reasoner(good);
    CHECK(rg.status == RunStatus::Ok);
    CHECK(rg.input_sha256 == r.input_sha256);

    // Returned receipt and certificate are bound and tamper-evident.
    ReasoningResult t1 = r;
    t1.receipt.sha256[0] = (t1.receipt.sha256[0] == 'a') ? 'b' : 'a';
    CHECK(!rm::verify_receipt(t1.receipt));
    CHECK(!verify_reasoning_result(t1));
    ReasoningResult t2 = r;
    t2.certificate.claim += "!";
    CHECK(!verify_reasoning_result(t2));
    ReasoningResult t3 = r;
    t3.witnesses[0].value += "!";
    CHECK(!verify_reasoning_result(t3));
    ReasoningResult t4 = r;
    t4.graph.mutable_node(goal->id)->text = "tampered-goal";
    CHECK(!verify_reasoning_result(t4));

    // Underdetermined: two equal-rank explanations -> typed NODATA.
    rm::AbductionProblem u;
    u.observations.push_back({"q", prov("obs", "q#1")});
    u.abducibles.push_back({"x", 1, 500000, prov("prior", "x")});
    u.abducibles.push_back({"y", 1, 500000, prov("prior", "y")});
    u.rules.push_back({"r_x", {"x"}, "q", 1000000, prov("rule", "r_x")});
    u.rules.push_back({"r_y", {"y"}, "q", 1000000, prov("rule", "r_y")});
    ReasonerRequest under;
    under.mode = ReasoningMode::Abduction;
    under.question = "synthetic ambiguous";
    under.goal_claim = "q";
    under.abduction = u;
    under.abduction_config.max_assumptions = 1;
    JudgeCtx jcu;
    bind_judge(under, jcu);
    const ReasoningResult ru = run_abduction_reasoner(under);
    CHECK(ru.status == RunStatus::NoData);
    CHECK(ru.reason == "NODATA:underdetermined");
    CHECK(ru.answer.epistemic == EpistemicClass::NoData);
    CHECK(ru.answer.uncertainty == Uncertainty::NoData);
    CHECK(!ru.answer.verified);
    CHECK(ru.answer.statement.empty());
    CHECK(ru.answer.text == "NODATA:underdetermined");
    CHECK(has_witness_kind(ru.witnesses, "ambiguous-best"));
    CHECK(ru.metrics.judge_calls == 0u);
    CHECK(jcu.calls == 0);
    CHECK(ru.control.baseline_would_accept);
    CHECK(!ru.control.baseline_agrees);
    CHECK(rm::verify_receipt(ru.receipt));
    CHECK(verify_reasoning_result(ru));
    const Node* ugoal = ru.graph.find_node(NodeKind::Claim, "q");
    CHECK(ugoal != nullptr && ugoal->status == NodeStatus::NoData);
    CHECK(ru.answer.citations.size() >= 1u);

    // No consistent explanation.
    rm::AbductionProblem n;
    n.observations.push_back({"missing", prov("obs", "missing#1")});
    n.abducibles.push_back({"x", 1, 500000, prov("prior", "x")});
    ReasonerRequest none;
    none.mode = ReasoningMode::Abduction;
    none.goal_claim = "missing";
    none.abduction = n;
    none.abduction_config.max_assumptions = 2;
    none.callbacks.judge = &judge_cb;
    JudgeCtx jcn;
    none.callbacks.judge_ctx = &jcn;
    const ReasoningResult rn = run_abduction_reasoner(none);
    CHECK(rn.status == RunStatus::NoData);
    CHECK(rn.reason == "NODATA:no-consistent-explanation");
    CHECK(jcn.calls == 0);
    CHECK(has_witness_kind(rn.witnesses, "no-explanation"));
    CHECK(verify_reasoning_result(rn));
}

// -----------------------------------------------------------------------------
// 2. Counterfactual
// -----------------------------------------------------------------------------
rm::CausalModel chain_model() {
    rm::CausalModel m;
    m.nodes.push_back({"Z", true, 2, prov("exo", "Z#1")});
    m.nodes.push_back({"K", true, 1, prov("exo", "K#1")});
    m.nodes.push_back({"X", false, 0, {}});
    m.nodes.push_back({"Y", false, 0, {}});
    rm::CausalMechanism mx;
    mx.target = "X";
    mx.op = rm::CausalOp::Sum;
    mx.inputs = {"Z", "K"};
    mx.provenance = prov("eq", "eq_X#1");
    rm::CausalMechanism my;
    my.target = "Y";
    my.op = rm::CausalOp::Product;
    my.inputs = {"X", "Z"};
    my.provenance = prov("eq", "eq_Y#1");
    m.mechanisms.push_back(mx);
    m.mechanisms.push_back(my);
    return m;
}

void test_counterfactual_mode() {
    ReasonerRequest req;
    req.mode = ReasoningMode::Counterfactual;
    req.question = "synthetic counterfactual";
    req.goal_claim = "counterfactual:do(X=5)";
    req.graph = sealed_graph();
    req.causal_model = chain_model();
    req.interventions.push_back({"X", 5, prov("policy", "do_X#1")});
    JudgeCtx jc;
    jc.judge_id = "judge-cf";
    bind_judge(req, jc);
    const ReasoningResult r = run_counterfactual_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:counterfactual");
    CHECK(r.mode == ReasoningMode::Counterfactual);
    CHECK(r.answer.epistemic == EpistemicClass::CounterfactualEvaluated);
    CHECK(r.answer.uncertainty == Uncertainty::None);
    CHECK(r.answer.verified);
    CHECK(r.answer.judge_approved);
    CHECK(r.answer.statement.find("do(X=5)") != std::string::npos);
    CHECK(r.answer.statement.find("2 variable(s) changed") !=
          std::string::npos);
    CHECK(r.answer.text.find("[mode: counterfactual, receipt: ") !=
          std::string::npos);
    CHECK(contains(r.answer.citations, "Z#1"));
    CHECK(contains(r.answer.citations, "K#1"));
    CHECK(contains(r.answer.citations, "eq_X#1"));
    CHECK(contains(r.answer.citations, "eq_Y#1"));
    CHECK(contains(r.answer.citations, "do_X#1"));
    CHECK(r.certificate.mode == "counterfactual");
    CHECK(has_witness_kind(r.witnesses, "intervention"));
    CHECK(has_witness_kind(r.witnesses, "change"));
    CHECK(rm::verify_receipt(r.receipt));
    CHECK(verify_reasoning_result(r));
    CHECK(jc.calls == 1);
    CHECK(r.control.enabled && r.control.baseline_ran);
    CHECK(!r.control.baseline_agrees);
    const Node* goal =
        r.graph.find_node(NodeKind::Claim, "counterfactual:do(X=5)");
    CHECK(goal != nullptr && goal->status == NodeStatus::Supported);

    // Unidentifiable cyclic model -> typed NODATA.
    rm::CausalModel cyc;
    cyc.nodes.push_back({"A", false, 0, {}});
    cyc.nodes.push_back({"B", false, 0, {}});
    cyc.mechanisms.push_back(
        {"A", rm::CausalOp::Copy, {"B"}, 0, prov("eq", "a")});
    cyc.mechanisms.push_back(
        {"B", rm::CausalOp::Copy, {"A"}, 0, prov("eq", "b")});
    ReasonerRequest ureq;
    ureq.mode = ReasoningMode::Counterfactual;
    ureq.goal_claim = "unidentifiable-model";
    ureq.causal_model = cyc;
    JudgeCtx jcu;
    bind_judge(ureq, jcu);
    const ReasoningResult ru = run_counterfactual_reasoner(ureq);
    CHECK(ru.status == RunStatus::NoData);
    CHECK(ru.reason == "NODATA:unidentifiable");
    CHECK(ru.answer.epistemic == EpistemicClass::NoData);
    CHECK(ru.answer.uncertainty == Uncertainty::NoData);
    CHECK(!ru.answer.verified);
    CHECK(ru.answer.text == "NODATA:unidentifiable");
    CHECK(jcu.calls == 0);
    CHECK(has_witness_kind(ru.witnesses, "unidentifiable"));
    CHECK(verify_reasoning_result(ru));

    // Inconsistent duplicate mechanism -> typed RED contradiction.
    rm::CausalModel dup = chain_model();
    dup.mechanisms.push_back(dup.mechanisms[0]);
    ReasonerRequest ireq;
    ireq.mode = ReasoningMode::Counterfactual;
    ireq.goal_claim = "inconsistent-model";
    ireq.causal_model = dup;
    JudgeCtx jci;
    bind_judge(ireq, jci);
    const ReasoningResult ri = run_counterfactual_reasoner(ireq);
    CHECK(ri.status == RunStatus::Contradiction);
    CHECK(ri.reason == "RED:inconsistent");
    CHECK(ri.answer.epistemic == EpistemicClass::Contradicted);
    CHECK(ri.answer.uncertainty == Uncertainty::Contradiction);
    CHECK(!ri.answer.verified);
    CHECK(ri.answer.text == "RED:inconsistent");
    CHECK(jci.calls == 0);
    CHECK(verify_receipt(ri.receipt));
    CHECK(verify_reasoning_result(ri));
    const Node* igoal =
        ri.graph.find_node(NodeKind::Claim, "inconsistent-model");
    CHECK(igoal != nullptr && igoal->status == NodeStatus::Contradicted);

    // Invalid/missing intervention variable -> typed invalid request.
    ReasonerRequest bad;
    bad.mode = ReasoningMode::Counterfactual;
    bad.goal_claim = "bad-model";
    bad.causal_model = chain_model();
    bad.interventions.push_back({"NOPE", 1, {}});
    const ReasoningResult rb = run_counterfactual_reasoner(bad);
    CHECK(rb.status == RunStatus::InvalidArgument);
    CHECK(rb.reason == "NODATA:invalid-request:counterfactual");
    CHECK(rb.answer.epistemic == EpistemicClass::Invalid);
    CHECK(rb.answer.uncertainty == Uncertainty::Invalid);
    CHECK(verify_reasoning_result(rb));

    // Tamper guard.
    ReasonerRequest tam = req;
    tam.counterfactual_config.expected_input_sha256 = "0000";
    JudgeCtx jct;
    bind_judge(tam, jct);
    const ReasoningResult rt = run_counterfactual_reasoner(tam);
    CHECK(rt.status == RunStatus::TamperRejected);
    CHECK(rt.reason == "NODATA:tampered");
    CHECK(jct.calls == 0);
    CHECK(has_witness_kind(rt.witnesses, "tamper"));
    CHECK(verify_reasoning_result(rt));
}

// -----------------------------------------------------------------------------
// 3. Analogy
// -----------------------------------------------------------------------------
rm::AnalogyGraph source_pred_prey() {
    rm::AnalogyGraph g;
    g.nodes.push_back({"s0", "pred", prov("base", "s0")});
    g.nodes.push_back({"s1", "prey", prov("base", "s1")});
    g.edges.push_back({"s0", "s1", "hunts", prov("base", "s_edge")});
    return g;
}

rm::AnalogyGraph target_pred_prey(bool with_edge) {
    rm::AnalogyGraph g;
    g.nodes.push_back({"p0", "pred", prov("kb", "p0")});
    g.nodes.push_back({"p1", "pred", prov("kb", "p1")});
    g.nodes.push_back({"q0", "prey", prov("kb", "q0")});
    g.nodes.push_back({"q1", "prey", prov("kb", "q1")});
    if (with_edge) {
        g.edges.push_back({"p1", "q1", "hunts", prov("kb", "edge#hunts")});
    }
    return g;
}

void test_analogy_mode() {
    ReasonerRequest req;
    req.mode = ReasoningMode::Analogy;
    req.question = "synthetic analogy";
    req.goal_claim = "analogy:pred-prey";
    req.graph = sealed_graph();
    req.analogy_source = source_pred_prey();
    req.analogy_target = target_pred_prey(true);
    JudgeCtx jc;
    jc.judge_id = "judge-analogy";
    bind_judge(req, jc);
    const ReasoningResult r = run_analogy_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:analogy");
    CHECK(r.mode == ReasoningMode::Analogy);
    CHECK(r.answer.epistemic == EpistemicClass::AnalogyMapped);
    CHECK(r.answer.uncertainty == Uncertainty::None);
    CHECK(r.answer.verified);
    CHECK(r.answer.judge_approved);
    CHECK(r.answer.statement.find("structure mapping accepted") !=
          std::string::npos);
    CHECK(r.answer.text.find("[mode: analogy, receipt: ") !=
          std::string::npos);
    CHECK(contains(r.answer.citations, "s0"));
    CHECK(contains(r.answer.citations, "s1"));
    CHECK(contains(r.answer.citations, "s_edge"));
    CHECK(contains(r.answer.citations, "p0"));
    CHECK(contains(r.answer.citations, "q1"));
    CHECK(contains(r.answer.citations, "edge#hunts"));
    CHECK(r.certificate.mode == "analogy");
    CHECK(has_witness_kind(r.witnesses, "mapping-score"));
    CHECK(verify_receipt(r.receipt));
    CHECK(verify_reasoning_result(r));
    CHECK(jc.calls == 1);
    CHECK(r.control.enabled && r.control.baseline_ran);
    CHECK(!r.control.baseline_would_accept);
    CHECK(!r.control.baseline_agrees);

    // No edges -> insufficient structural evidence typed NODATA.
    ReasonerRequest thin;
    thin.mode = ReasoningMode::Analogy;
    thin.goal_claim = "analogy:thin";
    thin.analogy_source.nodes.push_back({"a", "thing", prov("base", "a")});
    thin.analogy_target.nodes.push_back({"b", "thing", prov("kb", "b")});
    JudgeCtx jct;
    bind_judge(thin, jct);
    const ReasoningResult rt = run_reasoner(thin);
    CHECK(rt.status == RunStatus::NoData);
    CHECK(rt.reason == "NODATA:insufficient-structural-evidence");
    CHECK(rt.answer.epistemic == EpistemicClass::NoData);
    CHECK(rt.answer.uncertainty == Uncertainty::NoData);
    CHECK(!rt.answer.verified);
    CHECK(rt.answer.text == "NODATA:insufficient-structural-evidence");
    CHECK(jct.calls == 0);
    CHECK(has_witness_kind(rt.witnesses, "gate-reject"));
    CHECK(verify_reasoning_result(rt));

    // Type mismatch -> typed NODATA with type-mismatch witness.
    ReasonerRequest mis;
    mis.mode = ReasoningMode::Analogy;
    mis.goal_claim = "analogy:mismatch";
    mis.analogy_source.nodes.push_back({"a", "pred", {}});
    mis.analogy_target.nodes.push_back({"b", "prey", {}});
    const ReasoningResult rm = run_reasoner(mis);
    CHECK(rm.status == RunStatus::NoData);
    CHECK(rm.reason == "NODATA:insufficient-structural-evidence");
    CHECK(has_witness_kind(rm.witnesses, "type-mismatch"));
    CHECK(verify_reasoning_result(rm));

    // Tamper guard.
    ReasonerRequest tam = req;
    tam.analogy_config.expected_input_sha256 = "ffff";
    JudgeCtx jca;
    bind_judge(tam, jca);
    const ReasoningResult rta = run_analogy_reasoner(tam);
    CHECK(rta.status == RunStatus::TamperRejected);
    CHECK(rta.reason == "NODATA:tampered");
    CHECK(jca.calls == 0);
    CHECK(has_witness_kind(rta.witnesses, "tamper"));
    CHECK(verify_reasoning_result(rta));
}

// -----------------------------------------------------------------------------
// 4. Defeasible
// -----------------------------------------------------------------------------
void test_defeasible_mode() {
    ReasonerRequest req;
    req.mode = ReasoningMode::Defeasible;
    req.question = "synthetic defeasible";
    req.goal_claim = "defeasible:birds";
    req.graph = sealed_graph();
    req.defeasible.facts.push_back(
        {"f_bird", {"bird", false}, 5, prov("kb", "bird#1")});
    req.defeasible.facts.push_back(
        {"f_peng", {"penguin", false}, 5, prov("kb", "peng#1")});
    rm::DefeasibleRule fly;
    fly.id = "r_fly";
    fly.premises = {{"bird", false}};
    fly.exceptions = {{"penguin", false}};
    fly.conclusion = {"flies", false};
    fly.priority = 10;
    fly.provenance = prov("rules", "fly#1");
    req.defeasible.rules.push_back(fly);
    JudgeCtx jc;
    jc.judge_id = "judge-defeasible";
    bind_judge(req, jc);
    const ReasoningResult r = run_defeasible_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:defeasible");
    CHECK(r.mode == ReasoningMode::Defeasible);
    CHECK(r.answer.epistemic == EpistemicClass::DefeasibleConcluded);
    CHECK(r.answer.uncertainty == Uncertainty::None);
    CHECK(r.answer.verified);
    CHECK(r.answer.judge_approved);
    CHECK(r.answer.statement.find("fixed point reached") != std::string::npos);
    CHECK(r.answer.text.find("[mode: defeasible, receipt: ") !=
          std::string::npos);
    CHECK(contains(r.answer.citations, "bird#1"));
    CHECK(contains(r.answer.citations, "peng#1"));
    CHECK(contains(r.answer.citations, "fly#1"));
    CHECK(r.certificate.mode == "defeasible");
    CHECK(has_witness_kind(r.witnesses, "rule-suppressed"));
    CHECK(verify_receipt(r.receipt));
    CHECK(verify_reasoning_result(r));
    CHECK(jc.calls == 1);
    CHECK(r.control.enabled && r.control.baseline_ran);
    CHECK(r.control.baseline_would_accept);
    CHECK(!r.control.baseline_agrees);

    // Equal-priority unresolved conflict -> RED typed contradiction.
    ReasonerRequest creq;
    creq.mode = ReasoningMode::Defeasible;
    creq.goal_claim = "defeasible:conflict";
    creq.defeasible.facts.push_back({"f_a", {"p", false}, 5, prov("kb", "a")});
    creq.defeasible.facts.push_back({"f_b", {"p", true}, 5, prov("kb", "b")});
    JudgeCtx jcc;
    bind_judge(creq, jcc);
    const ReasoningResult rc = run_defeasible_reasoner(creq);
    CHECK(rc.status == RunStatus::Contradiction);
    CHECK(rc.reason == "RED:unresolved-conflict");
    CHECK(rc.answer.epistemic == EpistemicClass::Contradicted);
    CHECK(rc.answer.uncertainty == Uncertainty::Contradiction);
    CHECK(!rc.answer.verified);
    CHECK(rc.answer.text == "RED:unresolved-conflict");
    CHECK(jcc.calls == 0);
    CHECK(has_witness_kind(rc.witnesses, "unresolved-conflict"));
    CHECK(contains(rc.answer.citations, "a"));
    CHECK(contains(rc.answer.citations, "b"));
    CHECK(verify_reasoning_result(rc));
    const Node* cgoal =
        rc.graph.find_node(NodeKind::Claim, "defeasible:conflict");
    CHECK(cgoal != nullptr && cgoal->status == NodeStatus::Contradicted);

    // Oscillation -> RED; round budget exhaustion -> NODATA.
    rm::DefeasibleProblem osc;
    osc.facts.push_back({"f_p", {"p", false}, 1, prov("kb", "p")});
    osc.rules.push_back({"r_flip", {{"p", false}}, {}, {"p", true}, 5,
                         prov("rules", "flip")});
    ReasonerRequest oreq;
    oreq.mode = ReasoningMode::Defeasible;
    oreq.goal_claim = "defeasible:osc";
    oreq.defeasible = osc;
    oreq.require_independent_judge = false;
    const ReasoningResult ro = run_defeasible_reasoner(oreq);
    CHECK(ro.status == RunStatus::Contradiction);
    CHECK(ro.reason == "RED:unresolved-conflict");
    CHECK(has_witness_kind(ro.witnesses, "oscillation"));
    CHECK(!ro.control.baseline_agrees);
    CHECK(verify_reasoning_result(ro));
    ReasonerRequest oreq1 = oreq;
    oreq1.defeasible_config.max_rounds = 1;
    const ReasoningResult rob = run_defeasible_reasoner(oreq1);
    CHECK(rob.status == RunStatus::BudgetExhausted);
    CHECK(rob.reason == "NODATA:budget-exhausted");
    CHECK(rob.answer.epistemic == EpistemicClass::BudgetExhausted);
    CHECK(rob.answer.uncertainty == Uncertainty::Budget);
    CHECK(!rob.answer.verified);
    CHECK(verify_reasoning_result(rob));

    // Duplicate IDs -> typed invalid request.
    ReasonerRequest dup;
    dup.mode = ReasoningMode::Defeasible;
    dup.goal_claim = "defeasible:dup";
    dup.defeasible.facts.push_back({"same", {"p", false}, 1, {}});
    dup.defeasible.rules.push_back({"same", {}, {}, {"q", false}, 1, {}});
    const ReasoningResult ri = run_defeasible_reasoner(dup);
    CHECK(ri.status == RunStatus::InvalidArgument);
    CHECK(ri.reason == "NODATA:invalid-request:defeasible");
    CHECK(verify_reasoning_result(ri));

    // Tamper guard.
    ReasonerRequest tam = req;
    tam.defeasible_config.expected_input_sha256 = "bad";
    JudgeCtx jct;
    bind_judge(tam, jct);
    const ReasoningResult rt = run_defeasible_reasoner(tam);
    CHECK(rt.status == RunStatus::TamperRejected);
    CHECK(rt.reason == "NODATA:tampered");
    CHECK(jct.calls == 0);
    CHECK(has_witness_kind(rt.witnesses, "tamper"));
    CHECK(verify_reasoning_result(rt));
}

// -----------------------------------------------------------------------------
// 5. Temporal
// -----------------------------------------------------------------------------
void test_temporal_mode() {
    ReasonerRequest req;
    req.mode = ReasoningMode::Temporal;
    req.question = "synthetic temporal";
    req.goal_claim = "temporal:windows";
    req.graph = sealed_graph();
    req.temporal.claims.push_back(
        {"c_p", {"P", false}, 5, 10, 5, prov("kb", "P#win")});
    req.temporal.claims.push_back(
        {"c_q", {"Q", false}, 0, 5, 5, prov("kb", "Q#win")});
    req.temporal_config.query_ticks = {9, 4, 5, 10};
    JudgeCtx jc;
    jc.judge_id = "judge-temporal";
    bind_judge(req, jc);
    const ReasoningResult r = run_temporal_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:temporal");
    CHECK(r.mode == ReasoningMode::Temporal);
    CHECK(r.answer.epistemic == EpistemicClass::TemporalEvaluated);
    CHECK(r.answer.uncertainty == Uncertainty::None);
    CHECK(r.answer.verified);
    CHECK(r.answer.judge_approved);
    CHECK(r.answer.statement.find("evaluated 4 tick(s)") !=
          std::string::npos);
    CHECK(r.answer.text.find("[mode: temporal, receipt: ") !=
          std::string::npos);
    CHECK(contains(r.answer.citations, "P#win"));
    CHECK(contains(r.answer.citations, "Q#win"));
    CHECK(r.certificate.mode == "temporal");
    CHECK(verify_receipt(r.receipt));
    CHECK(verify_reasoning_result(r));
    CHECK(jc.calls == 1);
    CHECK(r.control.enabled && r.control.baseline_ran);
    const Node* goal =
        r.graph.find_node(NodeKind::Claim, "temporal:windows");
    CHECK(goal != nullptr && goal->status == NodeStatus::Supported);

    // Conflict at tick 7 -> RED typed contradiction, snapshot witnesses.
    rm::TemporalProblem conflict;
    conflict.claims.push_back(
        {"c1", {"P", false}, 0, 10, 5, prov("kb", "c1")});
    conflict.claims.push_back({"c2", {"P", true}, 5, 15, 5, prov("kb", "c2")});
    ReasonerRequest creq;
    creq.mode = ReasoningMode::Temporal;
    creq.goal_claim = "temporal:conflict";
    creq.temporal = conflict;
    creq.temporal_config.query_ticks = {4, 7};
    JudgeCtx jcc;
    bind_judge(creq, jcc);
    const ReasoningResult rc = run_temporal_reasoner(creq);
    CHECK(rc.status == RunStatus::Contradiction);
    CHECK(rc.reason == "RED:unresolved-conflict");
    CHECK(rc.answer.epistemic == EpistemicClass::Contradicted);
    CHECK(rc.answer.uncertainty == Uncertainty::Contradiction);
    CHECK(!rc.answer.verified);
    CHECK(rc.answer.text == "RED:unresolved-conflict");
    CHECK(jcc.calls == 0);
    CHECK(has_witness_kind(rc.witnesses, "unresolved-conflict"));
    CHECK(verify_reasoning_result(rc));

    // Priority override -> OK with override witness.
    rm::TemporalProblem over;
    over.claims.push_back(
        {"c1", {"P", false}, 0, 10, 5, prov("kb", "c1")});
    over.claims.push_back({"c2", {"P", true}, 5, 15, 8, prov("kb", "c2")});
    ReasonerRequest oreq;
    oreq.mode = ReasoningMode::Temporal;
    oreq.goal_claim = "temporal:override";
    oreq.temporal = over;
    oreq.temporal_config.query_ticks = {7};
    oreq.require_independent_judge = false;
    const ReasoningResult ro = run_temporal_reasoner(oreq);
    CHECK(ro.status == RunStatus::Ok);
    CHECK(has_witness_kind(ro.witnesses, "priority-override"));
    CHECK(ro.answer.statement.find("evaluated 1 tick(s)") !=
          std::string::npos);
    CHECK(!ro.control.baseline_agrees);
    CHECK(verify_reasoning_result(ro));

    // Event precedence.
    rm::TemporalProblem evp;
    evp.claims.push_back({"c_p", {"P", false}, 0, 10, 1, prov("kb", "P")});
    evp.events.push_back({"e1", {"P", false}, 2, 5, prov("log", "e1")});
    evp.events.push_back({"e2", {"P", true}, 4, 5, prov("log", "e2")});
    ReasonerRequest ereq;
    ereq.mode = ReasoningMode::Temporal;
    ereq.goal_claim = "temporal:events";
    ereq.temporal = evp;
    ereq.temporal_config.query_ticks = {3, 5};
    ereq.require_independent_judge = false;
    const ReasoningResult re = run_temporal_reasoner(ereq);
    CHECK(re.status == RunStatus::Ok);
    CHECK(has_witness_kind(re.witnesses, "event-precedence"));
    CHECK(!re.control.baseline_agrees);
    CHECK(verify_reasoning_result(re));

    // Empty query ticks / invalid window -> typed invalid request.
    ReasonerRequest bad;
    bad.mode = ReasoningMode::Temporal;
    bad.goal_claim = "temporal:bad";
    bad.temporal = over;
    const ReasoningResult rb = run_temporal_reasoner(bad);
    CHECK(rb.status == RunStatus::InvalidArgument);
    CHECK(rb.reason == "NODATA:invalid-request:temporal");
    CHECK(rb.answer.epistemic == EpistemicClass::Invalid);
    CHECK(verify_reasoning_result(rb));

    // Tamper guard.
    ReasonerRequest tam = req;
    tam.temporal_config.expected_input_sha256 = "nope";
    JudgeCtx jct;
    bind_judge(tam, jct);
    const ReasoningResult rt = run_temporal_reasoner(tam);
    CHECK(rt.status == RunStatus::TamperRejected);
    CHECK(rt.reason == "NODATA:tampered");
    CHECK(jct.calls == 0);
    CHECK(has_witness_kind(rt.witnesses, "tamper"));
    CHECK(verify_reasoning_result(rt));
}

// -----------------------------------------------------------------------------
// 6. Judge independence, budgets, and fail-closed gates for modes
// -----------------------------------------------------------------------------
ReasonerRequest small_abduction_request() {
    ReasonerRequest req;
    req.mode = ReasoningMode::Abduction;
    req.question = "synthetic gate";
    req.goal_claim = "street_wet";
    req.graph = sealed_graph();
    req.abduction = abduction_fixture();
    req.abduction_config.max_assumptions = 2;
    return req;
}

void test_mode_gates_and_budgets() {
    // Missing judge -> fail closed.
    {
        ReasonerRequest req = small_abduction_request();
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:independent-judge-unavailable");
        CHECK(r.answer.epistemic == EpistemicClass::GateRejected);
        CHECK(r.answer.uncertainty == Uncertainty::Gate);
        CHECK(!r.answer.verified);
        CHECK(r.metrics.judge_calls == 0u);
        CHECK(verify_receipt(r.receipt));
        CHECK(verify_reasoning_result(r));
    }
    // Judge identity equals producer or mode engine -> not independent.
    {
        ReasonerRequest req = small_abduction_request();
        JudgeCtx jc;
        jc.judge_id = std::string(kProducerId);
        bind_judge(req, jc);
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:judge-not-independent");
        CHECK(r.metrics.judge_calls == 1u);
        CHECK(!r.answer.verified);
    }
    {
        ReasonerRequest req = small_abduction_request();
        JudgeCtx jc;
        jc.judge_id = std::string(rm::kReasonModesProducer);
        bind_judge(req, jc);
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:judge-not-independent");
        CHECK(!r.answer.verified);
    }
    {
        ReasonerRequest req = small_abduction_request();
        JudgeCtx jc;
        jc.verdict = JudgeVerdict::Rejected;
        bind_judge(req, jc);
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:independent-judge-rejected");
        CHECK(r.answer.uncertainty == Uncertainty::Gate);
        CHECK(verify_reasoning_result(r));
    }
    {
        ReasonerRequest req = small_abduction_request();
        JudgeCtx jc;
        jc.verdict = JudgeVerdict::Unknown;
        bind_judge(req, jc);
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:independent-judge-unknown");
        CHECK(!r.answer.verified);
    }
    // Explicit opt-out of judge gate.
    {
        ReasonerRequest req = small_abduction_request();
        req.require_independent_judge = false;
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::Ok);
        CHECK(r.answer.verified);
        CHECK(!r.answer.judge_approved);
        CHECK(r.metrics.judge_calls == 0u);
    }
    // Token budget exhaustion.
    {
        ReasonerRequest req = small_abduction_request();
        req.budget.max_tokens = 1;
        JudgeCtx jc;
        bind_judge(req, jc);
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::BudgetExhausted);
        CHECK(r.reason == "NODATA:budget-tokens");
        CHECK(r.answer.epistemic == EpistemicClass::BudgetExhausted);
        CHECK(r.answer.uncertainty == Uncertainty::Budget);
        CHECK(!r.answer.verified);
        CHECK(r.metrics.judge_calls == 0u);
        CHECK(jc.calls == 0);
        CHECK(verify_reasoning_result(r));
    }
    // Logical time budget exhaustion via deterministic clock.
    {
        ReasonerRequest req = small_abduction_request();
        req.budget.max_elapsed_us = 100;
        ClockCtx clk;
        clk.base = 1000;
        clk.step_us = 1000;
        req.callbacks.clock = &clock_cb;
        req.callbacks.clock_ctx = &clk;
        JudgeCtx jc;
        bind_judge(req, jc);
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::BudgetExhausted);
        CHECK(r.reason == "NODATA:budget-time");
        CHECK(r.answer.uncertainty == Uncertainty::Budget);
        CHECK(r.metrics.judge_calls == 0u);
        CHECK(jc.calls == 0);
        CHECK(verify_reasoning_result(r));
    }
    // Invalid budget fails closed.
    {
        ReasonerRequest req = small_abduction_request();
        req.budget.max_tokens = 0;
        const ReasoningResult r = run_reasoner(req);
        CHECK(r.status == RunStatus::InvalidArgument);
        CHECK(r.reason == "NODATA:invalid-request:invalid-budget");
        CHECK(!r.answer.verified);
    }
}

} // namespace

int main() {
    std::printf("native_reasoner mode routing synthetic tests (classical CPU)\n");
    test_shared_api();
    test_abduction_mode();
    test_counterfactual_mode();
    test_analogy_mode();
    test_defeasible_mode();
    test_temporal_mode();
    test_mode_gates_and_budgets();
    std::printf("%s: %d passed, %d failed\n",
                "test_native_reasoner_modes", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
