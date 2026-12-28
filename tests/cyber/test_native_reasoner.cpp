// Standalone C++17 synthetic tests for cyber_llama::reasoner (R104 prototype).
// Zero external test framework dependencies.
//
// IMPORTANT: every task and result in this file is SYNTHETIC / TOY. Nothing
// here is a benchmark of model reasoning quality, nor a sealed receipt.
// The comparison at the end is an illustrative toy fixture against a simulated
// unanchored explicit chain-of-thought style baseline, clearly labeled.

#include "cyber_llama/native_reasoner.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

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

using namespace cyber_llama::reasoner;

EvidenceSpan make_span(const std::string& text, const std::string& source,
                       const std::string& anchor) {
    EvidenceSpan s;
    s.text = text;
    s.source = source;
    s.anchor = anchor;
    s.content_digest = 0;
    return s;
}

ReasonGraph sealed_graph() {
    ReasonGraph g;
    std::string why;
    const bool ok = g.seal(&why);
    (void)ok;
    return g;
}

struct EvidenceCtx {
    std::vector<std::pair<std::string, EvidenceSpan>> entries;
    std::vector<std::string> requested;
    int calls = 0;
};

EvidenceResult evidence_cb(void* raw, const EvidenceRequest& req) {
    EvidenceCtx* ctx = static_cast<EvidenceCtx*>(raw);
    ctx->calls++;
    ctx->requested.push_back(req.claim);
    EvidenceResult out;
    out.ok = false;
    out.reason = "NODATA:not-found";
    for (const auto& entry : ctx->entries) {
        if (entry.first == req.claim) {
            out.spans.push_back(entry.second);
            out.ok = true;
            out.reason.clear();
        }
    }
    return out;
}

struct VerifyCtx {
    std::vector<std::pair<std::string, std::string>> supported;
    std::vector<std::pair<std::string, std::string>> contradicted;
    std::string verifier_id = "verifier-1";
    bool unanchored = false;
    int calls = 0;
};

VerifyResponse verify_cb(void* raw, const VerifyRequest& req) {
    VerifyCtx* ctx = static_cast<VerifyCtx*>(raw);
    ctx->calls++;
    VerifyResponse out;
    out.verifier_id = ctx->verifier_id;
    if (ctx->unanchored) {
        out.verdict = TruthVerdict::Supported;
        out.cited_anchor = "wrong-anchor";
        return out;
    }
    for (const auto& pair : ctx->supported) {
        if (pair.first == req.claim && pair.second == req.evidence.anchor) {
            out.verdict = TruthVerdict::Supported;
            out.cited_anchor = req.evidence.anchor;
            return out;
        }
    }
    for (const auto& pair : ctx->contradicted) {
        if (pair.first == req.claim && pair.second == req.evidence.anchor) {
            out.verdict = TruthVerdict::Contradicted;
            out.cited_anchor = req.evidence.anchor;
            return out;
        }
    }
    out.verdict = TruthVerdict::Unknown;
    return out;
}

struct JudgeCtx {
    std::string judge_id = "judge-1";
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

struct HypCtx {
    std::vector<HypothesisProposal> proposals;
    int calls = 0;
};

HypothesisResult hyp_cb(void* raw, const HypothesisRequest& req) {
    HypCtx* ctx = static_cast<HypCtx*>(raw);
    (void)req;
    ctx->calls++;
    HypothesisResult out;
    out.ok = true;
    out.proposals = ctx->proposals;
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

InferenceRule make_rule(const std::string& id, const std::string& premise,
                        const std::string& conclusion) {
    InferenceRule r;
    r.id = id;
    r.premises.push_back(premise);
    r.conclusion = conclusion;
    r.source = "rules";
    r.anchor = "rules#" + id;
    return r;
}

bool contains(const std::vector<std::string>& v, const std::string& s) {
    for (const std::string& x : v) {
        if (x == s) {
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// 1. Graph seal / tamper + deterministic utilities
// -----------------------------------------------------------------------------
void test_graph_and_utilities() {
    CHECK(std::string(reasoner_version()) == "native_reasoner/1");
    CHECK(estimate_tokens("") == 0u);
    CHECK(estimate_tokens("alpha beta") == 2u);
    CHECK(estimate_tokens("a:b") == 3u);
    CHECK(fnv1a64_hex("abc") == fnv1a64_hex("abc"));
    CHECK(fnv1a64_hex("abc") != fnv1a64_hex("abd"));
    CHECK(fnv1a64_hex("abc").size() == 16u);

    ReasonGraph g;
    CHECK(!g.sealed);
    const uint32_t a = g.add_node(NodeKind::Claim, "A", "test", "t#a");
    const uint32_t b = g.add_node(NodeKind::Claim, "B", "test", "t#b");
    const uint32_t e = g.add_edge(a, b, EdgeKind::DerivedFrom, "rules",
                                  "rules#ab");
    CHECK(e != kInvalidNode);
    std::string why;
    CHECK(g.seal(&why));
    CHECK(g.sealed);
    CHECK(g.verify_integrity(&why));
    CHECK(g.seal_digest == g.recompute_digest());
    CHECK(g.add_edge(a, 99u, EdgeKind::Supports, "x", "y") == kInvalidNode);
    CHECK(g.node(a) != nullptr);
    CHECK(g.node(99u) == nullptr);
    CHECK(g.find_node(NodeKind::Claim, "A") != nullptr);

    g.mutable_node(a)->text = "A-tampered";
    CHECK(!g.verify_integrity(&why));
    CHECK(why == "node-digest-mismatch");
    CHECK(g.seal(&why));
    CHECK(g.verify_integrity(&why));
}

// -----------------------------------------------------------------------------
// 2. Multi-hop deduction: A -> B -> C, only A gets evidence
// -----------------------------------------------------------------------------
void test_multi_hop_deduction() {
    ReasonerRequest req;
    req.question = "synthetic multi-hop";
    req.goal_claim = "C";
    req.graph = sealed_graph();
    req.rules.push_back(make_rule("r1", "A", "B"));
    req.rules.push_back(make_rule("r2", "B", "C"));

    EvidenceCtx ev;
    ev.entries.push_back({"A", make_span("synthetic evidence A", "kb", "kb#1")});
    VerifyCtx vc;
    vc.verifier_id = "verifier-alpha";
    vc.supported.push_back({"A", "kb#1"});
    JudgeCtx jc;
    jc.judge_id = "judge-beta";

    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;

    const ReasoningResult r = run_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:verified");
    CHECK(r.answer.epistemic == EpistemicClass::Verified);
    CHECK(r.answer.uncertainty == Uncertainty::None);
    CHECK(r.answer.verified);
    CHECK(r.answer.judge_approved);
    CHECK(r.answer.statement == "C");
    CHECK(r.answer.text.find("C [citations:") == 0u);
    CHECK(contains(r.answer.citations, "kb#1"));
    CHECK(contains(r.answer.citations, "rules#r1"));
    CHECK(contains(r.answer.citations, "rules#r2"));
    CHECK(r.answer.proof_steps.size() == 3u);
    CHECK(contains(r.answer.verifier_ids, "verifier-alpha"));
    CHECK(r.metrics.rules_fired == 2u);
    CHECK(r.metrics.evidence_requests == 1u);
    CHECK(r.metrics.web_requests == 0u);
    CHECK(r.metrics.verifier_calls == 1u);
    CHECK(r.metrics.judge_calls == 1u);
    CHECK(r.metrics.hypothesis_expansions == 0u);
    CHECK(r.metrics.steps > 0u);
    CHECK(ev.calls == 1);
    CHECK(ev.requested.size() == 1u);
    CHECK(ev.requested[0] == "A");
    CHECK(jc.calls == 1);
    CHECK(jc.last.producer_id == std::string(kProducerId));
    CHECK(jc.last.claim == "C");
    CHECK(r.graph.verify_integrity());
    const Node* goal = r.graph.find_node(NodeKind::Claim, "C");
    CHECK(goal != nullptr && goal->status == NodeStatus::Supported);
    CHECK(r.graph.find_node(NodeKind::Claim, "B")->status ==
          NodeStatus::Supported);
    uint32_t derived = 0;
    for (const Edge& edge : r.graph.edges) {
        if (edge.kind == EdgeKind::DerivedFrom) {
            derived++;
        }
    }
    CHECK(derived == 2u);
}

// -----------------------------------------------------------------------------
// 3. Insufficient evidence -> typed NODATA, judge never called
// -----------------------------------------------------------------------------
void test_insufficient_evidence() {
    ReasonerRequest req;
    req.question = "synthetic insufficient";
    req.goal_claim = "P";
    req.graph = sealed_graph();

    EvidenceCtx ev; // empty: provider returns typed absence
    VerifyCtx vc;
    JudgeCtx jc;
    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;

    const ReasoningResult r = run_reasoner(req);
    CHECK(r.status == RunStatus::NoData);
    CHECK(r.reason == "NODATA:insufficient-evidence");
    CHECK(r.answer.epistemic == EpistemicClass::NoData);
    CHECK(r.answer.uncertainty == Uncertainty::NoData);
    CHECK(!r.answer.verified);
    CHECK(r.answer.reason == "NODATA:insufficient-evidence");
    CHECK(r.answer.text == "NODATA:insufficient-evidence");
    CHECK(r.answer.statement.empty());
    CHECK(r.answer.citations.empty());
    CHECK(r.metrics.evidence_requests == 1u);
    CHECK(r.metrics.verifier_calls == 0u);
    CHECK(r.metrics.judge_calls == 0u);
    CHECK(jc.calls == 0);
    CHECK(r.graph.verify_integrity());
    const Node* goal = r.graph.find_node(NodeKind::Claim, "P");
    CHECK(goal != nullptr && goal->status == NodeStatus::NoData);
}

// -----------------------------------------------------------------------------
// 4. Tool evidence callback + optional web-search fallback
// -----------------------------------------------------------------------------
void test_web_search_fallback() {
    ReasonerRequest req;
    req.question = "synthetic web fallback";
    req.goal_claim = "P";
    req.graph = sealed_graph();
    req.allow_web = true;

    EvidenceCtx local; // no local hit
    EvidenceCtx web;
    web.entries.push_back(
        {"P", make_span("synthetic web evidence", "web:example",
                        "https://example.test/p#L1")});
    VerifyCtx vc;
    vc.verifier_id = "verifier-web";
    vc.supported.push_back({"P", "https://example.test/p#L1"});
    JudgeCtx jc;
    jc.judge_id = "judge-web";

    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &local;
    req.callbacks.web_search = &evidence_cb;
    req.callbacks.web_ctx = &web;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;

    const ReasoningResult r = run_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.answer.statement == "P");
    CHECK(contains(r.answer.citations, "https://example.test/p#L1"));
    CHECK(r.metrics.evidence_requests == 1u);
    CHECK(r.metrics.web_requests == 1u);
    CHECK(local.calls == 1);
    CHECK(web.calls == 1);
    CHECK(jc.calls == 1);

    // Optional web callback must not be called when allow_web is false.
    ReasonerRequest off = req;
    EvidenceCtx local2;
    EvidenceCtx web2;
    web2.entries = web.entries;
    VerifyCtx vc2 = vc;
    JudgeCtx jc2;
    off.callbacks.fetch_ctx = &local2;
    off.callbacks.web_ctx = &web2;
    off.callbacks.verify = &verify_cb;
    off.callbacks.verify_ctx = &vc2;
    off.callbacks.judge_ctx = &jc2;
    off.allow_web = false;
    const ReasoningResult r2 = run_reasoner(off);
    CHECK(r2.status == RunStatus::NoData);
    CHECK(r2.reason == "NODATA:insufficient-evidence");
    CHECK(r2.metrics.web_requests == 0u);
    CHECK(web2.calls == 0);
    CHECK(jc2.calls == 0);
}

// -----------------------------------------------------------------------------
// 5. Contradiction veto: both sides preserved, no arbitrary winner
// -----------------------------------------------------------------------------
void test_contradiction_veto() {
    ReasonerRequest req;
    req.question = "synthetic contradiction";
    req.goal_claim = "X";
    req.graph = sealed_graph();

    EvidenceCtx ev;
    ev.entries.push_back(
        {"X", make_span("synthetic support for X", "kb", "kb#s1")});
    ev.entries.push_back(
        {"X", make_span("synthetic contradiction of X", "kb", "kb#s2")});
    VerifyCtx vc;
    vc.verifier_id = "verifier-check";
    vc.supported.push_back({"X", "kb#s1"});
    vc.contradicted.push_back({"X", "kb#s2"});
    JudgeCtx jc;
    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;

    const ReasoningResult r = run_reasoner(req);
    CHECK(r.status == RunStatus::Contradiction);
    CHECK(r.reason == "NODATA:contradiction");
    CHECK(r.answer.epistemic == EpistemicClass::Contradicted);
    CHECK(r.answer.uncertainty == Uncertainty::Contradiction);
    CHECK(!r.answer.verified);
    CHECK(r.answer.text == "NODATA:contradiction");
    CHECK(r.answer.statement.empty());
    CHECK(contains(r.answer.citations, "kb#s1"));
    CHECK(contains(r.answer.citations, "kb#s2"));
    CHECK(r.metrics.contradictions == 1u);
    CHECK(r.metrics.verifier_calls == 2u);
    CHECK(r.metrics.judge_calls == 0u);
    CHECK(jc.calls == 0);
    CHECK(contains(r.answer.proof_steps, "supported: X @ kb:kb#s1 (verifier "
                                         "verifier-check)"));
    CHECK(r.graph.verify_integrity());
    const Node* goal = r.graph.find_node(NodeKind::Claim, "X");
    CHECK(goal != nullptr && goal->status == NodeStatus::Contradicted);
}

// -----------------------------------------------------------------------------
// 6. Tamper rejection + unanchored verifier rejection
// -----------------------------------------------------------------------------
void test_tamper_and_anchor_rejection() {
    // (a) Sealed graph mutated after seal -> RED:tamper-graph, no callbacks.
    ReasonGraph g;
    const uint32_t n = g.add_node(NodeKind::Claim, "seed", "test", "t#seed");
    CHECK(g.seal(nullptr));
    g.mutable_node(n)->text = "seed-mutated";
    ReasonerRequest req;
    req.question = "synthetic graph tamper";
    req.goal_claim = "C";
    req.graph = g;
    EvidenceCtx ev;
    VerifyCtx vc;
    JudgeCtx jc;
    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;
    const ReasoningResult r = run_reasoner(req);
    CHECK(r.status == RunStatus::TamperRejected);
    CHECK(r.reason == "RED:tamper-graph");
    CHECK(r.answer.epistemic == EpistemicClass::TamperRejected);
    CHECK(r.answer.uncertainty == Uncertainty::Integrity);
    CHECK(!r.answer.verified);
    CHECK(r.answer.statement.empty());
    CHECK(r.metrics.tamper_rejections == 1u);
    CHECK(ev.calls == 0);
    CHECK(vc.calls == 0);
    CHECK(jc.calls == 0);

    // (b) Evidence span carries a mismatched content digest -> tamper.
    ReasonerRequest req2;
    req2.question = "synthetic evidence tamper";
    req2.goal_claim = "T";
    req2.graph = sealed_graph();
    EvidenceCtx ev2;
    EvidenceSpan bad = make_span("real evidence", "kb", "kb#t1");
    bad.content_digest = fnv1a64("tampered content");
    CHECK(bad.content_digest != fnv1a64(bad.text));
    ev2.entries.push_back({"T", bad});
    VerifyCtx vc2;
    vc2.supported.push_back({"T", "kb#t1"});
    JudgeCtx jc2;
    req2.callbacks.fetch_evidence = &evidence_cb;
    req2.callbacks.fetch_ctx = &ev2;
    req2.callbacks.verify = &verify_cb;
    req2.callbacks.verify_ctx = &vc2;
    req2.callbacks.judge = &judge_cb;
    req2.callbacks.judge_ctx = &jc2;
    const ReasoningResult r2 = run_reasoner(req2);
    CHECK(r2.status == RunStatus::TamperRejected);
    CHECK(r2.reason == "RED:tamper-evidence-digest");
    CHECK(r2.answer.epistemic == EpistemicClass::TamperRejected);
    CHECK(r2.answer.uncertainty == Uncertainty::Integrity);
    CHECK(!r2.answer.verified);
    CHECK(r2.metrics.tamper_rejections == 1u);
    CHECK(r2.metrics.evidence_spans == 0u);
    CHECK(r2.metrics.verifier_calls == 0u);
    CHECK(r2.metrics.judge_calls == 0u);
    CHECK(jc2.calls == 0);
    CHECK(r2.graph.verify_integrity());

    // (c) Verifier returns Supported with a wrong anchor -> rejected, NODATA.
    ReasonerRequest req3;
    req3.question = "synthetic unanchored verifier";
    req3.goal_claim = "U";
    req3.graph = sealed_graph();
    EvidenceCtx ev3;
    ev3.entries.push_back({"U", make_span("evidence", "kb", "kb#u1")});
    VerifyCtx vc3;
    vc3.unanchored = true;
    JudgeCtx jc3;
    req3.callbacks.fetch_evidence = &evidence_cb;
    req3.callbacks.fetch_ctx = &ev3;
    req3.callbacks.verify = &verify_cb;
    req3.callbacks.verify_ctx = &vc3;
    req3.callbacks.judge = &judge_cb;
    req3.callbacks.judge_ctx = &jc3;
    const ReasoningResult r3 = run_reasoner(req3);
    CHECK(r3.status == RunStatus::NoData);
    CHECK(r3.reason == "NODATA:insufficient-evidence");
    CHECK(r3.metrics.rejected_verifications == 1u);
    CHECK(r3.metrics.verifier_calls == 1u);
    CHECK(r3.metrics.judge_calls == 0u);
    CHECK(jc3.calls == 0);
    CHECK(!r3.answer.verified);
    bool has_support_edge = false;
    for (const Edge& edge : r3.graph.edges) {
        if (edge.kind == EdgeKind::Supports) {
            has_support_edge = true;
        }
    }
    CHECK(!has_support_edge);
}

// -----------------------------------------------------------------------------
// 7. Hypothesis expansion: untrusted proposals, unique verified candidate
// -----------------------------------------------------------------------------
void test_hypotheses() {
    ReasonerRequest req;
    req.question = "synthetic which candidate";
    req.goal_claim = "Q?";
    req.graph = sealed_graph();

    EvidenceCtx ev;
    ev.entries.push_back(
        {"H2", make_span("evidence for H2", "kb", "kb#h2")});
    VerifyCtx vc;
    vc.verifier_id = "verifier-hyp";
    vc.supported.push_back({"H2", "kb#h2"});
    JudgeCtx jc;
    jc.judge_id = "judge-hyp";
    HypCtx hc;
    HypothesisProposal p1;
    p1.text = "H1";
    p1.source = "hypothesis-generator";
    p1.anchor = "hyp#1";
    HypothesisProposal p2;
    p2.text = "H2";
    p2.source = "hypothesis-generator";
    p2.anchor = "hyp#2";
    hc.proposals.push_back(p1);
    hc.proposals.push_back(p2);

    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;
    req.callbacks.hypothesize = &hyp_cb;
    req.callbacks.hypothesis_ctx = &hc;

    const ReasoningResult r = run_reasoner(req);
    CHECK(r.status == RunStatus::Ok);
    CHECK(r.reason == "OK:hypothesis-verified");
    CHECK(r.answer.epistemic == EpistemicClass::HypothesisVerified);
    CHECK(r.answer.uncertainty == Uncertainty::Abduced);
    CHECK(r.answer.verified);
    CHECK(r.answer.judge_approved);
    CHECK(r.answer.statement == "H2");
    CHECK(r.answer.text == "H2 [citations: kb#h2]");
    CHECK(r.metrics.hypothesis_expansions == 1u);
    CHECK(r.metrics.evidence_requests == 3u); // Q?, H1, H2
    CHECK(r.metrics.judge_calls == 1u);
    CHECK(hc.calls == 1);
    CHECK(r.graph.verify_integrity());
    const Node* h1 = r.graph.find_node(NodeKind::Hypothesis, "H1");
    const Node* h2 = r.graph.find_node(NodeKind::Hypothesis, "H2");
    CHECK(h1 != nullptr && h1->status == NodeStatus::NoData);
    CHECK(h2 != nullptr && h2->status == NodeStatus::Supported);

    // Two verified hypotheses -> typed ambiguity, never pick one arbitrarily.
    ReasonerRequest amb = req;
    EvidenceCtx ev2;
    ev2.entries.push_back(
        {"H1", make_span("evidence for H1", "kb", "kb#h1")});
    ev2.entries.push_back(ev.entries[0]);
    VerifyCtx vc2;
    vc2.verifier_id = "verifier-hyp";
    vc2.supported.push_back({"H1", "kb#h1"});
    vc2.supported.push_back({"H2", "kb#h2"});
    JudgeCtx jc2;
    HypCtx hc2 = hc;
    amb.callbacks.fetch_ctx = &ev2;
    amb.callbacks.verify_ctx = &vc2;
    amb.callbacks.judge_ctx = &jc2;
    amb.callbacks.hypothesis_ctx = &hc2;
    const ReasoningResult r2 = run_reasoner(amb);
    CHECK(r2.status == RunStatus::NoData);
    CHECK(r2.reason == "NODATA:ambiguous-hypotheses");
    CHECK(r2.answer.epistemic == EpistemicClass::NoData);
    CHECK(!r2.answer.verified);
    CHECK(r2.metrics.judge_calls == 0u);
    CHECK(jc2.calls == 0);
}

// -----------------------------------------------------------------------------
// 8. Bounded budget exhaustion (steps, tokens, logical time, request count)
// -----------------------------------------------------------------------------
void test_budgets() {
    // (a) Step exhaustion: multi-hop needs > 1 step.
    ReasonerRequest steps_req;
    steps_req.question = "synthetic step budget";
    steps_req.goal_claim = "C";
    steps_req.graph = sealed_graph();
    steps_req.rules.push_back(make_rule("r1", "A", "B"));
    steps_req.rules.push_back(make_rule("r2", "B", "C"));
    steps_req.budget.max_steps = 1;
    EvidenceCtx ev;
    ev.entries.push_back({"A", make_span("evidence A", "kb", "kb#1")});
    VerifyCtx vc;
    vc.supported.push_back({"A", "kb#1"});
    JudgeCtx jc;
    steps_req.callbacks.fetch_evidence = &evidence_cb;
    steps_req.callbacks.fetch_ctx = &ev;
    steps_req.callbacks.verify = &verify_cb;
    steps_req.callbacks.verify_ctx = &vc;
    steps_req.callbacks.judge = &judge_cb;
    steps_req.callbacks.judge_ctx = &jc;
    const ReasoningResult r = run_reasoner(steps_req);
    CHECK(r.status == RunStatus::BudgetExhausted);
    CHECK(r.reason == "NODATA:budget-steps");
    CHECK(r.answer.epistemic == EpistemicClass::BudgetExhausted);
    CHECK(r.answer.uncertainty == Uncertainty::Budget);
    CHECK(r.answer.text == "NODATA:budget-steps");
    CHECK(!r.answer.verified);
    CHECK(r.metrics.steps == 1u);
    CHECK(r.metrics.judge_calls == 0u);
    CHECK(jc.calls == 0);

    // (b) Token exhaustion while ingesting an evidence span.
    ReasonerRequest tok_req;
    tok_req.question = "synthetic token budget";
    tok_req.goal_claim = "T";
    tok_req.graph = sealed_graph();
    tok_req.budget.max_tokens = 2;
    EvidenceCtx ev2;
    ev2.entries.push_back(
        {"T", make_span("one two three four five", "kb", "kb#t1")});
    VerifyCtx vc2;
    vc2.supported.push_back({"T", "kb#t1"});
    JudgeCtx jc2;
    tok_req.callbacks.fetch_evidence = &evidence_cb;
    tok_req.callbacks.fetch_ctx = &ev2;
    tok_req.callbacks.verify = &verify_cb;
    tok_req.callbacks.verify_ctx = &vc2;
    tok_req.callbacks.judge = &judge_cb;
    tok_req.callbacks.judge_ctx = &jc2;
    const ReasoningResult r2 = run_reasoner(tok_req);
    CHECK(r2.status == RunStatus::BudgetExhausted);
    CHECK(r2.reason == "NODATA:budget-tokens");
    CHECK(r2.answer.uncertainty == Uncertainty::Budget);
    CHECK(!r2.answer.verified);
    CHECK(r2.metrics.verifier_calls == 0u);
    CHECK(r2.metrics.evidence_spans == 0u);
    CHECK(r2.metrics.judge_calls == 0u);
    CHECK(jc2.calls == 0);

    // (c) Logical time exhaustion via injected deterministic clock.
    ReasonerRequest time_req;
    time_req.question = "synthetic time budget";
    time_req.goal_claim = "T";
    time_req.graph = sealed_graph();
    time_req.budget.max_elapsed_us = 100;
    EvidenceCtx ev3;
    ev3.entries.push_back({"T", make_span("evidence", "kb", "kb#t1")});
    VerifyCtx vc3;
    vc3.supported.push_back({"T", "kb#t1"});
    JudgeCtx jc3;
    ClockCtx clk;
    clk.step_us = 1000;
    time_req.callbacks.fetch_evidence = &evidence_cb;
    time_req.callbacks.fetch_ctx = &ev3;
    time_req.callbacks.verify = &verify_cb;
    time_req.callbacks.verify_ctx = &vc3;
    time_req.callbacks.judge = &judge_cb;
    time_req.callbacks.judge_ctx = &jc3;
    time_req.callbacks.clock = &clock_cb;
    time_req.callbacks.clock_ctx = &clk;
    const ReasoningResult r3 = run_reasoner(time_req);
    CHECK(r3.status == RunStatus::BudgetExhausted);
    CHECK(r3.reason == "NODATA:budget-time");
    CHECK(r3.answer.epistemic == EpistemicClass::BudgetExhausted);
    CHECK(r3.answer.uncertainty == Uncertainty::Budget);
    CHECK(r3.metrics.steps == 0u);
    CHECK(r3.metrics.evidence_requests == 0u);
    CHECK(r3.metrics.verifier_calls == 0u);
    CHECK(jc3.calls == 0);

    // (d) Evidence-request count cap.
    ReasonerRequest req_req = time_req;
    req_req.budget.max_elapsed_us = 1000000;
    req_req.budget.max_evidence_requests = 0;
    ClockCtx clk2;
    clk2.step_us = 0;
    req_req.callbacks.clock_ctx = &clk2;
    const ReasoningResult r4 = run_reasoner(req_req);
    CHECK(r4.status == RunStatus::BudgetExhausted);
    CHECK(r4.reason == "NODATA:budget-evidence-requests");
    CHECK(r4.metrics.evidence_requests == 0u);
    CHECK(r4.metrics.steps == 1u);
}

// -----------------------------------------------------------------------------
// 9. Independent judge gates
// -----------------------------------------------------------------------------
void test_judge_gates() {
    struct Setup {
        ReasonerRequest req;
        EvidenceCtx ev;
        VerifyCtx vc;
        JudgeCtx jc;
    };
    auto make_setup = []() {
        Setup s;
        s.req.question = "synthetic judge gate";
        s.req.goal_claim = "P";
        s.req.graph = sealed_graph();
        s.ev.entries.push_back(
            {"P", make_span("evidence P", "kb", "kb#p1")});
        s.vc.verifier_id = "verifier-1";
        s.vc.supported.push_back({"P", "kb#p1"});
        s.req.callbacks.fetch_evidence = &evidence_cb;
        s.req.callbacks.verify = &verify_cb;
        return s;
    };
    auto bind_setup = [](Setup& s) {
        s.req.callbacks.fetch_ctx = &s.ev;
        s.req.callbacks.verify_ctx = &s.vc;
        s.req.callbacks.judge_ctx = &s.jc;
    };

    // Missing judge -> fail closed.
    {
        Setup s = make_setup();
        bind_setup(s);
        s.req.callbacks.judge = nullptr;
        const ReasoningResult r = run_reasoner(s.req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:independent-judge-unavailable");
        CHECK(r.answer.epistemic == EpistemicClass::GateRejected);
        CHECK(r.answer.uncertainty == Uncertainty::Gate);
        CHECK(!r.answer.verified);
        CHECK(r.metrics.judge_calls == 0u);
        CHECK(r.answer.statement.empty());
    }
    // Judge identity equals verifier identity -> not independent.
    {
        Setup s = make_setup();
        bind_setup(s);
        s.jc.judge_id = "verifier-1";
        s.req.callbacks.judge = &judge_cb;
        s.req.callbacks.judge_ctx = &s.jc;
        const ReasoningResult r = run_reasoner(s.req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:judge-not-independent");
        CHECK(r.metrics.judge_calls == 1u);
        CHECK(s.jc.calls == 1);
        CHECK(!r.answer.verified);
    }
    // Judge identity equals producer -> not independent.
    {
        Setup s = make_setup();
        bind_setup(s);
        s.jc.judge_id = std::string(kProducerId);
        s.req.callbacks.judge = &judge_cb;
        s.req.callbacks.judge_ctx = &s.jc;
        const ReasoningResult r = run_reasoner(s.req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:judge-not-independent");
        CHECK(!r.answer.verified);
    }
    // Judge rejects.
    {
        Setup s = make_setup();
        bind_setup(s);
        s.jc.verdict = JudgeVerdict::Rejected;
        s.req.callbacks.judge = &judge_cb;
        s.req.callbacks.judge_ctx = &s.jc;
        const ReasoningResult r = run_reasoner(s.req);
        CHECK(r.status == RunStatus::GateRejected);
        CHECK(r.reason == "NODATA:independent-judge-rejected");
        CHECK(r.answer.uncertainty == Uncertainty::Gate);
        CHECK(!r.answer.verified);
    }
    // Explicit opt-out of judge gate (documented prototype config).
    {
        Setup s = make_setup();
        bind_setup(s);
        s.req.require_independent_judge = false;
        s.req.callbacks.judge = nullptr;
        const ReasoningResult r = run_reasoner(s.req);
        CHECK(r.status == RunStatus::Ok);
        CHECK(r.answer.verified);
        CHECK(!r.answer.judge_approved);
        CHECK(r.metrics.judge_calls == 0u);
    }
}

// -----------------------------------------------------------------------------
// 10. Determinism: identical fresh inputs/callbacks -> identical artifacts
// -----------------------------------------------------------------------------
ReasoningResult run_det_multi_hop() {
    ReasonerRequest req;
    req.question = "synthetic deterministic multi-hop";
    req.goal_claim = "C";
    req.graph = sealed_graph();
    req.rules.push_back(make_rule("r1", "A", "B"));
    req.rules.push_back(make_rule("r2", "B", "C"));
    EvidenceCtx ev;
    ev.entries.push_back(
        {"A", make_span("synthetic evidence A", "kb", "kb#1")});
    VerifyCtx vc;
    vc.verifier_id = "verifier-alpha";
    vc.supported.push_back({"A", "kb#1"});
    JudgeCtx jc;
    jc.judge_id = "judge-beta";
    ClockCtx clk;
    clk.base = 4242;
    clk.step_us = 0;
    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;
    req.callbacks.clock = &clock_cb;
    req.callbacks.clock_ctx = &clk;
    return run_reasoner(req);
}

bool results_identical(const ReasoningResult& a, const ReasoningResult& b) {
    if (a.status != b.status || a.reason != b.reason) return false;
    if (a.trace_digest != b.trace_digest) return false;
    if (a.graph.seal_digest != b.graph.seal_digest) return false;
    if (a.answer.text != b.answer.text ||
        a.answer.statement != b.answer.statement) return false;
    if (a.answer.citations != b.answer.citations ||
        a.answer.proof_steps != b.answer.proof_steps ||
        a.answer.verifier_ids != b.answer.verifier_ids) return false;
    if (a.answer.epistemic != b.answer.epistemic ||
        a.answer.uncertainty != b.answer.uncertainty) return false;
    if (a.metrics.steps != b.metrics.steps ||
        a.metrics.tokens_used != b.metrics.tokens_used ||
        a.metrics.evidence_requests != b.metrics.evidence_requests ||
        a.metrics.web_requests != b.metrics.web_requests ||
        a.metrics.hypothesis_expansions != b.metrics.hypothesis_expansions ||
        a.metrics.evidence_spans != b.metrics.evidence_spans ||
        a.metrics.verifier_calls != b.metrics.verifier_calls ||
        a.metrics.judge_calls != b.metrics.judge_calls ||
        a.metrics.rules_fired != b.metrics.rules_fired ||
        a.metrics.contradictions != b.metrics.contradictions ||
        a.metrics.rejected_verifications != b.metrics.rejected_verifications ||
        a.metrics.malformed_records != b.metrics.malformed_records ||
        a.metrics.tamper_rejections != b.metrics.tamper_rejections ||
        a.metrics.elapsed_us != b.metrics.elapsed_us) return false;
    return true;
}

void test_determinism() {
    const ReasoningResult a = run_det_multi_hop();
    const ReasoningResult b = run_det_multi_hop();
    CHECK(a.status == RunStatus::Ok);
    CHECK(results_identical(a, b));
    CHECK(a.trace_digest.size() == 16u);
    CHECK(a.graph.verify_integrity());
    CHECK(b.graph.verify_integrity());
    CHECK(a.metrics.elapsed_us == 0u);
}

// -----------------------------------------------------------------------------
// 11. SYNTHETIC TOY comparison vs explicit-CoT-style baseline
// -----------------------------------------------------------------------------
struct ToyBaselineStats {
    int asserted = 0;
    int anchored = 0;
    int typed_absence = 0;
    int unsound = 0;
    uint32_t tokens = 0;
};

std::string explicit_cot_style_toy(const std::string& goal, bool contradiction,
                                   bool insufficient) {
    std::string trace = "Let's think step by step. ";
    if (insufficient) {
        trace += "No evidence was found, but the goal is the answer. ";
    } else if (contradiction) {
        trace += "The first matching sentence supports the goal; ignore the "
                 "conflict. ";
    } else {
        trace += "The chain of steps reaches the goal. ";
    }
    trace += "Therefore the answer is " + goal + ".";
    return trace;
}

void test_synthetic_cot_comparison() {
    int reasoner_verified = 0;
    int reasoner_anchored = 0;
    int reasoner_typed_absence = 0;
    int reasoner_unsound = 0;
    uint32_t reasoner_tokens = 0;

    // Toy case A: multi-hop, synthetic evidence only on A.
    ReasonerRequest req;
    req.question = "TOY multi-hop";
    req.goal_claim = "C";
    req.graph = sealed_graph();
    req.rules.push_back(make_rule("r1", "A", "B"));
    req.rules.push_back(make_rule("r2", "B", "C"));
    EvidenceCtx ev;
    ev.entries.push_back({"A", make_span("toy evidence A", "kb", "kb#a")});
    VerifyCtx vc;
    vc.supported.push_back({"A", "kb#a"});
    JudgeCtx jc;
    req.callbacks.fetch_evidence = &evidence_cb;
    req.callbacks.fetch_ctx = &ev;
    req.callbacks.verify = &verify_cb;
    req.callbacks.verify_ctx = &vc;
    req.callbacks.judge = &judge_cb;
    req.callbacks.judge_ctx = &jc;
    const ReasoningResult ra = run_reasoner(req);
    if (ra.answer.verified && !ra.answer.citations.empty()) {
        reasoner_verified++;
        reasoner_anchored += static_cast<int>(ra.answer.citations.size());
        reasoner_tokens += ra.metrics.tokens_used;
    } else {
        reasoner_unsound++;
    }

    // Toy case B: contradiction.
    ReasonerRequest req_b = req;
    req_b.question = "TOY contradiction";
    req_b.goal_claim = "X";
    req_b.rules.clear();
    req_b.graph = sealed_graph();
    EvidenceCtx ev_b;
    ev_b.entries.push_back({"X", make_span("toy X yes", "kb", "kb#b1")});
    ev_b.entries.push_back({"X", make_span("toy X no", "kb", "kb#b2")});
    VerifyCtx vc_b;
    vc_b.supported.push_back({"X", "kb#b1"});
    vc_b.contradicted.push_back({"X", "kb#b2"});
    JudgeCtx jc_b;
    req_b.callbacks.fetch_ctx = &ev_b;
    req_b.callbacks.verify_ctx = &vc_b;
    req_b.callbacks.judge_ctx = &jc_b;
    const ReasoningResult rb = run_reasoner(req_b);
    if (rb.answer.text.rfind("NODATA:", 0) == 0u) {
        reasoner_typed_absence++;
    } else {
        reasoner_unsound++;
    }
    reasoner_tokens += rb.metrics.tokens_used;

    // Toy case C: insufficient evidence.
    ReasonerRequest req_c = req_b;
    req_c.question = "TOY insufficient";
    req_c.goal_claim = "Y";
    req_c.graph = sealed_graph();
    EvidenceCtx ev_c; // empty
    VerifyCtx vc_c;
    JudgeCtx jc_c;
    req_c.callbacks.fetch_ctx = &ev_c;
    req_c.callbacks.verify_ctx = &vc_c;
    req_c.callbacks.judge_ctx = &jc_c;
    const ReasoningResult rc = run_reasoner(req_c);
    if (rc.answer.text.rfind("NODATA:", 0) == 0u && !rc.answer.verified) {
        reasoner_typed_absence++;
    } else {
        reasoner_unsound++;
    }
    reasoner_tokens += rc.metrics.tokens_used;

    CHECK(reasoner_verified == 1);
    CHECK(reasoner_anchored >= 3); // kb#a, rules#r1, rules#r2
    CHECK(reasoner_typed_absence == 2);
    CHECK(reasoner_unsound == 0);

    // Simulated unanchored explicit-CoT-style baseline (TOY, not a real LLM).
    ToyBaselineStats base;
    const std::string b_a = explicit_cot_style_toy("C", false, false);
    const std::string b_b = explicit_cot_style_toy("X", true, false);
    const std::string b_c = explicit_cot_style_toy("Y", false, true);
    const std::vector<std::string> outs = {b_a, b_b, b_c};
    for (size_t i = 0; i < outs.size(); ++i) {
        base.asserted++; // emits an answer with no anchor-bound proof
        base.tokens += estimate_tokens(outs[i]);
        if (i == 1) {
            base.unsound++; // unhandled contradiction
        } else if (i == 2) {
            base.unsound++; // unsupported assertion on insufficient evidence
        }
    }
    CHECK(base.asserted == 3);
    CHECK(base.anchored == 0);
    CHECK(base.typed_absence == 0);
    CHECK(base.unsound == 2);
    CHECK(base.tokens > reasoner_tokens);

    std::printf(
        "SYNTHETIC TOY (not a benchmark): reasoner verified=%d anchored=%d "
        "unsound=%d tokens=%u | explicit-cot-style asserted=%d anchored=%d "
        "unsound=%d tokens=%u\n",
        reasoner_verified, reasoner_anchored, reasoner_unsound,
        reasoner_tokens, base.asserted, base.anchored, base.unsound,
        base.tokens);
}

} // namespace

int main() {
    test_graph_and_utilities();
    test_multi_hop_deduction();
    test_insufficient_evidence();
    test_web_search_fallback();
    test_contradiction_veto();
    test_tamper_and_anchor_rejection();
    test_hypotheses();
    test_budgets();
    test_judge_gates();
    test_determinism();
    test_synthetic_cot_comparison();
    std::printf("%s: %d passed, %d failed\n", "test_native_reasoner",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
