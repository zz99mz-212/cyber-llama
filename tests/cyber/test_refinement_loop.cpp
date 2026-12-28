// Clean-room standalone C++17 tests for cyber_llama::refinement_loop.
// All fixtures in this file are SYNTHETIC. No external framework; links only
// the C++ standard library plus the prototype translation unit.

#include "cyber_llama/refinement_loop.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::refinement_loop;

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
#define CHECK_EQ(a, b) g_tr.check((a) == (b), #a " == " #b, __FILE__, __LINE__)

CriticIssue mk_issue(const std::string & id, Severity severity,
                     const std::string & message,
                     const std::string & evidence_id,
                     const std::string & quote) {
    CriticIssue issue;
    issue.id = id;
    issue.severity = severity;
    issue.message = message;
    issue.evidence.push_back(EvidenceRef{evidence_id, quote});
    return issue;
}

CriticIssue issue_calc() {
    return mk_issue("i-calc", Severity::High,
                    "Show the multiplication evidence.",
                    "ev-calc", "6*7=42");
}

CriticIssue issue_units() {
    return mk_issue("i-units", Severity::Medium,
                    "State the answer units.",
                    "ev-units", "must state 42 widgets");
}

CriticIssue issue_phrase() {
    return mk_issue("i-phrase", Severity::Low,
                    "Tighten the final phrasing.",
                    "ev-units", "final response must state");
}

struct FixtureState {
    std::string producer_id = "drafter";
    std::string critic_id = "critic";
    std::string verifier_id = "verifier";
    std::string drafter_plane_override;
    std::string critic_plane_override;
    std::string verifier_plane_override;
    std::vector<std::string> drafts;
    std::map<std::string, double> scores;
    std::map<std::string, std::vector<CriticIssue>> issues_by_candidate;
    std::map<uint32_t, std::vector<CriticIssue>> issues_by_round;
    uint32_t tokens_draft = 5u;
    uint32_t tokens_critic = 4u;
    uint32_t tokens_verifier = 6u;
    uint32_t draft_calls = 0u;
    uint32_t critic_calls = 0u;
    uint32_t verifier_calls = 0u;
    bool drafter_fail = false;
    bool critic_fail = false;
    bool verifier_fail = false;
    bool empty_draft = false;
    bool score_present = true;
    bool use_nan_score = false;
    bool use_inf_score = false;
    // Deterministic logical clock.
    bool clock_enabled = false;
    uint64_t clock_now = 1000u;
    uint64_t clock_step = 10u;
    // Cooperative cancellation after this many cancel polls (0 = never).
    uint32_t cancel_after_queries = 0u;
    uint32_t cancel_queries = 0u;
    std::vector<std::string> critic_seen;
};

bool fixture_drafter(void * user, const DraftInput & in, DraftOutput & out) {
    (void)in;
    auto * s = static_cast<FixtureState *>(user);
    out = DraftOutput{};
    out.plane_id = s->drafter_plane_override.empty() ? s->producer_id
                                                    : s->drafter_plane_override;
    out.tokens_used = s->tokens_draft;
    if (s->drafter_fail) return false;
    if (s->empty_draft) {
        out.text.clear();
        return true;
    }
    if (s->draft_calls >= s->drafts.size()) return false;
    out.text = s->drafts[static_cast<size_t>(s->draft_calls)];
    s->draft_calls += 1u;
    return true;
}

bool fixture_critic(void * user, const CritiqueInput & in, CriticOutput & out) {
    auto * s = static_cast<FixtureState *>(user);
    out = CriticOutput{};
    out.plane_id = s->critic_plane_override.empty() ? s->critic_id
                                                   : s->critic_plane_override;
    out.tokens_used = s->tokens_critic;
    s->critic_calls += 1u;
    s->critic_seen.push_back(in.candidate_text);
    if (s->critic_fail) return false;
    auto rit = s->issues_by_round.find(in.round);
    if (rit != s->issues_by_round.end()) {
        out.issues = rit->second;
    } else {
        auto it = s->issues_by_candidate.find(in.candidate_text);
        if (it != s->issues_by_candidate.end()) out.issues = it->second;
    }
    return true;
}

bool fixture_verifier(void * user, const VerifyInput & in, VerifierOutput & out) {
    auto * s = static_cast<FixtureState *>(user);
    out = VerifierOutput{};
    out.judge_id = s->verifier_plane_override.empty() ? s->verifier_id
                                                     : s->verifier_plane_override;
    out.tokens_used = s->tokens_verifier;
    out.score_present = s->score_present;
    if (s->verifier_fail) return false;
    double score = 0.0;
    auto it = s->scores.find(in.candidate_text);
    if (it != s->scores.end()) score = it->second;
    if (s->use_nan_score) score = std::numeric_limits<double>::quiet_NaN();
    if (s->use_inf_score) score = std::numeric_limits<double>::infinity();
    out.score = score;
    s->verifier_calls += 1u;
    return true;
}

uint64_t fixture_clock(void * user) {
    auto * s = static_cast<FixtureState *>(user);
    const uint64_t value = s->clock_now;
    s->clock_now += s->clock_step;
    return value;
}

bool fixture_cancel(void * user) {
    auto * s = static_cast<FixtureState *>(user);
    s->cancel_queries += 1u;
    return s->cancel_after_queries > 0u &&
           s->cancel_queries >= s->cancel_after_queries;
}

Callbacks make_callbacks(FixtureState * s) {
    Callbacks cb;
    cb.drafter = &fixture_drafter;
    cb.critic = &fixture_critic;
    cb.verifier = &fixture_verifier;
    cb.canceled = &fixture_cancel;
    cb.now_ms = s->clock_enabled ? &fixture_clock : nullptr;
    cb.user = s;
    return cb;
}

RefinementRequest make_request() {
    RefinementRequest req;
    req.question = "SYNTHETIC fixture: compute 6*7 widgets and justify it.";
    req.evidence.push_back(EvidenceItem{
        "ev-calc", "synthetic", "The calculation 6*7=42 is correct."});
    req.evidence.push_back(EvidenceItem{
        "ev-units", "synthetic",
        "The final response must state 42 widgets."});
    req.config.max_rounds = 8u;
    req.config.stagnation_patience = 2u;
    req.config.delta_patience = 2u;
    req.config.oscillation_window = 6u;
    req.config.score_epsilon = 1.0e-4;
    return req;
}

// SYNTHETIC mixed fixture:
//   initial draft-v0 = 0.40
//   round 1 revision draft-v1 = 0.70 (accepted)
//   round 2 revision draft-v2 = 0.80 (accepted)
//   round 3 revision draft-v3 = 0.60 (harmful; rejected/rolled back by refinement)
//   round 4 critic clean on draft-v2 -> converged at 0.80
void setup_control_fixture(FixtureState & s) {
    s.drafts = {"draft-v0", "draft-v1", "draft-v2", "draft-v3"};
    s.scores["draft-v0"] = 0.40;
    s.scores["draft-v1"] = 0.70;
    s.scores["draft-v2"] = 0.80;
    s.scores["draft-v3"] = 0.60;
    s.issues_by_candidate["draft-v0"] = {issue_calc()};
    s.issues_by_candidate["draft-v1"] = {issue_units()};
    s.issues_by_round[3u] = {issue_phrase()};
    // Round 4 has no override and draft-v2 has no issue map: critic is clean.
}

void test_scope_tokens_and_sha() {
    CHECK_EQ(std::string(execution_class()),
             std::string("classical-cpu-deterministic"));
    const std::string note(scope_note());
    CHECK(note.find("synthetic") != std::string::npos);
    CHECK(note.find("no quantum") != std::string::npos);
    CHECK(note.find("classical") != std::string::npos);

    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9c"
                         "b410ff61f20015ad"));
    CHECK_EQ(sha256_hex(""),
             std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934c"
                         "a495991b7852b855"));

    CHECK_EQ(std::string(status_token(Status::Ok)), std::string("OK"));
    CHECK_EQ(std::string(status_token(Status::NoDataMissingDrafter)),
             std::string("NODATA:missing-drafter"));
    CHECK_EQ(std::string(status_token(Status::NoDataBudgetExhausted)),
             std::string("NODATA:budget-exhausted"));
    CHECK_EQ(std::string(status_token(Status::NoDataCanceled)),
             std::string("NODATA:canceled"));
    CHECK_EQ(std::string(status_token(Status::RejectedCriticNotIndependent)),
             std::string("RED:critic-not-independent"));
    CHECK_EQ(std::string(status_token(Status::RejectedJudgeNotIndependent)),
             std::string("RED:judge-not-independent"));
    CHECK_EQ(std::string(status_token(Status::RejectedUncitedIssue)),
             std::string("RED:uncited-issue"));
    CHECK_EQ(std::string(status_token(Status::RejectedUngroundedCitation)),
             std::string("RED:ungrounded-citation"));
    CHECK_EQ(std::string(status_token(Status::RejectedNonFinite)),
             std::string("RED:nonfinite"));
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NoDataInvalidConfig));
    CHECK(status_is_red(Status::RejectedInvalidScore));
    CHECK(!status_is_red(Status::Ok));
    CHECK(!status_is_nodata(Status::Ok));

    CHECK_EQ(std::string(stop_reason_token(StopReason::ConvergedCriticClean)),
             std::string("converged"));
    CHECK_EQ(std::string(stop_reason_token(StopReason::Oscillation)),
             std::string("oscillation"));
    CHECK_EQ(std::string(severity_name(Severity::High)),
             std::string("high"));
    CHECK_EQ(std::string(run_mode_name(RunMode::Refinement)),
             std::string("refinement"));
}

void test_improvement_sequence_selects_best() {
    FixtureState s;
    setup_control_fixture(s);
    s.issues_by_round.clear(); // pure improving sequence: v0 -> v1 -> v2 clean
    const RefinementRequest req = make_request();
    const Callbacks cb = make_callbacks(&s);
    const RunResult res = run_refinement(req, cb);

    CHECK(res.ok);
    CHECK(res.status == Status::Ok);
    CHECK(res.stop_reason == StopReason::ConvergedCriticClean);
    CHECK_EQ(res.best_text, std::string("draft-v2"));
    CHECK(std::fabs(res.best_score - 0.80) < 1.0e-9);
    CHECK(res.best_round == 2u);
    CHECK(res.accepted_revisions == 2u);
    CHECK(res.rejected_revisions == 0u);
    CHECK(res.rollbacks == 0u);
    CHECK(res.rounds_completed == 2u);
    CHECK(res.critic_rounds == 3u);
    CHECK(res.revisions.size() == 3u);

    CHECK(res.revisions[0].round == 0u);
    CHECK(res.revisions[0].accepted);
    CHECK(!res.revisions[0].rejected);
    CHECK(std::fabs(res.revisions[0].score - 0.40) < 1.0e-9);
    CHECK(!res.revisions[0].content_sha256.empty());
    CHECK(!res.revisions[0].delta_sha256.empty());
    CHECK(res.revisions[0].evidence.empty());

    CHECK(res.revisions[1].round == 1u);
    CHECK(res.revisions[1].accepted);
    CHECK(std::fabs(res.revisions[1].score - 0.70) < 1.0e-9);
    CHECK(std::fabs(res.revisions[1].delta_vs_parent - 0.30) < 1.0e-9);
    CHECK(res.revisions[1].issues.size() == 1u);
    CHECK(res.revisions[1].evidence.size() == 1u);
    CHECK_EQ(res.revisions[1].evidence[0].evidence_id,
             std::string("ev-calc"));

    CHECK(res.revisions[2].round == 2u);
    CHECK(res.revisions[2].accepted);
    CHECK(std::fabs(res.revisions[2].score - 0.80) < 1.0e-9);
    CHECK(!res.revisions[1].delta_sha256.empty());
    CHECK(res.revisions[1].delta_sha256 != res.revisions[2].delta_sha256);
    CHECK(res.best_sha256 == sha256_hex(res.best_text));
    CHECK(res.trace_sha256 == sha256_hex(res.trace_canonical_json));
    CHECK(res.receipt_sha256 == sha256_hex(res.receipt_canonical_json));
    CHECK(res.trace_sha256.size() == 64u);
    CHECK(res.receipt_sha256.size() == 64u);

    std::string reason;
    CHECK(verify_receipt(res, &reason));
    CHECK_EQ(reason, std::string("OK"));
}

void test_harmful_revision_rejected_and_rollback() {
    FixtureState s;
    setup_control_fixture(s);
    const RefinementRequest req = make_request();
    const RunResult res = run_refinement(req, make_callbacks(&s));

    CHECK(res.ok);
    CHECK(res.status == Status::Ok);
    CHECK(res.stop_reason == StopReason::ConvergedCriticClean);
    CHECK_EQ(res.best_text, std::string("draft-v2"));
    CHECK(std::fabs(res.best_score - 0.80) < 1.0e-9);
    CHECK(res.best_round == 2u);
    CHECK(res.accepted_revisions == 2u);
    CHECK(res.rejected_revisions == 1u);
    CHECK(res.rollbacks == 1u);
    CHECK(res.rounds_completed == 3u);
    CHECK(res.critic_rounds == 4u);
    CHECK(res.revisions.size() == 4u);

    const Revision & harmful = res.revisions[3];
    CHECK(harmful.round == 3u);
    CHECK(!harmful.accepted);
    CHECK(harmful.rejected);
    CHECK(harmful.rollback);
    CHECK(std::fabs(harmful.score - 0.60) < 1.0e-9);
    CHECK(std::fabs(harmful.delta_vs_parent + 0.20) < 1.0e-9);
    CHECK_EQ(harmful.candidate_text, std::string("draft-v3"));
    // Rollback selected the best accepted revision, not the harmful one.
    CHECK(res.best_text != harmful.candidate_text);
    CHECK(res.best_score > harmful.score);

    std::string reason;
    CHECK(verify_receipt(res, &reason));
}

void test_oscillation_detection() {
    {
        // Literal state recurrence A -> B -> A.
        FixtureState s;
        s.drafts = {"A", "B", "A"};
        s.scores["A"] = 0.50;
        s.scores["B"] = 0.70;
        s.issues_by_candidate["A"] = {issue_calc()};
        s.issues_by_candidate["B"] = {issue_units()};
        const RefinementRequest req = make_request();
        const RunResult res = run_refinement(req, make_callbacks(&s));

        CHECK(res.ok);
        CHECK(res.status == Status::Ok);
        CHECK(res.stop_reason == StopReason::Oscillation);
        CHECK_EQ(res.best_text, std::string("B"));
        CHECK(std::fabs(res.best_score - 0.70) < 1.0e-9);
        CHECK(res.best_round == 1u);
        CHECK(res.accepted_revisions == 1u);
        CHECK(res.rejected_revisions == 1u);
        CHECK(res.rollbacks == 1u);
        CHECK(res.revisions.size() == 3u);
        CHECK(res.revisions[2].rejected);
        CHECK(res.revisions[2].rollback);
        CHECK(res.revisions[2].content_sha256 == res.revisions[0].content_sha256);
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
    {
        // Score zig-zag with fresh candidate texts: +, -, +.
        FixtureState s;
        s.drafts = {"A", "B", "C", "D"};
        s.scores["A"] = 0.50;
        s.scores["B"] = 0.70;
        s.scores["C"] = 0.60;
        s.scores["D"] = 0.75;
        s.issues_by_candidate["A"] = {issue_calc()};
        s.issues_by_candidate["B"] = {issue_units()};
        s.issues_by_candidate["C"] = {issue_calc()};
        s.issues_by_candidate["D"] = {issue_units()};
        RefinementRequest req = make_request();
        req.config.max_rounds = 6u;
        req.config.stagnation_patience = 5u;
        req.config.delta_patience = 5u;
        const RunResult res = run_refinement(req, make_callbacks(&s));

        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::Oscillation);
        CHECK_EQ(res.best_text, std::string("B"));
        CHECK(std::fabs(res.best_score - 0.70) < 1.0e-9);
        CHECK(res.accepted_revisions == 1u);
        CHECK(res.rejected_revisions == 2u);
        CHECK(res.rollbacks == 2u);
        CHECK(res.revisions.size() == 4u);
        CHECK(res.revisions[3].round == 3u);
        CHECK(!res.revisions[3].accepted);
        CHECK(res.revisions[3].rollback);
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
}

void test_stagnation_and_delta_convergence() {
    {
        FixtureState s;
        s.drafts = {"A", "B", "C", "D"};
        s.scores["A"] = 0.60;
        s.scores["B"] = 0.55;
        s.scores["C"] = 0.50;
        s.scores["D"] = 0.45;
        s.issues_by_candidate["A"] = {issue_calc()};
        RefinementRequest req = make_request();
        req.config.stagnation_patience = 2u;
        req.config.delta_patience = 5u;
        const RunResult res = run_refinement(req, make_callbacks(&s));

        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::Stagnant);
        CHECK_EQ(res.best_text, std::string("A"));
        CHECK(std::fabs(res.best_score - 0.60) < 1.0e-9);
        CHECK(res.best_round == 0u);
        CHECK(res.accepted_revisions == 0u);
        CHECK(res.rejected_revisions == 2u);
        CHECK(res.rollbacks == 2u);
        CHECK(res.rounds_completed == 2u);
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
    {
        FixtureState s;
        s.drafts = {"A", "B", "C"};
        s.scores["A"] = 0.60;
        s.scores["B"] = 0.60005;
        s.scores["C"] = 0.60009;
        s.issues_by_candidate["A"] = {issue_calc()};
        RefinementRequest req = make_request();
        req.config.stagnation_patience = 5u;
        req.config.delta_patience = 2u;
        req.config.score_epsilon = 1.0e-4;
        const RunResult res = run_refinement(req, make_callbacks(&s));

        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::DeltaConverged);
        CHECK_EQ(res.best_text, std::string("A"));
        CHECK(std::fabs(res.best_score - 0.60) < 1.0e-9);
        CHECK(res.accepted_revisions == 0u);
        CHECK(res.rejected_revisions == 2u);
        CHECK(res.rounds_completed == 2u);
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
    {
        FixtureState s;
        s.drafts = {"A", "B", "C", "D"};
        s.scores["A"] = 0.40;
        s.scores["B"] = 0.60;
        s.scores["C"] = 0.80;
        s.scores["D"] = 0.90;
        s.issues_by_candidate["A"] = {issue_calc()};
        s.issues_by_candidate["B"] = {issue_units()};
        RefinementRequest req = make_request();
        req.config.max_rounds = 2u;
        const RunResult res = run_refinement(req, make_callbacks(&s));

        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::MaxRounds);
        CHECK_EQ(res.best_text, std::string("C"));
        CHECK(std::fabs(res.best_score - 0.80) < 1.0e-9);
        CHECK(res.best_round == 2u);
        CHECK(res.accepted_revisions == 2u);
        CHECK(res.rounds_completed == 2u);
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
    {
        // Critic clean on initial draft stops at round 0 without revisions.
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.70;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::ConvergedCriticClean);
        CHECK(res.best_round == 0u);
        CHECK(res.rounds_completed == 0u);
        CHECK(res.critic_rounds == 1u);
        CHECK(res.revisions.size() == 1u);
        CHECK_EQ(res.best_text, std::string("A"));
    }
}

void test_budget_and_cancel() {
    {
        // Token budget stops before round 1 after the initial draft is verified.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.40;
        s.scores["B"] = 0.70;
        s.issues_by_candidate["A"] = {issue_calc()};
        RefinementRequest req = make_request();
        req.config.max_tokens = 11u; // draft(5) + verifier(6) == 11
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::BudgetTokens);
        CHECK_EQ(res.best_text, std::string("A"));
        CHECK(res.best_score == 0.40);
        CHECK(res.total_tokens == 11u);
        CHECK(res.rounds_completed == 0u);
        CHECK(res.revisions.size() == 1u);
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
    {
        // Token budget exceeded during round 1 verification rolls back to best.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.40;
        s.scores["B"] = 0.70;
        s.issues_by_candidate["A"] = {issue_calc()};
        RefinementRequest req = make_request();
        req.config.max_tokens = 20u;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::BudgetTokens);
        CHECK_EQ(res.best_text, std::string("A"));
        CHECK(res.best_round == 0u);
        CHECK(res.total_tokens == 26u);
        CHECK(res.accepted_revisions == 0u);
        CHECK(res.rounds_completed == 0u);
        CHECK(res.revisions.size() == 1u);
    }
    {
        // Budget exhausted before any verified best => typed NODATA.
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.40;
        RefinementRequest req = make_request();
        req.config.max_tokens = 1u;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::NoDataBudgetExhausted);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:budget-exhausted"));
        CHECK(!res.has_best);
        CHECK(res.best_text.empty());
    }
    {
        // Injected logical clock time budget stops with best-so-far retained.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.40;
        s.scores["B"] = 0.70;
        s.issues_by_candidate["A"] = {issue_calc()};
        s.clock_enabled = true;
        s.clock_now = 1000u;
        s.clock_step = 10u;
        RefinementRequest req = make_request();
        req.config.max_time_ms = 35u;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::BudgetTime);
        CHECK(res.has_best);
        CHECK(res.elapsed_ms >= 35u);
        CHECK_EQ(res.best_text, std::string("A"));
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
    {
        // Missing injected clock is typed NODATA when time budget is requested.
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.40;
        RefinementRequest req = make_request();
        req.config.max_time_ms = 100u;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::NoDataMissingClock);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:missing-clock"));
    }
    {
        // Cancel before initial draft => NODATA with no best.
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.40;
        s.cancel_after_queries = 1u;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::NoDataCanceled);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:canceled"));
        CHECK(!res.has_best);
        CHECK(!res.ok);
    }
    {
        // Cancel during refinement => Cancelled stop with best-so-far rollback.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.40;
        s.scores["B"] = 0.70;
        s.issues_by_candidate["A"] = {issue_calc()};
        s.cancel_after_queries = 4u;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(res.ok);
        CHECK(res.stop_reason == StopReason::Canceled);
        CHECK_EQ(res.best_text, std::string("A"));
        CHECK(res.best_score == 0.40);
        CHECK(res.accepted_revisions == 0u);
        std::string reason;
        CHECK(verify_receipt(res, &reason));
    }
}

void test_critic_independence_and_grounding() {
    {
        // Config-level same-plane critic rejection.
        FixtureState s;
        setup_control_fixture(s);
        RefinementRequest req = make_request();
        req.config.critic_id = req.config.producer_id;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedCriticNotIndependent);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("RED:critic-not-independent"));
        CHECK(!res.has_best);
        CHECK(s.draft_calls == 0u);
    }
    {
        FixtureState s;
        setup_control_fixture(s);
        RefinementRequest req = make_request();
        req.config.verifier_id = req.config.producer_id;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedJudgeNotIndependent);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("RED:judge-not-independent"));
    }
    {
        FixtureState s;
        setup_control_fixture(s);
        RefinementRequest req = make_request();
        req.config.verifier_id = req.config.critic_id;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedJudgeNotIndependent);
    }
    {
        // Runtime critic claims the producer plane.
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.critic_plane_override = "drafter";
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedCriticNotIndependent);
        CHECK(!res.has_best);
    }
    {
        // Runtime verifier/judge claims the producer plane.
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.verifier_plane_override = "drafter";
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedJudgeNotIndependent);
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.critic_plane_override = "outsider";
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedIdentityMismatch);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("RED:identity-mismatch"));
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.verifier_plane_override = "outsider";
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedIdentityMismatch);
    }
    {
        // Uncited critic issue rejected fail-closed.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.50;
        s.scores["B"] = 0.70;
        CriticIssue uncited;
        uncited.id = "i-uncited";
        uncited.severity = Severity::Low;
        uncited.message = "No evidence attached.";
        s.issues_by_candidate["A"] = {uncited};
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedUncitedIssue);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("RED:uncited-issue"));
        CHECK(!res.has_best);
    }
    {
        // Citation to unknown evidence id rejected.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.50;
        s.scores["B"] = 0.70;
        s.issues_by_candidate["A"] = {mk_issue(
            "i-bad-id", Severity::Medium, "Unknown evidence.",
            "ev-missing", "6*7=42")};
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedUngroundedCitation);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("RED:ungrounded-citation"));
    }
    {
        // Citation quote not present verbatim in the referenced evidence.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.50;
        s.scores["B"] = 0.70;
        s.issues_by_candidate["A"] = {mk_issue(
            "i-bad-quote", Severity::Medium, "Unsupported quote.",
            "ev-calc", "6*7=41")};
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedUngroundedCitation);
    }
}

void test_invalid_nonfinite_and_tamper() {
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.use_nan_score = true;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedNonFinite);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("RED:nonfinite"));
        CHECK(!res.has_best);
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.use_inf_score = true;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedNonFinite);
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 1.20;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedInvalidScore);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("RED:invalid-score"));
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = -0.10;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedInvalidScore);
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.score_present = false;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::NoDataVerifierScoreMissing);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:verifier-score-missing"));
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.empty_draft = true;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedInvalidOutput);
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.drafts[0] = "toolong";
        s.scores["toolong"] = 0.50;
        RefinementRequest req = make_request();
        req.config.max_candidate_bytes = 4u;
        const RunResult res = run_refinement(req, make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedInvalidOutput);
    }
    {
        // Invalid issue severity enum value rejected as invalid output.
        FixtureState s;
        s.drafts = {"A", "B"};
        s.scores["A"] = 0.50;
        s.scores["B"] = 0.70;
        CriticIssue bad = issue_calc();
        bad.severity = static_cast<Severity>(99);
        s.issues_by_candidate["A"] = {bad};
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::RejectedInvalidOutput);
    }
    {
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        s.drafter_fail = true;
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(!res.ok);
        CHECK(res.status == Status::NoDataCallbackFailed);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:callback-failed"));
    }
    {
        // Missing callbacks and invalid config/evidence.
        FixtureState s;
        s.drafts = {"A"};
        s.scores["A"] = 0.50;
        Callbacks cb = make_callbacks(&s);
        cb.drafter = nullptr;
        RunResult res = run_refinement(make_request(), cb);
        CHECK(res.status == Status::NoDataMissingDrafter);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:missing-drafter"));

        cb = make_callbacks(&s);
        cb.critic = nullptr;
        res = run_refinement(make_request(), cb);
        CHECK(res.status == Status::NoDataMissingCritic);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:missing-critic"));

        cb = make_callbacks(&s);
        cb.verifier = nullptr;
        res = run_refinement(make_request(), cb);
        CHECK(res.status == Status::NoDataMissingVerifier);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:missing-verifier"));

        RefinementRequest bad_req = make_request();
        bad_req.config.max_rounds = 0u;
        res = run_refinement(bad_req, make_callbacks(&s));
        CHECK(res.status == Status::NoDataInvalidConfig);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:invalid-config"));

        bad_req = make_request();
        bad_req.config.score_epsilon =
            std::numeric_limits<double>::quiet_NaN();
        res = run_refinement(bad_req, make_callbacks(&s));
        CHECK(res.status == Status::NoDataInvalidConfig);

        bad_req = make_request();
        bad_req.config.oscillation_window = 1u;
        res = run_refinement(bad_req, make_callbacks(&s));
        CHECK(res.status == Status::NoDataInvalidConfig);

        bad_req = make_request();
        bad_req.evidence.push_back(bad_req.evidence[0]); // duplicate id
        res = run_refinement(bad_req, make_callbacks(&s));
        CHECK(res.status == Status::NoDataInvalidEvidence);
        CHECK_EQ(std::string(status_token(res.status)),
                 std::string("NODATA:invalid-evidence"));
    }
    {
        // Receipt/tamper rejection on a valid synthetic run.
        FixtureState s;
        setup_control_fixture(s);
        const RunResult res = run_refinement(make_request(), make_callbacks(&s));
        CHECK(res.ok);
        CHECK(res.revisions.size() >= 2u);
        std::string reason;
        CHECK(verify_receipt(res, &reason));

        RunResult t1 = res;
        t1.best_text += "!";
        CHECK(!verify_receipt(t1, &reason));
        CHECK(reason.find("tamper") != std::string::npos);

        RunResult t2 = res;
        t2.trace_canonical_json += " ";
        CHECK(!verify_receipt(t2, &reason));
        CHECK(reason.find("tamper") != std::string::npos);

        RunResult t3 = res;
        t3.trace_sha256 = std::string(64u, '0');
        CHECK(!verify_receipt(t3, &reason));

        RunResult t4 = res;
        t4.receipt_sha256 = std::string(64u, '0');
        CHECK(!verify_receipt(t4, &reason));

        RunResult t5 = res;
        t5.best_score += 0.01;
        CHECK(!verify_receipt(t5, &reason));

        RunResult t6 = res;
        t6.revisions[1].score += 0.01;
        CHECK(!verify_receipt(t6, &reason));

        RunResult t7 = res;
        t7.revisions[1].candidate_text = "tampered";
        CHECK(!verify_receipt(t7, &reason));

        RunResult t8 = res;
        t8.receipt_canonical_json += "x";
        CHECK(!verify_receipt(t8, &reason));

        CHECK(verify_receipt(res, &reason));
    }
}

void test_determinism() {
    FixtureState s1;
    FixtureState s2;
    setup_control_fixture(s1);
    setup_control_fixture(s2);
    const RefinementRequest req = make_request();
    const RunResult r1 = run_refinement(req, make_callbacks(&s1));
    const RunResult r2 = run_refinement(req, make_callbacks(&s2));

    CHECK(r1.ok);
    CHECK(r2.ok);
    CHECK(r1.status == r2.status);
    CHECK(r1.stop_reason == r2.stop_reason);
    CHECK_EQ(r1.best_text, r2.best_text);
    CHECK(r1.best_score == r2.best_score);
    CHECK_EQ(r1.trace_canonical_json, r2.trace_canonical_json);
    CHECK_EQ(r1.trace_sha256, r2.trace_sha256);
    CHECK_EQ(r1.receipt_canonical_json, r2.receipt_canonical_json);
    CHECK_EQ(r1.receipt_sha256, r2.receipt_sha256);
    CHECK(r1.revisions.size() == r2.revisions.size());
    for (size_t i = 0; i < r1.revisions.size() && i < r2.revisions.size(); ++i) {
        CHECK_EQ(r1.revisions[i].delta_sha256, r2.revisions[i].delta_sha256);
        CHECK_EQ(r1.revisions[i].content_sha256, r2.revisions[i].content_sha256);
        CHECK(r1.revisions[i].accepted == r2.revisions[i].accepted);
    }
    CHECK(r1.trace_sha256 == sha256_hex(r1.trace_canonical_json));
    CHECK(r1.receipt_sha256 == sha256_hex(r1.receipt_canonical_json));
}

void test_synthetic_control_comparison() {
    const RefinementRequest req = make_request();

    FixtureState rs;
    setup_control_fixture(rs);
    const RunResult refined = run_refinement(req, make_callbacks(&rs));
    CHECK(refined.ok);
    CHECK(refined.stop_reason == StopReason::ConvergedCriticClean);
    CHECK(refined.stop_reason != StopReason::Oscillation);
    CHECK_EQ(refined.best_text, std::string("draft-v2"));
    CHECK(std::fabs(refined.best_score - 0.80) < 1.0e-9);
    CHECK(refined.accepted_revisions == 2u);
    CHECK(refined.rejected_revisions == 1u);
    CHECK(refined.rollbacks == 1u);

    FixtureState os;
    setup_control_fixture(os);
    const RunResult one_shot = run_one_shot_control(req, make_callbacks(&os));
    CHECK(one_shot.ok);
    CHECK(one_shot.stop_reason == StopReason::OneShotControl);
    CHECK_EQ(one_shot.best_text, std::string("draft-v0"));
    CHECK(std::fabs(one_shot.best_score - 0.40) < 1.0e-9);
    CHECK(one_shot.accepted_revisions == 0u);
    CHECK(one_shot.revisions.size() == 1u);
    CHECK(os.draft_calls == 1u);
    CHECK(os.critic_calls == 0u);
    CHECK(os.verifier_calls == 1u);

    FixtureState ns;
    setup_control_fixture(ns);
    const RunResult naive = run_naive_fixed_round_control(
        req, make_callbacks(&ns), 3u);
    CHECK(naive.ok);
    CHECK(naive.stop_reason == StopReason::FixedRoundsControl);
    CHECK_EQ(naive.best_text, std::string("draft-v3"));
    CHECK(std::fabs(naive.best_score - 0.60) < 1.0e-9);
    CHECK(naive.accepted_revisions == 3u);
    CHECK(naive.rejected_revisions == 0u);
    CHECK(naive.rollbacks == 0u);
    CHECK(naive.revisions.size() == 4u);

    // SYNTHETIC comparison: refinement (0.80) beats one-shot (0.40) and the
    // naive fixed-round loop (0.60), rejecting the harmful revision without
    // oscillation.
    CHECK(refined.best_score > one_shot.best_score);
    CHECK(refined.best_score > naive.best_score);
    CHECK(naive.best_score > one_shot.best_score);
    CHECK(refined.rejected_revisions > one_shot.rejected_revisions);
    CHECK(refined.rejected_revisions > naive.rejected_revisions);

    std::string reason;
    CHECK(verify_receipt(refined, &reason));
    CHECK(verify_receipt(one_shot, &reason));
    CHECK(verify_receipt(naive, &reason));
}

} // namespace

int main() {
    std::printf("SYNTHETIC refinement_loop fixture tests (classical CPU only)\n");
    test_scope_tokens_and_sha();
    test_improvement_sequence_selects_best();
    test_harmful_revision_rejected_and_rollback();
    test_oscillation_detection();
    test_stagnation_and_delta_convergence();
    test_budget_and_cancel();
    test_critic_independence_and_grounding();
    test_invalid_nonfinite_and_tamper();
    test_determinism();
    test_synthetic_control_comparison();
    std::printf("refinement_loop tests: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
