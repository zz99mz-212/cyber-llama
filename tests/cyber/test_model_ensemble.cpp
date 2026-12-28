// Clean-room C++17 unit test for cyber_llama::ensemble (R166).
// No network, GPU, llama/ggml dependency, or model file access: every member,
// candidate and label below is synthetic and clearly labeled as such.
// A green test is not a live model accuracy or production call-path claim.
//
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_model_ensemble.cpp src/cyber/model_ensemble.cpp
//       -o /tmp/opencode/r166/test_model_ensemble

#include "cyber_llama/model_ensemble.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::ensemble;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * expr, const char * file, int line,
           const std::string & msg = "") {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                     msg.empty() ? "" : " -- ", msg.c_str());
    }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) check((expr), #expr, __FILE__, __LINE__, (msg))

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

bool is_sha256_hex(const std::string & text) {
    if (text.size() != 64u) {
        return false;
    }
    for (char c : text) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) {
            return false;
        }
    }
    return true;
}

void section(const char * name) {
    std::printf("== %s\n", name);
}

// ---------------------------------------------------------------------------
// Synthetic fixtures (clearly labeled: no real model was called).
// ---------------------------------------------------------------------------

MemberSpec make_member(const std::string & id,
                       const std::string & capability = "general",
                       double cost = 1.0,
                       uint64_t vram = 512u,
                       double latency = 10.0,
                       double base_confidence = 0.8,
                       double calibration = 1.0,
                       RightsClass rights = RightsClass::Owned,
                       uint32_t context = 8192u,
                       bool enabled = true) {
    MemberSpec member;
    member.id = id;
    member.capability = capability;
    member.cost_units = cost;
    member.vram_mb = vram;
    member.latency_ms = latency;
    member.base_confidence = base_confidence;
    member.calibration = calibration;
    member.rights = rights;
    member.context_tokens = context;
    member.enabled = enabled;
    return member;
}

AnswerCandidate make_candidate(const std::string & member_id,
                               const std::string & answer,
                               double confidence,
                               const std::string & evidence = "",
                               std::vector<std::string> citations = {},
                               bool verifier_passed = false,
                               double verifier_score = 0.0,
                               bool out_of_distribution = false) {
    AnswerCandidate candidate;
    candidate.member_id = member_id;
    candidate.answer = answer;
    candidate.confidence = confidence;
    candidate.evidence = evidence;
    candidate.citations = std::move(citations);
    candidate.verifier_passed = verifier_passed;
    candidate.verifier_score = verifier_score;
    candidate.out_of_distribution = out_of_distribution;
    return candidate;
}

EnsembleConfig base_config(AggregationPolicy policy) {
    EnsembleConfig cfg;
    cfg.policy = policy;
    cfg.min_agreement = 0.5;
    cfg.min_confidence = 0.5;
    cfg.max_members = 8;
    return cfg;
}

EnsembleRequest make_request(uint64_t request_id,
                             std::vector<AnswerCandidate> candidates) {
    EnsembleRequest request;
    request.request_id = request_id;
    request.query = "synthetic ensemble fixture (no model was called)";
    request.candidates = std::move(candidates);
    return request;
}

EnsembleDecision run(const EnsembleRequest & request,
                     const std::vector<MemberSpec> & members,
                     const EnsembleConfig & cfg,
                     EnsembleStatus * status = nullptr) {
    EnsembleDecision decision;
    const EnsembleStatus result = aggregate(request, members, cfg, decision);
    if (status != nullptr) {
        *status = result;
    }
    return decision;
}

// ---------------------------------------------------------------------------
// 1. Weighted ensemble beats best single on a noisy synthetic workload.
// ---------------------------------------------------------------------------

struct NoisyItem {
    std::string truth;
    std::vector<AnswerCandidate> candidates;
};

std::vector<MemberSpec> noisy_members() {
    return {
        make_member("m-strong", "general", 1.0, 512u, 10.0, 0.95, 1.0),
        make_member("m-mid-a", "general", 1.0, 512u, 10.0, 0.80, 1.0),
        make_member("m-mid-b", "general", 1.0, 512u, 10.0, 0.80, 1.0),
    };
}

// One overconfident wrong member and two modest correct members per item.
std::vector<NoisyItem> noisy_workload() {
    std::vector<NoisyItem> items;
    for (int i = 0; i < 8; ++i) {
        NoisyItem item;
        item.truth = "truth-" + std::to_string(i);
        const std::string wrong = "wrong-" + std::to_string(i);
        item.candidates = {
            make_candidate("m-strong", wrong, 0.90, "strong-evidence"),
            make_candidate("m-mid-a", item.truth, 0.70, "mid-a-evidence"),
            make_candidate("m-mid-b", item.truth, 0.68, "mid-b-evidence"),
        };
        items.push_back(item);
    }
    return items;
}

int workload_correct(const std::vector<NoisyItem> & items, AggregationPolicy policy) {
    EnsembleConfig cfg = base_config(policy);
    cfg.min_confidence = 0.30;
    int correct = 0;
    for (const NoisyItem & item : items) {
        const EnsembleDecision decision =
            run(make_request(1u, item.candidates), noisy_members(), cfg);
        if (decision.status == EnsembleStatus::Ok && !decision.abstain &&
            decision.selected_answer == item.truth) {
            ++correct;
        }
    }
    return correct;
}

void test_weighted_beats_best_single() {
    section("weighted ensemble vs matched controls on a noisy synthetic workload");
    const std::vector<NoisyItem> items = noisy_workload();
    const int weighted = workload_correct(items, AggregationPolicy::WeightedVote);
    const int best_single = workload_correct(items, AggregationPolicy::BestConfidence);
    const int uniform = workload_correct(items, AggregationPolicy::UniformVote);
    const int single_model = workload_correct(items, AggregationPolicy::SingleBestModel);

    std::printf("  synthetic accuracy: weighted=%d/%zu best-single=%d/%zu uniform=%d/%zu "
                "single-model-control=%d/%zu\n",
                weighted, items.size(), best_single, items.size(), uniform, items.size(),
                single_model, items.size());

    CHECK(weighted == static_cast<int>(items.size()));
    CHECK(weighted > best_single);
    CHECK(best_single == 0);
    CHECK(uniform == static_cast<int>(items.size()));
    CHECK(single_model == best_single);

    EnsembleConfig cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.min_confidence = 0.30;
    const EnsembleDecision decision =
        run(make_request(1u, items[0].candidates), noisy_members(), cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.selected_answer == items[0].truth);
    CHECK(decision.query_influenced);
    CHECK(decision.agreement > 0.5);
    CHECK(decision.groups.size() == 2u);

    EnsembleConfig control_cfg = cfg;
    control_cfg.policy = AggregationPolicy::SingleBestModel;
    const EnsembleDecision control =
        run(make_request(1u, items[0].candidates), noisy_members(), control_cfg);
    CHECK(!control.query_influenced);
    CHECK(control.selected_answer == "wrong-0");
}

// ---------------------------------------------------------------------------
// 2. Ties, disagreement and OOD abstain with typed reasons.
// ---------------------------------------------------------------------------

void test_tie_and_disagreement_abstain() {
    section("ties / disagreement / OOD / no-evidence abstain");

    const std::vector<MemberSpec> tied_members = {
        make_member("m-x"),
        make_member("m-y"),
    };
    const EnsembleRequest tied_request = make_request(
        7u, {make_candidate("m-x", "alpha", 0.8, "e-x"),
             make_candidate("m-y", "beta", 0.8, "e-y")});
    EnsembleConfig cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.min_confidence = 0.0;

    EnsembleDecision decision = run(tied_request, tied_members, cfg);
    CHECK(decision.status == EnsembleStatus::TieUnresolved);
    CHECK(decision.abstain);
    CHECK(contains(decision.reason, "tie"));
    CHECK(decision.selected_answer.empty());

    cfg.abstain_on_tie = false;
    decision = run(tied_request, tied_members, cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(!decision.abstain);
    CHECK(decision.selected_answer == "alpha"); // deterministic lexicographic tie-break

    // Three-way split: winner has only 0.5 of the support.
    const std::vector<MemberSpec> split_members = {
        make_member("m-a", "general", 1.0, 512u, 10.0, 0.8, 1.0),
        make_member("m-b", "general", 1.0, 512u, 10.0, 0.8, 1.0),
        make_member("m-c", "general", 1.0, 512u, 10.0, 0.8, 1.0),
    };
    const EnsembleRequest split_request = make_request(
        8u, {make_candidate("m-a", "a", 0.5, "e-a"),
             make_candidate("m-b", "b", 0.3, "e-b"),
             make_candidate("m-c", "c", 0.2, "e-c")});
    EnsembleConfig split_cfg = base_config(AggregationPolicy::WeightedVote);
    split_cfg.calibration_weight = 0.0;
    split_cfg.verifier_weight = 0.0;
    split_cfg.min_agreement = 0.6;
    split_cfg.min_confidence = 0.0;
    decision = run(split_request, split_members, split_cfg);
    CHECK(decision.status == EnsembleStatus::LowAgreement);
    CHECK(decision.abstain);
    CHECK(contains(decision.reason, "agreement"));

    split_cfg.min_agreement = 0.3;
    decision = run(split_request, split_members, split_cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.selected_answer == "a");

    // Out-of-distribution candidates never count as support.
    const std::vector<MemberSpec> one_member = {make_member("m-a")};
    const EnsembleRequest ood_request = make_request(
        9u, {make_candidate("m-a", "x", 0.9, "e-x", {}, false, 0.0, true)});
    decision = run(ood_request, one_member, base_config(AggregationPolicy::WeightedVote));
    CHECK(decision.status == EnsembleStatus::OutOfDistribution);
    CHECK(decision.abstain);
    CHECK(contains(decision.reason, "out-of-distribution"));

    const EnsembleRequest mixed_ood_request = make_request(
        10u, {make_candidate("m-a", "x", 0.9, "e-x", {}, false, 0.0, true),
              make_candidate("m-a", "y", 0.7, "e-y")});
    decision = run(mixed_ood_request, one_member, base_config(AggregationPolicy::WeightedVote));
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.selected_answer == "y");

    // Uncalibrated member has zero effective weight: no evidence at all.
    const std::vector<MemberSpec> uncalibrated = {
        make_member("m-a", "general", 1.0, 512u, 10.0, 0.9, 0.0)};
    decision = run(make_request(11u, {make_candidate("m-a", "x", 0.9, "e-x")}),
                   uncalibrated, base_config(AggregationPolicy::WeightedVote));
    CHECK(decision.status == EnsembleStatus::NoWeightedEvidence);
    CHECK(decision.abstain);
    CHECK(contains(decision.reason, "no-weighted-evidence"));
}

// ---------------------------------------------------------------------------
// 3. Corrupt / uncalibrated / quarantined members.
// ---------------------------------------------------------------------------

void test_corrupt_and_uncalibrated_members() {
    section("corrupt / uncalibrated / quarantined members");

    const std::vector<MemberSpec> members = {
        make_member("m-overconfident", "general", 1.0, 512u, 10.0, 0.99, 0.0),
        make_member("m-calibrated", "general", 1.0, 512u, 10.0, 0.8, 1.0),
        make_member("m-quarantined", "general", 1.0, 512u, 10.0, 0.8, 1.0,
                    RightsClass::UnknownQuarantine),
    };
    const EnsembleRequest request = make_request(
        20u, {make_candidate("m-overconfident", "wrong", 0.99, "e-0"),
             make_candidate("m-calibrated", "right", 0.6, "e-1"),
             make_candidate("m-quarantined", "evil", 0.99, "e-2")});
    EnsembleConfig cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.min_confidence = 0.2;

    const EnsembleDecision decision = run(request, members, cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.selected_answer == "right");
    CHECK(decision.members.size() == 3u);
    CHECK(decision.members[0].downweighted);
    CHECK(decision.members[0].weight == 0.0);
    CHECK(decision.members[1].admitted);
    CHECK(decision.members[1].weight > 0.0);
    CHECK(decision.members[2].blocked);
    CHECK(decision.members[2].reject_status == EnsembleStatus::RightsQuarantined);
    CHECK(contains(decision.members[2].reject_reason, "quarantined"));
    for (const AnswerGroup & group : decision.groups) {
        CHECK(group.answer != "evil");
    }

    // Corrupt candidates are typed RED, never silently dropped.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EnsembleStatus status = EnsembleStatus::Ok;
    EnsembleDecision bad = run(make_request(21u, {make_candidate("m-calibrated", "x", nan)}),
                               members, cfg, &status);
    CHECK(status == EnsembleStatus::MalformedCandidate);
    CHECK(contains(bad.reason, "RED:malformed-candidate"));

    bad = run(make_request(22u, {make_candidate("m-calibrated", "x", 1.5)}), members, cfg,
              &status);
    CHECK(status == EnsembleStatus::MalformedCandidate);

    // Duplicate member ids are rejected.
    std::vector<MemberSpec> duplicate = {make_member("m-a"), make_member("m-a")};
    CHECK(validate_members(duplicate) == EnsembleStatus::DuplicateMemberId);

    // All-quarantined fleet fails closed on rights.
    const std::vector<MemberSpec> quarantined_only = {
        make_member("m-q", "general", 1.0, 512u, 10.0, 0.8, 1.0,
                    RightsClass::UnknownQuarantine)};
    const EnsembleDecision blocked = run(
        make_request(23u, {make_candidate("m-q", "x", 0.9)}), quarantined_only, cfg);
    CHECK(blocked.status == EnsembleStatus::RightsQuarantined);
    CHECK(contains(blocked.reason, "rights-quarantined"));
}

// ---------------------------------------------------------------------------
// 4. Rights / capability / context / enabled constraints.
// ---------------------------------------------------------------------------

void test_rights_and_capability_constraints() {
    section("rights / capability / context / enabled constraints");

    const EnsembleRequest request =
        make_request(30u, {make_candidate("m-a", "x", 0.8, "e-a"),
                           make_candidate("m-b", "x", 0.7, "e-b")});
    const std::vector<MemberSpec> mixed = {
        make_member("m-a", "reasoning", 1.0, 512u, 10.0, 0.8, 1.0,
                    RightsClass::Owned, 8192u),
        make_member("m-b", "reasoning", 1.0, 512u, 10.0, 0.8, 1.0,
                    RightsClass::Licensed, 8192u),
    };

    EnsembleConfig cfg = base_config(AggregationPolicy::WeightedVote);
    EnsembleDecision decision;
    CHECK(aggregate(request, mixed, cfg, decision) == EnsembleStatus::Ok);

    cfg.required_capability = "code";
    decision = run(request, mixed, cfg);
    CHECK(decision.status == EnsembleStatus::UnsupportedCapability);
    CHECK(contains(decision.reason, "capability"));

    cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.required_context_tokens = 32768u;
    decision = run(request, mixed, cfg);
    CHECK(decision.status == EnsembleStatus::ContextInfeasible);
    CHECK(contains(decision.reason, "context"));

    const std::vector<MemberSpec> disabled = {
        make_member("m-a", "general", 1.0, 512u, 10.0, 0.8, 1.0, RightsClass::Owned,
                    8192u, false)};
    cfg = base_config(AggregationPolicy::WeightedVote);
    decision = run(make_request(31u, {make_candidate("m-a", "x", 0.8)}), disabled, cfg);
    CHECK(decision.status == EnsembleStatus::MemberDisabled);

    // One quarantined member does not poison an otherwise usable fleet.
    const std::vector<MemberSpec> partly_quarantined = {
        make_member("m-a", "general", 1.0, 512u, 10.0, 0.8, 1.0),
        make_member("m-b", "general", 1.0, 512u, 10.0, 0.8, 1.0,
                    RightsClass::UnknownQuarantine),
    };
    decision = run(make_request(32u, {make_candidate("m-a", "x", 0.8),
                                      make_candidate("m-b", "y", 0.9)}),
                   partly_quarantined, base_config(AggregationPolicy::WeightedVote));
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.members[1].blocked);

    // A member with no candidate consumes no budget.
    const std::vector<MemberSpec> partially_used = {
        make_member("m-a"), make_member("m-b")};
    decision = run(make_request(33u, {make_candidate("m-a", "x", 0.8)}), partially_used,
                   base_config(AggregationPolicy::WeightedVote));
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.admitted_members == 1u);
    CHECK(decision.members[1].reject_reason == "NODATA:no-candidate");
}

// ---------------------------------------------------------------------------
// 5. Budget / VRAM / time / member-cap admission.
// ---------------------------------------------------------------------------

void test_budget_selection() {
    section("budget / VRAM / time / member-cap admission");

    const std::vector<MemberSpec> members = {
        make_member("m-a", "general", 5.0, 500u, 10.0),
        make_member("m-b", "general", 5.0, 500u, 10.0),
        make_member("m-c", "general", 5.0, 500u, 10.0),
    };
    // All members agree, so these checks isolate admission from aggregation.
    const EnsembleRequest request =
        make_request(40u, {make_candidate("m-a", "a", 0.6, "e-a"),
                           make_candidate("m-b", "a", 0.6, "e-b"),
                           make_candidate("m-c", "a", 0.6, "e-c")});
    EnsembleConfig cfg = base_config(AggregationPolicy::WeightedVote);

    cfg.cost_budget_units = 12.0;
    EnsembleDecision decision = run(request, members, cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.admitted_members == 2u);
    CHECK(decision.members[0].admitted);
    CHECK(decision.members[1].admitted);
    CHECK(decision.members[2].reject_status == EnsembleStatus::CostInfeasible);

    cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.vram_budget_mb = 900u;
    decision = run(request, members, cfg);
    CHECK(decision.admitted_members == 1u);
    CHECK(decision.members[1].reject_status == EnsembleStatus::VramInfeasible);

    cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.time_budget_ms = 15.0;
    decision = run(request, members, cfg);
    CHECK(decision.admitted_members == 1u);
    CHECK(decision.members[1].reject_status == EnsembleStatus::TimeInfeasible);

    cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.max_members = 1u;
    decision = run(request, members, cfg);
    CHECK(decision.admitted_members == 1u);
    CHECK(decision.members[1].reject_reason == "NODATA:member-cap-reached");

    cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.cost_budget_units = 2.0;
    decision = run(request, members, cfg);
    CHECK(decision.status == EnsembleStatus::BudgetInfeasible);
    CHECK(contains(decision.reason, "budget"));
}

// ---------------------------------------------------------------------------
// 6. Verifier-gated consensus.
// ---------------------------------------------------------------------------

void test_verifier_gated() {
    section("verifier-gated consensus");

    const std::vector<MemberSpec> members = {
        make_member("m-good", "general", 1.0, 512u, 10.0, 0.9, 1.0),
        make_member("m-bad-a", "general", 1.0, 512u, 10.0, 0.8, 1.0),
        make_member("m-bad-b", "general", 1.0, 512u, 10.0, 0.8, 1.0),
    };
    const EnsembleRequest verified = make_request(
        50u, {make_candidate("m-good", "right", 0.7, "e-good", {"c-good"}, true, 0.9),
             make_candidate("m-bad-a", "wrong-a", 0.9, "e-a"),
             make_candidate("m-bad-b", "wrong-b", 0.9, "e-b")});
    EnsembleConfig cfg = base_config(AggregationPolicy::VerifierGatedConsensus);
    cfg.min_confidence = 0.0;

    EnsembleDecision decision = run(verified, members, cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.selected_answer == "right");
    CHECK(decision.agreement == 1.0);

    const EnsembleRequest unverified = make_request(
        51u, {make_candidate("m-good", "right", 0.7, "e-good"),
              make_candidate("m-bad-a", "wrong-a", 0.9, "e-a")});
    decision = run(unverified, members, cfg);
    CHECK(decision.status == EnsembleStatus::MissingVerifier);
    CHECK(decision.abstain);
    CHECK(contains(decision.reason, "verifier"));

    EnsembleConfig required = base_config(AggregationPolicy::WeightedVote);
    required.require_verifier = true;
    decision = run(unverified, members, required);
    CHECK(decision.status == EnsembleStatus::MissingVerifier);
}

// ---------------------------------------------------------------------------
// 7. Diversity-aware evidence de-duplication.
// ---------------------------------------------------------------------------

void test_diversity_aware() {
    section("diversity-aware evidence de-duplication");

    const std::vector<MemberSpec> members = {
        make_member("m-a"), make_member("m-b"), make_member("m-c")};
    const EnsembleRequest request = make_request(
        60u, {make_candidate("m-a", "dup", 0.5, "shared-evidence"),
              make_candidate("m-b", "dup", 0.5, "shared-evidence"),
              make_candidate("m-c", "unique", 0.6, "own-evidence")});
    EnsembleConfig cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.calibration_weight = 0.0;
    cfg.verifier_weight = 0.0;
    cfg.min_confidence = 0.0;

    EnsembleDecision decision = run(request, members, cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.selected_answer == "dup");

    cfg.policy = AggregationPolicy::DiversityAware;
    decision = run(request, members, cfg);
    CHECK(decision.status == EnsembleStatus::Ok);
    CHECK(decision.selected_answer == "unique");
}

// ---------------------------------------------------------------------------
// 8. Determinism and receipt tamper detection.
// ---------------------------------------------------------------------------

void test_determinism_and_tamper() {
    section("determinism / canonical receipt / tamper");

    const std::vector<NoisyItem> items = noisy_workload();
    const EnsembleRequest request = make_request(70u, items[0].candidates);
    EnsembleConfig cfg = base_config(AggregationPolicy::WeightedVote);
    cfg.min_confidence = 0.0;

    const EnsembleDecision first = run(request, noisy_members(), cfg);
    const EnsembleDecision second = run(request, noisy_members(), cfg);
    CHECK(first.status == EnsembleStatus::Ok);
    CHECK(first.decision_sha256 == second.decision_sha256);
    CHECK(canonical_receipt_json(first) == canonical_receipt_json(second));
    CHECK(verify_receipt(first));
    CHECK(is_sha256_hex(first.decision_sha256));
    CHECK(is_sha256_hex(first.input_sha256));
    CHECK(is_sha256_hex(first.config_sha256));
    CHECK(is_sha256_hex(first.members_sha256));
    CHECK(first.input_sha256 != first.config_sha256);
    CHECK(first.config_sha256 != first.members_sha256);
    CHECK(first.execution_class == execution_class());
    CHECK(contains(claim_notice(), "no quantum"));
    CHECK(contains(canonical_receipt_json(first), "\"decision_sha256\""));
    CHECK(canonical_receipt_json(first).front() == '{');
    CHECK(canonical_receipt_json(first).back() == '}');

    EnsembleDecision tampered = first;
    tampered.selected_answer += "-tampered";
    CHECK(!verify_receipt(tampered));

    tampered = first;
    tampered.agreement += 0.01;
    CHECK(!verify_receipt(tampered));

    tampered = first;
    CHECK(!tampered.groups.empty());
    tampered.groups[0].support += 1.0;
    CHECK(!verify_receipt(tampered));

    tampered = first;
    tampered.members[0].admitted = !tampered.members[0].admitted;
    CHECK(!verify_receipt(tampered));

    tampered = first;
    tampered.decision_sha256.back() = tampered.decision_sha256.back() == '0' ? '1' : '0';
    CHECK(!verify_receipt(tampered));

    tampered = first;
    tampered.decision_sha256[0] = 'z';
    CHECK(!verify_receipt(tampered));

    EnsembleConfig other_cfg = cfg;
    other_cfg.policy = AggregationPolicy::UniformVote;
    const EnsembleDecision other = run(request, noisy_members(), other_cfg);
    CHECK(other.decision_sha256 != first.decision_sha256);
    CHECK(other.query_influenced == false);
}

// ---------------------------------------------------------------------------
// 9. Validation and typed refusals carry verifiable receipts.
// ---------------------------------------------------------------------------

void test_validation() {
    section("validation / typed refusals");

    EnsembleConfig cfg;
    CHECK(validate_config(cfg) == EnsembleStatus::Ok);
    cfg.max_members = 0u;
    CHECK(validate_config(cfg) == EnsembleStatus::InvalidConfig);

    cfg = EnsembleConfig{};
    cfg.min_agreement = 1.5;
    CHECK(validate_config(cfg) == EnsembleStatus::InvalidConfig);

    cfg = EnsembleConfig{};
    cfg.confidence_weight = 0.0;
    cfg.calibration_weight = 0.0;
    cfg.verifier_weight = 0.0;
    CHECK(validate_config(cfg) == EnsembleStatus::InvalidConfig);

    const std::vector<MemberSpec> empty_members;
    CHECK(validate_members(empty_members) == EnsembleStatus::NoMembers);

    std::vector<MemberSpec> malformed = {make_member("m-a")};
    malformed[0].base_confidence = 2.0;
    CHECK(validate_members(malformed) == EnsembleStatus::MalformedMember);

    const std::vector<MemberSpec> members = {make_member("m-a")};
    EnsembleRequest request;
    request.request_id = 0u;
    CHECK(validate_request(request, members) == EnsembleStatus::InvalidArgument);

    request.request_id = 1u;
    CHECK(validate_request(request, members) == EnsembleStatus::NoCandidates);

    request.candidates = {make_candidate("m-unknown", "x", 0.5)};
    CHECK(validate_request(request, members) == EnsembleStatus::MalformedCandidate);

    request.candidates = {make_candidate("m-a", "", 0.5)};
    CHECK(validate_request(request, members) == EnsembleStatus::MalformedCandidate);

    // Refusals still carry a canonical, verifiable receipt.
    EnsembleDecision refused;
    const EnsembleStatus status =
        aggregate(make_request(80u, {make_candidate("m-a", "x", 0.5)}), empty_members,
                  base_config(AggregationPolicy::WeightedVote), refused);
    CHECK(status == EnsembleStatus::NoMembers);
    CHECK(refused.status == EnsembleStatus::NoMembers);
    CHECK(refused.reason == "NODATA:no-members");
    CHECK(verify_receipt(refused));
}

} // namespace

int main() {
    test_weighted_beats_best_single();
    test_tie_and_disagreement_abstain();
    test_corrupt_and_uncalibrated_members();
    test_rights_and_capability_constraints();
    test_budget_selection();
    test_verifier_gated();
    test_diversity_aware();
    test_determinism_and_tamper();
    test_validation();

    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
