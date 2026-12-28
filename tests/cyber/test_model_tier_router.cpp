// Clean-room C++17 unit test for cyber_llama::tier_router.
// No network, GPU, llama/ggml dependency, or model file access: every model,
// task and constraint fixture below is synthetic and clearly labeled as such.
// A green test is not a live model accuracy or production call-path claim.
//
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_model_tier_router.cpp src/cyber/model_tier_router.cpp
//       -o /tmp/opencode/r151/test_model_tier_router

#include "cyber_llama/model_tier_router.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::tier_router;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * expr, const char * file, int line,
           const std::string & msg = "") {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                     file, line, expr,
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

bool near(double a, double b, double epsilon = 1e-9) {
    return std::fabs(a - b) <= epsilon;
}

void section(const char * name) {
    std::printf("== %s\n", name);
}

// ---------------------------------------------------------------------------
// Synthetic fleet: three tiers with generous capabilities so the matched
// policy controls differ only in tier selection. Constraint tests below copy
// and restrict individual fields.
// ---------------------------------------------------------------------------

ModelCapability make_model(const std::string & id, Tier tier, uint32_t context,
                           uint64_t vram, double cost, double tps,
                           double fixed_latency, uint32_t max_hops,
                           double quality, uint32_t static_rank) {
    ModelCapability model;
    model.id = id;
    model.tier = tier;
    model.context_length = context;
    model.vram_mb = vram;
    model.cost_per_1k_tokens = cost;
    model.tokens_per_sec = tps;
    model.fixed_latency_ms = fixed_latency;
    model.max_hops = max_hops;
    model.quality_score = quality;
    model.supports_tools = true;
    model.supports_web = true;
    model.quiet_hours_safe = true;
    model.static_rank = static_rank;
    model.enabled = true;
    return model;
}

std::vector<ModelCapability> fleet() {
    return {
        make_model("tiny-local", Tier::Small, 4096u, 512u, 0.10, 120.0, 5.0, 8u, 0.45, 1u),
        make_model("mid-local", Tier::Medium, 16384u, 2048u, 0.50, 60.0, 10.0, 16u, 0.70, 0u),
        make_model("large-local", Tier::Large, 65536u, 8192u, 1.50, 25.0, 20.0, 32u, 0.90, 2u),
    };
}

// ---------------------------------------------------------------------------
// Synthetic labeled tasks (labels are fixture ground truth, not model output).
// ---------------------------------------------------------------------------

TaskFeatures easy_task() {
    TaskFeatures task;
    task.prompt_tokens = 64u;
    task.structure_complexity = 0.10;
    task.multi_hop_hops = 0u;
    task.reasoning_ambiguity = 0.05;
    task.uncertainty = 0.05;
    task.verifier_signal_present = true;
    task.verifier_confidence = 0.95;
    return task;
}

TaskFeatures medium_task() {
    TaskFeatures task;
    task.prompt_tokens = 1500u;
    task.structure_complexity = 0.50;
    task.multi_hop_hops = 2u;
    task.requires_tools = true;
    task.reasoning_ambiguity = 0.40;
    task.uncertainty = 0.30;
    task.verifier_signal_present = true;
    task.verifier_confidence = 0.60;
    return task;
}

TaskFeatures hard_task() {
    TaskFeatures task;
    task.prompt_tokens = 12000u;
    task.structure_complexity = 0.90;
    task.multi_hop_hops = 6u;
    task.requires_tools = true;
    task.requires_web = true;
    task.reasoning_ambiguity = 0.80;
    task.uncertainty = 0.70;
    task.verifier_signal_present = true;
    task.verifier_confidence = 0.30;
    return task;
}

TaskFeatures ambiguous_task() {
    TaskFeatures task;
    task.prompt_tokens = 500u;
    task.structure_complexity = 0.30;
    task.multi_hop_hops = 1u;
    task.reasoning_ambiguity = 0.90;
    task.uncertainty = 0.80;
    task.verifier_signal_present = true;
    task.verifier_confidence = 0.50;
    return task;
}

RouterConfig base_config() {
    return RouterConfig{};
}

RouteConstraints open_constraints() {
    return RouteConstraints{};
}

RouteRequest request_for(const TaskFeatures & task, uint64_t id = 1u) {
    RouteRequest request;
    request.request_id = id;
    request.task = task;
    request.constraints = open_constraints();
    return request;
}

RouteDecision route_task(const TaskFeatures & task, const std::vector<ModelCapability> & models,
                         const RouterConfig & cfg = base_config(),
                         const RouteConstraints & constraints = open_constraints(),
                         uint64_t id = 1u) {
    RouteRequest request = request_for(task, id);
    request.constraints = constraints;
    RouteDecision decision;
    route(request, models, cfg, decision);
    return decision;
}

const CandidateDecision * find_candidate(const RouteDecision & decision, const std::string & id) {
    for (const CandidateDecision & candidate : decision.candidates) {
        if (candidate.model_id == id) {
            return &candidate;
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_scope_and_hash() {
    section("scope and SHA-256");
    const std::string cls = execution_class();
    CHECK(cls == "classical-cpu-deterministic");
    CHECK(!contains(cls, "quantum"));
    const std::string notice = claim_notice();
    CHECK(contains(notice, "no quantum"));
    CHECK(contains(notice, "synthetic"));

    // FIPS 180-4 known vectors.
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("abc")) == sha256_hex("abc", 3u));
}

void test_difficulty_estimates() {
    section("difficulty estimates and tier mapping");
    const RouterConfig cfg = base_config();

    DifficultyEstimate easy;
    CHECK(estimate_difficulty(easy_task(), cfg, easy) == RouteStatus::Ok);
    CHECK(easy.score < cfg.small_threshold);
    CHECK(easy.suggested_tier == Tier::Small);
    CHECK(easy.confidence >= cfg.min_confidence);
    CHECK(easy.hop_budget == 1u);
    CHECK(!easy.contributions.empty());

    DifficultyEstimate medium;
    CHECK(estimate_difficulty(medium_task(), cfg, medium) == RouteStatus::Ok);
    CHECK(medium.score >= cfg.small_threshold);
    CHECK(medium.score < cfg.large_threshold);
    CHECK(medium.suggested_tier == Tier::Medium);
    CHECK(medium.hop_budget == 3u); // 2 hops + tools

    DifficultyEstimate hard;
    CHECK(estimate_difficulty(hard_task(), cfg, hard) == RouteStatus::Ok);
    CHECK(hard.score >= cfg.large_threshold);
    CHECK(hard.suggested_tier == Tier::Large);
    CHECK(hard.hop_budget == 9u); // 6 hops + tools + web + ambiguity

    // Contributions are normalized and sum to the score.
    double sum = 0.0;
    for (const FeatureContribution & contribution : hard.contributions) {
        CHECK(contribution.raw >= 0.0 && contribution.raw <= 1.0);
        CHECK(contribution.weight > 0.0);
        CHECK(contribution.contribution >= 0.0);
        sum += contribution.contribution;
    }
    CHECK(near(sum, hard.score));
    CHECK(hard.contributions.size() == 7u);

    // Verifier absence is typed, never silently a zero guess.
    TaskFeatures no_verifier = easy_task();
    no_verifier.verifier_signal_present = false;
    DifficultyEstimate partial;
    CHECK(estimate_difficulty(no_verifier, cfg, partial) == RouteStatus::Ok);
    CHECK(partial.missing.size() == 1u);
    CHECK(partial.missing[0] == "NODATA:missing-verifier");
    CHECK(partial.contributions.size() == 6u);

    // Hop budget clamps to the configured maximum.
    RouterConfig clamped = cfg;
    clamped.max_hop_budget = 5u;
    DifficultyEstimate clamped_estimate;
    CHECK(estimate_difficulty(hard_task(), clamped, clamped_estimate) == RouteStatus::Ok);
    CHECK(clamped_estimate.hop_budget == 5u);

    // Longer prompts and more hops monotonically raise the score.
    TaskFeatures long_task = hard_task();
    long_task.prompt_tokens = 20000u;
    DifficultyEstimate longer;
    CHECK(estimate_difficulty(long_task, cfg, longer) == RouteStatus::Ok);
    CHECK(longer.score >= hard.score);
}

void test_abstention_and_missing_evidence() {
    section("abstention: no evidence, missing verifier, ambiguity, confidence");
    RouterConfig cfg = base_config();

    DifficultyEstimate empty;
    CHECK(estimate_difficulty(TaskFeatures{}, cfg, empty) == RouteStatus::NoEvidence);
    CHECK(empty.abstain);
    CHECK(std::string(status_reason(empty.status)) == "NODATA:no-evidence");

    RouterConfig strict_verifier = cfg;
    strict_verifier.require_verifier_signal = true;
    TaskFeatures no_verifier = easy_task();
    no_verifier.verifier_signal_present = false;
    DifficultyEstimate missing;
    CHECK(estimate_difficulty(no_verifier, strict_verifier, missing) ==
          RouteStatus::MissingVerifier);
    CHECK(missing.abstain);

    DifficultyEstimate ambiguous;
    CHECK(estimate_difficulty(ambiguous_task(), cfg, ambiguous) ==
          RouteStatus::AmbiguousEvidence);
    CHECK(ambiguous.ambiguous);
    CHECK(ambiguous.abstain);
    CHECK(ambiguous.margin < cfg.ambiguity_margin);

    RouterConfig no_abstain = cfg;
    no_abstain.abstain_on_ambiguous = false;
    DifficultyEstimate permitted;
    const RouteStatus permitted_status =
            estimate_difficulty(ambiguous_task(), no_abstain, permitted);
    CHECK(permitted_status != RouteStatus::AmbiguousEvidence);

    RouterConfig high_floor = cfg;
    high_floor.min_confidence = 0.99;
    DifficultyEstimate low;
    CHECK(estimate_difficulty(easy_task(), high_floor, low) == RouteStatus::LowConfidence);
    CHECK(low.abstain);
}

void test_validation() {
    section("validation and typed RED refusals");
    std::string reason;

    RouterConfig bad = base_config();
    bad.small_threshold = 0.8;
    bad.large_threshold = 0.2;
    CHECK(validate_config(bad, &reason) == RouteStatus::InvalidConfig);
    CHECK(contains(reason, "RED:"));

    bad = base_config();
    bad.length_weight = 0.0;
    bad.structure_weight = 0.0;
    bad.hop_weight = 0.0;
    bad.tool_weight = 0.0;
    bad.ambiguity_weight = 0.0;
    bad.uncertainty_weight = 0.0;
    bad.verifier_weight = 0.0;
    CHECK(validate_config(bad, &reason) == RouteStatus::InvalidConfig);

    bad = base_config();
    bad.hop_weight = std::nan("");
    CHECK(validate_config(bad, &reason) == RouteStatus::InvalidConfig);

    TaskFeatures task = easy_task();
    task.structure_complexity = std::nan("");
    CHECK(validate_task(task, &reason) == RouteStatus::InvalidTask);

    task = easy_task();
    task.multi_hop_hops = kHardMaxHops + 1u;
    CHECK(validate_task(task, &reason) == RouteStatus::InvalidTask);

    std::vector<ModelCapability> models = fleet();
    models[0].id.clear();
    CHECK(validate_models(models, &reason) == RouteStatus::MalformedModel);

    models = fleet();
    models[1].id = models[0].id;
    CHECK(validate_models(models, &reason) == RouteStatus::DuplicateModelId);

    models = fleet();
    models[0].tokens_per_sec = 0.0;
    CHECK(validate_models(models, &reason) == RouteStatus::MalformedModel);

    models = fleet();
    models[0].quality_score = 1.5;
    CHECK(validate_models(models, &reason) == RouteStatus::MalformedModel);

    RouteRequest request = request_for(easy_task(), 0u);
    RouteDecision decision;
    CHECK(route(request, fleet(), base_config(), decision) == RouteStatus::InvalidArgument);
    CHECK(decision.reason == "RED:invalid-argument");
    CHECK(verify_receipt(decision));
}

void test_basic_routing_and_determinism() {
    section("difficulty routing and determinism");
    const std::vector<ModelCapability> models = fleet();

    const RouteDecision easy = route_task(easy_task(), models);
    CHECK(easy.status == RouteStatus::Ok);
    CHECK(easy.selected_model_id == "tiny-local");
    CHECK(easy.selected_tier == Tier::Small);
    CHECK(easy.query_influenced);
    CHECK(!easy.abstain);
    CHECK(is_sha256_hex(easy.input_sha256));
    CHECK(is_sha256_hex(easy.config_sha256));
    CHECK(is_sha256_hex(easy.models_sha256));
    CHECK(is_sha256_hex(easy.decision_sha256));
    CHECK(verify_receipt(easy));

    const RouteDecision medium = route_task(medium_task(), models);
    CHECK(medium.status == RouteStatus::Ok);
    CHECK(medium.selected_model_id == "mid-local");

    const RouteDecision hard = route_task(hard_task(), models);
    CHECK(hard.status == RouteStatus::Ok);
    CHECK(hard.selected_model_id == "large-local");

    // Same inputs -> byte-identical JSON and digest.
    const RouteDecision again = route_task(hard_task(), models);
    CHECK(again.decision_sha256 == hard.decision_sha256);
    CHECK(canonical_receipt_json(again) == canonical_receipt_json(hard));
    CHECK(canonical_receipt_json(hard).find("\"policy_name\":\"difficulty\"") !=
          std::string::npos);

    // Different inputs -> different digest.
    const RouteDecision other = route_task(hard_task(), models, base_config(),
                                           open_constraints(), 2u);
    CHECK(other.decision_sha256 != hard.decision_sha256);

    // Refusals also carry a verifiable receipt.
    const RouteDecision empty = route_task(TaskFeatures{}, models);
    CHECK(empty.status == RouteStatus::NoEvidence);
    CHECK(empty.abstain);
    CHECK(verify_receipt(empty));
}

void test_constraints() {
    section("constraint enforcement and typed infeasibility");
    const std::vector<ModelCapability> models = fleet();

    // Context: tiny is too small, so the smallest feasible tier wins.
    RouteConstraints limits = open_constraints();
    limits.required_context_tokens = 8192u;
    const RouteDecision context = route_task(easy_task(), models, base_config(), limits);
    CHECK(context.status == RouteStatus::Ok);
    CHECK(context.selected_model_id == "mid-local");
    const CandidateDecision * tiny = find_candidate(context, "tiny-local");
    CHECK(tiny != nullptr && !tiny->feasible);
    CHECK(tiny != nullptr && tiny->reject_status == RouteStatus::ContextInfeasible);

    // No model fits the context: typed NODATA, not a silent downgrade.
    limits.required_context_tokens = 100000u;
    const RouteDecision no_context = route_task(easy_task(), models, base_config(), limits);
    CHECK(no_context.status == RouteStatus::ContextInfeasible);
    CHECK(no_context.reason == "NODATA:context-infeasible");
    CHECK(no_context.selected_model_id.empty());

    // VRAM: only tiny fits, but a hard task needs Large -> TierUnavailable.
    limits = open_constraints();
    limits.vram_budget_mb = 1024u;
    const RouteDecision squeezed = route_task(hard_task(), models, base_config(), limits);
    CHECK(squeezed.status == RouteStatus::TierUnavailable);
    CHECK(squeezed.reason == "NODATA:no-model-meets-tier");
    const RouteDecision easy_squeezed = route_task(easy_task(), models, base_config(), limits);
    CHECK(easy_squeezed.status == RouteStatus::Ok);
    CHECK(easy_squeezed.selected_model_id == "tiny-local");

    // No model fits VRAM at all.
    limits.vram_budget_mb = 1u;
    const RouteDecision no_vram = route_task(easy_task(), models, base_config(), limits);
    CHECK(no_vram.status == RouteStatus::VramInfeasible);

    // Quiet hours: large is not quiet-safe; a medium task still routes to mid.
    limits = open_constraints();
    limits.quiet_hours_active = true;
    std::vector<ModelCapability> quiet = fleet();
    quiet[2].quiet_hours_safe = false;
    const RouteDecision quiet_route = route_task(medium_task(), quiet, base_config(), limits);
    CHECK(quiet_route.status == RouteStatus::Ok);
    CHECK(quiet_route.selected_model_id == "mid-local");
    const CandidateDecision * large = find_candidate(quiet_route, "large-local");
    CHECK(large != nullptr && large->reject_status == RouteStatus::QuietHoursInfeasible);

    // Web capability: a model without web support is rejected for a web task.
    std::vector<ModelCapability> no_web = fleet();
    no_web[0].supports_web = false;
    TaskFeatures web_task = easy_task();
    web_task.requires_web = true;
    const RouteDecision web = route_task(web_task, no_web);
    CHECK(web.status == RouteStatus::Ok);
    CHECK(web.selected_model_id == "mid-local");
    const CandidateDecision * no_web_tiny = find_candidate(web, "tiny-local");
    CHECK(no_web_tiny != nullptr && no_web_tiny->reject_status == RouteStatus::CapabilityInfeasible);

    // Hop window: tiny only supports 2 hops.
    std::vector<ModelCapability> short_hops = fleet();
    short_hops[0].max_hops = 2u;
    const RouteDecision hops = route_task(hard_task(), short_hops);
    CHECK(hops.status == RouteStatus::Ok);
    const CandidateDecision * hop_tiny = find_candidate(hops, "tiny-local");
    CHECK(hop_tiny != nullptr && hop_tiny->reject_status == RouteStatus::CapabilityInfeasible);

    // Minimum quality: only large meets 0.8.
    limits = open_constraints();
    limits.min_quality = 0.8;
    const RouteDecision quality = route_task(easy_task(), models, base_config(), limits);
    CHECK(quality.status == RouteStatus::Ok);
    CHECK(quality.selected_model_id == "large-local");

    // Latency: 1000 prompt tokens make large too slow for a 20000 ms budget.
    TaskFeatures thousand = easy_task();
    thousand.prompt_tokens = 1000u;
    limits = open_constraints();
    limits.latency_budget_ms = 20000.0;
    const RouteDecision latency = route_task(thousand, models, base_config(), limits);
    CHECK(latency.status == RouteStatus::Ok);
    CHECK(latency.selected_model_id == "tiny-local");
    const CandidateDecision * slow = find_candidate(latency, "large-local");
    CHECK(slow != nullptr && slow->reject_status == RouteStatus::LatencyInfeasible);

    // Cost: 1000 tokens cost 1.5 units on large, over a 1.0 budget.
    limits = open_constraints();
    limits.cost_budget_units = 1.0;
    const RouteDecision cost = route_task(thousand, models, base_config(), limits);
    CHECK(cost.status == RouteStatus::Ok);
    CHECK(cost.selected_model_id == "tiny-local");
    const CandidateDecision * pricey = find_candidate(cost, "large-local");
    CHECK(pricey != nullptr && pricey->reject_status == RouteStatus::CostInfeasible);

    // Disabled models are never selected.
    std::vector<ModelCapability> disabled = fleet();
    disabled[0].enabled = false;
    disabled[1].enabled = false;
    const RouteDecision only_large = route_task(easy_task(), disabled);
    CHECK(only_large.status == RouteStatus::Ok);
    CHECK(only_large.selected_model_id == "large-local");

    std::vector<ModelCapability> all_disabled = fleet();
    for (ModelCapability & model : all_disabled) {
        model.enabled = false;
    }
    const RouteDecision none = route_task(easy_task(), all_disabled);
    CHECK(none.status == RouteStatus::NoModels);
}

void test_matched_controls() {
    section("matched FixedSmall / FixedLarge / StaticTier controls");
    const std::vector<ModelCapability> models = fleet();

    // Synthetic labeled workload: the label is fixture ground truth.
    struct Labeled {
        TaskFeatures task;
        Tier expected;
    };
    TaskFeatures easy_two = easy_task();
    easy_two.prompt_tokens = 96u;
    TaskFeatures medium_two = medium_task();
    medium_two.prompt_tokens = 1400u;
    TaskFeatures hard_two = hard_task();
    hard_two.prompt_tokens = 11000u;
    const std::vector<Labeled> workload = {
        {easy_task(), Tier::Small},
        {easy_two, Tier::Small},
        {medium_task(), Tier::Medium},
        {medium_two, Tier::Medium},
        {hard_task(), Tier::Large},
        {hard_two, Tier::Large},
    };

    const RoutePolicy policies[] = {
        RoutePolicy::Difficulty,
        RoutePolicy::FixedSmall,
        RoutePolicy::FixedLarge,
        RoutePolicy::StaticTier,
    };
    int correct[4] = {0, 0, 0, 0};
    for (size_t p = 0u; p < 4u; ++p) {
        RouterConfig cfg = base_config();
        cfg.policy = policies[p];
        for (size_t i = 0u; i < workload.size(); ++i) {
            const RouteDecision decision =
                    route_task(workload[i].task, models, cfg, open_constraints(),
                               static_cast<uint64_t>(i + 1u));
            CHECK_MSG(decision.status == RouteStatus::Ok,
                      std::string("policy=") + policy_name(policies[p]) +
                      " task=" + std::to_string(i));
            CHECK(decision.query_influenced == (policies[p] == RoutePolicy::Difficulty));
            if (decision.status == RouteStatus::Ok &&
                decision.selected_tier == workload[i].expected) {
                ++correct[p];
            }
        }
    }

    const int total = static_cast<int>(workload.size());
    CHECK(correct[0] == total);                 // difficulty policy: all six
    CHECK(correct[1] == 2);                    // fixed-small: easy only
    CHECK(correct[2] == 2);                    // fixed-large: hard only
    CHECK(correct[3] == 2);                    // static-tier: medium only
    CHECK(correct[0] >= correct[1]);
    CHECK(correct[0] >= correct[2]);
    CHECK(correct[0] >= correct[3]);

    // Budget/latency classes only break ties inside a tier; they never
    // override the difficulty floor.
    RouterConfig interactive = base_config();
    interactive.policy = RoutePolicy::Difficulty;
    TaskFeatures busy = medium_task();
    busy.latency = LatencyClass::Interactive;
    busy.budget = BudgetClass::Tight;
    const RouteDecision interactive_route =
            route_task(busy, models, interactive, open_constraints());
    CHECK(interactive_route.status == RouteStatus::Ok);
    CHECK(interactive_route.selected_model_id == "mid-local");
}

void test_tamper() {
    section("receipt determinism and tamper detection");
    const RouteDecision good = route_task(medium_task(), fleet());
    CHECK(good.status == RouteStatus::Ok);
    CHECK(verify_receipt(good));

    RouteDecision tampered = good;
    tampered.selected_model_id = "forged-local";
    CHECK(!verify_receipt(tampered));

    tampered = good;
    tampered.difficulty.score += 0.01;
    CHECK(!verify_receipt(tampered));

    tampered = good;
    tampered.hop_budget += 1u;
    CHECK(!verify_receipt(tampered));

    tampered = good;
    if (!tampered.candidates.empty()) {
        tampered.candidates[0].reject_reason = "NODATA:forged";
    }
    CHECK(!verify_receipt(tampered));

    tampered = good;
    tampered.decision_sha256[0] =
            tampered.decision_sha256[0] == 'a' ? 'b' : 'a';
    CHECK(!verify_receipt(tampered));

    tampered = good;
    tampered.decision_sha256 = "XYZ";
    CHECK(!verify_receipt(tampered));

    // The canonical JSON embeds the digest and the typed status/reason.
    const std::string json = canonical_receipt_json(good);
    CHECK(contains(json, "\"decision_sha256\":\"" + good.decision_sha256 + "\""));
    CHECK(contains(json, "\"status\":0"));
    CHECK(contains(json, "\"reason\":\"OK\""));
}

} // namespace

int main() {
    test_scope_and_hash();
    test_difficulty_estimates();
    test_abstention_and_missing_evidence();
    test_validation();
    test_basic_routing_and_determinism();
    test_constraints();
    test_matched_controls();
    test_tamper();

    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
