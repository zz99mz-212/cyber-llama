#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic model-tier / difficulty router prototype (R151).
//
// CLASSICAL ONLY: no quantum algorithm, no quantum speedup claim, no random
// sampling, no wall-clock dependence, no llama/ggml/GPU dependency. This is a
// pure C++17 standard-library policy prototype for dynamic local-model fleets.
// All test fixtures are synthetic; a green unit test is not a live model
// accuracy, throughput or production call-path claim.
//
// What it does:
//   * accepts a task query descriptor (prompt length, structure, multi-hop
//     hops, tool/web requirement, reasoning ambiguity, verifier/uncertainty
//     signals, budget and latency class);
//   * validates configuration, task features and model descriptors fail-closed
//     with typed "NODATA:<reason>" / "RED:<reason>" statuses on empty,
//     malformed, non-finite, out-of-range and duplicate inputs;
//   * computes a deterministic weighted complexity score in [0, 1] with
//     per-feature contributions, maps it to a Small/Medium/Large tier, and
//     recommends a hop budget;
//   * estimates a deterministic confidence from the threshold margin, the
//     amount of evidence, ambiguity/uncertainty and the verifier signal, and
//     abstains with a typed refusal when the evidence is empty, ambiguous or
//     below the calibrated confidence floor;
//   * checks model constraints (context length, VRAM, quiet hours, latency,
//     cost, tool/web/hop capability, minimum quality) and routes to the
//     smallest adequate feasible local model;
//   * provides matched deterministic FixedSmall, FixedLarge and StaticTier
//     controls over the same models, constraints and receipt machinery;
//   * binds every decision (success or typed refusal) to a canonical
//     SHA-256 receipt digest that can be independently verified / tamper
//     checked.
//
// No global state, no threads, no I/O, no ABI/export changes. Callers own the
// router inputs and decide whether to actually load or run the selected model.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace tier_router {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxModels = 256u;
inline constexpr uint32_t kHardMaxHops = 64u;
inline constexpr uint32_t kHardMaxPromptTokens = 1u << 24;
inline constexpr uint32_t kHardMaxContextTokens = 1u << 28;
inline constexpr size_t kHardMaxModelIdLength = 128u;
inline constexpr double kHardMaxWeight = 16.0;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Human/audit label with the explicit classical / no-quantum scope statement.
const char * claim_notice() noexcept;

// Self-contained SHA-256 (FIPS 180-4), lowercase hex.
std::string sha256_hex(const std::string & data);
std::string sha256_hex(const void * data, size_t len);

enum class RouteStatus : int32_t {
    Ok = 0,
    InvalidArgument = -1,
    InvalidConfig = -2,
    InvalidTask = -3,
    NoModels = -4,
    MalformedModel = -5,
    DuplicateModelId = -6,
    NoEvidence = -7,
    MissingVerifier = -8,
    AmbiguousEvidence = -9,
    LowConfidence = -10,
    TierUnavailable = -11,
    ContextInfeasible = -12,
    CapabilityInfeasible = -13,
    VramInfeasible = -14,
    QuietHoursInfeasible = -15,
    LatencyInfeasible = -16,
    CostInfeasible = -17,
    TamperDetected = -18,
};

// Stable human-readable reason: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_reason(RouteStatus status) noexcept;

// Model size class. Ordered: Small < Medium < Large.
enum class Tier : uint8_t {
    Small = 0,
    Medium = 1,
    Large = 2,
};

const char * tier_name(Tier tier) noexcept;

// Difficulty routing policy plus three matched query-blind controls.
enum class RoutePolicy : uint8_t {
    Difficulty = 0, // difficulty-aware smallest-adequate routing
    FixedSmall = 1, // always the smallest feasible tier
    FixedLarge = 2, // always the largest feasible tier
    StaticTier = 3, // fixed model order by ModelCapability::static_rank
};

const char * policy_name(RoutePolicy policy) noexcept;

// Budget/latency class of the request. Used only for deterministic
// tie-breaking among feasible models of the same tier; it never overrides a
// constraint or the difficulty tier floor.
enum class BudgetClass : uint8_t {
    Tight = 0,
    Normal = 1,
    Ample = 2,
};

enum class LatencyClass : uint8_t {
    Interactive = 0,
    Batch = 1,
};

const char * budget_class_name(BudgetClass budget) noexcept;
const char * latency_class_name(LatencyClass latency) noexcept;

// ---------------------------------------------------------------------------
// Task query descriptor (all fields are supplied by the caller)
// ---------------------------------------------------------------------------

// Doubles in [0, 1] are intensities. "structure_complexity" is high for deeply
// nested / multi-part prompts, "reasoning_ambiguity" for underspecified
// requests, "uncertainty" for low-confidence evidence and
// "verifier_confidence" for a strong external verifier signal.
struct TaskFeatures {
    uint32_t prompt_tokens = 0;          // [0, 1<<24]
    double structure_complexity = 0.0;   // [0, 1]
    uint32_t multi_hop_hops = 0;         // [0, 64]
    bool requires_tools = false;
    bool requires_web = false;
    double reasoning_ambiguity = 0.0;    // [0, 1]
    double uncertainty = 0.0;            // [0, 1]
    bool verifier_signal_present = false;
    double verifier_confidence = 0.0;    // [0, 1], used only when present
    BudgetClass budget = BudgetClass::Normal;
    LatencyClass latency = LatencyClass::Batch;
};

// Resource and capability envelope for one request. A zero limit means
// "not constrained" (documented sentinel, never a silent pass for a positive
// limit). required_context_tokens is always enforced when non-zero.
struct RouteConstraints {
    uint32_t required_context_tokens = 0;
    uint64_t vram_budget_mb = 0;          // 0 = unconstrained
    bool quiet_hours_active = false;
    double latency_budget_ms = 0.0;       // 0 = unconstrained
    double cost_budget_units = 0.0;       // 0 = unconstrained
    double min_quality = 0.0;             // [0, 1], 0 = unconstrained
};

// ---------------------------------------------------------------------------
// Model capability descriptor
// ---------------------------------------------------------------------------

struct ModelCapability {
    std::string id;                 // non-empty, unique, <= 128 bytes
    Tier tier = Tier::Small;
    uint32_t context_length = 0;     // > 0 tokens
    uint64_t vram_mb = 0;            // > 0 resident footprint
    double cost_per_1k_tokens = 0.0; // finite, >= 0
    double tokens_per_sec = 0.0;     // finite, > 0
    double fixed_latency_ms = 0.0;   // finite, >= 0, per-request overhead
    uint32_t max_hops = 0;           // >= 0 native multi-hop window
    double quality_score = 0.0;      // [0, 1] capability descriptor
    bool supports_tools = false;
    bool supports_web = false;
    bool quiet_hours_safe = false;   // allowed to run during quiet hours
    uint32_t static_rank = 0;        // lower first for the StaticTier control
    bool enabled = true;
};

// ---------------------------------------------------------------------------
// Router configuration
// ---------------------------------------------------------------------------

struct RouterConfig {
    RoutePolicy policy = RoutePolicy::Difficulty;

    // Tier thresholds: score < small_threshold -> Small,
    // < large_threshold -> Medium, else Large.
    double small_threshold = 0.35;
    double large_threshold = 0.70;

    // Bounded feature weights. Every weight must be in [0, 16]; the active
    // weights must sum to > 0. Controls ignore them but they are still
    // validated so one malformed config cannot silently pass.
    double length_weight = 1.0;
    double structure_weight = 1.0;
    double hop_weight = 1.0;
    double tool_weight = 1.0;
    double ambiguity_weight = 1.0;
    double uncertainty_weight = 1.0;
    double verifier_weight = 1.0;

    // Calibration / abstention.
    double min_confidence = 0.5;      // [0, 1]
    double ambiguity_margin = 0.30;    // [0, 0.5], normalized margin band
    bool abstain_on_ambiguous = true;
    bool require_verifier_signal = false;

    // Recommended hop budget clamp and increment.
    uint32_t max_hop_budget = 16;      // [1, 64]
};

RouteStatus validate_config(const RouterConfig & cfg, std::string * reason = nullptr) noexcept;

RouteStatus validate_task(const TaskFeatures & task, std::string * reason = nullptr) noexcept;

RouteStatus validate_constraints(const RouteConstraints & constraints,
                                 std::string * reason = nullptr) noexcept;

RouteStatus validate_models(const std::vector<ModelCapability> & models,
                            std::string * reason = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Difficulty estimate
// ---------------------------------------------------------------------------

struct FeatureContribution {
    std::string name;      // "length", "structure", "hops", "tools",
                           // "ambiguity", "uncertainty", "verifier"
    double raw = 0.0;      // normalized term in [0, 1]
    double weight = 0.0;   // configured weight
    double contribution = 0.0; // weight * raw / active_weight_sum
};

struct DifficultyEstimate {
    RouteStatus status = RouteStatus::Ok;
    std::string reason = "OK";

    double score = 0.0;              // [0, 1] weighted complexity
    Tier suggested_tier = Tier::Small;
    uint32_t hop_budget = 1;         // recommended max hops for this task
    double confidence = 0.0;        // [0, 1] calibrated confidence
    double margin = 0.0;            // [0, 1] normalized threshold margin
    bool ambiguous = false;
    bool abstain = false;
    uint32_t evidence_count = 0;

    std::vector<FeatureContribution> contributions;
    std::vector<std::string> missing; // typed reasons, e.g. "NODATA:missing-verifier"
};

// Deterministic estimate. Refuses with NoEvidence / MissingVerifier /
// AmbiguousEvidence / LowConfidence where the configured policy requires it;
// the numeric fields are still populated on refusal for observability.
RouteStatus estimate_difficulty(const TaskFeatures & task,
                                const RouterConfig & cfg,
                                DifficultyEstimate & out);

// ---------------------------------------------------------------------------
// Route request / decision receipt
// ---------------------------------------------------------------------------

struct RouteRequest {
    uint64_t request_id = 1; // non-zero, echoed into the receipt
    TaskFeatures task;
    RouteConstraints constraints;
};

struct CandidateDecision {
    std::string model_id;
    Tier tier = Tier::Small;
    bool feasible = false;
    RouteStatus reject_status = RouteStatus::Ok;
    std::string reject_reason = "OK";
    uint32_t rank = 0;     // 1-based policy rank among feasible models, 0 if none
    bool selected = false;
};

struct RouteDecision {
    uint32_t receipt_version = kReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    RouteStatus status = RouteStatus::Ok;
    std::string reason = "OK";

    RoutePolicy policy = RoutePolicy::Difficulty;
    uint64_t request_id = 0;
    bool query_influenced = false; // false for every control policy
    bool abstain = false;

    std::string selected_model_id;
    Tier selected_tier = Tier::Small;
    uint32_t hop_budget = 0;

    DifficultyEstimate difficulty;

    std::vector<CandidateDecision> candidates;

    // Canonical SHA-256 digests (lowercase hex).
    std::string input_sha256;
    std::string config_sha256;
    std::string models_sha256;
    std::string decision_sha256;
};

// Validates the request, estimates difficulty, enforces constraints, selects a
// model according to cfg.policy and fills a receipt. Returns out.status.
// Soft difficulty abstention (ambiguous evidence / low confidence) applies
// only to the Difficulty policy: the matched controls ignore it for selection
// but still carry the estimate in the receipt. Hard refusals (invalid input,
// no evidence, missing required verifier) apply to every policy.
RouteStatus route(const RouteRequest & request,
                  const std::vector<ModelCapability> & models,
                  const RouterConfig & cfg,
                  RouteDecision & out);

// Recomputes the canonical decision digest and compares it with the stored one.
// Returns false on any field mutation (tamper) or a malformed digest.
bool verify_receipt(const RouteDecision & decision);

// Canonical JSON with fixed key order, integer micro-units for doubles and
// escaped strings. Includes decision_sha256 (verify_receipt covers the body).
std::string canonical_receipt_json(const RouteDecision & decision);

} // namespace tier_router
} // namespace cyber_llama
