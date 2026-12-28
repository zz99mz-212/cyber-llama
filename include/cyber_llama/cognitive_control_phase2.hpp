#pragma once

// -----------------------------------------------------------------------------
// cyber-llama Phase-2 deterministic cognitive control plane (P2-C1).
//
// CLEAN-ROOM, CLASSICAL CPU, DETERMINISTIC C++17 CONTROL LOGIC. No quantum
// algorithm/speedup claim, no wall clock, no randomness source, no llama/ggml
// dependency. Fixtures supplied by tests/drivers are SYNTHETIC prototypes, not
// live-model accuracy claims and not a production server call path.
//
// Phase-2 additions over N4 cognitive_control_plane:
//   * feature-conditioned expected-utility mechanism selection from dev-
//     calibrated per-context statistics (P(answer), P(correct|answer),
//     P(abstain), P(correct abstain), mean cost) with explicit abstain option
//     and configurable abstain cost;
//   * calibrated logistic verification gate over observable signals
//     (producer confidence, cheap prefilter score, independent judge score,
//     optional deep cross-check score, disagreement, mechanism/attempt):
//       - pre-accept fast path when cheap verifier is confident;
//       - pre-reject fast path that skips the expensive judge;
//       - judge escalation in the uncertain band;
//       - optional deep verifier when pre/judge disagree;
//     all acceptance thresholds/config come from held-out DEV calibration;
//   * fail-closed independence gate: verifier owner must differ from producer
//     and reported independence rank must meet the configured minimum; a
//     tampered/mismatched/out-of-range verifier result never accepts;
//   * stronger N4-mirror controls: family-routed static, family-blind static,
//     always-pass (route/family), self-graded, random-seeded, plain single
//     pass, best-safe loop, budget-matched no-tool/no-verifier, and the N4-style
//     confidence-skip cascade ablation;
//   * canonical result receipts + SHA-256 with recomputation/tamper check.
// -----------------------------------------------------------------------------

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cognitive_control_phase2 {

inline constexpr uint32_t kSchemaVersion = 2u;
inline constexpr uint32_t kMechanismCount = 5u;
inline constexpr uint32_t kGateFeatureCount = 10u;

const char * execution_class() noexcept;
const char * scope_note() noexcept;
std::string sha256_hex(const std::string & bytes);

enum class Mechanism : int32_t {
    Direct = 0,
    AcquireEvidence = 1,
    SymbolicDeduce = 2,
    Consensus = 3,
    Refine = 4,
};

const char * mechanism_name(Mechanism m) noexcept;
bool mechanism_valid(Mechanism m) noexcept;

enum class OutcomeKind : uint8_t {
    Answer = 0,
    Abstain = 1,
    NoData = 2,
    Red = 3,
};

const char * outcome_kind_name(OutcomeKind k) noexcept;
bool outcome_kind_valid(OutcomeKind k) noexcept;

enum class Policy : int32_t {
    UtilityVerified = 0,       // candidate: feature-utility selection + calibrated adaptive gate + abstain
    StaticFamilyTuned = 1,     // control: dev-tuned family order + same calibrated gate
    StaticOrderTuned = 2,      // control: dev-tuned single order + same calibrated gate
    AlwaysPassRoute = 3,       // control/ablation: same utility selection, first answer accepted unverified
    AlwaysPassFamily = 4,      // control: dev-tuned family order, first answer accepted unverified
    SelfGraded = 5,            // control: utility selection + producer self-grade gate
    RandomSeeded = 6,          // control: seeded random order + same calibrated gate
    PlainSinglePass = 7,       // control: Direct once, unverified
    BestSafeLoop = 8,          // control: bounded Refine loop, unverified
    BudgetMatchedNoTool = 9,   // control: no-tool cycle spending budget, unverified
    ConfidenceSkipCascade = 10 // ablation: family order + N4-style confidence skip + pre/judge cascade
};

const char * policy_name(Policy p) noexcept;
bool policy_valid(Policy p) noexcept;

// -----------------------------------------------------------------------------
// Calibrated components
// -----------------------------------------------------------------------------

// Per-context, per-mechanism statistics estimated from held-out DEV traces.
struct MechanismStats {
    double answer_prob = 0.8;
    double answer_correct_prob = 0.5;
    double abstain_prob = 0.0;
    double abstain_correct_prob = 0.0;
    double mean_cost = 1.0;
    double mean_tool_calls = 0.0;
    double gate_catch_prob = 0.5; // assumed fraction of wrong answers rejected by gate (selection only)
};

struct CalibrationEntry {
    std::array<MechanismStats, kMechanismCount> mech{};
    double gold_abstain_prob = 0.0;
};

struct MechanismCalibration {
    // Keys supplied by the caller: "<family>|<feature_signature>" (context),
    // "<family>" (family fallback), and "global". Missing keys fall back in
    // that order to global.
    std::map<std::string, CalibrationEntry> entries;
    CalibrationEntry global{};
};

// Logistic probability model over kGateFeatureCount bounded features.
struct LogisticModel {
    std::array<double, kGateFeatureCount> weights{};
    double bias = 0.0;
};

using GateFeatures = std::array<double, kGateFeatureCount>;

// Feature order: [confidence, pre_score, pre_valid, judge_score, judge_valid,
// deep_score, deep_valid, disagreement, mechanism_norm, attempt_norm].
// Invalid/unavailable scores are encoded as 0 with corresponding valid=0.
// For the pre-only model, pass judge/deep as 0 with valid=0.
GateFeatures gate_features(Mechanism m, uint32_t attempt, double confidence,
                           double pre_score, bool pre_valid,
                           double judge_score, bool judge_valid,
                           double deep_score, bool deep_valid);
double sigmoid(double x);
bool logistic_model_valid(const LogisticModel & m) noexcept;
bool predict_correct(const LogisticModel & m, const GateFeatures & f,
                     double & out_probability) noexcept;

// Dev-tuned selection utility parameters (controller-internal objective):
// EU = E[accuracy] - lambda_cost*cost - false_pass_penalty*E[accepted wrong]
//      - abstain_cost*E[final abstain].
struct SelectionParams {
    double lambda_cost = 0.10;
    double false_pass_penalty = 0.25;
    double abstain_cost = 0.02;
    bool allow_early_abstain = true;
};

struct GateConfig {
    LogisticModel pre_model;
    LogisticModel full_model;
    LogisticModel deep_model;
    double pre_accept_prob = 0.90; // cheap verifier confident => accept w/o judge
    double pre_reject_prob = 0.20; // cheap verifier clearly bad => reject w/o judge
    double accept_prob = 0.65;     // accept after independent judge/deep
    double deep_disagreement_margin = 0.35;
    bool use_deep_on_disagreement = false;
    uint8_t min_independence_rank = 2u; // 1 SharedPipeline, 2 Independent
    // N4-style ablation thresholds per mechanism; only used by
    // ConfidenceSkipCascade.
    std::map<Mechanism, double> confidence_skip_thresholds;
    double cascade_prefilter_threshold = 0.50;
    double cascade_judge_threshold = 0.50;
    double self_grade_threshold = 0.55;
};

// Static controls may consult only a dev-calibrated context abstain prior:
// values > 1.0 disable the rule; otherwise StaticFamilyTuned/AlwaysPassFamily/
// ConfidenceSkipCascade abstain immediately without invoking a mechanism when
// the context gold_abstain_prob is at or above the threshold.
struct StaticAbstainPrior {
    double threshold = 2.0; // >1.0 disabled
};

struct Budget {
    double max_cost_units = 6.0;
    uint64_t max_bytes = 4096;
    uint32_t max_tool_calls = 2;
    uint32_t max_verifier_calls = 8;
    uint32_t max_mechanism_calls = 8;
    uint32_t max_loop_rounds = 3;
};

struct Config {
    Policy policy = Policy::UtilityVerified;
    Budget budget;
    uint64_t seed = 0x7032635f70686173ULL;
    std::vector<Mechanism> static_order;
    std::map<std::string, std::vector<Mechanism>> family_orders;
    std::vector<Mechanism> random_pool;
    std::vector<Mechanism> no_tool_order;
    MechanismCalibration calibration;
    SelectionParams selection;
    GateConfig gate;
    double static_abstain_prob_threshold = 2.0; // >1 disables static prior rule
    std::string producer_id = "phase2.producer";
    std::string policy_version = "cognitive-control-phase2-v1";
};

Config default_config();
bool validate_config(const Config & c, std::string * why = nullptr) noexcept;
std::string config_digest(const Config & c);

// -----------------------------------------------------------------------------
// Caller callbacks
// -----------------------------------------------------------------------------

struct TaskRequest {
    std::string task_id;
    std::string family;
    std::string feature_key; // observable feature signature for calibration lookup
    uint32_t difficulty = 0;
    std::string question;
};

struct MechanismRequest {
    TaskRequest task;
    Mechanism mechanism = Mechanism::Direct;
    uint32_t attempt = 0;
    uint32_t call_index = 0;
    double remaining_cost_units = 0.0;
    uint64_t remaining_bytes = 0;
    uint32_t remaining_tool_calls = 0;
};

struct MechanismOutput {
    OutcomeKind kind = OutcomeKind::NoData;
    std::string status_token = "NODATA:not-run";
    std::string answer;
    double confidence = 0.0; // finite [0,1]
    double cost_units = 0.0; // finite >=0
    uint64_t bytes = 0;
    uint32_t tool_calls = 0;
    bool tool_used = false;
};

using MechanismFn = bool (*)(void * user, const MechanismRequest & in,
                             MechanismOutput & out);

struct VerifyRequest {
    TaskRequest task;
    Mechanism mechanism = Mechanism::Direct;
    uint32_t attempt = 0;
    std::string answer;
    std::string producer_id;
    std::string verifier_id;
    double remaining_cost_units = 0.0;
    uint64_t remaining_bytes = 0;
};

struct VerifyResult {
    bool ok = true;
    std::string verifier_id;
    std::string owner_id;
    uint8_t independence_rank = 0; // 0 Correlated..3 ExternalOracle
    double score = 0.0;            // finite [0,1]
    double cost_units = 0.0;       // finite >=0
    uint64_t bytes = 0;
    bool abstain = false;
    std::string status_token = "OK";
};

using VerifyFn = bool (*)(void * user, const VerifyRequest & in,
                          VerifyResult & out);

struct SelfGradeResult {
    bool ok = true;
    double score = 0.0;
    double cost_units = 0.0;
    uint64_t bytes = 0;
    std::string status_token = "OK";
};

using SelfGradeFn = bool (*)(void * user, const VerifyRequest & in,
                             SelfGradeResult & out);

struct Callbacks {
    MechanismFn mechanism = nullptr;
    VerifyFn verify = nullptr;
    SelfGradeFn self_grade = nullptr;
    void * user = nullptr;
};

// -----------------------------------------------------------------------------
// Result + receipt
// -----------------------------------------------------------------------------

struct GateCall {
    std::string verifier_id;
    std::string status_token = "not-run";
    bool invoked = false;
    bool independent = false;
    uint8_t independence_rank = 0;
    double score = 0.0;
    double cost_units = 0.0;
    uint64_t bytes = 0;
};

struct Step {
    uint32_t index = 0;
    Mechanism mechanism = Mechanism::Direct;
    uint32_t attempt = 0;
    bool invoked = false;
    OutcomeKind outcome = OutcomeKind::NoData;
    std::string status_token;
    std::string answer;
    double confidence = 0.0;
    double cost_units = 0.0;
    uint64_t bytes = 0;
    uint32_t tool_calls = 0;
    bool gate_called = false;
    bool accepted = false;
    bool abstained = false;
    double p_correct = 0.0;
    std::string decision; // accept|accept-fast|accept-deep|reject|reject-fast|abstain|...
    std::vector<GateCall> gate_calls;
};

struct Result {
    uint32_t schema_version = kSchemaVersion;
    Policy policy = Policy::UtilityVerified;
    std::string policy_name;
    std::string task_id;
    std::string family;
    bool accepted = false;
    bool abstained = true;
    std::string answer;
    std::string status_token = "NODATA:not-run";
    std::string reason = "NODATA:not-run";
    double total_cost_units = 0.0;
    uint64_t total_bytes = 0;
    uint32_t mechanism_calls = 0;
    uint32_t tool_calls = 0;
    uint32_t verifier_calls = 0;
    uint32_t loop_rounds = 0;
    bool budget_exhausted = false;
    std::vector<Step> steps;
    std::string config_digest;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

Result run_controller(const TaskRequest & request, const Config & config,
                      const Callbacks & callbacks);
// Equivalent to run_controller but reuses a caller-supplied config digest
// computed with config_digest(config) for batch evaluation (driver/tuning).
// The digest must be exactly config_digest(config); results bind it verbatim.
Result run_controller_with_config_digest(const TaskRequest & request,
                                         const Config & config,
                                         const std::string & config_digest,
                                         const Callbacks & callbacks);
std::string canonical_result_json(const Result & result);
bool verify_result_receipt(const Result & result, std::string * why = nullptr);

} // namespace cognitive_control_phase2
} // namespace cyber_llama
