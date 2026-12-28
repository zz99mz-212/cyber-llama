#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic cognitive control plane (N4 / Plan 32/33 prototype).
//
// CLEAN-ROOM, CLASSICAL CPU, DETERMINISTIC C++17 CONTROL LOGIC. There is no
// quantum algorithm, no quantum speedup claim, no wall clock, no randomness,
// no network/filesystem access and no llama/ggml dependency. Every fixture
// supplied by the companion driver/tests is SYNTHETIC: a green unit test or a
// deterministic fixture run is NOT a live-model accuracy claim and is NOT a
// production call path.
//
// Purpose (the missing layer):
//   Existing cyber-llama prototypes implement individual mechanisms: a
//   verifier cascade (verifier_cascade), symbolic deduction (reason_core),
//   robust consensus (self_consistency), bounded self-critique
//   (refinement_loop), calibrated halting (adaptive_halt) and a fixed-stage
//   pipeline (full_reasoning_pipeline). None chooses, per request and under
//   one shared compute/byte/tool/verifier budget, WHICH mechanism to invoke,
//   whether to escalate after an independent verifier rejects or abstains,
//   and when to withhold the answer. This module is that controller.
//
// Controller policies (same mechanism/verifier callbacks, same budget):
//   AdaptiveVerifierGated   candidate: per-family ordered budgeted selection,
//                           each answer gated by the independent verifier
//                           cascade (producer != judge, CP-calibrated), with
//                           optional calibrated adaptive_halt risk gate; on
//                           rejection/abstention it escalates to the next
//                           mechanism while budget remains; explicit mechanism
//                           abstention (conflict / missing evidence) stops.
//   PlainSinglePass         matched control: one direct answer, accepted.
//   BestSafeLoop            matched control: repeated refinement loop under
//                           the same budget, best-confidence answer accepted
//                           without an independent judge.
//   StaticPolicy            matched control: one fixed family-blind mechanism
//                           order with the same verifier gate + budget.
//   RandomSeeded            matched control: same mechanisms/verifier/budget,
//                           deterministic seeded random order per task.
//   AlwaysPass              matched control: same adaptive order, no verifier
//                           gate; first answer accepted.
//   SelfGradedVerifier      matched control: same adaptive order/loop, but a
//                           producer-side self-grade callback (no independent
//                           judge gate) decides acceptance.
//   BudgetMatchedNoToolNoVerifier
//                           matched compute/byte control: cycles only no-tool
//                           mechanisms (Direct/Consensus/Refine) to spend the
//                           same budget, picks best confidence, accepts with
//                           no verifier and no tool use.
//
// Fail-closed rules:
//   * missing callback -> typed NODATA, never a fabricated pass;
//   * callback output with non-finite/out-of-range confidence or cost, or a
//     declared cost/byte/tool use exceeding the remaining budget, is refused
//     (never accepted); the result is a typed abstention;
//   * verifier cascade must return Status::Ok with a sealed receipt; RED,
//     ABSTAIN, ESCALATE, NODATA and TAMPER never accept an answer;
//   * adaptive_halt, when enabled, must produce accepted && halted; an
//     uncalibrated controller fails closed (NODATA -> no accept);
//   * the result receipt is canonical JSON + SHA-256; verify_result_receipt
//     recomputes every field and rejects tampering.
// -----------------------------------------------------------------------------

#include "cyber_llama/adaptive_halt.hpp"
#include "cyber_llama/verifier_cascade.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cognitive_control {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kMechanismCount = 5u;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit synthetic/prototype scope statement.
const char * scope_note() noexcept;

std::string sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Enumerations
// -----------------------------------------------------------------------------

enum class Policy : int32_t {
    AdaptiveVerifierGated = 0,
    PlainSinglePass = 1,
    BestSafeLoop = 2,
    StaticPolicy = 3,
    RandomSeeded = 4,
    AlwaysPass = 5,
    SelfGradedVerifier = 6,
    BudgetMatchedNoToolNoVerifier = 7,
};

const char * policy_name(Policy policy) noexcept;
bool policy_valid(Policy policy) noexcept;

enum class Mechanism : int32_t {
    Direct = 0,
    AcquireEvidence = 1,
    SymbolicDeduce = 2,
    Consensus = 3,
    Refine = 4,
};

const char * mechanism_name(Mechanism mechanism) noexcept;
bool mechanism_valid(Mechanism mechanism) noexcept;

enum class OutcomeKind : uint8_t {
    Answer = 0, // usable candidate answer
    Abstain = 1, // mechanism certifies an abstention (conflict/missing evidence)
    NoData = 2, // mechanism unavailable / not applicable; controller may escalate
    Red = 3, // mechanism failed/refused; controller may escalate
};

const char * outcome_kind_name(OutcomeKind kind) noexcept;
bool outcome_kind_valid(OutcomeKind kind) noexcept;

// -----------------------------------------------------------------------------
// Callbacks supplied by the caller/benchmark driver
// -----------------------------------------------------------------------------

struct MechanismRequest {
    std::string task_id;
    std::string family_hint;
    uint32_t difficulty = 0;
    std::string question;
    Mechanism mechanism = Mechanism::Direct;
    uint32_t attempt = 0; // 0-based attempt for this mechanism in this task
    uint32_t call_index = 0; // 0-based total mechanism invocation in this task
    double remaining_cost_units = 0.0;
    uint64_t remaining_bytes = 0;
    uint32_t remaining_tool_calls = 0;
};

struct MechanismOutput {
    OutcomeKind kind = OutcomeKind::NoData;
    std::string status_token = "NODATA:not-run";
    std::string answer;
    double confidence = 0.0; // finite, [0,1]
    // Optional precomputed adaptive_halt signals. When false the controller
    // derives a conservative signal vector from confidence + verifier score.
    bool has_signals = false;
    adaptive_halt::Signals signals{};
    double cost_units = 0.0; // finite, >= 0
    uint64_t bytes = 0;
    uint32_t tool_calls = 0;
    bool tool_used = false;
};

using MechanismFn = bool (*)(void * user, const MechanismRequest & in,
                             MechanismOutput & out);

struct VerifyRequest {
    std::string task_id;
    std::string family_hint;
    uint32_t difficulty = 0;
    std::string question;
    Mechanism mechanism = Mechanism::Direct;
    uint32_t attempt = 0;
    std::string answer;
    std::string producer_id;
    double remaining_cost_units = 0.0;
    uint64_t remaining_bytes = 0;
};

struct VerifyResult {
    std::vector<verifier_cascade::VerifierDescriptor> descriptors;
    verifier_cascade::CascadePolicy policy;
    std::vector<verifier_cascade::Observation> observations;
    uint64_t bytes = 0;
};

using VerifyFn = bool (*)(void * user, const VerifyRequest & in,
                          VerifyResult & out);

struct SelfGradeResult {
    bool ok = true;
    double score = 0.0; // finite, [0,1]
    double cost_units = 0.0;
    uint64_t bytes = 0;
    std::string reason = "OK";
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
// Configuration
// -----------------------------------------------------------------------------

struct Budget {
    double max_cost_units = 6.0;
    uint64_t max_bytes = 4096;
    uint32_t max_tool_calls = 2;
    uint32_t max_verifier_calls = 8;
    uint32_t max_mechanism_calls = 8;
    uint32_t max_loop_rounds = 3;
};

struct HaltCalibrationSample {
    adaptive_halt::Signals signals{};
    bool correct = false;
};

struct Config {
    Policy policy = Policy::AdaptiveVerifierGated;
    Budget budget;
    uint64_t seed = 0x4e345f636f6e7472ULL;

    // Fallback order for adaptive/AlwaysPass/SelfGraded when the request's
    // family_hint has no family_orders entry.
    std::vector<Mechanism> adaptive_order;
    std::map<std::string, std::vector<Mechanism>> family_orders;
    // Family-blind fixed order for StaticPolicy.
    std::vector<Mechanism> static_order;
    // Cycle for BudgetMatchedNoToolNoVerifier (must not contain tool use;
    // the controller also validates that the callback reports tool_calls==0
    // for no-tool policies).
    std::vector<Mechanism> no_tool_order;
    // Pool for RandomSeeded; empty means adaptive_order.
    std::vector<Mechanism> random_pool;
    // Risk-calibrated selective verification (cascade-gated policies:
    // AdaptiveVerifierGated, StaticPolicy, RandomSeeded): a mechanism whose
    // output confidence >= threshold skips the independent cascade and is
    // emitted as OK:confidence-certified-skip. Calibrated on dev data by the
    // caller; absent mechanism => always verify.
    std::map<Mechanism, double> verify_skip_thresholds;

    bool use_adaptive_halt = false;
    adaptive_halt::ControllerConfig halt_config;
    std::vector<HaltCalibrationSample> halt_calibration;

    double self_grade_threshold = 0.55;
    std::string producer_id = "control.producer";
    std::string policy_version = "cognitive-control-plane-v1";
};

Config default_config();
// Explicit validation; never silently clamps. On failure fills *why.
bool validate_config(const Config & config, std::string * why = nullptr) noexcept;
// Canonical configuration digest bound into each result receipt.
std::string config_digest(const Config & config);

// -----------------------------------------------------------------------------
// Task request, steps, result/recipe
// -----------------------------------------------------------------------------

struct TaskRequest {
    std::string task_id;
    std::string family_hint;
    uint32_t difficulty = 0;
    std::string question;
};

struct Step {
    uint32_t index = 0;
    Mechanism mechanism = Mechanism::Direct;
    uint32_t attempt = 0;
    bool invoked = false;
    OutcomeKind outcome = OutcomeKind::NoData;
    std::string status_token;
    double confidence = 0.0;
    bool gate_called = false;
    std::string gate_kind = "none"; // none|cascade|cascade+halt|self_grade
    std::string gate_status;
    bool verified_ok = false;
    bool independent_judge_gate_passed = false;
    bool accepted = false;
    bool abstained = false;
    double cost_units = 0.0;
    uint64_t bytes = 0;
    uint32_t tool_calls = 0;
    double gate_cost_units = 0.0;
    uint64_t gate_bytes = 0;
    std::string cascade_receipt_sha256;
};

struct Result {
    uint32_t schema_version = kSchemaVersion;
    Policy policy = Policy::AdaptiveVerifierGated;
    std::string policy_name;
    std::string task_id;
    std::string family_hint;

    bool accepted = false; // emitted an answer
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
    bool halt_gate_enabled = false;
    bool halt_gate_calibrated = false;

    std::vector<Step> steps;

    std::string config_digest;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

// Runs one request. Always returns a fully populated deterministic result;
// receipt_canonical/receipt_sha256 are sealed even on typed abstention/refusal.
Result run_controller(const TaskRequest & request, const Config & config,
                      const Callbacks & callbacks);

// Canonical result JSON (excludes receipt_canonical/receipt_sha256) and its
// SHA-256; verify_result_receipt recomputes both and checks field consistency.
std::string canonical_result_json(const Result & result);
bool verify_result_receipt(const Result & result, std::string * why = nullptr);

} // namespace cognitive_control
} // namespace cyber_llama
