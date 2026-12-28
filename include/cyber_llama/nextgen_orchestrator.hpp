#pragma once

// -----------------------------------------------------------------------------
// Clean-room synthetic end-to-end orchestrator prototype (R131).
//
// This is a deterministic, purely classical CPU composition of the existing
// clean-room cyber-llama prototypes:
//
//   descriptor -> hop_compiler plan -> multi_hop toy executor
//     -> adaptive_halt decision -> knowledge_router evidence/grounding
//     -> optional native_reasoner verification
//     -> physics_steer consistency/uncertainty gate
//     -> autotuner resource decision -> typed answer + SHA-256 receipt.
//
// There are NO real weights, no llama/ggml headers, no GPU/network/filesystem
// code and no wall-clock dependence. Every fixture here is SYNTHETIC. This
// prototype makes no quantum, plasma, physical-spacetime or model-accuracy
// claim; all arithmetic is classical scalar CPU logic.
//
// Fail-closed law: every stage failure stops the pipeline, leaves the final
// answer empty, and returns a typed token ("NODATA:<reason>" or
// "RED:<reason>") in the receipt. Nothing is fabricated when evidence,
// verifier, resources or consistency checks are absent.
// -----------------------------------------------------------------------------

#include "cyber_llama/adaptive_halt.hpp"
#include "cyber_llama/autotuner.hpp"
#include "cyber_llama/hop_compiler.hpp"
#include "cyber_llama/knowledge_router.hpp"
#include "cyber_llama/multi_hop.hpp"
#include "cyber_llama/native_reasoner.hpp"
#include "cyber_llama/physics_steer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace nextgen {

// "classical-cpu-deterministic" (no physical/quantum claim).
const char * execution_class() noexcept;
const char * scope_note() noexcept;

// Stable orchestrator status. Detailed failures use typed receipt.reason.
enum class Status : int32_t {
    Ok              = 0,
    InvalidRequest  = -1, // request/config missing or malformed
    PlanRejected    = -2, // hop_compiler returned typed RED/NODATA
    MultiHopFailed  = -3, // multi_hop executor/guard/budget failure
    HaltRejected    = -4, // adaptive_halt abstain or typed NODATA
    EvidenceRejected = -5, // router/grounding refused (absence/poison/conflict)
    ReasonerRejected = -6, // optional reasoner verification refused
    PhysicsRejected = -7, // steering/consistency/uncertainty gate refused
    ResourceRejected = -8, // autotuner/resource telemetry refused
    QuietHoursRefused = -9, // operator quiet-hours policy active
    IntegrityFailed = -10, // receipt/plan integrity verification failed
};

const char * status_name(Status status) noexcept;
const char * status_token(Status status) noexcept;

enum class PipelineStage : int32_t {
    None = 0,
    HopPlan = 1,
    MultiHop = 2,
    AdaptiveHalt = 3,
    Knowledge = 4,
    Reasoner = 5,
    Physics = 6,
    Resource = 7,
    Finalize = 8,
};

const char * stage_name(PipelineStage stage) noexcept;

enum class ControlMode : int32_t {
    None = 0,            // full composed pipeline
    SingleHop = 1,       // matched control: compiler max_hops = 1
    NoRouter = 2,        // matched control: router skipped -> typed NODATA
    StaticAutotuner = 3, // matched control: StaticControlBaseline params
};

const char * control_mode_name(ControlMode mode) noexcept;

// Deterministic synthetic toy latent operator: tanh(0.5*x[i] + 0.3*x[i+1] +
// 0.1*x[i+2]) with wrap-around indexing. Contraction <= 0.9. Callers/tests use
// the same function to build a matched target T^K(x) for control comparisons.
std::vector<double> synthetic_toy_transform(const std::vector<double> & in);
std::vector<double> synthetic_latent_target(const std::vector<double> & initial,
                                            uint32_t hops);

struct CalibrationObservation {
    adaptive_halt::Signals signals{};
    bool correct = false;
};

struct OrchestratorRequest {
    // 1. Descriptor + hop compiler request.
    hop_compiler::ModelDescriptor descriptor;
    hop_compiler::CompileRequest compile_request;

    // 2. Synthetic model interface + multi-hop execution.
    std::vector<double> initial_latent;
    std::vector<double> target_latent; // optional: reports L2 error vs final state
    multi_hop::GuardConfig guards;
    double reported_contraction = 0.9;
    // Optional caller override; empty => synthetic_toy_transform.
    std::function<std::vector<double>(const std::vector<double> &)> toy_transform;
    // Optional executor/signal overrides (used verbatim when non-empty).
    multi_hop::HopExecutor hop_executor;
    multi_hop::SignalEvaluator signal_evaluator;

    // 3. Adaptive halt decision.
    adaptive_halt::ControllerConfig halt_config;
    std::vector<CalibrationObservation> calibration_samples;
    bool verifier_present = false;
    double verifier_score = 0.0;
    bool use_halt_signals_override = false;
    adaptive_halt::Signals halt_signals_override{};

    // 4. Knowledge router + grounded answer composition.
    knowledge::RouteRequest route_request;
    knowledge::AnswerRequest answer_request;
    knowledge::AnswerPolicy answer_policy;

    // 5. Optional native reasoner / hypothesis verification.
    bool enable_reasoner = false;
    reasoner::ReasonerRequest reasoner_request;

    // 6. Physics steering / consistency gate.
    steer::PlanConfig physics_config;
    bool override_steering_plan = false;
    steer::SteeringPlan steering_plan;

    // 7. Autotuner resource decision + operator policy.
    autotune::TunerConfig tuner_config;
    autotune::Telemetry telemetry;
    bool quiet_hours_active = false;
    ControlMode control = ControlMode::None;
    autotune::TunerParams static_params{};
};

struct OrchestratorReceipt {
    bool synthetic = true;
    Status status = Status::InvalidRequest;
    std::string reason = "NODATA:missing-request";
    PipelineStage failed_stage = PipelineStage::None;
    std::vector<std::string> stages;
    std::string control_mode = "none";

    // Hop compiler.
    hop_compiler::Status plan_status = hop_compiler::Status::InvalidDescriptor;
    std::string plan_reason = "RED:invalid-descriptor";
    std::string plan_digest;
    uint32_t planned_hops = 0;

    // Multi-hop execution.
    multi_hop::Status multi_hop_status = multi_hop::Status::InvalidArgument;
    uint32_t hops_executed = 0;
    bool halted_early = false;
    std::string multi_hop_receipt_sha256;
    std::string multi_hop_telemetry_sha256;
    std::vector<double> final_latent;
    bool has_target_latent = false;
    double target_latent_l2_error = 0.0;

    // Adaptive halt.
    adaptive_halt::Status halt_status = adaptive_halt::Status::NoDataInvalidConfig;
    adaptive_halt::DecisionKind halt_kind = adaptive_halt::DecisionKind::Abstain;
    std::string halt_reason;
    std::string halt_decision_sha256;
    bool halt_has_confidence = false;
    double halt_confidence = 0.0;

    // Knowledge router / grounded answer.
    std::string query_digest;
    std::string routing_digest;
    bool grounded = false;
    std::string answer_overall = "NODATA";
    std::string answer_digest;
    std::string grounded_answer_text;
    std::vector<std::string> citations;
    std::vector<std::string> nodata;
    std::vector<std::string> conflicts;

    // Optional reasoner.
    bool reasoner_enabled = false;
    int32_t reasoner_status = 0;
    std::string reasoner_reason;
    std::string reasoner_trace_digest;
    bool reasoner_verified = false;
    std::string reasoner_epistemic;
    std::string reasoner_answer_text;

    // Physics steering / consistency gate.
    int32_t physics_status = 0;
    std::string physics_tag;
    int32_t physics_evidence_status = 0;
    double physics_plaquette_defect = 0.0;
    double physics_spectral_flatness = 0.0;
    bool physics_consistent = false;
    bool physics_relaxed = false;

    // Autotuner / resource decision.
    int32_t autotune_status = 0;
    std::string autotune_reason;
    bool autotune_allowed = false;
    bool autotune_used_fallback = false;
    bool autotune_static_control = false;
    uint32_t autotune_arm = 0;
    std::string autotune_params_digest;
    std::string autotune_receipt_digest;
    std::string autotune_execution_class;

    // Final answer is non-empty only when status == Ok.
    std::string final_answer;

    // Deterministic canonical JSON and its SHA-256.
    std::string canonical_json;
    std::string receipt_sha256;
};

// Runs the composed synthetic pipeline. Always returns a fully populated
// receipt (including typed failures) with canonical_json and receipt_sha256.
OrchestratorReceipt run_orchestrator(const OrchestratorRequest & request);

std::string canonical_json_for(const OrchestratorReceipt & receipt);
bool verify_receipt(const OrchestratorReceipt & receipt);
std::string sha256_hex(const std::string & text);

} // namespace nextgen
} // namespace cyber_llama
