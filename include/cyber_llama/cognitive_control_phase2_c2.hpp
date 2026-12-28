#pragma once

// -----------------------------------------------------------------------------
// cyber-llama Phase-2 R&D extension (P2-C2) of the deterministic cognitive
// control plane. Clean-room, classical CPU, deterministic C++17 control logic.
// SYNTHETIC fixtures only; no live-model accuracy claim, no production server
// call path, no wall clock, no randomness source, no llama/ggml dependency.
//
// Additions over cognitive_control_phase2 (P2-C1, left unmodified):
//   * independent DIVERSE verifier channels (structural prefilter, semantic
//     judge, crosscheck deep, optional tool-evidence) with fail-closed owner AND
//     channel distinctness, per-channel independence rank, id/channel/tamper
//     validation, explicit minimum distinct owners/channels for acceptance;
//   * online shift detector (EWMA observable deviation -> calibrated logistic
//     shift probability) and deterministic streaming state with hash-chained
//     per-task transition receipts; detector output is calibrated on DEV and
//     never uses labels/gold at control time;
//   * online adaptation: threshold conservatism, extra deep escalation under
//     shift probability, budget-aware adaptive halt, optional blended route
//     adaptation from observed artifact/verifier proxies;
//   * adaptive deep-verifier escalation under disagreement, uncertainty band,
//     or shift probability with hard cost/byte budgets that are never exceeded;
//   * canonical result + stream-transition receipts with recomputation and
//     tamper verification (cost/byte/tool/verifier/mechanism accounting, hard
//     budget cap, state chain link, accepted-answer diversity).
// -----------------------------------------------------------------------------

#include "cyber_llama/cognitive_control_phase2.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cognitive_control_phase2_c2 {

namespace p2 = ::cyber_llama::cognitive_control_phase2;

inline constexpr uint32_t kSchemaVersion = 1u;
// Observable per-task trace (no labels): [pre_mean, judge_mean,
// signed(judge-pre)_mean, conf_mean, |disagreement|_mean, answer_rate,
// non_answer_rate, |pre-confidence|_mean, tool_rate, |pre-0.5|_mean].
inline constexpr uint32_t kObsDim = 10u;
inline constexpr uint32_t kDetectDim = 20u; // obs deviations + abs deviations
inline constexpr uint32_t kChannelCount = 4u;
inline constexpr uint32_t kMechanismCount = 5u;

const char * execution_class() noexcept;
const char * scope_note() noexcept;
std::string sha256_hex(const std::string & bytes);

enum class Policy : int32_t {
    StaticFamilyOrder = 0,   // dev-tuned family order + diverse calibrated gate
    StaticGlobalOrder = 1,   // dev-tuned global order + diverse calibrated gate
    StaticUtilityDiverse = 2,// frozen utility route + diverse calibrated gate
    AdaptiveOnline = 3,      // online detector + adaptive gate/halt/route
    AlwaysPassRoute = 4,     // utility route, first answer accepted unverified
    AlwaysPassFamily = 5,    // family order, first answer accepted unverified
    SelfGraded = 6,          // utility route + producer self-grade gate
    RandomSeeded = 7,        // seeded random order + diverse calibrated gate
    PlainSinglePass = 8,     // Direct once unverified
    BestSafeLoop = 9         // bounded Refine loop unverified
};

const char * policy_name(Policy p) noexcept;
bool policy_valid(Policy p) noexcept;
bool policy_uses_diverse_verifier(Policy p) noexcept;

struct ChannelSpec {
    bool enabled = false;
    std::string verifier_id;
    std::string channel_id;
    double cost_hint = 0.0;
};

struct ShiftModel {
    std::array<double, kDetectDim> weights{};
    double bias = 0.0;
};

struct C2Config {
    Policy policy = Policy::AdaptiveOnline;
    p2::Budget budget;
    uint64_t seed = 0x703263325f706861ULL;
    std::vector<p2::Mechanism> static_order;
    std::map<std::string, std::vector<p2::Mechanism>> family_orders;
    std::vector<p2::Mechanism> random_pool;
    p2::MechanismCalibration calibration;
    p2::SelectionParams selection;
    p2::GateConfig gate;
    double static_abstain_prob_threshold = 2.0; // >1 disabled

    // Channel index convention: 0 prefilter, 1 semantic judge, 2 deep, 3 tool.
    std::array<ChannelSpec, kChannelCount> channels;
    uint8_t min_distinct_owners = 2u;
    uint8_t min_distinct_channels = 2u;
    double deep_uncertainty_margin = 0.0; // >0: deep when |p_full-accept| <= margin
    double shift_deep_trigger = 1.1;      // <=1: deep when shift_prob >= trigger
    bool enable_tool_channel = false;
    double tool_uncertainty_margin = 0.0; // tool when |p-decision| <= margin
    double tool_weight = 0.35;            // fusion weight on tool score

    // Online detector / adaptation (all deterministic; calibrated on DEV).
    bool detect_shift = true;
    ShiftModel shift_model; // kDetectDim weights + bias
    std::array<double, kObsDim> baseline_means{};
    double ewma_alpha = 0.12;
    bool adapt_gate = false;
    bool adapt_halt = false;
    bool adapt_route = false;
    double accept_shift = 0.0;
    double pre_accept_shift = 0.0;
    double pre_reject_shift = 0.0;
    double deep_margin_drop = 0.0;
    double fp_penalty_boost = 0.0;
    double halt_risk_penalty = 0.0;
    double route_blend_max = 0.0;
    double shift_deadzone = 0.0; // p_eff=max(0,(p-deadzone)/(1-deadzone))
    uint32_t warmup_tasks = 6u;

    std::string producer_id = "phase2c2.producer";
    std::string policy_version = "cognitive-control-phase2-c2-v1";
};

C2Config default_config();
bool validate_config(const C2Config & c, std::string * why = nullptr) noexcept;
std::string config_digest(const C2Config & c);

// -----------------------------------------------------------------------------
// Streaming online state
// -----------------------------------------------------------------------------

struct OnlineMechState {
    double n = 0.0;
    double ans = 0.0;
    double pre_n = 0.0;
    double pre_sum = 0.0;
    double judge_n = 0.0;
    double judge_sum = 0.0;
    double accepted = 0.0;
};

struct StreamState {
    uint64_t tasks_seen = 0;
    bool initialized = false;
    std::array<double, kObsDim> ewma{};
    double last_shift_prob = 0.0;
    double shift_prob_ewma = 0.0;
    uint64_t shift_detections = 0;
    std::array<OnlineMechState, kMechanismCount> mech{};
    std::string chain_sha256;
};

std::string stream_state_canonical_json(const StreamState & s);
std::string stream_state_digest(const StreamState & s);
std::array<double, kDetectDim> detector_features(
    const std::array<double, kObsDim> & ewma,
    const std::array<double, kObsDim> & baseline_means);
bool predict_shift_probability(const C2Config & cfg,
                               const std::array<double, kObsDim> & ewma,
                               double & out_prob) noexcept;
struct Step;
bool update_stream_state(const C2Config & cfg, StreamState & state,
                         const std::array<double, kObsDim> & obs,
                         double shift_prob, bool accepted,
                         const std::vector<Step> & steps,
                         std::string & out_update_digest);
std::string build_update_digest(const std::array<double, kObsDim> & obs,
                                double shift_prob, bool accepted,
                                const std::vector<Step> & steps);

// -----------------------------------------------------------------------------
// Caller callbacks (C2 verifier result adds channel_id)
// -----------------------------------------------------------------------------

struct C2VerifyRequest {
    p2::TaskRequest task;
    p2::Mechanism mechanism = p2::Mechanism::Direct;
    uint32_t attempt = 0;
    std::string answer;
    std::string producer_id;
    std::string verifier_id;
    double remaining_cost_units = 0.0;
    uint64_t remaining_bytes = 0;
};

struct C2VerifyResult {
    bool ok = true;
    std::string verifier_id;
    std::string owner_id;
    std::string channel_id;
    uint8_t independence_rank = 0; // 0 Correlated..3 ExternalOracle
    double score = 0.0;            // finite [0,1]
    double cost_units = 0.0;       // finite >=0
    uint64_t bytes = 0;
    bool abstain = false;
    std::string status_token = "OK";
};

using C2VerifyFn = bool (*)(void * user, const C2VerifyRequest & in,
                            C2VerifyResult & out);

struct Callbacks {
    p2::MechanismFn mechanism = nullptr;
    C2VerifyFn verify = nullptr;
    p2::SelfGradeFn self_grade = nullptr;
    void * user = nullptr;
};

// -----------------------------------------------------------------------------
// Result + receipt
// -----------------------------------------------------------------------------

struct GateCall {
    std::string verifier_id;
    std::string owner_id;
    std::string channel_id;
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
    p2::Mechanism mechanism = p2::Mechanism::Direct;
    uint32_t attempt = 0;
    bool invoked = false;
    p2::OutcomeKind outcome = p2::OutcomeKind::NoData;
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
    std::string decision;
    std::vector<GateCall> gate_calls;
};

struct Result {
    uint32_t schema_version = kSchemaVersion;
    Policy policy = Policy::AdaptiveOnline;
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
    double budget_max_cost_units = 0.0;
    uint64_t budget_max_bytes = 0;

    // Online monitor / adaptation trace.
    double shift_prob = 0.0;
    double adapt_shift_prob = 0.0;
    double shift_prob_ewma_after = 0.0;
    bool online_adapted = false;
    double effective_pre_accept_prob = 0.0;
    double effective_pre_reject_prob = 0.0;
    double effective_accept_prob = 0.0;
    double effective_deep_margin = 0.0;
    bool adaptive_halt_triggered = false;
    std::string halt_decision;
    std::array<double, kObsDim> observations{};
    std::string state_digest_before;
    std::string state_digest_after;
    std::string stream_update_digest;

    // Verification diversity requirement bound into the receipt.
    bool policy_uses_verifier = false;
    uint8_t min_distinct_owners_required = 0;
    uint8_t min_distinct_channels_required = 0;

    std::vector<Step> steps;
    std::string config_digest;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

Result run_controller(const p2::TaskRequest & request, const C2Config & config,
                      StreamState * state, const Callbacks & callbacks);
Result run_controller_with_config_digest(const p2::TaskRequest & request,
                                         const C2Config & config,
                                         const std::string & config_digest,
                                         StreamState * state,
                                         const Callbacks & callbacks);
std::string canonical_result_json(const Result & result);
bool verify_result_receipt(const Result & result, std::string * why = nullptr);

} // namespace cognitive_control_phase2_c2
} // namespace cyber_llama
