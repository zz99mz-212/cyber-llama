#pragma once

// -----------------------------------------------------------------------------
// cyber-llama Phase-2/3 R&D extension (P2-C3) of the deterministic cognitive
// control plane. Clean-room, classical CPU, deterministic C++17 control logic.
// SYNTHETIC / owned-corpus prototype only; no live-model accuracy claim, no
// production server call path, no wall clock, no randomness source, no
// llama/ggml dependency.
//
// Composes cognitive_control_phase2_c2 (P2-C2) unmodified and adds:
//   * stronger online change detection: dual-scale EWMA (slow + fast),
//     two-sided CUSUM and Page-Hinkley statistics over standardized raw
//     verifier observations, plus a calibrated logistic detector with a
//     pre-registered constrained operating threshold;
//   * delayed feedback + active audit: per-channel additive bias calibration
//     from delayed labels of accepted/audited answers, an accepted-answer
//     false-pass safety guard that raises the gate threshold, and a
//     per-mechanism competence-residual router (feedback is applied strictly
//     after the control decision, never at control time);
//   * per-tier budget/utility configuration support (same C2 engine, hard cost
//     budgets enforced; tuning is DEV-only in the experiment driver);
//   * canonical C3 result + hash-chained stream-state/feedback receipts with
//     recomputation and tamper verification, binding the inner C2 receipt.
// -----------------------------------------------------------------------------

#include "cyber_llama/cognitive_control_phase2_c2.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cognitive_control_phase2_c3 {

namespace c2 = ::cyber_llama::cognitive_control_phase2_c2;
namespace p2 = ::cyber_llama::cognitive_control_phase2;

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kObsDim = c2::kObsDim;
inline constexpr uint32_t kChannelCount = c2::kChannelCount;
inline constexpr uint32_t kMechanismCount = c2::kMechanismCount;

// Key observation indices used for CUSUM / Page-Hinkley statistics:
// pre_mean, judge_mean, signed(judge-pre), |disagreement|, answer_rate,
// |pre-confidence|.
inline constexpr uint32_t kKeyObsCount = 6u;
inline constexpr std::array<uint32_t, kKeyObsCount> kKeyObs = {
    0u, 1u, 2u, 4u, 5u, 7u};

// Feature layout (54 dims):
//   0..9   slow EWMA standardized deviation
//   10..19 fast EWMA standardized deviation
//   20..29 |slow EWMA standardized deviation|
//   30..35 CUSUM upward on kKeyObs (scaled/clamped)
//   36..41 CUSUM downward on kKeyObs
//   42..47 Page-Hinkley upward on kKeyObs
//   48..53 Page-Hinkley downward on kKeyObs
inline constexpr uint32_t kC3FeatureDim = 54u;

const char * execution_class() noexcept;
const char * scope_note() noexcept;
std::string sha256_hex(const std::string & bytes);

struct C3Config {
    c2::C2Config base; // full C2 config (policy, channels, gate, calibration, budgets)

    // ---- richer online detector ----
    bool detector_enabled = true;
    uint32_t detector_warmup = 4u;
    double slow_alpha = 0.08;
    double fast_alpha = 0.25;
    double cusum_k = 0.5;
    double ph_delta = 0.25;
    std::array<double, kObsDim> baseline_means{};
    std::array<double, kObsDim> baseline_std{};
    std::array<double, kC3FeatureDim> det_weights{};
    double det_bias = 0.0;
    double det_prob_scale = 1.0; // optional calibration gain on logit

    // ---- delayed feedback / verifier channel calibration ----
    bool feedback_enabled = false; // master switch for all feedback updates
    bool channel_calibration_enabled = false;
    std::array<double, kChannelCount> channel_ref_correct{};
    std::array<double, kChannelCount> channel_ref_wrong{};
    double cal_decay = 0.97;
    double cal_shrink = 4.0;
    double cal_min_labels = 4.0;
    double cal_max_offset = 0.30;

    // ---- accepted false-pass safety guard ----
    bool safety_guard_enabled = false;
    double safety_fp_target = 0.06;
    double safety_gain = 0.50;
    double safety_min_labels = 8.0;
    double safety_max_delta = 0.25;
    double safety_decay = 0.98;

    // ---- per-mechanism competence-residual routing ----
    bool route_feedback_enabled = false;
    double route_residual_gain = 1.0;
    double route_residual_shrink = 6.0;
    double route_decay = 0.97;
    double route_max_delta = 0.25;

    // ---- active learning: audit one rejected answered step per task ----
    bool active_audit_enabled = false;
    uint32_t audit_max_per_task = 1u;

    // Optional detector-gated feedback application: when >0, apply channel
    // offsets / mechanism residuals / safety threshold delta only when the
    // detector is active and max(det_prob, det_prob_ewma) >= this gate.
    // Feedback state still learns from delayed labels; only the control-time
    // application is gated. 0 disables gating (always apply).
    double feedback_min_det_prob = 0.0;

    std::string policy_version = "cognitive-control-phase2-c3-v1";
};

C3Config default_config();
bool validate_config(const C3Config & c, std::string * why = nullptr) noexcept;
std::string config_digest(const C3Config & c);

// -----------------------------------------------------------------------------
// Streaming online state (wraps C2 stream state)
// -----------------------------------------------------------------------------

struct ChannelCalibration {
    double res_num = 0.0;
    double res_den = 0.0;
    double n_correct = 0.0;
    double n_wrong = 0.0;
    double sum_correct = 0.0;
    double sum_wrong = 0.0;
    double bias_estimate = 0.0;
};

struct MechFeedbackState {
    double residual_num = 0.0;
    double residual_den = 0.0;
    double residual_est = 0.0;
    double labelled = 0.0;
    double correct = 0.0;
};

struct StreamState {
    c2::StreamState inner;
    uint64_t tasks_seen = 0;
    bool detector_initialized = false;
    std::array<double, kObsDim> slow{};
    std::array<double, kObsDim> fast{};
    std::array<double, kObsDim> cusum_pos{};
    std::array<double, kObsDim> cusum_neg{};
    std::array<double, kObsDim> ph_sum{};
    std::array<double, kObsDim> ph_min{};
    std::array<double, kObsDim> ph_max{};
    double last_det_prob = 0.0;
    double det_prob_ewma = 0.0;
    uint64_t det_alarms = 0;
    uint32_t since_alarm = 0;

    std::array<ChannelCalibration, kChannelCount> channels{};
    std::array<MechFeedbackState, kMechanismCount> mech{};

    double accepted_den = 0.0;
    double accepted_wrong = 0.0;
    double safety_accept_delta = 0.0;

    std::string c3_chain_sha256;
    std::string last_feedback_digest;
};

std::string stream_state_canonical_json(const StreamState & s);
std::string stream_state_digest(const StreamState & s);

std::array<double, kC3FeatureDim> detector_features(
    const C3Config & cfg, const StreamState & state);
bool predict_shift_probability(const C3Config & cfg, const StreamState & state,
                               double & out_prob,
                               std::array<double, kC3FeatureDim> * out_features = nullptr) noexcept;

// Apply one task's observations to the detector state (slow/fast EWMA,
// CUSUM, Page-Hinkley). Does not touch the hash chain; run_controller does.
bool advance_detector_state(const C3Config & cfg, StreamState & state,
                            const std::array<double, kObsDim> & obs) noexcept;

// -----------------------------------------------------------------------------
// Controller API (callbacks reuse C2 signatures)
// -----------------------------------------------------------------------------

using Callbacks = c2::Callbacks;

struct Result {
    uint32_t schema_version = kSchemaVersion;
    c2::Result inner; // full C2 receipt

    std::string family;
    std::string attention_token; // informational only
    double det_prob = 0.0;
    double det_prob_ewma_after = 0.0;
    double injected_shift_prob = 0.0;
    bool detector_active = false;
    uint64_t tasks_seen_before = 0;
    std::array<double, kObsDim> detector_observations{};
    std::string det_feature_digest;

    // Effective online modifiers applied before this task's decision.
    std::array<double, kChannelCount> applied_channel_offsets{};
    std::array<double, kMechanismCount> applied_mech_residuals{};
    double applied_safety_delta = 0.0;

    // Active learning audit request (label supplied later, after decision).
    bool audit_requested = false;
    uint32_t audit_step_index = 0u;
    std::string audit_mechanism;
    double audit_uncertainty = 0.0;

    // Raw (pre-calibration) verifier scores aligned with inner.steps/gate_calls.
    std::vector<std::vector<double>> raw_gate_scores;

    std::string state_digest_before;
    std::string state_digest_after;
    std::string stream_update_digest;

    std::string config_digest;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

bool is_stateful(const C3Config & cfg) noexcept;

Result run_controller(const p2::TaskRequest & request, const C3Config & config,
                      StreamState * state, const Callbacks & callbacks);
Result run_controller_with_config_digest(const p2::TaskRequest & request,
                                         const C3Config & config,
                                         const std::string & config_digest,
                                         StreamState * state,
                                         const Callbacks & callbacks);

struct FeedbackPacket {
    bool has_final_label = false; // label for final accepted answer
    bool final_correct = false;
    bool has_audit_label = false; // label for requested audit step
    uint32_t audit_step_index = 0u;
    bool audit_correct = false;
};

// Apply delayed feedback strictly AFTER the task decision. Rejects stale or
// mismatched results (state chain must match result.state_digest_after).
// Returns false fail-closed on malformed/mismatched feedback or missing state.
bool apply_feedback(const C3Config & cfg, StreamState & state,
                    const Result & result, const FeedbackPacket & fb,
                    std::string * out_feedback_digest = nullptr);

std::string canonical_result_json(const Result & result);
bool verify_result_receipt(const Result & result, std::string * why = nullptr);

} // namespace cognitive_control_phase2_c3
} // namespace cyber_llama
