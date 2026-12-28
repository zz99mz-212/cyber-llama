#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic per-token decoding-stack coordinator (R183).
//
// Classical CPU numerical prototype only: no quantum algorithm, no quantum
// speedup claim, no network, no filesystem, no wall clock and no secrets.
//
// This module composes three completed deterministic prototypes into one
// per-token decode path:
//
//   grammar_guard   : schema / JSON-subset candidate mask over token strings
//   logit_pipeline  : ordered logit interventions (PlausibilityMask, Contrastive,
//                     BasinEscape, Guidance, TokenBan, TemperatureShift)
//   sampling_policy : penalties, filters, greedy or seeded draw, nested receipt
//
// Per-token order (fail-closed, no partial state mutation before success):
//   1. validate config/input/history/mask shape and reject NaN/+INF;
//      every original -INFINITY is a legal mask and is preserved bitwise;
//   2. build optional grammar mask from the guard's current state over the
//      configured vocabulary strings, AND it with an optional external
//      TokenMask; apply the combined mask to finite logits (-INF stays -INF);
//   3. apply canonical logit stages in fixed StageKind order:
//      PlausibilityMask -> Contrastive -> BasinEscape -> Guidance -> TokenBan
//      -> TemperatureShift;
//   4. sample with sampling_policy, passing the combined mask and caller
//      history (penalties / filters / greedy or seeded draw);
//   5. on success advance grammar state with the selected token string, record
//      generated token, increment the step budget and issue SHA-256 receipts.
//
// Configuration semantics:
//   * logit stages are accepted in any declaration order, validated for
//     duplicates / unknown kinds / invalid parameters, then canonicalized so
//     equivalent configs have the same config digest and behavior; the raw
//     unsorted order is reported (`stages_reordered`) but not used.
//   * grammar is enabled iff `grammar_schema` is set; it requires a non-empty
//     `vocab`, and `vocab.size()` must equal `n_vocab` when supplied.
//   * an empty stage list / beta == 0 / grammar disabled / no external mask
//     with greedy sampling are matched deterministic controls; beta == 0 and
//     empty-stage outputs are bitwise identical to input logits (including
//     -INF entries) when no mask changes them.
//   * `max_steps` bounds successful generated tokens; per-call or config
//     cancellation returns typed NODATA without mutating state.
//
// Typed status policy:
//   * OK                       -> "OK"
//   * missing/empty/truncated  -> "NODATA:<reason>"
//   * invalid/shape/nonfinite/tamper/limit -> "RED:<reason>"
//   * every call, success or typed failure, produces a canonical DecodeTrace
//     and SHA-256 DecodeReceipt chained to the previous successful receipt
//     (`prev_receipt_sha256`). verify_receipt() / verify_result() detect
//     trace, receipt, result-field or nested sampling-receipt tampering.
//
// Adaptive halt / calibration are intentionally NOT auto-composed here: their
// contracts require independent verifier signals or labeled correctness
// observations, and fabricating those from sampler telemetry would violate
// the harness NODATA laws. Callers may feed this module's probability/entropy/
// support telemetry plus their own verifier signals to those prototypes.
//
// The test fixture is SYNTHETIC ONLY: a green unit test is not a production
// model-quality, accuracy or server-integration claim.
// -----------------------------------------------------------------------------

#include "cyber_llama/grammar_guard.hpp"
#include "cyber_llama/logit_pipeline.hpp"
#include "cyber_llama/sampling_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace decode_stack {

inline constexpr uint32_t kDecodeStackVersion = 1u;
inline constexpr int32_t  kMaxSteps = 1 << 20; // 2^20 tokens per coordinator
inline constexpr int32_t  kMaxVocab = sampling_policy::kMaxVocab;
inline constexpr int32_t  kMaxStages = logit_pipeline::kMaxStages;

enum class Status : int32_t {
    Ok = 0,
    NoDataEmptySupport = 1,     // NODATA:empty-support
    NoDataCancelled = 2,        // NODATA:cancelled
    NoDataStepBudget = 3,       // NODATA:step-budget-exhausted
    NoDataMissingContext = 4,   // NODATA:missing-context
    NoDataMissingVocabulary = 5,// NODATA:missing-vocabulary
    NoDataGrammarIncomplete = 6,// NODATA:grammar-incomplete
    InvalidConfig = -1,         // RED:invalid-config
    DuplicateStage = -2,        // RED:duplicate-stage
    InvalidStage = -3,          // RED:invalid-stage
    InvalidLogits = -4,         // RED:invalid-logits
    NonFiniteLogits = -5,       // RED:non-finite-logits
    ShapeMismatch = -6,         // RED:shape-mismatch
    InvalidHistory = -7,        // RED:invalid-history
    GrammarRejected = -8,       // RED:grammar-rejected
    GrammarStateError = -9,     // RED:grammar-state-error
    PipelineRejected = -10,     // RED:pipeline-rejected
    SamplerRejected = -11,      // RED:sampler-rejected
    NumericOverflow = -12,      // RED:numeric-overflow
    MaskViolation = -13,        // RED:mask-violation
    LimitExceeded = -14,        // RED:limit-exceeded
    TamperDetected = -15,       // RED:tamper-detected
    InvalidArgument = -16,      // RED:invalid-argument
};

const char * status_text(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// Self-contained FIPS 180-4 SHA-256, lowercase hex.
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

struct DecodeConfig {
    // Grammar is enabled iff grammar_schema has a value.
    std::optional<grammar_guard::Schema> grammar_schema;
    grammar_guard::Limits grammar_limits{};

    // Token-id -> candidate text mapping. Required when grammar is enabled;
    // when non-empty it must match n_vocab on every decode_step().
    std::vector<std::string> vocab;

    // Logit interventions; accepted in any order, canonicalized internally.
    std::vector<logit_pipeline::StageConfig> logit_stages;

    // Sampling / greedy AR control configuration.
    sampling_policy::PolicyConfig sampling;

    // Maximum number of successful generated tokens. Range [1, kMaxSteps].
    int32_t max_steps = 1024;

    // Session-level cancellation flag (per-step input.cancel is also honored).
    bool cancelled = false;
};

struct DecodeInput {
    // Caller-owned input logits for this step; finite or -INFINITY only.
    const float * logits = nullptr;
    int32_t n_vocab = 0;

    // Caller-owned penalty/filter history for this step (may be full history).
    const int32_t * history = nullptr;
    int32_t n_history = 0;

    // Per-step side inputs for configured logit stages.
    logit_pipeline::StageContext stage_context{};

    // Optional external allow mask (bit 1 == allowed) ANDed with the grammar
    // candidate mask. Must have size() == n_vocab when non-null.
    const sampling_policy::TokenMask * candidate_mask = nullptr;

    // Per-step cancellation request.
    bool cancel = false;
};

struct DecodeTelemetry {
    int32_t n_vocab = 0;
    int32_t step_index = 0; // 1-based attempted step number
    int32_t steps_used = 0; // successful steps after this call
    int32_t step_budget = 0;
    int32_t input_support = 0;
    int32_t input_masked_neg_inf = 0;
    int32_t grammar_mask_allowed = 0;
    int32_t grammar_mask_rejected = 0;
    int32_t external_mask_allowed = 0;
    int32_t combined_mask_present = 0;
    int32_t combined_mask_allowed = 0;
    int32_t support_after_mask = 0;
    int32_t support_after_logit_stages = 0;
    int32_t support_final = 0;
    int32_t masked_inf_preserved = 1;
    int32_t logits_identity = 0;
    int32_t stages_requested = 0;
    int32_t stages_applied = 0;
    int32_t stages_skipped = 0;
    int32_t stages_reordered = 0;
    int32_t greedy_control = 0;
    int32_t pipeline_ran = 0;
    int32_t sampler_ran = 0;
    int32_t pipeline_status_code = 0;
    int32_t sampling_status_code = 0;
    double  pipeline_entropy_before = 0.0;
    double  pipeline_entropy_after = 0.0;
    double  pipeline_kl_divergence = 0.0;
    int32_t pipeline_top_changed = 0;
    double  probability = 0.0;
    double  entropy = 0.0;
    double  uniform = 0.0;
    int32_t rng_draws = 0;
    std::string input_logits_sha256 = "none";
    std::string post_stage_logits_sha256 = "none";
    std::string grammar_state_sha256_before = "none";
    std::string grammar_state_sha256_after = "none";
    std::string grammar_mask_sha256 = "none";
    std::string combined_mask_sha256 = "none";
    std::string pipeline_receipt_sha256 = "none";
    std::string sampling_trace_sha256 = "none";
    std::string sampling_receipt_sha256 = "none";
};

struct DecodeTrace {
    uint32_t version = kDecodeStackVersion;
    Status status = Status::Ok;
    std::string reason = "OK";
    std::string detail;
    std::string config_sha256 = "unconfigured";
    uint64_t stage_digest = 0;
    uint64_t sampling_config_digest = 0;
    int32_t step_index = 0;
    int32_t steps_used = 0;
    int32_t token = -1;
    double probability = 0.0;
    double entropy = 0.0;
    double uniform = 0.0;
    int32_t rng_draws = 0;
    std::string history_sha256 = "none";
    std::string prev_receipt_sha256 = "none";
    DecodeTelemetry telemetry;

    // Canonical unambiguous serialization (length-prefixed strings, doubles
    // as IEEE-754 bit patterns in lowercase hex). Deterministic.
    std::string serialize() const;
    std::string sha256() const;
};

struct DecodeReceipt {
    uint32_t version = kDecodeStackVersion;
    std::string trace_sha256;
    std::string receipt_sha256;
};

struct DecodeResult {
    Status status = Status::Ok;
    std::string reason = "OK";
    std::string detail;
    int32_t step_index = 0;
    int32_t steps_used = 0;
    int32_t token = -1;
    double probability = 0.0;
    double entropy = 0.0;
    double uniform = 0.0;
    int32_t rng_draws = 0;
    DecodeTelemetry telemetry;
    DecodeTrace trace;
    DecodeReceipt receipt;
    bool pipeline_ran = false;
    bool sampler_ran = false;
    logit_pipeline::ProcessResult pipeline_result;
    sampling_policy::SampleResult sampling;

    const std::string & receipt_sha256() const noexcept {
        return receipt.receipt_sha256;
    }
    const std::string & trace_sha256() const noexcept {
        return receipt.trace_sha256;
    }
};

// Canonical order for logit stages (ascending StageKind). Stable for already
// valid unique stage lists. Does not validate.
std::vector<logit_pipeline::StageConfig> canonical_stage_order(
        const std::vector<logit_pipeline::StageConfig> & stages);

// Validates config (grammar schema/vocabulary, sampling config, stage
// duplicates/kinds/params, max_steps). `detail` is optional human-readable
// reason. Returns Ok or a typed Status.
Status validate_config(const DecodeConfig & config, std::string * detail = nullptr);

// Deterministic SHA-256 of canonical config (order-normalized stages, grammar
// schema/limits, vocabulary, sampling and step budget). Does not require a
// valid config, but valid configs digest identically to DecodeStack::config_sha256().
std::string decode_config_sha256(const DecodeConfig & config);

// Issues a receipt binding a trace's SHA-256 and the trace version.
DecodeReceipt issue_receipt(const DecodeTrace & trace);

// Recomputes trace + receipt SHA-256. Returns Ok only when both match.
Status verify_receipt(const DecodeTrace & trace, const DecodeReceipt & receipt);

// Verifies receipt plus result-field/trace agreement and any nested sampling
// receipt. Returns Ok or TamperDetected.
Status verify_result(const DecodeResult & result);

// Per-token coordinator owning grammar state and step budget. All state
// transitions are transactional: typed failures leave step/grammar/generated
// state untouched (except a fatal grammar feed rejection, which latches the
// guard failed as grammar_guard itself requires).
class DecodeStack {
public:
    DecodeStack() = default;

    // Validates and atomically installs config, resetting all session state.
    // On failure the previous config/state remain intact.
    Status configure(const DecodeConfig & config);

    // Resets grammar guard, step count, generated sequence and receipt chain;
    // keeps the configured schema/vocab/sampling/stages.
    Status reset();

    // Runs one deterministic token step. `out_result` is optional. If
    // `out_logits` is non-null it receives the post-mask/post-stage logits on
    // success only (never mutated on failure; may alias input.logits).
    Status decode_step(const DecodeInput & input,
                       DecodeResult * out_result = nullptr,
                       float * out_logits = nullptr);

    // Convenience overload without an external mask / struct construction.
    Status decode_step(const float * logits, int32_t n_vocab,
                       const int32_t * history, int32_t n_history,
                       const logit_pipeline::StageContext & stage_context,
                       bool cancel,
                       DecodeResult * out_result = nullptr,
                       float * out_logits = nullptr);

    // End-of-stream grammar check (root complete). Does not emit a token.
    Status finish(std::string * detail = nullptr);

    bool configured() const noexcept { return configured_; }
    int32_t steps_used() const noexcept { return steps_used_; }
    int32_t steps_remaining() const noexcept {
        return configured_ ? (config_.max_steps - steps_used_) : 0;
    }
    int32_t max_steps() const noexcept { return config_.max_steps; }
    const DecodeConfig & config() const noexcept { return config_; }
    const std::string & config_sha256() const noexcept { return config_sha256_; }
    uint64_t stage_digest() const noexcept { return stage_digest_; }
    uint64_t sampling_config_digest() const noexcept { return sampling_digest_; }
    const std::vector<logit_pipeline::StageConfig> & stages() const noexcept {
        return config_.logit_stages;
    }
    const std::vector<int32_t> & generated() const noexcept { return generated_; }
    const std::string & last_receipt_sha256() const noexcept {
        return last_receipt_sha256_;
    }
    std::string grammar_state_sha256() const;
    bool grammar_failed() const noexcept;

private:
    DecodeConfig config_;
    std::optional<grammar_guard::GrammarGuard> guard_;
    std::string config_sha256_;
    uint64_t stage_digest_ = 0;
    uint64_t sampling_digest_ = 0;
    int32_t steps_used_ = 0;
    bool configured_ = false;
    bool stages_reordered_ = false;
    std::vector<int32_t> generated_;
    std::string last_receipt_sha256_ = "none";
};

} // namespace decode_stack
} // namespace cyber_llama
