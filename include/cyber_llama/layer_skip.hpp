#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic calibrated layer-skip / early-exit controller
// prototype (R219). See PROGRESS/README context: new files only.
//
// CLASSICAL CPU ONLY. This is a deterministic scalar control/decision prototype
// with no quantum algorithm, no quantum speedup claim, no wall-clock input, no
// runtime random sampling, no llama/ggml dependency, and no ABI/export change.
// It is standard C++17. All fixtures in the matching test are SYNTHETIC; a green
// unit test is not a live model accuracy, latency, or production-path claim.
//
// Control loop:
//   * Callers supply per-(token, layer) bounded signals plus presence flags for
//     hidden-state norm, residual, entropy, margin, verifier, and external
//     calibration confidence. Missing/nonfinite/out-of-range signals fail
//     closed with typed NODATA and execute the layer (never a skipped layer).
//   * Evidence is combined with validated non-negative weights. A deterministic
//     bounded online logistic calibrator maps evidence to calibrated risk
//     (1 - calibrated confidence); a split-conformal-style finite-sample upper
//     risk bound must certify the configured threshold before adaptive skipping
//     is permitted.
//   * Adaptive policy enters skip mode below the calibrated enter threshold and,
//     with hysteresis, stays below the higher stay threshold. Low confidence
//     (risk above the stay threshold or confidence below the floor) permanently
//     falls back to full compute for that token. Critical layers and pinned
//     tokens always execute. Per-token skip budgets, fraction caps, consecutive
//     caps, and cooldown layers are enforced; budget/cap breaches surface as
//     typed RED while still executing safely.
//   * Policy::EarlyExit is available only to Adaptive when the tail fits inside
//     the remaining budget/cap, no configured critical layer is in the tail,
//     and risk/confidence satisfy a stricter early-exit gate.
//   * Score-blind matched controls (NoSkip, FixedSkip, RandomSkip using a
//     deterministic counter hash) run through the same budget/protection path
//     for synthetic quality-vs-compute comparison.
//   * Every decision and synthetic metric result carries canonical SHA-256
//     digests over configuration, request input, and receipt fields; tampering
//     is detected by re-derivation.
//
// Synthetic layer model:
//   * `SyntheticLayerEffect` gives each layer a positive compute cost, an
//     accuracy gain when executed, a skip penalty when skipped, and a critical
//     flag. `evaluate_synthetic_model` accumulates executed cost and clamps a
//     per-token accuracy proxy to [0,1]. These are synthetic proxies, not live
//     model measurements.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace layer_skip {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxLayers = 4096u;
inline constexpr uint32_t kHardMaxSkips = kHardMaxLayers;
inline constexpr uint32_t kHardMaxTrackedTokens = 65536u;
inline constexpr uint32_t kHardMaxCalibrationSamples = 4096u;
inline constexpr size_t kHardMaxLayerSets = 4096u;
inline constexpr size_t kHardMaxSyntheticTokens = 65536u;

// "classical-cpu-deterministic" (contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope label: synthetic prototype, classical CPU, no quantum claim.
const char * claim_notice() noexcept;

enum class Policy : uint8_t {
    Adaptive = 0,
    NoSkip = 1,
    FixedSkip = 2,
    RandomSkip = 3,
};

const char * policy_name(Policy policy) noexcept;
bool policy_is_control(Policy policy) noexcept;

enum class Status : int32_t {
    Ok = 0,
    NodataInvalidConfig = -1,
    NodataMissingSignal = -2,
    NodataNonFinite = -3,
    NodataOutOfRange = -4,
    NodataInvalidContext = -5,
    NodataInvalidLayerOrder = -6,
    NodataCalibrationInsufficient = -7,
    NodataCalibrationUncertified = -8,
    RedBudgetExhausted = -9,
    RedSkipCapExceeded = -10,
    RedTamperDetected = -11,
    RedCriticalViolation = -12,
};

const char * status_name(Status status) noexcept;
// Stable typed token: "OK[:detail]", "NODATA:<reason>", or "RED:<reason>".
const char * status_reason(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class Action : uint8_t {
    ExecuteLayer = 0,
    SkipLayer = 1,
    EarlyExit = 2,
};

const char * action_name(Action action) noexcept;

// All numeric fields must be present and finite. Ranges:
// hidden_norm >= 0, residual >= 0, entropy/margin/verifier/calibration in [0,1].
struct Signals {
    double hidden_norm = 0.0;
    bool hidden_norm_present = true;
    double residual = 0.0;
    bool residual_present = true;
    double entropy = 0.0;
    bool entropy_present = true;
    double margin = 0.0;
    bool margin_present = true;
    double verifier = 0.0;
    bool verifier_present = true;
    double calibration = 0.0;
    bool calibration_present = true;
};

struct SignalWeights {
    // Non-negative, not all zero. Combined score is normalized to [0,1].
    double hidden_norm = 0.10;
    double residual = 0.15;
    double entropy = 0.20;
    double margin = 0.20;
    double verifier = 0.20;
    double calibration = 0.15;

    // hidden_norm evidence = exp(-|norm - norm_reference| / norm_scale)
    // residual evidence   = 1 / (1 + residual / residual_scale)
    double norm_reference = 1.0;
    double norm_scale = 1.0;
    double residual_scale = 0.05;
};

struct ControllerConfig {
    Policy policy = Policy::Adaptive;

    // Calibrated risk threshold for entering skip mode. Hysteresis makes the
    // enter threshold lower and the stay threshold higher:
    //   enter = max_skip_risk - risk_hysteresis / 2
    //   stay  = max_skip_risk + risk_hysteresis / 2
    double max_skip_risk = 0.10;
    double min_skip_confidence = 0.85;
    double risk_hysteresis = 0.04;
    bool require_certified_calibration = true;

    // Bounded online logistic calibration.
    double calibration_learning_rate = 0.05;
    double calibration_grad_clip = 2.0;
    double calibration_slope_init = 5.0;
    double calibration_slope_min = 0.10;
    double calibration_slope_max = 16.0;
    double calibration_max_slope_step = 0.25;
    double calibration_bias_init = 0.0;
    double calibration_bias_min = -3.0;
    double calibration_bias_max = 3.0;
    double calibration_max_bias_step = 0.25;

    // Certification of the threshold from labeled observations.
    uint32_t min_calibration_samples = 64;
    uint32_t min_accepted_calibration_samples = 16;
    uint32_t max_calibration_samples = 2048;
    double min_calibration_coverage = 0.10;
    double calibration_risk_delta = 0.10;

    // Per-token skip budget, fraction cap, consecutive cap, and cooldown.
    uint32_t max_skips_per_token = 4;
    uint32_t max_consecutive_skips = 1;
    uint32_t skip_cooldown_layers = 1;
    double max_skip_fraction = 0.50;

    // Bounded per-token state table.
    uint32_t max_tracked_tokens = 4096;

    // Tail early exit (Adaptive only; stricter than ordinary skip).
    bool enable_early_exit = true;
    double early_exit_max_risk = 0.03;
    double early_exit_min_confidence = 0.97;
    uint32_t early_exit_min_remaining_layers = 1;

    // Protected layers (always execute). Duplicate entries are rejected.
    std::vector<uint32_t> critical_layers;

    // Score-blind controls.
    std::vector<uint32_t> fixed_skip_layers; // FixedSkip
    uint64_t random_skip_seed = 0x9E3779B97F4A7C15ULL; // RandomSkip
    double random_skip_probability = 0.25;

    SignalWeights weights{};
};

// Stable configuration failure token ("OK" or "NODATA:invalid-...").
const char * config_error(const ControllerConfig & cfg) noexcept;
bool config_valid(const ControllerConfig & cfg) noexcept;

// Signal validation (Ok or typed NODATA reason).
Status validate_signals(const Signals & signals) noexcept;

// Clamped combined evidence in [0,1]. Inputs should be validated first;
// nonfinite inputs defensively return NaN.
double evidence_score(const Signals & signals, const SignalWeights & weights) noexcept;
// Raw calibrated logit = slope * (evidence - 0.5) + bias.
double calibrated_logit(double evidence, double slope, double bias) noexcept;
// Logistic probability in [1e-6, 1 - 1e-6].
double sigmoid_clamped(double logit) noexcept;

enum class CalibrationStatus : int32_t {
    Ok = 0,
    InvalidConfig = -1,
    MissingSignal = -2,
    NonFinite = -3,
    OutOfRange = -4,
};

const char * calibration_status_reason(CalibrationStatus status) noexcept;

struct CalibrationSnapshot {
    uint32_t samples = 0;
    uint64_t updates = 0;
    uint32_t accepted_samples = 0;
    uint32_t errors_at_threshold = 0;
    uint32_t min_samples_required = 0;
    uint32_t min_accepted_required = 0;
    double slope = std::numeric_limits<double>::quiet_NaN();
    double bias = std::numeric_limits<double>::quiet_NaN();
    double empirical_risk_at_threshold = std::numeric_limits<double>::quiet_NaN();
    double risk_upper = std::numeric_limits<double>::quiet_NaN();
    double calibration_coverage = 0.0;
    bool certified = false;
};

// Per-(token, layer) request. `layer_count` is the total number of layers for
// the token. Calls for one token must have strictly increasing `layer` and a
// consistent `layer_count`.
struct StepContext {
    uint64_t token_id = 0;
    uint32_t layer = 0;
    uint32_t layer_count = 0;
    bool token_pinned = false;
    bool layer_critical = false;
};

struct Decision {
    uint32_t receipt_version = kReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    Status status = Status::NodataInvalidContext;
    std::string reason = "NODATA:invalid-context";
    Policy policy = Policy::Adaptive;
    Action action = Action::ExecuteLayer;

    uint64_t token_id = 0;
    uint32_t layer = 0;
    uint32_t layer_count = 0;
    bool token_pinned = false;
    bool layer_critical = false;
    bool skipped = false;              // action != ExecuteLayer
    bool early_exited = false;         // token is in an early-exited state
    bool fallback_full_compute = false; // rest of token must execute

    bool calibration_certified = false;
    uint32_t calibration_samples = 0;
    uint32_t calibration_accepted_samples = 0;
    uint32_t calibration_errors_at_threshold = 0;

    double evidence = std::numeric_limits<double>::quiet_NaN();
    double calibrated_risk = std::numeric_limits<double>::quiet_NaN();
    double calibrated_confidence = std::numeric_limits<double>::quiet_NaN();
    double empirical_risk = std::numeric_limits<double>::quiet_NaN();
    double risk_upper = std::numeric_limits<double>::quiet_NaN();
    double max_skip_risk = std::numeric_limits<double>::quiet_NaN();
    double enter_risk_threshold = std::numeric_limits<double>::quiet_NaN();
    double stay_risk_threshold = std::numeric_limits<double>::quiet_NaN();
    double min_skip_confidence = std::numeric_limits<double>::quiet_NaN();

    uint32_t skips_used = 0;
    uint32_t skips_remaining = 0;
    uint32_t layer_skip_cap = 0;
    uint32_t consecutive_skips = 0;
    uint32_t cooldown_remaining = 0;

    std::string input_sha256;
    std::string config_sha256;
    std::string receipt_sha256;
};

// Deterministic self-contained SHA-256 (lowercase hex, 64 chars).
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

std::string config_sha256(const ControllerConfig & cfg);
std::string step_sha256(const StepContext & context, const Signals & signals);
std::string decision_sha256(const Decision & decision);
// Ok or RedTamperDetected.
Status verify_decision(const Decision & decision) noexcept;
bool verify_decision_sha256(const Decision & decision) noexcept;

class LayerSkipController {
public:
    explicit LayerSkipController(ControllerConfig cfg = {});

    bool config_valid() const noexcept { return config_valid_; }
    const char * config_error() const noexcept { return config_error_; }
    const ControllerConfig & config() const noexcept { return cfg_; }
    const std::string & config_sha256() const noexcept { return config_sha256_; }

    // Add one labeled observation (correct = the layer was safe/complete under
    // the calibrated policy). Controls can still calibrate; they ignore it when
    // deciding. Invalid signals fail closed and leave state untouched.
    CalibrationStatus observe_calibration(const Signals & signals, bool correct);

    // Current calibrator state, refreshing threshold certification if dirty.
    CalibrationSnapshot calibration_snapshot();

    // Clear calibration observations and reset slope/bias to configured init.
    void reset_calibration() noexcept;
    // Clear per-token runtime state; calibration observations are preserved.
    void reset_runtime_state() noexcept;

    // Evaluate one layer step. Deterministic and fail-closed: errors never skip.
    Decision decide(const StepContext & context, const Signals & signals);

private:
    struct CalibrationSample {
        double evidence = 0.0;
        bool correct = false;
    };

    struct TokenState {
        uint32_t last_layer = 0;
        uint32_t layer_count = 0;
        bool has_last = false;
        bool full_compute = false;
        bool early_exited = false;
        bool in_skip_mode = false;
        uint32_t skips_used = 0;
        uint32_t consecutive_skips = 0;
        uint32_t cooldown_remaining = 0;
        uint64_t last_seq = 0;
    };

    ControllerConfig cfg_{};
    bool config_valid_ = true;
    const char * config_error_ = "OK";
    std::string config_sha256_;

    double slope_ = 5.0;
    double bias_ = 0.0;
    uint64_t calibration_updates_ = 0;
    std::vector<CalibrationSample> calibration_;
    bool calibration_dirty_ = true;

    bool has_calibration_cache_ = false;
    uint32_t accepted_samples_ = 0;
    uint32_t errors_at_threshold_ = 0;
    double empirical_risk_ = 1.0;
    double risk_upper_ = 1.0;
    double coverage_ = 0.0;
    bool certified_ = false;

    std::map<uint64_t, TokenState> tokens_;
    uint64_t seq_ = 0;

    void recompute_calibration();
    void ensure_calibration();
    uint32_t layer_skip_cap(uint32_t layer_count) const noexcept;
    bool critical_in_tail(uint32_t layer, uint32_t layer_count) const noexcept;
    bool fixed_skip_contains(uint32_t layer) const noexcept;
    bool random_skip_wants(uint64_t token_id, uint32_t layer) const noexcept;
    double calibrated_risk_for(double evidence) const noexcept;
    Decision make_error_decision(const StepContext & context, const Signals & signals,
                                 Status status) const;
    void fill_common(Decision & decision, const StepContext & context) const;
    void finalize(Decision & decision, const StepContext & context,
                  const Signals & signals) const;
};

// -----------------------------------------------------------------------------
// Synthetic matched evaluation (explicitly SYNTHETIC proxies, not live metrics).
// -----------------------------------------------------------------------------

struct SyntheticLayerEffect {
    uint32_t layer = 0;
    double compute_cost = 1.0;   // > 0
    double accuracy_gain = 0.01; // >= 0 added when executed
    double skip_penalty = 0.01;  // >= 0 subtracted when skipped
    bool critical = false;
};

struct SyntheticToken {
    uint64_t token_id = 0;
    bool pinned = false;
    // layers must be numbered 0..N-1 sequentially; signals.size() == layers.size().
    std::vector<SyntheticLayerEffect> layers;
    std::vector<Signals> signals;
};

struct SyntheticModel {
    double base_accuracy = 0.25;
    std::vector<SyntheticToken> tokens;
};

struct SyntheticMetrics {
    uint32_t receipt_version = kReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    Policy policy = Policy::Adaptive;
    Status status = Status::Ok;
    std::string reason = "OK";

    uint32_t tokens = 0;
    uint32_t total_layers = 0;
    uint32_t executed_layers = 0;
    uint32_t skipped_layers = 0;
    uint32_t early_exit_tokens = 0;
    uint32_t critical_layers = 0;
    uint32_t critical_executed = 0;
    uint32_t fallback_tokens = 0;
    uint32_t red_decisions = 0;
    uint32_t nodata_decisions = 0;

    double compute_cost = 0.0;
    double dense_compute_cost = 0.0;
    double compute_fraction = 0.0;
    double accuracy_proxy = 0.0;
    double no_skip_accuracy_proxy = 0.0;
    double accuracy_retention = std::numeric_limits<double>::quiet_NaN();

    std::string config_sha256;
    std::string receipt_sha256;
};

// Validate a synthetic model (Ok or typed NODATA/RED).
Status validate_synthetic_model(const SyntheticModel & model) noexcept;

// Runs the controller's configured policy over every token/layer and returns
// synthetic compute/accuracy proxies. Resets runtime token state first while
// preserving calibration. Never throws; errors return typed NODATA/RED.
SyntheticMetrics evaluate_synthetic_model(const SyntheticModel & model,
                                          LayerSkipController & controller);

std::string synthetic_metrics_sha256(const SyntheticMetrics & metrics);
// Ok or RedTamperDetected.
Status verify_synthetic_metrics(const SyntheticMetrics & metrics) noexcept;
bool verify_synthetic_metrics_sha256(const SyntheticMetrics & metrics) noexcept;

} // namespace layer_skip
} // namespace cyber_llama
