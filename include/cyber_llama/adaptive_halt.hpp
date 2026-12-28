#pragma once

// -----------------------------------------------------------------------------
// Clean-room risk-controlled adaptive halting / confidence calibration
// prototype (R119).
//
// This is a purely CLASSICAL CPU, deterministic scalar prototype. There is no
// quantum algorithm, no quantum speedup claim, no random sampling, no wall
// clock and no llama/ggml dependency. It is model-agnostic control logic:
// callers supply already-produced scalar signals and (for calibration) boolean
// correctness labels.
//
// What it does:
//   * combines five bounded signals (entropy, margin, flatness, residual,
//     verifier agreement) into one raw evidence logit;
//   * fits an online logistic temperature + bias calibration with hard clip
//     bounds and bounded per-observation steps;
//   * selects a split-conformal / finite-sample risk threshold from a bounded
//     calibration buffer: empirical selective risk plus a Laplace-smoothed
//     finite-sample slack must stay below target_risk, with a coverage floor;
//   * abstains with typed NODATA when calibration is insufficient or no
//     threshold can be certified, and never fabricates a confidence value
//     (confidence fields are NaN and has_confidence is false);
//   * runs an e-process-inspired betting monitor over outcomes of accepted
//     decisions; a breach is sticky and forces abstention until reset;
//   * budgets residual hops: while risk exceeds target and hops remain, it
//     returns Continue with a bounded residual hop recommendation; at max_hops
//     it abstains rather than looping forever;
//   * provides matched UN-calibrated static controls (argmax margin and
//     entropy confidence) using the same inputs and target-risk gate;
//   * binds every decision to a deterministic SHA-256 receipt digest.
//
// Signal semantics (all must be finite; entropy/margin/flatness/verifier are
// normalized to [0,1], residual is >= 0):
//   entropy   lower is more confident
//   margin    higher is more confident (normalized top1-top2 margin)
//   flatness  lower is more confident (distribution flatness)
//   residual  lower is more converged (mapped through 1/(1+r/scale))
//   verifier  higher is more agreement; verifier_present=false is typed
//             absence and fails closed with NODATA, never a fake zero or one.
//
// The test fixture is synthetic/model-generated signal data. A green unit
// test here is not a live LLM accuracy claim and is not a production call path.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace adaptive_halt {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxHops = 16u;
inline constexpr uint32_t kHardMaxCalibrationSamples = 8192u;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * adaptive_halt_execution_class() noexcept;
// Human/audit label with the explicit no-quantum scope statement.
const char * adaptive_halt_claim() noexcept;

enum class Mode : int32_t {
    Calibrated = 0,          // online calibration + conformal risk + e-process
    UncalibratedArgmax = 1,  // matched static control: raw margin confidence
    UncalibratedEntropy = 2, // matched static control: raw 1-entropy confidence
};

const char * mode_name(Mode mode) noexcept;

enum class Status : int32_t {
    Ok = 0,
    Abstain = 1,
    NoDataInvalidConfig = -1,
    NoDataNonFinite = -2,
    NoDataOutOfRange = -3,
    NoDataVerifierAbsent = -4,
    NoDataCalibrationInsufficient = -5,
    NoDataNoSafeThreshold = -6,
    NoDataInvalidHop = -7,
};

const char * status_name(Status status) noexcept;
// Generic stable token: "OK", "ABSTAIN:policy" or "NODATA:<reason>".
const char * status_reason(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;

enum class DecisionKind : int32_t {
    Continue = 0,
    Halt = 1,
    Abstain = 2,
};

const char * decision_kind_name(DecisionKind kind) noexcept;

struct Signals {
    double entropy = 0.0;
    double margin = 0.0;
    double flatness = 0.0;
    double residual = 0.0;
    double verifier = 0.0;
    // Typed absence: false means no independent verifier signal was produced.
    bool verifier_present = false;
};

struct SignalWeights {
    // Applied to (1 - entropy), margin, (1 - flatness), residual quality,
    // and verifier respectively. Non-negative and not all zero.
    double entropy = 0.28;
    double margin = 0.24;
    double flatness = 0.14;
    double residual = 0.12;
    double verifier = 0.22;
    double residual_scale = 0.05; // > 0; residual quality = 1/(1+r/scale)
    double input_gain = 4.0;      // raw logit = gain * (score - 0.5)
};

struct ControllerConfig {
    Mode mode = Mode::Calibrated;

    uint32_t min_hops = 1;
    uint32_t max_hops = 4;

    // Selective-risk target: accept only while calibrated error risk is <= it.
    double target_risk = 0.10;
    // Finite-sample confidence slack; UCB uses sqrt(log(1/delta)/(2m)).
    double risk_delta = 0.10;

    uint32_t min_calibration_samples = 128;
    uint32_t min_accepted_samples = 8;
    uint32_t max_calibration_samples = 2048;
    // Minimum fraction of calibration samples that must be accepted for a
    // valid operating threshold.
    double min_calibration_coverage = 0.35;

    // Bounded online logistic calibration.
    double learning_rate = 0.05;
    double grad_clip = 4.0;
    double temperature_init = 1.0;
    double temperature_min = 0.25;
    double temperature_max = 4.0;
    double max_temperature_step = 0.05;
    double bias_init = 0.0;
    double bias_min = -2.0;
    double bias_max = 2.0;
    double max_bias_step = 0.05;

    // Residual hop budgeting when risk remains above target.
    double risk_reduction_per_hop = 0.05;

    // E-process-inspired risk monitor over accepted-decision outcomes.
    // Must satisfy 0 < e_lambda and e_lambda * target_risk < 1.
    double e_lambda = 2.0;
    double e_threshold = 20.0;

    SignalWeights weights{};
};

// Stable configuration failure token ("OK" or "NODATA:invalid-...").
const char * config_error(const ControllerConfig & cfg) noexcept;
bool config_valid(const ControllerConfig & cfg) noexcept;

// Signal validation (Ok or one of the NODATA reasons).
Status validate_signals(const Signals & signals) noexcept;

// Clamped raw signal score in [0,1] and raw logit. Inputs should be validated
// first; out-of-range values are defensively clamped / guarded by callers.
double raw_signal_score(const Signals & signals, const SignalWeights & weights) noexcept;
double raw_signal_logit(const Signals & signals, const SignalWeights & weights) noexcept;

enum class CalibrationStatus : int32_t {
    Ok = 0,
    IgnoredControl = 1,
    InvalidConfig = -1,
    NoDataNonFinite = -2,
    NoDataOutOfRange = -3,
    NoDataVerifierAbsent = -4,
};

struct CalibrationSnapshot {
    uint32_t samples = 0;
    uint64_t updates = 0;
    double temperature = std::numeric_limits<double>::quiet_NaN();
    double bias = std::numeric_limits<double>::quiet_NaN();
    bool threshold_valid = false;
    double threshold = 1.0;
    double threshold_risk_point = 1.0;
    double threshold_risk_upper = 1.0;
    double calibration_coverage = 0.0;
    double empirical_risk_at_threshold = 1.0;
    uint32_t accepted_calibration_samples = 0;
    uint32_t calibration_errors_at_threshold = 0;

    double e_value = 1.0;
    double log_e_value = 0.0;
    bool e_breached = false;
    uint64_t e_outcomes = 0;
    uint64_t e_errors = 0;
};

struct Decision {
    uint32_t receipt_version = kReceiptVersion;
    Mode mode = Mode::Calibrated;
    Status status = Status::NoDataInvalidConfig;
    DecisionKind kind = DecisionKind::Abstain;

    bool accepted = false;        // calibrated/raw risk gate passed
    bool halted = false;          // stop generation now with this answer
    bool abstained = true;        // withhold the answer
    bool risk_exceeds_target = false;
    bool has_confidence = false;  // false => numeric confidence fields are NaN
    bool confidence_is_calibrated = false;

    // Operative confidence. For controls it is explicitly uncalibrated and
    // confidence_is_calibrated=false; calibrated_confidence stays NaN.
    double confidence = std::numeric_limits<double>::quiet_NaN();
    double calibrated_confidence = std::numeric_limits<double>::quiet_NaN();
    // Raw signal diagnostics (not a confidence claim).
    double raw_logit = std::numeric_limits<double>::quiet_NaN();
    // Calibrated point risk and conservative upper risk (NaN when unavailable).
    double risk_point = std::numeric_limits<double>::quiet_NaN();
    double risk_upper = std::numeric_limits<double>::quiet_NaN();

    double target_risk = std::numeric_limits<double>::quiet_NaN();
    double threshold = std::numeric_limits<double>::quiet_NaN();
    double temperature = std::numeric_limits<double>::quiet_NaN();
    double bias = std::numeric_limits<double>::quiet_NaN();
    uint32_t calibration_samples = 0;
    uint64_t calibration_updates = 0;
    double calibration_coverage = std::numeric_limits<double>::quiet_NaN();
    double threshold_risk_upper = std::numeric_limits<double>::quiet_NaN();

    uint32_t hop = 0;               // 1-based completed hop index
    uint32_t min_hops = 0;
    uint32_t max_hops = 0;
    uint32_t hops_remaining = 0;
    uint32_t residual_hop_budget = 0; // recommended additional hops

    double e_value = std::numeric_limits<double>::quiet_NaN();
    bool e_breached = false;
    uint64_t e_outcomes = 0;
    uint64_t e_errors = 0;

    std::string reason; // stable typed token, e.g. "OK:halt", "ABSTAIN:calibrated-risk"
    std::string config_sha256;
    std::string receipt_sha256;
};

enum class OutcomeStatus : int32_t {
    Ok = 0,
    IgnoredControl = 1,
    IgnoredNotAccepted = 2,
    InvalidConfig = -1,
    InvalidDecision = -2,
};

class AdaptiveHaltController {
public:
    explicit AdaptiveHaltController(ControllerConfig cfg = {});

    bool config_valid() const noexcept { return config_valid_; }
    const char * config_error() const noexcept { return config_error_; }
    const ControllerConfig & config() const noexcept { return cfg_; }
    const std::string & config_sha256() const noexcept { return config_sha256_; }

    // Labeled online calibration observation. Updates temperature/bias by a
    // clipped bounded step and appends to the bounded calibration buffer.
    // Does not update the deployment e-process. Controls ignore this call.
    CalibrationStatus observe_calibration(const Signals & signals, bool correct);

    // Evaluate one completed hop (1-based). Deterministic and fail-closed.
    Decision decide(const Signals & signals, uint32_t hop);

    // Feed back the observed correctness of an accepted decision into the
    // e-process-inspired monitor. A tampered or mismatched decision is
    // rejected. Controls ignore this call.
    OutcomeStatus record_outcome(const Decision & decision, bool correct);

    // Current calibration / risk-monitor state (recomputes threshold if dirty).
    CalibrationSnapshot snapshot();

    // Clear only the e-process monitor (e.g. after an explicit operator
    // recalibration). Calibration state is preserved.
    void reset_risk_monitor() noexcept;

private:
    struct StoredSample {
        double raw_logit = 0.0;
        bool correct = false;
    };

    ControllerConfig cfg_{};
    bool config_valid_ = true;
    const char * config_error_ = "OK";
    std::string config_sha256_;

    double temperature_ = 1.0;
    double bias_ = 0.0;
    uint64_t calibration_updates_ = 0;
    std::vector<StoredSample> calibration_;
    bool calibration_dirty_ = true;

    // Cached calibration threshold state.
    bool threshold_valid_ = false;
    double threshold_ = 1.0;
    double threshold_risk_point_ = 1.0;
    double threshold_risk_upper_ = 1.0;
    double calibration_coverage_ = 0.0;
    double empirical_risk_at_threshold_ = 1.0;
    uint32_t accepted_calibration_samples_ = 0;
    uint32_t calibration_errors_at_threshold_ = 0;

    // E-process state.
    double log_e_ = 0.0;
    double e_value_ = 1.0;
    bool e_breached_ = false;
    uint64_t e_outcomes_ = 0;
    uint64_t e_errors_ = 0;

    void recompute_calibration();
    double calibrated_probability(double raw_logit) const noexcept;
    void update_e_process(bool correct) noexcept;
    OutcomeStatus record_outcome_impl(bool accepted, bool correct);
    void finalize_receipt(Decision & decision) const;
};

// Deterministic self-contained SHA-256 (lowercase hex, 64 chars).
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

// Canonical configuration digest and decision receipt helpers.
std::string config_sha256(const ControllerConfig & cfg);
std::string decision_sha256(const Decision & decision);
bool verify_decision_sha256(const Decision & decision);

} // namespace adaptive_halt
} // namespace cyber_llama
