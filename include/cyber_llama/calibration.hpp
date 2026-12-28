#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic probability / confidence calibration prototype
// (R172).
//
// Classical scalar CPU only: no GPU, network, filesystem, wall clock, random
// sampling, model weights or llama/ggml dependency. Every fit is a fixed number
// of deterministic arithmetic steps, so identical inputs produce bit-identical
// parameters and digests.
//
// Provided:
//   * temperature scaling (golden-section line search on log temperature, NLL);
//   * Platt / logistic calibration (damped Newton on the logit feature);
//   * isotonic regression (pool-adjacent-violators, piecewise-linear apply);
//   * classwise / diagonal vector scaling for multiclass logits (deterministic
//     gradient descent, fixed step schedule, L2 anchor);
//   * NLL, Brier, ECE, MCE and reliability bins for binary and multiclass
//     probabilities;
//   * deterministic train/holdout splitting with explicit leakage rejection;
//   * finite / range / size guards and canonical serialisation with SHA-256 and
//     tamper detection;
//   * typed status: Ok -> "OBSERVED", NoData -> "NODATA:<reason>",
//     Rejected -> "RED:<reason>".
//
// No quantum algorithm or quantum speedup is claimed. The test fixture is
// SYNTHETIC; a green unit test is not a live-model accuracy claim and this
// module is not a production call path by itself.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace calibration {

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Human/audit label with the explicit no-quantum scope statement.
const char * scope_note() noexcept;

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(Status status) noexcept;
// "OBSERVED" | "NODATA:<reason>" | "RED:<reason>".
std::string status_token(Status status, const std::string & reason);

enum class CalibratorKind : int32_t {
    Identity = 0,     // matched uncalibrated control
    Temperature = 1,  // binary logit or multiclass logit temperature
    Platt = 2,        // logistic a*x + b on the binary logit
    Isotonic = 3,     // PAV piecewise-linear map
    Classwise = 4,    // diagonal vector scaling: w_k*z_k + b_k
};

const char * kind_name(CalibratorKind kind) noexcept;
bool kind_from_name(const std::string & name, CalibratorKind & out);

inline constexpr double kNoValue = std::numeric_limits<double>::quiet_NaN();
inline constexpr std::size_t kMaxSamples = 1u << 20;
inline constexpr uint32_t kMaxBins = 1000u;
inline constexpr uint32_t kMaxClasses = 4096u;
inline constexpr double kMaxAbsLogit = 1.0e6;
inline constexpr double kProbabilityEpsilon = 1.0e-12;

bool finite(double value) noexcept;
bool valid_probability(double value) noexcept;

// Lowercase hex SHA-256 of the exact input bytes.
std::string sha256_hex(const std::string & text);

struct ReliabilityBin {
    double lower = 0.0;
    double upper = 0.0;
    std::size_t count = 0;
    double mean_confidence = kNoValue;  // NaN when the bin is empty
    double accuracy = kNoValue;        // NaN when the bin is empty
};

struct Metrics {
    Status status = Status::NoData;
    std::string reason = "unset";
    std::size_t count = 0;
    double nll = kNoValue;
    double brier = kNoValue;
    double ece = kNoValue;
    double mce = kNoValue;
    double accuracy = kNoValue;        // top-1 accuracy for multiclass
    double mean_confidence = kNoValue;  // mean top-1 confidence for multiclass
    std::vector<ReliabilityBin> bins;
};

// Binary metrics: `probabilities[i]` is P(correct) and `correct[i]` is 0/1.
Metrics binary_metrics(const std::vector<double> & probabilities,
                       const std::vector<uint8_t> & correct, uint32_t bins);
// Multiclass metrics: each row must be a probability distribution.
Metrics multiclass_metrics(const std::vector<std::vector<double>> & probabilities,
                           const std::vector<uint32_t> & labels, uint32_t bins);

// Numerically stable softmax. Returns an empty vector for empty input and a
// vector of NaNs when the input is nonfinite or the normaliser degenerates.
std::vector<double> softmax(const std::vector<double> & logits);

struct Sample {
    double score = 0.0;   // predicted P(correct), must be in [0,1]
    uint8_t correct = 0;  // 0 or 1
};

struct MulticlassSample {
    std::vector<double> logits;
    uint32_t label = 0;
};

struct Split {
    std::vector<std::size_t> train;
    std::vector<std::size_t> holdout;
};

// Deterministic Fisher-Yates split (LCG seeded by `seed`). Guarantees at least
// one train and one holdout index when count >= 2. Both index lists are sorted.
Status make_split(std::size_t count, double holdout_fraction, uint64_t seed,
                  Split & out, std::string & reason);
// Rejects overlap (leakage), duplicates, out-of-range indices; requires both
// sides non-empty.
Status validate_split(const Split & split, std::size_t count, std::string & reason);

struct CalibrationParams {
    CalibratorKind kind = CalibratorKind::Identity;
    uint64_t train_samples = 0;
    double temperature = 1.0;
    double platt_a = 1.0;
    double platt_b = 0.0;
    uint32_t classes = 0;
    std::vector<double> iso_x;
    std::vector<double> iso_y;
    std::vector<double> class_weight;
    std::vector<double> class_bias;
    std::string digest;  // 64 lowercase hex chars when sealed
};

// Fill `digest` with the SHA-256 of the canonical parameter payload.
void seal(CalibrationParams & params);
// Canonical text form (stable key order, %.17g numbers) ending in the digest
// line. An unsealed parameter set serialises with an empty digest value.
std::string serialize(const CalibrationParams & params);
// Parses, verifies the digest (tamper -> Rejected) and validates the values.
Status deserialize(const std::string & text, CalibrationParams & out,
                   std::string & reason);

// Structural / finite / bounds / monotonicity checks (does not check digest).
Status validate_params(const CalibrationParams & params, std::string & reason);

// Binary probability apply. `out` is NaN on failure.
Status apply(const CalibrationParams & params, double probability, double & out,
             std::string & reason);
// Multiclass logits apply (softmax of the scaled logits). `out` is empty on
// failure.
Status apply_logits(const CalibrationParams & params,
                    const std::vector<double> & logits,
                    std::vector<double> & out, std::string & reason);

struct FitOptions {
    CalibratorKind kind = CalibratorKind::Temperature;
    double holdout_fraction = 0.25;
    uint64_t split_seed = 0x9E3779B97F4A7C15ULL;
    uint32_t bins = 10;
    double min_temperature = 0.05;
    double max_temperature = 20.0;
    uint32_t max_iterations = 200;
    double l2 = 1.0e-3;
};

struct FitReport {
    Status status = Status::NoData;
    std::string reason = "unset";
    CalibrationParams params;
    Split split;
    Metrics train_uncalibrated;
    Metrics train_calibrated;
    Metrics holdout_uncalibrated;
    Metrics holdout_calibrated;
};

// Fit on the deterministic train split, report matched uncalibrated and
// calibrated metrics on both train and holdout. The holdout is never used to
// choose parameters.
FitReport fit_binary(const std::vector<Sample> & samples,
                     const FitOptions & options);
FitReport fit_multiclass(const std::vector<MulticlassSample> & samples,
                         const FitOptions & options);

}  // namespace calibration
}  // namespace cyber_llama
