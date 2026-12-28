#pragma once

// -----------------------------------------------------------------------------
// Per-layer KV rotation / scale calibration and deterministic transform search.
//
// Given calibration KV blocks (layer, head, dim, values) this module searches a
// finite, explicit set of linear transforms and clipping policies to minimize
// the scalar-quantization error and the outlier ratio at a target bit width:
//
//   transforms (all built explicitly as dim x dim row-major matrices):
//     Identity          - matched uncalibrated control
//     Hadamard          - normalized Walsh-Hadamard (power-of-two dim)
//     BlockHadamard     - block-diagonal normalized Hadamard, block size b
//     RandomOrthogonal  - seeded uniform matrix, modified Gram-Schmidt with
//                         reorthogonalization and a canonical sign convention
//     GivensBlocks      - disjoint pair rotations by a fixed angle
//     ChannelScale      - per-channel diagonal scale smoothing, s_j derived
//                         from the calibration column RMS (geometric-mean 1)
//
//   clipping / scale policies: max-abs, abs-percentile, MSE-optimal clip ratio
//   (deterministic grid), each with a symmetric uniform quantizer at the target
//   bits and one scale per quantization block.
//
// Every candidate is measured end to end: forward transform, clip, quantize,
// dequantize, inverse transform, and the reconstruction error is accumulated in
// the ORIGINAL space. Reported metrics are relative Frobenius error, MAE, max
// abs error, outlier ratio (rotated coefficients above outlier_sigma * RMS) and
// saturation ratio (codes pinned at the quantizer limit).
//
// Selection is deterministic:
//   score = error_weight * rel_error + outlier_weight * outlier_ratio
//         + cost_weight * (transform_cost / dim)
// with a total lexicographic tie-break; the Pareto front over
// (rel_error, outlier_ratio) is returned alongside the best-score and
// minimum-error candidates. Identity and a fixed-seed random rotation are
// always evaluated as controls with the same clipping search.
//
// Orthogonality is verified from the matrix itself (max |M^T M - I|), and
// invertibility is verified for every kind (diagonal scales included). Forward
// then inverse is exact to floating-point tolerance.
//
// Serialization is canonical line-oriented text with a FNV-1a-64 checksum and a
// FIPS 180-4 SHA-256 digest; deserialization fails closed on malformed,
// truncated, unsupported-version or tampered input (typed NODATA/RED).
//
// Guarding: empty/no-data calibration -> NODATA:no-calibration; non-finite
// values, shape mismatch, bad config, oversized input -> typed RED reasons.
//
// Classical honesty: this is deterministic classical CPU numerical linear
// algebra and scalar quantization (C++17 standard library only). There is no
// quantum algorithm, no quantum speedup claim and no hardware claim. Test
// fixtures are SYNTHETIC: a green unit test is not a live-model quality claim.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvrot {

// Hard bounds for the prototype implementation.
constexpr uint32_t kMaxDim    = 256;      // dim x dim dense matrices
constexpr uint32_t kMaxElements = 1u << 22; // default calibration element cap
constexpr uint8_t  kMinBits   = 2;
constexpr uint8_t  kMaxBits   = 16;

// "classical-cpu-deterministic": no quantum algorithm is used.
const char * execution_class() noexcept;
// One-sentence scope statement with the explicit no-quantum and synthetic-data
// caveat.
const char * scope_note() noexcept;

// -----------------------------------------------------------------------------
// Deterministic hash primitives (self-contained, clean-room)
// -----------------------------------------------------------------------------

// FNV-1a 64-bit over [data, data + len). data may be null when len == 0.
uint64_t fnv1a64(const uint8_t * data, size_t len) noexcept;
uint64_t fnv1a64(const std::string & bytes) noexcept;

// FIPS 180-4 SHA-256 over [data, data + len). data may be null when len == 0.
void sha256(const uint8_t * data, size_t len, uint8_t out[32]);

// SHA-256 of the exact string bytes, as 64 lowercase hex characters.
std::string sha256_hex(const std::string & bytes);
// Lowercase hex of a 32-byte digest.
std::string digest_hex(const uint8_t digest[32]);

// -----------------------------------------------------------------------------
// Typed status: Ok -> "OK", no-data -> "NODATA:<reason>", rejected ->
// "RED:<reason>". A failure is never rendered as a zero, a pass or a guess.
// -----------------------------------------------------------------------------

enum class KvRotStatus : int32_t {
    Ok                    = 0,
    NoCalibration         = 1,  // NODATA:no-calibration
    NoCandidate           = 2,  // NODATA:no-candidate
    InvalidArgument       = -1, // RED:invalid-argument
    ShapeMismatch         = -2, // RED:shape-mismatch
    NonFiniteInput        = -3, // RED:non-finite-input
    InvalidConfig         = -4, // RED:invalid-config
    OverflowLimit         = -5, // RED:overflow-limit
    NotInvertible         = -6, // RED:not-invertible
    NonOrthogonal         = -7, // RED:non-orthogonal
    Malformed             = -8, // NODATA:malformed-serialization
    UnsupportedVersion    = -9, // NODATA:unsupported-version
    ChecksumMismatch      = -10, // RED:checksum-mismatch
    DigestMismatch        = -11, // RED:tamper-detected
    UnsupportedDimension  = -12, // RED:unsupported-dimension
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_rot_status_reason(KvRotStatus status) noexcept;
// Same token with a caller-supplied reason override (empty keeps the default).
std::string kv_rot_status_token(KvRotStatus status, const std::string & reason);
inline bool kv_rot_ok(KvRotStatus status) { return status == KvRotStatus::Ok; }

// -----------------------------------------------------------------------------
// Transforms
// -----------------------------------------------------------------------------

enum class TransformKind : uint8_t {
    Identity         = 0,
    Hadamard         = 1,
    BlockHadamard    = 2,
    RandomOrthogonal = 3,
    GivensBlocks     = 4,
    ChannelScale     = 5,
};

const char * transform_kind_name(TransformKind kind) noexcept;
bool transform_kind_from_name(const std::string & name, TransformKind & out) noexcept;
// True for every kind except ChannelScale (a diagonal, non-orthogonal scaling).
bool transform_is_orthogonal(TransformKind kind) noexcept;
// Nominal multiply-accumulate cost per element (identity 0, random dim, ...).
double transform_cost(TransformKind kind, uint32_t dim, uint32_t block_size) noexcept;

struct TransformSpec {
    TransformKind kind = TransformKind::Identity;
    uint32_t dim = 0;
    uint32_t block_size = 0; // BlockHadamard only
    uint64_t seed = 0;       // RandomOrthogonal only
    double   angle = 0.0;    // GivensBlocks only (radians)
    double   alpha = 0.0;    // ChannelScale only (smoothing exponent)
};

struct Transform {
    TransformSpec       spec;
    std::vector<double> matrix; // dim x dim row-major
    std::vector<double> scales; // ChannelScale diagonal (empty otherwise)
};

// Builds the explicit matrix. ChannelScale consumes `column_rms` (exactly
// `dim` finite, non-negative entries); every other kind ignores it. Fails
// closed with a typed status and an optional reason on bad dimensions,
// unsupported shapes or non-finite parameters.
KvRotStatus build_transform(const TransformSpec & spec,
                            const std::vector<double> & column_rms,
                            Transform & out,
                            std::string * reason = nullptr);

// Rebuilds a transform from a stored spec + scale vector (serialization path).
// For non-ChannelScale kinds `scales` must be empty; for ChannelScale it must
// hold exactly `dim` finite non-zero entries.
KvRotStatus restore_transform(const TransformSpec & spec,
                              const std::vector<double> & scales,
                              Transform & out,
                              std::string * reason = nullptr);

// max |M^T M - I| <= tol (orthogonal kinds; false for ChannelScale).
bool verify_orthogonality(const Transform & transform, double tol,
                          double * max_deviation = nullptr);

// max |M_inv M - I| <= tol, where M_inv is M^T for orthogonal kinds and the
// reciprocal diagonal for ChannelScale. Guards degenerate scales.
bool verify_invertibility(const Transform & transform, double tol,
                          double * max_deviation = nullptr);

// out = M * in for `n` values (n must be a positive multiple of dim). Fails
// closed on shape mismatch or non-finite input/output.
KvRotStatus apply_forward(const Transform & transform, const float * in, size_t n,
                          std::vector<float> & out, std::string * reason = nullptr);
// out = M_inv * in, the exact inverse of apply_forward up to float rounding.
KvRotStatus apply_inverse(const Transform & transform, const float * in, size_t n,
                          std::vector<float> & out, std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Calibration data
// -----------------------------------------------------------------------------

struct CalibrationBlock {
    uint32_t layer = 0;
    uint32_t head = 0;
    uint32_t dim = 0;
    // Row-major rows x dim values (values.size() % dim == 0). Every block in a
    // calibration set must share the same dim.
    std::vector<float> values;
};

struct LayerGroup {
    uint32_t layer = 0;
    std::vector<CalibrationBlock> blocks;
};

// Groups blocks by layer id, preserving first-seen layer order and the original
// per-layer block order (deterministic; callers run calibrate() per group).
std::vector<LayerGroup> group_by_layer(const std::vector<CalibrationBlock> & blocks);

// -----------------------------------------------------------------------------
// Clipping / scale policy
// -----------------------------------------------------------------------------

enum class ClipMode : uint8_t {
    MaxAbs     = 0, // clip at max |y|
    Percentile = 1, // clip at an abs percentile in [0, 1]
    MseOptimal = 2, // deterministic grid search for the minimum-MSE clip ratio
};

const char * clip_mode_name(ClipMode mode) noexcept;
bool clip_mode_from_name(const std::string & name, ClipMode & out) noexcept;

struct ClipPolicy {
    ClipMode mode = ClipMode::MseOptimal;
    double   percentile = 1.0; // Percentile only, in (0, 1]
};

bool clip_policy_valid(const ClipPolicy & policy) noexcept;

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

struct QuantMetrics {
    KvRotStatus status = KvRotStatus::NoCalibration;
    bool     measured = false;
    uint64_t elements = 0;
    uint64_t saturated = 0;
    uint64_t outliers = 0;
    double   rel_frobenius = 0.0;   // ||x - x_hat||_F / ||x||_F, original space
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   outlier_ratio = 0.0;   // outliers / elements (rotated coefficients)
    double   saturation_ratio = 0.0; // saturated / elements
};

// -----------------------------------------------------------------------------
// Search configuration
// -----------------------------------------------------------------------------

struct CalibrationConfig {
    uint8_t  target_bits = 4;    // [2, 16]
    uint32_t quant_block = 0;    // 0 = one block per row (dim); else divides dim
    // Explicit block-Hadamard sizes; empty = every power of two in [2, dim/2]
    // that divides dim.
    std::vector<uint32_t> block_hadamard_sizes;
    uint32_t random_seeds = 3;   // seeded random rotations in the search
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    uint64_t control_seed = 0xD1B54A32D192ED03ULL;
    std::vector<double> clip_percentiles = {1.0, 0.999, 0.995, 0.99};
    bool     include_mse_clip = true;
    double   scale_alpha = 1.0;  // ChannelScale exponent (also alpha/2 tried)
    double   givens_angle = 0.7853981633974483; // pi/4 (also angle/2 tried)
    double   outlier_sigma = 4.0;
    double   error_weight = 1.0;
    double   outlier_weight = 0.25;
    double   cost_weight = 0.002;
    double   orthogonality_tol = 1e-9;
    size_t   max_elements = kMaxElements;
};

bool calibration_config_valid(const CalibrationConfig & cfg) noexcept;

// -----------------------------------------------------------------------------
// Candidates and results
// -----------------------------------------------------------------------------

struct Candidate {
    TransformSpec       spec;
    std::vector<double> scales; // ChannelScale only
    ClipPolicy          clip;
    uint8_t             bits = 0;
    double              cost = 0.0;  // transform_cost(kind, dim, block)
    double              score = 0.0; // composite selection score
    QuantMetrics        metrics;
};

struct CalibrationResult {
    KvRotStatus status = KvRotStatus::NoCalibration;
    std::string reason = "no-calibration";
    std::string token = "NODATA:no-calibration";
    uint8_t  target_bits = 0;
    uint32_t dim = 0;
    uint32_t layers = 0; // distinct layer ids in the calibration set
    uint32_t heads = 0;  // distinct head ids in the calibration set
    uint64_t blocks = 0;
    uint64_t elements = 0;
    uint32_t candidates_evaluated = 0;
    Candidate best;            // best composite score
    Candidate min_error;       // minimum relative Frobenius error
    Candidate identity_control; // fixed identity transform, clip search
    Candidate random_control;   // fixed control_seed random rotation, clip search
    std::vector<Candidate> pareto; // non-dominated in (error, outlier ratio)
    uint64_t checksum = 0;      // FNV-1a 64 of the canonical body
    std::string digest;        // SHA-256 hex of body + checksum line
};

// Quantizes every row of every block through `transform`, clip policy and
// `bits`, and measures the reconstruction in the original space. `quant_block`
// is 0 (one block per row) or a divisor of dim. Returns a typed status inside
// the metrics (Ok only when measured).
QuantMetrics measure_quantization(const std::vector<CalibrationBlock> & blocks,
                                  const Transform & transform,
                                  const ClipPolicy & clip, uint8_t bits,
                                  uint32_t quant_block,
                                  double outlier_sigma = 4.0);

// Runs the deterministic search. On failure `out` is a typed NODATA/RED result
// (never a silent pass) and `out.token` renders the reason.
KvRotStatus calibrate(const std::vector<CalibrationBlock> & calibration,
                      const CalibrationConfig & cfg,
                      CalibrationResult & out);

// -----------------------------------------------------------------------------
// Canonical serialization / receipt
// -----------------------------------------------------------------------------
//
// Text layout (fixed order, %.17g numbers so doubles round-trip exactly):
//   fmt=kv_rotation_calibrator
//   version=1
//   status=<int> reason=<reason> token=<token>
//   ... scalar metadata ...
//   candidate=best|kind=...|...|scales=<count>[:v,...]|...
//   candidate=min_error|...
//   candidate=identity|...
//   candidate=random|...
//   checksum=<16 lowercase hex>
//   sha256=<64 lowercase hex>
//
// checksum = FNV-1a 64 over every byte before the checksum line; digest =
// SHA-256 over every byte before the sha256 line (checksum line included).
// Deserialization verifies both, the format/version, the status token
// consistency and every numeric field, failing closed with typed reasons.
KvRotStatus serialize_result(const CalibrationResult & result, std::string & text,
                             std::string & reason);
KvRotStatus deserialize_result(const std::string & text, CalibrationResult & out,
                               std::string & reason);

// Single deterministic receipt line: status token, target bits, dim, the
// selected transform, error/outlier/saturation metrics and the digest prefix.
std::string receipt_line(const CalibrationResult & result);

} // namespace kvrot
} // namespace cyber_llama
