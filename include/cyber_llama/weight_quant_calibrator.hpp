#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic activation-aware weight quantization / calibration
// prototype (R277).
//
// CLASSICAL ONLY: deterministic classical CPU numerical linear algebra and
// scalar affine quantization (C++17 standard library only). There is no
// quantum algorithm, no quantum speedup claim, no hardware claim, no runtime
// RNG, no wall-clock dependence, no llama/ggml dependency and no ABI/export
// change. All test fixtures are SYNTHETIC: a green unit test is not a live
// model accuracy, throughput or production call-path claim.
//
// What it does:
//   * accepts a row-major weight matrix W (rows = output channels, cols =
//     input features) and calibration activation samples X (samples x cols);
//   * computes the diagonal Hessian / importance weights
//     h_j = (1/N) * sum_s X[s,j]^2 and fails closed on missing, insufficient,
//     non-finite or all-zero calibration (typed NODATA / RED);
//   * implements methods:
//       RoundToNearest - naive per-row/block symmetric or asymmetric RTN with
//                        max-abs scale (activation-blind control);
//       UniformControl - one tensor-wide uniform max-abs scale (matched
//                        uniform quant control);
//       Awq            - activation-aware per-input-channel scaling derived
//                        from diagonal importance, s_j = (h_j/gmean)^alpha,
//                        deterministic grid over alpha and per-row/block clip
//                        ratio; selects the minimum diagonal-Hessian weighted
//                        reconstruction error;
//       Gptq           - GPTQ-like sequential column quantization with
//                        error compensation using a damped full activation
//                        Hessian inverse (diagonal fallback if Cholesky fails);
//                        per-row/block scale and deterministic clip search;
//   * supports symmetric and asymmetric 4-bit and 8-bit quantization;
//   * supports per-row (block_size == 0) and per-block (block_size divides
//     cols) scale/clipping, with deterministic clipping candidates;
//   * guarantees an exact reconstruction for degenerate constant / zero
//     groups, binds every result with FNV-1a-64 + FIPS 180-4 SHA-256 receipts
//     and canonical serialization, detects textual tamper and re-derivation
//     tamper, and offers `exact_fallback` so an activation-aware result never
//     exceeds the naive RTN calibration output error;
//   * measures output error on the supplied calibration samples
//     ||X W^T - X Wq^T||_F / ||X W^T||_F (synthetic calibration objective,
//     not a held-out live-model metric).
//
// Dequantization convention:
//   Weights are pre-scaled per input column by channel_scales[j]
//   (== 1.0 for every method except Awq). Each stored group has transformed-
//   space affine parameters (scale, offset) and integer codes:
//       w_transformed_dequant = code * scale + offset
//       w_original_dequant    = w_transformed_dequant / channel_scales[j]
//   Symmetric groups use offset == 0 and codes in [-(2^(b-1)-1), 2^(b-1)-1];
//   asymmetric groups use codes in [0, 2^b-1] with stored offset.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace weight_quant {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxRows = 1024u;
inline constexpr uint32_t kHardMaxCols = 1024u;
inline constexpr uint32_t kMaxGptqFeatures = 256u;
inline constexpr size_t kHardMaxElements = 1u << 22;
inline constexpr size_t kHardMaxSamples = 1u << 20;
inline constexpr double kMinClipRatio = 1e-6;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope label: synthetic prototype, classical CPU, no-quantum.
const char * claim_notice() noexcept;

// -----------------------------------------------------------------------------
// Deterministic hash primitives (self-contained, clean-room)
// -----------------------------------------------------------------------------

// FNV-1a 64-bit over [data, data + len). data may be null when len == 0.
uint64_t fnv1a64(const uint8_t * data, size_t len) noexcept;
uint64_t fnv1a64(const std::string & bytes) noexcept;

// SHA-256 of the exact string bytes, as 64 lowercase hex characters.
std::string sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Typed status: Ok -> "OK", no-data -> "NODATA:<reason>", rejected ->
// "RED:<reason>". A failure is never rendered as a zero, a pass or a guess.
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok                      = 0,
    NoCalibration           = 1,   // NODATA:no-calibration
    InsufficientCalibration = 2,   // NODATA:insufficient-calibration
    ZeroImportance          = 3,   // NODATA:zero-importance
    MalformedSerialization  = 4,   // NODATA:malformed-serialization
    UnsupportedVersion      = 5,   // NODATA:unsupported-version
    InvalidArgument         = -1,  // RED:invalid-argument
    ShapeMismatch           = -2,  // RED:shape-mismatch
    NonFiniteInput          = -3,  // RED:non-finite-input
    InvalidConfig           = -4,  // RED:invalid-config
    InvalidBits             = -5,  // RED:invalid-bits
    OverflowLimit           = -6,  // RED:overflow-limit
    ChecksumMismatch        = -7,  // RED:checksum-mismatch
    DigestMismatch          = -8,  // RED:tamper-detected
    TamperDetected          = -9,  // RED:tamper-detected
    InternalError           = -10, // RED:internal-error
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_reason(Status status) noexcept;
bool status_is_error(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// -----------------------------------------------------------------------------
// Methods and schemes
// -----------------------------------------------------------------------------

enum class Method : uint8_t {
    RoundToNearest = 0, // naive per-row/block RTN control (max-abs, no clip opt)
    UniformControl = 1, // per-tensor uniform scale control
    Awq            = 2, // activation-aware channel scaling + clip optimization
    Gptq           = 3, // sequential Hessian error compensation
};

const char * method_name(Method method) noexcept;
bool method_from_name(const std::string & name, Method & out) noexcept;
// True for activation-blind matched controls (RoundToNearest, UniformControl).
bool method_is_control(Method method) noexcept;

enum class Scheme : uint8_t {
    Symmetric = 0,
    Asymmetric = 1,
};

const char * scheme_name(Scheme scheme) noexcept;
bool scheme_from_name(const std::string & name, Scheme & out) noexcept;

// -----------------------------------------------------------------------------
// Inputs
// -----------------------------------------------------------------------------

// Row-major W: row i (output channel), column j (input feature).
struct WeightMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> values; // size == rows * cols
};

// Row-major calibration activations X: sample_count x features.
struct ActivationSamples {
    uint32_t features = 0;
    std::vector<float> values; // size == sample_count * features
};

struct QuantRequest {
    uint64_t layer = 0;
    uint64_t tensor_id = 0;
    WeightMatrix weights;
    ActivationSamples activations;
};

struct QuantConfig {
    uint8_t bits = 4;                    // 4 or 8 only
    Method method = Method::Awq;
    Scheme scheme = Scheme::Symmetric;
    // 0 => one group per row (all cols); otherwise must divide cols.
    uint32_t block_size = 0;
    // When false, activation-aware methods use clip ratio 1.0 only.
    bool optimize_clip = true;
    // Deterministic clip candidates, each finite in [kMinClipRatio, 1].
    std::vector<double> clip_candidates = {1.0, 0.995, 0.99, 0.98, 0.95};
    // AWQ alpha grid, each finite in [0, 1]; index 0 is the activation-blind
    // alpha=0 anchor when it is 0.
    std::vector<double> awq_alpha_candidates = {0.0, 0.25, 0.5, 0.75, 1.0};
    // Relative diagonal Hessian damping for GPTQ (a positive numerical floor
    // of 1e-6 is always applied).
    double gptq_damping = 0.01;
    // Calibration sample-count floor. Fewer => NODATA:insufficient-calibration.
    uint32_t min_calibration_samples = 4;
    // If an activation-aware result has higher calibration output error than
    // the naive RTN control, fall back to the RTN result and mark it.
    bool exact_fallback = true;
    // Element/calibration size cap (also bounded by kHardMaxElements).
    size_t max_elements = kHardMaxElements;
};

// Validates config plus the feature count (cols). Shape/calibration checks are
// performed by validate_request. On failure returns a typed status.
Status validate_config(const QuantConfig & cfg, uint32_t cols,
                       std::string * reason = nullptr) noexcept;
Status validate_request(const QuantRequest & req, const QuantConfig & cfg,
                        std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Diagonal Hessian / importance weights
// -----------------------------------------------------------------------------

struct DiagonalHessian {
    Status status = Status::Ok;
    std::string reason = "OK";
    uint32_t features = 0;
    uint32_t samples = 0;
    // h_j = (1/N) * sum_s X[s,j]^2, finite >= 0, length == features on Ok.
    std::vector<double> importance;
    double total_importance = 0.0;
};

// Missing/empty activations => NODATA:no-calibration. Non-finite => RED:non-
// finite-input. All-zero activations => NODATA:zero-importance.
Status compute_diagonal_hessian(const ActivationSamples & activations,
                                DiagonalHessian & out,
                                std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Quantization parameters / statistics / result
// -----------------------------------------------------------------------------

struct GroupParams {
    uint64_t element_start = 0; // flattened row-major start (inclusive)
    uint64_t element_end = 0;   // flattened row-major end (exclusive)
    uint32_t row = 0;           // owning row for per-row/block groups
    bool tensor_wide = false;   // true for UniformControl single global group
    uint8_t bits = 0;
    Scheme scheme = Scheme::Symmetric;
    double scale = 1.0;         // transformed-space affine scale (> 0)
    double offset = 0.0;        // transformed-space affine offset (0 if sym)
    double clip_ratio = 1.0;
    uint32_t clip_index = 0;
};

struct QuantStats {
    uint64_t elements = 0;
    uint32_t groups = 0;
    uint32_t exact_groups = 0;
    double relative_output_error = 0.0; // ||XW^T-XWq^T||_F / ||XW^T||_F
    double output_mse = 0.0;            // per output value mean squared error
    double relative_weight_error = 0.0; // ||W-Wq||_F / ||W||_F
    double weighted_error = 0.0;        // sum_j h_j * (W-Wq)^2
    double weighted_reference = 0.0;    // sum_j h_j * W^2
    double max_abs_weight_error = 0.0;
    uint32_t saturated_codes = 0;
    bool exact_reconstruction = false;  // every dequantized weight == original
};

struct QuantResult {
    uint32_t receipt_version = kReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    Status status = Status::Ok;
    std::string reason = "OK";
    std::string token = "OK";

    Method method = Method::Awq;
    Scheme scheme = Scheme::Symmetric;
    uint8_t bits = 0;
    uint32_t block_size = 0;
    uint64_t layer = 0;
    uint64_t tensor_id = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t samples = 0;

    double awq_alpha = 0.0;
    uint32_t awq_alpha_index = 0;
    bool used_exact_fallback = false;
    bool hessian_fallback = false;
    bool clip_optimized = false;

    QuantStats stats;
    // Per-input-channel pre-scale, length cols on Ok (all 1.0 except Awq).
    std::vector<double> channel_scales;
    // Diagonal Hessian importance, length cols on Ok.
    std::vector<double> diag_importance;
    std::vector<GroupParams> group_params;
    // Quantized integers, length rows*cols on Ok (row-major; empty after
    // deserialize, which restores calibration/receipt metadata only).
    std::vector<int32_t> codes;
    // Dequantized original-space weights, length rows*cols on Ok.
    std::vector<float> dequantized;

    std::string input_sha256;
    std::string calibration_sha256;
    std::string config_sha256;
    std::string params_sha256;
    std::string codes_sha256;
    std::string dequant_sha256;
    uint64_t checksum = 0; // FNV-1a 64 of canonical body
    std::string digest;    // SHA-256 hex of body + checksum line
};

// Deterministic single-shot quantization/calibration. Never throws; every
// refusal returns a typed non-Ok result with sealed receipt fields.
Status quantize(const QuantRequest & req, const QuantConfig & cfg,
                QuantResult & out) noexcept;

// Runs req/cfg plus matched RoundToNearest and UniformControl controls at the
// same bits/scheme/block_size and reports their synthetic calibration output
// errors. Gains are (control - method) / control when control > 0, else 0.
struct ControlComparison {
    Status status = Status::Ok;
    std::string reason = "OK";
    uint8_t bits = 0;
    Scheme scheme = Scheme::Symmetric;
    QuantResult method_result;
    QuantResult rtn_control;
    QuantResult uniform_control;
    double method_output_error = 0.0;
    double rtn_output_error = 0.0;
    double uniform_output_error = 0.0;
    double gain_vs_rtn = 0.0;
    double gain_vs_uniform = 0.0;
};

Status compare_controls(const QuantRequest & req, const QuantConfig & cfg,
                        ControlComparison & out,
                        std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Canonical serialization / receipt / tamper detection
// -----------------------------------------------------------------------------
//
// Canonical line-oriented text, fixed field order, %.17g numbers:
//   fmt=weight_quant_calibrator
//   version=1
//   status=<int> reason=<token> token=<token>
//   ... scalar metadata, stats, hashes, channel scales, diag lines, groups ...
//   checksum=<16 lowercase hex>   (FNV-1a 64 of every body byte)
//   sha256=<64 lowercase hex>     (SHA-256 of body + checksum line)
//
// serialize_result verifies that result.checksum/digest match the canonical
// fields (detecting in-memory field tamper) and emits the canonical text.
// deserialize_result verifies format/version/checksum/SHA and every field,
// failing closed with typed NODATA/RED reasons. verify_result re-derives the
// quantization from the request/config and reports RED:tamper on mismatch.
Status serialize_result(const QuantResult & result, std::string & text,
                        std::string * reason = nullptr) noexcept;
Status deserialize_result(const std::string & text, QuantResult & out,
                          std::string * reason = nullptr) noexcept;
Status verify_result(const QuantRequest & req, const QuantConfig & cfg,
                     const QuantResult & result,
                     std::string * reason = nullptr) noexcept;

// Single deterministic receipt line: status token, method, scheme, bits,
// output/weighted error, exact-fallback flag, checksum and digest prefix.
std::string receipt_line(const QuantResult & result);

} // namespace weight_quant
} // namespace cyber_llama
