#pragma once

// -----------------------------------------------------------------------------
// lora_delta.hpp - clean-room deterministic CPU LoRA / low-rank weight-delta
// codec, application and multi-adapter merge prototype (R171).
//
// Claims and boundaries:
//   * Pure classical CPU arithmetic (IEEE-754 double/f32/f16-emulation) using
//     the C++17 standard library only. No external libraries, no GPU, no
//     llama/ggml header dependency, no filesystem/network I/O, no randomness,
//     no wall clock, no quantum mechanism or speedup claim.
//   * The canonical wire format is a bounded binary envelope with a fixed
//     80-byte header, payload CRC-32, payload SHA-256 and header CRC-32. It is
//     integrity-checked, NOT signed/authenticated: a party able to rewrite the
//     bytes can also recompute the hashes. Rights are a policy label and are
//     default-deny (UnknownQuarantine); every apply/merge/export operation
//     requires Rights::Allowed.
//   * All descriptors, matrices, bases and test fixtures here are SYNTHETIC.
//     A green unit test is not a live model-accuracy or production call-path
//     claim.
//
// Math:
//   A is rank x cols (row-major), B is rows x rank (row-major).
//   delta = scale * (B * A), row-major rows x cols.
//   apply(Direction::Add)      -> base + delta
//   apply(Direction::Subtract) -> base - delta  (exact additive inversion)
//   merge sorts adapters by priority ascending (stable on input order), then
//   adds their deltas sequentially. Equal priority is allowed unless
//   MergeOptions::reject_priority_ties is set. Conflicting targets/shapes/
//   model ids/duplicate (adapter_id, adapter_version) identities fail RED.
//
// Integration seams (comments only; no edits to other lanes):
//   * adapter_runtime: use adapter_runtime's payload bytes / content hash as
//     the bounded byte store; this module supplies the tensor semantics,
//     delta application and merge order.
//   * weight_mobilizer: its Adapter intent rank/shape planning predicates can
//     gate Descriptor validation before a merge/apply call.
//   * llama-model-loader: after a GGUF tensor is materialized, map the named
//     tensor (tensor_name / layer) to a base vector, apply deltas with the
//     typed Status result, and keep the returned receipt alongside the load.
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace lora_delta {

inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHeaderBytes = 80u;
inline constexpr std::string_view kMagic = "CLLD";

// Hard ceilings (caller Limits may only tighten these).
inline constexpr uint32_t kHardMaxRank = 1024u;
inline constexpr uint32_t kHardMaxRows = 65536u;
inline constexpr uint32_t kHardMaxCols = 65536u;
inline constexpr uint64_t kHardMaxElements = 1ULL << 24;       // 16,777,216
inline constexpr size_t kHardMaxSerializedBytes = 64ULL << 20; // 64 MiB
inline constexpr size_t kHardMaxStringBytes = 1024u;
inline constexpr uint32_t kHardMaxMergeAdapters = 256u;
inline constexpr double kHardMaxAbsScale = 1.0e6;
inline constexpr double kHardMaxAbsAlpha = 1.0e6;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit synthetic/prototype/classical scope statement.
const char * scope_notice() noexcept;

// ---------------------------------------------------------------------------
// Typed status: OK / NODATA:<reason> / RED:<reason>
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoDataInvalidArgument = -1,  // NODATA:invalid-argument
    NoDataEmpty = -2,            // NODATA:empty
    NoDataNonFinite = -3,        // NODATA:non-finite
    NoDataUnsupportedDtype = -4, // NODATA:unsupported-dtype
    RedUnauthorized = -10,       // RED:unauthorized
    RedShapeMismatch = -11,      // RED:shape-mismatch
    RedRankInvalid = -12,        // RED:rank-invalid
    RedDimensionInvalid = -13,   // RED:dimension-invalid
    RedOverflow = -14,           // RED:overflow
    RedTamper = -15,             // RED:tamper
    RedTruncated = -16,          // RED:truncated
    RedMalformed = -17,          // RED:malformed
    RedConflict = -18,           // RED:conflict
    RedLimitExceeded = -19,      // RED:limit-exceeded
    RedUnsupportedVersion = -20, // RED:unsupported-version
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class DType : uint8_t {
    F32 = 0, // IEEE-754 binary32 wire elements
    F16 = 1, // IEEE-754 binary16 ("f16-ish") wire elements
};

const char * dtype_name(DType dtype) noexcept;

enum class Rights : uint8_t {
    UnknownQuarantine = 0, // default-deny
    Denied = 1,
    Allowed = 2,
};

const char * rights_name(Rights rights) noexcept;

struct Descriptor {
    std::string adapter_id;      // required, printable ASCII, bounded
    uint32_t adapter_version = 1u;
    std::string tensor_name;     // required, printable ASCII, bounded
    uint32_t layer = 0u;
    uint32_t rows = 0u;          // out dimension
    uint32_t cols = 0u;          // in dimension
    uint32_t rank = 0u;          // 1..min(rows, cols)
    double alpha = 1.0;          // retained LoRA alpha (finite, bounded)
    double scale = 1.0;          // explicit multiplier in delta = scale*B*A
    DType dtype = DType::F32;
    Rights rights = Rights::UnknownQuarantine; // default-deny
    std::string model_id;        // optional; non-empty values must agree on merge
    std::string provenance;      // required, printable ASCII, bounded
    int32_t priority = 0;        // merge order ascending, input order on ties
    std::vector<double> a;       // rank x cols, row-major
    std::vector<double> b;       // rows x rank, row-major
};

// Helper for explicit scale = alpha / rank. Returns false on invalid rank/alpha.
bool scale_from_alpha(double alpha, uint32_t rank, double * out_scale) noexcept;

struct Limits {
    uint32_t max_rank = 256u;
    uint32_t max_rows = 4096u;
    uint32_t max_cols = 4096u;
    uint64_t max_matrix_elements = 1ULL << 22; // per matrix and for base weights
    size_t max_serialized_bytes = 16ULL << 20;
    size_t max_id_bytes = 128u;
    size_t max_name_bytes = 256u;
    size_t max_model_id_bytes = 128u;
    size_t max_provenance_bytes = 512u;
    uint32_t max_merge_adapters = 64u;
    double max_abs_scale = 1.0e6;
    double max_abs_alpha = 1.0e6;
};

// Bounds validation (caller limits must be positive and within hard ceilings).
Status validate_limits(const Limits & limits, std::string * reason = nullptr);

// Structural validation: strings, dimensions, rank, scale, dtype, rights enum,
// matrix sizes and finiteness/representability. Rights::Allowed is enforced by
// compute/apply/merge/serialize/deserialize, not by this structural check.
Status validate_descriptor(const Descriptor & desc,
                           const Limits & limits = Limits{},
                           std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Digest primitives (self-contained, deterministic)
// ---------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t size, uint8_t out[32]);
std::string sha256_hex(const uint8_t * data, size_t size);
std::string sha256_hex(std::string_view data);
std::string hex_digest(const uint8_t digest[32]);
bool is_sha256_hex(std::string_view value) noexcept;

uint32_t crc32_bytes(const uint8_t * data, size_t size);
uint32_t crc32(std::string_view data);

// Deterministic binary16 helpers (round-to-nearest-even).
uint16_t double_to_f16_bits(double value, bool * overflow = nullptr) noexcept;
double f16_bits_to_double(uint16_t bits) noexcept;

// ---------------------------------------------------------------------------
// Receipt (canonical JSON + SHA-256)
// ---------------------------------------------------------------------------

struct Receipt {
    uint32_t version = kReceiptVersion;
    std::string operation;
    Status status = Status::NoDataInvalidArgument;
    std::string token;
    std::string adapter_id;
    std::string tensor_name;
    uint32_t layer = 0u;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t rank = 0u;
    uint32_t adapter_version = 0u;
    uint32_t adapter_count = 0u;
    uint32_t quant_bits = 0u;
    uint64_t elements = 0u;
    std::string payload_sha256;
    std::string artifact_sha256;
    std::string order_sha256;
    // Metric meanings: compute/apply/merge -> max |delta| in max_abs_delta;
    // quantize -> measured error in max_abs_error; compare -> max_abs_error is
    // quantized merge error and max_abs_delta is quantized-vs-exact error.
    // error_bound is the corresponding conservative bound.
    double max_abs_delta = 0.0;
    double max_abs_error = 0.0;
    double error_bound = 0.0;
    std::string canonical_json;
    std::string digest;
};

std::string canonical_receipt_json(const Receipt & receipt);
std::string compute_receipt_digest(const Receipt & receipt);
bool verify_receipt_digest(const Receipt & receipt) noexcept;

// ---------------------------------------------------------------------------
// Bounded canonical codec
// ---------------------------------------------------------------------------

struct EncodeResult {
    Status status = Status::NoDataInvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    std::vector<uint8_t> bytes;
    std::string payload_sha256;
    std::string artifact_sha256;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

struct DecodeResult {
    Status status = Status::NoDataInvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    Descriptor descriptor;
    std::string payload_sha256;
    std::string artifact_sha256;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

EncodeResult serialize_descriptor(const Descriptor & desc,
                                  const Limits & limits = Limits{});
DecodeResult deserialize_descriptor(const uint8_t * data, size_t size,
                                    const Limits & limits = Limits{});
DecodeResult deserialize_descriptor(const std::vector<uint8_t> & bytes,
                                    const Limits & limits = Limits{});

// ---------------------------------------------------------------------------
// Delta computation / application / exact additive inversion
// ---------------------------------------------------------------------------

struct ErrorBounds {
    double delta_abs_bound = 0.0;     // max per-element bound: |computed delta - exact|
    double operation_abs_bound = 0.0; // max per-element bound for applied output
};

struct DeltaResult {
    Status status = Status::NoDataInvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t rank = 0u;
    std::vector<double> delta; // row-major rows x cols
    double max_abs_delta = 0.0;
    double max_abs_error_bound = 0.0;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

DeltaResult compute_delta(const Descriptor & desc,
                          const Limits & limits = Limits{});

enum class Direction : int32_t {
    Add = 0,
    Subtract = 1,
};

const char * direction_name(Direction direction) noexcept;

struct ApplyResult {
    Status status = Status::NoDataInvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    Direction direction = Direction::Add;
    std::vector<double> weights; // base +/- delta, row-major
    std::vector<double> delta;   // computed delta, row-major
    ErrorBounds error_bounds;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

ApplyResult apply_delta(const std::vector<double> & base,
                        const Descriptor & desc,
                        Direction direction = Direction::Add,
                        const Limits & limits = Limits{});
// Subtract delta from an already transformed weight vector (inverse operation).
ApplyResult apply_inverse(const std::vector<double> & weights,
                          const Descriptor & desc,
                          const Limits & limits = Limits{});

// ---------------------------------------------------------------------------
// Multi-adapter merge with priority order and conflict detection
// ---------------------------------------------------------------------------

struct MergeOptions {
    bool reject_priority_ties = false; // equal priority => RED:conflict
};

struct MergeResult {
    Status status = Status::NoDataInvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t adapter_count = 0u;
    std::vector<uint32_t> applied_order; // input indices, priority ascending
    std::vector<double> delta;           // combined delta, row-major
    std::vector<double> weights;         // base + combined delta, row-major
    double max_abs_delta = 0.0;
    double error_bound = 0.0;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

MergeResult merge_adapters(const std::vector<double> & base,
                           const std::vector<Descriptor> & adapters,
                           const Limits & limits = Limits{},
                           const MergeOptions & options = MergeOptions{});

// ---------------------------------------------------------------------------
// Deterministic symmetric quantized-dequantized base control
// ---------------------------------------------------------------------------

struct QuantizedBase {
    Status status = Status::NoDataInvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t bits = 0u;
    bool per_row = true;
    std::vector<double> dequantized;
    std::vector<double> scales; // rows scales if per_row, else 1 scale
    double max_abs_error = 0.0;
    double error_bound = 0.0;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

// Symmetric uniform quantization per row (or per tensor when per_row=false),
// bits in {4, 8}: qmax = 2^(bits-1)-1, q = clamp(round_half_away(v/scale)),
// dequantized = q*scale, row scale = max|row|/qmax. No quantization when scale
// is zero (all-zero row stays exact zero).
QuantizedBase quantize_dequantize_base(const std::vector<double> & base,
                                       uint32_t rows,
                                       uint32_t cols,
                                       uint32_t bits = 8u,
                                       bool per_row = true,
                                       const Limits & limits = Limits{});

struct QuantizedComparison {
    Status status = Status::NoDataInvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t bits = 0u;
    bool per_row = true;
    uint32_t adapter_count = 0u;
    std::vector<uint32_t> applied_order;
    QuantizedBase quantized_base;
    MergeResult exact_merge;
    MergeResult quantized_merge;
    double base_quantization_max_abs_error = 0.0;
    double base_quantization_error_bound = 0.0;
    double exact_merge_max_abs_error = 0.0; // vs long-double reference
    double quantized_merge_max_abs_error = 0.0;
    double quantized_vs_exact_max_abs_error = 0.0;
    double delta_preservation_max_abs_error = 0.0;
    double delta_preservation_bound = 0.0;
    bool quantized_worse_than_exact = false;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

QuantizedComparison compare_merge_quantized_base(
        const std::vector<double> & base,
        const std::vector<Descriptor> & adapters,
        uint32_t bits = 8u,
        bool per_row = true,
        const Limits & limits = Limits{},
        const MergeOptions & options = MergeOptions{});

} // namespace lora_delta
} // namespace cyber_llama
