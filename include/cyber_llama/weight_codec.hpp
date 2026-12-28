// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module weight_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic weight-tensor codec prototype (clean-room, R164).
//
// Standalone, model-agnostic C++17 prototype for compressing weight matrices:
//   * a tensor descriptor (rows, cols, dtype, row-major layout) with explicit
//     shape/overflow/dtype guards;
//   * block quantization to int8 or int4, symmetric or asymmetric, with a
//     per-block scale (and per-block integer zero point for asymmetric), a
//     self-describing little-endian header, packed 4-bit nibbles and CRC32
//     header/data checksums;
//   * deterministic bounded-Jacobi low-rank SVD approximation with rank /
//     error-budget selection and an explicit RED when the budget is missed;
//   * dequantization plus relative-Frobenius / RMSE / MAE / max-abs error
//     metrics and an actual encoded-byte memory ratio;
//   * a comparison of direct block quantization against a rank-r factorization
//     whose two factors are themselves block-quantized ("int8+rank");
//   * a canonical JSON receipt bound by SHA-256.
//
// All arithmetic is classical scalar CPU logic. There is NO randomness, wall
// clock, filesystem, network, GPU, llama/ggml header or external dependency.
// No quantum, plasma or physical-spacetime claim is made. Test fixtures are
// SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace weight_codec {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHeaderBytes = 64u;
// Hard bounds keep every allocation and loop bounded.
inline constexpr uint64_t kHardMaxElements = 1ull << 24; // 16 Mi weights
inline constexpr uint32_t kHardMaxRank = 512u;
inline constexpr uint32_t kHardMaxBlockSize = 1u << 20;
inline constexpr uint32_t kHardMaxBlocks = 1u << 22;
inline constexpr uint64_t kHardMaxEncodedBytes = 1ull << 30;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note: synthetic/prototype scope, classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // A valid approximation that misses a pre-registered budget.
    RedErrorBudget = 1,
    NoDataEmptyTensor = -1,
    NoDataInvalidShape = -2,
    NoDataShapeOverflow = -3,
    NoDataUnsupportedDtype = -4,
    NoDataNonFinite = -5,
    NoDataInvalidConfig = -6,
    NoDataInvalidHeader = -7,
    NoDataChecksumMismatch = -8,
    NoDataTruncated = -9,
    NoDataOverflow = -10,
    NoDataRankOutOfRange = -11,
    NoDataNullBuffer = -12,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_red(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;

// ---------------------------------------------------------------------------
// Tensor descriptor
// ---------------------------------------------------------------------------

enum class DType : uint16_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
};

const char * dtype_name(DType dtype) noexcept;
uint32_t dtype_element_size(DType dtype) noexcept;

struct TensorDesc {
    uint32_t rows = 0;
    uint32_t cols = 0;
    DType dtype = DType::F32;
    bool row_major = true;
};

// rows * cols, saturating at UINT64_MAX on overflow; 0 for an empty shape.
uint64_t element_count(const TensorDesc & desc) noexcept;
// Validates non-empty shape, row-major layout, supported dtype and hard bounds.
Status validate_tensor_desc(const TensorDesc & desc,
                            std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Block quantization
// ---------------------------------------------------------------------------

enum class QuantScheme : uint16_t {
    Symmetric = 0,
    Asymmetric = 1,
};

const char * scheme_name(QuantScheme scheme) noexcept;

struct BlockQuantConfig {
    uint32_t bits = 8; // 4 or 8
    QuantScheme scheme = QuantScheme::Symmetric;
    uint32_t block_size = 32; // flattened row-major block, >= 1
};

// Self-describing container. `packed` holds one code per element for 8-bit and
// two 4-bit codes per byte (low nibble first) for 4-bit.
struct QuantizedTensor {
    TensorDesc desc;
    uint32_t bits = 8;
    QuantScheme scheme = QuantScheme::Symmetric;
    uint32_t block_size = 32;
    uint32_t num_blocks = 0;
    std::vector<float> scales;   // num_blocks
    std::vector<int32_t> zeros;  // num_blocks for asymmetric, empty otherwise
    std::vector<uint8_t> packed;
};

// Quantize `count` float32 elements. Never throws; malformed input fails closed.
Status quantize(const TensorDesc & desc, const float * data, size_t count,
                const BlockQuantConfig & config, QuantizedTensor * out,
                std::string * reason = nullptr);

// Dequantize back to float32. Structural mismatch is rejected.
Status dequantize(const QuantizedTensor & tensor, std::vector<float> * out,
                  std::string * reason = nullptr);

// Serialize with the self-describing header (magic "CYWC", version, codec kind,
// dtype, shape, bit width, scheme, block count, section lengths, CRC32 header
// and CRC32 data checksums).
Status serialize_quantized(const QuantizedTensor & tensor,
                           std::vector<uint8_t> * out,
                           std::string * reason = nullptr);

// Parse and verify a serialized container. Rejects truncation, trailing bytes,
// corrupt magic/version/header, checksum mismatch and inconsistent sections.
Status parse_quantized(const uint8_t * bytes, size_t size,
                       QuantizedTensor * out, std::string * reason = nullptr);

// Exact encoded size (header + scales + zeros + packed), 0 when inconsistent.
uint64_t quantized_encoded_bytes(const QuantizedTensor & tensor) noexcept;

struct MemoryReport {
    uint64_t raw_bytes = 0;
    uint64_t compressed_bytes = 0;
    double ratio = 0.0;          // compressed / raw
    double bits_per_weight = 0.0; // compressed * 8 / element count
};

MemoryReport quantized_memory(const QuantizedTensor & tensor) noexcept;

// ---------------------------------------------------------------------------
// Error metrics
// ---------------------------------------------------------------------------

struct ErrorMetrics {
    uint64_t compared = 0;
    double relative_frobenius = 0.0;
    double rmse = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    bool finite = true;
};

Status compute_error_metrics(const float * reference, const float * approx,
                             size_t count, ErrorMetrics * out,
                             std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Deterministic low-rank approximation (bounded cyclic Jacobi on the Gram
// matrix of the smaller dimension; no randomness, fixed sweep order).
// ---------------------------------------------------------------------------

struct LowRankConfig {
    uint32_t max_rank = 8;      // 1..kHardMaxRank
    double error_budget = 0.05; // relative Frobenius, finite in [0,1]
    uint32_t max_sweeps = 30;   // 1..200
    double jacobi_tolerance = 1.0e-12; // finite > 0
};

struct LowRankApprox {
    TensorDesc desc;
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    bool budget_met = false;
    uint32_t rank = 0;
    uint32_t max_rank_requested = 0;
    double error_budget = 0.0;
    // U is rows x rank row-major, Vt is rank x cols row-major,
    // singular_values holds all min(rows,cols) values in descending order.
    std::vector<float> u;
    std::vector<double> singular_values;
    std::vector<float> vt;
    ErrorMetrics metrics;
    uint32_t sweeps_used = 0;
    bool converged = false;
};

// Rank selection from singular values: smallest rank (0..max_rank) whose tail
// energy meets the budget. Returns Ok when met, RedErrorBudget otherwise.
Status select_rank(const std::vector<double> & singular_values,
                   uint32_t max_rank, double error_budget, uint32_t * rank,
                   double * relative_frobenius_error,
                   std::string * reason = nullptr);

Status low_rank_approximate(const TensorDesc & desc, const float * data,
                            size_t count, const LowRankConfig & config,
                            LowRankApprox * out, std::string * reason = nullptr);

Status reconstruct_low_rank(const LowRankApprox & approx,
                            std::vector<float> * out,
                            std::string * reason = nullptr);

MemoryReport low_rank_memory(const LowRankApprox & approx) noexcept;

// ---------------------------------------------------------------------------
// Direct quantization vs rank-r factorized quantization ("int8+rank")
// ---------------------------------------------------------------------------

struct CodecComparison {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    QuantizedTensor baseline_quantized;
    ErrorMetrics baseline_error;
    MemoryReport baseline_memory;
    LowRankApprox low_rank;
    QuantizedTensor factor_u_quantized;  // (rows x rank), scale folded in
    QuantizedTensor factor_vt_quantized; // (rank x cols)
    ErrorMetrics hybrid_error;
    MemoryReport hybrid_memory;
    bool hybrid_beats_baseline_error = false;
    bool hybrid_beats_baseline_memory = false;
};

Status compare_low_rank_plus_quant_vs_baseline(
    const TensorDesc & desc, const float * data, size_t count,
    const BlockQuantConfig & baseline_config, const LowRankConfig & low_rank_config,
    CodecComparison * out, std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Receipts
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data);

// SHA-256 of the canonical tensor preimage (descriptor plus little-endian f32
// bit patterns). Caller supplies a valid descriptor/count.
std::string tensor_sha256(const TensorDesc & desc, const float * data,
                          size_t count);

struct Receipt {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    std::string operation = "quantize-roundtrip";
    TensorDesc desc;
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    uint32_t bits = 0;
    QuantScheme scheme = QuantScheme::Symmetric;
    uint32_t block_size = 0;
    uint32_t rank = 0;
    uint32_t sweeps = 0;
    uint64_t compared = 0;
    double relative_frobenius = 0.0;
    double rmse = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    uint64_t raw_bytes = 0;
    uint64_t compressed_bytes = 0;
    double memory_ratio = 0.0;
    double bits_per_weight = 0.0;
    double control_relative_frobenius = 0.0;
    uint64_t control_compressed_bytes = 0;
    std::string input_sha256;
    std::string receipt_sha256;
};

// Canonical JSON preimage (all fields except receipt_sha256).
std::string canonical_receipt_json(const Receipt & receipt);
std::string compute_receipt_sha256(const Receipt & receipt);
// Verifies the digest, schema version, status/reason consistency and finite
// numeric fields.
bool verify_receipt(const Receipt & receipt, std::string * error = nullptr);

Receipt build_quant_receipt(const TensorDesc & desc, const float * data,
                            size_t count, const BlockQuantConfig & config,
                            const QuantizedTensor & quantized,
                            const std::vector<float> & dequantized);

Receipt build_low_rank_receipt(const TensorDesc & desc, const float * data,
                              size_t count, const LowRankConfig & config,
                              const LowRankApprox & approx);

Receipt build_comparison_receipt(const TensorDesc & desc, const float * data,
                                 size_t count,
                                 const BlockQuantConfig & baseline_config,
                                 const LowRankConfig & low_rank_config,
                                 const CodecComparison & comparison);

} // namespace weight_codec
} // namespace cyber_llama
