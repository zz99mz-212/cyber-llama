#pragma once

// Clean-room classical CPU compressed-domain attention / logit computation
// (R267 prototype).
//
// Computes attention logits, softmax probabilities and the weighted value
// output directly from compressed K/V factorizations without materializing the
// dense K or V matrices:
//
//   * Low-rank SVD factors: K = U diag(S) V^T (U [T,r], S [r], V^T [r,D]).
//       logits(q) = U * (S .* (V^T q))            O(r*(T+D)) per query
//       output(p) = (p^T U * S) * V^T             O(r*(T+Dv)) per query
//   * Tensor-train (TT) factors: 3-core matrix-product state for a K/V matrix
//     viewed as [d0, d1, cols], rows = d0*d1.
//       K[a,b,d] = sum_{p,q} G0[a,p] G1[p,b,q] G2[q,d]
//     Query contraction and probability contraction stay in the TT cores.
//   * Quantized rotated blocks: per-row feature blocks (power-of-two Hadamard
//     rotation, symmetric or asymmetric uniform codes 2..8 bits). A query is
//     rotated once per block; logits use code dots in the rotated domain. For
//     V, probabilities are contracted with codes in the rotated domain and a
//     single inverse rotation per query produces the output.
//       Adapter seam: `ca_parse_kvql_wire()` reads the existing KVQL wire
//       format (kv_quant_ladder) into this factor layout without linking it.
//
// Deterministic error bounds (worst-case, not measurements):
//   logit bound e_i:  scale * (||q_i||_2 * row_err_K + fp_slack)
//     (for quantized blocks: sum of per-block (scale/2) * ||q_rot_block||_1)
//   softmax L1 bound: 2 * (1 - exp(-2*e_i))   [TV <= 1 - exp(-2e), L1=2TV]
//   output L2 bound:  l1_probs * max_j ||Vhat_j||_2 + row_err_V + fp_slack
//   output abs bound: output L2 bound (L_inf <= L_2)
// All bounds are deterministic functions of the factor metadata and the query.
//
// Decompress-then-attend control:
//   `ca_attention_decompress_control()` fully reconstructs dense K/V from the
//   same factors and runs dense attention, reporting the materialized values,
//   bytes touched and ops so callers can compare against the direct path.
//   `ca_attention_exact_reference()` runs dense attention on caller-supplied
//   exact K/V for comparison.
//
// Guards / typed absence / integrity:
//   * all inputs must be finite, shapes/ranks/bit widths/bounds are validated
//     with overflow-safe multiplication and hard limits;
//   * softmax uses max-subtraction and rejects non-finite / non-positive
//     normalization sums;
//   * the layout carries a SHA-256 seal over all factor data and bounds;
//     attention verifies the seal and fails closed on tamper (`SealMismatch`);
//   * failures render "NODATA:<reason>" (unavailable/invalid shape/config) or
//     "RED:<reason>" (invalid argument/value, overflow, tamper, normalization);
//     success renders "OK". Failures never render as zero or a pass;
//   * results carry per-query bounds, deterministic SHA-256 digests of the
//     inputs/result arrays and a canonical receipt string + receipt SHA-256.
//
// Classical honesty: pure deterministic C++17 CPU numerical linear algebra.
// No quantum algorithm, no quantum speedup claim, no GPU/accelerator claim.
// Every in-tree fixture is SYNTHETIC; a passing unit test is a synthetic proof
// obligation, not a model-quality claim.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cattn {

// Hard guards (fixed, conservative for a prototype).
constexpr uint32_t kMaxRows           = 65536u;
constexpr uint32_t kMaxCols           = 65536u;
constexpr uint32_t kMaxQueries        = 4096u;
constexpr uint32_t kMaxRank           = 64u;
constexpr uint32_t kMaxBlockSize      = 4096u;
constexpr uint8_t  kMinQuantBits      = 2u;
constexpr uint8_t  kMaxQuantBits      = 8u;
constexpr uint64_t kMaxElements       = 1ull << 20; // 1,048,576 matrix entries
constexpr uint64_t kMaxQuantBlocks    = 1ull << 20;
constexpr uint64_t kMaxFactorValues   = 1ull << 24;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class CaStatus : int32_t {
    Ok                  = 0,
    NullPointer         = -1,
    InvalidArgument     = -2,
    EmptyInput          = -3, // NODATA
    ShapeMismatch       = -4, // NODATA
    InvalidConfig       = -5, // NODATA
    InvalidQuantBits    = -6, // NODATA
    UnsupportedFormat   = -7, // NODATA
    ShapeOverflow       = -8, // RED
    NonFiniteInput      = -9, // RED
    InvalidRank         = -10, // RED
    InvalidScale        = -11, // RED
    InvalidCode         = -12, // RED
    OverflowLimit       = -13, // RED
    TruncatedWire       = -14, // RED
    BadMagic            = -15, // RED
    UnsupportedVersion  = -16, // RED
    ChecksumMismatch    = -17, // RED
    MalformedWire       = -18, // RED
    UnsealedLayout      = -19, // RED
    SealMismatch        = -20, // RED
    NormalizationError  = -21, // RED
    NonFiniteOutput     = -22, // RED
    DecompressFailed    = -23, // RED
    DigestMismatch      = -24, // RED
};

// "OK" or "NODATA:<reason>" / "RED:<reason>".
const char * ca_status_reason(CaStatus status) noexcept;
const char * ca_status_reason(int32_t rc) noexcept;
inline bool ca_ok(CaStatus s) noexcept { return s == CaStatus::Ok; }

// Classical CPU execution-class tag and synthetic/no-quantum claim notice.
const char * ca_execution_class() noexcept;
const char * ca_claim_notice() noexcept;

// -----------------------------------------------------------------------------
// Deterministic hash primitives
// -----------------------------------------------------------------------------

uint64_t ca_fnv1a64(const uint8_t * data, size_t len) noexcept;
void     ca_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string ca_sha256_hex(const uint8_t * data, size_t len);

// -----------------------------------------------------------------------------
// Compressed matrix layouts
// -----------------------------------------------------------------------------

enum class MatrixKind : uint8_t {
    LowRank      = 0,
    TensorTrain  = 1,
    RotatedQuant = 2,
};

struct LowRankData {
    uint32_t rank = 0;
    // u: rows x rank (left singular vectors), s: rank (singular values >= 0),
    // vt: rank x cols (right singular vectors, row-major).
    std::vector<float> u;
    std::vector<float> s;
    std::vector<float> vt;
};

struct TtData {
    // rows = d0 * d1; cores: g0 [d0,r0], g1 [r0,d1,r1], g2 [r1,cols].
    uint32_t d0 = 0, d1 = 0;
    uint32_t r0 = 0, r1 = 0;
    std::vector<float> g0;
    std::vector<float> g1;
    std::vector<float> g2;
};

struct RotatedQuantData {
    uint32_t block_size  = 0;
    uint32_t padded_cols = 0;
    uint8_t  bits        = 0;
    bool     rotated     = true;
    bool     asymmetric  = false;
    // Per block (row-major over rows, then column blocks):
    // scale >= 0, offset (0 for symmetric), packed LSB-first codes.
    std::vector<float> scales;
    std::vector<float> offsets;
    std::vector<uint8_t> codes; // one packed block per block entry
};

struct CompressedMatrix {
    MatrixKind kind = MatrixKind::LowRank;
    uint32_t rows = 0;
    uint32_t cols = 0;
    LowRankData low_rank;
    TtData tt;
    RotatedQuantData quant;
    // Approximate reconstruction error bounds vs the source dense matrix.
    // Used for low-rank / TT; quantized blocks derive their bounds from the
    // per-block scales. All values must be finite and >= 0.
    double frobenius_error_bound = 0.0;
    double max_row_l2_error_bound = 0.0;
    double max_abs_error_bound = 0.0;
};

struct AttentionLayout {
    uint32_t tokens = 0;
    uint32_t dim_k  = 0;
    uint32_t dim_v  = 0;
    CompressedMatrix k;
    CompressedMatrix v;
    uint8_t seal_sha256[32] = {};
    std::string seal_sha256_hex;
};

struct AttentionConfig {
    // <= 0 (and 0 by default) selects 1/sqrt(dim_k). Otherwise must be finite
    // and > 0.
    double scale = 0.0;
};

// -----------------------------------------------------------------------------
// Factor construction / codec adapter
// -----------------------------------------------------------------------------

// Deterministic rank-r truncated SVD of a dense rows x cols matrix.
CaStatus ca_factor_low_rank(const float * dense, uint32_t rows, uint32_t cols,
                            uint32_t rank, CompressedMatrix & out);

// Deterministic TT decomposition of a dense rows x cols matrix reshaped to
// [d0=rows/d1, d1, cols] with bond ranks r0, r1.
CaStatus ca_factor_tt(const float * dense, uint32_t rows, uint32_t cols,
                      uint32_t d1, uint32_t rank0, uint32_t rank1,
                      CompressedMatrix & out);

// Deterministic quantized rotated-block encoding per row (blocks of
// block_size along columns, zero-padded tail). bits in [2,8]. Rotation
// requires block_size to be a power of two. When rotated is true (default
// via helper below) a normalized Walsh-Hadamard transform is applied per block.
CaStatus ca_factor_quant_rotated(const float * dense, uint32_t rows,
                                 uint32_t cols, uint32_t block_size,
                                 uint8_t bits, bool asymmetric,
                                 CompressedMatrix & out);

// Adapter for the existing KVQL wire format (kv_quant_ladder.hpp). Reads a
// flat rotated quantized-uniform wire whose blocks align row-wise
// (cols % block_size == 0) and fills a RotatedQuant matrix. Does not link the
// existing codec; validates magic/version/flags/lengths/checksum/code ranges.
CaStatus ca_parse_kvql_wire(const uint8_t * wire, size_t wire_len,
                            uint32_t rows, uint32_t cols,
                            CompressedMatrix & out);

// Validates K/V shapes and factor layouts, copies them into `out` and seals
// the layout with SHA-256 over all factor data/bounds.
CaStatus ca_build_layout(const CompressedMatrix & k, const CompressedMatrix & v,
                         AttentionLayout & out);

// Recomputes/updates the layout seal. Also used after intentional construction.
CaStatus ca_seal_layout(AttentionLayout & layout);

// True iff the layout structure is valid and its stored seal matches the
// recomputed SHA-256. `expected_hex` optional output of recomputed hex.
bool ca_verify_layout_seal(const AttentionLayout & layout,
                           std::string * expected_hex = nullptr);

// Full dense reconstruction of a compressed matrix (reference/control seam and
// decompress-then-attend). `out` is rows*cols row-major floats.
CaStatus ca_decompress_matrix(const CompressedMatrix & m,
                              std::vector<float> & out);

// -----------------------------------------------------------------------------
// Stats / bounds / receipts
// -----------------------------------------------------------------------------

struct AttentionStats {
    uint64_t factor_bytes_touched = 0;
    uint64_t dense_bytes_touched  = 0;
    uint64_t query_bytes_touched  = 0;
    uint64_t result_bytes_touched = 0;
    uint64_t total_bytes_touched  = 0;
    uint64_t mul_add_ops          = 0; // includes decompress ops for control
    uint64_t decompress_mul_add_ops = 0;
    uint64_t exp_ops              = 0;
    uint64_t code_unpack_ops      = 0;
    uint64_t kv_materialized_values = 0;
    bool     materialized_kv      = false;
    double   normalization_max_residual = 0.0;
};

struct AttentionResult {
    CaStatus status = CaStatus::InvalidArgument;
    std::string reason;
    std::string computation_mode; // "direct", "control", or "exact"
    uint32_t num_queries = 0;
    uint32_t tokens = 0;
    uint32_t dim_k = 0;
    uint32_t dim_v = 0;
    double scale = 0.0;
    // Row-major [num_queries x tokens] / [num_queries x dim_v] doubles.
    std::vector<double> logits;
    std::vector<double> probs;
    std::vector<double> output;
    // Per-query deterministic worst-case bounds.
    std::vector<double> logit_abs_error_bound;
    std::vector<double> prob_l1_error_bound;
    std::vector<double> output_l2_error_bound;
    std::vector<double> output_abs_error_bound;
    AttentionStats stats;
    std::string layout_seal_hex;
    std::string queries_sha256_hex;
    std::string logits_sha256_hex;
    std::string probs_sha256_hex;
    std::string output_sha256_hex;
    std::string bounds_sha256_hex;
    std::string receipt_canonical;
    std::string receipt_sha256_hex;
};

// -----------------------------------------------------------------------------
// Attention entry points
// -----------------------------------------------------------------------------

// Direct compressed-domain attention. Verifies the layout seal, computes
// logits/probs/output from K/V factors without materializing dense K/V.
CaStatus ca_attention(const float * queries, uint32_t num_queries,
                      const AttentionLayout & layout,
                      const AttentionConfig & config,
                      AttentionResult & out);

// Decompress-then-attend control over the same layout (materializes dense K/V).
CaStatus ca_attention_decompress_control(const float * queries,
                                         uint32_t num_queries,
                                         const AttentionLayout & layout,
                                         const AttentionConfig & config,
                                         AttentionResult & out);

// Exact dense attention reference on caller-supplied K/V (row-major
// tokens x dim_k / tokens x dim_v). Bounds are zero by definition.
CaStatus ca_attention_exact_reference(const float * queries,
                                      uint32_t num_queries,
                                      const float * dense_k,
                                      const float * dense_v,
                                      uint32_t tokens,
                                      uint32_t dim_k,
                                      uint32_t dim_v,
                                      const AttentionConfig & config,
                                      AttentionResult & out);

// Canonical single-line deterministic rendering of a successful result
// receipt, and digest verification against the stored arrays/layout/query.
std::string ca_receipt_canonical(const AttentionResult & result);
bool ca_verify_attention_receipt(const AttentionResult & result,
                                 const AttentionLayout & layout,
                                 const float * queries,
                                 uint32_t num_queries);

} // namespace cattn
} // namespace cyber_llama
