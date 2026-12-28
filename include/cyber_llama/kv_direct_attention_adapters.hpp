#pragma once

// -----------------------------------------------------------------------------
// Direct compressed-domain attention / dot adapters for the shipped KVMP and
// KVRE KV wires (R326).
//
// Purely CLASSICAL CPU numerical code (C++17 standard library only). No
// quantum algorithm, quantum speedup, GPU or accelerator claim is made. All
// fixtures shipped in-tree are SYNTHETIC; captured model KV is only ever read
// from an external read-only path and is labelled OBSERVED-CAPTURED.
//
// What this adds
// --------------
// `kv_mixed_precision_codec` (KVMP) and `kv_rot_entropy_codec` (KVRE) both
// store rotated, per-block scaled integer codes (plus exact f32 outliers / raw
// lanes). Their public API is encode/decode: attention over them has to fully
// reconstruct dense f32 K/V first. This adapter parses the same sealed wires
// READ-ONLY into factor/code views and scores queries directly against the
// packed codes, scales and outliers:
//
//   H is the normalized Walsh-Hadamard matrix of one block/tile. It is
//   symmetric and orthogonal (H^T H = I), so for a reconstructed block
//   r = H(s * c) (s = per-block scale, c = integer codes)
//
//       q . r = (H q) . (s * c) = s * ((H q) . c)
//
//   so the query is rotated once per block (O(n log n), amortized over every
//   KV row) and each KV block costs one integer code dot plus corrections.
//   The KV block is never expanded into an f32 matrix.
//
//   * KVMP: per-tile ladder {2,3,4,5,6,8,raw32} plus the opt-in v2 rungs
//     {10,12,16}, Rice-packed tiles, fp16 scales, packed widths, scale
//     elision and the whole-buffer raw lane. Full tiles are rotated, partial
//     tiles are not; both rules are mirrored exactly for v1 and v2 wires.
//   * KVRE: per-row fixed/adaptive bit widths, fp16 or row-log8 scales,
//     symmetric/asymmetric codes, exact f32 outlier coefficients, entropy
//     (RLE / canonical Huffman) rows, raw rows and the lossless raw lane.
//
// Value output uses linearity too: with p the softmax probabilities,
//   sum_j p_j H(coeff_j) = H(sum_j p_j coeff_j)
// so the weighted code sum is accumulated in the rotated domain and a single
// inverse rotation per block produces the output block.
//
// Deterministic error bounds (worst case, never a measurement)
// ------------------------------------------------------------
// For a quantized coefficient with step `scale`, the encoder guarantee is
//   |x - c * scale| <= scale / 2            (round to nearest, clamp at qmax)
//   |scale - fp16(scale)| <= scale * 2^-11  (binary16 rounding)
// so per-code |x - c * s_hat| <= eps with
//   eps = scale * (0.5 + qmax * 2^-10)  [+ |offset| * 2^-10 for asymmetric]
// and the logit error of one block is bounded by
//   eps * min(||q_rot||_1, sqrt(n) * ||q_rot||_2)
// (Cauchy-Schwarz; ||H q||_2 = ||q||_2). Exact f32 outlier coefficients add
// |q_i| * |v| * 2^-24. Raw tiles/rows/lanes contribute zero.
// Softmax: with e the max logit bound, ||p - p'||_1 <= 2 (1 - exp(-2e)).
// Output: ||out - out'||_2 <= ||p - p'||_1 * max_j ||V_j||_2 + max_j err(V_j).
// Row-log8 KVRE scales are NOT bounded: the wire only stores the grid scale,
// not the pre-quantization block range, so the bound is typed NODATA there
// (the direct score itself is still computed).
//
// Guards / typed absence / integrity
// ----------------------------------
// Parsing validates magic, version, flags, reserved fields, exact section
// sizes, hard limits, geometry, metadata (RLE widths, scales, bit maps,
// outlier maps), code ranges, zero padding, FNV-1a checksum and the SHA-256
// trailer before any view is exposed. Tampered wires fail closed
// (`ChecksumMismatch` / `DigestMismatch`), they never silently fall back.
// `fallback_to_decode` only applies when the wire is VALID but the caller
// disallows a feature the direct path would otherwise handle (entropy rows,
// outliers, asymmetric blocks, log8 scales, raw rows); the fallback runs the
// shipped decoder and dense attention and is reported as such.
// Failures render "OK", "NODATA:<reason>" or "RED:<reason>"; nothing silently
// succeeds or zeroes.
//
// Honest negatives
// ----------------
// The direct path has the SAME accuracy as decode-then-attend: it reads the
// same codes, it does not recover information the codec dropped. The bounds
// above are worst-case and typically very loose. Header and outlier metadata
// can dominate for short rows. A non-power-of-two block size is only legal for
// KVRE without rotation; KVMP always requires power-of-two tiles.
//
// KVRE pads every block to `block_size`, so a degenerate narrow-width wire can
// code far more values than it stores elements. The shipped decoder streams one
// row at a time; this adapter keeps row views, so it additionally caps the
// total padded code values at 4 * max_elements (`GuardViolation` beyond).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvdirect {

// Conservative guards for this prototype.
constexpr uint32_t kMaxQueries    = 4096u;
constexpr uint64_t kMaxElements   = 1ull << 24;   // 16,777,216 values
constexpr uint64_t kMaxWireBytes  = 256ull << 20; // 256 MiB

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class DirectStatus : int32_t {
    Ok                 = 0,
    InvalidArgument    = -1,  // RED
    EmptyInput         = -2,  // NODATA
    ShapeMismatch      = -3,  // NODATA
    NonFiniteInput     = -4,  // RED
    UnsupportedFormat  = -5,  // NODATA
    UnsupportedFeature = -6,  // NODATA
    TooManyQueries     = -7,  // NODATA
    FallbackRequired   = -8,  // NODATA (internal signal surfaced by options)
    FallbackFailed     = -9,  // RED
    UnsupportedVersion = -10, // NODATA (shipped decoder rejects it too)
    TruncatedWire      = -11, // RED
    BadMagic           = -12, // RED
    MalformedHeader    = -13, // RED
    ChecksumMismatch   = -14, // RED
    DigestMismatch     = -15, // RED
    MalformedPayload   = -16, // RED
    NonCanonical       = -17, // RED
    GuardViolation     = -18, // RED
    TrailingBytes      = -19, // RED
    DecodeRange        = -20, // RED
    DecodeOverflow     = -21, // RED
    NormalizationError = -22, // RED
    NonFiniteOutput    = -23, // RED
    InternalError      = -24, // RED
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * direct_status_reason(DirectStatus status) noexcept;
inline bool direct_ok(DirectStatus status) noexcept { return status == DirectStatus::Ok; }

enum class DirectFormat : uint8_t {
    Kvmp = 0,
    Kvre = 1,
};

const char * direct_format_name(DirectFormat format) noexcept;

// Classical CPU execution-class tag and claim notice.
const char * direct_execution_class() noexcept;
const char * direct_claim_notice() noexcept;

// -----------------------------------------------------------------------------
// Digest primitives (self-contained; used by receipts and wire verification)
// -----------------------------------------------------------------------------

uint64_t direct_fnv1a64(const uint8_t * data, size_t len) noexcept;
void     direct_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept;
std::string direct_sha256_hex(const void * data, size_t len);

// -----------------------------------------------------------------------------
// Parse options / receipts
// -----------------------------------------------------------------------------

struct ParseOptions {
    uint64_t max_elements  = kMaxElements;
    uint64_t max_wire_bytes = kMaxWireBytes;
    bool verify_checksum   = true;
    bool verify_digest     = true;
};

struct WireReceipt {
    DirectFormat format = DirectFormat::Kvmp;
    uint64_t wire_bytes = 0;
    uint64_t elements = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t blocks = 0;
    uint32_t raw_tiles_or_rows = 0;
    uint32_t entropy_rows = 0;
    uint32_t outlier_blocks = 0;
    bool rotated = false;
    bool raw_lane = false;
    std::string wire_sha256;   // lowercase hex SHA-256 over the wire bytes
    std::string canonical;     // deterministic one-line receipt
    std::string receipt_sha256; // SHA-256 over `canonical`
};

// -----------------------------------------------------------------------------
// Query plan: rotate the query once per block, reuse for every KV row
// -----------------------------------------------------------------------------
//
// `rotated` is H applied to each power-of-two block of the zero-padded query
// (blocks * block_size floats). It is empty when `is_rotated` is false.

struct QueryPlan {
    std::vector<float>  query;   // original query (dim values)
    std::vector<float>  rotated; // H(query) per block, blocks * block_size
    uint32_t            dim        = 0;
    uint32_t            block_size = 0;
    uint32_t            blocks     = 0;
    bool                is_rotated = false;
    DirectStatus        status     = DirectStatus::Ok;
};

DirectStatus plan_query(const float * query, uint32_t dim, uint32_t block_size,
                        bool rotate, QueryPlan & out);

// -----------------------------------------------------------------------------
// KVMP read-only view
// -----------------------------------------------------------------------------
//
// One entry per tile in wire order (row-major: row, then tile within row).
// `codes` holds the decoded signed integer codes (empty for raw32 tiles, whose
// exact f32 values stay in the wire payload and are read in place).

struct KvmpTileView {
    uint32_t base   = 0; // element index in the logical rows x row_width matrix
    uint32_t count  = 0; // logical values in this tile
    uint8_t  level  = 0; // 0..6 = v1 ladder (6 = raw32); 7..9 = v2 w10/w12/w16
    uint8_t  bits   = 0;
    bool     rice   = false;
    bool     rotated = false; // full tile AND wire rotated flag
    bool     raw    = false;
    float    scale  = 0.0f;
    uint64_t payload_offset = 0; // into the KVMP payload section
    uint32_t payload_bytes  = 0;
    std::vector<int32_t> codes;
};

struct KvmpView {
    DirectFormat format = DirectFormat::Kvmp;
    const uint8_t * wire = nullptr;
    size_t wire_len = 0;
    bool rotated = false;
    bool raw_lane = false;
    bool rice_used = false;
    bool tile_bound_flag = false;
    uint32_t tile_size = 0;
    uint32_t rows = 0;
    uint32_t row_width = 0;
    uint32_t tiles_per_row = 0;
    uint64_t elements = 0;
    uint64_t tiles = 0;
    uint64_t meta_bytes = 0;
    uint64_t payload_bytes = 0;
    uint32_t raw_tiles = 0;
    uint32_t rice_tiles = 0;
    std::vector<KvmpTileView> tile;
};

DirectStatus parse_kvmp(const uint8_t * wire, size_t wire_len,
                        const ParseOptions & options, KvmpView & out,
                        std::string * reason = nullptr);

DirectStatus kvmp_receipt(const KvmpView & view, WireReceipt & out);

// -----------------------------------------------------------------------------
// KVRE read-only view
// -----------------------------------------------------------------------------
//
// `row` mirrors the per-row payload structure. `codes` holds the raw code
// symbols (bpr * block_size per quantized row); scales/offsets/outliers are
// kept as metadata. Raw rows keep their exact f32 values in the wire payload.

struct KvreBlockView {
    uint8_t bits = 0;
    double  scale = 0.0;
    double  offset = 0.0;
    int32_t outlier_index = -1;
    float   outlier_value = 0.0f;
};

struct KvreRowView {
    uint8_t tag = 0;
    bool raw = false;
    bool entropy = false;
    bool outlier = false;
    bool rle = false;
    bool huffman = false;
    uint64_t raw_offset = 0;    // payload offset of the exact f32 row (raw rows)
    uint64_t code_bytes = 0;
    uint64_t meta_bytes = 0;
    std::vector<KvreBlockView> block;
    std::vector<uint8_t> codes;
};

struct KvreView {
    DirectFormat format = DirectFormat::Kvre;
    const uint8_t * wire = nullptr;
    size_t wire_len = 0;
    bool rotate = false;
    bool asymmetric = false;
    bool adaptive = false;
    bool lossless_raw = false;
    bool entropy_allowed = false;
    bool outlier_allowed = false;
    bool scale_log8 = false;
    bool row_raw_allowed = false;
    uint8_t min_bits = 0;
    uint8_t max_bits = 0;
    uint32_t block_size = 0;
    uint32_t width = 0;
    uint32_t rows = 0;
    uint32_t blocks_per_row = 0;
    uint32_t total_blocks = 0;
    uint64_t elements = 0;
    uint64_t payload_bytes = 0;
    uint32_t entropy_rows = 0;
    uint32_t rle_rows = 0;
    uint32_t huffman_rows = 0;
    uint32_t outlier_blocks = 0;
    uint32_t raw_rows = 0;
    std::vector<KvreRowView> row;
};

DirectStatus parse_kvre(const uint8_t * wire, size_t wire_len,
                        const ParseOptions & options, KvreView & out,
                        std::string * reason = nullptr);

DirectStatus kvre_receipt(const KvreView & view, WireReceipt & out);

// -----------------------------------------------------------------------------
// Bound / stats accounting
// -----------------------------------------------------------------------------

struct CodeDotBound {
    double abs_bound = 0.0; // worst-case |direct - exact|
    double quant_term = 0.0;
    double l1_term = 0.0;
    double l2_term = 0.0;
    double fp_slack = 0.0;
    double eps_max = 0.0;
    uint32_t blocks = 0;
    uint32_t blocks_exact = 0;
    bool available = true;              // false => typed NODATA below
    DirectStatus bound_status = DirectStatus::Ok;

    void add(const CodeDotBound & other);
};

struct CodeDotStats {
    uint64_t code_bytes = 0;   // packed code bytes touched
    uint64_t meta_bytes = 0;   // scale/offset/outlier bytes touched
    uint64_t int_macs = 0;     // code * query multiply-accumulates
    uint64_t unpack_ops = 0;   // codes unpacked
    uint64_t mul_add_ops = 0;  // all multiply-accumulates (code + correction)
    uint64_t materialized_values = 0; // f32 KV values materialized (0 = direct)
    uint32_t blocks_direct = 0;
    uint32_t blocks_exact = 0;
};

// One query against every row of a KVMP/KVRE view: `out[t]` = q . row_t.
// `bounds[t]` carries the deterministic worst-case error bound.
DirectStatus kvmp_dot(const KvmpView & view, const QueryPlan & plan,
                      std::vector<double> & out, std::vector<CodeDotBound> * bounds = nullptr,
                      CodeDotStats * stats = nullptr);

DirectStatus kvre_dot(const KvreView & view, const QueryPlan & plan,
                      std::vector<double> & out, std::vector<CodeDotBound> * bounds = nullptr,
                      CodeDotStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Attention
// -----------------------------------------------------------------------------

struct AttentionOptions {
    // <= 0 (default 0) selects 1/sqrt(dim_k). Otherwise must be finite and > 0.
    double scale = 0.0;
    // Applies only to VALID wires with caller-disallowed features.
    bool fallback_to_decode = true;
    bool allow_entropy_rows = true;
    bool allow_outliers = true;
    bool allow_asymmetric = true;
    bool allow_log8_scales = true;
    bool allow_raw_rows = true;
    // When true a non-rigorous bound makes the call fail with
    // NODATA:bound-unavailable instead of returning the score with a typed
    // unavailable bound.
    bool require_rigorous_bounds = false;
};

struct AttentionStats {
    uint64_t k_wire_bytes = 0;
    uint64_t v_wire_bytes = 0;
    uint64_t k_code_bytes = 0;
    uint64_t v_code_bytes = 0;
    uint64_t k_meta_bytes = 0;
    uint64_t v_meta_bytes = 0;
    uint64_t k_int_macs = 0;
    uint64_t v_int_macs = 0;
    uint64_t k_unpack_ops = 0;
    uint64_t v_unpack_ops = 0;
    uint64_t k_mul_add_ops = 0;
    uint64_t v_mul_add_ops = 0;
    uint64_t exp_ops = 0;
    uint64_t k_materialized_values = 0;
    uint64_t v_materialized_values = 0;
    uint32_t k_blocks = 0;
    uint32_t v_blocks = 0;
    bool used_decode_fallback = false;
    bool used_exact_reference = false;
};

struct DirectAttentionResult {
    DirectStatus status = DirectStatus::InvalidArgument;
    std::string reason;
    std::string computation_mode; // direct-kvmp | direct-kvre | decode-fallback | exact
    uint32_t num_queries = 0;
    uint32_t tokens = 0;
    uint32_t dim_k = 0;
    uint32_t dim_v = 0;
    double scale = 0.0;
    // Row-major [num_queries x tokens] / [num_queries x dim_v] doubles.
    std::vector<double> logits;
    std::vector<double> probs;
    std::vector<double> output;
    // Per query deterministic worst-case bounds (infinity when unavailable).
    std::vector<double> logit_abs_error_bound;
    std::vector<double> prob_l1_error_bound;
    std::vector<double> output_l2_error_bound;
    std::vector<uint8_t> bound_available;
    AttentionStats stats;
    std::string k_wire_sha256;
    std::string v_wire_sha256;
    std::string queries_sha256;
    std::string logits_sha256;
    std::string probs_sha256;
    std::string output_sha256;
    std::string bounds_sha256;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

// Direct attention over parsed KVMP views. `k` supplies dim_k = k.row_width,
// `v` supplies dim_v = v.row_width; both must have the same row count.
DirectStatus attention_kvmp(const KvmpView & k, const KvmpView & v,
                            const float * queries, uint32_t num_queries,
                            const AttentionOptions & options,
                            DirectAttentionResult & out);

DirectStatus attention_kvre(const KvreView & k, const KvreView & v,
                            const float * queries, uint32_t num_queries,
                            const AttentionOptions & options,
                            DirectAttentionResult & out);

// Exact dense fp32 attention reference on caller-supplied K/V (row-major
// tokens x dim_k / tokens x dim_v). Bounds are zero by definition.
DirectStatus attention_exact(const float * dense_k, const float * dense_v,
                             uint32_t tokens, uint32_t dim_k, uint32_t dim_v,
                             const float * queries, uint32_t num_queries,
                             const AttentionOptions & options,
                             DirectAttentionResult & out);

// Decompress-then-attend controls: run the shipped decoder, then dense
// attention. `k_materialized` / `v_materialized` report the f32 values that the
// direct path avoids materializing.
DirectStatus attention_decode_control_kvmp(
    const uint8_t * k_wire, size_t k_wire_len,
    const uint8_t * v_wire, size_t v_wire_len,
    const float * queries, uint32_t num_queries,
    const AttentionOptions & options, DirectAttentionResult & out);

DirectStatus attention_decode_control_kvre(
    const uint8_t * k_wire, size_t k_wire_len,
    const uint8_t * v_wire, size_t v_wire_len,
    const float * queries, uint32_t num_queries,
    const AttentionOptions & options, DirectAttentionResult & out);

// Canonical single-line receipt and digest verification.
std::string attention_receipt_canonical(const DirectAttentionResult & result);
bool verify_attention_receipt(const DirectAttentionResult & result,
                              const float * queries, uint32_t num_queries);

} // namespace kvdirect
} // namespace cyber_llama
