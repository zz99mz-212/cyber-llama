#pragma once

// Clean-room classical product/residual vector quantization for KV blocks.
//
// This is a purely CLASSICAL CPU codec built on the C++17 standard library:
//
//   1. a coarse stage (IVF-style k-means) learns `coarse_centroids` vectors and
//      assigns every KV row to its nearest centroid;
//   2. the coarse residual is split into `subquantizers` subspaces and each
//      subspace gets its own product-quantization codebook (deterministic,
//      seeded Lloyd k-means);
//   3. optional residual refinement stages re-quantize what the previous stage
//      could not explain, so decode is the sum of the coarse centroid and every
//      stage's subspace centroids;
//   4. an adaptive search chooses the centroid / subquantizer / bit / stage
//      combination that meets a max-error and memory budget;
//   5. a bit-exact lossless fallback stores raw f32 rows when the quantized
//      wire would not be smaller (or when an explicit error goal is missed).
//
// No quantum algorithm, quantum speedup, or hardware claim is made. Identical
// inputs produce bit-identical wire bytes (fixed iteration order, splitmix64
// seeding, double accumulators, no fast-math).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvpq {

// -----------------------------------------------------------------------------
// Wire format
// -----------------------------------------------------------------------------
//
// Little-endian, self-describing, fail-closed. 80-byte header:
//   [ 0.. 4)  magic        = "KVPQ"
//   [ 4.. 6)  version      = 1
//   [ 6.. 7)  flags        = bit0 lossless | bit1 residual | bit2 coarse
//   [ 7.. 8)  reserved     = 0
//   [ 8..12)  dim          = vector dimension (KV row slice)
//   [12..16)  vectors      = number of KV rows
//   [16..20)  coarse_centroids
//   [20..24)  subquantizers
//   [24..25)  subq_bits
//   [25..26)  pq_stages    = 1 + residual stages
//   [26..28)  reserved     = 0
//   [28..32)  reserved     = 0
//   [32..40)  payload_bytes
//   [40..48)  checksum     = FNV-1a 64 over header[0..40) then payload
//   [48..80)  payload_sha256
//   [80..  )  payload
//
// Quantized payload:
//   coarse centroids          : coarse_centroids * dim * f32
//   per stage, per subspace   : (1 << subq_bits) * subspace_dim * f32
//   packed codes              : per vector ceil(log2(coarse_centroids)) bits,
//                               then per stage per subspace subq_bits bits
//
// Lossless payload: vectors * dim * f32 in row-major order.

constexpr size_t kKvPqHeaderBytes = 80;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------
//
// Failures are typed and rendered by kv_pq_status_reason() as
// "NODATA:<reason>" (missing/insufficient input) or "RED:<reason>"
// (integrity or budget failure). They are never a zero, a guess or a pass.

enum class KvPqStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    ShapeMismatch            = -2,
    NonFiniteInput           = -3,
    EmptyInput               = -4,
    InsufficientTraining     = -5,
    TruncatedWire            = -6,
    BadMagic                 = -7,
    UnsupportedVersion       = -8,
    ChecksumMismatch         = -9,
    DigestMismatch           = -10,
    MalformedPayload         = -11,
    Overflow                 = -12,
    ErrorBudgetUnsatisfiable = -13,
    MemoryBudgetExceeded     = -14,
};

const char * kv_pq_status_reason(KvPqStatus status);

inline bool kv_pq_ok(KvPqStatus status) { return status == KvPqStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvPqConfig {
    // Vector dimension of one KV row slice. n floats are grouped into rows of
    // `dim`; the row count must be >= every codebook size.
    uint32_t dim                 = 8;
    // Coarse IVF centroids (k-means). 1 disables the coarse split (one center).
    uint32_t coarse_centroids    = 8;
    // Product-quantization subspaces, 1..dim.
    uint32_t subquantizers       = 4;
    // Bits per subspace code, 1..8 (codebook size 2^bits).
    uint8_t  subq_bits           = 4;
    // Extra residual refinement stages after the first PQ stage, 0..3.
    uint32_t residual_stages     = 1;
    // Lloyd iterations per k-means fit, 1..100.
    uint32_t max_iters           = 10;
    // Deterministic RNG seed for k-means++ initialization.
    uint64_t seed                = 0x9E3779B97F4A7C15ULL;
    // Explicit bit-exact baseline (raw f32 payload, no quantization).
    bool     force_lossless      = false;
    // Store raw f32 when the quantized wire is not smaller than raw, or when
    // exact_fallback_max_rel_error > 0 and the quantized error exceeds it.
    bool     exact_fallback      = true;
    double   exact_fallback_max_rel_error = 0.0;
};

// True iff the config is self-consistent (dim, centroids, subspaces, bits,
// stages, iterations).
bool kv_pq_config_valid(const KvPqConfig & cfg);

// -----------------------------------------------------------------------------
// Statistics
// -----------------------------------------------------------------------------

struct KvPqStats {
    uint32_t dim              = 0;
    uint32_t vectors          = 0;
    uint32_t coarse_centroids = 0;
    uint32_t subquantizers    = 0;
    uint8_t  subq_bits        = 0;
    uint8_t  residual_stages  = 0; // pq_stages - 1
    bool     lossless         = false;
    bool     exact_fallback   = false; // fallback policy fired (not force_lossless)
    uint32_t coarse_bits      = 0;
    uint64_t raw_bytes        = 0; // vectors * dim * sizeof(float)
    uint64_t codebook_bytes   = 0;
    uint64_t code_bytes       = 0;
    uint64_t wire_bytes       = 0;
    double   memory_ratio     = 1.0; // wire_bytes / raw_bytes
    double   rel_frobenius_error = 0.0;
    double   mae              = 0.0;
    double   max_abs_error    = 0.0;
    KvPqStatus status        = KvPqStatus::Ok;
};

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// `n` floats are `vectors = n / dim` rows of `dim` values. Encode writes the
// self-describing wire and (optionally) the exact reconstruction statistics.
// Decode validates magic, version, flags, reserved fields, shape, payload
// length, FNV checksum and the SHA-256 payload digest before emitting rows.

KvPqStatus kv_pq_encode(const float * data, size_t n, const KvPqConfig & cfg,
                        std::vector<uint8_t> & wire,
                        KvPqStats * stats = nullptr);

KvPqStatus kv_pq_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        KvPqStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Adaptive configuration search
// -----------------------------------------------------------------------------
//
// The cartesian product of the non-empty search lists (an empty list keeps the
// base config value) is ranked by estimated wire bytes and the first candidate
// that meets both budgets is encoded. A zero/negative budget is unconstrained.
// No lossless fallback is applied during the search: if nothing meets the
// budget the result is a typed RED, never a silent raw payload.

struct KvPqSearchSpace {
    std::vector<uint32_t> coarse_centroids;
    std::vector<uint32_t> subquantizers;
    std::vector<uint8_t>  subq_bits;
    std::vector<uint32_t> residual_stages;
};

struct KvPqBudget {
    double   max_rel_error  = 0.0; // <= 0: unconstrained
    uint64_t max_wire_bytes = 0;   //  0: unconstrained
};

KvPqStatus kv_pq_select_config(const float * data, size_t n,
                               const KvPqConfig & base,
                               const KvPqSearchSpace & space,
                               const KvPqBudget & budget,
                               KvPqConfig & chosen,
                               std::vector<uint8_t> & wire,
                               KvPqStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Size estimation / overflow guard
// -----------------------------------------------------------------------------
//
// Computes the codebook, code and total wire bytes for a quantized encoding
// (or the raw estimate when cfg.force_lossless is set). Returns Overflow when
// any product wraps uint64 or the result exceeds the codec's hard cap.

KvPqStatus kv_pq_estimate_bytes(const KvPqConfig & cfg, uint32_t vectors,
                                uint64_t & codebook_bytes,
                                uint64_t & code_bytes,
                                uint64_t & wire_bytes);

// -----------------------------------------------------------------------------
// Canonical receipt / digest
// -----------------------------------------------------------------------------
//
// The digest is the SHA-256 of the wire bytes. The receipt is a fixed-order
// record of the encoding facts; kv_pq_receipt_canonical() renders one
// deterministic line (no locale-dependent formatting beyond printf %g).

struct KvPqReceipt {
    uint32_t dim              = 0;
    uint32_t vectors          = 0;
    uint32_t coarse_centroids = 0;
    uint32_t subquantizers    = 0;
    uint8_t  subq_bits        = 0;
    uint8_t  residual_stages  = 0;
    bool     lossless         = false;
    uint64_t wire_bytes       = 0;
    double   rel_frobenius_error = 0.0;
    uint8_t  digest[32]       = {}; // SHA-256 of the wire bytes
};

KvPqReceipt kv_pq_receipt(const std::vector<uint8_t> & wire,
                         const KvPqStats & stats);

// Lowercase hex of a 32-byte digest (64 characters).
std::string kv_pq_digest_hex(const uint8_t digest[32]);

// Deterministic one-line canonical form of a receipt.
std::string kv_pq_receipt_canonical(const KvPqReceipt & receipt);

} // namespace kvpq
} // namespace cyber_llama
