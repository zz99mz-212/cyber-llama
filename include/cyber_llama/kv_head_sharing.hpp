#pragma once

// Clean-room classical cross-head / cross-layer KV basis-sharing codec (prototype).
//
// Problem: a transformer KV cache is a collection of head/layer matrices
// A_h of shape [tokens x dim]. Heads that were trained on a shared latent
// factor subspace can share one low-rank token-space dictionary U_c per
// cluster, storing only per-head residual coefficients V_h:
//
//     A_h  ~=  U_c * V_h          (shared cluster c, U_c: tokens x rank,
//                                  V_h: rank x dim)
//
// Independent per-head low-rank compression must store a private U_h for
// every head. Sharing U_c across a cluster removes that duplicated basis cost,
// so at equal wire bytes clustered heads can afford a higher rank (or pay less
// error). Singleton clusters and heads whose per-head error exceeds the budget
// fall back to an independent per-head low-rank block, and if that still fails
// the head budget the block is stored as bit-exact lossless raw floats.
//
// Pipeline:
//   1. deterministic per-head SVD (symmetric Jacobi on the smaller Gram
//      matrix) provides deterministic orthonormal bases and clustering
//      features;
//   2. deterministic agglomerative clustering by token-subspace overlap
//      (average linkage, lexicographic tie-breaks, optional fixed cluster count
//      or a similarity threshold);
//   3. each multi-head cluster fits a shared basis U_c by SVD of the stacked
//      cluster; per-head coefficients V_h = U_c^T A_h are stored, per-head and
//      per-cluster relative Frobenius error budgets are enforced, diverging
//      heads are peeled off to fallback, and the cluster rank may escalate up
//      to max_rank before falling back;
//   4. exact reconstruction error, attention-logit proxy error and memory
//      ratio are measured on the exact float reconstruction the decoder will
//      produce.
//
// This is deterministic classical CPU numerical code. No quantum algorithm,
// quantum speedup, or hardware claim is made. All fixtures in the test are
// synthetic.
//
// Wire format (little-endian, self-describing, fail-closed), header = 96 bytes:
//   [ 0.. 4) magic        = "KVSH"
//   [ 4.. 6) version      = 1
//   [ 6.. 7) codec        = 0 (classical shared-basis)
//   [ 7.. 8) flags        = bit0 shared | bit1 independent | bit2 raw
//   [ 8..12) num_heads
//   [12..16) tokens
//   [16..20) dim
//   [20..24) num_clusters (active shared clusters; 0 for independent wire)
//   [24..28) base_rank
//   [28..32) payload_bytes
//   [32..36) max_cluster_rel_error (IEEE-754 binary32 bits)
//   [36..40) max_head_rel_error    (IEEE-754 binary32 bits)
//   [40..48) checksum     = FNV-1a 64 over header[0..40) || payload
//   [48..80) sha256       = SHA-256 over header[0..48) || payload
//   [80..96) reserved     = zero
//
// Payload:
//   clusters (num_clusters records):
//     u32 cluster_size (number of heads using this shared basis)
//     u32 basis_rank  (0 only for an empty/unused cluster)
//     optional float32 basis U (tokens x basis_rank, row-major)
//   heads (num_heads records, in head order):
//     u8  mode (0 shared | 1 independent | 2 raw)
//     u8  reserved0 = 0
//     u16 reserved1 = 0
//     u32 cluster_id (0xFFFFFFFF unless mode == shared)
//     u32 rank (0 for raw)
//     mode shared:      float32 V (rank x dim, row-major)
//     mode independent: float32 U (tokens x rank, row-major)
//                       then float32 V (rank x dim, row-major)
//     mode raw:         float32 A (tokens x dim, row-major, bit-exact copy)
//
// Every float is IEEE-754 binary32 little-endian. Decode rejects bad magic,
// version, codec, flags, reserved bytes, truncation, trailing bytes, checksum
// or SHA-256 mismatch, out-of-bounds dimensions/ranks, malformed records, and
// non-finite inputs or reconstructed values.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvshare {

constexpr uint8_t  kKvShareMagic[4]         = {'K', 'V', 'S', 'H'};
constexpr uint16_t kKvShareVersion          = 1;
constexpr uint8_t  kKvShareCodecClassical   = 0;
constexpr size_t   kKvShareHeaderBytes      = 96;
constexpr size_t   kKvShareClusterHeaderBytes = 8;
constexpr size_t   kKvShareHeadHeaderBytes  = 12;
constexpr uint32_t kKvShareNoCluster        = 0xFFFFFFFFu;

// Bounds used by compress/decompress to fail closed before any allocation.
constexpr uint32_t kKvShareMaxHeads         = 1024;
constexpr uint32_t kKvShareMaxTokens        = 4096;
constexpr uint32_t kKvShareMaxDim           = 4096;
constexpr uint32_t kKvShareMaxRank          = 1024;
constexpr uint64_t kKvShareMaxElements      = 1ULL << 26; // 67,108,864 floats
constexpr uint64_t kKvShareMaxPayloadBytes  = 1ULL << 30; // 1 GiB

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------
//
// Failure reasons render as stable typed tokens: "NODATA:<reason>" for
// absence/invalid inputs and "RED:<reason>" for integrity, overflow, or
// unsatisfiable-budget failures. Ok renders as "OK".

enum class KvShareStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    ConfigInvalid            = -2,
    NonFiniteInput           = -3,
    ShapeMismatch            = -4,
    SizeOverflow             = -5,
    ErrorBudgetUnsatisfiable = -6,
    TruncatedWire            = -7,
    BadMagic                 = -8,
    UnsupportedVersion       = -9,
    ChecksumMismatch         = -10,
    DigestMismatch           = -11,
    MalformedPayload         = -12,
    NonFiniteDecoded         = -13,
};

const char * kv_share_status_reason(KvShareStatus status);

inline bool kv_share_ok(KvShareStatus status) {
    return status == KvShareStatus::Ok;
}

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvHeadSharingConfig {
    // Rank of the shared cluster dictionary and of independent fallback
    // blocks. Must satisfy 1 <= rank <= min(tokens, dim).
    uint32_t rank = 4;
    // Optional shared-cluster rank escalation ceiling. 0 means rank (no
    // escalation); otherwise max_rank >= rank. Clamped to min(tokens, dim).
    uint32_t max_rank = 0;
    // 0 selects threshold-based agglomerative clustering; 1..num_heads selects
    // a fixed cluster count.
    uint32_t num_clusters = 0;
    // Minimum average token-subspace overlap required for an automatic merge
    // when num_clusters == 0. Range [0, 1].
    double cluster_similarity_threshold = 0.55;
    // Per-cluster aggregate relative Frobenius error budget, range [0, 1].
    double max_cluster_rel_error = 0.10;
    // Per-head relative Frobenius error budget, range [0, 1].
    double max_head_rel_error = 0.20;
    // When a head cannot meet max_head_rel_error via low-rank fallback, store
    // it as bit-exact raw floats. If false, compression fails closed with
    // ErrorBudgetUnsatisfiable.
    bool lossless_fallback = true;
};

// True iff rank/max_rank are in bounds, budgets/ratio are finite and in
// [0, 1], and cluster_similarity_threshold is finite and in [0, 1].
bool kv_share_config_valid(const KvHeadSharingConfig & cfg);

// -----------------------------------------------------------------------------
// Modes and statistics
// -----------------------------------------------------------------------------

enum class KvShareMode : uint8_t {
    SharedBasis        = 0,
    IndependentLowRank = 1,
    LosslessRaw        = 2,
};

struct KvShareClusterStats {
    uint32_t cluster_id          = 0;
    uint32_t num_heads           = 0; // heads sharing this basis
    uint32_t rank_used           = 0;
    double   error_budget        = 0.0;
    double   measured_rel_error  = 0.0;
    bool     budget_ok           = false;
};

struct KvShareStats {
    uint32_t num_heads      = 0;
    uint32_t tokens         = 0;
    uint32_t dim            = 0;
    uint32_t num_clusters   = 0; // active shared clusters in the wire
    uint32_t shared_clusters = 0;
    uint32_t shared_heads    = 0;

    // Counting categories are mutually informative:
    //   singleton_fallback_heads = heads from initial singleton clusters;
    //   outlier_fallback_heads   = heads peeled off multi-head clusters;
    //   independent_fallback_heads / raw_fallback_heads = final modes.
    uint32_t singleton_fallback_heads = 0;
    uint32_t outlier_fallback_heads   = 0;
    uint32_t independent_fallback_heads = 0;
    uint32_t raw_fallback_heads       = 0;

    uint64_t raw_bytes        = 0; // num_heads * tokens * dim * 4
    uint64_t wire_bytes       = 0;
    uint64_t shared_basis_bytes = 0; // shared U bytes in payload
    uint64_t coefficient_bytes  = 0; // per-head V bytes in payload
    double   memory_ratio     = 1.0; // wire_bytes / raw_bytes
    double   compression_ratio = 1.0; // raw_bytes / wire_bytes

    double   rel_frobenius_error = 0.0; // global exact reconstruction error
    double   max_abs_error       = 0.0;
    double   max_head_rel_error  = 0.0; // worst head relative error
    double   attention_logit_proxy_error = 0.0; // relative Frobenius of K K^T proxy
    bool     budget_ok           = false;
    bool     all_lossless_raw    = false; // every head stored raw
    bool     has_raw_fallback    = false;

    std::vector<uint8_t>  head_modes;          // per-head KvShareMode
    std::vector<uint32_t> head_ranks;          // per-head rank used
    std::vector<double>   head_rel_errors;     // per-head exact rel error
    std::vector<double>   head_logit_proxy_errors;
    std::vector<KvShareClusterStats> clusters; // active shared clusters
};

// -----------------------------------------------------------------------------
// Compress / decompress
// -----------------------------------------------------------------------------
//
// `blocks` is num_heads contiguous tokens x dim float32 matrices, row-major,
// head-major: head h starts at blocks + h * tokens * dim.
//
// kv_share_compress clusters heads, fits shared/cluster bases with per-cluster
// and per-head error budgets, and writes a self-describing wire buffer.
// On failure `out_wire` is cleared and a negative KvShareStatus is returned.
// `stats` is optional and filled on success.
int32_t kv_share_compress(
        const float                * blocks,
        uint32_t                     num_heads,
        uint32_t                     tokens,
        uint32_t                     dim,
        const KvHeadSharingConfig  & cfg,
        std::vector<uint8_t>       & out_wire,
        KvShareStats               * stats = nullptr);

// Decompresses a wire buffer into `out_blocks` (flat, head-major tokens x dim)
// and optionally writes shape and basic structural stats. Fails closed on
// invalid arguments, headers, bounds, checksum/SHA mismatch, malformed payload,
// non-finite data, or overflow. `out_blocks` is cleared on failure.
int32_t kv_share_decompress(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<float>   & out_blocks,
        uint32_t             * out_num_heads = nullptr,
        uint32_t             * out_tokens = nullptr,
        uint32_t             * out_dim = nullptr,
        KvShareStats         * stats = nullptr);

// Independent per-head low-rank control encoder (no shared basis, no
// clustering). `rank` overrides cfg.rank for all heads. Respects
// cfg.max_head_rel_error and cfg.lossless_fallback. Used for equal-byte
// comparisons and as an integration seam for the existing per-head path.
int32_t kv_share_compress_independent(
        const float                * blocks,
        uint32_t                     num_heads,
        uint32_t                     tokens,
        uint32_t                     dim,
        const KvHeadSharingConfig  & cfg,
        uint32_t                     rank,
        std::vector<uint8_t>       & out_wire,
        KvShareStats               * stats = nullptr);

// Equal-byte comparison against an independent per-head low-rank baseline.
// Runs the shared encoder with cfg, then finds the largest independent rank
// whose wire size does not exceed the shared wire size, measures both exact
// reconstruction errors, and reports whether shared compression wins.
struct KvShareComparison {
    bool     valid = false;
    uint64_t shared_wire_bytes = 0;
    double   shared_rel_error = 0.0;
    double   shared_logit_proxy_error = 0.0;
    uint32_t shared_heads = 0;
    uint32_t shared_clusters = 0;

    uint64_t independent_wire_bytes = 0;
    uint32_t independent_rank = 0;
    double   independent_rel_error = 0.0;
    double   independent_logit_proxy_error = 0.0;
    bool     independent_fits_within_shared_bytes = false;
    double   error_reduction = 0.0; // independent_rel_error - shared_rel_error
    bool     shared_wins = false;
};

int32_t kv_share_compare_independent(
        const float                * blocks,
        uint32_t                     num_heads,
        uint32_t                     tokens,
        uint32_t                     dim,
        const KvHeadSharingConfig  & cfg,
        KvShareComparison          * comparison);

// -----------------------------------------------------------------------------
// Receipt / digest / execution class
// -----------------------------------------------------------------------------

struct KvShareReceipt {
    bool     valid = false;
    uint32_t num_heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t num_clusters = 0;
    uint32_t base_rank = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t checksum = 0;
    uint8_t  digest[32] = {}; // SHA-256 over the complete wire bytes
    std::string sha256_hex;
};

// Parses and integrity-checks the header (magic/version/codec/length/checksum/
// SHA-256) and returns a receipt whose digest is SHA-256 over the whole wire.
// Invalid wire yields valid=false and a zero digest.
KvShareReceipt kv_share_receipt(const uint8_t * wire, size_t wire_len);

// 64 lowercase hexadecimal characters for a 32-byte digest.
std::string kv_share_digest_hex(const uint8_t digest[32]);

// Deterministic canonical receipt string ("kvshare-receipt/v1 ...").
std::string kv_share_receipt_canonical(const KvShareReceipt & receipt);

// Execution-class tag; classical CPU implementation only.
const char * kv_share_execution_class();

} // namespace kvshare
} // namespace cyber_llama
