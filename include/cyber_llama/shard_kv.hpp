#pragma once

// SHARD-KV: Spectral-Hadamard Adaptive Residual Decomposition for KV blocks.
//
// Classical CPU prototype codec (C++17 standard library only). No quantum
// algorithm, quantum speedup or hardware claim is made; all transforms are
// ordinary linear algebra and scalar bit-packing.
//
// Pipeline (one token x dim block per wire):
//   S0  validate shape/finite inputs, serialize raw SHA-256, check bounds
//   S1  optional per-channel mean/scale + per-row normalized FWHT
//   S2  bounded-rank low-rank base (deterministic Jacobi eigendecomposition of
//       the smaller Gram matrix; rank selected by a spectrum energy-tail rule;
//       rank 0 = base skipped, so random/high-rank blocks do not pay for a
//       useless base)
//   S3  residual R = Y - Y_base; optional per-group normalized FWHT
//   S4  salience/energy water-filled integer bit allocation per residual group
//       (greedy marginal distortion per bit), symmetric block quantization and
//       LSB-first packing
//   S5  optional QJL-like 1-bit residual sketch (Rademacher projections, row
//       residual norm) stored for unbiased inner-product correction queries
//   S6  build container, decode it, measure the exact reconstruction error on
//       the decoded floats; if the error budget is exceeded or the hybrid wire
//       is not smaller than the raw wire, fall back to the exact raw lane when
//       allowed (recorded, never silent)
//
// Wire format (little-endian, fail-closed, 136-byte header):
//   [  0..  4) magic        = "SHKV"
//   [  4..  6) version      = 1
//   [  6..  7) codec        = 0 hybrid lossy | 1 raw exact
//   [  7..  8) flags        = bit0 rotated | bit1 channel_norm | bit2 base
//                             | bit3 residual_fwht | bit4 qjl | bit5 fallback
//   [  8.. 12) tokens
//   [ 12.. 16) dim
//   [ 16.. 20) group_size
//   [ 20.. 24) rank
//   [ 24.. 28) qjl_projections
//   [ 28.. 32) group_count
//   [ 32.. 40) raw_bytes
//   [ 40.. 48) payload_bytes
//   [ 48.. 56) total_residual_bits
//   [ 56.. 64) seed
//   [ 64.. 72) checksum     = FNV-1a 64 over header[0..64) then payload
//   [ 72..104) raw_sha256   = SHA-256 of raw input floats as little-endian f32
//   [104..136) wire_sha256  = SHA-256 of header[0..104) then payload
//
// Hybrid payload:
//   [channel_norm] dim x f32 mean, dim x f32 scale
//   [rank > 0]     tokens x rank f32 U, dim x rank f32 V
//   residual groups: per group u8 bits, if bits > 0 f32 scale then
//                    ceil(n_g * bits / 8) packed code bytes
//   [qjl]          per token f32 residual norm, ceil(m / 8) sign bits
//
// Raw payload: tokens * dim little-endian f32 values (bit-exact round trip).
//
// Bounds/guards: configuration and hard limits bound tokens, dim, elements,
// rank (64), Jacobi Gram dimension (256), group size (4096), residual bits
// (12) and QJL projections (256). Inputs outside the bounds, non-finite input,
// malformed/truncated/tampered wire all fail closed with typed statuses
// rendered as NODATA:<reason> or RED:<reason>.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace shardkv {

// Header size of the SHARD-KV wire format.
constexpr size_t kShardKvHeaderBytes = 136;

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class ShardKvStatus : int32_t {
    Ok                        = 0,
    InvalidArgument           = -1,
    ShapeMismatch             = -2,
    NonFiniteInput            = -3,
    InvalidConfig             = -4,
    TruncatedWire             = -5,
    BadMagic                  = -6,
    UnsupportedVersion        = -7,
    ChecksumMismatch          = -8,
    MalformedPayload          = -9,
    ErrorBudgetUnsatisfiable  = -10,
    OverflowGuard             = -11,
    SizeLimitExceeded         = -12,
};

// Stable reason token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * shard_kv_status_reason(ShardKvStatus status) noexcept;

inline bool shard_kv_ok(ShardKvStatus status) {
    return status == ShardKvStatus::Ok;
}

// Execution-class tag; classical CPU only, never a quantum claim.
const char * shard_kv_execution_class() noexcept;

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct ShardKvConfig {
    // Bounded low-rank base (matrix / 2-core TT). 0 disables the base.
    uint32_t max_rank = 8;
    // Smallest rank in [1, max_rank] whose discarded energy fraction is
    // <= rank_energy_tail; if none qualifies the base is skipped (rank 0).
    double   rank_energy_tail = 0.01;

    // Residual quantization groups (flattened row-major elements).
    uint32_t group_size = 32;
    // Target average residual bits per element. Budget is floor(target*N)
    // bits; greedy water-filling stops early if no positive marginal gain.
    double   target_residual_bits = 4.0;
    uint8_t  min_group_bits = 0;
    uint8_t  max_group_bits = 10;

    // Orthogonal preconditioning.
    bool rotate = true;         // per-row normalized FWHT (requires dim = 2^k)
    // Optional per-group FWHT. Off by default: nested row/group Hadamard
    // transforms can partially cancel each other on aligned power-of-two
    // groups (e.g. dim=64, group=32), so use it as an explicit ablation.
    bool residual_fwht = false;
    bool channel_norm = false;  // per-channel mean/rms affine preconditioner

    // Optional QJL-like 1-bit residual sketch.
    bool     use_qjl = false;
    uint32_t qjl_projections = 16; // m in [1, 256]; must be 0 when use_qjl=false

    // Certification / exact fallback.
    // force_lossless always writes the raw exact lane.
    // hybrid is certified against max_rel_error; if exceeded or if the hybrid
    // wire is not smaller than the raw wire, allow_lossless_fallback writes
    // the exact lane (recorded in stats/receipt), otherwise returns
    // ErrorBudgetUnsatisfiable.
    bool     force_lossless = false;
    bool     allow_lossless_fallback = true;
    double   max_rel_error = 0.05; // finite in [0, 1]

    // Deterministic seed (used by the QJL sketch).
    uint64_t seed = 0x53484152444B5631ULL;

    // Bounded resource guards.
    uint32_t max_tokens = 8192;
    uint32_t max_dim = 512;
    uint64_t max_elements = 1ULL << 20; // 1M floats = 4 MiB raw
};

// True iff the config is self-consistent and within the hard bounds.
bool shard_kv_config_valid(const ShardKvConfig & cfg) noexcept;

// -----------------------------------------------------------------------------
// Statistics and receipt
// -----------------------------------------------------------------------------

struct ShardKvStats {
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t rank = 0;
    uint32_t group_count = 0;
    uint32_t min_group_bits_used = 0;
    uint32_t max_group_bits_used = 0;

    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t base_bytes = 0;
    uint64_t residual_bytes = 0;
    uint64_t sketch_bytes = 0;
    uint64_t total_residual_bits = 0;

    double bits_per_element = 0.0; // wire_bytes * 8 / elements (metadata incl.)
    double avg_residual_bits = 0.0;
    double compression_ratio = 1.0; // raw_bytes / wire_bytes
    double rel_frobenius_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;

    bool rotated = false;
    bool residual_fwht = false;
    bool channel_norm = false;
    bool has_base = false;
    bool qjl_enabled = false;
    bool lossless = false;
    bool fallback_used = false;

    ShardKvStatus status = ShardKvStatus::Ok;
};

// Encode a tokens x dim row-major float block. `salience`, if non-null, is an
// optional length-tokens positive finite weight vector (normalized by mean).
// On failure `wire` is cleared and stats->status (if given) is set.
ShardKvStatus shard_kv_encode(const float * data,
                              uint32_t tokens,
                              uint32_t dim,
                              const float * salience,
                              const ShardKvConfig & cfg,
                              std::vector<uint8_t> & wire,
                              ShardKvStats * stats = nullptr);

// Validate and decode a wire buffer into `out` (tokens x dim row-major).
// Old contents of `out` are cleared on failure. Out shape and status-only
// stats are optional. Decode stats report header/wire facts; error fields are
// only measured by encode.
ShardKvStatus shard_kv_decode(const uint8_t * wire,
                              size_t wire_len,
                              std::vector<float> & out,
                              uint32_t * out_tokens = nullptr,
                              uint32_t * out_dim = nullptr,
                              ShardKvStats * stats = nullptr);

// Approximate inner product <query, row token> using the decoded row plus the
// optional 1-bit QJL residual sketch when present. The decoded dot is exact
// for the decoded vector; the sketch correction is an unbiased-style estimator
// for the residual left by lossy quantization. Deterministic; returns
// InvalidArgument on bad token/query/shape or decode errors on bad wire.
ShardKvStatus shard_kv_query_dot(const uint8_t * wire,
                                 size_t wire_len,
                                 uint32_t token,
                                 const float * query,
                                 double * out_dot,
                                 bool * out_used_qjl = nullptr);

struct ShardKvReceipt {
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t rank = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t base_bytes = 0;
    uint64_t residual_bytes = 0;
    uint64_t sketch_bytes = 0;
    double bits_per_element = 0.0;
    double rel_frobenius_error = 0.0;
    bool rotated = false;
    bool residual_fwht = false;
    bool lossless = false;
    bool fallback_used = false;
    bool qjl_enabled = false;
    uint8_t raw_digest[32] = {};
    uint8_t wire_digest[32] = {};
};

// Computes SHA-256 of the wire, extracts the raw SHA from the header when it
// parses, and packages the encoding facts. Does not re-run the codec.
ShardKvReceipt shard_kv_receipt(const std::vector<uint8_t> & wire,
                                const ShardKvStats & stats);

// Lowercase hex of a 32-byte digest (64 characters).
std::string shard_kv_digest_hex(const uint8_t digest[32]);

// Deterministic one-line canonical receipt form (no locale-dependent format).
std::string shard_kv_receipt_canonical(const ShardKvReceipt & receipt);

// Self-contained FIPS 180-4 SHA-256 helpers (clean-room, stdlib only).
void shard_kv_sha256(const uint8_t * data, size_t len, uint8_t out[32]);

} // namespace shardkv
} // namespace cyber_llama
