#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic residual vector quantization (RVQ/VQ) KV codec.
//
// This is a purely CLASSICAL CPU numerical codec written on the C++17 standard
// library only. No quantum algorithm, quantum speedup, GPU or accelerator claim
// is made. Synthetic fixtures are proof obligations, not model-quality claims.
// Identical inputs and configurations produce bit-identical wire bytes in the
// same toolchain (deterministic PRNG, fixed iteration order, double
// accumulators, no fast-math).
//
// Design
// ------
// A container is a row-major `rows x row_width` float32 KV matrix. Each row is
// independently normalised by a per-row f32 root-mean-square scale (stored in
// the wire; a zero row has scale zero and reconstructs exactly as zeros). Rows
// are split into blocks of `block_dim = sub_dim * subquantizers` floats (the
// final block is zero padded when `row_width` is not a multiple of block_dim)
// and each block is split into `subquantizers` subvectors of `sub_dim` floats
// (`sub_dim` is restricted to 4, 8 or 16). An optional normalized Walsh-Hadamard
// (FWHT) rotation is applied per block (requires a power-of-two block_dim); it
// is orthonormal, so it preserves L2 error while spreading heavy-tailed KV
// channel outliers across coefficients.
//
// Codebooks are trained deterministically on the container's own (normalised,
// optionally rotated) subvectors with seeded k-means++ / Lloyd iterations, one
// codebook per residual stage per subquantizer position. After each stage the
// codeword is subtracted and the next stage trains on the residual, so decode
// is the sum of the stage codewords. Codebook entries are rounded to IEEE
// binary16 before coding and stored as little-endian binary16, and the encoder
// uses the rounded values for residual/code decisions so encode statistics match
// decode exactly. Each stage has 2^bits codewords (1-bit minimum -> 2), even
// when the container has fewer training subvectors; deterministic initialisation
// duplicates samples in that case so tiny containers remain valid.
//
// Adaptive allocation
// -------------------
//   * `stage_bits` allows a different bit width per stage (uniform `bits`
//     otherwise);
//   * `adaptive_stages` chooses, per row, the smallest stage prefix that meets
//     `row_max_rel_error`; the per-row stage count is packed in the wire;
//   * `kv_rvq_select_config` searches candidate shapes / stage counts / bit
//     widths / rotations under an error and/or wire-byte budget.
//
// Exact fallback and guards
// -------------------------
// All failures are typed. `kv_rvq_status_reason()` renders "OK",
// "NODATA:<reason>" (absent/invalid input, unsatisfied budget) or
// "RED:<reason>" (integrity/tamper/parse/limit rejection). Decode validates
// magic, version, flags, reserved fields, canonical shape/derived fields,
// payload length, hard caps, FNV-1a 64 checksum, SHA-256 trailer, binary16
// codebook finiteness, row tags, code ranges, trailing pad bits and decoded
// finiteness before returning output.
//
// With `exact_fallback` enabled (default) a row is stored verbatim as f32 when
// it cannot meet its per-row adaptive error budget or when its quantized row
// payload (scale + codes) is not smaller than raw f32; additionally the whole
// container falls back to the bit-exact raw lane (`kFlagLossless`) when the
// quantized wire is not smaller than raw or when a configured global
// `max_rel_error` is missed. `force_lossless` forces the raw lane. No silent
// lossy fallback occurs when `exact_fallback` is false: a missed explicit error
// budget is returned as ErrorBudgetUnsatisfiable.
//
// Wire format (little-endian, self-describing, fail-closed)
// ---------------------------------------------------------
// Header, 64 bytes:
//   [ 0.. 4)  magic          = "KVRQ"
//   [ 4.. 6)  version        = 1 (u16)
//   [ 6]      flags          = bit0 rotated
//                              bit1 lossless (whole-container raw f32 lane)
//                              bit2 adaptive_stages
//                              bit3 has_raw_rows
//                              bit4 codebooks_f16 (1 for quantized, 0 lossless)
//                              bit5 row_rotate (FWHT over the whole padded row
//                              instead of per block; requires bit0 rotated)
//                              bits6..7 reserved = 0
//   [ 7]      stages         = 1..8 for quantized, 0 for lossless
//   [ 8..12)  row_width      = floats per row (u32)
//   [12..16)  rows           = row count (u32)
//   [16..18)  sub_dim        = 4/8/16 for quantized, 0 for lossless (u16)
//   [18..20)  subquantizers  = 1..1024 for quantized, 0 for lossless (u16)
//   [20..24)  blocks_per_row = ceil(row_width / (sub_dim * subquantizers))
//   [24..28)  stage_bits_pk  = u32 little-endian, 4 bits per stage (stage s
//                              nibble at bit 4*s) = code bits 1..8 for s < stages,
//                              0 for unused stages; codebook size = 1 << bits
//   [28..32)  reserved       = 4 zero bytes
//   [32..40)  payload_bytes  = u64 bytes after the header and before trailer
//   [40..48)  checksum       = FNV-1a 64 over header[0..40) then payload
//   [48..64)  reserved       = 16 zero bytes
//
// Payload (quantized):
//   codebook section: for stage s = 0..stages-1, for q = 0..subquantizers-1,
//                     for codeword c = 0..(1<<bits_s)-1, for d = 0..sub_dim-1:
//                     f16 little-endian coefficient (finite, -0 canonicalised)
//   row tags:         ceil(rows * tag_bits / 8) bytes, LSB-first, tag_bits =
//                     1 + (adaptive ? 3 : 0); bit0 = raw row; if adaptive,
//                     bits1..3 = stages_used - 1 (0 for raw rows); trailing
//                     pad bits are zero
//   per row:
//     raw row:        row_width f32 little-endian values (bit-exact original)
//     quantized row:  row_scale f32 (non-negative finite);
//                     then LSB-first bitstream of codes, stage-major then
//                     block-major then subquantizer-major:
//                       for s < stages_used, for block, for q: code in
//                       bits_s bits, packed into ceil(total_bits / 8) bytes
//                       with zero trailing pad bits. Code value must be < 2^bits_s.
//   Reconstruction of a non-zero row divides by nothing: decode sums stage
//   codewords, applies inverse FWHT per block when stored rotated, multiplies
//   by row_scale and emits the first row_width floats of each row.
//
// Payload (lossless): rows * row_width little-endian f32 values (bit-exact).
//
// Trailer, 32 bytes: SHA-256 over header[0..64) followed by payload.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvrvq {

// -----------------------------------------------------------------------------
// Constants / hard limits
// -----------------------------------------------------------------------------

constexpr size_t   kKvRvqHeaderBytes      = 64;
constexpr size_t   kKvRvqTrailerBytes     = 32;
constexpr size_t   kKvRvqMinWireBytes     = kKvRvqHeaderBytes + kKvRvqTrailerBytes;
constexpr uint16_t kKvRvqWireVersion      = 1;
constexpr uint32_t kKvRvqMinSubDim        = 4;
constexpr uint32_t kKvRvqMaxSubDim        = 16;
constexpr uint32_t kKvRvqMaxStages        = 8;
constexpr uint8_t  kKvRvqMinBits          = 1;
constexpr uint8_t  kKvRvqMaxBits          = 8;
constexpr uint32_t kKvRvqMaxSubquantizers = 1024;
constexpr uint32_t kKvRvqMinIters         = 1;
constexpr uint32_t kKvRvqMaxIters         = 64;
constexpr uint32_t kKvRvqMaxRows          = 1u << 20;
constexpr uint32_t kKvRvqMaxRowWidth      = 1u << 20;
constexpr uint64_t kKvRvqMaxElements      = 1ull << 26;
constexpr uint64_t kKvRvqMaxWireBytes     = 512ull << 20;

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class KvRvqStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    InvalidConfig            = -2,
    EmptyInput               = -3,
    ShapeMismatch            = -4,
    NonFiniteInput           = -5,
    InsufficientTraining     = -6,
    EncodeLimit              = -7,
    Overflow                 = -8,
    ErrorBudgetUnsatisfiable = -9,

    TruncatedWire            = -20,
    BadMagic                 = -21,
    UnsupportedVersion       = -22,
    MalformedHeader          = -23,
    ChecksumMismatch         = -24,
    DigestMismatch           = -25,
    MalformedPayload         = -26,
    NonCanonical             = -27,
    TrailingData             = -28,
    DecodeLimit              = -29,
    NonFinitePayload         = -30,
};

const char * kv_rvq_status_reason(KvRvqStatus status) noexcept;
inline bool kv_rvq_ok(KvRvqStatus status) noexcept { return status == KvRvqStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvRvqConfig {
    // Floats per KV row. n passed to encode must be rows * row_width.
    uint32_t row_width = 512;
    // Subvector dimension: 4, 8 or 16.
    uint32_t sub_dim = 8;
    // Number of subvectors per block (block_dim = sub_dim * subquantizers).
    uint32_t subquantizers = 8;
    // Number of RVQ residual stages, 1..8.
    uint32_t stages = 2;
    // Max bits per stage code, 1..8 (codebook size up to 2^bits, capped by
    // available training subvectors).
    uint8_t bits = 4;
    // Optional per-stage bit vector; when non-empty its size must be `stages`
    // and each entry is 1..8. Overrides `bits` for all stages.
    std::vector<uint8_t> stage_bits;
    // Lloyd iterations per k-means fit, 1..64.
    uint32_t max_iters = 10;
    // Relative distortion improvement that stops a fit early; 0 runs to
    // convergence / max_iters.
    double tolerance = 0.0;
    // Deterministic PRNG seed for k-means++ initialisation.
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    // Normalized FWHT rotation. Per block requires block_dim to be a power of
    // two; with row_rotate the FWHT covers the zero-padded full row, whose
    // length must be a power of two.
    bool rotate = true;
    // Apply the FWHT once over the whole padded row instead of per block.
    bool row_rotate = false;
    // Per-row adaptive stage prefix under row_max_rel_error.
    bool adaptive_stages = false;
    // Row relative Frobenius target in (0, 1] when adaptive_stages is true.
    double row_max_rel_error = 0.0;
    // Exact raw f32 row / container fallback policy.
    bool exact_fallback = true;
    // Global relative Frobenius error budget; <= 0 unconstrained. When > 0 and
    // missed: exact_fallback stores whole raw container, otherwise encode
    // returns ErrorBudgetUnsatisfiable.
    double max_rel_error = 0.0;
    // Force bit-exact whole-container raw lane.
    bool force_lossless = false;
};

bool kv_rvq_config_valid(const KvRvqConfig & cfg, std::string * reason = nullptr) noexcept;

// Decode caps (caller may lower them; invalid limits fail closed).
struct KvRvqLimits {
    uint32_t max_rows      = kKvRvqMaxRows;
    uint32_t max_row_width = kKvRvqMaxRowWidth;
    uint64_t max_elements  = kKvRvqMaxElements;
    uint64_t max_wire_bytes = kKvRvqMaxWireBytes;
};

bool kv_rvq_limits_valid(const KvRvqLimits & limits, std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Statistics
// -----------------------------------------------------------------------------

struct KvRvqStats {
    uint32_t row_width = 0;
    uint32_t rows = 0;
    uint32_t sub_dim = 0;
    uint32_t subquantizers = 0;
    uint32_t block_dim = 0;
    uint32_t blocks_per_row = 0;
    uint32_t stages = 0;
    uint16_t stage_cb_size[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t  stage_cb_bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t codebooks = 0;
    uint32_t raw_rows = 0;
    uint32_t rows_adaptive_truncated = 0;
    uint32_t stage_histogram[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; // rows by stages used
    uint32_t training_iterations = 0;
    bool rotated = false;
    bool row_rotated = false;
    bool adaptive_stages = false;
    bool lossless = false;
    bool exact_fallback = false; // fallback policy fired (not force_lossless)
    uint64_t raw_bytes = 0;
    uint64_t codebook_bytes = 0;
    uint64_t row_tag_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t raw_row_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    double memory_ratio = 1.0;      // wire_bytes / raw_bytes
    double compression_ratio = 1.0; // raw_bytes / wire_bytes
    double rel_frobenius_error = 0.0;
    double mse = 0.0;
    double rmse = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    KvRvqStatus status = KvRvqStatus::Ok;
};

// -----------------------------------------------------------------------------
// Training / size estimation
// -----------------------------------------------------------------------------

// Deterministic seeded k-means++ / Lloyd training of `k` codewords of dimension
// `dim` from `n` samples (row-major). `k` must be 1..256, `dim` 1..64 and
// samples finite. Writes k*dim centroids (double, before binary16 rounding).
KvRvqStatus kv_rvq_train_kmeans(const double * samples, uint32_t n, uint32_t dim,
                                uint32_t k, uint32_t max_iters, double tolerance,
                                uint64_t seed, std::vector<double> & centroids,
                                uint32_t * iterations = nullptr,
                                double * distortion = nullptr);

// Exact quantized wire-byte estimate (no fallback rows) for `rows` rows of the
// configured shape. Returns Overflow if any product wraps or the wire exceeds
// the hard cap.
KvRvqStatus kv_rvq_estimate_bytes(const KvRvqConfig & cfg, uint32_t rows,
                                  uint64_t & codebook_bytes,
                                  uint64_t & code_bytes,
                                  uint64_t & wire_bytes);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// Encode writes the self-describing wire and optionally exact reconstruction
// statistics (error measured on the actual decoded float output). Decode
// validates every integrity and canonical guard before producing `out`; `out`
// is cleared on failure. On decode, error fields in stats remain zero because
// the reference is not available.

KvRvqStatus kv_rvq_encode(const float * data, size_t n, const KvRvqConfig & cfg,
                          std::vector<uint8_t> & wire,
                          KvRvqStats * stats = nullptr);

KvRvqStatus kv_rvq_decode(const uint8_t * wire, size_t wire_len,
                          std::vector<float> & out,
                          KvRvqStats * stats = nullptr,
                          const KvRvqLimits & limits = KvRvqLimits{});

// -----------------------------------------------------------------------------
// Adaptive configuration search
// -----------------------------------------------------------------------------
//
// Cartesian product of each non-empty search list (empty list keeps the base
// config value); `stage_bit_patterns` adds candidates whose per-stage bit
// vector length equals the candidate stage count. Candidates are ranked by
// estimated wire bytes ascending (deterministic tie-break), encoded without
// lossless fallback, and the first candidate meeting both budgets is returned.
// A zero/negative byte budget and zero/negative error budget are unconstrained.
// If no candidate meets the budgets the result is a typed
// ErrorBudgetUnsatisfiable (never a silent raw payload).

struct KvRvqSearchSpace {
    std::vector<uint32_t> sub_dims;
    std::vector<uint32_t> subquantizers;
    std::vector<uint32_t> stages;
    std::vector<uint8_t> bits;
    std::vector<uint8_t> rotate; // 0 or 1
    std::vector<std::vector<uint8_t>> stage_bit_patterns;
};

struct KvRvqBudget {
    double max_rel_error = 0.0;   // <= 0 unconstrained
    uint64_t max_wire_bytes = 0;  // 0 unconstrained
};

KvRvqStatus kv_rvq_select_config(const float * data, size_t n,
                                 const KvRvqConfig & base,
                                 const KvRvqSearchSpace & space,
                                 const KvRvqBudget & budget,
                                 KvRvqConfig & chosen,
                                 std::vector<uint8_t> & wire,
                                 KvRvqStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Self-contained integrity primitives and canonical receipt
// -----------------------------------------------------------------------------

uint64_t kv_rvq_fnv1a64(const uint8_t * data, size_t len) noexcept;
void kv_rvq_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept;
std::string kv_rvq_sha256_hex(const void * data, size_t len);

struct KvRvqReceipt {
    uint32_t version = 1;
    uint32_t rows = 0;
    uint32_t row_width = 0;
    uint32_t sub_dim = 0;
    uint32_t subquantizers = 0;
    uint32_t block_dim = 0;
    uint32_t blocks_per_row = 0;
    uint32_t stages = 0;
    uint16_t stage_cb_size[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t  stage_cb_bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t codebooks = 0;
    uint32_t raw_rows = 0;
    uint32_t training_iterations = 0;
    bool rotated = false;
    bool row_rotated = false;
    bool adaptive_stages = false;
    bool lossless = false;
    bool exact_fallback = false;
    uint64_t raw_bytes = 0;
    uint64_t codebook_bytes = 0;
    uint64_t row_tag_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t raw_row_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    double compression_ratio = 1.0;
    double rel_frobenius_error = 0.0;
    std::string wire_sha256;     // SHA-256 of wire bytes, lowercase hex
    std::string canonical;       // deterministic single-line receipt
    std::string receipt_sha256;  // SHA-256 of canonical
};

std::string kv_rvq_receipt_canonical(const KvRvqReceipt & receipt);
KvRvqReceipt kv_rvq_receipt(const std::vector<uint8_t> & wire, const KvRvqStats & stats);

} // namespace kvrvq
} // namespace cyber_llama
