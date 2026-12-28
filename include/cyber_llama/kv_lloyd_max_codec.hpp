#pragma once

// Clean-room deterministic nonuniform scalar (Lloyd-Max) codec for KV blocks.
//
// This is a purely CLASSICAL CPU numerical codec built on the C++17 standard
// library only. It learns one scalar codebook per KV row, one shared codebook
// for all rows, or uses an explicit global codebook, then encodes every value
// as a packed index into its codebook. Table sizes are bounded (2..256 levels,
// typically 16/64/256), so a codebook costs at most 256 f32 levels.
//
// Lloyd-Max training
// ------------------
// For a one-dimensional source with a fixed number of reconstruction levels,
// the mean-squared-error-optimal quantizer satisfies two conditions:
//   * every reconstruction level is the conditional mean of its cell, and
//   * every cell boundary is the midpoint between adjacent levels.
// Starting from a deterministic initialization (uniform over the observed
// range, Gaussian or Laplace quantiles fitted to the data, or empirical
// quantiles) the codec alternates nearest-level assignment and centroid
// recomputation. Ties always choose the lower level, empty cells keep their
// previous level, and double accumulators plus a fixed iteration order make the
// result bit-reproducible for a fixed toolchain: identical inputs produce
// identical wire bytes.
//
// Optional rotation
// -----------------
// A normalized Walsh-Hadamard transform (orthonormal, so it preserves L2 error)
// can be applied per row before training/encoding. It spreads a single large
// outlier across the row, which usually helps a scalar codebook on heavy-tailed
// KV rows. Rows that fall back to raw storage are written in the original
// domain and are never inverse-rotated, so the exact fallback stays bit-exact.
//
// Wire format (little-endian, self-describing, fail-closed), 64-byte header:
//   [ 0.. 4)  magic        = "KVLM"
//   [ 4.. 6)  version      = 1
//   [ 6.. 7)  flags        = bit0 rotated | bit1 shared | bit2 per-row
//                          | bit3 global | bit4 has raw rows
//   [ 7.. 8)  bits         = ceil(log2(levels)), 1..8
//   [ 8..12)  row_width
//   [12..16)  rows
//   [16..20)  elements     = rows * row_width
//   [20..24)  codebooks    = rows for per-row, else 1
//   [24..26)  levels       = codebook size, 2..256
//   [26..28)  reserved     = 0
//   [28..32)  iterations   = total Lloyd iterations across codebooks and
//                          deterministic restarts
//   [32..40)  payload_bytes
//   [40..48)  checksum     = FNV-1a 64 over header[0..40), header[48..64)
//                          and payload
//   [48..52)  raw_rows     = rows stored verbatim as f32
//   [52..56)  reserved     = 0
//   [56..60)  reserved     = 0
//   [60..62)  header_bytes = 64
//   [62..64)  reserved     = 0
//
// Payload:
//   codebook section: per codebook u16 count (= levels) then count f32 levels
//                     (strictly non-decreasing, finite)
//   per row:          u8 mode (0 = quantized, 1 = raw f32)
//                     quantized: ceil(row_width * bits / 8) packed code bytes,
//                                LSB-first, zero padding in the final byte
//                     raw:       row_width f32 values in the original domain
//
// Trailer: 32-byte SHA-256 over header[0..64) followed by the payload.
//
// Typed absence / errors
// ----------------------
// Failures are typed. lloyd_status_reason() renders them as
// "NODATA:<reason>" (absent or invalid input) or "RED:<reason>" (integrity,
// limit or budget failure). They are never a zero, a guess or a pass.
//
// No quantum algorithm, quantum speedup, GPU or accelerator claim is made.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvlloyd {

// -----------------------------------------------------------------------------
// Wire / hard limits
// -----------------------------------------------------------------------------

constexpr size_t   kLloydHeaderBytes  = 64;
constexpr size_t   kLloydTrailerBytes = 32;
constexpr uint16_t kLloydWireVersion  = 1;
constexpr uint16_t kLloydMinLevels    = 2;
constexpr uint16_t kLloydMaxLevels    = 256;
constexpr uint32_t kLloydMaxIterations = 100;
constexpr uint32_t kLloydMaxRowWidth  = 1u << 20;
constexpr uint32_t kLloydMaxRows      = 1u << 20;
constexpr uint64_t kLloydMaxElements  = 1ull << 24;
constexpr uint64_t kLloydMaxWireBytes = 256ull << 20; // 256 MiB

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class LloydStatus : int32_t {
    Ok                  = 0,
    InvalidArgument     = -1,
    InvalidConfig       = -2,
    EmptyInput          = -3,
    ShapeMismatch       = -4,
    NonFiniteInput      = -5,
    InsufficientTraining = -6,
    Overflow            = -7,
    EncodeLimit         = -8,
    TruncatedWire       = -20,
    BadMagic            = -21,
    UnsupportedVersion  = -22,
    ChecksumMismatch    = -23,
    ShaMismatch         = -24,
    MalformedHeader     = -25,
    MalformedPayload    = -26,
    NonCanonical        = -27,
    TrailingData        = -28,
};

const char * lloyd_status_reason(LloydStatus status) noexcept;
inline bool lloyd_ok(LloydStatus status) { return status == LloydStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

enum class LloydInit : uint8_t {
    Uniform  = 0, // evenly spaced over the observed [min, max]
    Gaussian = 1, // Gaussian quantiles fitted to mean / standard deviation
    Laplace  = 2, // Laplace quantiles fitted to median / mean absolute deviation
    Quantile = 3, // empirical equal-mass quantiles
};

const char * lloyd_init_name(LloydInit init) noexcept;

enum class LloydScope : uint8_t {
    PerRow = 0, // one codebook per KV row (best error, largest header)
    Shared = 1, // one codebook trained on every row (small header)
    Global = 2, // explicit codebook from LloydConfig::codebook
};

const char * lloyd_scope_name(LloydScope scope) noexcept;

struct LloydConfig {
    // Values per row (a KV head slice). n must be a multiple of row_width.
    uint32_t  row_width = 512;
    // Codebook size, 2..256. bits = ceil(log2(levels)) are packed per value.
    uint16_t  levels = 64;
    // Lloyd iteration cap, 1..100.
    uint32_t  max_iters = 16;
    // Relative distortion improvement that stops training early; 0 runs the
    // full iteration cap (still stopping when assignments are stable).
    double    tolerance = 0.0;
    LloydInit init = LloydInit::Gaussian;
    LloydScope scope = LloydScope::PerRow;
    // Normalized Hadamard rotation per row. Requires a power-of-two row_width.
    bool      rotate = false;
    // Store a row verbatim as f32 when it would not be smaller, or when the
    // relative error budget is missed. When false no row is ever stored raw.
    bool      exact_fallback = true;
    // Per-row relative Frobenius error budget; <= 0 is unconstrained. Only
    // consulted when exact_fallback is true.
    double    max_rel_error = 0.0;
    // Explicit codebook for LloydScope::Global (exactly `levels` finite,
    // non-decreasing values). Ignored for the other scopes.
    std::vector<float> codebook;
};

// True iff the config is self-consistent and within the hard limits.
bool lloyd_config_valid(const LloydConfig & cfg, std::string * reason = nullptr);

// Number of packed bits per code: ceil(log2(levels)); 0 for levels < 2.
uint8_t lloyd_bits_for_levels(uint16_t levels) noexcept;

// -----------------------------------------------------------------------------
// Statistics / comparison
// -----------------------------------------------------------------------------

struct LloydStats {
    uint32_t row_width = 0;
    uint32_t rows = 0;
    uint32_t elements = 0;
    uint16_t levels = 0;
    uint8_t  bits = 0;
    uint8_t  scope = 0;
    bool     rotated = false;
    bool     exact_fallback = false;
    uint32_t codebooks = 0;
    uint32_t raw_rows = 0;
    uint32_t training_iterations = 0;
    uint64_t raw_bytes = 0;        // elements * sizeof(float)
    uint64_t codebook_bytes = 0;
    uint64_t code_bytes = 0;       // packed code bytes (quantized rows)
    uint64_t raw_row_bytes = 0;    // verbatim f32 bytes (fallback rows)
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    double   memory_ratio = 1.0;   // wire_bytes / raw_bytes
    double   compression_ratio = 1.0; // raw_bytes / wire_bytes
    double   mse = 0.0;
    double   rmse = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   rel_frobenius_error = 0.0;
    LloydStatus status = LloydStatus::Ok;
};

struct LloydComparison {
    double lloyd_mse = 0.0;
    double uniform_mse = 0.0;
    double lloyd_rel_frobenius = 0.0;
    double uniform_rel_frobenius = 0.0;
    bool   lloyd_better = false;
};

// -----------------------------------------------------------------------------
// Training / primitive helpers
// -----------------------------------------------------------------------------
//
// lloyd_train_codebook learns `levels` levels from `n` scalar samples. The
// requested initialization runs first, then the other canonical starts; the
// lowest-distortion result wins (deterministic multi-start). It rejects
// non-finite input, fewer than two samples and out-of-range levels. On
// success it writes the sorted codebook and, when given, the total iteration
// count and the final mean squared error.

LloydStatus lloyd_train_codebook(const float * data, size_t n, uint16_t levels,
                                 const LloydInit init, uint32_t max_iters,
                                 double tolerance,
                                 std::vector<float> & codebook,
                                 uint32_t * iterations = nullptr,
                                 double * mse = nullptr);

// Convenience wrapper using LloydConfig::init/max_iters/tolerance.
LloydStatus lloyd_train_codebook(const float * data, size_t n, uint16_t levels,
                                 const LloydConfig & cfg,
                                 std::vector<float> & codebook,
                                 uint32_t * iterations = nullptr,
                                 double * mse = nullptr);

// Evenly spaced levels over [lo, hi] (all equal to lo when hi <= lo).
void lloyd_uniform_levels(float lo, float hi, uint16_t levels,
                          std::vector<float> & out);

// Mean squared error of `data` reconstructed by nearest `levels` entry.
// Returns quiet NaN for an empty/invalid codebook or non-finite input.
double lloyd_mse(const float * data, size_t n,
                 const std::vector<float> & levels);

// Compares the configured Lloyd codebook(s) with an equal-bit uniform
// quantizer on the same (optionally rotated) data. Uniform ranges are per-row
// for LloydScope::PerRow and global otherwise. Returns InvalidConfig for a bad
// config and NonFiniteInput for non-finite data.
LloydStatus lloyd_compare_with_uniform(const float * data, size_t n,
                                       const LloydConfig & cfg,
                                       LloydComparison & out);

// -----------------------------------------------------------------------------
// Size estimation / overflow guard
// -----------------------------------------------------------------------------
//
// Worst-case quantized size (no raw rows) for `rows` rows of the configured
// shape. Returns EncodeLimit when a product overflows or the wire would exceed
// kLloydMaxWireBytes.

LloydStatus lloyd_estimate_bytes(const LloydConfig & cfg, uint32_t rows,
                                 uint64_t & codebook_bytes,
                                 uint64_t & code_bytes,
                                 uint64_t & wire_bytes);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// Encode writes the self-describing wire and (optionally) exact reconstruction
// statistics. Decode validates magic, version, flags, reserved fields, shape,
// limits, payload length, FNV checksum, SHA-256 trailer, codebook monotonicity,
// code range and padding bits before producing `out`. On failure `wire`/`out`
// are cleared.

LloydStatus lloyd_encode(const float * data, size_t n, const LloydConfig & cfg,
                         std::vector<uint8_t> & wire,
                         LloydStats * stats = nullptr);

LloydStatus lloyd_decode(const uint8_t * wire, size_t wire_len,
                         std::vector<float> & out,
                         LloydStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Canonical receipt / digest
// -----------------------------------------------------------------------------

struct LloydReceipt {
    uint32_t row_width = 0;
    uint32_t rows = 0;
    uint16_t levels = 0;
    uint8_t  bits = 0;
    uint8_t  scope = 0;
    bool     rotated = false;
    uint32_t codebooks = 0;
    uint32_t raw_rows = 0;
    uint32_t training_iterations = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t codebook_bytes = 0;
    uint64_t code_bytes = 0;
    double   mse = 0.0;
    double   rel_frobenius_error = 0.0;
    std::string sha256;         // lowercase hex SHA-256 of the wire bytes
    std::string canonical;      // deterministic one-line receipt
    std::string receipt_sha256; // SHA-256 over `canonical`
};

// Self-contained integrity primitives.
uint64_t lloyd_fnv1a64(const uint8_t * data, size_t len) noexcept;
std::string lloyd_sha256_hex(const void * data, size_t len);

std::string lloyd_receipt_canonical(const LloydReceipt & receipt);
LloydReceipt lloyd_receipt(const std::vector<uint8_t> & wire,
                          const LloydStats & stats);

} // namespace kvlloyd
} // namespace cyber_llama
