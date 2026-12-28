#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic CPU scan kernels for selective SSM / recurrent
// linear attention (hybrid-model prototype).
//
// Recurrence (per timestep t, per state channel j of a head dim H):
//
//   h_t[j] = a_t[j] * h_{t-1}[j] + b_t[j] * x_t[j]      (state update)
//   y_t    = sum_j c_t[j] * h_t[j]                      (Dot output)
//   y_t[j] = c_t[j] * h_t[j]                            (Elementwise output)
//
// a is the selective decay (a in [0, 1] is the stable parameterization),
// b/x are the input gate and value, c is the output read vector. h_{-1} is the
// caller state h0 (zero when omitted).
//
// Two kernels, both scalar and deterministic (IEEE-754 double accumulation):
//   * Sequential  - the direct recurrence, used as the reference oracle.
//   * Chunked     - a bounded associative / Blelloch-style scan. Each chunk's
//                   local prefix pair (P = prod a, S = local state from zero)
//                   is computed independently, chunk summaries are composed
//                   forward (h_next = P*h + S), then the per-timestep state
//                   h_t = P_t*h0_chunk + S_t is reconstructed. O(T*H) memory
//                   beyond the caller buffers, three linear passes.
// The chunked kernel must match the sequential reference within the test
// tolerance; it never defines a new semantic.
//
// Purely CLASSICAL CPU numerical code (C++17 standard library). No quantum
// algorithm, quantum speedup, GPU or accelerator claim is made. Every fixture
// in the tests is synthetic.
//
// Typed absence / errors
// ----------------------
// scan_status_reason() renders "OK", "NODATA:<reason>" for empty or
// unsupported requests, or "RED:<reason>" for invalid arguments, shape,
// non-finite, decay-instability, overflow or buffer errors. Failures are never
// reported as zero or success. On a compute-time failure (overflow / non-finite
// output) the output buffers are partially written and undefined; validation
// failures leave them untouched.
//
// Receipts
// --------
// A ScanReceipt records the status, mode, shapes, work estimate, clamped-decay
// count, max magnitudes, a SHA-256 over the produced output, and a SHA-256 over
// its own canonical form. Re-running the same inputs reproduces both digests;
// tampering any input or output changes them.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>

namespace cyber_llama {
namespace ssm_kernel {

// -----------------------------------------------------------------------------
// Hard bounds (keep every call bounded and pointer arithmetic overflow-free)
// -----------------------------------------------------------------------------
constexpr uint32_t kMaxDim       = 4096;
constexpr uint32_t kMaxSeqLen    = 1u << 20;
constexpr uint32_t kMaxChunkSize = 8192;
constexpr uint64_t kMaxElements  = uint64_t(1) << 24;

// Stable decay envelope. a in [kMinDecay, kMaxDecay] is a contraction and can
// never amplify state; |a| > 1 is rejected (Strict) or clamped (Clamp).
constexpr float  kMinDecay = 0.0f;
constexpr float  kMaxDecay = 1.0f;

// Conservative magnitude cap for state and output values (well below FLT_MAX).
constexpr double kMaxStateMagnitude = 1e30;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------
enum class ScanStatus : int32_t {
    Ok                = 0,
    NullPointer       = -1,  // NODATA:invalid-argument
    InvalidArgument   = -2,  // NODATA:invalid-argument
    EmptySequence     = -3,  // NODATA:empty-sequence
    UnsupportedMode   = -4,  // NODATA:unsupported-mode
    ShapeMismatch     = -5,  // RED:shape-mismatch
    DimensionTooLarge = -6,  // RED:dimension-too-large
    InvalidChunkSize  = -7,  // RED:invalid-chunk-size
    BufferTooSmall    = -8,  // RED:buffer-too-small
    OverlappingBuffers = -9, // RED:overlapping-buffers
    NonFiniteInput    = -10, // RED:non-finite-input
    DecayOutOfRange   = -11, // RED:decay-out-of-range
    Overflow          = -12, // RED:overflow
    OutputNonFinite   = -13, // RED:output-non-finite
    AllocationFailed  = -14, // RED:allocation-failed
};

// "OK" | "NODATA:<reason>" | "RED:<reason>". Never a bare assertion.
const char * scan_status_reason(ScanStatus status) noexcept;
bool scan_status_ok(ScanStatus status) noexcept;
bool scan_status_is_nodata(ScanStatus status) noexcept;

// -----------------------------------------------------------------------------
// Modes
// -----------------------------------------------------------------------------
enum class ScanMode : uint8_t {
    Sequential = 0,
    Chunked    = 1,
};

enum class DecayPolicy : uint8_t {
    Strict = 0, // a outside [0, 1] is RED:decay-out-of-range
    Clamp  = 1, // a is clamped into [0, 1] and counted in the receipt
};

enum class OutputMode : uint8_t {
    Dot         = 0, // y has one scalar per timestep
    Elementwise = 1, // y has one value per (timestep, channel)
};

const char * scan_mode_name(ScanMode mode) noexcept;
const char * decay_policy_name(DecayPolicy policy) noexcept;
const char * output_mode_name(OutputMode mode) noexcept;

// -----------------------------------------------------------------------------
// Receipt / counters
// -----------------------------------------------------------------------------
struct ScanReceipt {
    ScanStatus status = ScanStatus::Ok;
    ScanMode mode = ScanMode::Sequential;
    DecayPolicy decay_policy = DecayPolicy::Clamp;
    OutputMode output_mode = OutputMode::Dot;
    uint32_t seq_len = 0;
    uint32_t dim = 0;
    uint32_t chunk_size = 0;      // 0 when the mode ignores it
    uint64_t steps = 0;          // timesteps
    uint64_t state_elements = 0; // seq_len * dim
    uint64_t flops = 0;          // deterministic estimate, not a measurement
    uint64_t clamped_decays = 0; // a values clamped (Clamp policy only)
    double max_abs_state = 0.0;
    double max_abs_output = 0.0;
    bool scalar_kernel = true;    // deterministic scalar path (no SIMD dispatch)
    std::string output_digest;    // SHA-256 over y (and h_final when produced)
    std::string digest;          // SHA-256 over the canonical receipt
};

// Canonical, deterministic text form (no whitespace, fixed field order) and its
// SHA-256. receipt_canonical() does not include `digest` itself.
std::string receipt_canonical(const ScanReceipt & receipt);
std::string receipt_digest(const ScanReceipt & receipt);

// FIPS 180-4 SHA-256 of a byte range, lowercase hex. Empty input is hashed.
std::string sha256_hex(const void * data, std::size_t len);

// -----------------------------------------------------------------------------
// Call surface
// -----------------------------------------------------------------------------
struct ScanInputs {
    const float * a = nullptr; // [T*H] decay
    const float * b = nullptr; // [T*H] input gate
    const float * x = nullptr; // [T*H] value
    const float * c = nullptr; // [T*H] output read
    const float * h0 = nullptr; // [H] optional initial state (zero when null)
};

struct ScanOptions {
    ScanMode mode = ScanMode::Chunked;
    DecayPolicy decay_policy = DecayPolicy::Clamp;
    OutputMode output_mode = OutputMode::Dot;
    uint32_t chunk_size = 64; // used by Chunked only, 1..kMaxChunkSize
};

struct ScanOutputs {
    float * y = nullptr;        // [T] (Dot) or [T*H] (Elementwise)
    uint64_t y_capacity = 0;    // in float elements
    float * h_final = nullptr;  // [H] optional final state (h_{T-1})
};

// All pointers are dense row-major [t*H + j]. a/b/x/c are required; h0 and
// h_final are optional. y must not overlap any input or h_final. h_final may
// alias h0 (the initial state is consumed before the final state is written).
ScanStatus ssm_scan(const ScanInputs & in, uint32_t seq_len, uint32_t dim,
                    const ScanOptions & options, ScanOutputs & out,
                    ScanReceipt * receipt = nullptr);

// Explicit kernels (mode in `options` is overridden).
ScanStatus ssm_scan_sequential(const ScanInputs & in, uint32_t seq_len, uint32_t dim,
                               const ScanOptions & options, ScanOutputs & out,
                               ScanReceipt * receipt = nullptr);

ScanStatus ssm_scan_chunked(const ScanInputs & in, uint32_t seq_len, uint32_t dim,
                            const ScanOptions & options, ScanOutputs & out,
                            ScanReceipt * receipt = nullptr);

} // namespace ssm_kernel
} // namespace cyber_llama
