#pragma once

// Clean-room deterministic block-quantized matrix-vector product (Q8_0-like).
//
// This is purely CLASSICAL CPU code: a Q8_0-style block format (one fp16 or
// fp32 scale followed by 32 signed int8 weights), a scalar oracle, an
// AVX2+FMA kernel selected at runtime by CPUID, and typed failure results.
// No quantum algorithm, quantum speedup, or hardware claim is made.
//
// Layout
// ------
// A row of `stride` elements is stored as ceil(stride / 32) blocks followed by
// `row_pad_blocks` optional padding blocks. Each block is
//   [ scale: 2 bytes fp16 | 4 bytes fp32 ][ 32 x int8 ]
// so a block is 34 bytes (fp16) or 36 bytes (fp32). Weights are symmetric in
// [-127, 127]. `cols` is the logical row width used by matvec; when
// `cols` is not a multiple of 32 the final block is zero-padded. Bytes are
// stored little-endian for the scale; int8 weights are stored in order.
//
// A block whose maximum magnitude is zero (or whose scale underflows to zero)
// is stored as scale 0 with all weights 0: a "zero block". Dequantizing it
// yields exactly 0.
//
// Determinism
// -----------
// Quantization is deterministic (round-half-to-even independent of the
// floating-point environment). Each kernel is deterministic: repeating a call
// with identical inputs yields bit-identical outputs. The scalar oracle and
// the AVX2 kernel do not share an accumulation order, so they agree within a
// relative tolerance (tests use <= 1e-5), not bit-exactly.
//
// Typed absence
// -------------
// qmv_status_reason() renders "OK", "NODATA:<reason>" for missing data (empty
// matrix, unavailable kernel) or "RED:<reason>" for errors (invalid shape,
// non-finite input, overflow, ...). Failures are never a zero or a pass.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace qmatvec {

// Elements per quantization block.
constexpr uint32_t kBlockSize = 32;
// Symmetric int8 weight bound.
constexpr int32_t kMaxQ8 = 127;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class QmvStatus : int32_t {
    Ok               = 0,
    NullPointer      = -1,
    InvalidArgument  = -2,
    ShapeMismatch    = -3,
    NonFiniteInput   = -4,
    NonFiniteScale   = -5,
    ScaleOverflow    = -6,
    OutputNonFinite  = -7,
    BufferTooSmall   = -8,
    EmptyMatrix      = -9,  // NODATA
    UnsupportedKernel = -10, // NODATA
};

const char * qmv_status_reason(QmvStatus status) noexcept;
bool qmv_status_ok(QmvStatus status) noexcept;
bool qmv_status_is_nodata(QmvStatus status) noexcept;

// -----------------------------------------------------------------------------
// Scale type / block layout
// -----------------------------------------------------------------------------

enum class QScaleType : uint8_t {
    Fp16 = 0,
    Fp32 = 1,
};

const char * qscale_type_name(QScaleType type) noexcept;
// Bytes per block: 34 for fp16 scales, 36 for fp32. 0 for an unknown type.
size_t qblock_bytes(QScaleType type) noexcept;

// -----------------------------------------------------------------------------
// Kernel selection (runtime CPUID dispatch)
// -----------------------------------------------------------------------------

enum class QmvKernel : uint8_t {
    Scalar = 0,
    Avx2   = 1,
    Auto   = 2,
    None   = 3, // receipt-only: nothing ran
};

const char * qmv_kernel_name(QmvKernel kernel) noexcept;

bool cpu_supports_avx2() noexcept;
bool cpu_supports_fma() noexcept;

// Pure selection policy (testable without the host CPU):
//   Scalar              -> Scalar
//   Avx2 with avx2+fma  -> Avx2
//   Avx2 without them   -> Scalar, *fell_back = true
//   Auto                -> Avx2 only when avx2+fma are present
QmvKernel qmv_select_kernel(QmvKernel requested, bool have_avx2, bool have_fma,
                            bool * fell_back) noexcept;
// Same policy using the host CPU.
QmvKernel qmv_select_kernel(QmvKernel requested) noexcept;

// -----------------------------------------------------------------------------
// Quantized matrix
// -----------------------------------------------------------------------------

struct QmvMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;                      // logical width used by matvec
    uint32_t stride = 0;                    // stored row width, >= cols
    uint32_t row_pad_blocks = 0;            // extra blocks after the stride blocks
    QScaleType scale_type = QScaleType::Fp32;
    std::vector<uint8_t> data;

    size_t block_bytes() const noexcept;
    uint32_t blocks_per_row() const noexcept;        // ceil(stride / 32)
    uint32_t blocks_per_row_total() const noexcept;  // + row_pad_blocks (validated)
    uint32_t blocks_used() const noexcept;           // ceil(cols / 32)
    // Overflow-safe expected byte count. False on arithmetic overflow or an
    // unknown scale type.
    bool byte_count(size_t * out) const noexcept;
    QmvStatus validate() const noexcept;
    bool is_aligned(size_t alignment = 32) const noexcept;
};

// -----------------------------------------------------------------------------
// Quantization / dequantization
// -----------------------------------------------------------------------------

struct QmvQuantizeOptions {
    QScaleType scale_type = QScaleType::Fp32;
    uint32_t stride = 0;         // 0 => cols; must be >= cols
    uint32_t row_pad_blocks = 0;
};

// Quantizes a row-major fp32 matrix. `src_row_stride` 0 => cols. Only the
// first `cols` elements of each source row are read; the remainder of the
// stored stride is zero-padded. `out` is only assigned on QmvStatus::Ok.
// Requests above the prototype's 1 GiB bound are rejected with
// InvalidArgument instead of attempting the allocation.
QmvStatus qquantize_matrix(const float * src, uint32_t rows, uint32_t cols,
                           uint32_t src_row_stride,
                           const QmvQuantizeOptions & opts, QmvMatrix * out);

// Dequantizes the first `cols` elements of every row. `out_row_stride`
// 0 => cols and must be >= cols.
QmvStatus qdequantize_matrix(const QmvMatrix & m, float * out, size_t out_len,
                             uint32_t out_row_stride = 0);

// -----------------------------------------------------------------------------
// Matvec
// -----------------------------------------------------------------------------

struct QmvRequest {
    const float * x = nullptr;
    size_t x_len = 0;
    float * y = nullptr;
    size_t y_len = 0;
    QmvKernel kernel = QmvKernel::Auto;
    // When true, an explicitly requested kernel that the CPU cannot run is a
    // typed NODATA instead of a silent scalar fallback.
    bool strict_kernel = false;
    bool require_finite_vector = true;
};

struct QmvDispatchStats {
    uint64_t calls = 0;
    uint64_t scalar_calls = 0;
    uint64_t avx2_calls = 0;
    uint64_t fallback_calls = 0;
    uint64_t blocks = 0;
    uint64_t elements = 0;
};

// Content receipt. Digests are FNV-1a 64 over raw bytes (a deterministic
// content fingerprint, not a cryptographic seal) and are computed only when a
// receipt is requested, so the plain matvec path does not pay for them.
struct QmvReceipt {
    QmvStatus status = QmvStatus::Ok;
    uint32_t rows = 0;
    uint32_t cols = 0;
    QScaleType scale_type = QScaleType::Fp32;
    QmvKernel requested_kernel = QmvKernel::Auto;
    QmvKernel kernel_used = QmvKernel::None;
    bool cpu_avx2 = false;
    bool cpu_fma = false;
    uint64_t blocks = 0;
    uint64_t elements = 0;
    uint64_t matrix_digest = 0;
    uint64_t input_digest = 0;
    uint64_t output_digest = 0;
    QmvDispatchStats dispatch;

    std::string to_json() const;
};

// Computes y = M * x. On failure the status is returned and (except for
// OutputNonFinite, where y is fully written) y is left untouched when the
// failure is detected before the kernel runs. The optional receipt records the
// status, dispatch counters and digests.
QmvStatus qmatvec(const QmvMatrix & m, const QmvRequest & req,
                  QmvReceipt * receipt = nullptr);
QmvStatus qmatvec(const QmvMatrix & m, const float * x, size_t x_len,
                  float * y, size_t y_len, QmvKernel kernel = QmvKernel::Auto,
                  QmvReceipt * receipt = nullptr);

// -----------------------------------------------------------------------------
// Hashing / fp16 helpers
// -----------------------------------------------------------------------------

uint64_t fnv1a64(const void * data, size_t len,
                 uint64_t seed = 0xcbf29ce484222325ULL) noexcept;
std::string digest_hex(uint64_t digest);

// IEEE 754 binary16 <-> binary32. fp32_to_fp16 rounds half to even, maps
// overflow to +-inf and NaN to a quiet NaN.
float fp16_to_fp32(uint16_t h) noexcept;
uint16_t fp32_to_fp16(float f) noexcept;

} // namespace qmatvec
} // namespace cyber_llama
