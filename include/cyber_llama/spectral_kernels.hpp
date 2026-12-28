#pragma once

// Clean-room deterministic CPU kernels for spectral transforms and block
// quantization used by bounded KV codecs.
//
// Purely CLASSICAL CPU numerical code (C++17 standard library + runtime
// dispatched AVX2/FMA kernels). No quantum algorithm, quantum speedup, GPU or
// accelerator claim is made. Every fixture in the tests is synthetic.
//
// Provided kernels
// ---------------
//   * Walsh-Hadamard transform (FWHT), unnormalized or inverse-scaled (1/N),
//     for contiguous blocks of power-of-two length 8..4096.
//   * Orthonormal DCT-II and inverse DCT-III, for blocks of power-of-two
//     length 8..1024 (direct O(N^2) kernel; bounded on purpose).
//   * Symmetric (zero-centered) and asymmetric (min-offset) block
//     quantization/dequantization for 2..8 bits, arbitrary block sizes
//     1..4096, ragged final block supported.
//   * Outlier mask/scan (|x| > threshold) with a 0/1 byte mask.
//   * Reduction: count, sum, mean, sum of squares, population variance,
//     L2 norm and max |x| (double accumulation).
//
// Each operation has a scalar oracle and an AVX2+FMA implementation selected
// by runtime CPUID. Both operate on unaligned buffers. A ragged final block
// (count % block_size != 0) is zero-padded to block_size before transforming;
// only the logical outputs are written. Ragged transforms are therefore safe
// but not invertible across the padded tail. Exact in-place transforms
// (in == out) are supported; partial overlapping input/output ranges are
// rejected.
//
// Dispatch / receipts
// -------------------
// Global monotonic counters are incremented for every call (including
// rejected calls). A per-call optional DispatchReceipt records the status,
// requested and used kernel, CPU features, fallback flag and work units.
//
// Typed absence / errors
// ----------------------
// spectral_status_reason() renders "OK", "NODATA:<reason>" for empty or
// unsupported-kernel results, or "RED:<reason>" for invalid arguments,
// non-finite/overflow/underflow, buffer or shape errors. Failures are never
// reported as zero or success. On failure output buffers are undefined unless
// stated otherwise (validation failures leave them untouched).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace spectral_kernels {

constexpr uint32_t kMinFwhtBlock  = 8;
constexpr uint32_t kMaxFwhtBlock  = 4096;
constexpr uint32_t kMinDctBlock   = 8;
constexpr uint32_t kMaxDctBlock   = 1024;
constexpr uint32_t kMinQuantBlock = 1;
constexpr uint32_t kMaxQuantBlock = 4096;
constexpr uint8_t  kMinQuantBits  = 2;
constexpr uint8_t  kMaxQuantBits  = 8;

// Hard bounds to keep every call bounded and pointer arithmetic overflow-free.
constexpr uint64_t kMaxElements = uint64_t(1) << 24;
constexpr uint64_t kMaxBlocks   = uint64_t(1) << 20;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class SpectralStatus : int32_t {
    Ok               = 0,
    NullPointer      = -1,
    InvalidArgument  = -2,
    InvalidBlockSize = -3,
    InvalidCount     = -4,
    TooManyElements  = -5,
    NonFiniteInput   = -6,
    NonFiniteScale   = -7,
    ScaleOverflow    = -8,
    ScaleUnderflow   = -9,
    Overflow         = -10,
    OutputNonFinite  = -11,
    EmptyInput       = -12, // NODATA
    InvalidThreshold = -13,
    BufferTooSmall   = -14,
    InvalidBuffer    = -15,
    UnsupportedKernel = -16, // NODATA
    AllocationFailed = -17,
};

const char * spectral_status_reason(SpectralStatus status) noexcept;
bool spectral_status_ok(SpectralStatus status) noexcept;
bool spectral_status_is_nodata(SpectralStatus status) noexcept;

// -----------------------------------------------------------------------------
// Runtime dispatch / counters / receipt
// -----------------------------------------------------------------------------

enum class Kernel : uint8_t {
    Scalar = 0,
    Avx2   = 1,
    Auto   = 2,
    None   = 3,
};

const char * kernel_name(Kernel kernel) noexcept;

bool cpu_supports_avx2() noexcept;
bool cpu_supports_fma() noexcept;
bool avx2_kernel_compiled() noexcept;

// Pure selection policy (testable without the host CPU):
//   Scalar             -> Scalar
//   Avx2 with avx2+fma -> Avx2
//   Avx2 otherwise     -> Scalar with *fell_back = true (unless AVX2 was not
//                         compiled in, which also sets *fell_back = true)
//   Auto with avx2+fma -> Avx2, else Scalar (fallback flag stays false)
//   None               -> None
Kernel select_kernel(Kernel requested, bool have_avx2, bool have_fma,
                     bool avx2_compiled, bool * fell_back) noexcept;
Kernel select_kernel(Kernel requested, bool have_avx2, bool have_fma,
                     bool * fell_back) noexcept;
Kernel select_kernel(Kernel requested) noexcept;

enum class SpectralOp : uint8_t {
    Fwht = 0,
    Dct2 = 1,
    Idct2 = 2,
    Quantize = 3,
    Dequantize = 4,
    ScanOutliers = 5,
    ReduceStats = 6,
};

const char * spectral_op_name(SpectralOp op) noexcept;

struct DispatchStats {
    uint64_t calls = 0;           // every invocation, including rejected
    uint64_t scalar_calls = 0;    // calls that ran the scalar kernel
    uint64_t avx2_calls = 0;      // calls that ran the AVX2 kernel
    uint64_t fallback_calls = 0;  // explicit Avx2 request served by Scalar
    uint64_t blocks = 0;
    uint64_t elements = 0;
    uint64_t rejected = 0;        // calls returning a non-Ok status
};

struct DispatchReceipt {
    SpectralStatus status = SpectralStatus::Ok;
    SpectralOp op = SpectralOp::Fwht;
    Kernel requested = Kernel::Auto;
    Kernel kernel_used = Kernel::None;
    bool cpu_avx2 = false;
    bool cpu_fma = false;
    bool fell_back = false;
    uint64_t blocks = 0;
    uint64_t elements = 0;
    uint64_t scalar_calls = 0;
    uint64_t avx2_calls = 0;
    uint64_t fallback_calls = 0;
};

DispatchStats spectral_dispatch_counters() noexcept;
void spectral_dispatch_counters_reset() noexcept;

// -----------------------------------------------------------------------------
// Spectral transforms
// -----------------------------------------------------------------------------

// Unnormalized FWHT: H(H(x)) = N * x, ||H(x)||^2 = N * ||x||^2.
// normalize=true scales the output by 1/N so it is the inverse transform.
SpectralStatus fwht(const float * in, float * out, size_t count,
                    uint32_t block_size, bool normalize = false,
                    Kernel kernel = Kernel::Auto,
                    DispatchReceipt * receipt = nullptr);

// Orthonormal DCT-II (alpha(0)=sqrt(1/N), alpha(k>0)=sqrt(2/N)).
SpectralStatus dct2(const float * in, float * out, size_t count,
                    uint32_t block_size, Kernel kernel = Kernel::Auto,
                    DispatchReceipt * receipt = nullptr);

// Orthonormal inverse of dct2 (DCT-III).
SpectralStatus idct2(const float * in, float * out, size_t count,
                     uint32_t block_size, Kernel kernel = Kernel::Auto,
                     DispatchReceipt * receipt = nullptr);

// -----------------------------------------------------------------------------
// Block quantization / dequantization
// -----------------------------------------------------------------------------

enum class QuantMode : uint8_t {
    Symmetric  = 0, // scale = max|x| / qmax, codes in [-qmax, qmax]
    Asymmetric = 1, // scale = (max-min)/maxcode, offset = min, codes [0,maxcode]
};

const char * quant_mode_name(QuantMode mode) noexcept;

struct QuantConfig {
    uint32_t block_size = 32;
    QuantMode mode = QuantMode::Symmetric;
    uint8_t bits = 8;
};

struct QuantizedBuffer {
    QuantConfig config;
    size_t count = 0;
    // Per-block metadata (ceil(count / block_size) entries).
    std::vector<float> scales;
    std::vector<float> offsets; // 0 for symmetric blocks; min for asymmetric
    // One code per element. Symmetric codes are two's-complement int8 bit
    // patterns; asymmetric codes are unsigned in [0, 2^bits - 1].
    std::vector<uint8_t> codes;

    size_t num_blocks() const noexcept;
    SpectralStatus validate() const noexcept;
};

SpectralStatus quantize_blocks(const float * in, size_t count,
                               const QuantConfig & config,
                               QuantizedBuffer * out,
                               Kernel kernel = Kernel::Auto,
                               DispatchReceipt * receipt = nullptr);

SpectralStatus dequantize_blocks(const QuantizedBuffer & quantized,
                                 float * out, size_t out_count,
                                 Kernel kernel = Kernel::Auto,
                                 DispatchReceipt * receipt = nullptr);

// -----------------------------------------------------------------------------
// Outlier scan / reduction
// -----------------------------------------------------------------------------

struct OutlierScan {
    uint64_t count = 0;        // number of elements with |x| > threshold
    uint64_t first_index = 0;  // valid only when has_outlier is true
    bool has_outlier = false;
    float max_abs = 0.0f;      // max |x| over the whole input
};

// Marks mask[i] = 1 when |in[i]| > threshold, else 0. `mask` may be nullptr
// for a scan-only call (then mask_capacity must be 0 or is ignored).
SpectralStatus scan_outliers(const float * in, size_t count, float threshold,
                             uint8_t * mask, size_t mask_capacity,
                             OutlierScan * out = nullptr,
                             Kernel kernel = Kernel::Auto,
                             DispatchReceipt * receipt = nullptr);

struct ReductionStats {
    uint64_t count = 0;
    double sum = 0.0;
    double mean = 0.0;
    double sum_sq = 0.0;
    double variance = 0.0; // population variance E[(x-mean)^2]
    double l2_norm = 0.0;  // sqrt(sum_sq)
    double max_abs = 0.0;
};

SpectralStatus reduce_stats(const float * in, size_t count,
                            ReductionStats * out,
                            Kernel kernel = Kernel::Auto,
                            DispatchReceipt * receipt = nullptr);

} // namespace spectral_kernels
} // namespace cyber_llama
