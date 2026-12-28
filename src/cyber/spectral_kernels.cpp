// Clean-room deterministic CPU kernels for spectral transforms, block
// quantization, outlier scanning and reductions.
//
// Classical CPU code only: scalar oracle + AVX2/FMA runtime-dispatched kernels.
// No quantum algorithm, speedup, GPU or accelerator claim is made. See the
// header for the contract, typed statuses and dispatch semantics.

#include "cyber_llama/spectral_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#    define SK_X86 1
#    include <immintrin.h>
#else
#    define SK_X86 0
#endif

#if SK_X86 && (defined(__GNUC__) || defined(__clang__))
#    define SK_HAVE_AVX2_KERNEL 1
#    define SK_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#    define SK_HAVE_AVX2_KERNEL 0
#    define SK_AVX2_TARGET
#endif

namespace cyber_llama {
namespace spectral_kernels {

// ===========================================================================
// Status helpers
// ===========================================================================

const char * spectral_status_reason(SpectralStatus status) noexcept {
    switch (status) {
        case SpectralStatus::Ok:                return "OK";
        case SpectralStatus::NullPointer:       return "RED:null-pointer";
        case SpectralStatus::InvalidArgument:   return "RED:invalid-argument";
        case SpectralStatus::InvalidBlockSize:  return "RED:invalid-block-size";
        case SpectralStatus::InvalidCount:      return "RED:invalid-count";
        case SpectralStatus::TooManyElements:   return "RED:too-many-elements";
        case SpectralStatus::NonFiniteInput:    return "RED:non-finite-input";
        case SpectralStatus::NonFiniteScale:    return "RED:non-finite-scale";
        case SpectralStatus::ScaleOverflow:     return "RED:scale-overflow";
        case SpectralStatus::ScaleUnderflow:    return "RED:scale-underflow";
        case SpectralStatus::Overflow:          return "RED:overflow";
        case SpectralStatus::OutputNonFinite:   return "RED:output-non-finite";
        case SpectralStatus::EmptyInput:        return "NODATA:empty-input";
        case SpectralStatus::InvalidThreshold:  return "RED:invalid-threshold";
        case SpectralStatus::BufferTooSmall:    return "RED:buffer-too-small";
        case SpectralStatus::InvalidBuffer:     return "RED:invalid-buffer";
        case SpectralStatus::UnsupportedKernel: return "NODATA:unsupported-kernel";
        case SpectralStatus::AllocationFailed:  return "RED:allocation-failed";
    }
    return "RED:unknown-status";
}

bool spectral_status_ok(SpectralStatus status) noexcept {
    return status == SpectralStatus::Ok;
}

bool spectral_status_is_nodata(SpectralStatus status) noexcept {
    return status == SpectralStatus::EmptyInput ||
           status == SpectralStatus::UnsupportedKernel;
}

// ===========================================================================
// CPU dispatch
// ===========================================================================

bool cpu_supports_avx2() noexcept {
#if SK_X86 && (defined(__GNUC__) || defined(__clang__))
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return supported;
#else
    return false;
#endif
}

bool cpu_supports_fma() noexcept {
#if SK_X86 && (defined(__GNUC__) || defined(__clang__))
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("fma") != 0;
    }();
    return supported;
#else
    return false;
#endif
}

bool avx2_kernel_compiled() noexcept {
    return SK_HAVE_AVX2_KERNEL != 0;
}

const char * kernel_name(Kernel kernel) noexcept {
    switch (kernel) {
        case Kernel::Scalar: return "scalar";
        case Kernel::Avx2:   return "avx2";
        case Kernel::Auto:   return "auto";
        case Kernel::None:   return "none";
    }
    return "unknown";
}

// Pure policy with an explicit compile-capability flag.
Kernel select_kernel(Kernel requested, bool have_avx2, bool have_fma,
                     bool avx2_compiled, bool * fell_back) noexcept {
    if (fell_back != nullptr) {
        *fell_back = false;
    }
    switch (requested) {
        case Kernel::Scalar:
            return Kernel::Scalar;
        case Kernel::Avx2:
            if (have_avx2 && have_fma && avx2_compiled) {
                return Kernel::Avx2;
            }
            if (fell_back != nullptr) {
                *fell_back = true;
            }
            return Kernel::Scalar;
        case Kernel::Auto:
            return (have_avx2 && have_fma && avx2_compiled)
                       ? Kernel::Avx2
                       : Kernel::Scalar;
        case Kernel::None:
            return Kernel::None;
    }
    return Kernel::Scalar;
}

Kernel select_kernel(Kernel requested, bool have_avx2, bool have_fma,
                     bool * fell_back) noexcept {
    return select_kernel(requested, have_avx2, have_fma,
                         SK_HAVE_AVX2_KERNEL != 0, fell_back);
}

Kernel select_kernel(Kernel requested) noexcept {
    return select_kernel(requested, cpu_supports_avx2(), cpu_supports_fma(),
                         SK_HAVE_AVX2_KERNEL != 0, nullptr);
}

const char * spectral_op_name(SpectralOp op) noexcept {
    switch (op) {
        case SpectralOp::Fwht:         return "fwht";
        case SpectralOp::Dct2:         return "dct2";
        case SpectralOp::Idct2:        return "idct2";
        case SpectralOp::Quantize:     return "quantize";
        case SpectralOp::Dequantize:   return "dequantize";
        case SpectralOp::ScanOutliers: return "scan_outliers";
        case SpectralOp::ReduceStats:  return "reduce_stats";
    }
    return "unknown";
}

// ===========================================================================
// Deterministic global dispatch counters
// ===========================================================================

namespace {

std::atomic<uint64_t> g_calls{0};
std::atomic<uint64_t> g_scalar_calls{0};
std::atomic<uint64_t> g_avx2_calls{0};
std::atomic<uint64_t> g_fallback_calls{0};
std::atomic<uint64_t> g_blocks{0};
std::atomic<uint64_t> g_elements{0};
std::atomic<uint64_t> g_rejected{0};

inline void counter_add(std::atomic<uint64_t> & c, uint64_t v) noexcept {
    c.fetch_add(v, std::memory_order_relaxed);
}

inline void record_kernel_run(DispatchReceipt & rc, Kernel used, bool fell_back,
                              uint64_t blocks, uint64_t elements) noexcept {
    rc.kernel_used = used;
    rc.fell_back = fell_back;
    rc.blocks = blocks;
    rc.elements = elements;
    if (used == Kernel::Avx2) {
        rc.avx2_calls = 1;
        counter_add(g_avx2_calls, 1);
    } else {
        rc.scalar_calls = 1;
        counter_add(g_scalar_calls, 1);
    }
    if (fell_back) {
        rc.fallback_calls = 1;
        counter_add(g_fallback_calls, 1);
    }
    counter_add(g_blocks, blocks);
    counter_add(g_elements, elements);
}

} // namespace

DispatchStats spectral_dispatch_counters() noexcept {
    DispatchStats s;
    s.calls = g_calls.load(std::memory_order_relaxed);
    s.scalar_calls = g_scalar_calls.load(std::memory_order_relaxed);
    s.avx2_calls = g_avx2_calls.load(std::memory_order_relaxed);
    s.fallback_calls = g_fallback_calls.load(std::memory_order_relaxed);
    s.blocks = g_blocks.load(std::memory_order_relaxed);
    s.elements = g_elements.load(std::memory_order_relaxed);
    s.rejected = g_rejected.load(std::memory_order_relaxed);
    return s;
}

void spectral_dispatch_counters_reset() noexcept {
    g_calls.store(0, std::memory_order_relaxed);
    g_scalar_calls.store(0, std::memory_order_relaxed);
    g_avx2_calls.store(0, std::memory_order_relaxed);
    g_fallback_calls.store(0, std::memory_order_relaxed);
    g_blocks.store(0, std::memory_order_relaxed);
    g_elements.store(0, std::memory_order_relaxed);
    g_rejected.store(0, std::memory_order_relaxed);
}

// ===========================================================================
// Common helpers
// ===========================================================================

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

inline bool is_power_of_two(uint32_t v) noexcept {
    return v != 0 && (v & (v - 1)) == 0;
}

inline bool all_finite(const float * data, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

// Deterministic round-half-to-even independent of the FP environment for
// values already clamped into a small integer range.
inline float round_half_even(float v) noexcept {
    const float fl = std::floor(v);
    const float frac = v - fl;
    if (frac > 0.5f) {
        return fl + 1.0f;
    }
    if (frac < 0.5f) {
        return fl;
    }
    const int64_t i = static_cast<int64_t>(fl);
    return ((i & 1) != 0) ? fl + 1.0f : fl;
}

inline bool ranges_overlap(const float * a, size_t a_count, const float * b,
                           size_t b_count) noexcept {
    if (a_count == 0 || b_count == 0 || a == b) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_count * sizeof(float);
    const uintptr_t b1 = b0 + b_count * sizeof(float);
    return a0 < b1 && b0 < a1;
}

inline size_t ceil_div(size_t a, size_t b) noexcept {
    return a / b + (a % b != 0 ? 1u : 0u);
}

inline SpectralStatus resolve_kernel(Kernel requested, bool have_avx2,
                                     bool have_fma, Kernel & used,
                                     bool & fell_back) noexcept {
    if (requested == Kernel::None) {
        used = Kernel::None;
        fell_back = false;
        return SpectralStatus::UnsupportedKernel;
    }
    used = select_kernel(requested, have_avx2, have_fma,
                         SK_HAVE_AVX2_KERNEL != 0, &fell_back);
    if (used == Kernel::None) {
        return SpectralStatus::UnsupportedKernel;
    }
    return SpectralStatus::Ok;
}

// ===========================================================================
// FWHT kernels
// ===========================================================================

void fwht_block_scalar(const float * in, float * out, uint32_t n,
                       bool normalize) noexcept {
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = in[i];
    }
    for (uint32_t len = 1; len < n; len <<= 1) {
        const uint32_t step = len << 1;
        for (uint32_t base = 0; base < n; base += step) {
            for (uint32_t j = 0; j < len; ++j) {
                const float u = out[base + j];
                const float v = out[base + j + len];
                out[base + j] = u + v;
                out[base + j + len] = u - v;
            }
        }
    }
    if (normalize) {
        const float inv = 1.0f / static_cast<float>(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i] *= inv;
        }
    }
}

#if SK_HAVE_AVX2_KERNEL
SK_AVX2_TARGET
void fwht_block_avx2(const float * in, float * out, uint32_t n,
                     bool normalize) noexcept {
    std::memcpy(out, in, static_cast<size_t>(n) * sizeof(float));
    for (uint32_t len = 1; len < n; len <<= 1) {
        const uint32_t step = len << 1;
        if (len >= 8) {
            for (uint32_t base = 0; base < n; base += step) {
                for (uint32_t j = 0; j < len; j += 8) {
                    const __m256 u =
                        _mm256_loadu_ps(out + base + j);
                    const __m256 v =
                        _mm256_loadu_ps(out + base + j + len);
                    _mm256_storeu_ps(out + base + j, _mm256_add_ps(u, v));
                    _mm256_storeu_ps(out + base + j + len,
                                     _mm256_sub_ps(u, v));
                }
            }
        } else {
            for (uint32_t base = 0; base < n; base += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const float u = out[base + j];
                    const float v = out[base + j + len];
                    out[base + j] = u + v;
                    out[base + j + len] = u - v;
                }
            }
        }
    }
    if (normalize) {
        const __m256 inv = _mm256_set1_ps(1.0f / static_cast<float>(n));
        for (uint32_t i = 0; i < n; i += 8) {
            __m256 v = _mm256_loadu_ps(out + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(v, inv));
        }
    }
}
#endif

// ===========================================================================
// DCT-II / IDCT kernels
// ===========================================================================

void build_dct_table(uint32_t n, bool transposed,
                     std::vector<float> & table) {
    table.resize(static_cast<size_t>(n) * static_cast<size_t>(n));
    const double inv_n = 1.0 / static_cast<double>(n);
    const double alpha0 = std::sqrt(inv_n);
    const double alpha = std::sqrt(2.0 * inv_n);
    for (uint32_t k = 0; k < n; ++k) {
        const double a = (k == 0) ? alpha0 : alpha;
        for (uint32_t j = 0; j < n; ++j) {
            const double angle =
                kPi * (static_cast<double>(j) + 0.5) * static_cast<double>(k) *
                inv_n;
            const float c = static_cast<float>(a * std::cos(angle));
            if (transposed) {
                table[static_cast<size_t>(j) * n + k] = c;
            } else {
                table[static_cast<size_t>(k) * n + j] = c;
            }
        }
    }
}

void dct_block_scalar(const float * in, float * out, uint32_t n,
                      const std::vector<float> & table) noexcept {
    for (uint32_t row = 0; row < n; ++row) {
        const float * t = table.data() + static_cast<size_t>(row) * n;
        double acc = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            acc += static_cast<double>(in[j]) * static_cast<double>(t[j]);
        }
        out[row] = static_cast<float>(acc);
    }
}

#if SK_HAVE_AVX2_KERNEL
SK_AVX2_TARGET
void dct_block_avx2(const float * in, float * out, uint32_t n,
                    const std::vector<float> & table) noexcept {
    for (uint32_t row = 0; row < n; ++row) {
        const float * t = table.data() + static_cast<size_t>(row) * n;
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        uint32_t j = 0;
        for (; j + 8 <= n; j += 8) {
            const __m256 xv = _mm256_loadu_ps(in + j);
            const __m256 tv = _mm256_loadu_ps(t + j);
            const __m256d xlo =
                _mm256_cvtps_pd(_mm256_castps256_ps128(xv));
            const __m256d xhi =
                _mm256_cvtps_pd(_mm256_extractf128_ps(xv, 1));
            const __m256d tlo =
                _mm256_cvtps_pd(_mm256_castps256_ps128(tv));
            const __m256d thi =
                _mm256_cvtps_pd(_mm256_extractf128_ps(tv, 1));
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(xlo, tlo));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(xhi, thi));
        }
        const __m256d sum = _mm256_add_pd(acc0, acc1);
        alignas(32) double lanes[4];
        _mm256_store_pd(lanes, sum);
        double acc = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        for (; j < n; ++j) {
            acc += static_cast<double>(in[j]) * static_cast<double>(t[j]);
        }
        out[row] = static_cast<float>(acc);
    }
}
#endif

// ===========================================================================
// Quantization helpers and kernels
// ===========================================================================

struct BlockParams {
    float scale = 0.0f;
    float offset = 0.0f;
    int32_t qmin = 0;
    int32_t qmax = 0;
    bool zero_scale = true;
};

inline int32_t sym_qmax(uint8_t bits) noexcept {
    return (1 << (bits - 1)) - 1;
}

inline int32_t asym_qmax(uint8_t bits) noexcept {
    return (1 << bits) - 1;
}

SpectralStatus compute_block_params(const float * block, uint32_t n,
                                    const QuantConfig & cfg,
                                    BlockParams & p) noexcept {
    const int32_t limit = (cfg.mode == QuantMode::Symmetric)
                              ? sym_qmax(cfg.bits)
                              : asym_qmax(cfg.bits);
    p.qmin = (cfg.mode == QuantMode::Symmetric) ? -limit : 0;
    p.qmax = limit;

    if (cfg.mode == QuantMode::Symmetric) {
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            const float a = std::fabs(block[i]);
            if (a > max_abs) {
                max_abs = a;
            }
        }
        p.offset = 0.0f;
        if (max_abs == 0.0f) {
            p.scale = 0.0f;
            p.zero_scale = true;
            return SpectralStatus::Ok;
        }
        const float scale = max_abs / static_cast<float>(limit);
        if (!std::isfinite(scale)) {
            return SpectralStatus::ScaleOverflow;
        }
        if (scale == 0.0f) {
            return SpectralStatus::ScaleUnderflow;
        }
        p.scale = scale;
        p.zero_scale = false;
        return SpectralStatus::Ok;
    }

    float lo = block[0];
    float hi = block[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (block[i] < lo) {
            lo = block[i];
        }
        if (block[i] > hi) {
            hi = block[i];
        }
    }
    p.offset = lo;
    if (lo == hi) {
        p.scale = 0.0f;
        p.zero_scale = true;
        return SpectralStatus::Ok;
    }
    const double delta = static_cast<double>(hi) - static_cast<double>(lo);
    const double scale_d = delta / static_cast<double>(limit);
    if (!std::isfinite(scale_d)) {
        return SpectralStatus::ScaleOverflow;
    }
    const float scale = static_cast<float>(scale_d);
    if (!std::isfinite(scale)) {
        return SpectralStatus::ScaleOverflow;
    }
    if (scale == 0.0f) {
        return SpectralStatus::ScaleUnderflow;
    }
    p.scale = scale;
    p.zero_scale = false;
    return SpectralStatus::Ok;
}

inline uint8_t quantize_scalar_value(float v, const BlockParams & p,
                                     QuantMode mode) noexcept {
    if (p.zero_scale) {
        return 0;
    }
    float qf;
    if (mode == QuantMode::Symmetric) {
        qf = v / p.scale;
    } else {
        qf = (v - p.offset) / p.scale;
    }
    if (qf < static_cast<float>(p.qmin)) {
        qf = static_cast<float>(p.qmin);
    } else if (qf > static_cast<float>(p.qmax)) {
        qf = static_cast<float>(p.qmax);
    }
    const float r = round_half_even(qf);
    int32_t q = static_cast<int32_t>(r);
    if (q < p.qmin) {
        q = p.qmin;
    } else if (q > p.qmax) {
        q = p.qmax;
    }
    if (mode == QuantMode::Symmetric) {
        return static_cast<uint8_t>(static_cast<int8_t>(q));
    }
    return static_cast<uint8_t>(q);
}

void quantize_block_scalar(const float * block, uint32_t n,
                           const QuantConfig & cfg, const BlockParams & p,
                           uint8_t * codes) noexcept {
    if (p.zero_scale) {
        std::memset(codes, 0, n);
        return;
    }
    for (uint32_t i = 0; i < n; ++i) {
        codes[i] = quantize_scalar_value(block[i], p, cfg.mode);
    }
}

#if SK_HAVE_AVX2_KERNEL
SK_AVX2_TARGET
void quantize_block_avx2(const float * block, uint32_t n,
                         const QuantConfig & cfg, const BlockParams & p,
                         uint8_t * codes) noexcept {
    if (p.zero_scale) {
        std::memset(codes, 0, n);
        return;
    }
    const __m256 vscale = _mm256_set1_ps(p.scale);
    const __m256 voffset = _mm256_set1_ps(p.offset);
    const __m256 vmin = _mm256_set1_ps(static_cast<float>(p.qmin));
    const __m256 vmax = _mm256_set1_ps(static_cast<float>(p.qmax));
    const bool sym = cfg.mode == QuantMode::Symmetric;
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(block + i);
        if (!sym) {
            v = _mm256_sub_ps(v, voffset);
        }
        __m256 qf = _mm256_div_ps(v, vscale);
        qf = _mm256_max_ps(qf, vmin);
        qf = _mm256_min_ps(qf, vmax);
        const __m256 r =
            _mm256_round_ps(qf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i qi = _mm256_cvtps_epi32(r);
        const __m128i lo = _mm256_castsi256_si128(qi);
        const __m128i hi = _mm256_extracti128_si256(qi, 1);
        const __m128i p16 = _mm_packs_epi32(lo, hi);
        const __m128i p8 = sym ? _mm_packs_epi16(p16, p16)
                               : _mm_packus_epi16(p16, p16);
        alignas(16) uint8_t packed[16];
        _mm_store_si128(reinterpret_cast<__m128i *>(packed), p8);
        std::memcpy(codes + i, packed, 8);
    }
    for (; i < n; ++i) {
        codes[i] = quantize_scalar_value(block[i], p, cfg.mode);
    }
}
#endif

void dequantize_block_scalar(const uint8_t * codes, uint32_t n,
                             const QuantConfig & cfg, float scale, float offset,
                             float * out) noexcept {
    const bool sym = cfg.mode == QuantMode::Symmetric;
    for (uint32_t i = 0; i < n; ++i) {
        int32_t q;
        if (sym) {
            const uint8_t c = codes[i];
            q = (c <= 127u) ? static_cast<int32_t>(c)
                            : static_cast<int32_t>(c) - 256;
        } else {
            q = static_cast<int32_t>(codes[i]);
        }
        out[i] = static_cast<float>(q) * scale + offset;
    }
}

#if SK_HAVE_AVX2_KERNEL
SK_AVX2_TARGET
void dequantize_block_avx2(const uint8_t * codes, uint32_t n,
                           const QuantConfig & cfg, float scale, float offset,
                           float * out) noexcept {
    const bool sym = cfg.mode == QuantMode::Symmetric;
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 voffset = _mm256_set1_ps(offset);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t raw = 0;
        std::memcpy(&raw, codes + i, sizeof raw);
        const __m128i bytes =
            _mm_cvtsi64_si128(static_cast<long long>(raw));
        const __m256i qi = sym ? _mm256_cvtepi8_epi32(bytes)
                               : _mm256_cvtepu8_epi32(bytes);
        const __m256 qf = _mm256_cvtepi32_ps(qi);
        const __m256 y = _mm256_add_ps(_mm256_mul_ps(qf, vscale), voffset);
        _mm256_storeu_ps(out + i, y);
    }
    if (i < n) {
        dequantize_block_scalar(codes + i, n - i, cfg, scale, offset, out + i);
    }
}
#endif

// ===========================================================================
// Outlier scan kernels
// ===========================================================================

void scan_outliers_scalar(const float * in, size_t count, float threshold,
                          uint8_t * mask, OutlierScan & result) noexcept {
    result = OutlierScan{};
    for (size_t i = 0; i < count; ++i) {
        const float a = std::fabs(in[i]);
        if (a > result.max_abs) {
            result.max_abs = a;
        }
        const bool outlier = a > threshold;
        if (mask != nullptr) {
            mask[i] = outlier ? 1u : 0u;
        }
        if (outlier) {
            if (!result.has_outlier) {
                result.has_outlier = true;
                result.first_index = static_cast<uint64_t>(i);
            }
            result.count += 1;
        }
    }
}

#if SK_HAVE_AVX2_KERNEL
SK_AVX2_TARGET
void scan_outliers_avx2(const float * in, size_t count, float threshold,
                        uint8_t * mask, OutlierScan & result) noexcept {
    result = OutlierScan{};
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vthresh = _mm256_set1_ps(threshold);
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        const __m256 a = _mm256_and_ps(v, abs_mask);
        vmax = _mm256_max_ps(vmax, a);
        const __m256 cmp = _mm256_cmp_ps(a, vthresh, _CMP_GT_OQ);
        const int bits = _mm256_movemask_ps(cmp);
        if (mask != nullptr) {
            for (int b = 0; b < 8; ++b) {
                mask[i + static_cast<size_t>(b)] =
                    ((bits >> b) & 1) ? 1u : 0u;
            }
        }
        if (result.count == 0 && bits != 0) {
            const int idx = __builtin_ctz(static_cast<unsigned>(bits));
            result.has_outlier = true;
            result.first_index =
                static_cast<uint64_t>(i) + static_cast<uint64_t>(idx);
        }
        result.count += static_cast<uint64_t>(__builtin_popcount(
            static_cast<unsigned>(bits)));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    float max_abs = 0.0f;
    for (int b = 0; b < 8; ++b) {
        if (lanes[b] > max_abs) {
            max_abs = lanes[b];
        }
    }
    for (; i < count; ++i) {
        const float a = std::fabs(in[i]);
        if (a > max_abs) {
            max_abs = a;
        }
        const bool outlier = a > threshold;
        if (mask != nullptr) {
            mask[i] = outlier ? 1u : 0u;
        }
        if (outlier) {
            if (!result.has_outlier) {
                result.has_outlier = true;
                result.first_index = static_cast<uint64_t>(i);
            }
            result.count += 1;
        }
    }
    result.max_abs = max_abs;
}
#endif

// ===========================================================================
// Reduction kernels
// ===========================================================================

void reduce_stats_scalar(const float * in, size_t count,
                         ReductionStats & out) noexcept {
    double sum = 0.0;
    double sum_sq = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(in[i]);
        sum += v;
        sum_sq += v * v;
        const double a = std::fabs(v);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const double mean = sum / static_cast<double>(count);
    double centered = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double d = static_cast<double>(in[i]) - mean;
        centered += d * d;
    }
    out = ReductionStats{};
    out.count = static_cast<uint64_t>(count);
    out.sum = sum;
    out.mean = mean;
    out.sum_sq = sum_sq;
    out.variance = centered / static_cast<double>(count);
    out.l2_norm = std::sqrt(sum_sq);
    out.max_abs = max_abs;
}

#if SK_HAVE_AVX2_KERNEL
SK_AVX2_TARGET
void reduce_stats_avx2(const float * in, size_t count,
                       ReductionStats & out) noexcept {
    __m256d sum0 = _mm256_setzero_pd();
    __m256d sum1 = _mm256_setzero_pd();
    __m256d sq0 = _mm256_setzero_pd();
    __m256d sq1 = _mm256_setzero_pd();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        const __m256 a = _mm256_and_ps(v, abs_mask);
        vmax = _mm256_max_ps(vmax, a);
        const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        sum0 = _mm256_add_pd(sum0, d0);
        sum1 = _mm256_add_pd(sum1, d1);
        sq0 = _mm256_add_pd(sq0, _mm256_mul_pd(d0, d0));
        sq1 = _mm256_add_pd(sq1, _mm256_mul_pd(d1, d1));
    }
    alignas(32) double s0[4];
    alignas(32) double s1[4];
    alignas(32) double q0[4];
    alignas(32) double q1[4];
    alignas(32) float max_lanes[8];
    _mm256_store_pd(s0, sum0);
    _mm256_store_pd(s1, sum1);
    _mm256_store_pd(q0, sq0);
    _mm256_store_pd(q1, sq1);
    _mm256_store_ps(max_lanes, vmax);
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int k = 0; k < 4; ++k) {
        sum += s0[k] + s1[k];
        sum_sq += q0[k] + q1[k];
    }
    double max_abs = 0.0;
    for (int k = 0; k < 8; ++k) {
        if (static_cast<double>(max_lanes[k]) > max_abs) {
            max_abs = static_cast<double>(max_lanes[k]);
        }
    }
    for (; i < count; ++i) {
        const double v = static_cast<double>(in[i]);
        sum += v;
        sum_sq += v * v;
        const double a = std::fabs(v);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const double mean = sum / static_cast<double>(count);
    const __m256d vmean = _mm256_set1_pd(mean);
    __m256d c0 = _mm256_setzero_pd();
    __m256d c1 = _mm256_setzero_pd();
    i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        const __m256d d0 = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm256_castps256_ps128(v)), vmean);
        const __m256d d1 = _mm256_sub_pd(
            _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), vmean);
        c0 = _mm256_add_pd(c0, _mm256_mul_pd(d0, d0));
        c1 = _mm256_add_pd(c1, _mm256_mul_pd(d1, d1));
    }
    alignas(32) double cc0[4];
    alignas(32) double cc1[4];
    _mm256_store_pd(cc0, c0);
    _mm256_store_pd(cc1, c1);
    double centered = 0.0;
    for (int k = 0; k < 4; ++k) {
        centered += cc0[k] + cc1[k];
    }
    for (; i < count; ++i) {
        const double d = static_cast<double>(in[i]) - mean;
        centered += d * d;
    }
    out = ReductionStats{};
    out.count = static_cast<uint64_t>(count);
    out.sum = sum;
    out.mean = mean;
    out.sum_sq = sum_sq;
    out.variance = centered / static_cast<double>(count);
    out.l2_norm = std::sqrt(sum_sq);
    out.max_abs = max_abs;
}
#endif

} // namespace

// ===========================================================================
// Public API: transforms
// ===========================================================================

SpectralStatus fwht(const float * in, float * out, size_t count,
                    uint32_t block_size, bool normalize, Kernel kernel,
                    DispatchReceipt * receipt) {
    DispatchReceipt local;
    DispatchReceipt & rc = receipt != nullptr ? *receipt : local;
    rc = DispatchReceipt{};
    rc.op = SpectralOp::Fwht;
    rc.requested = kernel;
    rc.cpu_avx2 = cpu_supports_avx2();
    rc.cpu_fma = cpu_supports_fma();
    counter_add(g_calls, 1);

    auto fail = [&](SpectralStatus st) {
        rc.status = st;
        counter_add(g_rejected, 1);
        return st;
    };

    if (count == 0) {
        return fail(SpectralStatus::EmptyInput);
    }
    if (count > kMaxElements) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (in == nullptr || out == nullptr) {
        return fail(SpectralStatus::NullPointer);
    }
    if (block_size < kMinFwhtBlock || block_size > kMaxFwhtBlock ||
        !is_power_of_two(block_size)) {
        return fail(SpectralStatus::InvalidBlockSize);
    }
    if (ranges_overlap(in, count, out, count)) {
        return fail(SpectralStatus::InvalidArgument);
    }
    const uint64_t blocks = ceil_div(count, block_size);
    if (blocks > kMaxBlocks) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (!all_finite(in, count)) {
        return fail(SpectralStatus::NonFiniteInput);
    }

    Kernel used = Kernel::None;
    bool fell_back = false;
    SpectralStatus st = resolve_kernel(kernel, rc.cpu_avx2, rc.cpu_fma, used,
                                       fell_back);
    if (st != SpectralStatus::Ok) {
        return fail(st);
    }
    record_kernel_run(rc, used, fell_back, blocks, count);

    alignas(32) float block[kMaxFwhtBlock];
    for (size_t offset = 0; offset < count; offset += block_size) {
        const uint32_t rem = static_cast<uint32_t>(
            std::min<size_t>(block_size, count - offset));
        std::memcpy(block, in + offset, static_cast<size_t>(rem) * sizeof(float));
        if (rem < block_size) {
            std::memset(block + rem, 0,
                        static_cast<size_t>(block_size - rem) * sizeof(float));
        }
#if SK_HAVE_AVX2_KERNEL
        if (used == Kernel::Avx2) {
            fwht_block_avx2(block, block, block_size, normalize);
        } else
#endif
        {
            fwht_block_scalar(block, block, block_size, normalize);
        }
        for (uint32_t j = 0; j < block_size; ++j) {
            if (!std::isfinite(block[j])) {
                return fail(SpectralStatus::Overflow);
            }
        }
        std::memcpy(out + offset, block, static_cast<size_t>(rem) * sizeof(float));
    }
    rc.status = SpectralStatus::Ok;
    return SpectralStatus::Ok;
}

namespace {

SpectralStatus dct_impl(const float * in, float * out, size_t count,
                        uint32_t block_size, bool inverse, Kernel kernel,
                        DispatchReceipt * receipt) {
    DispatchReceipt local;
    DispatchReceipt & rc = receipt != nullptr ? *receipt : local;
    rc = DispatchReceipt{};
    rc.op = inverse ? SpectralOp::Idct2 : SpectralOp::Dct2;
    rc.requested = kernel;
    rc.cpu_avx2 = cpu_supports_avx2();
    rc.cpu_fma = cpu_supports_fma();
    counter_add(g_calls, 1);

    auto fail = [&](SpectralStatus st) {
        rc.status = st;
        counter_add(g_rejected, 1);
        return st;
    };

    if (count == 0) {
        return fail(SpectralStatus::EmptyInput);
    }
    if (count > kMaxElements) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (in == nullptr || out == nullptr) {
        return fail(SpectralStatus::NullPointer);
    }
    if (block_size < kMinDctBlock || block_size > kMaxDctBlock ||
        !is_power_of_two(block_size)) {
        return fail(SpectralStatus::InvalidBlockSize);
    }
    if (ranges_overlap(in, count, out, count)) {
        return fail(SpectralStatus::InvalidArgument);
    }
    const uint64_t blocks = ceil_div(count, block_size);
    if (blocks > kMaxBlocks) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (!all_finite(in, count)) {
        return fail(SpectralStatus::NonFiniteInput);
    }

    Kernel used = Kernel::None;
    bool fell_back = false;
    SpectralStatus st = resolve_kernel(kernel, rc.cpu_avx2, rc.cpu_fma, used,
                                       fell_back);
    if (st != SpectralStatus::Ok) {
        return fail(st);
    }

    std::vector<float> table;
    try {
        build_dct_table(block_size, inverse, table);
    } catch (const std::bad_alloc &) {
        return fail(SpectralStatus::AllocationFailed);
    }

    record_kernel_run(rc, used, fell_back, blocks, count);

    alignas(32) float block_in[kMaxDctBlock];
    alignas(32) float block_out[kMaxDctBlock];
    for (size_t offset = 0; offset < count; offset += block_size) {
        const uint32_t rem = static_cast<uint32_t>(
            std::min<size_t>(block_size, count - offset));
        std::memcpy(block_in, in + offset,
                    static_cast<size_t>(rem) * sizeof(float));
        if (rem < block_size) {
            std::memset(block_in + rem, 0,
                        static_cast<size_t>(block_size - rem) * sizeof(float));
        }
#if SK_HAVE_AVX2_KERNEL
        if (used == Kernel::Avx2) {
            dct_block_avx2(block_in, block_out, block_size, table);
        } else
#endif
        {
            dct_block_scalar(block_in, block_out, block_size, table);
        }
        for (uint32_t j = 0; j < block_size; ++j) {
            if (!std::isfinite(block_out[j])) {
                return fail(SpectralStatus::Overflow);
            }
        }
        std::memcpy(out + offset, block_out,
                    static_cast<size_t>(rem) * sizeof(float));
    }
    rc.status = SpectralStatus::Ok;
    return SpectralStatus::Ok;
}

} // namespace

SpectralStatus dct2(const float * in, float * out, size_t count,
                    uint32_t block_size, Kernel kernel,
                    DispatchReceipt * receipt) {
    return dct_impl(in, out, count, block_size, false, kernel, receipt);
}

SpectralStatus idct2(const float * in, float * out, size_t count,
                     uint32_t block_size, Kernel kernel,
                     DispatchReceipt * receipt) {
    return dct_impl(in, out, count, block_size, true, kernel, receipt);
}

// ===========================================================================
// Public API: quantization
// ===========================================================================

const char * quant_mode_name(QuantMode mode) noexcept {
    switch (mode) {
        case QuantMode::Symmetric:  return "symmetric";
        case QuantMode::Asymmetric: return "asymmetric";
    }
    return "unknown";
}

size_t QuantizedBuffer::num_blocks() const noexcept {
    if (config.block_size == 0) {
        return 0;
    }
    return ceil_div(count, config.block_size);
}

SpectralStatus QuantizedBuffer::validate() const noexcept {
    if (count == 0) {
        return SpectralStatus::EmptyInput;
    }
    if (count > kMaxElements) {
        return SpectralStatus::TooManyElements;
    }
    if (config.mode != QuantMode::Symmetric &&
        config.mode != QuantMode::Asymmetric) {
        return SpectralStatus::InvalidArgument;
    }
    if (config.block_size < kMinQuantBlock ||
        config.block_size > kMaxQuantBlock) {
        return SpectralStatus::InvalidBlockSize;
    }
    if (config.bits < kMinQuantBits || config.bits > kMaxQuantBits) {
        return SpectralStatus::InvalidArgument;
    }
    const uint64_t nb = num_blocks();
    if (nb > kMaxBlocks) {
        return SpectralStatus::TooManyElements;
    }
    if (codes.size() != count) {
        return SpectralStatus::InvalidBuffer;
    }
    if (scales.size() != nb || offsets.size() != nb) {
        return SpectralStatus::InvalidBuffer;
    }
    const int32_t limit = (config.mode == QuantMode::Symmetric)
                              ? sym_qmax(config.bits)
                              : asym_qmax(config.bits);
    for (uint64_t b = 0; b < nb; ++b) {
        const float scale = scales[static_cast<size_t>(b)];
        const float offset = offsets[static_cast<size_t>(b)];
        if (!std::isfinite(scale) || !std::isfinite(offset)) {
            return SpectralStatus::NonFiniteScale;
        }
        if (scale < 0.0f) {
            return SpectralStatus::InvalidBuffer;
        }
    }
    for (size_t i = 0; i < codes.size(); ++i) {
        const uint8_t c = codes[i];
        if (config.mode == QuantMode::Symmetric) {
            const int32_t q = (c <= 127u) ? static_cast<int32_t>(c)
                                          : static_cast<int32_t>(c) - 256;
            if (q < -limit || q > limit) {
                return SpectralStatus::InvalidBuffer;
            }
        } else if (static_cast<int32_t>(c) > limit) {
            return SpectralStatus::InvalidBuffer;
        }
    }
    return SpectralStatus::Ok;
}

// ===========================================================================
// Public API: quantize / dequantize
// ===========================================================================

SpectralStatus quantize_blocks(const float * in, size_t count,
                               const QuantConfig & config,
                               QuantizedBuffer * out, Kernel kernel,
                               DispatchReceipt * receipt) {
    DispatchReceipt local;
    DispatchReceipt & rc = receipt != nullptr ? *receipt : local;
    rc = DispatchReceipt{};
    rc.op = SpectralOp::Quantize;
    rc.requested = kernel;
    rc.cpu_avx2 = cpu_supports_avx2();
    rc.cpu_fma = cpu_supports_fma();
    counter_add(g_calls, 1);

    auto fail = [&](SpectralStatus st) {
        rc.status = st;
        counter_add(g_rejected, 1);
        return st;
    };

    if (count == 0) {
        return fail(SpectralStatus::EmptyInput);
    }
    if (count > kMaxElements) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (in == nullptr || out == nullptr) {
        return fail(SpectralStatus::NullPointer);
    }
    if (config.mode != QuantMode::Symmetric &&
        config.mode != QuantMode::Asymmetric) {
        return fail(SpectralStatus::InvalidArgument);
    }
    if (config.block_size < kMinQuantBlock ||
        config.block_size > kMaxQuantBlock) {
        return fail(SpectralStatus::InvalidBlockSize);
    }
    if (config.bits < kMinQuantBits || config.bits > kMaxQuantBits) {
        return fail(SpectralStatus::InvalidArgument);
    }
    const uint64_t blocks = ceil_div(count, config.block_size);
    if (blocks > kMaxBlocks) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (!all_finite(in, count)) {
        return fail(SpectralStatus::NonFiniteInput);
    }

    Kernel used = Kernel::None;
    bool fell_back = false;
    SpectralStatus st = resolve_kernel(kernel, rc.cpu_avx2, rc.cpu_fma, used,
                                       fell_back);
    if (st != SpectralStatus::Ok) {
        return fail(st);
    }

    QuantizedBuffer tmp;
    tmp.config = config;
    tmp.count = count;
    try {
        tmp.scales.resize(static_cast<size_t>(blocks));
        tmp.offsets.resize(static_cast<size_t>(blocks));
        tmp.codes.resize(count);
    } catch (const std::bad_alloc &) {
        return fail(SpectralStatus::AllocationFailed);
    }

    record_kernel_run(rc, used, fell_back, blocks, count);

    for (size_t b = 0; b < static_cast<size_t>(blocks); ++b) {
        const size_t offset = b * config.block_size;
        const uint32_t n = static_cast<uint32_t>(
            std::min<size_t>(config.block_size, count - offset));
        BlockParams p;
        st = compute_block_params(in + offset, n, config, p);
        if (st != SpectralStatus::Ok) {
            return fail(st);
        }
        tmp.scales[b] = p.scale;
        tmp.offsets[b] = p.offset;
#if SK_HAVE_AVX2_KERNEL
        if (used == Kernel::Avx2) {
            quantize_block_avx2(in + offset, n, config, p, tmp.codes.data() + offset);
        } else
#endif
        {
            quantize_block_scalar(in + offset, n, config, p,
                                  tmp.codes.data() + offset);
        }
    }
    *out = std::move(tmp);
    rc.status = SpectralStatus::Ok;
    return SpectralStatus::Ok;
}

SpectralStatus dequantize_blocks(const QuantizedBuffer & quantized,
                                 float * out, size_t out_count, Kernel kernel,
                                 DispatchReceipt * receipt) {
    DispatchReceipt local;
    DispatchReceipt & rc = receipt != nullptr ? *receipt : local;
    rc = DispatchReceipt{};
    rc.op = SpectralOp::Dequantize;
    rc.requested = kernel;
    rc.cpu_avx2 = cpu_supports_avx2();
    rc.cpu_fma = cpu_supports_fma();
    counter_add(g_calls, 1);

    auto fail = [&](SpectralStatus st) {
        rc.status = st;
        counter_add(g_rejected, 1);
        return st;
    };

    SpectralStatus st = quantized.validate();
    if (st != SpectralStatus::Ok) {
        return fail(st);
    }
    if (out == nullptr) {
        return fail(SpectralStatus::NullPointer);
    }
    if (out_count < quantized.count) {
        return fail(SpectralStatus::BufferTooSmall);
    }

    Kernel used = Kernel::None;
    bool fell_back = false;
    st = resolve_kernel(kernel, rc.cpu_avx2, rc.cpu_fma, used, fell_back);
    if (st != SpectralStatus::Ok) {
        return fail(st);
    }

    const uint64_t blocks = quantized.num_blocks();
    record_kernel_run(rc, used, fell_back, blocks, quantized.count);

    const uint32_t bs = quantized.config.block_size;
    for (size_t b = 0; b < static_cast<size_t>(blocks); ++b) {
        const size_t offset = b * bs;
        const uint32_t n = static_cast<uint32_t>(
            std::min<size_t>(bs, quantized.count - offset));
        const float scale = quantized.scales[b];
        const float off = quantized.offsets[b];
#if SK_HAVE_AVX2_KERNEL
        if (used == Kernel::Avx2) {
            dequantize_block_avx2(quantized.codes.data() + offset, n,
                                  quantized.config, scale, off, out + offset);
        } else
#endif
        {
            dequantize_block_scalar(quantized.codes.data() + offset, n,
                                    quantized.config, scale, off, out + offset);
        }
        for (uint32_t j = 0; j < n; ++j) {
            if (!std::isfinite(out[offset + j])) {
                return fail(SpectralStatus::Overflow);
            }
        }
    }
    rc.status = SpectralStatus::Ok;
    return SpectralStatus::Ok;
}

// ===========================================================================
// Public API: outlier scan
// ===========================================================================

SpectralStatus scan_outliers(const float * in, size_t count, float threshold,
                             uint8_t * mask, size_t mask_capacity,
                             OutlierScan * out, Kernel kernel,
                             DispatchReceipt * receipt) {
    DispatchReceipt local;
    DispatchReceipt & rc = receipt != nullptr ? *receipt : local;
    rc = DispatchReceipt{};
    rc.op = SpectralOp::ScanOutliers;
    rc.requested = kernel;
    rc.cpu_avx2 = cpu_supports_avx2();
    rc.cpu_fma = cpu_supports_fma();
    counter_add(g_calls, 1);

    auto fail = [&](SpectralStatus st) {
        rc.status = st;
        counter_add(g_rejected, 1);
        return st;
    };

    if (count == 0) {
        return fail(SpectralStatus::EmptyInput);
    }
    if (count > kMaxElements) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (in == nullptr) {
        return fail(SpectralStatus::NullPointer);
    }
    if (!std::isfinite(threshold) || threshold < 0.0f) {
        return fail(SpectralStatus::InvalidThreshold);
    }
    if (mask != nullptr && mask_capacity < count) {
        return fail(SpectralStatus::BufferTooSmall);
    }
    if (!all_finite(in, count)) {
        return fail(SpectralStatus::NonFiniteInput);
    }

    Kernel used = Kernel::None;
    bool fell_back = false;
    SpectralStatus st = resolve_kernel(kernel, rc.cpu_avx2, rc.cpu_fma, used,
                                       fell_back);
    if (st != SpectralStatus::Ok) {
        return fail(st);
    }
    record_kernel_run(rc, used, fell_back, 1, count);

    OutlierScan result;
#if SK_HAVE_AVX2_KERNEL
    if (used == Kernel::Avx2) {
        scan_outliers_avx2(in, count, threshold, mask, result);
    } else
#endif
    {
        scan_outliers_scalar(in, count, threshold, mask, result);
    }
    if (out != nullptr) {
        *out = result;
    }
    rc.status = SpectralStatus::Ok;
    return SpectralStatus::Ok;
}

// ===========================================================================
// Public API: reductions
// ===========================================================================

SpectralStatus reduce_stats(const float * in, size_t count,
                            ReductionStats * out, Kernel kernel,
                            DispatchReceipt * receipt) {
    DispatchReceipt local;
    DispatchReceipt & rc = receipt != nullptr ? *receipt : local;
    rc = DispatchReceipt{};
    rc.op = SpectralOp::ReduceStats;
    rc.requested = kernel;
    rc.cpu_avx2 = cpu_supports_avx2();
    rc.cpu_fma = cpu_supports_fma();
    counter_add(g_calls, 1);

    auto fail = [&](SpectralStatus st) {
        rc.status = st;
        counter_add(g_rejected, 1);
        return st;
    };

    if (out == nullptr) {
        return fail(SpectralStatus::NullPointer);
    }
    if (count == 0) {
        return fail(SpectralStatus::EmptyInput);
    }
    if (count > kMaxElements) {
        return fail(SpectralStatus::TooManyElements);
    }
    if (in == nullptr) {
        return fail(SpectralStatus::NullPointer);
    }
    if (!all_finite(in, count)) {
        return fail(SpectralStatus::NonFiniteInput);
    }

    Kernel used = Kernel::None;
    bool fell_back = false;
    SpectralStatus st = resolve_kernel(kernel, rc.cpu_avx2, rc.cpu_fma, used,
                                       fell_back);
    if (st != SpectralStatus::Ok) {
        return fail(st);
    }
    record_kernel_run(rc, used, fell_back, 1, count);

    ReductionStats result;
#if SK_HAVE_AVX2_KERNEL
    if (used == Kernel::Avx2) {
        reduce_stats_avx2(in, count, result);
    } else
#endif
    {
        reduce_stats_scalar(in, count, result);
    }
    if (!std::isfinite(result.sum) || !std::isfinite(result.mean) ||
        !std::isfinite(result.sum_sq) || !std::isfinite(result.variance) ||
        !std::isfinite(result.l2_norm) || !std::isfinite(result.max_abs)) {
        return fail(SpectralStatus::Overflow);
    }
    *out = result;
    rc.status = SpectralStatus::Ok;
    return SpectralStatus::Ok;
}

} // namespace spectral_kernels
} // namespace cyber_llama
