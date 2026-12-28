// Clean-room deterministic block-quantized matrix-vector product (Q8_0-like).
//
// Classical CPU code only: scalar oracle + AVX2+FMA kernel with runtime CPUID
// dispatch. No quantum algorithm or speedup is claimed. See the header for the
// block layout, determinism and typed-absence contract.

#include "cyber_llama/qmatvec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#    define QMV_X86 1
#    include <immintrin.h>
#else
#    define QMV_X86 0
#endif

#if QMV_X86 && (defined(__GNUC__) || defined(__clang__))
#    define QMV_HAVE_AVX2_KERNEL 1
#    define QMV_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#    define QMV_HAVE_AVX2_KERNEL 0
#    define QMV_AVX2_TARGET
#endif

namespace cyber_llama {
namespace qmatvec {

// ===========================================================================
// Helpers
// ===========================================================================

namespace {

constexpr uint64_t kFnvPrime = 0x00000100000001b3ULL;

// Prototype bound: refuse matrices above 1 GiB instead of attempting a huge
// allocation. Callers that need more can raise this deliberately.
constexpr size_t kMaxMatrixBytes = size_t(1) << 30;

inline size_t scale_bytes(QScaleType type) noexcept {
    return type == QScaleType::Fp16 ? 2u : 4u;
}

inline float load_scale(const uint8_t * p, QScaleType type) noexcept {
    if (type == QScaleType::Fp16) {
        uint16_t h = 0;
        std::memcpy(&h, p, sizeof h);
        return fp16_to_fp32(h);
    }
    float f = 0.0f;
    std::memcpy(&f, p, sizeof f);
    return f;
}

inline bool all_finite(const float * data, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

// Deterministic round-half-to-even, independent of the floating-point
// environment (no nearbyint / rint).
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

inline void write_zero_block(uint8_t * dst, QScaleType type) noexcept {
    std::memset(dst, 0, qblock_bytes(type));
}

// Quantizes one block of up to kBlockSize values (the rest of the block is
// zero), choosing a symmetric scale = max_abs / 127.
QmvStatus quantize_block(const float * src, uint32_t n, uint8_t * dst,
                         QScaleType type) noexcept {
    float max_abs = 0.0f;
    for (uint32_t j = 0; j < n; ++j) {
        const float a = std::fabs(src[j]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    float d = max_abs / static_cast<float>(kMaxQ8);
    if (type == QScaleType::Fp16) {
        const uint16_t h = fp32_to_fp16(d);
        const float back = fp16_to_fp32(h);
        if (!std::isfinite(back)) {
            return QmvStatus::ScaleOverflow;
        }
        std::memcpy(dst, &h, sizeof h);
        d = back;
    } else {
        if (!std::isfinite(d)) {
            return QmvStatus::ScaleOverflow;
        }
        std::memcpy(dst, &d, sizeof d);
    }
    uint8_t * qs = dst + scale_bytes(type);
    if (!(d > 0.0f)) {
        // All-zero block, or a scale that underflowed to zero: encode as a
        // zero block rather than dividing by zero.
        write_zero_block(dst, type);
        return QmvStatus::Ok;
    }
    const float inv = 1.0f / d;
    if (!std::isfinite(inv)) {
        write_zero_block(dst, type);
        return QmvStatus::Ok;
    }
    for (uint32_t j = 0; j < kBlockSize; ++j) {
        const float v = j < n ? src[j] : 0.0f;
        float q = v * inv;
        if (q > static_cast<float>(kMaxQ8)) {
            q = static_cast<float>(kMaxQ8);
        } else if (q < -static_cast<float>(kMaxQ8)) {
            q = -static_cast<float>(kMaxQ8);
        }
        const int32_t qi = static_cast<int32_t>(round_half_even(q));
        qs[j] = static_cast<int8_t>(qi);
    }
    return QmvStatus::Ok;
}

// Rejects malformed scales in every block that matvec will read.
QmvStatus check_scales(const QmvMatrix & m) noexcept {
    const size_t bb = m.block_bytes();
    const uint32_t bpr = m.blocks_per_row_total();
    const uint32_t used = m.blocks_used();
    for (uint32_t r = 0; r < m.rows; ++r) {
        const uint8_t * row = m.data.data() + static_cast<size_t>(r) * bpr * bb;
        for (uint32_t b = 0; b < used; ++b) {
            const float d = load_scale(row + static_cast<size_t>(b) * bb, m.scale_type);
            if (!std::isfinite(d)) {
                return QmvStatus::NonFiniteScale;
            }
            if (d < 0.0f) {
                return QmvStatus::InvalidArgument;
            }
        }
    }
    return QmvStatus::Ok;
}

// --- scalar oracle ---------------------------------------------------------

float row_dot_scalar(const QmvMatrix & m, uint32_t r, const float * x) noexcept {
    const size_t bb = m.block_bytes();
    const size_t sb = scale_bytes(m.scale_type);
    const uint32_t bpr = m.blocks_per_row_total();
    const uint32_t used = m.blocks_used();
    const uint8_t * row = m.data.data() + static_cast<size_t>(r) * bpr * bb;

    double acc = 0.0;
    for (uint32_t b = 0; b < used; ++b) {
        const uint8_t * block = row + static_cast<size_t>(b) * bb;
        const double d = static_cast<double>(load_scale(block, m.scale_type));
        const int8_t * qs = reinterpret_cast<const int8_t *>(block + sb);
        const uint32_t base = b * kBlockSize;
        const uint32_t n = std::min<uint32_t>(kBlockSize, m.cols - base);
        for (uint32_t j = 0; j < n; ++j) {
            acc += d * static_cast<double>(qs[j]) * static_cast<double>(x[base + j]);
        }
    }
    return static_cast<float>(acc);
}

// --- AVX2+FMA kernel -------------------------------------------------------

#if QMV_HAVE_AVX2_KERNEL

QMV_AVX2_TARGET
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

QMV_AVX2_TARGET
__attribute__((noinline))
float row_dot_avx2(const QmvMatrix & m, uint32_t r, const float * x) noexcept {
    const size_t bb = m.block_bytes();
    const size_t sb = scale_bytes(m.scale_type);
    const uint32_t bpr = m.blocks_per_row_total();
    const uint32_t used = m.blocks_used();
    const uint8_t * row = m.data.data() + static_cast<size_t>(r) * bpr * bb;

    __m256 acc = _mm256_setzero_ps();
    double tail = 0.0;
    for (uint32_t b = 0; b < used; ++b) {
        const uint8_t * block = row + static_cast<size_t>(b) * bb;
        const float d = load_scale(block, m.scale_type);
        const __m256 dv = _mm256_set1_ps(d);
        const int8_t * qs = reinterpret_cast<const int8_t *>(block + sb);
        const uint32_t base = b * kBlockSize;
        const uint32_t n = std::min<uint32_t>(kBlockSize, m.cols - base);
        uint32_t j = 0;
        for (; j + 8 <= n; j += 8) {
            const __m128i q8 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i *>(qs + j));
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            const __m256 xv = _mm256_loadu_ps(x + base + j);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(qf, dv), xv, acc);
        }
        for (; j < n; ++j) {
            tail += static_cast<double>(d) * static_cast<double>(qs[j]) *
                    static_cast<double>(x[base + j]);
        }
    }
    return hsum256_ps(acc) + static_cast<float>(tail);
}

#endif // QMV_HAVE_AVX2_KERNEL

} // namespace

// ===========================================================================
// Status
// ===========================================================================

const char * qmv_status_reason(QmvStatus status) noexcept {
    switch (status) {
        case QmvStatus::Ok:                return "OK";
        case QmvStatus::NullPointer:       return "RED:null-pointer";
        case QmvStatus::InvalidArgument:   return "RED:invalid-argument";
        case QmvStatus::ShapeMismatch:     return "RED:shape-mismatch";
        case QmvStatus::NonFiniteInput:    return "RED:non-finite-input";
        case QmvStatus::NonFiniteScale:    return "RED:non-finite-scale";
        case QmvStatus::ScaleOverflow:     return "RED:scale-overflow";
        case QmvStatus::OutputNonFinite:   return "RED:output-non-finite";
        case QmvStatus::BufferTooSmall:    return "RED:buffer-too-small";
        case QmvStatus::EmptyMatrix:       return "NODATA:empty-matrix";
        case QmvStatus::UnsupportedKernel: return "NODATA:unsupported-kernel";
    }
    return "RED:unknown-status";
}

bool qmv_status_ok(QmvStatus status) noexcept {
    return status == QmvStatus::Ok;
}

bool qmv_status_is_nodata(QmvStatus status) noexcept {
    return status == QmvStatus::EmptyMatrix ||
           status == QmvStatus::UnsupportedKernel;
}

// ===========================================================================
// Layout / scale type
// ===========================================================================

const char * qscale_type_name(QScaleType type) noexcept {
    switch (type) {
        case QScaleType::Fp16: return "fp16";
        case QScaleType::Fp32: return "fp32";
    }
    return "unknown";
}

size_t qblock_bytes(QScaleType type) noexcept {
    switch (type) {
        case QScaleType::Fp16: return 2u + kBlockSize; // 34
        case QScaleType::Fp32: return 4u + kBlockSize; // 36
    }
    return 0;
}

// ===========================================================================
// CPU dispatch
// ===========================================================================

bool cpu_supports_avx2() noexcept {
#if QMV_X86 && (defined(__GNUC__) || defined(__clang__))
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
#if QMV_X86 && (defined(__GNUC__) || defined(__clang__))
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("fma") != 0;
    }();
    return supported;
#else
    return false;
#endif
}

const char * qmv_kernel_name(QmvKernel kernel) noexcept {
    switch (kernel) {
        case QmvKernel::Scalar: return "scalar";
        case QmvKernel::Avx2:   return "avx2";
        case QmvKernel::Auto:   return "auto";
        case QmvKernel::None:   return "none";
    }
    return "unknown";
}

QmvKernel qmv_select_kernel(QmvKernel requested, bool have_avx2, bool have_fma,
                            bool * fell_back) noexcept {
    if (fell_back != nullptr) {
        *fell_back = false;
    }
    switch (requested) {
        case QmvKernel::Scalar:
            return QmvKernel::Scalar;
        case QmvKernel::Avx2:
            if (have_avx2 && have_fma) {
                return QmvKernel::Avx2;
            }
            if (fell_back != nullptr) {
                *fell_back = true;
            }
            return QmvKernel::Scalar;
        case QmvKernel::Auto:
            return (have_avx2 && have_fma) ? QmvKernel::Avx2 : QmvKernel::Scalar;
        case QmvKernel::None:
            break;
    }
    return QmvKernel::Scalar;
}

QmvKernel qmv_select_kernel(QmvKernel requested) noexcept {
    return qmv_select_kernel(requested, cpu_supports_avx2(), cpu_supports_fma(), nullptr);
}

// ===========================================================================
// QmvMatrix
// ===========================================================================

size_t QmvMatrix::block_bytes() const noexcept {
    return qblock_bytes(scale_type);
}

uint32_t QmvMatrix::blocks_per_row() const noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(stride) + 31u) / 32u);
}

uint32_t QmvMatrix::blocks_per_row_total() const noexcept {
    // Callers use this only after validate(), which rejects overflow.
    return blocks_per_row() + row_pad_blocks;
}

uint32_t QmvMatrix::blocks_used() const noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(cols) + 31u) / 32u);
}

bool QmvMatrix::byte_count(size_t * out) const noexcept {
    const size_t bb = block_bytes();
    if (bb == 0) {
        return false;
    }
    const uint64_t bpr = static_cast<uint64_t>(blocks_per_row()) + row_pad_blocks;
    if (rows != 0 && bpr > std::numeric_limits<uint64_t>::max() / rows) {
        return false;
    }
    uint64_t total = static_cast<uint64_t>(rows) * bpr;
    if (total > std::numeric_limits<uint64_t>::max() / bb) {
        return false;
    }
    total *= bb;
    if (total != static_cast<uint64_t>(static_cast<size_t>(total))) {
        return false; // does not fit size_t
    }
    if (out != nullptr) {
        *out = static_cast<size_t>(total);
    }
    return true;
}

QmvStatus QmvMatrix::validate() const noexcept {
    if (scale_type != QScaleType::Fp16 && scale_type != QScaleType::Fp32) {
        return QmvStatus::InvalidArgument;
    }
    if (rows == 0 || cols == 0) {
        return QmvStatus::EmptyMatrix;
    }
    if (stride < cols) {
        return QmvStatus::InvalidArgument;
    }
    if (static_cast<uint64_t>(blocks_per_row()) + row_pad_blocks >
        std::numeric_limits<uint32_t>::max()) {
        return QmvStatus::InvalidArgument;
    }
    size_t expected = 0;
    if (!byte_count(&expected)) {
        return QmvStatus::InvalidArgument;
    }
    if (data.size() != expected) {
        return QmvStatus::ShapeMismatch;
    }
    return QmvStatus::Ok;
}

bool QmvMatrix::is_aligned(size_t alignment) const noexcept {
    if (alignment == 0 || data.empty()) {
        return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(data.data());
    return addr % alignment == 0;
}

// ===========================================================================
// Quantization
// ===========================================================================

QmvStatus qquantize_matrix(const float * src, uint32_t rows, uint32_t cols,
                           uint32_t src_row_stride,
                           const QmvQuantizeOptions & opts, QmvMatrix * out) {
    if (out == nullptr) {
        return QmvStatus::NullPointer;
    }
    if (rows == 0 || cols == 0) {
        return QmvStatus::EmptyMatrix;
    }
    if (src == nullptr) {
        return QmvStatus::NullPointer;
    }
    if (opts.scale_type != QScaleType::Fp16 && opts.scale_type != QScaleType::Fp32) {
        return QmvStatus::InvalidArgument;
    }
    const uint32_t src_stride = src_row_stride == 0 ? cols : src_row_stride;
    if (src_stride < cols) {
        return QmvStatus::ShapeMismatch;
    }
    const uint32_t stride = opts.stride == 0 ? cols : opts.stride;
    if (stride < cols) {
        return QmvStatus::InvalidArgument;
    }
    if (static_cast<size_t>(src_stride) >
        std::numeric_limits<size_t>::max() / static_cast<size_t>(rows)) {
        return QmvStatus::InvalidArgument;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        const float * row = src + static_cast<size_t>(r) * src_stride;
        if (!all_finite(row, cols)) {
            return QmvStatus::NonFiniteInput;
        }
    }

    QmvMatrix tmp;
    tmp.rows = rows;
    tmp.cols = cols;
    tmp.stride = stride;
    tmp.row_pad_blocks = opts.row_pad_blocks;
    tmp.scale_type = opts.scale_type;

    size_t bytes = 0;
    if (!tmp.byte_count(&bytes) || bytes > kMaxMatrixBytes) {
        return QmvStatus::InvalidArgument;
    }
    try {
        tmp.data.assign(bytes, 0);
    } catch (const std::bad_alloc &) {
        return QmvStatus::InvalidArgument;
    }

    const size_t bb = qblock_bytes(opts.scale_type);
    const uint64_t bpr = static_cast<uint64_t>(tmp.blocks_per_row()) +
                         static_cast<uint64_t>(opts.row_pad_blocks);
    const uint32_t used = tmp.blocks_used();
    for (uint32_t r = 0; r < rows; ++r) {
        const float * srow = src + static_cast<size_t>(r) * src_stride;
        uint8_t * drow = tmp.data.data() + static_cast<size_t>(r) *
                                             static_cast<size_t>(bpr) * bb;
        for (uint32_t b = 0; b < used; ++b) {
            const uint32_t base = b * kBlockSize;
            const uint32_t n = std::min<uint32_t>(kBlockSize, cols - base);
            const QmvStatus st = quantize_block(srow + base, n,
                                               drow + static_cast<size_t>(b) * bb,
                                               opts.scale_type);
            if (st != QmvStatus::Ok) {
                return st;
            }
        }
    }

    const QmvStatus st = tmp.validate();
    if (st != QmvStatus::Ok) {
        return st;
    }
    *out = std::move(tmp);
    return QmvStatus::Ok;
}

QmvStatus qdequantize_matrix(const QmvMatrix & m, float * out, size_t out_len,
                             uint32_t out_row_stride) {
    const QmvStatus st = m.validate();
    if (st != QmvStatus::Ok) {
        return st;
    }
    if (out == nullptr) {
        return QmvStatus::NullPointer;
    }
    const uint32_t ostride = out_row_stride == 0 ? m.cols : out_row_stride;
    if (ostride < m.cols) {
        return QmvStatus::InvalidArgument;
    }
    if (m.rows > 1 &&
        static_cast<size_t>(ostride) >
            (std::numeric_limits<size_t>::max() - m.cols) / (m.rows - 1)) {
        return QmvStatus::InvalidArgument;
    }
    const size_t required = static_cast<size_t>(m.rows - 1) * ostride + m.cols;
    if (out_len < required) {
        return QmvStatus::BufferTooSmall;
    }

    const size_t bb = m.block_bytes();
    const size_t sb = scale_bytes(m.scale_type);
    const uint32_t bpr = m.blocks_per_row_total();
    const uint32_t used = m.blocks_used();
    for (uint32_t r = 0; r < m.rows; ++r) {
        const uint8_t * row = m.data.data() + static_cast<size_t>(r) * bpr * bb;
        float * orow = out + static_cast<size_t>(r) * ostride;
        for (uint32_t b = 0; b < used; ++b) {
            const uint8_t * block = row + static_cast<size_t>(b) * bb;
            const float d = load_scale(block, m.scale_type);
            if (!std::isfinite(d)) {
                return QmvStatus::NonFiniteScale;
            }
            if (d < 0.0f) {
                return QmvStatus::InvalidArgument;
            }
            const int8_t * qs = reinterpret_cast<const int8_t *>(block + sb);
            const uint32_t base = b * kBlockSize;
            const uint32_t n = std::min<uint32_t>(kBlockSize, m.cols - base);
            for (uint32_t j = 0; j < n; ++j) {
                orow[base + j] = d * static_cast<float>(qs[j]);
            }
        }
    }
    return QmvStatus::Ok;
}

// ===========================================================================
// Matvec
// ===========================================================================

QmvStatus qmatvec(const QmvMatrix & m, const QmvRequest & req,
                  QmvReceipt * receipt) {
    QmvReceipt local;
    QmvReceipt & rc = receipt != nullptr ? *receipt : local;
    const bool want_digest = receipt != nullptr;
    rc = QmvReceipt{};
    rc.rows = m.rows;
    rc.cols = m.cols;
    rc.scale_type = m.scale_type;
    rc.requested_kernel = req.kernel;
    rc.cpu_avx2 = cpu_supports_avx2();
    rc.cpu_fma = cpu_supports_fma();
    if (want_digest && !m.data.empty()) {
        rc.matrix_digest = fnv1a64(m.data.data(), m.data.size());
    }

    QmvStatus st = m.validate();
    if (st != QmvStatus::Ok) {
        rc.status = st;
        return st;
    }
    if (req.x == nullptr || req.y == nullptr) {
        rc.status = QmvStatus::NullPointer;
        return rc.status;
    }
    if (req.x_len != m.cols || req.y_len != m.rows) {
        rc.status = QmvStatus::ShapeMismatch;
        return rc.status;
    }
    if (req.require_finite_vector && !all_finite(req.x, m.cols)) {
        rc.status = QmvStatus::NonFiniteInput;
        return rc.status;
    }

    bool fell_back = false;
    const QmvKernel kernel =
        qmv_select_kernel(req.kernel, rc.cpu_avx2, rc.cpu_fma, &fell_back);
    if (req.strict_kernel && fell_back) {
        rc.kernel_used = QmvKernel::None;
        rc.dispatch.calls = 1;
        rc.dispatch.fallback_calls = 1;
        rc.status = QmvStatus::UnsupportedKernel;
        return rc.status;
    }
    rc.kernel_used = kernel;

    st = check_scales(m);
    if (st != QmvStatus::Ok) {
        rc.status = st;
        return rc.status;
    }

    rc.dispatch.calls = 1;
    rc.dispatch.fallback_calls = fell_back ? 1 : 0;
    rc.dispatch.blocks = static_cast<uint64_t>(m.rows) * m.blocks_used();
    rc.dispatch.elements = static_cast<uint64_t>(m.rows) * m.cols;
    if (kernel == QmvKernel::Avx2) {
        rc.dispatch.avx2_calls = 1;
    } else {
        rc.dispatch.scalar_calls = 1;
    }
    rc.blocks = rc.dispatch.blocks;
    rc.elements = rc.dispatch.elements;

    if (kernel == QmvKernel::Avx2) {
#if QMV_HAVE_AVX2_KERNEL
        for (uint32_t r = 0; r < m.rows; ++r) {
            req.y[r] = row_dot_avx2(m, r, req.x);
        }
#else
        for (uint32_t r = 0; r < m.rows; ++r) {
            req.y[r] = row_dot_scalar(m, r, req.x);
        }
#endif
    } else {
        for (uint32_t r = 0; r < m.rows; ++r) {
            req.y[r] = row_dot_scalar(m, r, req.x);
        }
    }

    for (uint32_t r = 0; r < m.rows; ++r) {
        if (!std::isfinite(req.y[r])) {
            rc.status = QmvStatus::OutputNonFinite;
            return rc.status;
        }
    }

    if (want_digest) {
        rc.input_digest =
            fnv1a64(req.x, static_cast<size_t>(m.cols) * sizeof(float),
                    rc.matrix_digest);
        rc.output_digest =
            fnv1a64(req.y, static_cast<size_t>(m.rows) * sizeof(float));
    }
    rc.status = QmvStatus::Ok;
    return rc.status;
}

QmvStatus qmatvec(const QmvMatrix & m, const float * x, size_t x_len,
                  float * y, size_t y_len, QmvKernel kernel,
                  QmvReceipt * receipt) {
    QmvRequest req;
    req.x = x;
    req.x_len = x_len;
    req.y = y;
    req.y_len = y_len;
    req.kernel = kernel;
    return qmatvec(m, req, receipt);
}

// ===========================================================================
// Receipt / digest
// ===========================================================================

uint64_t fnv1a64(const void * data, size_t len, uint64_t seed) noexcept {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

std::string digest_hex(uint64_t digest) {
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx",
                  static_cast<unsigned long long>(digest));
    return std::string(buf);
}

std::string QmvReceipt::to_json() const {
    char buf[1024];
    std::snprintf(
        buf, sizeof buf,
        "{\"status\":%d,\"reason\":\"%s\",\"rows\":%u,\"cols\":%u,"
        "\"scale_type\":\"%s\",\"requested_kernel\":\"%s\","
        "\"kernel_used\":\"%s\",\"cpu_avx2\":%s,\"cpu_fma\":%s,"
        "\"blocks\":%llu,\"elements\":%llu,"
        "\"matrix_digest\":\"%s\",\"input_digest\":\"%s\","
        "\"output_digest\":\"%s\","
        "\"dispatch\":{\"calls\":%llu,\"scalar_calls\":%llu,"
        "\"avx2_calls\":%llu,\"fallback_calls\":%llu,"
        "\"blocks\":%llu,\"elements\":%llu}}",
        static_cast<int>(status), qmv_status_reason(status), rows, cols,
        qscale_type_name(scale_type), qmv_kernel_name(requested_kernel),
        qmv_kernel_name(kernel_used), cpu_avx2 ? "true" : "false",
        cpu_fma ? "true" : "false",
        static_cast<unsigned long long>(blocks),
        static_cast<unsigned long long>(elements),
        digest_hex(matrix_digest).c_str(), digest_hex(input_digest).c_str(),
        digest_hex(output_digest).c_str(),
        static_cast<unsigned long long>(dispatch.calls),
        static_cast<unsigned long long>(dispatch.scalar_calls),
        static_cast<unsigned long long>(dispatch.avx2_calls),
        static_cast<unsigned long long>(dispatch.fallback_calls),
        static_cast<unsigned long long>(dispatch.blocks),
        static_cast<unsigned long long>(dispatch.elements));
    return std::string(buf);
}

// ===========================================================================
// fp16 <-> fp32
// ===========================================================================

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t shift = 0;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                ++shift;
            }
            man &= 0x3FFu;
            bits = sign | ((113u - shift) << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof x);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        if (absx > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u);     // inf
    }
    if (absx == 0) {
        return sign;
    }
    const int32_t e = static_cast<int32_t>((absx >> 23) & 0xFFu) - 127;
    const uint32_t man = absx & 0x7FFFFFu;
    if (e >= -14) {
        int32_t he = e + 15;
        uint32_t hm = man >> 13;
        const uint32_t rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0)) {
            ++hm;
            if (hm == 0x400u) {
                hm = 0;
                ++he;
            }
        }
        if (he >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | hm);
    }
    // Half subnormal (or underflow to zero).
    const int32_t shift = -e - 1;
    if (shift >= 32) {
        return sign;
    }
    const uint32_t full = man | 0x800000u;
    uint32_t hm = full >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t rem = full & mask;
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (hm & 1u) != 0)) {
        ++hm;
    }
    if (hm >= 0x400u) {
        return static_cast<uint16_t>(sign | 0x0400u); // smallest normal
    }
    return static_cast<uint16_t>(sign | hm);
}

} // namespace qmatvec
} // namespace cyber_llama
