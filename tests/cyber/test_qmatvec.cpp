// Standalone C++17 test for the clean-room Q8_0-like quantized matvec
// prototype (include/cyber_llama/qmatvec.hpp, src/cyber/qmatvec.cpp).
//
// Zero external test framework dependencies. All matrices and vectors are
// SYNTHETIC (deterministic splitmix64). This is classical CPU code: no quantum
// algorithm or speedup is claimed.

#include "cyber_llama/qmatvec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::qmatvec;

// --- deterministic synthetic data ------------------------------------------

uint64_t g_state = 0x9E3779B97F4A7C15ULL;

uint64_t next_u64() {
    g_state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double next_unit() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(next_unit());
}

std::vector<float> make_random(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (float & x : v) {
        x = next_val(lo, hi);
    }
    return v;
}

bool close_rel(float a, float b, float tol = 1e-5f) {
    if (a == b) {
        return true;
    }
    const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
    const double scale = std::max({1.0, std::fabs(static_cast<double>(a)),
                                  std::fabs(static_cast<double>(b))});
    return diff <= static_cast<double>(tol) * scale;
}

bool have_avx2() {
    return cpu_supports_avx2() && cpu_supports_fma();
}

QmvMatrix quantize(const std::vector<float> & src, uint32_t rows, uint32_t cols,
                   QScaleType type, uint32_t stride = 0, uint32_t pad = 0) {
    QmvQuantizeOptions opts;
    opts.scale_type = type;
    opts.stride = stride;
    opts.row_pad_blocks = pad;
    QmvMatrix m;
    const QmvStatus st =
        qquantize_matrix(src.data(), rows, cols, 0, opts, &m);
    CHECK_MSG(st == QmvStatus::Ok,
              std::string("qquantize status=") + qmv_status_reason(st));
    return m;
}

// ===========================================================================
// fp16 codec
// ===========================================================================

void test_fp16() {
    CHECK(fp16_to_fp32(0x0000) == 0.0f);
    CHECK(std::signbit(fp16_to_fp32(0x8000)));
    CHECK(fp16_to_fp32(0x3C00) == 1.0f);
    CHECK(fp16_to_fp32(0xC000) == -2.0f);
    CHECK(fp16_to_fp32(0x7BFF) == 65504.0f);
    CHECK(std::isinf(fp16_to_fp32(0x7C00)));
    CHECK(std::isnan(fp16_to_fp32(0x7E00)));
    // smallest positive subnormal and largest subnormal
    CHECK(fp16_to_fp32(0x0001) == 5.960464477539063e-08f);
    CHECK(fp16_to_fp32(0x03FF) == 6.097555160522461e-05f);

    int mismatches = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const float f = fp16_to_fp32(static_cast<uint16_t>(h));
        if (std::isnan(f)) {
            continue;
        }
        if (fp32_to_fp16(f) != static_cast<uint16_t>(h)) {
            ++mismatches;
        }
    }
    CHECK_MSG(mismatches == 0,
              "fp16 round-trip mismatches=" + std::to_string(mismatches));

    CHECK(fp32_to_fp16(1.0f) == 0x3C00);
    // exact ties round to even
    CHECK(fp32_to_fp16(1.0f + 0x1p-11f) == 0x3C00);
    CHECK(fp32_to_fp16(1.0f + 0x1p-10f + 0x1p-11f) == 0x3C02);
    CHECK(std::isinf(fp16_to_fp32(fp32_to_fp16(1e30f))));
    CHECK(std::isnan(fp16_to_fp32(
        fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()))));
}

// ===========================================================================
// Layout / validation
// ===========================================================================

void test_layout() {
    CHECK(qblock_bytes(QScaleType::Fp16) == 34);
    CHECK(qblock_bytes(QScaleType::Fp32) == 36);
    CHECK(qblock_bytes(static_cast<QScaleType>(9)) == 0);

    QmvMatrix m;
    m.rows = 3;
    m.cols = 33;
    m.stride = 65;
    m.row_pad_blocks = 1;
    m.scale_type = QScaleType::Fp32;
    CHECK(m.blocks_per_row() == 3);
    CHECK(m.blocks_used() == 2);
    CHECK(m.blocks_per_row_total() == 4);
    size_t bytes = 0;
    CHECK(m.byte_count(&bytes));
    CHECK(bytes == 3u * 4u * 36u);
    m.data.assign(bytes, 0);
    CHECK(m.validate() == QmvStatus::Ok);
    CHECK(m.is_aligned(1));
    CHECK(m.is_aligned(alignof(std::max_align_t)));
    CHECK(!m.is_aligned(0));

    m.data.pop_back();
    CHECK(m.validate() == QmvStatus::ShapeMismatch);
    m.data.push_back(0);

    m.stride = 32; // < cols
    CHECK(m.validate() == QmvStatus::InvalidArgument);
    m.stride = 65;

    m.scale_type = static_cast<QScaleType>(9);
    CHECK(m.validate() == QmvStatus::InvalidArgument);
    m.scale_type = QScaleType::Fp16; // data was sized for fp32
    CHECK(m.validate() == QmvStatus::ShapeMismatch);

    // overflow-safe byte count
    QmvMatrix huge;
    huge.rows = 0xFFFFFFFFu;
    huge.cols = 32;
    huge.stride = 32;
    huge.row_pad_blocks = 0xFFFFFFFFu;
    huge.scale_type = QScaleType::Fp32;
    size_t huge_bytes = 0;
    CHECK(!huge.byte_count(&huge_bytes));
    CHECK(huge.validate() == QmvStatus::InvalidArgument);

    QmvMatrix empty;
    empty.scale_type = QScaleType::Fp32;
    CHECK(empty.validate() == QmvStatus::EmptyMatrix);
    CHECK(qmv_status_is_nodata(QmvStatus::EmptyMatrix));
    CHECK(std::string(qmv_status_reason(QmvStatus::EmptyMatrix))
              .rfind("NODATA:", 0) == 0);
    CHECK(!qmv_status_is_nodata(QmvStatus::ShapeMismatch));
    CHECK(qmv_status_reason(QmvStatus::Ok) == std::string("OK"));
}

// ===========================================================================
// Quantization / dequantization
// ===========================================================================

void test_quantization() {
    const uint32_t rows = 7;
    const uint32_t cols = 65; // ragged: 3 blocks, last one has 1 element
    const std::vector<float> src = make_random(size_t(rows) * cols, -3.0f, 3.0f);

    for (QScaleType type : {QScaleType::Fp32, QScaleType::Fp16}) {
        const QmvMatrix m = quantize(src, rows, cols, type);
        CHECK(m.validate() == QmvStatus::Ok);
        CHECK(m.data.size() == size_t(rows) * 3u * qblock_bytes(type));

        std::vector<float> back(size_t(rows) * cols, 0.0f);
        CHECK(qdequantize_matrix(m, back.data(), back.size()) == QmvStatus::Ok);
        double err_sq = 0.0;
        double ref_sq = 0.0;
        float max_abs_err = 0.0f;
        for (size_t i = 0; i < src.size(); ++i) {
            const double diff = double(back[i]) - double(src[i]);
            err_sq += diff * diff;
            ref_sq += double(src[i]) * double(src[i]);
            max_abs_err = std::max(max_abs_err, std::fabs(back[i] - src[i]));
        }
        const double rel = std::sqrt(err_sq / ref_sq);
        CHECK_MSG(rel < 0.02, "relative L2 quantization error=" +
                                 std::to_string(rel));
        CHECK_MSG(max_abs_err < 0.05f,
                  "max abs quantization error=" + std::to_string(max_abs_err));

        // deterministic bytes
        const QmvMatrix m2 = quantize(src, rows, cols, type);
        CHECK(m2.data == m.data);
        CHECK(fnv1a64(m.data.data(), m.data.size()) ==
              fnv1a64(m2.data.data(), m2.data.size()));
    }

    // all-zero matrix -> zero blocks and zero output
    const std::vector<float> zeros(size_t(rows) * cols, 0.0f);
    const QmvMatrix z = quantize(zeros, rows, cols, QScaleType::Fp16);
    bool all_zero = true;
    for (uint8_t byte : z.data) {
        if (byte != 0) {
            all_zero = false;
        }
    }
    CHECK(all_zero);
    std::vector<float> y(rows, -1.0f);
    const std::vector<float> x(cols, 1.0f);
    CHECK(qmatvec(z, x.data(), x.size(), y.data(), y.size()) == QmvStatus::Ok);
    for (float v : y) {
        CHECK(v == 0.0f);
    }
}

// ===========================================================================
// Exact one-block oracle + zero-block contribution
// ===========================================================================

void test_exact_block() {
    QmvMatrix m;
    m.rows = 1;
    m.cols = 32;
    m.stride = 32;
    m.scale_type = QScaleType::Fp32;
    m.data.assign(36, 0);
    const float d = 0.5f;
    std::memcpy(m.data.data(), &d, sizeof d);
    int8_t * qs = reinterpret_cast<int8_t *>(m.data.data() + 4);
    for (int j = 0; j < 32; ++j) {
        qs[j] = static_cast<int8_t>(j - 16);
    }
    std::vector<float> x(32);
    for (uint32_t j = 0; j < 32; ++j) {
        x[j] = (j % 3 == 0) ? 1.5f : (j % 3 == 1 ? -0.25f : 0.75f);
    }
    double expect = 0.0;
    for (uint32_t j = 0; j < 32; ++j) {
        expect += double(d) * double(qs[j]) * double(x[j]);
    }
    float y = 0.0f;
    CHECK(qmatvec(m, x.data(), x.size(), &y, 1, QmvKernel::Scalar) ==
          QmvStatus::Ok);
    CHECK(close_rel(y, static_cast<float>(expect)));
    if (have_avx2()) {
        float ya = 0.0f;
        CHECK(qmatvec(m, x.data(), x.size(), &ya, 1, QmvKernel::Avx2) ==
              QmvStatus::Ok);
        CHECK(close_rel(ya, y));
    }

    // second block is a zero block: it must contribute exactly zero
    QmvMatrix mz;
    mz.rows = 1;
    mz.cols = 64;
    mz.stride = 64;
    mz.scale_type = QScaleType::Fp32;
    mz.data.assign(72, 0);
    std::memcpy(mz.data.data(), &d, sizeof d);
    int8_t * qs0 = reinterpret_cast<int8_t *>(mz.data.data() + 4);
    for (int j = 0; j < 32; ++j) {
        qs0[j] = 1;
    }
    std::vector<float> xz(64, 1.0f);
    float yz = 0.0f;
    CHECK(qmatvec(mz, xz.data(), xz.size(), &yz, 1, QmvKernel::Scalar) ==
          QmvStatus::Ok);
    CHECK(yz == 32.0f * d);
}

// ===========================================================================
// Scalar vs AVX2 parity across sizes
// ===========================================================================

void test_parity() {
    const uint32_t sizes[] = {1,   2,   7,   8,   9,   15,  16,  17,  31,
                              32,  33,  47,  63,  64,  65,  95,  96,  97,
                              127, 128, 129, 255, 256, 257, 511, 512, 1000};
    const uint32_t rows = 5;
    for (QScaleType type : {QScaleType::Fp32, QScaleType::Fp16}) {
        for (uint32_t cols : sizes) {
            const std::vector<float> src =
                make_random(size_t(rows) * cols, -2.0f, 2.0f);
            const QmvMatrix m = quantize(src, rows, cols, type);
            const std::vector<float> x = make_random(cols);
            std::vector<float> ys(rows, 0.0f);
            std::vector<float> ya(rows, 0.0f);

            QmvReceipt rs;
            CHECK(qmatvec(m, x.data(), x.size(), ys.data(), ys.size(),
                          QmvKernel::Scalar, &rs) == QmvStatus::Ok);
            CHECK(rs.kernel_used == QmvKernel::Scalar);
            CHECK(rs.dispatch.scalar_calls == 1);
            CHECK(rs.dispatch.avx2_calls == 0);

            if (have_avx2()) {
                QmvReceipt ra;
                CHECK(qmatvec(m, x.data(), x.size(), ya.data(), ya.size(),
                              QmvKernel::Avx2, &ra) == QmvStatus::Ok);
                CHECK(ra.kernel_used == QmvKernel::Avx2);
                CHECK(ra.dispatch.avx2_calls == 1);
                CHECK(ra.dispatch.scalar_calls == 0);
                CHECK(ra.dispatch.fallback_calls == 0);
                for (uint32_t r = 0; r < rows; ++r) {
                    CHECK_MSG(close_rel(ys[r], ya[r]),
                              "parity cols=" + std::to_string(cols) +
                                  " row=" + std::to_string(r) +
                                  " scalar=" + std::to_string(ys[r]) +
                                  " avx2=" + std::to_string(ya[r]));
                }
            } else {
                // Typed NODATA when an unavailable kernel is required.
                QmvRequest req;
                req.x = x.data();
                req.x_len = x.size();
                req.y = ya.data();
                req.y_len = ya.size();
                req.kernel = QmvKernel::Avx2;
                req.strict_kernel = true;
                QmvReceipt rr;
                CHECK(qmatvec(m, req, &rr) == QmvStatus::UnsupportedKernel);
                CHECK(qmv_status_is_nodata(rr.status));
                CHECK(rr.kernel_used == QmvKernel::None);
            }
        }
    }
}

// ===========================================================================
// Aligned / padded / ragged layouts
// ===========================================================================

void test_padded() {
    struct Case {
        uint32_t cols;
        uint32_t stride;
        uint32_t pad;
    };
    const Case cases[] = {
        {1, 1, 0},     {1, 32, 2},    {17, 17, 1},  {17, 48, 3},
        {33, 33, 0},   {33, 64, 2},   {33, 96, 1},  {64, 64, 5},
        {65, 65, 0},   {65, 96, 2},   {100, 100, 7}, {100, 128, 0},
    };
    const uint32_t rows = 4;
    for (QScaleType type : {QScaleType::Fp32, QScaleType::Fp16}) {
        for (const Case & c : cases) {
            const std::vector<float> src =
                make_random(size_t(rows) * c.cols, -1.5f, 1.5f);
            const QmvMatrix ref = quantize(src, rows, c.cols, type);
            const QmvMatrix pad =
                quantize(src, rows, c.cols, type, c.stride, c.pad);
            CHECK(pad.validate() == QmvStatus::Ok);
            CHECK(pad.stride == c.stride);
            CHECK(pad.data.size() == size_t(rows) *
                                         (pad.blocks_per_row() + c.pad) *
                                         qblock_bytes(type));

            const std::vector<float> x = make_random(c.cols);
            std::vector<float> y_ref(rows, 0.0f);
            std::vector<float> y_pad(rows, 0.0f);
            CHECK(qmatvec(ref, x.data(), x.size(), y_ref.data(), y_ref.size(),
                          QmvKernel::Scalar) == QmvStatus::Ok);
            CHECK(qmatvec(pad, x.data(), x.size(), y_pad.data(), y_pad.size(),
                          QmvKernel::Scalar) == QmvStatus::Ok);
            // Same block contents in the same order -> bit-identical.
            CHECK(std::memcmp(y_ref.data(), y_pad.data(),
                              rows * sizeof(float)) == 0);

            std::vector<float> d_ref(size_t(rows) * c.cols, 0.0f);
            std::vector<float> d_pad(size_t(rows) * c.cols, 0.0f);
            CHECK(qdequantize_matrix(ref, d_ref.data(), d_ref.size()) ==
                  QmvStatus::Ok);
            CHECK(qdequantize_matrix(pad, d_pad.data(), d_pad.size()) ==
                  QmvStatus::Ok);
            CHECK(std::memcmp(d_ref.data(), d_pad.data(),
                              d_ref.size() * sizeof(float)) == 0);

            if (have_avx2()) {
                std::vector<float> y_avx(rows, 0.0f);
                CHECK(qmatvec(pad, x.data(), x.size(), y_avx.data(),
                              y_avx.size(), QmvKernel::Avx2) == QmvStatus::Ok);
                for (uint32_t r = 0; r < rows; ++r) {
                    CHECK(close_rel(y_ref[r], y_avx[r]));
                }
            }
        }
    }
}

// ===========================================================================
// Dispatch selection / counters
// ===========================================================================

void test_dispatch() {
    bool fell = true;
    CHECK(qmv_select_kernel(QmvKernel::Scalar, true, true, &fell) ==
          QmvKernel::Scalar);
    CHECK(!fell);
    CHECK(qmv_select_kernel(QmvKernel::Scalar, false, false, &fell) ==
          QmvKernel::Scalar);
    CHECK(!fell);
    CHECK(qmv_select_kernel(QmvKernel::Avx2, true, true, &fell) ==
          QmvKernel::Avx2);
    CHECK(!fell);
    CHECK(qmv_select_kernel(QmvKernel::Avx2, false, true, &fell) ==
          QmvKernel::Scalar);
    CHECK(fell);
    CHECK(qmv_select_kernel(QmvKernel::Avx2, true, false, &fell) ==
          QmvKernel::Scalar);
    CHECK(fell);
    CHECK(qmv_select_kernel(QmvKernel::Auto, true, true, &fell) ==
          QmvKernel::Avx2);
    CHECK(!fell);
    CHECK(qmv_select_kernel(QmvKernel::Auto, false, false, &fell) ==
          QmvKernel::Scalar);
    CHECK(!fell);
    CHECK(qmv_select_kernel(QmvKernel::Avx2, true, true, nullptr) ==
          QmvKernel::Avx2);

    const bool host = have_avx2();
    CHECK(qmv_select_kernel(QmvKernel::Auto) ==
          (host ? QmvKernel::Avx2 : QmvKernel::Scalar));
    CHECK(qmv_select_kernel(QmvKernel::Scalar) == QmvKernel::Scalar);

    // Receipt counters for a real call.
    const uint32_t rows = 3;
    const uint32_t cols = 40;
    const std::vector<float> src = make_random(size_t(rows) * cols);
    const QmvMatrix m = quantize(src, rows, cols, QScaleType::Fp32);
    const std::vector<float> x = make_random(cols);
    std::vector<float> y(rows, 0.0f);
    QmvReceipt r;
    CHECK(qmatvec(m, x.data(), x.size(), y.data(), y.size(),
                  QmvKernel::Scalar, &r) == QmvStatus::Ok);
    CHECK(r.dispatch.calls == 1);
    CHECK(r.dispatch.scalar_calls == 1);
    CHECK(r.dispatch.avx2_calls == 0);
    CHECK(r.dispatch.blocks == uint64_t(rows) * 2u);
    CHECK(r.dispatch.elements == uint64_t(rows) * cols);
    if (have_avx2()) {
        CHECK(qmatvec(m, x.data(), x.size(), y.data(), y.size(),
                      QmvKernel::Auto, &r) == QmvStatus::Ok);
        CHECK(r.kernel_used == QmvKernel::Avx2);
        CHECK(r.dispatch.avx2_calls == 1);
        CHECK(r.dispatch.scalar_calls == 0);
    }
}

// ===========================================================================
// Guards: invalid / overflow / NaN
// ===========================================================================

void test_guards() {
    const uint32_t rows = 3;
    const uint32_t cols = 40;
    const std::vector<float> src = make_random(size_t(rows) * cols);
    const QmvMatrix m = quantize(src, rows, cols, QScaleType::Fp32);
    const std::vector<float> x = make_random(cols);
    std::vector<float> y(rows, 0.0f);
    QmvReceipt rc;

    CHECK(qmatvec(m, nullptr, cols, y.data(), rows, QmvKernel::Auto, &rc) ==
          QmvStatus::NullPointer);
    CHECK(rc.status == QmvStatus::NullPointer);
    CHECK(qmatvec(m, x.data(), cols, nullptr, rows, QmvKernel::Auto, &rc) ==
          QmvStatus::NullPointer);
    CHECK(qmatvec(m, x.data(), cols - 1, y.data(), rows, QmvKernel::Auto, &rc) ==
          QmvStatus::ShapeMismatch);
    CHECK(qmatvec(m, x.data(), cols, y.data(), rows - 1, QmvKernel::Auto, &rc) ==
          QmvStatus::ShapeMismatch);

    std::vector<float> bad = x;
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(qmatvec(m, bad.data(), cols, y.data(), rows, QmvKernel::Auto, &rc) ==
          QmvStatus::NonFiniteInput);
    CHECK(qmv_status_reason(rc.status) == std::string("RED:non-finite-input"));
    bad[3] = std::numeric_limits<float>::infinity();
    CHECK(qmatvec(m, bad.data(), cols, y.data(), rows, QmvKernel::Auto, &rc) ==
          QmvStatus::NonFiniteInput);

    // empty matrix -> typed NODATA
    QmvMatrix empty;
    empty.scale_type = QScaleType::Fp32;
    CHECK(qmatvec(empty, x.data(), cols, y.data(), 0, QmvKernel::Auto, &rc) ==
          QmvStatus::EmptyMatrix);
    CHECK(qmv_status_is_nodata(rc.status));
    CHECK(std::string(qmv_status_reason(rc.status)).rfind("NODATA:", 0) == 0);

    // corrupt layout
    QmvMatrix corrupt = m;
    corrupt.data.pop_back();
    CHECK(qmatvec(corrupt, x.data(), cols, y.data(), rows, QmvKernel::Auto,
                  &rc) == QmvStatus::ShapeMismatch);

    // stride < cols
    QmvMatrix bad_stride = m;
    bad_stride.stride = cols - 1;
    CHECK(qmatvec(bad_stride, x.data(), cols, y.data(), rows, QmvKernel::Auto,
                  &rc) == QmvStatus::InvalidArgument);

    // non-finite and negative scales
    QmvMatrix nan16 = quantize(src, rows, cols, QScaleType::Fp16);
    const uint16_t nan_half = 0x7E00;
    std::memcpy(nan16.data.data(), &nan_half, sizeof nan_half);
    CHECK(qmatvec(nan16, x.data(), cols, y.data(), rows, QmvKernel::Auto, &rc) ==
          QmvStatus::NonFiniteScale);
    QmvMatrix neg = m;
    const float nd = -1.0f;
    std::memcpy(neg.data.data(), &nd, sizeof nd);
    CHECK(qmatvec(neg, x.data(), cols, y.data(), rows, QmvKernel::Auto, &rc) ==
          QmvStatus::InvalidArgument);

    // fp16 scale overflow during quantization
    const std::vector<float> huge(32, 1e30f);
    QmvMatrix out;
    QmvQuantizeOptions opts;
    opts.scale_type = QScaleType::Fp16;
    CHECK(qquantize_matrix(huge.data(), 1, 32, 0, opts, &out) ==
          QmvStatus::ScaleOverflow);
    CHECK(out.data.empty()); // out untouched on failure

    // output overflow: fp32 scale 1e38, weights 127, x 1e38
    QmvMatrix ovr;
    ovr.rows = 1;
    ovr.cols = 32;
    ovr.stride = 32;
    ovr.scale_type = QScaleType::Fp32;
    ovr.data.assign(36, 0);
    const float big = 1e38f;
    std::memcpy(ovr.data.data(), &big, sizeof big);
    int8_t * qs = reinterpret_cast<int8_t *>(ovr.data.data() + 4);
    for (uint32_t j = 0; j < 32; ++j) {
        qs[j] = 127;
    }
    const std::vector<float> bx(32, 1e38f);
    float by = 0.0f;
    CHECK(qmatvec(ovr, bx.data(), bx.size(), &by, 1, QmvKernel::Scalar, &rc) ==
          QmvStatus::OutputNonFinite);

    // dequantize guards
    std::vector<float> small(10, 0.0f);
    CHECK(qdequantize_matrix(m, small.data(), small.size()) ==
          QmvStatus::BufferTooSmall);
    CHECK(qdequantize_matrix(m, nullptr, 0) == QmvStatus::NullPointer);

    // quantize guards
    CHECK(qquantize_matrix(nullptr, 1, 32, 0, opts, &out) ==
          QmvStatus::NullPointer);
    CHECK(qquantize_matrix(huge.data(), 0, 32, 0, opts, &out) ==
          QmvStatus::EmptyMatrix);
    const std::vector<float> nanv(32, std::numeric_limits<float>::quiet_NaN());
    CHECK(qquantize_matrix(nanv.data(), 1, 32, 0, opts, &out) ==
          QmvStatus::NonFiniteInput);
    CHECK(qquantize_matrix(huge.data(), 1, 32, 16, opts, &out) ==
          QmvStatus::ShapeMismatch);
    QmvQuantizeOptions badopts;
    badopts.scale_type = QScaleType::Fp32;
    badopts.stride = 16;
    CHECK(qquantize_matrix(huge.data(), 1, 32, 0, badopts, &out) ==
          QmvStatus::InvalidArgument);
    QmvQuantizeOptions oversized;
    oversized.scale_type = QScaleType::Fp32;
    oversized.stride = 0xFFFFFFFFu; // ~4.8 GiB > prototype bound
    CHECK(qquantize_matrix(huge.data(), 1, 32, 0, oversized, &out) ==
          QmvStatus::InvalidArgument);
    CHECK(qquantize_matrix(huge.data(), 1, 32, 0,
                           QmvQuantizeOptions{}, &out) == QmvStatus::Ok);
}

// ===========================================================================
// Determinism / receipt
// ===========================================================================

void test_determinism() {
    const uint32_t rows = 9;
    const uint32_t cols = 71;
    const std::vector<float> src = make_random(size_t(rows) * cols);
    const QmvMatrix m = quantize(src, rows, cols, QScaleType::Fp32);
    std::vector<float> x = make_random(cols);
    std::vector<float> y1(rows, 0.0f);
    std::vector<float> y2(rows, 0.0f);
    QmvReceipt r1;
    QmvReceipt r2;
    CHECK(qmatvec(m, x.data(), x.size(), y1.data(), y1.size(),
                  QmvKernel::Scalar, &r1) == QmvStatus::Ok);
    CHECK(qmatvec(m, x.data(), x.size(), y2.data(), y2.size(),
                  QmvKernel::Scalar, &r2) == QmvStatus::Ok);
    CHECK(std::memcmp(y1.data(), y2.data(), rows * sizeof(float)) == 0);
    CHECK(r1.matrix_digest == r2.matrix_digest);
    CHECK(r1.input_digest == r2.input_digest);
    CHECK(r1.output_digest == r2.output_digest);
    CHECK(r1.to_json() == r2.to_json());

    CHECK(r1.rows == rows);
    CHECK(r1.cols == cols);
    CHECK(r1.elements == uint64_t(rows) * cols);
    CHECK(r1.blocks == uint64_t(rows) * 3u);
    CHECK(r1.matrix_digest != 0);
    CHECK(r1.input_digest != 0);
    CHECK(r1.output_digest != 0);
    CHECK(r1.to_json().find("\"status\":0") != std::string::npos);
    CHECK(r1.to_json().find("\"scale_type\":\"fp32\"") != std::string::npos);
    CHECK(r1.to_json().find("\"kernel_used\":\"scalar\"") !=
          std::string::npos);

    // digests change when the input changes
    x[0] += 1.0f;
    CHECK(qmatvec(m, x.data(), x.size(), y2.data(), y2.size(),
                  QmvKernel::Scalar, &r2) == QmvStatus::Ok);
    CHECK(r2.input_digest != r1.input_digest);
    CHECK(r2.output_digest != r1.output_digest);

    if (have_avx2()) {
        std::vector<float> ya(rows, 0.0f);
        std::vector<float> yb(rows, 0.0f);
        CHECK(qmatvec(m, x.data(), x.size(), ya.data(), ya.size(),
                      QmvKernel::Avx2) == QmvStatus::Ok);
        CHECK(qmatvec(m, x.data(), x.size(), yb.data(), yb.size(),
                      QmvKernel::Avx2) == QmvStatus::Ok);
        CHECK(std::memcmp(ya.data(), yb.data(), rows * sizeof(float)) == 0);
    }
}

// ===========================================================================
// Small perf sanity (loose bounds; informational rates)
// ===========================================================================

void test_perf() {
    const uint32_t rows = 128;
    const uint32_t cols = 512;
    const std::vector<float> src = make_random(size_t(rows) * cols, -1.0f, 1.0f);
    const QmvMatrix m = quantize(src, rows, cols, QScaleType::Fp32);
    const std::vector<float> x = make_random(cols);
    std::vector<float> y(rows, 0.0f);
    const int iters = 200;

    auto run = [&](QmvKernel kernel) {
        // warmup
        QmvStatus st = qmatvec(m, x.data(), x.size(), y.data(), y.size(), kernel);
        CHECK(st == QmvStatus::Ok);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            st = qmatvec(m, x.data(), x.size(), y.data(), y.size(), kernel);
        }
        const auto t1 = std::chrono::steady_clock::now();
        CHECK(st == QmvStatus::Ok);
        return std::chrono::duration<double>(t1 - t0).count();
    };

    const double t_scalar = run(QmvKernel::Scalar);
    const double elems = double(rows) * cols * iters;
    std::printf("  perf scalar: %.2f ns/call, %.1f Melem/s\n",
                t_scalar / iters * 1e9, elems / t_scalar / 1e6);
    CHECK(t_scalar < 10.0);

    if (have_avx2()) {
        const double t_avx = run(QmvKernel::Avx2);
        std::printf("  perf avx2:   %.2f ns/call, %.1f Melem/s\n",
                    t_avx / iters * 1e9, elems / t_avx / 1e6);
        CHECK(t_avx < 10.0);
        // Very loose: the SIMD path must not be pathologically slower.
        CHECK(t_avx <= t_scalar * 8.0 + 0.5);
    }
}

} // namespace

int main() {
    std::printf("qmatvec prototype test (synthetic data, classical CPU)\n");
    std::printf("host cpu: avx2=%d fma=%d\n", int(cpu_supports_avx2()),
                int(cpu_supports_fma()));

    std::printf("[fp16 codec]\n");
    test_fp16();
    std::printf("[layout/validation]\n");
    test_layout();
    std::printf("[quantization]\n");
    test_quantization();
    std::printf("[exact block oracle]\n");
    test_exact_block();
    std::printf("[scalar/avx2 parity]\n");
    test_parity();
    std::printf("[padded/ragged layouts]\n");
    test_padded();
    std::printf("[dispatch]\n");
    test_dispatch();
    std::printf("[guards]\n");
    test_guards();
    std::printf("[determinism/receipt]\n");
    test_determinism();
    std::printf("[perf sanity]\n");
    test_perf();

    std::printf("%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
