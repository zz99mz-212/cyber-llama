// Standalone synthetic unit test for clean-room spectral / quantization CPU
// kernels (AVX2+FMA with runtime dispatch + scalar oracle).
//
// All data is synthetic and deterministic. This is classical CPU numerical
// code; no quantum algorithm, quantum speedup, GPU or accelerator is claimed.
// No external test framework is required.

#include "cyber_llama/spectral_kernels.hpp"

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

using namespace cyber_llama::spectral_kernels;

uint64_t g_lcg = 0x243f6a8885a308d3ULL;

void reset_lcg(uint64_t seed) { g_lcg = seed; }

float next_unit_float() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>(g_lcg >> 11) *
                     (1.0 / 9007199254740992.0);
    return static_cast<float>(u);
}

float next_signed_float() { return next_unit_float() * 2.0f - 1.0f; }

std::vector<float> make_data(size_t n, bool signed_range = true) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = signed_range ? next_signed_float() * 3.0f : next_unit_float();
    }
    return v;
}

bool host_avx2() { return cpu_supports_avx2() && cpu_supports_fma() &&
                          avx2_kernel_compiled(); }

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

float max_abs(const std::vector<float> & a) {
    float m = 0.0f;
    for (float v : a) {
        m = std::max(m, std::fabs(v));
    }
    return m;
}

double sum_sq(const std::vector<float> & a) {
    double s = 0.0;
    for (float v : a) {
        s += static_cast<double>(v) * static_cast<double>(v);
    }
    return s;
}

void test_status_and_dispatch_policy() {
    CHECK(std::string(spectral_status_reason(SpectralStatus::Ok)) == "OK");
    CHECK(spectral_status_ok(SpectralStatus::Ok));
    CHECK(!spectral_status_ok(SpectralStatus::InvalidArgument));
    const char * nodata = spectral_status_reason(SpectralStatus::EmptyInput);
    CHECK(std::string(nodata).rfind("NODATA:", 0) == 0);
    CHECK(spectral_status_is_nodata(SpectralStatus::EmptyInput));
    CHECK(spectral_status_is_nodata(SpectralStatus::UnsupportedKernel));
    CHECK(!spectral_status_is_nodata(SpectralStatus::Overflow));
    CHECK(std::string(spectral_status_reason(SpectralStatus::Overflow))
              .rfind("RED:", 0) == 0);
    CHECK(std::string(spectral_status_reason(SpectralStatus::NonFiniteInput))
              .rfind("RED:", 0) == 0);

    bool fb = false;
    CHECK(select_kernel(Kernel::Scalar, true, true, true, &fb) ==
          Kernel::Scalar);
    CHECK(!fb);
    CHECK(select_kernel(Kernel::Avx2, true, true, true, &fb) == Kernel::Avx2);
    CHECK(!fb);
    CHECK(select_kernel(Kernel::Avx2, false, true, true, &fb) ==
          Kernel::Scalar);
    CHECK(fb);
    fb = false;
    CHECK(select_kernel(Kernel::Avx2, true, false, true, &fb) ==
          Kernel::Scalar);
    CHECK(fb);
    fb = false;
    CHECK(select_kernel(Kernel::Avx2, true, true, false, &fb) ==
          Kernel::Scalar);
    CHECK(fb);
    fb = true;
    CHECK(select_kernel(Kernel::Auto, false, false, true, &fb) ==
          Kernel::Scalar);
    CHECK(!fb);
    CHECK(select_kernel(Kernel::Auto, true, true, false, &fb) ==
          Kernel::Scalar);
    CHECK(!fb);
    CHECK(select_kernel(Kernel::Auto, true, true, true, &fb) == Kernel::Avx2);
    CHECK(!fb);
    CHECK(select_kernel(Kernel::None, true, true, true, &fb) == Kernel::None);
    CHECK(!fb);

    CHECK(std::string(kernel_name(Kernel::Avx2)) == "avx2");
    CHECK(std::string(spectral_op_name(SpectralOp::Quantize)) == "quantize");
    std::printf("  host: avx2=%d fma=%d kernel_compiled=%d\n",
                int(cpu_supports_avx2()), int(cpu_supports_fma()),
                int(avx2_kernel_compiled()));
}

// -----------------------------------------------------------------------------
// FWHT
// -----------------------------------------------------------------------------

void test_fwht() {
    const uint32_t sizes[] = {8, 16, 32, 64, 256, 4096};
    for (uint32_t bs : sizes) {
        reset_lcg(0x1000u + bs);
        const size_t count = (bs <= 64) ? static_cast<size_t>(bs) * 3 : bs;
        std::vector<float> in = make_data(count);
        std::vector<float> ref(count, 0.0f);
        std::vector<float> avx(count, 0.0f);
        DispatchReceipt r0, r1;
        CHECK(fwht(in.data(), ref.data(), count, bs, false, Kernel::Scalar,
                   &r0) == SpectralStatus::Ok);
        CHECK(r0.status == SpectralStatus::Ok);
        CHECK(r0.kernel_used == Kernel::Scalar);
        CHECK(r0.scalar_calls == 1);
        CHECK(r0.blocks == (count + bs - 1) / bs);
        CHECK(r0.elements == count);

        bool ran_avx = false;
        if (host_avx2()) {
            CHECK(fwht(in.data(), avx.data(), count, bs, false, Kernel::Avx2,
                       &r1) == SpectralStatus::Ok);
            CHECK(r1.kernel_used == Kernel::Avx2);
            CHECK(r1.avx2_calls == 1);
            ran_avx = true;
        } else {
            CHECK(fwht(in.data(), avx.data(), count, bs, false, Kernel::Avx2,
                       &r1) == SpectralStatus::Ok);
            CHECK(r1.kernel_used == Kernel::Scalar);
            CHECK(r1.fell_back);
            CHECK(r1.fallback_calls == 1);
            ran_avx = true;
        }
        if (ran_avx) {
            const float scale = std::max(1.0f, max_abs(ref));
            const float diff = max_abs_diff(ref, avx);
            CHECK_MSG(diff <= 1e-5f * scale,
                      "scalar/avx2 FWHT parity bs=" + std::to_string(bs));
        }

        // Involution: H(H(x)) = N x.
        std::vector<float> twice(count, 0.0f);
        CHECK(fwht(ref.data(), twice.data(), count, bs, false, Kernel::Scalar) ==
              SpectralStatus::Ok);
        float inv_err = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            inv_err = std::max(
                inv_err,
                std::fabs(twice[i] - static_cast<float>(bs) * in[i]));
        }
        const float inv_scale =
            std::max(1.0f, static_cast<float>(bs) * max_abs(in));
        CHECK_MSG(inv_err <= 1e-3f * inv_scale,
                  "FWHT involution bs=" + std::to_string(bs));

        // Parseval (unnormalized): ||H x||^2 = N ||x||^2.
        const double lhs = sum_sq(ref);
        const double rhs = static_cast<double>(bs) * sum_sq(in);
        CHECK_MSG(std::fabs(lhs - rhs) <= 1e-4 * std::max(1.0, rhs),
                  "FWHT Parseval bs=" + std::to_string(bs));

        // Normalized inverse path: H_norm(H(x)) = x.
        std::vector<float> back(count, 0.0f);
        CHECK(fwht(ref.data(), back.data(), count, bs, true, Kernel::Scalar) ==
              SpectralStatus::Ok);
        const float back_err = max_abs_diff(back, in);
        CHECK_MSG(back_err <= 1e-4f * std::max(1.0f, max_abs(in)),
                  "FWHT normalized inverse bs=" + std::to_string(bs));
        if (host_avx2()) {
            std::vector<float> back_avx(count, 0.0f);
            CHECK(fwht(ref.data(), back_avx.data(), count, bs, true,
                       Kernel::Avx2) == SpectralStatus::Ok);
            CHECK_MSG(max_abs_diff(back, back_avx) <=
                          1e-5f * std::max(1.0f, max_abs(back)),
                      "FWHT normalized parity bs=" + std::to_string(bs));
        }
    }

    // Ragged final block: zero-padded semantics, only logical outputs written.
    {
        reset_lcg(0x2222u);
        const uint32_t bs = 16;
        const size_t full = 32;
        const size_t count = full + 5;
        std::vector<float> in = make_data(count);
        std::vector<float> full_out(full, 0.0f);
        CHECK(fwht(in.data(), full_out.data(), full, bs) == SpectralStatus::Ok);
        std::vector<float> ragged(count, 0.0f);
        CHECK(fwht(in.data(), ragged.data(), count, bs) == SpectralStatus::Ok);
        for (size_t i = 0; i < full; ++i) {
            CHECK(ragged[i] == full_out[i]);
        }
        for (size_t i = full; i < count; ++i) {
            CHECK(std::isfinite(ragged[i]));
        }
        // Verify the ragged tail equals zero-padded block transform.
        std::vector<float> padded(bs, 0.0f);
        for (size_t i = 0; i < 5; ++i) {
            padded[i] = in[full + i];
        }
        std::vector<float> padded_out(bs, 0.0f);
        CHECK(fwht(padded.data(), padded_out.data(), bs, bs) ==
              SpectralStatus::Ok);
        for (size_t i = 0; i < 5; ++i) {
            CHECK(std::fabs(ragged[full + i] - padded_out[i]) <= 1e-5f);
        }
    }

    // Alignment offsets (unaligned loads/stores) and exact in-place.
    {
        const uint32_t bs = 32;
        const size_t count = 96;
        std::vector<float> in = make_data(count);
        std::vector<float> baseline(count, 0.0f);
        CHECK(fwht(in.data(), baseline.data(), count, bs, false,
                   Kernel::Scalar) == SpectralStatus::Ok);
        const size_t offsets[] = {0, 1, 2, 3, 5, 7};
        for (size_t off : offsets) {
            std::vector<float> buf_in(count + 8, 0.0f);
            std::vector<float> buf_out(count + 8, 0.0f);
            std::memcpy(buf_in.data() + off, in.data(),
                        count * sizeof(float));
            CHECK(fwht(buf_in.data() + off, buf_out.data() + off, count, bs,
                       false, Kernel::Scalar) == SpectralStatus::Ok);
            for (size_t i = 0; i < count; ++i) {
                CHECK(buf_out[off + i] == baseline[i]);
            }
            if (host_avx2()) {
                std::vector<float> buf_avx(count + 8, 0.0f);
                CHECK(fwht(buf_in.data() + off, buf_avx.data() + off, count, bs,
                           false, Kernel::Avx2) == SpectralStatus::Ok);
                const float diff = max_abs_diff(
                    std::vector<float>(buf_avx.begin() + off,
                                       buf_avx.begin() + off + count),
                    baseline);
                CHECK(diff <= 1e-5f * std::max(1.0f, max_abs(baseline)));
            }
        }
        // Exact in-place.
        std::vector<float> inplace = in;
        CHECK(fwht(inplace.data(), inplace.data(), count, bs, false,
                   Kernel::Scalar) == SpectralStatus::Ok);
        for (size_t i = 0; i < count; ++i) {
            CHECK(inplace[i] == baseline[i]);
        }
        if (host_avx2()) {
            std::vector<float> inplace_avx = in;
            CHECK(fwht(inplace_avx.data(), inplace_avx.data(), count, bs, false,
                       Kernel::Avx2) == SpectralStatus::Ok);
            CHECK(max_abs_diff(inplace_avx, baseline) <=
                  1e-5f * std::max(1.0f, max_abs(baseline)));
        }
    }

    // Guards.
    {
        reset_lcg(0x3333u);
        const uint32_t bs = 16;
        const size_t n = 32;
        std::vector<float> in = make_data(n);
        std::vector<float> out(n, 123.0f);
        CHECK(fwht(nullptr, out.data(), n, bs) ==
              SpectralStatus::NullPointer);
        CHECK(fwht(in.data(), nullptr, n, bs) ==
              SpectralStatus::NullPointer);
        CHECK(fwht(in.data(), out.data(), 0, bs) == SpectralStatus::EmptyInput);
        CHECK(spectral_status_is_nodata(
            fwht(in.data(), out.data(), 0, bs)));
        CHECK(fwht(in.data(), out.data(), n, 0) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(fwht(in.data(), out.data(), n, 4) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(fwht(in.data(), out.data(), n, 12) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(fwht(in.data(), out.data(), n, 24) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(fwht(in.data(), out.data(), n, 8192) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(fwht(in.data(), out.data(), static_cast<size_t>(kMaxElements) + 1,
                   bs) == SpectralStatus::TooManyElements);
        // Partial overlap rejected, exact alias accepted above.
        std::vector<float> overlap(n + 8, 1.0f);
        CHECK(fwht(overlap.data(), overlap.data() + 4, n, bs) ==
              SpectralStatus::InvalidArgument);
        CHECK(fwht(in.data(), out.data(), n, bs, false, Kernel::None) ==
              SpectralStatus::UnsupportedKernel);
        // NaN / Inf rejected before writing.
        std::vector<float> bad = in;
        bad[5] = std::numeric_limits<float>::quiet_NaN();
        std::fill(out.begin(), out.end(), 77.0f);
        CHECK(fwht(bad.data(), out.data(), n, bs) ==
              SpectralStatus::NonFiniteInput);
        CHECK(out[0] == 77.0f && out[n - 1] == 77.0f);
        bad[5] = std::numeric_limits<float>::infinity();
        CHECK(fwht(bad.data(), out.data(), n, bs) ==
              SpectralStatus::NonFiniteInput);
        // Overflow: adding FLT_MAX pairs produces inf.
        std::vector<float> huge(n, std::numeric_limits<float>::max());
        CHECK(fwht(huge.data(), out.data(), n, bs) ==
              SpectralStatus::Overflow);
    }
}

// -----------------------------------------------------------------------------
// DCT-II / IDCT
// -----------------------------------------------------------------------------

void reference_dct2(const std::vector<float> & in, std::vector<float> & out,
                    uint32_t n) {
    out.assign(n, 0.0f);
    const double alpha0 = std::sqrt(1.0 / static_cast<double>(n));
    const double alpha = std::sqrt(2.0 / static_cast<double>(n));
    const double pi = 3.14159265358979323846264338327950288;
    for (uint32_t k = 0; k < n; ++k) {
        const double a = (k == 0) ? alpha0 : alpha;
        double acc = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            acc += static_cast<double>(in[j]) *
                   std::cos(pi * (static_cast<double>(j) + 0.5) *
                            static_cast<double>(k) / static_cast<double>(n));
        }
        out[k] = static_cast<float>(a * acc);
    }
}

void test_dct() {
    const uint32_t ref_sizes[] = {8, 16, 32, 64};
    for (uint32_t bs : ref_sizes) {
        reset_lcg(0x4000u + bs);
        std::vector<float> in = make_data(bs);
        std::vector<float> ref;
        reference_dct2(in, ref, bs);
        std::vector<float> s(bs, 0.0f);
        std::vector<float> a(bs, 0.0f);

        DispatchReceipt r;
        CHECK(dct2(in.data(), s.data(), bs, bs, Kernel::Scalar, &r) ==
              SpectralStatus::Ok);
        CHECK(r.op == SpectralOp::Dct2);
        CHECK(r.kernel_used == Kernel::Scalar);
        CHECK(max_abs_diff(s, ref) <= 2e-4f * std::max(1.0f, max_abs(ref)));

        if (host_avx2()) {
            CHECK(dct2(in.data(), a.data(), bs, bs, Kernel::Avx2, &r) ==
                  SpectralStatus::Ok);
            CHECK(r.kernel_used == Kernel::Avx2);
            CHECK(max_abs_diff(s, a) <= 1e-4f * std::max(1.0f, max_abs(s)));
        } else {
            CHECK(dct2(in.data(), a.data(), bs, bs, Kernel::Avx2, &r) ==
                  SpectralStatus::Ok);
            CHECK(r.kernel_used == Kernel::Scalar);
            CHECK(r.fell_back);
        }

        // Round-trip DCT -> IDCT recovers input.
        std::vector<float> back(bs, 0.0f);
        CHECK(idct2(s.data(), back.data(), bs, bs, Kernel::Scalar, &r) ==
              SpectralStatus::Ok);
        CHECK(r.op == SpectralOp::Idct2);
        CHECK(max_abs_diff(back, in) <= 2e-4f * std::max(1.0f, max_abs(in)));
        if (host_avx2()) {
            std::vector<float> back_a(bs, 0.0f);
            CHECK(idct2(a.data(), back_a.data(), bs, bs, Kernel::Avx2, &r) ==
                  SpectralStatus::Ok);
            CHECK(max_abs_diff(back, back_a) <=
                  1e-4f * std::max(1.0f, max_abs(back)));
            CHECK(max_abs_diff(back_a, in) <=
                  2e-4f * std::max(1.0f, max_abs(in)));
        }
    }

    // Larger round-trip (no independent reference needed).
    {
        reset_lcg(0x4abc);
        const uint32_t bs = 128;
        std::vector<float> in = make_data(bs);
        std::vector<float> coef(bs, 0.0f);
        std::vector<float> back(bs, 0.0f);
        CHECK(dct2(in.data(), coef.data(), bs, bs, Kernel::Auto) ==
              SpectralStatus::Ok);
        CHECK(idct2(coef.data(), back.data(), bs, bs, Kernel::Auto) ==
              SpectralStatus::Ok);
        CHECK(max_abs_diff(back, in) <= 5e-4f * std::max(1.0f, max_abs(in)));
    }

    // Ragged final block matches zero-padded transform for logical outputs.
    {
        reset_lcg(0x4def);
        const uint32_t bs = 16;
        const size_t count = bs + 5;
        std::vector<float> in = make_data(count);
        std::vector<float> full(bs, 0.0f);
        CHECK(dct2(in.data(), full.data(), bs, bs, Kernel::Scalar) ==
              SpectralStatus::Ok);
        std::vector<float> ragged(count, 0.0f);
        CHECK(dct2(in.data(), ragged.data(), count, bs, Kernel::Scalar) ==
              SpectralStatus::Ok);
        for (size_t i = 0; i < bs; ++i) {
            CHECK(ragged[i] == full[i]);
        }
        std::vector<float> padded(bs, 0.0f);
        for (size_t i = 0; i < 5; ++i) {
            padded[i] = in[bs + i];
        }
        std::vector<float> padded_out(bs, 0.0f);
        CHECK(dct2(padded.data(), padded_out.data(), bs, bs, Kernel::Scalar) ==
              SpectralStatus::Ok);
        for (size_t i = 0; i < 5; ++i) {
            CHECK(std::fabs(ragged[bs + i] - padded_out[i]) <= 1e-4f);
        }
    }

    // Unaligned offsets + in-place.
    {
        const uint32_t bs = 32;
        const size_t n = 64;
        std::vector<float> in = make_data(n);
        std::vector<float> base(n, 0.0f);
        CHECK(dct2(in.data(), base.data(), n, bs, Kernel::Scalar) ==
              SpectralStatus::Ok);
        for (size_t off : {size_t(0), size_t(1), size_t(3), size_t(7)}) {
            std::vector<float> buf(n + 8, 0.0f);
            std::vector<float> out(n + 8, 0.0f);
            std::memcpy(buf.data() + off, in.data(), n * sizeof(float));
            CHECK(dct2(buf.data() + off, out.data() + off, n, bs,
                       Kernel::Scalar) == SpectralStatus::Ok);
            for (size_t i = 0; i < n; ++i) {
                CHECK(out[off + i] == base[i]);
            }
            if (host_avx2()) {
                std::vector<float> out_a(n + 8, 0.0f);
                CHECK(dct2(buf.data() + off, out_a.data() + off, n, bs,
                           Kernel::Avx2) == SpectralStatus::Ok);
                const float diff = max_abs_diff(
                    std::vector<float>(out_a.begin() + off,
                                       out_a.begin() + off + n),
                    base);
                CHECK(diff <= 1e-4f * std::max(1.0f, max_abs(base)));
            }
        }
        std::vector<float> inplace = in;
        CHECK(dct2(inplace.data(), inplace.data(), n, bs, Kernel::Scalar) ==
              SpectralStatus::Ok);
        for (size_t i = 0; i < n; ++i) {
            CHECK(inplace[i] == base[i]);
        }
    }

    // Guards.
    {
        const uint32_t bs = 16;
        const size_t n = 32;
        std::vector<float> in = make_data(n);
        std::vector<float> out(n, 99.0f);
        CHECK(dct2(nullptr, out.data(), n, bs) == SpectralStatus::NullPointer);
        CHECK(dct2(in.data(), nullptr, n, bs) == SpectralStatus::NullPointer);
        CHECK(dct2(in.data(), out.data(), 0, bs) == SpectralStatus::EmptyInput);
        CHECK(dct2(in.data(), out.data(), n, 0) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(dct2(in.data(), out.data(), n, 4) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(dct2(in.data(), out.data(), n, 12) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(dct2(in.data(), out.data(), n, 2048) ==
              SpectralStatus::InvalidBlockSize);
        CHECK(idct2(in.data(), out.data(), n, 2048) ==
              SpectralStatus::InvalidBlockSize);
        std::vector<float> overlap(n + 8, 2.0f);
        CHECK(dct2(overlap.data(), overlap.data() + 2, n, bs) ==
              SpectralStatus::InvalidArgument);
        std::vector<float> bad = in;
        bad[1] = std::numeric_limits<float>::quiet_NaN();
        std::fill(out.begin(), out.end(), 55.0f);
        CHECK(dct2(bad.data(), out.data(), n, bs) ==
              SpectralStatus::NonFiniteInput);
        CHECK(out[0] == 55.0f);
        bad[1] = std::numeric_limits<float>::infinity();
        CHECK(idct2(bad.data(), out.data(), n, bs) ==
              SpectralStatus::NonFiniteInput);
        std::vector<float> huge(n, std::numeric_limits<float>::max());
        CHECK(dct2(huge.data(), out.data(), n, bs) == SpectralStatus::Overflow);
    }
}

// -----------------------------------------------------------------------------
// Block quantization / dequantization
// -----------------------------------------------------------------------------

void test_quantization() {
    const QuantMode modes[] = {QuantMode::Symmetric, QuantMode::Asymmetric};
    const uint8_t bits_list[] = {2, 3, 4, 6, 8};
    const uint32_t block_sizes[] = {1, 4, 16, 37};

    for (QuantMode mode : modes) {
        for (uint8_t bits : bits_list) {
            for (uint32_t bs : block_sizes) {
                reset_lcg(0x5000u + bits * 31u + bs * 7u +
                          (mode == QuantMode::Asymmetric ? 999u : 0u));
                const size_t count = (bs == 1) ? 13 : 77;
                std::vector<float> in = make_data(count);
                // Include a zero block and a constant block via extra test below;
                // here mix a few exact values.
                for (size_t i = 0; i < count; ++i) {
                    in[i] *= static_cast<float>((i % 5) + 1);
                }
                QuantConfig cfg;
                cfg.block_size = bs;
                cfg.mode = mode;
                cfg.bits = bits;

                QuantizedBuffer qs, qa;
                DispatchReceipt r;
                CHECK(quantize_blocks(in.data(), count, cfg, &qs, Kernel::Scalar,
                                      &r) == SpectralStatus::Ok);
                CHECK(r.op == SpectralOp::Quantize);
                CHECK(r.kernel_used == Kernel::Scalar);
                CHECK(r.elements == count);
                CHECK(qs.validate() == SpectralStatus::Ok);
                CHECK(qs.count == count);
                CHECK(qs.codes.size() == count);
                const size_t blocks = (count + bs - 1) / bs;
                CHECK(qs.scales.size() == blocks);
                CHECK(qs.offsets.size() == blocks);

                CHECK(quantize_blocks(in.data(), count, cfg, &qa,
                                      Kernel::Avx2, &r) == SpectralStatus::Ok);
                if (host_avx2()) {
                    CHECK(r.kernel_used == Kernel::Avx2);
                    CHECK(qa.codes == qs.codes);
                    CHECK(qa.scales.size() == qs.scales.size());
                    CHECK(std::memcmp(qa.scales.data(), qs.scales.data(),
                                      qs.scales.size() * sizeof(float)) == 0);
                    CHECK(std::memcmp(qa.offsets.data(), qs.offsets.data(),
                                      qs.offsets.size() * sizeof(float)) == 0);
                } else {
                    CHECK(r.kernel_used == Kernel::Scalar);
                    CHECK(r.fell_back);
                    CHECK(qa.codes == qs.codes);
                }

                // Code range check.
                const int32_t limit =
                    (mode == QuantMode::Symmetric)
                        ? ((1 << (bits - 1)) - 1)
                        : ((1 << bits) - 1);
                for (uint8_t c : qs.codes) {
                    if (mode == QuantMode::Symmetric) {
                        const int32_t q = (c <= 127u) ? int32_t(c)
                                                      : int32_t(c) - 256;
                        CHECK(q >= -limit && q <= limit);
                    } else {
                        CHECK(static_cast<int32_t>(c) <= limit);
                    }
                }

                // Dequantize scalar and AVX2.
                std::vector<float> ds(count, 0.0f);
                std::vector<float> da(count, 0.0f);
                CHECK(dequantize_blocks(qs, ds.data(), count, Kernel::Scalar,
                                        &r) == SpectralStatus::Ok);
                CHECK(r.op == SpectralOp::Dequantize);
                CHECK(dequantize_blocks(qs, da.data(), count, Kernel::Avx2,
                                        &r) == SpectralStatus::Ok);
                if (host_avx2()) {
                    CHECK(r.kernel_used == Kernel::Avx2);
                    CHECK(max_abs_diff(ds, da) <=
                          1e-5f * std::max(1.0f, max_abs(ds)));
                } else {
                    CHECK(r.kernel_used == Kernel::Scalar);
                }

                // Round-trip per-block error bounded by scale/2 (+ float eps).
                for (size_t b = 0; b < blocks; ++b) {
                    const size_t start = b * bs;
                    const size_t stop = std::min(count, start + bs);
                    float max_in = 0.0f;
                    for (size_t i = start; i < stop; ++i) {
                        max_in = std::max(max_in, std::fabs(in[i]));
                    }
                    const float tol = 0.5f * qs.scales[b] +
                                      2e-5f * std::max(1.0f, max_in);
                    for (size_t i = start; i < stop; ++i) {
                        CHECK(std::fabs(ds[i] - in[i]) <= tol);
                        CHECK(std::fabs(da[i] - in[i]) <= tol);
                    }
                }
            }
        }
    }

    // Monotonic accuracy vs bits and zero/constant block behavior.
    {
        reset_lcg(0x5abc);
        std::vector<float> in = make_data(1024);
        QuantConfig cfg;
        cfg.block_size = 256;
        cfg.mode = QuantMode::Symmetric;
        double prev_rms = 1e30;
        for (uint8_t bits = 2; bits <= 8; ++bits) {
            cfg.bits = bits;
            QuantizedBuffer q;
            CHECK(quantize_blocks(in.data(), in.size(), cfg, &q, Kernel::Scalar) ==
                  SpectralStatus::Ok);
            std::vector<float> out(in.size(), 0.0f);
            CHECK(dequantize_blocks(q, out.data(), out.size(), Kernel::Scalar) ==
                  SpectralStatus::Ok);
            double mse = 0.0;
            for (size_t i = 0; i < in.size(); ++i) {
                const double d = double(out[i]) - double(in[i]);
                mse += d * d;
            }
            const double rms = std::sqrt(mse / double(in.size()));
            CHECK_MSG(rms < prev_rms || bits == 2,
                      "RMS must decrease with more bits at bits=" +
                          std::to_string(int(bits)));
            prev_rms = rms;
        }

        // Zero blocks and constant blocks.
        for (QuantMode mode : modes) {
            cfg.mode = mode;
            cfg.bits = 8;
            cfg.block_size = 16;
            std::vector<float> special(32, 0.0f);
            for (size_t i = 16; i < 32; ++i) {
                special[i] = -2.75f;
            }
            QuantizedBuffer q;
            CHECK(quantize_blocks(special.data(), special.size(), cfg, &q,
                                  Kernel::Scalar) == SpectralStatus::Ok);
            CHECK(q.scales[0] == 0.0f);
            for (size_t i = 0; i < 16; ++i) {
                CHECK(q.codes[i] == 0u);
            }
            std::vector<float> out(32, 1.0f);
            CHECK(dequantize_blocks(q, out.data(), out.size(), Kernel::Scalar) ==
                  SpectralStatus::Ok);
            for (size_t i = 0; i < 16; ++i) {
                CHECK(out[i] == 0.0f);
            }
            for (size_t i = 16; i < 32; ++i) {
                if (mode == QuantMode::Asymmetric) {
                    CHECK(q.scales[1] == 0.0f);
                    CHECK(out[i] == -2.75f);
                } else {
                    CHECK(std::fabs(out[i] - (-2.75f)) <= 1e-4f);
                }
            }
        }
    }

    // Guards on quantization and malformed buffers.
    {
        reset_lcg(0x5def);
        const size_t n = 32;
        std::vector<float> in = make_data(n);
        QuantConfig cfg;
        QuantizedBuffer q;
        CHECK(quantize_blocks(nullptr, n, cfg, &q) ==
              SpectralStatus::NullPointer);
        CHECK(quantize_blocks(in.data(), n, cfg, nullptr) ==
              SpectralStatus::NullPointer);
        CHECK(quantize_blocks(in.data(), 0, cfg, &q) ==
              SpectralStatus::EmptyInput);
        CHECK(quantize_blocks(in.data(), static_cast<size_t>(kMaxElements) + 1,
                              cfg, &q) == SpectralStatus::TooManyElements);
        cfg.block_size = 0;
        CHECK(quantize_blocks(in.data(), n, cfg, &q) ==
              SpectralStatus::InvalidBlockSize);
        cfg.block_size = 4097;
        CHECK(quantize_blocks(in.data(), n, cfg, &q) ==
              SpectralStatus::InvalidBlockSize);
        cfg.block_size = 16;
        cfg.bits = 1;
        CHECK(quantize_blocks(in.data(), n, cfg, &q) ==
              SpectralStatus::InvalidArgument);
        cfg.bits = 9;
        CHECK(quantize_blocks(in.data(), n, cfg, &q) ==
              SpectralStatus::InvalidArgument);
        cfg.bits = 8;
        cfg.mode = static_cast<QuantMode>(7);
        CHECK(quantize_blocks(in.data(), n, cfg, &q) ==
              SpectralStatus::InvalidArgument);
        cfg.mode = QuantMode::Symmetric;
        CHECK(quantize_blocks(in.data(), n, cfg, &q, Kernel::None) ==
              SpectralStatus::UnsupportedKernel);

        std::vector<float> bad = in;
        bad[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(quantize_blocks(bad.data(), n, cfg, &q) ==
              SpectralStatus::NonFiniteInput);
        bad[3] = std::numeric_limits<float>::infinity();
        CHECK(quantize_blocks(bad.data(), n, cfg, &q) ==
              SpectralStatus::NonFiniteInput);

        // Subnormal-range scale underflow.
        std::vector<float> tiny(n, std::numeric_limits<float>::denorm_min());
        CHECK(quantize_blocks(tiny.data(), n, cfg, &q) ==
              SpectralStatus::ScaleUnderflow);
        cfg.mode = QuantMode::Asymmetric;
        std::vector<float> tiny_split = tiny;
        tiny_split[0] = -std::numeric_limits<float>::denorm_min();
        CHECK(quantize_blocks(tiny_split.data(), n, cfg, &q) ==
              SpectralStatus::ScaleUnderflow);

        // Malformed quantized buffers on dequantize.
        cfg.mode = QuantMode::Symmetric;
        cfg.bits = 8;
        cfg.block_size = 16;
        CHECK(quantize_blocks(in.data(), n, cfg, &q, Kernel::Scalar) ==
              SpectralStatus::Ok);
        std::vector<float> out(n, 0.0f);
        QuantizedBuffer badq = q;
        badq.codes.pop_back();
        CHECK(dequantize_blocks(badq, out.data(), out.size()) ==
              SpectralStatus::InvalidBuffer);
        badq = q;
        badq.scales[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK(dequantize_blocks(badq, out.data(), out.size()) ==
              SpectralStatus::NonFiniteScale);
        badq = q;
        badq.scales[0] = -1.0f;
        CHECK(dequantize_blocks(badq, out.data(), out.size()) ==
              SpectralStatus::InvalidBuffer);
        badq = q;
        badq.config.bits = 4;
        // Codes produced for 8 bits may exceed the 4-bit symmetric range.
        bool saw_oor = false;
        for (uint8_t c : badq.codes) {
            const int32_t v = (c <= 127u) ? int32_t(c) : int32_t(c) - 256;
            if (v < -7 || v > 7) {
                saw_oor = true;
            }
        }
        CHECK(saw_oor);
        CHECK(dequantize_blocks(badq, out.data(), out.size()) ==
              SpectralStatus::InvalidBuffer);
        CHECK(dequantize_blocks(q, nullptr, n) == SpectralStatus::NullPointer);
        CHECK(dequantize_blocks(q, out.data(), n - 1) ==
              SpectralStatus::BufferTooSmall);
        QuantizedBuffer empty;
        CHECK(dequantize_blocks(empty, out.data(), out.size()) ==
              SpectralStatus::EmptyInput);
        CHECK(spectral_status_is_nodata(
            dequantize_blocks(empty, out.data(), out.size())));
        CHECK(quantize_blocks(in.data(), n, cfg, &q, Kernel::None) ==
              SpectralStatus::UnsupportedKernel);
        // Dequantization overflow guard (cannot come from quantize output).
        QuantizedBuffer ovf;
        ovf.config = cfg;
        ovf.config.block_size = 16;
        ovf.count = 1;
        ovf.scales = {std::numeric_limits<float>::max()};
        ovf.offsets = {0.0f};
        ovf.codes = {2u};
        CHECK(ovf.validate() == SpectralStatus::Ok);
        float one = 0.0f;
        CHECK(dequantize_blocks(ovf, &one, 1) == SpectralStatus::Overflow);
    }
}

// -----------------------------------------------------------------------------
// Outlier scan / reduction
// -----------------------------------------------------------------------------

void test_outlier_scan() {
    reset_lcg(0x6000);
    const size_t n = 1003;
    std::vector<float> in = make_data(n);
    for (size_t i = 0; i < 11; ++i) {
        in[(i * 97) % n] = (i % 2 == 0 ? 1.0f : -1.0f) * (1.5f + float(i));
    }
    const float threshold = 2.25f;
    std::vector<uint8_t> ms(n, 9);
    std::vector<uint8_t> ma(n, 9);
    OutlierScan ss, sa;
    DispatchReceipt r;
    CHECK(scan_outliers(in.data(), n, threshold, ms.data(), ms.size(), &ss,
                        Kernel::Scalar, &r) == SpectralStatus::Ok);
    CHECK(r.op == SpectralOp::ScanOutliers);
    CHECK(r.kernel_used == Kernel::Scalar);
    CHECK(scan_outliers(in.data(), n, threshold, ma.data(), ma.size(), &sa,
                        Kernel::Avx2, &r) == SpectralStatus::Ok);
    if (host_avx2()) {
        CHECK(r.kernel_used == Kernel::Avx2);
        CHECK(ma == ms);
        CHECK(sa.count == ss.count);
        CHECK(sa.first_index == ss.first_index);
        CHECK(sa.has_outlier == ss.has_outlier);
        CHECK(sa.max_abs == ss.max_abs);
    } else {
        CHECK(r.kernel_used == Kernel::Scalar);
        CHECK(r.fell_back);
    }
    // Independent reference.
    uint64_t ref_count = 0;
    uint64_t ref_first = 0;
    bool ref_has = false;
    float ref_max = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(in[i]);
        ref_max = std::max(ref_max, a);
        const bool out = a > threshold;
        CHECK(ms[i] == (out ? 1u : 0u));
        if (out) {
            if (!ref_has) {
                ref_has = true;
                ref_first = i;
            }
            ++ref_count;
        }
    }
    CHECK(ss.count == ref_count);
    CHECK(ss.first_index == ref_first);
    CHECK(ss.has_outlier == ref_has);
    CHECK(ss.max_abs == ref_max);

    // Tail-only outlier (n not multiple of 8), aligned offset.
    {
        std::vector<float> tail(8 + 5 + 3, 0.0f);
        tail[3 + 8] = -5.0f;
        std::vector<uint8_t> mask(13, 0);
        OutlierScan s;
        CHECK(scan_outliers(tail.data() + 3, 13, 1.0f, mask.data(), mask.size(),
                            &s, Kernel::Scalar) == SpectralStatus::Ok);
        CHECK(s.count == 1);
        CHECK(s.has_outlier && s.first_index == 8);
        CHECK(mask[8] == 1u && mask[0] == 0u);
        if (host_avx2()) {
            std::vector<uint8_t> mask_a(13, 0);
            OutlierScan sa2;
            CHECK(scan_outliers(tail.data() + 3, 13, 1.0f, mask_a.data(),
                                mask_a.size(), &sa2, Kernel::Avx2) ==
                  SpectralStatus::Ok);
            CHECK(mask_a == mask);
            CHECK(sa2.count == s.count && sa2.first_index == s.first_index);
        }
    }

    // Scan-only (null mask) and no outliers / zero threshold.
    {
        std::vector<float> vals = {0.0f, 1.0f, -1.0f, 0.0f};
        OutlierScan s;
        CHECK(scan_outliers(vals.data(), vals.size(), 10.0f, nullptr, 0, &s) ==
              SpectralStatus::Ok);
        CHECK(!s.has_outlier && s.count == 0 && s.max_abs == 1.0f);
        CHECK(scan_outliers(vals.data(), vals.size(), 0.0f, nullptr, 0, &s) ==
              SpectralStatus::Ok);
        CHECK(s.count == 2 && s.has_outlier && s.first_index == 1);
    }

    // Guards.
    {
        std::vector<float> vals = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<uint8_t> mask(4, 0);
        OutlierScan s;
        CHECK(scan_outliers(nullptr, 4, 1.0f, mask.data(), 4, &s) ==
              SpectralStatus::NullPointer);
        CHECK(scan_outliers(vals.data(), 0, 1.0f, mask.data(), 4, &s) ==
              SpectralStatus::EmptyInput);
        CHECK(scan_outliers(vals.data(), static_cast<size_t>(kMaxElements) + 1,
                            1.0f, mask.data(), 4, &s) ==
              SpectralStatus::TooManyElements);
        CHECK(scan_outliers(vals.data(), 4, -1.0f, mask.data(), 4, &s) ==
              SpectralStatus::InvalidThreshold);
        CHECK(scan_outliers(vals.data(), 4,
                            std::numeric_limits<float>::quiet_NaN(), mask.data(),
                            4, &s) == SpectralStatus::InvalidThreshold);
        CHECK(scan_outliers(vals.data(), 4,
                            std::numeric_limits<float>::infinity(), mask.data(),
                            4, &s) == SpectralStatus::InvalidThreshold);
        CHECK(scan_outliers(vals.data(), 4, 1.0f, mask.data(), 3, &s) ==
              SpectralStatus::BufferTooSmall);
        std::vector<float> bad = vals;
        bad[2] = std::numeric_limits<float>::infinity();
        CHECK(scan_outliers(bad.data(), 4, 1.0f, mask.data(), 4, &s) ==
              SpectralStatus::NonFiniteInput);
        CHECK(scan_outliers(vals.data(), 4, 1.0f, mask.data(), 4, &s,
                            Kernel::None) == SpectralStatus::UnsupportedKernel);
    }
}

void test_reductions() {
    reset_lcg(0x7000);
    const size_t n = 1007;
    std::vector<float> in = make_data(n);
    std::vector<float> padded(n + 8, 0.0f);
    const size_t off = 3;
    std::memcpy(padded.data() + off, in.data(), n * sizeof(float));

    ReductionStats rs, ra;
    DispatchReceipt r;
    CHECK(reduce_stats(padded.data() + off, n, &rs, Kernel::Scalar, &r) ==
          SpectralStatus::Ok);
    CHECK(r.op == SpectralOp::ReduceStats);
    CHECK(r.kernel_used == Kernel::Scalar);
    CHECK(reduce_stats(padded.data() + off, n, &ra, Kernel::Avx2, &r) ==
          SpectralStatus::Ok);
    if (host_avx2()) {
        CHECK(r.kernel_used == Kernel::Avx2);
    } else {
        CHECK(r.kernel_used == Kernel::Scalar);
        CHECK(r.fell_back);
    }

    double sum = 0.0;
    double sq = 0.0;
    double mx = 0.0;
    for (float v : in) {
        sum += double(v);
        sq += double(v) * double(v);
        mx = std::max(mx, std::fabs(double(v)));
    }
    const double mean = sum / double(n);
    double centered = 0.0;
    for (float v : in) {
        const double d = double(v) - mean;
        centered += d * d;
    }
    const double var = centered / double(n);
    const double l2 = std::sqrt(sq);

    auto close_rel = [](double a, double b) {
        return std::fabs(a - b) <= 1e-8 * std::max(1.0, std::fabs(b));
    };
    CHECK(rs.count == n && ra.count == n);
    CHECK(close_rel(rs.sum, sum));
    CHECK(close_rel(rs.mean, mean));
    CHECK(close_rel(rs.sum_sq, sq));
    CHECK(close_rel(rs.variance, var));
    CHECK(close_rel(rs.l2_norm, l2));
    CHECK(close_rel(rs.max_abs, mx));
    CHECK(close_rel(ra.sum, rs.sum));
    CHECK(close_rel(ra.mean, rs.mean));
    CHECK(close_rel(ra.sum_sq, rs.sum_sq));
    CHECK(close_rel(ra.variance, rs.variance));
    CHECK(close_rel(ra.l2_norm, rs.l2_norm));
    CHECK(close_rel(ra.max_abs, rs.max_abs));

    // Constant input has zero variance and l2 = sqrt(n)*|c|.
    {
        const size_t m = 37;
        std::vector<float> c(m, 3.5f);
        ReductionStats s;
        CHECK(reduce_stats(c.data(), m, &s, Kernel::Auto) ==
              SpectralStatus::Ok);
        CHECK(s.variance <= 1e-12);
        CHECK(std::fabs(s.mean - 3.5) <= 1e-12);
        CHECK(std::fabs(s.l2_norm - std::sqrt(double(m)) * 3.5) <= 1e-9);
    }

    // Guards.
    {
        ReductionStats s;
        std::vector<float> in2 = {1.0f, 2.0f, 3.0f};
        CHECK(reduce_stats(nullptr, 3, &s) == SpectralStatus::NullPointer);
        CHECK(reduce_stats(in2.data(), 3, nullptr) ==
              SpectralStatus::NullPointer);
        CHECK(reduce_stats(in2.data(), 0, &s) == SpectralStatus::EmptyInput);
        CHECK(reduce_stats(in2.data(), static_cast<size_t>(kMaxElements) + 1,
                           &s) == SpectralStatus::TooManyElements);
        std::vector<float> bad = in2;
        bad[1] = std::numeric_limits<float>::quiet_NaN();
        const double sentinel = -12345.0;
        s.mean = sentinel;
        CHECK(reduce_stats(bad.data(), 3, &s) ==
              SpectralStatus::NonFiniteInput);
        CHECK(s.mean == sentinel);
        bad[1] = std::numeric_limits<float>::infinity();
        CHECK(reduce_stats(bad.data(), 3, &s) ==
              SpectralStatus::NonFiniteInput);
        CHECK(reduce_stats(in2.data(), 3, &s, Kernel::None) ==
              SpectralStatus::UnsupportedKernel);
    }
}

// -----------------------------------------------------------------------------
// Dispatch counters / receipts
// -----------------------------------------------------------------------------

void test_counters_and_receipts() {
    reset_lcg(0x8000);
    spectral_dispatch_counters_reset();
    const DispatchStats zero = spectral_dispatch_counters();
    CHECK(zero.calls == 0 && zero.rejected == 0 && zero.scalar_calls == 0 &&
          zero.avx2_calls == 0 && zero.fallback_calls == 0);

    const uint32_t bs = 16;
    const size_t n = 32;
    std::vector<float> in = make_data(n);
    std::vector<float> out(n, 0.0f);
    DispatchReceipt r;

    // Scalar call.
    CHECK(fwht(in.data(), out.data(), n, bs, false, Kernel::Scalar, &r) ==
          SpectralStatus::Ok);
    CHECK(r.status == SpectralStatus::Ok);
    CHECK(r.requested == Kernel::Scalar && r.kernel_used == Kernel::Scalar);
    CHECK(r.cpu_avx2 == cpu_supports_avx2());
    CHECK(r.cpu_fma == cpu_supports_fma());
    CHECK(!r.fell_back && r.scalar_calls == 1 && r.avx2_calls == 0 &&
          r.fallback_calls == 0);
    CHECK(r.blocks == 2 && r.elements == n);
    DispatchStats s = spectral_dispatch_counters();
    CHECK(s.calls == 1 && s.scalar_calls == 1 && s.avx2_calls == 0 &&
          s.fallback_calls == 0 && s.rejected == 0);
    CHECK(s.blocks == 2 && s.elements == n);

    // Rejected call: counts a call + rejection, no kernel run.
    CHECK(fwht(in.data(), out.data(), n, 12, false, Kernel::Scalar, &r) ==
          SpectralStatus::InvalidBlockSize);
    CHECK(r.status == SpectralStatus::InvalidBlockSize);
    CHECK(r.kernel_used == Kernel::None);
    s = spectral_dispatch_counters();
    CHECK(s.calls == 2 && s.rejected == 1 && s.scalar_calls == 1 &&
          s.avx2_calls == 0 && s.blocks == 2 && s.elements == n);

    // Explicit AVX2 request: either AVX2 or recorded fallback.
    CHECK(fwht(in.data(), out.data(), n, bs, false, Kernel::Avx2, &r) ==
          SpectralStatus::Ok);
    s = spectral_dispatch_counters();
    CHECK(s.calls == 3 && s.rejected == 1);
    if (host_avx2()) {
        CHECK(r.kernel_used == Kernel::Avx2 && !r.fell_back);
        CHECK(s.avx2_calls == 1 && s.scalar_calls == 1 &&
              s.fallback_calls == 0);
    } else {
        CHECK(r.kernel_used == Kernel::Scalar && r.fell_back);
        CHECK(s.avx2_calls == 0 && s.scalar_calls == 2 &&
              s.fallback_calls == 1);
    }

    // Other ops update counters and receipts.
    QuantConfig cfg;
    cfg.block_size = 16;
    QuantizedBuffer q;
    CHECK(quantize_blocks(in.data(), n, cfg, &q, Kernel::Scalar, &r) ==
          SpectralStatus::Ok);
    CHECK(r.op == SpectralOp::Quantize && r.blocks == 2 && r.elements == n);
    std::vector<float> dq(n, 0.0f);
    CHECK(dequantize_blocks(q, dq.data(), n, Kernel::Scalar, &r) ==
          SpectralStatus::Ok);
    CHECK(r.op == SpectralOp::Dequantize && r.blocks == 2 && r.elements == n);
    std::vector<uint8_t> mask(n, 0);
    OutlierScan scan;
    CHECK(scan_outliers(in.data(), n, 0.5f, mask.data(), mask.size(), &scan,
                        Kernel::Scalar, &r) == SpectralStatus::Ok);
    CHECK(r.op == SpectralOp::ScanOutliers && r.blocks == 1 &&
          r.elements == n);
    ReductionStats red;
    CHECK(reduce_stats(in.data(), n, &red, Kernel::Scalar, &r) ==
          SpectralStatus::Ok);
    CHECK(r.op == SpectralOp::ReduceStats && r.blocks == 1 &&
          r.elements == n);
    s = spectral_dispatch_counters();
    CHECK(s.calls == 7 && s.rejected == 1);
    // 1 scalar (fwht) + quant + dequant + scan + reduce = 5 scalar; plus
    // explicit AVX2 call counted above. Blocks: 2 (fwht) +2 (avx fallback or
    // avx) +2 +2 +1 +1 = 10.
    CHECK(s.blocks == 10);
    CHECK(s.elements == 6 * n);

    // Rejected overflow after kernel execution still increments rejection.
    std::vector<float> huge(n, std::numeric_limits<float>::max());
    CHECK(fwht(huge.data(), out.data(), n, bs, false, Kernel::Scalar, &r) ==
          SpectralStatus::Overflow);
    CHECK(r.status == SpectralStatus::Overflow);
    s = spectral_dispatch_counters();
    CHECK(s.calls == 8 && s.rejected == 2);
}

void test_perf_sanity() {
    const uint32_t bs = 4096;
    reset_lcg(0x9000);
    std::vector<float> in = make_data(bs * 2);
    std::vector<float> out(in.size(), 0.0f);
    const int iters = 60;

    auto run = [&](Kernel k) {
        CHECK(fwht(in.data(), out.data(), in.size(), bs, false, k) ==
              SpectralStatus::Ok);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            CHECK(fwht(in.data(), out.data(), in.size(), bs, false, k) ==
                  SpectralStatus::Ok);
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    };
    const double t_scalar = run(Kernel::Scalar);
    std::printf("  perf fwht 2x4096 scalar: %.3f ms/call\n",
                t_scalar / iters * 1e3);
    CHECK(t_scalar < 5.0);
    if (host_avx2()) {
        const double t_avx = run(Kernel::Avx2);
        std::printf("  perf fwht 2x4096 avx2:   %.3f ms/call\n",
                    t_avx / iters * 1e3);
        CHECK(t_avx < 5.0);
        CHECK(t_avx <= t_scalar * 8.0 + 0.02);
    }
}

} // namespace

int main() {
    std::printf(
        "spectral_kernels test (synthetic data, classical CPU, no quantum)\n");
    std::printf("[status/dispatch policy]\n");
    test_status_and_dispatch_policy();
    std::printf("[fwht]\n");
    test_fwht();
    std::printf("[dct2/idct2]\n");
    test_dct();
    std::printf("[block quantize/dequantize]\n");
    test_quantization();
    std::printf("[outlier scan]\n");
    test_outlier_scan();
    std::printf("[reductions]\n");
    test_reductions();
    std::printf("[dispatch counters/receipts]\n");
    test_counters_and_receipts();
    std::printf("[perf sanity]\n");
    test_perf_sanity();
    std::printf("%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
