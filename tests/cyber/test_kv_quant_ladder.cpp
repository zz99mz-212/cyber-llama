// Standalone C++17 unit test for the classical KV quantization ladder.
// Zero external test framework dependencies.
//
// All data is synthetic (deterministic LCG). The algorithms are classical CPU
// code; nothing here claims quantum advantage.

#include "cyber_llama/kv_quant_ladder.hpp"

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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvquant;

// Deterministic LCG, independent of any module RNG.
uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

std::vector<float> make_random(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) x = next_val(-1.0f, 1.0f);
    return v;
}

std::vector<float> make_outlier(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = next_val(-1.0f, 1.0f);
    v[n / 3] = 50.0f; // single heavy outlier
    return v;
}

std::vector<float> make_structured(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i);
        v[i] = static_cast<float>(2.0 * std::sin(0.11 * t) + 0.3 * std::cos(0.37 * t));
    }
    return v;
}

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

// Relative Frobenius error over every element except `exclude`: it measures
// the damage an outlier does to the rest of the block, which the global
// norm-relative error hides because the outlier dominates the norm.
double rel_frobenius_excluding(const std::vector<float> & ref, const std::vector<float> & got,
                               size_t exclude) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (i == exclude) continue;
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

// Encode/decode and return the error over all elements but `exclude`.
double roundtrip_excluding(const std::vector<float> & data, const KvQuantConfig & cfg,
                           size_t exclude) {
    std::vector<uint8_t> wire;
    CHECK(kv_quant_encode(data.data(), data.size(), cfg, wire) == KvQuantStatus::Ok);
    std::vector<float> back;
    CHECK(kv_quant_decode(wire.data(), wire.size(), back) == KvQuantStatus::Ok);
    return rel_frobenius_excluding(data, back, exclude);
}

KvQuantConfig cfg_bits(uint8_t bits, bool rotate, uint32_t block = 32) {
    KvQuantConfig c;
    c.bits = bits;
    c.rotate = rotate;
    c.block_size = block;
    return c;
}

// Encode + decode, returning the independent relative error.
double roundtrip(const std::vector<float> & data, const KvQuantConfig & cfg,
                 KvQuantStats * stats = nullptr, std::vector<uint8_t> * wire_out = nullptr) {
    std::vector<uint8_t> wire;
    KvQuantStats st;
    const KvQuantStatus es = kv_quant_encode(data.data(), data.size(), cfg, wire, &st);
    CHECK(es == KvQuantStatus::Ok);
    std::vector<float> back;
    KvQuantStats dst;
    const KvQuantStatus ds = kv_quant_decode(wire.data(), wire.size(), back, &dst);
    CHECK(ds == KvQuantStatus::Ok);
    CHECK(back.size() == data.size());
    if (stats != nullptr) *stats = st;
    if (wire_out != nullptr) *wire_out = wire;
    return rel_frobenius(data, back);
}

// -----------------------------------------------------------------------------

void test_error_decreases_with_bits() {
    const std::vector<float> data = make_random(512);
    const double e2 = roundtrip(data, cfg_bits(2, true));
    const double e4 = roundtrip(data, cfg_bits(4, true));
    const double e8 = roundtrip(data, cfg_bits(8, true));
    CHECK(e2 > e4);
    CHECK(e4 > e8);
    CHECK(e8 >= 0.0);

    // Wire size grows monotonically with the bit width.
    std::vector<uint8_t> w2, w4, w8;
    roundtrip(data, cfg_bits(2, true), nullptr, &w2);
    roundtrip(data, cfg_bits(4, true), nullptr, &w4);
    roundtrip(data, cfg_bits(8, true), nullptr, &w8);
    CHECK(w2.size() < w4.size());
    CHECK(w4.size() < w8.size());
}

void test_rotation_helps_outliers() {
    const std::vector<float> data = make_outlier(256);
    const size_t outlier = data.size() / 3;
    const double naive = roundtrip_excluding(data, cfg_bits(4, false), outlier); // matched control
    const double rotated = roundtrip_excluding(data, cfg_bits(4, true), outlier);
    CHECK_MSG(rotated < naive, "rotation should reduce the error an outlier inflicts on the block");

    // On smooth structured data the rotation is not a universal win: spreading
    // energy costs accuracy on already well-conditioned signals. Both paths must
    // still stay within a sane bound.
    const std::vector<float> s = make_structured(256);
    const double s_naive = roundtrip(s, cfg_bits(4, false));
    const double s_rot = roundtrip(s, cfg_bits(4, true));
    CHECK(s_naive < 0.25);
    CHECK(s_rot < 0.25);
}

void test_exact_lossless_baseline() {
    const std::vector<float> data = make_random(300);
    KvQuantConfig c;
    c.lossless_raw = true;
    c.block_size = 64;
    std::vector<uint8_t> wire;
    KvQuantStats st;
    CHECK(kv_quant_encode(data.data(), data.size(), c, wire, &st) == KvQuantStatus::Ok);
    CHECK(st.lossless);
    CHECK(st.bits_used == 0);
    CHECK(st.rel_frobenius_error == 0.0);
    std::vector<float> back;
    CHECK(kv_quant_decode(wire.data(), wire.size(), back) == KvQuantStatus::Ok);
    CHECK(back.size() == data.size());
    CHECK(std::memcmp(back.data(), data.data(), data.size() * sizeof(float)) == 0);
}

void test_high_bits_near_lossless() {
    const std::vector<float> data = make_random(256);
    const double e8 = roundtrip(data, cfg_bits(8, true));
    const double e16 = roundtrip(data, cfg_bits(16, true));
    CHECK(e8 < 1e-2);
    CHECK(e16 < 1e-4);
    CHECK(e16 < e8);
}

void test_memory_ratio_actual_bytes() {
    const std::vector<float> data = make_random(1024);
    std::vector<uint8_t> wire;
    KvQuantStats st;
    roundtrip(data, cfg_bits(8, true), &st, &wire);
    CHECK(st.wire_bytes == static_cast<uint64_t>(wire.size()));
    CHECK(st.raw_bytes == static_cast<uint64_t>(data.size() * sizeof(float)));
    const double ratio = static_cast<double>(wire.size()) / static_cast<double>(st.raw_bytes);
    CHECK(std::fabs(st.memory_ratio - ratio) < 1e-12);
    CHECK(ratio > 0.25); // 8-bit codes plus per-block scales
    CHECK(ratio < 0.40);

    KvQuantStats st4;
    roundtrip(data, cfg_bits(4, true), &st4);
    CHECK(st4.memory_ratio < st.memory_ratio);
}

void test_asymmetric_mode() {
    std::vector<float> data(256);
    for (float & x : data) x = next_val(3.0f, 9.0f); // offset, all positive
    KvQuantConfig c = cfg_bits(4, true);
    c.mode = KvQuantMode::Asymmetric;
    KvQuantStats st;
    const double e = roundtrip(data, c, &st);
    CHECK(st.asymmetric);
    CHECK(e < 0.15);

    // Offset data should favour asymmetric over symmetric at a low bit width.
    const double sym = roundtrip(data, cfg_bits(4, true));
    CHECK(e <= sym + 1e-6);
}

void test_custom_codebook() {
    const std::vector<float> data = make_random(256);
    KvQuantConfig c = cfg_bits(3, true);
    // Non-uniform levels tuned for a Gaussian-ish rotated coefficient spread.
    c.codebook = { -1.0f, -0.7f, -0.45f, -0.2f, 0.2f, 0.45f, 0.7f, 1.0f };
    KvQuantStats st;
    const double e = roundtrip(data, c, &st);
    CHECK(e < 0.30);
    CHECK(st.bits_used == 3);

    // Too many levels for the bit width is rejected.
    KvQuantConfig bad = cfg_bits(2, true);
    bad.codebook = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f };
    CHECK(!kv_quant_config_valid(bad));
    std::vector<uint8_t> wire;
    CHECK(kv_quant_encode(data.data(), data.size(), bad, wire) == KvQuantStatus::InvalidArgument);

    // Codebook requires symmetric mode.
    KvQuantConfig bad2 = cfg_bits(2, true);
    bad2.codebook = { -1.0f, 1.0f };
    bad2.mode = KvQuantMode::Asymmetric;
    CHECK(!kv_quant_config_valid(bad2));
}

void test_adaptive_bit_selection() {
    const std::vector<float> data = make_random(512);
    const double e2 = roundtrip(data, cfg_bits(2, true));
    const double e4 = roundtrip(data, cfg_bits(4, true));
    const double e8 = roundtrip(data, cfg_bits(8, true));
    CHECK(e2 > e4 && e4 > e8);

    const uint8_t ladder[3] = { 8, 2, 4 }; // deliberately unsorted
    uint8_t bits = 0;

    // Budget between 4-bit and 2-bit error -> 4 bits.
    const double budget = 0.5 * (e4 + e2);
    CHECK(kv_quant_select_bits(data.data(), data.size(), cfg_bits(4, true),
                               ladder, 3, budget, bits) == KvQuantStatus::Ok);
    CHECK(bits == 4);

    // Generous budget -> smallest rung.
    CHECK(kv_quant_select_bits(data.data(), data.size(), cfg_bits(4, true),
                               ladder, 3, 1.0, bits) == KvQuantStatus::Ok);
    CHECK(bits == 2);

    // Impossible budget -> typed failure, no width.
    bits = 99;
    CHECK(kv_quant_select_bits(data.data(), data.size(), cfg_bits(4, true),
                               ladder, 3, 1e-9, bits) == KvQuantStatus::ErrorBudgetUnsatisfiable);
    CHECK(bits == 0);

    // Empty ladder is an argument error.
    CHECK(kv_quant_select_bits(data.data(), data.size(), cfg_bits(4, true),
                               nullptr, 0, 0.1, bits) == KvQuantStatus::InvalidArgument);
}

void test_tamper_truncation_shape_guards() {
    const std::vector<float> data = make_random(128);
    std::vector<uint8_t> wire;
    roundtrip(data, cfg_bits(4, true), nullptr, &wire);
    std::vector<float> out;

    // Payload tamper -> checksum.
    {
        std::vector<uint8_t> w = wire;
        w.back() ^= 0x01u;
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::ChecksumMismatch);
    }
    // Magic tamper.
    {
        std::vector<uint8_t> w = wire;
        w[0] = 'X';
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::BadMagic);
    }
    // Version tamper.
    {
        std::vector<uint8_t> w = wire;
        w[4] = 2;
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::UnsupportedVersion);
    }
    // Header field tamper (element count) -> shape guard before checksum.
    {
        std::vector<uint8_t> w = wire;
        w[12] = static_cast<uint8_t>(w[12] + 1u);
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::ShapeMismatch);
    }
    // Truncation.
    {
        std::vector<uint8_t> w(wire.begin(), wire.end() - 1);
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::TruncatedWire);
    }
    // Short header.
    {
        std::vector<uint8_t> w(wire.begin(), wire.begin() + 10);
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::TruncatedWire);
    }
    // Empty input.
    CHECK(kv_quant_decode(nullptr, 0, out) == KvQuantStatus::TruncatedWire);
    // Trailing bytes.
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0xABu);
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::MalformedPayload);
    }

    // Encode-side guards.
    std::vector<uint8_t> w2;
    CHECK(kv_quant_encode(data.data(), 0, cfg_bits(4, true), w2) == KvQuantStatus::ShapeMismatch);
    CHECK(kv_quant_encode(nullptr, data.size(), cfg_bits(4, true), w2) == KvQuantStatus::InvalidArgument);

    std::vector<float> bad = data;
    bad[7] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_quant_encode(bad.data(), bad.size(), cfg_bits(4, true), w2) == KvQuantStatus::NonFiniteInput);
    bad[7] = std::numeric_limits<float>::infinity();
    CHECK(kv_quant_encode(bad.data(), bad.size(), cfg_bits(4, true), w2) == KvQuantStatus::NonFiniteInput);

    CHECK(kv_quant_encode(data.data(), data.size(), cfg_bits(1, true), w2) == KvQuantStatus::InvalidBitWidth);
    CHECK(kv_quant_encode(data.data(), data.size(), cfg_bits(4, true, 0), w2) == KvQuantStatus::InvalidArgument);
    CHECK(kv_quant_encode(data.data(), data.size(), cfg_bits(4, true, 3), w2) == KvQuantStatus::InvalidArgument);

    // Config validation mirrors the typed failures.
    CHECK(kv_quant_config_valid(cfg_bits(4, true)));
    CHECK(!kv_quant_config_valid(cfg_bits(1, true)));
    CHECK(!kv_quant_config_valid(cfg_bits(4, true, 0)));
    CHECK(!kv_quant_config_valid(cfg_bits(4, true, 3)));
    CHECK(kv_quant_config_valid(cfg_bits(4, false, 3))); // rotation off -> any block size

    // Typed absence is rendered, never a silent zero/pass.
    CHECK(std::string(kv_quant_status_reason(KvQuantStatus::NonFiniteInput)) ==
          "NODATA:nonfinite-input");
    CHECK(std::string(kv_quant_status_reason(KvQuantStatus::Ok)) == "OK");
}

void test_determinism_and_receipt() {
    const std::vector<float> data = make_random(200);
    const KvQuantConfig c = cfg_bits(4, true);

    std::vector<uint8_t> w1, w2;
    KvQuantStats st1, st2;
    CHECK(kv_quant_encode(data.data(), data.size(), c, w1, &st1) == KvQuantStatus::Ok);
    CHECK(kv_quant_encode(data.data(), data.size(), c, w2, &st2) == KvQuantStatus::Ok);
    CHECK(w1 == w2);
    CHECK(st1.rel_frobenius_error == st2.rel_frobenius_error);
    CHECK(st1.mae == st2.mae);
    CHECK(st1.max_abs_error >= st1.mae);

    const KvQuantReceipt r1 = kv_quant_receipt(w1, st1);
    const KvQuantReceipt r2 = kv_quant_receipt(w2, st2);
    CHECK(r1.elements == data.size());
    CHECK(r1.bits_used == 4);
    CHECK(r1.rotated);
    CHECK(!r1.lossless);
    CHECK(std::memcmp(r1.digest, r2.digest, 32) == 0);

    const std::string h1 = kv_quant_digest_hex(r1.digest);
    const std::string h2 = kv_quant_digest_hex(r2.digest);
    CHECK(h1.size() == 64);
    CHECK(h1 == h2);
    CHECK(h1.find_first_not_of("0123456789abcdef") == std::string::npos);

    const std::string can1 = kv_quant_receipt_canonical(r1);
    const std::string can2 = kv_quant_receipt_canonical(r2);
    CHECK(can1 == can2);
    CHECK(can1.find("kvq-receipt/v1") == 0);
    CHECK(can1.find(h1) != std::string::npos);

    // A different payload yields a different digest.
    std::vector<float> other = data;
    other[0] += 1.0f;
    std::vector<uint8_t> w3;
    KvQuantStats st3;
    CHECK(kv_quant_encode(other.data(), other.size(), c, w3, &st3) == KvQuantStatus::Ok);
    const KvQuantReceipt r3 = kv_quant_receipt(w3, st3);
    CHECK(std::memcmp(r1.digest, r3.digest, 32) != 0);
}

void test_block_and_head_layouts() {
    // Two heads of 64 dims, block-aligned.
    const std::vector<float> data = make_random(2 * 64);
    KvQuantConfig c = cfg_bits(4, true, 64);
    const double e = roundtrip(data, c);
    CHECK(e < 0.2);

    // Non-multiple length: the tail block is zero-padded and still decodes.
    const std::vector<float> tail = make_random(70);
    const double et = roundtrip(tail, cfg_bits(4, true, 32));
    CHECK(et < 0.3);
    const double et_naive = roundtrip(tail, cfg_bits(4, false, 32));
    CHECK(et_naive >= 0.0);
}

bool host_avx2_available() {
    using namespace cyber_llama::spectral_kernels;
    return cpu_supports_avx2() && cpu_supports_fma() && avx2_kernel_compiled();
}

bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// Test-local double-precision reference for the normalised WHT.
void reference_fwht_normalized(std::vector<double> & v) {
    const size_t n = v.size();
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += h << 1) {
            for (size_t j = i; j < i + h; ++j) {
                const double a = v[j];
                const double b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (double & x : v) x *= inv;
}

void test_kernel_dispatch_parity_and_wire() {
    using namespace cyber_llama::spectral_kernels;
    const bool avx = host_avx2_available();

    struct Case { KvQuantConfig cfg; size_t n; };
    std::vector<Case> cases;
    {
        KvQuantConfig c = cfg_bits(4, true, 32);
        cases.push_back({c, 300}); // ragged tail, rotated symmetric
        c.bits = 8;
        c.mode = KvQuantMode::Asymmetric;
        c.block_size = 64;
        cases.push_back({c, 512}); // rotated asymmetric
        c.bits = 4;
        c.rotate = false;
        c.mode = KvQuantMode::Symmetric;
        cases.push_back({c, 130}); // no rotation: no spectral calls
        KvQuantConfig cb = cfg_bits(3, true, 32);
        cb.codebook = { -1.0f, -0.7f, -0.45f, -0.2f, 0.2f, 0.45f, 0.7f, 1.0f };
        cases.push_back({cb, 96}); // custom codebook path preserved
    }

    for (const Case & tc : cases) {
        const std::vector<float> data = make_random(tc.n);
        std::vector<uint8_t> ws, wa, wauto;
        KvQuantStats ss, sa, sauto;
        CHECK(kv_quant_encode_with_kernel(data.data(), data.size(), tc.cfg,
                                          Kernel::Scalar, ws, &ss) == KvQuantStatus::Ok);
        CHECK(kv_quant_encode_with_kernel(data.data(), data.size(), tc.cfg,
                                          Kernel::Avx2, wa, &sa) == KvQuantStatus::Ok);
        CHECK(kv_quant_encode(data.data(), data.size(), tc.cfg, wauto, &sauto) ==
              KvQuantStatus::Ok);
        CHECK_MSG(ws == wa, "scalar/AVX2 wire bytes must match");
        CHECK(wauto == (avx ? wa : ws));
        CHECK(ss.elements == sa.elements && ss.blocks == sa.blocks);
        CHECK(ss.bits_used == sa.bits_used && ss.lossless == sa.lossless);
        CHECK(ss.rotated == sa.rotated && ss.asymmetric == sa.asymmetric);
        CHECK(ss.wire_bytes == sa.wire_bytes && ss.raw_bytes == sa.raw_bytes);
        CHECK(ss.memory_ratio == sa.memory_ratio);
        CHECK(ss.rel_frobenius_error == sa.rel_frobenius_error);
        CHECK(ss.mae == sa.mae && ss.max_abs_error == sa.max_abs_error);

        std::vector<float> os, oa, os_cross, oa_cross;
        KvQuantStats ds, da, dcross;
        CHECK(kv_quant_decode_with_kernel(ws.data(), ws.size(), Kernel::Scalar, os, &ds) ==
              KvQuantStatus::Ok);
        CHECK(kv_quant_decode_with_kernel(ws.data(), ws.size(), Kernel::Avx2, oa, &da) ==
              KvQuantStatus::Ok);
        CHECK(kv_quant_decode_with_kernel(wa.data(), wa.size(), Kernel::Scalar, os_cross, &dcross) ==
              KvQuantStatus::Ok);
        std::vector<float> oa_cross_out;
        CHECK(kv_quant_decode_with_kernel(wa.data(), wa.size(), Kernel::Avx2,
                                          oa_cross_out) == KvQuantStatus::Ok);
        CHECK(os.size() == data.size());
        CHECK_MSG(bit_equal(os, oa), "scalar/AVX2 decoded floats must match bitwise");
        CHECK(bit_equal(os, os_cross));
        CHECK(bit_equal(oa, oa_cross_out));
        CHECK(ds.status == KvQuantStatus::Ok && da.status == KvQuantStatus::Ok);
        CHECK(ds.blocks == ss.blocks && da.blocks == ss.blocks);
        CHECK(ds.wire_bytes == ws.size());
    }

    // Unsupported-for-kernel block size 4 (valid config, power of two) must
    // keep the historical scalar fallback and make zero spectral kernel calls.
    spectral_dispatch_counters_reset();
    {
        const std::vector<float> data = make_random(128);
        std::vector<uint8_t> w;
        KvQuantStats st;
        CHECK(kv_quant_encode_with_kernel(data.data(), data.size(),
                                          cfg_bits(4, true, 4),
                                          Kernel::Avx2, w, &st) == KvQuantStatus::Ok);
        CHECK(st.rotated);
        const DispatchStats after = spectral_dispatch_counters();
        CHECK(after.calls == 0 && after.scalar_calls == 0 && after.avx2_calls == 0);
        std::vector<float> out;
        CHECK(kv_quant_decode(w.data(), w.size(), out) == KvQuantStatus::Ok);
        CHECK(out.size() == data.size());
    }

    // Dispatch counters prove the hot-loop path actually reaches the kernels.
    spectral_dispatch_counters_reset();
    const std::vector<float> data = make_random(512);
    const KvQuantConfig rotated = cfg_bits(4, true, 32);
    const uint64_t nblocks = kv_quant_block_count(data.size(), rotated.block_size);
    {
        std::vector<uint8_t> w;
        CHECK(kv_quant_encode_with_kernel(data.data(), data.size(), rotated,
                                          Kernel::Scalar, w) == KvQuantStatus::Ok);
        const DispatchStats c = spectral_dispatch_counters();
        CHECK(c.calls == 2u * nblocks); // forward + inverse reconstruction
        CHECK(c.scalar_calls == c.calls && c.avx2_calls == 0);
        CHECK(c.fallback_calls == 0 && c.rejected == 0);
        spectral_dispatch_counters_reset();
        std::vector<float> out;
        CHECK(kv_quant_decode_with_kernel(w.data(), w.size(), Kernel::Scalar, out) ==
              KvQuantStatus::Ok);
        const DispatchStats d = spectral_dispatch_counters();
        CHECK(d.calls == nblocks && d.scalar_calls == nblocks && d.avx2_calls == 0);
        CHECK(d.fallback_calls == 0 && d.rejected == 0);
        spectral_dispatch_counters_reset();
        CHECK(kv_quant_decode_with_kernel(w.data(), w.size(), Kernel::Avx2, out) ==
              KvQuantStatus::Ok);
        const DispatchStats da = spectral_dispatch_counters();
        CHECK(da.calls == nblocks);
        CHECK(da.avx2_calls == (avx ? nblocks : 0u));
        CHECK(da.scalar_calls == (avx ? 0u : nblocks));
        CHECK(da.fallback_calls == (avx ? 0u : nblocks));
    }
    {
        spectral_dispatch_counters_reset();
        std::vector<uint8_t> w;
        CHECK(kv_quant_encode(data.data(), data.size(), rotated, w) == KvQuantStatus::Ok);
        const DispatchStats c = spectral_dispatch_counters();
        CHECK(c.calls == 2u * nblocks);
        CHECK(c.avx2_calls == (avx ? c.calls : 0u));
        CHECK(c.scalar_calls == (avx ? 0u : c.calls));
        CHECK(c.rejected == 0);
    }

    // Tamper guards remain identical across kernels.
    {
        std::vector<uint8_t> w;
        CHECK(kv_quant_encode_with_kernel(data.data(), data.size(), rotated,
                                          Kernel::Avx2, w) == KvQuantStatus::Ok);
        std::vector<float> out;
        std::vector<uint8_t> bad = w;
        bad.back() ^= 0x01u;
        CHECK(kv_quant_decode_with_kernel(bad.data(), bad.size(), Kernel::Scalar, out) ==
              KvQuantStatus::ChecksumMismatch);
        CHECK(kv_quant_decode_with_kernel(bad.data(), bad.size(), Kernel::Avx2, out) ==
              KvQuantStatus::ChecksumMismatch);
        bad = w;
        bad[0] = 'X';
        CHECK(kv_quant_decode_with_kernel(bad.data(), bad.size(), Kernel::Avx2, out) ==
              KvQuantStatus::BadMagic);
        std::vector<uint8_t> trunc(w.begin(), w.end() - 1);
        CHECK(kv_quant_decode_with_kernel(trunc.data(), trunc.size(), Kernel::Scalar, out) ==
              KvQuantStatus::TruncatedWire);
        CHECK(kv_quant_decode_with_kernel(trunc.data(), trunc.size(), Kernel::Avx2, out) ==
              KvQuantStatus::TruncatedWire);
    }

    // Float-kernel transform parity against the double-precision reference:
    // single precision introduces only rounding-level differences (<=1e-6 abs).
    for (uint32_t bs : { 8u, 16u, 32u, 64u, 128u, 256u }) {
        const std::vector<float> in = make_random(bs * 2);
        std::vector<float> got(in.size(), 0.0f);
        CHECK(fwht(in.data(), got.data(), in.size(), bs, false, Kernel::Scalar) ==
              SpectralStatus::Ok);
        const double inv = 1.0 / std::sqrt(static_cast<double>(bs));
        double max_diff = 0.0;
        for (size_t b = 0; b < in.size() / bs; ++b) {
            std::vector<double> ref(bs);
            for (uint32_t j = 0; j < bs; ++j) {
                ref[j] = static_cast<double>(in[b * bs + j]);
            }
            reference_fwht_normalized(ref);
            for (uint32_t j = 0; j < bs; ++j) {
                const double approx = static_cast<double>(got[b * bs + j]) * inv;
                max_diff = std::max(max_diff, std::fabs(approx - ref[j]));
            }
        }
        CHECK_MSG(max_diff <= 1e-6, "float FWHT within 1e-6 of double reference");
    }
}

void test_kernel_perf_sanity() {
    using namespace cyber_llama::spectral_kernels;
    const std::vector<float> data = make_random(8 * 1024);
    const KvQuantConfig cfg = cfg_bits(4, true, 1024);
    const int iters = 20;

    auto bench = [&](Kernel k) {
        std::vector<uint8_t> wire;
        KvQuantStats st;
        CHECK(kv_quant_encode_with_kernel(data.data(), data.size(), cfg, k,
                                          wire, &st) == KvQuantStatus::Ok);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            CHECK(kv_quant_encode_with_kernel(data.data(), data.size(), cfg, k,
                                              wire, &st) == KvQuantStatus::Ok);
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count() / iters;
    };

    const double t_scalar = bench(Kernel::Scalar);
    std::printf("  perf kv_quant encode 8x1024 b4 bs1024 scalar: %.3f ms/call\n",
                t_scalar * 1e3);
    CHECK(t_scalar < 1.0);
    if (host_avx2_available()) {
        const double t_avx = bench(Kernel::Avx2);
        std::printf("  perf kv_quant encode 8x1024 b4 bs1024 avx2:   %.3f ms/call\n",
                    t_avx * 1e3);
        CHECK(t_avx < 1.0);
        CHECK(t_avx <= t_scalar * 8.0 + 0.02);
    }
}

} // namespace

int main() {
    test_error_decreases_with_bits();
    test_rotation_helps_outliers();
    test_exact_lossless_baseline();
    test_high_bits_near_lossless();
    test_memory_ratio_actual_bytes();
    test_asymmetric_mode();
    test_custom_codebook();
    test_adaptive_bit_selection();
    test_tamper_truncation_shape_guards();
    test_determinism_and_receipt();
    test_block_and_head_layouts();
    test_kernel_dispatch_parity_and_wire();
    test_kernel_perf_sanity();

    std::printf("kv_quant_ladder: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
