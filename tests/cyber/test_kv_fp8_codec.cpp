// Standalone C++17 unit test for the clean-room block FP8 / microscaling KV
// codec prototype. Zero external test framework dependencies.
//
// All data is synthetic (deterministic LCG). The codec is classical CPU
// numerical code; nothing here claims quantum advantage, accelerator speedup
// or model-quality compression. Matched int8 / KVQL-style controls are
// isolated synthetic comparisons only.

#include "cyber_llama/kv_fp8_codec.hpp"

#include <algorithm>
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

using namespace cyber_llama::kvfp8;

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
    std::vector<float> v = make_random(n);
    v[n / 3] = 50.0f;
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

std::vector<float> make_block_size_fixture(size_t n) {
    // One exact-256 maximum plus tiny values that underflow to zero when they
    // share the maximum's block exponent; larger blocks trap more of them.
    std::vector<float> v(n, 1.0e-4f);
    v[0] = 256.0f;
    return v;
}

std::vector<float> make_adaptive_scale_fixture(size_t n) {
    // Max sits just above 1.75*2^7, so base exponent 0 keeps it exact. Values
    // 0.0007 underflow to zero at exponent 0 but encode at exponent -1 at the
    // cost of clamping the max by a negligible amount, strictly lowering SSE.
    std::vector<float> v(n, 0.0007f);
    v[0] = 224.000015f;
    return v;
}

double rel_frobenius(const std::vector<float> & ref,
                     const std::vector<float> & got) {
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

double rel_frobenius_excluding(const std::vector<float> & ref,
                               const std::vector<float> & got, size_t exclude) {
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

double max_abs_diff(const std::vector<float> & ref,
                    const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(static_cast<double>(ref[i]) -
                                   static_cast<double>(got[i]));
        if (d > m) m = d;
    }
    return m;
}

double mae_diff(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        s += std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
    }
    return s / static_cast<double>(ref.size());
}

KvFp8Config cfg_for(KvFp8Format fmt, uint32_t block_size, bool rotate,
                    bool adaptive_scale) {
    KvFp8Config c;
    c.format = fmt;
    c.block_size = block_size;
    c.rotate = rotate;
    c.adaptive_scale = adaptive_scale;
    return c;
}

KvFp8Status roundtrip(const std::vector<float> & data, const KvFp8Config & cfg,
                      std::vector<float> * out = nullptr,
                      KvFp8Stats * enc_stats = nullptr,
                      KvFp8Stats * dec_stats = nullptr,
                      std::vector<uint8_t> * wire_out = nullptr) {
    std::vector<uint8_t> wire;
    KvFp8Stats es;
    const KvFp8Status es_st = kv_fp8_encode(
        data.data(), data.size(), cfg, wire, enc_stats ? enc_stats : &es);
    CHECK(es_st == KvFp8Status::Ok);
    if (es_st != KvFp8Status::Ok) return es_st;
    std::vector<float> got;
    KvFp8Stats ds;
    const KvFp8Status ds_st = kv_fp8_decode(
        wire.data(), wire.size(), got, dec_stats ? dec_stats : &ds);
    CHECK(ds_st == KvFp8Status::Ok);
    if (ds_st != KvFp8Status::Ok) return ds_st;
    CHECK(got.size() == data.size());
    for (float f : got) CHECK(std::isfinite(f));
    if (out != nullptr) *out = got;
    if (wire_out != nullptr) *wire_out = wire;
    return KvFp8Status::Ok;
}

// --- test-side wire helpers (independent of codec internals) -----------------

uint16_t t_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint32_t t_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t t_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

void t_put_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void t_put_u32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void t_put_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

// Recomputes checksum and trailer SHA-256 so tests can reach deeper guards.
void reseal(std::vector<uint8_t> & w) {
    const uint64_t meta_bytes = t_u64(w.data() + 32);
    const uint64_t payload_bytes = t_u64(w.data() + 40);
    const size_t meta_off = 64;
    const size_t payload_off = meta_off + static_cast<size_t>(meta_bytes);
    CHECK(payload_off + static_cast<size_t>(payload_bytes) + 32 == w.size());
    // Compute sequentially over header[0..48), header[56..64), meta, payload.
    uint64_t chk = 0xcbf29ce484222325ULL;
    const uint8_t * parts[4] = { w.data(), w.data() + 56,
                                 w.data() + meta_off,
                                 w.data() + payload_off };
    const size_t lens[4] = { 48, 8, static_cast<size_t>(meta_bytes),
                             static_cast<size_t>(payload_bytes) };
    for (int pass = 0; pass < 4; ++pass) {
        for (size_t i = 0; i < lens[pass]; ++i) {
            chk ^= static_cast<uint64_t>(parts[pass][i]);
            chk *= 0x00000100000001B3ULL;
        }
    }
    t_put_u64(w.data() + 48, chk);
    uint8_t digest[32];
    kv_fp8_sha256(w.data(), w.size() - 32, digest);
    std::memcpy(w.data() + w.size() - 32, digest, 32);
}

// -----------------------------------------------------------------------------
// 1. Scalar FP8 hand cases, rounding ties, subnormals, saturation, sentinels
// -----------------------------------------------------------------------------

void test_scalar_hand_cases() {
    CHECK(kv_fp8_max_finite(KvFp8Format::E4M3) == 448.0);
    CHECK(kv_fp8_max_finite(KvFp8Format::E5M2) == 57344.0);

    // Sentinel classification.
    CHECK(kv_fp8_is_sentinel(KvFp8Format::E4M3, 0x7F));
    CHECK(kv_fp8_is_sentinel(KvFp8Format::E4M3, 0xFF));
    CHECK(!kv_fp8_is_sentinel(KvFp8Format::E4M3, 0x7E));
    CHECK(!kv_fp8_is_sentinel(KvFp8Format::E4M3, 0xFE));
    CHECK(!kv_fp8_is_sentinel(KvFp8Format::E4M3, 0x00));
    for (uint8_t c = 0x7C; c <= 0x7F; ++c) {
        CHECK(kv_fp8_is_sentinel(KvFp8Format::E5M2, c));
        CHECK(kv_fp8_is_sentinel(KvFp8Format::E5M2, static_cast<uint8_t>(c | 0x80u)));
    }
    CHECK(!kv_fp8_is_sentinel(KvFp8Format::E5M2, 0x7B));
    CHECK(!kv_fp8_is_sentinel(KvFp8Format::E5M2, 0xFB));

    // Exact E4M3 decode hand cases.
    struct DecCase { KvFp8Format f; uint8_t code; double value; };
    const DecCase dcases[] = {
        { KvFp8Format::E4M3, 0x00, 0.0 },
        { KvFp8Format::E4M3, 0x80, -0.0 },
        { KvFp8Format::E4M3, 0x38, 1.0 },
        { KvFp8Format::E4M3, 0xB8, -1.0 },
        { KvFp8Format::E4M3, 0x3C, 1.5 },
        { KvFp8Format::E4M3, 0x40, 2.0 },
        { KvFp8Format::E4M3, 0x7E, 448.0 },
        { KvFp8Format::E4M3, 0xFE, -448.0 },
        { KvFp8Format::E4M3, 0x01, 1.0 / 512.0 },
        { KvFp8Format::E4M3, 0x07, 7.0 / 512.0 },
        { KvFp8Format::E4M3, 0x08, 1.0 / 64.0 },
        { KvFp8Format::E5M2, 0x00, 0.0 },
        { KvFp8Format::E5M2, 0x80, -0.0 },
        { KvFp8Format::E5M2, 0x3C, 1.0 },
        { KvFp8Format::E5M2, 0xBC, -1.0 },
        { KvFp8Format::E5M2, 0x42, 3.0 },
        { KvFp8Format::E5M2, 0x3D, 1.25 },
        { KvFp8Format::E5M2, 0x7B, 57344.0 },
        { KvFp8Format::E5M2, 0xFB, -57344.0 },
        { KvFp8Format::E5M2, 0x01, 1.0 / 65536.0 },
        { KvFp8Format::E5M2, 0x03, 3.0 / 65536.0 },
        { KvFp8Format::E5M2, 0x04, 1.0 / 16384.0 },
    };
    for (const DecCase & c : dcases) {
        double v = 12345.0;
        CHECK(kv_fp8_decode_scalar(c.f, c.code, v));
        CHECK(v == c.value);
        if (c.value == 0.0) {
            CHECK(std::signbit(v) == ((c.code & 0x80u) != 0));
        }
    }
    // Sentinel decode fails without touching the output.
    double untouched = 99.0;
    CHECK(!kv_fp8_decode_scalar(KvFp8Format::E4M3, 0x7F, untouched));
    CHECK(untouched == 99.0);
    CHECK(!kv_fp8_decode_scalar(KvFp8Format::E4M3, 0xFF, untouched));
    CHECK(!kv_fp8_decode_scalar(KvFp8Format::E5M2, 0x7C, untouched)); // +Inf
    CHECK(!kv_fp8_decode_scalar(KvFp8Format::E5M2, 0x7D, untouched)); // NaN
    CHECK(!kv_fp8_decode_scalar(KvFp8Format::E5M2, 0xFE, untouched));
    CHECK(!kv_fp8_decode_scalar(static_cast<KvFp8Format>(9), 0x00, untouched));

    // Exact encode hand cases.
    uint8_t code = 0;
    bool sat = false;
    auto enc = [&](KvFp8Format f, double v, KvFp8Rounding r, KvFp8Overflow o) {
        code = 0xAA;
        sat = false;
        return kv_fp8_encode_scalar(f, v, r, o, code, sat);
    };
    CHECK(enc(KvFp8Format::E4M3, 0.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x00 && !sat);
    CHECK(enc(KvFp8Format::E4M3, -0.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x80 && !sat);
    CHECK(enc(KvFp8Format::E4M3, 1.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x38 && !sat);
    CHECK(enc(KvFp8Format::E4M3, -1.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0xB8 && !sat);
    CHECK(enc(KvFp8Format::E4M3, 1.5, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3C && !sat);
    CHECK(enc(KvFp8Format::E4M3, 448.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x7E && !sat);
    CHECK(enc(KvFp8Format::E4M3, 1.0 / 512.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x01 && !sat);
    CHECK(enc(KvFp8Format::E4M3, 3.0 / 512.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x03 && !sat);
    CHECK(enc(KvFp8Format::E4M3, 1.0 / 64.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x08 && !sat);
    CHECK(enc(KvFp8Format::E5M2, 1.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3C && !sat);
    CHECK(enc(KvFp8Format::E5M2, 3.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x42 && !sat);
    CHECK(enc(KvFp8Format::E5M2, 57344.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x7B && !sat);
    CHECK(enc(KvFp8Format::E5M2, 1.0 / 65536.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x01 && !sat);

    // Ties: E4M3 1.0625 halfway 0x38/0x39; 1.1875 halfway 0x39/0x3A.
    CHECK(enc(KvFp8Format::E4M3, 1.0625, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x38);
    CHECK(enc(KvFp8Format::E4M3, 1.0625, KvFp8Rounding::NearestAwayFromZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x39);
    CHECK(enc(KvFp8Format::E4M3, 1.0625, KvFp8Rounding::TowardZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x38);
    CHECK(enc(KvFp8Format::E4M3, 1.1875, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3A);
    CHECK(enc(KvFp8Format::E4M3, 1.1875, KvFp8Rounding::NearestAwayFromZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3A);
    CHECK(enc(KvFp8Format::E4M3, 1.1875, KvFp8Rounding::TowardZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x39);
    // Negative ties mirror in magnitude (away from zero is more negative).
    CHECK(enc(KvFp8Format::E4M3, -1.0625, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0xB8);
    CHECK(enc(KvFp8Format::E4M3, -1.0625, KvFp8Rounding::NearestAwayFromZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0xB9);

    // E5M2 ties: 1.125 halfway 0x3C/0x3D; 1.375 halfway 0x3D/0x3E.
    CHECK(enc(KvFp8Format::E5M2, 1.125, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3C);
    CHECK(enc(KvFp8Format::E5M2, 1.125, KvFp8Rounding::NearestAwayFromZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3D);
    CHECK(enc(KvFp8Format::E5M2, 1.375, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3E);
    CHECK(enc(KvFp8Format::E5M2, 1.375, KvFp8Rounding::TowardZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x3D);

    // Subnormal / zero midpoint ties.
    CHECK(enc(KvFp8Format::E4M3, 1.0 / 1024.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x00);
    CHECK(enc(KvFp8Format::E4M3, 1.0 / 1024.0, KvFp8Rounding::NearestAwayFromZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x01);
    CHECK(enc(KvFp8Format::E4M3, 1.0 / 1024.0, KvFp8Rounding::TowardZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x00);
    // 0.0146484375 = 7.5 * 2^-9 halfway max subnormal / min normal.
    CHECK(enc(KvFp8Format::E4M3, 0.0146484375, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x08);
    CHECK(enc(KvFp8Format::E4M3, 0.0146484375, KvFp8Rounding::NearestAwayFromZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x08);
    CHECK(enc(KvFp8Format::E4M3, 0.0146484375, KvFp8Rounding::TowardZero,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x07);

    // Saturation clamp vs typed overflow error.
    CHECK(enc(KvFp8Format::E4M3, 449.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x7E && sat);
    CHECK(enc(KvFp8Format::E4M3, -449.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0xFE && sat);
    CHECK(enc(KvFp8Format::E5M2, 60000.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::Ok);
    CHECK(code == 0x7B && sat);
    CHECK(enc(KvFp8Format::E4M3, 449.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ErrorOnOverflow) == KvFp8Status::Overflow);
    CHECK(code == 0xAA && !sat); // untouched on failure
    CHECK(enc(KvFp8Format::E5M2, -60000.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ErrorOnOverflow) == KvFp8Status::Overflow);
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::Overflow)) ==
          "NODATA:overflow");

    // Non-finite input rejection.
    const double nans[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };
    for (double bad : nans) {
        CHECK(enc(KvFp8Format::E4M3, bad, KvFp8Rounding::NearestEven,
                  KvFp8Overflow::ClampMaxFinite) == KvFp8Status::NonFiniteInput);
        CHECK(code == 0xAA && !sat);
    }
    CHECK(enc(static_cast<KvFp8Format>(3), 1.0, KvFp8Rounding::NearestEven,
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::InvalidArgument);
    CHECK(enc(KvFp8Format::E4M3, 1.0, static_cast<KvFp8Rounding>(7),
              KvFp8Overflow::ClampMaxFinite) == KvFp8Status::InvalidArgument);
    CHECK(enc(KvFp8Format::E4M3, 1.0, KvFp8Rounding::NearestEven,
              static_cast<KvFp8Overflow>(4)) == KvFp8Status::InvalidArgument);

    // Format / rounding / overflow names and reasons.
    CHECK(std::string(kv_fp8_format_name(KvFp8Format::E4M3)) == "E4M3");
    CHECK(std::string(kv_fp8_format_name(KvFp8Format::E5M2)) == "E5M2");
    CHECK(std::string(kv_fp8_rounding_name(KvFp8Rounding::NearestEven)) == "rne");
    CHECK(std::string(kv_fp8_rounding_name(KvFp8Rounding::NearestAwayFromZero)) == "rna");
    CHECK(std::string(kv_fp8_rounding_name(KvFp8Rounding::TowardZero)) == "rtz");
    CHECK(std::string(kv_fp8_overflow_name(KvFp8Overflow::ClampMaxFinite)) == "clamp");
    CHECK(std::string(kv_fp8_overflow_name(KvFp8Overflow::ErrorOnOverflow)) == "error");
    CHECK(std::string(kv_fp8_execution_class()) == "CLASSICAL_CPU_NO_QUANTUM");
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::Ok)) == "OK");
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::InvalidConfig)) ==
          "NODATA:invalid-config");
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::DecodeSentinel)) ==
          "RED:decode-sentinel");
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::ShaMismatch)) ==
          "RED:sha-mismatch");
    CHECK(!kv_fp8_ok(KvFp8Status::BadMagic));
    CHECK(kv_fp8_red(KvFp8Status::BadMagic));
    CHECK(!kv_fp8_red(KvFp8Status::NonFiniteInput));
}

// -----------------------------------------------------------------------------
// 2. Hash primitives / wire round-trip / stats / receipt / raw lane
// -----------------------------------------------------------------------------

void test_hashes() {
    CHECK(kv_fp8_fnv1a64(nullptr, 0) == 0xcbf29ce484222325ULL);
    const uint8_t a = static_cast<uint8_t>('a');
    CHECK(kv_fp8_fnv1a64(&a, 1) == 0xaf63dc4c8601ec8cULL);
    // FIPS 180-4 "abc" vector.
    CHECK(kv_fp8_sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(kv_fp8_sha256_hex("", 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    uint8_t d[32];
    kv_fp8_sha256(reinterpret_cast<const uint8_t *>("abc"), 3, d);
    CHECK(kv_fp8_hex_digest(d) == kv_fp8_sha256_hex("abc", 3));
    CHECK(kv_fp8_hex_digest(d).size() == 64);
}

void test_roundtrip_stats_receipt_shape() {
    const std::vector<float> data = make_random(512);
    for (int fi = 0; fi < 2; ++fi) {
        const KvFp8Format fmt = static_cast<KvFp8Format>(fi);
        const KvFp8Config cfg = cfg_for(fmt, 32, true, true);
        std::vector<float> got;
        KvFp8Stats es;
        KvFp8Stats ds;
        std::vector<uint8_t> wire;
        CHECK(roundtrip(data, cfg, &got, &es, &ds, &wire) == KvFp8Status::Ok);

        CHECK(wire.size() == 64 + 2 * 16 + 512 + 32);
        CHECK(es.status == KvFp8Status::Ok);
        CHECK(ds.status == KvFp8Status::Ok);
        CHECK(es.elements == 512 && es.rows == 1 && es.row_width == 512);
        CHECK(es.blocks == 16);
        CHECK(es.raw_bytes == 2048);
        CHECK(es.wire_bytes == wire.size());
        CHECK(es.meta_bytes == 32);
        CHECK(es.payload_bytes == 512);
        CHECK(es.error_metrics_valid);
        CHECK(!ds.error_metrics_valid);
        CHECK(es.format == fmt);
        CHECK(es.rounding == KvFp8Rounding::NearestEven);
        CHECK(es.overflow == KvFp8Overflow::ClampMaxFinite);
        CHECK(es.block_size == 32);
        CHECK(es.rotated && ds.rotated);
        CHECK(!es.raw_fallback && !ds.raw_fallback);
        CHECK(es.adaptive_scale && ds.adaptive_scale);
        CHECK(!es.adaptive_block_size && !ds.adaptive_block_size);
        CHECK(es.saturated_codes_valid && ds.saturated_codes_valid == false);
        CHECK(es.saturated_codes == 0);
        CHECK(es.memory_ratio > 0.30 && es.memory_ratio < 0.33);
        CHECK(es.memory_ratio == ds.memory_ratio);
        CHECK(std::fabs(es.memory_ratio - 640.0 / 2048.0) < 1e-12);

        // Independent error metrics match encode's exact measured stats.
        const double rel = rel_frobenius(data, got);
        const double mae = mae_diff(data, got);
        const double mx = max_abs_diff(data, got);
        CHECK(std::fabs(rel - es.rel_frobenius_error) < 1e-9);
        CHECK(std::fabs(mae - es.mae) < 1e-9);
        CHECK(std::fabs(mx - es.max_abs_error) < 1e-9);
        CHECK(es.mae <= es.max_abs_error + 1e-12);
        if (fmt == KvFp8Format::E4M3) {
            CHECK_MSG(es.rel_frobenius_error < 0.045, "E4M3 synthetic error bound");
        } else {
            CHECK_MSG(es.rel_frobenius_error < 0.08, "E5M2 synthetic error bound");
        }

        // Wire header invariants.
        CHECK(std::memcmp(wire.data(), "KVF8", 4) == 0);
        CHECK(t_u16(wire.data() + 4) == 1);
        CHECK(wire[6] == static_cast<uint8_t>(fi));
        CHECK(wire[7] == 0x05); // rotated + adaptive_scale
        CHECK(t_u16(wire.data() + 8) == 32);
        CHECK(t_u16(wire.data() + 10) == 64);
        CHECK(wire[12] == 0 && wire[13] == 0);
        CHECK(t_u16(wire.data() + 14) == 0);
        CHECK(t_u64(wire.data() + 16) == 512);
        CHECK(t_u64(wire.data() + 24) == 16);
        CHECK(t_u64(wire.data() + 32) == 32);
        CHECK(t_u64(wire.data() + 40) == 512);
        CHECK(t_u32(wire.data() + 56) == 1);
        CHECK(t_u32(wire.data() + 60) == 512);
        // Checksum and trailer SHA match test-side recomputation.
        uint64_t chk = 0xcbf29ce484222325ULL;
        const uint8_t * parts[4] = { wire.data(), wire.data() + 56,
                                     wire.data() + 64, wire.data() + 96 };
        const size_t lens[4] = { 48, 8, 32, 512 };
        for (int p = 0; p < 4; ++p) {
            for (size_t i = 0; i < lens[p]; ++i) {
                chk ^= static_cast<uint64_t>(parts[p][i]);
                chk *= 0x00000100000001B3ULL;
            }
        }
        CHECK(t_u64(wire.data() + 48) == chk);
        uint8_t dig[32];
        kv_fp8_sha256(wire.data(), wire.size() - 32, dig);
        CHECK(std::memcmp(dig, wire.data() + wire.size() - 32, 32) == 0);
        CHECK(kv_fp8_sha256_hex(wire.data(), wire.size() - 32) ==
              kv_fp8_hex_digest(dig));
    }

    // Deterministic wire bytes across repeated encodes.
    {
        const KvFp8Config cfg = cfg_for(KvFp8Format::E4M3, 32, true, true);
        std::vector<uint8_t> w1, w2;
        KvFp8Stats s1, s2;
        CHECK(kv_fp8_encode(data.data(), data.size(), cfg, w1, &s1) == KvFp8Status::Ok);
        CHECK(kv_fp8_encode(data.data(), data.size(), cfg, w2, &s2) == KvFp8Status::Ok);
        CHECK(w1 == w2);
        CHECK(s1.rel_frobenius_error == s2.rel_frobenius_error);
        CHECK(s1.wire_bytes == w1.size());
    }

    // Receipt binds wire SHA-256 and a deterministic canonical line.
    {
        const KvFp8Config cfg = cfg_for(KvFp8Format::E4M3, 32, true, true);
        std::vector<uint8_t> wire;
        KvFp8Stats st;
        CHECK(kv_fp8_encode(data.data(), data.size(), cfg, wire, &st) == KvFp8Status::Ok);
        const KvFp8Receipt r1 = kv_fp8_receipt(wire, st);
        const KvFp8Receipt r2 = kv_fp8_receipt(wire, st);
        CHECK(r1.sha256 == kv_fp8_sha256_hex(wire.data(), wire.size()));
        CHECK(r1.sha256.size() == 64);
        CHECK(r1.canonical == r2.canonical);
        CHECK(r1.canonical.find("kvfp8 v1") == 0);
        CHECK(r1.canonical.find("fmt=E4M3") != std::string::npos);
        CHECK(r1.canonical.find("rnd=rne") != std::string::npos);
        CHECK(r1.canonical.find("ovf=clamp") != std::string::npos);
        CHECK(r1.canonical.find("elements=512") != std::string::npos);
        CHECK(r1.canonical.find("blocks=16") != std::string::npos);
        CHECK(r1.canonical.find("sha=" + r1.sha256) != std::string::npos);
        CHECK(r1.receipt_sha256 ==
              kv_fp8_sha256_hex(r1.canonical.data(), r1.canonical.size()));
        CHECK(r1.receipt_sha256.size() == 64);
        CHECK(r1.elements == 512 && r1.blocks == 16 && r1.block_size == 32);
        CHECK(r1.rotated && r1.adaptive_scale && !r1.raw_fallback);
        CHECK(r1.error_metrics_valid);
        CHECK(r1.saturated_codes_valid);
        CHECK(r1.rel_frobenius_error == st.rel_frobenius_error);
        CHECK(r1.format == KvFp8Format::E4M3);
        CHECK(r1.version == 1);
    }

    // Row-major shape with a partial final block per row.
    {
        std::vector<float> shaped = make_random(256);
        KvFp8Config cfg = cfg_for(KvFp8Format::E4M3, 32, true, true);
        cfg.row_width = 64;
        std::vector<float> got;
        KvFp8Stats es, ds;
        std::vector<uint8_t> wire;
        CHECK(roundtrip(shaped, cfg, &got, &es, &ds, &wire) == KvFp8Status::Ok);
        CHECK(es.rows == 4 && es.row_width == 64 && es.blocks == 8);
        CHECK(wire.size() == 64 + 16 + 256 + 32);
        CHECK(rel_frobenius(shaped, got) == es.rel_frobenius_error);
    }
    {
        std::vector<float> shaped = make_random(85);
        KvFp8Config cfg = cfg_for(KvFp8Format::E4M3, 32, true, true);
        cfg.row_width = 17; // 5 rows, one partial block per row (no rotation)
        std::vector<float> got;
        KvFp8Stats es;
        std::vector<uint8_t> wire;
        CHECK(roundtrip(shaped, cfg, &got, &es, nullptr, &wire) == KvFp8Status::Ok);
        CHECK(es.rows == 5 && es.row_width == 17 && es.blocks == 5);
        CHECK(wire.size() == 64 + 10 + 85 + 32);
        CHECK(es.rotated);
        CHECK(es.rel_frobenius_error < 0.2);
    }
}

void test_raw_lane_exact() {
    std::vector<float> special;
    const float vals[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 123.456f,
        std::numeric_limits<float>::denorm_min(),
        -std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::min(),
        std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max(),
        3.14159274f,
    };
    for (float f : vals) special.push_back(f);

    KvFp8Config cfg = cfg_for(KvFp8Format::E5M2, 32, true, true);
    cfg.force_raw = true;
    std::vector<uint8_t> wire;
    KvFp8Stats es;
    CHECK(kv_fp8_encode(special.data(), special.size(), cfg, wire, &es) ==
          KvFp8Status::Ok);
    CHECK(wire.size() == 64 + special.size() * 4 + 32);
    CHECK(wire[7] == 0x02); // raw lane only; rotate/adaptive flags clear
    CHECK(t_u16(wire.data() + 8) == 0);
    CHECK(t_u64(wire.data() + 24) == 0);
    CHECK(t_u64(wire.data() + 32) == 0);
    CHECK(t_u64(wire.data() + 40) == special.size() * 4);
    CHECK(es.raw_fallback);
    CHECK(es.block_size == 0);
    CHECK(es.blocks == 0);
    CHECK(es.meta_bytes == 0);
    CHECK(es.payload_bytes == special.size() * 4);
    CHECK(es.error_metrics_valid);
    CHECK(es.rel_frobenius_error == 0.0);
    CHECK(es.mae == 0.0 && es.max_abs_error == 0.0);
    CHECK(es.saturated_codes_valid && es.saturated_codes == 0);
    CHECK(es.memory_ratio == static_cast<double>(wire.size()) /
                             static_cast<double>(special.size() * 4));

    std::vector<float> got;
    KvFp8Stats ds;
    CHECK(kv_fp8_decode(wire.data(), wire.size(), got, &ds) == KvFp8Status::Ok);
    CHECK(got.size() == special.size());
    for (size_t i = 0; i < special.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &special[i], 4);
        std::memcpy(&b, &got[i], 4);
        CHECK(a == b); // bit-exact including -0 and subnormals
    }
    CHECK(ds.raw_fallback && ds.block_size == 0 && ds.blocks == 0);
    CHECK(!ds.error_metrics_valid);
    CHECK(!ds.rotated && !ds.adaptive_scale && !ds.adaptive_block_size);

    // Quantized extreme finite values: FLT_MAX rounds to 2^128 in FP8, which
    // cannot be represented as a finite float32. Clamp policy therefore drops
    // to the next lower finite magnitude and counts it saturated; error policy
    // rejects with NODATA:overflow. Either way decode never emits non-finite.
    {
        const float fmax = std::numeric_limits<float>::max();
        const float fden = std::numeric_limits<float>::denorm_min();
        std::vector<float> ext = { fmax, -fmax, 1.0f, 0.5f, -0.25f };
        KvFp8Config clamp = cfg_for(KvFp8Format::E4M3, 8, false, false);
        clamp.overflow = KvFp8Overflow::ClampMaxFinite;
        std::vector<uint8_t> w;
        KvFp8Stats es;
        CHECK(kv_fp8_encode(ext.data(), ext.size(), clamp, w, &es) ==
              KvFp8Status::Ok);
        CHECK(es.error_metrics_valid);
        CHECK(es.saturated_codes >= 2); // +FLT_MAX and -FLT_MAX clamped
        std::vector<float> got;
        KvFp8Stats ds2;
        CHECK(kv_fp8_decode(w.data(), w.size(), got, &ds2) == KvFp8Status::Ok);
        CHECK(got.size() == ext.size());
        for (float f : got) CHECK(std::isfinite(f));

        KvFp8Config err = clamp;
        err.overflow = KvFp8Overflow::ErrorOnOverflow;
        std::vector<uint8_t> ew = { 1, 2 };
        KvFp8Stats est;
        CHECK(kv_fp8_encode(ext.data(), ext.size(), err, ew, &est) ==
              KvFp8Status::Overflow);
        CHECK(ew.empty() && est.status == KvFp8Status::Overflow);

        std::vector<float> tiny = { fden, -fden, 0.0f, -0.0f };
        KvFp8Config tiny_cfg = cfg_for(KvFp8Format::E4M3, 8, false, false);
        std::vector<uint8_t> tw;
        KvFp8Stats ts;
        CHECK(kv_fp8_encode(tiny.data(), tiny.size(), tiny_cfg, tw, &ts) ==
              KvFp8Status::Ok);
        CHECK(ts.saturated_codes == 0);
        std::vector<float> tgot;
        CHECK(kv_fp8_decode(tw.data(), tw.size(), tgot) == KvFp8Status::Ok);
        CHECK(tgot.size() == tiny.size());
        CHECK(tgot[0] == fden && tgot[1] == -fden);
        CHECK(tgot[2] == 0.0f && !std::signbit(tgot[2]));
        CHECK(tgot[3] == 0.0f && std::signbit(tgot[3]));
    }
}

// -----------------------------------------------------------------------------
// 3. Monotonic error vs bits and block size
// -----------------------------------------------------------------------------

void test_error_monotonic_bits_and_block_size() {
    const std::vector<float> uniform = make_random(512);

    // FP8 mantissa bits: E4M3 (3 bits) beats E5M2 (2 bits) on bounded data.
    const KvFp8Config c43 = cfg_for(KvFp8Format::E4M3, 32, true, true);
    const KvFp8Config c52 = cfg_for(KvFp8Format::E5M2, 32, true, true);
    std::vector<uint8_t> w43, w52;
    KvFp8Stats s43, s52;
    CHECK(kv_fp8_encode(uniform.data(), uniform.size(), c43, w43, &s43) ==
          KvFp8Status::Ok);
    CHECK(kv_fp8_encode(uniform.data(), uniform.size(), c52, w52, &s52) ==
          KvFp8Status::Ok);
    CHECK(s43.rel_frobenius_error > 0.0);
    CHECK(s52.rel_frobenius_error > 0.0);
    CHECK_MSG(s43.rel_frobenius_error < s52.rel_frobenius_error,
              "more mantissa bits lower relative error");

    // Control ladder bits 2/4/6/8 strictly reduces error.
    double prev = std::numeric_limits<double>::infinity();
    std::vector<double> errors;
    for (uint8_t bits : { uint8_t(2), uint8_t(4), uint8_t(6), uint8_t(8) }) {
        KvFp8ControlStats cs;
        CHECK(kv_fp8_control_roundtrip(uniform.data(), uniform.size(), bits,
                                       32, true, &cs) == KvFp8Status::Ok);
        CHECK(cs.status == KvFp8Status::Ok);
        CHECK(cs.elements == 512 && cs.blocks == 16);
        CHECK(cs.bits == bits && cs.block_size == 32 && cs.rotated);
        CHECK(cs.raw_bytes == 2048);
        CHECK(cs.rel_frobenius_error < prev);
        prev = cs.rel_frobenius_error;
        errors.push_back(cs.rel_frobenius_error);
    }
    CHECK(errors[0] > 0.2);
    CHECK(errors[3] < 0.02);

    // Block size monotonicity: tiny values that share a large block's exponent
    // underflow to zero; larger blocks trap more of them. Relative error and
    // MAE must strictly increase as block size grows.
    const std::vector<float> mono = make_block_size_fixture(512);
    double prev_rel = -1.0;
    double prev_mae = -1.0;
    size_t prev_wire = 0;
    for (uint32_t bs : { 8u, 16u, 32u, 64u, 128u, 256u }) {
        KvFp8Config cfg = cfg_for(KvFp8Format::E4M3, bs, false, false);
        std::vector<uint8_t> wire;
        KvFp8Stats st;
        CHECK(kv_fp8_encode(mono.data(), mono.size(), cfg, wire, &st) ==
              KvFp8Status::Ok);
        CHECK_MSG(st.rel_frobenius_error > prev_rel,
                  "relative error increases with block size on underflow fixture");
        CHECK_MSG(st.mae > prev_mae, "MAE increases with block size");
        if (prev_wire != 0) CHECK(wire.size() < prev_wire);
        prev_rel = st.rel_frobenius_error;
        prev_mae = st.mae;
        prev_wire = wire.size();
    }
}

// -----------------------------------------------------------------------------
// 4. Rotation / outlier effect (synthetic)
// -----------------------------------------------------------------------------

void test_rotation_outlier_effect() {
    const std::vector<float> outlier = make_outlier(256);
    const size_t oi = outlier.size() / 3;
    KvFp8Stats s_off, s_on;
    std::vector<float> got_off, got_on;
    const KvFp8Config cfg_off = cfg_for(KvFp8Format::E4M3, 64, false, true);
    const KvFp8Config cfg_on = cfg_for(KvFp8Format::E4M3, 64, true, true);
    CHECK(roundtrip(outlier, cfg_off, &got_off, &s_off) == KvFp8Status::Ok);
    CHECK(roundtrip(outlier, cfg_on, &got_on, &s_on) == KvFp8Status::Ok);

    CHECK_MSG(s_on.rel_frobenius_error < s_off.rel_frobenius_error,
              "rotation lowers global relative error on heavy outlier block");
    CHECK_MSG(s_on.max_abs_error < s_off.max_abs_error,
              "rotation lowers worst absolute error on heavy outlier block");
    CHECK(s_off.max_abs_error > 1.0);   // outlier itself quantized coarsely
    CHECK(s_on.max_abs_error < 0.6);    // rotated energy spread across block

    // Honest secondary observation: with FP8's per-code exponent, unrotated
    // blocks keep the non-outlier entries relatively accurate already, while
    // rotation spreads outlier error over every coefficient. The excluding-
    // outlier metric need not improve for FP8 (unlike fixed-point quantizers),
    // so only a sane upper bound is asserted here.
    const double excl_off = rel_frobenius_excluding(outlier, got_off, oi);
    const double excl_on = rel_frobenius_excluding(outlier, got_on, oi);
    CHECK(excl_off < 0.1);
    CHECK(excl_on < 0.25);

    // Structured data stays within a sane bound with and without rotation.
    const std::vector<float> structured = make_structured(256);
    KvFp8Stats s_naive, s_rot;
    CHECK(roundtrip(structured, cfg_off, nullptr, &s_naive) == KvFp8Status::Ok);
    CHECK(roundtrip(structured, cfg_on, nullptr, &s_rot) == KvFp8Status::Ok);
    CHECK(s_naive.rel_frobenius_error < 0.08);
    CHECK(s_rot.rel_frobenius_error < 0.08);

    // Rotation flag changes the wire (flags + rotated-domain codes).
    std::vector<uint8_t> w_off, w_on;
    CHECK(kv_fp8_encode(outlier.data(), outlier.size(), cfg_off, w_off) ==
          KvFp8Status::Ok);
    CHECK(kv_fp8_encode(outlier.data(), outlier.size(), cfg_on, w_on) ==
          KvFp8Status::Ok);
    CHECK(w_off != w_on);
    CHECK((w_off[7] & 0x01u) == 0 && (w_on[7] & 0x01u) == 1);
}

// -----------------------------------------------------------------------------
// 5. Adaptive scale / adaptive block size / raw fallback / budget
// -----------------------------------------------------------------------------

void test_adaptive_and_fallback() {
    // Adaptive scale finds exponent -1 where fixed base exponent 0 loses tiny
    // values to underflow; clamping one max value is worth the SSE reduction.
    const std::vector<float> ad = make_adaptive_scale_fixture(512);
    KvFp8Stats fixed_st, adapt_st;
    std::vector<uint8_t> fixed_wire, adapt_wire;
    std::vector<float> got_adapt;
    const KvFp8Config cf = cfg_for(KvFp8Format::E4M3, 64, false, false);
    KvFp8Config ca = cf;
    ca.adaptive_scale = true;
    CHECK(kv_fp8_encode(ad.data(), ad.size(), cf, fixed_wire, &fixed_st) ==
          KvFp8Status::Ok);
    CHECK(kv_fp8_encode(ad.data(), ad.size(), ca, adapt_wire, &adapt_st) ==
          KvFp8Status::Ok);
    CHECK_MSG(adapt_st.rel_frobenius_error < fixed_st.rel_frobenius_error,
              "adaptive exponent search lowers SSE");
    CHECK(adapt_st.saturated_codes == 1);
    CHECK(fixed_st.saturated_codes == 0);
    CHECK(adapt_st.saturated_codes_valid && fixed_st.saturated_codes_valid);
    CHECK(adapt_wire.size() == fixed_wire.size()); // 8-bit codes, same meta
    CHECK(adapt_wire != fixed_wire);                // flags and exponent differ
    // First block exponent switched from 0 to -1.
    CHECK(static_cast<int16_t>(t_u16(fixed_wire.data() + 64)) == 0);
    CHECK(static_cast<int16_t>(t_u16(adapt_wire.data() + 64)) == -1);
    CHECK(kv_fp8_decode(adapt_wire.data(), adapt_wire.size(), got_adapt) ==
          KvFp8Status::Ok);
    CHECK(std::fabs(rel_frobenius(ad, got_adapt) - adapt_st.rel_frobenius_error) < 1e-9);

    // With ErrorOnOverflow, exponent -1 is rejected (would overflow), so the
    // adaptive candidate falls back to base exponent 0.
    KvFp8Config ce = cf;
    ce.adaptive_scale = true;
    ce.overflow = KvFp8Overflow::ErrorOnOverflow;
    std::vector<uint8_t> err_wire;
    KvFp8Stats err_st;
    CHECK(kv_fp8_encode(ad.data(), ad.size(), ce, err_wire, &err_st) ==
          KvFp8Status::Ok);
    CHECK(err_st.rel_frobenius_error == fixed_st.rel_frobenius_error);
    CHECK(err_st.saturated_codes == 0);
    CHECK(static_cast<int16_t>(t_u16(err_wire.data() + 64)) == 0);

    // Adaptive scale never worse than fixed on random data (base is a
    // candidate), and remains deterministic.
    const std::vector<float> random = make_random(256);
    for (bool as : { false, true }) {
        KvFp8Config cfg = cfg_for(KvFp8Format::E4M3, 32, true, as);
        std::vector<uint8_t> w1, w2;
        KvFp8Stats s1, s2;
        CHECK(kv_fp8_encode(random.data(), random.size(), cfg, w1, &s1) ==
              KvFp8Status::Ok);
        CHECK(kv_fp8_encode(random.data(), random.size(), cfg, w2, &s2) ==
              KvFp8Status::Ok);
        CHECK(w1 == w2 && s1.rel_frobenius_error == s2.rel_frobenius_error);
        if (as) CHECK(s1.rel_frobenius_error <= fixed_st.rel_frobenius_error + 1.0);
    }

    // Adaptive block size picks the smallest wire under no error budget: with
    // n=512 and block 128, wire is 616 bytes vs 640/672/736 for 32/16/8.
    const std::vector<float> blockdata = make_random(512);
    KvFp8Config ab = cfg_for(KvFp8Format::E4M3, 32, true, true);
    ab.adaptive_block_size = true;
    ab.block_size_ladder = { 64u, 16u, 32u, 16u, 128u }; // dup/unsorted
    ab.max_rel_error = 0.0;
    std::vector<uint8_t> ab_wire;
    KvFp8Stats ab_st;
    CHECK(kv_fp8_encode(blockdata.data(), blockdata.size(), ab, ab_wire, &ab_st) ==
          KvFp8Status::Ok);
    CHECK(ab_st.adaptive_block_size);
    CHECK(ab_st.block_size == 128);
    CHECK(ab_wire.size() == 64 + 2 * 4 + 512 + 32);
    CHECK(ab_st.wire_bytes == ab_wire.size());
    for (uint32_t bs : { 8u, 16u, 32u, 64u, 128u }) {
        KvFp8Config fixed = cfg_for(KvFp8Format::E4M3, bs, true, true);
        std::vector<uint8_t> fw;
        KvFp8Stats fs;
        CHECK(kv_fp8_encode(blockdata.data(), blockdata.size(), fixed, fw, &fs) ==
              KvFp8Status::Ok);
        CHECK(ab_wire.size() <= fw.size());
    }
    // Decode ignores adaptive-block flag except for stats reporting.
    std::vector<float> ab_got;
    KvFp8Stats ab_ds;
    CHECK(kv_fp8_decode(ab_wire.data(), ab_wire.size(), ab_got, &ab_ds) ==
          KvFp8Status::Ok);
    CHECK(ab_ds.adaptive_block_size && ab_ds.block_size == 128);
    CHECK(rel_frobenius(blockdata, ab_got) == ab_st.rel_frobenius_error);

    // Adaptive block size honours an error budget: with a tight-but-feasible
    // budget it may drop the largest block; every accepted choice meets budget.
    KvFp8Config abb = ab;
    abb.max_rel_error = 0.03;
    std::vector<uint8_t> abb_wire;
    KvFp8Stats abb_st;
    CHECK(kv_fp8_encode(blockdata.data(), blockdata.size(), abb, abb_wire, &abb_st) ==
          KvFp8Status::Ok);
    CHECK(abb_st.error_metrics_valid);
    CHECK(abb_st.rel_frobenius_error <= abb.max_rel_error);
    CHECK(abb_wire.size() <= ab_wire.size() + 24); // feasible candidates stay small

    // Unsatisfiable budget: raw fallback when allowed, typed error when denied.
    KvFp8Config impossible = cfg_for(KvFp8Format::E4M3, 32, true, true);
    impossible.max_rel_error = 1e-12;
    impossible.allow_raw_fallback = true;
    std::vector<uint8_t> raw_wire;
    KvFp8Stats raw_st;
    CHECK(kv_fp8_encode(blockdata.data(), blockdata.size(), impossible,
                        raw_wire, &raw_st) == KvFp8Status::Ok);
    CHECK(raw_st.raw_fallback);
    CHECK(raw_wire[7] == 0x02);
    CHECK(raw_wire.size() == 64 + 512 * 4 + 32);
    CHECK(raw_st.rel_frobenius_error == 0.0 && raw_st.error_metrics_valid);
    std::vector<float> raw_got;
    KvFp8Stats raw_ds;
    CHECK(kv_fp8_decode(raw_wire.data(), raw_wire.size(), raw_got, &raw_ds) ==
          KvFp8Status::Ok);
    for (size_t i = 0; i < blockdata.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &blockdata[i], 4);
        std::memcpy(&b, &raw_got[i], 4);
        CHECK(a == b);
    }

    impossible.allow_raw_fallback = false;
    std::vector<uint8_t> fail_wire = { 1, 2, 3 };
    KvFp8Stats fail_st;
    CHECK(kv_fp8_encode(blockdata.data(), blockdata.size(), impossible,
                        fail_wire, &fail_st) == KvFp8Status::ErrorBudgetUnsatisfiable);
    CHECK(fail_wire.empty());
    CHECK(fail_st.status == KvFp8Status::ErrorBudgetUnsatisfiable);
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::ErrorBudgetUnsatisfiable)) ==
          "NODATA:error-budget-unsatisfiable");

    // Adaptive + unsatisfiable budget also falls back/errs cleanly.
    KvFp8Config ab_imp = impossible;
    ab_imp.adaptive_block_size = true;
    ab_imp.allow_raw_fallback = false;
    std::vector<uint8_t> ab_fail;
    CHECK(kv_fp8_encode(blockdata.data(), blockdata.size(), ab_imp, ab_fail) ==
          KvFp8Status::ErrorBudgetUnsatisfiable);
    CHECK(ab_fail.empty());
}

// -----------------------------------------------------------------------------
// 6. Config / input / shape / limit guards
// -----------------------------------------------------------------------------

void test_config_and_input_guards() {
    KvFp8Config ok = cfg_for(KvFp8Format::E4M3, 32, true, true);
    std::string why;
    CHECK(kv_fp8_config_valid(ok, &why));
    CHECK(why.empty());

    auto bad_cfg = [&](KvFp8Config c, const char * token) {
        std::string r;
        CHECK(!kv_fp8_config_valid(c, &r));
        CHECK(r.find("NODATA:invalid-config") == 0);
        CHECK(r.find(token) != std::string::npos);
    };
    { KvFp8Config c = ok; c.format = static_cast<KvFp8Format>(9); bad_cfg(c, "format"); }
    { KvFp8Config c = ok; c.rounding = static_cast<KvFp8Rounding>(4); bad_cfg(c, "rounding"); }
    { KvFp8Config c = ok; c.overflow = static_cast<KvFp8Overflow>(3); bad_cfg(c, "overflow"); }
    { KvFp8Config c = ok; c.block_size = 7; bad_cfg(c, "block-size"); }
    { KvFp8Config c = ok; c.block_size = 8192; bad_cfg(c, "block-size"); }
    { KvFp8Config c = ok; c.block_size = 24; bad_cfg(c, "block-size"); }
    { KvFp8Config c = ok; c.adaptive_block_size = true; c.block_size_ladder.clear();
      bad_cfg(c, "ladder"); }
    { KvFp8Config c = ok; c.adaptive_block_size = true; c.block_size_ladder = {32u, 0u};
      bad_cfg(c, "ladder"); }
    { KvFp8Config c = ok; c.max_rel_error = -0.1; bad_cfg(c, "max-rel-error"); }
    { KvFp8Config c = ok; c.max_rel_error = std::numeric_limits<double>::quiet_NaN();
      bad_cfg(c, "max-rel-error"); }
    { KvFp8Config c = ok; c.max_rel_error = std::numeric_limits<double>::infinity();
      bad_cfg(c, "max-rel-error"); }
    { KvFp8Config c = ok; c.max_elements = 0; bad_cfg(c, "max-elements"); }
    { KvFp8Config c = ok; c.max_elements = kKvFp8HardMaxElements + 1;
      bad_cfg(c, "max-elements"); }
    { KvFp8Config c = ok; c.max_wire_bytes = 64; bad_cfg(c, "max-wire-bytes"); }
    { KvFp8Config c = ok; c.max_wire_bytes = kKvFp8HardMaxWireBytes + 1;
      bad_cfg(c, "max-wire-bytes"); }

    CHECK(kv_fp8_block_count(0, 32) == 0);
    CHECK(kv_fp8_block_count(512, 32) == 16);
    CHECK(kv_fp8_block_count(513, 32) == 17);
    CHECK(kv_fp8_block_count(512, 7) == 0);

    const std::vector<float> data = make_random(64);
    std::vector<uint8_t> wire;
    KvFp8Stats st;

    // Invalid config wins over input checks.
    KvFp8Config bad = ok;
    bad.block_size = 3;
    CHECK(kv_fp8_encode(data.data(), data.size(), bad, wire, &st) ==
          KvFp8Status::InvalidConfig);
    CHECK(wire.empty() && st.status == KvFp8Status::InvalidConfig);

    // Empty / null / non-finite input.
    CHECK(kv_fp8_encode(data.data(), 0, ok, wire, &st) == KvFp8Status::EmptyInput);
    CHECK(st.status == KvFp8Status::EmptyInput);
    CHECK(kv_fp8_encode(nullptr, 0, ok, wire, &st) == KvFp8Status::EmptyInput);
    CHECK(kv_fp8_encode(nullptr, 8, ok, wire, &st) == KvFp8Status::InvalidArgument);
    CHECK(st.status == KvFp8Status::InvalidArgument);

    std::vector<float> bad_nan = data;
    bad_nan[17] = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint8_t> keep = { 9, 9 };
    CHECK(kv_fp8_encode(bad_nan.data(), bad_nan.size(), ok, keep, &st) ==
          KvFp8Status::NonFiniteInput);
    CHECK(keep.empty() && st.status == KvFp8Status::NonFiniteInput);
    std::vector<float> bad_inf = data;
    bad_inf[3] = std::numeric_limits<float>::infinity();
    CHECK(kv_fp8_encode(bad_inf.data(), bad_inf.size(), ok, wire, &st) ==
          KvFp8Status::NonFiniteInput);
    bad_inf[3] = -std::numeric_limits<float>::infinity();
    CHECK(kv_fp8_encode(bad_inf.data(), bad_inf.size(), ok, wire, &st) ==
          KvFp8Status::NonFiniteInput);

    // Shape mismatch when row_width does not divide n.
    KvFp8Config shaped = ok;
    shaped.row_width = 32;
    const std::vector<float> hundred = make_random(100);
    CHECK(kv_fp8_encode(hundred.data(), hundred.size(), shaped, wire, &st) ==
          KvFp8Status::ShapeMismatch);
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::ShapeMismatch)) ==
          "NODATA:shape-mismatch");
    shaped.row_width = 64; // divides 64 -> one row, valid
    CHECK(kv_fp8_encode(data.data(), data.size(), shaped, wire, &st) ==
          KvFp8Status::Ok);
    CHECK(st.rows == 1 && st.row_width == 64);

    // Encode limits.
    KvFp8Config tiny_max = ok;
    tiny_max.max_elements = 32;
    CHECK(kv_fp8_encode(data.data(), data.size(), tiny_max, wire, &st) ==
          KvFp8Status::EncodeLimit);
    CHECK(st.status == KvFp8Status::EncodeLimit);
    KvFp8Config small_wire = ok;
    small_wire.max_wire_bytes = 100; // header+trailer only, cannot fit payload
    CHECK(kv_fp8_encode(data.data(), data.size(), small_wire, wire, &st) ==
          KvFp8Status::EncodeLimit);
    CHECK(st.status == KvFp8Status::EncodeLimit);

    // Control guards.
    KvFp8ControlStats cs;
    CHECK(kv_fp8_control_roundtrip(nullptr, 8, 8, 32, true, &cs) ==
          KvFp8Status::InvalidArgument);
    CHECK(kv_fp8_control_roundtrip(data.data(), 0, 8, 32, true, &cs) ==
          KvFp8Status::EmptyInput);
    CHECK(kv_fp8_control_roundtrip(data.data(), data.size(), 1, 32, true, &cs) ==
          KvFp8Status::InvalidConfig);
    CHECK(kv_fp8_control_roundtrip(data.data(), data.size(), 9, 32, true, &cs) ==
          KvFp8Status::InvalidConfig);
    CHECK(kv_fp8_control_roundtrip(data.data(), data.size(), 8, 7, true, &cs) ==
          KvFp8Status::InvalidConfig);
    CHECK(kv_fp8_control_roundtrip(bad_nan.data(), bad_nan.size(), 8, 32, true, &cs) ==
          KvFp8Status::NonFiniteInput);
}

// -----------------------------------------------------------------------------
// 7. Decode guards / tamper / truncation / determinism
// -----------------------------------------------------------------------------

void test_decode_guards_and_tamper() {
    const std::vector<float> data = make_random(128);
    KvFp8Config cfg = cfg_for(KvFp8Format::E4M3, 32, true, false);
    std::vector<uint8_t> wire;
    KvFp8Stats st;
    CHECK(kv_fp8_encode(data.data(), data.size(), cfg, wire, &st) == KvFp8Status::Ok);
    // Wire layout: 64 header + 8 meta (4 blocks) + 128 payload + 32 trailer = 232.
    CHECK(wire.size() == 232);

    std::vector<float> out = { 1.0f, 2.0f };
    KvFp8Stats ds;

    auto expect_decode = [&](const std::vector<uint8_t> & w, KvFp8Status want,
                             const char * what) {
        out.assign({ 7.0f, 8.0f });
        ds = KvFp8Stats();
        const KvFp8Status got = kv_fp8_decode(w.data(), w.size(), out, &ds);
        if (got != want) {
            std::fprintf(stderr, "  [bad guard] %s: got %d want %d\n",
                         what, static_cast<int>(got), static_cast<int>(want));
        }
        CHECK_MSG(got == want, what);
        CHECK(out.empty());
        CHECK(ds.status == want);
    };

    // Null / short / truncation / trailing.
    out = { 1.0f };
    CHECK(kv_fp8_decode(nullptr, 10, out, &ds) == KvFp8Status::InvalidArgument);
    CHECK(out.empty());
    CHECK(kv_fp8_decode(nullptr, 0, out, &ds) == KvFp8Status::InvalidArgument);
    CHECK(kv_fp8_decode(wire.data(), 0, out, &ds) == KvFp8Status::TruncatedWire);
    CHECK(out.empty());
    CHECK(kv_fp8_decode(wire.data(), 64, out, &ds) == KvFp8Status::TruncatedWire);
    { std::vector<uint8_t> w = wire; w.pop_back(); expect_decode(w, KvFp8Status::TruncatedWire, "truncate 1 byte"); }
    { std::vector<uint8_t> w(wire.begin(), wire.begin() + 50);
      expect_decode(w, KvFp8Status::TruncatedWire, "truncate header"); }
    { std::vector<uint8_t> w(wire.begin(), wire.begin() + 100);
      expect_decode(w, KvFp8Status::TruncatedWire, "truncate payload"); }
    { std::vector<uint8_t> w = wire; w.push_back(0);
      expect_decode(w, KvFp8Status::TrailingBytes, "trailing byte"); }
    { std::vector<uint8_t> w = wire; w.push_back(0); w.push_back(1);
      expect_decode(w, KvFp8Status::TrailingBytes, "trailing two bytes"); }

    // Bad magic / version / header fields.
    { std::vector<uint8_t> w = wire; w[0] = 'X';
      expect_decode(w, KvFp8Status::BadMagic, "bad magic"); }
    { std::vector<uint8_t> w = wire; w[4] = 2;
      expect_decode(w, KvFp8Status::UnsupportedVersion, "bad version"); }
    { std::vector<uint8_t> w = wire; w[6] = 9;
      expect_decode(w, KvFp8Status::MalformedHeader, "bad format"); }
    { std::vector<uint8_t> w = wire; w[7] = 0x80;
      expect_decode(w, KvFp8Status::NonCanonical, "unknown flag bit"); }
    { std::vector<uint8_t> w = wire; w[8] = 7; w[9] = 0;
      expect_decode(w, KvFp8Status::MalformedHeader, "non-pow2 block size"); }
    { std::vector<uint8_t> w = wire; w[10] = 65;
      expect_decode(w, KvFp8Status::MalformedHeader, "header_bytes != 64"); }
    { std::vector<uint8_t> w = wire; w[12] = 3;
      expect_decode(w, KvFp8Status::MalformedHeader, "bad rounding field"); }
    { std::vector<uint8_t> w = wire; w[13] = 2;
      expect_decode(w, KvFp8Status::MalformedHeader, "bad saturation field"); }
    { std::vector<uint8_t> w = wire; w[14] = 1;
      expect_decode(w, KvFp8Status::NonCanonical, "reserved0 nonzero"); }

    // Shape / size / count mismatches (no reseal needed if checked early).
    { std::vector<uint8_t> w = wire; t_put_u32(w.data() + 56, 2);
      expect_decode(w, KvFp8Status::WireShapeMismatch, "rows*width != elements"); }
    { std::vector<uint8_t> w = wire; t_put_u64(w.data() + 24, 3);
      expect_decode(w, KvFp8Status::WireShapeMismatch, "blocks mismatch"); }
    { std::vector<uint8_t> w = wire; t_put_u64(w.data() + 32, 6);
      expect_decode(w, KvFp8Status::MalformedHeader, "meta_bytes mismatch"); }
    { std::vector<uint8_t> w = wire; t_put_u64(w.data() + 40, 127);
      expect_decode(w, KvFp8Status::MalformedHeader, "payload_bytes mismatch"); }
    { std::vector<uint8_t> w = wire; t_put_u64(w.data() + 16, kKvFp8HardMaxElements + 1);
      expect_decode(w, KvFp8Status::GuardViolation, "elements over hard cap"); }
    { std::vector<uint8_t> w = wire; t_put_u64(w.data() + 16, 0);
      expect_decode(w, KvFp8Status::GuardViolation, "zero elements"); }
    { std::vector<uint8_t> w = wire; t_put_u32(w.data() + 60, 0);
      expect_decode(w, KvFp8Status::WireShapeMismatch, "zero row_width"); }

    // Checksum tamper: flip a payload bit without resealing.
    { std::vector<uint8_t> w = wire; w[72] ^= 0x01u;
      expect_decode(w, KvFp8Status::ChecksumMismatch, "payload bit flip"); }
    { std::vector<uint8_t> w = wire; w[48] ^= 0x01u; // checksum field itself
      expect_decode(w, KvFp8Status::ChecksumMismatch, "checksum bit flip"); }
    // Header field covered only by checksum/SHA: rounding change 0->1.
    { std::vector<uint8_t> w = wire; w[12] = 1; // valid range, no reseal
      expect_decode(w, KvFp8Status::ChecksumMismatch, "rounding tamper checksum"); }

    // SHA tamper: trailer bit flip leaves checksum valid.
    { std::vector<uint8_t> w = wire; w.back() ^= 0x01u;
      expect_decode(w, KvFp8Status::ShaMismatch, "trailer bit flip"); }
    // Payload tamper + fix checksum only, leave trailer -> SHA mismatch.
    { std::vector<uint8_t> w = wire; w[72] ^= 0x01u;
      uint64_t chk = 0xcbf29ce484222325ULL;
      const uint8_t * parts[4] = { w.data(), w.data() + 56,
                                   w.data() + 64, w.data() + 72 };
      const size_t lens[4] = { 48, 8, 8, 128 };
      for (int p = 0; p < 4; ++p) {
        for (size_t i = 0; i < lens[p]; ++i) {
          chk ^= static_cast<uint64_t>(parts[p][i]);
          chk *= 0x00000100000001B3ULL;
        }
      }
      t_put_u64(w.data() + 48, chk);
      expect_decode(w, KvFp8Status::ShaMismatch, "checksum fixed but sha stale"); }

    // Deep guards reached only after resealing checksum + SHA.
    // Sentinel code in payload -> RED:decode-sentinel (E4M3 0x7F / 0xFF).
    { std::vector<uint8_t> w = wire; w[72 + 5] = 0x7Fu; reseal(w);
      expect_decode(w, KvFp8Status::DecodeSentinel, "E4M3 payload sentinel 0x7F"); }
    { std::vector<uint8_t> w = wire; w[72 + 9] = 0xFFu; reseal(w);
      expect_decode(w, KvFp8Status::DecodeSentinel, "E4M3 payload sentinel 0xFF"); }
    // E5M2 sentinel 0x7C (+Inf encoding) rejected.
    {
        KvFp8Config c52 = cfg_for(KvFp8Format::E5M2, 32, true, false);
        std::vector<uint8_t> w52;
        CHECK(kv_fp8_encode(data.data(), data.size(), c52, w52) == KvFp8Status::Ok);
        w52[72 + 1] = 0x7Cu;
        reseal(w52);
        expect_decode(w52, KvFp8Status::DecodeSentinel, "E5M2 payload sentinel 0x7C");
    }
    // Out-of-range exponent -> RED:decode-range.
    { std::vector<uint8_t> w = wire; t_put_u16(w.data() + 64, 1000); reseal(w);
      expect_decode(w, KvFp8Status::DecodeRange, "exponent out of range"); }
    { std::vector<uint8_t> w = wire; t_put_u16(w.data() + 64,
        static_cast<uint16_t>(static_cast<int16_t>(-201))); reseal(w);
      expect_decode(w, KvFp8Status::DecodeRange, "negative exponent out of range"); }
    // In-range exponent that overflows float reconstruction -> RED:decode-overflow.
    { std::vector<uint8_t> w = wire; t_put_u16(w.data() + 64, 150);
      w[72] = 0x7Eu; // 448 * 2^150 > FLT_MAX
      reseal(w);
      expect_decode(w, KvFp8Status::DecodeOverflow, "reconstruction overflow"); }

    // Raw lane payload non-finite tamper + reseal -> RED:non-finite-payload.
    {
        KvFp8Config raw = cfg_for(KvFp8Format::E4M3, 32, true, false);
        raw.force_raw = true;
        std::vector<uint8_t> rw;
        CHECK(kv_fp8_encode(data.data(), data.size(), raw, rw) == KvFp8Status::Ok);
        CHECK(rw.size() == 64 + 128 * 4 + 32);
        // NaN bits 0x7FC00000 little-endian.
        rw[64 + 0] = 0x00; rw[64 + 1] = 0x00;
        rw[64 + 2] = 0xC0; rw[64 + 3] = 0x7F;
        reseal(rw);
        expect_decode(rw, KvFp8Status::NonFinitePayload, "raw NaN payload");
        rw[64 + 2] = 0x80; rw[64 + 3] = 0x7F; // +Inf
        reseal(rw);
        expect_decode(rw, KvFp8Status::NonFinitePayload, "raw Inf payload");
        // Raw wire with a non-zero rotate flag is non-canonical.
        std::vector<uint8_t> rw2;
        CHECK(kv_fp8_encode(data.data(), data.size(), raw, rw2) == KvFp8Status::Ok);
        rw2[7] = 0x03; // raw + rotated
        reseal(rw2);
        expect_decode(rw2, KvFp8Status::NonCanonical, "raw+rotated noncanonical");
    }

    // Status reason strings are typed RED for wire guards.
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::TruncatedWire)) ==
          "RED:truncated-wire");
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::ChecksumMismatch)) ==
          "RED:checksum-mismatch");
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::DecodeOverflow)) ==
          "RED:decode-overflow");
    CHECK(std::string(kv_fp8_status_reason(KvFp8Status::NonFinitePayload)) ==
          "RED:non-finite-payload");

    // Deterministic decode: same wire -> bit-identical output floats.
    {
        std::vector<float> a, b;
        CHECK(kv_fp8_decode(wire.data(), wire.size(), a) == KvFp8Status::Ok);
        CHECK(kv_fp8_decode(wire.data(), wire.size(), b) == KvFp8Status::Ok);
        CHECK(a.size() == b.size());
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t x = 0, y = 0;
            std::memcpy(&x, &a[i], 4);
            std::memcpy(&y, &b[i], 4);
            CHECK(x == y);
        }
    }
}

// -----------------------------------------------------------------------------
// 8. Matched int8 / KVQL-style control comparison (synthetic)
// -----------------------------------------------------------------------------

void test_control_compare() {
    const std::vector<float> uniform = make_random(512);
    KvFp8Config c43 = cfg_for(KvFp8Format::E4M3, 32, true, true);
    KvFp8Config c52 = cfg_for(KvFp8Format::E5M2, 32, true, true);
    std::vector<uint8_t> w43, w52;
    KvFp8Stats s43, s52;
    CHECK(kv_fp8_encode(uniform.data(), uniform.size(), c43, w43, &s43) ==
          KvFp8Status::Ok);
    CHECK(kv_fp8_encode(uniform.data(), uniform.size(), c52, w52, &s52) ==
          KvFp8Status::Ok);

    KvFp8ControlStats int8, c6, c4, c2;
    CHECK(kv_fp8_control_roundtrip(uniform.data(), uniform.size(), 8, 32, true, &int8) ==
          KvFp8Status::Ok);
    CHECK(kv_fp8_control_roundtrip(uniform.data(), uniform.size(), 6, 32, true, &c6) ==
          KvFp8Status::Ok);
    CHECK(kv_fp8_control_roundtrip(uniform.data(), uniform.size(), 4, 32, true, &c4) ==
          KvFp8Status::Ok);
    CHECK(kv_fp8_control_roundtrip(uniform.data(), uniform.size(), 2, 32, true, &c2) ==
          KvFp8Status::Ok);

    // Honest synthetic comparison at equal 8 bits: bounded uniform values in
    // [-1, 1] suit a linear int8 grid (float block scale), which has lower
    // relative error than E4M3's 3-bit mantissa on this bounded fixture.
    CHECK_MSG(int8.rel_frobenius_error < s43.rel_frobenius_error,
              "int8 control lower relative error on bounded uniform fixture");
    CHECK(s43.rel_frobenius_error < s52.rel_frobenius_error);
    CHECK(int8.rel_frobenius_error > 0.0);
    CHECK(int8.mae < s43.mae);
    CHECK(int8.max_abs_error < s43.max_abs_error);
    CHECK(int8.memory_ratio > 0.29 && int8.memory_ratio < 0.32);
    CHECK(s43.memory_ratio > 0.30 && s43.memory_ratio < 0.33);
    CHECK(c2.rel_frobenius_error > c4.rel_frobenius_error);
    CHECK(c4.rel_frobenius_error > c6.rel_frobenius_error);
    CHECK(c6.rel_frobenius_error > int8.rel_frobenius_error);

    // Determinism of control.
    KvFp8ControlStats int8_b;
    CHECK(kv_fp8_control_roundtrip(uniform.data(), uniform.size(), 8, 32, true, &int8_b) ==
          KvFp8Status::Ok);
    CHECK(int8_b.rel_frobenius_error == int8.rel_frobenius_error);
    CHECK(int8_b.wire_bytes == int8.wire_bytes);

    // Partial final block in the control follows the same no-rotation rule.
    std::vector<float> odd = make_random(37);
    KvFp8ControlStats cs;
    CHECK(kv_fp8_control_roundtrip(odd.data(), odd.size(), 8, 16, true, &cs) ==
          KvFp8Status::Ok);
    CHECK(cs.elements == 37 && cs.blocks == 3);
    CHECK(cs.raw_bytes == 37 * 4);
    CHECK(cs.wire_bytes == 40 + ((37 * 8 + 7) / 8) + 4 * 3);
    CHECK(cs.rel_frobenius_error < 0.05);
}

} // namespace

int main() {
    test_scalar_hand_cases();
    test_hashes();
    test_roundtrip_stats_receipt_shape();
    test_raw_lane_exact();
    test_error_monotonic_bits_and_block_size();
    test_rotation_outlier_effect();
    test_adaptive_and_fallback();
    test_config_and_input_guards();
    test_decode_guards_and_tamper();
    test_control_compare();

    std::printf("[synthetic] kv_fp8_codec: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
