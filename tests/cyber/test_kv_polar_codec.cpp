// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (PolarTurboQuant (PTQ v1) KV codec design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for PolarTurboQuant (PTQ v1).
// Zero external test framework dependencies.
//
// ALL fixtures are SYNTHETIC: deterministic LCG / Box-Muller Gaussian,
// structured sinusoids, low-rank + noise and injected outliers. The algorithms
// are classical CPU numerical code; nothing here claims quantum advantage or
// GPU execution. OBSERVED-CAPTURED KV data is exercised by the bench tool, not
// by this unit test.
//
// Build (release):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off
//       -Iinclude tests/cyber/test_kv_polar_codec.cpp src/cyber/kv_polar_codec.cpp
// Sanitizers: add -fsanitize=address,undefined -fno-omit-frame-pointer -g.

#include "cyber_llama/kv_polar_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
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

using namespace cyber_llama::ptq;

// -----------------------------------------------------------------------------
// Deterministic fixtures
// -----------------------------------------------------------------------------

uint64_t g_lcg = 0x50545131C0FFEE11ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

double next_gauss() {
    double u1 = next_unit();
    if (u1 < 1e-12) u1 = 1e-12;
    const double u2 = next_unit();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

std::vector<float> make_gauss(size_t n, double sd = 1.0) {
    std::vector<float> v(n);
    for (float & x : v) x = static_cast<float>(next_gauss() * sd);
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

std::vector<float> make_outlier(size_t n) {
    std::vector<float> v = make_gauss(n);
    for (size_t i = 7; i < n; i += 37) v[i] = 50.0f;
    return v;
}

std::vector<float> make_heavy(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) {
        const double u = std::max(next_unit(), 1e-9);
        const double lap = -std::log(u) * (next_unit() < 0.5 ? -1.0 : 1.0);
        x = static_cast<float>(std::tanh(lap));
    }
    return v;
}

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return sr > 0.0 ? std::sqrt(se / sr) : (se > 0.0 ? 1.0 : 0.0);
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
}

PtqConfig base_config(uint32_t dim, uint32_t heads, uint32_t block,
                      PtqRotation rot = PtqRotation::Hadamard) {
    PtqConfig c;
    c.dim = dim;
    c.heads = heads;
    c.block_size = block;
    c.rotation = rot;
    c.adaptive = false;
    c.bits = 4;
    c.residual_bits = 0;
    c.enforce_error_budget = false;
    return c;
}

// -----------------------------------------------------------------------------
// Wire helpers for adversarial tests
// -----------------------------------------------------------------------------

uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void wr_u32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

void wr_u64(uint8_t * p, uint64_t v) {
    wr_u32(p, static_cast<uint32_t>(v));
    wr_u32(p + 4, static_cast<uint32_t>(v >> 32));
}

// Recomputes checksum + SHA-256 so a structurally tampered wire passes the
// integrity layer and must be rejected by the structural validators.
void reseal(std::vector<uint8_t> & wire) {
    uint8_t * h = wire.data();
    std::memset(h + kPtqOffsetChecksum, 0, 8);
    std::memset(h + kPtqOffsetSha256, 0, 32);
    uint8_t digest[32];
    ptq_sha256(wire.data(), wire.size(), digest);
    const uint64_t checksum = ptq_fnv1a64(wire.data(), wire.size());
    std::memcpy(h + kPtqOffsetSha256, digest, 32);
    wr_u64(h + kPtqOffsetChecksum, checksum);
}

void expect_decode_fail(const std::vector<uint8_t> & wire, const std::string & what) {
    std::vector<float> out(3, 123.0f);
    PtqStats st;
    const PtqStatus s = ptq_decode(wire.data(), wire.size(), out, &st);
    CHECK_MSG(s != PtqStatus::Ok, what);
    CHECK_MSG(out.empty(), what);
}

void expect_encode_fail(const std::vector<float> & x, const PtqConfig & cfg,
                        PtqStatus expected, const std::string & what) {
    std::vector<uint8_t> wire(3, 7);
    PtqStats st;
    const PtqStatus s = ptq_encode(x.data(), x.size(), cfg, wire, &st);
    CHECK_MSG(s == expected, what + " got " + ptq_status_reason(s));
    CHECK_MSG(wire.empty(), what);
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_status_strings() {
    const PtqStatus all[] = {
        PtqStatus::Ok, PtqStatus::InvalidArgument, PtqStatus::ConfigInvalid,
        PtqStatus::ShapeMismatch, PtqStatus::NonFiniteInput,
        PtqStatus::SizeOverflow, PtqStatus::TruncatedWire,
        PtqStatus::TrailingBytes, PtqStatus::BadMagic,
        PtqStatus::UnsupportedVersion, PtqStatus::UnsupportedCodec,
        PtqStatus::MalformedPayload, PtqStatus::ChecksumMismatch,
        PtqStatus::DigestMismatch, PtqStatus::NonFiniteDecoded,
        PtqStatus::ErrorBudgetUnsatisfiable, PtqStatus::QuantizerOverflow,
    };
    for (PtqStatus s : all) {
        const char * r = ptq_status_reason(s);
        CHECK(r != nullptr && r[0] != '\0');
    }
    CHECK(std::strcmp(ptq_status_reason(PtqStatus::Ok), "OK") == 0);
    CHECK(std::strncmp(ptq_status_reason(PtqStatus::ConfigInvalid), "NODATA:", 7) == 0);
    CHECK(std::strncmp(ptq_status_reason(PtqStatus::DigestMismatch), "RED:", 4) == 0);
    CHECK(std::strcmp(ptq_execution_class(),
                      "CLASSICAL_CPU_NO_QUANTUM_GPU_LAYOUT_READY") == 0);
    CHECK(ptq_ok(PtqStatus::Ok));
    CHECK(!ptq_ok(PtqStatus::DigestMismatch));
}

void test_hash_and_bf16() {
    // SHA-256 known answers.
    CHECK(ptq_sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(ptq_sha256_hex("", 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    // FNV-1a 64 known answers.
    CHECK(ptq_fnv1a64(nullptr, 0) == 0xcbf29ce484222325ULL);
    const uint8_t a = 'a';
    CHECK(ptq_fnv1a64(&a, 1) == 0xaf63dc4c8601ec8cULL);
    const uint8_t abc[3] = {'a', 'b', 'c'};
    CHECK(ptq_fnv1a64(abc, 3) == 0xe71fa2190541574bULL);

    // bf16 round trip: exact for zero / powers of two, <= 2^-8 relative else.
    const float values[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 2.0f, 0.1f, -0.1f,
                            1e-30f, 1e30f, 65504.0f, 3.1415927f, -12345.678f};
    for (float v : values) {
        const float back = ptq_bf16_to_f32(ptq_f32_to_bf16(v));
        if (v == 0.0f) {
            CHECK(back == 0.0f);
        } else if (std::fabs(v) == 1.0f || std::fabs(v) == 0.5f ||
                   std::fabs(v) == 2.0f) {
            CHECK(back == v);
        } else {
            CHECK(std::fabs(back - v) <= std::fabs(v) * 0.005f);
        }
    }
    CHECK(ptq_bf16_to_f32(ptq_f32_to_bf16(1.0f)) == 1.0f);
}

void test_block_count() {
    CHECK(ptq_block_count(0, 32) == 0);
    CHECK(ptq_block_count(1, 32) == 1);
    CHECK(ptq_block_count(32, 32) == 1);
    CHECK(ptq_block_count(33, 32) == 2);
    CHECK(ptq_block_count(100, 0) == 0);
    CHECK(ptq_block_count(std::numeric_limits<size_t>::max(), 8) == 0);
}

void test_rotation_properties() {
    const uint32_t dims[] = {8, 16, 32, 64, 128};
    const PtqRotation modes[] = {PtqRotation::Identity, PtqRotation::Hadamard,
                                 PtqRotation::Polar, PtqRotation::BlockPolar};
    for (uint32_t dim : dims) {
        for (PtqRotation mode : modes) {
            if (mode == PtqRotation::Polar && dim > 64) continue; // bounded cost
            std::vector<float> r;
            const bool ok = ptq_make_rotation(dim, 0x50545131u, 3, 5, mode, r);
            CHECK(ok);
            if (!ok) continue;
            CHECK(r.size() == static_cast<size_t>(dim) * dim);
            double dev = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                for (uint32_t j = 0; j < dim; ++j) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < dim; ++k) {
                        acc += static_cast<double>(r[static_cast<size_t>(i) * dim + k]) *
                               static_cast<double>(r[static_cast<size_t>(j) * dim + k]);
                    }
                    dev = std::max(dev, std::fabs(acc - (i == j ? 1.0 : 0.0)));
                }
            }
            CHECK_MSG(dev < 1e-5, std::string("orthogonality ") + ptq_rotation_name(mode));

            std::vector<float> r2;
            CHECK(ptq_make_rotation(dim, 0x50545131u, 3, 5, mode, r2));
            CHECK(r == r2); // deterministic

            std::vector<float> r3;
            CHECK(ptq_make_rotation(dim, 0x50545132u, 3, 5, mode, r3));
            if (mode == PtqRotation::Polar || mode == PtqRotation::BlockPolar) {
                CHECK(r != r3); // seed matters for the polar construction
            }
        }
    }

    // Explicit mode constraints.
    std::vector<float> r;
    CHECK(!ptq_make_rotation(24, 1, 0, 0, PtqRotation::Hadamard, r));
    CHECK(ptq_make_rotation(24, 1, 0, 0, PtqRotation::Polar, r));

    // dim 512 Polar is supported through the documented bounded block-polar
    // construction (the full O(d^3) polar factor stays capped at
    // kPtqMaxPolarDim), so it is exactly BlockPolar's R for the same key.
    CHECK(ptq_make_rotation(512, 1, 0, 0, PtqRotation::Polar, r));
    {
        std::vector<float> bp;
        CHECK(ptq_make_rotation(512, 1, 0, 0, PtqRotation::BlockPolar, bp));
        CHECK(bp == r); // documented: Polar above the guard == BlockPolar
        std::vector<float> r2;
        CHECK(ptq_make_rotation(512, 1, 0, 0, PtqRotation::Polar, r2));
        CHECK(r2 == r); // deterministic
        std::vector<float> r3;
        CHECK(ptq_make_rotation(512, 2, 0, 0, PtqRotation::Polar, r3));
        CHECK(r3 != r); // seed still matters
        // Orthogonality on deterministic probe vectors: O(dim^2), not the
        // full O(dim^3) matrix product.
        std::vector<float> x(512), y(512), back(512);
        for (uint32_t i = 0; i < 512; ++i) {
            x[i] = std::sin(0.37f * static_cast<float>(i) + 0.11f);
        }
        double nx = 0.0;
        for (float v : x) nx += static_cast<double>(v) * v;
        for (uint32_t i = 0; i < 512; ++i) {
            double acc = 0.0;
            for (uint32_t j = 0; j < 512; ++j) {
                acc += static_cast<double>(r[static_cast<size_t>(i) * 512 + j]) * x[j];
            }
            y[i] = static_cast<float>(acc);
        }
        for (uint32_t j = 0; j < 512; ++j) {
            double acc = 0.0;
            for (uint32_t i = 0; i < 512; ++i) {
                acc += static_cast<double>(r[static_cast<size_t>(i) * 512 + j]) * y[i];
            }
            back[j] = static_cast<float>(acc);
        }
        double nback = 0.0, perr = 0.0;
        for (uint32_t i = 0; i < 512; ++i) {
            nback += static_cast<double>(back[i]) * back[i];
            perr = std::max(perr, std::fabs(static_cast<double>(back[i]) - x[i]));
        }
        CHECK(std::fabs(nback - nx) <= nx * 1e-5);
        CHECK(perr < 1e-5);
    }

    // Outlier spreading: rotation must lower the max/mean ratio.
    const uint32_t dim = 32;
    std::vector<float> x(dim, 0.01f);
    x[5] = 100.0f;
    auto ratio = [&](const std::vector<float> & rot) {
        std::vector<float> y(dim, 0.0f);
        for (uint32_t i = 0; i < dim; ++i) {
            double acc = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                acc += static_cast<double>(rot[static_cast<size_t>(i) * dim + j]) * x[j];
            }
            y[i] = static_cast<float>(acc);
        }
        double mx = 0.0, mean = 0.0;
        for (float v : y) {
            mx = std::max(mx, static_cast<double>(std::fabs(v)));
            mean += std::fabs(static_cast<double>(v));
        }
        mean /= dim;
        return mx / std::max(mean, 1e-30);
    };
    std::vector<float> ident, had, pol;
    CHECK(ptq_make_rotation(dim, 7, 0, 0, PtqRotation::Identity, ident));
    CHECK(ptq_make_rotation(dim, 7, 0, 0, PtqRotation::Hadamard, had));
    CHECK(ptq_make_rotation(dim, 7, 0, 0, PtqRotation::Polar, pol));
    CHECK(ratio(had) < ratio(ident));
    CHECK(ratio(pol) < ratio(ident));

    CHECK(ptq_resolve_rotation(PtqRotation::Auto, 64) == PtqRotation::Polar);
    CHECK(ptq_resolve_rotation(PtqRotation::Auto, 128) == PtqRotation::BlockPolar);
    CHECK(ptq_resolve_rotation(PtqRotation::Hadamard, 128) == PtqRotation::Hadamard);
    CHECK(std::strcmp(ptq_rotation_name(PtqRotation::Polar), "polar") == 0);
}

void test_config_validation() {
    PtqConfig c;
    std::string reason;
    CHECK(ptq_config_valid(c, &reason));
    CHECK(reason == "OK");

    auto invalid = [&](PtqConfig cfg) {
        std::string r;
        return !ptq_config_valid(cfg, &r) && r.rfind("NODATA:", 0) == 0;
    };
    { PtqConfig b = c; b.dim = 7; CHECK(invalid(b)); }
    { PtqConfig b = c; b.dim = 513; CHECK(invalid(b)); }
    { PtqConfig b = c; b.heads = 0; CHECK(invalid(b)); }
    { PtqConfig b = c; b.dim = 512; b.heads = 1024; CHECK(invalid(b)); }
    { PtqConfig b = c; b.head_id = 65535; b.heads = 2; CHECK(invalid(b)); }
    { PtqConfig b = c; b.block_size = 4; CHECK(invalid(b)); }
    { PtqConfig b = c; b.block_size = 513; CHECK(invalid(b)); }
    { PtqConfig b = c; b.bits = 0; CHECK(invalid(b)); }
    { PtqConfig b = c; b.bits = 9; CHECK(invalid(b)); }
    { PtqConfig b = c; b.min_bits = 6; b.max_bits = 3; CHECK(invalid(b)); }
    { PtqConfig b = c; b.residual_bits = 5; CHECK(invalid(b)); }
    { PtqConfig b = c; b.max_rel_error = -0.1; CHECK(invalid(b)); }
    { PtqConfig b = c; b.max_rel_error = 1.5; CHECK(invalid(b)); }
    { PtqConfig b = c; b.max_rel_error = std::numeric_limits<double>::quiet_NaN(); CHECK(invalid(b)); }
    { PtqConfig b = c; b.rotation = PtqRotation::Hadamard; b.dim = 24; CHECK(invalid(b)); }
    { PtqConfig b = c; b.rotation = PtqRotation::Polar; b.dim = 512; CHECK(ptq_config_valid(b, &reason)); }
    // Valid non-divisor block size (partial final block).
    { PtqConfig b = c; b.block_size = 24; CHECK(ptq_config_valid(b, &reason)); }
}

void test_roundtrip_matrix() {
    struct Combo {
        uint32_t dim;
        uint32_t heads;
        uint32_t block;
        PtqRotation rot;
        uint8_t bits;
        bool asym;
        uint8_t residual;
    };
    const Combo combos[] = {
        {8, 1, 8, PtqRotation::Identity, 4, false, 0},
        {8, 3, 8, PtqRotation::Polar, 4, false, 0},
        {16, 1, 16, PtqRotation::Hadamard, 8, false, 0},
        {16, 2, 8, PtqRotation::Hadamard, 3, true, 0},
        {16, 1, 24, PtqRotation::Polar, 5, false, 2},
        {32, 2, 32, PtqRotation::BlockPolar, 4, false, 0},
        {32, 1, 12, PtqRotation::BlockPolar, 6, true, 1},
        {64, 4, 32, PtqRotation::Hadamard, 4, false, 0},
        {64, 1, 64, PtqRotation::Polar, 8, false, 0},
        {64, 2, 20, PtqRotation::BlockPolar, 2, false, 3},
        {128, 2, 64, PtqRotation::BlockPolar, 4, false, 0},
        {512, 1, 32, PtqRotation::Polar, 4, false, 0},
        {512, 2, 64, PtqRotation::BlockPolar, 4, false, 0},
    };
    for (const Combo & c : combos) {
        const uint32_t rows = 3;
        const size_t n = static_cast<size_t>(rows) * c.dim * c.heads;
        const std::vector<float> x = make_gauss(n, 1.5);
        PtqConfig cfg = base_config(c.dim, c.heads, c.block, c.rot);
        cfg.bits = c.bits;
        cfg.mode = c.asym ? PtqQuantMode::Asymmetric : PtqQuantMode::Symmetric;
        cfg.residual_bits = c.residual;
        std::vector<uint8_t> wire;
        PtqStats st;
        const PtqStatus e = ptq_encode(x.data(), x.size(), cfg, wire, &st);
        CHECK_MSG(e == PtqStatus::Ok, std::string("encode ") + ptq_status_reason(e));
        if (e != PtqStatus::Ok) continue;
        CHECK(st.elements == n);
        CHECK(st.rows == rows);
        CHECK(st.heads == c.heads);
        CHECK(st.wire_bytes == wire.size());
        CHECK(st.raw_bytes == n * 4);
        CHECK(st.blocks == ptq_block_count(n, c.block));
        CHECK(st.error_metrics_valid);

        std::vector<float> y;
        PtqStats ds;
        const PtqStatus d = ptq_decode(wire.data(), wire.size(), y, &ds);
        CHECK_MSG(d == PtqStatus::Ok, std::string("decode ") + ptq_status_reason(d));
        if (d != PtqStatus::Ok) continue;
        CHECK(y.size() == n);
        for (float v : y) CHECK(std::isfinite(v));
        const double dec_rel = rel_frobenius(x, y);
        CHECK_MSG(std::fabs(dec_rel - st.rel_frobenius_error) < 1e-5,
                  "encode/decode error agreement");
        CHECK_MSG(st.max_abs_error_rotated <= st.max_abs_error_bound + 1e-9,
                  "rotated-domain max abs error within analytic bound");
        CHECK_MSG(st.rel_frobenius_error <= st.rel_frobenius_error_bound + 1e-9,
                  "relative Frobenius error within certified bound: measured=" +
                      std::to_string(st.rel_frobenius_error) + " bound=" +
                      std::to_string(st.rel_frobenius_error_bound));
        CHECK(st.cosine > 0.8);
        CHECK(std::fabs(cosine_sim(x, y) - st.cosine) < 1e-5);
        CHECK(ds.bits_per_value == st.bits_per_value);
        CHECK(ds.compression_ratio == st.compression_ratio);
        CHECK(!ds.error_metrics_valid);
    }
}

void test_bit_ladder_monotone() {
    const uint32_t dim = 32;
    const std::vector<float> x = make_outlier(4 * 32);
    double prev = 2.0;
    for (uint8_t bits : {2, 3, 4, 6, 8}) {
        PtqConfig cfg = base_config(dim, 1, 32, PtqRotation::Hadamard);
        cfg.bits = bits;
        std::vector<uint8_t> wire;
        PtqStats st;
        CHECK(ptq_encode(x.data(), x.size(), cfg, wire, &st) == PtqStatus::Ok);
        CHECK_MSG(st.rel_frobenius_error < prev,
                  std::string("bits ") + std::to_string(bits) + " improves");
        prev = st.rel_frobenius_error;
    }
    CHECK(prev < 0.02); // 8-bit on this fixture
}

void test_residual_stage() {
    const uint32_t dim = 32;
    const std::vector<float> x = make_gauss(8 * dim, 2.0);
    PtqConfig c1 = base_config(dim, 1, 32, PtqRotation::Hadamard);
    c1.bits = 2;
    PtqConfig c2 = c1;
    c2.residual_bits = 2;
    std::vector<uint8_t> w1, w2;
    PtqStats s1, s2;
    CHECK(ptq_encode(x.data(), x.size(), c1, w1, &s1) == PtqStatus::Ok);
    CHECK(ptq_encode(x.data(), x.size(), c2, w2, &s2) == PtqStatus::Ok);
    CHECK(s2.residual_blocks > 0);
    CHECK_MSG(s2.rel_frobenius_error < s1.rel_frobenius_error,
              "turbo residual improves 2-bit");
}

void test_adaptive_budget() {
    const uint32_t dim = 32;
    const std::vector<float> x = make_heavy(8 * dim);
    size_t prev_bytes = 0;
    for (double target : {0.30, 0.15, 0.08, 0.04}) {
        PtqConfig cfg;
        cfg.dim = dim;
        cfg.heads = 1;
        cfg.block_size = 16;
        cfg.rotation = PtqRotation::Hadamard;
        cfg.adaptive = true;
        cfg.min_bits = 2;
        cfg.max_bits = 8;
        cfg.residual_bits = 3;
        cfg.max_rel_error = target;
        std::vector<uint8_t> wire;
        PtqStats st;
        CHECK(ptq_encode(x.data(), x.size(), cfg, wire, &st) == PtqStatus::Ok);
        CHECK_MSG(st.rel_frobenius_error <= target + 1e-5,
                  "adaptive budget met " + std::to_string(target));
        CHECK(wire.size() >= prev_bytes);
        prev_bytes = wire.size();
        std::vector<float> y;
        CHECK(ptq_decode(wire.data(), wire.size(), y) == PtqStatus::Ok);
        CHECK(std::fabs(rel_frobenius(x, y) - st.rel_frobenius_error) < 1e-5);
    }
}

void test_raw_fallback() {
    const uint32_t dim = 16;
    const std::vector<float> x = make_outlier(4 * dim);
    PtqConfig cfg = base_config(dim, 1, 16, PtqRotation::Identity);
    cfg.bits = 1;
    cfg.enforce_error_budget = true;
    cfg.max_rel_error = 0.0;
    cfg.allow_raw_fallback = true;
    std::vector<uint8_t> wire;
    PtqStats st;
    CHECK(ptq_encode(x.data(), x.size(), cfg, wire, &st) == PtqStatus::Ok);
    CHECK(st.raw_blocks == st.blocks);
    CHECK(st.raw_fallback_used);
    std::vector<float> y;
    CHECK(ptq_decode(wire.data(), wire.size(), y) == PtqStatus::Ok);
    CHECK(y == x); // exact raw lane under the identity rotation

    cfg.allow_raw_fallback = false;
    std::vector<uint8_t> w2;
    PtqStats s2;
    const PtqStatus s = ptq_encode(x.data(), x.size(), cfg, w2, &s2);
    CHECK(s == PtqStatus::ErrorBudgetUnsatisfiable ||
          s == PtqStatus::QuantizerOverflow);
    CHECK(w2.empty());
}

void test_zero_constant_extremes() {
    // All zeros: canonical zero scale, exact zero reconstruction.
    {
        std::vector<float> x(64, 0.0f);
        PtqConfig cfg = base_config(16, 2, 16, PtqRotation::Hadamard);
        cfg.bits = 4;
        std::vector<uint8_t> wire;
        PtqStats st;
        CHECK(ptq_encode(x.data(), x.size(), cfg, wire, &st) == PtqStatus::Ok);
        CHECK(st.rel_frobenius_error == 0.0);
        CHECK(st.raw_blocks == 0);
        std::vector<float> y;
        CHECK(ptq_decode(wire.data(), wire.size(), y) == PtqStatus::Ok);
        CHECK(y == x);
    }
    // Constant block (bf16 zero point): within the analytic bound.
    {
        std::vector<float> x(64, 0.1234567f);
        PtqConfig cfg = base_config(16, 1, 16, PtqRotation::Identity);
        cfg.mode = PtqQuantMode::Asymmetric;
        cfg.bits = 6;
        std::vector<uint8_t> wire;
        PtqStats st;
        CHECK(ptq_encode(x.data(), x.size(), cfg, wire, &st) == PtqStatus::Ok);
        CHECK(st.max_abs_error_rotated <= st.max_abs_error_bound + 1e-9);
        CHECK(st.rel_frobenius_error <= st.rel_frobenius_error_bound + 1e-9);
        std::vector<float> y;
        CHECK(ptq_decode(wire.data(), wire.size(), y) == PtqStatus::Ok);
        for (float v : y) CHECK(std::fabs(v - 0.1234567f) < 1e-3f);
    }
    // Extreme but finite values: either a finite round trip or a typed refusal.
    {
        std::vector<float> x = {std::numeric_limits<float>::max(),
                               -std::numeric_limits<float>::max(),
                               1e-30f, -1e-30f, 0.0f, 1.0f, -1.0f, 1e30f};
        PtqConfig cfg = base_config(8, 1, 8, PtqRotation::Identity);
        cfg.bits = 8;
        std::vector<uint8_t> wire;
        PtqStats st;
        const PtqStatus s = ptq_encode(x.data(), x.size(), cfg, wire, &st);
        CHECK(s == PtqStatus::Ok);
        if (s == PtqStatus::Ok) {
            std::vector<float> y;
            CHECK(ptq_decode(wire.data(), wire.size(), y) == PtqStatus::Ok);
            for (float v : y) CHECK(std::isfinite(v));
        }
    }
}

void test_nonfinite_and_shapes() {
    PtqConfig cfg = base_config(16, 1, 16, PtqRotation::Hadamard);
    std::vector<float> x(32, 0.5f);
    x[9] = std::numeric_limits<float>::quiet_NaN();
    expect_encode_fail(x, cfg, PtqStatus::NonFiniteInput, "NaN input");
    x[9] = std::numeric_limits<float>::infinity();
    expect_encode_fail(x, cfg, PtqStatus::NonFiniteInput, "+Inf input");
    x[9] = -std::numeric_limits<float>::infinity();
    expect_encode_fail(x, cfg, PtqStatus::NonFiniteInput, "-Inf input");

    std::vector<float> ok(32, 0.5f);
    { // shape mismatch: 32 is not a multiple of 16*3
        PtqConfig b = cfg; b.heads = 3;
        expect_encode_fail(ok, b, PtqStatus::ShapeMismatch, "shape mismatch");
    }
    { // invalid config
        PtqConfig b = cfg; b.dim = 7;
        expect_encode_fail(ok, b, PtqStatus::ConfigInvalid, "bad dim");
    }
    { // empty input
        std::vector<uint8_t> wire;
        PtqStats st;
        CHECK(ptq_encode(nullptr, 0, cfg, wire, &st) == PtqStatus::InvalidArgument);
        CHECK(wire.empty());
    }
    { // too large element count (typed without dereferencing)
        float one = 1.0f;
        std::vector<uint8_t> wire;
        CHECK(ptq_encode(&one, static_cast<size_t>(kPtqMaxElements) + 1, cfg, wire) ==
              PtqStatus::SizeOverflow);
    }
}

void test_tamper_and_truncation() {
    const uint32_t dim = 16;
    const uint32_t heads = 2;
    const std::vector<float> x = make_gauss(2 * dim * heads, 1.2);
    PtqConfig cfg = base_config(dim, heads, 12, PtqRotation::Hadamard);
    cfg.adaptive = true;
    cfg.min_bits = 2;
    cfg.max_bits = 5;
    cfg.residual_bits = 2;
    cfg.max_rel_error = 0.2;
    cfg.enforce_error_budget = true;
    std::vector<uint8_t> wire;
    PtqStats st;
    CHECK(ptq_encode(x.data(), x.size(), cfg, wire, &st) == PtqStatus::Ok);
    CHECK(wire.size() > kPtqHeaderBytes + 4);

    // Baseline decodes.
    {
        std::vector<float> y;
        CHECK(ptq_decode(wire.data(), wire.size(), y) == PtqStatus::Ok);
    }

    // Every truncation length must fail closed with an empty output.
    for (size_t len = 0; len < wire.size(); ++len) {
        std::vector<float> out(2, 1.0f);
        const PtqStatus s = ptq_decode(wire.data(), len, out);
        CHECK_MSG(s != PtqStatus::Ok, "truncation " + std::to_string(len));
        CHECK(out.empty());
    }
    // Trailing bytes.
    for (size_t extra = 1; extra <= 4; ++extra) {
        std::vector<uint8_t> w = wire;
        w.insert(w.end(), extra, 0xAB);
        expect_decode_fail(w, "trailing bytes");
    }
    // Single-bit flips across every region.
    const size_t flips[] = {0, 1, 3, 4, 5, 6, 8, 9, 10, 12, 14, 18, 20, 24,
                            28, 32, 36, 40, 44, 46, 48, 56, 64, 72, 80, 88,
                            100, 120, 127, 128, 129, wire.size() / 2,
                            wire.size() - 1};
    for (size_t pos : flips) {
        if (pos >= wire.size()) continue;
        std::vector<uint8_t> w = wire;
        w[pos] ^= 0x01;
        expect_decode_fail(w, "bit flip at " + std::to_string(pos));
    }
    // Bad magic / version / codec.
    {
        std::vector<uint8_t> w = wire;
        w[0] = 'X';
        expect_decode_fail(w, "bad magic");
    }

    // Structural tampering with a valid integrity seal (checksum + SHA).
    auto resealed = [&](const std::vector<uint8_t> & src,
                        const std::function<void(std::vector<uint8_t> &)> & edit) {
        std::vector<uint8_t> w = src;
        edit(w);
        reseal(w);
        return w;
    };
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[0] = 'X'; }), "resealed magic");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[kPtqOffsetCodec] = 9; }), "resealed codec");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[kPtqOffsetFlags] |= 0x80; }), "resealed flags");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[kPtqOffsetDim] = 7; }), "resealed dim");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[kPtqOffsetHeads] = 0; w[kPtqOffsetHeads + 1] = 0; }), "resealed heads");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[kPtqOffsetReserved32] = 1; }), "resealed reserved");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[kPtqOffsetRotationMode] = 255; }), "resealed rotation");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) { w[kPtqOffsetQuantMode] = 2; }), "resealed quant mode");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        wr_u32(w.data() + kPtqOffsetElements, rd_u32(w.data() + kPtqOffsetElements) + 1);
    }), "resealed elements");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        wr_u32(w.data() + kPtqOffsetBlocks, rd_u32(w.data() + kPtqOffsetBlocks) + 1);
    }), "resealed blocks");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        w[kPtqOffsetBitsMin] = 9; w[kPtqOffsetBitsMax] = 9;
    }), "resealed bit histogram");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        w[kPtqOffsetFlags] ^= kPtqFlagResidual;
    }), "resealed residual flag");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        w[kPtqOffsetFlags] ^= kPtqFlagRawFallback;
    }), "resealed raw flag");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        w[kPtqHeaderBytes] = 3; // invalid tag
    }), "resealed metadata tag");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        w[kPtqHeaderBytes] = 0; // scalar tag, bits1 = 0
    }), "resealed metadata bits");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        // first block scale = bf16 +inf
        w[kPtqHeaderBytes + 1] = 0x80; w[kPtqHeaderBytes + 2] = 0x7F;
    }), "resealed infinite scale");
    expect_decode_fail(resealed(wire, [](std::vector<uint8_t> & w) {
        // Nonzero padding before the code stream (if any).
        const uint32_t meta = rd_u32(w.data() + kPtqOffsetMetaBytes);
        const uint64_t padded = (meta + 15u) / 16u * 16u;
        if (padded > meta) w[kPtqHeaderBytes + meta] = 1;
        else w[kPtqOffsetFlags] ^= 0x80; // keep the case meaningful if no padding
    }), "resealed padding");

    // Zero-scale canonical codes: an all-zero input stores scale 0 with the
    // canonical midpoint code; flipping the first code must be rejected.
    {
        std::vector<float> z(32, 0.0f);
        PtqConfig zc = base_config(16, 1, 16, PtqRotation::Identity);
        zc.bits = 4;
        std::vector<uint8_t> zw;
        CHECK(ptq_encode(z.data(), z.size(), zc, zw) == PtqStatus::Ok);
        std::vector<uint8_t> t = zw;
        const uint32_t meta = rd_u32(t.data() + kPtqOffsetMetaBytes);
        const uint64_t padded = (meta + 15u) / 16u * 16u;
        t[kPtqHeaderBytes + padded] ^= 0x01; // first code low bit
        reseal(t);
        expect_decode_fail(t, "zero-scale nonzero code");
    }

    // Non-canonical bit packing: set an unused high bit in the final code byte.
    {
        std::vector<float> v = make_gauss(32, 1.0);
        PtqConfig bc = base_config(16, 1, 16, PtqRotation::Identity);
        bc.bits = 5; // 16 codes = 80 bits -> 10 bytes exactly; use 3 codes? use block 12
        bc.block_size = 12; // 12*5 = 60 bits -> 4 unused high bits in byte 7
        std::vector<uint8_t> bw;
        CHECK(ptq_encode(v.data(), v.size(), bc, bw) == PtqStatus::Ok);
        std::vector<uint8_t> t = bw;
        const uint32_t meta = rd_u32(t.data() + kPtqOffsetMetaBytes);
        const uint64_t padded = (meta + 15u) / 16u * 16u;
        // blocks of 12; first block code bytes = ceil(12*5/8) = 8
        t[kPtqHeaderBytes + padded + 7] |= 0x80;
        reseal(t);
        expect_decode_fail(t, "non-canonical code packing");
    }
}

void test_spans_and_determinism() {
    const uint32_t dim = 16;
    const std::vector<float> x = make_structured(4 * dim);
    PtqConfig cfg = base_config(dim, 1, 8, PtqRotation::Hadamard);
    cfg.bits = 3;
    cfg.residual_bits = 2;
    std::vector<uint8_t> w1, w2;
    PtqStats st;
    CHECK(ptq_encode(x.data(), x.size(), cfg, w1, &st) == PtqStatus::Ok);
    CHECK(ptq_encode(x.data(), x.size(), cfg, w2) == PtqStatus::Ok);
    CHECK(w1 == w2); // deterministic wire

    PtqSpans sp;
    CHECK(ptq_wire_spans(w1.data(), w1.size(), sp) == PtqStatus::Ok);
    CHECK(sp.header_bytes == kPtqHeaderBytes);
    CHECK(sp.meta_offset == kPtqHeaderBytes);
    CHECK(sp.meta_bytes == st.meta_bytes);
    CHECK(sp.code_bytes == st.code_bytes);
    CHECK(sp.code_offset % kPtqCodeAlign == 0);
    CHECK(sp.code_offset + sp.code_bytes == w1.size());
    CHECK(sp.padding_bytes == st.padding_bytes);
    CHECK(sp.blocks == st.blocks);
    CHECK(sp.dim == dim);
    CHECK(sp.heads == 1);

    {
        std::vector<uint8_t> bad = w1;
        bad[0] = 'X';
        PtqSpans bad_sp;
        CHECK(ptq_wire_spans(bad.data(), bad.size(), bad_sp) != PtqStatus::Ok);
    }

    std::vector<float> y1, y2;
    CHECK(ptq_decode(w1.data(), w1.size(), y1) == PtqStatus::Ok);
    CHECK(ptq_decode(w1.data(), w1.size(), y2) == PtqStatus::Ok);
    CHECK(y1 == y2);
}

void test_simd_twin() {
    const bool avx2 = ptq_avx2_available();
    for (uint8_t bits : {4, 8}) {
        for (size_t count : {1, 7, 8, 15, 16, 17, 33, 64}) {
            for (bool asym : {false, true}) {
                const size_t code_bytes = (count * bits + 7) / 8;
                std::vector<uint8_t> codes(code_bytes);
                uint64_t s = 0x1234 + bits * 97 + count;
                for (uint8_t & c : codes) {
                    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                    c = static_cast<uint8_t>(s >> 29);
                }
                const float scale = 0.03125f;
                const float zero = asym ? -0.75f : 0.0f;
                std::vector<float> a(count, 0.0f), b(count, 0.0f);
                ptq_dequant_block_scalar(codes.data(), count, bits, asym, scale,
                                         zero, a.data());
                ptq_dequant_block(codes.data(), count, bits, asym, scale, zero,
                                  b.data());
                int diff = 0;
                for (size_t i = 0; i < count; ++i) {
                    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++diff;
                }
                CHECK_MSG(diff == 0, "scalar/dispatch bit identity bits=" +
                                         std::to_string(bits) + " count=" +
                                         std::to_string(count));
                if (avx2) {
                    std::vector<float> c(count, 0.0f);
                    ptq_dequant_block_avx2(codes.data(), count, bits, asym, scale,
                                           zero, c.data());
                    CHECK(c == a);
                }
            }
        }
    }

    const std::vector<float> v = make_gauss(1001, 3.0);
    const float m_scalar = ptq_block_absmax_scalar(v.data(), v.size());
    const float m_dispatch = ptq_block_absmax(v.data(), v.size());
    CHECK(std::memcmp(&m_scalar, &m_dispatch, sizeof(float)) == 0);
    if (avx2) {
        const float m_avx = ptq_block_absmax_avx2(v.data(), v.size());
        CHECK(std::memcmp(&m_scalar, &m_avx, sizeof(float)) == 0);
    }
}

void test_ratio_targets() {
    const uint32_t dim = 64;
    const std::vector<float> x = make_gauss(64 * dim, 1.0);
    struct Row { uint8_t bits; double lo; double hi; };
    const Row rows[] = {{8, 3.0, 4.3}, {4, 6.3, 8.6}, {3, 8.0, 11.0}};
    for (const Row & r : rows) {
        PtqConfig cfg = base_config(dim, 1, 32, PtqRotation::Hadamard);
        cfg.bits = r.bits;
        std::vector<uint8_t> wire;
        PtqStats st;
        CHECK(ptq_encode(x.data(), x.size(), cfg, wire, &st) == PtqStatus::Ok);
        CHECK_MSG(st.compression_ratio >= r.lo && st.compression_ratio <= r.hi,
                  "compression ratio at " + std::to_string(r.bits) + " bits: " +
                      std::to_string(st.compression_ratio));
        CHECK(std::fabs(st.memory_ratio * st.compression_ratio - 1.0) < 1e-12);
        CHECK(std::fabs(st.memory_ratio - static_cast<double>(wire.size()) /
                                              (x.size() * 4.0)) < 1e-12);
    }
}

void test_fuzz_roundtrip() {
    for (int iter = 0; iter < 80; ++iter) {
        const uint32_t dims[] = {8, 16, 24, 32, 64};
        const uint32_t dim = dims[iter % 5];
        const uint32_t heads = 1 + static_cast<uint32_t>(iter % 4);
        const uint32_t blocks[] = {8, 12, 16, 24, 32, 100};
        const uint32_t block = blocks[(iter / 5) % 6];
        const uint8_t bits = static_cast<uint8_t>(1 + (iter % 8));
        const uint8_t residual = static_cast<uint8_t>(iter % 4);
        const bool asym = (iter % 2) == 0;
        const bool adaptive = (iter % 3) != 0;
        const double target = (iter % 4 == 0) ? 0.0
                            : (iter % 4 == 1) ? 0.02
                            : (iter % 4 == 2) ? 0.08 : 0.25;
        const PtqRotation rot_pow2 = (dim & (dim - 1)) == 0
                                         ? PtqRotation::Hadamard
                                         : PtqRotation::BlockPolar;
        const PtqRotation rots[] = {PtqRotation::Identity, rot_pow2,
                                    PtqRotation::BlockPolar,
                                    dim <= 16 ? PtqRotation::Polar : PtqRotation::BlockPolar};
        PtqConfig cfg;
        cfg.dim = dim;
        cfg.heads = heads;
        cfg.block_size = block;
        cfg.rotation = rots[iter % 4];
        cfg.layer_id = static_cast<uint32_t>(iter % 7);
        cfg.head_id = static_cast<uint32_t>(iter % 3);
        cfg.rotation_seed = 0x50545131u + static_cast<uint32_t>(iter);
        cfg.adaptive = adaptive;
        cfg.bits = bits;
        cfg.min_bits = std::min<uint8_t>(bits, 2);
        cfg.max_bits = 8;
        cfg.residual_bits = residual;
        cfg.max_rel_error = target;
        cfg.enforce_error_budget = (iter % 5) != 0;
        cfg.allow_raw_fallback = (iter % 7) != 0;
        cfg.mode = asym ? PtqQuantMode::Asymmetric : PtqQuantMode::Symmetric;

        const uint32_t rows = 2;
        const size_t n = static_cast<size_t>(rows) * dim * heads;
        std::vector<float> x = make_gauss(n, 0.5 + 0.1 * (iter % 5));
        if (iter % 3 == 0) {
            x[iter % n] = 25.0f;
        }
        std::vector<uint8_t> wire;
        PtqStats st;
        const PtqStatus e = ptq_encode(x.data(), x.size(), cfg, wire, &st);
        if (e != PtqStatus::Ok) {
            CHECK_MSG(e == PtqStatus::ErrorBudgetUnsatisfiable ||
                      e == PtqStatus::QuantizerOverflow,
                      std::string("fuzz encode typed failure: ") + ptq_status_reason(e));
            CHECK(wire.empty());
            continue;
        }
        std::vector<float> y;
        PtqStats ds;
        const PtqStatus d = ptq_decode(wire.data(), wire.size(), y, &ds);
        CHECK_MSG(d == PtqStatus::Ok, std::string("fuzz decode ") + ptq_status_reason(d));
        if (d != PtqStatus::Ok) continue;
        CHECK(y.size() == n);
        for (float v : y) CHECK(std::isfinite(v));
        if (cfg.enforce_error_budget) {
            CHECK(st.rel_frobenius_error <= cfg.max_rel_error + 1e-5);
        }
        CHECK(st.max_abs_error_rotated <= st.max_abs_error_bound + 1e-9);
        CHECK(st.rel_frobenius_error <= st.rel_frobenius_error_bound + 1e-9);
    }
}

} // namespace

int main() {
    std::printf("PTQ v1 unit test (synthetic fixtures, classical CPU)\n");
    test_status_strings();
    test_hash_and_bf16();
    test_block_count();
    test_rotation_properties();
    test_config_validation();
    test_roundtrip_matrix();
    test_bit_ladder_monotone();
    test_residual_stage();
    test_adaptive_budget();
    test_raw_fallback();
    test_zero_constant_extremes();
    test_nonfinite_and_shapes();
    test_tamper_and_truncation();
    test_spans_and_determinism();
    test_simd_twin();
    test_ratio_targets();
    test_fuzz_roundtrip();
    std::printf("passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
