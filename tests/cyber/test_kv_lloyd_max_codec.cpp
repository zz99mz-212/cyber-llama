// Standalone C++17 unit test for the deterministic Lloyd-Max KV codec.
// Zero external test framework dependencies.
//
// Fixtures are labelled SYNTHETIC (deterministic LCG) or CAPTURED (the read-only
// R214 KVEX bundle, when present). The codec is classical CPU code; nothing
// here claims quantum advantage.

#include "cyber_llama/kv_lloyd_max_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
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

using namespace cyber_llama::kvlloyd;

// -----------------------------------------------------------------------------
// Deterministic fixtures
// -----------------------------------------------------------------------------

uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

float next_gauss() {
    const double u1 = std::max(next_unit(), 1e-12);
    const double u2 = next_unit();
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.283185307179586 * u2));
}

float next_laplace(double scale) {
    const double u = std::min(std::max(next_unit(), 1e-12), 1.0 - 1e-12);
    if (u < 0.5) {
        return static_cast<float>(scale * std::log(2.0 * u));
    }
    return static_cast<float>(-scale * std::log(2.0 * (1.0 - u)));
}

std::vector<float> make_gaussian(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) x = next_gauss();
    return v;
}

std::vector<float> make_laplace(size_t n, double scale) {
    std::vector<float> v(n);
    for (float & x : v) x = next_laplace(scale);
    return v;
}

std::vector<float> make_uniform(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) x = next_val(-1.0f, 1.0f);
    return v;
}

// Symmetric bimodal ("rugby ball") fixture: two separated lobes.
std::vector<float> make_rugby(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const float centre = (next_unit() < 0.5) ? -1.5f : 1.5f;
        v[i] = centre + 0.35f * next_gauss();
    }
    return v;
}

std::vector<float> make_outlier(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) x = 0.1f * next_gauss();
    v[n / 3] = 50.0f;
    return v;
}

LloydConfig base_cfg(uint32_t row_width, uint16_t levels) {
    LloydConfig c;
    c.row_width = row_width;
    c.levels = levels;
    c.max_iters = 16;
    c.init = LloydInit::Gaussian;
    c.scope = LloydScope::PerRow;
    c.rotate = false;
    c.exact_fallback = true;
    c.max_rel_error = 0.0;
    return c;
}

double rel_frobenius(const std::vector<float> & ref,
                     const std::vector<float> & got) {
    if (ref.size() != got.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

// -----------------------------------------------------------------------------
// Wire helpers for crafted tamper tests
// -----------------------------------------------------------------------------

uint64_t get_u64_le(const std::vector<uint8_t> & w, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(w[off + static_cast<size_t>(i)]) << (8 * i);
    }
    return v;
}

void put_u64_le(std::vector<uint8_t> & w, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        w[off + static_cast<size_t>(i)] =
            static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

std::vector<uint8_t> hex_to_bytes(const std::string & hex) {
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2);
    auto nib = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        return static_cast<uint8_t>(c - 'a' + 10);
    };
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<uint8_t>((nib(hex[i]) << 4) | nib(hex[i + 1])));
    }
    return out;
}

// Recomputes the header FNV checksum and the trailer SHA-256 after a deliberate
// mutation, so the decoder's structural validation (not just integrity) is hit.
void reseal(std::vector<uint8_t> & wire) {
    const size_t payload_bytes = static_cast<size_t>(get_u64_le(wire, 32));
    std::vector<uint8_t> cat;
    cat.insert(cat.end(), wire.begin(), wire.begin() + 40);
    cat.insert(cat.end(), wire.begin() + 48, wire.begin() + 64);
    cat.insert(cat.end(), wire.begin() + 64, wire.begin() + 64 + payload_bytes);
    put_u64_le(wire, 40, lloyd_fnv1a64(cat.data(), cat.size()));
    std::vector<uint8_t> hp(wire.begin(), wire.begin() + 64 + payload_bytes);
    const std::vector<uint8_t> sha =
        hex_to_bytes(lloyd_sha256_hex(hp.data(), hp.size()));
    std::copy(sha.begin(), sha.end(), wire.begin() + 64 + payload_bytes);
}

void put_f32_le(std::vector<uint8_t> & w, size_t off, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    for (int i = 0; i < 4; ++i) {
        w[off + static_cast<size_t>(i)] =
            static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu);
    }
}

// -----------------------------------------------------------------------------
// SYNTHETIC: Lloyd-Max vs uniform at equal bits
// -----------------------------------------------------------------------------

void test_lloyd_beats_uniform_heavy_tail() {
    const uint32_t rw = 128;
    const size_t n = 1024;

    struct Case {
        const char * name;
        std::vector<float> data;
    };
    std::vector<Case> cases;
    cases.push_back({ "gaussian", make_gaussian(n) });
    cases.push_back({ "laplace", make_laplace(n, 0.5) });
    cases.push_back({ "uniform", make_uniform(n) });
    cases.push_back({ "rugby", make_rugby(n) });
    cases.push_back({ "outlier", make_outlier(n) });

    for (const Case & c : cases) {
        LloydConfig cfg = base_cfg(rw, 16);
        cfg.init = LloydInit::Laplace;
        LloydComparison cmp;
        CHECK(lloyd_compare_with_uniform(c.data.data(), c.data.size(), cfg, cmp) ==
              LloydStatus::Ok);
        const double ratio = cmp.lloyd_mse / std::max(cmp.uniform_mse, 1e-300);
        std::printf("  SYNTHETIC %-8s levels=16 lloyd_mse=%.6g uniform_mse=%.6g "
                    "ratio=%.4f\n", c.name, cmp.lloyd_mse, cmp.uniform_mse, ratio);
        CHECK(cmp.lloyd_mse >= 0.0);
        CHECK(cmp.uniform_mse >= 0.0);
        if (std::strcmp(c.name, "laplace") == 0) {
            CHECK_MSG(ratio < 0.90,
                      "Lloyd-Max must beat uniform on heavy-tailed data");
            CHECK(cmp.lloyd_better);
        } else {
            // Honest parity: the nonuniform codebook must not be materially
            // worse than the matched uniform control on these fixtures.
            CHECK_MSG(ratio <= 1.02, "Lloyd-Max parity with uniform quantizer");
        }
    }

    // More levels must lower the Lloyd-Max error on the Laplace fixture.
    const std::vector<float> lap = make_laplace(1024, 0.5);
    double prev = std::numeric_limits<double>::infinity();
    for (uint16_t levels : { 8, 16, 64, 256 }) {
        LloydConfig cfg = base_cfg(rw, levels);
        cfg.init = LloydInit::Laplace;
        LloydComparison cmp;
        CHECK(lloyd_compare_with_uniform(lap.data(), lap.size(), cfg, cmp) ==
              LloydStatus::Ok);
        CHECK(cmp.lloyd_mse < prev);
        prev = cmp.lloyd_mse;
    }
}

void test_rotation_on_outlier() {
    const uint32_t rw = 128;
    const std::vector<float> data = make_outlier(1024);

    LloydConfig plain = base_cfg(rw, 16);
    plain.init = LloydInit::Gaussian;
    LloydConfig rotated = plain;
    rotated.rotate = true;

    std::vector<uint8_t> w_plain, w_rot;
    LloydStats st_plain, st_rot;
    CHECK(lloyd_encode(data.data(), data.size(), plain, w_plain, &st_plain) ==
          LloydStatus::Ok);
    CHECK(lloyd_encode(data.data(), data.size(), rotated, w_rot, &st_rot) ==
          LloydStatus::Ok);
    std::printf("  SYNTHETIC outlier levels=16 rel plain=%.6g rotated=%.6g\n",
                st_plain.rel_frobenius_error, st_rot.rel_frobenius_error);
    CHECK(st_plain.rel_frobenius_error >= 0.0);
    CHECK(st_rot.rel_frobenius_error >= 0.0);
    // Rotation is an orthogonal change of basis: it must never blow the
    // error up materially. On this single-outlier fixture it is honestly not
    // a win (the plain codebook already spends one level on the outlier), so
    // the assertion is a bounded-parity control, not "rotation helps".
    CHECK_MSG(st_rot.rel_frobenius_error <=
                  st_plain.rel_frobenius_error * 1.3 + 1e-9,
              "rotation bounded parity on outlier fixture");
    CHECK(st_rot.rotated);

    std::vector<float> back;
    CHECK(lloyd_decode(w_rot.data(), w_rot.size(), back) == LloydStatus::Ok);
    CHECK(rel_frobenius(data, back) < 0.5);
}

// -----------------------------------------------------------------------------
// SYNTHETIC: roundtrip, level ladder, exact fallback / error budget
// -----------------------------------------------------------------------------

void test_roundtrip_levels_and_error_budget() {
    const uint32_t rw = 128;
    const std::vector<float> data = make_gaussian(1024);

    double prev_rel = std::numeric_limits<double>::infinity();
    uint64_t prev_wire = 0;
    for (uint16_t levels : { 16, 64, 256 }) {
        LloydConfig cfg = base_cfg(rw, levels);
        std::vector<uint8_t> wire;
        LloydStats st;
        CHECK(lloyd_encode(data.data(), data.size(), cfg, wire, &st) ==
              LloydStatus::Ok);
        CHECK(st.bits == lloyd_bits_for_levels(levels));
        CHECK(st.wire_bytes == wire.size());
        CHECK(st.raw_rows == 0);
        CHECK(st.rel_frobenius_error < prev_rel);
        CHECK(wire.size() > prev_wire);
        prev_rel = st.rel_frobenius_error;
        prev_wire = wire.size();

        std::vector<float> back;
        LloydStats dst;
        CHECK(lloyd_decode(wire.data(), wire.size(), back, &dst) ==
              LloydStatus::Ok);
        CHECK(back.size() == data.size());
        CHECK(dst.levels == levels);
        CHECK(dst.rows == 8);
        CHECK(dst.raw_rows == 0);
        // Decode stats describe the wire; the reconstruction error matches the
        // encoder's own measurement.
        const double rel = rel_frobenius(data, back);
        CHECK(std::fabs(rel - st.rel_frobenius_error) < 1e-6);
    }

    // Exact fallback: an impossible error budget stores every row verbatim,
    // including under rotation (raw rows are original-domain and bit-exact).
    for (bool rotate : { false, true }) {
        LloydConfig cfg = base_cfg(rw, 8);
        cfg.rotate = rotate;
        cfg.max_rel_error = 1e-12;
        std::vector<uint8_t> wire;
        LloydStats st;
        CHECK(lloyd_encode(data.data(), data.size(), cfg, wire, &st) ==
              LloydStatus::Ok);
        CHECK(st.raw_rows == st.rows);
        CHECK(st.exact_fallback);
        CHECK(st.rel_frobenius_error == 0.0);
        CHECK(st.code_bytes == 0);
        std::vector<float> back;
        CHECK(lloyd_decode(wire.data(), wire.size(), back) == LloydStatus::Ok);
        CHECK(back.size() == data.size());
        CHECK(std::memcmp(back.data(), data.data(),
                          data.size() * sizeof(float)) == 0);
    }

    // A moderate per-row budget is honoured by the reconstruction.
    {
        LloydConfig cfg = base_cfg(rw, 16);
        cfg.max_rel_error = 0.05;
        std::vector<uint8_t> wire;
        LloydStats st;
        CHECK(lloyd_encode(data.data(), data.size(), cfg, wire, &st) ==
              LloydStatus::Ok);
        CHECK(st.rel_frobenius_error <= 0.05 + 1e-9);
    }
}

// -----------------------------------------------------------------------------
// SYNTHETIC: codebook serialization, scope tradeoff, determinism, receipt
// -----------------------------------------------------------------------------

void test_codebook_serialization_and_determinism() {
    const uint32_t rw = 64;
    const std::vector<float> data = make_gaussian(512);

    // Deterministic training: two identical calls give identical levels.
    std::vector<float> cb1, cb2;
    CHECK(lloyd_train_codebook(data.data(), data.size(), 32,
                               LloydInit::Gaussian, 12, 0.0, cb1) ==
          LloydStatus::Ok);
    CHECK(lloyd_train_codebook(data.data(), data.size(), 32,
                               LloydInit::Gaussian, 12, 0.0, cb2) ==
          LloydStatus::Ok);
    CHECK(cb1.size() == 32);
    CHECK(cb1 == cb2);
    for (size_t i = 1; i < cb1.size(); ++i) {
        CHECK(cb1[i] >= cb1[i - 1]);
    }

    // Every initialization is deterministic and yields a sorted codebook.
    for (LloydInit init : { LloydInit::Uniform, LloydInit::Gaussian,
                            LloydInit::Laplace, LloydInit::Quantile }) {
        std::vector<float> a, b;
        CHECK(lloyd_train_codebook(data.data(), data.size(), 16, init, 8, 0.0,
                                   a) == LloydStatus::Ok);
        CHECK(lloyd_train_codebook(data.data(), data.size(), 16, init, 8, 0.0,
                                   b) == LloydStatus::Ok);
        CHECK(a == b);
        CHECK(a.size() == 16);
        bool sorted = true;
        for (size_t i = 1; i < a.size(); ++i) sorted = sorted && (a[i] >= a[i - 1]);
        CHECK(sorted);
    }

    // Per-row vs shared: per-row spends more header bytes for lower error.
    LloydConfig per_row = base_cfg(rw, 32);
    LloydConfig shared = per_row;
    shared.scope = LloydScope::Shared;
    std::vector<uint8_t> w_row, w_shared;
    LloydStats st_row, st_shared;
    CHECK(lloyd_encode(data.data(), data.size(), per_row, w_row, &st_row) ==
          LloydStatus::Ok);
    CHECK(lloyd_encode(data.data(), data.size(), shared, w_shared, &st_shared) ==
          LloydStatus::Ok);
    std::printf("  SYNTHETIC scope levels=32 per-row rel=%.6g bytes=%llu | "
                "shared rel=%.6g bytes=%llu\n",
                st_row.rel_frobenius_error,
                static_cast<unsigned long long>(st_row.wire_bytes),
                st_shared.rel_frobenius_error,
                static_cast<unsigned long long>(st_shared.wire_bytes));
    CHECK(st_row.codebooks == st_row.rows);
    CHECK(st_shared.codebooks == 1);
    CHECK(st_row.codebook_bytes > st_shared.codebook_bytes);
    CHECK(st_row.rel_frobenius_error <= st_shared.rel_frobenius_error + 1e-9);

    // Global codebook: train once, encode with the explicit table.
    LloydConfig global = base_cfg(rw, 32);
    global.scope = LloydScope::Global;
    global.codebook = cb1;
    std::vector<uint8_t> w_global;
    LloydStats st_global;
    CHECK(lloyd_encode(data.data(), data.size(), global, w_global, &st_global) ==
          LloydStatus::Ok);
    CHECK(st_global.codebooks == 1);
    CHECK(st_global.codebook_bytes == 2 + 32 * 4);

    // Wire determinism.
    std::vector<uint8_t> again;
    CHECK(lloyd_encode(data.data(), data.size(), per_row, again) ==
          LloydStatus::Ok);
    CHECK(again == w_row);

    // Codebook roundtrip via decode is stable.
    std::vector<float> back1, back2;
    CHECK(lloyd_decode(w_row.data(), w_row.size(), back1) == LloydStatus::Ok);
    CHECK(lloyd_decode(w_row.data(), w_row.size(), back2) == LloydStatus::Ok);
    CHECK(back1 == back2);

    // Receipt binds the canonical form to the exact wire bytes.
    const LloydReceipt receipt = lloyd_receipt(w_row, st_row);
    CHECK(receipt.sha256 == lloyd_sha256_hex(w_row.data(), w_row.size()));
    CHECK(receipt.receipt_sha256 ==
          lloyd_sha256_hex(receipt.canonical.data(), receipt.canonical.size()));
    CHECK(receipt.canonical.find("levels=32") != std::string::npos);
    CHECK(receipt.canonical.find("scope=per-row") != std::string::npos);
    CHECK(receipt.canonical.find("sha256=" + receipt.sha256) != std::string::npos);

    // Level extremes roundtrip.
    for (uint16_t levels : { 2, 100, 256 }) {
        LloydConfig cfg = base_cfg(16, levels);
        std::vector<uint8_t> w;
        LloydStats st;
        CHECK(lloyd_encode(data.data(), 64, cfg, w, &st) == LloydStatus::Ok);
        CHECK(st.bits == lloyd_bits_for_levels(levels));
        std::vector<float> out;
        CHECK(lloyd_decode(w.data(), w.size(), out) == LloydStatus::Ok);
        CHECK(out.size() == 64);
    }
    CHECK(lloyd_bits_for_levels(1) == 0);
    CHECK(lloyd_bits_for_levels(2) == 1);
    CHECK(lloyd_bits_for_levels(3) == 2);
    CHECK(lloyd_bits_for_levels(16) == 4);
    CHECK(lloyd_bits_for_levels(64) == 6);
    CHECK(lloyd_bits_for_levels(100) == 7);
    CHECK(lloyd_bits_for_levels(256) == 8);

    // Uniform-level helper.
    std::vector<float> uni;
    lloyd_uniform_levels(0.0f, 3.0f, 4, uni);
    CHECK(uni.size() == 4);
    CHECK(uni[0] == 0.0f && uni[1] == 1.0f && uni[2] == 2.0f && uni[3] == 3.0f);
    lloyd_uniform_levels(2.0f, 2.0f, 3, uni);
    CHECK(uni.size() == 3 && uni[0] == 2.0f && uni[2] == 2.0f);
    lloyd_uniform_levels(0.0f, 1.0f, 1, uni);
    CHECK(uni.empty());
    lloyd_uniform_levels(std::numeric_limits<float>::quiet_NaN(), 1.0f, 4, uni);
    CHECK(uni.empty());

    // Known-answer vectors for the self-contained integrity primitives.
    CHECK(lloyd_fnv1a64(nullptr, 0) == 0xcbf29ce484222325ull);
    {
        const char a = 'a';
        CHECK(lloyd_fnv1a64(reinterpret_cast<const uint8_t *>(&a), 1) ==
              0xaf63dc4c8601ec8cull);
    }
    CHECK(lloyd_sha256_hex("", 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(lloyd_sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // lloyd_mse rejects invalid tables and non-finite data.
    CHECK(std::isnan(lloyd_mse(data.data(), 8, std::vector<float>{})));
    std::vector<float> bad_cb = { 1.0f, 0.0f };
    CHECK(std::isnan(lloyd_mse(data.data(), 8, bad_cb)));
    std::vector<float> nan_data = { 0.0f, 1.0f,
                                    std::numeric_limits<float>::quiet_NaN() };
    std::vector<float> good_cb = { 0.0f, 1.0f };
    CHECK(std::isnan(lloyd_mse(nan_data.data(), nan_data.size(), good_cb)));
}

// -----------------------------------------------------------------------------
// SYNTHETIC: guards, truncation, tamper
// -----------------------------------------------------------------------------

void test_guards_truncation_tamper() {
    const uint32_t rw = 8;
    const std::vector<float> data = make_gaussian(64);
    LloydConfig cfg = base_cfg(rw, 16);
    cfg.scope = LloydScope::Shared;
    std::vector<uint8_t> wire;
    LloydStats st;
    CHECK(lloyd_encode(data.data(), data.size(), cfg, wire, &st) ==
          LloydStatus::Ok);
    CHECK(wire.size() > 64 + 32);
    const std::vector<uint8_t> valid_wire = wire;

    std::vector<float> out;

    // Argument guards.
    CHECK(lloyd_encode(nullptr, 8, cfg, wire) == LloydStatus::InvalidArgument);
    CHECK(lloyd_encode(data.data(), 0, cfg, wire) == LloydStatus::EmptyInput);
    CHECK(lloyd_encode(data.data(), 7, cfg, wire) == LloydStatus::ShapeMismatch);
    {
        std::vector<float> nf = data;
        nf[3] = std::numeric_limits<float>::infinity();
        CHECK(lloyd_encode(nf.data(), nf.size(), cfg, wire) ==
              LloydStatus::NonFiniteInput);
    }
    CHECK(lloyd_decode(nullptr, 0, out) == LloydStatus::InvalidArgument);
    CHECK(lloyd_decode(wire.data(), 10, out) == LloydStatus::TruncatedWire);

    // Config guards.
    {
        LloydConfig c = cfg;
        c.levels = 1;
        CHECK(!lloyd_config_valid(c));
        CHECK(lloyd_encode(data.data(), data.size(), c, wire) ==
              LloydStatus::InvalidConfig);
        c.levels = 257;
        CHECK(!lloyd_config_valid(c));
        c = cfg;
        c.row_width = 0;
        CHECK(!lloyd_config_valid(c));
        c = cfg;
        c.max_iters = 0;
        CHECK(!lloyd_config_valid(c));
        c.max_iters = 101;
        CHECK(!lloyd_config_valid(c));
        c = cfg;
        c.rotate = true;
        c.row_width = 100; // not a power of two
        CHECK(!lloyd_config_valid(c));
        c = cfg;
        c.scope = LloydScope::Global; // no codebook
        CHECK(!lloyd_config_valid(c));
        c.codebook = { 1.0f, 0.0f }; // unsorted
        CHECK(!lloyd_config_valid(c));
        std::string reason;
        CHECK(!lloyd_config_valid(c, &reason));
        CHECK(reason.rfind("NODATA:", 0) == 0);
    }

    // Size-estimate overflow / limit guard.
    {
        LloydConfig big = base_cfg(kLloydMaxRowWidth, 256);
        uint64_t cb = 0, code = 0, total = 0;
        CHECK(lloyd_estimate_bytes(big, kLloydMaxRows, cb, code, total) ==
              LloydStatus::EncodeLimit);
        CHECK(cb == 0 && code == 0 && total == 0);
        LloydConfig small = base_cfg(64, 16);
        CHECK(lloyd_estimate_bytes(small, 4, cb, code, total) ==
              LloydStatus::Ok);
        CHECK(total > 64 + 32);
        LloydConfig bad = small;
        bad.levels = 1;
        CHECK(lloyd_estimate_bytes(bad, 4, cb, code, total) ==
              LloydStatus::InvalidConfig);
    }

    // Integrity: payload flip (checksum), header flip (checksum), trailer flip
    // (SHA), truncation, trailing byte, magic, version, reserved field.
    {
        std::vector<uint8_t> w = valid_wire;
        w[64 + 2] ^= 0x40; // codebook level byte
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> w = valid_wire;
        w[8] ^= 0x01; // row_width -> shape check fails before the checksum
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> w = valid_wire;
        w.back() ^= 0x01;
        CHECK(lloyd_decode(w.data(), w.size(), out) == LloydStatus::ShaMismatch);
    }
    {
        std::vector<uint8_t> w = valid_wire;
        w.pop_back();
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::TruncatedWire);
    }
    {
        std::vector<uint8_t> w = valid_wire;
        w.push_back(0);
        CHECK(lloyd_decode(w.data(), w.size(), out) == LloydStatus::TrailingData);
    }
    {
        std::vector<uint8_t> w = valid_wire;
        w[0] = 'X';
        CHECK(lloyd_decode(w.data(), w.size(), out) == LloydStatus::BadMagic);
    }
    {
        std::vector<uint8_t> w = valid_wire;
        w[4] = 2;
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::UnsupportedVersion);
    }
    {
        std::vector<uint8_t> w = valid_wire;
        w[26] = 1; // reserved u16
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::MalformedHeader);
    }

    // Sanity: an unmutated wire survives reseal unchanged.
    {
        std::vector<uint8_t> w = valid_wire;
        reseal(w);
        CHECK(w == valid_wire);
    }

    // Structural tamper with a valid checksum/SHA: code >= levels.
    {
        LloydConfig c = base_cfg(8, 3);
        c.scope = LloydScope::Shared;
        std::vector<uint8_t> w;
        CHECK(lloyd_encode(data.data(), 8, c, w) == LloydStatus::Ok);
        // header 64 + codebook (2 + 3*4) + mode byte -> codes at 79.
        const size_t codes = 64 + 2 + 3 * 4 + 1;
        w[codes] = static_cast<uint8_t>((w[codes] & 0xFCu) | 0x03u);
        reseal(w);
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::NonCanonical);
    }

    // Structural tamper: non-zero padding bits in the final code byte.
    {
        LloydConfig c = base_cfg(5, 3);
        c.scope = LloydScope::Shared;
        std::vector<uint8_t> w;
        CHECK(lloyd_encode(data.data(), 5, c, w) == LloydStatus::Ok);
        const size_t codes = 64 + 2 + 3 * 4 + 1; // 5 codes * 2 bits = 10 bits
        w[codes + 1] |= 0xFCu;                    // bits 2..7 are padding
        reseal(w);
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::NonCanonical);
    }

    // Structural tamper: codebook count disagrees with the header.
    {
        std::vector<uint8_t> w = valid_wire;
        w[64] = static_cast<uint8_t>(w[64] - 1); // count field, levels = 16
        reseal(w);
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::MalformedPayload);
    }

    // Structural tamper: non-finite codebook level.
    {
        std::vector<uint8_t> w = valid_wire;
        put_f32_le(w, 64 + 2, std::numeric_limits<float>::infinity());
        reseal(w);
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::MalformedPayload);
    }

    // Structural tamper: non-finite raw fallback value.
    {
        LloydConfig c = base_cfg(8, 16);
        c.scope = LloydScope::Shared;
        c.max_rel_error = 1e-12;
        std::vector<uint8_t> w;
        LloydStats raw_st;
        CHECK(lloyd_encode(data.data(), data.size(), c, w, &raw_st) ==
              LloydStatus::Ok);
        CHECK(raw_st.raw_rows == raw_st.rows);
        CHECK(raw_st.raw_rows > 0);
        const size_t raw = 64 + 2 + 16 * 4 + 1; // header + codebook + mode
        put_f32_le(w, raw, std::numeric_limits<float>::quiet_NaN());
        reseal(w);
        CHECK(lloyd_decode(w.data(), w.size(), out) ==
              LloydStatus::MalformedPayload);
    }
}

// -----------------------------------------------------------------------------
// CAPTURED: read-only R214 KVEX bundle (skipped with NODATA when absent)
// -----------------------------------------------------------------------------

bool read_capture(std::vector<float> & kv, uint32_t & width, std::string & why) {
    const char * path = "/tmp/opencode/r214/capture/kv_extract.bin";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        why = "capture-unavailable";
        return false;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                    std::istreambuf_iterator<char>());
    if (bytes.size() < 36) {
        why = "capture-truncated";
        return false;
    }
    static const char magic[8] = { 'K', 'V', 'E', 'X', '0', '0', '0', '1' };
    if (std::memcmp(bytes.data(), magic, 8) != 0) {
        why = "capture-bad-magic";
        return false;
    }
    auto rd = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(bytes[off]) |
               (static_cast<uint32_t>(bytes[off + 1]) << 8) |
               (static_cast<uint32_t>(bytes[off + 2]) << 16) |
               (static_cast<uint32_t>(bytes[off + 3]) << 24);
    };
    const uint32_t version = rd(8);
    const uint32_t slots = rd(12);
    const uint32_t tokens = rd(16);
    const uint32_t heads = rd(20);
    const uint32_t dim = rd(24);
    const uint32_t v_trans = rd(28);
    const uint32_t reserved = rd(32);
    if (version != 1 || slots == 0 || tokens == 0 || heads == 0 || dim == 0 ||
        v_trans > 1 || reserved != 0) {
        why = "capture-malformed-header";
        return false;
    }
    const uint64_t w = static_cast<uint64_t>(heads) * dim;
    const uint64_t layer_elems = static_cast<uint64_t>(tokens) * w * 2ull;
    const uint64_t layer_bytes = layer_elems * 4ull;
    const uint64_t need = 36ull + static_cast<uint64_t>(slots) * 12ull +
                          static_cast<uint64_t>(slots) * layer_bytes;
    if (static_cast<uint64_t>(bytes.size()) != need) {
        why = "capture-size-mismatch";
        return false;
    }
    width = static_cast<uint32_t>(w);
    kv.clear();
    kv.reserve(static_cast<size_t>(static_cast<uint64_t>(slots) * tokens * w));
    size_t off = 36;
    for (uint32_t s = 0; s < slots; ++s) {
        const uint32_t attn_slot = rd(off);
        const uint32_t rows = rd(off + 4);
        const uint32_t cols = rd(off + 8);
        off += 12;
        if (attn_slot != s || rows != tokens || cols != width) {
            why = "capture-malformed-slot";
            return false;
        }
        // K matrix only, row-major f32 (V follows and is skipped).
        for (uint64_t i = 0; i < static_cast<uint64_t>(tokens) * w; ++i) {
            float v = 0.0f;
            std::memcpy(&v, bytes.data() + off + static_cast<size_t>(i) * 4u, 4);
            kv.push_back(v);
        }
        off += static_cast<size_t>(layer_bytes);
    }
    why = "OK";
    return true;
}

void test_captured_kv_readonly() {
    std::vector<float> kv;
    uint32_t width = 0;
    std::string why;
    if (!read_capture(kv, width, why)) {
        std::printf("  CAPTURED: NODATA:%s "
                    "(/tmp/opencode/r214/capture/kv_extract.bin)\n",
                    why.c_str());
        return;
    }
    const size_t rows = kv.size() / width;
    std::printf("  CAPTURED: %zu floats, %zu rows x %u (read-only)\n",
                kv.size(), rows, width);
    CHECK(width == 512);
    CHECK(rows > 0);

    LloydConfig cfg = base_cfg(width, 64);
    cfg.init = LloydInit::Laplace;
    std::vector<uint8_t> wire;
    LloydStats st;
    CHECK(lloyd_encode(kv.data(), kv.size(), cfg, wire, &st) == LloydStatus::Ok);
    std::vector<float> back;
    CHECK(lloyd_decode(wire.data(), wire.size(), back) == LloydStatus::Ok);
    const double rel = rel_frobenius(kv, back);
    std::printf("  CAPTURED levels=64 per-row rel=%.6g wire=%llu\n", rel,
                static_cast<unsigned long long>(st.wire_bytes));
    CHECK(rel < 0.30);
    CHECK(std::fabs(rel - st.rel_frobenius_error) < 1e-6);

    LloydComparison cmp;
    CHECK(lloyd_compare_with_uniform(kv.data(), kv.size(), cfg, cmp) ==
          LloydStatus::Ok);
    const double ratio = cmp.lloyd_mse / std::max(cmp.uniform_mse, 1e-300);
    std::printf("  CAPTURED levels=64 lloyd_mse=%.6g uniform_mse=%.6g "
                "ratio=%.4f\n", cmp.lloyd_mse, cmp.uniform_mse, ratio);
    CHECK_MSG(ratio <= 1.02, "Lloyd-Max parity vs uniform on captured KV");

    // Determinism on captured data.
    std::vector<uint8_t> again;
    CHECK(lloyd_encode(kv.data(), kv.size(), cfg, again) == LloydStatus::Ok);
    CHECK(again == wire);

    // Rotation is bounded (orthogonal transform, no error explosion).
    LloydConfig rotated = cfg;
    rotated.rotate = true;
    std::vector<uint8_t> w_rot;
    LloydStats st_rot;
    CHECK(lloyd_encode(kv.data(), kv.size(), rotated, w_rot, &st_rot) ==
          LloydStatus::Ok);
    std::printf("  CAPTURED levels=64 rel plain=%.6g rotated=%.6g\n",
                st.rel_frobenius_error, st_rot.rel_frobenius_error);
    CHECK(st_rot.rel_frobenius_error <= st.rel_frobenius_error * 1.10 + 1e-9);

    // Shared codebook tradeoff on captured data.
    LloydConfig shared = cfg;
    shared.scope = LloydScope::Shared;
    std::vector<uint8_t> w_shared;
    LloydStats st_shared;
    CHECK(lloyd_encode(kv.data(), kv.size(), shared, w_shared, &st_shared) ==
          LloydStatus::Ok);
    std::printf("  CAPTURED levels=64 per-row bytes=%llu | shared bytes=%llu "
                "rel=%.6g\n",
                static_cast<unsigned long long>(st.wire_bytes),
                static_cast<unsigned long long>(st_shared.wire_bytes),
                st_shared.rel_frobenius_error);
    CHECK(st_shared.wire_bytes < st.wire_bytes);
}

} // namespace

int main() {
    test_lloyd_beats_uniform_heavy_tail();
    test_rotation_on_outlier();
    test_roundtrip_levels_and_error_budget();
    test_codebook_serialization_and_determinism();
    test_guards_truncation_tamper();
    test_captured_kv_readonly();

    std::printf("kv_lloyd_max_codec: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
