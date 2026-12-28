// Standalone C++17 unit test for the clean-room deterministic RVQ/VQ KV codec.
// Zero external test framework dependencies.
//
// Fixtures are labelled SYNTHETIC (deterministic LCG) or OBSERVED-CAPTURED
// (read-only R214 KVEX bundle, when present). The codec is classical CPU code;
// nothing here claims quantum advantage or live-model quality.

#include "cyber_llama/kv_rvq_codec.hpp"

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

using namespace cyber_llama::kvrvq;

// -----------------------------------------------------------------------------
// Deterministic synthetic fixtures (SYNTHETIC)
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
    if (u < 0.5) return static_cast<float>(scale * std::log(2.0 * u));
    return static_cast<float>(-scale * std::log(2.0 * (1.0 - u)));
}

std::vector<float> make_gaussian(uint32_t rows, uint32_t width) {
    std::vector<float> v(static_cast<size_t>(rows) * width);
    for (float & x : v) x = next_gauss();
    return v;
}

std::vector<float> make_laplace(uint32_t rows, uint32_t width, double scale) {
    std::vector<float> v(static_cast<size_t>(rows) * width);
    for (float & x : v) x = next_laplace(scale);
    return v;
}

// Structured low-rank + clustered KV-like rows (SYNTHETIC).
std::vector<float> make_structured(uint32_t rows, uint32_t width) {
    const uint32_t k = 4;
    std::vector<float> basis(static_cast<size_t>(k) * width);
    for (float & b : basis) b = next_val(-1.0f, 1.0f);
    std::vector<float> v(static_cast<size_t>(rows) * width);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t d = 0; d < width; ++d) {
            double acc = 0.0;
            for (uint32_t j = 0; j < k; ++j) {
                const double c = 0.8 * std::sin(0.7 * static_cast<double>(r + 1) * (j + 1));
                acc += c * static_cast<double>(basis[static_cast<size_t>(j) * width + d]);
            }
            acc += 0.02 * static_cast<double>(next_gauss());
            v[static_cast<size_t>(r) * width + d] = static_cast<float>(acc);
        }
    }
    return v;
}

// Structured rows plus a few heavy outliers (SYNTHETIC).
std::vector<float> make_outlier(uint32_t rows, uint32_t width) {
    std::vector<float> v = make_structured(rows, width);
    for (uint32_t r = 0; r < rows; r += 5) {
        const uint32_t col = (r * 37u + 11u) % width;
        v[static_cast<size_t>(r) * width + col] += 45.0f;
    }
    return v;
}

std::vector<float> make_zeros(uint32_t rows, uint32_t width) {
    return std::vector<float>(static_cast<size_t>(rows) * width, 0.0f);
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

KvRvqConfig base_cfg(uint32_t rows) {
    KvRvqConfig c;
    c.row_width = 64;
    c.sub_dim = 8;
    c.subquantizers = 1;
    c.stages = 2;
    c.bits = 4;
    c.max_iters = 6;
    c.rotate = true;
    c.exact_fallback = true;
    (void)rows;
    return c;
}

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (se == 0.0) ? 0.0 : std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

uint64_t test_fnv1a64(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t get_u32_le(const std::vector<uint8_t> & w, size_t off) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(w[off + static_cast<size_t>(i)]) << (8 * i);
    }
    return v;
}

uint64_t get_u64_le(const std::vector<uint8_t> & w, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(w[off + static_cast<size_t>(i)]) << (8 * i);
    }
    return v;
}

void put_u32_le(std::vector<uint8_t> & w, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        w[off + static_cast<size_t>(i)] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

void put_u64_le(std::vector<uint8_t> & w, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        w[off + static_cast<size_t>(i)] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

void reseal(std::vector<uint8_t> & w) {
    const uint64_t payload_len = get_u64_le(w, 32);
    if (w.size() < 64 + static_cast<size_t>(payload_len) + 32) return;
    uint64_t h = test_fnv1a64(14695981039346656037ULL, w.data(), 40);
    h = test_fnv1a64(h, w.data() + 64, static_cast<size_t>(payload_len));
    put_u64_le(w, 40, h);
    uint8_t digest[32];
    kv_rvq_sha256(w.data(), 64 + static_cast<size_t>(payload_len), digest);
    std::memcpy(w.data() + 64 + static_cast<size_t>(payload_len), digest, 32);
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_config_and_limits() {
    KvRvqConfig c;
    std::string why;
    CHECK(kv_rvq_config_valid(c, &why));
    for (uint32_t d : {4u, 8u, 16u}) {
        c.sub_dim = d;
        c.subquantizers = 1;
        c.rotate = true;
        CHECK(kv_rvq_config_valid(c, &why));
    }
    c.sub_dim = 7;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.sub_dim = 8;
    c.subquantizers = 3; // block_dim 24 not power of two
    c.rotate = true;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.rotate = false;
    CHECK(kv_rvq_config_valid(c, &why));
    c.row_rotate = true;
    CHECK(!kv_rvq_config_valid(c, &why)); // row_rotate requires rotate
    c.rotate = true;
    CHECK(!kv_rvq_config_valid(c, &why)); // padded row 528 is not power-of-two
    c.subquantizers = 1;
    CHECK(kv_rvq_config_valid(c, &why)); // padded row 512 is power-of-two
    c.row_rotate = false;
    c.stages = 0;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.stages = 9;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.stages = 8;
    CHECK(kv_rvq_config_valid(c, &why));
    c.stages = 2;
    c.bits = 0;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.bits = 9;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.bits = 4;
    c.stage_bits = {4, 3};
    CHECK(kv_rvq_config_valid(c, &why));
    c.stage_bits = {4};
    CHECK(!kv_rvq_config_valid(c, &why));
    c.stage_bits = {4, 9};
    CHECK(!kv_rvq_config_valid(c, &why));
    c.stage_bits.clear();
    c.max_iters = 0;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.max_iters = 65;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.max_iters = 10;
    c.tolerance = -1.0;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.tolerance = 0.0;
    c.adaptive_stages = true;
    c.row_max_rel_error = 0.0;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.row_max_rel_error = 0.02;
    CHECK(kv_rvq_config_valid(c, &why));
    c.row_max_rel_error = 1.5;
    CHECK(!kv_rvq_config_valid(c, &why));
    c.row_max_rel_error = 0.02;
    c.adaptive_stages = false;
    c.max_rel_error = -0.1;
    CHECK(!kv_rvq_config_valid(c, &why));

    KvRvqLimits lim;
    CHECK(kv_rvq_limits_valid(lim, &why));
    lim.max_rows = 0;
    CHECK(!kv_rvq_limits_valid(lim, &why));
    lim.max_rows = kKvRvqMaxRows + 1;
    CHECK(!kv_rvq_limits_valid(lim, &why));
    lim = KvRvqLimits{};
    lim.max_wire_bytes = 32;
    CHECK(!kv_rvq_limits_valid(lim, &why));
}

void test_status_tokens() {
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::Ok)) == "OK");
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::EmptyInput)).rfind("NODATA:", 0) == 0);
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::InvalidConfig)).rfind("NODATA:", 0) == 0);
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::ErrorBudgetUnsatisfiable)).rfind("NODATA:", 0) == 0);
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::BadMagic)).rfind("RED:", 0) == 0);
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::ChecksumMismatch)).rfind("RED:", 0) == 0);
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::DigestMismatch)).rfind("RED:", 0) == 0);
    CHECK(std::string(kv_rvq_status_reason(KvRvqStatus::NonFinitePayload)).rfind("RED:", 0) == 0);
}

void test_hash_primitives() {
    CHECK(kv_rvq_sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(kv_rvq_sha256_hex("", 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(kv_rvq_fnv1a64(nullptr, 0) == 14695981039346656037ULL);
    const uint8_t a[] = {'a', 'b', 'c'};
    CHECK(kv_rvq_fnv1a64(a, 3) == test_fnv1a64(14695981039346656037ULL, a, 3));
}

void test_kmeans_deterministic() {
    const uint32_t n = 40, dim = 4;
    std::vector<double> samples(static_cast<size_t>(n) * dim);
    for (uint32_t i = 0; i < n; ++i) {
        const double base = (i % 4) * 3.0;
        for (uint32_t d = 0; d < dim; ++d) {
            samples[static_cast<size_t>(i) * dim + d] = base + 0.1 * std::sin(0.3 * i + d);
        }
    }
    std::vector<double> c1, c2;
    uint32_t it1 = 0, it2 = 0;
    double d1 = 0.0, d2 = 0.0;
    CHECK(kv_rvq_train_kmeans(samples.data(), n, dim, 4, 8, 0.0, 1234, c1, &it1, &d1) ==
          KvRvqStatus::Ok);
    CHECK(kv_rvq_train_kmeans(samples.data(), n, dim, 4, 8, 0.0, 1234, c2, &it2, &d2) ==
          KvRvqStatus::Ok);
    CHECK(c1 == c2);
    CHECK(it1 == it2);
    CHECK(d1 == d2);
    CHECK(c1.size() == 4 * dim);
    CHECK(std::isfinite(d1) && d1 >= 0.0);
    CHECK(kv_rvq_train_kmeans(samples.data(), n, dim, 0, 8, 0.0, 1, c1) ==
          KvRvqStatus::InvalidArgument);
    CHECK(kv_rvq_train_kmeans(samples.data(), n, dim, 41, 8, 0.0, 1, c1) ==
          KvRvqStatus::InsufficientTraining);
    CHECK(kv_rvq_train_kmeans(samples.data(), n, dim, 2, 0, 0.0, 1, c1) ==
          KvRvqStatus::InvalidArgument);
    std::vector<double> bad(static_cast<size_t>(n) * dim, 0.0);
    bad[3] = std::numeric_limits<double>::quiet_NaN();
    CHECK(kv_rvq_train_kmeans(bad.data(), n, dim, 2, 8, 0.0, 1, c1) ==
          KvRvqStatus::NonFiniteInput);
}

void test_roundtrip_and_determinism() {
    const uint32_t rows = 22, width = 64;
    const std::vector<float> data = make_structured(rows, width);
    const std::vector<uint32_t> dims = {4u, 8u, 16u};
    for (uint32_t d : dims) {
        for (uint32_t q : {1u, 2u, 4u}) {
            KvRvqConfig cfg;
            cfg.row_width = width;
            cfg.sub_dim = d;
            cfg.subquantizers = q;
            cfg.stages = 2;
            cfg.bits = 4;
            cfg.max_iters = 5;
            cfg.rotate = true;
            cfg.exact_fallback = true;
            std::vector<uint8_t> w1, w2;
            KvRvqStats st1, st2;
            CHECK(kv_rvq_encode(data.data(), data.size(), cfg, w1, &st1) == KvRvqStatus::Ok);
            CHECK(kv_rvq_encode(data.data(), data.size(), cfg, w2, &st2) == KvRvqStatus::Ok);
            CHECK(w1 == w2);
            CHECK(st1.rel_frobenius_error == st2.rel_frobenius_error);
            CHECK(w1.size() >= kKvRvqMinWireBytes);
            CHECK(st1.wire_bytes == w1.size());
            CHECK(st1.raw_bytes == data.size() * 4ull);
            CHECK(st1.payload_bytes == w1.size() - kKvRvqMinWireBytes);
            std::vector<float> out;
            KvRvqStats dst;
            CHECK(kv_rvq_decode(w1.data(), w1.size(), out, &dst) == KvRvqStatus::Ok);
            CHECK(out.size() == data.size());
            const double rel = rel_frobenius(data, out);
            CHECK(std::fabs(rel - st1.rel_frobenius_error) < 1e-12);
            CHECK(rel < 0.60 || st1.lossless);
            CHECK(dst.status == KvRvqStatus::Ok);
            CHECK(dst.rows == rows && dst.row_width == width);
            CHECK(dst.wire_bytes == w1.size());
        }
    }
}

void test_lossless_and_zero_fallback() {
    const uint32_t rows = 5, width = 32;
    const std::vector<float> data = make_gaussian(rows, width);
    KvRvqConfig cfg;
    cfg.row_width = width;
    cfg.sub_dim = 8;
    cfg.subquantizers = 1;
    cfg.stages = 2;
    cfg.bits = 4;
    cfg.max_iters = 4;
    cfg.force_lossless = true;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    CHECK(st.lossless);
    CHECK(!st.exact_fallback);
    CHECK(st.raw_rows == rows);
    CHECK(st.rel_frobenius_error == 0.0);
    CHECK(st.wire_bytes == kKvRvqMinWireBytes + data.size() * 4ull);
    CHECK((wire[6] & 0x02u) != 0);
    std::vector<float> out;
    CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr) == KvRvqStatus::Ok);
    CHECK(out.size() == data.size());
    CHECK(std::memcmp(out.data(), data.data(), data.size() * sizeof(float)) == 0);

    // All-zero matrix: per-row scale is zero and reconstruction is exact zeros.
    const std::vector<float> zeros = make_zeros(4, 32);
    cfg.force_lossless = false;
    cfg.exact_fallback = true;
    std::vector<uint8_t> zw;
    KvRvqStats zs;
    CHECK(kv_rvq_encode(zeros.data(), zeros.size(), cfg, zw, &zs) == KvRvqStatus::Ok);
    CHECK(kv_rvq_decode(zw.data(), zw.size(), out, nullptr) == KvRvqStatus::Ok);
    bool all_zero = true;
    for (float f : out) if (f != 0.0f) all_zero = false;
    CHECK(all_zero);
    CHECK(zs.rel_frobenius_error == 0.0);
}

void test_exact_fallback_policy() {
    // Tiny rows with high bits trigger per-row raw fallback.
    const uint32_t rows = 4, width = 16;
    const std::vector<float> data = make_structured(rows, width);
    KvRvqConfig cfg;
    cfg.row_width = width;
    cfg.sub_dim = 8;
    cfg.subquantizers = 1; // block_dim 8, 2 blocks per row
    cfg.stages = 4;
    cfg.bits = 8;
    cfg.max_iters = 4;
    cfg.rotate = true;
    cfg.exact_fallback = true;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    CHECK(st.lossless || st.raw_rows > 0);
    CHECK(st.exact_fallback);
    std::vector<float> out;
    CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr) == KvRvqStatus::Ok);
    CHECK(std::memcmp(out.data(), data.data(), data.size() * sizeof(float)) == 0);

    // With exact_fallback disabled, the encoder must not silently store raw.
    cfg.exact_fallback = false;
    std::vector<uint8_t> wire2;
    KvRvqStats st2;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire2, &st2) == KvRvqStatus::Ok);
    CHECK(!st2.lossless);
    CHECK(st2.raw_rows == 0);
    CHECK(wire2.size() >= kKvRvqMinWireBytes);
    CHECK(kv_rvq_decode(wire2.data(), wire2.size(), out, nullptr) == KvRvqStatus::Ok);

    // Global error budget: with exact fallback -> raw exact; without -> typed error.
    const std::vector<float> structured = make_structured(8, 64);
    KvRvqConfig tight = base_cfg(8);
    tight.max_rel_error = 1e-9;
    tight.exact_fallback = true;
    std::vector<uint8_t> fw;
    KvRvqStats fs;
    CHECK(kv_rvq_encode(structured.data(), structured.size(), tight, fw, &fs) ==
          KvRvqStatus::Ok);
    CHECK(fs.lossless);
    CHECK(fs.exact_fallback);
    CHECK(kv_rvq_decode(fw.data(), fw.size(), out, nullptr) == KvRvqStatus::Ok);
    CHECK(rel_frobenius(structured, out) == 0.0);
    tight.exact_fallback = false;
    CHECK(kv_rvq_encode(structured.data(), structured.size(), tight, fw, &fs) ==
          KvRvqStatus::ErrorBudgetUnsatisfiable);
    CHECK(fw.empty());
    CHECK(std::string(kv_rvq_status_reason(fs.status)) == "NODATA:error-budget-unsatisfiable");
}

void test_adaptive_stages_and_stage_bits() {
    const uint32_t rows = 12, width = 64;
    const std::vector<float> data = make_structured(rows, width);
    KvRvqConfig cfg;
    cfg.row_width = width;
    cfg.sub_dim = 4;
    cfg.subquantizers = 1;
    cfg.stages = 8;
    cfg.bits = 4;
    cfg.max_iters = 6;
    cfg.rotate = true;
    cfg.adaptive_stages = true;
    cfg.row_max_rel_error = 0.05;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    CHECK(st.adaptive_stages);
    CHECK(st.stages == 8);
    CHECK(st.stage_cb_bits[0] == 4);
    uint32_t hist_sum = 0;
    for (uint32_t h = 0; h < 9; ++h) hist_sum += st.stage_histogram[h];
    CHECK(hist_sum == rows);
    std::vector<float> out;
    CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr) == KvRvqStatus::Ok);
    CHECK(rel_frobenius(data, out) <= 0.10);

    // Per-stage bit allocation is carried and honoured.
    KvRvqConfig custom = cfg;
    custom.adaptive_stages = false;
    custom.stages = 3;
    custom.stage_bits = {4, 3, 2};
    std::vector<uint8_t> cw;
    KvRvqStats cst;
    CHECK(kv_rvq_encode(data.data(), data.size(), custom, cw, &cst) == KvRvqStatus::Ok);
    CHECK(cst.stages == 3);
    CHECK(cst.stage_cb_bits[0] == 4 && cst.stage_cb_bits[1] == 3 && cst.stage_cb_bits[2] == 2);
    CHECK(kv_rvq_decode(cw.data(), cw.size(), out, nullptr) == KvRvqStatus::Ok);

    // Tiny per-row target should not silently lie when fallback is off.
    KvRvqConfig strict = cfg;
    strict.row_max_rel_error = 1e-12;
    strict.exact_fallback = false;
    std::vector<uint8_t> sw;
    KvRvqStats ss;
    CHECK(kv_rvq_encode(data.data(), data.size(), strict, sw, &ss) ==
          KvRvqStatus::ErrorBudgetUnsatisfiable);
    CHECK(sw.empty());
}

void test_adaptive_stages_gives_sparse_rows_fewer_stages() {
    // Build rows with very different complexity: row 0 constant (easy), row 1 noise.
    const uint32_t rows = 2, width = 64;
    std::vector<float> data(static_cast<size_t>(rows) * width, 0.0f);
    for (uint32_t d = 0; d < width; ++d) data[d] = 1.0f;
    for (uint32_t d = 0; d < width; ++d) data[width + d] = next_gauss();
    KvRvqConfig cfg = base_cfg(rows);
    cfg.sub_dim = 4;
    cfg.stages = 8;
    cfg.bits = 4;
    cfg.max_iters = 6;
    cfg.adaptive_stages = true;
    cfg.row_max_rel_error = 0.20;
    cfg.exact_fallback = true;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    std::vector<float> out;
    CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr) == KvRvqStatus::Ok);
    // Row 0 constant is easy to quantize exactly with one centroid when normalized.
    CHECK(st.stage_histogram[1] >= 1 || st.raw_rows >= 1);
}

void test_synthetic_distribution_fixtures() {
    const uint32_t rows = 8, width = 64;
    struct Fixture {
        const char * name;
        std::vector<float> data;
    };
    Fixture fixtures[] = {
        {"gaussian", make_gaussian(rows, width)},
        {"laplace", make_laplace(rows, width, 0.7)},
        {"outlier", make_outlier(rows, width)},
        {"structured", make_structured(rows, width)},
    };
    for (const Fixture & f : fixtures) {
        KvRvqConfig cfg = base_cfg(rows);
        cfg.stages = 2;
        cfg.bits = 3;
        cfg.max_iters = 5;
        std::vector<uint8_t> wire;
        KvRvqStats st;
        CHECK(kv_rvq_encode(f.data.data(), f.data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
        std::vector<float> out;
        CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr) == KvRvqStatus::Ok);
        CHECK(out.size() == f.data.size());
        const double rel = rel_frobenius(f.data, out);
        CHECK(std::fabs(rel - st.rel_frobenius_error) < 1e-12);
        CHECK(std::isfinite(rel) && rel >= 0.0);
        CHECK(st.wire_bytes == wire.size());
    }
    // More residual stages should not increase reconstruction error for the
    // same training/seed on structured data (RVQ refinement monotonicity).
    const std::vector<float> structured = make_structured(rows, width);
    KvRvqConfig c1 = base_cfg(rows);
    c1.stages = 1;
    c1.bits = 3;
    c1.max_iters = 6;
    KvRvqConfig c3 = c1;
    c3.stages = 3;
    std::vector<uint8_t> w1, w3;
    KvRvqStats st1, st3;
    CHECK(kv_rvq_encode(structured.data(), structured.size(), c1, w1, &st1) == KvRvqStatus::Ok);
    CHECK(kv_rvq_encode(structured.data(), structured.size(), c3, w3, &st3) == KvRvqStatus::Ok);
    CHECK(st3.rel_frobenius_error <= st1.rel_frobenius_error + 1e-6);
}

void test_estimate_and_select_config() {
    const uint32_t rows = 8, width = 64;
    const std::vector<float> data = make_structured(rows, width);
    KvRvqConfig cfg = base_cfg(rows);
    uint64_t cb = 0, cd = 0, wb = 0;
    CHECK(kv_rvq_estimate_bytes(cfg, rows, cb, cd, wb) == KvRvqStatus::Ok);
    const uint32_t tag_bits = 1u + (cfg.adaptive_stages ? 3u : 0u);
    CHECK(cb > 0 && cd > 0 && wb == kKvRvqMinWireBytes + cb + cd + rows * 4ull +
          ((rows * tag_bits + 7ull) / 8ull));
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    CHECK(st.wire_bytes == wb);
    CHECK(st.codebook_bytes == cb);
    CHECK(st.code_bytes == cd);

    KvRvqSearchSpace space;
    space.stages = {2, 4, 8};
    space.bits = {3, 4};
    space.sub_dims = {4};
    space.subquantizers = {1};
    space.rotate = {0, 1};
    KvRvqBudget budget;
    budget.max_rel_error = 0.06;
    budget.max_wire_bytes = wb * 4;
    KvRvqConfig chosen;
    std::vector<uint8_t> swire;
    KvRvqStats sst;
    const KvRvqStatus sel = kv_rvq_select_config(data.data(), data.size(), cfg, space,
                                                 budget, chosen, swire, &sst);
    CHECK(sel == KvRvqStatus::Ok);
    if (sel == KvRvqStatus::Ok) {
        CHECK(sst.rel_frobenius_error <= budget.max_rel_error);
        CHECK(swire.size() <= budget.max_wire_bytes);
        CHECK(!sst.exact_fallback);
        CHECK(chosen.adaptive_stages == cfg.adaptive_stages);
        CHECK(!swire.empty());
        std::vector<float> out;
        CHECK(kv_rvq_decode(swire.data(), swire.size(), out, nullptr) == KvRvqStatus::Ok);
        CHECK(rel_frobenius(data, out) == sst.rel_frobenius_error);
    }
    KvRvqBudget impossible = budget;
    impossible.max_rel_error = 1e-15;
    impossible.max_wire_bytes = 40;
    KvRvqConfig ch2;
    std::vector<uint8_t> w2;
    KvRvqStats s2;
    CHECK(kv_rvq_select_config(data.data(), data.size(), cfg, space, impossible, ch2, w2, &s2) ==
          KvRvqStatus::ErrorBudgetUnsatisfiable);
    CHECK(w2.empty());

    KvRvqSearchSpace pat;
    pat.stages = {2};
    pat.stage_bit_patterns.push_back({2, 4});
    KvRvqBudget any;
    KvRvqConfig ch3;
    std::vector<uint8_t> w3;
    CHECK(kv_rvq_select_config(data.data(), data.size(), cfg, pat, any, ch3, w3, nullptr) ==
          KvRvqStatus::Ok);
    CHECK(ch3.stage_bits.size() == 2);
}

void test_error_inputs() {
    const uint32_t rows = 4, width = 32;
    const std::vector<float> data = make_structured(rows, width);
    KvRvqConfig cfg = base_cfg(rows);
    cfg.row_width = width;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(nullptr, rows * width, cfg, wire, &st) == KvRvqStatus::InvalidArgument);
    CHECK(kv_rvq_encode(data.data(), 0, cfg, wire, &st) == KvRvqStatus::EmptyInput);
    CHECK(kv_rvq_encode(data.data(), data.size() - 1, cfg, wire, &st) ==
          KvRvqStatus::ShapeMismatch);
    std::vector<float> bad = data;
    bad[7] = std::numeric_limits<float>::infinity();
    CHECK(kv_rvq_encode(bad.data(), bad.size(), cfg, wire, &st) == KvRvqStatus::NonFiniteInput);
    bad[7] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_rvq_encode(bad.data(), bad.size(), cfg, wire, &st) == KvRvqStatus::NonFiniteInput);
    KvRvqConfig badcfg = cfg;
    badcfg.sub_dim = 5;
    CHECK(kv_rvq_encode(data.data(), data.size(), badcfg, wire, &st) == KvRvqStatus::InvalidConfig);
    CHECK(wire.empty());
    std::vector<float> out;
    CHECK(kv_rvq_decode(nullptr, 0, out, &st) == KvRvqStatus::EmptyInput);
    CHECK(st.status == KvRvqStatus::EmptyInput);
}

void test_tamper_truncation_and_guards() {
    const uint32_t rows = 8, width = 64;
    const std::vector<float> data = make_structured(rows, width);
    KvRvqConfig cfg = base_cfg(rows);
    cfg.stages = 2;
    cfg.bits = 3;
    cfg.max_iters = 5;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    CHECK(!wire.empty());
    std::vector<float> out;

    // magic
    {
        auto w = wire;
        w[0] ^= 0x20;
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::BadMagic);
        CHECK(out.empty());
    }
    // version
    {
        auto w = wire;
        w[4] = 2;
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::UnsupportedVersion);
    }
    // reserved flags / header reserved bytes
    {
        auto w = wire;
        w[6] |= 0x80;
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::MalformedHeader);
        w = wire;
        w[50] = 1;
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::MalformedHeader);
    }
    // payload length mismatch: truncated/trailing
    {
        auto w = wire;
        w.resize(w.size() - 1);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::TruncatedWire);
        w = wire;
        w.push_back(0);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::TrailingData);
        w = wire;
        put_u64_le(w, 32, get_u64_le(w, 32) + 4);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::TruncatedWire);
    }
    // payload bit flip -> checksum
    {
        auto w = wire;
        w[64 + 5] ^= 0x01;
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::ChecksumMismatch);
        // reseal checksum only -> SHA mismatch
        const uint64_t payload_len = get_u64_le(w, 32);
        uint64_t h = test_fnv1a64(14695981039346656037ULL, w.data(), 40);
        h = test_fnv1a64(h, w.data() + 64, static_cast<size_t>(payload_len));
        put_u64_le(w, 40, h);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::DigestMismatch);
        // full reseal passes again (sanity of the tamper helper)
        reseal(w);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::Ok);
    }
    // non-finite binary16 codebook entry rejected even when fully resealed
    {
        auto w = wire;
        const uint16_t nan_bits = 0x7e00;
        w[64] = static_cast<uint8_t>(nan_bits & 0xff);
        w[65] = static_cast<uint8_t>(nan_bits >> 8);
        reseal(w);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::MalformedPayload);
    }
    // negative row scale rejected (first non-raw row; find scale offset)
    {
        auto w = wire;
        const uint64_t payload_len = get_u64_le(w, 32);
        uint64_t cb_bytes = 0;
        const uint32_t stages = w[7];
        const uint32_t sbp = static_cast<uint32_t>(w[24]) |
                             (static_cast<uint32_t>(w[25]) << 8) |
                             (static_cast<uint32_t>(w[26]) << 16) |
                             (static_cast<uint32_t>(w[27]) << 24);
        for (uint32_t s = 0; s < stages; ++s) {
            const uint32_t sb = (sbp >> (4 * s)) & 0x0fu;
            const uint32_t cs = (sb >= 1 && sb <= 8) ? (1u << sb) : 0u;
            const uint32_t subq = static_cast<uint32_t>(w[18] | (w[19] << 8));
            const uint32_t subdim = static_cast<uint32_t>(w[16] | (w[17] << 8));
            cb_bytes += static_cast<uint64_t>(subq) * cs * subdim * 2ull;
        }
        const uint32_t rows_w = static_cast<uint32_t>(get_u32_le(w, 12));
        const uint32_t tag_bits = (w[6] & 0x04u) ? 4u : 1u;
        const uint64_t tag_bytes = (static_cast<uint64_t>(rows_w) * tag_bits + 7ull) / 8ull;
        const size_t scale_off = 64 + static_cast<size_t>(cb_bytes + tag_bytes);
        CHECK(scale_off + 4 <= w.size());
        // 0xbf800000 = -1.0f
        put_u32_le(w, scale_off, 0xbf800000u);
        reseal(w);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::MalformedPayload);
        (void)payload_len;
    }
    // Non-canonical row tag: raw flag set when header has_raw_rows=0
    {
        auto w = wire;
        const uint64_t payload_len = get_u64_le(w, 32);
        uint64_t cb_bytes = 0;
        const uint32_t stages = w[7];
        const uint32_t sbp = static_cast<uint32_t>(w[24]) |
                             (static_cast<uint32_t>(w[25]) << 8) |
                             (static_cast<uint32_t>(w[26]) << 16) |
                             (static_cast<uint32_t>(w[27]) << 24);
        for (uint32_t s = 0; s < stages; ++s) {
            const uint32_t sb = (sbp >> (4 * s)) & 0x0fu;
            const uint32_t cs = (sb >= 1 && sb <= 8) ? (1u << sb) : 0u;
            const uint32_t subq = static_cast<uint32_t>(w[18] | (w[19] << 8));
            const uint32_t subdim = static_cast<uint32_t>(w[16] | (w[17] << 8));
            cb_bytes += static_cast<uint64_t>(subq) * cs * subdim * 2ull;
        }
        // Flip first tag's raw bit; this changes bit counts downstream too, but
        // the tag/flag consistency check fires first.
        w[64 + static_cast<size_t>(cb_bytes)] |= 0x01u;
        reseal(w);
        CHECK(kv_rvq_decode(w.data(), w.size(), out) == KvRvqStatus::NonCanonical);
        (void)payload_len;
    }
    // Decode limits
    {
        KvRvqLimits lim;
        lim.max_rows = rows - 1;
        CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr, lim) ==
              KvRvqStatus::DecodeLimit);
        lim = KvRvqLimits{};
        lim.max_wire_bytes = wire.size() - 1;
        CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr, lim) ==
              KvRvqStatus::DecodeLimit);
        lim = KvRvqLimits{};
        lim.max_elements = data.size() - 1;
        CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr, lim) ==
              KvRvqStatus::DecodeLimit);
    }
    // Lossless lane: non-finite payload rejected when resealed
    {
        KvRvqConfig lc = cfg;
        lc.force_lossless = true;
        std::vector<uint8_t> lw;
        CHECK(kv_rvq_encode(data.data(), data.size(), lc, lw, nullptr) == KvRvqStatus::Ok);
        put_u32_le(lw, 64, 0x7fc00000u); // NaN
        reseal(lw);
        CHECK(kv_rvq_decode(lw.data(), lw.size(), out) == KvRvqStatus::NonFinitePayload);
        // Lossless header with non-zero stages is malformed (resealed header)
        std::vector<uint8_t> lw2;
        CHECK(kv_rvq_encode(data.data(), data.size(), lc, lw2, nullptr) == KvRvqStatus::Ok);
        lw2[7] = 1;
        reseal(lw2);
        CHECK(kv_rvq_decode(lw2.data(), lw2.size(), out) == KvRvqStatus::MalformedHeader);
    }
}

void test_receipt_and_stats() {
    const uint32_t rows = 8, width = 64;
    const std::vector<float> data = make_structured(rows, width);
    KvRvqConfig cfg = base_cfg(rows);
    cfg.stages = 2;
    cfg.bits = 4;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    KvRvqReceipt r = kv_rvq_receipt(wire, st);
    CHECK(r.wire_sha256 == kv_rvq_sha256_hex(wire.data(), wire.size()));
    CHECK(r.wire_sha256.size() == 64);
    CHECK(r.canonical.find("kvrvq-receipt/v1") == 0);
    CHECK(r.canonical.find(r.wire_sha256) != std::string::npos);
    CHECK(r.receipt_sha256 == kv_rvq_sha256_hex(r.canonical.data(), r.canonical.size()));
    CHECK(r.receipt_sha256.size() == 64);
    CHECK(r.rows == rows && r.row_width == width);
    CHECK(r.wire_bytes == wire.size());
    CHECK(r.raw_bytes == data.size() * 4ull);
    CHECK(kv_rvq_receipt_canonical(r) == r.canonical);
    KvRvqReceipt r2 = kv_rvq_receipt(wire, st);
    CHECK(r2.canonical == r.canonical);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    // Decode stats agree on wire facts.
    std::vector<float> out;
    KvRvqStats ds;
    CHECK(kv_rvq_decode(wire.data(), wire.size(), out, &ds) == KvRvqStatus::Ok);
    CHECK(ds.rows == st.rows && ds.row_width == st.row_width);
    CHECK(ds.wire_bytes == st.wire_bytes && ds.payload_bytes == st.payload_bytes);
    CHECK(ds.codebook_bytes == st.codebook_bytes && ds.code_bytes == st.code_bytes);
    CHECK(ds.scale_bytes == st.scale_bytes && ds.raw_rows == st.raw_rows);
    CHECK(ds.stage_cb_size[0] == st.stage_cb_size[0]);
}

void test_negative_codebook_overhead() {
    // Finite small random block: high-bit RVQ codebook overhead makes wire not
    // smaller than raw, so exact fallback fires (honest negative).
    const uint32_t rows = 2, width = 16;
    std::vector<float> data(static_cast<size_t>(rows) * width);
    for (float & x : data) x = next_val(-1.0f, 1.0f);
    KvRvqConfig cfg;
    cfg.row_width = width;
    cfg.sub_dim = 8;
    cfg.subquantizers = 1;
    cfg.stages = 3;
    cfg.bits = 5;
    cfg.max_iters = 3;
    cfg.exact_fallback = true;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(data.data(), data.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    CHECK(st.lossless || st.raw_rows > 0);
    if (st.lossless) {
        CHECK(st.wire_bytes == kKvRvqMinWireBytes + data.size() * 4ull);
        CHECK(st.exact_fallback);
    }
}

// Optional read-only R214 captured KV fixture loader (KVEX0001).
bool load_r214_first_layer_k(std::vector<float> & out_k, uint32_t & rows, uint32_t & cols,
                             std::string & sha_hex, uint64_t & file_bytes) {
    const char * path = "/tmp/opencode/r214/capture/kv_extract.bin";
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
    if (raw.size() < 8 + 7 * 4) return false;
    file_bytes = raw.size();
    sha_hex = kv_rvq_sha256_hex(raw.data(), raw.size());
    if (std::memcmp(raw.data(), "KVEX0001", 8) != 0) return false;
    size_t off = 8;
    auto rd32 = [&](uint32_t & v) -> bool {
        if (off + 4 > raw.size()) return false;
        v = static_cast<uint32_t>(raw[off]) | (static_cast<uint32_t>(raw[off + 1]) << 8) |
            (static_cast<uint32_t>(raw[off + 2]) << 16) |
            (static_cast<uint32_t>(raw[off + 3]) << 24);
        off += 4;
        return true;
    };
    uint32_t hdr[7] = {0};
    for (int i = 0; i < 7; ++i) if (!rd32(hdr[i])) return false;
    if (hdr[0] != 1 || hdr[1] == 0 || hdr[4] == 0) return false;
    uint32_t slot = 0, r = 0, c = 0;
    if (!rd32(slot) || !rd32(r) || !rd32(c)) return false;
    const uint64_t n = static_cast<uint64_t>(r) * c;
    if (n == 0 || off + n * 4 > raw.size()) return false;
    out_k.resize(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t bits = static_cast<uint32_t>(raw[off]) |
                        (static_cast<uint32_t>(raw[off + 1]) << 8) |
                        (static_cast<uint32_t>(raw[off + 2]) << 16) |
                        (static_cast<uint32_t>(raw[off + 3]) << 24);
        off += 4;
        std::memcpy(&out_k[static_cast<size_t>(i)], &bits, 4);
    }
    rows = r;
    cols = c;
    return true;
}

void test_optional_captured_fixture() {
    std::vector<float> k;
    uint32_t rows = 0, cols = 0;
    std::string sha;
    uint64_t bytes = 0;
    if (!load_r214_first_layer_k(k, rows, cols, sha, bytes)) {
        std::printf("capture_read_only NODATA:r214-extract-absent\n");
        return;
    }
    CHECK(sha == "d6944cc6f30c67f3c2720cb641ef05f6ada1a88e237e0cc860624febf0962cdf");
    CHECK(bytes == 540780);
    KvRvqConfig cfg;
    cfg.row_width = cols;
    cfg.sub_dim = 4;
    cfg.subquantizers = 1;
    cfg.stages = 8;
    cfg.bits = 4;
    cfg.max_iters = 8;
    cfg.rotate = true;
    cfg.exact_fallback = true;
    std::vector<uint8_t> wire;
    KvRvqStats st;
    CHECK(kv_rvq_encode(k.data(), k.size(), cfg, wire, &st) == KvRvqStatus::Ok);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.rel_frobenius_error < 0.08);
    std::vector<float> out;
    CHECK(kv_rvq_decode(wire.data(), wire.size(), out, nullptr) == KvRvqStatus::Ok);
    CHECK(out.size() == k.size());
    CHECK(std::fabs(rel_frobenius(k, out) - st.rel_frobenius_error) < 1e-12);
    std::printf("capture_read_only sha256=%s bytes=%llu rel_frobenius=%.6f wire_bytes=%llu\n",
                sha.c_str(), static_cast<unsigned long long>(bytes),
                st.rel_frobenius_error,
                static_cast<unsigned long long>(st.wire_bytes));
}

} // namespace

int main() {
    test_config_and_limits();
    test_status_tokens();
    test_hash_primitives();
    test_kmeans_deterministic();
    test_roundtrip_and_determinism();
    test_lossless_and_zero_fallback();
    test_exact_fallback_policy();
    test_adaptive_stages_and_stage_bits();
    test_adaptive_stages_gives_sparse_rows_fewer_stages();
    test_synthetic_distribution_fixtures();
    test_estimate_and_select_config();
    test_error_inputs();
    test_tamper_truncation_and_guards();
    test_receipt_and_stats();
    test_negative_codebook_overhead();
    test_optional_captured_fixture();

    if (g_tr.failed == 0) {
        std::printf("PASS kv_rvq_codec checks=%d\n", g_tr.passed);
        return 0;
    }
    std::printf("FAIL kv_rvq_codec passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return 1;
}
