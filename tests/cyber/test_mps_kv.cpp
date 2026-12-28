// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module mps_kv; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the classical low-rank / MPS KV codec.
// Zero external test framework dependencies.

#include "cyber_llama/mps_kv.hpp"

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

    void check(bool cond, const char * expr, const char * file, int line, const std::string & msg = "") {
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

using cyber_llama::mps::MpsKvConfig;
using cyber_llama::mps::MpsKvStats;

// Deterministic LCG for test data (independent of module RNG).
uint64_t g_lcg = 0x123456789ABCDEF0ULL;
float next_val(float lo, float hi) {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

std::vector<float> make_lowrank(uint32_t tokens, uint32_t dim, uint32_t true_rank,
                                const std::vector<float> & svals) {
    std::vector<float> left(tokens * true_rank);
    std::vector<float> right(true_rank * dim);
    for (float & v : left)  v = next_val(-1.0f, 1.0f);
    for (float & v : right) v = next_val(-1.0f, 1.0f);
    std::vector<float> a(tokens * dim, 0.0f);
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < true_rank; ++k) {
                const double rl = static_cast<double>(left[i * true_rank + k]) * svals[k];
                s += rl * static_cast<double>(right[k * dim + j]);
            }
            a[i * dim + j] = static_cast<float>(s);
        }
    }
    return a;
}

std::vector<float> make_dense(uint32_t tokens, uint32_t dim) {
    std::vector<float> a(tokens * dim);
    for (float & v : a) v = next_val(-1.0f, 1.0f);
    return a;
}

double frob_error(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

void test_config_and_tag() {
    std::printf("[SECTION] config_and_execution_class\n");

    MpsKvConfig cfg;
    CHECK(cyber_llama::mps::mps_kv_config_valid(cfg));
    CHECK(std::strcmp(cyber_llama::mps::mps_kv_execution_class(), "CLASSICAL-ANALOG:tt-svd-kv") == 0);

    cfg.max_rank = 0;
    CHECK(!cyber_llama::mps::mps_kv_config_valid(cfg));
    cfg = MpsKvConfig{};
    cfg.max_rel_error = 0.5;
    cfg.max_rel_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(!cyber_llama::mps::mps_kv_config_valid(cfg));
    cfg = MpsKvConfig{};
    cfg.max_rel_error = 1.5;
    CHECK(!cyber_llama::mps::mps_kv_config_valid(cfg));
    cfg = MpsKvConfig{};
    cfg.power_iters = 0;
    CHECK(!cyber_llama::mps::mps_kv_config_valid(cfg));
    cfg = MpsKvConfig{};
    cfg.max_rank = 2000;
    CHECK(!cyber_llama::mps::mps_kv_config_valid(cfg));
}

void test_lowrank_exact() {
    std::printf("[SECTION] lowrank_exact\n");

    const uint32_t tokens = 16, dim = 12;
    const std::vector<float> svals = { 6.0f, 4.0f, 2.5f };
    const std::vector<float> a = make_lowrank(tokens, dim, 3, svals);

    MpsKvConfig cfg;
    cfg.max_rank = 4;
    cfg.max_rel_error = 1e-3;
    cfg.power_iters = 48;

    std::vector<uint8_t> wire;
    MpsKvStats st;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, cfg, wire, &st) == 0);
    CHECK(st.tokens == tokens && st.dim == dim);
    CHECK(st.bound_ok);
    CHECK(!st.lossless);
    CHECK(st.rank_used == 3);
    CHECK(st.rel_frobenius_error <= cfg.max_rel_error);
    CHECK(st.rel_frobenius_error < 1e-3);
    CHECK_MSG(st.compression_ratio > 1.0, "low-rank compression should beat raw size");

    std::vector<float> out;
    uint32_t ot = 0, od = 0;
    MpsKvStats dst;
    CHECK(cyber_llama::mps::mps_kv_decompress(wire.data(), wire.size(), out, &ot, &od, &dst) == 0);
    CHECK(ot == tokens && od == dim);
    CHECK(out.size() == a.size());
    CHECK(dst.rank_used == st.rank_used);
    CHECK(!dst.lossless);
    CHECK(dst.bound_ok);

    const double actual = frob_error(a, out);
    CHECK_MSG(std::fabs(actual - st.rel_frobenius_error) < 1e-4, "reported error must match decode");
    CHECK(actual <= cfg.max_rel_error);
}

void test_dense_bound_and_reported_error() {
    std::printf("[SECTION] dense_bound_reported_error\n");

    const uint32_t tokens = 24, dim = 16;
    const std::vector<float> a = make_dense(tokens, dim);

    MpsKvConfig cfg;
    cfg.max_rank = 6;
    cfg.max_rel_error = 0.6;
    cfg.power_iters = 24;

    std::vector<uint8_t> wire;
    MpsKvStats st;
    const int32_t rc = cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, cfg, wire, &st);
    CHECK(rc == 0);
    if (rc == 0) {
        CHECK(st.bound_ok);
        CHECK(!st.lossless);
        CHECK(st.rank_used >= 1 && st.rank_used <= cfg.max_rank);
        CHECK(st.rel_frobenius_error <= cfg.max_rel_error + 1e-12);
        CHECK(std::isfinite(st.rel_frobenius_error));

        std::vector<float> out;
        uint32_t ot = 0, od = 0;
        CHECK(cyber_llama::mps::mps_kv_decompress(wire.data(), wire.size(), out, &ot, &od, nullptr) == 0);
        CHECK(out.size() == a.size());
        for (float v : out) CHECK(std::isfinite(v));
        const double actual = frob_error(a, out);
        CHECK_MSG(std::fabs(actual - st.rel_frobenius_error) < 1e-4,
                  "reported error must equal decode error");
    }

    // Tighter tolerance than rank cap can meet must fail closed (no silent exceed).
    MpsKvConfig tight;
    tight.max_rank = 1;
    tight.max_rel_error = 0.001;
    tight.lossless_fallback = false;
    std::vector<uint8_t> bad_wire;
    MpsKvStats bad_st;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, tight, bad_wire, &bad_st) < 0);
    CHECK(bad_wire.empty());
    CHECK(!bad_st.bound_ok);
    CHECK(bad_st.rank_used == 1);
    CHECK(bad_st.rel_frobenius_error > tight.max_rel_error);
}

void test_cut_wire_max_rank() {
    std::printf("[SECTION] cut_wire_max_rank\n");

    const uint32_t tokens = 12, dim = 10;
    const std::vector<float> svals = { 5.0f, 3.0f, 1.5f };
    const std::vector<float> a = make_lowrank(tokens, dim, 3, svals);

    MpsKvConfig hi;
    hi.max_rank = 4;
    hi.max_rel_error = 1e-3;
    hi.power_iters = 48;

    MpsKvConfig lo = hi;
    lo.max_rank = 1;

    std::vector<uint8_t> whi, wlo;
    MpsKvStats shi, slo;
    const int32_t rc_hi = cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, hi, whi, &shi);
    const int32_t rc_lo = cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, lo, wlo, &slo);

    CHECK(rc_hi == 0);
    CHECK(shi.rank_used == 3);
    CHECK(shi.rel_frobenius_error < 1e-3);

    // Rank cap 1 cannot meet the same bound: cut-wire changes outcome + error.
    CHECK(rc_lo < 0);
    CHECK(slo.rel_frobenius_error > 1e-2);
    CHECK_MSG(slo.rel_frobenius_error > shi.rel_frobenius_error * 100.0,
              "rank-1 truncation must be far less accurate than rank-3");
}

void test_determinism() {
    std::printf("[SECTION] determinism\n");

    const uint32_t tokens = 20, dim = 14;
    const std::vector<float> a = make_dense(tokens, dim);

    MpsKvConfig cfg;
    cfg.max_rank = 8;
    cfg.max_rel_error = 0.5;
    cfg.power_iters = 20;
    cfg.seed = 0xCAFEBABE12345678ULL;

    std::vector<uint8_t> w1, w2, w3;
    MpsKvStats s1, s2, s3;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, cfg, w1, &s1) == 0);
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, cfg, w2, &s2) == 0);
    CHECK(w1.size() == w2.size());
    CHECK(w1 == w2);
    CHECK(s1.rank_used == s2.rank_used);
    CHECK(s1.rel_frobenius_error == s2.rel_frobenius_error);

    MpsKvConfig other = cfg;
    other.seed = cfg.seed ^ 0x1ULL;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, other, w3, &s3) == 0);
    std::vector<float> o1, o3;
    const bool d1 = cyber_llama::mps::mps_kv_decompress(w1.data(), w1.size(), o1, nullptr, nullptr, nullptr) == 0;
    const bool d3 = cyber_llama::mps::mps_kv_decompress(w3.data(), w3.size(), o3, nullptr, nullptr, nullptr) == 0;
    CHECK(d1);
    CHECK(d3);
    if (d1 && o1.size() == a.size()) {
        CHECK(frob_error(a, o1) <= cfg.max_rel_error + 1e-12);
    }
    if (d3 && o3.size() == a.size()) {
        CHECK(frob_error(a, o3) <= other.max_rel_error + 1e-12);
    }
}

void test_tamper_truncation() {
    std::printf("[SECTION] tamper_truncation\n");

    const uint32_t tokens = 10, dim = 8;
    const std::vector<float> a = make_lowrank(tokens, dim, 2, { 4.0f, 2.0f });

    MpsKvConfig cfg;
    cfg.max_rank = 3;
    cfg.max_rel_error = 1e-2;
    cfg.power_iters = 40;

    std::vector<uint8_t> wire;
    MpsKvStats st;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, cfg, wire, &st) == 0);
    CHECK(wire.size() > 32);

    std::vector<float> out;
    // Flip a payload byte -> checksum mismatch.
    std::vector<uint8_t> t = wire;
    t[t.size() - 5] ^= 0x01u;
    CHECK(cyber_llama::mps::mps_kv_decompress(t.data(), t.size(), out, nullptr, nullptr, nullptr) < 0);
    CHECK(out.empty());

    // Flip a header byte (dim field) -> checksum/length mismatch.
    t = wire;
    t[12] ^= 0x04u;
    CHECK(cyber_llama::mps::mps_kv_decompress(t.data(), t.size(), out, nullptr, nullptr, nullptr) < 0);

    // Bad magic.
    t = wire;
    t[0] = 'X';
    CHECK(cyber_llama::mps::mps_kv_decompress(t.data(), t.size(), out, nullptr, nullptr, nullptr) < 0);

    // Bad version.
    t = wire;
    t[4] ^= 0xFFu;
    CHECK(cyber_llama::mps::mps_kv_decompress(t.data(), t.size(), out, nullptr, nullptr, nullptr) < 0);

    // Truncation at several points.
    CHECK(cyber_llama::mps::mps_kv_decompress(wire.data(), wire.size() - 1, out, nullptr, nullptr, nullptr) < 0);
    CHECK(cyber_llama::mps::mps_kv_decompress(wire.data(), 16, out, nullptr, nullptr, nullptr) < 0);
    CHECK(cyber_llama::mps::mps_kv_decompress(wire.data(), 0, out, nullptr, nullptr, nullptr) < 0);
    CHECK(cyber_llama::mps::mps_kv_decompress(nullptr, 0, out, nullptr, nullptr, nullptr) < 0);

    // Trailing garbage must be rejected (exact length is part of the format).
    t = wire;
    t.push_back(0);
    CHECK(cyber_llama::mps::mps_kv_decompress(t.data(), t.size(), out, nullptr, nullptr, nullptr) < 0);
}

void test_nonfinite_and_invalid_args() {
    std::printf("[SECTION] nonfinite_invalid_args\n");

    const uint32_t tokens = 6, dim = 4;
    std::vector<float> a = make_dense(tokens, dim);
    MpsKvConfig cfg;
    std::vector<uint8_t> wire;
    MpsKvStats st;

    std::vector<float> nanm = a;
    nanm[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(cyber_llama::mps::mps_kv_compress(nanm.data(), tokens, dim, cfg, wire, &st) < 0);
    CHECK(wire.empty());

    std::vector<float> infm = a;
    infm[0] = std::numeric_limits<float>::infinity();
    CHECK(cyber_llama::mps::mps_kv_compress(infm.data(), tokens, dim, cfg, wire, &st) < 0);

    CHECK(cyber_llama::mps::mps_kv_compress(nullptr, tokens, dim, cfg, wire, &st) < 0);
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), 0, dim, cfg, wire, &st) < 0);
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, 0, cfg, wire, &st) < 0);

    MpsKvConfig bad = cfg;
    bad.max_rank = 0;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, bad, wire, &st) < 0);
    bad = cfg;
    bad.max_rel_error = -0.1;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, bad, wire, &st) < 0);
    bad = cfg;
    bad.power_iters = 0;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, bad, wire, &st) < 0);

    // Zero matrix is finite and compresses; must decode to exact zeros.
    std::vector<float> zero(tokens * dim, 0.0f);
    CHECK(cyber_llama::mps::mps_kv_compress(zero.data(), tokens, dim, cfg, wire, &st) == 0);
    std::vector<float> zout;
    CHECK(cyber_llama::mps::mps_kv_decompress(wire.data(), wire.size(), zout, nullptr, nullptr, nullptr) == 0);
    CHECK(zout.size() == zero.size());
    for (float v : zout) CHECK(v == 0.0f);
}

void test_raw_lossless_fallback() {
    std::printf("[SECTION] raw_lossless_fallback\n");

    const uint32_t tokens = 9, dim = 7;
    const std::vector<float> a = make_dense(tokens, dim);

    MpsKvConfig cfg;
    cfg.max_rank = 1;
    cfg.max_rel_error = 0.001;
    cfg.lossless_fallback = true;

    std::vector<uint8_t> wire;
    MpsKvStats st;
    CHECK(cyber_llama::mps::mps_kv_compress(a.data(), tokens, dim, cfg, wire, &st) == 0);
    CHECK(st.lossless);
    CHECK(st.bound_ok);
    CHECK(st.rank_used == 0);
    CHECK(st.rel_frobenius_error == 0.0);
    CHECK(st.tokens == tokens && st.dim == dim);
    CHECK(wire.size() == 32 + a.size() * 4);

    std::vector<float> out;
    uint32_t ot = 0, od = 0;
    MpsKvStats dst;
    CHECK(cyber_llama::mps::mps_kv_decompress(wire.data(), wire.size(), out, &ot, &od, &dst) == 0);
    CHECK(ot == tokens && od == dim);
    CHECK(dst.lossless);
    CHECK(out.size() == a.size());
    CHECK(std::memcmp(out.data(), a.data(), a.size() * sizeof(float)) == 0);

    // Tamper still fails closed in raw mode.
    std::vector<uint8_t> t = wire;
    t[t.size() - 1] ^= 0x80u;
    std::vector<float> bad;
    CHECK(cyber_llama::mps::mps_kv_decompress(t.data(), t.size(), bad, nullptr, nullptr, nullptr) < 0);
    CHECK(bad.empty());
}

} // namespace

int main() {
    test_config_and_tag();
    test_lowrank_exact();
    test_dense_bound_and_reported_error();
    test_cut_wire_max_rank();
    test_determinism();
    test_tamper_truncation();
    test_nonfinite_and_invalid_args();
    test_raw_lossless_fallback();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
