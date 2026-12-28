// Standalone C++17 unit test for the classical product/residual KV codec.
// Zero external test framework dependencies.
//
// All data is synthetic (deterministic LCG): clustered KV rows, clustered rows
// with heavy outliers, and uniform high-entropy rows. The codec is classical
// CPU code; nothing here claims quantum advantage.

#include "cyber_llama/kv_pq_codec.hpp"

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

using namespace cyber_llama::kvpq;

// Deterministic LCG, independent of any module RNG.
uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

// Synthetic clustered KV rows: 8 centres in [-3, 3] plus small noise.
std::vector<float> make_clustered(uint32_t vectors, uint32_t dim) {
    std::vector<float> centers(static_cast<size_t>(8) * dim);
    for (float & c : centers) {
        c = next_val(-3.0f, 3.0f);
    }
    std::vector<float> v(static_cast<size_t>(vectors) * dim);
    for (uint32_t i = 0; i < vectors; ++i) {
        const uint32_t cluster = i % 8u;
        for (uint32_t t = 0; t < dim; ++t) {
            v[static_cast<size_t>(i) * dim + t] =
                centers[static_cast<size_t>(cluster) * dim + t] + next_val(-0.08f, 0.08f);
        }
    }
    return v;
}

// Clustered rows plus a few extreme rows (KV outliers).
std::vector<float> make_outliers(uint32_t vectors, uint32_t dim) {
    std::vector<float> v = make_clustered(vectors, dim);
    for (uint32_t o = 0; o < 4; ++o) {
        const uint32_t row = (o * 37u + 5u) % vectors;
        for (uint32_t t = 0; t < dim; ++t) {
            v[static_cast<size_t>(row) * dim + t] *= 25.0f;
        }
    }
    return v;
}

// Uniform high-entropy rows: no cluster structure to exploit.
std::vector<float> make_uniform(uint32_t vectors, uint32_t dim) {
    std::vector<float> v(static_cast<size_t>(vectors) * dim);
    for (float & x : v) {
        x = next_val(-1.0f, 1.0f);
    }
    return v;
}

// Test-side FNV-1a 64 (independent of the codec) so a tampered header can be
// re-sealed with a matching checksum and pushed past the integrity gate.
uint64_t test_fnv1a64(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void test_reseal_checksum(std::vector<uint8_t> & w) {
    uint64_t h = test_fnv1a64(14695981039346656037ULL, w.data(), 40);
    h = test_fnv1a64(h, w.data() + 80, w.size() - 80);
    for (int i = 0; i < 8; ++i) {
        w[40 + static_cast<size_t>(i)] = static_cast<uint8_t>((h >> (8 * i)) & 0xFFu);
    }
}

double rel_frobenius(const std::vector<float> & ref, const std::vector<float> & got) {    if (ref.size() != got.size()) {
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

struct RoundTrip {
    double err = 0.0;
    std::vector<uint8_t> wire;
    KvPqStats stats;
    std::vector<float> recon;
};

RoundTrip roundtrip(const std::vector<float> & data, const KvPqConfig & cfg) {
    RoundTrip rt;
    CHECK(kv_pq_encode(data.data(), data.size(), cfg, rt.wire, &rt.stats) == KvPqStatus::Ok);
    CHECK(kv_pq_decode(rt.wire.data(), rt.wire.size(), rt.recon) == KvPqStatus::Ok);
    CHECK(rt.recon.size() == data.size());
    rt.err = rel_frobenius(data, rt.recon);
    return rt;
}

KvPqConfig cfg_basic(uint32_t dim, uint32_t coarse, uint32_t subq, uint8_t bits,
                     uint32_t residual) {
    KvPqConfig c;
    c.dim = dim;
    c.coarse_centroids = coarse;
    c.subquantizers = subq;
    c.subq_bits = bits;
    c.residual_stages = residual;
    c.max_iters = 12;
    return c;
}

// Naive scalar-quantization control: one min/max affine quantizer per
// dimension, at the highest bit width whose total bytes fit the budget.
struct ScalarControl {
    std::vector<float> recon;
    uint64_t bytes = 0;
    uint8_t bits = 0;
};

ScalarControl scalar_control(const std::vector<float> & data, uint32_t dim,
                             uint64_t max_bytes) {
    ScalarControl sc;
    const uint32_t vectors = static_cast<uint32_t>(data.size() / dim);
    std::vector<float> mn(dim, std::numeric_limits<float>::infinity());
    std::vector<float> mx(dim, -std::numeric_limits<float>::infinity());
    for (uint32_t i = 0; i < vectors; ++i) {
        for (uint32_t t = 0; t < dim; ++t) {
            const float x = data[static_cast<size_t>(i) * dim + t];
            mn[t] = std::min(mn[t], x);
            mx[t] = std::max(mx[t], x);
        }
    }
    // 16-byte envelope + per-dimension min/max + packed codes.
    for (int b = 8; b >= 1; --b) {
        const uint64_t bytes = 16ull + static_cast<uint64_t>(dim) * 2ull * 4ull +
            (static_cast<uint64_t>(data.size()) * static_cast<uint64_t>(b) + 7ull) / 8ull;
        if (bytes <= max_bytes) {
            sc.bits = static_cast<uint8_t>(b);
            sc.bytes = bytes;
            break;
        }
    }
    if (sc.bits == 0) {
        sc.bits = 1; // no fit: still produce a control, caller sees bytes > budget
        sc.bytes = 16ull + static_cast<uint64_t>(dim) * 2ull * 4ull +
            (static_cast<uint64_t>(data.size()) + 7ull) / 8ull;
    }
    const uint32_t levels = (1u << sc.bits) - 1u;
    sc.recon.resize(data.size());
    for (uint32_t i = 0; i < vectors; ++i) {
        for (uint32_t t = 0; t < dim; ++t) {
            const float lo = mn[t];
            const float hi = mx[t];
            const float x = data[static_cast<size_t>(i) * dim + t];
            if (!(hi > lo)) {
                sc.recon[static_cast<size_t>(i) * dim + t] = lo;
                continue;
            }
            const double frac = (static_cast<double>(x) - lo) / (static_cast<double>(hi) - lo);
            const uint32_t q = static_cast<uint32_t>(std::lround(frac * levels));
            const uint32_t qc = std::min(q, levels);
            sc.recon[static_cast<size_t>(i) * dim + t] = static_cast<float>(
                static_cast<double>(lo) +
                static_cast<double>(qc) / levels * (static_cast<double>(hi) - lo));
        }
    }
    return sc;
}

// -----------------------------------------------------------------------------

void test_residual_pq_beats_scalar_on_clusters() {
    const uint32_t dim = 8;
    const uint32_t vectors = 256;
    const std::vector<float> data = make_clustered(vectors, dim);
    const KvPqConfig cfg = cfg_basic(dim, 8, 4, 3, 1);
    const RoundTrip rt = roundtrip(data, cfg);
    const ScalarControl sc = scalar_control(data, dim, rt.wire.size());

    std::printf("  clustered: pq_rel=%.6f scalar_rel=%.6f pq_bytes=%zu scalar_bytes=%llu "
                "scalar_bits=%u\n",
                rt.err, rel_frobenius(data, sc.recon), rt.wire.size(),
                static_cast<unsigned long long>(sc.bytes),
                static_cast<unsigned>(sc.bits));
    CHECK(sc.bytes <= rt.wire.size());
    CHECK_MSG(rt.err < rel_frobenius(data, sc.recon),
              "vector PQ should beat scalar quantization at matched bytes on clustered KV");
    CHECK_MSG(rt.err < 0.10, "clustered KV should compress well below 10% relative error");
}

void test_residual_refinement_and_outliers() {
    const uint32_t dim = 8;
    const uint32_t vectors = 256;

    const std::vector<float> clustered = make_clustered(vectors, dim);
    const RoundTrip e0 = roundtrip(clustered, cfg_basic(dim, 8, 4, 3, 0));
    const RoundTrip e1 = roundtrip(clustered, cfg_basic(dim, 8, 4, 3, 1));
    const RoundTrip e2 = roundtrip(clustered, cfg_basic(dim, 8, 4, 3, 2));
    std::printf("  refinement: e0=%.6f e1=%.6f e2=%.6f\n", e0.err, e1.err, e2.err);
    CHECK_MSG(e1.err <= e0.err + 1e-12, "one residual stage must not increase error");
    CHECK_MSG(e2.err <= e1.err + 1e-12, "two residual stages must not increase error");
    CHECK(e2.wire.size() >= e1.wire.size());
    CHECK(e1.wire.size() >= e0.wire.size());

    // Outliers: refinement keeps the reconstruction honest, and the codec
    // still round-trips a heavy-tailed KV block.
    const std::vector<float> outliers = make_outliers(vectors, dim);
    const RoundTrip o0 = roundtrip(outliers, cfg_basic(dim, 8, 4, 3, 0));
    const RoundTrip o2 = roundtrip(outliers, cfg_basic(dim, 8, 4, 3, 2));
    std::printf("  outliers: e0=%.6f e2=%.6f\n", o0.err, o2.err);
    CHECK_MSG(o2.err <= o0.err + 1e-12, "residual refinement must not increase outlier error");
    CHECK(std::isfinite(o2.err));
}

void test_honest_negative_uniform() {
    const uint32_t dim = 8;
    const uint32_t vectors = 256;
    const KvPqConfig cfg = cfg_basic(dim, 8, 4, 3, 1);

    const std::vector<float> clustered = make_clustered(vectors, dim);
    const RoundTrip c = roundtrip(clustered, cfg);
    const ScalarControl cs = scalar_control(clustered, dim, c.wire.size());

    const std::vector<float> uniform = make_uniform(vectors, dim);
    const RoundTrip u = roundtrip(uniform, cfg);
    const ScalarControl us = scalar_control(uniform, dim, u.wire.size());

    const double adv_clustered = rel_frobenius(clustered, cs.recon) - c.err;
    const double adv_uniform = rel_frobenius(uniform, us.recon) - u.err;
    std::printf("  uniform: pq_rel=%.6f scalar_rel=%.6f adv_clustered=%.6f adv_uniform=%.6f\n",
                u.err, rel_frobenius(uniform, us.recon), adv_clustered, adv_uniform);

    // Honest negative: on high-entropy data there is no cluster structure to
    // exploit, so PQ must not be near-lossless and its edge over the matched
    // scalar control must be far smaller than on clustered data (it is often
    // negative). We only claim what the numbers show.
    CHECK_MSG(u.err > 0.05, "PQ must not look near-lossless on uniform high-entropy KV");
    CHECK_MSG(adv_clustered > 0.0, "clustered fixture must show a positive PQ advantage");
    CHECK_MSG(adv_uniform < 0.5 * adv_clustered,
              "uniform fixture must not reproduce the clustered advantage");

    // And an adaptive search with a tight error goal must refuse, not pretend.
    KvPqSearchSpace space;
    space.coarse_centroids = { 8, 16 };
    space.subquantizers = { 4 };
    space.subq_bits = { 4 };
    space.residual_stages = { 1 };
    KvPqBudget budget;
    budget.max_rel_error = 1e-12;
    KvPqConfig chosen;
    std::vector<uint8_t> wire;
    const KvPqStatus s = kv_pq_select_config(uniform.data(), uniform.size(), cfg,
                                            space, budget, chosen, wire);
    CHECK(s == KvPqStatus::ErrorBudgetUnsatisfiable);
    CHECK(wire.empty());
    CHECK(std::string(kv_pq_status_reason(s)) == "RED:error-budget-unsatisfiable");
}

void test_lossless_fallback_and_exact() {
    const uint32_t dim = 8;
    const std::vector<float> data = make_clustered(128, dim);

    // Explicit bit-exact baseline.
    KvPqConfig exact = cfg_basic(dim, 8, 4, 3, 1);
    exact.force_lossless = true;
    std::vector<uint8_t> wire;
    KvPqStats st;
    CHECK(kv_pq_encode(data.data(), data.size(), exact, wire, &st) == KvPqStatus::Ok);
    CHECK(st.lossless);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.wire_bytes == kKvPqHeaderBytes + data.size() * sizeof(float));
    std::vector<float> back;
    CHECK(kv_pq_decode(wire.data(), wire.size(), back) == KvPqStatus::Ok);
    CHECK(back.size() == data.size());
    CHECK(std::memcmp(back.data(), data.data(), data.size() * sizeof(float)) == 0);

    // Automatic fallback: a tiny block whose codebook cannot beat raw bytes.
    const std::vector<float> tiny = { 1.0f, -2.0f, 0.5f, 3.0f,
                                     -0.5f, 2.0f, 1.5f, -3.0f };
    KvPqConfig small = cfg_basic(4, 1, 1, 1, 0);
    std::vector<uint8_t> w2;
    KvPqStats st2;
    CHECK(kv_pq_encode(tiny.data(), tiny.size(), small, w2, &st2) == KvPqStatus::Ok);
    CHECK_MSG(st2.lossless, "tiny block should fall back to raw");
    CHECK(st2.exact_fallback);
    std::vector<float> b2;
    CHECK(kv_pq_decode(w2.data(), w2.size(), b2) == KvPqStatus::Ok);
    CHECK(std::memcmp(b2.data(), tiny.data(), tiny.size() * sizeof(float)) == 0);

    // Explicit error goal that cannot be met -> lossless fallback, still Ok.
    KvPqConfig strict = cfg_basic(dim, 8, 4, 3, 1);
    strict.exact_fallback_max_rel_error = 1e-12;
    std::vector<uint8_t> w3;
    KvPqStats st3;
    CHECK(kv_pq_encode(data.data(), data.size(), strict, w3, &st3) == KvPqStatus::Ok);
    CHECK(st3.lossless);
    CHECK(st3.exact_fallback);
    std::vector<float> b3;
    CHECK(kv_pq_decode(w3.data(), w3.size(), b3) == KvPqStatus::Ok);
    CHECK(std::memcmp(b3.data(), data.data(), data.size() * sizeof(float)) == 0);
}

void test_codebook_roundtrip_tamper_truncation() {
    const uint32_t dim = 8;
    const std::vector<float> data = make_clustered(128, dim);
    const KvPqConfig cfg = cfg_basic(dim, 8, 4, 3, 1);
    const RoundTrip rt = roundtrip(data, cfg);
    CHECK_MSG(!rt.stats.lossless, "this fixture should stay quantized");
    std::vector<float> out;

    // Codebook + payload survive the round trip; decode agrees with encode.
    CHECK(rt.recon.size() == data.size());

    { // magic
        std::vector<uint8_t> w = rt.wire;
        w[0] = 'X';
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::BadMagic);
    }
    { // version
        std::vector<uint8_t> w = rt.wire;
        w[4] = 2;
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::UnsupportedVersion);
    }
    { // unknown flag
        std::vector<uint8_t> w = rt.wire;
        w[6] = static_cast<uint8_t>(w[6] | 0x80u);
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::MalformedPayload);
    }
    { // reserved byte
        std::vector<uint8_t> w = rt.wire;
        w[7] = 1;
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::MalformedPayload);
    }
    { // header shape field (dim) disagrees with payload -> checksum first
        std::vector<uint8_t> w = rt.wire;
        w[8] = static_cast<uint8_t>(w[8] + 1u);
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::ChecksumMismatch);
    }
    { // re-sealed header: integrity passes, shape cross-check must reject
        std::vector<uint8_t> w = rt.wire;
        w[8] = static_cast<uint8_t>(w[8] + 1u);
        test_reseal_checksum(w);
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::MalformedPayload);
    }
    { // payload length field too large
        std::vector<uint8_t> w = rt.wire;
        w[32] = static_cast<uint8_t>(w[32] + 1u);
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::TruncatedWire);
    }
    { // codebook byte flip -> FNV checksum
        std::vector<uint8_t> w = rt.wire;
        w[kKvPqHeaderBytes] ^= 0x01u;
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::ChecksumMismatch);
    }
    { // code byte flip -> FNV checksum
        std::vector<uint8_t> w = rt.wire;
        w.back() ^= 0x01u;
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::ChecksumMismatch);
    }
    { // digest byte flip -> SHA-256 mismatch (digest is outside the FNV range)
        std::vector<uint8_t> w = rt.wire;
        w[48] ^= 0x01u;
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::DigestMismatch);
    }
    { // truncation
        std::vector<uint8_t> w(rt.wire.begin(), rt.wire.end() - 1);
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::TruncatedWire);
    }
    { // trailing byte
        std::vector<uint8_t> w = rt.wire;
        w.push_back(0xABu);
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::MalformedPayload);
    }
    { // short header
        std::vector<uint8_t> w(rt.wire.begin(), rt.wire.begin() + 40);
        CHECK(kv_pq_decode(w.data(), w.size(), out) == KvPqStatus::TruncatedWire);
    }
    CHECK(kv_pq_decode(nullptr, 0, out) == KvPqStatus::TruncatedWire);

    // Lossless wire tamper is caught by the same envelope.
    KvPqConfig exact = cfg;
    exact.force_lossless = true;
    std::vector<uint8_t> ew;
    CHECK(kv_pq_encode(data.data(), data.size(), exact, ew) == KvPqStatus::Ok);
    std::vector<uint8_t> tw = ew;
    tw.back() ^= 0x01u;
    CHECK(kv_pq_decode(tw.data(), tw.size(), out) == KvPqStatus::ChecksumMismatch);
}

void test_empty_and_insufficient_training() {
    const uint32_t dim = 8;
    const std::vector<float> data = make_clustered(4, dim);
    std::vector<uint8_t> wire;

    KvPqConfig ok = cfg_basic(dim, 4, 2, 2, 1);
    CHECK(kv_pq_encode(data.data(), 0, ok, wire) == KvPqStatus::EmptyInput);
    CHECK(kv_pq_encode(nullptr, 0, ok, wire) == KvPqStatus::EmptyInput);
    CHECK(kv_pq_encode(nullptr, data.size(), ok, wire) == KvPqStatus::InvalidArgument);

    // n is not a multiple of dim.
    std::vector<float> ragged = data;
    ragged.push_back(0.0f);
    CHECK(kv_pq_encode(ragged.data(), ragged.size(), ok, wire) == KvPqStatus::ShapeMismatch);

    // Only 4 rows: 8 coarse centres cannot be trained.
    CHECK(kv_pq_encode(data.data(), data.size(), cfg_basic(dim, 8, 2, 2, 1), wire) ==
          KvPqStatus::InsufficientTraining);
    // Only 4 rows: 2^3 subspace codes cannot be trained.
    CHECK(kv_pq_encode(data.data(), data.size(), cfg_basic(dim, 4, 2, 3, 1), wire) ==
          KvPqStatus::InsufficientTraining);

    // Typed absence rendering.
    CHECK(std::string(kv_pq_status_reason(KvPqStatus::EmptyInput)) == "NODATA:empty-input");
    CHECK(std::string(kv_pq_status_reason(KvPqStatus::InsufficientTraining)) ==
          "NODATA:insufficient-training");
    CHECK(std::string(kv_pq_status_reason(KvPqStatus::Ok)) == "OK");
}

void test_guards_nonfinite_shape_overflow() {
    const uint32_t dim = 8;
    const std::vector<float> data = make_clustered(16, dim);
    std::vector<uint8_t> wire;

    KvPqConfig c = cfg_basic(dim, 4, 2, 2, 1);
    CHECK(kv_pq_config_valid(c));

    KvPqConfig bad = c;
    bad.dim = 0;
    CHECK(!kv_pq_config_valid(bad));
    CHECK(kv_pq_encode(data.data(), data.size(), bad, wire) == KvPqStatus::InvalidArgument);

    bad = c;
    bad.subquantizers = 0;
    CHECK(!kv_pq_config_valid(bad));
    bad.subquantizers = dim + 1;
    CHECK(!kv_pq_config_valid(bad));

    bad = c;
    bad.subq_bits = 0;
    CHECK(!kv_pq_config_valid(bad));
    bad.subq_bits = 9;
    CHECK(!kv_pq_config_valid(bad));

    bad = c;
    bad.residual_stages = 4;
    CHECK(!kv_pq_config_valid(bad));
    bad.max_iters = 0;
    CHECK(!kv_pq_config_valid(bad));

    std::vector<float> nonfinite = data;
    nonfinite[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_pq_encode(nonfinite.data(), nonfinite.size(), c, wire) ==
          KvPqStatus::NonFiniteInput);
    nonfinite[3] = std::numeric_limits<float>::infinity();
    CHECK(kv_pq_encode(nonfinite.data(), nonfinite.size(), c, wire) ==
          KvPqStatus::NonFiniteInput);

    // Overflow / absurd-size guard (no allocation happens).
    KvPqConfig huge = cfg_basic(4096, 65536, 4096, 8, 3);
    uint64_t cb = 0;
    uint64_t cd = 0;
    uint64_t total = 0;
    CHECK(kv_pq_estimate_bytes(huge, 16u * 1024u * 1024u, cb, cd, total) ==
          KvPqStatus::Overflow);
    CHECK(kv_pq_estimate_bytes(c, 0, cb, cd, total) == KvPqStatus::InvalidArgument);

    // The estimator agrees with a real encode.
    KvPqStats st;
    CHECK(kv_pq_encode(data.data(), data.size(), c, wire, &st) == KvPqStatus::Ok);
    CHECK(kv_pq_estimate_bytes(c, st.vectors, cb, cd, total) == KvPqStatus::Ok);
    CHECK(cb == st.codebook_bytes);
    CHECK(cd == st.code_bytes);
    CHECK(total == wire.size());

    CHECK(std::string(kv_pq_status_reason(KvPqStatus::Overflow)) == "RED:overflow");
    CHECK(std::string(kv_pq_status_reason(KvPqStatus::ChecksumMismatch)) ==
          "RED:checksum-mismatch");
}

void test_determinism_and_receipt() {
    const uint32_t dim = 8;
    const std::vector<float> data = make_clustered(128, dim);
    const KvPqConfig cfg = cfg_basic(dim, 8, 4, 3, 1);

    std::vector<uint8_t> w1, w2;
    KvPqStats st1, st2;
    CHECK(kv_pq_encode(data.data(), data.size(), cfg, w1, &st1) == KvPqStatus::Ok);
    CHECK(kv_pq_encode(data.data(), data.size(), cfg, w2, &st2) == KvPqStatus::Ok);
    CHECK(w1 == w2);
    CHECK(st1.rel_frobenius_error == st2.rel_frobenius_error);
    CHECK(st1.mae == st2.mae);
    CHECK(st1.max_abs_error == st2.max_abs_error);

    // A different seed is still deterministic but produces different bytes.
    KvPqConfig other = cfg;
    other.seed ^= 0x1234567890ABCDEFULL;
    std::vector<uint8_t> w3;
    CHECK(kv_pq_encode(data.data(), data.size(), other, w3) == KvPqStatus::Ok);
    CHECK_MSG(w1 != w3, "seed must drive the deterministic codebook");

    const KvPqReceipt r1 = kv_pq_receipt(w1, st1);
    const KvPqReceipt r2 = kv_pq_receipt(w2, st2);
    CHECK(r1.dim == dim);
    CHECK(r1.vectors == 128);
    CHECK(r1.subquantizers == 4);
    CHECK(r1.subq_bits == 3);
    CHECK(r1.residual_stages == 1);
    CHECK(!r1.lossless);
    CHECK(std::memcmp(r1.digest, r2.digest, 32) == 0);

    const std::string h1 = kv_pq_digest_hex(r1.digest);
    CHECK(h1.size() == 64);
    CHECK(h1.find_first_not_of("0123456789abcdef") == std::string::npos);

    const std::string can = kv_pq_receipt_canonical(r1);
    CHECK(can.find("kvpq-receipt/v1") == 0);
    CHECK(can.find(h1) != std::string::npos);
    CHECK(can == kv_pq_receipt_canonical(r2));

    std::vector<float> other_data = data;
    other_data[0] += 1.0f;
    std::vector<uint8_t> w4;
    KvPqStats st4;
    CHECK(kv_pq_encode(other_data.data(), other_data.size(), cfg, w4, &st4) == KvPqStatus::Ok);
    CHECK(std::memcmp(r1.digest, kv_pq_receipt(w4, st4).digest, 32) != 0);
}

void test_adaptive_selection() {
    const uint32_t dim = 8;
    const std::vector<float> clustered = make_clustered(128, dim);
    const KvPqConfig base = cfg_basic(dim, 8, 4, 3, 1);

    KvPqSearchSpace space;
    space.coarse_centroids = { 4, 8 };
    space.subquantizers = { 2, 4 };
    space.subq_bits = { 3, 4 };
    space.residual_stages = { 0, 1 };

    KvPqBudget budget;
    budget.max_rel_error = 0.10;
    budget.max_wire_bytes = 1u << 20;
    KvPqConfig chosen;
    std::vector<uint8_t> wire;
    KvPqStats st;
    CHECK(kv_pq_select_config(clustered.data(), clustered.size(), base, space, budget,
                              chosen, wire, &st) == KvPqStatus::Ok);
    CHECK(st.rel_frobenius_error <= budget.max_rel_error);
    CHECK(static_cast<uint64_t>(wire.size()) <= budget.max_wire_bytes);
    CHECK(chosen.dim == dim);
    std::vector<float> out;
    CHECK(kv_pq_decode(wire.data(), wire.size(), out) == KvPqStatus::Ok);
    CHECK(rel_frobenius(clustered, out) <= budget.max_rel_error + 1e-9);
    CHECK(st.wire_bytes == wire.size());

    // Memory budget impossible -> typed RED, no silent lossless payload.
    KvPqBudget tight_mem;
    tight_mem.max_rel_error = 1.0;
    tight_mem.max_wire_bytes = 8;
    std::vector<uint8_t> w2;
    CHECK(kv_pq_select_config(clustered.data(), clustered.size(), base, space, tight_mem,
                              chosen, w2) == KvPqStatus::MemoryBudgetExceeded);
    CHECK(w2.empty());

    // Error budget impossible -> typed RED.
    KvPqBudget tight_err;
    tight_err.max_rel_error = 1e-12;
    std::vector<uint8_t> w3;
    CHECK(kv_pq_select_config(clustered.data(), clustered.size(), base, space, tight_err,
                              chosen, w3) == KvPqStatus::ErrorBudgetUnsatisfiable);
    CHECK(w3.empty());

    // No budget at all is an argument error.
    KvPqBudget none;
    std::vector<uint8_t> w4;
    CHECK(kv_pq_select_config(clustered.data(), clustered.size(), base, space, none,
                              chosen, w4) == KvPqStatus::InvalidArgument);
}

void test_stats_consistency() {
    const uint32_t dim = 8;
    const std::vector<float> data = make_clustered(96, dim);
    const KvPqConfig cfg = cfg_basic(dim, 6, 4, 3, 1);
    const RoundTrip rt = roundtrip(data, cfg);

    CHECK(rt.stats.status == KvPqStatus::Ok);
    CHECK(rt.stats.wire_bytes == rt.wire.size());
    CHECK(rt.stats.raw_bytes == data.size() * sizeof(float));
    CHECK(rt.stats.codebook_bytes + rt.stats.code_bytes + kKvPqHeaderBytes == rt.wire.size());
    CHECK(std::fabs(rt.stats.memory_ratio -
                    static_cast<double>(rt.wire.size()) / static_cast<double>(rt.stats.raw_bytes))
          < 1e-12);
    CHECK(rt.stats.mae >= 0.0);
    CHECK(rt.stats.max_abs_error >= rt.stats.mae);
    CHECK(std::fabs(rt.stats.rel_frobenius_error - rt.err) < 1e-9);
    CHECK(rt.stats.coarse_bits == 3); // ceil(log2(6))

    std::vector<float> out;
    KvPqStats dst;
    CHECK(kv_pq_decode(rt.wire.data(), rt.wire.size(), out, &dst) == KvPqStatus::Ok);
    CHECK(dst.dim == rt.stats.dim);
    CHECK(dst.vectors == rt.stats.vectors);
    CHECK(dst.coarse_centroids == rt.stats.coarse_centroids);
    CHECK(dst.subquantizers == rt.stats.subquantizers);
    CHECK(dst.subq_bits == rt.stats.subq_bits);
    CHECK(dst.residual_stages == rt.stats.residual_stages);
    CHECK(dst.codebook_bytes == rt.stats.codebook_bytes);
    CHECK(dst.code_bytes == rt.stats.code_bytes);
    CHECK(dst.wire_bytes == rt.stats.wire_bytes);
    CHECK(!dst.lossless);
}

void test_uneven_subspaces() {
    // dim not divisible by the subspace count: subspace sizes differ.
    const uint32_t dim = 10;
    const std::vector<float> data = make_clustered(64, dim);
    const KvPqConfig cfg = cfg_basic(dim, 5, 3, 2, 1);
    const RoundTrip rt = roundtrip(data, cfg);
    CHECK(std::isfinite(rt.err));
    CHECK(rt.err < 0.40);
    CHECK(rt.wire.size() > kKvPqHeaderBytes);

    // Scalar dimension: one subspace of one element.
    const std::vector<float> scalar_rows = make_uniform(8, 1);
    const RoundTrip s = roundtrip(scalar_rows, cfg_basic(1, 1, 1, 1, 0));
    CHECK(std::isfinite(s.err));

    // M == dim: every subspace is a single element.
    const std::vector<float> elem_rows = make_clustered(64, 7);
    const RoundTrip e = roundtrip(elem_rows, cfg_basic(7, 3, 7, 2, 1));
    CHECK(std::isfinite(e.err));

    // Larger block to exercise the header bit fields at a realistic width.
    const std::vector<float> wide = make_clustered(512, 64);
    const RoundTrip w = roundtrip(wide, cfg_basic(64, 32, 8, 4, 1));
    std::printf("  wide: rel=%.6f bytes=%zu\n", w.err, w.wire.size());
    CHECK(std::isfinite(w.err));
    CHECK(w.wire.size() < wide.size() * sizeof(float));
}

} // namespace

int main() {
    test_residual_pq_beats_scalar_on_clusters();
    test_residual_refinement_and_outliers();
    test_honest_negative_uniform();
    test_lossless_fallback_and_exact();
    test_codebook_roundtrip_tamper_truncation();
    test_empty_and_insufficient_training();
    test_guards_nonfinite_shape_overflow();
    test_determinism_and_receipt();
    test_adaptive_selection();
    test_stats_consistency();
    test_uneven_subspaces();

    std::printf("kv_pq_codec: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
