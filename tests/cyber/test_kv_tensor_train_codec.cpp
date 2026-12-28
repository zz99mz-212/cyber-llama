// Standalone C++17 unit test for the clean-room deterministic tensor-train
// (TT-SVD) KV tensor codec (R216).
//
// ALL FIXTURES ARE SYNTHETIC. This is classical CPU numerical linear algebra:
// no quantum algorithm, no quantum speedup claim, no live model metric.
// Zero external test-framework dependencies.

#include "cyber_llama/kv_tensor_train_codec.hpp"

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

using namespace cyber_llama::kvtensor;

// -----------------------------------------------------------------------------
// Deterministic synthetic fixture helpers
// -----------------------------------------------------------------------------

uint64_t g_rng = 0x5EED1234ABCD9876ULL;

uint64_t next_u64() {
    g_rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float next_uni(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11) *
                     (1.0 / 9007199254740992.0);
    return static_cast<float>(static_cast<double>(lo) +
                              static_cast<double>(hi - lo) * u);
}

void reseed(uint64_t s) { g_rng = s; }

std::vector<float> make_tt_tensor(uint32_t d0, uint32_t d1, uint32_t d2,
                                  uint32_t r0, uint32_t r1,
                                  float core_scale = 1.0f) {
    std::vector<double> c0(static_cast<size_t>(d0) * r0);
    std::vector<double> c1(static_cast<size_t>(r0) * d1 * r1);
    std::vector<double> c2(static_cast<size_t>(r1) * d2);
    for (double & v : c0) v = next_uni(-core_scale, core_scale);
    for (double & v : c1) v = next_uni(-core_scale, core_scale);
    for (double & v : c2) v = next_uni(-core_scale, core_scale);
    std::vector<float> a(static_cast<size_t>(d0) * d1 * d2, 0.0f);
    for (uint32_t i = 0; i < d0; ++i) {
        for (uint32_t j = 0; j < d1; ++j) {
            for (uint32_t k = 0; k < d2; ++k) {
                double s = 0.0;
                for (uint32_t x = 0; x < r0; ++x) {
                    const double v0 = c0[static_cast<size_t>(i) * r0 + x];
                    for (uint32_t y = 0; y < r1; ++y) {
                        const double v1 =
                            c1[(static_cast<size_t>(x) * d1 + j) * r1 + y];
                        const double v2 = c2[static_cast<size_t>(y) * d2 + k];
                        s += v0 * v1 * v2;
                    }
                }
                a[(static_cast<size_t>(i) * d1 + j) * d2 + k] =
                    static_cast<float>(s);
            }
        }
    }
    return a;
}

std::vector<float> make_structured(uint32_t d0, uint32_t d1, uint32_t d2) {
    // Low-rank TT backbone + smooth separable modulation + global sparse
    // column bursts + small deterministic noise.
    std::vector<float> a = make_tt_tensor(d0, d1, d2, 3, 4, 0.9f);
    for (uint32_t i = 0; i < d0; ++i) {
        for (uint32_t j = 0; j < d1; ++j) {
            for (uint32_t k = 0; k < d2; ++k) {
                const double wave =
                    0.35 * std::sin(0.17 * static_cast<double>(j)) *
                    std::cos(0.21 * static_cast<double>(k)) +
                    0.25 * std::cos(0.31 * static_cast<double>(i)) *
                    std::sin(0.13 * static_cast<double>(j));
                a[(static_cast<size_t>(i) * d1 + j) * d2 + k] +=
                    static_cast<float>(wave);
            }
        }
    }
    const uint32_t k0 = 2u % d2;
    const uint32_t k1 = 7u % d2;
    for (uint32_t i = 0; i < d0; ++i) {
        for (uint32_t j = 0; j < d1; ++j) {
            const size_t base = (static_cast<size_t>(i) * d1 + j) * d2;
            a[base + k0] += static_cast<float>(
                0.7 * std::cos(0.11 * static_cast<double>(j) +
                               0.4 * static_cast<double>(i)));
            a[base + k1] -= static_cast<float>(
                0.4 * std::sin(0.07 * static_cast<double>(j)));
            for (uint32_t k = 0; k < d2; ++k) {
                a[base + k] += next_uni(-0.002f, 0.002f);
            }
        }
    }
    return a;
}

std::vector<float> make_random(uint32_t d0, uint32_t d1, uint32_t d2) {
    std::vector<float> a(static_cast<size_t>(d0) * d1 * d2);
    for (float & v : a) v = next_uni(-1.0f, 1.0f);
    return a;
}

std::vector<float> make_matrix_lowrank(uint32_t rows, uint32_t cols, uint32_t rank) {
    std::vector<float> a = make_tt_tensor(rows, cols, 1, rank, 1, 0.7f);
    return a;
}

struct Metrics {
    double rel = 0.0;
    double max_abs = 0.0;
};

Metrics measure(const std::vector<float> & a, const std::vector<float> & b) {
    Metrics m;
    if (a.size() != b.size()) {
        m.rel = 1e300;
        m.max_abs = 1e300;
        return m;
    }
    double se = 0.0, sa = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        if (!std::isfinite(y)) {
            m.rel = 1e300;
            m.max_abs = 1e300;
            return m;
        }
        const double d = x - y;
        se += d * d;
        sa += x * x;
        const double ad = std::fabs(d);
        if (ad > ma) ma = ad;
    }
    const double an = std::sqrt(sa);
    m.rel = (an > 0.0) ? (std::sqrt(se) / an) : 0.0;
    m.max_abs = ma;
    return m;
}

KvTensorShape shape3(uint32_t d0, uint32_t d1, uint32_t d2) {
    KvTensorShape s;
    s.d0 = d0; s.d1 = d1; s.d2 = d2; s.matrix = false;
    return s;
}

KvTensorShape shape2(uint32_t rows, uint32_t cols) {
    KvTensorShape s;
    s.d0 = rows; s.d1 = cols; s.d2 = 1; s.matrix = true;
    return s;
}

KvTensorCodecConfig base_cfg() {
    KvTensorCodecConfig c;
    c.reshape = KvTensorReshape::AsGiven;
    c.max_rank = 8;
    c.min_rank = 1;
    c.max_rel_error = 0.05;
    c.max_abs_error = -1.0;
    c.max_bytes = 0;
    c.core_bit_ladder = { 0 };
    c.lossless_fallback = false;
    c.jacobi_sweeps = 32;
    c.jacobi_tol = 1e-12;
    return c;
}

// Re-seal checksum and SHA after a deliberate test mutation so semantic guards
// (beyond integrity hashing) can be exercised.
void reseal(std::vector<uint8_t> & wire) {
    if (wire.size() < kKvTensorHeaderBytes) return;
    std::vector<uint8_t> payload(wire.begin() + kKvTensorHeaderBytes, wire.end());
    const uint64_t chk = [&]() {
        uint64_t h = 14695981039346656037ull;
        const uint8_t * hdr = wire.data();
        for (size_t i = 0; i < 64; ++i) {
            h ^= hdr[i];
            h *= 1099511628211ull;
        }
        for (uint8_t b : payload) {
            h ^= static_cast<uint64_t>(b);
            h *= 1099511628211ull;
        }
        return h;
    }();
    for (int i = 0; i < 8; ++i) {
        wire[64 + static_cast<size_t>(i)] =
            static_cast<uint8_t>((chk >> (8 * i)) & 0xFFu);
    }
    std::vector<uint8_t> for_sha;
    for_sha.assign(wire.begin(), wire.begin() + 80);
    for_sha.insert(for_sha.end(), payload.begin(), payload.end());
    uint8_t digest[32];
    kv_tensor_sha256(for_sha.data(), for_sha.size(), digest);
    std::memcpy(wire.data() + 80, digest, 32);
}

void put_u32le(std::vector<uint8_t> & w, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        w[off + static_cast<size_t>(i)] =
            static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_status_config_hashes() {
    CHECK(std::string(kv_tensor_status_reason(KvTensorStatus::Ok)) == "OK");
    for (int32_t rc = -26; rc <= 0; ++rc) {
        const std::string r = kv_tensor_status_reason(rc);
        CHECK_MSG(!r.empty(), r);
        if (rc != 0) {
            CHECK_MSG(r.rfind("NODATA:", 0) == 0 || r.rfind("RED:", 0) == 0, r);
            CHECK_MSG(r.find("GREEN") == std::string::npos, r);
        }
    }
    CHECK(std::string(kv_tensor_execution_class()).find("classical") != std::string::npos);
    CHECK(std::string(kv_tensor_claim_notice()).find("no quantum") != std::string::npos);
    CHECK(std::string(kv_tensor_claim_notice()).find("SYNTHETIC") != std::string::npos);

    // SHA-256("abc") known vector + digest hex.
    uint8_t digest[32];
    kv_tensor_sha256(reinterpret_cast<const uint8_t *>("abc"), 3, digest);
    CHECK(kv_tensor_digest_hex(digest) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const uint8_t empty = 0;
    kv_tensor_sha256(&empty, 0, digest);
    CHECK(kv_tensor_digest_hex(digest) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    // FNV-1a 64("a") = 0xaf63dc4c8601ec8c.
    CHECK(kv_tensor_fnv1a64(reinterpret_cast<const uint8_t *>("a"), 1) ==
          0xaf63dc4c8601ec8cULL);

    KvTensorCodecConfig c = base_cfg();
    CHECK(kv_tensor_config_valid(c));
    CHECK(std::string(kv_tensor_config_reason(c)) == "OK");

    KvTensorCodecConfig bad = c;
    bad.max_rank = 0;
    CHECK(!kv_tensor_config_valid(bad));
    CHECK(std::string(kv_tensor_config_reason(bad)) == "NODATA:invalid-config");
    bad = c; bad.max_rank = kKvTensorMaxRank + 1; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.min_rank = 0; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.min_rank = 9; bad.max_rank = 8; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.max_rel_error = -0.01; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.max_rel_error = 1.01; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.max_rel_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.max_rel_error = std::numeric_limits<double>::infinity();
    CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.max_abs_error = -2.0; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.max_abs_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.core_bit_ladder = {}; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.core_bit_ladder = { 0, 7 }; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.core_bit_ladder = { 32 }; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.jacobi_sweeps = 0; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.jacobi_sweeps = 257; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.jacobi_tol = 0.0; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.jacobi_tol = 0.01; CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.jacobi_tol = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_tensor_config_valid(bad));
    bad = c; bad.reshape = static_cast<KvTensorReshape>(9);
    CHECK(!kv_tensor_config_valid(bad));

    // Matrix mode input guards.
    {
        KvTensorCodecConfig g = base_cfg();
        g.reshape = KvTensorReshape::ForceTensor3D;
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        CHECK(kv_tensor_encode(nullptr, shape2(4, 3), g, wire, &st) ==
              KvTensorStatus::InvalidArgument);
        std::vector<float> m(12, 0.1f);
        CHECK(kv_tensor_encode(m.data(), shape2(4, 3), g, wire, &st) ==
              KvTensorStatus::ShapeMismatch);
        CHECK(wire.empty());
        CHECK(st.wire_bytes == 0);
    }
}

void test_low_rank_roundtrip_baselines() {
    reseed(0xA11CE001ULL);
    const uint32_t d0 = 4, d1 = 32, d2 = 16;
    const std::vector<float> data = make_tt_tensor(d0, d1, d2, 2, 2, 1.0f);
    const KvTensorShape sh = shape3(d0, d1, d2);

    KvTensorCodecConfig cfg = base_cfg();
    cfg.max_rank = 4;
    cfg.max_rel_error = 0.01;
    cfg.lossless_fallback = false;
    cfg.core_bit_ladder = { 0 };

    std::vector<uint8_t> wire;
    KvTensorEncodeStats st;
    const KvTensorStatus rc = kv_tensor_encode(data.data(), sh, cfg, wire, &st);
    CHECK_MSG(rc == KvTensorStatus::Ok,
              std::string("low-rank encode: ") + kv_tensor_status_reason(rc));
    CHECK(st.mode == kKvTensorModeTensor3D);
    CHECK(st.d0 == d0 && st.d1 == d1 && st.d2 == d2);
    CHECK(st.rank0 >= 1 && st.rank1 >= 1);
    CHECK(st.wire_bytes == wire.size());
    CHECK(st.payload_bytes + kKvTensorHeaderBytes == st.wire_bytes);
    CHECK(st.raw_bytes == data.size() * 4ull);
    CHECK(!st.lossless);
    CHECK(!st.quantized);
    CHECK(st.core_bits == 0);
    CHECK(st.error_budget_ok);
    CHECK(st.abs_budget_ok);
    CHECK(st.byte_budget_ok);
    CHECK(st.rel_frobenius_error <= cfg.max_rel_error);
    CHECK(st.max_abs_error >= 0.0);
    CHECK(st.compression_ratio > 1.0);
    CHECK(st.input_sha256_hex.size() == 64);
    CHECK(st.wire_sha256_hex.size() == 64);
    CHECK(st.receipt_sha256_hex.size() == 64);
    CHECK(st.receipt_sha256_hex != st.wire_sha256_hex);
    CHECK(st.receipt_sha256_hex != st.input_sha256_hex);

    std::vector<float> dec;
    KvTensorDecodeStats dst;
    const KvTensorStatus drc = kv_tensor_decode(wire.data(), wire.size(), dec, &dst);
    CHECK_MSG(drc == KvTensorStatus::Ok,
              std::string("low-rank decode: ") + kv_tensor_status_reason(drc));
    CHECK(dec.size() == data.size());
    CHECK(dst.mode == st.mode && dst.d0 == d0 && dst.d1 == d1 && dst.d2 == d2);
    CHECK(dst.rank0 == st.rank0 && dst.rank1 == st.rank1);
    CHECK(dst.wire_bytes == wire.size());
    CHECK(dst.payload_bytes == st.payload_bytes);
    const Metrics dm = measure(data, dec);
    CHECK(std::fabs(dm.rel - st.rel_frobenius_error) < 1e-12);
    CHECK(std::fabs(dm.max_abs - st.max_abs_error) < 1e-12);
    CHECK(dm.rel <= cfg.max_rel_error);

    // Determinism: same input/config -> identical wire/stats/decoded output.
    std::vector<uint8_t> wire2;
    KvTensorEncodeStats st2;
    CHECK(kv_tensor_encode(data.data(), sh, cfg, wire2, &st2) == KvTensorStatus::Ok);
    CHECK(wire2 == wire);
    CHECK(st2.receipt_sha256_hex == st.receipt_sha256_hex);
    CHECK(st2.wire_sha256_hex == st.wire_sha256_hex);
    CHECK(st2.rel_frobenius_error == st.rel_frobenius_error);
    std::vector<float> dec2;
    CHECK(kv_tensor_decode(wire2.data(), wire2.size(), dec2, nullptr) == KvTensorStatus::Ok);
    CHECK(std::memcmp(dec.data(), dec2.data(), dec.size() * sizeof(float)) == 0);

    // Receipt verification and tamper sensitivity.
    CHECK(kv_tensor_verify_receipt(st, data.data(), data.size(), wire.data(),
                                   wire.size(), cfg));
    {
        std::vector<float> bad_in = data;
        bad_in[0] += 0.25f;
        CHECK(!kv_tensor_verify_receipt(st, bad_in.data(), bad_in.size(),
                                        wire.data(), wire.size(), cfg));
    }
    {
        std::vector<uint8_t> bad_wire = wire;
        bad_wire[kKvTensorHeaderBytes + 1] ^= 0x40u;
        CHECK(!kv_tensor_verify_receipt(st, data.data(), data.size(),
                                        bad_wire.data(), bad_wire.size(), cfg));
    }
    {
        KvTensorCodecConfig bad_cfg = cfg;
        bad_cfg.max_rel_error = 0.011;
        CHECK(!kv_tensor_verify_receipt(st, data.data(), data.size(),
                                        wire.data(), wire.size(), bad_cfg));
    }
    {
        KvTensorEncodeStats bad_stats = st;
        bad_stats.rel_frobenius_error += 1e-6;
        CHECK(!kv_tensor_verify_receipt(bad_stats, data.data(), data.size(),
                                        wire.data(), wire.size(), cfg));
    }

    // Matched equal-byte baselines: TT must beat matrix and head-sharing at
    // the same wire byte budget on this synthetic low-rank tensor fixture.
    KvTensorBaselineResult bm, bh;
    const KvTensorStatus mrc =
        kv_tensor_baseline_matrix(data.data(), sh, st.wire_bytes, bm);
    const KvTensorStatus hrc =
        kv_tensor_baseline_head_sharing(data.data(), sh, st.wire_bytes, bh);
    CHECK_MSG(mrc == KvTensorStatus::Ok,
              std::string("matrix baseline: ") + kv_tensor_status_reason(mrc));
    CHECK_MSG(hrc == KvTensorStatus::Ok,
              std::string("head-sharing baseline: ") + kv_tensor_status_reason(hrc));
    if (mrc == KvTensorStatus::Ok && hrc == KvTensorStatus::Ok) {
        CHECK(bm.wire_bytes <= st.wire_bytes);
        CHECK(bh.wire_bytes <= st.wire_bytes);
        CHECK(bm.stored_floats * 4ull + kKvTensorHeaderBytes == bm.wire_bytes);
        CHECK(bh.stored_floats * 4ull + kKvTensorHeaderBytes == bh.wire_bytes);
        CHECK(bm.rel_frobenius_error > st.rel_frobenius_error * 5.0);
        CHECK(bh.rel_frobenius_error > st.rel_frobenius_error * 5.0);
        CHECK(bm.rel_frobenius_error > cfg.max_rel_error);
        CHECK(bh.rel_frobenius_error > cfg.max_rel_error);
        std::printf("  low-rank: tt_wire=%llu tt_rel=%.6g tt_ranks=(%u,%u) "
                    "matrix(rank=%u,wire=%llu,rel=%.4g) "
                    "head_share(rank=%u,wire=%llu,rel=%.4g)\n",
                    static_cast<unsigned long long>(st.wire_bytes),
                    st.rel_frobenius_error, st.rank0, st.rank1,
                    bm.rank, static_cast<unsigned long long>(bm.wire_bytes),
                    bm.rel_frobenius_error,
                    bh.rank, static_cast<unsigned long long>(bh.wire_bytes),
                    bh.rel_frobenius_error);
    }

    // A matrix encode at the same byte budget and error target must fail.
    {
        KvTensorCodecConfig mcfg = cfg;
        mcfg.reshape = KvTensorReshape::ForceMatrix;
        mcfg.max_bytes = st.wire_bytes;
        std::vector<uint8_t> mwire;
        KvTensorEncodeStats mst;
        const KvTensorStatus frc =
            kv_tensor_encode(data.data(), sh, mcfg, mwire, &mst);
        CHECK_MSG(frc == KvTensorStatus::ByteBudgetUnsatisfiable ||
                  frc == KvTensorStatus::ErrorBudgetUnsatisfiable,
                  std::string("equal-byte matrix encode: ") +
                      kv_tensor_status_reason(frc));
        CHECK(frc != KvTensorStatus::Ok);
        CHECK(mwire.empty());
    }
}

void test_structured_and_monotonic() {
    reseed(0xB0B002ULL);
    const uint32_t d0 = 4, d1 = 32, d2 = 16;
    const std::vector<float> data = make_structured(d0, d1, d2);
    const KvTensorShape sh = shape3(d0, d1, d2);

    // Budgeted encode: error bound honored and compression ratio honest.
    for (double budget : { 0.20, 0.10, 0.05 }) {
        KvTensorCodecConfig cfg = base_cfg();
        cfg.max_rank = 16;
        cfg.max_rel_error = budget;
        bool saw_ok = false;
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        {
            const KvTensorStatus rc =
                kv_tensor_encode(data.data(), sh, cfg, wire, &st);
            if (rc == KvTensorStatus::Ok) saw_ok = true;
        }
        CHECK_MSG(saw_ok, "structured encode budget " + std::to_string(budget));
        if (saw_ok) {
            CHECK(st.rel_frobenius_error <= budget);
            CHECK(st.error_budget_ok);
            CHECK(st.wire_bytes == wire.size());
            CHECK(st.compression_ratio > 1.0);
            std::vector<float> dec;
            CHECK(kv_tensor_decode(wire.data(), wire.size(), dec, nullptr) ==
                  KvTensorStatus::Ok);
            const Metrics m = measure(data, dec);
            CHECK(std::fabs(m.rel - st.rel_frobenius_error) < 1e-12);
            CHECK(m.rel <= budget);
            std::printf("  structured: budget=%.2f wire=%llu ranks=(%u,%u) "
                        "rel=%.6g ratio=%.3f\n",
                        budget, static_cast<unsigned long long>(st.wire_bytes),
                        st.rank0, st.rank1, st.rel_frobenius_error,
                        st.compression_ratio);
        }
    }

    // Fixed-rank TT-SVD error monotonicity in both bond ranks, plus fixed
    // decompose/reconstruct agreement.
    reseed(0xB0B003ULL);
    const std::vector<float> low = make_tt_tensor(4, 24, 12, 3, 3, 1.0f);
    const KvTensorShape lsh = shape3(4, 24, 12);
    const int max_r0 = 4;
    const int max_r1 = 4;
    std::vector<std::vector<double>> err(max_r0, std::vector<double>(max_r1, 0.0));
    for (int r0 = 1; r0 <= max_r0; ++r0) {
        for (int r1 = 1; r1 <= max_r1; ++r1) {
            KvTensorTtCores cores;
            const KvTensorStatus rc = kv_tensor_decompose_fixed(
                low.data(), lsh, KvTensorReshape::AsGiven,
                static_cast<uint32_t>(r0), static_cast<uint32_t>(r1), cores);
            CHECK_MSG(rc == KvTensorStatus::Ok,
                      std::string("fixed decompose: ") + kv_tensor_status_reason(rc));
            if (rc != KvTensorStatus::Ok) continue;
            CHECK(cores.core_count == 3);
            CHECK(cores.core0.size() == static_cast<size_t>(4) * r0);
            CHECK(cores.core1.size() == static_cast<size_t>(r0) * 24 * r1);
            CHECK(cores.core2.size() == static_cast<size_t>(r1) * 12);
            std::vector<float> rec;
            CHECK(kv_tensor_reconstruct(cores, rec) == KvTensorStatus::Ok);
            const Metrics m = measure(low, rec);
            CHECK(std::fabs(m.rel - cores.rel_frobenius_error) < 1e-12);
            CHECK(std::fabs(m.max_abs - cores.max_abs_error) < 1e-12);
            err[r0 - 1][r1 - 1] = m.rel;
        }
    }
    for (int r0 = 0; r0 < max_r0; ++r0) {
        for (int r1 = 1; r1 < max_r1; ++r1) {
            CHECK_MSG(err[r0][r1] <= err[r0][r1 - 1] + 1e-7,
                      "error must be non-increasing in r1");
        }
    }
    for (int r1 = 0; r1 < max_r1; ++r1) {
        for (int r0 = 1; r0 < max_r0; ++r0) {
            CHECK_MSG(err[r0][r1] <= err[r0 - 1][r1] + 1e-7,
                      "error must be non-increasing in r0");
        }
    }
    // Tightening the error budget must not shrink wire bytes.
    uint64_t last_wire = 0;
    for (double budget : { 0.50, 0.10, 0.02 }) {
        KvTensorCodecConfig cfg = base_cfg();
        cfg.max_rank = 8;
        cfg.max_rel_error = budget;
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        const KvTensorStatus rc = kv_tensor_encode(low.data(), lsh, cfg, wire, &st);
        if (rc == KvTensorStatus::Ok) {
            CHECK(st.rel_frobenius_error <= budget);
            CHECK(st.wire_bytes >= last_wire);
            last_wire = st.wire_bytes;
        }
    }
}

void test_random_honest_negative_and_lossless() {
    reseed(0xDEAD004ULL);
    const uint32_t d0 = 4, d1 = 24, d2 = 16;
    const std::vector<float> data = make_random(d0, d1, d2);
    const KvTensorShape sh = shape3(d0, d1, d2);

    KvTensorCodecConfig cfg = base_cfg();
    cfg.max_rank = 2;
    cfg.max_rel_error = 0.01;
    cfg.lossless_fallback = false;
    {
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        const KvTensorStatus rc = kv_tensor_encode(data.data(), sh, cfg, wire, &st);
        CHECK_MSG(rc == KvTensorStatus::ErrorBudgetUnsatisfiable,
                  std::string("random tight encode: ") + kv_tensor_status_reason(rc));
        CHECK(wire.empty());
        CHECK(st.wire_bytes == 0);
    }

    // Lossless raw fallback: exact bit copy, honest ratio < 1 due to header.
    cfg.lossless_fallback = true;
    {
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        const KvTensorStatus rc = kv_tensor_encode(data.data(), sh, cfg, wire, &st);
        CHECK_MSG(rc == KvTensorStatus::Ok,
                  std::string("random lossless: ") + kv_tensor_status_reason(rc));
        CHECK(st.lossless);
        CHECK(!st.quantized);
        CHECK(st.core_bits == 0);
        CHECK(st.rel_frobenius_error == 0.0);
        CHECK(st.max_abs_error == 0.0);
        CHECK(st.payload_bytes == data.size() * 4ull);
        CHECK(st.wire_bytes == data.size() * 4ull + kKvTensorHeaderBytes);
        CHECK(st.compression_ratio < 1.0);
        CHECK(st.error_budget_ok && st.abs_budget_ok && st.byte_budget_ok);
        std::vector<float> dec;
        KvTensorDecodeStats dst;
        CHECK(kv_tensor_decode(wire.data(), wire.size(), dec, &dst) ==
              KvTensorStatus::Ok);
        CHECK(dst.lossless);
        CHECK(dec.size() == data.size());
        CHECK(std::memcmp(dec.data(), data.data(), data.size() * sizeof(float)) == 0);
        CHECK(kv_tensor_verify_receipt(st, data.data(), data.size(),
                                       wire.data(), wire.size(), cfg));
    }

    // Max-abs budget: tight budget forces raw fallback (or fails closed).
    {
        KvTensorCodecConfig acfg = base_cfg();
        acfg.max_rank = 1;
        acfg.max_rel_error = 1.0;
        acfg.max_abs_error = 1e-9;
        acfg.lossless_fallback = false;
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        const KvTensorStatus rc =
            kv_tensor_encode(data.data(), sh, acfg, wire, &st);
        CHECK_MSG(rc == KvTensorStatus::ErrorBudgetUnsatisfiable,
                  std::string("max-abs tight: ") + kv_tensor_status_reason(rc));
        acfg.lossless_fallback = true;
        const KvTensorStatus rc2 =
            kv_tensor_encode(data.data(), sh, acfg, wire, &st);
        CHECK(rc2 == KvTensorStatus::Ok);
        CHECK(st.lossless);
        CHECK(st.max_abs_error == 0.0);
        CHECK(st.abs_budget_ok);
    }

    // Byte budget smaller than lossless wire fails closed.
    {
        KvTensorCodecConfig bcfg = base_cfg();
        bcfg.max_rank = 2;
        bcfg.max_rel_error = 0.01;
        bcfg.lossless_fallback = true;
        bcfg.max_bytes = kKvTensorHeaderBytes + 16;
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        const KvTensorStatus rc =
            kv_tensor_encode(data.data(), sh, bcfg, wire, &st);
        CHECK(rc == KvTensorStatus::ByteBudgetUnsatisfiable ||
              rc == KvTensorStatus::ErrorBudgetUnsatisfiable);
        CHECK(rc != KvTensorStatus::Ok);
    }
}

void test_quantization_and_reshape() {
    reseed(0xC0DE005ULL);
    const uint32_t d0 = 4, d1 = 32, d2 = 16;
    const std::vector<float> data = make_tt_tensor(d0, d1, d2, 2, 2, 1.0f);
    const KvTensorShape sh = shape3(d0, d1, d2);

    KvTensorCodecConfig f32cfg = base_cfg();
    f32cfg.max_rank = 4;
    f32cfg.max_rel_error = 0.02;
    f32cfg.core_bit_ladder = { 0 };
    std::vector<uint8_t> f32wire;
    KvTensorEncodeStats f32st;
    CHECK(kv_tensor_encode(data.data(), sh, f32cfg, f32wire, &f32st) ==
          KvTensorStatus::Ok);

    for (uint8_t bits : { static_cast<uint8_t>(8), static_cast<uint8_t>(16) }) {
        KvTensorCodecConfig qcfg = f32cfg;
        qcfg.core_bit_ladder = { bits };
        qcfg.max_rel_error = (bits == 8) ? 0.02 : 0.005;
        std::vector<uint8_t> qwire;
        KvTensorEncodeStats qst;
        const KvTensorStatus rc =
            kv_tensor_encode(data.data(), sh, qcfg, qwire, &qst);
        CHECK_MSG(rc == KvTensorStatus::Ok,
                  std::string("quantized encode: ") + kv_tensor_status_reason(rc));
        if (rc != KvTensorStatus::Ok) continue;
        CHECK(qst.quantized);
        CHECK(qst.core_bits == bits);
        CHECK(qst.rel_frobenius_error <= qcfg.max_rel_error);
        CHECK(qst.error_budget_ok);
        CHECK(qst.wire_bytes == qwire.size());
        CHECK(qst.wire_bytes < f32st.wire_bytes);
        std::vector<float> dec;
        KvTensorDecodeStats dst;
        CHECK(kv_tensor_decode(qwire.data(), qwire.size(), dec, &dst) ==
              KvTensorStatus::Ok);
        CHECK(dst.quantized && dst.core_bits == bits);
        const Metrics m = measure(data, dec);
        CHECK(std::fabs(m.rel - qst.rel_frobenius_error) < 1e-12);
        CHECK(m.rel <= qcfg.max_rel_error);
        std::printf("  quant bits=%u wire=%llu (f32=%llu) rel=%.6g ranks=(%u,%u)\n",
                    static_cast<unsigned>(bits),
                    static_cast<unsigned long long>(qst.wire_bytes),
                    static_cast<unsigned long long>(f32st.wire_bytes),
                    qst.rel_frobenius_error, qst.rank0, qst.rank1);
    }

    // Ladder {0,8} must pick the smallest feasible wire (quantized here).
    {
        KvTensorCodecConfig lcfg = f32cfg;
        lcfg.core_bit_ladder = { 0, 8 };
        lcfg.max_rel_error = 0.02;
        std::vector<uint8_t> lwire;
        KvTensorEncodeStats lst;
        CHECK(kv_tensor_encode(data.data(), sh, lcfg, lwire, &lst) ==
              KvTensorStatus::Ok);
        CHECK(lst.wire_bytes <= f32st.wire_bytes);
        CHECK(lst.wire_bytes == lwire.size());
        CHECK(lst.rel_frobenius_error <= lcfg.max_rel_error);
        if (lst.wire_bytes < f32st.wire_bytes) {
            CHECK(lst.quantized && lst.core_bits == 8);
        }
    }

    // 2D matrix input.
    reseed(0xC0DE006ULL);
    const uint32_t rows = 12, cols = 7;
    const std::vector<float> mat = make_matrix_lowrank(rows, cols, 3);
    const KvTensorShape msh = shape2(rows, cols);
    {
        KvTensorCodecConfig mcfg = base_cfg();
        mcfg.max_rank = 4;
        mcfg.max_rel_error = 0.01;
        std::vector<uint8_t> mwire;
        KvTensorEncodeStats mst;
        const KvTensorStatus rc =
            kv_tensor_encode(mat.data(), msh, mcfg, mwire, &mst);
        CHECK_MSG(rc == KvTensorStatus::Ok,
                  std::string("matrix encode: ") + kv_tensor_status_reason(rc));
        CHECK(mst.mode == kKvTensorModeMatrix2D);
        CHECK(mst.d0 == rows && mst.d1 == cols && mst.d2 == 1);
        CHECK(mst.core_count == 2);
        CHECK(mst.rank1 == 0);
        CHECK(mst.rel_frobenius_error <= mcfg.max_rel_error);
        CHECK(mst.wire_bytes == mwire.size());
        std::vector<float> dec;
        KvTensorDecodeStats dst;
        CHECK(kv_tensor_decode(mwire.data(), mwire.size(), dec, &dst) ==
              KvTensorStatus::Ok);
        CHECK(dec.size() == mat.size());
        CHECK(dst.mode == kKvTensorModeMatrix2D);
        CHECK(measure(mat, dec).rel <= mcfg.max_rel_error);

        // Fixed matrix rank monotonicity + error agreement.
        double prev = 1e300;
        for (uint32_t r = 1; r <= 4; ++r) {
            KvTensorTtCores cores;
            CHECK(kv_tensor_decompose_fixed(mat.data(), msh,
                                            KvTensorReshape::AsGiven, r, 0, cores) ==
                  KvTensorStatus::Ok);
            CHECK(cores.core_count == 2);
            CHECK(cores.core0.size() == static_cast<size_t>(rows) * r);
            CHECK(cores.core1.size() == static_cast<size_t>(r) * cols);
            CHECK(cores.core2.empty());
            std::vector<float> rec;
            CHECK(kv_tensor_reconstruct(cores, rec) == KvTensorStatus::Ok);
            const Metrics fm = measure(mat, rec);
            CHECK(std::fabs(fm.rel - cores.rel_frobenius_error) < 1e-12);
            CHECK(fm.rel <= prev + 1e-7);
            prev = fm.rel;
        }
    }

    // 3D reshaped as matrix (mode 2): logical shape preserved on wire.
    {
        KvTensorCodecConfig rcfg = base_cfg();
        rcfg.reshape = KvTensorReshape::ForceMatrix;
        rcfg.max_rank = 4;
        rcfg.max_rel_error = 0.01;
        std::vector<uint8_t> rwire;
        KvTensorEncodeStats rst;
        const KvTensorStatus rc =
            kv_tensor_encode(data.data(), sh, rcfg, rwire, &rst);
        CHECK_MSG(rc == KvTensorStatus::Ok,
                  std::string("reshaped matrix encode: ") +
                      kv_tensor_status_reason(rc));
        CHECK(rst.mode == kKvTensorModeReshapedMatrix);
        CHECK(rst.d0 == d0 && rst.d1 == d1 && rst.d2 == d2);
        CHECK(rst.core_count == 2);
        CHECK(rst.rel_frobenius_error <= rcfg.max_rel_error);
        std::vector<float> dec;
        KvTensorDecodeStats dst;
        CHECK(kv_tensor_decode(rwire.data(), rwire.size(), dec, &dst) ==
              KvTensorStatus::Ok);
        CHECK(dec.size() == data.size());
        CHECK(dst.mode == kKvTensorModeReshapedMatrix);
        CHECK(dst.d0 == d0 && dst.d1 == d1 && dst.d2 == d2);
        CHECK(measure(data, dec).rel <= rcfg.max_rel_error);
    }
}

void test_guards_tamper_and_receipts() {
    reseed(0xFACE007ULL);
    const uint32_t d0 = 4, d1 = 16, d2 = 8;
    const std::vector<float> data = make_tt_tensor(d0, d1, d2, 2, 2, 1.0f);
    const KvTensorShape sh = shape3(d0, d1, d2);

    // Encode guards.
    {
        KvTensorCodecConfig cfg = base_cfg();
        std::vector<uint8_t> wire;
        KvTensorEncodeStats st;
        CHECK(kv_tensor_encode(nullptr, sh, cfg, wire, &st) ==
              KvTensorStatus::InvalidArgument);
        CHECK(kv_tensor_encode(data.data(), shape3(0, 2, 2), cfg, wire, &st) ==
              KvTensorStatus::ShapeMismatch);
        CHECK(kv_tensor_encode(data.data(), shape3(200, 200, 200), cfg, wire, &st) ==
              KvTensorStatus::ShapeOverflow);
        std::vector<float> nan_data = data;
        nan_data[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(kv_tensor_encode(nan_data.data(), sh, cfg, wire, &st) ==
              KvTensorStatus::NonFiniteInput);
        std::vector<float> inf_data = data;
        inf_data[7] = std::numeric_limits<float>::infinity();
        CHECK(kv_tensor_encode(inf_data.data(), sh, cfg, wire, &st) ==
              KvTensorStatus::NonFiniteInput);
        KvTensorCodecConfig rcfg = base_cfg();
        rcfg.min_rank = 4;
        CHECK(kv_tensor_encode(data.data(), shape3(2, 4, 3), rcfg, wire, &st) ==
              KvTensorStatus::RankInfeasible);
        KvTensorCodecConfig badcfg = base_cfg();
        badcfg.core_bit_ladder = { 7 };
        CHECK(kv_tensor_encode(data.data(), sh, badcfg, wire, &st) ==
              KvTensorStatus::InvalidConfig);
        // Fixed rank guards.
        KvTensorTtCores cores;
        CHECK(kv_tensor_decompose_fixed(data.data(), sh, KvTensorReshape::AsGiven,
                                        0, 2, cores) ==
              KvTensorStatus::RankInfeasible);
        CHECK(kv_tensor_decompose_fixed(data.data(), sh, KvTensorReshape::AsGiven,
                                        99, 2, cores) ==
              KvTensorStatus::RankInfeasible);
        CHECK(kv_tensor_decompose_fixed(data.data(), sh, KvTensorReshape::AsGiven,
                                        2, 99, cores) ==
              KvTensorStatus::RankInfeasible);
    }
    {
        // Reconstruct guards cleanly (without leaks).
        KvTensorTtCores cores;
        CHECK(kv_tensor_decompose_fixed(data.data(), sh, KvTensorReshape::AsGiven,
                                        1, 1, cores) == KvTensorStatus::Ok);
        std::vector<float> out;
        KvTensorTtCores bad = cores;
        bad.core1.pop_back();
        CHECK(kv_tensor_reconstruct(bad, out) == KvTensorStatus::MalformedPayload);
        bad = cores;
        bad.core0[0] = std::numeric_limits<float>::infinity();
        CHECK(kv_tensor_reconstruct(bad, out) == KvTensorStatus::DecodeNonFinite);
        bad = cores;
        bad.core_count = 2;
        CHECK(kv_tensor_reconstruct(bad, out) == KvTensorStatus::RankGuard);
    }

    // Build a valid TT wire and a valid quantized wire for tamper tests.
    KvTensorCodecConfig cfg = base_cfg();
    cfg.max_rank = 4;
    cfg.max_rel_error = 0.05;
    cfg.lossless_fallback = false;
    std::vector<uint8_t> wire;
    KvTensorEncodeStats st;
    CHECK(kv_tensor_encode(data.data(), sh, cfg, wire, &st) == KvTensorStatus::Ok);
    CHECK(wire.size() >= kKvTensorHeaderBytes + 8);

    // Decode input-size guards.
    {
        std::vector<float> out;
        CHECK(kv_tensor_decode(nullptr, 0, out, nullptr) ==
              KvTensorStatus::InvalidArgument);
        CHECK(kv_tensor_decode(wire.data(), 0, out, nullptr) ==
              KvTensorStatus::TruncatedWire);
        CHECK(kv_tensor_decode(wire.data(), kKvTensorHeaderBytes - 1, out, nullptr) ==
              KvTensorStatus::TruncatedWire);
        CHECK(kv_tensor_decode(wire.data(), wire.size() - 1, out, nullptr) ==
              KvTensorStatus::TruncatedWire);
        std::vector<uint8_t> extra = wire;
        extra.push_back(0xAAu);
        CHECK(kv_tensor_decode(extra.data(), extra.size(), out, nullptr) ==
              KvTensorStatus::TrailingBytes);
    }

    auto check_mut = [&](size_t off, uint8_t mask, KvTensorStatus expect,
                         bool reseal_after = false) {
        std::vector<uint8_t> w = wire;
        if (off < w.size()) w[off] ^= mask;
        if (reseal_after) reseal(w);
        std::vector<float> o;
        const KvTensorStatus rc = kv_tensor_decode(w.data(), w.size(), o, nullptr);
        CHECK_MSG(rc == expect,
                  std::string("tamper offset ") + std::to_string(off) +
                      " got " + kv_tensor_status_reason(rc) +
                      " expected " + kv_tensor_status_reason(expect));
    };
    check_mut(0, 0x01u, KvTensorStatus::BadMagic);
    check_mut(4, 0x01u, KvTensorStatus::UnsupportedVersion);
    check_mut(6, 0x02u, KvTensorStatus::UnsupportedCodec);
    check_mut(7, 0x03u, KvTensorStatus::UnsupportedMode);
    check_mut(8, 0x80u, KvTensorStatus::ChecksumMismatch);
    check_mut(9, 0x01u, KvTensorStatus::ChecksumMismatch);
    check_mut(64, 0x01u, KvTensorStatus::ChecksumMismatch);
    check_mut(80, 0x01u, KvTensorStatus::ShaMismatch);
    check_mut(95, 0x01u, KvTensorStatus::ShaMismatch);
    check_mut(kKvTensorHeaderBytes, 0x01u, KvTensorStatus::ChecksumMismatch);
    check_mut(10, 0x01u, KvTensorStatus::MalformedHeader, true);
    check_mut(11, 0x01u, KvTensorStatus::MalformedHeader, true);
    check_mut(44, 0x01u, KvTensorStatus::MalformedHeader, true);
    check_mut(72, 0x01u, KvTensorStatus::MalformedHeader, true);
    check_mut(120, 0x01u, KvTensorStatus::MalformedHeader, false);
    check_mut(12, 0x01u, KvTensorStatus::MalformedHeader, true); // d0 mismatch
    check_mut(9, 0x03u, KvTensorStatus::UnsupportedQuantBits, true);
    {
        // Decode dimension overflow guard (with valid integrity hashes).
        std::vector<uint8_t> w = wire;
        put_u32le(w, 12, kKvTensorMaxDim);
        put_u32le(w, 16, kKvTensorMaxDim);
        put_u32le(w, 20, kKvTensorMaxDim);
        reseal(w);
        std::vector<float> o;
        CHECK(kv_tensor_decode(w.data(), w.size(), o, nullptr) ==
              KvTensorStatus::DecodeOverflow);
    }
    put_u32le(wire, 24, 0xFFFFFFFFu);
    {
        std::vector<uint8_t> w = wire;
        reseal(w);
        std::vector<float> o;
        CHECK(kv_tensor_decode(w.data(), w.size(), o, nullptr) ==
              KvTensorStatus::RankGuard);
    }
    put_u32le(wire, 24, 0);
    {
        std::vector<uint8_t> w = wire;
        reseal(w);
        std::vector<float> o;
        CHECK(kv_tensor_decode(w.data(), w.size(), o, nullptr) ==
              KvTensorStatus::RankGuard);
    }
    // Restore rank0 from the original encode stats by re-encoding.
    CHECK(kv_tensor_encode(data.data(), sh, cfg, wire, &st) == KvTensorStatus::Ok);
    {
        std::vector<uint8_t> w = wire;
        w[40] = 9; // wrong core_count
        reseal(w);
        std::vector<float> o;
        CHECK(kv_tensor_decode(w.data(), w.size(), o, nullptr) ==
              KvTensorStatus::RankGuard);
    }
    {
        // Raw fallback nonfinite payload with valid integrity must fail closed.
        KvTensorCodecConfig lcfg = base_cfg();
        lcfg.max_rank = 1;
        lcfg.max_rel_error = 0.0;
        lcfg.lossless_fallback = true;
        std::vector<uint8_t> rw;
        KvTensorEncodeStats rst;
        CHECK(kv_tensor_encode(data.data(), sh, lcfg, rw, &rst) == KvTensorStatus::Ok);
        CHECK(rst.lossless);
        put_u32le(rw, kKvTensorHeaderBytes, 0x7FC00000u); // NaN f32 payload
        reseal(rw);
        std::vector<float> o;
        CHECK(kv_tensor_decode(rw.data(), rw.size(), o, nullptr) ==
              KvTensorStatus::DecodeNonFinite);
    }
    {
        // Quantized payload: zero scale with nonzero code is malformed.
        KvTensorCodecConfig qcfg = base_cfg();
        qcfg.max_rank = 4;
        qcfg.max_rel_error = 0.5;
        qcfg.core_bit_ladder = { 8 };
        std::vector<uint8_t> qw;
        KvTensorEncodeStats qst;
        CHECK(kv_tensor_encode(data.data(), sh, qcfg, qw, &qst) == KvTensorStatus::Ok);
        CHECK(qst.quantized && qst.core_bits == 8);
        put_u32le(qw, kKvTensorHeaderBytes, 0); // first core scale = 0
        qw[kKvTensorHeaderBytes + 4] = 1;        // first code nonzero
        reseal(qw);
        std::vector<float> o;
        KvTensorDecodeStats ds;
        CHECK(kv_tensor_decode(qw.data(), qw.size(), o, &ds) ==
              KvTensorStatus::MalformedPayload);
    }
    {
        // Decode output stats should be zeroed on failure.
        std::vector<uint8_t> bad = wire;
        bad[0] ^= 0xFFu;
        std::vector<float> o(3, 1.0f);
        KvTensorDecodeStats ds;
        ds.wire_bytes = 123;
        CHECK(kv_tensor_decode(bad.data(), bad.size(), o, &ds) ==
              KvTensorStatus::BadMagic);
        CHECK(o.empty());
        CHECK(ds.wire_bytes == 0);
    }
}

void test_vector_receipt_binding() {
    reseed(0x99AA008ULL);
    const std::vector<float> data = make_random(3, 8, 4);
    const KvTensorShape sh = shape3(3, 8, 4);
    KvTensorCodecConfig cfg = base_cfg();
    cfg.max_rank = 3;
    cfg.max_rel_error = 0.25;
    cfg.lossless_fallback = true;
    std::vector<uint8_t> wire1, wire2;
    KvTensorEncodeStats st1, st2;
    CHECK(kv_tensor_encode(data.data(), sh, cfg, wire1, &st1) == KvTensorStatus::Ok);
    // Different reshape/config changes the receipt and/or wire.
    KvTensorCodecConfig cfg2 = cfg;
    cfg2.reshape = KvTensorReshape::ForceMatrix;
    CHECK(kv_tensor_encode(data.data(), sh, cfg2, wire2, &st2) == KvTensorStatus::Ok);
    CHECK(wire1 != wire2);
    CHECK(st1.receipt_sha256_hex != st2.receipt_sha256_hex);
    CHECK(kv_tensor_verify_receipt(st1, data.data(), data.size(),
                                   wire1.data(), wire1.size(), cfg));
    CHECK(kv_tensor_verify_receipt(st2, data.data(), data.size(),
                                   wire2.data(), wire2.size(), cfg2));
    CHECK(!kv_tensor_verify_receipt(st1, data.data(), data.size(),
                                    wire2.data(), wire2.size(), cfg));
    CHECK(!kv_tensor_verify_receipt(st1, data.data(), data.size() - 1,
                                    wire1.data(), wire1.size(), cfg));
    CHECK(!kv_tensor_verify_receipt(st1, data.data(), data.size(),
                                    wire1.data(), wire1.size() - 1, cfg));
}

} // namespace

int main() {
    std::printf("KVTT tests: SYNTHETIC fixtures only; classical CPU; "
                "no quantum claim\n");
    test_status_config_hashes();
    test_low_rank_roundtrip_baselines();
    test_structured_and_monotonic();
    test_random_honest_negative_and_lossless();
    test_quantization_and_reshape();
    test_guards_tamper_and_receipts();
    test_vector_receipt_binding();
    std::printf("SUMMARY passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
