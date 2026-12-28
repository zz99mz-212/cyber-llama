// Standalone C++17 tests for the SHARD-KV prototype codec (R203).
//
// ALL DATA IS SYNTHETIC (deterministic LCG) and the codec is classical CPU
// numerical code. No model, real KV cache, quantum algorithm or quantum
// speedup experiment is run or claimed here. Controls are the existing
// kv_quant_ladder (naive/rotated scalar quant) and mps_kv (low-rank only),
// plus a SHARD-KV rank-0 (quant-only) arm.

#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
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

using namespace cyber_llama;
using shardkv::ShardKvConfig;
using shardkv::ShardKvStats;
using shardkv::ShardKvStatus;

struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed) : state(seed) {}
    double unit() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
    float range(float a, float b) {
        return static_cast<float>(a + (b - a) * unit());
    }
};

std::vector<float> make_lowrank(uint32_t T, uint32_t d, uint32_t r,
                                double noise_amp, uint64_t seed) {
    Lcg lcg(seed);
    std::vector<double> a(static_cast<size_t>(T) * r);
    std::vector<double> b(static_cast<size_t>(d) * r);
    for (double & x : a) x = lcg.range(-1.0f, 1.0f);
    for (double & x : b) x = lcg.range(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(T) * d);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < d; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < r; ++k) {
                s += a[static_cast<size_t>(t) * r + k] * b[static_cast<size_t>(j) * r + k];
            }
            s += noise_amp * (lcg.unit() * 2.0 - 1.0);
            x[static_cast<size_t>(t) * d + j] = static_cast<float>(s);
        }
    }
    return x;
}

std::vector<float> make_periodic(uint32_t T, uint32_t d) {
    std::vector<float> x(static_cast<size_t>(T) * d);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < d; ++j) {
            const double td = static_cast<double>(t);
            const double jd = static_cast<double>(j);
            x[static_cast<size_t>(t) * d + j] = static_cast<float>(
                    std::sin(0.13 * td) * std::cos(0.07 * jd) +
                    0.5 * std::cos(0.05 * td) * std::sin(0.11 * jd));
        }
    }
    return x;
}

std::vector<float> make_outlier(uint32_t T, uint32_t d, size_t outlier_idx,
                                float outlier_val, uint64_t seed) {
    Lcg lcg(seed);
    std::vector<float> x(static_cast<size_t>(T) * d);
    for (float & v : x) v = lcg.range(-1.0f, 1.0f);
    x[outlier_idx] = outlier_val;
    return x;
}

std::vector<float> make_random(uint32_t T, uint32_t d, float scale, uint64_t seed) {
    Lcg lcg(seed);
    std::vector<float> x(static_cast<size_t>(T) * d);
    for (float & v : x) v = lcg.range(-scale, scale);
    return x;
}

double rel_frob(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        se += d * d;
        sr += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

double rel_frob_excluding(const std::vector<float> & a, const std::vector<float> & b,
                          size_t exclude) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (i == exclude) continue;
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        se += d * d;
        sr += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

ShardKvConfig default_cfg() {
    ShardKvConfig cfg;
    cfg.max_rank = 8;
    cfg.rank_energy_tail = 0.01;
    cfg.group_size = 32;
    cfg.target_residual_bits = 2.0;
    cfg.rotate = true;
    cfg.residual_fwht = false;
    cfg.allow_lossless_fallback = false;
    cfg.max_rel_error = 1.0; // Pareto probes: never fallback, measure lossy
    return cfg;
}

struct RoundTrip {
    ShardKvStatus status = ShardKvStatus::InvalidArgument;
    ShardKvStats stats;
    std::vector<uint8_t> wire;
    std::vector<float> back;
};

RoundTrip roundtrip(const std::vector<float> & data, uint32_t T, uint32_t d,
                    const float * salience, const ShardKvConfig & cfg) {
    RoundTrip rt;
    rt.status = shardkv::shard_kv_encode(data.data(), T, d, salience, cfg,
                                         rt.wire, &rt.stats);
    CHECK(rt.status == ShardKvStatus::Ok);
    if (rt.status != ShardKvStatus::Ok) return rt;
    uint32_t ot = 0, od = 0;
    ShardKvStats dst;
    const ShardKvStatus ds = shardkv::shard_kv_decode(rt.wire.data(), rt.wire.size(),
                                                      rt.back, &ot, &od, &dst);
    CHECK(ds == ShardKvStatus::Ok);
    CHECK(ot == T);
    CHECK(od == d);
    CHECK(rt.back.size() == data.size());
    return rt;
}

struct Point {
    size_t bytes = 0;
    double err = 1.0;
    uint32_t rank = 0;
};

Point kvql_point(const std::vector<float> & data, uint32_t T, uint32_t d,
                 uint8_t bits, bool rotate) {
    kvquant::KvQuantConfig cfg;
    cfg.block_size = 32;
    cfg.bits = bits;
    cfg.rotate = rotate;
    cfg.mode = kvquant::KvQuantMode::Symmetric;
    std::vector<uint8_t> wire;
    kvquant::KvQuantStats st;
    const kvquant::KvQuantStatus s = kvquant::kv_quant_encode(
            data.data(), data.size(), cfg, wire, &st);
    CHECK(s == kvquant::KvQuantStatus::Ok);
    std::vector<float> back;
    CHECK(kvquant::kv_quant_decode(wire.data(), wire.size(), back, &st) ==
          kvquant::KvQuantStatus::Ok);
    (void)T;
    (void)d;
    return Point{wire.size(), rel_frob(data, back), 0};
}

Point mps_best_point(const std::vector<float> & data, uint32_t T, uint32_t d,
                     uint32_t max_rank) {
    mps::MpsKvConfig probe;
    probe.max_rank = max_rank;
    probe.max_rel_error = 0.0;
    probe.power_iters = 24;
    probe.lossless_fallback = false;
    std::vector<uint8_t> wire;
    mps::MpsKvStats pst;
    (void)mps::mps_kv_compress(data.data(), T, d, probe, wire, &pst);
    const double achieved = pst.rel_frobenius_error;
    mps::MpsKvConfig cfg = probe;
    cfg.max_rel_error = std::min(1.0, achieved * 1.000001 + 1e-12);
    mps::MpsKvStats st;
    const int32_t rc = mps::mps_kv_compress(data.data(), T, d, cfg, wire, &st);
    CHECK(rc == 0);
    CHECK(st.rel_frobenius_error <= cfg.max_rel_error + 1e-12);
    return Point{wire.size(), st.rel_frobenius_error, st.rank_used};
}

bool dominates(const Point & a, const Point & b) {
    return a.bytes <= b.bytes && a.err <= b.err &&
           (a.bytes < b.bytes || a.err < b.err);
}

// -----------------------------------------------------------------------------

void test_low_rank_fixture_pareto() {
    const uint32_t T = 128;
    const uint32_t d = 64;
    const std::vector<float> data = make_lowrank(T, d, 4, 0.05, 0xC0FFEE123ULL);

    std::vector<Point> shard_pts;
    for (double tb : {0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0}) {
        ShardKvConfig cfg = default_cfg();
        cfg.target_residual_bits = tb;
        const RoundTrip rt = roundtrip(data, T, d, nullptr, cfg);
        CHECK(rt.status == ShardKvStatus::Ok);
        CHECK(rt.stats.rank == 4);
        CHECK(rt.stats.has_base);
        CHECK(rt.stats.rotated);
        CHECK(!rt.stats.residual_fwht);
        CHECK(rt.stats.wire_bytes == rt.wire.size());
        CHECK(rt.stats.raw_bytes == static_cast<uint64_t>(data.size()) * 4ULL);
        const double err = rel_frob(data, rt.back);
        CHECK(std::fabs(err - rt.stats.rel_frobenius_error) < 1e-12);
        shard_pts.push_back(Point{rt.wire.size(), err, rt.stats.rank});
    }
    // More residual bits -> more bytes and (on this noisy fixture) less error.
    for (size_t i = 1; i < shard_pts.size(); ++i) {
        CHECK(shard_pts[i].bytes > shard_pts[i - 1].bytes);
    }
    CHECK(shard_pts[4].err < shard_pts[2].err); // 3-bit vs 1-bit
    CHECK(shard_pts[2].err < shard_pts[0].err); // 1-bit vs base-only
    CHECK(shard_pts[5].err < shard_pts[3].err); // 4-bit vs 2-bit

    // Effective bits include metadata; report honest bits/element.
    ShardKvConfig cfg4 = default_cfg();
    cfg4.target_residual_bits = 4.0;
    const RoundTrip rt4 = roundtrip(data, T, d, nullptr, cfg4);
    CHECK(rt4.wire.size() < data.size() * 4 / 3); // > 3x raw bytes saving
    CHECK(rt4.stats.bits_per_element < 9.0);
    CHECK(rt4.stats.compression_ratio > 3.0);

    // Control 1: naive per-block scalar quant (KVQL, no rotation) and Q8 rotated.
    const Point naive_q8 = kvql_point(data, T, d, 8, false);
    const Point naive_q4 = kvql_point(data, T, d, 4, false);
    const Point rot_q8 = kvql_point(data, T, d, 8, true);
    CHECK(naive_q8.err < naive_q4.err);
    bool dom_naive = false;
    bool dom_rot = false;
    for (const Point & p : shard_pts) {
        if (dominates(p, naive_q8)) dom_naive = true;
        if (dominates(p, rot_q8)) dom_rot = true;
    }
    CHECK_MSG(dom_naive, "SHARD-KV should Pareto-dominate naive Q8 on low-rank fixture");
    CHECK_MSG(dom_rot, "SHARD-KV should Pareto-dominate rotated Q8 on low-rank fixture");

    // Control 2: MPS/TT-only at the same max_rank budget (best quality point).
    const Point mps_best = mps_best_point(data, T, d, 16);
    bool dom_mps = false;
    for (const Point & p : shard_pts) {
        if (dominates(p, mps_best)) dom_mps = true;
    }
    CHECK_MSG(dom_mps, "SHARD-KV should Pareto-dominate MPS-only best point");

    // Control 3: SHARD-KV with the base disabled (quant-only arm) at 4 bits.
    ShardKvConfig cfg_qonly = cfg4;
    cfg_qonly.max_rank = 0;
    const RoundTrip qonly = roundtrip(data, T, d, nullptr, cfg_qonly);
    CHECK(qonly.stats.rank == 0);
    CHECK(rt4.back.size() == qonly.back.size());
    const double err_qonly = rel_frob(data, qonly.back);
    const double err_full = rel_frob(data, rt4.back);
    CHECK_MSG(err_full < err_qonly * 0.5,
              "low-rank base should beat quant-only arm on low-rank fixture");
    CHECK(qonly.wire.size() <= rt4.wire.size() + 8);

    // Exact low-rank (zero noise): near-float precision at < 15% of raw bytes.
    const std::vector<float> exact = make_lowrank(T, d, 4, 0.0, 0xBEEF77ULL);
    ShardKvConfig cfg0 = default_cfg();
    cfg0.target_residual_bits = 0.0;
    const RoundTrip rt_exact = roundtrip(exact, T, d, nullptr, cfg0);
    CHECK(rt_exact.stats.rank == 4);
    CHECK(rt_exact.wire.size() * 100 < exact.size() * 4 * 15);
    CHECK(rel_frob(exact, rt_exact.back) < 1e-5);
    const Point exact_q8 = kvql_point(exact, T, d, 8, false);
    bool dom_exact = false;
    for (const Point & p : shard_pts) {
        (void)p;
    }
    // Use an explicit point for the exact fixture.
    const Point exact_shard{rt_exact.wire.size(), rel_frob(exact, rt_exact.back), 4};
    dom_exact = dominates(exact_shard, exact_q8);
    CHECK_MSG(dom_exact, "exact low-rank SHARD point should dominate naive Q8");
}

void test_synthetic_fixtures() {
    // Periodic fixture: rank 2 structure, base captures it cheaply.
    const uint32_t T = 64;
    const uint32_t d = 64;
    const std::vector<float> periodic = make_periodic(T, d);
    ShardKvConfig cfg = default_cfg();
    cfg.target_residual_bits = 0.0;
    const RoundTrip rt_per = roundtrip(periodic, T, d, nullptr, cfg);
    CHECK(rt_per.stats.status == ShardKvStatus::Ok);
    CHECK(rt_per.stats.rank >= 1 && rt_per.stats.rank <= 4);
    CHECK(rt_per.stats.base_bytes > 0);
    CHECK(rt_per.stats.rel_frobenius_error < 1e-4);
    CHECK(rt_per.wire.size() * 2 < periodic.size() * 4);
    CHECK(rel_frob(periodic, rt_per.back) < 1e-4);

    // Outlier fixture: FWHT preconditioning should reduce the damage the
    // outlier inflicts on the rest of the block vs the unrotated control.
    // Both arms use the same adaptive bit budget and max bits (no group FWHT).
    const size_t out_idx = 5 * d + 9;
    const std::vector<float> outlier = make_outlier(T, d, out_idx, 50.0f, 0x5150ULL);
    ShardKvConfig rot_cfg = default_cfg();
    rot_cfg.max_rank = 0;
    rot_cfg.target_residual_bits = 3.0;
    rot_cfg.max_group_bits = 4;
    rot_cfg.rotate = true;
    rot_cfg.residual_fwht = false;
    ShardKvConfig flat_cfg = rot_cfg;
    flat_cfg.rotate = false;
    const RoundTrip rot = roundtrip(outlier, T, d, nullptr, rot_cfg);
    const RoundTrip flat = roundtrip(outlier, T, d, nullptr, flat_cfg);
    CHECK(rot.status == ShardKvStatus::Ok && flat.status == ShardKvStatus::Ok);
    const double rot_excl = rel_frob_excluding(outlier, rot.back, out_idx);
    const double flat_excl = rel_frob_excluding(outlier, flat.back, out_idx);
    CHECK_MSG(rot_excl < flat_excl * 0.6,
              "FWHT-rotated residual should beat unrotated on outlier block");
    CHECK_MSG(rel_frob(outlier, rot.back) < rel_frob(outlier, flat.back) * 0.6,
              "FWHT rotation should lower global outlier error too");
    CHECK(std::isfinite(rel_frob(outlier, rot.back)));
    // Near the outlier itself the error must not explode.
    CHECK(std::fabs(rot.back[out_idx] - outlier[out_idx]) < 20.0f);

    // High-entropy fixture: wide dynamic range, no low-rank structure. The
    // codec must still be lossy-valid and honest about skipping the base.
    const std::vector<float> high_entropy = make_random(T, d, 100.0f, 0xE0E0ULL);
    ShardKvConfig he_cfg = default_cfg();
    he_cfg.target_residual_bits = 4.0;
    he_cfg.max_rank = 8;
    const RoundTrip he = roundtrip(high_entropy, T, d, nullptr, he_cfg);
    CHECK(he.status == ShardKvStatus::Ok);
    CHECK(he.stats.rank == 0);
    CHECK(rel_frob(high_entropy, he.back) < 0.25);
    CHECK(he.wire.size() * 3 < high_entropy.size() * 4);
}

void test_random_negative_parity() {
    const uint32_t T = 128;
    const uint32_t d = 64;
    const std::vector<float> data = make_random(T, d, 1.0f, 0xDEADBEEF1234ULL);
    ShardKvConfig cfg = default_cfg();
    cfg.target_residual_bits = 4.0;
    const RoundTrip rt = roundtrip(data, T, d, nullptr, cfg);
    CHECK(rt.status == ShardKvStatus::Ok);
    CHECK_MSG(rt.stats.rank == 0, "random block should skip the low-rank base");
    CHECK(!rt.stats.has_base);
    const double err = rel_frob(data, rt.back);
    const Point kvql4 = kvql_point(data, T, d, 4, false);
    // Honest negative/parity: on random data SHARD-KV does not dominate naive
    // quant; its metadata overhead makes it slightly larger. Do not claim a win.
    CHECK_MSG(!dominates(Point{rt.wire.size(), err, 0}, kvql4),
              "random fixture must not show a fabricated SHARD-KV win");
    CHECK(err <= kvql4.err * 1.5);
    CHECK(err >= kvql4.err * 0.5);

    // Disabling vs enabling the rank cap yields the same rank-0 wire.
    ShardKvConfig cfg_r0 = cfg;
    cfg_r0.max_rank = 0;
    const RoundTrip rt_r0 = roundtrip(data, T, d, nullptr, cfg_r0);
    CHECK(rt_r0.stats.rank == 0);
    CHECK(rt_r0.wire == rt.wire);
}

void test_exact_lossless_fallback() {
    const uint32_t T = 64;
    const uint32_t d = 64;
    const std::vector<float> data = make_random(T, d, 2.5f, 0xABCDEF012345ULL);

    // Forced exact lane: bit-identical round trip.
    ShardKvConfig forced = default_cfg();
    forced.force_lossless = true;
    const RoundTrip rf = roundtrip(data, T, d, nullptr, forced);
    CHECK(rf.stats.lossless);
    CHECK(!rf.stats.fallback_used);
    CHECK(rf.stats.rel_frobenius_error == 0.0);
    CHECK(rf.wire.size() == shardkv::kShardKvHeaderBytes + data.size() * sizeof(float));
    CHECK(std::memcmp(rf.back.data(), data.data(), data.size() * sizeof(float)) == 0);

    // Certified error budget exceeded -> recorded exact fallback.
    ShardKvConfig auto_fb = default_cfg();
    auto_fb.allow_lossless_fallback = true;
    auto_fb.max_rel_error = 0.001;
    auto_fb.target_residual_bits = 1.0;
    const RoundTrip rfb = roundtrip(data, T, d, nullptr, auto_fb);
    CHECK(rfb.stats.lossless);
    CHECK(rfb.stats.fallback_used);
    CHECK(rfb.stats.rel_frobenius_error == 0.0);
    CHECK(std::memcmp(rfb.back.data(), data.data(), data.size() * sizeof(float)) == 0);
    const shardkv::ShardKvReceipt rcp = shardkv::shard_kv_receipt(rfb.wire, rfb.stats);
    CHECK(rcp.lossless);
    CHECK(rcp.fallback_used);

    // Same budget without fallback -> typed RED failure and cleared wire.
    ShardKvConfig no_fb = auto_fb;
    no_fb.allow_lossless_fallback = false;
    std::vector<uint8_t> wire(16, 0xEEu);
    ShardKvStats st;
    const ShardKvStatus s = shardkv::shard_kv_encode(
            data.data(), T, d, nullptr, no_fb, wire, &st);
    CHECK(s == ShardKvStatus::ErrorBudgetUnsatisfiable);
    CHECK(wire.empty());
    CHECK(st.status == ShardKvStatus::ErrorBudgetUnsatisfiable);
    CHECK(std::string(shardkv::shard_kv_status_reason(s)) ==
          "RED:error-budget-unsatisfiable");
    std::vector<float> out;
    CHECK(shardkv::shard_kv_decode(nullptr, 0, out) == ShardKvStatus::InvalidArgument);
}

void test_tamper_truncation_guards() {
    const uint32_t T = 64;
    const uint32_t d = 64;
    const std::vector<float> data = make_lowrank(T, d, 4, 0.03, 0x7777ULL);
    ShardKvConfig cfg = default_cfg();
    cfg.target_residual_bits = 2.0;
    const RoundTrip rt = roundtrip(data, T, d, nullptr, cfg);
    std::vector<float> out;

    // Payload tamper -> checksum failure.
    {
        std::vector<uint8_t> w = rt.wire;
        w[w.size() - 3] ^= 0x01u;
        out.assign(1, 123.0f);
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::ChecksumMismatch);
        CHECK(out.empty());
    }
    // Magic tamper.
    {
        std::vector<uint8_t> w = rt.wire;
        w[0] = 'X';
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::BadMagic);
    }
    // Version tamper.
    {
        std::vector<uint8_t> w = rt.wire;
        w[4] = 2;
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::UnsupportedVersion);
    }
    // Header shape tamper -> shape guard before checksum.
    {
        std::vector<uint8_t> w = rt.wire;
        w[8] = static_cast<uint8_t>(w[8] + 1u);
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::ShapeMismatch);
    }
    // Header codec tamper -> rejected (malformed or checksum).
    {
        std::vector<uint8_t> w = rt.wire;
        w[6] = 1;
        const ShardKvStatus s = shardkv::shard_kv_decode(w.data(), w.size(), out);
        CHECK(!shardkv::shard_kv_ok(s));
    }
    // Header wire-sha tamper.
    {
        std::vector<uint8_t> w = rt.wire;
        w[110] ^= 0x80u;
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::ChecksumMismatch);
    }
    // Truncation by one byte.
    {
        std::vector<uint8_t> w(rt.wire.begin(), rt.wire.end() - 1);
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::TruncatedWire);
    }
    // Short header.
    {
        std::vector<uint8_t> w(rt.wire.begin(), rt.wire.begin() + 20);
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::TruncatedWire);
    }
    // Trailing byte.
    {
        std::vector<uint8_t> w = rt.wire;
        w.push_back(0xABu);
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::MalformedPayload);
    }
    // Raw wire tamper.
    {
        ShardKvConfig raw = cfg;
        raw.force_lossless = true;
        const RoundTrip rr = roundtrip(data, T, d, nullptr, raw);
        std::vector<uint8_t> w = rr.wire;
        w.back() ^= 0x01u;
        CHECK(shardkv::shard_kv_decode(w.data(), w.size(), out) ==
              ShardKvStatus::ChecksumMismatch);
    }

    // Encode guards.
    ShardKvConfig good = default_cfg();
    std::vector<uint8_t> wire;
    ShardKvStats st;
    CHECK(shardkv::shard_kv_encode(nullptr, T, d, nullptr, good, wire, &st) ==
          ShardKvStatus::InvalidArgument);
    CHECK(shardkv::shard_kv_encode(data.data(), 0, d, nullptr, good, wire, &st) ==
          ShardKvStatus::ShapeMismatch);
    CHECK(shardkv::shard_kv_encode(data.data(), T, 0, nullptr, good, wire, &st) ==
          ShardKvStatus::ShapeMismatch);
    {
        ShardKvConfig small = good;
        small.max_tokens = 16;
        CHECK(shardkv::shard_kv_encode(data.data(), T, d, nullptr, small, wire, &st) ==
              ShardKvStatus::SizeLimitExceeded);
        ShardKvConfig small_dim = good;
        small_dim.max_dim = 16;
        CHECK(shardkv::shard_kv_encode(data.data(), T, d, nullptr, small_dim, wire, &st) ==
              ShardKvStatus::SizeLimitExceeded);
        ShardKvConfig small_elems = good;
        small_elems.max_elements = 100;
        CHECK(shardkv::shard_kv_encode(data.data(), T, d, nullptr, small_elems, wire, &st) ==
              ShardKvStatus::SizeLimitExceeded);
    }
    {
        std::vector<float> bad = data;
        bad[7] = std::numeric_limits<float>::quiet_NaN();
        CHECK(shardkv::shard_kv_encode(bad.data(), T, d, nullptr, good, wire, &st) ==
              ShardKvStatus::NonFiniteInput);
        bad[7] = std::numeric_limits<float>::infinity();
        CHECK(shardkv::shard_kv_encode(bad.data(), T, d, nullptr, good, wire, &st) ==
              ShardKvStatus::NonFiniteInput);
        std::vector<float> sal(static_cast<size_t>(T), 1.0f);
        sal[2] = -1.0f;
        CHECK(shardkv::shard_kv_encode(data.data(), T, d, sal.data(), good, wire, &st) ==
              ShardKvStatus::InvalidArgument);
        sal[2] = std::numeric_limits<float>::quiet_NaN();
        CHECK(shardkv::shard_kv_encode(data.data(), T, d, sal.data(), good, wire, &st) ==
              ShardKvStatus::NonFiniteInput);
    }
    // Config validation and typed failures.
    CHECK(shardkv::shard_kv_config_valid(good));
    {
        ShardKvConfig c = good; c.max_rank = 65; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.max_rank = 0; CHECK(shardkv::shard_kv_config_valid(c));
        c = good; c.rank_energy_tail = 1.5; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.group_size = 0; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.target_residual_bits = -1.0; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.target_residual_bits = std::numeric_limits<double>::quiet_NaN();
        CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.min_group_bits = 5; c.max_group_bits = 4;
        CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.max_group_bits = 13; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.group_size = 24; c.residual_fwht = true;
        CHECK(!shardkv::shard_kv_config_valid(c));
        c.residual_fwht = false; CHECK(shardkv::shard_kv_config_valid(c));
        c = good; c.use_qjl = true; c.qjl_projections = 0;
        CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.use_qjl = true; c.qjl_projections = 257;
        CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.max_rel_error = 2.0; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.max_tokens = 0; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.max_dim = 0; CHECK(!shardkv::shard_kv_config_valid(c));
        c = good; c.max_elements = 0; CHECK(!shardkv::shard_kv_config_valid(c));
        ShardKvConfig bad_cfg = good;
        bad_cfg.group_size = 0;
        CHECK(shardkv::shard_kv_encode(data.data(), T, d, nullptr, bad_cfg, wire, &st) ==
              ShardKvStatus::InvalidConfig);
    }
    CHECK(std::string(shardkv::shard_kv_status_reason(ShardKvStatus::NonFiniteInput)) ==
          "NODATA:nonfinite-input");
    CHECK(std::string(shardkv::shard_kv_status_reason(ShardKvStatus::ChecksumMismatch)) ==
          "RED:checksum-mismatch");
    CHECK(std::string(shardkv::shard_kv_status_reason(ShardKvStatus::Ok)) == "OK");
    CHECK(std::string(shardkv::shard_kv_execution_class()) == "classical-cpu");
}

void test_determinism_receipt_qjl() {
    const uint32_t T = 64;
    const uint32_t d = 64;
    const std::vector<float> data = make_lowrank(T, d, 4, 0.04, 0xCAFEULL);
    ShardKvConfig cfg = default_cfg();
    cfg.target_residual_bits = 2.0;

    const RoundTrip a = roundtrip(data, T, d, nullptr, cfg);
    const RoundTrip b = roundtrip(data, T, d, nullptr, cfg);
    CHECK(a.wire == b.wire);
    CHECK(a.stats.rel_frobenius_error == b.stats.rel_frobenius_error);
    CHECK(a.stats.mae == b.stats.mae);
    CHECK(a.stats.max_abs_error >= a.stats.mae);

    const shardkv::ShardKvReceipt r1 = shardkv::shard_kv_receipt(a.wire, a.stats);
    const shardkv::ShardKvReceipt r2 = shardkv::shard_kv_receipt(b.wire, b.stats);
    CHECK(std::memcmp(r1.wire_digest, r2.wire_digest, 32) == 0);
    CHECK(std::memcmp(r1.raw_digest, r2.raw_digest, 32) == 0);
    CHECK(r1.wire_bytes == a.wire.size());
    CHECK(r1.rank == a.stats.rank);
    CHECK(r1.rotated && !r1.residual_fwht && !r1.qjl_enabled);
    const std::string h1 = shardkv::shard_kv_digest_hex(r1.wire_digest);
    const std::string h2 = shardkv::shard_kv_digest_hex(r2.wire_digest);
    CHECK(h1.size() == 64);
    CHECK(h1 == h2);
    CHECK(h1.find_first_not_of("0123456789abcdef") == std::string::npos);
    const std::string can1 = shardkv::shard_kv_receipt_canonical(r1);
    const std::string can2 = shardkv::shard_kv_receipt_canonical(r2);
    CHECK(can1 == can2);
    CHECK(can1.find("shard-kv-receipt/v1") == 0);
    CHECK(can1.find(h1) != std::string::npos);

    // Different input -> different digest.
    std::vector<float> other = data;
    other[0] += 0.5f;
    const RoundTrip c = roundtrip(other, T, d, nullptr, cfg);
    const shardkv::ShardKvReceipt r3 = shardkv::shard_kv_receipt(c.wire, c.stats);
    CHECK(std::memcmp(r1.wire_digest, r3.wire_digest, 32) != 0);
    CHECK(std::memcmp(r1.raw_digest, r3.raw_digest, 32) != 0);

    // Salience is accepted and changes allocation deterministically.
    std::vector<float> sal(static_cast<size_t>(T), 1.0f);
    for (uint32_t t = 0; t < T; ++t) sal[t] = (t < T / 2) ? 4.0f : 0.25f;
    const RoundTrip sa = roundtrip(data, T, d, sal.data(), cfg);
    const RoundTrip sb = roundtrip(data, T, d, sal.data(), cfg);
    CHECK(sa.wire == sb.wire);
    CHECK(sa.wire != a.wire);

    // QJL residual sketch: deterministic, costs the stated bytes, does not
    // change plain reconstruction (decode ignores the side sketch).
    ShardKvConfig qcfg = cfg;
    qcfg.use_qjl = true;
    qcfg.qjl_projections = 16;
    const RoundTrip qa = roundtrip(data, T, d, nullptr, qcfg);
    const RoundTrip qb = roundtrip(data, T, d, nullptr, qcfg);
    CHECK(qa.stats.qjl_enabled);
    CHECK(!a.stats.qjl_enabled);
    CHECK(qa.stats.sketch_bytes == static_cast<uint64_t>(T) * (4u + 2u));
    CHECK(qa.wire.size() == a.wire.size() + qa.stats.sketch_bytes);
    CHECK(qa.wire == qb.wire);
    CHECK(qa.back.size() == a.back.size());
    CHECK(std::memcmp(qa.back.data(), a.back.data(), a.back.size() * sizeof(float)) == 0);

    // Query dot API: exact decoded dot without sketch; finite deterministic
    // correction with the sketch; guards for bad token/query.
    std::vector<float> query(static_cast<size_t>(d));
    Lcg qlcg(0x1234ULL);
    for (float & v : query) v = qlcg.range(-1.0f, 1.0f);
    double dot_plain = 0.0;
    bool used = true;
    CHECK(shardkv::shard_kv_query_dot(a.wire.data(), a.wire.size(), 3,
                                      query.data(), &dot_plain, &used) == ShardKvStatus::Ok);
    CHECK(!used);
    double manual = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
        manual += static_cast<double>(query[j]) *
                  static_cast<double>(a.back[static_cast<size_t>(3) * d + j]);
    }
    CHECK(std::fabs(dot_plain - manual) < 1e-12);

    double dot_q1 = 0.0, dot_q2 = 0.0;
    bool used_q = false;
    CHECK(shardkv::shard_kv_query_dot(qa.wire.data(), qa.wire.size(), 3,
                                      query.data(), &dot_q1, &used_q) == ShardKvStatus::Ok);
    CHECK(used_q);
    CHECK(shardkv::shard_kv_query_dot(qa.wire.data(), qa.wire.size(), 3,
                                      query.data(), &dot_q2) == ShardKvStatus::Ok);
    CHECK(dot_q1 == dot_q2);
    CHECK(std::isfinite(dot_q1));
    bool any_correction = false;
    for (uint32_t t = 0; t < T; ++t) {
        double dq = 0.0, dp = 0.0;
        CHECK(shardkv::shard_kv_query_dot(qa.wire.data(), qa.wire.size(), t,
                                          query.data(), &dq) == ShardKvStatus::Ok);
        CHECK(shardkv::shard_kv_query_dot(a.wire.data(), a.wire.size(), t,
                                          query.data(), &dp) == ShardKvStatus::Ok);
        if (std::fabs(dq - dp) > 0.0) any_correction = true;
    }
    CHECK(any_correction);
    CHECK(shardkv::shard_kv_query_dot(qa.wire.data(), qa.wire.size(), T,
                                      query.data(), &dot_q1) ==
          ShardKvStatus::InvalidArgument);
    CHECK(shardkv::shard_kv_query_dot(qa.wire.data(), qa.wire.size(), 0,
                                      nullptr, &dot_q1) == ShardKvStatus::InvalidArgument);
    std::vector<float> badq = query;
    badq[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(shardkv::shard_kv_query_dot(qa.wire.data(), qa.wire.size(), 0,
                                      badq.data(), &dot_q1) == ShardKvStatus::NonFiniteInput);
}

void test_layout_options() {
    const uint32_t T = 48;
    const uint32_t d = 64;
    const std::vector<float> data = make_lowrank(T, d, 3, 0.03, 0x9999ULL);

    // Channel normalization + non-power-of-two residual group size (no group
    // FWHT) + partial final group.
    ShardKvConfig cfg = default_cfg();
    cfg.channel_norm = true;
    cfg.group_size = 24;
    cfg.residual_fwht = false;
    cfg.target_residual_bits = 2.5;
    cfg.max_rank = 4;
    RoundTrip rt = roundtrip(data, T, d, nullptr, cfg);
    CHECK(rt.status == ShardKvStatus::Ok);
    CHECK(rt.stats.channel_norm);
    CHECK(!rt.stats.residual_fwht);
    CHECK(rt.stats.group_count == (T * d + 23u) / 24u);
    CHECK(rel_frob(data, rt.back) < 0.08);
    CHECK(rt.stats.rel_frobenius_error < 0.08);

    // Rotation disabled, scalar quantization only, small scalar groups.
    ShardKvConfig tiny = default_cfg();
    tiny.rotate = false;
    tiny.residual_fwht = false;
    tiny.group_size = 8;
    tiny.min_group_bits = 1;
    tiny.max_rank = 0;
    tiny.target_residual_bits = 3.0;
    tiny.max_group_bits = 4;
    rt = roundtrip(data, T, d, nullptr, tiny);
    CHECK(rt.status == ShardKvStatus::Ok);
    CHECK(rt.stats.rank == 0);
    CHECK(rt.stats.min_group_bits_used >= 1);
    CHECK(rt.stats.max_group_bits_used <= 4);
    CHECK(std::isfinite(rel_frob(data, rt.back)));

    // Residual-group FWHT path (used as an explicit ablation).
    ShardKvConfig rf = default_cfg();
    rf.residual_fwht = true;
    rf.group_size = 16;
    rf.target_residual_bits = 2.0;
    rt = roundtrip(data, T, d, nullptr, rf);
    CHECK(rt.status == ShardKvStatus::Ok);
    CHECK(rt.stats.residual_fwht);
    CHECK(std::isfinite(rel_frob(data, rt.back)));

    // Forced min bits and small max bits honored.
    ShardKvConfig minb = default_cfg();
    minb.min_group_bits = 2;
    minb.max_group_bits = 2;
    minb.target_residual_bits = 2.0;
    rt = roundtrip(data, T, d, nullptr, minb);
    CHECK(rt.status == ShardKvStatus::Ok);
    CHECK(rt.stats.min_group_bits_used == 2);
    CHECK(rt.stats.max_group_bits_used == 2);
}

} // namespace

int main() {
    test_low_rank_fixture_pareto();
    test_synthetic_fixtures();
    test_random_negative_parity();
    test_exact_lossless_fallback();
    test_tamper_truncation_guards();
    test_determinism_receipt_qjl();
    test_layout_options();

    std::printf("shard_kv: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
