// Standalone C++17 unit test for direct compressed-KV attention adapters over
// the shipped KVMP (kv_mixed_precision_codec) and KVRE
// (kv_rot_entropy_codec) wires (R326). Zero external test framework
// dependencies.
//
// ALL synthetic fixtures in this file are SYNTHETIC. The one captured fixture
// is read-only model KV from /tmp/opencode/r214/capture/kv_extract.bin, labelled
// OBSERVED-CAPTURED, with SYNTHETIC seeded queries (the real queries were not
// captured). No raw prompt text or model weights are read.
//
// The implementation is classical CPU numerical code; no quantum algorithm,
// quantum speedup, GPU or model-quality claim is made.

#include "cyber_llama/kv_direct_attention_adapters.hpp"

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama;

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

// -----------------------------------------------------------------------------
// Deterministic synthetic data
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

std::vector<float> make_matrix(uint32_t rows, uint32_t cols, float outlier = 0.0f,
                               uint32_t outlier_at = 0) {
    std::vector<float> m(static_cast<size_t>(rows) * cols);
    for (float & v : m) v = next_uni(-1.0f, 1.0f);
    if (outlier != 0.0f && !m.empty()) m[outlier_at % m.size()] = outlier;
    return m;
}

// -----------------------------------------------------------------------------
// Attention comparison metrics
// -----------------------------------------------------------------------------

double max_abs_diff(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

double max_prob_l1(const kvdirect::DirectAttentionResult & a,
                   const kvdirect::DirectAttentionResult & b) {
    if (a.probs.size() != b.probs.size() || a.tokens == 0) {
        return std::numeric_limits<double>::infinity();
    }
    double m = 0.0;
    for (uint32_t q = 0; q < a.num_queries; ++q) {
        double s = 0.0;
        for (uint32_t t = 0; t < a.tokens; ++t) {
            const size_t i = static_cast<size_t>(q) * a.tokens + t;
            s += std::fabs(a.probs[i] - b.probs[i]);
        }
        m = std::max(m, s);
    }
    return m;
}

double max_output_l2(const kvdirect::DirectAttentionResult & a,
                     const kvdirect::DirectAttentionResult & b) {
    if (a.output.size() != b.output.size() || a.dim_v == 0) {
        return std::numeric_limits<double>::infinity();
    }
    double m = 0.0;
    for (uint32_t q = 0; q < a.num_queries; ++q) {
        double s2 = 0.0;
        for (uint32_t d = 0; d < a.dim_v; ++d) {
            const size_t i = static_cast<size_t>(q) * a.dim_v + d;
            const double e = a.output[i] - b.output[i];
            s2 += e * e;
        }
        m = std::max(m, std::sqrt(s2));
    }
    return m;
}

double max_logit_abs_diff(const kvdirect::DirectAttentionResult & a,
                          const kvdirect::DirectAttentionResult & b) {
    return max_abs_diff(a.logits, b.logits);
}

// Checks the per-query worst-case bounds against the exact fp32 reference and
// prints one metrics line. Returns the worst output-bound ratio.
double report_attention(const char * label,
                        const kvdirect::DirectAttentionResult & res,
                        const kvdirect::DirectAttentionResult & exact,
                        bool check_bounds) {
    const double dlogit = max_logit_abs_diff(res, exact);
    const double dl1 = max_prob_l1(res, exact);
    const double dl2 = max_output_l2(res, exact);
    const double dout = max_abs_diff(res.output, exact.output);
    double worst_ratio = 0.0;
    bool contained = true;
    bool any_bound = false;
    if (check_bounds && res.bound_available.size() == res.num_queries) {
        for (uint32_t q = 0; q < res.num_queries; ++q) {
            if (res.bound_available[q] == 0u) continue;
            any_bound = true;
            const double tol = 1e-9;
            // Per-query actual errors.
            double le = 0.0;
            for (uint32_t t = 0; t < res.tokens; ++t) {
                const size_t i = static_cast<size_t>(q) * res.tokens + t;
                le = std::max(le, std::fabs(res.logits[i] - exact.logits[i]));
            }
            double pl1 = 0.0;
            for (uint32_t t = 0; t < res.tokens; ++t) {
                const size_t i = static_cast<size_t>(q) * res.tokens + t;
                pl1 += std::fabs(res.probs[i] - exact.probs[i]);
            }
            double ol2 = 0.0;
            for (uint32_t d = 0; d < res.dim_v; ++d) {
                const size_t i = static_cast<size_t>(q) * res.dim_v + d;
                const double e = res.output[i] - exact.output[i];
                ol2 += e * e;
            }
            ol2 = std::sqrt(ol2);
            if (le > res.logit_abs_error_bound[q] + tol) contained = false;
            if (pl1 > res.prob_l1_error_bound[q] + tol) contained = false;
            if (ol2 > res.output_l2_error_bound[q] + tol) contained = false;
            if (res.output_l2_error_bound[q] > 0.0) {
                worst_ratio = std::max(worst_ratio, ol2 / res.output_l2_error_bound[q]);
            }
        }
    }
    std::printf("[%s] max|dlogit|=%.6g maxL1(prob)=%.6g maxL2(out)=%.6g max|dout|=%.6g "
                "bounds=%s worst_out_ratio=%.4g\n",
                label, dlogit, dl1, dl2, dout,
                any_bound ? (contained ? "contained" : "VIOLATED") : "n/a",
                worst_ratio);
    if (check_bounds && any_bound) {
        CHECK_MSG(contained, std::string(label) + ": deterministic bound violated");
    }
    return worst_ratio;
}

// -----------------------------------------------------------------------------
// Encode helpers
// -----------------------------------------------------------------------------

bool encode_kvmp(const std::vector<float> & data, uint32_t rows, uint32_t cols,
                 const kvmp::KvMpConfig & cfg, std::vector<uint8_t> & wire,
                 kvmp::KvMpStats * stats = nullptr) {
    kvmp::KvMpConfig c = cfg;
    c.row_width = cols;
    const kvmp::KvMpStatus st =
        kvmp::kv_mp_encode(data.data(), data.size(), c, wire, stats);
    if (st != kvmp::KvMpStatus::Ok) {
        std::fprintf(stderr, "  kvmp encode failed: %s\n", kvmp::kv_mp_status_reason(st));
        return false;
    }
    (void)rows;
    return true;
}

bool encode_kvre(const std::vector<float> & data, uint32_t rows, uint32_t cols,
                 const kvrotent::KvRotConfig & cfg, std::vector<uint8_t> & wire,
                 kvrotent::KvRotStats * stats = nullptr) {
    const kvrotent::KvRotStatus st =
        kvrotent::kv_rot_encode(data.data(), rows, cols, cfg, wire, stats);
    if (st != kvrotent::KvRotStatus::Ok) {
        std::fprintf(stderr, "  kvre encode failed: %s\n", kvrotent::kv_rot_status_reason(st));
        return false;
    }
    return true;
}

kvdirect::DirectStatus parse_kvmp_ok(const std::vector<uint8_t> & wire,
                                     kvdirect::KvmpView & view) {
    std::string why;
    const kvdirect::DirectStatus st = kvdirect::parse_kvmp(
        wire.data(), wire.size(), kvdirect::ParseOptions{}, view, &why);
    if (st != kvdirect::DirectStatus::Ok) {
        std::fprintf(stderr, "  kvmp parse failed: %s (%s)\n",
                     kvdirect::direct_status_reason(st), why.c_str());
    }
    return st;
}

kvdirect::DirectStatus parse_kvre_ok(const std::vector<uint8_t> & wire,
                                     kvdirect::KvreView & view) {
    std::string why;
    const kvdirect::DirectStatus st = kvdirect::parse_kvre(
        wire.data(), wire.size(), kvdirect::ParseOptions{}, view, &why);
    if (st != kvdirect::DirectStatus::Ok) {
        std::fprintf(stderr, "  kvre parse failed: %s (%s)\n",
                     kvdirect::direct_status_reason(st), why.c_str());
    }
    return st;
}

// Exact dense reference dot of one query against every row.
std::vector<double> exact_dot_rows(const std::vector<float> & kv, uint32_t rows,
                                   uint32_t cols, const std::vector<float> & q) {
    std::vector<double> out(rows, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t d = 0; d < cols; ++d) {
            acc += static_cast<double>(q[d]) *
                   static_cast<double>(kv[static_cast<size_t>(r) * cols + d]);
        }
        out[r] = acc;
    }
    return out;
}

double max_rel_diff(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double denom = std::max(1e-9, std::fabs(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]) / denom);
    }
    return m;
}

// =============================================================================
// Digests / status strings
// =============================================================================

void test_digests_and_status() {
    std::printf("-- digests/status\n");
    const std::string abc = "abc";
    CHECK(kvdirect::direct_sha256_hex(abc.data(), abc.size()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string empty;
    CHECK(kvdirect::direct_sha256_hex(empty.data(), 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    // Cross-check the local primitives against the shipped codec ones.
    std::vector<uint8_t> buf(257);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i * 37u + 11u);
    CHECK(kvdirect::direct_fnv1a64(buf.data(), buf.size()) ==
          kvmp::kv_mp_fnv1a64(buf.data(), buf.size()));
    CHECK(kvdirect::direct_fnv1a64(buf.data(), buf.size()) ==
          kvrotent::kv_rot_fnv1a64(buf.data(), buf.size()));
    CHECK(kvdirect::direct_sha256_hex(buf.data(), buf.size()) ==
          kvmp::kv_mp_sha256_hex(buf.data(), buf.size()));
    CHECK(kvdirect::direct_sha256_hex(buf.data(), buf.size()) ==
          kvrotent::kv_rot_sha256_hex(buf.data(), buf.size()));

    CHECK(std::strcmp(kvdirect::direct_status_reason(kvdirect::DirectStatus::Ok), "OK") == 0);
    CHECK(std::strcmp(kvdirect::direct_status_reason(
                          kvdirect::DirectStatus::ChecksumMismatch),
                      "RED:checksum-mismatch") == 0);
    CHECK(std::strcmp(kvdirect::direct_status_reason(
                          kvdirect::DirectStatus::UnsupportedFeature),
                      "NODATA:unsupported-feature") == 0);
    CHECK(std::strcmp(kvdirect::direct_execution_class(), "CLASSICAL_CPU_NO_QUANTUM") == 0);
    CHECK(std::strcmp(kvdirect::direct_format_name(kvdirect::DirectFormat::Kvmp), "KVMP") == 0);
}

// =============================================================================
// KVMP
// =============================================================================

void test_kvmp_roundtrip_parse() {
    std::printf("-- kvmp parse\n");
    reseed(0x1111ULL);
    const uint32_t rows = 4, cols = 100;
    const std::vector<float> kv = make_matrix(rows, cols, 5.0f, 37);
    kvmp::KvMpConfig cfg;
    cfg.tile_size = 64;
    cfg.max_rel_error = 0.02;
    std::vector<uint8_t> wire;
    kvmp::KvMpStats enc;
    CHECK(encode_kvmp(kv, rows, cols, cfg, wire, &enc));

    kvdirect::KvmpView view;
    CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);
    CHECK(view.rows == rows);
    CHECK(view.row_width == cols);
    CHECK(view.tile_size == 64);
    CHECK(view.tiles_per_row == 2);
    CHECK(view.tiles == 8);
    CHECK(view.tile.size() == 8);
    CHECK(view.rotated);
    CHECK(!view.raw_lane);
    uint64_t codes = 0;
    for (const auto & t : view.tile) {
        codes += t.codes.size();
        if (t.count == 64) CHECK(t.rotated);
        else CHECK(!t.rotated);
    }
    CHECK(codes == view.elements);
    CHECK(view.tile[1].count == 36);
    CHECK(view.tile[1].base == 64);

    std::printf("  [kvmp overhead] wire=%zu meta=%llu payload=%llu header+sha=96\n",
                wire.size(), (unsigned long long)view.meta_bytes,
                (unsigned long long)view.payload_bytes);

    kvdirect::WireReceipt receipt;
    CHECK(kvdirect::kvmp_receipt(view, receipt) == kvdirect::DirectStatus::Ok);
    CHECK(receipt.format == kvdirect::DirectFormat::Kvmp);
    CHECK(receipt.elements == rows * cols);
    CHECK(receipt.wire_sha256 == kvdirect::direct_sha256_hex(wire.data(), wire.size()));

    // Deterministic: a second parse produces the identical receipt.
    kvdirect::KvmpView view2;
    CHECK(parse_kvmp_ok(wire, view2) == kvdirect::DirectStatus::Ok);
    kvdirect::WireReceipt receipt2;
    CHECK(kvdirect::kvmp_receipt(view2, receipt2) == kvdirect::DirectStatus::Ok);
    CHECK(receipt.canonical == receipt2.canonical);
    CHECK(receipt.receipt_sha256 == receipt2.receipt_sha256);

    // Null / empty inputs are typed, never a silent pass.
    kvdirect::KvmpView bad;
    CHECK(kvdirect::parse_kvmp(nullptr, 0, kvdirect::ParseOptions{}, bad) ==
          kvdirect::DirectStatus::InvalidArgument);
    const uint8_t dummy = 0;
    CHECK(kvdirect::parse_kvmp(&dummy, 1, kvdirect::ParseOptions{}, bad) ==
          kvdirect::DirectStatus::TruncatedWire);
}

void test_kvmp_direct_dot_and_bounds() {
    std::printf("-- kvmp dot/bounds\n");
    reseed(0x2222ULL);
    const uint32_t rows = 6, cols = 96; // 3 tiles of 32 per row
    const std::vector<float> kv = make_matrix(rows, cols, 12.0f, 5 * 32 + 7);
    std::vector<float> q(cols);
    for (float & v : q) v = next_uni(-1.0f, 1.0f);
    const std::vector<double> exact = exact_dot_rows(kv, rows, cols, q);
    const float qmax_all[] = { 0.0f };
    (void)qmax_all;

    for (int level = 0; level <= 5; ++level) {
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 32;
        cfg.max_rel_error = 1.0;
        cfg.allow_raw_fallback = false;
        for (uint32_t i = 0; i < kvmp::kKvMpWidthLevels; ++i) cfg.allow_bits[i] = (i == static_cast<uint32_t>(level));
        std::vector<uint8_t> wire;
        CHECK(encode_kvmp(kv, rows, cols, cfg, wire));
        kvdirect::KvmpView view;
        CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);
        for (const auto & t : view.tile) CHECK(t.level == level);

        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(q.data(), cols, view.tile_size, view.rotated, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        std::vector<kvdirect::CodeDotBound> bounds;
        kvdirect::CodeDotStats stats;
        CHECK(kvdirect::kvmp_dot(view, plan, dots, &bounds, &stats) ==
              kvdirect::DirectStatus::Ok);
        CHECK(stats.materialized_values == 0u);
        CHECK(stats.int_macs > 0u);
        CHECK(bounds.size() == rows);

        std::vector<float> dec;
        CHECK(kvmp::kv_mp_decode(wire.data(), wire.size(), dec) == kvmp::KvMpStatus::Ok);
        const std::vector<double> decode_dot = exact_dot_rows(dec, rows, cols, q);
        const double rel = max_rel_diff(dots, decode_dot);
        std::printf("  level=%d max_rel(direct,decode)=%.3g\n", level, rel);
        CHECK(rel < 1e-5);

        // Deterministic worst-case bound contains the error vs the exact fp32 K.
        for (uint32_t r = 0; r < rows; ++r) {
            CHECK(bounds[r].available);
            CHECK(std::fabs(dots[r] - exact[r]) <= bounds[r].abs_bound + 1e-9);
        }
    }

    // Partial final tile (unrotated) still bounded.
    {
        const uint32_t cols2 = 100;
        const std::vector<float> kv2 = make_matrix(rows, cols2, 8.0f, 3);
        std::vector<float> q2(cols2);
        for (float & v : q2) v = next_uni(-1.0f, 1.0f);
        const std::vector<double> exact2 = exact_dot_rows(kv2, rows, cols2, q2);
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 64;
        cfg.max_rel_error = 0.05;
        cfg.allow_raw_fallback = false;
        std::vector<uint8_t> wire;
        CHECK(encode_kvmp(kv2, rows, cols2, cfg, wire));
        kvdirect::KvmpView view;
        CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);
        CHECK(!view.tile[1].rotated);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(q2.data(), cols2, view.tile_size, view.rotated, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        std::vector<kvdirect::CodeDotBound> bounds;
        CHECK(kvdirect::kvmp_dot(view, plan, dots, &bounds) == kvdirect::DirectStatus::Ok);
        for (uint32_t r = 0; r < rows; ++r) {
            CHECK(bounds[r].available);
            CHECK_MSG(std::fabs(dots[r] - exact2[r]) <= bounds[r].abs_bound + 1e-9,
                      "partial-tile bound");
        }
    }

    // Shape / finiteness guards.
    {
        kvdirect::QueryPlan plan;
        std::vector<float> qshort(8, 0.5f);
        CHECK(kvdirect::plan_query(qshort.data(), 8, 32, true, plan) ==
              kvdirect::DirectStatus::Ok);
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 32;
        std::vector<uint8_t> wire;
        CHECK(encode_kvmp(kv, rows, cols, cfg, wire));
        kvdirect::KvmpView view;
        CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        CHECK(kvdirect::kvmp_dot(view, plan, dots) == kvdirect::DirectStatus::ShapeMismatch);

        std::vector<float> qnan(cols, 0.5f);
        qnan[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(kvdirect::plan_query(qnan.data(), cols, 32, true, plan) ==
              kvdirect::DirectStatus::NonFiniteInput);
    }
}

void test_kvmp_raw_modes() {
    std::printf("-- kvmp raw/rice\n");
    reseed(0x3333ULL);
    const uint32_t rows = 3, cols = 64;
    const std::vector<float> kv = make_matrix(rows, cols);

    // Whole-buffer raw lane.
    {
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 32;
        cfg.max_rel_error = 0.0;
        cfg.allow_raw_fallback = true;
        std::vector<uint8_t> wire;
        CHECK(encode_kvmp(kv, rows, cols, cfg, wire));
        kvdirect::KvmpView view;
        CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);
        CHECK(view.raw_lane);
        CHECK(view.tiles == 0);
        std::vector<float> q(cols);
        for (float & v : q) v = next_uni(-1.0f, 1.0f);
        const std::vector<double> exact = exact_dot_rows(kv, rows, cols, q);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(q.data(), cols, view.tile_size, false, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        std::vector<kvdirect::CodeDotBound> bounds;
        CHECK(kvdirect::kvmp_dot(view, plan, dots, &bounds) == kvdirect::DirectStatus::Ok);
        for (uint32_t r = 0; r < rows; ++r) CHECK(std::fabs(dots[r] - exact[r]) < 1e-12);
    }

    // Raw32 tiles (mixed path, raw lane disabled).
    {
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 32;
        cfg.allow_raw_fallback = false;
        for (uint32_t i = 0; i < kvmp::kKvMpWidthLevels; ++i) cfg.allow_bits[i] = (i == 6u);
        std::vector<uint8_t> wire;
        CHECK(encode_kvmp(kv, rows, cols, cfg, wire));
        kvdirect::KvmpView view;
        CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);
        CHECK(!view.raw_lane);
        CHECK(view.raw_tiles == view.tile.size());
        for (const auto & t : view.tile) CHECK(t.raw && t.codes.empty());
        std::vector<float> q(cols);
        for (float & v : q) v = next_uni(-1.0f, 1.0f);
        const std::vector<double> exact = exact_dot_rows(kv, rows, cols, q);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(q.data(), cols, view.tile_size, view.rotated, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        CHECK(kvdirect::kvmp_dot(view, plan, dots) == kvdirect::DirectStatus::Ok);
        for (uint32_t r = 0; r < rows; ++r) CHECK(std::fabs(dots[r] - exact[r]) < 1e-12);
    }

    // Rice-packed tiles: small codes around a rare large magnitude.
    {
        std::vector<float> skewed(cols, 0.0f);
        for (uint32_t i = 0; i < cols; ++i) {
            skewed[i] = (i % 13 == 0) ? next_uni(-0.01f, 0.01f) : next_uni(-0.0002f, 0.0002f);
        }
        skewed[7] = 0.5f;
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 32;
        cfg.max_rel_error = 1.0;
        cfg.rotate = false; // keep the codes skewed so Rice packing wins
        cfg.allow_raw_fallback = false;
        cfg.allow_raw_tiles = false;
        cfg.allow_entropy = true;
        for (int i = 0; i < 6; ++i) cfg.allow_bits[i] = (i == 5); // w8 only
        std::vector<uint8_t> wire;
        CHECK(encode_kvmp(skewed, 1, cols, cfg, wire));
        kvdirect::KvmpView view;
        CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);
        std::printf("  rice_tiles=%u of %zu\n", view.rice_tiles, view.tile.size());
        CHECK(view.rice_tiles > 0u);
        std::vector<float> q(cols);
        for (float & v : q) v = next_uni(-1.0f, 1.0f);
        const std::vector<double> exact = exact_dot_rows(skewed, 1, cols, q);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(q.data(), cols, view.tile_size, view.rotated, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        std::vector<kvdirect::CodeDotBound> bounds;
        CHECK(kvdirect::kvmp_dot(view, plan, dots, &bounds) == kvdirect::DirectStatus::Ok);
        CHECK(bounds[0].available);
        CHECK(std::fabs(dots[0] - exact[0]) <= bounds[0].abs_bound + 1e-9);
    }
}

void test_kvmp_v2_wire() {
    std::printf("-- kvmp v2 wire\n");
    reseed(0xABCDULL);
    const uint32_t rows = 8, cols = 128;
    std::vector<float> kv(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            kv[static_cast<size_t>(r) * cols + c] =
                next_uni(-1.0f, 1.0f) * std::ldexp(1.0f, static_cast<int>(r % 8));
        }
    }
    std::vector<float> q(cols);
    for (float & v : q) v = next_uni(-1.0f, 1.0f);

    auto roundtrip = [&](const kvmp::KvMpConfig & cfg, const char * label,
                         bool expect_packed, bool expect_elision) {
        std::vector<uint8_t> wire;
        CHECK_MSG(encode_kvmp(kv, rows, cols, cfg, wire), label);
        CHECK_MSG(wire.size() >= 6 && wire[4] == 2 && wire[5] == 0, label);
        const bool packed = (wire[6] & 0x10u) != 0;
        const bool elision = (wire[6] & 0x20u) != 0;
        std::printf("  [%s] packed=%d elision=%d wire=%zu\n", label, packed ? 1 : 0,
                    elision ? 1 : 0, wire.size());
        if (expect_packed) CHECK_MSG(packed, label);
        if (expect_elision) CHECK_MSG(elision, label);
        kvdirect::KvmpView view;
        CHECK_MSG(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok, label);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(q.data(), cols, view.tile_size, view.rotated, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        std::vector<kvdirect::CodeDotBound> bounds;
        CHECK_MSG(kvdirect::kvmp_dot(view, plan, dots, &bounds) ==
                  kvdirect::DirectStatus::Ok, label);
        std::vector<float> dec;
        CHECK(kvmp::kv_mp_decode(wire.data(), wire.size(), dec) == kvmp::KvMpStatus::Ok);
        CHECK_MSG(max_rel_diff(dots, exact_dot_rows(dec, rows, cols, q)) < 1e-5, label);
    };

    kvmp::KvMpConfig base;
    base.tile_size = 64;
    base.wire_version = kvmp::kKvMpWireVersionExtended;
    base.compact_metadata = true;

    {
        kvmp::KvMpConfig cfg = base;
        for (uint32_t i = 0; i < kvmp::kKvMpWidthLevels; ++i) cfg.allow_bits[i] = false;
        cfg.allow_raw_tiles = false;
        cfg.allow_w16 = true;
        roundtrip(cfg, "v2-w16", false, false);
    }
    {
        kvmp::KvMpConfig cfg = base;
        for (uint32_t i = 0; i < kvmp::kKvMpWidthLevels; ++i) cfg.allow_bits[i] = false;
        cfg.allow_raw_tiles = false;
        cfg.allow_w10 = true;
        roundtrip(cfg, "v2-w10", false, false);
    }
    {
        kvmp::KvMpConfig cfg = base;
        cfg.allow_raw_fallback = false;
        for (uint32_t i = 0; i < kvmp::kKvMpWidthLevels; ++i) cfg.allow_bits[i] = (i == 6u);
        roundtrip(cfg, "v2-raw32-elision", false, true);
    }
    {
        kvmp::KvMpConfig cfg = base;
        cfg.max_rel_error = 0.01;
        roundtrip(cfg, "v2-packed", true, false);
    }
}

void test_kvmp_guards() {
    std::printf("-- kvmp guards\n");
    reseed(0x4444ULL);
    const std::vector<float> kv = make_matrix(2, 64);
    kvmp::KvMpConfig cfg;
    cfg.tile_size = 32;
    std::vector<uint8_t> wire;
    CHECK(encode_kvmp(kv, 2, 64, cfg, wire));
    kvdirect::KvmpView view;
    CHECK(parse_kvmp_ok(wire, view) == kvdirect::DirectStatus::Ok);

    auto expect = [&](std::vector<uint8_t> w, kvdirect::DirectStatus want, const char * what) {
        kvdirect::KvmpView v;
        const kvdirect::DirectStatus st =
            kvdirect::parse_kvmp(w.data(), w.size(), kvdirect::ParseOptions{}, v);
        CHECK_MSG(st == want, std::string(what) + " got " + kvdirect::direct_status_reason(st));
    };

    {
        std::vector<uint8_t> w = wire;
        w[0] ^= 0xFFu;
        expect(std::move(w), kvdirect::DirectStatus::BadMagic, "bad magic");
    }
    {
        std::vector<uint8_t> w = wire;
        w[4] = 3;
        expect(std::move(w), kvdirect::DirectStatus::UnsupportedVersion, "version");
    }
    {
        std::vector<uint8_t> w = wire;
        w[7] = 1;
        expect(std::move(w), kvdirect::DirectStatus::MalformedHeader, "reserved");
    }
    {
        std::vector<uint8_t> w = wire;
        w[6] |= 0x10u;
        expect(std::move(w), kvdirect::DirectStatus::MalformedHeader, "unknown flag");
    }
    {
        std::vector<uint8_t> w = wire;
        w.resize(w.size() - 5);
        expect(std::move(w), kvdirect::DirectStatus::TruncatedWire, "truncated");
    }
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0);
        expect(std::move(w), kvdirect::DirectStatus::TrailingBytes, "trailing");
    }
    {
        std::vector<uint8_t> w = wire;
        w[w.size() - 40] ^= 0x01u; // payload byte
        expect(std::move(w), kvdirect::DirectStatus::ChecksumMismatch, "payload flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w[48] ^= 0x01u; // checksum field
        expect(std::move(w), kvdirect::DirectStatus::ChecksumMismatch, "checksum flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w[w.size() - 1] ^= 0x01u; // SHA trailer
        expect(std::move(w), kvdirect::DirectStatus::DigestMismatch, "sha flip");
    }
    {
        std::vector<uint8_t> w = wire;
        const uint64_t huge = (1ull << 40);
        for (int i = 0; i < 8; ++i) w[24 + i] = static_cast<uint8_t>((huge >> (8 * i)) & 0xFFu);
        expect(std::move(w), kvdirect::DirectStatus::GuardViolation, "elements bomb");
    }
    {
        std::vector<uint8_t> w = wire;
        const uint32_t huge = 0xFFFFFFFFu;
        for (int i = 0; i < 4; ++i) w[16 + i] = static_cast<uint8_t>((huge >> (8 * i)) & 0xFFu);
        expect(std::move(w), kvdirect::DirectStatus::ShapeMismatch, "row width");
    }
    // A payload flip is accepted when the caller explicitly disables both
    // integrity checks (documented escape hatch, not a silent fallback).
    {
        std::vector<uint8_t> w = wire;
        w[w.size() - 40] ^= 0x01u;
        kvdirect::ParseOptions opt;
        opt.verify_checksum = false;
        opt.verify_digest = false;
        kvdirect::KvmpView v;
        const kvdirect::DirectStatus st = kvdirect::parse_kvmp(w.data(), w.size(), opt, v);
        CHECK(st == kvdirect::DirectStatus::Ok ||
              st == kvdirect::DirectStatus::MalformedPayload ||
              st == kvdirect::DirectStatus::DecodeRange ||
              st == kvdirect::DirectStatus::NonCanonical);
    }
}

void test_kvmp_attention_and_control() {
    std::printf("-- kvmp attention\n");
    reseed(0x5555ULL);
    const uint32_t tokens = 8, dim_k = 64, dim_v = 32, nq = 3;
    const std::vector<float> K = make_matrix(tokens, dim_k, 6.0f, 13);
    const std::vector<float> V = make_matrix(tokens, dim_v, -4.0f, 5);
    std::vector<float> Q(nq * dim_k);
    for (float & v : Q) v = next_uni(-1.0f, 1.0f);

    kvmp::KvMpConfig kc;
    kc.tile_size = 32;
    kc.max_rel_error = 0.05;
    kvmp::KvMpConfig vc;
    vc.tile_size = 32;
    vc.max_rel_error = 0.05;
    std::vector<uint8_t> kw, vw;
    CHECK(encode_kvmp(K, tokens, dim_k, kc, kw));
    CHECK(encode_kvmp(V, tokens, dim_v, vc, vw));
    kvdirect::KvmpView kview, vview;
    CHECK(parse_kvmp_ok(kw, kview) == kvdirect::DirectStatus::Ok);
    CHECK(parse_kvmp_ok(vw, vview) == kvdirect::DirectStatus::Ok);

    kvdirect::AttentionOptions opts;
    kvdirect::DirectAttentionResult direct, exact, control;
    CHECK(kvdirect::attention_kvmp(kview, vview, Q.data(), nq, opts, direct) ==
          kvdirect::DirectStatus::Ok);
    CHECK(direct.computation_mode == "direct-kvmp");
    CHECK(direct.status == kvdirect::DirectStatus::Ok);
    CHECK(direct.stats.k_materialized_values == 0u);
    CHECK(direct.stats.v_materialized_values == 0u);
    CHECK(direct.stats.k_int_macs > 0u);
    CHECK(direct.stats.exp_ops == static_cast<uint64_t>(nq) * tokens);

    CHECK(kvdirect::attention_exact(K.data(), V.data(), tokens, dim_k, dim_v,
                                    Q.data(), nq, opts, exact) ==
          kvdirect::DirectStatus::Ok);
    CHECK(exact.computation_mode == "exact");
    CHECK(kvdirect::attention_decode_control_kvmp(kw.data(), kw.size(), vw.data(),
                                                  vw.size(), Q.data(), nq, opts,
                                                  control) ==
          kvdirect::DirectStatus::Ok);
    CHECK(control.computation_mode == "decode-control-kvmp");
    CHECK(control.stats.k_materialized_values == tokens * dim_k);
    CHECK(control.stats.v_materialized_values == tokens * dim_v);

    std::printf("  [kvmp stats] k_code=%llu v_code=%llu k_meta=%llu v_meta=%llu "
                "k_macs=%llu v_macs=%llu k_unpack=%llu v_unpack=%llu k_mat=%llu v_mat=%llu "
                "exp=%llu fallback=%d\n",
                (unsigned long long)direct.stats.k_code_bytes,
                (unsigned long long)direct.stats.v_code_bytes,
                (unsigned long long)direct.stats.k_meta_bytes,
                (unsigned long long)direct.stats.v_meta_bytes,
                (unsigned long long)direct.stats.k_int_macs,
                (unsigned long long)direct.stats.v_int_macs,
                (unsigned long long)direct.stats.k_unpack_ops,
                (unsigned long long)direct.stats.v_unpack_ops,
                (unsigned long long)direct.stats.k_materialized_values,
                (unsigned long long)direct.stats.v_materialized_values,
                (unsigned long long)direct.stats.exp_ops,
                direct.stats.used_decode_fallback ? 1 : 0);
    std::printf("  [kvmp control mat] k=%llu v=%llu\n",
                (unsigned long long)control.stats.k_materialized_values,
                (unsigned long long)control.stats.v_materialized_values);
    report_attention("kvmp direct vs exact", direct, exact, true);
    report_attention("kvmp decode vs exact", control, exact, false);
    report_attention("kvmp direct vs decode", direct, control, false);
    CHECK(max_logit_abs_diff(direct, control) < 1e-4);
    CHECK(max_output_l2(direct, control) < 1e-5);

    CHECK(kvdirect::verify_attention_receipt(direct, Q.data(), nq));
    kvdirect::DirectAttentionResult tampered = direct;
    tampered.probs[0] += 1e-6;
    CHECK(!kvdirect::verify_attention_receipt(tampered, Q.data(), nq));

    // Feature gate: raw values disallowed -> explicit fallback to decode.
    {
        kvmp::KvMpConfig rc;
        rc.tile_size = 32;
        rc.max_rel_error = 0.0; // raw lane
        std::vector<uint8_t> rw;
        CHECK(encode_kvmp(K, tokens, dim_k, rc, rw));
        kvdirect::KvmpView rview;
        CHECK(parse_kvmp_ok(rw, rview) == kvdirect::DirectStatus::Ok);
        CHECK(rview.raw_lane);
        kvdirect::AttentionOptions deny;
        deny.allow_raw_rows = false;
        kvdirect::DirectAttentionResult fb;
        CHECK(kvdirect::attention_kvmp(rview, vview, Q.data(), nq, deny, fb) ==
              kvdirect::DirectStatus::Ok);
        CHECK(fb.computation_mode == "decode-fallback");
        CHECK(fb.stats.used_decode_fallback);
        deny.fallback_to_decode = false;
        CHECK(kvdirect::attention_kvmp(rview, vview, Q.data(), nq, deny, fb) ==
              kvdirect::DirectStatus::UnsupportedFeature);
    }
}

// =============================================================================
// KVRE
// =============================================================================

struct KvreCase {
    const char * label = "";
    kvrotent::KvRotConfig cfg;
};

void check_kvre_case(const KvreCase & kc, const std::vector<float> & kv,
                     uint32_t rows, uint32_t cols, const std::vector<float> & q,
                     bool expect_bound) {
    std::vector<uint8_t> wire;
    kvrotent::KvRotStats enc;
    CHECK_MSG(encode_kvre(kv, rows, cols, kc.cfg, wire, &enc), kc.label);
    kvdirect::KvreView view;
    CHECK_MSG(parse_kvre_ok(wire, view) == kvdirect::DirectStatus::Ok, kc.label);
    CHECK(view.rows == rows);
    CHECK(view.width == cols);
    CHECK(view.elements == static_cast<uint64_t>(rows) * cols);
    CHECK(view.row.size() == rows);

    kvdirect::WireReceipt receipt;
    CHECK(kvdirect::kvre_receipt(view, receipt) == kvdirect::DirectStatus::Ok);
    CHECK(receipt.format == kvdirect::DirectFormat::Kvre);
    CHECK(receipt.wire_sha256 == kvdirect::direct_sha256_hex(wire.data(), wire.size()));

    kvdirect::QueryPlan plan;
    CHECK(kvdirect::plan_query(q.data(), cols, view.block_size, view.rotate, plan) ==
          kvdirect::DirectStatus::Ok);
    std::vector<double> dots;
    std::vector<kvdirect::CodeDotBound> bounds;
    kvdirect::CodeDotStats stats;
    CHECK_MSG(kvdirect::kvre_dot(view, plan, dots, &bounds, &stats) ==
              kvdirect::DirectStatus::Ok, kc.label);

    std::vector<float> dec;
    CHECK(kvrotent::kv_rot_decode(wire.data(), wire.size(), dec) ==
          kvrotent::KvRotStatus::Ok);
    const std::vector<double> decode_dot = exact_dot_rows(dec, rows, cols, q);
    const std::vector<double> exact = exact_dot_rows(kv, rows, cols, q);
    const double rel = max_rel_diff(dots, decode_dot);
    std::printf("  [%s] max_rel(direct,decode)=%.3g entropy_rows=%u outliers=%u "
                "log8=%d raw_rows=%u wire=%zu payload=%llu\n",
                kc.label, rel, view.entropy_rows, view.outlier_blocks,
                view.scale_log8 ? 1 : 0, view.raw_rows, wire.size(),
                static_cast<unsigned long long>(view.payload_bytes));
    CHECK_MSG(rel < 1e-5, kc.label);

    for (uint32_t r = 0; r < rows; ++r) {
        if (expect_bound) {
            CHECK_MSG(bounds[r].available, kc.label);
            CHECK_MSG(std::fabs(dots[r] - exact[r]) <= bounds[r].abs_bound + 1e-9,
                      std::string(kc.label) + ": bound containment");
        } else {
            CHECK_MSG(!bounds[r].available, kc.label);
            CHECK(bounds[r].bound_status == kvdirect::DirectStatus::UnsupportedFeature);
        }
    }
}

void test_kvre_roundtrip_parse() {
    std::printf("-- kvre parse\n");
    reseed(0x6666ULL);
    const uint32_t rows = 4, cols = 100;
    std::vector<float> kv = make_matrix(rows, cols, 7.0f, 21);
    std::vector<float> q(cols);
    for (float & v : q) v = next_uni(-1.0f, 1.0f);

    KvreCase cases[4];
    cases[0].label = "sym8-fp16-rot";
    cases[0].cfg.block_size = 32;
    cases[0].cfg.bits = 8;
    cases[0].cfg.rotate = true;
    cases[0].cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
    cases[1].label = "asym6-fp16-rot";
    cases[1].cfg.block_size = 32;
    cases[1].cfg.bits = 6;
    cases[1].cfg.quant_mode = kvrotent::KvRotQuantMode::Asymmetric;
    cases[1].cfg.rotate = true;
    cases[1].cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
    cases[2].label = "adaptive2..8-fp16";
    cases[2].cfg.block_size = 32;
    cases[2].cfg.bit_mode = kvrotent::KvRotBitMode::Adaptive;
    cases[2].cfg.min_bits = 2;
    cases[2].cfg.max_bits = 8;
    cases[2].cfg.rotate = true;
    cases[2].cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
    cases[3].label = "sym8-log8";
    cases[3].cfg.block_size = 32;
    cases[3].cfg.bits = 8;
    cases[3].cfg.rotate = true;
    cases[3].cfg.scale_format = kvrotent::KvRotScaleFormat::RowLog8;

    for (const KvreCase & c : cases) {
        check_kvre_case(c, kv, rows, cols, q, c.label != std::string("sym8-log8"));
    }

    // Entropy rows: a constant row rotates to a single dominant code.
    {
        std::vector<float> ent(rows * 64, 0.0f);
        for (uint32_t i = 0; i < 64; ++i) ent[i] = 0.5f; // row 0 constant
        for (uint32_t i = 64; i < ent.size(); ++i) ent[i] = next_uni(-1.0f, 1.0f);
        std::vector<float> qe(64);
        for (float & v : qe) v = next_uni(-1.0f, 1.0f);
        KvreCase c;
        c.label = "entropy-b2";
        c.cfg.block_size = 32;
        c.cfg.bits = 2;
        c.cfg.rotate = true;
        c.cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
        c.cfg.allow_entropy = true;
        std::vector<uint8_t> wire;
        CHECK(encode_kvre(ent, rows, 64, c.cfg, wire));
        kvdirect::KvreView view;
        CHECK(parse_kvre_ok(wire, view) == kvdirect::DirectStatus::Ok);
        std::printf("  [entropy-b2] entropy_rows=%u rle=%u huffman=%u\n",
                    view.entropy_rows, view.rle_rows, view.huffman_rows);
        CHECK(view.entropy_rows > 0u);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(qe.data(), 64, view.block_size, view.rotate, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        CHECK(kvdirect::kvre_dot(view, plan, dots) == kvdirect::DirectStatus::Ok);
        std::vector<float> dec;
        CHECK(kvrotent::kv_rot_decode(wire.data(), wire.size(), dec) ==
              kvrotent::KvRotStatus::Ok);
        CHECK(max_rel_diff(dots, exact_dot_rows(dec, rows, 64, qe)) < 1e-5);
    }

    // Outlier split.
    {
        // A near-constant row concentrates its rotated energy in the DC
        // coefficient, so the rotated-domain outlier split triggers.
        std::vector<float> ov(rows * 64);
        for (float & v : ov) v = next_uni(-0.01f, 0.01f);
        for (uint32_t d = 0; d < 32; ++d) ov[d] = 10.0f + next_uni(-0.001f, 0.001f);
        ov[64 + 29] = -40.0f;
        std::vector<float> qo(64);
        for (float & v : qo) v = next_uni(-1.0f, 1.0f);
        KvreCase c;
        c.label = "outlier";
        c.cfg.block_size = 32;
        c.cfg.bits = 4;
        c.cfg.rotate = true;
        c.cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
        c.cfg.allow_outlier_split = true;
        c.cfg.outlier_energy_threshold = 0.5;
        c.cfg.outlier_min_error_gain = 0.1;
        std::vector<uint8_t> wire;
        CHECK(encode_kvre(ov, rows, 64, c.cfg, wire));
        kvdirect::KvreView view;
        CHECK(parse_kvre_ok(wire, view) == kvdirect::DirectStatus::Ok);
        std::printf("  [outlier] outlier_blocks=%u\n", view.outlier_blocks);
        CHECK(view.outlier_blocks > 0u);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(qo.data(), 64, view.block_size, view.rotate, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        std::vector<kvdirect::CodeDotBound> bounds;
        CHECK(kvdirect::kvre_dot(view, plan, dots, &bounds) == kvdirect::DirectStatus::Ok);
        std::vector<float> dec;
        CHECK(kvrotent::kv_rot_decode(wire.data(), wire.size(), dec) ==
              kvrotent::KvRotStatus::Ok);
        CHECK(max_rel_diff(dots, exact_dot_rows(dec, rows, 64, qo)) < 1e-5);
        const std::vector<double> exact = exact_dot_rows(ov, rows, 64, qo);
        for (uint32_t r = 0; r < rows; ++r) {
            CHECK(bounds[r].available);
            CHECK(std::fabs(dots[r] - exact[r]) <= bounds[r].abs_bound + 1e-9);
        }
    }

    // Lossless raw lane.
    {
        std::vector<uint8_t> wire;
        kvrotent::KvRotConfig cfg;
        cfg.block_size = 32;
        cfg.lossless_raw = true;
        CHECK(encode_kvre(kv, rows, cols, cfg, wire));
        kvdirect::KvreView view;
        CHECK(parse_kvre_ok(wire, view) == kvdirect::DirectStatus::Ok);
        CHECK(view.lossless_raw);
        kvdirect::QueryPlan plan;
        CHECK(kvdirect::plan_query(q.data(), cols, view.block_size, view.rotate, plan) ==
              kvdirect::DirectStatus::Ok);
        std::vector<double> dots;
        CHECK(kvdirect::kvre_dot(view, plan, dots) == kvdirect::DirectStatus::Ok);
        const std::vector<double> exact = exact_dot_rows(kv, rows, cols, q);
        CHECK(max_rel_diff(dots, exact) < 1e-6);
    }

    // Non-power-of-two block: legal only without rotation (raw/uniform path).
    {
        KvreCase c;
        c.label = "block24-norot";
        c.cfg.block_size = 24;
        c.cfg.bits = 8;
        c.cfg.rotate = false;
        c.cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
        check_kvre_case(c, kv, rows, cols, q, true);
    }
}

void test_kvre_guards() {
    std::printf("-- kvre guards\n");
    reseed(0x7777ULL);
    const uint32_t rows = 3, cols = 64;
    const std::vector<float> kv = make_matrix(rows, cols);
    kvrotent::KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.bits = 8;
    cfg.rotate = true;
    cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
    std::vector<uint8_t> wire;
    CHECK(encode_kvre(kv, rows, cols, cfg, wire));
    kvdirect::KvreView view;
    CHECK(parse_kvre_ok(wire, view) == kvdirect::DirectStatus::Ok);

    auto expect = [&](std::vector<uint8_t> w, kvdirect::DirectStatus want, const char * what) {
        kvdirect::KvreView v;
        const kvdirect::DirectStatus st =
            kvdirect::parse_kvre(w.data(), w.size(), kvdirect::ParseOptions{}, v);
        CHECK_MSG(st == want, std::string(what) + " got " + kvdirect::direct_status_reason(st));
    };

    {
        std::vector<uint8_t> w = wire;
        w[0] ^= 0xFFu;
        expect(std::move(w), kvdirect::DirectStatus::BadMagic, "bad magic");
    }
    {
        std::vector<uint8_t> w = wire;
        w[4] = 9;
        expect(std::move(w), kvdirect::DirectStatus::UnsupportedVersion, "version");
    }
    {
        std::vector<uint8_t> w = wire;
        w[8] = 0;
        w[9] = 0; // block size 0
        expect(std::move(w), kvdirect::DirectStatus::MalformedHeader, "block size");
    }
    {
        std::vector<uint8_t> w = wire;
        w[10] = 0;
        w[11] = 0; // width 0
        expect(std::move(w), kvdirect::DirectStatus::MalformedHeader, "width");
    }
    {
        std::vector<uint8_t> w = wire;
        w.resize(w.size() - 3);
        expect(std::move(w), kvdirect::DirectStatus::TruncatedWire, "truncated");
    }
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0);
        expect(std::move(w), kvdirect::DirectStatus::TrailingBytes, "trailing");
    }
    {
        std::vector<uint8_t> w = wire;
        w[40] ^= 0x01u; // payload byte
        expect(std::move(w), kvdirect::DirectStatus::ChecksumMismatch, "payload flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w[24] ^= 0x01u; // checksum field
        expect(std::move(w), kvdirect::DirectStatus::ChecksumMismatch, "checksum flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w[w.size() - 1] ^= 0x01u; // SHA trailer
        expect(std::move(w), kvdirect::DirectStatus::DigestMismatch, "sha flip");
    }
    {
        std::vector<uint8_t> w = wire;
        const uint32_t huge = 0x7FFFFFFFu;
        for (int i = 0; i < 4; ++i) w[12 + i] = static_cast<uint8_t>((huge >> (8 * i)) & 0xFFu);
        expect(std::move(w), kvdirect::DirectStatus::MalformedHeader, "rows huge");
    }
}

void test_kvre_attention_and_control() {
    std::printf("-- kvre attention\n");
    reseed(0x8888ULL);
    const uint32_t tokens = 8, dim_k = 64, dim_v = 32, nq = 3;
    const std::vector<float> K = make_matrix(tokens, dim_k, 9.0f, 31);
    const std::vector<float> V = make_matrix(tokens, dim_v, -7.0f, 3);
    std::vector<float> Q(nq * dim_k);
    for (float & v : Q) v = next_uni(-1.0f, 1.0f);

    kvrotent::KvRotConfig kc;
    kc.block_size = 32;
    kc.bits = 8;
    kc.rotate = true;
    kc.scale_format = kvrotent::KvRotScaleFormat::Fp16;
    kvrotent::KvRotConfig vc = kc;
    std::vector<uint8_t> kw, vw;
    CHECK(encode_kvre(K, tokens, dim_k, kc, kw));
    CHECK(encode_kvre(V, tokens, dim_v, vc, vw));
    kvdirect::KvreView kview, vview;
    CHECK(parse_kvre_ok(kw, kview) == kvdirect::DirectStatus::Ok);
    CHECK(parse_kvre_ok(vw, vview) == kvdirect::DirectStatus::Ok);

    kvdirect::AttentionOptions opts;
    kvdirect::DirectAttentionResult direct, exact, control;
    CHECK(kvdirect::attention_kvre(kview, vview, Q.data(), nq, opts, direct) ==
          kvdirect::DirectStatus::Ok);
    CHECK(direct.computation_mode == "direct-kvre");
    CHECK(direct.status == kvdirect::DirectStatus::Ok);
    CHECK(direct.stats.k_materialized_values == 0u);
    CHECK(direct.stats.v_materialized_values == 0u);
    CHECK(kvdirect::attention_exact(K.data(), V.data(), tokens, dim_k, dim_v,
                                    Q.data(), nq, opts, exact) ==
          kvdirect::DirectStatus::Ok);
    CHECK(kvdirect::attention_decode_control_kvre(kw.data(), kw.size(), vw.data(),
                                                  vw.size(), Q.data(), nq, opts,
                                                  control) ==
          kvdirect::DirectStatus::Ok);
    CHECK(control.computation_mode == "decode-control-kvre");
    CHECK(control.stats.k_materialized_values == tokens * dim_k);
    std::printf("  [kvre stats] k_code=%llu v_code=%llu k_meta=%llu v_meta=%llu "
                "k_macs=%llu v_macs=%llu k_mat=%llu v_mat=%llu exp=%llu\n",
                (unsigned long long)direct.stats.k_code_bytes,
                (unsigned long long)direct.stats.v_code_bytes,
                (unsigned long long)direct.stats.k_meta_bytes,
                (unsigned long long)direct.stats.v_meta_bytes,
                (unsigned long long)direct.stats.k_int_macs,
                (unsigned long long)direct.stats.v_int_macs,
                (unsigned long long)direct.stats.k_materialized_values,
                (unsigned long long)direct.stats.v_materialized_values,
                (unsigned long long)direct.stats.exp_ops);
    report_attention("kvre direct vs exact", direct, exact, true);
    report_attention("kvre decode vs exact", control, exact, false);
    report_attention("kvre direct vs decode", direct, control, false);
    CHECK(max_logit_abs_diff(direct, control) < 1e-4);
    CHECK(kvdirect::verify_attention_receipt(direct, Q.data(), nq));

    // Entropy rows disallowed -> explicit decode fallback.
    {
        std::vector<float> ent(tokens * dim_k, 0.0f);
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t d = 0; d < dim_k; ++d) ent[static_cast<size_t>(t) * dim_k + d] = 0.25f;
        }
        kvrotent::KvRotConfig ec;
        ec.block_size = 32;
        ec.bits = 2;
        ec.rotate = true;
        ec.scale_format = kvrotent::KvRotScaleFormat::Fp16;
        ec.allow_entropy = true;
        std::vector<uint8_t> ew;
        CHECK(encode_kvre(ent, tokens, dim_k, ec, ew));
        kvdirect::KvreView eview;
        CHECK(parse_kvre_ok(ew, eview) == kvdirect::DirectStatus::Ok);
        CHECK(eview.entropy_rows > 0u);
        kvdirect::AttentionOptions deny;
        deny.allow_entropy_rows = false;
        kvdirect::DirectAttentionResult fb;
        CHECK(kvdirect::attention_kvre(eview, vview, Q.data(), nq, deny, fb) ==
              kvdirect::DirectStatus::Ok);
        CHECK(fb.computation_mode == "decode-fallback");
        CHECK(fb.stats.used_decode_fallback);
        deny.fallback_to_decode = false;
        CHECK(kvdirect::attention_kvre(eview, vview, Q.data(), nq, deny, fb) ==
              kvdirect::DirectStatus::UnsupportedFeature);
    }

    // Log8 direct scores work but bounds are typed NODATA; requiring a
    // rigorous bound fails closed.
    {
        kvrotent::KvRotConfig lc;
        lc.block_size = 32;
        lc.bits = 8;
        lc.rotate = true;
        lc.scale_format = kvrotent::KvRotScaleFormat::RowLog8;
        std::vector<uint8_t> lw;
        CHECK(encode_kvre(K, tokens, dim_k, lc, lw));
        kvdirect::KvreView lview;
        CHECK(parse_kvre_ok(lw, lview) == kvdirect::DirectStatus::Ok);
        CHECK(lview.scale_log8);
        kvdirect::DirectAttentionResult lres;
        CHECK(kvdirect::attention_kvre(lview, vview, Q.data(), nq, opts, lres) ==
              kvdirect::DirectStatus::Ok);
        CHECK(lres.bound_available[0] == 0u);
        CHECK(std::isinf(lres.output_l2_error_bound[0]));
        kvdirect::AttentionOptions strict;
        strict.require_rigorous_bounds = true;
        CHECK(kvdirect::attention_kvre(lview, vview, Q.data(), nq, strict, lres) ==
              kvdirect::DirectStatus::UnsupportedFeature);
    }
}

// =============================================================================
// Determinism / receipts
// =============================================================================

void test_determinism_and_receipts() {
    std::printf("-- determinism/receipts\n");
    reseed(0x9999ULL);
    const uint32_t tokens = 6, dim_k = 48, dim_v = 24, nq = 2;
    const std::vector<float> K = make_matrix(tokens, dim_k);
    const std::vector<float> V = make_matrix(tokens, dim_v);
    std::vector<float> Q(nq * dim_k);
    for (float & v : Q) v = next_uni(-1.0f, 1.0f);
    kvmp::KvMpConfig cfg;
    cfg.tile_size = 16;
    std::vector<uint8_t> kw, vw;
    CHECK(encode_kvmp(K, tokens, dim_k, cfg, kw));
    CHECK(encode_kvmp(V, tokens, dim_v, cfg, vw));
    kvdirect::KvmpView kview, vview;
    CHECK(parse_kvmp_ok(kw, kview) == kvdirect::DirectStatus::Ok);
    CHECK(parse_kvmp_ok(vw, vview) == kvdirect::DirectStatus::Ok);
    kvdirect::AttentionOptions opts;
    kvdirect::DirectAttentionResult a, b;
    CHECK(kvdirect::attention_kvmp(kview, vview, Q.data(), nq, opts, a) ==
          kvdirect::DirectStatus::Ok);
    CHECK(kvdirect::attention_kvmp(kview, vview, Q.data(), nq, opts, b) ==
          kvdirect::DirectStatus::Ok);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.receipt_canonical == b.receipt_canonical);
    CHECK(a.logits.size() == b.logits.size() &&
          std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(double)) == 0);
    CHECK(a.output.size() == b.output.size() &&
          std::memcmp(a.output.data(), b.output.data(), a.output.size() * sizeof(double)) == 0);
    CHECK(kvdirect::verify_attention_receipt(a, Q.data(), nq));
    // Wrong query matrix -> digest mismatch.
    std::vector<float> Q2 = Q;
    Q2[0] += 1e-3f;
    CHECK(!kvdirect::verify_attention_receipt(a, Q2.data(), nq));
    // Tampered receipt string -> mismatch.
    kvdirect::DirectAttentionResult t = a;
    t.receipt_canonical.push_back('x');
    CHECK(!kvdirect::verify_attention_receipt(t, Q.data(), nq));
}

// =============================================================================
// R214 captured KV (OBSERVED-CAPTURED, read-only)
// =============================================================================

bool load_kv_extract(const char * path, uint32_t want_slot,
                     std::vector<float> & K, std::vector<float> & V,
                     uint32_t & rows, uint32_t & cols, std::string & why,
                     std::string & file_sha) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { why = "NODATA:extract-missing"; return false; }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    if (size <= 0) { why = "NODATA:extract-empty"; return false; }
    std::vector<uint8_t> raw(static_cast<size_t>(size));
    in.read(reinterpret_cast<char *>(raw.data()), size);
    if (!in) { why = "NODATA:extract-read-failed"; return false; }
    if (raw.size() < 36) { why = "NODATA:extract-truncated"; return false; }
    if (std::memcmp(raw.data(), "KVEX0001", 8) != 0) {
        why = "NODATA:extract-bad-magic";
        return false;
    }
    auto u32 = [&](size_t off, uint32_t & v) -> bool {
        if (off + 4 > raw.size()) return false;
        v = static_cast<uint32_t>(raw[off]) | (static_cast<uint32_t>(raw[off + 1]) << 8) |
            (static_cast<uint32_t>(raw[off + 2]) << 16) |
            (static_cast<uint32_t>(raw[off + 3]) << 24);
        return true;
    };
    uint32_t version = 0, n_slots = 0, n_cells = 0, n_head_kv = 0, head_dim = 0,
             v_trans = 0, reserved = 0;
    if (!u32(8, version) || !u32(12, n_slots) || !u32(16, n_cells) || !u32(20, n_head_kv) ||
        !u32(24, head_dim) || !u32(28, v_trans) || !u32(32, reserved)) {
        why = "NODATA:extract-truncated-header";
        return false;
    }
    (void)n_cells; (void)n_head_kv; (void)head_dim; (void)v_trans; (void)reserved;
    if (version != 1u) { why = "NODATA:extract-unsupported-version"; return false; }
    size_t off = 36;
    bool found = false;
    for (uint32_t s = 0; s < n_slots; ++s) {
        uint32_t slot = 0, r = 0, c = 0;
        if (!u32(off, slot) || !u32(off + 4, r) || !u32(off + 8, c)) {
            why = "NODATA:extract-truncated-layer";
            return false;
        }
        off += 12;
        const uint64_t bytes = static_cast<uint64_t>(r) * c * 4ull;
        if (off + 2 * bytes > raw.size()) {
            why = "NODATA:extract-truncated-layer-data";
            return false;
        }
        if (slot == want_slot) {
            K.resize(static_cast<size_t>(r) * c);
            V.resize(static_cast<size_t>(r) * c);
            std::memcpy(K.data(), raw.data() + off, bytes);
            std::memcpy(V.data(), raw.data() + off + bytes, bytes);
            rows = r;
            cols = c;
            found = true;
        }
        off += 2 * bytes;
    }
    if (!found) { why = "NODATA:extract-slot-absent"; return false; }
    if (off != raw.size()) { why = "NODATA:extract-trailing-bytes"; return false; }
    file_sha = kvdirect::direct_sha256_hex(raw.data(), raw.size());
    why = "OK";
    return true;
}

void test_r214_capture() {
    std::printf("-- r214 capture\n");
    const char * path = "/tmp/opencode/r214/capture/kv_extract.bin";
    std::vector<float> K, V;
    uint32_t rows = 0, cols = 0;
    std::string why, sha;
    if (!load_kv_extract(path, 0, K, V, rows, cols, why, sha)) {
        std::printf("[r214] %s (capture absent; synthetic suites still ran)\n", why.c_str());
        return;
    }
    std::printf("[r214] OBSERVED-CAPTURED KV slot=0 rows=%u cols=%u sha256=%s\n",
                rows, cols, sha.c_str());
    CHECK(sha == "d6944cc6f30c67f3c2720cb641ef05f6ada1a88e237e0cc860624febf0962cdf");
    CHECK(rows == 22u);
    CHECK(cols == 512u);

    // Queries are SYNTHETIC and seeded: real queries were not captured.
    reseed(0x7214ULL);
    const uint32_t nq = 4;
    std::vector<float> Q(static_cast<size_t>(nq) * cols);
    for (float & v : Q) v = next_uni(-1.0f, 1.0f);

    kvdirect::AttentionOptions opts;
    kvdirect::DirectAttentionResult exact;
    CHECK(kvdirect::attention_exact(K.data(), V.data(), rows, cols, cols,
                                    Q.data(), nq, opts, exact) ==
          kvdirect::DirectStatus::Ok);

    // KVMP wire over the captured K/V.
    {
        kvmp::KvMpConfig cfg;
        cfg.tile_size = 64;
        cfg.max_rel_error = 0.02;
        std::vector<uint8_t> kw, vw;
        CHECK(encode_kvmp(K, rows, cols, cfg, kw));
        CHECK(encode_kvmp(V, rows, cols, cfg, vw));
        kvdirect::KvmpView kview, vview;
        CHECK(parse_kvmp_ok(kw, kview) == kvdirect::DirectStatus::Ok);
        CHECK(parse_kvmp_ok(vw, vview) == kvdirect::DirectStatus::Ok);
        kvdirect::DirectAttentionResult direct, control;
        CHECK(kvdirect::attention_kvmp(kview, vview, Q.data(), nq, opts, direct) ==
              kvdirect::DirectStatus::Ok);
        CHECK(kvdirect::attention_decode_control_kvmp(kw.data(), kw.size(), vw.data(),
                                                      vw.size(), Q.data(), nq, opts,
                                                      control) ==
              kvdirect::DirectStatus::Ok);
        report_attention("r214 KVMP OBSERVED-CAPTURED KV / SYNTHETIC q", direct, exact, true);
        report_attention("r214 KVMP decode vs exact", control, exact, false);
        report_attention("r214 KVMP direct vs decode", direct, control, false);
        CHECK(direct.stats.k_materialized_values == 0u);
        CHECK(direct.stats.v_materialized_values == 0u);
    }

    // KVRE wire over the captured K/V.
    {
        kvrotent::KvRotConfig cfg;
        cfg.block_size = 32;
        cfg.bits = 8;
        cfg.rotate = true;
        cfg.scale_format = kvrotent::KvRotScaleFormat::Fp16;
        std::vector<uint8_t> kw, vw;
        CHECK(encode_kvre(K, rows, cols, cfg, kw));
        CHECK(encode_kvre(V, rows, cols, cfg, vw));
        kvdirect::KvreView kview, vview;
        CHECK(parse_kvre_ok(kw, kview) == kvdirect::DirectStatus::Ok);
        CHECK(parse_kvre_ok(vw, vview) == kvdirect::DirectStatus::Ok);
        kvdirect::DirectAttentionResult direct, control;
        CHECK(kvdirect::attention_kvre(kview, vview, Q.data(), nq, opts, direct) ==
              kvdirect::DirectStatus::Ok);
        CHECK(kvdirect::attention_decode_control_kvre(kw.data(), kw.size(), vw.data(),
                                                      vw.size(), Q.data(), nq, opts,
                                                      control) ==
              kvdirect::DirectStatus::Ok);
        report_attention("r214 KVRE OBSERVED-CAPTURED KV / SYNTHETIC q", direct, exact, true);
        report_attention("r214 KVRE decode vs exact", control, exact, false);
        report_attention("r214 KVRE direct vs decode", direct, control, false);
        CHECK(direct.stats.k_materialized_values == 0u);
    }
}

} // namespace

int main() {
    std::printf("R326 direct compressed-KV attention adapters\n");
    test_digests_and_status();
    test_kvmp_roundtrip_parse();
    test_kvmp_direct_dot_and_bounds();
    test_kvmp_raw_modes();
    test_kvmp_v2_wire();
    test_kvmp_guards();
    test_kvmp_attention_and_control();
    test_kvre_roundtrip_parse();
    test_kvre_guards();
    test_kvre_attention_and_control();
    test_determinism_and_receipts();
    test_r214_capture();
    std::printf("R326 summary: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}

