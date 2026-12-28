// Standalone C++17 unit test for the outlier-aware channel-splitting KV codec.
// Zero external test framework dependencies.
//
// All data is SYNTHETIC (deterministic LCG): heavy-outlier KV-like blocks,
// uniform-safe blocks, mixed per-row scales and sparse coordinate outliers.
// The algorithms are classical CPU code; nothing here claims quantum
// advantage, and the synthetic error numbers are proof obligations about this
// codec, not claims about model quality.

#include "cyber_llama/kv_outlier_codec.hpp"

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
// Same as CHECK but attaches a shape/config context to a failure.
#define CHECKC(expr, ctx) g_tr.check((expr), #expr, __FILE__, __LINE__, (ctx))

using namespace cyber_llama::kvoutlier;

std::string shape_ctx(size_t rows, size_t width, uint32_t k, uint32_t block, bool f32) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "rows=%zu width=%zu k=%u block=%u precision=%s",
                  rows, width, k, block, f32 ? "f32" : "f16");
    return std::string(buf);
}

uint32_t le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// Deterministic LCG, independent of any module RNG.
uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_range(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

// Cheap approximately-Gaussian sample (sum of 12 uniforms - 6).
float next_gauss() {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += next_unit();
    return static_cast<float>(s - 6.0);
}

// -----------------------------------------------------------------------------
// Synthetic fixtures
// -----------------------------------------------------------------------------

// Heavy-tailed KV-like block: dense small values plus a few channels that are
// consistently large across every token row (the classic KV outlier pattern).
std::vector<float> make_heavy_outlier(size_t rows, size_t width,
                                      const std::vector<uint32_t> & outlier_channels,
                                      float dense_scale = 0.05f) {
    std::vector<float> v(rows * width);
    for (float & x : v) x = next_gauss() * dense_scale;
    for (uint32_t ch : outlier_channels) {
        const float amp = next_range(6.0f, 20.0f);
        for (size_t r = 0; r < rows; ++r) {
            v[r * width + ch] = next_gauss() * amp;
        }
    }
    return v;
}

// Uniform-safe block: every channel has the same distribution.
std::vector<float> make_uniform(size_t rows, size_t width) {
    std::vector<float> v(rows * width);
    for (float & x : v) x = next_gauss();
    return v;
}

// Mixed per-row scales plus persistent outlier channels.
std::vector<float> make_mixed(size_t rows, size_t width,
                              const std::vector<uint32_t> & outlier_channels) {
    std::vector<float> v(rows * width);
    for (size_t r = 0; r < rows; ++r) {
        const float row_scale = std::pow(10.0f, next_range(-2.0f, 2.0f));
        for (size_t c = 0; c < width; ++c) {
            v[r * width + c] = next_gauss() * 0.1f * row_scale;
        }
    }
    for (uint32_t ch : outlier_channels) {
        for (size_t r = 0; r < rows; ++r) {
            v[r * width + ch] = next_gauss() * 25.0f;
        }
    }
    return v;
}

// Sparse coordinate outliers (not channel-aligned).
std::vector<float> make_coordinate_outliers(size_t rows, size_t width, uint32_t count) {
    std::vector<float> v(rows * width);
    for (float & x : v) x = next_gauss() * 0.1f;
    for (uint32_t i = 0; i < count; ++i) {
        const size_t pos = static_cast<size_t>(next_unit() * static_cast<double>(v.size()));
        v[pos] = next_range(30.0f, 90.0f) * (next_unit() < 0.5 ? -1.0f : 1.0f);
    }
    return v;
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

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

struct RoundTrip {
    KvOutlierStatus status = KvOutlierStatus::Ok;
    std::vector<uint8_t> wire;
    std::vector<float> back;
    size_t rows = 0;
    size_t width = 0;
    KvOutlierStats enc;
    KvOutlierStats dec;
    bool decoded = false;
};

RoundTrip run_codec(const std::vector<float> & data, size_t rows, size_t width,
                    const KvOutlierConfig & cfg) {
    RoundTrip r;
    r.status = kv_outlier_encode_block(data.data(), rows, width, cfg, r.wire, &r.enc);
    if (r.status == KvOutlierStatus::Ok) {
        r.decoded = kv_outlier_decode_block(r.wire.data(), r.wire.size(), r.back,
                                            r.rows, r.width, &r.dec) ==
                    KvOutlierStatus::Ok;
    }
    return r;
}

void check_accounting(const RoundTrip & r) {
    CHECK(r.enc.wire_bytes == r.wire.size());
    CHECK(r.enc.raw_bytes ==
          static_cast<uint64_t>(r.enc.rows) * r.enc.width * sizeof(float));
    CHECK(r.enc.header_bytes + r.enc.index_bytes + r.enc.outlier_bytes +
              r.enc.dense_meta_bytes + r.enc.dense_payload_bytes +
              r.enc.raw_fallback_bytes ==
          r.enc.wire_bytes);
    CHECK(std::fabs(r.enc.memory_ratio -
                    static_cast<double>(r.enc.wire_bytes) /
                        static_cast<double>(r.enc.raw_bytes)) < 1e-12);
    CHECK(r.dec.header_bytes + r.dec.index_bytes + r.dec.outlier_bytes +
              r.dec.dense_meta_bytes + r.dec.dense_payload_bytes +
              r.dec.raw_fallback_bytes ==
          r.dec.wire_bytes);
}

// Largest fixed bit width whose wire fits in `byte_budget` (k = 0, i.e. plain
// rotation + uniform scalar quantization with the same container overhead).
RoundTrip best_naive_at_most(const std::vector<float> & data, size_t rows, size_t width,
                            size_t byte_budget, KvOutlierConfig cfg) {
    cfg.outlier_k = 0;
    cfg.adaptive_bits = false;
    RoundTrip best;
    bool have = false;
    for (int bits = static_cast<int>(cfg.max_bits); bits >= static_cast<int>(cfg.min_bits);
         --bits) {
        cfg.base_bits = static_cast<uint8_t>(bits);
        RoundTrip r = run_codec(data, rows, width, cfg);
        if (r.status == KvOutlierStatus::Ok && r.wire.size() <= byte_budget) {
            best = r;
            have = true;
            break;
        }
    }
    if (!have) {
        cfg.base_bits = cfg.min_bits;
        best = run_codec(data, rows, width, cfg);
    }
    return best;
}

KvOutlierConfig base_config() {
    KvOutlierConfig cfg;
    cfg.block_size = 64;
    cfg.outlier_k = 4;
    cfg.outlier_precision = KvOutlierPrecision::F16;
    cfg.min_bits = 2;
    cfg.max_bits = 8;
    cfg.base_bits = 4;
    cfg.rotate = true;
    cfg.adaptive_bits = true;
    cfg.target_rel_error = 0.01;
    cfg.exact_fallback = true;
    return cfg;
}

// -----------------------------------------------------------------------------
// SHA-256 / status strings
// -----------------------------------------------------------------------------

void test_sha_known_vectors() {
    uint8_t digest[32];

    kv_outlier_sha256(nullptr, 0, digest);
    CHECK(kv_outlier_digest_hex(digest) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const char abc[] = "abc";
    kv_outlier_sha256(reinterpret_cast<const uint8_t *>(abc), 3, digest);
    CHECK(kv_outlier_digest_hex(digest) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_status_strings() {
    CHECK(std::string(kv_outlier_status_reason(KvOutlierStatus::Ok)) == "OK");
    CHECK(std::string(kv_outlier_status_reason(KvOutlierStatus::InvalidConfig)) ==
          "NODATA:invalid-config");
    CHECK(std::string(kv_outlier_status_reason(KvOutlierStatus::ChecksumMismatch)) ==
          "RED:checksum-mismatch");
    CHECK(std::string(kv_outlier_status_reason(KvOutlierStatus::DigestMismatch)) ==
          "RED:digest-mismatch");
    CHECK(std::string(kv_outlier_status_reason(KvOutlierStatus::TruncatedWire)) ==
          "RED:truncated-wire");
    CHECK(std::string(kv_outlier_select_mode_name(KvOutlierSelectMode::Channel)) ==
          "channel");
    CHECK(std::string(kv_outlier_select_mode_name(KvOutlierSelectMode::Coordinate)) ==
          "coordinate");
}

void test_config_validation() {
    KvOutlierConfig cfg;
    CHECK(kv_outlier_config_valid(cfg));

    cfg.block_size = 3; // rotate defaults true, 3 is not a power of two
    CHECK(!kv_outlier_config_valid(cfg));
    cfg.rotate = false;
    CHECK(kv_outlier_config_valid(cfg));

    cfg = KvOutlierConfig{};
    cfg.block_size = 0;
    CHECK(!kv_outlier_config_valid(cfg));

    cfg = KvOutlierConfig{};
    cfg.min_bits = 1;
    CHECK(!kv_outlier_config_valid(cfg));

    cfg = KvOutlierConfig{};
    cfg.max_bits = 2;
    cfg.min_bits = 4;
    CHECK(!kv_outlier_config_valid(cfg));

    cfg = KvOutlierConfig{};
    cfg.base_bits = 9;
    CHECK(!kv_outlier_config_valid(cfg));

    cfg = KvOutlierConfig{};
    cfg.target_rel_error = -1.0;
    CHECK(!kv_outlier_config_valid(cfg));
    cfg.target_rel_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_outlier_config_valid(cfg));

    cfg = KvOutlierConfig{};
    CHECK(!kv_outlier_config_valid(cfg, 70000)); // channel ids are u16
    cfg.select_mode = KvOutlierSelectMode::Coordinate;
    CHECK(kv_outlier_config_valid(cfg, 70000));
}

// -----------------------------------------------------------------------------
// Main round trip
// -----------------------------------------------------------------------------

void test_channel_outlier_roundtrip() {
    const size_t rows = 48;
    const size_t width = 64;
    const std::vector<uint32_t> outlier_channels = { 3, 17, 40, 63 };
    const std::vector<float> data = make_heavy_outlier(rows, width, outlier_channels);

    KvOutlierConfig cfg = base_config();
    const RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.rows == rows);
    CHECK(r.width == width);
    CHECK(r.back.size() == data.size());
    CHECK(r.enc.outlier_count == 4);
    CHECK(r.enc.f16_outliers == 4);
    CHECK(r.enc.f32_outliers == 0);
    CHECK(r.enc.dense_elements == rows * width - 4 * rows);
    CHECK(r.enc.rel_frobenius_error < 0.02);
    CHECK(r.enc.memory_ratio < 1.0);
    check_accounting(r);

    const double decoded_err = rel_frobenius(data, r.back);
    CHECK(std::fabs(decoded_err - r.enc.rel_frobenius_error) < 1e-9);

    // Determinism: identical input -> identical wire bytes and values.
    const RoundTrip r2 = run_codec(data, rows, width, cfg);
    CHECK(r2.wire == r.wire);
    CHECK(r2.back == r.back);

    // f32 outliers are bit exact, so the error is only the dense coding.
    cfg.outlier_precision = KvOutlierPrecision::F32;
    const RoundTrip r32 = run_codec(data, rows, width, cfg);
    CHECK(r32.status == KvOutlierStatus::Ok);
    CHECK(r32.enc.f32_outliers == 4);
    CHECK(r32.enc.rel_frobenius_error <= r.enc.rel_frobenius_error + 1e-12);
}

void test_outlier_beats_uniform_at_equal_bytes() {
    const size_t rows = 48;
    const size_t width = 64;
    const std::vector<float> data =
        make_heavy_outlier(rows, width, { 3, 17, 40, 63 });

    KvOutlierConfig cfg = base_config();
    const RoundTrip out = run_codec(data, rows, width, cfg);
    CHECK(out.status == KvOutlierStatus::Ok);
    CHECK(out.decoded);

    const RoundTrip naive = best_naive_at_most(data, rows, width, out.wire.size(),
                                               base_config());
    CHECK(naive.status == KvOutlierStatus::Ok);
    CHECK(naive.decoded);
    CHECK(naive.wire.size() <= out.wire.size());

    std::printf("  heavy outliers, equal bytes: naive(%u-bit) rel=%.6g (%zu B) | "
                "outlier-aware rel=%.6g (%zu B)\n",
                static_cast<unsigned>(naive.enc.bits_min), naive.enc.rel_frobenius_error,
                naive.wire.size(), out.enc.rel_frobenius_error, out.wire.size());
    CHECK(out.enc.rel_frobenius_error < naive.enc.rel_frobenius_error * 0.5);
}

void test_honest_negative_uniform_blocks() {
    const size_t rows = 48;
    const size_t width = 64;
    const std::vector<float> data = make_uniform(rows, width);

    KvOutlierConfig cfg = base_config();
    const RoundTrip out = run_codec(data, rows, width, cfg);
    CHECK(out.status == KvOutlierStatus::Ok);
    CHECK(out.decoded);

    const RoundTrip naive = best_naive_at_most(data, rows, width, out.wire.size(),
                                               base_config());
    CHECK(naive.status == KvOutlierStatus::Ok);
    CHECK(naive.wire.size() <= out.wire.size());

    const double factor = naive.enc.rel_frobenius_error > 0.0
                              ? out.enc.rel_frobenius_error /
                                    naive.enc.rel_frobenius_error
                              : 1.0;
    std::printf("  uniform-safe, equal bytes: naive rel=%.6g | outlier-aware rel=%.6g "
                "| error factor=%.4f (1.0 = no win)\n",
                naive.enc.rel_frobenius_error, out.enc.rel_frobenius_error, factor);
    // Honest negative: no material win from splitting when nothing is an outlier.
    CHECK(factor >= 0.95);
}

void test_k_zero_and_all_outlier_edges() {
    const size_t rows = 16;
    const size_t width = 32;
    const std::vector<float> data = make_heavy_outlier(rows, width, { 5, 21 });

    // k = 0: pure uniform path.
    KvOutlierConfig cfg = base_config();
    cfg.outlier_k = 0;
    RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.outlier_count == 0);
    CHECK(r.enc.f16_outliers == 0);
    CHECK(r.enc.dense_elements == rows * width);
    check_accounting(r);

    // k = width: every channel is an outlier, no dense payload.
    cfg = base_config();
    cfg.outlier_k = static_cast<uint32_t>(width);
    cfg.outlier_precision = KvOutlierPrecision::F32;
    r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.outlier_count == width);
    CHECK(r.enc.dense_elements == 0);
    CHECK(r.enc.dense_blocks == 0);
    CHECK(r.enc.raw_fallback_bytes == 0);
    CHECK(r.back == data); // f32 outliers are bit exact
    check_accounting(r);

    // k > width clamps.
    cfg.outlier_k = 1000;
    r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.outlier_count == width);

    // k = width with f16 stays close.
    cfg.outlier_precision = KvOutlierPrecision::F16;
    r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.rel_frobenius_error < 1e-3);
}

void test_error_budget_and_fallback() {
    const size_t rows = 32;
    const size_t width = 48;
    const std::vector<float> data = make_heavy_outlier(rows, width, { 2, 11, 30 });

    // Impossible budget + exact fallback: every dense block is raw binary32.
    KvOutlierConfig cfg = base_config();
    cfg.target_rel_error = 0.0;
    cfg.max_bits = 2;
    cfg.min_bits = 2;
    cfg.base_bits = 2;
    cfg.outlier_precision = KvOutlierPrecision::F32;
    RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.dense_blocks > 0);
    CHECK(r.enc.raw_blocks == r.enc.dense_blocks);
    CHECK(r.enc.rel_frobenius_error == 0.0);
    CHECK(r.back == data);
    check_accounting(r);

    // Same budget without fallback: typed error, no wire.
    cfg.exact_fallback = false;
    std::vector<uint8_t> wire;
    KvOutlierStats stats;
    const KvOutlierStatus st =
        kv_outlier_encode_block(data.data(), rows, width, cfg, wire, &stats);
    CHECK(st == KvOutlierStatus::ErrorBudgetUnsatisfiable);
    CHECK(wire.empty());
    CHECK(stats.status == KvOutlierStatus::ErrorBudgetUnsatisfiable);

    // A looser budget never uses more bits than a tighter one.
    cfg = base_config();
    cfg.exact_fallback = false;
    cfg.target_rel_error = 0.2;
    const RoundTrip loose = run_codec(data, rows, width, cfg);
    cfg.target_rel_error = 0.02;
    const RoundTrip tight = run_codec(data, rows, width, cfg);
    CHECK(loose.status == KvOutlierStatus::Ok);
    CHECK(tight.status == KvOutlierStatus::Ok);
    CHECK(loose.enc.bits_sum <= tight.enc.bits_sum);
    CHECK(loose.enc.rel_frobenius_error >= tight.enc.rel_frobenius_error);
}

void test_coordinate_mode() {
    const size_t rows = 32;
    const size_t width = 64;
    const std::vector<float> data = make_coordinate_outliers(rows, width, 6);

    KvOutlierConfig cfg = base_config();
    cfg.select_mode = KvOutlierSelectMode::Coordinate;
    cfg.outlier_k = 3;
    const RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.outlier_count == 3);
    CHECK(r.enc.rel_frobenius_error < 0.05);
    check_accounting(r);

    const RoundTrip r2 = run_codec(data, rows, width, cfg);
    CHECK(r2.wire == r.wire);

    // Coordinate mode with k = 0 is the same uniform path as channel mode.
    cfg.outlier_k = 0;
    const RoundTrip r0 = run_codec(data, rows, width, cfg);
    CHECK(r0.status == KvOutlierStatus::Ok);
    CHECK(r0.decoded);
    CHECK(r0.enc.outlier_count == 0);
}

void test_mixed_distributions() {
    const size_t rows = 40;
    const size_t width = 48;
    const std::vector<float> data = make_mixed(rows, width, { 7, 33 });

    KvOutlierConfig cfg = base_config();
    cfg.outlier_k = 3;
    cfg.target_rel_error = 0.02;
    const RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.rel_frobenius_error < 0.05);
    CHECK(r.enc.memory_ratio < 1.0);
    check_accounting(r);
}

void test_shapes_and_modes() {
    // Short final dense block, non-multiple shapes.
    const size_t rows = 7;
    const size_t width = 61;
    const std::vector<float> data = make_heavy_outlier(rows, width, { 4, 37 });
    KvOutlierConfig cfg = base_config();
    cfg.outlier_k = 3;
    cfg.block_size = 32;
    RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.dense_blocks == 13); // ceil(7*58 / 32) = ceil(406/32)
    check_accounting(r);

    // No rotation, non-power-of-two block.
    cfg = base_config();
    cfg.rotate = false;
    cfg.block_size = 24;
    r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);

    // 8-bit with an exact budget is effectively lossless via the raw escape.
    cfg = base_config();
    cfg.target_rel_error = 0.0;
    cfg.outlier_precision = KvOutlierPrecision::F32;
    r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.back == data);
}

void test_fp16_outlier_precision() {
    const size_t rows = 2;
    const size_t width = 8;
    std::vector<float> data(rows * width, 0.0f);
    const float vals[8] = { 65504.0f, -65504.0f, 1.0f, 0.5f,
                           1024.0f, 0.1f, -2.0f, 0.0f };
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < width; ++c) data[r * width + c] = vals[c];
    }

    KvOutlierConfig cfg = base_config();
    cfg.outlier_k = static_cast<uint32_t>(width);
    cfg.outlier_precision = KvOutlierPrecision::F16;
    RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.f16_outliers == width - 1); // the all-zero channel is not selected
    CHECK(r.enc.f32_outliers == 0);

    // Values that are exact in binary16 stay exact.
    CHECK(r.back[0] == 65504.0f);
    CHECK(r.back[1] == -65504.0f);
    CHECK(r.back[2] == 1.0f);
    CHECK(r.back[3] == 0.5f);
    CHECK(r.back[4] == 1024.0f);
    CHECK(std::fabs(r.back[5] - 0.1f) < 1e-3f); // rounded to nearest binary16

    // A value outside the binary16 range forces a per-channel binary32 fallback.
    data[3] = 1.0e6f;
    r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.f32_outliers >= 1);
    CHECK(r.back[3] == 1.0e6f);
}

void test_zero_energy_block() {
    const size_t rows = 6;
    const size_t width = 12;
    std::vector<float> zeros(rows * width, 0.0f);
    KvOutlierConfig cfg = base_config();
    RoundTrip r = run_codec(zeros, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.outlier_count == 0); // zero-energy channels are not outliers
    CHECK(r.enc.rel_frobenius_error == 0.0);
    for (float v : r.back) CHECK(v == 0.0f);
}

void test_extreme_magnitudes() {
    // Values near FLT_MAX overflow the Hadamard butterflies: the codec must
    // fall back to exact binary32 blocks instead of emitting NaN codes.
    const size_t rows = 8;
    const size_t width = 32;
    std::vector<float> data(rows * width, 3.0e38f);
    data[5] = -3.0e38f;
    KvOutlierConfig cfg = base_config();
    cfg.outlier_k = 2;
    const RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.f32_outliers >= 1); // not representable in binary16
    CHECK(r.enc.raw_blocks == r.enc.dense_blocks);
    CHECK(r.enc.rel_frobenius_error == 0.0);
    CHECK(r.back == data);
    bool all_finite = true;
    for (float v : r.back) all_finite = all_finite && std::isfinite(v);
    CHECK(all_finite);
}

void test_guards_and_tamper() {
    const size_t rows = 12;
    const size_t width = 20;
    const std::vector<float> data = make_heavy_outlier(rows, width, { 3, 9 });
    KvOutlierConfig cfg = base_config();
    cfg.block_size = 16;
    const RoundTrip good = run_codec(data, rows, width, cfg);
    CHECK(good.status == KvOutlierStatus::Ok);
    CHECK(good.decoded);

    std::vector<float> out;
    size_t orows = 0;
    size_t owidth = 0;
    auto decode_wire = [&](const std::vector<uint8_t> & w) {
        return kv_outlier_decode_block(w.data(), w.size(), out, orows, owidth, nullptr);
    };

    // Payload tamper -> checksum mismatch.
    std::vector<uint8_t> w = good.wire;
    w[kKvOutlierHeaderBytes + 1] ^= 0xFFu;
    CHECK(decode_wire(w) == KvOutlierStatus::ChecksumMismatch);

    // Digest tamper -> digest mismatch.
    w = good.wire;
    w.back() ^= 0x01u;
    CHECK(decode_wire(w) == KvOutlierStatus::DigestMismatch);

    // Truncation.
    w = good.wire;
    w.resize(w.size() - 5);
    CHECK(decode_wire(w) == KvOutlierStatus::TruncatedWire);

    // Magic and version.
    w = good.wire;
    w[0] ^= 0x01u;
    CHECK(decode_wire(w) == KvOutlierStatus::BadMagic);
    w = good.wire;
    w[4] = 9;
    CHECK(decode_wire(w) == KvOutlierStatus::UnsupportedVersion);

    // Header field guards (checked before integrity).
    w = good.wire;
    w[32] ^= 0x01u; // payload_bytes
    CHECK(decode_wire(w) == KvOutlierStatus::TruncatedWire);
    w = good.wire;
    w[36] = 1; // reserved
    CHECK(decode_wire(w) == KvOutlierStatus::MalformedPayload);
    w = good.wire;
    w[27] = 2; // outlier precision enum
    CHECK(decode_wire(w) == KvOutlierStatus::MalformedPayload);
    w = good.wire;
    w.resize(kKvOutlierHeaderBytes + kKvOutlierDigestBytes - 1);
    CHECK(decode_wire(w) == KvOutlierStatus::TruncatedWire);

    // Structurally malformed but correctly re-sealed header (k lies).
    w = good.wire;
    w[16] = static_cast<uint8_t>(w[16] + 1); // k += 1
    CHECK(kv_outlier_reseal(w) == KvOutlierStatus::Ok);
    CHECK(decode_wire(w) == KvOutlierStatus::MalformedPayload);

    // Non-finite input.
    std::vector<float> bad = data;
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint8_t> wire;
    KvOutlierStats stats;
    CHECK(kv_outlier_encode_block(bad.data(), rows, width, cfg, wire, &stats) ==
          KvOutlierStatus::NonFiniteInput);
    CHECK(wire.empty());
    bad[5] = std::numeric_limits<float>::infinity();
    CHECK(kv_outlier_encode_block(bad.data(), rows, width, cfg, wire, &stats) ==
          KvOutlierStatus::NonFiniteInput);

    // Shape guards: empty, null, and overflow (checked before any read).
    CHECK(kv_outlier_encode_block(data.data(), 0, width, cfg, wire, &stats) ==
          KvOutlierStatus::EmptyInput);
    CHECK(kv_outlier_encode_block(data.data(), rows, 0, cfg, wire, &stats) ==
          KvOutlierStatus::EmptyInput);
    CHECK(kv_outlier_encode_block(nullptr, rows, width, cfg, wire, &stats) ==
          KvOutlierStatus::InvalidArgument);
    float one = 1.0f;
    CHECK(kv_outlier_encode_block(&one, size_t{1} << 20, size_t{1} << 20, cfg, wire,
                                  &stats) == KvOutlierStatus::Overflow);
    CHECK(kv_outlier_decode_block(nullptr, 0, out, orows, owidth, nullptr) ==
          KvOutlierStatus::InvalidArgument);
    const uint8_t empty_wire[1] = { 0 };
    CHECK(kv_outlier_decode_block(empty_wire, 1, out, orows, owidth, nullptr) ==
          KvOutlierStatus::TruncatedWire);

    // Invalid config.
    KvOutlierConfig bad_cfg = cfg;
    bad_cfg.block_size = 3; // rotate still true
    CHECK(kv_outlier_encode_block(data.data(), rows, width, bad_cfg, wire, &stats) ==
          KvOutlierStatus::InvalidConfig);

    // Decode failure clears the output and shape.
    w = good.wire;
    w[kKvOutlierHeaderBytes + 1] ^= 0xFFu;
    out.assign(7, 1.0f);
    orows = 7;
    owidth = 7;
    CHECK(decode_wire(w) == KvOutlierStatus::ChecksumMismatch);
    CHECK(out.empty());
    CHECK(orows == 0);
    CHECK(owidth == 0);
}

void test_receipt() {
    const size_t rows = 10;
    const size_t width = 24;
    const std::vector<float> data = make_heavy_outlier(rows, width, { 1, 20 });
    const RoundTrip r = run_codec(data, rows, width, base_config());
    CHECK(r.status == KvOutlierStatus::Ok);

    const KvOutlierReceipt receipt = kv_outlier_receipt(r.wire, r.enc);
    CHECK(receipt.rows == rows);
    CHECK(receipt.width == width);
    CHECK(receipt.wire_bytes == r.wire.size());
    CHECK(receipt.raw_bytes == r.enc.raw_bytes);
    CHECK(std::fabs(receipt.rel_frobenius_error - r.enc.rel_frobenius_error) < 1e-12);

    uint8_t expected[32];
    kv_outlier_sha256(r.wire.data(), r.wire.size(), expected);
    CHECK(std::memcmp(receipt.digest, expected, 32) == 0);

    const std::string canonical = kv_outlier_receipt_canonical(receipt);
    CHECK(canonical.find("sha256=") != std::string::npos);
    CHECK(canonical.find(kv_outlier_digest_hex(receipt.digest)) != std::string::npos);
    CHECK(canonical == kv_outlier_receipt_canonical(kv_outlier_receipt(r.wire, r.enc)));
}

void test_selection_helpers() {
    // 3 rows x 4 channels; channel 2 carries the most energy.
    std::vector<float> m = {
        1.0f, 2.0f, 10.0f, 0.0f,
        1.0f, 2.0f, -10.0f, 0.0f,
        1.0f, 2.0f, 10.0f, 0.0f,
    };
    std::vector<double> energy;
    kv_outlier_channel_energy(m.data(), 3, 4, energy);
    CHECK(energy.size() == 4);
    CHECK(energy[0] == 3.0);
    CHECK(energy[1] == 12.0);
    CHECK(energy[2] == 300.0);
    CHECK(energy[3] == 0.0);

    const std::vector<uint16_t> top2 = kv_outlier_select_channels(m.data(), 3, 4, 2);
    CHECK(top2.size() == 2);
    CHECK(top2[0] == 1); // ascending id order
    CHECK(top2[1] == 2);

    // Zero-energy channels are not selected.
    const std::vector<uint16_t> top4 = kv_outlier_select_channels(m.data(), 3, 4, 4);
    CHECK(top4.size() == 3);

    // Deterministic tie break: equal energy -> lower id first.
    std::vector<float> t = { 1.0f, 1.0f, 1.0f, 1.0f };
    const std::vector<uint16_t> tie = kv_outlier_select_channels(t.data(), 1, 4, 2);
    CHECK(tie.size() == 2);
    CHECK(tie[0] == 0);
    CHECK(tie[1] == 1);
}

// -----------------------------------------------------------------------------
// Channel-mode dense layout regressions
// -----------------------------------------------------------------------------
//
// In channel mode every selected channel removes one value from EVERY row, so
// the dense remainder is `rows * width - k * rows`, not `rows * width - k`.
// The wrong formula made encode walk past the dense region (cursor exhaustion
// -> RED:malformed-payload) and made the header's dense_blocks disagree with
// the payload. These tests pin the exact accounting.

void test_channel_dense_total_regression() {
    const size_t rows = 5;
    const size_t width = 9;
    const std::vector<float> data = make_heavy_outlier(rows, width, { 1, 4, 8 });

    KvOutlierConfig cfg = base_config();
    cfg.block_size = 8;
    cfg.outlier_k = 3;
    cfg.select_mode = KvOutlierSelectMode::Channel;
    cfg.outlier_precision = KvOutlierPrecision::F32;
    cfg.adaptive_bits = false;
    cfg.target_rel_error = 0.0;
    cfg.exact_fallback = true;

    const RoundTrip r = run_codec(data, rows, width, cfg);
    CHECK(r.status == KvOutlierStatus::Ok);
    CHECK(r.decoded);
    CHECK(r.enc.outlier_count == 3);
    // 5*9 - 3*5 = 30 dense values. The bug computed 45 - 3 = 42.
    CHECK(r.enc.dense_elements == 30);
    // ceil(30/8) = 4 blocks. The bug computed ceil(42/8) = 6.
    CHECK(r.enc.dense_blocks == 4);
    CHECK(r.dec.dense_elements == 30);
    CHECK(r.dec.dense_blocks == 4);
    CHECK(r.back == data); // f32 outliers + exact dense fallback
}

void test_channel_mode_roundtrip_matrix() {
    const size_t row_set[] = { 1, 3, 5 };
    const size_t width_set[] = { 1, 2, 3, 7, 8, 16, 17, 31 };
    const uint32_t block_set[] = { 4, 16 };

    for (size_t rows : row_set) {
        for (size_t width : width_set) {
            std::vector<float> data(rows * width);
            for (float & x : data) x = next_gauss() * 0.1f;
            // Persistent outlier channels, more than the codec will keep.
            for (size_t c = 0; c < width; c += 5) {
                const float amp = next_range(4.0f, 12.0f);
                for (size_t r = 0; r < rows; ++r) {
                    data[r * width + c] = next_gauss() * amp;
                }
            }
            for (uint32_t k = 0; k <= width; ++k) {
                for (uint32_t block : block_set) {
                    for (int f32 = 0; f32 <= 1; ++f32) {
                        KvOutlierConfig cfg = base_config();
                        cfg.block_size = block;
                        cfg.outlier_k = k;
                        cfg.select_mode = KvOutlierSelectMode::Channel;
                        cfg.outlier_precision = f32 ? KvOutlierPrecision::F32
                                                   : KvOutlierPrecision::F16;
                        cfg.rotate = true;
                        cfg.adaptive_bits = f32 == 0;
                        cfg.target_rel_error = f32 ? 0.0 : 0.02;
                        cfg.exact_fallback = true;

                        const std::string ctx =
                            shape_ctx(rows, width, k, block, f32 != 0);
                        const RoundTrip r = run_codec(data, rows, width, cfg);
                        CHECKC(r.status == KvOutlierStatus::Ok, ctx);
                        CHECKC(r.decoded, ctx);
                        CHECKC(r.rows == rows && r.width == width, ctx);
                        CHECKC(r.back.size() == data.size(), ctx);

                        const uint64_t total =
                            static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
                        const uint64_t selected =
                            static_cast<uint64_t>(r.enc.outlier_count) * rows;
                        CHECKC(r.enc.outlier_count <= width, ctx);
                        CHECKC(r.enc.dense_elements == total - selected, ctx);
                        CHECKC(r.enc.dense_elements + selected == total, ctx);
                        const uint32_t expect_blocks =
                            r.enc.dense_elements == 0
                                ? 0u
                                : static_cast<uint32_t>(
                                      (r.enc.dense_elements + block - 1) / block);
                        CHECKC(r.enc.dense_blocks == expect_blocks, ctx);

                        // Decode reconstructs the same layout metadata.
                        CHECKC(r.dec.outlier_count == r.enc.outlier_count, ctx);
                        CHECKC(r.dec.dense_elements == r.enc.dense_elements, ctx);
                        CHECKC(r.dec.dense_blocks == r.enc.dense_blocks, ctx);
                        CHECKC(r.dec.index_bytes == r.enc.index_bytes, ctx);
                        CHECKC(r.dec.outlier_bytes == r.enc.outlier_bytes, ctx);
                        CHECKC(r.dec.dense_meta_bytes == r.enc.dense_meta_bytes, ctx);
                        CHECKC(r.dec.dense_payload_bytes ==
                                   r.enc.dense_payload_bytes, ctx);
                        CHECKC(r.dec.raw_fallback_bytes ==
                                   r.enc.raw_fallback_bytes, ctx);
                        CHECKC(r.dec.bits_sum == r.enc.bits_sum, ctx);
                        CHECKC(r.dec.f16_outliers == r.enc.f16_outliers, ctx);
                        CHECKC(r.dec.f32_outliers == r.enc.f32_outliers, ctx);

                        // Section accounting closes on both sides.
                        CHECKC(r.enc.header_bytes + r.enc.index_bytes +
                                   r.enc.outlier_bytes + r.enc.dense_meta_bytes +
                                   r.enc.dense_payload_bytes +
                                   r.enc.raw_fallback_bytes == r.wire.size(), ctx);
                        CHECKC(r.dec.header_bytes + r.dec.index_bytes +
                                   r.dec.outlier_bytes + r.dec.dense_meta_bytes +
                                   r.dec.dense_payload_bytes +
                                   r.dec.raw_fallback_bytes == r.wire.size(), ctx);

                        if (f32) {
                            // f32 outliers plus the exact dense fallback are
                            // bit exact.
                            CHECKC(r.back == data, ctx);
                        } else {
                            const double err = rel_frobenius(data, r.back);
                            CHECKC(std::isfinite(err) && err < 0.05, ctx);
                            CHECKC(std::fabs(err - r.enc.rel_frobenius_error) < 1e-9,
                                   ctx);
                        }
                    }
                }
            }
        }
    }
}

void test_channel_vs_coordinate_k_zero() {
    const size_t rows = 9;
    const size_t width = 20;
    const std::vector<float> data = make_mixed(rows, width, { 2, 15 });

    KvOutlierConfig cfg = base_config();
    cfg.outlier_k = 0;
    cfg.select_mode = KvOutlierSelectMode::Channel;
    const RoundTrip ch = run_codec(data, rows, width, cfg);
    cfg.select_mode = KvOutlierSelectMode::Coordinate;
    const RoundTrip co = run_codec(data, rows, width, cfg);

    CHECK(ch.status == KvOutlierStatus::Ok && ch.decoded);
    CHECK(co.status == KvOutlierStatus::Ok && co.decoded);
    CHECK(ch.enc.dense_elements == rows * width);
    CHECK(co.enc.dense_elements == rows * width);
    CHECK(ch.back == co.back);
    CHECK(ch.enc.rel_frobenius_error == co.enc.rel_frobenius_error);
    // k = 0: only the mode byte (and the seals over it) differ; the payload is
    // identical, which keeps the wire format shared between the two modes.
    CHECK(ch.wire[7] == 0 && co.wire[7] == 1);
    CHECK(std::equal(ch.wire.begin() + kKvOutlierHeaderBytes,
                     ch.wire.end() - kKvOutlierDigestBytes,
                     co.wire.begin() + kKvOutlierHeaderBytes));
}

void test_channel_mode_truncation_bounds() {
    const size_t rows = 6;
    const size_t width = 13;
    const std::vector<float> data = make_heavy_outlier(rows, width, { 2, 11 });

    KvOutlierConfig cfg = base_config();
    cfg.block_size = 8;
    cfg.outlier_k = 3;
    const RoundTrip good = run_codec(data, rows, width, cfg);
    CHECK(good.status == KvOutlierStatus::Ok);
    CHECK(good.decoded);

    std::vector<float> out;
    size_t orows = 0;
    size_t owidth = 0;
    int ok_at_short_length = 0;
    for (size_t len = 0; len < good.wire.size(); ++len) {
        out.assign(3, 1.0f);
        orows = 99;
        owidth = 99;
        const KvOutlierStatus st =
            kv_outlier_decode_block(good.wire.data(), len, out, orows, owidth, nullptr);
        if (st == KvOutlierStatus::Ok) {
            ++ok_at_short_length;
            continue;
        }
        CHECK(out.empty());
        CHECK(orows == 0);
        CHECK(owidth == 0);
    }
    CHECK(ok_at_short_length == 0);

    // A re-sealed header with a dense-block count that disagrees with the
    // dense layout must be rejected (the old formula wrote the wrong count).
    std::vector<uint8_t> w = good.wire;
    const uint32_t blocks = le32(w.data() + 28);
    CHECK(blocks > 0);
    w[28] = static_cast<uint8_t>((blocks - 1) & 0xFFu);
    w[29] = static_cast<uint8_t>(((blocks - 1) >> 8) & 0xFFu);
    w[30] = static_cast<uint8_t>(((blocks - 1) >> 16) & 0xFFu);
    w[31] = static_cast<uint8_t>(((blocks - 1) >> 24) & 0xFFu);
    CHECK(kv_outlier_reseal(w) == KvOutlierStatus::Ok);
    out.assign(3, 1.0f);
    CHECK(kv_outlier_decode_block(w.data(), w.size(), out, orows, owidth, nullptr) ==
          KvOutlierStatus::MalformedPayload);
    CHECK(out.empty());
}

} // namespace

int main() {
    test_sha_known_vectors();
    test_status_strings();
    test_config_validation();
    test_channel_outlier_roundtrip();
    test_outlier_beats_uniform_at_equal_bytes();
    test_honest_negative_uniform_blocks();
    test_k_zero_and_all_outlier_edges();
    test_error_budget_and_fallback();
    test_coordinate_mode();
    test_mixed_distributions();
    test_shapes_and_modes();
    test_fp16_outlier_precision();
    test_zero_energy_block();
    test_extreme_magnitudes();
    test_guards_and_tamper();
    test_receipt();
    test_selection_helpers();
    test_channel_dense_total_regression();
    test_channel_mode_roundtrip_matrix();
    test_channel_vs_coordinate_k_zero();
    test_channel_mode_truncation_bounds();

    std::printf("kv_outlier_codec: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
