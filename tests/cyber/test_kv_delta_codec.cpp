// Standalone C++17 unit test for the sequence-predictive KV delta codec.
// Zero external test framework dependencies.
//
// Every fixture is synthetic and deterministic (LCG). The codec is classical
// CPU code; nothing here claims quantum advantage. The fixtures deliberately
// include both a temporally smooth sequence (where prediction should win) and
// an i.i.d. abrupt sequence (where the honest result is no material gain).

#include "cyber_llama/kv_delta_codec.hpp"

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

using namespace cyber_llama::kvdelta;

uint64_t g_lcg = 0x0DDC0FFEE1234567ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

// Temporally smooth KV rows: slow sinusoids in both token and feature index.
std::vector<float> make_smooth(size_t rows, size_t width, float amp = 1.0f) {
    std::vector<float> v(rows * width);
    for (size_t t = 0; t < rows; ++t) {
        for (size_t d = 0; d < width; ++d) {
            const double tt = static_cast<double>(t);
            const double dd = static_cast<double>(d);
            v[t * width + d] = amp * static_cast<float>(
                0.5 * std::sin(0.07 * dd + 0.05 * tt) +
                0.2 * std::cos(0.31 * dd - 0.02 * tt) +
                0.01 * tt);
        }
    }
    return v;
}

// Abrupt KV rows: i.i.d. uniform noise, no temporal structure at all.
std::vector<float> make_abrupt(size_t rows, size_t width) {
    std::vector<float> v(rows * width);
    for (float & x : v) x = next_val(-1.0f, 1.0f);
    return v;
}

// Smooth sequence with one hard level change in the middle.
std::vector<float> make_jump(size_t rows, size_t width) {
    std::vector<float> v = make_smooth(rows, width);
    const size_t half = rows / 2;
    for (size_t t = half; t < rows; ++t) {
        for (size_t d = 0; d < width; ++d) v[t * width + d] += 20.0f;
    }
    return v;
}

// Smoothly growing amplitude, useful for observing adaptive bit allocation.
std::vector<float> make_ramp(size_t rows, size_t width) {
    std::vector<float> v = make_smooth(rows, width);
    for (size_t t = 0; t < rows; ++t) {
        const float scale = static_cast<float>(0.01 +
            0.99 * static_cast<double>(t) / static_cast<double>(rows > 1 ? rows - 1 : 1));
        for (size_t d = 0; d < width; ++d) v[t * width + d] *= scale;
    }
    return v;
}

// Rank-2 across-head residual structure: M[h][d] = a[h]*p[d] + b[h]*q[d].
std::vector<float> make_low_rank(size_t rows, size_t width, size_t head_dim) {
    std::vector<float> v(rows * width);
    const size_t heads = width / head_dim;
    std::vector<float> p(head_dim), q(head_dim);
    for (size_t d = 0; d < head_dim; ++d) {
        p[d] = static_cast<float>(std::sin(0.4 * static_cast<double>(d)));
        q[d] = static_cast<float>(std::cos(0.9 * static_cast<double>(d)));
    }
    for (size_t t = 0; t < rows; ++t) {
        for (size_t h = 0; h < heads; ++h) {
            const float a = static_cast<float>(std::sin(0.1 * static_cast<double>(t) +
                                                       0.2 * static_cast<double>(h)));
            const float b = static_cast<float>(std::cos(0.07 * static_cast<double>(t) +
                                                       0.3 * static_cast<double>(h)));
            for (size_t d = 0; d < head_dim; ++d) {
                v[t * width + h * head_dim + d] = a * p[d] + b * q[d];
            }
        }
    }
    return v;
}

std::vector<float> make_integral(size_t rows, size_t width) {
    std::vector<float> v(rows * width);
    for (size_t t = 0; t < rows; ++t) {
        for (size_t d = 0; d < width; ++d) {
            v[t * width + d] = static_cast<float>(
                static_cast<int>((t * 3 + d * 5) % 23) - 11);
        }
    }
    return v;
}

double rel_fro(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        se += d * d;
        sr += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

// Equal-bits comparison baseline: no prediction, fixed `bits`, no keyframe
// resets except the mandatory first row. The only difference between this and
// the predictive configuration under test is the predictor.
KvDeltaConfig control_cfg(uint32_t width, uint8_t bits = 4) {
    KvDeltaConfig c;
    c.row_width = width;
    c.block_size = 32;
    c.base_bits = bits;
    c.min_bits = 2;
    c.max_bits = 8;
    c.rotate = true;
    c.adaptive_predictor = false;
    c.forced_predictor = KvDeltaPredictor::None;
    c.adaptive_bits = false;
    c.target_rel_error = 0.01;
    c.keyframe_interval = 0;
    c.keyframe_breach_ratio = 1e9;
    c.breach_min_rows = 1000000;
    c.max_frame_rel_error = 1.0;
    c.lossless_fallback = false;
    c.integer_exact = false;
    return c;
}

KvDeltaConfig predictive_cfg(uint32_t width, uint8_t bits = 4) {
    KvDeltaConfig c = control_cfg(width, bits);
    c.adaptive_predictor = true;
    return c;
}

struct Roundtrip {
    KvDeltaStats enc;
    KvDeltaStats dec;
    std::vector<uint8_t> wire;
    std::vector<float> dec_rows;
    double err = std::numeric_limits<double>::infinity();
};

Roundtrip roundtrip(const std::vector<float> & rows, size_t width, const KvDeltaConfig & cfg) {
    Roundtrip rt;
    if (width == 0 || rows.empty() || rows.size() % width != 0) return rt;
    const size_t count = rows.size() / width;
    KvDeltaStatus s = kv_delta_encode_sequence(rows.data(), count, width, cfg, rt.wire, &rt.enc);
    CHECK(s == KvDeltaStatus::Ok);
    if (s != KvDeltaStatus::Ok) return rt;
    size_t decoded_rows = 0;
    s = kv_delta_decode_sequence(rt.wire.data(), rt.wire.size(), rt.dec_rows, decoded_rows, &rt.dec);
    CHECK(s == KvDeltaStatus::Ok);
    CHECK(decoded_rows == count);
    CHECK(rt.dec_rows.size() == rows.size());
    if (s == KvDeltaStatus::Ok && rt.dec_rows.size() == rows.size()) {
        rt.err = rel_fro(rows, rt.dec_rows);
    }
    return rt;
}

uint32_t non_none_predictors(const KvDeltaStats & st) {
    return st.predictor_counts[1] + st.predictor_counts[2] + st.predictor_counts[3];
}

// -----------------------------------------------------------------------------

void test_smooth_prediction_beats_control() {
    const size_t width = 64;
    const size_t rows = 64;
    const std::vector<float> data = make_smooth(rows, width);
    const Roundtrip pred = roundtrip(data, width, predictive_cfg(static_cast<uint32_t>(width)));
    const Roundtrip ctrl = roundtrip(data, width, control_cfg(static_cast<uint32_t>(width)));
    std::printf("  smooth: predictive err=%.6f control err=%.6f\n", pred.err, ctrl.err);
    CHECK(pred.err < ctrl.err);
    CHECK(pred.err < ctrl.err * 0.9);
    CHECK(pred.enc.delta_frames > 0);
    CHECK(non_none_predictors(pred.enc) > 0);
}

void test_abrupt_honest_negative() {
    const size_t width = 64;
    const size_t rows = 64;
    const std::vector<float> data = make_abrupt(rows, width);
    const Roundtrip pred = roundtrip(data, width, predictive_cfg(static_cast<uint32_t>(width)));
    const Roundtrip ctrl = roundtrip(data, width, control_cfg(static_cast<uint32_t>(width)));
    std::printf("  abrupt: predictive err=%.6f control err=%.6f (honest negative)\n",
                pred.err, ctrl.err);
    // No material gain on i.i.d. rows. The predictor id is transmitted, so a
    // small selection-bias win is possible; it must not look like a real win.
    CHECK(pred.err > ctrl.err * 0.75);
    CHECK(pred.err < ctrl.err * 1.5);
}

void test_keyframe_recovery() {
    const size_t width = 64;
    const size_t rows = 48;
    const std::vector<float> data = make_jump(rows, width);
    KvDeltaConfig cfg = predictive_cfg(static_cast<uint32_t>(width), 8);
    cfg.keyframe_interval = 0;
    cfg.keyframe_breach_ratio = 2.0;
    cfg.breach_min_rows = 3;
    cfg.adaptive_bits = true;
    cfg.min_bits = 4;
    cfg.target_rel_error = 0.01;
    const Roundtrip rt = roundtrip(data, width, cfg);
    std::printf("  keyframe: keyframes=%u resets=%u err=%.6f\n",
                rt.enc.keyframes, rt.enc.resets, rt.err);
    CHECK(rt.enc.keyframes >= 2);
    CHECK(rt.enc.resets >= 2);
    // The rows after the jump must recover quickly (the keyframe re-anchors).
    const size_t half = rows / 2;
    const std::vector<float> tail_ref(data.begin() + static_cast<long>(half * width), data.end());
    const std::vector<float> tail_got(rt.dec_rows.begin() + static_cast<long>(half * width),
                                     rt.dec_rows.end());
    const double tail_err = rel_fro(tail_ref, tail_got);
    std::printf("  keyframe: post-jump tail err=%.6f\n", tail_err);
    CHECK(tail_err < 0.25);
}

void test_adaptive_bits_and_predictor() {
    const size_t width = 64;
    const size_t rows = 64;
    const std::vector<float> data = make_ramp(rows, width);
    KvDeltaConfig cfg = predictive_cfg(static_cast<uint32_t>(width), 4);
    cfg.adaptive_bits = true;
    cfg.min_bits = 2;
    cfg.max_bits = 8;
    cfg.target_rel_error = 0.005;
    const Roundtrip rt = roundtrip(data, width, cfg);
    std::printf("  adaptive: bits=[%u,%u] avg=%.2f non-none pred=%u err=%.6f\n",
                rt.enc.bits_min, rt.enc.bits_max,
                rt.enc.rows == 0 ? 0.0 : static_cast<double>(rt.enc.bits_sum) / rt.enc.rows,
                non_none_predictors(rt.enc), rt.err);
    CHECK(rt.enc.delta_frames > 0);
    CHECK(non_none_predictors(rt.enc) > 0);
    CHECK(rt.enc.bits_min >= cfg.min_bits);
    CHECK(rt.enc.bits_max <= cfg.max_bits);
    CHECK(rt.enc.bits_min < rt.enc.bits_max);
}

void test_low_rank_residual() {
    const size_t width = 32;
    const size_t rows = 32;
    const size_t head_dim = 8;
    const std::vector<float> data = make_low_rank(rows, width, head_dim);
    KvDeltaConfig cfg = control_cfg(static_cast<uint32_t>(width), 8);
    cfg.head_dim = static_cast<uint16_t>(head_dim);
    cfg.allow_low_rank = true;
    cfg.low_rank = 2;
    cfg.min_bits = 8;
    cfg.max_bits = 8;
    const Roundtrip lr = roundtrip(data, width, cfg);
    KvDeltaConfig plain = cfg;
    plain.allow_low_rank = false;
    plain.low_rank = 0;
    const Roundtrip base = roundtrip(data, width, plain);
    std::printf("  low-rank: frames=%u err=%.6f vs plain err=%.6f\n",
                lr.enc.lowrank_frames, lr.err, base.err);
    CHECK(lr.enc.lowrank_frames > 0);
    CHECK(lr.err <= base.err + 1e-9);
}

void test_exact_raw_fallback() {
    const size_t width = 32;
    const size_t rows = 16;
    const std::vector<float> data = make_smooth(rows, width);
    KvDeltaConfig cfg = predictive_cfg(static_cast<uint32_t>(width), 2);
    cfg.min_bits = 2;
    cfg.max_bits = 2;
    cfg.adaptive_bits = false;
    cfg.max_frame_rel_error = 0.0;
    cfg.lossless_fallback = true;
    cfg.integer_exact = false;
    const Roundtrip rt = roundtrip(data, width, cfg);
    std::printf("  exact raw: raw_frames=%u exact_frames=%u err=%.6f\n",
                rt.enc.raw_frames, rt.enc.exact_frames, rt.err);
    CHECK(rt.enc.raw_frames > 0);
    CHECK(rt.dec_rows.size() == data.size());
    CHECK(std::memcmp(data.data(), rt.dec_rows.data(), data.size() * sizeof(float)) == 0);
}

void test_integer_exact() {
    const size_t width = 32;
    const size_t rows = 16;
    const std::vector<float> data = make_integral(rows, width);
    KvDeltaConfig cfg = predictive_cfg(static_cast<uint32_t>(width), 4);
    cfg.max_frame_rel_error = 0.0;
    cfg.lossless_fallback = true;
    cfg.integer_exact = true;
    const Roundtrip rt = roundtrip(data, width, cfg);
    std::printf("  integer exact: exact_frames=%u raw_frames=%u\n",
                rt.enc.exact_frames, rt.enc.raw_frames);
    CHECK(rt.enc.exact_frames > 0);
    CHECK(rt.dec_rows.size() == data.size());
    CHECK(std::memcmp(data.data(), rt.dec_rows.data(), data.size() * sizeof(float)) == 0);
}

void test_tamper_truncation_determinism() {
    const size_t width = 32;
    const size_t rows = 24;
    const std::vector<float> data = make_smooth(rows, width);
    const Roundtrip rt = roundtrip(data, width, predictive_cfg(static_cast<uint32_t>(width)));
    CHECK(!rt.wire.empty());

    // Determinism: identical input -> bit-identical wire.
    std::vector<uint8_t> again;
    CHECK(kv_delta_encode_sequence(data.data(), rows, width,
                                   predictive_cfg(static_cast<uint32_t>(width)),
                                   again) == KvDeltaStatus::Ok);
    CHECK(again == rt.wire);

    // Truncation.
    std::vector<float> out;
    size_t n = 0;
    std::vector<uint8_t> cut(rt.wire.begin(), rt.wire.end() - 5);
    KvDeltaStatus s = kv_delta_decode_sequence(cut.data(), cut.size(), out, n);
    CHECK(s == KvDeltaStatus::TruncatedWire);
    CHECK(std::strncmp(kv_delta_status_reason(s), "RED:", 4) == 0);

    // Header tamper: magic and version are checked before the digest.
    std::vector<uint8_t> bad = rt.wire;
    bad[0] ^= 0x01;
    s = kv_delta_decode_sequence(bad.data(), bad.size(), out, n);
    CHECK(s == KvDeltaStatus::BadMagic);

    bad = rt.wire;
    bad[4] = 0x7f;
    s = kv_delta_decode_sequence(bad.data(), bad.size(), out, n);
    CHECK(s == KvDeltaStatus::UnsupportedVersion);

    // Payload tamper: the SHA-256 trailer catches it.
    bad = rt.wire;
    bad[kKvDeltaHeaderBytes + kKvDeltaFrameHeaderBytes + 1] ^= 0xff;
    s = kv_delta_decode_sequence(bad.data(), bad.size(), out, n);
    CHECK(s == KvDeltaStatus::DigestMismatch);
    CHECK(std::strncmp(kv_delta_status_reason(s), "RED:", 4) == 0);

    // Re-seal the tampered payload so the per-frame FNV checksum is the gate.
    std::vector<uint8_t> resealed = bad;
    uint8_t digest[32] = {};
    kv_delta_sha256(resealed.data(), resealed.size() - kKvDeltaTrailerBytes, digest);
    std::memcpy(resealed.data() + resealed.size() - kKvDeltaTrailerBytes, digest, 32);
    s = kv_delta_decode_sequence(resealed.data(), resealed.size(), out, n);
    CHECK(s == KvDeltaStatus::ChecksumMismatch);

    // Trailer tamper.
    bad = rt.wire;
    bad[bad.size() - 1] ^= 0x01;
    s = kv_delta_decode_sequence(bad.data(), bad.size(), out, n);
    CHECK(s == KvDeltaStatus::DigestMismatch);
}

void test_streaming_equivalence() {
    const size_t width = 32;
    const size_t rows = 20;
    const std::vector<float> data = make_smooth(rows, width);
    const KvDeltaConfig cfg = predictive_cfg(static_cast<uint32_t>(width));

    std::vector<uint8_t> batch_wire;
    KvDeltaStats batch_stats;
    CHECK(kv_delta_encode_sequence(data.data(), rows, width, cfg, batch_wire,
                                   &batch_stats) == KvDeltaStatus::Ok);
    std::vector<float> batch_rows;
    size_t batch_count = 0;
    CHECK(kv_delta_decode_sequence(batch_wire.data(), batch_wire.size(), batch_rows,
                                   batch_count) == KvDeltaStatus::Ok);
    CHECK(batch_count == rows);

    KvDeltaEncoder enc(cfg);
    for (size_t t = 0; t < rows; ++t) {
        CHECK(enc.push_row(data.data() + t * width, width) == KvDeltaStatus::Ok);
    }
    std::vector<uint8_t> stream_wire;
    KvDeltaStats stream_stats;
    CHECK(enc.finish(stream_wire, &stream_stats) == KvDeltaStatus::Ok);
    CHECK(stream_wire == batch_wire);
    CHECK(stream_stats.rows == batch_stats.rows);
    CHECK(enc.push_row(data.data(), width) == KvDeltaStatus::StreamClosed);

    KvDeltaDecoder dec;
    CHECK(dec.open(batch_wire.data(), batch_wire.size()) == KvDeltaStatus::Ok);
    std::vector<float> got;
    std::vector<float> row;
    KvDeltaStatus s = KvDeltaStatus::Ok;
    while ((s = dec.next_row(row)) == KvDeltaStatus::Ok) {
        got.insert(got.end(), row.begin(), row.end());
    }
    CHECK(s == KvDeltaStatus::NoMoreRows);
    CHECK(got == batch_rows);
    KvDeltaStats dec_stats;
    CHECK(dec.stats(dec_stats) == KvDeltaStatus::Ok);
    CHECK(dec_stats.rows == rows);
    CHECK(std::isnan(dec_stats.rel_frobenius_error));
    CHECK(dec.exhausted());
}

void test_accounting_and_receipt() {
    const size_t width = 32;
    const size_t rows = 24;
    const std::vector<float> data = make_smooth(rows, width);
    const Roundtrip rt = roundtrip(data, width, predictive_cfg(static_cast<uint32_t>(width)));

    // Independent error accounting.
    double se = 0.0, sr = 0.0, sa = 0.0, mx = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        const double d = static_cast<double>(data[i]) - static_cast<double>(rt.dec_rows[i]);
        se += d * d;
        sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
        sa += std::fabs(d);
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
    CHECK(std::fabs(rel - rt.enc.rel_frobenius_error) < 1e-12);
    CHECK(std::fabs(rt.enc.mae - sa / static_cast<double>(data.size())) < 1e-12);
    CHECK(std::fabs(rt.enc.max_abs_error - mx) < 1e-12);

    const uint64_t raw_bytes = static_cast<uint64_t>(rows) * width * sizeof(float);
    CHECK(rt.enc.raw_bytes == raw_bytes);
    CHECK(rt.enc.wire_bytes == rt.wire.size());
    CHECK(std::fabs(rt.enc.memory_ratio -
                    static_cast<double>(rt.wire.size()) / static_cast<double>(raw_bytes)) < 1e-12);

    const KvDeltaReceipt receipt = kv_delta_receipt(rt.wire, rt.enc);
    const std::string hex = kv_delta_digest_hex(receipt.digest);
    CHECK(hex.size() == 64);
    const std::string canon = kv_delta_receipt_canonical(receipt);
    CHECK(canon.find("kvdelta rows=") == 0);
    CHECK(canon.find("digest=") != std::string::npos);
    CHECK(canon == kv_delta_receipt_canonical(receipt));

    uint8_t expected[32] = {};
    kv_delta_sha256(rt.wire.data(), rt.wire.size(), expected);
    CHECK(std::memcmp(expected, receipt.digest, 32) == 0);

    // Decode-side stats have no reference row, so the error is typed absence.
    const KvDeltaReceipt dec_receipt = kv_delta_receipt(rt.wire, rt.dec);
    CHECK(kv_delta_receipt_canonical(dec_receipt).find("NODATA:no-reference") != std::string::npos);
}

void test_sha256_known_vector() {
    uint8_t digest[32] = {};
    const char abc[] = "abc";
    kv_delta_sha256(reinterpret_cast<const uint8_t *>(abc), 3, digest);
    CHECK(kv_delta_digest_hex(digest) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    kv_delta_sha256(nullptr, 0, digest);
    CHECK(kv_delta_digest_hex(digest) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

void test_guards_and_typed_reasons() {
    const size_t width = 32;
    const size_t rows = 8;
    const std::vector<float> data = make_smooth(rows, width);
    std::vector<uint8_t> wire;
    KvDeltaConfig cfg = predictive_cfg(static_cast<uint32_t>(width));
    CHECK(kv_delta_config_valid(cfg));

    // Invalid config: rotation with a non power-of-two block size.
    KvDeltaConfig bad_cfg = cfg;
    bad_cfg.block_size = 24;
    CHECK(!kv_delta_config_valid(bad_cfg));
    CHECK(kv_delta_encode_sequence(data.data(), rows, width, bad_cfg, wire) ==
          KvDeltaStatus::InvalidConfig);

    // Invalid low-rank config.
    bad_cfg = cfg;
    bad_cfg.head_dim = 0;
    bad_cfg.allow_low_rank = true;
    bad_cfg.low_rank = 2;
    CHECK(!kv_delta_config_valid(bad_cfg));

    // Shape mismatch.
    CHECK(kv_delta_encode_sequence(data.data(), rows, width - 1, cfg, wire) ==
          KvDeltaStatus::ShapeMismatch);

    // Non-finite input.
    std::vector<float> bad = data;
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_delta_encode_sequence(bad.data(), rows, width, cfg, wire) ==
          KvDeltaStatus::NonFiniteInput);

    // Empty input.
    CHECK(kv_delta_encode_sequence(data.data(), 0, width, cfg, wire) ==
          KvDeltaStatus::EmptyInput);

    // Null row in the streaming encoder.
    KvDeltaEncoder enc(cfg);
    CHECK(enc.push_row(nullptr, width) == KvDeltaStatus::InvalidArgument);

    // Null wire in the decoder.
    KvDeltaDecoder dec;
    CHECK(dec.open(nullptr, 0) == KvDeltaStatus::InvalidArgument);

    // Typed absence rendering.
    CHECK(std::string(kv_delta_status_reason(KvDeltaStatus::Ok)) == "OK");
    CHECK(std::string(kv_delta_status_reason(KvDeltaStatus::NonFiniteInput)) ==
          "NODATA:non-finite-input");
    CHECK(std::string(kv_delta_status_reason(KvDeltaStatus::DigestMismatch)) ==
          "RED:digest-mismatch");
    CHECK(std::string(kv_delta_predictor_name(KvDeltaPredictor::LinearExtrapolation)) == "linear");
}

} // namespace

int main() {
    test_smooth_prediction_beats_control();
    test_abrupt_honest_negative();
    test_keyframe_recovery();
    test_adaptive_bits_and_predictor();
    test_low_rank_residual();
    test_exact_raw_fallback();
    test_integer_exact();
    test_tamper_truncation_determinism();
    test_streaming_equivalence();
    test_accounting_and_receipt();
    test_sha256_known_vector();
    test_guards_and_typed_reasons();

    std::printf("kv_delta_codec: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
