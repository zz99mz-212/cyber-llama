// Clean-room tests for kv_rot_entropy_codec. Synthetic fixtures are proof
// obligations, not claims about live model quality. The optional captured KV
// check reads /tmp/opencode/r214/capture/kv_extract.bin read-only if present.

#include "cyber_llama/kv_rot_entropy_codec.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace cyber_llama::kvrotent;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, msg) do { ++g_checks; if (!(cond)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); ++g_failures; \
} } while (0)

double rel_frob(const std::vector<float> & ref, const std::vector<float> & rec) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = rec[i];
        const double d = a - b;
        se += d * d; sr += a * a;
    }
    return sr > 0.0 ? std::sqrt(se / sr) : (se > 0.0 ? 1.0 : 0.0);
}

std::vector<float> gaussian(size_t n, uint64_t seed, float sigma = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, sigma);
    std::vector<float> v(n);
    for (float & x : v) x = nd(rng);
    return v;
}

void reseal(std::vector<uint8_t> & wire) {
    if (wire.size() < 64) return;
    const size_t payload_bytes = wire.size() - 64;
    uint8_t * h = wire.data();
    h[20] = static_cast<uint8_t>(payload_bytes & 0xffu);
    h[21] = static_cast<uint8_t>((payload_bytes >> 8) & 0xffu);
    h[22] = static_cast<uint8_t>((payload_bytes >> 16) & 0xffu);
    h[23] = static_cast<uint8_t>((payload_bytes >> 24) & 0xffu);
    uint64_t fh = kv_rot_fnv1a64(wire.data(), 24);
    // Continue FNV over payload (same chain).
    for (size_t i = 0; i < payload_bytes; ++i) {
        const uint8_t b = wire[32 + i];
        fh ^= static_cast<uint64_t>(b);
        fh *= 1099511628211ULL;
    }
    for (int i = 0; i < 8; ++i) h[24 + i] = static_cast<uint8_t>((fh >> (8 * i)) & 0xffu);
    uint8_t dig[32];
    kv_rot_sha256(wire.data(), 32 + payload_bytes, dig);
    std::memcpy(wire.data() + 32 + payload_bytes, dig, 32);
}

void test_status_and_validation() {
    CHECK(std::string(kv_rot_status_reason(KvRotStatus::Ok)) == "OK", "status OK");
    CHECK(std::string(kv_rot_status_reason(KvRotStatus::InvalidConfig)).rfind("NODATA:", 0) == 0,
          "invalid config is NODATA");
    CHECK(std::string(kv_rot_status_reason(KvRotStatus::ChecksumMismatch)).rfind("RED:", 0) == 0,
          "checksum mismatch is RED");
    CHECK(std::string(kv_rot_status_reason(KvRotStatus::DigestMismatch)).rfind("RED:", 0) == 0,
          "digest mismatch is RED");

    KvRotConfig cfg;
    std::string why;
    CHECK(kv_rot_config_valid(cfg, &why), "default config valid");
    { KvRotConfig c = cfg; c.bits = 1; CHECK(!kv_rot_config_valid(c, &why), "bits 1 invalid"); }
    { KvRotConfig c = cfg; c.bits = 9; CHECK(!kv_rot_config_valid(c, &why), "bits 9 invalid"); }
    { KvRotConfig c = cfg; c.rotate = true; c.block_size = 24; CHECK(!kv_rot_config_valid(c, &why), "rotate non-pow2 invalid"); }
    { KvRotConfig c = cfg; c.scale_format = KvRotScaleFormat::RowLog8; c.quant_mode = KvRotQuantMode::Asymmetric;
      CHECK(!kv_rot_config_valid(c, &why), "rowlog8 asym invalid"); }
    { KvRotConfig c = cfg; c.min_bits = 5; c.max_bits = 3;
      CHECK(!kv_rot_config_valid(c, &why), "adaptive bits ordering invalid"); }
    { KvRotConfig c = cfg; c.outlier_energy_threshold = 1.5;
      CHECK(!kv_rot_config_valid(c, &why), "outlier threshold invalid"); }

    std::vector<float> data(64, 1.0f);
    std::vector<uint8_t> wire;
    KvRotStats st;
    CHECK(kv_rot_encode(nullptr, 1, 64, cfg, wire, &st) == KvRotStatus::InvalidArgument, "null data invalid");
    CHECK(kv_rot_encode(data.data(), 0, 64, cfg, wire, &st) == KvRotStatus::EmptyInput, "empty rows");
    CHECK(kv_rot_encode(data.data(), 1, 0, cfg, wire, &st) == KvRotStatus::EmptyInput, "empty width");
    data[3] = std::numeric_limits<float>::infinity();
    CHECK(kv_rot_encode(data.data(), 1, 64, cfg, wire, &st) == KvRotStatus::NonFiniteInput, "nonfinite input");
    data[3] = 1.0f;
    { KvRotConfig c = cfg; c.max_elements = 8;
      CHECK(kv_rot_encode(data.data(), 1, 64, c, wire, &st) == KvRotStatus::EncodeLimit, "encode limit"); }
    { KvRotConfig c = cfg; c.allow_raw_fallback = false; c.bits = 8; c.rotate = false;
      std::vector<float> huge(32, 1.0e38f);
      CHECK(kv_rot_encode(huge.data(), 1, 32, c, wire, &st) == KvRotStatus::ScaleOverflow, "scale overflow typed"); }
}

void test_fixed_modes_and_receipt() {
    const uint32_t rows = 4, width = 512;
    std::vector<float> data = gaussian(size_t(rows) * width, 0x1234u);
    for (size_t i = 0; i < data.size(); i += 97) data[i] *= 9.0f; // sparse magnitude spikes

    struct Case { uint8_t bits; bool expect_log8; double max_rel; double min_ratio; };
    const Case cases[] = {{8, true, 0.015, 3.2}, {6, true, 0.04, 4.5}, {4, true, 0.15, 6.0}};
    for (const Case & c : cases) {
        KvRotConfig cfg;
        cfg.block_size = 32;
        cfg.bits = c.bits;
        cfg.quant_mode = KvRotQuantMode::Symmetric;
        cfg.scale_format = KvRotScaleFormat::Auto;
        std::vector<uint8_t> wire, wire2;
        KvRotStats st, st2;
        const KvRotStatus es = kv_rot_encode(data.data(), rows, width, cfg, wire, &st);
        CHECK(es == KvRotStatus::Ok, "fixed encode ok");
        CHECK(kv_rot_encode(data.data(), rows, width, cfg, wire2, &st2) == KvRotStatus::Ok, "second encode ok");
        CHECK(wire == wire2, "fixed wire deterministic");
        CHECK(wire.size() == st.wire_bytes, "wire size matches stats");
        CHECK(st.row_log8_scales == c.expect_log8, "auto scale format rowlog8 for symmetric");
        CHECK(st.rows == rows && st.width == width && st.elements == size_t(rows) * width, "stats shape");
        CHECK(st.payload_bytes + 64 == st.wire_bytes, "payload + header/trailer");
        CHECK(st.scale_bytes + st.code_bytes <= st.wire_bytes, "section accounting bound");
        CHECK(st.compression_ratio > c.min_ratio, "compression ratio");
        std::vector<float> rec; uint32_t orows = 0, ow = 0; KvRotStats dst;
        CHECK(kv_rot_decode(wire.data(), wire.size(), rec, &orows, &ow, &dst) == KvRotStatus::Ok, "fixed decode ok");
        CHECK(orows == rows && ow == width && rec.size() == data.size(), "decode shape");
        double rel = rel_frob(data, rec);
        CHECK(rel < c.max_rel, "decode relative error bound");
        CHECK(std::fabs(rel - st.rel_frobenius_error) < 1e-6, "encode stats error matches decode");
        int hist = 0;
        for (int b = 0; b < 9; ++b) {
            hist += st.bits_histogram[b];
            CHECK(st.bits_histogram[b] == dst.bits_histogram[b], "decode bit histogram matches");
        }
        CHECK(hist == int(st.total_blocks), "bit histogram counts blocks");
        for (int b = 0; b < 9; ++b) CHECK(dst.scale_bytes == st.scale_bytes, "scale bytes decode stats");

        KvRotReceipt rr = kv_rot_receipt(wire, st);
        CHECK(rr.wire_bytes == st.wire_bytes && rr.rows == rows && rr.width == width, "receipt fields");
        CHECK(rr.wire_sha256 == kv_rot_sha256_hex(wire.data(), wire.size()), "receipt wire sha");
        CHECK(rr.receipt_sha256 == kv_rot_sha256_hex(rr.canonical.data(), rr.canonical.size()),
              "receipt canonical hash");
        CHECK(rr.canonical.find(rr.wire_sha256) != std::string::npos, "receipt canonical binds wire sha");
    }
}

void test_fp16_scale_and_asymmetric() {
    const uint32_t rows = 2, width = 256;
    std::vector<float> data = gaussian(size_t(rows) * width, 0x55u, 1.5f);
    for (float & x : data) x += 4.0f; // positive offset favours asymmetric
    KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.bits = 6;
    cfg.quant_mode = KvRotQuantMode::Asymmetric;
    cfg.scale_format = KvRotScaleFormat::Auto; // asymmetric must use fp16
    std::vector<uint8_t> wire;
    KvRotStats st;
    CHECK(kv_rot_encode(data.data(), rows, width, cfg, wire, &st) == KvRotStatus::Ok, "asym encode ok");
    CHECK(!st.row_log8_scales, "asym uses fp16");
    CHECK(st.asymmetric, "stats asym flag");
    std::vector<float> rec;
    CHECK(kv_rot_decode(wire.data(), wire.size(), rec) == KvRotStatus::Ok, "asym decode ok");
    CHECK(rec.size() == data.size(), "asym decode size");
    CHECK(rel_frob(data, rec) < 0.03, "asym relative error");
    CHECK(st.rel_frobenius_error < 0.03, "asym stats error");

    // Explicit fp16 symmetric also decodes and is deterministic.
    KvRotConfig c2 = cfg;
    c2.quant_mode = KvRotQuantMode::Symmetric;
    c2.scale_format = KvRotScaleFormat::Fp16;
    std::vector<uint8_t> w2, w3;
    KvRotStats s2;
    CHECK(kv_rot_encode(data.data(), rows, width, c2, w2, &s2) == KvRotStatus::Ok, "fp16 encode ok");
    CHECK(!s2.row_log8_scales, "explicit fp16");
    CHECK(kv_rot_encode(data.data(), rows, width, c2, w3, &s2) == KvRotStatus::Ok && w2 == w3, "fp16 deterministic");
    CHECK(kv_rot_decode(w2.data(), w2.size(), rec) == KvRotStatus::Ok, "fp16 decode ok");

    // All-zero row: zero scales, canonical zero reconstruction.
    std::vector<float> zeros(128, 0.0f);
    CHECK(kv_rot_encode(zeros.data(), 1, 128, cfg, wire, &st) == KvRotStatus::Ok, "zero row encode");
    CHECK(kv_rot_decode(wire.data(), wire.size(), rec) == KvRotStatus::Ok, "zero row decode");
    double maxabs = 0.0;
    for (float v : rec) maxabs = std::max(maxabs, std::fabs(double(v)));
    CHECK(maxabs == 0.0, "zero row exact zero reconstruction");
}

void test_rotate_and_block_variants() {
    const uint32_t rows = 1, width = 384; // ragged final block for bs=64/32
    std::vector<float> data = gaussian(width, 0x77u);
    for (uint32_t bs : {16u, 32u, 64u}) {
        for (bool rot : {true, false}) {
            KvRotConfig cfg;
            cfg.block_size = bs;
            cfg.bits = 8;
            cfg.rotate = rot;
            cfg.quant_mode = KvRotQuantMode::Symmetric;
            cfg.scale_format = KvRotScaleFormat::Auto;
            cfg.allow_outlier_split = false;
            cfg.allow_entropy = false;
            std::vector<uint8_t> wire;
            KvRotStats st;
            CHECK(kv_rot_encode(data.data(), rows, width, cfg, wire, &st) == KvRotStatus::Ok, "variant encode");
            std::vector<float> rec; uint32_t orows = 0, ow = 0;
            CHECK(kv_rot_decode(wire.data(), wire.size(), rec, &orows, &ow) == KvRotStatus::Ok, "variant decode");
            CHECK(orows == rows && ow == width && rec.size() == width, "variant shape");
            CHECK(rel_frob(data, rec) < (rot ? 0.015 : 0.03), "variant quality");
        }
    }
    // Non power-of-two block allowed only when rotation is disabled.
    KvRotConfig cfg;
    cfg.block_size = 24;
    cfg.rotate = false;
    cfg.bits = 8;
    std::vector<uint8_t> wire;
    KvRotStats st;
    CHECK(kv_rot_encode(data.data(), rows, width, cfg, wire, &st) == KvRotStatus::Ok, "non-pow2 norot encode");
    std::vector<float> rec;
    CHECK(kv_rot_decode(wire.data(), wire.size(), rec) == KvRotStatus::Ok, "non-pow2 norot decode");
    CHECK(rec.size() == width, "non-pow2 norot size");
}

void test_adaptive_budget_and_raw_fallback() {
    const uint32_t rows = 2, width = 512;
    std::vector<float> data = gaussian(size_t(rows) * width, 0x99u);
    KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.bit_mode = KvRotBitMode::Adaptive;
    cfg.target_rel_error = 0.02;
    cfg.min_bits = 2;
    cfg.max_bits = 8;
    std::vector<uint8_t> wire;
    KvRotStats st;
    CHECK(kv_rot_encode(data.data(), rows, width, cfg, wire, &st) == KvRotStatus::Ok, "adaptive encode");
    CHECK(st.adaptive, "adaptive flag");
    CHECK(st.bits_used_min >= 2 && st.bits_used_max <= 8, "adaptive bit bounds");
    CHECK(st.rel_frobenius_error <= cfg.target_rel_error * 1.001, "adaptive budget satisfied");
    std::vector<float> rec;
    CHECK(kv_rot_decode(wire.data(), wire.size(), rec) == KvRotStatus::Ok, "adaptive decode");
    CHECK(rec.size() == data.size(), "adaptive decode size");
    CHECK(std::fabs(rel_frob(data, rec) - st.rel_frobenius_error) < 1e-6, "adaptive error stats match");

    // Restrict the ladder to [3,5]; still respects the budget and bounds.
    KvRotConfig c2 = cfg;
    c2.min_bits = 3;
    c2.max_bits = 5;
    c2.target_rel_error = 0.08;
    CHECK(kv_rot_encode(data.data(), rows, width, c2, wire, &st) == KvRotStatus::Ok, "adaptive ladder encode");
    CHECK(st.bits_used_min >= 3 && st.bits_used_max <= 5, "adaptive ladder bounds");
    CHECK(st.rel_frobenius_error <= 0.08 * 1.001, "adaptive ladder budget");

    // Unsatisfiable target with no raw fallback is typed NODATA.
    KvRotConfig c3 = cfg;
    c3.target_rel_error = 0.0;
    c3.allow_raw_fallback = false;
    CHECK(kv_rot_encode(data.data(), rows, width, c3, wire, &st) == KvRotStatus::ErrorBudgetUnsatisfiable,
          "adaptive unsatisfiable typed");

    // Exact raw fallback preserves all bits exactly.
    KvRotConfig c4 = cfg;
    c4.target_rel_error = 0.0;
    c4.allow_raw_fallback = true;
    CHECK(kv_rot_encode(data.data(), rows, width, c4, wire, &st) == KvRotStatus::Ok, "adaptive raw fallback encode");
    CHECK(st.lossless || st.raw_rows > 0, "raw fallback recorded");
    CHECK(kv_rot_decode(wire.data(), wire.size(), rec) == KvRotStatus::Ok, "raw fallback decode");
    CHECK(rec.size() == data.size() && std::memcmp(rec.data(), data.data(), data.size() * sizeof(float)) == 0,
          "raw fallback bit exact");

    // Forced lossless raw mode preserves exact float bits including -0 and subnormals.
    std::vector<float> exact = {0.0f, -0.0f, 1.0f, -3.5f, 1e-30f, -1e30f};
    KvRotConfig c5;
    c5.lossless_raw = true;
    CHECK(kv_rot_encode(exact.data(), 1, static_cast<uint32_t>(exact.size()), c5, wire, &st) == KvRotStatus::Ok,
          "lossless raw encode");
    CHECK(st.lossless, "lossless flag");
    CHECK(kv_rot_decode(wire.data(), wire.size(), rec) == KvRotStatus::Ok, "lossless raw decode");
    CHECK(rec.size() == exact.size() &&
          std::memcmp(rec.data(), exact.data(), exact.size() * sizeof(float)) == 0, "lossless bit exact");
}

void test_entropy_wins_only_when_smaller() {
    const uint32_t width = 512;
    // Dense random row: entropy must not beat fixed packing (header included).
    std::vector<float> dense = gaussian(width, 0xABC, 0.5f);
    KvRotConfig base;
    base.block_size = 32;
    base.bits = 8;
    base.rotate = false;
    base.allow_outlier_split = false;
    base.allow_entropy = false;
    base.scale_format = KvRotScaleFormat::Fp16;
    std::vector<uint8_t> w_off, w_on;
    KvRotStats s_off, s_on;
    CHECK(kv_rot_encode(dense.data(), 1, width, base, w_off, &s_off) == KvRotStatus::Ok, "dense no-entropy encode");
    KvRotConfig on = base;
    on.allow_entropy = true;
    CHECK(kv_rot_encode(dense.data(), 1, width, on, w_on, &s_on) == KvRotStatus::Ok, "dense entropy encode");
    CHECK(s_on.entropy_rows == 0, "entropy not selected for dense row");
    CHECK(w_on.size() == w_off.size(), "dense wire size unchanged when entropy loses");
    CHECK(w_on.size() >= 64 && std::memcmp(w_on.data() + 32, w_off.data() + 32, w_on.size() - 64) == 0,
          "dense payload unchanged when entropy loses");

    // Constant row => RLE wins by a large margin and reconstruction is exact.
    std::vector<float> constant(width, 3.25f);
    KvRotConfig cr = base;
    cr.rotate = true;
    cr.allow_entropy = false;
    CHECK(kv_rot_encode(constant.data(), 1, width, cr, w_off, &s_off) == KvRotStatus::Ok, "constant fixed encode");
    cr.allow_entropy = true;
    CHECK(kv_rot_encode(constant.data(), 1, width, cr, w_on, &s_on) == KvRotStatus::Ok, "constant entropy encode");
    CHECK(s_on.entropy_rows == 1, "constant selects entropy");
    CHECK(s_on.rle_rows == 1, "constant selects RLE");
    CHECK(w_on.size() < w_off.size(), "constant entropy wire smaller incl header");
    std::vector<float> rec;
    CHECK(kv_rot_decode(w_on.data(), w_on.size(), rec) == KvRotStatus::Ok, "constant entropy decode");
    CHECK(rec.size() == width && rel_frob(constant, rec) < 0.005, "constant entropy quality");
    std::vector<float> rec_off;
    CHECK(kv_rot_decode(w_off.data(), w_off.size(), rec_off) == KvRotStatus::Ok, "constant fixed decode");
    CHECK(rec == rec_off, "constant entropy reconstruction equals fixed packing");

    // Alternating two-symbol row => canonical Huffman beats RLE and fixed.
    std::vector<float> alt(width);
    for (uint32_t i = 0; i < width; ++i) alt[i] = (i & 1u) ? 0.125f : 0.0f;
    KvRotConfig ch = base;
    ch.allow_entropy = false;
    CHECK(kv_rot_encode(alt.data(), 1, width, ch, w_off, &s_off) == KvRotStatus::Ok, "alt fixed encode");
    ch.allow_entropy = true;
    CHECK(kv_rot_encode(alt.data(), 1, width, ch, w_on, &s_on) == KvRotStatus::Ok, "alt entropy encode");
    CHECK(s_on.entropy_rows == 1 && s_on.huffman_rows == 1, "alt selects canonical Huffman");
    CHECK(w_on.size() < w_off.size(), "alt entropy wire smaller incl header");
    CHECK(kv_rot_decode(w_on.data(), w_on.size(), rec) == KvRotStatus::Ok, "alt entropy decode");
    CHECK(rec.size() == width, "alt entropy size");
    CHECK(rel_frob(alt, rec) < 0.01, "alt entropy quality");
}

void test_outlier_split_energy_skew() {
    const uint32_t width = 128;
    std::vector<float> constant(width, 2.5f);
    KvRotConfig off;
    off.block_size = 32;
    off.bits = 4;
    off.rotate = true;
    off.quant_mode = KvRotQuantMode::Symmetric;
    off.scale_format = KvRotScaleFormat::RowLog8;
    off.allow_outlier_split = false;
    off.allow_entropy = false;
    KvRotConfig on = off;
    on.allow_outlier_split = true;
    std::vector<uint8_t> w_off, w_on;
    KvRotStats s_off, s_on;
    CHECK(kv_rot_encode(constant.data(), 1, width, off, w_off, &s_off) == KvRotStatus::Ok, "outlier off encode");
    CHECK(kv_rot_encode(constant.data(), 1, width, on, w_on, &s_on) == KvRotStatus::Ok, "outlier on encode");
    CHECK(s_off.outlier_blocks == 0, "outlier disabled has none");
    CHECK(s_on.outlier_blocks > 0 && s_on.outlier_used, "energy skew selects outlier split");
    CHECK(s_on.rel_frobenius_error < s_off.rel_frobenius_error, "outlier split lowers error on skewed block");
    std::vector<float> rec;
    CHECK(kv_rot_decode(w_on.data(), w_on.size(), rec) == KvRotStatus::Ok, "outlier decode ok");
    CHECK(rec.size() == width && rel_frob(constant, rec) < 1e-5, "outlier skew exact reconstruction");

    // Gaussian rotated blocks are not skewed enough for the default threshold.
    std::vector<float> dense = gaussian(size_t(width) * 4, 0xDEF);
    KvRotConfig c = off;
    c.allow_outlier_split = true;
    c.allow_entropy = false;
    CHECK(kv_rot_encode(dense.data(), 4, width, c, w_on, &s_on) == KvRotStatus::Ok, "gaussian outlier encode");
    CHECK(s_on.outlier_blocks == 0, "gaussian blocks not split at 0.5 threshold");

    // Threshold=0 forces split even on lesser skew, still only when skew exists.
    KvRotConfig low = c;
    low.outlier_energy_threshold = 0.2;
    low.outlier_min_error_gain = 0.05;
    CHECK(kv_rot_encode(dense.data(), 4, width, low, w_on, &s_on) == KvRotStatus::Ok, "low threshold encode");
    CHECK(kv_rot_decode(w_on.data(), w_on.size(), rec) == KvRotStatus::Ok, "low threshold decode ok");

    // Asymmetric outlier path uses fp16 scales.
    KvRotConfig asym = off;
    asym.quant_mode = KvRotQuantMode::Asymmetric;
    asym.scale_format = KvRotScaleFormat::Fp16;
    asym.allow_outlier_split = true;
    CHECK(kv_rot_encode(constant.data(), 1, width, asym, w_on, &s_on) == KvRotStatus::Ok, "asym outlier encode");
    CHECK(s_on.outlier_blocks > 0, "asym outlier selected on constant block");
    CHECK(kv_rot_decode(w_on.data(), w_on.size(), rec) == KvRotStatus::Ok, "asym outlier decode");
}

void test_tamper_and_guards() {
    const uint32_t width = 512;
    std::vector<float> data = gaussian(width, 0x246u);
    KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.bits = 4;
    cfg.rotate = true;
    cfg.scale_format = KvRotScaleFormat::Auto;
    std::vector<uint8_t> wire;
    KvRotStats st;
    CHECK(kv_rot_encode(data.data(), 1, width, cfg, wire, &st) == KvRotStatus::Ok, "tamper base encode");
    CHECK(wire.size() > 64, "wire large enough");
    std::vector<float> out(3, 7.0f);

    { std::vector<uint8_t> w = wire; w[5] = 9; // bad version
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::UnsupportedVersion, "bad version");
      CHECK(out.empty(), "out cleared on version error"); }
    { std::vector<uint8_t> w = wire; w[0] = 'X';
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::BadMagic, "bad magic"); }
    { std::vector<uint8_t> w = wire; w.resize(20);
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::TruncatedWire, "truncated header"); }
    { std::vector<uint8_t> w = wire; w.resize(w.size() - 7);
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::TruncatedWire, "truncated trailer"); }
    { std::vector<uint8_t> w = wire; w.push_back(0);
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::TrailingData, "trailing byte"); }
    { std::vector<uint8_t> w = wire; w[32 + 2] ^= 0x40; // payload tamper
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::ChecksumMismatch, "payload checksum mismatch"); }
    { std::vector<uint8_t> w = wire; w[w.size() - 1] ^= 0x01; // trailer tamper
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::DigestMismatch, "trailer digest mismatch"); }
    { std::vector<uint8_t> w = wire; w[32] = 0x80; // payload + reseal -> malformed row tag/noncanonical
      reseal(w);
      KvRotStatus s = kv_rot_decode(w.data(), w.size(), out);
      CHECK(s == KvRotStatus::MalformedPayload || s == KvRotStatus::NonCanonical ||
            s == KvRotStatus::MalformedHeader || s == KvRotStatus::DigestMismatch,
            "resealed payload field mutation rejected"); }
    { // Corrupt adaptive width map to code 7 (invalid) and reseal => NonCanonical.
      KvRotConfig ac;
      ac.block_size = 32;
      ac.bit_mode = KvRotBitMode::Adaptive;
      ac.target_rel_error = 0.05;
      std::vector<uint8_t> aw; KvRotStats as;
      CHECK(kv_rot_encode(data.data(), 1, width, ac, aw, &as) == KvRotStatus::Ok, "adaptive tamper base");
      CHECK(aw.size() > 64 && (aw[32] & 1u) == 0u, "adaptive row is quantized");
      std::vector<uint8_t> w = aw;
      w[33] = static_cast<uint8_t>((w[33] & 0xf8u) | 0x07u); // first 3-bit width = 7
      // Recompute payload checksum+sha; wire length/payload size unchanged.
      uint64_t fh = kv_rot_fnv1a64(w.data(), 24);
      for (size_t i = 32; i + 32 < w.size(); ++i) { fh ^= w[i]; fh *= 1099511628211ULL; }
      for (int i = 0; i < 8; ++i) w[24 + i] = static_cast<uint8_t>((fh >> (8 * i)) & 0xffu);
      uint8_t dig[32]; kv_rot_sha256(w.data(), w.size() - 32, dig);
      std::memcpy(w.data() + w.size() - 32, dig, 32);
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::NonCanonical, "invalid width code noncanonical"); }
    { // Header shape invalid (total_blocks mismatch) is MalformedHeader.
      std::vector<uint8_t> w = wire;
      w[16] ^= 0x01;
      CHECK(kv_rot_decode(w.data(), w.size(), out) == KvRotStatus::MalformedHeader, "header shape mismatch"); }
    { KvRotLimits lim; lim.max_rows = 0;
      CHECK(kv_rot_decode(wire.data(), wire.size(), out, nullptr, nullptr, nullptr, lim) == KvRotStatus::InvalidArgument,
            "invalid limits"); }
    { KvRotLimits lim; lim.max_wire_bytes = 64;
      CHECK(kv_rot_decode(wire.data(), wire.size(), out, nullptr, nullptr, nullptr, lim) == KvRotStatus::DecodeLimit,
            "decode wire limit"); }
    { KvRotLimits lim; lim.max_elements = 4;
      CHECK(kv_rot_decode(wire.data(), wire.size(), out, nullptr, nullptr, nullptr, lim) == KvRotStatus::DecodeLimit,
            "decode element limit"); }

    { // Deterministic single-bit tamper fuzz: every flip must fail closed.
      std::mt19937 rng(0x523235u);
      for (int i = 0; i < 96; ++i) {
          std::vector<uint8_t> w = wire;
          const size_t idx = static_cast<size_t>(rng() % w.size());
          const uint8_t bit = static_cast<uint8_t>(1u << (rng() % 8u));
          w[idx] ^= bit;
          out.assign(3, 7.0f);
          const KvRotStatus s = kv_rot_decode(w.data(), w.size(), out);
          CHECK(s != KvRotStatus::Ok, "single-bit tamper rejected");
          CHECK(out.empty(), "single-bit tamper clears output");
      }
    }

    // FNV/SHA primitives sanity: known SHA-256("abc").
    const uint8_t abc[3] = {'a', 'b', 'c'};
    CHECK(kv_rot_sha256_hex(abc, 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256 vector abc");
    CHECK(kv_rot_fnv1a64(abc, 3) == 0xe71fa2190541574bULL, "fnv1a64 vector abc");
}

bool read_capture(const std::string & path, std::vector<uint8_t> & raw) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    raw.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return !raw.empty();
}

uint32_t rd32(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

void test_capture_read_only() {
    const std::string path = "/tmp/opencode/r214/capture/kv_extract.bin";
    std::vector<uint8_t> raw;
    if (!read_capture(path, raw)) {
        std::printf("NODATA:capture-unavailable (read-only check skipped)\n");
        return;
    }
    CHECK(raw.size() >= 36 && std::memcmp(raw.data(), "KVEX0001", 8) == 0, "capture KVEX magic");
    const uint32_t n_slots = rd32(raw.data() + 12);
    const uint32_t n_head_kv = rd32(raw.data() + 20);
    const uint32_t head_dim = rd32(raw.data() + 24);
    CHECK(n_slots > 0 && n_head_kv > 0 && head_dim > 0, "capture header shape");
    const std::string sha = kv_rot_sha256_hex(raw.data(), raw.size());
    std::printf("capture_read_only sha256=%s bytes=%zu\n", sha.c_str(), raw.size());
    size_t off = 36;
    bool tested = false;
    for (uint32_t s = 0; s < n_slots && off + 12 <= raw.size(); ++s) {
        const uint32_t slot = rd32(raw.data() + off);
        const uint32_t rows = rd32(raw.data() + off + 4);
        const uint32_t cols = rd32(raw.data() + off + 8);
        off += 12;
        const size_t n = size_t(rows) * cols;
        if (off + n * 8 > raw.size()) break;
        std::vector<float> K(n), V(n);
        std::memcpy(K.data(), raw.data() + off, n * 4); off += n * 4;
        std::memcpy(V.data(), raw.data() + off, n * 4); off += n * 4;
        if (s > 0) continue; // read-only bounded check on first attention slot K and V
        for (int role = 0; role < 2; ++role) {
            const std::vector<float> & mat = role == 0 ? K : V;
            KvRotConfig c8; c8.block_size = 32; c8.bits = 8; c8.scale_format = KvRotScaleFormat::Auto;
            std::vector<uint8_t> w8; KvRotStats st8;
            CHECK(kv_rot_encode(mat.data(), rows, cols, c8, w8, &st8) == KvRotStatus::Ok, "capture 8b encode");
            std::vector<float> r8;
            CHECK(kv_rot_decode(w8.data(), w8.size(), r8) == KvRotStatus::Ok, "capture 8b decode");
            CHECK(r8.size() == mat.size(), "capture 8b shape");
            CHECK(rel_frob(mat, r8) < 0.012, "capture 8b quality");
            CHECK(st8.compression_ratio > 3.6, "capture 8b ratio beats naive int8 (3.556)");
            CHECK(st8.row_log8_scales, "capture 8b auto rowlog8");
            KvRotConfig c4; c4.block_size = 32; c4.bits = 4; c4.scale_format = KvRotScaleFormat::Auto;
            std::vector<uint8_t> w4; KvRotStats st4;
            CHECK(kv_rot_encode(mat.data(), rows, cols, c4, w4, &st4) == KvRotStatus::Ok, "capture 4b encode");
            std::vector<float> r4;
            CHECK(kv_rot_decode(w4.data(), w4.size(), r4) == KvRotStatus::Ok, "capture 4b decode");
            CHECK(r4.size() == mat.size(), "capture 4b shape");
            CHECK(rel_frob(mat, r4) < 0.11, "capture 4b quality");
            CHECK(st4.compression_ratio > 6.9, "capture 4b ratio beats kvql_4b (6.364)");
            CHECK(st4.rel_frobenius_error < 0.11, "capture 4b stats error");
            // Deterministic repeat.
            std::vector<uint8_t> w8b;
            CHECK(kv_rot_encode(mat.data(), rows, cols, c8, w8b) == KvRotStatus::Ok && w8b == w8,
                  "capture deterministic wire");
            (void)slot;
            tested = true;
        }
        break;
    }
    CHECK(tested, "capture slot0 K/V tested");
}

} // namespace

int main() {
    test_status_and_validation();
    test_fixed_modes_and_receipt();
    test_fp16_scale_and_asymmetric();
    test_rotate_and_block_variants();
    test_adaptive_budget_and_raw_fallback();
    test_entropy_wins_only_when_smaller();
    test_outlier_split_energy_skew();
    test_tamper_and_guards();
    test_capture_read_only();
    if (g_failures == 0) {
        std::printf("PASS kv_rot_entropy_codec checks=%d\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL kv_rot_entropy_codec failures=%d checks=%d\n", g_failures, g_checks);
    return 1;
}
