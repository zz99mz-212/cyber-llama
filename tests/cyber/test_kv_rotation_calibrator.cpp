// Standalone C++17 unit test for the per-layer KV rotation/scale calibrator.
// Zero external test framework dependencies.
//
// ALL fixtures are SYNTHETIC (deterministic xorshift). This exercises a
// classical CPU numerical-linear-algebra prototype; a green test is not a
// live-model quality claim and nothing here claims quantum advantage.

#include "cyber_llama/kv_rotation_calibrator.hpp"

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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvrot;

// -----------------------------------------------------------------------------
// Deterministic synthetic data
// -----------------------------------------------------------------------------

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double uniform(double lo, double hi) { return lo + (hi - lo) * unit(); }
    // Irwin-Hall(12) - 6: approximate standard normal, deterministic.
    double gaussian() {
        double s = 0.0;
        for (int i = 0; i < 12; ++i) s += unit();
        return s - 6.0;
    }
};

CalibrationBlock make_block(uint32_t layer, uint32_t head, uint32_t dim,
                            uint32_t rows, const std::vector<float> & values) {
    CalibrationBlock b;
    b.layer = layer;
    b.head = head;
    b.dim = dim;
    b.values = values;
    (void) rows;
    return b;
}

// Deterministic heavy-tailed fixture: dense uniform rows plus one large spike
// per row at a rotating column.
std::vector<CalibrationBlock> make_outlier_blocks(uint32_t dim, uint32_t rows,
                                                  uint32_t blocks) {
    Rng rng(0x0DDC0FFEE1234567ULL);
    std::vector<CalibrationBlock> out;
    for (uint32_t b = 0; b < blocks; ++b) {
        std::vector<float> v(static_cast<size_t>(rows) * dim);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t j = 0; j < dim; ++j) {
                v[static_cast<size_t>(r) * dim + j] =
                    static_cast<float>(rng.uniform(-1.0, 1.0));
            }
            const uint32_t spike = (r * 7 + b * 13) % dim;
            v[static_cast<size_t>(r) * dim + spike] += 50.0f;
        }
        out.push_back(make_block(b, 0, dim, rows, v));
    }
    return out;
}

// Per-channel gain fixture: column magnitudes span 1..100 with smooth
// within-channel structure. A good per-channel scale smoothing should beat the
// identity transform here.
std::vector<CalibrationBlock> make_channel_gain_blocks(uint32_t dim, uint32_t rows) {
    Rng rng(0x51A7E123456789ABULL);
    std::vector<double> gain(dim);
    for (uint32_t j = 0; j < dim; ++j) {
        gain[j] = std::pow(10.0, 2.0 * static_cast<double>(j) /
                                     static_cast<double>(dim - 1));
    }
    std::vector<float> v(static_cast<size_t>(rows) * dim);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < dim; ++j) {
            const double s = std::sin(0.31 * static_cast<double>(r + 1) *
                                     static_cast<double>(j + 1));
            v[static_cast<size_t>(r) * dim + j] =
                static_cast<float>(gain[j] * (s + 0.05 * rng.uniform(-1.0, 1.0)));
        }
    }
    return {make_block(0, 0, dim, rows, v)};
}

// Isotropic fixture: i.i.d. approximately-Gaussian values. Rotations should not
// materially help here; the test asserts honest parity, not improvement.
std::vector<CalibrationBlock> make_isotropic_blocks(uint32_t dim, uint32_t rows) {
    Rng rng(0xC0FFEE123456789ULL);
    std::vector<float> v(static_cast<size_t>(rows) * dim);
    for (float & x : v) x = static_cast<float>(rng.gaussian());
    return {make_block(0, 0, dim, rows, v)};
}

CalibrationConfig small_config() {
    CalibrationConfig cfg;
    cfg.target_bits = 4;
    cfg.random_seeds = 2;
    cfg.clip_percentiles = {1.0, 0.99};
    return cfg;
}

double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

std::vector<float> random_vector(size_t n, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> v(n);
    for (float & x : v) x = static_cast<float>(rng.uniform(-4.0, 4.0));
    return v;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_scope_and_names() {
    CHECK(std::strcmp(execution_class(), "classical-cpu-deterministic") == 0);
    const std::string note = scope_note();
    CHECK(note.find("quantum") != std::string::npos);
    CHECK(note.find("synthetic") != std::string::npos);
    for (TransformKind k : {TransformKind::Identity, TransformKind::Hadamard,
                            TransformKind::BlockHadamard, TransformKind::RandomOrthogonal,
                            TransformKind::GivensBlocks, TransformKind::ChannelScale}) {
        TransformKind back = TransformKind::Identity;
        CHECK(transform_kind_from_name(transform_kind_name(k), back));
        CHECK(back == k);
    }
    TransformKind bad = TransformKind::Identity;
    CHECK(!transform_kind_from_name("nope", bad));
    for (ClipMode m : {ClipMode::MaxAbs, ClipMode::Percentile, ClipMode::MseOptimal}) {
        ClipMode back = ClipMode::MaxAbs;
        CHECK(clip_mode_from_name(clip_mode_name(m), back));
        CHECK(back == m);
    }
    CHECK(transform_is_orthogonal(TransformKind::Hadamard));
    CHECK(!transform_is_orthogonal(TransformKind::ChannelScale));
}

void test_hashes() {
    CHECK(fnv1a64(std::string()) == 0xCBF29CE484222325ULL);
    CHECK(fnv1a64(std::string("a")) != fnv1a64(std::string("b")));
    CHECK(fnv1a64(std::string("abc")) == fnv1a64(std::string("abc")));
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string long_input(200, 'x');
    CHECK(sha256_hex(long_input) == sha256_hex(long_input));
    CHECK(sha256_hex(long_input) != sha256_hex(std::string(200, 'y')));
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

void test_transform_build_and_verify() {
    const uint32_t dim = 32;
    const std::vector<double> column_rms(dim, 1.0);
    std::vector<double> unequal_rms(dim);
    for (uint32_t j = 0; j < dim; ++j) {
        unequal_rms[j] = std::pow(10.0, -2.0 + 4.0 * static_cast<double>(j) /
                                                static_cast<double>(dim - 1));
    }
    struct Case { TransformSpec spec; std::vector<double> rms; };
    std::vector<Case> cases;
    {
        TransformSpec s; s.kind = TransformKind::Identity; s.dim = dim;
        cases.push_back({s, {}});
        s.kind = TransformKind::Hadamard;
        cases.push_back({s, {}});
        s.kind = TransformKind::BlockHadamard; s.block_size = 8;
        cases.push_back({s, {}});
        s.kind = TransformKind::RandomOrthogonal; s.seed = 0x1234;
        cases.push_back({s, {}});
        s.kind = TransformKind::GivensBlocks; s.angle = 0.7853981633974483; s.seed = 7;
        cases.push_back({s, {}});
        s.kind = TransformKind::ChannelScale; s.alpha = 1.0;
        cases.push_back({s, unequal_rms});
    }
    for (const Case & c : cases) {
        Transform t;
        std::string reason;
        CHECK_MSG(build_transform(c.spec, c.rms, t, &reason) == KvRotStatus::Ok,
                  std::string(transform_kind_name(c.spec.kind)) + ":" + reason);
        CHECK(t.matrix.size() == static_cast<size_t>(dim) * dim);
        double dev = 0.0;
        if (transform_is_orthogonal(c.spec.kind)) {
            CHECK_MSG(verify_orthogonality(t, 1e-9, &dev),
                      std::string(transform_kind_name(c.spec.kind)) +
                          " orth dev=" + std::to_string(dev));
            CHECK(dev <= 1e-9);
        } else {
            CHECK(verify_invertibility(t, 1e-9, &dev));
            CHECK(dev <= 1e-9);
            // A non-unit diagonal scale is not orthogonal.
            CHECK(!verify_orthogonality(t, 1e-9, nullptr));
            CHECK(t.scales.size() == dim);
            double log_sum = 0.0;
            for (double s : t.scales) log_sum += std::log(s);
            CHECK(std::fabs(std::exp(log_sum / dim) - 1.0) <= 1e-9);
        }
        // Forward then inverse is exact within float tolerance.
        const std::vector<float> x = random_vector(4 * dim, 0xABCDEF + dim);
        std::vector<float> y, z;
        CHECK(apply_forward(t, x.data(), x.size(), y) == KvRotStatus::Ok);
        CHECK(apply_inverse(t, y.data(), y.size(), z) == KvRotStatus::Ok);
        CHECK_MSG(max_abs_diff(x, z) <= 2e-5,
                  std::string(transform_kind_name(c.spec.kind)) +
                      " roundtrip=" + std::to_string(max_abs_diff(x, z)));
    }
    // Shape/argument guards.
    Transform t;
    CHECK(build_transform(TransformSpec{}, {}, t, nullptr) == KvRotStatus::InvalidConfig);
    TransformSpec bad;
    bad.kind = TransformKind::Hadamard;
    bad.dim = 24; // not a power of two
    CHECK(build_transform(bad, {}, t, nullptr) == KvRotStatus::UnsupportedDimension);
    bad.kind = TransformKind::BlockHadamard;
    bad.dim = 32;
    bad.block_size = 3;
    CHECK(build_transform(bad, {}, t, nullptr) == KvRotStatus::InvalidConfig);
    bad.kind = TransformKind::ChannelScale;
    CHECK(build_transform(bad, {}, t, nullptr) == KvRotStatus::ShapeMismatch);
    Transform good;
    CHECK(build_transform(TransformSpec{TransformKind::Identity, 8, 0, 0, 0.0, 0.0},
                          {}, good, nullptr) == KvRotStatus::Ok);
    const std::vector<float> x = random_vector(8, 99);
    std::vector<float> y;
    CHECK(apply_forward(good, x.data(), 7, y) == KvRotStatus::ShapeMismatch);
    CHECK(apply_forward(good, nullptr, 8, y) == KvRotStatus::InvalidArgument);
    std::vector<float> nan_x = x;
    nan_x[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(apply_forward(good, nan_x.data(), nan_x.size(), y) == KvRotStatus::NonFiniteInput);
    // restore_transform round trip.
    Transform scaled;
    std::vector<double> rms = unequal_rms;
    CHECK(build_transform(TransformSpec{TransformKind::ChannelScale, dim, 0, 0, 0.0, 1.0},
                          rms, scaled, nullptr) == KvRotStatus::Ok);
    Transform restored;
    CHECK(restore_transform(scaled.spec, scaled.scales, restored, nullptr) ==
          KvRotStatus::Ok);
    CHECK(restored.matrix == scaled.matrix);
    CHECK(restore_transform(scaled.spec, {}, restored, nullptr) ==
          KvRotStatus::ShapeMismatch);
    Transform id;
    CHECK(restore_transform(TransformSpec{TransformKind::Identity, 8, 0, 0, 0.0, 0.0},
                            {1.0}, id, nullptr) == KvRotStatus::InvalidConfig);
}

void test_config_validation() {
    CHECK(calibration_config_valid(CalibrationConfig{}));
    CalibrationConfig c = CalibrationConfig{};
    c.target_bits = 1;
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.target_bits = 17;
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.quant_block = 1;
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.clip_percentiles = {0.0};
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.clip_percentiles = {1.5};
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.include_mse_clip = false;
    c.clip_percentiles.clear();
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.error_weight = -1.0;
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.orthogonality_tol = 0.0;
    CHECK(!calibration_config_valid(c));
    c = CalibrationConfig{};
    c.max_elements = 0;
    CHECK(!calibration_config_valid(c));
}

void test_guards() {
    CalibrationConfig cfg = small_config();
    CalibrationResult res;
    CHECK(calibrate({}, cfg, res) == KvRotStatus::NoCalibration);
    CHECK(res.token == "NODATA:no-calibration");
    CHECK(res.digest.size() == 64);

    CalibrationBlock b;
    b.dim = 8;
    b.values = std::vector<float>(8, 1.0f);
    std::vector<CalibrationBlock> blocks = {b};
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::Ok);

    b.dim = 0;
    blocks = {b};
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::InvalidConfig);
    CHECK(res.token.compare(0, 4, "RED:") == 0);

    b.dim = 8;
    b.values.resize(9);
    blocks = {b};
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::ShapeMismatch);

    b.values.assign(8, 1.0f);
    b.values[2] = std::numeric_limits<float>::infinity();
    blocks = {b};
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::NonFiniteInput);

    b.values.assign(8, 1.0f);
    blocks = {b};
    CalibrationConfig tiny = cfg;
    tiny.max_elements = 4;
    CHECK(calibrate(blocks, tiny, res) == KvRotStatus::OverflowLimit);

    CalibrationConfig bad = cfg;
    bad.target_bits = 1;
    CHECK(calibrate(blocks, bad, res) == KvRotStatus::InvalidConfig);

    CalibrationConfig bad_block = cfg;
    bad_block.quant_block = 3; // does not divide 8
    CHECK(calibrate(blocks, bad_block, res) == KvRotStatus::InvalidConfig);

    // Mixed dims across blocks.
    CalibrationBlock b2 = b;
    b2.dim = 16;
    b2.values.assign(16, 1.0f);
    blocks = {b, b2};
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::ShapeMismatch);

    // Non power-of-two dim: Hadamard is skipped, search still succeeds.
    CalibrationBlock odd;
    odd.dim = 12;
    odd.values.assign(24, 0.5f);
    blocks = {odd};
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::Ok);
    CHECK(res.token == "OK");

    // All-zero calibration is finite and calibrates with zero error.
    CalibrationBlock zero;
    zero.dim = 8;
    zero.values.assign(16, 0.0f);
    blocks = {zero};
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::Ok);
    CHECK(res.best.metrics.rel_frobenius == 0.0);
}

void test_determinism_and_serialization() {
    const std::vector<CalibrationBlock> blocks = make_outlier_blocks(16, 8, 2);
    CalibrationConfig cfg = small_config();
    CalibrationResult a;
    CalibrationResult b;
    CHECK(calibrate(blocks, cfg, a) == KvRotStatus::Ok);
    CHECK(calibrate(blocks, cfg, b) == KvRotStatus::Ok);
    CHECK(a.digest == b.digest);
    CHECK(a.checksum == b.checksum);
    CHECK(a.best.spec.kind == b.best.spec.kind);
    CHECK(a.best.metrics.rel_frobenius == b.best.metrics.rel_frobenius);
    CHECK(a.digest.size() == 64);
    CHECK(a.checksum != 0);
    CHECK(a.candidates_evaluated > 0);
    CHECK(!a.pareto.empty());

    std::string text;
    std::string reason;
    CHECK(serialize_result(a, text, reason) == KvRotStatus::Ok);
    CHECK(reason == "OK");
    CHECK(text.find("fmt=kv_rotation_calibrator\n") == 0);
    CHECK(text.find("checksum=") != std::string::npos);
    CHECK(text.find("sha256=") != std::string::npos);
    CHECK(!text.empty() && text.back() == '\n');

    CalibrationResult back;
    CHECK(deserialize_result(text, back, reason) == KvRotStatus::Ok);
    CHECK(back.digest == a.digest);
    CHECK(back.checksum == a.checksum);
    CHECK(back.token == a.token);
    CHECK(back.target_bits == a.target_bits);
    CHECK(back.dim == a.dim);
    CHECK(back.best.spec.kind == a.best.spec.kind);
    CHECK(back.best.metrics.rel_frobenius == a.best.metrics.rel_frobenius);
    CHECK(back.random_control.spec.seed == a.random_control.spec.seed);
    std::string text2;
    CHECK(serialize_result(back, text2, reason) == KvRotStatus::Ok);
    CHECK(text2 == text);

    // Tamper: body byte changes -> checksum mismatch.
    std::string tampered = text;
    const size_t err_pos = tampered.find("|err=");
    CHECK(err_pos != std::string::npos);
    const size_t digit = tampered.find_first_of("0123456789", err_pos);
    CHECK(digit != std::string::npos);
    tampered[digit] = tampered[digit] == '9' ? '0' : static_cast<char>(tampered[digit] + 1);
    CalibrationResult bad;
    CHECK(deserialize_result(tampered, bad, reason) == KvRotStatus::ChecksumMismatch);
    CHECK(bad.token == "RED:checksum-mismatch");

    // Tamper: checksum line -> checksum mismatch.
    tampered = text;
    const size_t ck = tampered.rfind("checksum=");
    CHECK(ck != std::string::npos);
    tampered[ck + 9] = tampered[ck + 9] == '0' ? '1' : '0';
    CHECK(deserialize_result(tampered, bad, reason) == KvRotStatus::ChecksumMismatch);

    // Tamper: sha line -> digest mismatch (tamper-detected).
    tampered = text;
    const size_t sh = tampered.rfind("sha256=");
    CHECK(sh != std::string::npos);
    tampered[sh + 7] = tampered[sh + 7] == '0' ? '1' : '0';
    CHECK(deserialize_result(tampered, bad, reason) == KvRotStatus::DigestMismatch);
    CHECK(bad.token == "RED:tamper-detected");

    // Truncation and version guards.
    CHECK(deserialize_result(text.substr(0, text.size() - 12), bad, reason) ==
          KvRotStatus::Malformed);
    std::string wrong_version = text;
    const size_t ver = wrong_version.find("version=1");
    CHECK(ver != std::string::npos);
    wrong_version[ver + 8] = '2';
    CHECK(deserialize_result(wrong_version, bad, reason) ==
          KvRotStatus::UnsupportedVersion);
    CHECK(bad.token == "NODATA:unsupported-version");
    std::string no_fmt = text;
    no_fmt.replace(0, std::strlen("fmt=kv_rotation_calibrator"), "fmt=something-else");
    CHECK(deserialize_result(no_fmt, bad, reason) == KvRotStatus::Malformed);

    // Several single-character body flips all fail closed.
    const size_t body_end = text.rfind("checksum=");
    for (size_t frac : {1u, 3u, 5u, 7u, 9u}) {
        std::string flip = text;
        size_t pos = (body_end * frac) / 10 + 3;
        if (pos >= body_end) pos = body_end - 1;
        flip[pos] = flip[pos] == 'Z' ? 'Y' : 'Z';
        CHECK(!kv_rot_ok(deserialize_result(flip, bad, reason)));
    }
}

void test_outlier_fixture() {
    const uint32_t dim = 64;
    const std::vector<CalibrationBlock> blocks = make_outlier_blocks(dim, 32, 2);
    CalibrationConfig cfg = small_config();
    cfg.random_seeds = 3;
    CalibrationResult res;
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::Ok);
    const double identity_err = res.identity_control.metrics.rel_frobenius;
    const double random_err = res.random_control.metrics.rel_frobenius;
    const double best_err = res.min_error.metrics.rel_frobenius;
    std::printf("  [outlier] identity=%.6f random=%.6f min=%.6f kind=%s\n",
                identity_err, random_err, best_err,
                transform_kind_name(res.min_error.spec.kind));
    CHECK(best_err < identity_err);
    CHECK_MSG(best_err < random_err,
              "best=" + std::to_string(best_err) + " random=" + std::to_string(random_err));
    CHECK(best_err <= identity_err * 0.75);
    // The Pareto front must contain a candidate that dominates identity on both
    // error and outlier ratio.
    bool dominates = false;
    for (const Candidate & c : res.pareto) {
        if (c.metrics.rel_frobenius <= identity_err &&
            c.metrics.outlier_ratio <= res.identity_control.metrics.outlier_ratio) {
            dominates = true;
        }
    }
    CHECK(dominates);
    // The search must actually explore a rotation, not just the identity.
    CHECK(res.min_error.spec.kind != TransformKind::Identity);
}

void test_channel_scale_fixture() {
    const uint32_t dim = 32;
    const uint32_t rows = 16;
    const std::vector<CalibrationBlock> blocks = make_channel_gain_blocks(dim, rows);
    std::vector<double> col_sq(dim, 0.0);
    for (const CalibrationBlock & b : blocks) {
        for (size_t row = 0; row < b.values.size(); row += dim) {
            for (uint32_t j = 0; j < dim; ++j) {
                const double v = b.values[row + j];
                col_sq[j] += v * v;
            }
        }
    }
    std::vector<double> rms(dim);
    for (uint32_t j = 0; j < dim; ++j) {
        rms[j] = std::sqrt(col_sq[j] / static_cast<double>(rows));
    }
    Transform identity;
    Transform scaled;
    CHECK(build_transform(TransformSpec{TransformKind::Identity, dim, 0, 0, 0.0, 0.0},
                          {}, identity, nullptr) == KvRotStatus::Ok);
    CHECK(build_transform(TransformSpec{TransformKind::ChannelScale, dim, 0, 0, 0.0, 1.0},
                          rms, scaled, nullptr) == KvRotStatus::Ok);
    const ClipPolicy clip{ClipMode::MseOptimal, 1.0};
    const QuantMetrics mi = measure_quantization(blocks, identity, clip, 4, 0);
    const QuantMetrics ms = measure_quantization(blocks, scaled, clip, 4, 0);
    std::printf("  [channel-gain] identity=%.6f scale=%.6f\n",
                mi.rel_frobenius, ms.rel_frobenius);
    CHECK(mi.status == KvRotStatus::Ok);
    CHECK(ms.status == KvRotStatus::Ok);
    CHECK(ms.rel_frobenius < mi.rel_frobenius);

    CalibrationResult res;
    CalibrationConfig cfg = small_config();
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::Ok);
    CHECK(res.min_error.metrics.rel_frobenius < res.identity_control.metrics.rel_frobenius);
}

void test_isotropic_parity() {
    const uint32_t dim = 32;
    const std::vector<CalibrationBlock> blocks = make_isotropic_blocks(dim, 64);
    CalibrationConfig cfg = small_config();
    cfg.random_seeds = 3;
    CalibrationResult res;
    CHECK(calibrate(blocks, cfg, res) == KvRotStatus::Ok);
    const double identity_err = res.identity_control.metrics.rel_frobenius;
    const double random_err = res.random_control.metrics.rel_frobenius;
    const double best_err = res.min_error.metrics.rel_frobenius;
    std::printf("  [isotropic] identity=%.6f random=%.6f min=%.6f kind=%s\n",
                identity_err, random_err, best_err,
                transform_kind_name(res.min_error.spec.kind));
    // Honest parity: identity is always in the search set so min can never be
    // worse; a material "improvement" on isotropic data would be a red flag for
    // an overfit search, so bound the claimed gain.
    CHECK(best_err <= identity_err * (1.0 + 1e-12));
    CHECK_MSG(best_err >= identity_err * 0.85,
              "unexpected large gain on isotropic data: " + std::to_string(best_err) +
                  " vs " + std::to_string(identity_err));
}

void test_bits_and_block_sensitivity() {
    const uint32_t dim = 32;
    const std::vector<CalibrationBlock> blocks = make_outlier_blocks(dim, 16, 1);
    CalibrationConfig cfg = small_config();
    CalibrationResult r4;
    CalibrationResult r8;
    cfg.target_bits = 4;
    CHECK(calibrate(blocks, cfg, r4) == KvRotStatus::Ok);
    cfg.target_bits = 8;
    CHECK(calibrate(blocks, cfg, r8) == KvRotStatus::Ok);
    CHECK(r8.min_error.metrics.rel_frobenius < r4.min_error.metrics.rel_frobenius);

    cfg.target_bits = 4;
    CalibrationResult coarse;
    CalibrationResult fine;
    cfg.quant_block = 0;
    CHECK(calibrate(blocks, cfg, coarse) == KvRotStatus::Ok);
    cfg.quant_block = 8;
    CHECK(calibrate(blocks, cfg, fine) == KvRotStatus::Ok);
    std::printf("  [quant-block] coarse=%.6f fine=%.6f\n",
                coarse.min_error.metrics.rel_frobenius,
                fine.min_error.metrics.rel_frobenius);
    CHECK(fine.min_error.metrics.rel_frobenius <=
          coarse.min_error.metrics.rel_frobenius * 1.05);
}

void test_controls_and_grouping() {
    const uint32_t dim = 16;
    std::vector<CalibrationBlock> blocks;
    blocks.push_back(make_block(0, 0, dim, 4, std::vector<float>(4 * dim, 0.5f)));
    blocks.push_back(make_block(1, 0, dim, 4, std::vector<float>(4 * dim, -0.25f)));
    blocks.push_back(make_block(0, 1, dim, 4, std::vector<float>(4 * dim, 1.5f)));
    const std::vector<LayerGroup> groups = group_by_layer(blocks);
    CHECK(groups.size() == 2);
    CHECK(groups[0].layer == 0);
    CHECK(groups[0].blocks.size() == 2);
    CHECK(groups[0].blocks[0].head == 0);
    CHECK(groups[0].blocks[1].head == 1);
    CHECK(groups[1].layer == 1);
    CHECK(groups[1].blocks.size() == 1);

    CalibrationConfig cfg = small_config();
    for (const LayerGroup & g : groups) {
        CalibrationResult res;
        CHECK(calibrate(g.blocks, cfg, res) == KvRotStatus::Ok);
        CHECK(res.layers == 1);
        CHECK(res.identity_control.spec.kind == TransformKind::Identity);
        CHECK(res.random_control.spec.kind == TransformKind::RandomOrthogonal);
        CHECK(res.random_control.spec.seed == cfg.control_seed);
        CHECK(res.identity_control.metrics.measured);
        CHECK(res.random_control.metrics.measured);
    }
}

void test_receipt_line() {
    const std::vector<CalibrationBlock> blocks = make_outlier_blocks(8, 4, 1);
    CalibrationResult res;
    CHECK(calibrate(blocks, small_config(), res) == KvRotStatus::Ok);
    const std::string line = receipt_line(res);
    CHECK(line.compare(0, 6, "kvrot|") == 0);
    CHECK(line.find("bits=4") != std::string::npos);
    CHECK(line.find("sha256=") != std::string::npos);
    CHECK(line.find('\n') == std::string::npos);
}

} // namespace

int main() {
    test_scope_and_names();
    test_hashes();
    test_transform_build_and_verify();
    test_config_validation();
    test_guards();
    test_determinism_and_serialization();
    test_outlier_fixture();
    test_channel_scale_fixture();
    test_isotropic_parity();
    test_bits_and_block_sensitivity();
    test_controls_and_grouping();
    test_receipt_line();
    std::printf("kv_rotation_calibrator: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
