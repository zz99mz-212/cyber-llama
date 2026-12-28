// Standalone C++17 unit test for cyber_llama::weight_quant (R277).
// Zero external test framework dependencies.
//
// SYNTHETIC-ONLY FIXTURES: every weight, activation sample and metric below
// comes from deterministic test generators. This exercises deterministic
// activation-aware quantization / calibration and is NOT a live model
// accuracy, throughput or production call-path claim.
//
// Classical CPU scalar prototype only: no quantum algorithm or speedup.

#include "cyber_llama/weight_quant_calibrator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool condition, const char * expression, const char * file,
               int line, const std::string & message = "") {
        if (condition) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line,
                         expression, message.empty() ? "" : " -- ",
                         message.c_str());
        }
    }
};

TestRunner g_runner;

#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

using namespace cyber_llama::weight_quant;

struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed)
        : state(seed != 0u ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state;
    }
    double u01() {
        return static_cast<double>((next() >> 11) & ((1ULL << 53) - 1ULL)) /
               static_cast<double>(1ULL << 53);
    }
    double sym() { return 2.0 * u01() - 1.0; }
};

bool approx(double a, double b, double tol) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= tol;
}

int popcount16(uint32_t v) {
    int c = 0;
    while (v != 0u) {
        c += static_cast<int>(v & 1u);
        v >>= 1u;
    }
    return c;
}

// Sensitive-channel synthetic fixture:
//   columns 0,1 carry strongly correlated high-variance activations;
//   each row has one large weight outlier on an insensitive column, so the
//   naive per-row max-abs grid is coarse for the salient channels.
QuantRequest make_sensitive_fixture(uint32_t rows = 8u, uint32_t cols = 16u,
                                    uint32_t samples = 64u,
                                    uint64_t seed = 0x2775E0517ULL) {
    QuantRequest req;
    req.layer = 3u;
    req.tensor_id = 17u;
    req.weights.rows = rows;
    req.weights.cols = cols;
    req.weights.values.resize(static_cast<size_t>(rows) * cols);
    Lcg wrng(seed);
    for (uint32_t i = 0u; i < rows; ++i) {
        for (uint32_t j = 0u; j < cols; ++j) {
            double v = 0.65 * wrng.sym();
            if (cols > 12u) {
                const uint32_t outlier_col = 8u + (i % 5u);
                if (j == outlier_col) {
                    v = ((i % 2u) == 0u ? 1.0 : -1.0) * (3.0 + 0.1 * i);
                }
            }
            req.weights.values[static_cast<size_t>(i) * cols + j] =
                static_cast<float>(v);
        }
    }
    req.activations.features = cols;
    req.activations.values.resize(static_cast<size_t>(samples) * cols);
    Lcg xrng(seed ^ 0xA5A5F00DULL);
    for (uint32_t s = 0u; s < samples; ++s) {
        const double sign = (xrng.u01() < 0.5) ? -1.0 : 1.0;
        const double z = sign * (0.8 + 0.4 * xrng.u01());
        for (uint32_t j = 0u; j < cols; ++j) {
            const double noise = 0.45 * xrng.sym();
            double v = 0.0;
            if (j == 0u) {
                v = 4.0 * z + 0.35 * noise;
            } else if (j == 1u) {
                v = 3.2 * z + 0.4 * noise;
            } else {
                v = noise;
            }
            req.activations.values[static_cast<size_t>(s) * cols + j] =
                static_cast<float>(v);
        }
    }
    return req;
}

// Isotropic activation fixture: X = normalized 16x16 Hadamard matrix, so
// X^T X / N is a scalar identity (all diagonal importance equal, no
// off-diagonal correlation). cols must be 16 or less/power of two; this test
// uses cols == 16.
QuantRequest make_isotropic_fixture(uint32_t rows = 8u,
                                    uint64_t seed = 0x15077091CULL) {
    const uint32_t cols = 16u;
    const uint32_t samples = 16u;
    QuantRequest req;
    req.layer = 1u;
    req.tensor_id = 2u;
    req.weights.rows = rows;
    req.weights.cols = cols;
    req.weights.values.resize(static_cast<size_t>(rows) * cols);
    Lcg wrng(seed);
    for (size_t i = 0u; i < req.weights.values.size(); ++i) {
        req.weights.values[i] = static_cast<float>(0.9 * wrng.sym());
    }
    req.activations.features = cols;
    req.activations.values.resize(static_cast<size_t>(samples) * cols);
    for (uint32_t s = 0u; s < samples; ++s) {
        for (uint32_t j = 0u; j < cols; ++j) {
            const float sign =
                ((popcount16(s & j) & 1) == 0) ? 1.0f : -1.0f;
            req.activations.values[static_cast<size_t>(s) * cols + j] =
                sign * 0.25f;
        }
    }
    return req;
}

QuantRequest make_tiny_fixture(uint32_t rows = 4u, uint32_t cols = 8u,
                               uint32_t samples = 8u,
                               uint64_t seed = 0x1234ULL) {
    QuantRequest req;
    req.layer = 0u;
    req.tensor_id = 5u;
    req.weights.rows = rows;
    req.weights.cols = cols;
    req.weights.values.resize(static_cast<size_t>(rows) * cols);
    Lcg wrng(seed);
    for (size_t i = 0u; i < req.weights.values.size(); ++i) {
        req.weights.values[i] = static_cast<float>(wrng.sym());
    }
    req.activations.features = cols;
    req.activations.values.resize(static_cast<size_t>(samples) * cols);
    Lcg xrng(seed ^ 0x5555ULL);
    for (size_t i = 0u; i < req.activations.values.size(); ++i) {
        req.activations.values[i] = static_cast<float>(xrng.sym());
    }
    return req;
}

QuantConfig base_config(uint8_t bits, Method method, Scheme scheme) {
    QuantConfig cfg;
    cfg.bits = bits;
    cfg.method = method;
    cfg.scheme = scheme;
    return cfg;
}

void check_code_ranges(const QuantResult & result) {
    int32_t lo = 0;
    int32_t hi = 0;
    if (result.scheme == Scheme::Symmetric) {
        const int32_t qmax = (1 << (result.bits - 1)) - 1;
        lo = -qmax;
        hi = qmax;
    } else {
        lo = 0;
        hi = (1 << result.bits) - 1;
    }
    bool ranges_ok = true;
    for (int32_t c : result.codes) {
        if (c < lo || c > hi) {
            ranges_ok = false;
            break;
        }
    }
    CHECK_MSG(ranges_ok, result.reason);
}

void check_error_result(const QuantResult & r, Status expected) {
    CHECK(r.status == expected);
    const std::string token = status_reason(expected);
    CHECK_MSG(r.reason == token, r.reason);
    CHECK_MSG(r.token == token, r.token);
    CHECK(status_is_error(r.status));
    if (status_is_nodata(expected)) {
        CHECK(status_is_nodata(r.status));
        CHECK(!status_is_red(r.status));
    } else {
        CHECK(status_is_red(r.status));
        CHECK(!status_is_nodata(r.status));
    }
    CHECK(r.codes.empty());
    CHECK(r.dequantized.empty());
}

// ---------------------------------------------------------------------------
// Names, statuses, hashes
// ---------------------------------------------------------------------------

void test_names_statuses_and_hashes() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    const std::string notice = claim_notice();
    CHECK(notice.find("no quantum") != std::string::npos);
    CHECK(notice.find("synthetic") != std::string::npos);

    CHECK(std::string(status_reason(Status::Ok)) == "OK");
    CHECK(std::string(status_reason(Status::NoCalibration)) ==
          "NODATA:no-calibration");
    CHECK(std::string(status_reason(Status::InsufficientCalibration)) ==
          "NODATA:insufficient-calibration");
    CHECK(std::string(status_reason(Status::ZeroImportance)) ==
          "NODATA:zero-importance");
    CHECK(std::string(status_reason(Status::MalformedSerialization)) ==
          "NODATA:malformed-serialization");
    CHECK(std::string(status_reason(Status::UnsupportedVersion)) ==
          "NODATA:unsupported-version");
    CHECK(std::string(status_reason(Status::InvalidBits)) ==
          "RED:invalid-bits");
    CHECK(std::string(status_reason(Status::ShapeMismatch)) ==
          "RED:shape-mismatch");
    CHECK(std::string(status_reason(Status::NonFiniteInput)) ==
          "RED:non-finite-input");
    CHECK(std::string(status_reason(Status::InvalidConfig)) ==
          "RED:invalid-config");
    CHECK(std::string(status_reason(Status::OverflowLimit)) ==
          "RED:overflow-limit");
    CHECK(std::string(status_reason(Status::ChecksumMismatch)) ==
          "RED:checksum-mismatch");
    CHECK(std::string(status_reason(Status::DigestMismatch)) ==
          "RED:tamper-detected");
    CHECK(std::string(status_reason(Status::TamperDetected)) ==
          "RED:tamper-detected");
    CHECK(!status_is_error(Status::Ok));
    CHECK(!status_is_nodata(Status::Ok));
    CHECK(!status_is_red(Status::Ok));

    const Method methods[] = {Method::RoundToNearest, Method::UniformControl,
                              Method::Awq, Method::Gptq};
    for (Method m : methods) {
        Method parsed = Method::Awq;
        CHECK(method_from_name(method_name(m), parsed));
        CHECK(parsed == m);
    }
    CHECK(method_is_control(Method::RoundToNearest));
    CHECK(method_is_control(Method::UniformControl));
    CHECK(!method_is_control(Method::Awq));
    CHECK(!method_is_control(Method::Gptq));
    Method bad_method = Method::Awq;
    CHECK(!method_from_name("bogus", bad_method));

    CHECK(std::string(scheme_name(Scheme::Symmetric)) == "symmetric");
    CHECK(std::string(scheme_name(Scheme::Asymmetric)) == "asymmetric");
    Scheme parsed_scheme = Scheme::Symmetric;
    CHECK(scheme_from_name("asymmetric", parsed_scheme));
    CHECK(parsed_scheme == Scheme::Asymmetric);
    CHECK(!scheme_from_name("bogus", parsed_scheme));

    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(fnv1a64(std::string("")) == 14695981039346656037ULL);
    CHECK(fnv1a64(std::string("a")) != fnv1a64(std::string("")));
    CHECK(fnv1a64(nullptr, 0u) == 14695981039346656037ULL);

    QuantConfig good;
    CHECK(validate_config(good, 16u) == Status::Ok);
    QuantConfig bad = good;
    bad.bits = 3u;
    std::string reason;
    CHECK(validate_config(bad, 16u, &reason) == Status::InvalidBits);
    CHECK(reason == "RED:invalid-bits");
    bad = good;
    bad.block_size = 5u;
    CHECK(validate_config(bad, 16u) == Status::InvalidConfig);
    bad = good;
    bad.clip_candidates = {1.0, 0.0};
    CHECK(validate_config(bad, 16u) == Status::InvalidConfig);
    bad = good;
    bad.awq_alpha_candidates = {0.0, 1.5};
    CHECK(validate_config(bad, 16u) == Status::InvalidConfig);
    bad = good;
    bad.clip_candidates.clear();
    CHECK(validate_config(bad, 16u) == Status::InvalidConfig);
    bad = good;
    bad.gptq_damping = kNaN;
    CHECK(validate_config(bad, 16u) == Status::InvalidConfig);
    bad = good;
    bad.method = static_cast<Method>(99);
    CHECK(validate_config(bad, 16u) == Status::InvalidConfig);
}

// ---------------------------------------------------------------------------
// Diagonal Hessian
// ---------------------------------------------------------------------------

void test_diagonal_hessian() {
    ActivationSamples a;
    a.features = 3u;
    a.values = {1.0f, 2.0f, 0.0f, 1.0f, -2.0f, 0.0f};
    DiagonalHessian h;
    std::string reason;
    CHECK(compute_diagonal_hessian(a, h, &reason) == Status::Ok);
    CHECK(h.status == Status::Ok);
    CHECK(h.features == 3u);
    CHECK(h.samples == 2u);
    CHECK(h.importance.size() == 3u);
    CHECK(approx(h.importance[0], 1.0, 1e-15));
    CHECK(approx(h.importance[1], 4.0, 1e-15));
    CHECK(approx(h.importance[2], 0.0, 0.0));
    CHECK(approx(h.total_importance, 5.0, 1e-15));

    ActivationSamples empty;
    empty.features = 3u;
    CHECK(compute_diagonal_hessian(empty, h) == Status::NoCalibration);
    CHECK(h.reason == "NODATA:no-calibration");

    ActivationSamples zero;
    zero.features = 3u;
    zero.values = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(compute_diagonal_hessian(zero, h) == Status::ZeroImportance);
    CHECK(h.reason == "NODATA:zero-importance");

    ActivationSamples bad_shape;
    bad_shape.features = 3u;
    bad_shape.values = {1.0f, 2.0f};
    CHECK(compute_diagonal_hessian(bad_shape, h) == Status::ShapeMismatch);

    ActivationSamples nonfinite = a;
    nonfinite.values[2] = kNaN;
    CHECK(compute_diagonal_hessian(nonfinite, h) == Status::NonFiniteInput);

    const QuantRequest sensitive = make_sensitive_fixture();
    CHECK(compute_diagonal_hessian(sensitive.activations, h) == Status::Ok);
    CHECK(h.features == 16u);
    CHECK(h.samples == 64u);
    CHECK(h.importance[0] > 20.0 * h.importance[2]);
    CHECK(h.importance[1] > 15.0 * h.importance[2]);
    CHECK(h.importance[0] > h.importance[1]);
    CHECK(h.total_importance > 0.0);
}

// ---------------------------------------------------------------------------
// Synthetic sensitive channel fixture: activation-aware lowers output error
// ---------------------------------------------------------------------------

void test_sensitive_activation_aware_lowers_error() {
    const QuantRequest req = make_sensitive_fixture();
    const uint8_t bits_list[2] = {4u, 8u};
    const Scheme schemes[2] = {Scheme::Symmetric, Scheme::Asymmetric};
    for (uint8_t bits : bits_list) {
        for (Scheme scheme : schemes) {
            const QuantConfig cfg = base_config(bits, Method::Awq, scheme);
            QuantResult awq;
            CHECK(quantize(req, cfg, awq) == Status::Ok);
            CHECK(awq.status == Status::Ok);
            CHECK(awq.reason == "OK");
            CHECK(awq.token == "OK");
            CHECK(awq.method == Method::Awq);
            CHECK(awq.scheme == scheme);
            CHECK(awq.bits == bits);
            CHECK(awq.rows == req.weights.rows);
            CHECK(awq.cols == req.weights.cols);
            CHECK(awq.channel_scales.size() == req.weights.cols);
            CHECK(awq.codes.size() == req.weights.values.size());
            CHECK(awq.dequantized.size() == req.weights.values.size());
            CHECK(awq.group_params.size() == req.weights.rows);
            CHECK(awq.stats.relative_output_error > 0.0);
            CHECK(awq.stats.relative_weight_error > 0.0);
            check_code_ranges(awq);

            QuantConfig rtn_cfg = cfg;
            rtn_cfg.method = Method::RoundToNearest;
            QuantResult rtn;
            CHECK(quantize(req, rtn_cfg, rtn) == Status::Ok);
            check_code_ranges(rtn);

            CHECK_MSG(awq.stats.relative_output_error <
                          rtn.stats.relative_output_error,
                      "AWQ must lower synthetic output error vs RTN");
            CHECK_MSG(awq.stats.relative_output_error <=
                          0.85 * rtn.stats.relative_output_error,
                      "AWQ gain on sensitive synthetic fixture");
            CHECK(awq.stats.weighted_error <= rtn.stats.weighted_error);

            bool any_scale_gt_one = false;
            bool any_scale_lt_one = false;
            for (double s : awq.channel_scales) {
                if (s > 1.0 + 1e-9) any_scale_gt_one = true;
                if (s < 1.0 - 1e-9) any_scale_lt_one = true;
            }
            CHECK(any_scale_gt_one);
            CHECK(any_scale_lt_one);
            CHECK(awq.awq_alpha > 0.0);

            // GPTQ-like sequential Hessian error compensation at equal bits.
            QuantConfig gptq_cfg = cfg;
            gptq_cfg.method = Method::Gptq;
            QuantResult gptq;
            CHECK(quantize(req, gptq_cfg, gptq) == Status::Ok);
            check_code_ranges(gptq);
            // Sequential Hessian error compensation lowers the actual output
            // error at equal bits. Its diagonal-only weighted proxy may rise
            // because it intentionally shifts error across correlated
            // channels, so the fallback guard compares actual output error.
            CHECK_MSG(gptq.stats.relative_output_error <
                          rtn.stats.relative_output_error,
                      "GPTQ-like compensation must lower synthetic output error");
            CHECK(!gptq.used_exact_fallback);
            CHECK(gptq.group_params.size() == req.weights.rows);
            CHECK(gptq.channel_scales.size() == req.weights.cols);

            std::printf(
                "  [synthetic bits=%u scheme=%s] awq_out=%.6f rtn_out=%.6f "
                "gptq_out=%.6f awq_weighted=%.6f rtn_weighted=%.6f "
                "gptq_weighted=%.6f\n",
                static_cast<unsigned>(bits), scheme_name(scheme),
                awq.stats.relative_output_error,
                rtn.stats.relative_output_error,
                gptq.stats.relative_output_error, awq.stats.weighted_error,
                rtn.stats.weighted_error, gptq.stats.weighted_error);
        }
    }

    // Block granularity path: groups per row/block, not per row.
    QuantConfig block_cfg =
        base_config(4u, Method::Awq, Scheme::Symmetric);
    block_cfg.block_size = 4u;
    QuantResult block_res;
    CHECK(quantize(req, block_cfg, block_res) == Status::Ok);
    CHECK(block_res.group_params.size() ==
          static_cast<size_t>(req.weights.rows) * 4u);
    bool spans_ok = true;
    for (const GroupParams & gp : block_res.group_params) {
        if (gp.tensor_wide || (gp.element_end - gp.element_start) != 4u ||
            gp.clip_ratio < kMinClipRatio || gp.clip_ratio > 1.0) {
            spans_ok = false;
        }
    }
    CHECK(spans_ok);
    QuantResult block_rtn;
    CHECK(quantize(req, base_config(4u, Method::RoundToNearest,
                                    Scheme::Symmetric),
                   block_rtn) == Status::Ok);
    CHECK(block_res.stats.relative_output_error <
          block_rtn.stats.relative_output_error);
}

// ---------------------------------------------------------------------------
// Isotropic fixture: honest parity when activation importance is uniform
// ---------------------------------------------------------------------------

void test_isotropic_honest_parity() {
    const QuantRequest req = make_isotropic_fixture();
    DiagonalHessian h;
    CHECK(compute_diagonal_hessian(req.activations, h) == Status::Ok);
    const double h0 = h.importance[0];
    bool equal = true;
    for (double v : h.importance) {
        if (!approx(v, h0, 1e-12)) equal = false;
    }
    CHECK(equal);

    const uint8_t bits_list[2] = {4u, 8u};
    const Scheme schemes[2] = {Scheme::Symmetric, Scheme::Asymmetric};
    for (uint8_t bits : bits_list) {
        for (Scheme scheme : schemes) {
            QuantConfig cfg = base_config(bits, Method::Awq, scheme);
            // Isolate channel scaling: no clip search, clip ratio 1 only.
            cfg.optimize_clip = false;
            cfg.clip_candidates = {1.0};
            QuantResult awq;
            CHECK(quantize(req, cfg, awq) == Status::Ok);
            bool scales_one = true;
            for (double s : awq.channel_scales) {
                if (s != 1.0) scales_one = false;
            }
            CHECK(scales_one);

            QuantConfig rtn_cfg = cfg;
            rtn_cfg.method = Method::RoundToNearest;
            QuantResult rtn;
            CHECK(quantize(req, rtn_cfg, rtn) == Status::Ok);
            CHECK(awq.codes == rtn.codes);
            CHECK(awq.dequantized == rtn.dequantized);
            CHECK(approx(awq.stats.relative_output_error,
                         rtn.stats.relative_output_error, 1e-15));
            CHECK(approx(awq.stats.weighted_error, rtn.stats.weighted_error,
                         1e-15));
            CHECK(!awq.used_exact_fallback);

            QuantConfig gptq_cfg = cfg;
            gptq_cfg.method = Method::Gptq;
            QuantResult gptq;
            CHECK(quantize(req, gptq_cfg, gptq) == Status::Ok);
            CHECK(gptq.codes == rtn.codes);
            CHECK(gptq.dequantized == rtn.dequantized);
            CHECK(approx(gptq.stats.relative_output_error,
                         rtn.stats.relative_output_error, 1e-15));
            CHECK(!gptq.hessian_fallback);

            // With clip optimization enabled AWQ remains no worse than RTN
            // (clip optimization can still help both sides).
            QuantConfig clip_cfg = cfg;
            clip_cfg.optimize_clip = true;
            clip_cfg.clip_candidates = {1.0, 0.99, 0.95};
            QuantResult awq_clip;
            CHECK(quantize(req, clip_cfg, awq_clip) == Status::Ok);
            CHECK(awq_clip.stats.relative_output_error <=
                  rtn.stats.relative_output_error + 1e-12);
            std::printf(
                "  [synthetic isotropic bits=%u scheme=%s] "
                "awq_out=%.9f rtn_out=%.9f gptq_out=%.9f "
                "awq_clip_out=%.9f\n",
                static_cast<unsigned>(bits), scheme_name(scheme),
                awq.stats.relative_output_error,
                rtn.stats.relative_output_error,
                gptq.stats.relative_output_error,
                awq_clip.stats.relative_output_error);
        }
    }
}

// ---------------------------------------------------------------------------
// Missing / insufficient calibration and guard statuses
// ---------------------------------------------------------------------------

void test_calibration_and_guards() {
    const QuantRequest base = make_tiny_fixture();
    const QuantConfig cfg = base_config(4u, Method::Awq, Scheme::Symmetric);
    QuantResult res;
    std::string reason;

    QuantRequest missing = base;
    missing.activations.values.clear();
    CHECK(quantize(missing, cfg, res) == Status::NoCalibration);
    check_error_result(res, Status::NoCalibration);
    CHECK(res.reason == "NODATA:no-calibration");
    CHECK(validate_request(missing, cfg, &reason) == Status::NoCalibration);
    CHECK(reason == "NODATA:no-calibration");

    // Error receipts serialize/deserialize and verify deterministically.
    std::string err_text;
    CHECK(serialize_result(res, err_text, &reason) == Status::Ok);
    QuantResult err_round;
    CHECK(deserialize_result(err_text, err_round, &reason) == Status::Ok);
    CHECK(err_round.status == Status::NoCalibration);
    CHECK(err_round.token == "NODATA:no-calibration");
    CHECK(verify_result(missing, cfg, err_round, &reason) == Status::Ok);
    CHECK(verify_result(missing, cfg, res, &reason) == Status::Ok);

    QuantRequest insufficient = base;
    insufficient.activations.features = base.weights.cols;
    insufficient.activations.values.resize(
        static_cast<size_t>(2u) * base.weights.cols);
    Lcg rng(9u);
    for (size_t i = 0u; i < insufficient.activations.values.size(); ++i) {
        insufficient.activations.values[i] = static_cast<float>(rng.sym());
    }
    CHECK(quantize(insufficient, cfg, res) ==
          Status::InsufficientCalibration);
    check_error_result(res, Status::InsufficientCalibration);
    CHECK(res.reason == "NODATA:insufficient-calibration");

    QuantRequest zero_act = base;
    std::fill(zero_act.activations.values.begin(),
              zero_act.activations.values.end(), 0.0f);
    CHECK(quantize(zero_act, cfg, res) == Status::ZeroImportance);
    check_error_result(res, Status::ZeroImportance);
    CHECK(res.reason == "NODATA:zero-importance");

    QuantRequest shape = base;
    shape.activations.features = base.weights.cols + 1u;
    CHECK(quantize(shape, cfg, res) == Status::ShapeMismatch);
    check_error_result(res, Status::ShapeMismatch);

    QuantRequest bad_weights = base;
    bad_weights.weights.values[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(quantize(bad_weights, cfg, res) == Status::NonFiniteInput);
    check_error_result(res, Status::NonFiniteInput);

    QuantRequest bad_act = base;
    bad_act.activations.values[0] =
        std::numeric_limits<float>::infinity();
    CHECK(quantize(bad_act, cfg, res) == Status::NonFiniteInput);
    check_error_result(res, Status::NonFiniteInput);

    QuantConfig bad_bits = cfg;
    bad_bits.bits = 3u;
    CHECK(quantize(base, bad_bits, res) == Status::InvalidBits);
    check_error_result(res, Status::InvalidBits);

    QuantConfig bad_block = cfg;
    bad_block.block_size = 3u;
    CHECK(quantize(base, bad_block, res) == Status::InvalidConfig);
    check_error_result(res, Status::InvalidConfig);

    QuantConfig bad_clip = cfg;
    bad_clip.clip_candidates = {1.0, 1.5};
    CHECK(quantize(base, bad_clip, res) == Status::InvalidConfig);
    check_error_result(res, Status::InvalidConfig);

    QuantConfig bad_alpha = cfg;
    bad_alpha.awq_alpha_candidates = {-0.1};
    CHECK(quantize(base, bad_alpha, res) == Status::InvalidConfig);
    check_error_result(res, Status::InvalidConfig);

    QuantConfig small_cap = cfg;
    small_cap.max_elements = 4u;
    CHECK(quantize(base, small_cap, res) == Status::OverflowLimit);
    check_error_result(res, Status::OverflowLimit);

    QuantConfig tiny_cap = cfg;
    tiny_cap.min_calibration_samples = 1u;
    tiny_cap.max_elements = 1000u;
    QuantRequest gptq_big = make_tiny_fixture(1u, 257u, 1u, 7u);
    gptq_big.activations.features = 257u;
    gptq_big.activations.values.resize(257u);
    Lcg grng(11u);
    for (float & v : gptq_big.activations.values) {
        v = static_cast<float>(grng.sym());
    }
    tiny_cap.method = Method::Gptq;
    CHECK(quantize(gptq_big, tiny_cap, res) == Status::OverflowLimit);
    check_error_result(res, Status::OverflowLimit);

    QuantRequest empty_weights = base;
    empty_weights.weights.rows = 0u;
    empty_weights.weights.values.clear();
    CHECK(quantize(empty_weights, cfg, res) == Status::InvalidArgument);
    check_error_result(res, Status::InvalidArgument);

    QuantRequest wrong_size = base;
    wrong_size.weights.values.pop_back();
    CHECK(quantize(wrong_size, cfg, res) == Status::ShapeMismatch);
    check_error_result(res, Status::ShapeMismatch);
}

// ---------------------------------------------------------------------------
// Exact fallback / degenerate constant and zero groups
// ---------------------------------------------------------------------------

void test_exact_reconstruction_and_fallback() {
    const QuantRequest iso = make_isotropic_fixture();
    QuantRequest zero = iso;
    std::fill(zero.weights.values.begin(), zero.weights.values.end(), 0.0f);
    QuantRequest constant = iso;
    std::fill(constant.weights.values.begin(), constant.weights.values.end(),
              0.75f);

    const uint8_t bits_list[2] = {4u, 8u};
    const Scheme schemes[2] = {Scheme::Symmetric, Scheme::Asymmetric};
    for (uint8_t bits : bits_list) {
        for (Scheme scheme : schemes) {
            const QuantConfig cfg = base_config(bits, Method::Awq, scheme);
            QuantResult r;
            CHECK(quantize(zero, cfg, r) == Status::Ok);
            CHECK(r.stats.exact_reconstruction);
            CHECK(r.stats.max_abs_weight_error == 0.0);
            CHECK(r.stats.relative_weight_error == 0.0);
            CHECK(r.stats.relative_output_error == 0.0);
            CHECK(r.stats.output_mse == 0.0);
            CHECK(r.stats.weighted_error == 0.0);
            CHECK(r.stats.exact_groups == r.stats.groups);
            for (int32_t c : r.codes) CHECK(c == 0);

            CHECK(quantize(constant, cfg, r) == Status::Ok);
            CHECK(r.stats.exact_reconstruction);
            CHECK(r.stats.max_abs_weight_error == 0.0);
            CHECK(r.stats.relative_output_error == 0.0);
            CHECK(r.stats.exact_groups == r.stats.groups);

            QuantConfig rtn_cfg = cfg;
            rtn_cfg.method = Method::RoundToNearest;
            CHECK(quantize(constant, rtn_cfg, r) == Status::Ok);
            CHECK(r.stats.exact_reconstruction);
            CHECK(r.stats.max_abs_weight_error == 0.0);

            QuantConfig uni_cfg = cfg;
            uni_cfg.method = Method::UniformControl;
            CHECK(quantize(constant, uni_cfg, r) == Status::Ok);
            CHECK(r.stats.exact_reconstruction);
            CHECK(r.stats.max_abs_weight_error == 0.0);
            CHECK(r.group_params.size() == 1u);
            CHECK(r.group_params[0].tensor_wide);

            QuantConfig gptq_cfg = cfg;
            gptq_cfg.method = Method::Gptq;
            CHECK(quantize(constant, gptq_cfg, r) == Status::Ok);
            CHECK(r.stats.exact_reconstruction);
            CHECK(r.stats.max_abs_weight_error == 0.0);
        }
    }

    // Non-degenerate sensitive fixture: AWQ gain is genuine, not fallback.
    const QuantRequest sensitive = make_sensitive_fixture();
    QuantConfig cfg = base_config(4u, Method::Awq, Scheme::Symmetric);
    QuantResult awq;
    CHECK(quantize(sensitive, cfg, awq) == Status::Ok);
    CHECK(!awq.used_exact_fallback);
    CHECK(awq.stats.relative_weight_error > 0.0);

    // Deterministic synthetic fixture where uncompensated GPTQ (with a bad
    // group scale under strong correlation) is worse than RTN on the actual
    // calibration output error. exact_fallback must switch to RTN and mark it.
    {
        Lcg rng(8ULL * 2654435761ULL + 7ULL);
        QuantRequest fb_req;
        fb_req.weights.rows = 2u;
        fb_req.weights.cols = 4u;
        fb_req.weights.values.resize(8u);
        for (float & v : fb_req.weights.values) {
            v = static_cast<float>(2.5 * rng.sym());
        }
        fb_req.activations.features = 4u;
        fb_req.activations.values.resize(16u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            const double z = rng.sym();
            for (uint32_t j = 0u; j < 4u; ++j) {
                const double sign = (j % 2u == 0u) ? -1.0 : 1.0;
                fb_req.activations.values[s * 4u + j] =
                    static_cast<float>(z * sign + 0.05 * rng.sym());
            }
        }
        QuantConfig fb_cfg =
            base_config(4u, Method::Gptq, Scheme::Symmetric);
        fb_cfg.min_calibration_samples = 2u;
        fb_cfg.exact_fallback = false;
        QuantResult no_fb;
        CHECK(quantize(fb_req, fb_cfg, no_fb) == Status::Ok);
        QuantConfig rtn_cfg = fb_cfg;
        rtn_cfg.method = Method::RoundToNearest;
        QuantResult rtn;
        CHECK(quantize(fb_req, rtn_cfg, rtn) == Status::Ok);
        CHECK(no_fb.stats.relative_output_error >
              rtn.stats.relative_output_error);

        fb_cfg.exact_fallback = true;
        QuantResult fb;
        CHECK(quantize(fb_req, fb_cfg, fb) == Status::Ok);
        CHECK(fb.used_exact_fallback);
        CHECK(fb.stats.relative_output_error ==
              rtn.stats.relative_output_error);
        CHECK(fb.codes == rtn.codes);
        CHECK(fb.dequantized == rtn.dequantized);
        CHECK(fb.group_params.size() == rtn.group_params.size());
        CHECK(!fb.hessian_fallback);
        CHECK(!fb.clip_optimized);
        std::string fb_reason;
        CHECK(verify_result(fb_req, fb_cfg, fb, &fb_reason) == Status::Ok);
        CHECK_MSG(fb_reason.empty(), fb_reason);
    }
}

// ---------------------------------------------------------------------------
// Controls, comparison, stats, receipt
// ---------------------------------------------------------------------------

void test_controls_stats_and_receipt() {
    const QuantRequest sensitive = make_sensitive_fixture();
    QuantConfig cfg = base_config(4u, Method::Awq, Scheme::Symmetric);
    ControlComparison cmp;
    std::string reason;
    CHECK(compare_controls(sensitive, cfg, cmp, &reason) == Status::Ok);
    CHECK(cmp.status == Status::Ok);
    CHECK(cmp.reason == "OK");
    CHECK(cmp.bits == 4u);
    CHECK(cmp.scheme == Scheme::Symmetric);
    CHECK(cmp.method_result.status == Status::Ok);
    CHECK(cmp.rtn_control.status == Status::Ok);
    CHECK(cmp.uniform_control.status == Status::Ok);
    CHECK(cmp.uniform_control.group_params.size() == 1u);
    CHECK(cmp.uniform_control.group_params[0].tensor_wide);
    CHECK(cmp.rtn_control.group_params.size() ==
          sensitive.weights.rows);
    CHECK(cmp.method_output_error ==
          cmp.method_result.stats.relative_output_error);
    CHECK(cmp.rtn_output_error ==
          cmp.rtn_control.stats.relative_output_error);
    CHECK(cmp.uniform_output_error ==
          cmp.uniform_control.stats.relative_output_error);
    CHECK(cmp.method_output_error < cmp.rtn_output_error);
    CHECK(cmp.gain_vs_rtn > 0.0);
    CHECK_MSG(cmp.method_output_error < cmp.uniform_output_error,
              "activation-aware should beat per-tensor uniform control");
    CHECK(cmp.gain_vs_rtn ==
          (cmp.rtn_output_error - cmp.method_output_error) /
              cmp.rtn_output_error);

    const QuantRequest iso = make_isotropic_fixture();
    QuantConfig iso_cfg = base_config(4u, Method::Awq, Scheme::Symmetric);
    iso_cfg.optimize_clip = false;
    iso_cfg.clip_candidates = {1.0};
    ControlComparison iso_cmp;
    CHECK(compare_controls(iso, iso_cfg, iso_cmp, &reason) == Status::Ok);
    CHECK(approx(iso_cmp.gain_vs_rtn, 0.0, 1e-12));
    CHECK(approx(iso_cmp.method_output_error, iso_cmp.rtn_output_error,
                 1e-15));
    CHECK(iso_cmp.method_result.codes == iso_cmp.rtn_control.codes);
    CHECK(iso_cmp.method_result.dequantized ==
          iso_cmp.rtn_control.dequantized);

    // Method=RoundToNearest matches the RTN control exactly.
    QuantConfig rtn_method_cfg = cfg;
    rtn_method_cfg.method = Method::RoundToNearest;
    ControlComparison rtn_cmp;
    CHECK(compare_controls(sensitive, rtn_method_cfg, rtn_cmp, &reason) ==
          Status::Ok);
    CHECK(rtn_cmp.method_result.codes == rtn_cmp.rtn_control.codes);
    CHECK(rtn_cmp.method_result.dequantized ==
          rtn_cmp.rtn_control.dequantized);
    CHECK(rtn_cmp.gain_vs_rtn == 0.0);

    // Method=UniformControl matches the uniform control exactly.
    QuantConfig uni_method_cfg = cfg;
    uni_method_cfg.method = Method::UniformControl;
    ControlComparison uni_cmp;
    CHECK(compare_controls(sensitive, uni_method_cfg, uni_cmp, &reason) ==
          Status::Ok);
    CHECK(uni_cmp.method_result.codes ==
          uni_cmp.uniform_control.codes);
    CHECK(uni_cmp.method_result.dequantized ==
          uni_cmp.uniform_control.dequantized);
    CHECK(uni_cmp.gain_vs_uniform == 0.0);

    // Comparison propagates typed calibration failure.
    QuantRequest missing = sensitive;
    missing.activations.values.clear();
    ControlComparison bad_cmp;
    CHECK(compare_controls(missing, cfg, bad_cmp, &reason) ==
          Status::NoCalibration);
    CHECK(bad_cmp.status == Status::NoCalibration);
    CHECK(bad_cmp.reason == "NODATA:no-calibration");
    CHECK(reason == "NODATA:no-calibration");

    // Stats are consistent with the dequantized weights and activations.
    const QuantResult & r = cmp.method_result;
    DiagonalHessian diag;
    CHECK(compute_diagonal_hessian(sensitive.activations, diag) ==
          Status::Ok);
    double weighted = 0.0;
    double max_abs = 0.0;
    for (uint32_t i = 0u; i < sensitive.weights.rows; ++i) {
        for (uint32_t j = 0u; j < sensitive.weights.cols; ++j) {
            const size_t idx = static_cast<size_t>(i) * sensitive.weights.cols + j;
            const double w = sensitive.weights.values[idx];
            const double dq = r.dequantized[idx];
            const double d = w - dq;
            weighted += diag.importance[j] * d * d;
            max_abs = std::max(max_abs, std::fabs(d));
        }
    }
    CHECK(approx(r.stats.weighted_error, weighted, 1e-12));
    CHECK(approx(r.stats.max_abs_weight_error, max_abs, 1e-12));
    CHECK(r.stats.exact_groups <= r.stats.groups);
    CHECK(r.stats.saturated_codes <= r.stats.elements);
    CHECK(r.stats.elements == sensitive.weights.values.size());

    // Group params reconstruct codes consistently in transformed/original space.
    bool recon_ok = true;
    for (const GroupParams & gp : r.group_params) {
        for (uint64_t idx = gp.element_start; idx < gp.element_end; ++idx) {
            const uint32_t j = static_cast<uint32_t>(
                idx % static_cast<uint64_t>(sensitive.weights.cols));
            const double w_trans =
                static_cast<double>(r.codes[static_cast<size_t>(idx)]) *
                    gp.scale +
                ((gp.scheme == Scheme::Symmetric) ? 0.0 : gp.offset);
            const double w_orig = w_trans / r.channel_scales[j];
            if (!approx(w_orig, static_cast<double>(r.dequantized[static_cast<size_t>(idx)]),
                        1e-5)) {
                recon_ok = false;
            }
        }
    }
    CHECK(recon_ok);

    // Receipt line deterministic and bounded.
    const std::string line1 = receipt_line(r);
    const std::string line2 = receipt_line(r);
    CHECK(line1 == line2);
    CHECK(line1.find("token=OK") != std::string::npos);
    CHECK(line1.find("method=awq") != std::string::npos);
    CHECK(line1.find("bits=4") != std::string::npos);
    CHECK(line1.find("checksum=") != std::string::npos);
    CHECK(line1.find("digest=") != std::string::npos);
    CHECK(line1.size() < 500u);
}

// ---------------------------------------------------------------------------
// Serialization, SHA/checksum, determinism, tamper
// ---------------------------------------------------------------------------

void test_serialization_and_tamper() {
    const QuantRequest req = make_sensitive_fixture();
    const QuantConfig cfg = base_config(4u, Method::Awq, Scheme::Symmetric);

    QuantResult first;
    CHECK(quantize(req, cfg, first) == Status::Ok);
    QuantResult second;
    CHECK(quantize(req, cfg, second) == Status::Ok);
    CHECK(first.digest == second.digest);
    CHECK(first.checksum == second.checksum);
    CHECK(first.codes == second.codes);
    CHECK(first.dequantized == second.dequantized);
    CHECK(first.group_params.size() == second.group_params.size());
    CHECK(first.input_sha256.size() == 64u);
    CHECK(first.calibration_sha256.size() == 64u);
    CHECK(first.config_sha256.size() == 64u);
    CHECK(first.params_sha256.size() == 64u);
    CHECK(first.codes_sha256.size() == 64u);
    CHECK(first.dequant_sha256.size() == 64u);
    CHECK(first.digest.size() == 64u);

    std::string text;
    std::string reason;
    CHECK(serialize_result(first, text, &reason) == Status::Ok);
    CHECK(text.find("fmt=weight_quant_calibrator\n") == 0u);
    CHECK(text.find("version=1\n") != std::string::npos);
    CHECK(text.find("checksum=") != std::string::npos);
    CHECK(text.find("sha256=") != std::string::npos);

    QuantResult round;
    CHECK(deserialize_result(text, round, &reason) == Status::Ok);
    CHECK_MSG(reason.empty(), reason);
    CHECK(round.status == Status::Ok);
    CHECK(round.method == Method::Awq);
    CHECK(round.scheme == Scheme::Symmetric);
    CHECK(round.bits == 4u);
    CHECK(round.rows == req.weights.rows);
    CHECK(round.cols == req.weights.cols);
    CHECK(round.samples == 64u);
    CHECK(round.group_params.size() == first.group_params.size());
    CHECK(round.channel_scales == first.channel_scales);
    CHECK(round.diag_importance == first.diag_importance);
    CHECK(round.stats.relative_output_error ==
          first.stats.relative_output_error);
    CHECK(round.checksum == first.checksum);
    CHECK(round.digest == first.digest);
    CHECK(round.codes.empty());
    CHECK(round.dequantized.empty());

    std::string reserialized;
    CHECK(serialize_result(round, reserialized, &reason) == Status::Ok);
    CHECK(reserialized == text);
    CHECK(verify_result(req, cfg, first, &reason) == Status::Ok);
    CHECK(verify_result(req, cfg, round, &reason) == Status::Ok);

    // Body tamper -> checksum mismatch RED.
    {
        std::string bad = text;
        const std::string key = "stats.relative_output_error=";
        const size_t pos = bad.find(key);
        CHECK(pos != std::string::npos);
        const size_t start = pos + key.size();
        const size_t end = bad.find('\n', start);
        bad.replace(start, end - start, "0.5");
        QuantResult out;
        std::string r;
        CHECK(deserialize_result(bad, out, &r) == Status::ChecksumMismatch);
        CHECK(out.status == Status::ChecksumMismatch);
        CHECK(r == "RED:checksum-mismatch");
        CHECK(status_is_red(out.status));
    }
    // Checksum line tamper.
    {
        std::string bad = text;
        const size_t pos = bad.find("checksum=");
        CHECK(pos != std::string::npos);
        const size_t start = pos + 9u;
        bad[start] = (bad[start] == '0') ? '1' : '0';
        QuantResult out;
        std::string r;
        CHECK(deserialize_result(bad, out, &r) == Status::ChecksumMismatch);
        CHECK(r == "RED:checksum-mismatch");
    }
    // SHA line tamper -> digest mismatch RED:tamper-detected.
    {
        std::string bad = text;
        const size_t pos = bad.rfind("sha256=");
        CHECK(pos != std::string::npos);
        const size_t start = pos + 7u;
        bad[start] = (bad[start] == '0') ? '1' : '0';
        QuantResult out;
        std::string r;
        CHECK(deserialize_result(bad, out, &r) == Status::DigestMismatch);
        CHECK(out.status == Status::DigestMismatch);
        CHECK(out.reason == "RED:tamper-detected");
        CHECK(r == "RED:tamper-detected");
    }
    // Truncation / malformed -> NODATA.
    {
        std::string bad = text.substr(0u, text.size() / 2u);
        QuantResult out;
        std::string r;
        CHECK(deserialize_result(bad, out, &r) ==
              Status::MalformedSerialization);
        CHECK(r == "NODATA:malformed-serialization");
        CHECK(status_is_nodata(out.status));
    }
    {
        std::string bad = text;
        bad.pop_back();
        QuantResult out;
        CHECK(deserialize_result(bad, out) ==
              Status::MalformedSerialization);
    }
    // Unsupported version (pre-check before checksum).
    {
        std::string bad = text;
        const size_t pos = bad.find("version=1");
        CHECK(pos != std::string::npos);
        bad.replace(pos, 9u, "version=2");
        QuantResult out;
        std::string r;
        CHECK(deserialize_result(bad, out, &r) ==
              Status::UnsupportedVersion);
        CHECK(r == "NODATA:unsupported-version");
    }
    // In-memory field tamper caught by serialize and verify.
    {
        QuantResult bad = first;
        bad.stats.relative_output_error += 0.125;
        std::string t;
        std::string r;
        CHECK(serialize_result(bad, t, &r) == Status::TamperDetected);
        CHECK(r == "RED:tamper-detected");
        CHECK(verify_result(req, cfg, bad, &r) == Status::TamperDetected);
        CHECK(r == "RED:tamper-detected");
    }
    // In-memory code artifact tamper caught by verify.
    {
        QuantResult bad = first;
        bad.codes[0] += 1;
        std::string r;
        CHECK(verify_result(req, cfg, bad, &r) == Status::TamperDetected);
        CHECK(r == "RED:tamper-detected");
    }
    {
        QuantResult bad = first;
        bad.dequantized[0] += 0.125f;
        std::string r;
        CHECK(verify_result(req, cfg, bad, &r) == Status::TamperDetected);
        CHECK(r == "RED:tamper-detected");
    }
}

// ---------------------------------------------------------------------------
// All method x scheme x bits combinations stay finite and bounded
// ---------------------------------------------------------------------------

void test_all_methods_schemes_bits() {
    const QuantRequest req = make_tiny_fixture(4u, 8u, 8u, 0xBEEFULL);
    const uint8_t bits_list[2] = {4u, 8u};
    const Scheme schemes[2] = {Scheme::Symmetric, Scheme::Asymmetric};
    const Method methods[4] = {Method::RoundToNearest, Method::UniformControl,
                               Method::Awq, Method::Gptq};
    for (uint8_t bits : bits_list) {
        for (Scheme scheme : schemes) {
            for (Method method : methods) {
                QuantConfig cfg = base_config(bits, method, scheme);
                cfg.block_size = 4u;
                QuantResult r;
                CHECK(quantize(req, cfg, r) == Status::Ok);
                CHECK(r.status == Status::Ok);
                CHECK(r.method == method);
                CHECK(r.scheme == scheme);
                CHECK(r.bits == bits);
                CHECK(std::isfinite(r.stats.relative_output_error));
                CHECK(std::isfinite(r.stats.weighted_error));
                CHECK(r.stats.relative_output_error >= 0.0);
                CHECK(r.stats.exact_groups <= r.stats.groups);
                check_code_ranges(r);
                if (method == Method::UniformControl) {
                    CHECK(r.group_params.size() == 1u);
                    CHECK(r.group_params[0].tensor_wide);
                } else {
                    CHECK(r.group_params.size() == 8u);
                }
                for (const GroupParams & gp : r.group_params) {
                    CHECK(gp.bits == bits);
                    CHECK(gp.scheme == scheme);
                    CHECK(gp.scale > 0.0);
                    CHECK(std::isfinite(gp.offset));
                    CHECK(gp.clip_ratio >= kMinClipRatio &&
                          gp.clip_ratio <= 1.0);
                }
            }
        }
    }
}

} // namespace

int main() {
    test_names_statuses_and_hashes();
    test_diagonal_hessian();
    test_sensitive_activation_aware_lowers_error();
    test_isotropic_honest_parity();
    test_calibration_and_guards();
    test_exact_reconstruction_and_fallback();
    test_controls_stats_and_receipt();
    test_serialization_and_tamper();
    test_all_methods_schemes_bits();

    std::printf("weight_quant_calibrator tests: passed=%d failed=%d\n",
                g_runner.passed, g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
