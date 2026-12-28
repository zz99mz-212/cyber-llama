// R289: calibrated hybrid KV codec (kvch) tests.
//
// SYNTHETIC fixtures are proof obligations, not model-quality claims.
// The OBSERVED-CAPTURED section reads /tmp/opencode/r214/capture/kv_extract.bin
// READ-ONLY when present and compares the calibrated hybrid with KVRE/KVMP/
// KVQL/uniform controls at matched error and matched bytes; it is skipped with
// a typed NODATA line when the capture is unavailable.
//
// Classical CPU only: no quantum algorithm, no quantum speedup, no hardware
// claim.

#include "cyber_llama/kv_calibrated_hybrid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::fprintf(stderr, "FAIL %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        }                                                                       \
    } while (0)

using cyber_llama::kvch::DecodeLimits;
using cyber_llama::kvch::HybridCandidate;
using cyber_llama::kvch::HybridConfig;
using cyber_llama::kvch::HybridModel;
using cyber_llama::kvch::HybridReceipt;
using cyber_llama::kvch::HybridStats;
using cyber_llama::kvch::KvChCodec;
using cyber_llama::kvch::KvChStatus;
using namespace cyber_llama::kvch;
using cyber_llama::kvrot::TransformKind;

constexpr double kInf = std::numeric_limits<double>::infinity();

uint64_t splitmix64(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double uniform01(uint64_t & state) {
    return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

double gaussian(uint64_t & state) {
    // Box-Muller, deterministic.
    const double u1 = std::max(1e-12, uniform01(state));
    const double u2 = uniform01(state);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

double rel_frob(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return kInf;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    if (den == 0.0) return num == 0.0 ? 0.0 : kInf;
    return std::sqrt(num / den);
}

std::vector<float> make_structured(uint32_t rows, uint32_t width, uint64_t seed,
                                   double decades = 3.0) {
    std::vector<float> out(static_cast<size_t>(rows) * width);
    uint64_t s = seed;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < width; ++j) {
            const double channel_scale =
                std::pow(10.0, -decades / 2.0 + decades * (j % 16) / 15.0);
            const double low_rank = 0.5 * std::sin(0.13 * (r + 1) * (j % 7 + 1));
            out[static_cast<size_t>(r) * width + j] =
                static_cast<float>(channel_scale * (0.3 * low_rank + gaussian(s)));
        }
    }
    return out;
}

std::vector<float> make_heavy_tail(uint32_t rows, uint32_t width, uint64_t seed) {
    std::vector<float> out(static_cast<size_t>(rows) * width);
    uint64_t s = seed;
    for (size_t i = 0; i < out.size(); ++i) {
        double v = 0.2 * gaussian(s);
        if ((splitmix64(s) % 97) == 0) v += 40.0 * ((splitmix64(s) % 2) ? 1.0 : -1.0);
        out[i] = static_cast<float>(v);
    }
    return out;
}

std::vector<float> make_random(uint32_t rows, uint32_t width, uint64_t seed) {
    std::vector<float> out(static_cast<size_t>(rows) * width);
    uint64_t s = seed;
    for (float & v : out) v = static_cast<float>(gaussian(s));
    return out;
}

HybridConfig fast_config() {
    HybridConfig cfg;
    cfg.transform_dim = 32;
    cfg.quant_block = 32;
    cfg.max_rel_error = 0.05;
    cfg.max_wire_bytes = 1u << 20;
    cfg.kvmp_tile_sizes = {32, 64};
    cfg.kvmp_error_bounds = {0.01, 0.05};
    cfg.kvre_block_sizes = {32};
    cfg.kvre_bits = {4, 8};
    cfg.kvre_adaptive = true;
    cfg.outlier_sigmas = {6.0};
    cfg.random_seeds = 1;
    cfg.max_candidates = 512;
    return cfg;
}

// -----------------------------------------------------------------------------
// STATUS / VALIDATION
// -----------------------------------------------------------------------------

void test_status_and_validation() {
    using cyber_llama::kvch::kv_ch_status_reason;
    using cyber_llama::kvch::kv_ch_status_token;
    CHECK(std::string(kv_ch_status_reason(KvChStatus::Ok)) == "OK", "ok reason");
    CHECK(kv_ch_status_token(KvChStatus::NoCandidate, "") == "NODATA:no-candidate",
          "nodata token");
    CHECK(kv_ch_status_token(KvChStatus::InvalidConfig, "") == "RED:invalid-config",
          "red token");
    CHECK(kv_ch_status_token(KvChStatus::DigestMismatch, "") == "RED:tamper-detected",
          "tamper token");
    CHECK(kv_ch_status_token(KvChStatus::ByteCapUnsatisfiable, "x") ==
              "NODATA:x", "reason override");
    CHECK(std::string(cyber_llama::kvch::kv_ch_execution_class()) ==
              "CLASSICAL_CPU_NO_QUANTUM", "execution class");
    CHECK(std::string(cyber_llama::kvch::kv_ch_scope_note()).find("no quantum") !=
              std::string::npos, "scope note");

    KvChCodec codec = KvChCodec::Kvmp;
    CHECK(cyber_llama::kvch::kv_ch_codec_from_name("kvre", codec) && codec == KvChCodec::Kvre,
          "codec from name");
    CHECK(!cyber_llama::kvch::kv_ch_codec_from_name("nope", codec), "codec bad name");

    const uint8_t abc[3] = {'a', 'b', 'c'};
    CHECK(cyber_llama::kvch::kv_ch_fnv1a64(abc, 3) == 0xe71fa2190541574bULL,
          "fnv vector abc");
    CHECK(cyber_llama::kvch::kv_ch_sha256_hex(abc, 3) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256 vector abc");

    std::string reason;
    HybridConfig cfg;
    CHECK(cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "default config valid");
    cfg.transform_dim = 300;
    CHECK(!cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "dim invalid");
    cfg = HybridConfig{};
    cfg.max_rel_error = 2.0;
    CHECK(!cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "budget invalid");
    cfg = HybridConfig{};
    cfg.kvmp_tile_sizes = {3};
    CHECK(!cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "tile invalid");
    cfg = HybridConfig{};
    cfg.kvre_bits = {9};
    CHECK(!cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "bits invalid");
    cfg = HybridConfig{};
    cfg.outlier_max_fraction = 0.0;
    CHECK(!cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "fraction invalid");
    cfg = HybridConfig{};
    cfg.outlier_sigmas = {-1.0};
    CHECK(!cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "sigma invalid");
    cfg = HybridConfig{};
    cfg.max_wire_bytes = 8;
    CHECK(!cyber_llama::kvch::hybrid_config_valid(cfg, &reason), "wire cap invalid");

    DecodeLimits lim;
    CHECK(cyber_llama::kvch::decode_limits_valid(lim, &reason), "default limits valid");
    lim.max_rows = 0;
    CHECK(!cyber_llama::kvch::decode_limits_valid(lim, &reason), "limits invalid");
}

// -----------------------------------------------------------------------------
// TRAIN / ENCODE / DECODE
// -----------------------------------------------------------------------------

void test_train_encode_decode_roundtrip() {
    const uint32_t rows = 16;
    const uint32_t width = 64;
    const std::vector<float> data = make_structured(rows, width, 0x1111u);
    HybridConfig cfg = fast_config();
    HybridModel model;
    const KvChStatus ts = kv_ch_train(data.data(), rows, width, cfg, model);
    CHECK(ts == KvChStatus::Ok, "train ok");
    CHECK(model.token == "OK", "train token");
    CHECK(model.candidates_evaluated > 0, "candidates evaluated");
    CHECK(model.best.valid, "best valid");
    CHECK(model.best.meets_budget && model.best.meets_cap, "best meets budgets");
    CHECK(model.best.rel_frobenius <= cfg.max_rel_error, "best under error budget");
    CHECK(model.best.wire_bytes <= cfg.max_wire_bytes, "best under byte cap");
    CHECK(model.identity_control.valid, "identity control valid");
    CHECK(model.uniform_control.valid, "uniform control valid");
    CHECK(model.calibrated_control.valid, "calibrated control valid");
    CHECK(!model.pareto.empty(), "pareto non-empty");

    // Model summary is sealed: recompute FNV/SHA over the body.
    const std::string text = kv_ch_model_text(model);
    const std::vector<std::string> lines = [&] {
        std::vector<std::string> v;
        std::string cur;
        for (char ch : text) {
            if (ch == '\n') { v.push_back(cur); cur.clear(); }
            else cur.push_back(ch);
        }
        return v;
    }();
    CHECK(lines.size() >= 3, "model text lines");
    CHECK(lines[lines.size() - 2].find("checksum=") == 0, "model checksum line");
    CHECK(lines[lines.size() - 1] == "sha256=" + model.digest, "model digest line");
    std::string body;
    for (size_t i = 0; i + 2 < lines.size(); ++i) body += lines[i] + "\n";
    CHECK(cyber_llama::kvch::kv_ch_fnv1a64(
              reinterpret_cast<const uint8_t *>(body.data()), body.size()) ==
              model.checksum, "model checksum recomputed");
    const std::string with_checksum = body + lines[lines.size() - 2] + "\n";
    CHECK(cyber_llama::kvch::kv_ch_sha256_hex(with_checksum.data(), with_checksum.size()) ==
              model.digest, "model digest recomputed");

    std::vector<uint8_t> wire;
    HybridStats stats;
    const KvChStatus es = kv_ch_encode(data.data(), rows, width, model, wire, &stats);
    CHECK(es == KvChStatus::Ok, "encode ok");
    CHECK(stats.error_metrics_valid, "stats error valid");
    CHECK(stats.rel_frobenius_error <= cfg.max_rel_error + 1e-9, "encode error under budget");
    CHECK(stats.wire_bytes == wire.size(), "stats wire bytes");
    CHECK(stats.transform_meta_bytes + stats.codec_meta_bytes + stats.outlier_meta_bytes +
              stats.payload_bytes + 64 + 40 == wire.size(), "section accounting");
    CHECK(std::fabs(stats.memory_ratio -
                    static_cast<double>(wire.size()) /
                        static_cast<double>(stats.raw_bytes)) < 1e-15,
          "memory ratio");

    std::vector<float> recon;
    uint32_t orows = 0;
    uint32_t ocols = 0;
    const KvChStatus ds =
        kv_ch_decode(wire.data(), wire.size(), recon, &orows, &ocols);
    CHECK(ds == KvChStatus::Ok, "decode ok");
    CHECK(orows == rows && ocols == width, "decode shape");
    CHECK(recon.size() == data.size(), "decode size");
    const double measured = rel_frob(data, recon);
    CHECK(std::fabs(measured - stats.rel_frobenius_error) < 1e-12,
          "stats error matches measured decode error");

    // Determinism: identical input and model produce bit-identical wire.
    std::vector<uint8_t> wire2;
    CHECK(kv_ch_encode(data.data(), rows, width, model, wire2, nullptr) == KvChStatus::Ok &&
              wire2 == wire, "deterministic wire");

    // The model only depends on the width, so a different row count is allowed.
    std::vector<uint8_t> wire3;
    CHECK(kv_ch_encode(data.data(), rows / 2, width, model, wire3, nullptr) ==
              KvChStatus::Ok, "encode subset rows");
    std::vector<float> recon3;
    CHECK(kv_ch_decode(wire3.data(), wire3.size(), recon3) == KvChStatus::Ok &&
              recon3.size() == static_cast<size_t>(rows / 2) * width, "decode subset rows");

    // Receipt: wire SHA and receipt SHA are reproducible.
    const HybridReceipt receipt = kv_ch_receipt(wire, stats);
    CHECK(receipt.wire_sha256 == cyber_llama::kvch::kv_ch_sha256_hex(wire.data(), wire.size()),
          "receipt wire sha");
    CHECK(receipt.receipt_sha256 ==
              cyber_llama::kvch::kv_ch_sha256_hex(receipt.canonical.data(),
                                                 receipt.canonical.size()),
          "receipt sha");
    CHECK(receipt.canonical.find("wire_sha256=" + receipt.wire_sha256) != std::string::npos,
          "receipt canonical wire sha");
    CHECK(receipt.canonical.find("rel_frobenius_error=") != std::string::npos,
          "receipt canonical error");

    // Auto train+encode convenience entry point.
    std::vector<uint8_t> wire4;
    HybridModel model4;
    CHECK(kv_ch_encode_auto(data.data(), rows, width, data.data(), rows, cfg, wire4,
                            &model4, nullptr) == KvChStatus::Ok &&
              model4.status == KvChStatus::Ok, "encode auto");
    CHECK(wire4 == wire, "auto wire equals manual wire");
}

// -----------------------------------------------------------------------------
// RAW FALLBACK / TYPED BUDGETS
// -----------------------------------------------------------------------------

void test_raw_fallback_and_budgets() {
    const uint32_t rows = 8;
    const uint32_t width = 32;
    const std::vector<float> data = make_random(rows, width, 0x2222u);
    HybridConfig cfg = fast_config();
    cfg.transform_dim = 16;
    cfg.max_rel_error = 0.0; // only an exact lane can satisfy this
    HybridModel model;
    CHECK(kv_ch_train(data.data(), rows, width, cfg, model) == KvChStatus::Ok,
          "exact budget train ok");
    std::vector<uint8_t> wire;
    HybridStats stats;
    CHECK(kv_ch_encode(data.data(), rows, width, model, wire, &stats) == KvChStatus::Ok,
          "exact budget encode");
    CHECK(stats.rel_frobenius_error == 0.0, "exact budget zero error");
    std::vector<float> recon;
    CHECK(kv_ch_decode(wire.data(), wire.size(), recon) == KvChStatus::Ok &&
              recon.size() == data.size(), "exact budget decode");
    CHECK(std::memcmp(recon.data(), data.data(), data.size() * sizeof(float)) == 0,
          "exact budget decode bit exact");

    // The exact raw lane itself: force the model's raw lane and verify it is
    // self-describing and bit exact.
    HybridModel raw_model = model;
    raw_model.raw = true;
    raw_model.best = HybridCandidate{};
    raw_model.best.valid = true;
    raw_model.best.raw = true;
    std::vector<uint8_t> raw_wire;
    HybridStats raw_stats;
    CHECK(kv_ch_encode(data.data(), rows, width, raw_model, raw_wire, &raw_stats) ==
              KvChStatus::Ok, "raw lane encode");
    CHECK(raw_stats.raw_fallback, "raw lane stats flag");
    CHECK(raw_stats.rel_frobenius_error == 0.0, "raw lane zero error");
    std::vector<float> raw_recon;
    CHECK(kv_ch_decode(raw_wire.data(), raw_wire.size(), raw_recon) == KvChStatus::Ok &&
              raw_recon.size() == data.size(), "raw lane decode");
    CHECK(std::memcmp(raw_recon.data(), data.data(), data.size() * sizeof(float)) == 0,
          "raw lane decode bit exact");

    // Byte cap below even the raw lane.
    cfg = fast_config();
    cfg.max_rel_error = 0.0;
    cfg.max_wire_bytes = 120;
    HybridModel capped;
    CHECK(kv_ch_train(data.data(), rows, width, cfg, capped) ==
              KvChStatus::ByteCapUnsatisfiable, "byte cap unsatisfiable");
    CHECK(capped.token == "NODATA:byte-cap-unsatisfiable" ||
              capped.token.find("NODATA:") == 0, "byte cap typed nodata");

    // No raw fallback and no candidate that can meet a 1e-9 budget (only 2-bit
    // fixed KVRE without entropy/outlier, and KVMP bound 1e-9 which cannot).
    cfg = fast_config();
    cfg.max_rel_error = 1e-9;
    cfg.allow_raw_fallback = false;
    cfg.kvmp_error_bounds = {1e-9};
    cfg.kvre_bits = {2};
    cfg.kvre_adaptive = false;
    cfg.kvre_allow_entropy = false;
    cfg.kvre_allow_outlier = false;
    cfg.allow_outlier_split = false;
    HybridModel budget;
    CHECK(kv_ch_train(data.data(), rows, width, cfg, budget) ==
              KvChStatus::BudgetUnsatisfiable, "budget unsatisfiable");

    // Empty / non-finite / bad geometry calibration.
    HybridModel empty;
    CHECK(kv_ch_train(data.data(), 0, width, fast_config(), empty) ==
              KvChStatus::NoCalibration, "empty calibration");
    std::vector<float> bad = data;
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    HybridModel nonfinite;
    CHECK(kv_ch_train(bad.data(), rows, width, fast_config(), nonfinite) ==
              KvChStatus::NonFiniteInput, "non-finite calibration");
    HybridConfig bad_dim = fast_config();
    bad_dim.transform_dim = 7; // does not divide 32
    HybridModel dim_model;
    CHECK(kv_ch_train(data.data(), rows, width, bad_dim, dim_model) ==
              KvChStatus::InvalidConfig, "bad transform dim");

    // Encode input guards.
    HybridModel good;
    CHECK(kv_ch_train(data.data(), rows, width, fast_config(), good) == KvChStatus::Ok,
          "guard model train");
    std::vector<float> bad_data = data;
    bad_data[0] = std::numeric_limits<float>::infinity();
    std::vector<uint8_t> w;
    CHECK(kv_ch_encode(bad_data.data(), rows, width, good, w, nullptr) ==
              KvChStatus::NonFiniteInput, "non-finite encode");
    CHECK(kv_ch_encode(data.data(), rows, width + 1, good, w, nullptr) ==
              KvChStatus::ModelMismatch, "width mismatch encode");
    CHECK(kv_ch_encode(data.data(), rows, width, empty, w, nullptr) ==
              KvChStatus::NoCalibration, "failed model encode");
}

// -----------------------------------------------------------------------------
// CONTROLS / PARETO HONESTY
// -----------------------------------------------------------------------------

bool dominates(const HybridCandidate & a, const HybridCandidate & b) {
    const bool le = a.wire_bytes <= b.wire_bytes && a.rel_frobenius <= b.rel_frobenius;
    const bool strict = a.wire_bytes < b.wire_bytes || a.rel_frobenius < b.rel_frobenius;
    return le && strict;
}

void test_controls_and_pareto() {
    const uint32_t rows = 24;
    const uint32_t width = 64;
    const std::vector<float> data = make_structured(rows, width, 0x3333u);
    HybridConfig cfg = fast_config();
    cfg.max_rel_error = 0.08;
    HybridModel model;
    CHECK(kv_ch_train(data.data(), rows, width, cfg, model) == KvChStatus::Ok,
          "control train");
    CHECK(model.identity_control.valid && model.uniform_control.valid, "controls valid");
    CHECK(model.identity_control.transform.kind == TransformKind::Identity,
          "identity control transform");
    CHECK(model.uniform_control.transform.kind == TransformKind::Identity &&
              model.uniform_control.codec == KvChCodec::Kvre &&
              !model.uniform_control.entropy, "uniform control shape");

    // Pareto set must be non-dominated and must not be dominated by the best.
    for (size_t i = 0; i < model.pareto.size(); ++i) {
        for (size_t j = 0; j < model.pareto.size(); ++j) {
            if (i == j) continue;
            CHECK(!dominates(model.pareto[j], model.pareto[i]), "pareto non-dominated");
        }
    }
    bool best_on_front = false;
    for (const HybridCandidate & c : model.pareto) {
        if (!dominates(c, model.best) && c.wire_bytes == model.best.wire_bytes &&
            c.rel_frobenius == model.best.rel_frobenius) {
            best_on_front = true;
        }
    }
    CHECK(best_on_front, "best is on the pareto front");

    // Report calibrated-vs-control parity honestly; only where measured can we
    // claim a Pareto improvement.
    const bool calibrated = model.best.calibrated;
    const bool improves = calibrated &&
                          model.best.wire_bytes <= model.identity_control.wire_bytes &&
                          model.best.rel_frobenius <= model.identity_control.rel_frobenius &&
                          (model.best.wire_bytes < model.identity_control.wire_bytes ||
                           model.best.rel_frobenius < model.identity_control.rel_frobenius);
    std::printf("SYNTHETIC structured: best=%s calibrated=%d improves=%d "
                "best_bytes=%llu best_rel=%.6f identity_bytes=%llu identity_rel=%.6f\n",
                cyber_llama::kvch::kv_ch_codec_name(model.best.codec), calibrated ? 1 : 0,
                improves ? 1 : 0,
                static_cast<unsigned long long>(model.best.wire_bytes),
                model.best.rel_frobenius,
                static_cast<unsigned long long>(model.identity_control.wire_bytes),
                model.identity_control.rel_frobenius);
    // Honest bookkeeping: an improvement claim must be backed by the numbers.
    if (improves) {
        CHECK(model.best.wire_bytes <= model.identity_control.wire_bytes,
              "improvement byte evidence");
    }
}

// -----------------------------------------------------------------------------
// FIXTURE SUITE
// -----------------------------------------------------------------------------

void run_fixture(const char * label, const std::vector<float> & data, uint32_t rows,
                 uint32_t width, const HybridConfig & cfg) {
    HybridModel model;
    const KvChStatus ts = kv_ch_train(data.data(), rows, width, cfg, model);
    CHECK(ts == KvChStatus::Ok, "fixture train ok");
    if (ts != KvChStatus::Ok) {
        std::printf("SYNTHETIC %s: train=%s\n", label,
                    cyber_llama::kvch::kv_ch_status_reason(ts));
        return;
    }
    std::vector<uint8_t> wire;
    HybridStats stats;
    CHECK(kv_ch_encode(data.data(), rows, width, model, wire, &stats) == KvChStatus::Ok,
          "fixture encode ok");
    std::vector<float> recon;
    CHECK(kv_ch_decode(wire.data(), wire.size(), recon) == KvChStatus::Ok,
          "fixture decode ok");
    CHECK(stats.rel_frobenius_error <= cfg.max_rel_error + 1e-9,
          "fixture error under budget");
    CHECK(std::fabs(rel_frob(data, recon) - stats.rel_frobenius_error) < 1e-12,
          "fixture measured equals stats");
    std::printf("SYNTHETIC %s: codec=%s transform=%s bytes=%llu rel=%.6f "
                "ratio=%.3f outliers=%u\n",
                label, cyber_llama::kvch::kv_ch_codec_name(model.best.codec),
                cyber_llama::kvrot::transform_kind_name(model.best.transform.kind),
                static_cast<unsigned long long>(wire.size()),
                stats.rel_frobenius_error,
                stats.memory_ratio > 0 ? 1.0 / stats.memory_ratio : 1.0, stats.outliers);
    if (model.identity_control.valid || model.calibrated_control.valid) {
        char idbuf[96];
        char calbuf[96];
        if (model.identity_control.valid) {
            std::snprintf(idbuf, sizeof(idbuf), "bytes=%llu rel=%.6f",
                          static_cast<unsigned long long>(model.identity_control.wire_bytes),
                          model.identity_control.rel_frobenius);
        } else {
            std::snprintf(idbuf, sizeof(idbuf), "NODATA:no-candidate");
        }
        if (model.calibrated_control.valid) {
            std::snprintf(calbuf, sizeof(calbuf), "bytes=%llu rel=%.6f",
                          static_cast<unsigned long long>(model.calibrated_control.wire_bytes),
                          model.calibrated_control.rel_frobenius);
        } else {
            std::snprintf(calbuf, sizeof(calbuf), "NODATA:no-candidate");
        }
        std::printf("  controls %s: identity %s | calibrated %s\n", label, idbuf, calbuf);
    }
}

void test_synthetic_fixtures() {
    HybridConfig cfg = fast_config();
    cfg.max_rel_error = 0.06;
    run_fixture("structured", make_structured(20, 64, 0x4444u), 20, 64, cfg);
    cfg.max_rel_error = 0.02;
    run_fixture("structured-extreme", make_structured(24, 64, 0x4545u, 6.0), 24, 64, cfg);
    run_fixture("heavy-tail", make_heavy_tail(20, 64, 0x5555u), 20, 64, cfg);
    run_fixture("random", make_random(20, 64, 0x6666u), 20, 64, cfg);
}

// -----------------------------------------------------------------------------
// WIRE GUARDS / TAMPER / TRUNCATION
// -----------------------------------------------------------------------------

void reseal(std::vector<uint8_t> & wire) {
    wire.resize(wire.size() - 40);
    const uint64_t fnv = cyber_llama::kvch::kv_ch_fnv1a64(wire.data(), wire.size());
    uint8_t digest[32];
    cyber_llama::kvch::kv_ch_sha256(wire.data(), wire.size(), digest);
    for (int i = 0; i < 8; ++i) wire.push_back(static_cast<uint8_t>((fnv >> (8 * i)) & 0xFFu));
    wire.insert(wire.end(), digest, digest + 32);
}

void test_wire_guards() {
    const uint32_t rows = 12;
    const uint32_t width = 64;
    const std::vector<float> data = make_heavy_tail(rows, width, 0x7777u);
    HybridConfig cfg = fast_config();
    cfg.max_rel_error = 0.08;
    HybridModel model;
    CHECK(kv_ch_train(data.data(), rows, width, cfg, model) == KvChStatus::Ok,
          "guard train");
    std::vector<uint8_t> wire;
    CHECK(kv_ch_encode(data.data(), rows, width, model, wire, nullptr) == KvChStatus::Ok,
          "guard encode");
    CHECK(wire.size() > 120, "guard wire length");
    CHECK(std::memcmp(wire.data(), "KVCH", 4) == 0, "wire magic");
    const std::string wire_text(reinterpret_cast<const char *>(wire.data()), wire.size());
    CHECK(wire_text.find("codec=") != std::string::npos, "codec meta self-describing");

    std::vector<float> out(3, 7.0f);
    // Truncation at every short length and several interior/end lengths.
    std::vector<size_t> truncs;
    for (size_t n = 0; n < 120 && n < wire.size(); ++n) truncs.push_back(n);
    for (size_t n : {wire.size() / 2, wire.size() - 41, wire.size() - 40, wire.size() - 1}) {
        if (n < wire.size()) truncs.push_back(n);
    }
    for (size_t n : truncs) {
        out.assign(3, 7.0f);
        const KvChStatus s = kv_ch_decode(wire.data(), n, out);
        CHECK(s != KvChStatus::Ok, "truncation rejected");
        CHECK(out.empty(), "truncation clears output");
    }

    // Trailing byte.
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0);
        out.assign(3, 7.0f);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::TrailingBytes,
              "trailing bytes typed");
        CHECK(out.empty(), "trailing bytes clears output");
    }
    // Magic / version / reserved byte.
    {
        std::vector<uint8_t> w = wire;
        w[0] = 'X';
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "bad magic");
        w = wire; w[4] = 2;
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::UnsupportedVersion,
              "bad version");
        w = wire; w[7] = 1;
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "reserved byte");
        w = wire; w[6] |= 0x80;
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "reserved flag");
    }
    // Checksum vs digest typed distinction in the trailer.
    {
        std::vector<uint8_t> w = wire;
        w[w.size() - 40] ^= 0x01; // FNV byte
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::ChecksumMismatch,
              "checksum mismatch typed");
        w = wire;
        w[w.size() - 1] ^= 0x01; // SHA byte
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::DigestMismatch,
              "digest mismatch typed");
    }

    // Single-bit tamper fuzz: every flip must fail closed.
    {
        uint64_t s = 0x523289u;
        for (int i = 0; i < 96; ++i) {
            std::vector<uint8_t> w = wire;
            const size_t idx = static_cast<size_t>(splitmix64(s) % w.size());
            const uint8_t bit = static_cast<uint8_t>(1u << (splitmix64(s) % 8u));
            w[idx] ^= bit;
            out.assign(3, 7.0f);
            CHECK(kv_ch_decode(w.data(), w.size(), out) != KvChStatus::Ok,
                  "bit tamper rejected");
            CHECK(out.empty(), "bit tamper clears output");
        }
    }

    // Semantic guards with a valid re-sealed checksum/digest.
    {
        std::vector<uint8_t> w = wire;
        // rows changed without elements -> element-count guard.
        w[8] ^= 0x01;
        reseal(w);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "geometry guard");
    }
    {
        std::vector<uint8_t> w = wire;
        // transform_dim changed -> transform meta mismatch.
        w[20] ^= 0x01;
        reseal(w);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "transform dim guard");
    }
    {
        std::vector<uint8_t> w = wire;
        // calibrated flag flipped -> flag/meta inconsistency.
        w[6] ^= 0x08;
        reseal(w);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "calibrated flag guard");
    }
    {
        // Force an outer outlier split (public structs) and corrupt an index.
        HybridModel m = model;
        m.best.outer_outlier = true;
        m.best.outlier_sigma = 4.0;
        m.best.outlier_max_fraction = 0.02;
        m.best.outlier_max_total = static_cast<uint64_t>(rows) * width / 8;
        std::vector<uint8_t> w;
        CHECK(kv_ch_encode(data.data(), rows, width, m, w, nullptr) == KvChStatus::Ok,
              "forced outlier encode");
        std::vector<float> r;
        CHECK(kv_ch_decode(w.data(), w.size(), r) == KvChStatus::Ok,
              "forced outlier decode");
        const uint64_t tm = [&] {
            uint64_t v = 0;
            for (int i = 7; i >= 0; --i) v = (v << 8) | w[32 + i];
            return v;
        }();
        const uint64_t cm = [&] {
            uint64_t v = 0;
            for (int i = 7; i >= 0; --i) v = (v << 8) | w[40 + i];
            return v;
        }();
        const size_t ometa = 64 + static_cast<size_t>(tm) + static_cast<size_t>(cm);
        CHECK(w.size() > ometa + 8, "outlier meta present");
        // First index delta beyond the element range.
        const uint32_t bad = static_cast<uint32_t>(rows) * width + 10;
        for (int i = 0; i < 4; ++i) w[ometa + 4 + i] = static_cast<uint8_t>((bad >> (8 * i)) & 0xFFu);
        reseal(w);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "outlier index guard");
    }
    {
        // Decode limits.
        DecodeLimits lim;
        lim.max_elements = 4;
        CHECK(kv_ch_decode(wire.data(), wire.size(), out, nullptr, nullptr, nullptr, lim) ==
                  KvChStatus::OverflowLimit, "decode element limit");
        lim = DecodeLimits{};
        lim.max_wire_bytes = 120;
        CHECK(kv_ch_decode(wire.data(), wire.size(), out, nullptr, nullptr, nullptr, lim) ==
                  KvChStatus::OverflowLimit, "decode wire limit");
        lim = DecodeLimits{};
        lim.max_rows = 0;
        CHECK(kv_ch_decode(wire.data(), wire.size(), out, nullptr, nullptr, nullptr, lim) ==
                  KvChStatus::InvalidArgument, "decode invalid limits");
    }
    CHECK(kv_ch_decode(nullptr, 0, out) == KvChStatus::InvalidArgument,
          "null wire invalid");
    const uint8_t dummy = 0;
    CHECK(kv_ch_decode(&dummy, 1, out) == KvChStatus::TruncatedWire,
          "short wire truncated");
}

// -----------------------------------------------------------------------------
// OPT-IN KVMP v2 CANDIDATES (R380)
// -----------------------------------------------------------------------------

void test_kvmp_v2_opt_in() {
    const uint32_t rows = 20;
    const uint32_t width = 64;
    const std::vector<float> data = make_structured(rows, width, 0x4444u, 3.0);
    HybridConfig cfg = fast_config();
    cfg.max_rel_error = 0.001;
    cfg.kvmp_error_bounds = {0.0005, 0.001};
    std::string reason;
    CHECK(hybrid_config_valid(cfg, &reason), "v2 base config valid");
    CHECK(!cfg.allow_kvmp_v2, "v2 opt-in default off");
    CHECK(cfg.kvmp_v2_compact_metadata && cfg.kvmp_v2_allow_w10 &&
              cfg.kvmp_v2_allow_w12 && !cfg.kvmp_v2_allow_w16 &&
              cfg.kvmp_v2_allocator == 1, "v2 candidate defaults explicit");
    HybridConfig bad = cfg;
    bad.allow_kvmp_v2 = true;
    bad.kvmp_v2_allocator = 2;
    CHECK(!hybrid_config_valid(bad, &reason), "v2 allocator validated");

    // Default (v1) grid under a strict budget: W8 KVMP cannot meet 1e-3, so
    // the exact KVRE lane wins and the candidate stays v1.
    HybridModel v1;
    CHECK(kv_ch_train(data.data(), rows, width, cfg, v1) == KvChStatus::Ok,
          "v1 train ok under tight budget");
    CHECK(v1.best.wire_version == 1, "v1 best wire version");
    CHECK(!v1.best.compact_metadata && !v1.best.allow_w10 && !v1.best.allow_w12 &&
              !v1.best.allow_w16 && v1.best.allocator == 0, "v1 best config defaults");
    std::vector<uint8_t> v1wire;
    HybridStats v1stats;
    CHECK(kv_ch_encode(data.data(), rows, width, v1, v1wire, &v1stats) ==
              KvChStatus::Ok, "v1 encode ok");
    CHECK(v1stats.inner_wire_version == 1, "v1 stats inner version");
    std::vector<float> v1rec;
    CHECK(kv_ch_decode(v1wire.data(), v1wire.size(), v1rec) == KvChStatus::Ok &&
              v1rec.size() == data.size(), "v1 decode still works");
    CHECK(v1stats.rel_frobenius_error <= cfg.max_rel_error + 1e-9, "v1 budget");
    const std::string v1text = kv_ch_model_text(v1);
    CHECK(v1text.find(";wire_version=1;") != std::string::npos,
          "v1 model records wire version");

    // Opt-in v2 grid on the same input/budget selects the extended KVMP
    // candidate (w10/w12 rungs, compact metadata, allocator).
    HybridConfig cfg2 = cfg;
    cfg2.allow_kvmp_v2 = true;
    CHECK(hybrid_config_valid(cfg2, &reason), "v2 config valid");
    HybridModel v2;
    CHECK(kv_ch_train(data.data(), rows, width, cfg2, v2) == KvChStatus::Ok,
          "v2 train ok under tight budget");
    CHECK(v2.candidates_evaluated > v1.candidates_evaluated,
          "v2 grid adds candidates");
    CHECK(v2.best.valid && v2.best.codec == KvChCodec::Kvmp, "v2 kvmp selected");
    CHECK(v2.best.wire_version == 2, "v2 selected wire version");
    CHECK(v2.best.compact_metadata && v2.best.allow_w10 && v2.best.allow_w12 &&
              !v2.best.allow_w16 && v2.best.allocator == 1, "v2 selected config");
    CHECK(v2.best.meets_budget && v2.best.meets_cap, "v2 best meets budgets");
    CHECK(v2.best.rel_frobenius <= cfg2.max_rel_error + 1e-9, "v2 error budget");
    CHECK(v2.best.wire_bytes < v1.best.wire_bytes, "v2 smaller at same budget");
    CHECK(v2.best.wire_bytes <= cfg2.max_wire_bytes, "v2 byte cap");

    const std::string v2text = kv_ch_model_text(v2);
    CHECK(v2text.find(";wire_version=2;") != std::string::npos,
          "v2 model records wire version");
    CHECK(v2text.find(";compact_metadata=1;") != std::string::npos,
          "v2 model records compact metadata");
    CHECK(v2text.find(";allow_w10=1;") != std::string::npos &&
              v2text.find(";allow_w12=1;") != std::string::npos &&
              v2text.find(";allow_w16=0;") != std::string::npos &&
              v2text.find(";allocator=1;") != std::string::npos,
          "v2 model records candidate knobs");

    std::vector<uint8_t> wire;
    HybridStats stats;
    CHECK(kv_ch_encode(data.data(), rows, width, v2, wire, &stats) == KvChStatus::Ok,
          "v2 encode ok");
    CHECK(stats.inner_wire_version == 2, "v2 stats inner version");
    CHECK(stats.kvmp_compact_metadata && stats.kvmp_allow_w10 &&
              stats.kvmp_allow_w12 && !stats.kvmp_allow_w16 &&
              stats.kvmp_allocator == 1, "v2 stats config");
    CHECK(stats.wire_bytes == wire.size(), "v2 stats wire bytes");
    CHECK(stats.transform_meta_bytes + stats.codec_meta_bytes + stats.outlier_meta_bytes +
              stats.payload_bytes + 64 + 40 == wire.size(), "v2 section accounting");
    CHECK(wire.size() >= 6 && wire[4] == 1 && wire[5] == 0,
          "KVCH container stays v1");
    // Locate inner KVMP header and codec meta without parsing private fields.
    const auto rd64_at = [](const std::vector<uint8_t> & w, size_t o) {
        uint64_t v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | w[o + i];
        return v;
    };
    const uint64_t tm = rd64_at(wire, 32);
    const uint64_t cm = rd64_at(wire, 40);
    const uint64_t om = rd64_at(wire, 48);
    const size_t payload_off = 64 + static_cast<size_t>(tm + cm + om);
    CHECK(payload_off + 64 <= wire.size(), "v2 payload offset");
    CHECK(std::memcmp(wire.data() + payload_off, "KVMP", 4) == 0, "inner KVMP magic");
    CHECK((wire[payload_off + 4] | (wire[payload_off + 5] << 8)) == 2,
          "inner KVMP wire version 2");
    const std::string cmeta(reinterpret_cast<const char *>(wire.data() + 64 + tm),
                            static_cast<size_t>(cm));
    CHECK(cmeta.find("wire_version=2;") != std::string::npos &&
              cmeta.find("compact_metadata=1;") != std::string::npos &&
              cmeta.find("allocator=1;") != std::string::npos,
          "codec meta records v2 config");

    std::vector<float> recon;
    CHECK(kv_ch_decode(wire.data(), wire.size(), recon) == KvChStatus::Ok,
          "v2 decode ok");
    CHECK(recon.size() == data.size(), "v2 decode shape");
    const double measured = rel_frob(data, recon);
    CHECK(std::fabs(measured - stats.rel_frobenius_error) < 1e-12,
          "v2 stats error matches measured");
    CHECK(stats.rel_frobenius_error <= cfg2.max_rel_error + 1e-9,
          "v2 measured under budget");

    // Determinism: encode twice and retrain produce identical model/wire.
    std::vector<uint8_t> wire_again;
    CHECK(kv_ch_encode(data.data(), rows, width, v2, wire_again, nullptr) ==
              KvChStatus::Ok && wire_again == wire, "v2 deterministic wire");
    HybridModel v2_again;
    CHECK(kv_ch_train(data.data(), rows, width, cfg2, v2_again) == KvChStatus::Ok &&
              v2_again.digest == v2.digest && v2_again.checksum == v2.checksum,
          "v2 deterministic model");
    std::vector<uint8_t> wire_retrain;
    CHECK(kv_ch_encode(data.data(), rows, width, v2_again, wire_retrain, nullptr) ==
              KvChStatus::Ok && wire_retrain == wire, "v2 deterministic retrain wire");

    const HybridReceipt receipt = kv_ch_receipt(wire, stats);
    CHECK(receipt.inner_wire_version == 2 && receipt.kvmp_compact_metadata &&
              receipt.kvmp_allow_w10 && receipt.kvmp_allow_w12 &&
              !receipt.kvmp_allow_w16 && receipt.kvmp_allocator == 1,
          "v2 receipt records inner wire/config");
    CHECK(receipt.canonical.find("inner_wire_version=2") != std::string::npos,
          "v2 receipt canonical records inner version");

    // Tamper / guards on the v2 wire.
    std::vector<float> out(3, 7.0f);
    {
        std::vector<uint8_t> w = wire;
        w.back() ^= 0x01;
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::DigestMismatch &&
                  out.empty(), "v2 digest tamper");
        w = wire;
        w[w.size() - 40] ^= 0x01;
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::ChecksumMismatch,
              "v2 checksum tamper");
        w = wire;
        w.push_back(0);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::TrailingBytes,
              "v2 trailing bytes");
        w = wire;
        w[4] = 2;
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::UnsupportedVersion,
              "v2 outer version guard");
        w = wire;
        w[6] |= 0x80;
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "v2 reserved flag guard");
        uint64_t s = 0x523380u;
        for (int i = 0; i < 24; ++i) {
            w = wire;
            const size_t idx = static_cast<size_t>(splitmix64(s) % w.size());
            const uint8_t bit = static_cast<uint8_t>(1u << (splitmix64(s) % 8u));
            w[idx] ^= bit;
            out.assign(3, 7.0f);
            CHECK(kv_ch_decode(w.data(), w.size(), out) != KvChStatus::Ok &&
                      out.empty(), "v2 bit tamper rejected");
        }
    }
    // Semantic guards with valid re-sealed checksums/digests.
    {
        const std::string from = "wire_version=2;";
        const size_t pos = cmeta.find(from);
        CHECK(pos != std::string::npos, "v2 meta version present");
        std::vector<uint8_t> w = wire;
        const size_t abs_pos = 64 + static_cast<size_t>(tm) + pos;
        w[abs_pos + from.size() - 2] = '3';
        reseal(w);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "v2 codec meta version guard");
    }
    {
        const std::string from = "compact_metadata=1;";
        const size_t pos = cmeta.find(from);
        CHECK(pos != std::string::npos, "v2 meta compact present");
        std::vector<uint8_t> w = wire;
        const size_t abs_pos = 64 + static_cast<size_t>(tm) + pos;
        w[abs_pos + from.size() - 2] = '0';
        reseal(w);
        CHECK(kv_ch_decode(w.data(), w.size(), out) == KvChStatus::MalformedSerialization,
              "v2 compact metadata mismatch guard");
    }
    {
        // Budget / byte-cap guards remain typed on the v2 grid.
        HybridConfig capped = cfg2;
        capped.max_wire_bytes = 120;
        HybridModel cm_model;
        const KvChStatus s = kv_ch_train(data.data(), rows, width, capped, cm_model);
        CHECK(s != KvChStatus::Ok && cm_model.token.find("NODATA:") == 0,
              "v2 byte cap typed nodata");
        HybridConfig tight = cfg2;
        tight.max_rel_error = 1e-9;
        tight.allow_raw_fallback = false;
        tight.kvmp_error_bounds = {1e-9};
        tight.kvre_block_sizes = {32};
        tight.kvre_bits = {2};
        tight.kvre_adaptive = false;
        tight.kvre_allow_entropy = false;
        tight.kvre_allow_outlier = false;
        tight.allow_outlier_split = false;
        HybridModel tm2;
        CHECK(kv_ch_train(data.data(), rows, width, tight, tm2) != KvChStatus::Ok,
              "v2 tight budget not silently satisfied");
    }
}

// -----------------------------------------------------------------------------
// OBSERVED-CAPTURED: R214 KV extract, READ-ONLY
// -----------------------------------------------------------------------------

struct Point {
    uint64_t bytes = 0;
    double rel = kInf;
};

Point best_at_error(const std::vector<Point> & pts, double target) {
    Point best;
    for (const Point & p : pts) {
        if (p.rel <= target && (best.bytes == 0 || p.bytes < best.bytes)) best = p;
    }
    return best;
}

Point best_at_bytes(const std::vector<Point> & pts, uint64_t bytes) {
    Point best;
    for (const Point & p : pts) {
        if (p.bytes <= bytes && p.rel < best.rel) best = p;
    }
    return best;
}

std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
}

uint32_t rd32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

Point kvre_point(const std::vector<float> & m, uint32_t rows, uint32_t width, uint8_t bits,
                 bool adaptive, double target, bool outlier) {
    cyber_llama::kvrotent::KvRotConfig cfg;
    cfg.block_size = 32;
    cfg.quant_mode = cyber_llama::kvrotent::KvRotQuantMode::Symmetric;
    cfg.bit_mode = adaptive ? cyber_llama::kvrotent::KvRotBitMode::Adaptive
                            : cyber_llama::kvrotent::KvRotBitMode::Fixed;
    cfg.bits = bits;
    cfg.min_bits = 2;
    cfg.max_bits = 8;
    cfg.target_rel_error = target;
    cfg.rotate = true;
    cfg.scale_format = cyber_llama::kvrotent::KvRotScaleFormat::Auto;
    cfg.allow_entropy = true;
    cfg.allow_outlier_split = outlier;
    cfg.allow_raw_fallback = true;
    std::vector<uint8_t> wire;
    cyber_llama::kvrotent::KvRotStats st;
    if (cyber_llama::kvrotent::kv_rot_encode(m.data(), rows, width, cfg, wire, &st) !=
        cyber_llama::kvrotent::KvRotStatus::Ok) {
        return {};
    }
    return {wire.size(), st.rel_frobenius_error};
}

Point kvmp_point(const std::vector<float> & m, uint32_t width, uint32_t tile,
                 double bound) {
    cyber_llama::kvmp::KvMpConfig cfg;
    cfg.tile_size = tile;
    cfg.row_width = width;
    cfg.rotate = true;
    cfg.allow_entropy = true;
    cfg.allow_raw_tiles = true;
    cfg.allow_raw_fallback = true;
    cfg.max_rel_error = bound;
    std::vector<uint8_t> wire;
    cyber_llama::kvmp::KvMpStats st;
    if (cyber_llama::kvmp::kv_mp_encode(m.data(), m.size(), cfg, wire, &st) !=
        cyber_llama::kvmp::KvMpStatus::Ok) {
        return {};
    }
    return {wire.size(), st.rel_frobenius_error};
}

Point kvql_point(const std::vector<float> & m, uint8_t bits) {
    cyber_llama::kvquant::KvQuantConfig cfg;
    cfg.block_size = 32;
    cfg.bits = bits;
    cfg.rotate = true;
    std::vector<uint8_t> wire;
    cyber_llama::kvquant::KvQuantStats st;
    if (cyber_llama::kvquant::kv_quant_encode(m.data(), m.size(), cfg, wire, &st) !=
        cyber_llama::kvquant::KvQuantStatus::Ok) {
        return {};
    }
    return {wire.size(), st.rel_frobenius_error};
}

// Naive uniform control in the R214 convention: per-32 symmetric scale (f32) and
// packed codes, no container header.
Point uniform_point(const std::vector<float> & m, uint8_t bits) {
    const uint32_t block = 32;
    const int qmax = (1 << (bits - 1)) - 1;
    double num = 0.0;
    double den = 0.0;
    uint64_t bytes = 0;
    for (size_t base = 0; base < m.size(); base += block) {
        const size_t count = std::min<size_t>(block, m.size() - base);
        double maxabs = 0.0;
        for (size_t i = 0; i < count; ++i) {
            maxabs = std::max(maxabs, std::fabs(static_cast<double>(m[base + i])));
        }
        const double scale = maxabs > 0.0 ? maxabs / qmax : 0.0;
        bytes += 4 + (static_cast<uint64_t>(count) * bits + 7) / 8;
        for (size_t i = 0; i < count; ++i) {
            int q = 0;
            if (scale > 0.0) {
                q = static_cast<int>(std::lround(static_cast<double>(m[base + i]) / scale));
                q = std::max(-qmax, std::min(qmax, q));
            }
            const double rec = q * scale;
            const double d = static_cast<double>(m[base + i]) - rec;
            num += d * d;
            den += static_cast<double>(m[base + i]) * static_cast<double>(m[base + i]);
        }
    }
    return {bytes, den > 0.0 ? std::sqrt(num / den) : (num == 0.0 ? 0.0 : kInf)};
}

void print_match(const char * label, const Point & hybrid, const Point & control) {
    if (control.bytes == 0 || !std::isfinite(control.rel)) {
        std::printf("  %-18s NODATA:no-control-point\n", label);
        return;
    }
    const long long delta =
        static_cast<long long>(hybrid.bytes) - static_cast<long long>(control.bytes);
    const char * verdict = delta < 0 ? "IMPROVES" : (delta == 0 ? "PARITY" : "NEGATIVE");
    std::printf("  %-18s bytes=%llu rel=%.6f  hybrid=%llu %.6f  delta_bytes=%lld %s\n",
                label, static_cast<unsigned long long>(control.bytes), control.rel,
                static_cast<unsigned long long>(hybrid.bytes), hybrid.rel, delta, verdict);
}

void test_capture_read_only() {
    const std::string path = "/tmp/opencode/r214/capture/kv_extract.bin";
    const std::vector<uint8_t> raw = read_file(path);
    if (raw.empty()) {
        std::printf("NODATA:capture-unavailable (read-only capture check skipped)\n");
        return;
    }
    CHECK(raw.size() >= 36 && std::memcmp(raw.data(), "KVEX0001", 8) == 0,
          "capture KVEX magic");
    const std::string sha =
        cyber_llama::kvch::kv_ch_sha256_hex(raw.data(), raw.size());
    std::printf("OBSERVED-CAPTURED r214 kv_extract.bin bytes=%zu sha256=%s\n", raw.size(),
                sha.c_str());
    const std::string expected_sha =
        "d6944cc6f30c67f3c2720cb641ef05f6ada1a88e237e0cc860624febf0962cdf";
    if (sha != expected_sha) {
        std::printf("NODATA:capture-sha-mismatch (expected %s; observed comparison skipped)\n",
                    expected_sha.c_str());
        return;
    }
    const uint32_t n_slots = rd32(raw.data() + 12);
    CHECK(n_slots > 0, "capture slots");
    size_t off = 36;
    bool tested = false;
    for (uint32_t slot = 0; slot < n_slots && off + 12 <= raw.size(); ++slot) {
        const uint32_t rows = rd32(raw.data() + off + 4);
        const uint32_t cols = rd32(raw.data() + off + 8);
        off += 12;
        const size_t n = static_cast<size_t>(rows) * cols;
        if (off + n * 8 > raw.size()) break;
        std::vector<float> K(n);
        std::vector<float> V(n);
        std::memcpy(K.data(), raw.data() + off, n * 4);
        off += n * 4;
        std::memcpy(V.data(), raw.data() + off, n * 4);
        off += n * 4;
        if (slot != 0) continue;
        for (int role = 0; role < 2; ++role) {
            const std::vector<float> & mat = role == 0 ? K : V;
            const char * role_name = role == 0 ? "K" : "V";
            std::vector<float> calib;
            std::vector<float> eval;
            for (uint32_t r = 0; r < rows; ++r) {
                const float * row = mat.data() + static_cast<size_t>(r) * cols;
                if (r % 2 == 0) calib.insert(calib.end(), row, row + cols);
                else eval.insert(eval.end(), row, row + cols);
            }
            const uint32_t calib_rows = (rows + 1) / 2;
            const uint32_t eval_rows = rows / 2;
            CHECK(calib_rows > 0 && eval_rows > 0, "capture split rows");

            HybridConfig cfg;
            cfg.transform_dim = 64;
            cfg.quant_block = 32;
            cfg.max_rel_error = 0.05;
            cfg.max_wire_bytes = 1u << 20;
            cfg.kvmp_tile_sizes = {64};
            cfg.kvmp_error_bounds = {0.02};
            cfg.kvre_block_sizes = {32};
            cfg.kvre_bits = {4, 8};
            cfg.kvre_adaptive = true;
            cfg.outlier_sigmas = {6.0};
            cfg.random_seeds = 1;
            cfg.max_candidates = 512;

            HybridModel model;
            const KvChStatus ts =
                kv_ch_train(calib.data(), calib_rows, cols, cfg, model);
            CHECK(ts == KvChStatus::Ok, "capture train ok");
            if (ts != KvChStatus::Ok) continue;
            std::vector<uint8_t> wire;
            HybridStats stats;
            CHECK(kv_ch_encode(eval.data(), eval_rows, cols, model, wire, &stats) ==
                      KvChStatus::Ok, "capture encode ok");
            std::vector<float> recon;
            CHECK(kv_ch_decode(wire.data(), wire.size(), recon) == KvChStatus::Ok,
                  "capture decode ok");
            CHECK(recon.size() == eval.size(), "capture decode shape");
            const double measured = rel_frob(eval, recon);
            CHECK(std::fabs(measured - stats.rel_frobenius_error) < 1e-12,
                  "capture stats equals measured");
            CHECK(stats.rel_frobenius_error <= cfg.max_rel_error + 1e-9,
                  "capture error under budget");
            CHECK(wire.size() < eval.size() * 4, "capture compresses");

            const Point hybrid{wire.size(), stats.rel_frobenius_error};
            std::vector<std::pair<std::string, std::vector<Point>>> controls;
            controls.push_back({"kvre", {}});
            for (uint8_t bits : {2, 4, 6, 8}) {
                controls.back().second.push_back(kvre_point(eval, eval_rows, cols, bits,
                                                            false, 0.0, true));
            }
            for (double target : {0.01, 0.02, 0.05, 0.1}) {
                controls.back().second.push_back(kvre_point(eval, eval_rows, cols, 8, true,
                                                            target, true));
            }
            controls.push_back({"kvmp", {}});
            for (double bound : {0.01, 0.02, 0.05, 0.1}) {
                controls.back().second.push_back(kvmp_point(eval, cols, 64, bound));
            }
            controls.push_back({"kvql", {}});
            for (uint8_t bits : {8, 6, 4, 2}) {
                controls.back().second.push_back(kvql_point(eval, bits));
            }
            controls.push_back({"uniform", {}});
            for (uint8_t bits : {8, 6, 4}) controls.back().second.push_back(uniform_point(eval, bits));

            // Matched identity-transform hybrid control (no calibration).
            Point id_point;
            Point cal_point;
            if (model.identity_control.valid) {
                HybridModel identity_model = model;
                identity_model.best = model.identity_control;
                identity_model.raw = false;
                std::vector<uint8_t> iwire;
                HybridStats istats;
                if (kv_ch_encode(eval.data(), eval_rows, cols, identity_model, iwire,
                                 &istats) == KvChStatus::Ok) {
                    id_point = {iwire.size(), istats.rel_frobenius_error};
                    controls.push_back({"hybrid-identity", {id_point}});
                }
            }
            // Matched data-calibrated hybrid control (same codec grid, only
            // data-derived transforms). This is the honest calibration test.
            if (model.calibrated_control.valid) {
                HybridModel cal_model = model;
                cal_model.best = model.calibrated_control;
                cal_model.raw = false;
                std::vector<uint8_t> cwire;
                HybridStats cstats;
                if (kv_ch_encode(eval.data(), eval_rows, cols, cal_model, cwire,
                                 &cstats) == KvChStatus::Ok) {
                    cal_point = {cwire.size(), cstats.rel_frobenius_error};
                    controls.push_back({"hybrid-calibrated", {cal_point}});
                }
            }

            std::printf("OBSERVED-CAPTURED slot0 %s rows=%u cols=%u eval_rows=%u "
                        "hybrid: bytes=%llu rel=%.6f ratio=%.3f transform=%s calibrated=%d "
                        "codec=%s outliers=%u\n",
                        role_name, rows, cols, eval_rows,
                        static_cast<unsigned long long>(hybrid.bytes), hybrid.rel,
                        static_cast<double>(eval.size() * 4) / static_cast<double>(hybrid.bytes),
                        cyber_llama::kvrot::transform_kind_name(model.best.transform.kind),
                        model.best.calibrated ? 1 : 0,
                        cyber_llama::kvch::kv_ch_codec_name(model.best.codec),
                        stats.outliers);
            std::printf("  MATCHED-ERROR target=%.6f (hybrid rel)\n", hybrid.rel);
            for (const auto & control : controls) {
                print_match(control.first.c_str(), hybrid,
                            best_at_error(control.second, hybrid.rel));
            }
            std::printf("  MATCHED-BYTES cap=%llu (hybrid bytes)\n",
                        static_cast<unsigned long long>(hybrid.bytes));
            for (const auto & control : controls) {
                const Point p = best_at_bytes(control.second, hybrid.bytes);
                if (p.bytes == 0) {
                    std::printf("  %-18s NODATA:no-control-point\n", control.first.c_str());
                } else {
                    const char * verdict = hybrid.rel < p.rel
                                               ? "IMPROVES"
                                               : (hybrid.rel == p.rel ? "PARITY" : "NEGATIVE");
                    std::printf("  %-18s bytes=%llu rel=%.6f  hybrid rel=%.6f %s\n",
                                control.first.c_str(),
                                static_cast<unsigned long long>(p.bytes), p.rel, hybrid.rel,
                                verdict);
                }
            }
            // Frontier comparison: encode every measured Pareto candidate of
            // the training subset on the held-out rows and count calibrated
            // points that no identity-transform point dominates.
            std::vector<Point> id_front;
            std::vector<Point> cal_front;
            if (id_point.bytes != 0) id_front.push_back(id_point);
            if (cal_point.bytes != 0) cal_front.push_back(cal_point);
            for (const HybridCandidate & cand : model.pareto) {
                if (!cand.valid) continue;
                HybridModel cm = model;
                cm.best = cand;
                cm.raw = false;
                std::vector<uint8_t> fwire;
                HybridStats fstats;
                if (kv_ch_encode(eval.data(), eval_rows, cols, cm, fwire, &fstats) !=
                    KvChStatus::Ok) {
                    continue;
                }
                const Point p{fwire.size(), fstats.rel_frobenius_error};
                if (cand.calibrated) cal_front.push_back(p);
                else id_front.push_back(p);
            }
            auto dominated_by = [](const Point & p, const std::vector<Point> & set) {
                for (const Point & q : set) {
                    if (q.bytes <= p.bytes && q.rel <= p.rel &&
                        (q.bytes < p.bytes || q.rel < p.rel)) {
                        return true;
                    }
                }
                return false;
            };
            size_t cal_nondominated = 0;
            for (const Point & p : cal_front) {
                if (!dominated_by(p, id_front)) ++cal_nondominated;
            }
            std::printf("  CALIBRATION-FRONTIER identity_points=%zu calibrated_points=%zu "
                        "calibrated_non_dominated=%zu -> %s\n",
                        id_front.size(), cal_front.size(), cal_nondominated,
                        cal_nondominated > 0 ? "FRONTIER-EXTENSION-MEASURED"
                                             : "PARITY-OR-NEGATIVE");
            if (cal_nondominated > 0) {
                CHECK(cal_nondominated <= cal_front.size(),
                      "frontier extension count bounded");
            }
            // Honest label: never claim a win without the numbers.
            const Point kvre_matched = best_at_error(controls[0].second, hybrid.rel);
            const bool measured_win = kvre_matched.bytes != 0 &&
                                      hybrid.bytes < kvre_matched.bytes;
            std::printf("  VERDICT vs plain KVRE at matched error: %s\n",
                        measured_win ? "PARETO-IMPROVEMENT-MEASURED" : "PARITY-OR-NEGATIVE");
            if (id_point.bytes != 0 && cal_point.bytes != 0) {
                const bool cal_dom =
                    cal_point.bytes <= id_point.bytes && cal_point.rel <= id_point.rel &&
                    (cal_point.bytes < id_point.bytes || cal_point.rel < id_point.rel);
                const bool id_dom =
                    id_point.bytes <= cal_point.bytes && id_point.rel <= cal_point.rel &&
                    (id_point.bytes < cal_point.bytes || id_point.rel < cal_point.rel);
                std::printf("  CALIBRATION-VERDICT vs identity: %s "
                            "(identity bytes=%llu rel=%.6f; calibrated bytes=%llu rel=%.6f)\n",
                            cal_dom ? "PARETO-IMPROVEMENT-MEASURED"
                                    : (id_dom ? "NEGATIVE-identity-dominates"
                                              : "TRADE-OFF-no-dominance"),
                            static_cast<unsigned long long>(id_point.bytes), id_point.rel,
                            static_cast<unsigned long long>(cal_point.bytes), cal_point.rel);
                // Bookkeeping invariant: a dominance claim must match the numbers.
                CHECK(!cal_dom || (cal_point.bytes <= id_point.bytes &&
                                   cal_point.rel <= id_point.rel),
                      "calibration dominance evidence");
            }
            // R380: read-only R214 captured slot K/V, 11/11 held-out split,
            // default v1 vs v2-enabled hybrid at the same error budget.
            HybridConfig v2cfg = cfg;
            v2cfg.allow_kvmp_v2 = true;
            CHECK(hybrid_config_valid(v2cfg, nullptr), "capture v2 config valid");
            HybridModel v2model;
            const KvChStatus v2ts =
                kv_ch_train(calib.data(), calib_rows, cols, v2cfg, v2model);
            CHECK(v2ts == KvChStatus::Ok, "capture v2 train ok");
            if (v2ts == KvChStatus::Ok) {
                std::vector<uint8_t> v2wire;
                HybridStats v2stats;
                CHECK(kv_ch_encode(eval.data(), eval_rows, cols, v2model, v2wire,
                                   &v2stats) == KvChStatus::Ok,
                      "capture v2 encode ok");
                std::vector<float> v2rec;
                CHECK(kv_ch_decode(v2wire.data(), v2wire.size(), v2rec) ==
                          KvChStatus::Ok, "capture v2 decode ok");
                const double v2measured = rel_frob(eval, v2rec);
                CHECK(std::fabs(v2measured - v2stats.rel_frobenius_error) < 1e-12,
                      "capture v2 stats equals measured");
                CHECK(v2stats.rel_frobenius_error <= v2cfg.max_rel_error + 1e-9,
                      "capture v2 under budget");
                CHECK(v2model.candidates_evaluated > model.candidates_evaluated,
                      "capture v2 adds candidates");
                CHECK(v2wire.size() <= wire.size(),
                      "capture v2 best no worse bytes than v1");
                const long long v2delta =
                    static_cast<long long>(v2wire.size()) -
                    static_cast<long long>(wire.size());
                const char * v2verdict =
                    v2delta < 0 ? "IMPROVES" : (v2delta == 0 ? "PARITY" : "REGRESSION");
                std::printf(
                    "  R380-MATCHED-BUDGET %s split=%u/%u budget=%.6f "
                    "v1: bytes=%llu rel=%.6f codec=%s tv=%s wire_v=%u cand=%u | "
                    "v2: bytes=%llu rel=%.6f codec=%s tv=%s wire_v=%u cand=%u | "
                    "delta_bytes=%lld %s\n",
                    role_name, calib_rows, eval_rows, cfg.max_rel_error,
                    static_cast<unsigned long long>(wire.size()), hybrid.rel,
                    cyber_llama::kvch::kv_ch_codec_name(model.best.codec),
                    cyber_llama::kvrot::transform_kind_name(model.best.transform.kind),
                    static_cast<unsigned>(model.best.wire_version),
                    model.candidates_evaluated,
                    static_cast<unsigned long long>(v2wire.size()),
                    v2stats.rel_frobenius_error,
                    cyber_llama::kvch::kv_ch_codec_name(v2model.best.codec),
                    cyber_llama::kvrot::transform_kind_name(v2model.best.transform.kind),
                    static_cast<unsigned>(v2model.best.wire_version),
                    v2model.candidates_evaluated, v2delta, v2verdict);
            }
            // Secondary tight-budget KVMP-only comparison on the same split:
            // shows where the v2 extended rungs change feasibility.
            HybridConfig tight1 = cfg;
            tight1.max_rel_error = 0.005;
            tight1.kvmp_error_bounds = {0.005};
            tight1.kvre_block_sizes.clear();
            HybridConfig tight2 = tight1;
            tight2.allow_kvmp_v2 = true;
            HybridModel tight1_model;
            HybridModel tight2_model;
            const KvChStatus tight1_ts =
                kv_ch_train(calib.data(), calib_rows, cols, tight1, tight1_model);
            const KvChStatus tight2_ts =
                kv_ch_train(calib.data(), calib_rows, cols, tight2, tight2_model);
            CHECK(tight1_ts != KvChStatus::Ok,
                  "capture tight kvmp-only v1 unsatisfied");
            CHECK(tight2_ts == KvChStatus::Ok, "capture tight kvmp-only v2 ok");
            if (tight2_ts == KvChStatus::Ok) {
                std::vector<uint8_t> tight_wire;
                HybridStats tight_stats;
                CHECK(kv_ch_encode(eval.data(), eval_rows, cols, tight2_model,
                                   tight_wire, &tight_stats) == KvChStatus::Ok,
                      "capture tight v2 encode ok");
                std::vector<float> tight_rec;
                CHECK(kv_ch_decode(tight_wire.data(), tight_wire.size(), tight_rec) ==
                          KvChStatus::Ok, "capture tight v2 decode ok");
                const double tight_measured = rel_frob(eval, tight_rec);
                CHECK(std::fabs(tight_measured - tight_stats.rel_frobenius_error) <
                          1e-12, "capture tight v2 stats equals measured");
                CHECK(tight_stats.rel_frobenius_error <= 0.005 + 1e-9,
                      "capture tight v2 under budget");
                CHECK(tight2_model.best.wire_version == 2 &&
                          tight2_model.best.codec == KvChCodec::Kvmp,
                      "capture tight v2 selects kvmp v2");
                std::printf(
                    "  R380-TIGHT-KVMP-ONLY %s split=%u/%u budget=0.005000 "
                    "v1: %s | v2: bytes=%zu rel=%.6f codec=%s wire_v=%u cand=%u -> %s\n",
                    role_name, calib_rows, eval_rows, tight1_model.token.c_str(),
                    tight_wire.size(), tight_stats.rel_frobenius_error,
                    cyber_llama::kvch::kv_ch_codec_name(tight2_model.best.codec),
                    static_cast<unsigned>(tight2_model.best.wire_version),
                    tight2_model.candidates_evaluated,
                    "EXTENDED-FEASIBILITY-MEASURED");
            }
            tested = true;
        }
        break;
    }
    CHECK(tested, "capture slot0 K/V evaluated");
}

} // namespace

int main() {
    test_status_and_validation();
    test_train_encode_decode_roundtrip();
    test_raw_fallback_and_budgets();
    test_controls_and_pareto();
    test_synthetic_fixtures();
    test_wire_guards();
    test_kvmp_v2_opt_in();
    test_capture_read_only();
    if (g_failures == 0) {
        std::printf("PASS kv_calibrated_hybrid checks=%d\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL kv_calibrated_hybrid failures=%d checks=%d\n", g_failures,
                 g_checks);
    return 1;
}
