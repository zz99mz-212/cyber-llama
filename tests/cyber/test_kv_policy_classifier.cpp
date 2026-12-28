// Standalone C++17 unit test for the deterministic learned KV-codec/policy
// classifier prototype (R234). Zero external test framework dependencies.
//
// All response fixtures here are SYNTHETIC: measured errors and encoded bytes
// come from a closed-form deterministic synthetic response, not from a real
// model or benchmark. The code is classical CPU; no quantum claim is made.

#include "cyber_llama/kv_policy_classifier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
                         file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvpolicy;

constexpr size_t A = kKvPolicyActionCount;

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    double unit() {
        return static_cast<double>(next() >> 11u) *
               (1.0 / 9007199254740992.0);
    }
    double range(double lo, double hi) {
        return lo + (hi - lo) * unit();
    }
};

struct SyntheticResp {
    std::array<double, A> err{};
    std::array<uint64_t, A> bytes{};
};

SyntheticResp response(const KvPolicyFeatures & f) {
    SyntheticResp r;
    const double rank = f.effective_rank;
    const double inv_e = 1.0 - f.energy_concentration;
    const double inv_s = 1.0 - f.head_sharing;
    const double o = f.outlier_ratio;
    const double h = f.entropy;
    const double a = f.attention_sensitivity;

    const double q2 = 0.050 + 0.16 * h * h + 0.20 * o * o +
                      0.05 * inv_e * inv_e + 0.03 * a * a;
    const double q3 = 0.030 + 0.095 * h * h + 0.13 * o * o +
                      0.03 * inv_e * inv_e + 0.02 * a * a;
    const double q4 = 0.017 + 0.060 * h * h + 0.085 * o * o +
                      0.02 * inv_e * inv_e + 0.012 * a * a;
    const double q6 = 0.010 + 0.032 * h * h + 0.050 * o * o +
                      0.012 * inv_e * inv_e + 0.007 * a * a;
    const double q8 = 0.006 + 0.016 * h * h + 0.030 * o * o +
                      0.006 * inv_e * inv_e + 0.004 * a * a;
    const double spectral = 0.0035 + 0.20 * rank * rank +
                            0.03 * inv_e * inv_e + 0.015 * a * a;
    const double tensor = 0.0045 + 0.12 * rank * rank +
                          0.06 * inv_s * inv_s + 0.018 * h * h;
    const double headshare = 0.0025 + 0.17 * inv_s * inv_s +
                             0.028 * o * o + 0.010 * h * h;
    const double dictionary = 0.0055 + 0.11 * h * h +
                              0.055 * o * o + 0.02 * inv_e * inv_e;
    const double feedback = 0.002 + 0.42 * q4;
    const double composed = 0.0018 + 0.11 * rank * rank +
                            0.06 * inv_s * inv_s + 0.035 * h * h +
                            0.045 * o * o + 0.01 * a * a;

    r.err[static_cast<size_t>(KvPolicyActionId::Lossless)] = 0.0;
    r.err[static_cast<size_t>(KvPolicyActionId::Quant2)] = q2;
    r.err[static_cast<size_t>(KvPolicyActionId::Quant3)] = q3;
    r.err[static_cast<size_t>(KvPolicyActionId::Quant4)] = q4;
    r.err[static_cast<size_t>(KvPolicyActionId::Quant6)] = q6;
    r.err[static_cast<size_t>(KvPolicyActionId::Quant8)] = q8;
    r.err[static_cast<size_t>(KvPolicyActionId::SpectralLowRank)] = spectral;
    r.err[static_cast<size_t>(KvPolicyActionId::TensorTrain)] = tensor;
    r.err[static_cast<size_t>(KvPolicyActionId::HeadSharing)] = headshare;
    r.err[static_cast<size_t>(KvPolicyActionId::Dictionary)] = dictionary;
    r.err[static_cast<size_t>(KvPolicyActionId::ErrorFeedback)] = feedback;
    r.err[static_cast<size_t>(KvPolicyActionId::Composed)] = composed;

    const double ratio[A] = {
        1.00, 0.15, 0.20, 0.28, 0.40, 0.52,
        0.40, 0.34, 0.28, 0.26, 0.34, 0.44
    };
    for (size_t c = 0; c < A; ++c) {
        if (c == 0) {
            r.bytes[c] = f.block_bytes;
        } else {
            const double scaled = static_cast<double>(f.block_bytes) * ratio[c];
            uint64_t b = static_cast<uint64_t>(scaled + 0.5);
            if (b < 16) b = 16;
            if (b > f.block_bytes) b = f.block_bytes;
            r.bytes[c] = b;
        }
    }
    return r;
}

KvPolicyFeatures random_features(Rng & rng) {
    KvPolicyFeatures f;
    const uint64_t regime = rng.next() % 6u;
    double r = 0.0, e = 0.0, o = 0.0, h = 0.0, s = 0.0, a = 0.0;
    switch (regime) {
        case 0: // low rank / concentrated spectrum
            r = rng.range(0.05, 0.25);
            e = rng.range(0.70, 0.95);
            o = rng.range(0.05, 0.25);
            h = rng.range(0.15, 0.50);
            s = rng.range(0.20, 0.65);
            a = rng.range(0.10, 0.50);
            break;
        case 1: // shared heads
            r = rng.range(0.25, 0.70);
            e = rng.range(0.35, 0.70);
            o = rng.range(0.10, 0.35);
            h = rng.range(0.25, 0.60);
            s = rng.range(0.72, 0.98);
            a = rng.range(0.15, 0.60);
            break;
        case 2: // outlier-heavy
            r = rng.range(0.30, 0.75);
            e = rng.range(0.25, 0.60);
            o = rng.range(0.58, 0.96);
            h = rng.range(0.30, 0.65);
            s = rng.range(0.20, 0.65);
            a = rng.range(0.55, 0.97);
            break;
        case 3: // high entropy
            r = rng.range(0.45, 0.95);
            e = rng.range(0.10, 0.45);
            o = rng.range(0.15, 0.50);
            h = rng.range(0.70, 0.98);
            s = rng.range(0.18, 0.53);
            a = rng.range(0.35, 0.85);
            break;
        case 4: // sensitivity-heavy
            r = rng.range(0.35, 0.75);
            e = rng.range(0.30, 0.70);
            o = rng.range(0.25, 0.60);
            h = rng.range(0.35, 0.70);
            s = rng.range(0.30, 0.70);
            a = rng.range(0.70, 0.98);
            break;
        default: // uniform-ish mixture
            r = rng.range(0.05, 0.95);
            e = rng.range(0.05, 0.95);
            o = rng.range(0.05, 0.95);
            h = rng.range(0.05, 0.95);
            s = rng.range(0.05, 0.95);
            a = rng.range(0.05, 0.95);
            break;
    }
    f.effective_rank = r;
    f.energy_concentration = e;
    f.outlier_ratio = o;
    f.entropy = h;
    f.head_sharing = s;
    f.attention_sensitivity = a;
    const uint64_t span = 1024u * 1024u - 32768u;
    f.block_bytes = 32768u + (rng.next() % span);
    return f;
}

std::vector<KvPolicyRecord> make_main_records(uint64_t seed, uint32_t points) {
    Rng rng(seed);
    std::vector<KvPolicyRecord> records;
    records.reserve(static_cast<size_t>(points) * A);
    for (uint32_t i = 0; i < points; ++i) {
        const KvPolicyFeatures f = random_features(rng);
        const SyntheticResp r = response(f);
        for (size_t c = 0; c < A; ++c) {
            KvPolicyRecord rec;
            rec.features = f;
            rec.action = static_cast<KvPolicyActionId>(c);
            if (c == 0) {
                rec.measured_error = 0.0;
                rec.encoded_bytes = f.block_bytes;
            } else {
                const double noise =
                        0.015 * (static_cast<double>(rng.next() % 2001u) / 1000.0 - 1.0);
                const double berr =
                        0.006 * (static_cast<double>(rng.next() % 2001u) / 1000.0 - 1.0);
                rec.measured_error = std::min(1.0, std::max(0.0, r.err[c] * (1.0 + noise)));
                double bd = static_cast<double>(r.bytes[c]) * (1.0 + berr);
                uint64_t eb = static_cast<uint64_t>(bd + 0.5);
                if (eb < 8) eb = 8;
                if (eb > f.block_bytes) eb = f.block_bytes;
                rec.encoded_bytes = eb;
            }
            rec.weight = 1.0;
            records.push_back(rec);
        }
    }
    return records;
}

std::vector<KvPolicySample> make_samples(uint64_t seed, uint32_t count) {
    Rng rng(seed);
    std::vector<KvPolicySample> samples;
    samples.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        KvPolicySample s;
        s.features = random_features(rng);
        const SyntheticResp r = response(s.features);
        for (size_t c = 0; c < A; ++c) {
            if (c == 0) {
                s.measured_error[c] = 0.0;
                s.measured_bytes[c] = s.features.block_bytes;
            } else {
                const double noise =
                        0.012 * (static_cast<double>(rng.next() % 2001u) / 1000.0 - 1.0);
                s.measured_error[c] = std::min(1.0, std::max(0.0, r.err[c] * (1.0 + noise)));
                uint64_t eb = r.bytes[c];
                const double berr =
                        0.004 * (static_cast<double>(rng.next() % 2001u) / 1000.0 - 1.0);
                const double bd = static_cast<double>(eb) * (1.0 + berr);
                eb = static_cast<uint64_t>(bd + 0.5);
                if (eb < 8) eb = 8;
                if (eb > s.features.block_bytes) eb = s.features.block_bytes;
                s.measured_bytes[c] = eb;
            }
        }
        samples.push_back(s);
    }
    return samples;
}

bool reason_prefix(const std::string & reason, const char * prefix) {
    return reason.rfind(prefix, 0) == 0;
}

// Build a feature-separated, class-imbalanced dataset for classifier metrics.
std::vector<KvPolicyRecord> make_imbalanced_records(uint64_t seed) {
    Rng rng(seed);
    struct Group {
        KvPolicyActionId action;
        uint32_t count;
        double r[2], e[2], o[2], h[2], s[2], a[2];
    };
    const Group groups[] = {
        {KvPolicyActionId::Quant4, 150, {0.45, 0.75}, {0.35, 0.65}, {0.15, 0.45},
         {0.35, 0.65}, {0.15, 0.45}, {0.15, 0.45}},
        {KvPolicyActionId::SpectralLowRank, 25, {0.05, 0.20}, {0.75, 0.95},
         {0.10, 0.30}, {0.20, 0.40}, {0.20, 0.50}, {0.20, 0.50}},
        {KvPolicyActionId::HeadSharing, 20, {0.35, 0.65}, {0.40, 0.70},
         {0.10, 0.30}, {0.25, 0.50}, {0.80, 0.96}, {0.20, 0.50}},
        {KvPolicyActionId::ErrorFeedback, 20, {0.35, 0.70}, {0.30, 0.60},
         {0.68, 0.90}, {0.30, 0.60}, {0.20, 0.50}, {0.55, 0.85}},
        {KvPolicyActionId::Dictionary, 15, {0.20, 0.50}, {0.50, 0.80},
         {0.10, 0.30}, {0.78, 0.95}, {0.20, 0.50}, {0.15, 0.40}},
    };
    std::vector<KvPolicyRecord> records;
    for (const auto & g : groups) {
        for (uint32_t i = 0; i < g.count; ++i) {
            KvPolicyFeatures f;
            f.effective_rank = rng.range(g.r[0], g.r[1]);
            f.energy_concentration = rng.range(g.e[0], g.e[1]);
            f.outlier_ratio = rng.range(g.o[0], g.o[1]);
            f.entropy = rng.range(g.h[0], g.h[1]);
            f.head_sharing = rng.range(g.s[0], g.s[1]);
            f.attention_sensitivity = rng.range(g.a[0], g.a[1]);
            f.block_bytes = 65536u + (rng.next() % 524288u);
            const SyntheticResp r = response(f);
            KvPolicyRecord rec;
            rec.features = f;
            rec.action = g.action;
            const size_t c = static_cast<size_t>(g.action);
            rec.measured_error = r.err[c];
            rec.encoded_bytes = r.bytes[c];
            rec.weight = 1.0;
            records.push_back(rec);
        }
    }
    return records;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_hash_actions_and_validation() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(fnv1a64_hex("abc") == "e71fa2190541574b");

    std::string ex = kv_policy_execution_class();
    std::string scope = kv_policy_scope_note();
    CHECK(ex == "classical-cpu");
    CHECK(scope.find("SYNTHETIC") != std::string::npos);
    CHECK(scope.find("no quantum") != std::string::npos);

    CHECK(A == 12);
    for (size_t c = 0; c < A; ++c) {
        const auto id = static_cast<KvPolicyActionId>(c);
        CHECK(kv_policy_action_valid(id));
        KvPolicyActionId parsed = KvPolicyActionId::Lossless;
        CHECK(kv_policy_action_from_name(kv_policy_action_name(id), parsed));
        CHECK(parsed == id);
        CHECK(!kv_policy_action_config(id).empty());
    }
    CHECK(!kv_policy_action_valid(static_cast<KvPolicyActionId>(12)));
    CHECK(kv_policy_action_quant_bits(KvPolicyActionId::Quant4) == 4);
    CHECK(kv_policy_action_rank(KvPolicyActionId::TensorTrain) == 4);

    KvPolicyFeatures good;
    good.effective_rank = 0.2;
    good.energy_concentration = 0.8;
    good.outlier_ratio = 0.1;
    good.entropy = 0.3;
    good.head_sharing = 0.5;
    good.attention_sensitivity = 0.4;
    good.block_bytes = 65536;
    std::string why;
    CHECK(kv_policy_features_valid(good, &why));
    KvPolicyFeatures bad = good;
    bad.entropy = 1.5;
    CHECK(!kv_policy_features_valid(bad, &why));
    CHECK(reason_prefix(why, "NODATA:"));
    bad = good;
    bad.block_bytes = 0;
    CHECK(!kv_policy_features_valid(bad, &why));
    bad = good;
    bad.outlier_ratio = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_policy_features_valid(bad, &why));
    CHECK(reason_prefix(why, "NODATA:non-finite"));

    KvPolicyRecord rec;
    rec.features = good;
    rec.action = KvPolicyActionId::Quant4;
    rec.measured_error = 0.01;
    rec.encoded_bytes = 20000;
    CHECK(kv_policy_record_valid(rec, &why));
    KvPolicyRecord malformed = rec;
    malformed.encoded_bytes = 0;
    CHECK(!kv_policy_record_valid(malformed, &why));
    malformed = rec;
    malformed.action = KvPolicyActionId::Lossless;
    malformed.encoded_bytes = 10;
    CHECK(!kv_policy_record_valid(malformed, &why));
    malformed = rec;
    malformed.measured_error = std::numeric_limits<double>::infinity();
    CHECK(!kv_policy_record_valid(malformed, &why));
}

void test_training_and_controls() {
    const std::vector<KvPolicyRecord> records = make_main_records(0x5232333454524149ULL, 72);
    CHECK(records.size() == 72u * A);

    KvPolicyTrainConfig cfg;
    cfg.min_records = 24;
    cfg.min_records_per_action = 4;
    cfg.holdout_fraction = 0.25;
    cfg.classifier_iterations = 300;
    cfg.classifier_learning_rate = 0.25;
    cfg.ood_z_threshold = 4.0;

    KvPolicyClassifier clf;
    const KvPolicyStatus tst = clf.train(records, cfg);
    CHECK(tst == KvPolicyStatus::Ok);
    CHECK(clf.valid());
    CHECK(clf.model_sha256().size() == 64);
    CHECK(clf.model().clf_metrics.samples > 0);
    CHECK(clf.model().clf_metrics.ece >= 0.0 && clf.model().clf_metrics.ece <= 1.0);
    for (size_t c = 0; c < A; ++c) {
        CHECK(clf.model().observed[c] == 1);
        CHECK(clf.model().calibration[c].holdout_records > 0);
        CHECK(clf.model().error_scale[c] >= 1.0);
    }

    const std::vector<KvPolicySample> eval = make_samples(0x523233344556414CULL, 72);
    const double budget = 0.08;
    KvPolicyDecisionConfig dcfg;
    dcfg.error_budget = budget;

    const KvPolicyEvalResult learned = kv_policy_evaluate_learned(clf, eval, dcfg);
    const KvPolicyEvalResult oracle = kv_policy_evaluate_oracle(eval, budget);
    const KvPolicyEvalResult fixed = kv_policy_evaluate_fixed(
            eval, KvPolicyActionId::Quant4, budget);
    const KvPolicyEvalResult heuristic = kv_policy_evaluate_heuristic(eval, budget);

    CHECK(learned.status == KvPolicyStatus::Ok);
    CHECK(oracle.status == KvPolicyStatus::Ok);
    CHECK(fixed.status == KvPolicyStatus::Ok);
    CHECK(heuristic.status == KvPolicyStatus::Ok);
    CHECK(learned.metrics.samples == eval.size());
    CHECK(learned.metrics.budget_violations == 0);
    CHECK(fixed.metrics.budget_violations == 0);
    CHECK(heuristic.metrics.budget_violations == 0);
    CHECK(learned.metrics.avg_error < fixed.metrics.avg_error);
    CHECK(learned.metrics.avg_compression_ratio > fixed.metrics.avg_compression_ratio);
    CHECK(learned.metrics.avg_error < heuristic.metrics.avg_error);
    CHECK(learned.metrics.avg_compression_ratio > heuristic.metrics.avg_compression_ratio);
    CHECK(learned.metrics.avg_compression_ratio <= oracle.metrics.avg_compression_ratio + 1e-9);
    CHECK(learned.metrics.avg_compression_ratio >
          0.80 * oracle.metrics.avg_compression_ratio);
    CHECK(oracle.metrics.budget_violations == 0);

    std::printf("  [SYNTHETIC] budget=%.3f learned err=%.5f ratio=%.3f | "
                "oracle err=%.5f ratio=%.3f | fixed err=%.5f ratio=%.3f | "
                "heuristic err=%.5f ratio=%.3f\n",
                budget, learned.metrics.avg_error, learned.metrics.avg_compression_ratio,
                oracle.metrics.avg_error, oracle.metrics.avg_compression_ratio,
                fixed.metrics.avg_error, fixed.metrics.avg_compression_ratio,
                heuristic.metrics.avg_error, heuristic.metrics.avg_compression_ratio);
}

void test_budget_fallback_and_ood() {
    const std::vector<KvPolicyRecord> records = make_main_records(0x5232333454524149ULL, 60);
    KvPolicyTrainConfig cfg;
    cfg.classifier_iterations = 220;
    cfg.classifier_learning_rate = 0.25;
    KvPolicyClassifier clf;
    CHECK(clf.train(records, cfg) == KvPolicyStatus::Ok);
    CHECK(clf.valid());

    const std::vector<KvPolicySample> eval = make_samples(0x523233344556414CULL, 24);

    for (double budget : {0.03, 0.08}) {
        KvPolicyDecisionConfig dc;
        dc.error_budget = budget;
        const auto ev = kv_policy_evaluate_learned(clf, eval, dc);
        CHECK(ev.status == KvPolicyStatus::Ok);
        CHECK(ev.metrics.budget_violations == 0);
    }

    // Every individual decision must obey the true hard budget on the fixture.
    KvPolicyDecisionConfig dc;
    dc.error_budget = 0.04;
    for (const auto & s : eval) {
        const KvPolicyDecision d = clf.decide(s.features, dc);
        CHECK(kv_policy_status_usable(d.status));
        CHECK(d.allowed);
        const size_t a = static_cast<size_t>(d.action);
        CHECK(s.measured_error[a] <= 0.04 + 1e-9);
        CHECK(d.predicted_error <= 0.04 + 1e-9);
        CHECK(sha256_hex(d.canonical_json) == d.receipt_sha256);
        CHECK(d.receipt_sha256.size() == 64);
        CHECK(d.model_sha256 == clf.model_sha256());
    }

    // Zero budget -> lossless fallback.
    dc.error_budget = 0.0;
    KvPolicyDecision d0 = clf.decide(eval[0].features, dc);
    CHECK(d0.status == KvPolicyStatus::FallbackLossless);
    CHECK(d0.allowed);
    CHECK(d0.used_fallback);
    CHECK(d0.action == KvPolicyActionId::Lossless);
    CHECK(d0.predicted_error == 0.0);
    CHECK(d0.predicted_bytes == eval[0].features.block_bytes);
    CHECK(reason_prefix(d0.reason, "OK:fallback-"));

    // Tiny positive budget cannot fit any compressed action because of the
    // calibrated safety margin -> fail closed to lossless, not a zero error guess.
    dc.error_budget = 1e-6;
    KvPolicyDecision d1 = clf.decide(eval[0].features, dc);
    CHECK(d1.status == KvPolicyStatus::FallbackNoFeasible);
    CHECK(d1.allowed);
    CHECK(d1.used_fallback);
    CHECK(d1.action == KvPolicyActionId::Lossless);
    CHECK(d1.predicted_bytes == eval[0].features.block_bytes);

    // Strict OOD rejection: far block size triggers standardized z gate.
    KvPolicyFeatures ood_f;
    ood_f.effective_rank = 0.5;
    ood_f.energy_concentration = 0.5;
    ood_f.outlier_ratio = 0.3;
    ood_f.entropy = 0.5;
    ood_f.head_sharing = 0.4;
    ood_f.attention_sensitivity = 0.4;
    ood_f.block_bytes = 1ULL << 55;
    const KvPolicyClassification ccls = clf.classify(ood_f);
    CHECK(ccls.status == KvPolicyStatus::Ok);
    CHECK(ccls.ood);
    CHECK(ccls.predicted_action == KvPolicyActionId::Lossless);
    dc.error_budget = 0.20;
    KvPolicyDecision dood = clf.decide(ood_f, dc);
    CHECK(dood.status == KvPolicyStatus::FallbackOod);
    CHECK(dood.allowed);
    CHECK(dood.used_fallback);
    CHECK(dood.ood);
    CHECK(dood.action == KvPolicyActionId::Lossless);
    CHECK(reason_prefix(dood.reason, "OK:fallback-ood"));
    CHECK(sha256_hex(dood.canonical_json) == dood.receipt_sha256);

    // Explicit strict confidence threshold -> lossless fallback.
    KvPolicyDecisionConfig strict;
    strict.error_budget = 0.20;
    strict.min_confidence = 0.999999;
    const KvPolicyDecision dlc = clf.decide(eval[0].features, strict);
    CHECK(dlc.status == KvPolicyStatus::FallbackLowConfidence);
    CHECK(dlc.allowed);
    CHECK(dlc.used_fallback);
    CHECK(dlc.action == KvPolicyActionId::Lossless);
    CHECK(reason_prefix(dlc.reason, "OK:fallback-low-confidence"));

    // Invalid queries are typed NODATA and never allowed.
    KvPolicyFeatures bad = eval[0].features;
    bad.entropy = 1.2;
    const KvPolicyDecision dbad = clf.decide(bad, dc);
    CHECK(dbad.status == KvPolicyStatus::NoDataInvalidFeature);
    CHECK(!dbad.allowed);
    CHECK(reason_prefix(dbad.reason, "NODATA:"));
    bad = eval[0].features;
    bad.block_bytes = 0;
    CHECK(clf.decide(bad, dc).status == KvPolicyStatus::NoDataInvalidFeature);
    bad = eval[0].features;
    bad.effective_rank = std::numeric_limits<double>::quiet_NaN();
    CHECK(clf.decide(bad, dc).status == KvPolicyStatus::NoDataNonFinite);
    KvPolicyDecisionConfig bad_dc;
    bad_dc.error_budget = 1.5;
    const KvPolicyDecision db = clf.decide(eval[0].features, bad_dc);
    CHECK(db.status == KvPolicyStatus::NoDataInvalidBudget);
    CHECK(!db.allowed);
    CHECK(reason_prefix(db.reason, "NODATA:"));

    // classify probabilities are valid and deterministic.
    const KvPolicyClassification c1 = clf.classify(eval[1].features);
    const KvPolicyClassification c2 = clf.classify(eval[1].features);
    CHECK(c1.status == KvPolicyStatus::Ok);
    CHECK(!c1.ood);
    double psum = 0.0;
    for (double p : c1.probabilities) {
        CHECK(p >= -1e-12 && p <= 1.0 + 1e-12);
        psum += p;
    }
    CHECK(std::fabs(psum - 1.0) < 1e-9);
    CHECK(c1.confidence > 0.0 && c1.confidence <= 1.0);
    CHECK(c1.predicted_action == c2.predicted_action);
    CHECK(c1.confidence == c2.confidence);
}

void test_nodata_malformed_and_guards() {
    KvPolicyTrainConfig cfg;
    cfg.min_records = 24;
    cfg.min_records_per_action = 4;

    // Empty / insufficient records.
    KvPolicyClassifier clf;
    CHECK(clf.train({}, cfg) == KvPolicyStatus::NoDataInsufficient);
    CHECK(!clf.valid());
    const auto main = make_main_records(0x5232333454524149ULL, 36);
    std::vector<KvPolicyRecord> small(main.begin(), main.begin() + 5);
    CHECK(clf.train(small, cfg) == KvPolicyStatus::NoDataInsufficient);

    // Too many records guard (RED).
    KvPolicyTrainConfig max_cfg = cfg;
    max_cfg.max_records = 100;
    CHECK(clf.train(main, max_cfg) == KvPolicyStatus::RedTooManyRecords);
    CHECK(!clf.valid());

    // Malformed / non-finite record.
    auto records = main;
    records[5].measured_error = 1.5;
    CHECK(clf.train(records, cfg) == KvPolicyStatus::NoDataMalformedRecord);
    records = main;
    records[5].measured_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(clf.train(records, cfg) == KvPolicyStatus::NoDataNonFinite);
    records = main;
    records[0].action = static_cast<KvPolicyActionId>(200);
    CHECK(clf.train(records, cfg) == KvPolicyStatus::NoDataMalformedRecord);

    // Insufficient class samples for one present action.
    size_t dict_kept = 0;
    records.clear();
    for (const auto & r : main) {
        if (r.action == KvPolicyActionId::Dictionary) {
            if (dict_kept >= 1) continue;
            ++dict_kept;
        }
        records.push_back(r);
    }
    CHECK(clf.train(records, cfg) == KvPolicyStatus::NoDataClassSamples);

    // Insufficient holdout: 4 records per action, holdout .10 with residue 5
    // means no occurrence hits residue 5 -> typed holdout failure.
    std::vector<KvPolicyRecord> tiny;
    Rng rng(0x1234);
    for (size_t c = 0; c < A; ++c) {
        for (int k = 0; k < 4; ++k) {
            KvPolicyFeatures f = random_features(rng);
            KvPolicyRecord r;
            r.features = f;
            r.action = static_cast<KvPolicyActionId>(c);
            if (c == 0) {
                r.measured_error = 0.0;
                r.encoded_bytes = f.block_bytes;
            } else {
                const SyntheticResp resp = response(f);
                r.measured_error = resp.err[c];
                r.encoded_bytes = resp.bytes[c];
            }
            tiny.push_back(r);
        }
    }
    KvPolicyTrainConfig hold_cfg;
    hold_cfg.min_records = 24;
    hold_cfg.min_records_per_action = 4;
    hold_cfg.holdout_fraction = 0.10;
    hold_cfg.split_seed = 5;
    CHECK(clf.train(tiny, hold_cfg) == KvPolicyStatus::NoDataHoldout);

    // Invalid train config.
    KvPolicyTrainConfig bad_cfg = cfg;
    bad_cfg.holdout_fraction = 0.02;
    CHECK(clf.train(main, bad_cfg) == KvPolicyStatus::NoDataInvalidConfig);

    // Invalid eval inputs.
    const std::vector<KvPolicySample> eval = make_samples(0x9999, 4);
    KvPolicyDecisionConfig dc;
    dc.error_budget = 0.08;
    auto bad_eval = eval;
    bad_eval[1].measured_bytes[3] = 0;
    const auto evbad = kv_policy_evaluate_oracle(bad_eval, 0.08);
    CHECK(evbad.status == KvPolicyStatus::NoDataMalformedRecord);
    CHECK(reason_prefix(evbad.reason, "NODATA:"));
    const auto evbad2 = kv_policy_evaluate_heuristic({}, 0.08);
    CHECK(evbad2.status == KvPolicyStatus::NoDataInsufficient);
    const auto evbad3 = kv_policy_evaluate_fixed(eval, KvPolicyActionId::Lossless, 2.0);
    CHECK(evbad3.status == KvPolicyStatus::NoDataInvalidBudget);
    CHECK(kv_policy_evaluate_learned(KvPolicyClassifier(), eval, dc).status ==
          KvPolicyStatus::RedInvalidModel);

    // Unusable (untrained) classifier fails closed.
    const KvPolicyDecision undecided = clf.decide(eval[0].features, dc);
    CHECK(undecided.status == KvPolicyStatus::RedInvalidModel);
    CHECK(!undecided.allowed);
}

void test_class_imbalance_metrics() {
    const std::vector<KvPolicyRecord> records = make_imbalanced_records(0x494D42414C414E43ULL);
    CHECK(records.size() == 230u);

    KvPolicyTrainConfig unweighted;
    unweighted.min_records = 24;
    unweighted.min_records_per_action = 4;
    unweighted.class_weight_balanced = false;
    unweighted.classifier_iterations = 350;
    unweighted.classifier_learning_rate = 0.35;

    KvPolicyTrainConfig weighted = unweighted;
    weighted.class_weight_balanced = true;

    KvPolicyClassifier cu, cw;
    CHECK(cu.train(records, unweighted) == KvPolicyStatus::Ok);
    CHECK(cw.train(records, weighted) == KvPolicyStatus::Ok);
    CHECK(cu.valid() && cw.valid());

    const auto & mu = cu.classification_metrics();
    const auto & mw = cw.classification_metrics();
    CHECK(mu.samples > 0);
    CHECK(mu.samples == mw.samples);
    CHECK(mu.accuracy >= 0.0 && mu.accuracy <= 1.0);
    CHECK(mu.balanced_accuracy >= 0.0 && mu.balanced_accuracy <= 1.0);
    CHECK(mu.macro_f1 >= 0.0 && mu.macro_f1 <= 1.0);
    CHECK(mu.log_loss > 0.0);
    CHECK(std::isfinite(mu.ece) && mu.ece >= 0.0 && mu.ece <= 1.0);
    CHECK(mw.macro_precision >= 0.0 && mw.macro_precision <= 1.0);
    CHECK(mw.macro_recall >= 0.0 && mw.macro_recall <= 1.0);
    CHECK(mw.log_loss > 0.0);
    CHECK(std::isfinite(mw.ece) && mw.ece >= 0.0 && mw.ece <= 1.0);

    const size_t q4 = static_cast<size_t>(KvPolicyActionId::Quant4);
    const size_t spec = static_cast<size_t>(KvPolicyActionId::SpectralLowRank);
    CHECK(mu.class_weight[q4] == 1.0);
    CHECK(mw.class_weight[q4] < 0.5);
    CHECK(mw.class_weight[spec] > 1.5);
    CHECK(mw.class_weight[spec] > mw.class_weight[q4]);

    // Balanced class weights should improve minority recovery and balanced
    // accuracy on this feature-separated imbalanced synthetic dataset.
    CHECK(mw.balanced_accuracy > mu.balanced_accuracy);
    CHECK(mw.macro_recall > mu.macro_recall);
    CHECK(mw.balanced_accuracy > 0.75);
    CHECK(mw.recall[spec] > 0.50);

    std::printf("  [SYNTHETIC imbalance] unweighted acc=%.3f bal=%.3f f1=%.3f | "
                "weighted acc=%.3f bal=%.3f rec=%.3f f1=%.3f ece=%.3f\n",
                mu.accuracy, mu.balanced_accuracy, mu.macro_f1,
                mw.accuracy, mw.balanced_accuracy, mw.macro_recall,
                mw.macro_f1, mw.ece);
}

void test_determinism_serialization_tamper() {
    const auto records = make_main_records(0x5232333454524149ULL, 36);
    KvPolicyTrainConfig cfg;
    cfg.classifier_iterations = 120;
    cfg.classifier_learning_rate = 0.25;

    KvPolicyClassifier c1, c2;
    CHECK(c1.train(records, cfg) == KvPolicyStatus::Ok);
    CHECK(c2.train(records, cfg) == KvPolicyStatus::Ok);
    CHECK(c1.model_sha256() == c2.model_sha256());
    CHECK(c1.model_sha256().size() == 64);

    std::string e1, e2;
    CHECK(c1.serialize(e1) == KvPolicyStatus::Ok);
    CHECK(c2.serialize(e2) == KvPolicyStatus::Ok);
    CHECK(e1 == e2);
    CHECK(e1.rfind("CYBER_KV_POLICY_MODEL 1\n", 0) == 0);
    CHECK(e1.find("sha256 ") != std::string::npos);

    const auto eval = make_samples(0x523233344556414CULL, 8);
    KvPolicyDecisionConfig dc;
    dc.error_budget = 0.08;
    const KvPolicyDecision d1 = c1.decide(eval[0].features, dc);
    const KvPolicyDecision d2 = c2.decide(eval[0].features, dc);
    CHECK(d1.canonical_json == d2.canonical_json);
    CHECK(d1.receipt_sha256 == d2.receipt_sha256);
    CHECK(sha256_hex(d1.canonical_json) == d1.receipt_sha256);
    CHECK(d1.canonical_json.find("\"scope\":\"SYNTHETIC-MODEL\"") != std::string::npos);
    CHECK(d1.canonical_json.find("\"execution_class\":\"classical-cpu\"") != std::string::npos);
    CHECK(d1.canonical_json.find("\"model_sha256\":\"" + c1.model_sha256() + "\"") !=
          std::string::npos);

    std::string digest;
    std::string why;
    CHECK(kv_policy_verify_envelope(e1, &digest, &why) == KvPolicyStatus::Ok);
    CHECK(digest == c1.model_sha256());

    KvPolicyClassifier loaded;
    CHECK(loaded.load_serialized(e1, &why) == KvPolicyStatus::Ok);
    CHECK(loaded.valid());
    CHECK(loaded.model_sha256() == c1.model_sha256());
    const KvPolicyDecision d3 = loaded.decide(eval[0].features, dc);
    CHECK(d3.canonical_json == d1.canonical_json);
    CHECK(d3.receipt_sha256 == d1.receipt_sha256);
    CHECK(loaded.model().clf_metrics.samples == c1.model().clf_metrics.samples);
    CHECK(loaded.model().clf_metrics.macro_f1 == c1.model().clf_metrics.macro_f1);

    // Empty is typed NODATA.
    KvPolicyModel tmp;
    CHECK(kv_policy_deserialize_model("", tmp, &why) != KvPolicyStatus::Ok);
    CHECK(kv_policy_deserialize_model("", tmp, &why) ==
          KvPolicyStatus::NoDataEmptyModel);
    CHECK(reason_prefix(why, "NODATA:"));

    // Tampered body byte -> checksum mismatch RED.
    std::string tampered = e1;
    const size_t body_pos = tampered.find("\nschema ");
    CHECK(body_pos != std::string::npos);
    const size_t digit = tampered.find('0', body_pos + 20);
    if (digit != std::string::npos) {
        tampered[digit] = (tampered[digit] == '9') ? '8' : '9';
    }
    CHECK(kv_policy_deserialize_model(tampered, tmp, &why) ==
          KvPolicyStatus::RedChecksumMismatch);
    CHECK(reason_prefix(why, "RED:"));
    CHECK(!kv_policy_status_usable(KvPolicyStatus::RedChecksumMismatch));

    // Tampered checksum line -> checksum mismatch.
    std::string cs_bad = e1;
    const size_t cs_pos = cs_bad.find("\nchecksum ") + 10;
    cs_bad[cs_pos] = (cs_bad[cs_pos] == '0') ? '1' : '0';
    CHECK(kv_policy_deserialize_model(cs_bad, tmp, &why) ==
          KvPolicyStatus::RedChecksumMismatch);

    // Tampered sha line only -> sha mismatch.
    std::string sha_bad = e1;
    const size_t sha_pos = sha_bad.find("\nsha256 ") + 8;
    sha_bad[sha_pos] = (sha_bad[sha_pos] == '0') ? '1' : '0';
    CHECK(kv_policy_deserialize_model(sha_bad, tmp, &why) ==
          KvPolicyStatus::RedShaMismatch);
    CHECK(reason_prefix(why, "RED:sha-mismatch"));

    // Body tampered with checksum recomputed but stale sha -> sha mismatch.
    std::string cs_fixed = tampered;
    {
        const size_t body_start = cs_fixed.find("\nschema ") + 1;
        const std::string body = cs_fixed.substr(body_start);
        const size_t cs_start = cs_fixed.find("checksum ") + 9;
        const std::string new_cs = fnv1a64_hex(body);
        for (size_t i = 0; i < 16; ++i) cs_fixed[cs_start + i] = new_cs[i];
    }
    CHECK(kv_policy_deserialize_model(cs_fixed, tmp, &why) ==
          KvPolicyStatus::RedShaMismatch);

    // Unsupported envelope version.
    std::string v2 = e1;
    v2.replace(0, std::string("CYBER_KV_POLICY_MODEL 1").size(),
               "CYBER_KV_POLICY_MODEL 2");
    CHECK(kv_policy_deserialize_model(v2, tmp, &why) ==
          KvPolicyStatus::RedUnsupportedVersion);
    CHECK(reason_prefix(why, "RED:unsupported-version"));

    // Truncated envelope -> malformed guard.
    CHECK(kv_policy_deserialize_model(e1.substr(0, 40), tmp, &why) ==
          KvPolicyStatus::RedMalformedEnvelope);
    // Too-large declared body -> size guard.
    std::string huge = e1;
    const size_t lens = huge.find("body_len ") + 9;
    const size_t lene = huge.find('\n', lens);
    huge.replace(lens, lene - lens, "999999999");
    CHECK(kv_policy_deserialize_model(huge, tmp, &why) ==
          KvPolicyStatus::RedModelTooLarge);

    // Syntax-corrupt body with freshly recomputed checksum and sha -> typed
    // malformed NODATA (not silently accepted).
    std::string corrupt = e1;
    {
        const size_t body_start = corrupt.find("\nschema ") + 1;
        std::string body = corrupt.substr(body_start);
        const size_t p = body.find("version 1");
        CHECK(p != std::string::npos);
        body.replace(p, std::string("version 1").size(), "version x");
        const std::string cs = fnv1a64_hex(body);
        const std::string sh = sha256_hex(body);
        const size_t cs_start = corrupt.find("checksum ") + 9;
        for (size_t i = 0; i < 16; ++i) corrupt[cs_start + i] = cs[i];
        const size_t sh_start = corrupt.find("sha256 ") + 7;
        for (size_t i = 0; i < 64; ++i) corrupt[sh_start + i] = sh[i];
        const size_t new_body_start = corrupt.find("\nschema ") + 1;
        corrupt = corrupt.substr(0, new_body_start) + body;
    }
    // body_len changed with body; update header len to match.
    {
        const size_t body_start = corrupt.find("\nschema ") + 1;
        const std::string body = corrupt.substr(body_start);
        const size_t lens2 = corrupt.find("body_len ") + 9;
        const size_t lene2 = corrupt.find('\n', lens2);
        corrupt.replace(lens2, lene2 - lens2, std::to_string(body.size()));
    }
    CHECK(kv_policy_deserialize_model(corrupt, tmp, &why) ==
          KvPolicyStatus::NoDataMalformedModel);
    CHECK(reason_prefix(why, "NODATA:"));

    // Invalid in-memory model guard.
    KvPolicyModel bad_model = c1.model();
    bad_model.error_scale[1] = std::numeric_limits<double>::quiet_NaN();
    KvPolicyClassifier bad_clf;
    CHECK(bad_clf.load_model(bad_model, &why) == KvPolicyStatus::RedInvalidModel);
    CHECK(reason_prefix(why, "RED:invalid-model"));
    CHECK(!bad_clf.valid());
    std::string dummy;
    CHECK(c1.serialize(dummy) == KvPolicyStatus::Ok);
    CHECK(!dummy.empty());
}

void test_controls_and_receipts_extra() {
    const auto eval = make_samples(0xABCDEF1234ULL, 20);

    const auto lossless = kv_policy_evaluate_fixed(eval, KvPolicyActionId::Lossless, 0.05);
    CHECK(lossless.status == KvPolicyStatus::Ok);
    CHECK(lossless.metrics.budget_violations == 0);
    CHECK(lossless.metrics.avg_error == 0.0);
    CHECK(std::fabs(lossless.metrics.avg_compression_ratio - 1.0) < 1e-12);
    CHECK(lossless.metrics.lossless_count == 20);

    // Fixed action that violates budget on some samples falls back safely.
    const auto q2 = kv_policy_evaluate_fixed(eval, KvPolicyActionId::Quant2, 0.02);
    CHECK(q2.status == KvPolicyStatus::Ok);
    CHECK(q2.metrics.budget_violations == 0);
    CHECK(q2.metrics.fallback_count > 0);
    CHECK(q2.metrics.lossless_count == q2.metrics.fallback_count);

    const auto oracle = kv_policy_evaluate_oracle(eval, 0.05);
    CHECK(oracle.status == KvPolicyStatus::Ok);
    CHECK(oracle.metrics.budget_violations == 0);
    CHECK(oracle.metrics.samples == eval.size());
    CHECK(oracle.metrics.avg_compression_ratio >= 1.0);

    // Classify/decide status helpers and reason strings are stable typed tokens.
    CHECK(std::string(kv_policy_status_reason(KvPolicyStatus::Ok)) == "OK");
    CHECK(std::string(kv_policy_status_reason(KvPolicyStatus::FallbackOod)) ==
          "OK:fallback-ood");
    CHECK(std::string(kv_policy_status_reason(KvPolicyStatus::NoDataInsufficient)) ==
          "NODATA:insufficient-records");
    CHECK(std::string(kv_policy_status_reason(KvPolicyStatus::RedShaMismatch)) ==
          "RED:sha-mismatch");
    CHECK(kv_policy_status_usable(KvPolicyStatus::FallbackLossless));
    CHECK(!kv_policy_status_usable(KvPolicyStatus::NoDataInsufficient));
    CHECK(!kv_policy_status_usable(KvPolicyStatus::RedInvalidModel));
}

} // namespace

int main() {
    std::printf("kKvPolicyActionCount=%zu basis=%zu\n", A, kKvPolicyBasisDim);
    test_hash_actions_and_validation();
    test_training_and_controls();
    test_budget_fallback_and_ood();
    test_nodata_malformed_and_guards();
    test_class_imbalance_metrics();
    test_determinism_serialization_tamper();
    test_controls_and_receipts_extra();
    std::printf("R234 kv_policy_classifier: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
