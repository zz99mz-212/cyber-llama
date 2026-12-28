// Standalone C++17 unit test for the deterministic online KV-compression
// policy selector / tuner (R189). Zero external test framework dependencies.
//
// SYNTHETIC fixtures only: the closed-loop trace response is derived from the
// deterministic cost model, not from a real model or a live benchmark. The
// controller is classical CPU code; nothing here claims quantum advantage.

#include "cyber_llama/kv_compression_tuner.hpp"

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

using namespace cyber_llama::kvtune;

KvTunerConfig make_cfg(uint32_t layers = 1, uint32_t context = 1024) {
    KvTunerConfig c;
    c.shape.layers = layers;
    c.shape.heads = 8;
    c.shape.head_dim = 64;
    c.shape.context_tokens = context;
    c.budget.global_vram_bytes = 512ULL * 1024ULL * 1024ULL;
    c.budget.per_layer_vram_bytes = 128ULL * 1024ULL * 1024ULL;
    c.budget.global_error_ceiling = 0.25;
    c.budget.per_layer_error_ceiling = 0.15;
    c.budget.latency_budget_us = 5000.0;
    c.min_samples = 2;
    c.dwell_steps = 2;
    c.seed = 0x123456789ABCDEF0ULL;
    return c;
}

KvTelemetry good_telemetry() {
    KvTelemetry t;
    t.present = true;
    t.sample_count = 8;
    t.reconstruction_error = 0.01;
    t.attention_kl = 0.005;
    t.drift = 0.0;
    t.acceptance = 0.99;
    t.quality_violations = 0;
    t.current_vram_bytes = 2ULL * 1024ULL * 1024ULL;
    t.current_latency_us = 100.0;
    return t;
}

KvTrace make_trace(
        uint32_t steps,
        uint32_t layer,
        double sensitivity,
        double drift = 0.0,
        uint32_t drift_from = 0,
        uint32_t drift_to = 0) {
    KvTrace trace;
    trace.steps.reserve(steps);
    for (uint32_t i = 0; i < steps; ++i) {
        KvTraceStep s;
        s.layer = layer;
        s.sample_count = 8;
        s.attention_sensitivity = sensitivity;
        s.drift_event = (i >= drift_from && i < drift_to) ? drift : 0.0;
        trace.steps.push_back(s);
    }
    return trace;
}

bool reason_has_prefix(const KvTunerDecision & d, const char * prefix) {
    return std::string(d.reason).rfind(prefix, 0) == 0;
}

// -----------------------------------------------------------------------------
// 1. SHA-256, canonical configs, cost model
// -----------------------------------------------------------------------------

void test_sha_config_and_cost_model() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    KvCompressionConfig lossless;
    KvCompressionConfig q4;
    q4.kind = KvCompressionKind::NaiveQuant;
    q4.quant_bits = 4;

    CHECK(kv_compression_config_valid(lossless));
    CHECK(kv_compression_config_valid(q4));
    CHECK(kv_compression_config_canonical(lossless) ==
          kv_compression_config_canonical(KvCompressionConfig{}));
    CHECK(kv_compression_config_digest(lossless) ==
          kv_compression_config_digest(KvCompressionConfig{}));
    CHECK(kv_compression_config_digest(lossless) !=
          kv_compression_config_digest(q4));
    CHECK(kv_compression_config_digest(lossless).rfind("sha256:", 0) == 0);

    KvCompressionConfig bad = q4;
    bad.quant_bits = 1;
    CHECK(!kv_compression_config_valid(bad));
    bad.quant_bits = 17;
    CHECK(!kv_compression_config_valid(bad));

    KvCompressionConfig bad_eb;
    bad_eb.kind = KvCompressionKind::ErrorBudget;
    bad_eb.error_budget = 0.0;
    CHECK(!kv_compression_config_valid(bad_eb));
    bad_eb.error_budget = 0.05;
    CHECK(kv_compression_config_valid(bad_eb));

    KvWorkloadShape shape;
    shape.layers = 4;
    shape.heads = 8;
    shape.head_dim = 64;
    shape.context_tokens = 1024;

    const KvCostEstimate e_lossless = kv_estimate_cost(lossless, shape);
    const KvCostEstimate e_q4 = kv_estimate_cost(q4, shape);
    CHECK(e_lossless.compression_ratio == 1.0);
    CHECK(e_lossless.estimated_error == 0.0);
    CHECK(e_lossless.estimated_quality == 1.0);
    CHECK(e_q4.bytes_per_token < e_lossless.bytes_per_token);
    CHECK(e_q4.compression_ratio > 1.0);
    CHECK(e_q4.estimated_error > e_lossless.estimated_error);
    CHECK(e_q4.estimated_quality < e_lossless.estimated_quality);
    CHECK(e_q4.layer_vram_bytes == e_q4.bytes_per_token * shape.context_tokens);
    CHECK(e_q4.total_vram_bytes == e_q4.layer_vram_bytes * shape.layers);

    // Every candidate the tuner offers is self-consistent.
    OnlineKvCompressionTuner tuner(make_cfg());
    CHECK(tuner.config_valid());
    CHECK(!tuner.candidates().empty());
    for (const KvCompressionConfig & c : tuner.candidates()) {
        CHECK(kv_compression_config_valid(c));
    }
    CHECK(tuner.candidates()[tuner.lossless_arm()].kind == KvCompressionKind::Lossless);
}

// -----------------------------------------------------------------------------
// 2. Typed NODATA / RED and receipt tamper
// -----------------------------------------------------------------------------

void test_nodata_and_tamper() {
    OnlineKvCompressionTuner tuner(make_cfg());

    KvTelemetry missing = good_telemetry();
    missing.present = false;
    KvTunerDecision d = tuner.decide(missing, 0);
    CHECK(d.status == KvTunerStatus::NoDataMissing);
    CHECK(!d.allowed);
    CHECK(reason_has_prefix(d, "NODATA:"));

    KvTelemetry nonfinite = good_telemetry();
    nonfinite.reconstruction_error = std::numeric_limits<double>::quiet_NaN();
    d = tuner.decide(nonfinite, 0);
    CHECK(d.status == KvTunerStatus::NoDataNonFinite);
    CHECK(!d.allowed);

    KvTelemetry insufficient = good_telemetry();
    insufficient.sample_count = 0;
    d = tuner.decide(insufficient, 0);
    CHECK(d.status == KvTunerStatus::NoDataInsufficient);
    CHECK(!d.allowed);

    KvTelemetry invalid = good_telemetry();
    invalid.acceptance = 1.5;
    d = tuner.decide(invalid, 0);
    CHECK(d.status == KvTunerStatus::NoDataInvalid);
    CHECK(!d.allowed);

    d = tuner.decide(good_telemetry(), 99);
    CHECK(d.status == KvTunerStatus::NoDataInvalid);
    CHECK(!d.allowed);

    // No safe arm: the exact baseline itself exceeds the VRAM budget.
    KvTelemetry unsafe = good_telemetry();
    unsafe.current_vram_bytes = make_cfg().budget.global_vram_bytes + 1;
    d = tuner.decide(unsafe, 0);
    CHECK(d.status == KvTunerStatus::NoDataUnsafe);
    CHECK(!d.allowed);
    CHECK(d.used_fallback);
    CHECK(reason_has_prefix(d, "NODATA:"));

    // Invalid tuner config is typed, never silently repaired.
    KvTunerConfig bad_cfg = make_cfg();
    bad_cfg.shape.layers = 0;
    OnlineKvCompressionTuner bad_tuner(bad_cfg);
    CHECK(!bad_tuner.config_valid());
    d = bad_tuner.decide(good_telemetry(), 0);
    CHECK(d.status == KvTunerStatus::InvalidConfig);
    CHECK(reason_has_prefix(d, "NODATA:"));

    // A valid receipt verifies; mutating the config or the digest is tamper.
    OnlineKvCompressionTuner clean_tuner(make_cfg());
    const KvTunerDecision good = clean_tuner.decide(good_telemetry(), 0);
    CHECK(good.status == KvTunerStatus::Ok);
    CHECK(good.allowed);
    CHECK(kv_verify_decision_receipt(good));
    CHECK(kv_decision_integrity_status(good) == KvTunerStatus::Ok);

    KvTunerDecision tampered_cfg = good;
    tampered_cfg.config.kind = KvCompressionKind::NaiveQuant;
    tampered_cfg.config.quant_bits = 4;
    CHECK(!kv_verify_decision_receipt(tampered_cfg));
    CHECK(kv_decision_integrity_status(tampered_cfg) == KvTunerStatus::NoDataTampered);

    KvTunerDecision tampered_digest = good;
    tampered_digest.receipt_digest.back() =
            tampered_digest.receipt_digest.back() == '0' ? '1' : '0';
    CHECK(!kv_verify_decision_receipt(tampered_digest));
    CHECK(kv_decision_integrity_status(tampered_digest) == KvTunerStatus::NoDataTampered);

    // A rejected call must not mutate learning state: the next accepted
    // decision is byte-identical to a fresh tuner fed the same telemetry.
    const KvTunerConfig cfg = make_cfg();
    OnlineKvCompressionTuner a(cfg);
    OnlineKvCompressionTuner b(cfg);
    a.decide(missing, 0);
    const KvTunerDecision da = a.decide(good_telemetry(), 0);
    const KvTunerDecision db = b.decide(good_telemetry(), 0);
    CHECK(da.status == KvTunerStatus::Ok);
    CHECK(da.receipt_digest == db.receipt_digest);
    CHECK(da.config_digest == db.config_digest);
    CHECK(kv_tuner_status_ok(da.status));
    CHECK(!kv_tuner_status_ok(KvTunerStatus::NoDataMissing));
}

// -----------------------------------------------------------------------------
// 3. Tolerant trace: higher compression than the always-lossless control
// -----------------------------------------------------------------------------

void test_tolerant_trace_selects_compression() {
    const KvTunerConfig cfg = make_cfg(1);
    const KvTrace trace = make_trace(90, 0, 0.05);

    OnlineKvCompressionTuner tuner(cfg);
    const KvRunSummary tuned = kv_run_tuner_trace(tuner, trace);
    const KvRunSummary lossless = kv_run_lossless_trace(trace, cfg);
    StaticRungControl quant8{KvCompressionConfig{KvCompressionKind::NaiveQuant, 8, 0, 0, 0.0, 0.0, 0}};
    const KvRunSummary fixed8 = kv_run_static_trace(quant8, trace, cfg);

    CHECK(tuned.accepted > 0);
    CHECK(tuned.rejected == 0);
    CHECK(tuned.mean_compression_ratio > 1.2);
    CHECK(tuned.mean_compression_ratio > lossless.mean_compression_ratio);
    CHECK(tuned.mean_quality >= cfg.quality_floor);
    CHECK(tuned.quality_floor_violations == 0);
    CHECK(tuned.vram_violations == 0);
    CHECK(lossless.mean_compression_ratio == 1.0);
    CHECK(fixed8.mean_compression_ratio > 1.0);

    bool saw_compressed = false;
    for (const KvTunerDecision & d : tuned.decisions) {
        if (d.allowed && d.config.kind != KvCompressionKind::Lossless) saw_compressed = true;
    }
    CHECK(saw_compressed);
}

// -----------------------------------------------------------------------------
// 4. Drift / quality breach: hard-floor fallback to lossless
// -----------------------------------------------------------------------------

void test_fallback_on_drift_and_quality_breach() {
    const KvTunerConfig cfg = make_cfg(1);
    // 20 clean steps, 6 drifted steps, 24 clean steps.
    const KvTrace trace = make_trace(50, 0, 0.10, 0.60, 20, 26);

    OnlineKvCompressionTuner tuner(cfg);
    const KvRunSummary s = kv_run_tuner_trace(tuner, trace);

    CHECK(s.fallbacks > 0);
    bool drift_fallback = false;
    for (size_t i = 20; i < 26 && i < s.decisions.size(); ++i) {
        const KvTunerDecision & d = s.decisions[i];
        if (d.status == KvTunerStatus::RedQualityFloor &&
            d.used_fallback &&
            d.config.kind == KvCompressionKind::Lossless &&
            d.allowed) {
            drift_fallback = true;
        }
    }
    CHECK(drift_fallback);
    CHECK(s.quality_floor_violations == 0);

    // After the drift clears the controller leaves the lossless fallback.
    bool recovered = false;
    for (size_t i = 32; i < s.decisions.size(); ++i) {
        if (s.decisions[i].allowed &&
            s.decisions[i].config.kind != KvCompressionKind::Lossless) {
            recovered = true;
        }
    }
    CHECK(recovered);

    // Brittle trace: the tuner respects the floor where a fixed 4-bit rung
    // control does not.
    const KvTrace brittle = make_trace(60, 0, 0.90);
    OnlineKvCompressionTuner brittle_tuner(make_cfg(1));
    const KvRunSummary tuned = kv_run_tuner_trace(brittle_tuner, brittle);

    KvCompressionConfig q4;
    q4.kind = KvCompressionKind::NaiveQuant;
    q4.quant_bits = 4;
    StaticRungControl aggressive{q4};
    const KvRunSummary fixed4 = kv_run_static_trace(aggressive, brittle, cfg);

    CHECK(tuned.quality_floor_violations == 0);
    CHECK(fixed4.quality_floor_violations > 0);
    CHECK(tuned.mean_quality > fixed4.mean_quality);
    CHECK(tuned.mean_compression_ratio > 1.0);
}

// -----------------------------------------------------------------------------
// 5. No oscillation on a stationary trace
// -----------------------------------------------------------------------------

void test_no_oscillation() {
    const KvTunerConfig cfg = make_cfg(1);
    const KvTrace trace = make_trace(140, 0, 0.10);

    OnlineKvCompressionTuner tuner(cfg);
    const KvRunSummary s = kv_run_tuner_trace(tuner, trace);

    uint64_t late_switches = 0;
    std::string previous;
    for (size_t i = 80; i < s.decisions.size(); ++i) {
        if (!s.decisions[i].allowed) continue;
        const std::string digest = kv_compression_config_digest(s.decisions[i].config);
        if (!previous.empty() && digest != previous) ++late_switches;
        previous = digest;
    }
    CHECK_MSG(late_switches <= 2, "switches=" + std::to_string(late_switches));
    CHECK(s.distinct_configs <= 8);
}

// -----------------------------------------------------------------------------
// 6. Determinism and schedule consistency
// -----------------------------------------------------------------------------

void test_determinism_and_schedule() {
    const KvTunerConfig cfg = make_cfg(2);
    const KvTrace trace = make_trace(60, 0, 0.20);

    OnlineKvCompressionTuner a(cfg);
    OnlineKvCompressionTuner b(cfg);
    const KvRunSummary sa = kv_run_tuner_trace(a, trace);
    const KvRunSummary sb = kv_run_tuner_trace(b, trace);

    CHECK(sa.decisions.size() == sb.decisions.size());
    bool all_equal = sa.decisions.size() == sb.decisions.size();
    for (size_t i = 0; i < sa.decisions.size() && all_equal; ++i) {
        if (sa.decisions[i].receipt_digest != sb.decisions[i].receipt_digest ||
            sa.decisions[i].config_digest != sb.decisions[i].config_digest) {
            all_equal = false;
        }
        CHECK(kv_verify_decision_receipt(sa.decisions[i]));
    }
    CHECK(all_equal);
    CHECK(sa.final_receipt_digest == sb.final_receipt_digest);

    // The exploration schedule is deterministic and monotone non-increasing.
    double previous = a.epsilon_at(0);
    CHECK(std::fabs(previous - cfg.epsilon0) < 1e-12);
    for (uint64_t step = 1; step <= 40; ++step) {
        const double current = a.epsilon_at(step);
        CHECK(current <= previous + 1e-15);
        CHECK(current >= 0.0);
        previous = current;
    }
    CHECK(a.epsilon_at(20) < a.epsilon_at(1));
    CHECK(a.epsilon_at(10) == b.epsilon_at(10));
}

// -----------------------------------------------------------------------------
// 7. Per-layer and global budgets
// -----------------------------------------------------------------------------

void test_per_layer_and_global_budgets() {
    KvTunerConfig cfg = make_cfg(2);
    const KvWorkloadShape shape = cfg.shape;
    const uint64_t lossless_layer = kv_estimate_cost(KvCompressionConfig{}, shape).layer_vram_bytes;
    cfg.budget.per_layer_vram_bytes = lossless_layer;
    // Two lossless layers do not fit; the second layer must compress.
    cfg.budget.global_vram_bytes = lossless_layer + lossless_layer / 2;

    KvTrace trace;
    for (uint32_t i = 0; i < 120; ++i) {
        KvTraceStep s;
        s.layer = i % 2;
        s.sample_count = 8;
        s.attention_sensitivity = 0.05;
        trace.steps.push_back(s);
    }

    OnlineKvCompressionTuner tuner(cfg);
    const KvRunSummary summary = kv_run_tuner_trace(tuner, trace);

    CHECK(summary.vram_violations == 0);
    uint64_t active_sum = 0;
    bool any_compressed = false;
    for (uint32_t layer = 0; layer < tuner.layer_count(); ++layer) {
        const KvCompressionConfig active = tuner.active_config(layer);
        active_sum += kv_estimate_cost(active, shape).layer_vram_bytes;
        if (active.kind != KvCompressionKind::Lossless) any_compressed = true;
    }
    CHECK_MSG(active_sum <= cfg.budget.global_vram_bytes,
              "active_sum=" + std::to_string(active_sum));
    CHECK(any_compressed);

    // A per-layer budget below the exact baseline leaves no safe arm.
    KvTunerConfig tight = make_cfg(1);
    tight.budget.per_layer_vram_bytes = lossless_layer / 4;
    OnlineKvCompressionTuner tight_tuner(tight);
    const KvTunerDecision d = tight_tuner.decide(good_telemetry(), 0);
    CHECK(d.status == KvTunerStatus::NoDataUnsafe);
    CHECK(!d.allowed);
}

// -----------------------------------------------------------------------------
// 8. Matched control comparison
// -----------------------------------------------------------------------------

void test_control_comparison() {
    const KvTunerConfig cfg = make_cfg(1);
    const KvTrace trace = make_trace(70, 0, 0.60);

    OnlineKvCompressionTuner tuner(cfg);
    const KvRunSummary tuned = kv_run_tuner_trace(tuner, trace);
    const KvRunSummary lossless = kv_run_lossless_trace(trace, cfg);

    KvCompressionConfig q4;
    q4.kind = KvCompressionKind::NaiveQuant;
    q4.quant_bits = 4;
    StaticRungControl fixed{q4};
    const KvRunSummary fixed4 = kv_run_static_trace(fixed, trace, cfg);

    CHECK(lossless.mean_compression_ratio == 1.0);
    CHECK(lossless.mean_quality > 0.99);
    CHECK(tuned.mean_compression_ratio > 1.0);
    CHECK(tuned.mean_compression_ratio < fixed4.mean_compression_ratio);
    CHECK(tuned.mean_quality > fixed4.mean_quality);
    CHECK(tuned.quality_floor_violations == 0);
    CHECK(fixed4.quality_floor_violations > 0);
    CHECK(std::string(kv_tuner_execution_class()).find("quantum") == std::string::npos);
}

} // namespace

int main() {
    std::printf("R189 KV compression tuner tests (SYNTHETIC fixtures only; not a live benchmark)\n");
    test_sha_config_and_cost_model();
    test_nodata_and_tamper();
    test_tolerant_trace_selects_compression();
    test_fallback_on_drift_and_quality_breach();
    test_no_oscillation();
    test_determinism_and_schedule();
    test_per_layer_and_global_budgets();
    test_control_comparison();
    std::printf("kv_compression_tuner: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
