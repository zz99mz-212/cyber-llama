// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module test_homeostatic_arch_controller_runtime; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-work.
// Clean-room: authored for cyber-llama from the repository's own headers and
// the frozen P2-H3 pre-registration; no third-party code copied.
// Provenance note: author declaration observed on disk; not an independent legal attestation.
//
// Standalone C++17 unit tests + cutwires for the P2-H3 runtime adapter seam
// (default OFF/identity, fail-closed host telemetry admission, thermal/load/
// memory gates, safety/fault fallback, switch dwell/window hysteresis,
// eval-scale homeostasis path, canonical receipt + tamper detection,
// determinism/reset). Fixtures here are synthetic unit-test inputs; real host
// telemetry and model profiles are exercised by the R&D driver/receipt.

#include "cyber_llama/homeostatic_runtime_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama;
using namespace cyber_llama::homeo;
using namespace cyber_llama::homeo::runtime;

struct TestRunner {
    int passed = 0;
    int failed = 0;
    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) ++passed;
        else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};
TestRunner g_tr;
#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

tier_router::ModelCapability cap(const std::string & id, tier_router::Tier tier,
                                 uint32_t ctx, uint64_t vram, double cost,
                                 double tps, double fixed_ms, uint32_t max_hops,
                                 bool tools, bool web, double quality,
                                 uint32_t static_rank) {
    tier_router::ModelCapability c;
    c.id = id;
    c.tier = tier;
    c.context_length = ctx;
    c.vram_mb = vram;
    c.cost_per_1k_tokens = cost;
    c.tokens_per_sec = tps;
    c.fixed_latency_ms = fixed_ms;
    c.max_hops = max_hops;
    c.supports_tools = tools;
    c.supports_web = web;
    c.quiet_hours_safe = true;
    c.quality_score = quality;
    c.static_rank = static_rank;
    c.enabled = true;
    return c;
}

dynarch::ArchDescriptor arch(const std::string & name, const std::string & type_name,
                             dynarch::ArchType type, uint32_t layers, uint32_t d_model,
                             uint32_t heads, uint32_t kv_heads, uint32_t ctx) {
    dynarch::ArchDescriptor a;
    a.name = name;
    a.type = type;
    a.type_name = type_name;
    a.n_layers = layers;
    a.d_model = d_model;
    a.n_heads = heads;
    a.n_kv_heads = kv_heads;
    a.context_length = ctx;
    a.quantization = "q8_0";
    a.hop_support = false;
    a.max_loop_hops = 1u;
    a.kv_shared_policy = dynarch::KvSharedPolicy::Separate;
    a.native_loop_arch = false;
    a.tool_calling = true;
    return a;
}

RuntimeModel make_model(const std::string & id, tier_router::Tier tier,
                        uint32_t ctx, double quality, uint64_t weights_bytes,
                        uint64_t measured_rss, double tps, double fixed_ms,
                        uint32_t static_rank) {
    RuntimeModel m;
    m.profile.capability = cap(id, tier, ctx, 1024u, 0.02, tps, fixed_ms, 8u,
                               true, true, quality, static_rank);
    m.profile.arch = arch(id + "-arch", "llama", dynarch::ArchType::Llama, 8u, 512u,
                          8u, 8u, ctx);
    m.profile.weights_bytes = weights_bytes;
    m.profile.load_ms = 50.0;
    m.measured_rss_bytes = measured_rss;
    m.measured_quality = quality;
    return m;
}

std::vector<RuntimeModel> two_models() {
    std::vector<RuntimeModel> m;
    m.push_back(make_model("small", tier_router::Tier::Small, 16384u, 0.55,
                           64ULL * 1024ULL * 1024ULL, 128ULL * 1024ULL * 1024ULL,
                           120.0, 4.0, 1u));
    m.push_back(make_model("large", tier_router::Tier::Large, 32768u, 0.85,
                           1024ULL * 1024ULL * 1024ULL, 1200ULL * 1024ULL * 1024ULL,
                           20.0, 12.0, 0u));
    return m;
}

P2Options test_p2() {
    P2Options p;
    p.enabled = true;
    p.latent_competence = false;
    p.competence_ucb = true;
    p.ucb_prior_strength = 0.001;
    p.ucb_beta = 0.02;
    p.ucb_size_cost = 0.30;
    p.hierarchical_skill = true;
    p.global_blend_k = 3.0;
    p.gain_coeff = 0.95;
    p.cost_aware = false;
    p.escalation_gate = false;
    p.pi_stable = true;
    p.scale_up_deadband = 0.02;
    p.scale_down_deadband = 0.02;
    p.scale_confirm_windows = 2u;
    p.integral_leak = 0.20;
    p.antiwindup_backcalc = 0.5;
    p.thermal_aware = true;
    p.thermal_soft_temp = 85.0;
    p.thermal_deny_temp = 95.0;
    p.thermal_cost_weight = 1.0;
    p.demand_alloc = false;
    p.budget_pacing = false;
    p.expected_requests = 0u;
    p.safe_fallback_guard = false;
    p.beta_competence = true;
    p.competence_decay = 1.0;
    p.competence_prior_k = 0.5;
    p.guard_prior_k = 0.5;
    p.guard_skill_alpha = 0.25;
    p.switch_cost = 0.0;
    p.ucb_bonus_cap = 0.0;
    return p;
}

Config base_controller() {
    Config c;
    c.mode = Mode::Homeostatic;
    c.router = tier_router::RouterConfig{};
    c.loop = adaptive_loop_policy::default_config();
    c.thermal = thermal_governor::GovernorConfig{};
    c.thermal.required_sensors = thermal_governor::kRequireCpuTemp;
    c.thermal.thresholds.cpu_temp.deny_enter = 95.0;
    c.thermal.thresholds.cpu_temp.deny_exit = 90.0;
    c.thermal.thresholds.gpu_temp.deny_enter = 95.0;
    c.thermal.thresholds.gpu_temp.deny_exit = 90.0;
    c.planner = plan::PlannerConfig{};
    c.max_total_evals = 200000u;
    c.max_total_bytes = 200000ULL * 4096ULL;
    c.max_total_time_ms = 100000000ULL;
    c.kp = 0.5;
    c.ki = 0.08;
    c.window = 4u;
    c.warmup_windows = 0u;
    c.skill_alpha = 0.5;
    c.target_error = 0.12;
    c.calibration_window = 8u;
    c.p2 = test_p2();
    return c;
}

RuntimeConfig base_runtime(bool enabled = true) {
    RuntimeConfig rc;
    rc.enabled = enabled;
    rc.require_telemetry = true;
    rc.fail_closed = true;
    rc.deny_cpu_temp_c = 90.0;
    rc.deny_gpu_temp_c = 92.0;
    rc.soft_cpu_temp_c = 80.0;
    rc.soft_gpu_temp_c = 82.0;
    rc.max_load_per_core = 2.0;
    rc.deny_load_per_core = 4.0;
    rc.max_cpu_busy_fraction = 0.95;
    rc.min_mem_available_bytes = 64ULL * 1024ULL * 1024ULL;
    rc.mem_headroom_bytes = 32ULL * 1024ULL * 1024ULL;
    rc.safety_fallback_model_index = -1;
    rc.fallback_on_load_pressure = true;
    rc.fallback_on_memory_pressure = true;
    rc.fallback_on_thermal_soft = false;
    rc.fault_fallback_requests = 3u;
    rc.controller = base_controller();
    return rc;
}

HostSample good_sample() {
    HostSample s;
    s.timestamp_ms = 100000u;
    s.loadavg_1m = 1.0;
    s.loadavg_5m = 1.0;
    s.loadavg_15m = 1.0;
    s.cpu_busy_fraction = 0.20;
    s.cpu_busy_valid = true;
    s.ncpu = 16u;
    s.mem_total_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    s.mem_available_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    s.mem_valid = true;
    s.cpu_temp_c = 50.0;
    s.cpu_temp_valid = true;
    s.gpu_temp_c = 40.0;
    s.gpu_temp_valid = true;
    s.fan_rpm = 1200.0;
    s.fan_valid = true;
    s.power_w = 45.0;
    s.power_valid = true;
    return s;
}

DecisionRequest make_req(uint64_t id, uint32_t family = 0u) {
    DecisionRequest r;
    r.request_id = id;
    r.family = family;
    r.local_hour = 12u;
    r.task.prompt_tokens = 128u;
    r.task.structure_complexity = 0.15;
    r.task.multi_hop_hops = 0u;
    r.task.requires_tools = false;
    r.task.requires_web = false;
    r.task.reasoning_ambiguity = 0.05;
    r.task.uncertainty = 0.10;
    r.task.verifier_signal_present = true;
    r.task.verifier_confidence = 0.9;
    r.task.budget = tier_router::BudgetClass::Normal;
    r.task.latency = tier_router::LatencyClass::Batch;
    r.constraints = tier_router::RouteConstraints{};
    r.context_tokens = 256u;
    r.output_tokens = 16u;
    adaptive_loop_policy::TokenFeatures f;
    f.residual = 0.4;
    f.residual_decay = 0.4;
    f.contraction = 0.5;
    f.oscillation = 0.1;
    f.entropy = 0.3;
    f.margin = 0.7;
    f.confidence = 0.7;
    f.verification_present = true;
    f.verification = 0.9;
    r.rows = {f, f};
    return r;
}

RuntimeRequest wrap(const DecisionRequest & dr, const std::string & passthrough = "passthrough-model",
                    int32_t passthrough_index = 7) {
    RuntimeRequest rr;
    rr.controller = dr;
    rr.passthrough_model_id = passthrough;
    rr.passthrough_model_index = passthrough_index;
    return rr;
}

void test_config_and_disabled_identity() {
    std::printf("== config validation / default OFF identity\n");
    {
        RuntimeConfig rc = base_runtime(false);
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure({}, rc, &reason) == RuntimeStatus::Ok);
        CHECK(reason == "OK:adapter-disabled-identity");
        CHECK(a.configured());
        CHECK(HomeostaticRuntimeAdapter::verify_stats(a.stats()));
        RuntimeRequest rr = wrap(make_req(1u), "my-static-route", 3);
        HostSample s = good_sample();
        RuntimeDecision d = a.decide(rr, s);
        CHECK(d.status == RuntimeStatus::Disabled);
        CHECK(d.admission == RuntimeAdmission::PassThrough);
        CHECK(!d.adapter_enabled);
        CHECK(d.selected_model_id == "my-static-route");
        CHECK(d.selected_model_index == 3);
        CHECK(HomeostaticRuntimeAdapter::verify_decision(d));
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = true;
        std::string r2;
        CHECK(a.observe(o, &r2) == RuntimeStatus::Ok);
        CHECK(a.stats().requests == 1u);
        CHECK(a.stats().pass_through == 1u);
        CHECK(a.stats().admitted == 1u);
        CHECK(HomeostaticRuntimeAdapter::verify_stats(a.stats()));
        // Fail-closed on malformed request even in disabled identity mode.
        DecisionRequest bad = make_req(0u);
        RuntimeDecision db = a.decide(wrap(bad), s);
        CHECK(db.status == RuntimeStatus::InvalidRequest);
        CHECK(db.admission == RuntimeAdmission::RefusedPolicy);
        RuntimeOutcome ob;
        ob.controller.request_id = 0u;
        ob.controller.admitted = false;
        CHECK(a.observe(ob) == RuntimeStatus::Ok);
        CHECK(a.stats().invalid_requests == 1u);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.fail_closed = false;
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure(two_models(), rc, &reason) == RuntimeStatus::InvalidConfig);
        CHECK(reason.find("fail-closed") != std::string::npos);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.controller.thermal.required_sensors = 0u;
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure(two_models(), rc, &reason) == RuntimeStatus::InvalidConfig);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.soft_cpu_temp_c = 95.0;
        rc.deny_cpu_temp_c = 90.0;
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure(two_models(), rc, &reason) == RuntimeStatus::InvalidConfig);
        CHECK(reason.find("temperature") != std::string::npos);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.max_load_per_core = 5.0;
        rc.deny_load_per_core = 4.0;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::InvalidConfig);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.safety_fallback_model_index = 9;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::InvalidConfig);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.fault_fallback_requests = 0u;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::InvalidConfig);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.max_switches_per_window = 5u;
        rc.switch_window_requests = 4u;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::InvalidConfig);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.min_resident_dwell_requests = 2u;
        rc.controller.p2.enabled = false;
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure(two_models(), rc, &reason) == RuntimeStatus::InvalidConfig);
        CHECK(reason.find("switch-hysteresis") != std::string::npos);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure({}, rc, &reason) == RuntimeStatus::InvalidConfig);
        CHECK(a.configure(two_models(), rc, &reason) == RuntimeStatus::Ok);
        CHECK(reason == "OK");
        CHECK(HomeostaticRuntimeAdapter::verify_stats(a.stats()));
    }
}

void test_telemetry_fail_closed() {
    std::printf("== telemetry validation / fail-closed refusals\n");
    RuntimeConfig rc = base_runtime(true);
    HomeostaticRuntimeAdapter a;
    CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
    HostSample s = good_sample();
    s.timestamp_ms = 0u;
    RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
    CHECK(d.status == RuntimeStatus::Refused);
    CHECK(d.admission == RuntimeAdmission::RefusedTelemetry);
    CHECK(d.reason == "RED:telemetry-invalid");
    CHECK(d.selected_model_index == -1);
    CHECK(HomeostaticRuntimeAdapter::verify_decision(d));
    RuntimeOutcome o;
    o.controller.request_id = 1u;
    o.controller.admitted = false;
    CHECK(a.observe(o) == RuntimeStatus::Ok);
    CHECK(a.stats().telemetry_refused == 1u);
    CHECK(a.stats().refused == 1u);

    s = good_sample();
    s.mem_valid = false;
    d = a.decide(wrap(make_req(2u)), s);
    CHECK(d.admission == RuntimeAdmission::RefusedTelemetry);
    CHECK(d.reason == "NODATA:telemetry-missing-memory");
    o.controller.request_id = 2u;
    CHECK(a.observe(o) == RuntimeStatus::Ok);

    s = good_sample();
    s.cpu_temp_valid = false;
    s.gpu_temp_valid = false;
    d = a.decide(wrap(make_req(3u)), s);
    CHECK(d.admission == RuntimeAdmission::RefusedTelemetry);
    CHECK(d.reason == "NODATA:telemetry-missing-temperature");
    o.controller.request_id = 3u;
    CHECK(a.observe(o) == RuntimeStatus::Ok);
    CHECK(a.stats().telemetry_refused == 3u);

    // Missing GPU temp is allowed when the governor only requires CPU temp.
    s = good_sample();
    s.gpu_temp_valid = false;
    d = a.decide(wrap(make_req(4u)), s);
    CHECK(d.status == RuntimeStatus::Ok);
    CHECK(runtime_admission_admitted(d.admission));
    o.controller.request_id = 4u;
    o.controller.admitted = true;
    o.controller.correct = true;
    CHECK(a.observe(o) == RuntimeStatus::Ok);
}

void test_thermal_load_memory_gates() {
    std::printf("== thermal / load / memory admission and safety fallback\n");
    {
        RuntimeConfig rc = base_runtime(true);
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        s.cpu_temp_c = 91.0; // >= deny_cpu_temp_c (90)
        RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
        CHECK(d.status == RuntimeStatus::Refused);
        CHECK(d.admission == RuntimeAdmission::ThermalDenied);
        CHECK(d.reason == "RED:thermal-trip");
        CHECK(d.thermal_denied);
        CHECK(d.selected_model_index == -1);
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = false;
        CHECK(a.observe(o) == RuntimeStatus::Ok);
        CHECK(a.stats().thermal_denied == 1u);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        s.loadavg_1m = 16.0 * 4.0; // load per core = 4.0 => deny
        RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
        CHECK(d.admission == RuntimeAdmission::RefusedLoad);
        CHECK(d.reason == "NODATA:load-denied");
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = false;
        CHECK(a.observe(o) == RuntimeStatus::Ok);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        s.loadavg_1m = 16.0 * 2.5; // > max 2.0, < deny 4.0 => load pressure fallback
        RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
        CHECK(d.status == RuntimeStatus::Ok);
        CHECK(runtime_admission_admitted(d.admission));
        CHECK(d.load_pressure);
        CHECK(d.safety_fallback_used);
        CHECK(d.selected_model_id == "small");
        CHECK(d.fallback_used);
        CHECK(HomeostaticRuntimeAdapter::verify_decision(d));
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = true;
        o.controller.correct = true;
        CHECK(a.observe(o) == RuntimeStatus::Ok);
        CHECK(a.stats().load_fallbacks == 1u);
        CHECK(a.stats().safety_fallbacks == 1u);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        s.mem_available_bytes = 32ULL * 1024ULL * 1024ULL; // < min 64MB => deny
        RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
        CHECK(d.admission == RuntimeAdmission::RefusedMemory);
        CHECK(d.reason == "NODATA:memory-insufficient");
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = false;
        CHECK(a.observe(o) == RuntimeStatus::Ok);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        // Small rss 128MB + headroom 32MB fits; large rss 1200MB does not.
        // 768MB leaves planner usable 256MB after default 512MB headroom.
        s.mem_available_bytes = 768ULL * 1024ULL * 1024ULL;
        RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
        CHECK(d.status == RuntimeStatus::Ok);
        CHECK(d.memory_pressure);
        CHECK(d.safety_fallback_used);
        CHECK(d.selected_model_id == "small");
        CHECK(d.admission == RuntimeAdmission::MemoryFallback);
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = true;
        o.controller.correct = true;
        CHECK(a.observe(o) == RuntimeStatus::Ok);
        CHECK(a.stats().memory_fallbacks == 1u);
    }
    {
        // Declared fallback index (large) is used when feasible and pressure hits.
        RuntimeConfig rc = base_runtime(true);
        rc.safety_fallback_model_index = 1;
        rc.fallback_on_thermal_soft = true;
        rc.soft_cpu_temp_c = 70.0;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        s.cpu_temp_c = 75.0; // soft pressure only, below deny 90
        RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
        CHECK(d.status == RuntimeStatus::Ok);
        CHECK(d.admission == RuntimeAdmission::SafetyFallback);
        CHECK(d.selected_model_id == "large");
        CHECK(d.safety_fallback_used);
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = true;
        o.controller.correct = true;
        CHECK(a.observe(o) == RuntimeStatus::Ok);
        CHECK(a.stats().safety_fallbacks == 1u);
    }
}

void test_controller_thermal_and_fault_fallback() {
    std::printf("== controller thermal refusal / runtime fault fallback latch\n");
    {
        RuntimeConfig rc = base_runtime(true);
        rc.deny_cpu_temp_c = 200.0; // adapter hard gate disabled by threshold
        rc.soft_cpu_temp_c = 199.0;
        rc.controller.p2.thermal_soft_temp = 70.0;
        rc.controller.p2.thermal_deny_temp = 95.0;
        rc.controller.thermal.thresholds.cpu_temp.warn_enter = 60.0;
        rc.controller.thermal.thresholds.cpu_temp.warn_exit = 55.0;
        rc.controller.thermal.thresholds.cpu_temp.throttle_enter = 70.0;
        rc.controller.thermal.thresholds.cpu_temp.throttle_exit = 65.0;
        rc.controller.thermal.thresholds.cpu_temp.deny_enter = 80.0;
        rc.controller.thermal.thresholds.cpu_temp.deny_exit = 75.0;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        s.cpu_temp_c = 82.0; // controller governor denies
        RuntimeDecision d = a.decide(wrap(make_req(1u)), s);
        CHECK(d.status == RuntimeStatus::Refused);
        CHECK(d.admission == RuntimeAdmission::RefusedThermal);
        CHECK(d.thermal_denied);
        RuntimeOutcome o;
        o.controller.request_id = 1u;
        o.controller.admitted = false;
        CHECK(a.observe(o) == RuntimeStatus::Ok);
        CHECK(a.stats().thermal_denied == 1u);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.fault_fallback_requests = 3u;
        rc.controller.p2.competence_prior_k = 0.5;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        RuntimeRequest rr = wrap(make_req(1u));
        RuntimeDecision d1 = a.decide(rr, s);
        CHECK(d1.status == RuntimeStatus::Ok);
        CHECK(!d1.safety_fallback_used);
        CHECK(d1.selected_model_id == "large"); // higher prior
        RuntimeOutcome o1;
        o1.controller.request_id = 1u;
        o1.controller.admitted = true;
        o1.controller.correct = false;
        o1.runtime_failure = true;
        o1.failure_reason = "OOM";
        CHECK(a.observe(o1) == RuntimeStatus::Ok);
        CHECK(a.stats().runtime_failures == 1u);
        CHECK(a.stats().fault_latch_remaining == 3u);
        RuntimeDecision d2 = a.decide(wrap(make_req(2u)), s);
        CHECK(d2.status == RuntimeStatus::Ok);
        CHECK(d2.admission == RuntimeAdmission::FaultFallback);
        CHECK(d2.safety_fallback_used);
        CHECK(d2.selected_model_id == "small"); // excludes failed large model
        RuntimeOutcome o2;
        o2.controller.request_id = 2u;
        o2.controller.admitted = true;
        o2.controller.correct = true;
        CHECK(a.observe(o2) == RuntimeStatus::Ok);
        CHECK(a.stats().fault_fallbacks == 1u);
        CHECK(a.stats().fault_latch_remaining == 2u);
        RuntimeDecision d3 = a.decide(wrap(make_req(3u)), s);
        CHECK(d3.admission == RuntimeAdmission::FaultFallback);
        CHECK(d3.selected_model_id == "small");
        o2.controller.request_id = 3u;
        CHECK(a.observe(o2) == RuntimeStatus::Ok);
        CHECK(a.stats().fault_latch_remaining == 1u);
        RuntimeDecision d4 = a.decide(wrap(make_req(4u)), s);
        CHECK(d4.admission == RuntimeAdmission::FaultFallback);
        o2.controller.request_id = 4u;
        CHECK(a.observe(o2) == RuntimeStatus::Ok);
        CHECK(a.stats().fault_latch_remaining == 0u);
        RuntimeDecision d5 = a.decide(wrap(make_req(5u)), s);
        CHECK(d5.admission != RuntimeAdmission::FaultFallback);
        o2.controller.request_id = 5u;
        CHECK(a.observe(o2) == RuntimeStatus::Ok);
    }
}

void test_switch_hysteresis() {
    std::printf("== switch dwell / rolling window hysteresis\n");
    {
        // P2 selection starts on large prior; one failure makes small better.
        RuntimeConfig rc = base_runtime(true);
        rc.controller.p2.thermal_aware = false;
        rc.controller.p2.competence_prior_k = 0.5;
        rc.controller.p2.hierarchical_skill = true;
        rc.controller.p2.global_blend_k = 1.0;
        rc.min_resident_dwell_requests = 2u;
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure(two_models(), rc, &reason) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        RuntimeDecision d1 = a.decide(wrap(make_req(1u, 0u)), s);
        CHECK(d1.selected_model_id == "large");
        RuntimeOutcome o1;
        o1.controller.request_id = 1u;
        o1.controller.admitted = true;
        o1.controller.correct = false;
        CHECK(a.observe(o1) == RuntimeStatus::Ok);
        RuntimeDecision d2 = a.decide(wrap(make_req(2u, 0u)), s);
        CHECK(d2.status == RuntimeStatus::Ok);
        CHECK(d2.switch_hysteresis_blocked);
        CHECK(d2.selected_model_id == "large");
        CHECK(!d2.switched_model);
        RuntimeOutcome o2;
        o2.controller.request_id = 2u;
        o2.controller.admitted = true;
        o2.controller.correct = false;
        CHECK(a.observe(o2) == RuntimeStatus::Ok);
        CHECK(a.stats().switch_hysteresis_blocks == 1u);
        RuntimeDecision d3 = a.decide(wrap(make_req(3u, 0u)), s);
        CHECK(d3.status == RuntimeStatus::Ok);
        CHECK(!d3.switch_hysteresis_blocked);
        CHECK(d3.selected_model_id == "small");
        CHECK(d3.switched_model);
        RuntimeOutcome o3;
        o3.controller.request_id = 3u;
        o3.controller.admitted = true;
        o3.controller.correct = true;
        CHECK(a.observe(o3) == RuntimeStatus::Ok);
        CHECK(a.stats().model_switches >= 1u);
    }
    {
        RuntimeConfig rc = base_runtime(true);
        rc.controller.p2.thermal_aware = false;
        rc.controller.p2.competence_prior_k = 0.5;
        rc.controller.p2.hierarchical_skill = true;
        rc.controller.p2.global_blend_k = 1.0;
        rc.min_resident_dwell_requests = 0u;
        rc.max_switches_per_window = 1u;
        rc.switch_window_requests = 10u;
        HomeostaticRuntimeAdapter a;
        CHECK(a.configure(two_models(), rc) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        RuntimeDecision d1 = a.decide(wrap(make_req(1u, 0u)), s);
        CHECK(d1.selected_model_id == "large");
        RuntimeOutcome o1;
        o1.controller.request_id = 1u;
        o1.controller.admitted = true;
        o1.controller.correct = false;
        CHECK(a.observe(o1) == RuntimeStatus::Ok);
        RuntimeDecision d2 = a.decide(wrap(make_req(2u, 0u)), s);
        CHECK(d2.selected_model_id == "small"); // switch #1 allowed
        CHECK(d2.switched_model);
        RuntimeOutcome o2;
        o2.controller.request_id = 2u;
        o2.controller.admitted = true;
        o2.controller.correct = false;
        CHECK(a.observe(o2) == RuntimeStatus::Ok);
        RuntimeDecision d3 = a.decide(wrap(make_req(3u, 0u)), s);
        CHECK(d3.switch_hysteresis_blocked); // cap 1/10 blocks switching back
        CHECK(d3.selected_model_id == "small");
        RuntimeOutcome o3;
        o3.controller.request_id = 3u;
        o3.controller.admitted = true;
        o3.controller.correct = true;
        CHECK(a.observe(o3) == RuntimeStatus::Ok);
        CHECK(a.stats().switch_hysteresis_blocks >= 1u);
    }
}

void test_eval_scale_homeostasis_and_determinism() {
    std::printf("== eval-scale homeostasis / determinism / reset / tamper\n");
    RuntimeConfig rc = base_runtime(true);
    rc.controller.p2.safe_fallback_guard = false;
    rc.controller.window = 4u;
    rc.controller.p2.pi_stable = true;
    rc.controller.p2.scale_confirm_windows = 2u;
    rc.controller.p2.scale_up_deadband = 0.01;
    rc.controller.p2.scale_down_deadband = 0.01;

    auto run_sequence = [&](HomeostaticRuntimeAdapter & a) {
        HostSample s = good_sample();
        std::vector<std::string> shas;
        for (uint64_t i = 1; i <= 16; ++i) {
            RuntimeDecision d = a.decide(wrap(make_req(i, 0u)), s);
            CHECK(d.status == RuntimeStatus::Ok);
            CHECK(HomeostaticRuntimeAdapter::verify_decision(d));
            shas.push_back(d.decision_sha256);
            RuntimeOutcome o;
            o.controller.request_id = i;
            o.controller.admitted = true;
            o.controller.correct = false; // force high error window
            CHECK(a.observe(o) == RuntimeStatus::Ok);
        }
        return shas;
    };
    HomeostaticRuntimeAdapter a1;
    CHECK(a1.configure(two_models(), rc) == RuntimeStatus::Ok);
    std::vector<std::string> s1 = run_sequence(a1);
    CHECK(a1.stats().controller_stats.eval_scale > 1.0);
    CHECK(HomeostaticRuntimeAdapter::verify_stats(a1.stats()));
    // Determinism: fresh identical adapter gives identical decision digests.
    HomeostaticRuntimeAdapter a2;
    CHECK(a2.configure(two_models(), rc) == RuntimeStatus::Ok);
    std::vector<std::string> s2 = run_sequence(a2);
    CHECK(s1 == s2);
    CHECK(a1.stats().receipt_sha256 == a2.stats().receipt_sha256);
    // Reset restores initial state and first decision digest.
    std::string r;
    CHECK(a1.reset(&r) == RuntimeStatus::Ok);
    CHECK(r == "OK");
    RuntimeDecision first = a1.decide(wrap(make_req(1u, 0u)), good_sample());
    CHECK(first.decision_sha256 == s1.front());

    // Tamper detection on decision and stats (including nested controller stats).
    RuntimeDecision bad = first;
    bad.selected_model_id = "tampered";
    CHECK(!HomeostaticRuntimeAdapter::verify_decision(bad));
    RuntimeDecision bad2 = first;
    bad2.admission = RuntimeAdmission::RefusedLoad;
    CHECK(!HomeostaticRuntimeAdapter::verify_decision(bad2));
    RuntimeStats st = a1.stats();
    CHECK(HomeostaticRuntimeAdapter::verify_stats(st));
    st.requests += 1u;
    CHECK(!HomeostaticRuntimeAdapter::verify_stats(st));
    st = a1.stats();
    st.controller_stats.admitted += 1u;
    CHECK(!HomeostaticRuntimeAdapter::verify_stats(st));
    st = a1.stats();
    st.receipt_sha256 = "deadbeef";
    CHECK(!HomeostaticRuntimeAdapter::verify_stats(st));
    // Decision telemetry sha matches canonical host sample hash.
    HostSample s = good_sample();
    RuntimeDecision d = a1.decide(wrap(make_req(2u, 0u)), s);
    CHECK(d.telemetry_sha256.size() == 64u);
    CHECK(d.telemetry_sha256 == host_sample_sha256(s));
    CHECK(HomeostaticRuntimeAdapter::verify_decision(d));
    RuntimeOutcome o;
    o.controller.request_id = 2u;
    o.controller.admitted = true;
    o.controller.correct = true;
    CHECK(a1.observe(o) == RuntimeStatus::Ok);
}

void test_receipt_tamper_and_host_helpers() {
    std::printf("== host sample helpers / receipt fields\n");
    HostSample s = good_sample();
    CHECK(host_sample_structurally_valid(s));
    CHECK(to_thermal_reading(s).origin == thermal_governor::TelemetryOrigin::Sysfs);
    CHECK(to_thermal_reading(s).cpu_temp.readable);
    CHECK(host_sample_sha256(s).size() == 64u);
    HostSample bad = s;
    bad.cpu_temp_c = 999.0;
    CHECK(!host_sample_structurally_valid(bad));
    bad = s;
    bad.mem_available_bytes = bad.mem_total_bytes + 1u;
    CHECK(!host_sample_structurally_valid(bad));
    bad = s;
    bad.throttle_flags = 1u << 30u;
    CHECK(!host_sample_structurally_valid(bad));
    CHECK(runtime_admission_admitted(RuntimeAdmission::Admitted));
    CHECK(runtime_admission_admitted(RuntimeAdmission::PassThrough));
    CHECK(runtime_admission_admitted(RuntimeAdmission::LoadFallback));
    CHECK(!runtime_admission_admitted(RuntimeAdmission::ThermalDenied));
    CHECK(!runtime_admission_admitted(RuntimeAdmission::RefusedPolicy));
}

void test_family_prior_and_forced_model_cutwires() {
    std::printf("== family prior / forced model / validation cutwires\n");
    {
        RuntimeConfig rc = base_runtime(true);
        rc.controller.p2.cost_aware = false;
        rc.controller.p2.safe_fallback_guard = false;
        rc.controller.p2.competence_ucb = false;
        rc.controller.p2.beta_competence = false;
        rc.controller.p2.hierarchical_skill = false;
        rc.controller.p2.thermal_aware = false;
        rc.controller.p2.pi_stable = false;
        std::vector<RuntimeModel> models = two_models();
        for (RuntimeModel & m : models) {
            m.profile.capability.quality_score = 0.80;
            m.measured_quality = 0.80;
        }
        models[0].profile.family_quality = {0.10, 0.90};
        models[1].profile.family_quality = {0.90, 0.10};
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure(models, rc, &reason) == RuntimeStatus::Ok);
        HostSample s = good_sample();
        RuntimeDecision d0 = a.decide(wrap(make_req(1u, 0u)), s);
        CHECK(d0.status == RuntimeStatus::Ok);
        CHECK(d0.selected_model_id == "large");
        RuntimeOutcome o0;
        o0.controller.request_id = 1u;
        o0.controller.admitted = true;
        o0.controller.correct = true;
        CHECK(a.observe(o0) == RuntimeStatus::Ok);
        RuntimeDecision d1 = a.decide(wrap(make_req(2u, 1u)), s);
        CHECK(d1.status == RuntimeStatus::Ok);
        CHECK(d1.selected_model_id == "small");
        // Legacy empty family_quality keeps the overall-quality behavior.
        for (RuntimeModel & m : models) m.profile.family_quality.clear();
        models[0].profile.capability.quality_score = 0.70;
        models[1].profile.capability.quality_score = 0.90;
        HomeostaticRuntimeAdapter b;
        CHECK(b.configure(models, rc) == RuntimeStatus::Ok);
        RuntimeDecision dl = b.decide(wrap(make_req(1u, 0u)), s);
        CHECK(dl.selected_model_id == "large");
    }
    {
        std::vector<RuntimeModel> models = two_models();
        models[0].profile.family_quality.assign(17u, 0.5);
        RuntimeConfig rc = base_runtime(true);
        HomeostaticRuntimeAdapter a;
        std::string reason;
        CHECK(a.configure(models, rc, &reason) == RuntimeStatus::InvalidConfig);
        CHECK(reason.find("family-quality-size") != std::string::npos);
        models[0].profile.family_quality = {0.5, 1.5};
        CHECK(a.configure(models, rc, &reason) == RuntimeStatus::InvalidConfig);
        CHECK(reason.find("family-quality") != std::string::npos);
    }
    {
        // Direct controller forced candidate validation / pinning.
        HomeostaticArchController ctl;
        std::vector<ModelProfile> profiles;
        for (const RuntimeModel & m : two_models()) profiles.push_back(m.profile);
        Config c = base_controller();
        c.p2.cost_aware = false;
        c.p2.safe_fallback_guard = false;
        c.p2.competence_ucb = false;
        c.p2.thermal_aware = false;
        std::string reason;
        CHECK(ctl.configure(profiles, c, &reason) == Status::Ok);
        DecisionRequest req = make_req(1u, 0u);
        req.reading = to_thermal_reading(good_sample());
        req.memory.known = true;
        req.memory.vram_free_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
        req.memory.vram_total_bytes = req.memory.vram_free_bytes;
        req.forced_model_index = 99;
        Decision bad = ctl.decide(req);
        CHECK(bad.status == Status::InvalidRequest);
        CHECK(bad.admission == Admission::InvalidRequest);
        Outcome ob;
        ob.request_id = 1u;
        ob.admitted = false;
        CHECK(ctl.observe(ob) == Status::Ok);
        req = make_req(2u, 0u);
        req.reading = to_thermal_reading(good_sample());
        req.memory.known = true;
        req.memory.vram_free_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
        req.memory.vram_total_bytes = req.memory.vram_free_bytes;
        req.forced_model_index = 0;
        Decision forced = ctl.decide(req);
        CHECK(forced.status == Status::Ok);
        CHECK(forced.selected_model_index == 0);
        CHECK(forced.fallback_used);
        CHECK(HomeostaticArchController::verify_decision(forced));
        ob.request_id = 2u;
        ob.admitted = true;
        ob.correct = true;
        CHECK(ctl.observe(ob) == Status::Ok);
    }
}

} // namespace

int main() {
    std::printf("test_homeostatic_arch_controller_runtime (P2-H3 adapter seam)\n");
    test_config_and_disabled_identity();
    test_telemetry_fail_closed();
    test_thermal_load_memory_gates();
    test_controller_thermal_and_fault_fallback();
    test_switch_hysteresis();
    test_eval_scale_homeostasis_and_determinism();
    test_receipt_tamper_and_host_helpers();
    test_family_prior_and_forced_model_cutwires();
    std::printf("total passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
