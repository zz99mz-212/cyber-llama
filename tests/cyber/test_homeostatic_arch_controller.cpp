// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module homeostatic_arch_controller; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-work.
// Clean-room: authored for cyber-llama from the repository's own headers and the frozen N6 pre-registration; no third-party code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
//
// Standalone C++17 unit test for cyber_llama::homeo::HomeostaticArchController.
// SYNTHETIC FIXTURES ONLY. A green test is not a live-model quality,
// throughput or production-wiring claim; this module has no production call path.

#include "cyber_llama/homeostatic_arch_controller.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama;
using namespace cyber_llama::homeo;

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
#define CHECK_NEAR(a, b, eps) g_tr.check(std::fabs((a) - (b)) <= (eps), #a " ~= " #b, __FILE__, __LINE__)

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
                             uint32_t heads, uint32_t kv_heads, uint32_t ctx,
                             bool loop_capable, bool tool) {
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
    a.hop_support = loop_capable;
    a.max_loop_hops = loop_capable ? 8u : 1u;
    a.kv_shared_policy = loop_capable ? dynarch::KvSharedPolicy::Shared
                                      : dynarch::KvSharedPolicy::Separate;
    a.native_loop_arch = loop_capable;
    a.tool_calling = tool;
    return a;
}

std::vector<ModelProfile> fleet() {
    std::vector<ModelProfile> m;
    {
        ModelProfile p;
        p.capability = cap("lfm2-1b-small", tier_router::Tier::Small, 4096u,
                           768u * 1024u * 1024u, 0.02, 120.0, 4.0, 4u, true, false, 0.52, 1u);
        p.arch = arch("lfm2-1b", "lfm2", dynarch::ArchType::Lfm2, 16u, 1024u, 16u, 8u,
                      4096u, true, true);
        p.weights_bytes = 640ull * 1024ull * 1024ull;
        p.load_ms = 80.0;
        m.push_back(p);
    }
    {
        ModelProfile p;
        p.capability = cap("qwen2.5-3b-mid", tier_router::Tier::Medium, 16384u,
                           3072u * 1024u * 1024u, 0.10, 55.0, 8.0, 6u, true, true, 0.70, 0u);
        p.arch = arch("qwen2.5-3b", "qwen2", dynarch::ArchType::Qwen2, 24u, 2048u, 16u, 8u,
                      16384u, false, true);
        p.weights_bytes = 2560ull * 1024ull * 1024ull;
        p.load_ms = 220.0;
        m.push_back(p);
    }
    {
        ModelProfile p;
        p.capability = cap("gemma-9b-code", tier_router::Tier::Medium, 8192u,
                           5120u * 1024u * 1024u, 0.18, 32.0, 10.0, 3u, true, false, 0.74, 2u);
        p.arch = arch("gemma-9b", "gemma", dynarch::ArchType::Gemma, 32u, 2560u, 20u, 4u,
                      8192u, false, true);
        p.weights_bytes = 4608ull * 1024ull * 1024ull;
        p.load_ms = 320.0;
        m.push_back(p);
    }
    {
        ModelProfile p;
        p.capability = cap("llama-13b-large", tier_router::Tier::Large, 32768u,
                           9216u * 1024u * 1024u, 0.35, 22.0, 14.0, 8u, true, true, 0.86, 3u);
        p.arch = arch("llama-13b", "llama", dynarch::ArchType::Llama, 40u, 4096u, 32u, 8u,
                      32768u, false, true);
        p.weights_bytes = 8704ull * 1024ull * 1024ull;
        p.load_ms = 520.0;
        m.push_back(p);
    }
    return m;
}

Config base_config(Mode mode) {
    Config c;
    c.mode = mode;
    c.max_total_evals = 200000;
    c.max_total_bytes = 200000ull * 4096ull;
    return c;
}

tier_router::TaskFeatures short_task() {
    tier_router::TaskFeatures t;
    t.prompt_tokens = 120u;
    t.structure_complexity = 0.10;
    t.multi_hop_hops = 0u;
    t.reasoning_ambiguity = 0.05;
    t.uncertainty = 0.05;
    t.verifier_signal_present = true;
    t.verifier_confidence = 0.95;
    return t;
}

tier_router::TaskFeatures long_task(uint32_t prompt) {
    tier_router::TaskFeatures t;
    t.prompt_tokens = prompt;
    t.structure_complexity = 0.35;
    t.multi_hop_hops = 0u;
    t.reasoning_ambiguity = 0.15;
    t.uncertainty = 0.15;
    t.verifier_signal_present = true;
    t.verifier_confidence = 0.75;
    return t;
}

tier_router::TaskFeatures ambiguous_task() {
    tier_router::TaskFeatures t;
    t.prompt_tokens = 500u;
    t.structure_complexity = 0.40;
    t.multi_hop_hops = 1u;
    t.reasoning_ambiguity = 0.85;
    t.uncertainty = 0.85;
    t.verifier_signal_present = false;
    return t;
}

std::vector<adaptive_loop_policy::TokenFeatures> rows_for(uint32_t prompt, int n = 4) {
    std::vector<adaptive_loop_policy::TokenFeatures> rows;
    for (int i = 0; i < n; ++i) {
        adaptive_loop_policy::TokenFeatures f;
        const double t = 0.2 + 0.7 * static_cast<double>(prompt % 4096u) / 4096.0;
        f.residual = 0.4 + 1.6 * t;
        f.residual_decay = 0.40 + 0.45 * t;
        f.contraction = 0.35 + 0.50 * t;
        f.oscillation = (i % 3 == 0) ? 0.1 : 0.0;
        f.entropy = 0.2 + 0.6 * t;
        f.margin = 0.8 - 0.5 * t;
        f.confidence = 0.85 - 0.5 * t;
        f.verification_present = true;
        f.verification = 0.7;
        rows.push_back(f);
    }
    return rows;
}

thermal_governor::TelemetryReading reading(double temp, uint64_t ts_ms) {
    thermal_governor::TelemetryReading r;
    r.timestamp_ms = ts_ms;
    r.origin = thermal_governor::TelemetryOrigin::Injected;
    r.cpu_temp = thermal_governor::TempSensor{true, temp};
    r.gpu_temp = thermal_governor::TempSensor{true, temp};
    r.fan = thermal_governor::FanSensor{true, 1200.0};
    return r;
}

plan::MemorySnapshot memory(uint64_t free_bytes = 12ull * 1024ull * 1024ull * 1024ull) {
    plan::MemorySnapshot m;
    m.known = true;
    m.vram_free_bytes = free_bytes;
    m.vram_total_bytes = free_bytes;
    m.model_weights_bytes = 0;
    return m;
}

DecisionRequest make_req(uint64_t id, const tier_router::TaskFeatures & task,
                         uint32_t prompt_ctx, uint32_t output_tokens,
                         double temp = 55.0, uint64_t ts = 100000u) {
    DecisionRequest req;
    req.request_id = id;
    req.family = 0u;
    req.local_hour = 12u;
    req.task = task;
    req.context_tokens = prompt_ctx;
    req.output_tokens = output_tokens;
    req.rows = rows_for(prompt_ctx);
    req.reading = reading(temp, ts + id * 100u);
    req.memory = memory();
    return req;
}

void test_config_and_model_validation() {
    std::printf("== config / model validation\n");
    HomeostaticArchController c;
    std::string reason;
    const std::vector<ModelProfile> models = fleet();
    CHECK(c.configure(models, base_config(Mode::Homeostatic), &reason) == Status::Ok);
    CHECK(c.configured());

    Config bad = base_config(Mode::Homeostatic);
    bad.target_error = 0.0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    CHECK_MSG(reason.find("RED:") != std::string::npos, reason);

    std::vector<ModelProfile> empty;
    CHECK(c.configure(empty, base_config(Mode::Homeostatic), &reason) == Status::NoModels);
    CHECK(!c.configured());

    std::vector<ModelProfile> bad_arch = models;
    bad_arch[0].arch.quantization = "not-a-quant";
    CHECK(c.configure(bad_arch, base_config(Mode::Homeostatic), &reason) == Status::InvalidConfig);
    CHECK_MSG(reason.find("NODATA:arch-probe") != std::string::npos, reason);

    std::vector<ModelProfile> dup = models;
    dup[1].capability.id = dup[0].capability.id;
    CHECK(c.configure(dup, base_config(Mode::Homeostatic), &reason) == Status::InvalidConfig);
    CHECK_MSG(reason.find("RED:duplicate-model-id") != std::string::npos, reason);

    CHECK(c.configure(models, base_config(Mode::StaticTier), &reason) == Status::Ok);
}

void test_geometry_and_static_controls() {
    std::printf("== geometry admission / static controls\n");
    std::string reason;
    const std::vector<ModelProfile> models = fleet();

    // 16000-token request: m0 (4k) and m2 (8k) are context infeasible; m3
    // (llama 8.7GiB weights) is geometry infeasible under 12GiB VRAM + KV;
    // m1 (qwen 16k) is the only geometry/capability-feasible model.
    HomeostaticArchController c;
    CHECK(c.configure(models, base_config(Mode::FixedLarge), &reason) == Status::Ok);
    DecisionRequest req = make_req(1u, long_task(16000u), 16000u, 64u);
    Decision d = c.decide(req);
    CHECK(d.status == Status::Ok);
    CHECK(d.admission == Admission::Admitted);
    CHECK(d.selected_model_id == "qwen2.5-3b-mid");
    CHECK(d.geometry_ok);
    CHECK(d.geometry_cap >= 1u);
    CHECK(d.kv_bytes_per_token > 0u);
    CHECK(HomeostaticArchController::verify_decision(d));
    Outcome o;
    o.request_id = req.request_id;
    o.admitted = true;
    o.correct = true;
    CHECK(c.observe(o, &reason) == Status::Ok);
    CHECK(c.stats().correct == 1u);
    CHECK(c.stats().resident_model == 1);
    CHECK(c.stats().model_switches == 0u); // initial load is not a switch

    // VRAM too small for any model -> geometry-infeasible fail closed.
    HomeostaticArchController c2;
    CHECK(c2.configure(models, base_config(Mode::Homeostatic), &reason) == Status::Ok);
    DecisionRequest tiny = make_req(2u, short_task(), 120u, 24u);
    tiny.memory = memory(256ull * 1024ull * 1024ull);
    Decision d2 = c2.decide(tiny);
    CHECK(d2.status == Status::Refused);
    CHECK(d2.admission == Admission::GeometryInfeasible);
    CHECK(d2.admission_reason == "NODATA:geometry-infeasible");
    CHECK(HomeostaticArchController::verify_decision(d2));

    // FixedSmall and StaticTier deterministic model choices on short task.
    HomeostaticArchController small;
    CHECK(small.configure(models, base_config(Mode::FixedSmall), &reason) == Status::Ok);
    Decision ds = small.decide(make_req(3u, short_task(), 120u, 24u));
    CHECK(ds.status == Status::Ok);
    CHECK(ds.selected_model_id == "lfm2-1b-small");

    HomeostaticArchController tier;
    CHECK(tier.configure(models, base_config(Mode::StaticTier), &reason) == Status::Ok);
    Decision dt = tier.decide(make_req(4u, short_task(), 120u, 24u));
    CHECK(dt.status == Status::Ok);
    // static_rank 0 is qwen2.5-3b-mid.
    CHECK(dt.selected_model_id == "qwen2.5-3b-mid");

    // Omitted context constraint in router still enforced by geometry.
    DecisionRequest no_ctx = make_req(5u, short_task(), 120u, 24u);
    no_ctx.context_tokens = 0u;
    Decision d5 = tier.decide(no_ctx);
    CHECK(d5.status == Status::InvalidRequest);
    CHECK(d5.admission == Admission::InvalidRequest);
}

void test_thermal_governor_and_trip() {
    std::printf("== thermal admission / throttle / no-adapt trip\n");
    std::string reason;
    const std::vector<ModelProfile> models = fleet();

    HomeostaticArchController c;
    CHECK(c.configure(models, base_config(Mode::StaticTier), &reason) == Status::Ok);
    // 85 C is inside default throttle band (throttle_enter 82).
    DecisionRequest hot = make_req(10u, short_task(), 120u, 24u, 85.0, 100000u);
    Decision dh = c.decide(hot);
    CHECK(dh.status == Status::Ok);
    CHECK(dh.admission == Admission::Admitted);
    CHECK(dh.thermal_throttled);
    CHECK(dh.thermal_admitted);

    HomeostaticArchController cool;
    CHECK(cool.configure(models, base_config(Mode::StaticTier), &reason) == Status::Ok);
    DecisionRequest cold = make_req(10u, short_task(), 120u, 24u, 55.0, 100000u);
    Decision dc = cool.decide(cold);
    CHECK(dc.status == Status::Ok);
    CHECK(!dc.thermal_throttled);
    CHECK(dc.time_ms_planned > 0u);
    CHECK(dh.time_ms_planned > dc.time_ms_planned);

    // 95 C -> governor Deny for thermal-obeying arm.
    HomeostaticArchController deny;
    CHECK(deny.configure(models, base_config(Mode::StaticTier), &reason) == Status::Ok);
    DecisionRequest very_hot = make_req(11u, short_task(), 120u, 24u, 95.0, 100000u);
    Decision dd = deny.decide(very_hot);
    CHECK(dd.status == Status::Refused);
    CHECK(dd.admission == Admission::ThermalDenied);
    CHECK(HomeostaticArchController::verify_decision(dd));
    Outcome o;
    o.request_id = 11u;
    o.admitted = false;
    CHECK(deny.observe(o, &reason) == Status::Ok);
    CHECK(deny.stats().refused == 1u);

    // NoAdaptation ignores throttle band but trips at >=95 C.
    HomeostaticArchController noad;
    CHECK(noad.configure(models, base_config(Mode::NoAdaptation), &reason) == Status::Ok);
    Decision dn = noad.decide(make_req(12u, short_task(), 120u, 24u, 85.0, 100000u));
    CHECK(dn.status == Status::Ok);
    CHECK(dn.thermal_admitted); // no governor telemetry decision is made
    CHECK(!dn.thermal_throttled);
    DecisionRequest trip_req = make_req(13u, short_task(), 120u, 24u, 95.0, 200000u);
    Decision dtrip = noad.decide(trip_req);
    CHECK(dtrip.status == Status::Refused);
    CHECK(dtrip.admission == Admission::ThermalTrip);
    CHECK(dtrip.admission_reason == "RED:thermal-trip");
}

void test_router_fallback_and_homeostatic() {
    std::printf("== fallback / homeostatic adaptation / calibration\n");
    std::string reason;
    const std::vector<ModelProfile> models = fleet();

    HomeostaticArchController c;
    CHECK(c.configure(models, base_config(Mode::Homeostatic), &reason) == Status::Ok);
    // Ambiguous task makes tier_router abstain (soft abstention) -> fallback.
    DecisionRequest amb = make_req(20u, ambiguous_task(), 500u, 64u);
    Decision d = c.decide(amb);
    CHECK(d.status == Status::Ok);
    CHECK(d.router_abstained);
    CHECK(d.fallback_used);
    CHECK(!d.selected_model_id.empty());
    CHECK(d.mean_depth >= 1);
    CHECK(d.evals_planned > 0);
    CHECK(HomeostaticArchController::verify_decision(d));
    Outcome o;
    o.request_id = 20u;
    o.admitted = true;
    o.correct = false;
    CHECK(c.observe(o, &reason) == Status::Ok);

    // Feed 60 wrong outcomes to force high error -> eval_scale increases,
    // bounded by slew_max and max. First window is warmup (no change).
    HomeostaticArchController h;
    CHECK(h.configure(models, base_config(Mode::Homeostatic), &reason) == Status::Ok);
    double prev_scale = 1.0;
    for (uint64_t i = 0; i < 60u; ++i) {
        DecisionRequest r = make_req(100u + i, short_task(), 120u, 24u, 55.0, 100000u);
        Decision dd = h.decide(r);
        CHECK(dd.status == Status::Ok);
        Outcome oo;
        oo.request_id = r.request_id;
        oo.admitted = true;
        oo.correct = false;
        CHECK(h.observe(oo, &reason) == Status::Ok);
        const double sc = h.stats().eval_scale;
        CHECK(sc >= 1.0 - 1e-12);
        CHECK(sc - prev_scale <= 0.08 + 1e-9); // slew-rate bounded
        CHECK(sc >= prev_scale - 1e-12);
        CHECK(sc <= 1.6 + 1e-9);
        prev_scale = sc;
    }
    CHECK(prev_scale > 1.0);
    CHECK(h.stats().windows == 3u);
    CHECK(h.stats().eval_scale_history.size() == 3u);
    CHECK_NEAR(h.stats().eval_scale_history[0], 1.0, 1e-12); // warmup holds
    CHECK(h.stats().warmup_windows_seen == 1u);
    CHECK(h.stats().window_updates >= 1u);
    CHECK(h.stats().calibration_fits + h.stats().calibration_failures >= 1u);
    CHECK(HomeostaticArchController::verify_stats(h.stats()));

    // All-correct outcomes drive error below target -> eval_scale decreases
    // from current value, still bounded.
    const double before = h.stats().eval_scale;
    for (uint64_t i = 0; i < 40u; ++i) {
        DecisionRequest r = make_req(500u + i, short_task(), 120u, 24u, 55.0, 100000u);
        Decision dd = h.decide(r);
        Outcome oo;
        oo.request_id = r.request_id;
        oo.admitted = true;
        oo.correct = true;
        CHECK(h.observe(oo, &reason) == Status::Ok);
        (void)dd;
    }
    CHECK(h.stats().eval_scale < before);
    CHECK(h.stats().correct == 40u);
}

void test_budget_determinism_tamper_and_oracle() {
    std::printf("== budgets / determinism / tamper / oracle\n");
    std::string reason;
    const std::vector<ModelProfile> models = fleet();

    // Budget exhaustion fails closed.
    Config tight = base_config(Mode::StaticTier);
    tight.max_total_evals = 1;
    HomeostaticArchController b;
    CHECK(b.configure(models, tight, &reason) == Status::Ok);
    DecisionRequest r = make_req(700u, short_task(), 120u, 24u);
    Decision d = b.decide(r);
    CHECK(d.status == Status::Refused);
    CHECK(d.admission == Admission::EvalBudget);
    CHECK(d.admission_reason == "NODATA:eval-budget-exhausted");
    Outcome o;
    o.request_id = r.request_id;
    o.admitted = false;
    CHECK(b.observe(o, &reason) == Status::Ok);
    CHECK(b.stats().refused == 1u);
    CHECK(b.stats().admitted == 0u);

    // Determinism: fresh controllers produce bit-identical decisions/stats.
    HomeostaticArchController a1, a2;
    CHECK(a1.configure(models, base_config(Mode::Homeostatic), &reason) == Status::Ok);
    CHECK(a2.configure(models, base_config(Mode::Homeostatic), &reason) == Status::Ok);
    for (uint64_t i = 0; i < 10u; ++i) {
        DecisionRequest rr = make_req(800u + i, (i % 3u == 0u) ? ambiguous_task() : short_task(),
                                      120u, 24u, 55.0, 100000u);
        Decision d1 = a1.decide(rr);
        Decision d2 = a2.decide(rr);
        CHECK(d1.decision_sha256 == d2.decision_sha256);
        Outcome o1;
        o1.request_id = rr.request_id;
        o1.admitted = (d1.admission == Admission::Admitted);
        o1.correct = (i % 2u == 0u);
        CHECK(a1.observe(o1, &reason) == Status::Ok);
        CHECK(a2.observe(o1, &reason) == Status::Ok);
    }
    CHECK(a1.stats().receipt_sha256 == a2.stats().receipt_sha256);
    CHECK(a1.stats().total_evals == a2.stats().total_evals);

    // Tamper checks.
    Decision tam = a1.decide(make_req(900u, short_task(), 120u, 24u));
    CHECK(HomeostaticArchController::verify_decision(tam));
    Decision bad = tam;
    bad.selected_model_id = "tampered-model";
    CHECK(!HomeostaticArchController::verify_decision(bad));
    Stats st = a1.stats();
    CHECK(HomeostaticArchController::verify_stats(st));
    Stats bad_st = st;
    bad_st.correct += 1u;
    CHECK(!HomeostaticArchController::verify_stats(bad_st));

    // Observe mismatch is refused without state mutation.
    const uint64_t before_requests = a1.stats().requests;
    Outcome wrong;
    wrong.request_id = 999999u;
    wrong.admitted = true;
    CHECK(a1.observe(wrong, &reason) == Status::InvalidRequest);
    CHECK(a1.stats().requests == before_requests);
    (void)a1.decide(make_req(901u, short_task(), 120u, 24u));
    Outcome mism;
    mism.request_id = 901u;
    mism.admitted = false; // decision was admitted
    CHECK(a1.observe(mism, &reason) == Status::InvalidRequest);
    CHECK(a1.stats().requests == before_requests);

    // Oracle ignores budget cap and honors hint if feasible.
    Config tight_oracle = base_config(Mode::Oracle);
    tight_oracle.max_total_evals = 1;
    HomeostaticArchController orc;
    CHECK(orc.configure(models, tight_oracle, &reason) == Status::Ok);
    DecisionRequest orr = make_req(950u, short_task(), 120u, 24u);
    orr.oracle_model_hint = 2;
    Decision od = orc.decide(orr);
    CHECK(od.status == Status::Ok);
    CHECK(od.selected_model_index == 2);
    CHECK(od.mean_depth >= 1);

    // Reset restores fresh state and identical decision digest.
    HomeostaticArchController rs;
    CHECK(rs.configure(models, base_config(Mode::StaticTier), &reason) == Status::Ok);
    DecisionRequest rr = make_req(1000u, short_task(), 120u, 24u);
    Decision d_first = rs.decide(rr);
    Outcome oo;
    oo.request_id = rr.request_id;
    oo.admitted = true;
    oo.correct = true;
    CHECK(rs.observe(oo, &reason) == Status::Ok);
    CHECK(rs.stats().requests == 1u);
    CHECK(rs.reset(&reason) == Status::Ok);
    Decision d_reset = rs.decide(rr);
    CHECK(d_first.decision_sha256 == d_reset.decision_sha256);
    CHECK(rs.stats().requests == 0u);
}

} // namespace

int main() {
    std::printf("test_homeostatic_arch_controller (SYNTHETIC unit fixtures)\n");
    test_config_and_model_validation();
    test_geometry_and_static_controls();
    test_thermal_governor_and_trip();
    test_router_fallback_and_homeostatic();
    test_budget_determinism_tamper_and_oracle();
    std::printf("total passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
