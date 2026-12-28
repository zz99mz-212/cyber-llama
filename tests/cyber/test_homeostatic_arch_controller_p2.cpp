// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module test_homeostatic_arch_controller_p2; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-work.
// Clean-room: authored for cyber-llama from the repository's own headers and
// the P2-H1 pre-registration; no third-party code copied.
// Provenance note: author declaration observed on disk; not an independent legal attestation.
//
// Standalone C++17 unit tests + cutwires for the Phase-2 homeostatic controller
// extensions. SYNTHETIC FIXTURES ONLY. A green test is not a live-model quality,
// throughput or production-wiring claim; this module has no production call path.

#include "cyber_llama/homeostatic_arch_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama;
using namespace cyber_llama::homeo;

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
        p.capability = cap("small", tier_router::Tier::Small, 4096u,
                           640u * 1024u * 1024u, 0.02, 120.0, 4.0, 4u, true, false,
                           0.52, 1u);
        p.arch = arch("small-arch", "lfm2", dynarch::ArchType::Lfm2, 16u, 1024u, 16u, 8u,
                      4096u, true, true);
        p.weights_bytes = 640ull * 1024ull * 1024ull;
        p.load_ms = 80.0;
        m.push_back(p);
    }
    {
        ModelProfile p;
        p.capability = cap("mid", tier_router::Tier::Medium, 16384u,
                           2560u * 1024u * 1024u, 0.10, 55.0, 8.0, 6u, true, true,
                           0.70, 0u);
        p.arch = arch("mid-arch", "qwen2", dynarch::ArchType::Qwen2, 24u, 2048u, 16u, 8u,
                      16384u, false, true);
        p.weights_bytes = 2560ull * 1024ull * 1024ull;
        p.load_ms = 220.0;
        m.push_back(p);
    }
    {
        ModelProfile p;
        p.capability = cap("large", tier_router::Tier::Large, 32768u,
                           8704u * 1024u * 1024u, 0.35, 22.0, 14.0, 8u, true, true,
                           0.86, 2u);
        p.arch = arch("large-arch", "llama", dynarch::ArchType::Llama, 40u, 4096u, 32u, 8u,
                      32768u, false, true);
        p.weights_bytes = 8704ull * 1024ull * 1024ull;
        p.load_ms = 520.0;
        m.push_back(p);
    }
    return m;
}

std::vector<ModelProfile> two_model_fleet(double small_q, double large_q,
                                          uint64_t small_w, uint64_t large_w) {
    std::vector<ModelProfile> m;
    {
        ModelProfile p;
        p.capability = cap("cheap-small", tier_router::Tier::Small, 8192u, 1024u,
                           0.02, 120.0, 4.0, 8u, true, true, small_q, 1u);
        p.arch = arch("cheap-arch", "lfm2", dynarch::ArchType::Lfm2, 16u, 1024u, 16u, 8u,
                      8192u, false, true);
        p.weights_bytes = small_w;
        p.load_ms = 40.0;
        m.push_back(p);
    }
    {
        ModelProfile p;
        p.capability = cap("pricey-large", tier_router::Tier::Large, 8192u, 4096u,
                           0.35, 20.0, 14.0, 8u, true, true, large_q, 0u);
        p.arch = arch("pricey-arch", "llama", dynarch::ArchType::Llama, 32u, 4096u, 32u, 8u,
                      8192u, false, true);
        p.weights_bytes = large_w;
        p.load_ms = 400.0;
        m.push_back(p);
    }
    return m;
}

Config base_config(Mode mode) {
    Config c;
    c.mode = mode;
    c.max_total_evals = 200000;
    c.max_total_bytes = 200000ull * 4096ull;
    c.max_total_time_ms = 100000000ull;
    return c;
}

P2Options p2_options() {
    P2Options p;
    p.enabled = true;
    p.latent_competence = true;
    p.competence_ucb = true;
    p.ucb_beta = 0.05;
    p.hierarchical_skill = true;
    p.global_blend_k = 3.0;
    p.cost_aware = true;
    p.cost_eval_weight = 0.005;
    p.cost_time_weight = 0.020;
    p.cost_size_weight = 0.010;
    p.cost_eval_ref = 20.0;
    p.cost_time_ref_ms = 10000.0;
    p.escalation_gate = true;
    p.escalation_min_gain = 0.05;
    p.escalation_cost_weight = 0.002;
    p.pi_stable = true;
    p.thermal_aware = true;
    p.thermal_soft_temp = 68.0;
    p.thermal_deny_temp = 90.0;
    p.thermal_cost_weight = 0.8;
    p.thermal_scale_guard = true;
    p.demand_alloc = true;
    p.demand_alloc_baseline = 0.30;
    p.budget_pacing = true;
    p.expected_requests = 10;
    return p;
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

std::vector<adaptive_loop_policy::TokenFeatures> rows_for(uint32_t prompt) {
    std::vector<adaptive_loop_policy::TokenFeatures> rows;
    for (int i = 0; i < 4; ++i) {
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

plan::MemorySnapshot memory() {
    plan::MemorySnapshot m;
    m.known = true;
    m.vram_free_bytes = 12ull * 1024ull * 1024ull * 1024ull;
    m.vram_total_bytes = m.vram_free_bytes;
    return m;
}

DecisionRequest make_req(uint64_t id, const tier_router::TaskFeatures & task,
                         uint32_t ctx, uint32_t out_tok, double temp = 55.0) {
    DecisionRequest req;
    req.request_id = id;
    req.family = 0u;
    req.local_hour = 12u;
    req.task = task;
    req.context_tokens = ctx;
    req.output_tokens = out_tok;
    req.rows = rows_for(ctx);
    req.reading = reading(temp, 100000u + id * 2000u);
    req.memory = memory();
    return req;
}

void test_p2_validation() {
    std::printf("== P2 config validation\n");
    const std::vector<ModelProfile> models = fleet();
    std::string reason;
    HomeostaticArchController c;
    Config cfg = base_config(Mode::Homeostatic);
    cfg.p2 = p2_options();
    CHECK(c.configure(models, cfg, &reason) == Status::Ok);
    CHECK(c.configured());

    Config bad = cfg;
    bad.p2.cost_eval_ref = 0.0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    CHECK(reason.find("RED:invalid-config:p2") != std::string::npos);
    bad = cfg;
    bad.p2.thermal_deny_temp = bad.p2.thermal_soft_temp;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.budget_pacing = true;
    bad.p2.expected_requests = 0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.scale_confirm_windows = 0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.ucb_beta = -0.1;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.change_detection = true;
    bad.p2.change_burst_windows = 0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);

    // Default (p2 off) still configures and works exactly as legacy.
    Config legacy = base_config(Mode::Homeostatic);
    CHECK(c.configure(models, legacy, &reason) == Status::Ok);
    CHECK(!c.config().p2.enabled);
}

void test_no_adapt_distinct_and_frozen() {
    std::printf("== true no-adapt control distinct / frozen\n");
    const std::vector<ModelProfile> models = fleet();
    std::string reason;
    HomeostaticArchController tier;
    Config ct = base_config(Mode::StaticTier);
    CHECK(tier.configure(models, ct, &reason) == Status::Ok);
    Decision dt = tier.decide(make_req(1u, ambiguous_task(), 500u, 64u));

    HomeostaticArchController noad;
    Config cn = base_config(Mode::NoAdaptation);
    CHECK(noad.configure(models, cn, &reason) == Status::Ok);
    Decision dn = noad.decide(make_req(1u, ambiguous_task(), 500u, 64u));
    CHECK(dt.status == Status::Ok);
    CHECK(dn.status == Status::Ok);
    // StaticTier uses static_rank 0 (mid); frozen Difficulty fallback uses
    // highest prior quality (large). Must be distinct even with no thermal bind.
    CHECK(dt.selected_model_id == "mid");
    CHECK(dn.selected_model_id == "large");
    Outcome o;
    o.request_id = 1u;
    o.admitted = true;
    o.correct = false;
    CHECK(noad.observe(o, &reason) == Status::Ok);
    CHECK(noad.stats().calibration_fits == 0u);
    // Repeated identical family/task after a failure must not learn (no adapt).
    Decision dn2 = noad.decide(make_req(2u, ambiguous_task(), 500u, 64u));
    CHECK(dn2.selected_model_id == dn.selected_model_id);
    // NoAdaptation ignores throttle band (85C) but trips at >=95C.
    Decision hot = noad.decide(make_req(3u, short_task(), 120u, 24u, 85.0));
    CHECK(hot.status == Status::Ok);
    CHECK(!hot.thermal_throttled);
    CHECK(hot.thermal_admitted);
    Outcome oh;
    oh.request_id = 3u;
    oh.admitted = true;
    CHECK(noad.observe(oh, &reason) == Status::Ok);
    Decision trip = noad.decide(make_req(4u, short_task(), 120u, 24u, 95.0));
    CHECK(trip.status == Status::Refused);
    CHECK(trip.admission == Admission::ThermalTrip);
}

void test_stable_pi_and_thermal_guard() {
    std::printf("== stable PI anti-windup / hysteresis / thermal guard\n");
    const std::vector<ModelProfile> models = fleet();
    std::string reason;

    auto drive = [&](bool stable, bool thermal_guard, double temp,
                     std::vector<int> pattern) {
        HomeostaticArchController c;
        Config cfg = base_config(Mode::Homeostatic);
        cfg.p2 = p2_options();
        cfg.p2.pi_stable = stable;
        cfg.p2.thermal_aware = false;
        cfg.p2.thermal_scale_guard = false;
        cfg.p2.demand_alloc = false;
        cfg.p2.cost_aware = false;
        cfg.p2.escalation_gate = false;
        cfg.p2.latent_competence = false;
        cfg.p2.competence_ucb = false;
        cfg.p2.hierarchical_skill = false;
        cfg.p2.budget_pacing = false;
        cfg.p2.budget_pacing = false;
        cfg.p2.thermal_aware = thermal_guard;
        cfg.p2.thermal_scale_guard = thermal_guard;
        cfg.p2.thermal_soft_temp = 70.0;
        cfg.p2.thermal_deny_temp = 92.0;
        cfg.p2.thermal_cost_weight = 0.0;
        cfg.window = 5u;
        cfg.warmup_windows = 0u;
        cfg.target_error = 0.10;
        cfg.kp = 0.8;
        cfg.ki = 0.25;
        cfg.slew_max = 0.10;
        cfg.deadband = 0.02;
        cfg.eval_scale_min = 0.6;
        cfg.eval_scale_max = 1.6;
        std::string r;
        if (c.configure(models, cfg, &r) != Status::Ok) {
            std::fprintf(stderr, "configure failed: %s\n", r.c_str());
            std::exit(2);
        }
        uint64_t id = 1u;
        int wi = 0;
        for (int rep : pattern) {
            const int n = static_cast<int>(cfg.window);
            for (int k = 0; k < n; ++k) {
                Decision d = c.decide(make_req(id, short_task(), 120u, 24u, temp));
                if (d.status != Status::Ok) {
                    std::fprintf(stderr, "unexpected refusal at id=%llu\n",
                                 static_cast<unsigned long long>(id));
                    std::exit(2);
                }
                Outcome o;
                o.request_id = id;
                o.admitted = true;
                o.correct = (rep > 0);
                if (c.observe(o, &r) != Status::Ok) {
                    std::fprintf(stderr, "observe failed: %s\n", r.c_str());
                    std::exit(2);
                }
                ++id;
            }
            ++wi;
        }
        return c;
    };

    // Alternating wrong/correct windows: legacy PI chatters; stable PI holds
    // and requires confirmation + hysteresis deadband.
    std::vector<int> alt;
    for (int i = 0; i < 16; ++i) alt.push_back((i % 2 == 0) ? 0 : 1);
    HomeostaticArchController leg = drive(false, false, 55.0, alt);
    HomeostaticArchController stb = drive(true, false, 55.0, alt);
    CHECK(HomeostaticArchController::verify_stats(leg.stats()));
    CHECK(HomeostaticArchController::verify_stats(stb.stats()));
    CHECK(stb.stats().eval_scale_sign_flips <= leg.stats().eval_scale_sign_flips);
    CHECK(stb.stats().eval_scale_updates_up + stb.stats().eval_scale_updates_down <=
          leg.stats().window_updates);
    CHECK(stb.stats().eval_scale_confirm_holds + stb.stats().eval_scale_band_holds > 0u);
    CHECK(stb.stats().windows == leg.stats().windows);

    // Two consecutive wrong windows are required before the first increase.
    std::vector<int> allwrong(4, 0);
    HomeostaticArchController one = drive(true, false, 55.0, allwrong);
    // With confirm_windows=2, first window holds; after second it can move.
    CHECK(one.stats().eval_scale_updates_up >= 1u);
    CHECK(one.stats().eval_scale_confirm_holds >= 1u);

    // Thermal scale guard blocks upward updates near deny temperature.
    std::vector<int> wrong_series(8, 0);
    HomeostaticArchController hot = drive(true, true, 88.0, wrong_series);
    HomeostaticArchController cool = drive(true, false, 55.0, wrong_series);
    CHECK(hot.stats().eval_scale_thermal_holds >= 1u);
    CHECK(hot.stats().eval_scale <= cool.stats().eval_scale + 1e-12);
    CHECK(hot.stats().eval_scale <= 1.0 + 1e-12);
}

void test_cost_escalation_thermal_objective() {
    std::printf("== cost-aware objective / escalation gate / thermal penalty\n");
    const std::vector<ModelProfile> models =
            two_model_fleet(0.55, 0.58, 512ull * 1024ull * 1024ull,
                            4096ull * 1024ull * 1024ull);
    std::string reason;

    auto decide_with = [&](bool cost_aware, double cost_size, double esc_min,
                           bool esc, bool thermal_aware, double thermal_cost,
                           double temp) {
        HomeostaticArchController c;
        Config cfg = base_config(Mode::Homeostatic);
        cfg.p2 = p2_options();
        cfg.p2.cost_aware = cost_aware;
        cfg.p2.cost_eval_weight = 0.0;
        cfg.p2.cost_time_weight = 0.0;
        cfg.p2.cost_size_weight = cost_size;
        cfg.p2.escalation_gate = esc;
        cfg.p2.escalation_min_gain = esc_min;
        cfg.p2.escalation_cost_weight = 0.01;
        cfg.p2.thermal_aware = thermal_aware;
        cfg.p2.thermal_scale_guard = false;
        cfg.p2.thermal_soft_temp = 70.0;
        cfg.p2.thermal_deny_temp = 92.0;
        cfg.p2.thermal_cost_weight = thermal_cost;
        cfg.p2.demand_alloc = false;
        cfg.p2.budget_pacing = false;
        cfg.p2.latent_competence = false;
        cfg.p2.competence_ucb = false;
        cfg.p2.hierarchical_skill = false;
        cfg.switch_margin = 0.0;
        cfg.thermal.thresholds.cpu_temp = {95.0, 94.0, 97.0, 96.0, 99.0, 98.0};
        cfg.thermal.thresholds.gpu_temp = {95.0, 94.0, 97.0, 96.0, 99.0, 98.0};
        if (c.configure(models, cfg, &reason) != Status::Ok) {
            std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
            std::exit(2);
        }
        return c.decide(make_req(1u, ambiguous_task(), 500u, 64u, temp));
    };

    const Decision plain = decide_with(false, 0.0, 0.0, false, false, 0.0, 55.0);
    CHECK(plain.status == Status::Ok);
    CHECK(plain.selected_model_id == "pricey-large");

    // Strong size cost makes the cheaper model win on a low-gain task.
    const Decision costed = decide_with(true, 2.0, 0.0, false, false, 0.0, 55.0);
    CHECK(costed.status == Status::Ok);
    CHECK(costed.selected_model_id == "cheap-small");

    // Escalation gate blocks a larger model when its predicted gain is below
    // the declared margin + proportional size cost.
    const Decision gated = decide_with(false, 0.0, 2.0, true, false, 0.0, 55.0);
    CHECK(gated.status == Status::Ok);
    CHECK(gated.selected_model_id == "cheap-small");

    // Hot near-deny condition with a thermal penalty picks the cooler/smaller
    // model; the same request at cool temperature picks the larger model.
    const Decision hot = decide_with(false, 0.0, 0.0, false, true, 5.0, 88.0);
    CHECK(hot.status == Status::Ok);
    CHECK(hot.selected_model_id == "cheap-small");
    const Decision cool = decide_with(false, 0.0, 0.0, false, true, 5.0, 55.0);
    CHECK(cool.selected_model_id == "pricey-large");
}

void test_demand_and_pacing() {
    std::printf("== demand compute allocation / budget pacing\n");
    const std::vector<ModelProfile> models = fleet();
    std::string reason;

    // Same model / context, but hard mid-confidence task gets no fewer planned
    // evaluations than a high-confidence easy task under demand allocation.
    {
        HomeostaticArchController c;
        Config cfg = base_config(Mode::Homeostatic);
        cfg.p2 = p2_options();
        cfg.p2.cost_aware = false;
        cfg.p2.escalation_gate = false;
        cfg.p2.thermal_aware = false;
        cfg.p2.budget_pacing = false;
        cfg.p2.demand_alloc = true;
        cfg.p2.demand_alloc_strength = 0.8;
        cfg.p2.demand_alloc_baseline = 0.30;
        cfg.p2.demand_alloc_min = 0.5;
        cfg.p2.demand_alloc_max = 1.6;
        cfg.p2.latent_competence = false;
        cfg.p2.competence_ucb = false;
        cfg.p2.hierarchical_skill = false;
        cfg.loop = adaptive_loop_policy::default_config();
        CHECK(c.configure(models, cfg, &reason) == Status::Ok);
        Decision easy = c.decide(make_req(1u, short_task(), 120u, 24u));
        Outcome oe;
        oe.request_id = 1u;
        oe.admitted = true;
        oe.correct = true;
        CHECK(c.observe(oe, &reason) == Status::Ok);
        Decision hard = c.decide(make_req(2u, ambiguous_task(), 120u, 24u));
        CHECK(easy.status == Status::Ok);
        CHECK(hard.status == Status::Ok);
        CHECK(hard.evals_planned >= easy.evals_planned);
        CHECK(hard.evals_planned != easy.evals_planned ||
              hard.mean_depth_exact != easy.mean_depth_exact ||
              hard.raw_predicted_success != easy.raw_predicted_success);
    }

    // Tight global budget over 10 requests: pacing spreads evals and avoids
    // refusal; unpaced controller with same cap exhausts budget.
    auto run_scarce = [&](bool pacing) {
        HomeostaticArchController c;
        Config cfg = base_config(Mode::Homeostatic);
        cfg.p2 = p2_options();
        cfg.p2.cost_aware = false;
        cfg.p2.escalation_gate = false;
        cfg.p2.thermal_aware = false;
        cfg.p2.demand_alloc = true;
        cfg.p2.budget_pacing = pacing;
        cfg.p2.expected_requests = 10;
        cfg.p2.latent_competence = false;
        cfg.p2.competence_ucb = false;
        cfg.p2.hierarchical_skill = false;
        cfg.window = 20u;
        cfg.warmup_windows = 1u;
        cfg.max_total_evals = 60;
        cfg.max_total_bytes = 60ull * 4096ull;
        cfg.max_total_time_ms = 100000000ull;
        if (c.configure(models, cfg, &reason) != Status::Ok) {
            std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
            std::exit(2);
        }
        for (uint64_t i = 0; i < 10u; ++i) {
            DecisionRequest r = make_req(i + 1u, short_task(), 120u, 24u);
            Decision d = c.decide(r);
            Outcome o;
            o.request_id = i + 1u;
            o.admitted = (d.admission == Admission::Admitted);
            o.correct = false;
            if (o.admitted) {
                o.evals_used = static_cast<uint64_t>(std::max<int64_t>(0, d.evals_planned));
                o.bytes_used = static_cast<uint64_t>(std::max<int64_t>(0, d.bytes_planned));
                o.time_ms = d.time_ms_planned;
            }
            std::string rr;
            if (c.observe(o, &rr) != Status::Ok) {
                return std::make_tuple<uint64_t, uint64_t, uint64_t>(999u, 999u, 0u);
            }
        }
        return std::make_tuple(c.stats().refused, c.stats().total_evals,
                               c.stats().admitted);
    };
    const auto paced = run_scarce(true);
    const auto unpaced = run_scarce(false);
    CHECK(std::get<0>(paced) == 0u);
    CHECK(std::get<1>(paced) <= 60u);
    CHECK(std::get<0>(paced) <= std::get<0>(unpaced));
    CHECK(std::get<2>(paced) > std::get<2>(unpaced));
}

void test_determinism_tamper_reset() {
    std::printf("== determinism / tamper / reset with P2 telemetry\n");
    const std::vector<ModelProfile> models = fleet();
    std::string reason;
    Config cfg = base_config(Mode::Homeostatic);
    cfg.p2 = p2_options();
    cfg.p2.expected_requests = 30;
    cfg.max_total_evals = 5000;
    cfg.max_total_bytes = 5000ull * 4096ull;
    HomeostaticArchController a, b;
    CHECK(a.configure(models, cfg, &reason) == Status::Ok);
    CHECK(b.configure(models, cfg, &reason) == Status::Ok);
    for (uint64_t i = 0; i < 30u; ++i) {
        DecisionRequest r = make_req(i + 1u,
                                     (i % 4u == 0u) ? ambiguous_task() : short_task(),
                                     200u + (i % 3u) * 700u, 32u,
                                     (i % 5u == 0u) ? 86.0 : 55.0);
        Decision da = a.decide(r);
        Decision db = b.decide(r);
        CHECK(da.decision_sha256 == db.decision_sha256);
        CHECK(HomeostaticArchController::verify_decision(da));
        Outcome o;
        o.request_id = i + 1u;
        o.admitted = (da.admission == Admission::Admitted);
        o.correct = (i % 3u != 0u);
        if (o.admitted) {
            o.evals_used = static_cast<uint64_t>(std::max<int64_t>(0, da.evals_planned));
            o.bytes_used = static_cast<uint64_t>(std::max<int64_t>(0, da.bytes_planned));
            o.time_ms = da.time_ms_planned;
        }
        CHECK(a.observe(o, &reason) == Status::Ok);
        CHECK(b.observe(o, &reason) == Status::Ok);
    }
    CHECK(a.stats().receipt_sha256 == b.stats().receipt_sha256);
    CHECK(HomeostaticArchController::verify_stats(a.stats()));

    // Cutwire: mutate decision and every new stats field class -> reject.
    Decision tam = a.decide(make_req(1001u, short_task(), 120u, 24u));
    CHECK(HomeostaticArchController::verify_decision(tam));
    Decision badd = tam;
    badd.selected_model_id = "tampered";
    CHECK(!HomeostaticArchController::verify_decision(badd));
    Stats st = a.stats();
    CHECK(HomeostaticArchController::verify_stats(st));
    Stats bads = st;
    bads.eval_scale_sign_flips += 1u;
    CHECK(!HomeostaticArchController::verify_stats(bads));
    bads = st;
    bads.last_scale_direction = 1 - st.last_scale_direction;
    CHECK(!HomeostaticArchController::verify_stats(bads));
    bads = st;
    bads.eval_scale_thermal_holds += 1u;
    CHECK(!HomeostaticArchController::verify_stats(bads));

    // Reset clears P2 window/scale/burst/rows state so decision digests match
    // a freshly configured controller exactly.
    HomeostaticArchController fresh;
    CHECK(fresh.configure(models, cfg, &reason) == Status::Ok);
    a.reset(&reason);
    CHECK(a.stats().requests == 0u);
    CHECK(a.stats().eval_scale_sign_flips == 0u);
    CHECK(a.stats().eval_scale_thermal_holds == 0u);
    DecisionRequest r0 = make_req(1u, short_task(), 120u, 24u);
    Decision da0 = a.decide(r0);
    Decision df0 = fresh.decide(r0);
    CHECK(da0.decision_sha256 == df0.decision_sha256);
}

} // namespace

int main() {
    std::printf("test_homeostatic_arch_controller_p2 (SYNTHETIC P2 fixtures)\n");
    test_p2_validation();
    test_no_adapt_distinct_and_frozen();
    test_stable_pi_and_thermal_guard();
    test_cost_escalation_thermal_objective();
    test_demand_and_pacing();
    test_determinism_tamper_reset();
    std::printf("total passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
