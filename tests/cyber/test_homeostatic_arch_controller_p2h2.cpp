// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module test_homeostatic_arch_controller_p2h2; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-work.
// Clean-room: authored for cyber-llama from the repository's own headers and
// the frozen P2-H2 pre-registration; no third-party code copied.
// Provenance note: author declaration observed on disk; not an independent legal attestation.
//
// Standalone C++17 unit tests + cutwires for the Phase-2 H2 robust homeostatic
// controller extensions. SYNTHETIC FIXTURES ONLY. A green test is not a live-
// model quality, throughput or production-wiring claim; this module has no
// production call path.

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

std::vector<ModelProfile> two_model_fleet(double small_q, double large_q,
                                          uint64_t small_w, uint64_t large_w,
                                          double small_tps = 120.0,
                                          double large_tps = 20.0) {
    std::vector<ModelProfile> m;
    {
        ModelProfile p;
        p.capability = cap("cheap-small", tier_router::Tier::Small, 16384u, 1024u,
                           0.02, small_tps, 4.0, 8u, true, true, small_q, 1u);
        p.arch = arch("cheap-arch", "lfm2", dynarch::ArchType::Lfm2, 16u, 1024u, 16u, 8u,
                      16384u, false, true);
        p.weights_bytes = small_w;
        p.load_ms = 40.0;
        m.push_back(p);
    }
    {
        ModelProfile p;
        p.capability = cap("pricey-large", tier_router::Tier::Large, 32768u, 4096u,
                           0.35, large_tps, 14.0, 8u, true, true, large_q, 0u);
        p.arch = arch("pricey-arch", "llama", dynarch::ArchType::Llama, 32u, 4096u, 32u, 8u,
                      32768u, false, true);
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
    c.kp = 0.5;
    c.ki = 0.08;
    c.window = 5u;
    c.warmup_windows = 0u;
    c.skill_alpha = 0.5;
    c.target_error = 0.12;
    return c;
}

P2Options h2_options() {
    P2Options p;
    p.enabled = true;
    p.latent_competence = false;
    p.competence_ucb = true;
    p.ucb_prior_strength = 0.001;
    p.ucb_beta = 0.05;
    p.ucb_size_cost = 0.30;
    p.hierarchical_skill = true;
    p.global_blend_k = 3.0;
    p.explore_error_boost = 2.0;
    p.skill_alpha_error_boost = 2.0;
    p.change_detection = false;
    p.change_error_level = 0.15;
    p.change_error_jump = 0.06;
    p.change_burst_windows = 2;
    p.change_beta_multiplier = 4.0;
    p.gain_coeff = 0.95;
    p.cost_aware = false;
    p.escalation_gate = false;
    p.pi_stable = true;
    p.scale_up_deadband = 0.05;
    p.scale_down_deadband = 0.07;
    p.scale_confirm_windows = 3;
    p.integral_leak = 0.20;
    p.antiwindup_backcalc = 0.5;
    p.thermal_aware = false;
    p.thermal_soft_temp = 70.0;
    p.thermal_deny_temp = 92.0;
    p.demand_alloc = false;
    p.budget_pacing = false;
    p.expected_requests = 0;
    // H2 robust options.
    p.safe_fallback_guard = true;
    p.guard_global_fallback = true;
    p.guard_prior_k = 2.0;
    p.guard_skill_alpha = 0.15;
    p.guard_margin = 0.30;
    p.guard_min_obs = 0;
    p.guard_relax_on_burst = true;
    p.guard_margin_relaxed = 0.04;
    p.switch_cost = 0.25;
    p.ucb_bonus_cap = 0.03;
    p.beta_competence = true;
    p.competence_decay = 0.95;
    p.competence_prior_k = 2.0;
    p.thermal_hysteresis = true;
    p.thermal_release_margin = 4.0;
    p.thermal_latch_pressure = 0.6;
    p.thermal_latch_size_penalty = 0.5;
    p.thermal_cost_weight = 1.30;
    p.scale_cooldown_windows = 2u;
    p.scale_flip_cooldown_windows = 4u;
    p.pacing_slack = 1.15;
    p.regime_detect = true;
    p.regime_error_level = 0.14;
    p.regime_error_jump = 0.07;
    p.regime_confirm_windows = 2u;
    p.regime_reset_counts = true;
    p.regime_revert_resident = false;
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

tier_router::TaskFeatures sync_task() {
    tier_router::TaskFeatures t;
    t.prompt_tokens = 4000u;
    t.structure_complexity = 0.10;
    t.multi_hop_hops = 0u;
    t.reasoning_ambiguity = 0.05;
    t.uncertainty = 0.05;
    t.verifier_signal_present = true;
    t.verifier_confidence = 0.95;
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

void observe_one(HomeostaticArchController & c, const Decision & d, bool correct,
                 uint64_t id) {
    Outcome o;
    o.request_id = id;
    o.admitted = (d.admission == Admission::Admitted);
    o.correct = correct;
    if (o.admitted) {
        o.evals_used = static_cast<uint64_t>(std::max<int64_t>(0, d.evals_planned));
        o.bytes_used = static_cast<uint64_t>(std::max<int64_t>(0, d.bytes_planned));
        o.time_ms = d.time_ms_planned;
    }
    std::string r;
    if (c.observe(o, &r) != Status::Ok) {
        std::fprintf(stderr, "observe failed: %s\n", r.c_str());
        std::exit(2);
    }
}

void test_validation() {
    std::printf("== P2-H2 config validation\n");
    const std::vector<ModelProfile> models = two_model_fleet(0.6, 0.82, 1ull << 30, 4ull << 30);
    HomeostaticArchController c;
    Config cfg = base_config(Mode::Homeostatic);
    cfg.p2 = h2_options();
    std::string reason;
    CHECK(c.configure(models, cfg, &reason) == Status::Ok);
    CHECK(c.configured());

    Config bad = cfg;
    bad.p2.guard_margin = -0.1;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.guard_margin_relaxed = -0.1;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.competence_decay = -1.0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.pacing_slack = 0.0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.thermal_latch_pressure = 1.5;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.thermal_latch_size_penalty = -1.0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.scale_cooldown_windows = 65u;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.regime_confirm_windows = 0u;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.latent_alpha_scale = 0.0;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
    bad = cfg;
    bad.p2.guard_skill_alpha = -0.1;
    CHECK(c.configure(models, bad, &reason) == Status::InvalidConfig);
}

void test_guard_global_and_switch_cost() {
    std::printf("== safe fallback guard / global fallback / switch cost / UCB cap\n");
    const std::vector<ModelProfile> models =
            two_model_fleet(0.62, 0.80, 1ull << 30, 4ull << 30);
    std::string reason;

    // Guard: huge UCB bonus favors the lower-prior cheap model; the safe
    // fallback guard must block it and choose the higher-prior fallback.
    {
        auto run = [&](bool guard) {
            HomeostaticArchController c;
            Config cfg = base_config(Mode::Homeostatic);
            cfg.p2 = h2_options();
            cfg.p2.hierarchical_skill = false;
            cfg.p2.ucb_beta = 2.0;
            cfg.p2.ucb_bonus_cap = 0.0;
            cfg.p2.guard_margin = 0.50;
            cfg.p2.safe_fallback_guard = guard;
            cfg.p2.switch_cost = 0.0;
            if (c.configure(models, cfg, &reason) != Status::Ok) {
                std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
                std::exit(2);
            }
            Decision d = c.decide(make_req(1u, short_task(), 120u, 24u));
            CHECK(d.status == Status::Ok);
            observe_one(c, d, true, 1u);
            return std::make_pair(d.selected_model_id, c.stats());
        };
        auto guarded = run(true);
        auto plain = run(false);
        CHECK_MSG(guarded.first == "pricey-large",
                  "guard selects greedy fallback over UCB-inflated challenger");
        CHECK_MSG(plain.first == "cheap-small", "without guard UCB picks cheap");
        CHECK(guarded.second.guard_overrides >= 1u);
        CHECK(guarded.second.guard_fallbacks >= 1u);
    }

    // UCB cap: with cap 0.01 the huge beta bonus cannot overtake the higher
    // prior; without cap it can.
    {
        auto run = [&](double cap) {
            HomeostaticArchController c;
            Config cfg = base_config(Mode::Homeostatic);
            cfg.p2 = h2_options();
            cfg.p2.hierarchical_skill = false;
            cfg.p2.safe_fallback_guard = false;
            cfg.p2.ucb_beta = 2.0;
            cfg.p2.ucb_bonus_cap = cap;
            if (c.configure(models, cfg, &reason) != Status::Ok) {
                std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
                std::exit(2);
            }
            return c.decide(make_req(1u, short_task(), 120u, 24u)).selected_model_id;
        };
        CHECK(run(0.01) == "pricey-large");
        CHECK(run(0.0) == "cheap-small");
    }

    // Global fallback vs local fallback after one failure of the high-prior
    // model: slow global fallback keeps it; noisy local family skill flips.
    {
        auto run = [&](bool global_fb) {
            HomeostaticArchController c;
            Config cfg = base_config(Mode::Homeostatic);
            cfg.p2 = h2_options();
            cfg.p2.hierarchical_skill = false;
            cfg.p2.competence_ucb = false;
            cfg.p2.beta_competence = false;
            cfg.p2.latent_competence = false;
            cfg.p2.guard_global_fallback = global_fb;
            cfg.p2.guard_margin = 2.0;
            cfg.p2.switch_cost = 0.0;
            if (c.configure(models, cfg, &reason) != Status::Ok) {
                std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
                std::exit(2);
            }
            Decision d1 = c.decide(make_req(1u, short_task(), 120u, 24u));
            CHECK(d1.selected_model_id == "pricey-large");
            observe_one(c, d1, false, 1u); // alpha .5 drops local skill
            Decision d2 = c.decide(make_req(2u, short_task(), 120u, 24u));
            return d2.selected_model_id;
        };
        CHECK(run(true) == "pricey-large");
        CHECK(run(false) == "cheap-small");
    }

    // Switch cost: a long prompt makes the fast cheap model preferred first
    // (resident=cheap-small); a tiny prompt makes the higher-prior large model
    // preferred next. With zero switch cost it switches; with a large switch
    // cost the resident is retained and switch_cost_blocks increments.
    {
        std::vector<ModelProfile> m = models;
        for (ModelProfile & p : m) p.load_ms = 0.0;
        auto task_prompt = [](uint32_t prompt) {
            tier_router::TaskFeatures t = short_task();
            t.prompt_tokens = prompt;
            return t;
        };
        auto run = [&](double sw_cost, bool *blocked_out) {
            HomeostaticArchController c;
            Config cfg = base_config(Mode::Homeostatic);
            cfg.p2 = h2_options();
            cfg.p2.safe_fallback_guard = false;
            cfg.p2.hierarchical_skill = false;
            cfg.p2.competence_ucb = false;
            cfg.p2.beta_competence = false;
            cfg.p2.latent_competence = false;
            cfg.p2.switch_cost = sw_cost;
            cfg.p2.cost_aware = true;
            cfg.p2.cost_time_weight = 1000.0;
            cfg.p2.cost_time_ref_ms = 100000.0;
            cfg.p2.cost_size_weight = 0.0;
            cfg.p2.cost_eval_weight = 0.0;
            cfg.switch_margin = 0.0;
            if (c.configure(m, cfg, &reason) != Status::Ok) {
                std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
                std::exit(2);
            }
            Decision d1 = c.decide(make_req(1u, task_prompt(2000u), 2048u, 1u));
            CHECK(d1.selected_model_id == "cheap-small");
            observe_one(c, d1, false, 1u);
            Decision d2 = c.decide(make_req(2u, task_prompt(1u), 32u, 1u));
            observe_one(c, d2, true, 2u);
            *blocked_out = (c.stats().switch_cost_blocks > 0u);
            return d2.selected_model_id;
        };
        bool blocked0 = false, blocked5 = false;
        const std::string no_cost = run(0.0, &blocked0);
        const std::string with_cost = run(5.0, &blocked5);
        CHECK_MSG(no_cost == "pricey-large", "zero switch cost switches to better model");
        CHECK_MSG(with_cost == "cheap-small", "large switch cost keeps resident");
        CHECK(blocked5);
    }
}

void test_beta_competence_and_regime() {
    std::printf("== beta competence / regime detection / guard relax\n");
    const std::vector<ModelProfile> models =
            two_model_fleet(0.70, 0.78, 1ull << 30, 4ull << 30);
    std::string reason;

    // Beta posterior: with a strong prior the large model survives two
    // failures (0.561 > 0.55) and flips to small after the third (0.497).
    {
        std::vector<ModelProfile> bm =
                two_model_fleet(0.55, 0.78, 1ull << 30, 4ull << 30);
        HomeostaticArchController c;
        Config cfg = base_config(Mode::Homeostatic);
        cfg.p2 = h2_options();
        cfg.p2.safe_fallback_guard = false;
        cfg.p2.hierarchical_skill = false;
        cfg.p2.competence_ucb = false;
        cfg.p2.beta_competence = true;
        cfg.p2.latent_competence = false;
        cfg.p2.competence_prior_k = 5.0;
        cfg.p2.competence_decay = 0.95;
        cfg.p2.switch_cost = 0.0;
        if (c.configure(bm, cfg, &reason) != Status::Ok) {
            std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
            std::exit(2);
        }
        Decision d = c.decide(make_req(1u, short_task(), 120u, 24u));
        CHECK(d.selected_model_id == "pricey-large");
        for (uint64_t i = 1u; i <= 3u; ++i) {
            observe_one(c, d, false, i);
            if (i < 3u) {
                d = c.decide(make_req(i + 1u, short_task(), 120u, 24u));
                CHECK(d.selected_model_id == "pricey-large");
            }
        }
        Decision dnext = c.decide(make_req(10u, short_task(), 120u, 24u));
        CHECK(dnext.selected_model_id == "cheap-small");
    }

    // Regime detection resets visit counts on sustained high error and counts
    // regime events; disabled => zero events.
    {
        auto run = [&](bool regime) {
            HomeostaticArchController c;
            Config cfg = base_config(Mode::Homeostatic);
            cfg.p2 = h2_options();
            cfg.p2.safe_fallback_guard = false;
            cfg.p2.hierarchical_skill = false;
            cfg.p2.competence_ucb = false;
            cfg.p2.beta_competence = false;
            cfg.p2.latent_competence = false;
            cfg.p2.regime_detect = regime;
            cfg.p2.regime_confirm_windows = 2u;
            cfg.p2.regime_error_level = 0.10;
            cfg.p2.regime_error_jump = 0.02;
            cfg.window = 5u;
            cfg.warmup_windows = 0u;
            if (c.configure(models, cfg, &reason) != Status::Ok) {
                std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
                std::exit(2);
            }
            uint64_t id = 1u;
            for (int w = 0; w < 4; ++w) {
                for (int k = 0; k < 5; ++k) {
                    Decision d = c.decide(make_req(id, short_task(), 120u, 24u));
                    observe_one(c, d, false, id);
                    ++id;
                }
            }
            CHECK(HomeostaticArchController::verify_stats(c.stats()));
            return c.stats().regime_events;
        };
        CHECK(run(true) >= 1u);
        CHECK(run(false) == 0u);
    }
}

void test_thermal_hysteresis_and_scale_cooldown() {
    std::printf("== thermal hysteresis latch / scale cooldown\n");
    const std::vector<ModelProfile> models =
            two_model_fleet(0.60, 0.82, 1ull << 30, 4ull << 30);
    std::string reason;

    // Thermal latch holds guard after hot requests and releases only after
    // cooling below soft - release_margin.
    {
        HomeostaticArchController c;
        Config cfg = base_config(Mode::Homeostatic);
        cfg.p2 = h2_options();
        cfg.p2.thermal_aware = true;
        cfg.p2.thermal_soft_temp = 70.0;
        cfg.p2.thermal_deny_temp = 92.0;
        cfg.p2.thermal_latch_pressure = 0.6;
        cfg.p2.thermal_release_margin = 4.0;
        cfg.thermal.thresholds.cpu_temp = {95.0, 94.0, 97.0, 96.0, 99.0, 98.0};
        cfg.thermal.thresholds.gpu_temp = {95.0, 94.0, 97.0, 96.0, 99.0, 98.0};
        if (c.configure(models, cfg, &reason) != Status::Ok) {
            std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
            std::exit(2);
        }
        Decision dhot = c.decide(make_req(1u, short_task(), 120u, 24u, 72.0));
        observe_one(c, dhot, true, 1u);
        CHECK(c.stats().thermal_guard_holds == 1u);
        Decision dwarm = c.decide(make_req(2u, short_task(), 120u, 24u, 67.0));
        observe_one(c, dwarm, true, 2u);
        CHECK_MSG(c.stats().thermal_guard_holds == 2u,
                  "latch holds until soft - release margin");
        Decision dcool = c.decide(make_req(3u, short_task(), 120u, 24u, 65.0));
        observe_one(c, dcool, true, 3u);
        CHECK(c.stats().thermal_guard_holds == 2u);
        // Hot request with strong thermal cost selects the cooler/smaller model.
        Decision dsel = c.decide(make_req(4u, short_task(), 120u, 24u, 88.0));
        CHECK(dsel.status == Status::Ok);
        observe_one(c, dsel, true, 4u);

        // Cutwire: disabling hysteresis removes the latch telemetry.
        HomeostaticArchController c2;
        cfg.p2.thermal_hysteresis = false;
        cfg.p2.thermal_latch_size_penalty = 0.0;
        if (c2.configure(models, cfg, &reason) != Status::Ok) {
            std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
            std::exit(2);
        }
        Decision d2 = c2.decide(make_req(1u, short_task(), 120u, 24u, 72.0));
        observe_one(c2, d2, true, 1u);
        CHECK(c2.stats().thermal_guard_holds == 0u);
    }

    // Scale cooldown: alternating wrong/correct windows with cooldown windows
    // produces fewer sign flips and counts cooldown holds.
    {
        auto run = [&](uint32_t cool, uint32_t flip_cool) {
            HomeostaticArchController c;
            Config cfg = base_config(Mode::Homeostatic);
            cfg.p2 = h2_options();
            cfg.p2.thermal_aware = false;
            cfg.p2.safe_fallback_guard = false;
            cfg.p2.regime_detect = false;
            cfg.window = 5u;
            cfg.warmup_windows = 0u;
            cfg.kp = 0.8;
            cfg.ki = 0.25;
            cfg.slew_max = 0.10;
            cfg.p2.scale_confirm_windows = 1u;
            cfg.p2.scale_up_deadband = 0.01;
            cfg.p2.scale_down_deadband = 0.01;
            cfg.p2.scale_cooldown_windows = cool;
            cfg.p2.scale_flip_cooldown_windows = flip_cool;
            if (c.configure(models, cfg, &reason) != Status::Ok) {
                std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
                std::exit(2);
            }
            uint64_t id = 1u;
            for (int w = 0; w < 12; ++w) {
                for (int k = 0; k < 5; ++k) {
                    Decision d = c.decide(make_req(id, short_task(), 120u, 24u));
                    observe_one(c, d, (w % 2) == 1, id);
                    ++id;
                }
            }
            return c.stats();
        };
        Stats s0 = run(0u, 0u);
        Stats s2 = run(2u, 4u);
        CHECK(HomeostaticArchController::verify_stats(s0));
        CHECK(HomeostaticArchController::verify_stats(s2));
        CHECK(s2.eval_scale_sign_flips <= s0.eval_scale_sign_flips);
        CHECK(s2.eval_scale_cooldown_holds > 0u);
    }
}

void test_pacing_slack_and_determinism_tamper() {
    std::printf("== pacing slack / determinism / tamper / reset\n");
    const std::vector<ModelProfile> models =
            two_model_fleet(0.62, 0.80, 1ull << 30, 4ull << 30);
    std::string reason;

    // Pacing slack relaxes the per-request cap in a tight budget.
    {
        auto run = [&](double slack, bool pacing) {
            HomeostaticArchController c;
            Config cfg = base_config(Mode::Homeostatic);
            cfg.p2 = h2_options();
            cfg.p2.thermal_aware = false;
            cfg.p2.safe_fallback_guard = false;
            cfg.p2.regime_detect = false;
            cfg.p2.budget_pacing = pacing;
            cfg.p2.expected_requests = 10u;
            cfg.p2.pacing_slack = slack;
            cfg.window = 20u;
            cfg.warmup_windows = 1u;
            cfg.max_total_evals = 80;
            cfg.max_total_bytes = 80ull * 4096ull;
            if (c.configure(models, cfg, &reason) != Status::Ok) {
                std::fprintf(stderr, "configure failed: %s\n", reason.c_str());
                std::exit(2);
            }
            for (uint64_t i = 0; i < 10u; ++i) {
                Decision d = c.decide(make_req(i + 1u, short_task(), 120u, 24u));
                observe_one(c, d, true, i + 1u);
            }
            return std::make_tuple(c.stats().refused, c.stats().total_evals,
                                   c.stats().admitted);
        };
        auto tight = run(1.0, true);
        auto loose = run(1.5, true);
        auto unpaced = run(1.0, false);
        CHECK(std::get<1>(tight) <= 80u);
        CHECK(std::get<1>(loose) >= std::get<1>(tight));
        CHECK(std::get<2>(tight) >= std::get<2>(unpaced));
    }

    // Determinism, tamper detection on every new robust Stats field, and reset.
    {
        Config cfg = base_config(Mode::Homeostatic);
        cfg.p2 = h2_options();
        cfg.p2.expected_requests = 30u;
        cfg.p2.thermal_aware = true;
        cfg.p2.budget_pacing = true;
        cfg.max_total_evals = 5000;
        cfg.max_total_bytes = 5000ull * 4096ull;
        HomeostaticArchController a, b;
        CHECK(a.configure(models, cfg, &reason) == Status::Ok);
        CHECK(b.configure(models, cfg, &reason) == Status::Ok);
        for (uint64_t i = 0; i < 30u; ++i) {
            DecisionRequest r = make_req(i + 1u, (i % 3u == 0u) ? sync_task() : short_task(),
                                         200u + (i % 3u) * 500u, 32u,
                                         (i % 5u == 0u) ? 86.0 : 55.0);
            Decision da = a.decide(r);
            Decision db = b.decide(r);
            CHECK(da.decision_sha256 == db.decision_sha256);
            CHECK(HomeostaticArchController::verify_decision(da));
            observe_one(a, da, (i % 3u != 0u), i + 1u);
            observe_one(b, db, (i % 3u != 0u), i + 1u);
        }
        CHECK(a.stats().receipt_sha256 == b.stats().receipt_sha256);
        CHECK(HomeostaticArchController::verify_stats(a.stats()));
        Stats st = a.stats();
        CHECK(st.guard_fallbacks > 0u || st.guard_overrides > 0u);
        CHECK(st.thermal_guard_holds != 0u);
        Stats bad = st;
        bad.guard_fallbacks += 1u;
        CHECK(!HomeostaticArchController::verify_stats(bad));
        bad = st;
        bad.guard_overrides += 1u;
        CHECK(!HomeostaticArchController::verify_stats(bad));
        bad = st;
        bad.switch_cost_blocks += 1u;
        CHECK(!HomeostaticArchController::verify_stats(bad));
        bad = st;
        bad.regime_events += 1u;
        CHECK(!HomeostaticArchController::verify_stats(bad));
        bad = st;
        bad.thermal_guard_holds += 1u;
        CHECK(!HomeostaticArchController::verify_stats(bad));
        bad = st;
        bad.eval_scale_cooldown_holds += 1u;
        CHECK(!HomeostaticArchController::verify_stats(bad));

        HomeostaticArchController fresh;
        CHECK(fresh.configure(models, cfg, &reason) == Status::Ok);
        CHECK(a.reset(&reason) == Status::Ok);
        CHECK(a.stats().requests == 0u);
        DecisionRequest r0 = make_req(1u, short_task(), 120u, 24u);
        Decision da0 = a.decide(r0);
        Decision df0 = fresh.decide(r0);
        CHECK(da0.decision_sha256 == df0.decision_sha256);
    }
}

} // namespace

int main() {
    std::printf("test_homeostatic_arch_controller_p2h2 (SYNTHETIC P2-H2 fixtures)\n");
    test_validation();
    test_guard_global_and_switch_cost();
    test_beta_competence_and_regime();
    test_thermal_hysteresis_and_scale_cooldown();
    test_pacing_slack_and_determinism_tamper();
    std::printf("total passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
