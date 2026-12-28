// Standalone C++17 unit tests for cyber_llama::kv_recompute (R191).
// Synthetic-only fixtures and deterministic checks. Zero external frameworks.

#include "cyber_llama/kv_recompute.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::kv_recompute;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = std::string()) {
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

bool is_hex64(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

CompressedKvEntry entry(uint32_t pos,
                        float error,
                        float salience = 0.1f,
                        float attention = 1.0f,
                        float drift = 0.0f,
                        uint32_t age = 0,
                        uint32_t group = 0,
                        bool pinned = false,
                        uint32_t cooldown = 0) {
    CompressedKvEntry e;
    e.token_pos = pos;
    e.salience = salience;
    e.error_estimate = error;
    e.attention_mass = attention;
    e.attention_drift = drift;
    e.age_steps = age;
    e.cooldown_remaining = cooldown;
    e.diversity_group = group;
    e.pinned = pinned;
    e.present = true;
    return e;
}

bool contains_selected(const RefreshPlan & p, uint32_t token_pos) {
    for (uint32_t x : p.selected_token_pos) {
        if (x == token_pos) {
            return true;
        }
    }
    return false;
}

void test_status_and_typed_guards() {
    std::printf("[test] status_and_typed_guards\n");
    CHECK(kv_recompute_code_reason(KvRecomputeCode::Ok) == std::string("OK"));
    CHECK(kv_recompute_code_reason(KvRecomputeCode::MissingEntry) ==
          std::string("NODATA:missing-entry"));
    CHECK(kv_recompute_code_reason(KvRecomputeCode::InvalidArgument) ==
          std::string("RED:invalid-argument"));
    CHECK(kv_recompute_code_reason(KvRecomputeCode::NonFinite) ==
          std::string("RED:non-finite"));
    CHECK(kv_recompute_code_reason(KvRecomputeCode::OverBudget) ==
          std::string("RED:over-budget"));
    CHECK(kv_recompute_code_reason(KvRecomputeCode::Tamper) ==
          std::string("RED:tamper"));
    CHECK(reason_is_nodata("NODATA:missing-entry"));
    CHECK(!reason_is_nodata("RED:missing-entry"));
    CHECK(reason_is_red("RED:tamper"));
    CHECK(!reason_is_red("NODATA:missing-entry"));

    KvRecomputeConfig cfg;
    cfg.max_refresh_entries = 2;

    RefreshPlan p = plan_kv_refresh(nullptr, 0, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::MissingEntry);
    CHECK(reason_is_nodata(p.outcome.reason));
    CHECK(p.selected_token_pos.empty());
    CHECK(is_hex64(p.plan_sha256));
    CHECK(verify_plan_receipt(p).ok());

    p = plan_kv_refresh(nullptr, 1, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::InvalidArgument);
    CHECK(reason_is_red(p.outcome.reason));

    std::vector<CompressedKvEntry> entries{entry(1, 0.5f)};
    entries[0].present = false;
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::MissingEntry);
    CHECK(reason_is_nodata(p.outcome.reason));

    entries = {entry(1, 0.5f), entry(1, 0.6f)};
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::DuplicateEntry);
    CHECK(reason_is_red(p.outcome.reason));

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    entries = {entry(1, nan)};
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::NonFinite);
    entries = {entry(1, 0.5f, 0.2f, 1.0f, inf)};
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::NonFinite);
    entries = {entry(1, 0.5f, nan)};
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::NonFinite);

    entries = {entry(1, -0.1f)};
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::InvalidEstimate);
    entries = {entry(1, 0.5f, -0.1f)};
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::InvalidEstimate);

    entries = {entry(0, 1.0f), entry(1, 1.0f), entry(2, 1.0f)};
    KvRecomputeConfig tiny = cfg;
    tiny.max_refresh_entries = 2;
    for (CompressedKvEntry & e : entries) {
        e.pinned = true;
    }
    p = plan_kv_refresh(entries, tiny);
    CHECK(p.outcome.code == KvRecomputeCode::OverBudget);
    CHECK(reason_is_red(p.outcome.reason));

    KvRecomputeConfig over = cfg;
    over.max_refresh_entries = kKvRecomputeHardMaxEntries + 1u;
    p = plan_kv_refresh(std::vector<CompressedKvEntry>{entry(0, 1.0f)}, over);
    CHECK(p.outcome.code == KvRecomputeCode::OverBudget);

    std::vector<CompressedKvEntry> many(kKvRecomputeHardMaxEntries + 1u);
    for (uint32_t i = 0; i < many.size(); ++i) {
        many[i] = entry(i, 0.1f);
    }
    p = plan_kv_refresh(many, cfg);
    CHECK(p.outcome.code == KvRecomputeCode::OverBudget);

    KvRecomputeConfig bad = cfg;
    bad.error_weight = -1.0;
    p = plan_kv_refresh(std::vector<CompressedKvEntry>{entry(0, 1.0f)}, bad);
    CHECK(p.outcome.code == KvRecomputeCode::InvalidConfig);
    bad = cfg;
    bad.salience_weight = std::numeric_limits<double>::quiet_NaN();
    p = plan_kv_refresh(std::vector<CompressedKvEntry>{entry(0, 1.0f)}, bad);
    CHECK(p.outcome.code == KvRecomputeCode::NonFinite);
    bad = cfg;
    bad.cooldown_steps = kKvRecomputeHardMaxEntries + 1u;
    p = plan_kv_refresh(std::vector<CompressedKvEntry>{entry(0, 1.0f)}, bad);
    CHECK(p.outcome.code == KvRecomputeCode::InvalidConfig);
}

void test_planner_ranking_pinned_and_tiebreak() {
    std::printf("[test] planner_ranking_pinned_and_tiebreak\n");
    std::vector<CompressedKvEntry> entries{
        entry(10, 0.05f, 0.2f, 1.0f, 0.0f, 5, 0),
        entry(2, 0.90f, 0.4f, 2.0f, 0.1f, 10, 1),
        entry(7, 0.02f, 0.9f, 1.0f, 0.0f, 0, 2),
        entry(5, 0.001f, 0.1f, 1.0f, 0.0f, 100, 0, true, 5),
    };
    KvRecomputeConfig cfg;
    cfg.max_refresh_entries = 2;
    cfg.max_per_group = 0;
    RefreshPlan p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.ok());
    CHECK(p.budget_used == 2);
    CHECK(p.pinned_selected == 1);
    CHECK(contains_selected(p, 5));
    CHECK(contains_selected(p, 2));
    CHECK(p.selected_token_pos.size() == 2);
    CHECK(p.selected_token_pos[0] == 2 && p.selected_token_pos[1] == 5);
    CHECK(is_hex64(p.plan_sha256));
    CHECK(verify_plan_receipt(p).ok());

    cfg.max_refresh_entries = 1;
    p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.ok());
    CHECK(p.budget_used == 1);
    CHECK(p.pinned_selected == 1);
    CHECK(contains_selected(p, 5));

    // Tie-break: equal score/error/impact => lowest token_pos wins.
    std::vector<CompressedKvEntry> tied{
        entry(9, 1.0f, 0.0f, 0.0f, 0.0f, 0, 0),
        entry(3, 1.0f, 0.0f, 0.0f, 0.0f, 0, 0),
    };
    KvRecomputeConfig tcfg;
    tcfg.max_refresh_entries = 1;
    tcfg.salience_weight = 0.0;
    tcfg.recency_weight = 0.0;
    tcfg.drift_weight = 0.0;
    p = plan_kv_refresh(tied, tcfg);
    CHECK(p.outcome.ok());
    CHECK(p.selected_token_pos.size() == 1 && p.selected_token_pos[0] == 3);
}

void test_diversity_and_cooldown() {
    std::printf("[test] diversity_and_cooldown\n");
    std::vector<CompressedKvEntry> entries{
        entry(10, 4.0f, 0.1f, 0.0f, 0.0f, 0, 0),
        entry(11, 3.0f, 0.1f, 0.0f, 0.0f, 0, 0),
        entry(12, 2.0f, 0.1f, 0.0f, 0.0f, 0, 0),
        entry(13, 1.0f, 0.1f, 0.0f, 0.0f, 0, 0),
        entry(20, 0.5f, 0.1f, 0.0f, 0.0f, 0, 1),
        entry(21, 0.4f, 0.1f, 0.0f, 0.0f, 0, 1),
        entry(30, 0.3f, 0.1f, 0.0f, 0.0f, 0, 2),
    };
    KvRecomputeConfig cfg;
    cfg.max_refresh_entries = 4;
    cfg.max_per_group = 1;
    cfg.salience_weight = 0.0;
    cfg.recency_weight = 0.0;
    RefreshPlan p = plan_kv_refresh(entries, cfg);
    CHECK(p.outcome.ok());
    CHECK(p.budget_used == 3);
    CHECK(p.skipped_diversity == 4);
    CHECK(contains_selected(p, 10));
    CHECK(contains_selected(p, 20));
    CHECK(contains_selected(p, 30));
    CHECK(!contains_selected(p, 11));
    CHECK(verify_plan_receipt(p).ok());

    // Pinned anchors are exempt from diversity caps.
    std::vector<CompressedKvEntry> pinned_same_group{
        entry(1, 0.1f, 0.1f, 0.0f, 0.0f, 0, 7, true),
        entry(2, 0.1f, 0.1f, 0.0f, 0.0f, 0, 7, true),
    };
    cfg.max_refresh_entries = 2;
    p = plan_kv_refresh(pinned_same_group, cfg);
    CHECK(p.outcome.ok());
    CHECK(p.budget_used == 2 && p.pinned_selected == 2);

    // Cooldown/hysteresis across refresh steps.
    std::vector<CompressedKvEntry> state{
        entry(0, 5.0f, 0.1f, 0.0f, 0.0f, 0, 0),
        entry(1, 1.0f, 0.1f, 0.0f, 0.0f, 0, 1),
    };
    KvRecomputeConfig hcfg;
    hcfg.max_refresh_entries = 1;
    hcfg.cooldown_steps = 2;
    p = plan_kv_refresh(state, hcfg);
    CHECK(p.outcome.ok() && p.selected_token_pos.size() == 1 &&
          p.selected_token_pos[0] == 0);
    CHECK(update_refresh_cooldowns(state, p, hcfg.cooldown_steps).ok());
    CHECK(state[0].cooldown_remaining == 2);
    CHECK(state[1].cooldown_remaining == 0);

    p = plan_kv_refresh(state, hcfg);
    CHECK(p.outcome.ok());
    CHECK(p.selected_token_pos.size() == 1 && p.selected_token_pos[0] == 1);
    CHECK(p.skipped_cooldown == 1);
    CHECK(update_refresh_cooldowns(state, p, hcfg.cooldown_steps).ok());
    CHECK(state[0].cooldown_remaining == 1);
    CHECK(state[1].cooldown_remaining == 2);

    p = plan_kv_refresh(state, hcfg);
    CHECK(p.outcome.ok());
    CHECK(p.budget_used == 0);
    CHECK(p.skipped_cooldown == 2);
    CHECK(verify_plan_receipt(p).ok());

    // Cooldown helper rejects a tampered plan without mutating entries.
    RefreshPlan bad = p;
    bad.budget_used = 1;
    std::vector<CompressedKvEntry> copy = state;
    CHECK(update_refresh_cooldowns(copy, bad, hcfg.cooldown_steps).code ==
          KvRecomputeCode::Tamper);
    CHECK(copy[0].cooldown_remaining == state[0].cooldown_remaining);
}

void test_plan_determinism_and_tamper() {
    std::printf("[test] plan_determinism_and_tamper\n");
    std::vector<CompressedKvEntry> entries{
        entry(4, 0.4f, 0.3f, 1.2f, 0.2f, 3, 0),
        entry(9, 0.8f, 0.2f, 0.7f, 0.1f, 1, 1),
        entry(1, 0.2f, 0.9f, 1.0f, 0.5f, 0, 1),
    };
    KvRecomputeConfig cfg;
    cfg.max_refresh_entries = 2;
    RefreshPlan a = plan_kv_refresh(entries, cfg);
    RefreshPlan b = plan_kv_refresh(entries, cfg);
    CHECK(a.outcome.ok() && b.outcome.ok());
    CHECK(a.plan_sha256 == b.plan_sha256);
    CHECK(is_hex64(a.plan_sha256));
    CHECK(a.selected_token_pos == b.selected_token_pos);
    CHECK(a.selected_indices == b.selected_indices);
    CHECK(verify_plan_receipt(a).ok());

    RefreshPlan t1 = a;
    t1.selected_token_pos.push_back(999);
    CHECK(verify_plan_receipt(t1).code == KvRecomputeCode::Tamper);
    RefreshPlan t2 = a;
    t2.budget_used += 1;
    CHECK(verify_plan_receipt(t2).code == KvRecomputeCode::Tamper);
    RefreshPlan t3 = a;
    t3.plan_sha256[0] = (t3.plan_sha256[0] == '0') ? '1' : '0';
    CHECK(verify_plan_receipt(t3).code == KvRecomputeCode::Tamper);
}

void test_fixture_proxy_and_apply() {
    std::printf("[test] fixture_proxy_and_apply\n");
    SyntheticKvConfig cfg;
    SyntheticKvFixture fx;
    CHECK(build_synthetic_kv_fixture(cfg, fx).ok());
    CHECK(fx.outcome.ok());
    CHECK(fx.entries.size() == cfg.num_tokens);
    CHECK(fx.exact_k.size() == static_cast<size_t>(cfg.num_tokens) * cfg.dim);
    CHECK(fx.approx_v.size() == fx.exact_v.size());
    CHECK(fx.queries.size() == static_cast<size_t>(cfg.num_queries) * cfg.dim);
    CHECK(fx.planted_token_pos.size() == cfg.planted_errors);
    CHECK(fx.pinned_token_pos.size() == cfg.pinned_count);
    CHECK(is_hex64(fx.fixture_sha256));
    CHECK(verify_synthetic_fixture(fx).ok());
    for (uint32_t p : fx.pinned_token_pos) {
        CHECK(std::find(fx.planted_token_pos.begin(), fx.planted_token_pos.end(), p) !=
              fx.planted_token_pos.end());
    }

    SyntheticKvFixture fx2;
    CHECK(build_synthetic_kv_fixture(cfg, fx2).ok());
    CHECK(fx.fixture_sha256 == fx2.fixture_sha256);
    CHECK(fx.exact_k == fx2.exact_k);
    CHECK(fx.queries == fx2.queries);

    SyntheticKvFixture tampered = fx;
    tampered.approx_k[0] += 0.25f;
    CHECK(verify_synthetic_fixture(tampered).code == KvRecomputeCode::Tamper);

    std::vector<uint32_t> empty;
    std::vector<float> ak;
    std::vector<float> av;
    uint32_t refreshed = 0;
    CHECK(apply_refresh_selection(fx, empty, cfg.refresh_budget, ak, av, refreshed).ok());
    CHECK(refreshed == 0);
    AttentionProxyQuality base_q;
    CHECK(evaluate_attention_proxy(
                  fx.exact_k.data(), fx.exact_v.data(), ak.data(), av.data(),
                  fx.queries.data(), cfg.num_tokens, cfg.dim, cfg.num_queries,
                  base_q)
                  .ok());
    CHECK(std::isfinite(base_q.mean_rel_output_error));
    CHECK(base_q.mean_rel_output_error > 0.0);
    CHECK(base_q.max_rel_output_error >= base_q.mean_rel_output_error);
    CHECK(base_q.mean_attention_l1 >= 0.0);

    std::vector<uint32_t> all(cfg.num_tokens);
    for (uint32_t i = 0; i < cfg.num_tokens; ++i) {
        all[i] = i;
    }
    CHECK(apply_refresh_selection(fx, all, cfg.num_tokens, ak, av, refreshed).ok());
    CHECK(refreshed == cfg.num_tokens);
    AttentionProxyQuality full_q;
    CHECK(evaluate_attention_proxy(
                  fx.exact_k.data(), fx.exact_v.data(), ak.data(), av.data(),
                  fx.queries.data(), cfg.num_tokens, cfg.dim, cfg.num_queries,
                  full_q)
                  .ok());
    CHECK(full_q.mean_rel_output_error <= 1e-12);
    CHECK(full_q.max_rel_output_error <= 1e-12);
    CHECK(full_q.mean_attention_l1 <= 1e-12);

    // Apply guards.
    std::vector<uint32_t> too_many{0, 1, 2};
    CHECK(apply_refresh_selection(fx, too_many, 2, ak, av, refreshed).code ==
          KvRecomputeCode::OverBudget);
    std::vector<uint32_t> duplicate{0, 0};
    CHECK(apply_refresh_selection(fx, duplicate, 2, ak, av, refreshed).code ==
          KvRecomputeCode::DuplicateEntry);
    std::vector<uint32_t> out_of_range{cfg.num_tokens};
    CHECK(apply_refresh_selection(fx, out_of_range, 2, ak, av, refreshed).code ==
          KvRecomputeCode::InvalidArgument);
    CHECK(apply_refresh_selection(tampered, empty, cfg.refresh_budget, ak, av, refreshed).code ==
          KvRecomputeCode::Tamper);

    // Attention proxy guards.
    AttentionProxyQuality q;
    CHECK(evaluate_attention_proxy(
                  nullptr, fx.exact_v.data(), fx.approx_k.data(), fx.approx_v.data(),
                  fx.queries.data(), cfg.num_tokens, cfg.dim, cfg.num_queries, q)
                  .code == KvRecomputeCode::InvalidArgument);
    CHECK(evaluate_attention_proxy(
                  fx.exact_k.data(), fx.exact_v.data(), fx.approx_k.data(), fx.approx_v.data(),
                  fx.queries.data(), 0, cfg.dim, cfg.num_queries, q)
                  .code == KvRecomputeCode::InvalidArgument);
    std::vector<float> bad_approx = fx.approx_k;
    bad_approx[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(evaluate_attention_proxy(
                  fx.exact_k.data(), fx.exact_v.data(), bad_approx.data(), fx.approx_v.data(),
                  fx.queries.data(), cfg.num_tokens, cfg.dim, cfg.num_queries, q)
                  .code == KvRecomputeCode::NonFinite);
    std::vector<float> bad_queries = fx.queries;
    bad_queries[0] = std::numeric_limits<float>::infinity();
    CHECK(evaluate_attention_proxy(
                  fx.exact_k.data(), fx.exact_v.data(), fx.approx_k.data(), fx.approx_v.data(),
                  bad_queries.data(), cfg.num_tokens, cfg.dim, cfg.num_queries, q)
                  .code == KvRecomputeCode::NonFinite);
    CHECK(evaluate_attention_proxy(
                  fx.exact_k.data(), fx.exact_v.data(), fx.approx_k.data(), fx.approx_v.data(),
                  fx.queries.data(), cfg.num_tokens, kKvRecomputeHardMaxDim + 1u,
                  cfg.num_queries, q)
                  .code == KvRecomputeCode::OverBudget);

    // Fixture builder guards.
    SyntheticKvFixture bad_fx;
    SyntheticKvConfig bad = cfg;
    bad.num_tokens = 0;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::MissingEntry);
    bad = cfg;
    bad.dim = 0;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::InvalidConfig);
    bad = cfg;
    bad.num_queries = 0;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::InvalidConfig);
    bad = cfg;
    bad.refresh_budget = bad.num_tokens + 1u;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::OverBudget);
    bad = cfg;
    bad.pinned_count = bad.refresh_budget + 1u;
    bad.planted_errors = bad.pinned_count;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::OverBudget);
    bad = cfg;
    bad.planted_errors = bad.num_tokens + 1u;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::InvalidConfig);
    bad = cfg;
    bad.num_groups = 0;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::InvalidConfig);
    bad = cfg;
    bad.background_noise = std::numeric_limits<double>::quiet_NaN();
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::NonFinite);
    bad = cfg;
    bad.planted_noise = -1.0;
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::InvalidConfig);
    bad = cfg;
    bad.refresh_cost_units = std::numeric_limits<double>::infinity();
    CHECK(build_synthetic_kv_fixture(bad, bad_fx).code == KvRecomputeCode::NonFinite);
}

void test_synthetic_benchmark() {
    std::printf("[test] synthetic_benchmark\n");
    SyntheticKvConfig cfg;
    SyntheticBenchmarkReceipt r;
    CHECK(run_synthetic_benchmark(cfg, r).ok());
    CHECK(r.outcome.ok());
    CHECK(verify_benchmark_receipt(r).ok());
    CHECK(is_hex64(r.receipt_sha256));
    CHECK(r.no_refresh.label == "no-refresh");
    CHECK(r.random_refresh.label == "random-refresh");
    CHECK(r.selective_refresh.label == "selective-refresh");
    CHECK(r.full_recompute.label == "full-recompute");
    CHECK(r.no_refresh.outcome.ok());
    CHECK(r.random_refresh.outcome.ok());
    CHECK(r.selective_refresh.outcome.ok());
    CHECK(r.full_recompute.outcome.ok());

    CHECK(r.no_refresh.refreshed_count == 0);
    CHECK(r.no_refresh.refresh_cost_units == 0.0);
    CHECK(r.no_refresh.within_budget);

    CHECK(r.random_refresh.refreshed_count == cfg.refresh_budget);
    CHECK(r.random_refresh.within_budget);
    CHECK(r.selective_refresh.refreshed_count <= cfg.refresh_budget);
    CHECK(r.selective_refresh.within_budget);
    CHECK(r.selective_plan.outcome.ok());
    CHECK(verify_plan_receipt(r.selective_plan).ok());
    CHECK(r.selective_plan.budget_used == r.selective_refresh.refreshed_count);
    CHECK(r.selective_plan.budget_used <= cfg.refresh_budget);

    CHECK(r.full_recompute.refreshed_count == cfg.num_tokens);
    CHECK(!r.full_recompute.within_budget);
    CHECK(r.full_recompute.refresh_cost_units > r.selective_refresh.refresh_cost_units);
    CHECK(r.full_recompute.quality.mean_rel_output_error <= 1e-12);

    CHECK(r.selective_refresh.quality.mean_rel_output_error > 0.0);
    CHECK(r.selective_refresh.quality.mean_rel_output_error <
          r.no_refresh.quality.mean_rel_output_error);
    CHECK(r.selective_refresh.quality.mean_rel_output_error <
          r.random_refresh.quality.mean_rel_output_error);
    CHECK(r.full_recompute.quality.mean_rel_output_error <
          r.selective_refresh.quality.mean_rel_output_error);
    CHECK(r.selective_refresh.quality.mean_rel_output_error <
          0.6 * r.random_refresh.quality.mean_rel_output_error);

    CHECK(r.selective_improves_over_no_refresh);
    CHECK(r.selective_improves_over_random);
    CHECK(r.full_recompute_improves_over_selective);
    CHECK(!r.full_recompute_within_budget);
    CHECK(r.selective_within_budget);
    CHECK(r.pinned_anchors_retained);
    CHECK(r.diversity_caps_respected);
    CHECK(r.budgets_and_caps_enforced);

    for (uint32_t p : r.selective_plan.selected_token_pos) {
        bool found = false;
        for (uint32_t q : r.selective_refresh.refreshed_token_pos) {
            if (q == p) {
                found = true;
                break;
            }
        }
        CHECK(found);
    }

    SyntheticBenchmarkReceipt r2;
    CHECK(run_synthetic_benchmark(cfg, r2).ok());
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(r2.selective_refresh.quality.mean_rel_output_error ==
          r.selective_refresh.quality.mean_rel_output_error);
    CHECK(r2.selective_refresh.refreshed_token_pos ==
          r.selective_refresh.refreshed_token_pos);

    // Tamper detection on receipt, metrics, plan, flags.
    SyntheticBenchmarkReceipt t1 = r;
    t1.no_refresh.quality.mean_rel_output_error += 0.1;
    CHECK(verify_benchmark_receipt(t1).code == KvRecomputeCode::Tamper);
    SyntheticBenchmarkReceipt t2 = r;
    t2.receipt_sha256[0] = (t2.receipt_sha256[0] == '0') ? '1' : '0';
    CHECK(verify_benchmark_receipt(t2).code == KvRecomputeCode::Tamper);
    SyntheticBenchmarkReceipt t3 = r;
    t3.selective_plan.selected_token_pos.push_back(999u);
    CHECK(verify_benchmark_receipt(t3).code == KvRecomputeCode::Tamper);
    SyntheticBenchmarkReceipt t4 = r;
    t4.budgets_and_caps_enforced = false;
    CHECK(verify_benchmark_receipt(t4).code == KvRecomputeCode::Tamper);

    // Robustness across deterministic seeds.
    const uint32_t seeds[] = {191u, 7u, 12345u, 0u, 99u};
    for (uint32_t s : seeds) {
        SyntheticKvConfig sc = cfg;
        sc.seed = s;
        SyntheticBenchmarkReceipt sr;
        CHECK(run_synthetic_benchmark(sc, sr).ok());
        CHECK(sr.selective_improves_over_no_refresh);
        CHECK(sr.selective_improves_over_random);
        CHECK(sr.full_recompute_improves_over_selective);
        CHECK(sr.budgets_and_caps_enforced);
        CHECK(verify_benchmark_receipt(sr).ok());
    }

    // Stricter diversity cap still respected.
    SyntheticKvConfig dcfg = cfg;
    dcfg.max_per_group = 1;
    SyntheticBenchmarkReceipt dr;
    CHECK(run_synthetic_benchmark(dcfg, dr).ok());
    CHECK(dr.diversity_caps_respected);
    CHECK(dr.budgets_and_caps_enforced);
    CHECK(dr.selective_refresh.refreshed_count <= dcfg.refresh_budget);

    // Synthetic benchmark typed failure guards.
    SyntheticBenchmarkReceipt fr;
    SyntheticKvConfig bad = cfg;
    bad.num_tokens = 0;
    CHECK(run_synthetic_benchmark(bad, fr).code == KvRecomputeCode::MissingEntry);
    CHECK(reason_is_nodata(fr.outcome.reason));
    CHECK(verify_benchmark_receipt(fr).ok());

    bad = cfg;
    bad.refresh_budget = bad.num_tokens + 1u;
    CHECK(run_synthetic_benchmark(bad, fr).code == KvRecomputeCode::OverBudget);
    CHECK(reason_is_red(fr.outcome.reason));

    bad = cfg;
    bad.pinned_count = bad.refresh_budget + 1u;
    bad.planted_errors = bad.pinned_count;
    CHECK(run_synthetic_benchmark(bad, fr).code == KvRecomputeCode::OverBudget);

    bad = cfg;
    bad.planted_noise = std::numeric_limits<double>::quiet_NaN();
    CHECK(run_synthetic_benchmark(bad, fr).code == KvRecomputeCode::NonFinite);
    CHECK(reason_is_red(fr.outcome.reason));
}

} // namespace

int main() {
    std::printf("=== kv_recompute synthetic test suite (R191) ===\n");
    test_status_and_typed_guards();
    test_planner_ranking_pinned_and_tiebreak();
    test_diversity_and_cooldown();
    test_plan_determinism_and_tamper();
    test_fixture_proxy_and_apply();
    test_synthetic_benchmark();
    std::printf("=== %d passed, %d failed ===\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
