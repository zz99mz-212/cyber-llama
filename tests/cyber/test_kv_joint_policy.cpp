// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_joint_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit tests for cyber_llama::kvjoint (R218).
// Synthetic-only fixtures and deterministic checks. Zero external frameworks.
//
// Everything here is SYNTHETIC / MODEL: the trace, error curves and costs are
// generated, not measured. No quantum algorithm or hardware claim is made.

#include "cyber_llama/kv_joint_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::kvjoint;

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

KvJointSegment make_segment(uint32_t id, uint64_t raw, double importance,
                            uint32_t tenant = 0, bool pinned = false) {
    KvJointSegment s;
    s.segment_id = id;
    s.tenant = tenant;
    s.pinned = pinned;
    s.present = true;
    s.raw_bytes = raw;
    s.importance = importance;
    s.sensitivity = 0.5;
    s.age_steps = 3;
    s.accesses = 7;
    for (uint32_t l = 0; l < 3; ++l) {
        KvJointLevel level;
        level.bits = static_cast<uint8_t>(8u >> l);
        level.rank = (l == 1) ? 64u : 0u;
        level.bytes = raw / (2ull << l);
        level.error = 0.05 + 0.15 * double(l);
        level.latency = 0.1 * double(l + 1);
        s.compression.push_back(level);
    }
    s.spill_resident_bytes = 0;
    s.spill_error = 0.30;
    s.spill_latency = 0.20;
    s.recompute_latency = 0.50;
    s.recompute_units = 1;
    return s;
}

const KvJointChoice * find_choice(const KvJointPlan & plan, uint32_t id) {
    for (const KvJointChoice & c : plan.choices) {
        if (c.segment_id == id) {
            return &c;
        }
    }
    return nullptr;
}

uint64_t tenant_bytes(const KvJointPlan & plan, const std::vector<KvJointSegment> & segments,
                      uint32_t tenant) {
    uint64_t bytes = 0;
    for (const KvJointChoice & c : plan.choices) {
        for (const KvJointSegment & s : segments) {
            if (s.segment_id == c.segment_id) {
                if (s.tenant == tenant) {
                    bytes += c.bytes;
                }
                break;
            }
        }
    }
    return bytes;
}

void check_plan_budgets(const KvJointPlan & plan, const std::vector<KvJointSegment> & segments,
                       const KvJointBudget & budget) {
    CHECK(plan.total_bytes <= budget.max_resident_bytes);
    CHECK(plan.total_latency <= budget.max_latency + 1e-9);
    CHECK(plan.recompute_units <= budget.max_recompute_units);
    CHECK(plan.quality + 1e-9 >= budget.min_quality);
    for (const KvTenantByteCap & cap : budget.tenant_caps) {
        CHECK(tenant_bytes(plan, segments, cap.tenant) <= cap.max_bytes);
    }
}

// -----------------------------------------------------------------------------

void test_status_and_typed_guards() {
    std::printf("[test] status_and_typed_guards\n");
    CHECK(std::string(kv_joint_code_reason(KvJointCode::Ok)) == "OK");
    CHECK(std::string(kv_joint_code_reason(KvJointCode::MissingInput)) == "NODATA:missing-input");
    CHECK(std::string(kv_joint_code_reason(KvJointCode::MissingSegment)) == "NODATA:missing-segment");
    CHECK(std::string(kv_joint_code_reason(KvJointCode::InvalidArgument)) == "RED:invalid-argument");
    CHECK(std::string(kv_joint_code_reason(KvJointCode::NonFinite)) == "RED:non-finite");
    CHECK(std::string(kv_joint_code_reason(KvJointCode::ImpossibleBudget)) ==
          "RED:impossible-budget");
    CHECK(std::string(kv_joint_code_reason(KvJointCode::Tamper)) == "RED:tamper");
    CHECK(kv_joint_reason_is_nodata("NODATA:missing-input"));
    CHECK(!kv_joint_reason_is_nodata("RED:missing-input"));
    CHECK(kv_joint_reason_is_red("RED:tamper"));
    CHECK(!kv_joint_reason_is_red("NODATA:missing-input"));

    KvJointBudget budget;
    budget.max_resident_bytes = 4096;
    budget.min_quality = 0.5;
    budget.max_latency = 4.0;
    budget.max_recompute_units = 2;

    KvJointPlan p = plan_joint_kv(nullptr, 0, budget);
    CHECK(p.outcome.code == KvJointCode::MissingInput);
    CHECK(kv_joint_reason_is_nodata(p.outcome.reason));
    CHECK(p.choices.empty());
    CHECK(is_hex64(p.plan_sha256));
    CHECK(is_hex64(p.receipt_sha256));
    CHECK(verify_joint_plan_receipt(p).ok());

    p = plan_joint_kv(nullptr, 1, budget);
    CHECK(p.outcome.code == KvJointCode::InvalidArgument);
    CHECK(kv_joint_reason_is_red(p.outcome.reason));

    std::vector<KvJointSegment> segments{make_segment(1, 1024, 0.5)};
    segments[0].present = false;
    p = plan_joint_kv(segments, budget);
    CHECK(p.outcome.code == KvJointCode::MissingSegment);
    CHECK(kv_joint_reason_is_nodata(p.outcome.reason));

    segments = {make_segment(1, 1024, 0.5), make_segment(1, 1024, 0.7)};
    p = plan_joint_kv(segments, budget);
    CHECK(p.outcome.code == KvJointCode::DuplicateSegment);

    segments = {make_segment(1, 1024, 0.5)};
    segments[0].importance = std::nan("");
    p = plan_joint_kv(segments, budget);
    CHECK(p.outcome.code == KvJointCode::NonFinite);

    segments = {make_segment(1, 1024, 0.5)};
    segments[0].compression[0].error = -0.25;
    p = plan_joint_kv(segments, budget);
    CHECK(p.outcome.code == KvJointCode::InvalidMetric);

    segments = {make_segment(1, 1024, 0.5)};
    KvJointBudget bad_budget = budget;
    bad_budget.min_quality = 1.5;
    p = plan_joint_kv(segments, bad_budget);
    CHECK(p.outcome.code == KvJointCode::InvalidConfig);

    KvJointConfig bad_config;
    bad_config.dp_max_buckets = 1;
    p = plan_joint_kv(segments, budget, bad_config);
    CHECK(p.outcome.code == KvJointCode::InvalidConfig);

    // Impossible: the pinned segment alone exceeds the byte cap.
    segments = {make_segment(1, 8192, 0.9, 0, true)};
    p = plan_joint_kv(segments, budget);
    CHECK(p.outcome.code == KvJointCode::ImpossibleBudget);
    CHECK(kv_joint_reason_is_red(p.outcome.reason));

    // Impossible: a tenant cap below that tenant's pinned bytes.
    segments = {make_segment(1, 1024, 0.9, 0, true)};
    KvJointBudget tenant_budget = budget;
    tenant_budget.tenant_caps.push_back(KvTenantByteCap{0, 512});
    p = plan_joint_kv(segments, tenant_budget);
    CHECK(p.outcome.code == KvJointCode::ImpossibleBudget);

    // Duplicate tenant caps are a configuration error.
    tenant_budget.tenant_caps.push_back(KvTenantByteCap{0, 1024});
    p = plan_joint_kv(segments, tenant_budget);
    CHECK(p.outcome.code == KvJointCode::InvalidConfig);
}

void test_sha256_known_answers() {
    std::printf("[test] sha256_known_answers\n");
    CHECK(kv_joint_sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(kv_joint_sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // Multi-block (>= 64 bytes) and exact padding boundary lengths.
    CHECK(kv_joint_sha256_hex(std::string(55, 'a')) ==
          "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    CHECK(kv_joint_sha256_hex(std::string(56, 'a')) ==
          "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    CHECK(kv_joint_sha256_hex(std::string(64, 'a')) ==
          "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
}

void test_synthetic_trace() {
    std::printf("[test] synthetic_trace\n");
    KvJointSyntheticConfig cfg;
    KvJointSyntheticTrace trace;
    KvJointOutcome outcome = build_synthetic_kv_joint_trace(cfg, trace);
    CHECK(outcome.ok());
    CHECK(trace.segments.size() == cfg.num_segments);
    CHECK(trace.budget.max_resident_bytes > 0);
    CHECK(trace.budget.tenant_caps.size() == cfg.num_tenants);
    CHECK(is_hex64(trace.trace_sha256));
    CHECK(verify_synthetic_kv_joint_trace(trace).ok());

    uint64_t protect_all = 0;
    uint32_t pinned = 0;
    for (const KvJointSegment & s : trace.segments) {
        protect_all += s.raw_bytes;
        pinned += s.pinned ? 1u : 0u;
        CHECK(!s.compression.empty());
        CHECK(s.compression.size() <= kKvJointMaxLevels);
    }
    CHECK(pinned == cfg.pinned_count);
    CHECK(trace.budget.max_resident_bytes < protect_all); // the cap really binds

    // Deterministic reconstruction from the same seed.
    KvJointSyntheticTrace again;
    CHECK(build_synthetic_kv_joint_trace(cfg, again).ok());
    CHECK(again.trace_sha256 == trace.trace_sha256);

    // Tamper detection.
    KvJointSyntheticTrace tampered = trace;
    tampered.segments[0].importance += 0.01;
    CHECK(verify_synthetic_kv_joint_trace(tampered).code == KvJointCode::Tamper);

    // Invalid configuration is typed, never guessed.
    KvJointSyntheticConfig bad;
    bad.num_segments = 1;
    KvJointSyntheticTrace unused;
    CHECK(build_synthetic_kv_joint_trace(bad, unused).code == KvJointCode::InvalidConfig);
}

void test_plan_determinism_and_receipt() {
    std::printf("[test] plan_determinism_and_receipt\n");
    KvJointSyntheticTrace trace;
    CHECK(build_synthetic_kv_joint_trace(KvJointSyntheticConfig{}, trace).ok());

    const KvJointPlan a = plan_joint_kv(trace.segments, trace.budget);
    const KvJointPlan b = plan_joint_kv(trace.segments, trace.budget);
    CHECK(a.outcome.ok());
    CHECK(a.plan_sha256 == b.plan_sha256);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.choices.size() == b.choices.size());
    CHECK(a.weighted_error == b.weighted_error);
    CHECK(is_hex64(a.plan_sha256));
    CHECK(is_hex64(a.receipt_sha256));
    CHECK(a.plan_sha256 == kv_joint_plan_sha256(a));
    CHECK(a.receipt_sha256 == kv_joint_receipt_sha256(a));
    CHECK(verify_joint_plan_receipt(a).ok());
    CHECK(kv_joint_plan_canonical(a).find("magic=KVJOINT-PLAN-1") != std::string::npos);

    // The plan is canonical in segment_id order, so reversing the input must
    // not change a single bit of the receipt.
    std::vector<KvJointSegment> reversed(trace.segments.rbegin(), trace.segments.rend());
    const KvJointPlan c = plan_joint_kv(reversed, trace.budget);
    CHECK(c.outcome.ok());
    CHECK(c.plan_sha256 == a.plan_sha256);
    CHECK(c.receipt_sha256 == a.receipt_sha256);
}

void test_hard_budgets_and_pinned() {
    std::printf("[test] hard_budgets_and_pinned\n");
    KvJointSyntheticTrace trace;
    CHECK(build_synthetic_kv_joint_trace(KvJointSyntheticConfig{}, trace).ok());

    const KvJointPlan plan = plan_joint_kv(trace.segments, trace.budget);
    CHECK(plan.outcome.ok());
    CHECK(verify_joint_plan_receipt(plan).ok());
    CHECK(audit_joint_plan(trace.segments, trace.budget, plan).ok());
    check_plan_budgets(plan, trace.segments, trace.budget);

    // Every segment appears exactly once, in ascending id order.
    CHECK(plan.choices.size() == trace.segments.size());
    for (size_t i = 1; i < plan.choices.size(); ++i) {
        CHECK(plan.choices[i - 1].segment_id < plan.choices[i].segment_id);
    }

    // Pinned segments are protected.
    uint32_t pinned = 0;
    for (const KvJointSegment & s : trace.segments) {
        if (!s.pinned) {
            continue;
        }
        ++pinned;
        const KvJointChoice * c = find_choice(plan, s.segment_id);
        CHECK(c != nullptr);
        CHECK(c != nullptr && c->kind == KvJointActionKind::Protect);
        CHECK(c != nullptr && c->bytes == s.raw_bytes);
        CHECK(c != nullptr && c->error == 0.0);
    }
    CHECK(plan.pinned_protected == pinned);

    // Counters agree with the choices.
    uint32_t compressed = 0, spilled = 0, recomputed = 0;
    for (const KvJointChoice & c : plan.choices) {
        compressed += c.kind == KvJointActionKind::Compress ? 1u : 0u;
        spilled += c.kind == KvJointActionKind::Spill ? 1u : 0u;
        recomputed += c.kind == KvJointActionKind::Recompute ? 1u : 0u;
    }
    CHECK(compressed == plan.compressed_segments);
    CHECK(spilled == plan.spilled_segments);
    CHECK(recomputed == plan.recomputed_segments);
}

void test_joint_vs_controls() {
    std::printf("[test] joint_vs_controls\n");
    KvJointSyntheticTrace trace;
    CHECK(build_synthetic_kv_joint_trace(KvJointSyntheticConfig{}, trace).ok());

    const KvJointControlComparison cmp = compare_joint_vs_controls(trace.segments, trace.budget);
    CHECK(cmp.outcome.ok());
    CHECK(cmp.joint.outcome.ok());
    CHECK(cmp.compress_only.outcome.ok());
    CHECK(cmp.evict_only.outcome.ok());
    CHECK(cmp.uniform.outcome.ok());
    CHECK(cmp.all_plans_within_byte_cap);

    CHECK(cmp.joint_error_not_worse);
    CHECK(cmp.joint_strictly_better);
    CHECK(cmp.joint.weighted_error < cmp.compress_only.weighted_error);
    CHECK(cmp.joint.weighted_error < cmp.evict_only.weighted_error);
    CHECK(cmp.joint.weighted_error < cmp.uniform.weighted_error);
    CHECK(cmp.joint.total_bytes <= trace.budget.max_resident_bytes);

    // Every control is a real plan: receipt verifies and the budget holds.
    for (const KvJointPlan * p : {&cmp.compress_only, &cmp.evict_only, &cmp.uniform}) {
        CHECK(verify_joint_plan_receipt(*p).ok());
        CHECK(audit_joint_plan(trace.segments, trace.budget, *p).ok());
        CHECK(p->total_bytes <= trace.budget.max_resident_bytes);
        CHECK(p->total_latency <= trace.budget.max_latency + 1e-9);
        CHECK(p->recompute_units <= trace.budget.max_recompute_units);
    }

    // The comparison is deterministic.
    const KvJointControlComparison again = compare_joint_vs_controls(trace.segments, trace.budget);
    CHECK(again.joint.plan_sha256 == cmp.joint.plan_sha256);
    CHECK(again.compress_only.plan_sha256 == cmp.compress_only.plan_sha256);
    CHECK(again.evict_only.plan_sha256 == cmp.evict_only.plan_sha256);
    CHECK(again.uniform.plan_sha256 == cmp.uniform.plan_sha256);
}

void test_recompute_budget_and_latency() {
    std::printf("[test] recompute_budget_and_latency\n");
    std::vector<KvJointSegment> segments;
    for (uint32_t i = 0; i < 8; ++i) {
        segments.push_back(make_segment(i, 10000, 0.2 + 0.1 * double(i), i % 2));
    }
    KvJointBudget budget;
    budget.max_resident_bytes = 8000; // tight: forces eviction/recompute
    budget.min_quality = 0.0;
    budget.max_latency = 20.0;
    budget.max_recompute_units = 6;

    const KvJointPlan plan = plan_joint_kv(segments, budget);
    CHECK(plan.outcome.ok());
    CHECK(plan.recomputed_segments > 0);
    CHECK(plan.recompute_units <= budget.max_recompute_units);
    CHECK(plan.total_latency > 0.0);
    CHECK(audit_joint_plan(segments, budget, plan).ok());

    // No recompute units: never recompute, still feasible by spilling.
    KvJointBudget no_units = budget;
    no_units.max_recompute_units = 0;
    const KvJointPlan pinned_units = plan_joint_kv(segments, no_units);
    CHECK(pinned_units.outcome.ok());
    CHECK(pinned_units.recomputed_segments == 0);
    CHECK(pinned_units.recompute_units == 0);

    // Latency below one recompute cost: recompute is latency-charged, so it is
    // never used while the plan stays feasible through protect/compress/spill.
    KvJointBudget no_latency = budget;
    no_latency.max_resident_bytes = 60000;
    no_latency.max_latency = 0.49; // < recompute_latency (0.5)
    const KvJointPlan no_lat = plan_joint_kv(segments, no_latency);
    CHECK(no_lat.outcome.ok());
    CHECK(no_lat.recomputed_segments == 0);
    CHECK(no_lat.total_latency <= 0.49 + 1e-9);

    // More recompute budget can only help the weighted error here.
    KvJointBudget rich = budget;
    rich.max_recompute_units = 100;
    const KvJointPlan rich_plan = plan_joint_kv(segments, rich);
    CHECK(rich_plan.outcome.ok());
    CHECK(rich_plan.weighted_error <= plan.weighted_error + 1e-12);
}

void test_fallback_and_infeasible() {
    std::printf("[test] fallback_and_infeasible\n");
    std::vector<KvJointSegment> segments;
    for (uint32_t i = 0; i < 3; ++i) {
        segments.push_back(make_segment(i, 1000, 0.5 + 0.1 * double(i)));
    }

    // Protect-all fits and the floor demands exactness: the policy returns a
    // lossless plan rather than a lossy one.
    KvJointBudget exact;
    exact.max_resident_bytes = 3000;
    exact.min_quality = 1.0;
    exact.max_latency = 4.0;
    exact.max_recompute_units = 0;
    KvJointConfig no_recompute;
    no_recompute.allow_recompute = false;
    KvJointPlan plan = plan_joint_kv(segments, exact, no_recompute);
    CHECK(plan.outcome.ok());
    CHECK(plan.quality == 1.0);
    CHECK(plan.total_bytes == 3000);

    // Same floor, but protect-all does not fit and lossy actions cannot reach
    // quality 1.0: typed infeasible, never silently promoted.
    KvJointBudget tight = exact;
    tight.max_resident_bytes = 500;
    plan = plan_joint_kv(segments, tight, no_recompute);
    CHECK(plan.outcome.code == KvJointCode::Infeasible);
    CHECK(kv_joint_reason_is_red(plan.outcome.reason));

    // Impossible: no action can fit inside the cap.
    KvJointBudget impossible;
    impossible.max_resident_bytes = 10;
    impossible.min_quality = 0.0;
    impossible.max_latency = 4.0;
    impossible.max_recompute_units = 4;
    std::vector<KvJointSegment> heavy{make_segment(1, 8192, 0.9, 0, true)};
    plan = plan_joint_kv(heavy, impossible);
    CHECK(plan.outcome.code == KvJointCode::ImpossibleBudget);
}

void test_tamper_guards() {
    std::printf("[test] tamper_guards\n");
    KvJointSyntheticTrace trace;
    CHECK(build_synthetic_kv_joint_trace(KvJointSyntheticConfig{}, trace).ok());
    const KvJointPlan plan = plan_joint_kv(trace.segments, trace.budget);
    CHECK(plan.outcome.ok());

    KvJointPlan tampered = plan;
    tampered.total_bytes += 1;
    CHECK(verify_joint_plan_receipt(tampered).code == KvJointCode::Tamper);

    tampered = plan;
    tampered.choices[0].error += 0.01;
    CHECK(verify_joint_plan_receipt(tampered).code == KvJointCode::Tamper);

    tampered = plan;
    tampered.plan_sha256[0] = tampered.plan_sha256[0] == 'a' ? 'b' : 'a';
    CHECK(verify_joint_plan_receipt(tampered).code == KvJointCode::Tamper);

    tampered = plan;
    tampered.receipt_sha256.clear();
    CHECK(verify_joint_plan_receipt(tampered).code == KvJointCode::Tamper);

    // A resealed but semantically illegal choice is caught by the audit.
    tampered = plan;
    tampered.choices[0].bytes += 1;
    tampered.total_bytes += 1;
    tampered.plan_sha256 = kv_joint_plan_sha256(tampered);
    tampered.receipt_sha256 = kv_joint_receipt_sha256(tampered);
    CHECK(verify_joint_plan_receipt(tampered).ok());
    CHECK(audit_joint_plan(trace.segments, trace.budget, tampered).code == KvJointCode::Tamper);

    // A smaller cap than the plan uses is a budget violation.
    KvJointBudget smaller = trace.budget;
    smaller.max_resident_bytes = plan.total_bytes > 0 ? plan.total_bytes - 1 : 0;
    CHECK(audit_joint_plan(trace.segments, smaller, plan).code == KvJointCode::OverBudget);

    // Missing segment input.
    std::vector<KvJointSegment> fewer(trace.segments.begin(), trace.segments.end() - 1);
    CHECK(audit_joint_plan(fewer, trace.budget, plan).code == KvJointCode::Tamper);
}

void test_optimizers_and_controls() {
    std::printf("[test] optimizers_and_controls\n");
    KvJointSyntheticTrace trace;
    CHECK(build_synthetic_kv_joint_trace(KvJointSyntheticConfig{}, trace).ok());

    KvJointPlan plans[3];
    for (uint32_t i = 0; i < 3; ++i) {
        KvJointConfig cfg;
        cfg.optimizer = static_cast<KvJointOptimizer>(i);
        plans[i] = plan_joint_kv(trace.segments, trace.budget, cfg);
        CHECK_MSG(plans[i].outcome.ok(), kv_joint_optimizer_name(cfg.optimizer));
        CHECK_MSG(verify_joint_plan_receipt(plans[i]).ok(), kv_joint_optimizer_name(cfg.optimizer));
        CHECK_MSG(audit_joint_plan(trace.segments, trace.budget, plans[i]).ok(),
                  kv_joint_optimizer_name(cfg.optimizer));
        check_plan_budgets(plans[i], trace.segments, trace.budget);
    }
    // On this fixture the bounded DP is at least as good as both heuristics.
    CHECK(plans[2].weighted_error <= plans[0].weighted_error + 1e-12);
    CHECK(plans[2].weighted_error <= plans[1].weighted_error + 1e-12);

    // The DP degrades honestly to greedy when the instance is too large for
    // its memory bound (tiny bucket/front caps force the fallback path).
    KvJointConfig small;
    small.dp_max_buckets = 16;
    small.dp_front_cap = 1;
    const KvJointPlan degraded = plan_joint_kv(trace.segments, trace.budget, small);
    CHECK(degraded.outcome.ok());
    CHECK(verify_joint_plan_receipt(degraded).ok());
    CHECK(audit_joint_plan(trace.segments, trace.budget, degraded).ok());
}

void test_restricted_controls() {
    std::printf("[test] restricted_controls\n");
    KvJointSyntheticTrace trace;
    CHECK(build_synthetic_kv_joint_trace(KvJointSyntheticConfig{}, trace).ok());

    const KvJointPlan compress = control_compress_only(trace.segments, trace.budget);
    CHECK(compress.outcome.ok());
    CHECK(compress.spilled_segments == 0);
    CHECK(compress.recomputed_segments == 0);
    CHECK(audit_joint_plan(trace.segments, trace.budget, compress).ok());

    const KvJointPlan evict = control_evict_only(trace.segments, trace.budget);
    CHECK(evict.outcome.ok());
    CHECK(evict.compressed_segments == 0);
    CHECK(evict.recomputed_segments == 0);
    CHECK(audit_joint_plan(trace.segments, trace.budget, evict).ok());

    const KvJointPlan uniform = control_uniform_compression(trace.segments, trace.budget);
    CHECK(uniform.outcome.ok());
    CHECK(uniform.spilled_segments == 0);
    CHECK(uniform.recomputed_segments == 0);
    CHECK(audit_joint_plan(trace.segments, trace.budget, uniform).ok());

    // Uniform uses one rung for every non-pinned segment.
    int uniform_level = -1;
    for (const KvJointChoice & c : uniform.choices) {
        const KvJointSegment * seg = nullptr;
        for (const KvJointSegment & s : trace.segments) {
            if (s.segment_id == c.segment_id) {
                seg = &s;
                break;
            }
        }
        CHECK(seg != nullptr);
        if (seg == nullptr || c.kind != KvJointActionKind::Compress) {
            continue;
        }
        if (uniform_level < 0) {
            uniform_level = int(c.level);
        } else {
            CHECK(int(c.level) == uniform_level);
        }
    }
    CHECK(uniform_level >= 0);
}

} // namespace

int main() {
    std::printf("kv_joint_policy tests (SYNTHETIC fixtures)\n");
    test_status_and_typed_guards();
    test_sha256_known_answers();
    test_synthetic_trace();
    test_plan_determinism_and_receipt();
    test_hard_budgets_and_pinned();
    test_joint_vs_controls();
    test_recompute_budget_and_latency();
    test_fallback_and_infeasible();
    test_tamper_guards();
    test_optimizers_and_controls();
    test_restricted_controls();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
