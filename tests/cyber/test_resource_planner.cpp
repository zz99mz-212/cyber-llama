// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module resource_planner; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 deterministic unit test for the next-generation resource
// planner / admission scheduler. Synthetic memory snapshots and KV shapes;
// no hardware probe, randomness, wall clock or live model is used.
#include "cyber_llama/resource_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

using cyber_llama::dynarch::ArchDescriptor;
using cyber_llama::dynarch::ArchType;
using cyber_llama::dynarch::KvSharedPolicy;
using cyber_llama::dynarch::LayerRange;
using cyber_llama::plan::AdaptiveTuningState;
using cyber_llama::plan::KvEstimate;
using cyber_llama::plan::KvShape;
using cyber_llama::plan::MemoryBreakdown;
using cyber_llama::plan::MemorySnapshot;
using cyber_llama::plan::ParallelCapEstimate;
using cyber_llama::plan::PlannerConfig;
using cyber_llama::plan::PlannerDecision;
using cyber_llama::plan::PlannerStatus;
using cyber_llama::plan::PlannerTelemetry;
using cyber_llama::plan::ResourcePlanner;
using cyber_llama::plan::RuntimeSample;
using cyber_llama::plan::SlotRequest;
using cyber_llama::plan::compute_kv_estimate;
using cyber_llama::plan::compute_usable_memory;
using cyber_llama::plan::estimate_parallel_cap;
using cyber_llama::plan::kv_shape_from_descriptor;
using cyber_llama::plan::planner_status_reason;
using cyber_llama::plan::validate_kv_shape;
using cyber_llama::plan::validate_planner_config;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

bool has_id(const std::vector<uint64_t> & v, uint64_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

bool nearly(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

KvShape tiny_shape() {
    // 1 layer * 1 kv_head * 64 head_dim * 2 sides * 2 bytes = 256 B/token.
    KvShape s;
    s.n_layers = 1u;
    s.n_kv_heads = 1u;
    s.head_dim = 64u;
    s.kv_element_bits = 16u;
    s.max_context_tokens = 8192u;
    s.loopable_layers = 0u;
    s.kv_shared_policy = KvSharedPolicy::Separate;
    s.hop_supported = false;
    return s;
}

PlannerConfig tiny_config() {
    PlannerConfig c;
    c.max_parallel_slots = 8u;
    c.vram_usable_fraction = 0.88;
    c.vram_headroom_bytes = 512ULL * kMiB;
    c.compute_scratch_bytes_per_slot = 0u;
    c.reference_context_tokens = 4096u;
    c.reference_loops = 1u;
    c.max_loop_kv_ratio = 1.25;
    return c;
}

MemorySnapshot free_snapshot(uint64_t free_bytes, uint64_t total_bytes = 1ULL * kGiB,
                             uint64_t weights = 0u) {
    MemorySnapshot m;
    m.known = true;
    m.vram_free_bytes = free_bytes;
    m.vram_total_bytes = total_bytes;
    m.model_weights_bytes = weights;
    return m;
}

void test_status_reasons_and_validation() {
    CHECK(std::string(planner_status_reason(PlannerStatus::Ok)) == "OK");
    CHECK(std::string(planner_status_reason(PlannerStatus::InvalidRequest)) ==
          "NODATA:invalid-request");
    CHECK(std::string(planner_status_reason(PlannerStatus::InvalidConfig)) ==
          "NODATA:invalid-config");
    CHECK(std::string(planner_status_reason(PlannerStatus::InvalidMemorySnapshot)) ==
          "NODATA:invalid-memory-snapshot");
    CHECK(std::string(planner_status_reason(PlannerStatus::MemoryUnknown)) ==
          "NODATA:memory-unknown");
    CHECK(std::string(planner_status_reason(PlannerStatus::InsufficientMemory)) ==
          "NODATA:vram-budget-exceeded");
    CHECK(std::string(planner_status_reason(PlannerStatus::QuietHours)) ==
          "NODATA:local-model-forbidden-quiet-hours");
    CHECK(std::string(planner_status_reason(PlannerStatus::LoopKvBudgetExceeded)) ==
          "NODATA:loop-kv-budget-exceeded");
    CHECK(std::string(planner_status_reason(PlannerStatus::InvalidShape)) ==
          "NODATA:invalid-kv-shape");
    CHECK(std::string(planner_status_reason(PlannerStatus::DuplicateRequest)) ==
          "NODATA:duplicate-request");
    CHECK(std::string(planner_status_reason(PlannerStatus::UnsupportedContext)) ==
          "NODATA:unsupported-context");

    PlannerConfig cfg = tiny_config();
    std::string reason;
    CHECK(validate_planner_config(cfg, &reason) == PlannerStatus::Ok);
    CHECK(reason == "OK");
    CHECK(validate_planner_config(cfg, nullptr) == PlannerStatus::Ok);

    auto bad_cfg = [&](void (*mutate)(PlannerConfig &), const char * want_reason) {
        PlannerConfig c = tiny_config();
        mutate(c);
        std::string r;
        CHECK(validate_planner_config(c, &r) == PlannerStatus::InvalidConfig);
        CHECK_MSG(r == want_reason, std::string("got=") + r + " want=" + want_reason);
    };
    bad_cfg([](PlannerConfig & c) { c.max_parallel_slots = 0u; },
            "NODATA:invalid-max-parallel-slots");
    bad_cfg([](PlannerConfig & c) { c.max_parallel_slots = 9u; },
            "NODATA:invalid-max-parallel-slots");
    bad_cfg([](PlannerConfig & c) { c.vram_usable_fraction = 0.0; },
            "NODATA:invalid-vram-usable-fraction");
    bad_cfg([](PlannerConfig & c) { c.vram_usable_fraction = 1.01; },
            "NODATA:invalid-vram-usable-fraction");
    bad_cfg([](PlannerConfig & c) { c.reference_context_tokens = 0u; },
            "NODATA:invalid-reference-context");
    bad_cfg([](PlannerConfig & c) { c.reference_loops = 0u; },
            "NODATA:invalid-reference-loops");
    bad_cfg([](PlannerConfig & c) { c.reference_loops = 9u; },
            "NODATA:invalid-reference-loops");
    bad_cfg([](PlannerConfig & c) { c.quiet_start_hour = 24u; },
            "NODATA:invalid-quiet-hours");
    bad_cfg([](PlannerConfig & c) { c.quiet_end_hour = 24u; },
            "NODATA:invalid-quiet-hours");
    bad_cfg([](PlannerConfig & c) { c.max_loop_kv_ratio = 0.0; },
            "NODATA:invalid-max-loop-kv-ratio");
    bad_cfg([](PlannerConfig & c) { c.adaptive_ema_alpha = 0.0; },
            "NODATA:invalid-adaptive-ema-alpha");
    bad_cfg([](PlannerConfig & c) { c.adaptive_ema_alpha = 2.0; },
            "NODATA:invalid-adaptive-ema-alpha");

    KvShape shape = tiny_shape();
    CHECK(validate_kv_shape(shape, &reason) == PlannerStatus::Ok);
    CHECK(reason == "OK");
    auto bad_shape = [&](void (*mutate)(KvShape &), const char * want_reason) {
        KvShape s = tiny_shape();
        mutate(s);
        std::string r;
        CHECK(validate_kv_shape(s, &r) == PlannerStatus::InvalidShape);
        CHECK_MSG(r == want_reason, std::string("got=") + r + " want=" + want_reason);
    };
    bad_shape([](KvShape & s) { s.n_layers = 0u; }, "NODATA:invalid-kv-layers");
    bad_shape([](KvShape & s) { s.n_layers = 1025u; }, "NODATA:invalid-kv-layers");
    bad_shape([](KvShape & s) { s.n_kv_heads = 0u; }, "NODATA:invalid-kv-heads");
    bad_shape([](KvShape & s) { s.n_kv_heads = 513u; }, "NODATA:invalid-kv-heads");
    bad_shape([](KvShape & s) { s.head_dim = 0u; }, "NODATA:invalid-kv-head-dim");
    bad_shape([](KvShape & s) { s.head_dim = 4097u; }, "NODATA:invalid-kv-head-dim");
    bad_shape([](KvShape & s) { s.kv_element_bits = 12u; }, "NODATA:invalid-kv-element-bits");
    bad_shape([](KvShape & s) { s.max_context_tokens = 0u; }, "NODATA:invalid-kv-max-context");
    bad_shape([](KvShape & s) { s.loopable_layers = 2u; }, "NODATA:invalid-loopable-layers");
    bad_shape([](KvShape & s) { s.kv_shared_policy = KvSharedPolicy::Unknown; },
              "NODATA:invalid-kv-shared-policy");
}

void test_kv_shape_from_descriptor_and_estimate() {
    ArchDescriptor d;
    d.name = "synthetic-lfm2";
    d.type = ArchType::Lfm2;
    d.type_name = "lfm2";
    d.n_layers = 8u;
    d.d_model = 256u;
    d.n_heads = 4u;
    d.n_kv_heads = 2u;
    d.context_length = 4096u;
    d.kv_shared_policy = KvSharedPolicy::Unknown;
    d.loopable_ranges = {LayerRange{4u, 8u}, LayerRange{1u, 1u}};
    d.hop_support = true;

    const KvShape s = kv_shape_from_descriptor(d, 8u, 2048u);
    CHECK(s.n_layers == 8u);
    CHECK(s.n_kv_heads == 2u);
    CHECK(s.head_dim == 64u); // 256 / 4
    CHECK(s.kv_element_bits == 8u);
    CHECK(s.max_context_tokens == 2048u);
    CHECK(s.loopable_layers == 4u); // empty range ignored
    CHECK(s.kv_shared_policy == KvSharedPolicy::Separate); // Unknown -> Separate
    CHECK(s.hop_supported);
    const KvShape s_default_ctx = kv_shape_from_descriptor(d, 16u, 0u);
    CHECK(s_default_ctx.kv_element_bits == 16u);
    CHECK(s_default_ctx.max_context_tokens == 4096u);

    const PlannerConfig cfg = tiny_config();
    const KvShape tiny = tiny_shape();
    KvEstimate e = compute_kv_estimate(tiny, 1u, cfg);
    CHECK(e.status == PlannerStatus::Ok);
    CHECK(e.reason == "OK");
    CHECK(e.base_bytes_per_token == 256u);
    CHECK(e.looped_bytes_per_token == 256u);
    CHECK(e.loop_ratio == 1.0);
    CHECK(e.loop_guard_ok);
    CHECK(!e.experimental_loop_kv);
    CHECK(e.loops == 1u);

    // Separate policy doubles KV at 2 loops -> ratio 2.0 breaches 1.25 guard.
    e = compute_kv_estimate(tiny, 2u, cfg);
    CHECK(e.status == PlannerStatus::LoopKvBudgetExceeded);
    CHECK(e.reason == "NODATA:loop-kv-budget-exceeded");
    CHECK(e.base_bytes_per_token == 256u);
    CHECK(e.looped_bytes_per_token == 512u);
    CHECK(nearly(e.loop_ratio, 2.0));
    CHECK(!e.loop_guard_ok);
    CHECK(!e.experimental_loop_kv);

    // Shared KV policy stores loops once (ratio 1.0) regardless of n_loops.
    KvShape shared = tiny;
    shared.kv_shared_policy = KvSharedPolicy::Shared;
    e = compute_kv_estimate(shared, 4u, cfg);
    CHECK(e.status == PlannerStatus::Ok);
    CHECK(e.looped_bytes_per_token == e.base_bytes_per_token);
    CHECK(nearly(e.loop_ratio, 1.0));
    CHECK(e.loop_guard_ok);

    // Experimental loop KV opt-in admits the breach with explicit typed reason.
    PlannerConfig exp_cfg = cfg;
    exp_cfg.allow_experimental_loop_kv = true;
    e = compute_kv_estimate(tiny, 2u, exp_cfg);
    CHECK(e.status == PlannerStatus::Ok);
    CHECK(e.reason == "OK:experimental-loop-kv");
    CHECK(!e.loop_guard_ok);
    CHECK(e.experimental_loop_kv);

    // Partial loopable layer count: 2-layer shape, 1 loopable layer, 2 loops
    // -> 512 + 256 = 768 bytes/token, ratio 1.5 > 1.25.
    KvShape partial = tiny;
    partial.n_layers = 2u;
    partial.loopable_layers = 1u;
    e = compute_kv_estimate(partial, 2u, cfg);
    CHECK(e.base_bytes_per_token == 512u);
    CHECK(e.looped_bytes_per_token == 768u);
    CHECK(nearly(e.loop_ratio, 1.5));
    CHECK(e.status == PlannerStatus::LoopKvBudgetExceeded);

    // Smaller per-token bit widths scale linearly.
    KvShape bits8 = tiny;
    bits8.kv_element_bits = 8u;
    e = compute_kv_estimate(bits8, 1u, cfg);
    CHECK(e.status == PlannerStatus::Ok);
    CHECK(e.base_bytes_per_token == 128u);

    // Invalid loops, shapes and configs fail closed with typed reasons.
    e = compute_kv_estimate(tiny, 0u, cfg);
    CHECK(e.status == PlannerStatus::InvalidRequest);
    CHECK(e.reason == "NODATA:invalid-loop-count");
    e = compute_kv_estimate(tiny, 9u, cfg);
    CHECK(e.status == PlannerStatus::InvalidRequest);
    KvShape bad = tiny;
    bad.n_layers = 0u;
    e = compute_kv_estimate(bad, 1u, cfg);
    CHECK(e.status == PlannerStatus::InvalidShape);
    CHECK(e.reason == "NODATA:invalid-kv-layers");
    PlannerConfig bad_cfg = cfg;
    bad_cfg.max_parallel_slots = 0u;
    e = compute_kv_estimate(tiny, 1u, bad_cfg);
    CHECK(e.status == PlannerStatus::InvalidConfig);
    CHECK(e.reason == "NODATA:invalid-config");
}

void test_usable_memory() {
    const PlannerConfig cfg = tiny_config();
    MemorySnapshot snap = free_snapshot(8ULL * kGiB, 8ULL * kGiB, 2ULL * kGiB);
    const MemoryBreakdown mb = compute_usable_memory(snap, cfg);
    CHECK(mb.status == PlannerStatus::Ok);
    const uint64_t by_frac =
            static_cast<uint64_t>(static_cast<long double>(8ULL * kGiB) * 0.88L);
    const uint64_t by_head = 8ULL * kGiB - 512ULL * kMiB;
    const uint64_t usable = std::min(by_frac, by_head);
    CHECK(mb.usable_by_fraction_bytes == by_frac);
    CHECK(mb.usable_by_headroom_bytes == by_head);
    CHECK(mb.usable_vram_bytes == usable);
    CHECK(mb.weights_bytes == 2ULL * kGiB);
    CHECK(mb.weights_fit);
    CHECK(mb.available_for_kv_bytes == usable - 2ULL * kGiB);
    CHECK(mb.scratch_bytes_per_slot == cfg.compute_scratch_bytes_per_slot);

    // Headroom dominates near the 512 MiB boundary.
    MemorySnapshot tight = free_snapshot(700ULL * kMiB, 8ULL * kGiB, 0u);
    const MemoryBreakdown mt = compute_usable_memory(tight, cfg);
    CHECK(mt.status == PlannerStatus::Ok);
    CHECK(mt.usable_by_fraction_bytes >= mt.usable_by_headroom_bytes);
    CHECK(mt.usable_by_headroom_bytes == 188ULL * kMiB);
    CHECK(mt.usable_vram_bytes == 188ULL * kMiB);

    // Weights equal to usable VRAM do not fit (strict > check).
    MemorySnapshot exact = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 512ULL * kMiB);
    const MemoryBreakdown me = compute_usable_memory(exact, cfg);
    CHECK(me.status == PlannerStatus::Ok);
    CHECK(me.usable_vram_bytes == 512ULL * kMiB);
    CHECK(!me.weights_fit);
    CHECK(me.available_for_kv_bytes == 0u);

    // Unknown memory is typed NODATA, never a zero-size success.
    MemorySnapshot unknown;
    unknown.known = false;
    const MemoryBreakdown mu = compute_usable_memory(unknown, cfg);
    CHECK(mu.status == PlannerStatus::MemoryUnknown);
    CHECK(mu.reason == "NODATA:memory-unknown");

    // Free > total is an invalid snapshot.
    MemorySnapshot invalid = free_snapshot(2ULL * kGiB, 1ULL * kGiB, 0u);
    const MemoryBreakdown mi = compute_usable_memory(invalid, cfg);
    CHECK(mi.status == PlannerStatus::InvalidMemorySnapshot);
    CHECK(mi.reason == "NODATA:invalid-memory-snapshot");

    // Invalid config propagates typed config failure.
    PlannerConfig bad_cfg = cfg;
    bad_cfg.vram_usable_fraction = 0.0;
    const MemoryBreakdown mc = compute_usable_memory(snap, bad_cfg);
    CHECK(mc.status == PlannerStatus::InvalidConfig);
    CHECK(mc.reason == "NODATA:invalid-vram-usable-fraction");
}

void test_parallel_cap_estimator() {
    const PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();
    const uint64_t frees[] = {1ULL * kGiB, 518ULL * kMiB, 514ULL * kMiB,
                              513ULL * kMiB, 512ULL * kMiB};
    const uint32_t want_caps[] = {8u, 4u, 2u, 1u, 0u};
    for (size_t i = 0; i < 5; ++i) {
        MemorySnapshot m = free_snapshot(frees[i], 1ULL * kGiB, 0u);
        const ParallelCapEstimate e = estimate_parallel_cap(cfg, m, shape);
        CHECK(e.status == (want_caps[i] == 0u ? PlannerStatus::InsufficientMemory
                                               : PlannerStatus::Ok));
        CHECK_MSG(e.cap == want_caps[i],
                  "free=" + std::to_string(frees[i]) + " cap=" + std::to_string(e.cap));
        if (want_caps[i] == 0u) {
            CHECK(e.reason == "NODATA:vram-budget-exceeded");
        } else {
            CHECK(e.slot_cost_bytes == 1ULL * kMiB);
            CHECK(e.kv.status == PlannerStatus::Ok);
        }
    }

    // Scratch bytes participate in per-slot cost: usable 8 MiB, 1+4=5 MiB -> 1 slot.
    PlannerConfig scratch = cfg;
    scratch.compute_scratch_bytes_per_slot = 4ULL * kMiB;
    MemorySnapshot m = free_snapshot(520ULL * kMiB, 1ULL * kGiB, 0u);
    ParallelCapEstimate se = estimate_parallel_cap(scratch, m, shape);
    CHECK(se.status == PlannerStatus::Ok);
    CHECK(se.slot_cost_bytes == 5ULL * kMiB);
    CHECK(se.cap == 1u);

    // suggested_max_slots caps the power-of-two step (8 -> 2).
    m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 0u);
    ParallelCapEstimate sug = estimate_parallel_cap(cfg, m, shape, 0u, 0u, 2u);
    CHECK(sug.status == PlannerStatus::Ok);
    CHECK(sug.cap == 2u);
    CHECK(sug.effective_max_slots == 2u);

    // Reference context override increases slot cost from 1 MiB to 2 MiB.
    ParallelCapEstimate ctx = estimate_parallel_cap(cfg, m, shape, 8192u);
    CHECK(ctx.slot_cost_bytes == 2ULL * kMiB);
    CHECK(ctx.cap == 8u); // 512 MiB / 2 MiB still >= 8 slots

    // Configuration caps to <= 4.
    PlannerConfig cap4 = cfg;
    cap4.max_parallel_slots = 4u;
    ParallelCapEstimate c4 = estimate_parallel_cap(cap4, m, shape);
    CHECK(c4.status == PlannerStatus::Ok);
    CHECK(c4.cap == 4u);

    // Unknown memory propagates typed NODATA.
    MemorySnapshot unknown;
    unknown.known = false;
    ParallelCapEstimate un = estimate_parallel_cap(cfg, unknown, shape);
    CHECK(un.status == PlannerStatus::MemoryUnknown);
    CHECK(un.reason == "NODATA:memory-unknown");
    CHECK(un.cap == 0u);

    // Invalid shape / config fail closed.
    KvShape bad = shape;
    bad.head_dim = 0u;
    ParallelCapEstimate bs = estimate_parallel_cap(cfg, m, bad);
    CHECK(bs.status == PlannerStatus::InvalidShape);
    CHECK(bs.reason == "NODATA:invalid-kv-head-dim");
    PlannerConfig badc = cfg;
    badc.max_parallel_slots = 9u;
    ParallelCapEstimate bc = estimate_parallel_cap(badc, m, shape);
    CHECK(bc.status == PlannerStatus::InvalidConfig);
    CHECK(bc.reason == "NODATA:invalid-max-parallel-slots");
}

void test_stateful_admission_and_reclaim() {
    const PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();
    ResourcePlanner planner(cfg);
    for (uint64_t id = 1; id <= 8; ++id) {
        SlotRequest req;
        req.req_id = id;
        req.prefix_hash = "A";
        req.context_tokens = 4096u;
        req.priority = static_cast<uint32_t>(9u - id); // req 1 highest
        CHECK(planner.submit(req) == PlannerStatus::Ok);
    }
    CHECK(planner.pending_count() == 8u);

    MemorySnapshot m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 0u);
    PlannerDecision d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(!d.quiet_hours);
    CHECK(d.effective_parallel_cap == 8u);
    CHECK(d.slots_reserved == 8u);
    CHECK(d.admitted_ids.size() == 8u);
    CHECK(d.admitted_ids[0] == 1u);
    CHECK(d.admitted_ids[7] == 8u);
    CHECK(d.reclaimed_ids.empty());
    CHECK(d.reserved_kv_bytes == 8ULL * kMiB);
    CHECK(d.remaining_kv_budget_bytes == 504ULL * kMiB);
    CHECK(d.chosen_prefix_hash == "A");
    CHECK(planner.active_count() == 8u);

    // Free VRAM falls -> cap 8 -> 4, four lowest-priority slots reclaimed.
    m.vram_free_bytes = 518ULL * kMiB;
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.effective_parallel_cap == 4u);
    CHECK(d.slots_reserved == 4u);
    CHECK(d.admitted_ids.size() == 4u);
    CHECK(d.admitted_ids[0] == 1u && d.admitted_ids[3] == 4u);
    CHECK(d.reclaimed_ids.size() == 4u);
    CHECK(has_id(d.reclaimed_ids, 5u) && has_id(d.reclaimed_ids, 8u));
    CHECK(d.reclaimed_bytes == 4ULL * kMiB);
    CHECK(d.queued_ids.size() == 4u);
    CHECK(d.newly_admitted_ids.empty());

    // Cap 4 -> 2.
    m.vram_free_bytes = 514ULL * kMiB;
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.effective_parallel_cap == 2u);
    CHECK(d.admitted_ids.size() == 2u);
    CHECK(d.admitted_ids[0] == 1u && d.admitted_ids[1] == 2u);
    CHECK(d.reclaimed_ids.size() == 2u);
    CHECK(has_id(d.reclaimed_ids, 3u) && has_id(d.reclaimed_ids, 4u));
    CHECK(d.queued_ids.size() == 6u);

    // Cap 2 -> 0: fail closed, active slots reclaimed, typed NODATA.
    m.vram_free_bytes = 512ULL * kMiB;
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::InsufficientMemory);
    CHECK(d.reason == "NODATA:vram-budget-exceeded");
    CHECK(!d.admitted);
    CHECK(d.effective_parallel_cap == 0u);
    CHECK(d.admitted_ids.empty());
    CHECK(d.reclaimed_ids.size() == 2u);
    CHECK(d.slots_reserved == 0u);
    CHECK(d.queued_ids.size() == 8u);

    // Cap recovers -> all queued requests newly admitted again.
    m.vram_free_bytes = 1ULL * kGiB;
    d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.effective_parallel_cap == 8u);
    CHECK(d.admitted_ids.size() == 8u);
    CHECK(d.newly_admitted_ids.size() == 8u);

    const PlannerTelemetry t = planner.telemetry();
    CHECK(t.ticks_planned == 5u);
    CHECK(t.ticks_admitted == 4u);
    CHECK(t.ticks_refused_over_budget == 1u);
    CHECK(t.ticks_cap_8 == 2u);
    CHECK(t.ticks_cap_4 == 1u);
    CHECK(t.ticks_cap_2 == 1u);
    CHECK(t.ticks_cap_1 == 0u);
    CHECK(t.ticks_cap_0 == 1u);
    CHECK(t.cap_transitions == 5u);
    CHECK(t.peak_reserved_bytes == 8ULL * kMiB);
    CHECK(t.last_reserved_bytes == 8ULL * kMiB);

    // complete()/cancel() remove pending entries; unknown ids return false.
    CHECK(planner.complete(8u));
    CHECK(!planner.complete(8u));
    CHECK(planner.cancel(7u));
    CHECK(!planner.cancel(999u));
    CHECK(planner.pending_count() == 6u);
}

void test_priority_prefix_and_request_validation() {
    PlannerConfig cfg = tiny_config();
    cfg.max_parallel_slots = 4u;
    const KvShape shape = tiny_shape();
    const MemorySnapshot m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 0u);

    auto build = [&](bool reverse_order) {
        ResourcePlanner planner(cfg);
        std::vector<SlotRequest> reqs;
        auto add = [&](uint64_t id, const char * prefix, uint32_t prio, bool inter) {
            SlotRequest r;
            r.req_id = id;
            r.prefix_hash = prefix;
            r.context_tokens = 4096u;
            r.priority = prio;
            r.interactive = inter;
            reqs.push_back(r);
        };
        add(10u, "A", 1u, false);
        add(11u, "A", 2u, false);
        add(12u, "A", 3u, false);
        add(1u, "B", 6u, false);
        add(2u, "B", 5u, true);
        if (reverse_order) {
            std::reverse(reqs.begin(), reqs.end());
        }
        for (const auto & r : reqs) {
            CHECK(planner.submit(r) == PlannerStatus::Ok);
        }
        return planner.plan_tick(m, shape, 14u);
    };

    const PlannerDecision d1 = build(false);
    const PlannerDecision d2 = build(true);
    CHECK(d1.status == PlannerStatus::Ok);
    CHECK(d1.admitted);
    CHECK(d1.effective_parallel_cap == 4u);
    CHECK(d1.chosen_prefix_hash == "A"); // group A count 3 > B count 2
    CHECK(d1.admitted_ids.size() == 4u);
    CHECK(d1.admitted_ids[0] == 12u);
    CHECK(d1.admitted_ids[1] == 11u);
    CHECK(d1.admitted_ids[2] == 10u);
    CHECK(d1.admitted_ids[3] == 1u);
    CHECK(d1.queued_ids.size() == 1u);
    CHECK(d1.queued_ids[0] == 2u);
    CHECK(d1.admitted_ids == d2.admitted_ids);
    CHECK(d1.queued_ids == d2.queued_ids);
    CHECK(d1.chosen_prefix_hash == d2.chosen_prefix_hash);
    CHECK(d1.reserved_kv_bytes == d2.reserved_kv_bytes);

    // Invalid request submissions fail closed with typed reasons.
    {
        ResourcePlanner planner(cfg);
        SlotRequest bad;
        bad.req_id = 0u;
        std::string err;
        CHECK(planner.submit(bad, &err) == PlannerStatus::InvalidRequest);
        CHECK(err == "NODATA:invalid-req-id");
        bad.req_id = 5u;
        bad.context_tokens = 0u;
        CHECK(planner.submit(bad, &err) == PlannerStatus::InvalidRequest);
        CHECK(err == "NODATA:invalid-context-tokens");
        bad.context_tokens = 128u;
        bad.n_loops = 0u;
        CHECK(planner.submit(bad, &err) == PlannerStatus::InvalidRequest);
        CHECK(err == "NODATA:invalid-loop-count");
        bad.n_loops = 9u;
        CHECK(planner.submit(bad, &err) == PlannerStatus::InvalidRequest);
        bad.n_loops = 1u;
        CHECK(planner.submit(bad, &err) == PlannerStatus::Ok);
        CHECK(err == "OK");
        CHECK(planner.submit(bad, &err) == PlannerStatus::DuplicateRequest);
        CHECK(err == "NODATA:duplicate-request");
        CHECK(planner.pending_count() == 1u);
    }

    // Empty planner admits the tick with zero slots reserved.
    {
        ResourcePlanner planner(cfg);
        const PlannerDecision empty = planner.plan_tick(m, shape, 14u);
        CHECK(empty.status == PlannerStatus::Ok);
        CHECK(empty.admitted);
        CHECK(empty.slots_reserved == 0u);
        CHECK(empty.reserved_total_bytes == 0u);
        CHECK(empty.remaining_kv_budget_bytes == 512ULL * kMiB);
    }
}

void test_memory_and_context_failures() {
    const PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();

    auto submit_one = [&](ResourcePlanner & planner, uint64_t id = 1u,
                          uint32_t ctx = 4096u) {
        SlotRequest req;
        req.req_id = id;
        req.prefix_hash = "X";
        req.context_tokens = ctx;
        CHECK(planner.submit(req) == PlannerStatus::Ok);
    };

    // Unknown memory.
    {
        ResourcePlanner planner(cfg);
        submit_one(planner);
        MemorySnapshot m;
        m.known = false;
        const PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::MemoryUnknown);
        CHECK(d.reason == "NODATA:memory-unknown");
        CHECK(!d.admitted);
        CHECK(d.effective_parallel_cap == 0u);
        CHECK(d.queued_ids.size() == 1u);
        CHECK(planner.telemetry().ticks_refused_unknown_memory == 1u);
    }
    // Invalid snapshot (free > total).
    {
        ResourcePlanner planner(cfg);
        submit_one(planner);
        const MemorySnapshot m = free_snapshot(2ULL * kGiB, 1ULL * kGiB, 0u);
        const PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::InvalidMemorySnapshot);
        CHECK(d.reason == "NODATA:invalid-memory-snapshot");
        CHECK(!d.admitted);
        CHECK(planner.telemetry().ticks_refused_invalid == 1u);
    }
    // Weights exceed usable VRAM.
    {
        ResourcePlanner planner(cfg);
        submit_one(planner);
        const MemorySnapshot m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 1ULL * kGiB);
        const PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::InsufficientMemory);
        CHECK(d.reason == "NODATA:vram-budget-exceeded");
        CHECK(!d.admitted);
        CHECK(d.usable_vram_bytes == 512ULL * kMiB);
    }
    // Reference cap > 0 but the single large request exceeds KV budget.
    {
        ResourcePlanner planner(cfg);
        submit_one(planner, 42u, 8192u); // 2 MiB
        const MemorySnapshot m = free_snapshot(513ULL * kMiB, 1ULL * kGiB, 0u);
        const PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::InsufficientMemory);
        CHECK(d.reason == "NODATA:vram-budget-exceeded");
        CHECK(!d.admitted);
        CHECK(d.effective_parallel_cap == 1u);
        CHECK(d.queued_ids.size() == 1u && d.queued_ids[0] == 42u);
    }
    // Request context above shape.max_context_tokens is typed unsupported.
    {
        ResourcePlanner planner(cfg);
        submit_one(planner, 9u, 16384u); // > max_context_tokens 8192
        const MemorySnapshot m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 0u);
        const PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::UnsupportedContext);
        CHECK(d.reason == "NODATA:unsupported-context");
        CHECK(!d.admitted);
        CHECK(d.queued_ids.size() == 1u && d.queued_ids[0] == 9u);
    }
}

void test_quiet_hours_gate() {
    PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();
    ResourcePlanner planner(cfg);
    SlotRequest req;
    req.req_id = 7u;
    req.prefix_hash = "Q";
    req.context_tokens = 4096u;
    CHECK(planner.submit(req) == PlannerStatus::Ok);
    const MemorySnapshot m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 0u);

    // Daytime is open.
    PlannerDecision d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(!d.quiet_hours);
    CHECK(d.admitted_ids.size() == 1u);

    // Quiet window [21:00, 09:00): 21, 23, 0, 8 refuse and reclaim.
    const uint32_t quiet_hours[] = {21u, 23u, 0u, 8u};
    for (size_t i = 0; i < 4; ++i) {
        const uint32_t h = quiet_hours[i];
        d = planner.plan_tick(m, shape, h);
        CHECK_MSG(d.quiet_hours, "hour=" + std::to_string(h));
        CHECK(d.status == PlannerStatus::QuietHours);
        CHECK(d.reason == "NODATA:local-model-forbidden-quiet-hours");
        CHECK(!d.admitted);
        CHECK(d.effective_parallel_cap == 0u);
        CHECK(!d.quiet_override_used);
        CHECK(d.queued_ids.size() == 1u);
        if (i == 0) {
            CHECK(d.reclaimed_ids.size() == 1u && d.reclaimed_ids[0] == 7u);
            CHECK(d.reclaimed_bytes == 1ULL * kMiB);
        } else {
            CHECK(d.reclaimed_ids.empty());
        }
    }
    for (uint32_t h : {9u, 20u}) {
        d = planner.plan_tick(m, shape, h);
        CHECK_MSG(!d.quiet_hours, "hour=" + std::to_string(h));
        CHECK(d.status == PlannerStatus::Ok);
        CHECK(d.admitted);
    }
    CHECK(planner.telemetry().ticks_refused_quiet_hours == 4u);

    // Explicit overrides are tagged distinctly and admit in quiet hours.
    PlannerConfig force_cfg = cfg;
    force_cfg.force_allow_quiet_hours = true;
    ResourcePlanner forced(force_cfg);
    CHECK(forced.submit(req) == PlannerStatus::Ok);
    d = forced.plan_tick(m, shape, 23u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.quiet_hours && d.quiet_override_used);
    CHECK(d.override_reason == "OK:sleep-window-override");

    PlannerConfig dev_cfg = cfg;
    dev_cfg.dev_mode = true;
    ResourcePlanner dev(dev_cfg);
    CHECK(dev.submit(req) == PlannerStatus::Ok);
    d = dev.plan_tick(m, shape, 23u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.admitted);
    CHECK(d.quiet_hours && d.quiet_override_used);
    CHECK(d.override_reason == "OK:dev-mode");

    // Equal start/end disables the quiet window.
    PlannerConfig equal_cfg = cfg;
    equal_cfg.quiet_start_hour = 12u;
    equal_cfg.quiet_end_hour = 12u;
    ResourcePlanner equal(equal_cfg);
    CHECK(equal.submit(req) == PlannerStatus::Ok);
    d = equal.plan_tick(m, shape, 12u);
    CHECK(!d.quiet_hours);
    CHECK(d.admitted);

    // Invalid config fails closed without admitting.
    PlannerConfig bad_cfg = cfg;
    bad_cfg.quiet_start_hour = 24u;
    ResourcePlanner bad(bad_cfg);
    CHECK(!bad.config_valid());
    d = bad.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::InvalidConfig);
    CHECK(d.reason == "NODATA:invalid-config");
    CHECK(!d.admitted);
}

void test_loop_kv_guard_in_planner() {
    PlannerConfig cfg = tiny_config();
    const KvShape shape = tiny_shape();
    const MemorySnapshot m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 0u);

    // Two separate-policy loops -> 2x KV, guard breached on tick.
    {
        ResourcePlanner planner(cfg);
        SlotRequest req;
        req.req_id = 3u;
        req.prefix_hash = "L";
        req.context_tokens = 4096u;
        req.n_loops = 2u;
        CHECK(planner.submit(req) == PlannerStatus::Ok);
        const PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::LoopKvBudgetExceeded);
        CHECK(d.reason == "NODATA:loop-kv-budget-exceeded");
        CHECK(!d.admitted);
        CHECK(!d.loop_kv_guard_ok);
        CHECK(nearly(d.kv_loop_ratio, 2.0));
        CHECK(d.effective_parallel_cap == 0u);
        CHECK(planner.telemetry().ticks_refused_loop_kv_guard == 1u);
    }
    // Experimental loop KV opt-in admits with explicit flag.
    {
        PlannerConfig exp_cfg = cfg;
        exp_cfg.allow_experimental_loop_kv = true;
        ResourcePlanner planner(exp_cfg);
        SlotRequest req;
        req.req_id = 3u;
        req.prefix_hash = "L";
        req.context_tokens = 4096u;
        req.n_loops = 2u;
        CHECK(planner.submit(req) == PlannerStatus::Ok);
        const PlannerDecision d = planner.plan_tick(m, shape, 14u);
        CHECK(d.status == PlannerStatus::Ok);
        CHECK(d.admitted);
        CHECK(d.experimental_loop_kv);
        CHECK(!d.loop_kv_guard_ok);
        CHECK(nearly(d.kv_loop_ratio, 2.0));
        CHECK(d.reserved_kv_bytes == 2ULL * kMiB);
        CHECK(planner.telemetry().max_loop_kv_ratio_seen >= 2.0);
    }
}

void test_adaptive_telemetry_and_tuning_hook() {
    PlannerConfig cfg = tiny_config();
    cfg.adaptive_ema_alpha = 0.5;
    const KvShape shape = tiny_shape();
    ResourcePlanner planner(cfg);

    RuntimeSample s;
    s.known = true;
    s.usable_vram_bytes = 1000u;
    s.vram_free_bytes = 1000u;
    s.reserved_bytes = 500u;
    planner.record_runtime_sample(s);
    AdaptiveTuningState st = planner.adaptive_state();
    CHECK(st.samples == 1u);
    CHECK(nearly(st.ema_used_fraction, 0.5));
    CHECK(nearly(st.ema_pressure, 0.5));
    CHECK(!st.memory_unknown);

    s.reserved_bytes = 1000u;
    planner.record_runtime_sample(s);
    st = planner.adaptive_state();
    CHECK(st.samples == 2u);
    CHECK(nearly(st.ema_used_fraction, 0.75));
    CHECK(nearly(st.ema_pressure, 0.75));
    CHECK(planner.telemetry().telemetry_samples == 2u);

    RuntimeSample unknown;
    unknown.known = false;
    planner.record_runtime_sample(unknown);
    st = planner.adaptive_state();
    CHECK(st.memory_unknown);
    CHECK(st.samples == 2u);
    CHECK(nearly(st.ema_used_fraction, 0.75));

    // Hook fires incrementally, can tune config and suggest a lower cap.
    int hook_calls = 0;
    planner.set_adaptive_tuning_hook(
            [&](const RuntimeSample & sample, AdaptiveTuningState & state, PlannerConfig & c) {
                (void) sample;
                ++hook_calls;
                state.suggested_parallel_slots = 2u;
                c.quiet_start_hour = 22u;
            });
    RuntimeSample hs;
    hs.known = true;
    hs.usable_vram_bytes = 1000u;
    hs.reserved_bytes = 100u;
    planner.record_runtime_sample(hs);
    CHECK(hook_calls == 1);
    st = planner.adaptive_state();
    CHECK(st.hook_invocations == 1u);
    CHECK(st.suggested_parallel_slots == 2u);
    CHECK(planner.config().quiet_start_hour == 22u);

    for (uint64_t id = 1; id <= 4; ++id) {
        SlotRequest req;
        req.req_id = id;
        req.prefix_hash = "A";
        req.context_tokens = 4096u;
        req.priority = static_cast<uint32_t>(5u - id);
        CHECK(planner.submit(req) == PlannerStatus::Ok);
    }
    const MemorySnapshot m = free_snapshot(1ULL * kGiB, 1ULL * kGiB, 0u);
    PlannerDecision d = planner.plan_tick(m, shape, 14u);
    CHECK(d.status == PlannerStatus::Ok);
    CHECK(d.max_parallel_slots == 2u);
    CHECK(d.effective_parallel_cap == 2u);
    CHECK(d.admitted_ids.size() == 2u);
    CHECK(d.admitted_ids[0] == 1u && d.admitted_ids[1] == 2u);

    // Hook-provided invalid config values are sanitized to previous valid ones.
    planner.set_adaptive_tuning_hook(
            [](const RuntimeSample &, AdaptiveTuningState & state, PlannerConfig & c) {
                state.suggested_parallel_slots = 99u;
                c.max_parallel_slots = 0u;
                c.vram_usable_fraction = 2.0;
                c.reference_context_tokens = 0u;
                c.reference_loops = 0u;
                c.max_loop_kv_ratio = -1.0;
                c.adaptive_ema_alpha = 0.0;
                c.quiet_start_hour = 30u;
            });
    planner.record_runtime_sample(hs);
    CHECK(planner.config_valid());
    CHECK(planner.adaptive_state().suggested_parallel_slots == 8u);
    CHECK(planner.config().max_parallel_slots != 0u);
    CHECK(planner.config().quiet_start_hour == 6u); // 30 % 24
    CHECK(planner.config().vram_usable_fraction > 0.0 &&
          planner.config().vram_usable_fraction <= 1.0);

    const PlannerTelemetry t = planner.telemetry();
    CHECK(t.telemetry_samples == 5u);
}

} // namespace

int main() {
    test_status_reasons_and_validation();
    test_kv_shape_from_descriptor_and_estimate();
    test_usable_memory();
    test_parallel_cap_estimator();
    test_stateful_admission_and_reclaim();
    test_priority_prefix_and_request_validation();
    test_memory_and_context_failures();
    test_quiet_hours_gate();
    test_loop_kv_guard_in_planner();
    test_adaptive_telemetry_and_tuning_hook();
    std::printf("resource_planner: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
