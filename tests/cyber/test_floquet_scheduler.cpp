// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module floquet_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit + control test suite for
// cyber_llama::floquet::FloquetScheduler.
//
// Everything here is CLASSICAL CPU NUMERICS on SYNTHETIC workloads. The
// "Floquet"/"Kuramoto" language is a mathematical model only: no time-crystal,
// quantum or thermodynamic claim is tested or made.
// Zero external test framework dependencies.

#include "cyber_llama/floquet_scheduler.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using cyber_llama::floquet::FloquetBatchEntry;
using cyber_llama::floquet::FloquetConfig;
using cyber_llama::floquet::FloquetPlan;
using cyber_llama::floquet::FloquetRequest;
using cyber_llama::floquet::FloquetScheduler;
using cyber_llama::floquet::FloquetStatus;
using cyber_llama::floquet::PolicyStats;
using cyber_llama::floquet::SchedPolicy;
using cyber_llama::floquet::WorkloadItem;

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

FloquetRequest make_req(uint64_t id, const std::string & prefix,
                        double priority = 0.0, double affinity = 0.0,
                        bool interactive = false, uint32_t sub = 1,
                        uint32_t budget = 10) {
    FloquetRequest r;
    r.req_id = id;
    r.prefix_hash = prefix;
    r.priority = priority;
    r.affinity = affinity;
    r.interactive = interactive;
    r.subharmonic = sub;
    r.decode_budget = budget;
    return r;
}

bool finite_plan(const FloquetPlan & p) {
    if (!std::isfinite(p.order_parameter) || !std::isfinite(p.mean_phase)) {
        return false;
    }
    for (const auto & s : p.slots) {
        if (!std::isfinite(s.phase) || !std::isfinite(s.omega) ||
            !std::isfinite(s.phase_step) || !std::isfinite(s.lock_error) ||
            !std::isfinite(s.alignment)) {
            return false;
        }
    }
    return true;
}

// Counts admissions over `ticks` plans and reports the final subharmonic locks.
uint32_t run_ticks(FloquetScheduler & s, int ticks, uint32_t * last_sub_locks = nullptr) {
    uint32_t count = 0;
    uint32_t sub_locks = 0;
    for (int t = 0; t < ticks; ++t) {
        const FloquetPlan p = s.plan_tick();
        count += p.effective_slots;
        sub_locks = p.subharmonic_locks;
    }
    if (last_sub_locks != nullptr) {
        *last_sub_locks = sub_locks;
    }
    return count;
}

// -----------------------------------------------------------------------------
// 1. Configuration and request validation (typed NODATA)
// -----------------------------------------------------------------------------
void test_config_and_enqueue_validation() {
    std::printf("[TEST] config_and_enqueue_validation\n");
    const FloquetConfig cfg;

    FloquetConfig bad_period = cfg;
    bad_period.period_ticks = 0;
    FloquetScheduler s_period(bad_period);
    CHECK(s_period.enqueue(make_req(1, "A")) == FloquetStatus::InvalidPeriod);
    const FloquetPlan p_period = s_period.plan_tick();
    CHECK(p_period.status == FloquetStatus::InvalidPeriod);
    CHECK(p_period.refusal_reason == "NODATA:invalid-period");
    CHECK(p_period.batch.empty());
    CHECK(cyber_llama::floquet::verify_plan_digest(p_period));
    CHECK(s_period.tick_count() == 0u);

    FloquetConfig bad_dt = cfg;
    bad_dt.dt = std::numeric_limits<double>::quiet_NaN();
    FloquetScheduler s_dt(bad_dt);
    CHECK(s_dt.plan_tick().status == FloquetStatus::InvalidArgument);

    FloquetConfig bad_slots = cfg;
    bad_slots.max_slots = 0;
    FloquetScheduler s_slots(bad_slots);
    CHECK(s_slots.plan_tick().status == FloquetStatus::InvalidArgument);

    FloquetConfig bad_tol = cfg;
    bad_tol.lock_tolerance = std::numeric_limits<double>::infinity();
    FloquetScheduler s_tol(bad_tol);
    CHECK(s_tol.plan_tick().status == FloquetStatus::InvalidArgument);

    FloquetScheduler s(cfg);
    std::string err;
    CHECK(s.enqueue(make_req(0, "A"), &err) == FloquetStatus::InvalidArgument);
    CHECK(err == "NODATA:invalid-argument");
    CHECK(s.enqueue(make_req(1, "A", std::numeric_limits<double>::infinity())) ==
          FloquetStatus::InvalidArgument);
    CHECK(s.enqueue(make_req(1, "A", 0.0, -0.25)) == FloquetStatus::InvalidArgument);
    CHECK(s.enqueue(make_req(1, "A", 0.0, 0.0, false, 0)) ==
          FloquetStatus::InvalidArgument);
    CHECK(s.enqueue(make_req(1, "A", 0.0, 0.0, false, cfg.max_subharmonic + 1)) ==
          FloquetStatus::InvalidArgument);
    FloquetRequest bad_budget = make_req(1, "A");
    bad_budget.decode_budget = 0;
    CHECK(s.enqueue(bad_budget) == FloquetStatus::InvalidArgument);
    FloquetRequest bad_decoded = make_req(1, "A");
    bad_decoded.decoded_tokens = bad_decoded.decode_budget + 1;
    CHECK(s.enqueue(bad_decoded) == FloquetStatus::InvalidArgument);
    CHECK(s.enqueue(make_req(1, "A")) == FloquetStatus::Ok);
    CHECK(s.enqueue(make_req(1, "B")) == FloquetStatus::DuplicateRequest);

    FloquetConfig small = cfg;
    small.max_queue = 2;
    FloquetScheduler s_small(small);
    CHECK(s_small.enqueue(make_req(1, "A")) == FloquetStatus::Ok);
    CHECK(s_small.enqueue(make_req(2, "A")) == FloquetStatus::Ok);
    CHECK(s_small.enqueue(make_req(3, "A")) == FloquetStatus::Overloaded);

    const std::string notice = cyber_llama::floquet::floquet_boundary_notice();
    CHECK(notice.find("classical") != std::string::npos);
    CHECK(notice.find("time-crystal") != std::string::npos);
}

// -----------------------------------------------------------------------------
// 2. Phase locking when periods are compatible
// -----------------------------------------------------------------------------
void test_phase_locking_converges() {
    std::printf("[TEST] phase_locking_converges (SYNTHETIC)\n");
    FloquetConfig cfg;
    cfg.period_ticks = 8;
    cfg.max_slots = 4;
    FloquetScheduler s(cfg);
    CHECK(s.enqueue(make_req(1, "A", -8.0, 0.0)) == FloquetStatus::Ok);
    CHECK(s.enqueue(make_req(2, "B", 0.0, 0.5)) == FloquetStatus::Ok);
    CHECK(s.enqueue(make_req(3, "C", 8.0, 1.0, true)) == FloquetStatus::Ok);
    CHECK(s.enqueue(make_req(4, "D", 3.0, 0.2)) == FloquetStatus::Ok);

    FloquetPlan p;
    for (int t = 0; t < 40; ++t) {
        p = s.plan_tick();
    }
    CHECK(p.status == FloquetStatus::Ok);
    CHECK(p.slots.size() == 4u);
    CHECK(finite_plan(p));
    CHECK(!p.degraded);
    CHECK(p.order_parameter > 0.7);
    CHECK(p.locked_slots == 4u);
    CHECK(p.subharmonic_locks == 0u);
    for (const auto & slot : p.slots) {
        CHECK(slot.locked);
        CHECK(slot.locked_ratio == 1u);
        CHECK(slot.phase >= 0.0 && slot.phase < 2.0 * 3.14159265358979323846);
        CHECK(std::fabs(slot.phase_step) <= cfg.stability_limit + 1e-12);
    }
    std::printf("  [SYNTHETIC] r=%.4f locked=%u\n", p.order_parameter, p.locked_slots);
}

// -----------------------------------------------------------------------------
// 3. Subharmonic locking as a classical periodic cadence
// -----------------------------------------------------------------------------
void test_subharmonic_cadence() {
    std::printf("[TEST] subharmonic_cadence (SYNTHETIC)\n");
    FloquetConfig cfg;
    cfg.period_ticks = 8;
    cfg.max_slots = 2;

    FloquetScheduler s1(cfg);
    CHECK(s1.enqueue(make_req(1, "A", 0.0, 0.0, false, 1, 100)) == FloquetStatus::Ok);
    CHECK_MSG(run_ticks(s1, 32) == 32u, "k=1 runs every tick");

    FloquetScheduler s2(cfg);
    CHECK(s2.enqueue(make_req(2, "B", 0.0, 0.0, false, 2, 100)) == FloquetStatus::Ok);
    uint32_t sub_locks = 0;
    uint32_t k2_count = 0;
    std::vector<uint32_t> k2_ticks;
    for (uint32_t t = 0; t < 32; ++t) {
        const FloquetPlan p = s2.plan_tick();
        sub_locks = p.subharmonic_locks;
        for (const FloquetBatchEntry & e : p.batch) {
            if (e.subharmonic == 2u) {
                ++k2_count;
                k2_ticks.push_back(t);
            }
        }
    }
    CHECK_MSG(k2_count == 2u, "k=2 is serviced once per two drive periods");
    for (uint32_t t : k2_ticks) {
        CHECK(t % 16u == 0u);
    }
    CHECK_MSG(sub_locks >= 1u, "k=2 oscillator locks at its subharmonic");

    // Overdue fallback: a low-priority k=3 request behind two never-finishing
    // hogs must still be dispatched, flagged as a cadence bypass.
    FloquetConfig hc = cfg;
    hc.max_slots = 1;
    hc.lock_threshold = 0.0; // keep the field locked so the cadence gate applies
    FloquetScheduler sh(hc);
    CHECK(sh.enqueue(make_req(10, "H1", 8.0, 1.0, true, 1, 1000)) == FloquetStatus::Ok);
    CHECK(sh.enqueue(make_req(11, "H2", 8.0, 1.0, true, 1, 1000)) == FloquetStatus::Ok);
    CHECK(sh.enqueue(make_req(20, "L", -8.0, 0.0, false, 3, 1000)) == FloquetStatus::Ok);
    bool bypass = false;
    uint32_t k3_dispatches = 0;
    uint32_t max_gap = 0;
    uint32_t last = 0;
    for (uint32_t t = 0; t < 48; ++t) {
        const FloquetPlan p = sh.plan_tick();
        for (const FloquetBatchEntry & e : p.batch) {
            if (e.subharmonic == 3u) {
                ++k3_dispatches;
                max_gap = std::max(max_gap, t - last);
                last = t;
                if (e.cadence_gated) {
                    bypass = true;
                }
            }
        }
    }
    CHECK(k3_dispatches >= 1u);
    CHECK_MSG(bypass, "overdue k=3 dispatch is marked cadence_gated");
    CHECK_MSG(max_gap <= 40u, "periodic anti-starvation bound holds");
    std::printf("  [SYNTHETIC] k2=%u sub_locks=%u k3=%u bypass=%d max_gap=%u\n",
                k2_count, sub_locks, k3_dispatches, bypass ? 1 : 0, max_gap);
}

// -----------------------------------------------------------------------------
// 4. Period mismatch degrades to fairness instead of failing
// -----------------------------------------------------------------------------
void test_degradation_period_mismatch() {
    std::printf("[TEST] degradation_period_mismatch (SYNTHETIC workload)\n");
    FloquetConfig cfg;
    cfg.period_ticks = 13; // prime: subharmonic windows do not divide evenly
    cfg.drive_coupling = 0.0;
    cfg.oscillator_coupling = 0.0;
    cfg.lock_threshold = 0.35;

    FloquetScheduler s(cfg);
    for (uint64_t i = 1; i <= 8; ++i) {
        CHECK(s.enqueue(make_req(i, "P" + std::to_string(i),
                                 -8.0 + 2.0 * static_cast<double>(i - 1), 0.5)) ==
              FloquetStatus::Ok);
    }
    FloquetPlan p;
    uint32_t degraded_ticks = 0;
    for (int t = 0; t < 60; ++t) {
        p = s.plan_tick();
        if (p.degraded) {
            ++degraded_ticks;
        }
    }
    CHECK(p.status == FloquetStatus::Ok);
    CHECK_MSG(degraded_ticks > 0u, "uncoupled mismatched field degrades");
    CHECK(p.effective_slots > 0u);
    CHECK(p.effective_slots <= cfg.max_slots);
    CHECK(finite_plan(p));

    std::vector<WorkloadItem> wl;
    const auto add = [&wl](uint64_t id, const char * prefix, double prio,
                           uint32_t budget, uint64_t release) {
        WorkloadItem w;
        w.request = make_req(id, prefix, prio, 0.0, false, 1, budget);
        w.release_tick = release;
        wl.push_back(w);
    };
    add(1, "A", 8.0, 100, 0);
    add(2, "A", 8.0, 100, 1);
    add(3, "A", 8.0, 100, 2);
    for (uint64_t i = 4; i <= 10; ++i) {
        const char * prefix = (i % 3 == 0) ? "B" : ((i % 3 == 1) ? "C" : "D");
        add(i, prefix, -6.0, 2, i - 3);
    }
    FloquetConfig wc = cfg;
    wc.max_slots = 2;
    wc.fairness_cap = 4;
    wc.aging_ticks = 1;
    const PolicyStats rr =
        cyber_llama::floquet::run_synthetic_workload(wl, SchedPolicy::RoundRobin, wc, 60);
    const PolicyStats sp = cyber_llama::floquet::run_synthetic_workload(
        wl, SchedPolicy::StaticPriority, wc, 60);
    const PolicyStats fq =
        cyber_llama::floquet::run_synthetic_workload(wl, SchedPolicy::FloquetPhase, wc, 60);

    CHECK_MSG(sp.starved > 0u, "strict priority starves low-priority work");
    CHECK_MSG(fq.starved == 0u, "floquet fairness fallback serves everyone");
    CHECK_MSG(rr.starved == 0u, "round-robin control serves everyone");
    CHECK_MSG(fq.max_wait_ticks <= 40u, "floquet wait is bounded");
    CHECK_MSG(fq.degraded_ticks > 0u, "mismatched periods exercise the fallback");
    std::printf("  [SYNTHETIC] rr: maxwait=%u jain=%.4f starved=%u | "
                "static: maxwait=%u jain=%.4f starved=%u | "
                "floquet: maxwait=%u jain=%.4f starved=%u degraded_ticks=%u\n",
                rr.max_wait_ticks, rr.jain_fairness, rr.starved,
                sp.max_wait_ticks, sp.jain_fairness, sp.starved,
                fq.max_wait_ticks, fq.jain_fairness, fq.starved, fq.degraded_ticks);
}

// -----------------------------------------------------------------------------
// 5. Deterministic assignment and tie-breaks
// -----------------------------------------------------------------------------
void test_deterministic_assignment() {
    std::printf("[TEST] deterministic_assignment (SYNTHETIC)\n");
    FloquetConfig cfg;
    cfg.period_ticks = 13;
    cfg.drive_coupling = 0.0;
    cfg.oscillator_coupling = 0.0;
    cfg.max_slots = 8;

    const auto run = [&cfg](const std::vector<uint64_t> & order) {
        FloquetScheduler s(cfg);
        for (uint64_t id : order) {
            if (s.enqueue(make_req(id, "T", 1.0, 0.5)) != FloquetStatus::Ok) {
                return FloquetPlan{};
            }
        }
        return s.plan_tick();
    };
    const FloquetPlan a = run({7, 3, 9});
    const FloquetPlan b = run({7, 3, 9});
    const FloquetPlan c = run({3, 7, 9});

    CHECK(a.status == FloquetStatus::Ok);
    CHECK(a.admitted_ids == b.admitted_ids);
    CHECK(a.receipt_digest == b.receipt_digest);
    CHECK(cyber_llama::floquet::verify_plan_digest(a));
    CHECK_MSG(a.degraded, "uncoupled field degrades to fairness ordering");
    CHECK(a.admitted_ids.size() == 3u);
    CHECK(a.admitted_ids.size() == 3u && a.admitted_ids[0] == 7u &&
          a.admitted_ids[1] == 3u && a.admitted_ids[2] == 9u);
    CHECK(c.admitted_ids.size() == 3u && c.admitted_ids[0] == 3u &&
          c.admitted_ids[1] == 7u && c.admitted_ids[2] == 9u);
}

// -----------------------------------------------------------------------------
// 6. Fairness cap and prefix-group spread
// -----------------------------------------------------------------------------
void test_fairness_cap() {
    std::printf("[TEST] fairness_cap (SYNTHETIC)\n");
    FloquetConfig cfg;
    cfg.max_slots = 8;
    cfg.fairness_cap = 2;
    FloquetScheduler s(cfg);
    for (uint64_t i = 1; i <= 10; ++i) {
        CHECK(s.enqueue(make_req(i, "G", 0.0, 0.0)) == FloquetStatus::Ok);
    }
    const FloquetPlan p = s.plan_tick();
    CHECK_MSG(p.effective_slots == 2u, "hard per-group cap limits the batch");
    for (const FloquetBatchEntry & e : p.batch) {
        CHECK(e.prefix_group == 0u);
    }

    cfg.fairness_cap = 8;
    FloquetScheduler s2(cfg);
    for (uint64_t i = 1; i <= 10; ++i) {
        CHECK(s2.enqueue(make_req(i, "G", 0.0, 0.0)) == FloquetStatus::Ok);
    }
    CHECK(s2.plan_tick().effective_slots == 8u);

    FloquetConfig mc = cfg;
    mc.fairness_cap = 2;
    FloquetScheduler s3(mc);
    for (uint64_t i = 1; i <= 5; ++i) {
        CHECK(s3.enqueue(make_req(i, "A", 0.0, 0.0)) == FloquetStatus::Ok);
    }
    for (uint64_t i = 6; i <= 10; ++i) {
        CHECK(s3.enqueue(make_req(i, "B", 0.0, 0.0)) == FloquetStatus::Ok);
    }
    const FloquetPlan p3 = s3.plan_tick();
    uint32_t group_a = 0;
    uint32_t group_b = 0;
    for (const FloquetBatchEntry & e : p3.batch) {
        if (e.req_id <= 5u) {
            ++group_a;
        } else {
            ++group_b;
        }
    }
    CHECK(group_a <= 2u);
    CHECK(group_b <= 2u);
    CHECK(group_a > 0u);
    CHECK(group_b > 0u);
    CHECK(p3.effective_slots == 4u);

    CHECK(s3.mark_completed(1));
    CHECK(!s3.mark_completed(1));
    CHECK(s3.completed_count() == 1u);
    CHECK(s3.queue_size() == 9u);
}

// -----------------------------------------------------------------------------
// 7. Receipt digest and tamper detection
// -----------------------------------------------------------------------------
void test_receipt_digest_and_tamper() {
    std::printf("[TEST] receipt_digest_and_tamper\n");
    FloquetConfig cfg;
    cfg.period_ticks = 8;
    FloquetScheduler s(cfg);
    CHECK(s.enqueue(make_req(1, "A", 4.0, 0.5)) == FloquetStatus::Ok);
    CHECK(s.enqueue(make_req(2, "B", -2.0, 0.1, true)) == FloquetStatus::Ok);
    CHECK(s.enqueue(make_req(3, "A", 0.0, 0.9)) == FloquetStatus::Ok);
    const FloquetPlan plan = s.plan_tick();

    CHECK(plan.receipt_digest.size() == 64u);
    bool hex = true;
    for (char ch : plan.receipt_digest) {
        if (!std::isxdigit(static_cast<unsigned char>(ch))) {
            hex = false;
            break;
        }
    }
    CHECK(hex);
    CHECK(cyber_llama::floquet::verify_plan_digest(plan));
    CHECK(cyber_llama::floquet::compute_plan_digest(plan) == plan.receipt_digest);

    FloquetPlan t1 = plan;
    t1.order_parameter += 0.5;
    CHECK(!cyber_llama::floquet::verify_plan_digest(t1));

    FloquetPlan t2 = plan;
    t2.admitted_ids.push_back(999999u);
    CHECK(!cyber_llama::floquet::verify_plan_digest(t2));

    FloquetPlan t3 = plan;
    t3.degraded = !t3.degraded;
    CHECK(!cyber_llama::floquet::verify_plan_digest(t3));

    FloquetPlan t4 = plan;
    if (!t4.batch.empty()) {
        t4.batch[0].score_micro += 1;
    }
    CHECK(!cyber_llama::floquet::verify_plan_digest(t4));

    FloquetPlan t5 = plan;
    t5.tick += 1;
    CHECK(!cyber_llama::floquet::verify_plan_digest(t5));
}

// -----------------------------------------------------------------------------
// 8. Bounded stability step and finite-field guards
// -----------------------------------------------------------------------------
void test_bounded_step_guards() {
    std::printf("[TEST] bounded_step_guards\n");
    FloquetConfig cfg;
    cfg.period_ticks = 4;
    cfg.drive_coupling = 8.0;
    cfg.oscillator_coupling = 8.0;
    cfg.dt = 1.0;
    cfg.stability_limit = 0.05;
    FloquetScheduler s(cfg);
    for (uint64_t i = 1; i <= 3; ++i) {
        CHECK(s.enqueue(make_req(i, "P", 8.0, 1.0, true)) == FloquetStatus::Ok);
    }
    FloquetPlan p;
    for (int t = 0; t < 10; ++t) {
        p = s.plan_tick();
    }
    CHECK(p.status == FloquetStatus::Ok);
    CHECK(finite_plan(p));
    for (const auto & slot : p.slots) {
        CHECK(std::fabs(slot.phase_step) <= cfg.stability_limit + 1e-12);
        CHECK(slot.phase >= 0.0 && slot.phase < 2.0 * 3.14159265358979323846);
    }
    CHECK(p.order_parameter >= 0.0 && p.order_parameter <= 1.0);
    CHECK(p.mean_phase >= 0.0 && p.mean_phase < 2.0 * 3.14159265358979323846);

    FloquetConfig big = cfg;
    big.stability_limit = 16.0;
    big.period_ticks = 1;
    FloquetScheduler s2(big);
    CHECK(s2.enqueue(make_req(1, "P", -8.0, 0.0)) == FloquetStatus::Ok);
    const FloquetPlan p2 = s2.plan_tick();
    CHECK(p2.status == FloquetStatus::Ok);
    CHECK(finite_plan(p2));
}

} // namespace

int main() {
    test_config_and_enqueue_validation();
    test_phase_locking_converges();
    test_subharmonic_cadence();
    test_degradation_period_mismatch();
    test_deterministic_assignment();
    test_fairness_cap();
    test_receipt_digest_and_tamper();
    test_bounded_step_guards();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return (g_tr.failed == 0) ? 0 : 1;
}
