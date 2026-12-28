// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module plasma_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit + differential + metamorphic test suite for
// cyber_llama::plasma::PlasmaScheduler and the synthetic control simulator.
// Zero external test framework dependencies.
//
// Everything here is classical CPU numerics on SYNTHETIC workloads. The
// "plasma" model is a mean-field load analogy; no physical-plasma, quantum
// algorithm or quantum speedup claim is made or tested.

#include "cyber_llama/plasma_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using cyber_llama::plasma::PlasmaBatchEntry;
using cyber_llama::plasma::PlasmaConfig;
using cyber_llama::plasma::PlasmaPlan;
using cyber_llama::plasma::PlasmaRequest;
using cyber_llama::plasma::PlasmaScheduler;
using cyber_llama::plasma::PlasmaStatus;
using cyber_llama::plasma::PlasmaPolicyStats;
using cyber_llama::plasma::PlasmaPolicy;
using cyber_llama::plasma::PlasmaWorkloadItem;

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

PlasmaRequest make_req(uint64_t id, const char * prefix, double priority,
                       uint32_t prompt = 16u, uint32_t decode = 2u,
                       double affinity = 0.0, bool interactive = false) {
    PlasmaRequest r;
    r.req_id        = id;
    r.prefix_hash   = prefix;
    r.prompt_tokens = prompt;
    r.decode_budget = decode;
    r.priority      = priority;
    r.affinity      = affinity;
    r.interactive   = interactive;
    return r;
}

bool contains_id(const std::vector<uint64_t> & ids, uint64_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

bool starts_with_nodata(const std::string & s) {
    return s.rfind("NODATA:", 0u) == 0u;
}

bool is_hex_digest(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!hex) {
            return false;
        }
    }
    return true;
}

bool same_batch(const std::vector<PlasmaBatchEntry> & a,
                const std::vector<PlasmaBatchEntry> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].req_id != b[i].req_id || a[i].slot != b[i].slot ||
            a[i].prefix_group != b[i].prefix_group ||
            a[i].score_milli != b[i].score_milli) {
            return false;
        }
    }
    return true;
}

bool same_policy_stats(const PlasmaPolicyStats & a, const PlasmaPolicyStats & b) {
    return a.policy == b.policy && a.completed == b.completed &&
           a.starved == b.starved && a.max_wait_ticks == b.max_wait_ticks &&
           a.mean_wait_ticks == b.mean_wait_ticks &&
           a.jain_fairness == b.jain_fairness &&
           a.prefix_reuse_pairs == b.prefix_reuse_pairs &&
           a.total_admissions == b.total_admissions;
}

// -----------------------------------------------------------------------------
// 1. Config / enqueue validation and bounded fields
// -----------------------------------------------------------------------------
void test_config_and_enqueue_validation() {
    std::printf("[TEST] config_and_enqueue_validation\n");
    PlasmaScheduler s;
    std::string err;

    CHECK(s.enqueue(make_req(0u, "A", 0.0), &err) == PlasmaStatus::InvalidArgument);
    CHECK(starts_with_nodata(err));

    PlasmaRequest nan_priority = make_req(1u, "A", 0.0);
    nan_priority.priority = std::numeric_limits<double>::quiet_NaN();
    CHECK(s.enqueue(nan_priority, &err) == PlasmaStatus::NonFiniteField);
    CHECK(err == "NODATA:nonfinite-field");

    PlasmaRequest inf_affinity = make_req(2u, "A", 0.0);
    inf_affinity.affinity = std::numeric_limits<double>::infinity();
    CHECK(s.enqueue(inf_affinity, &err) == PlasmaStatus::NonFiniteField);

    CHECK(s.enqueue(make_req(3u, "A", 9.0), &err) == PlasmaStatus::InvalidArgument);
    CHECK(s.enqueue(make_req(3u, "A", 0.0, 16u, 2u, 1.5), &err) ==
          PlasmaStatus::InvalidArgument);
    CHECK(s.enqueue(make_req(3u, "A", 0.0, 16u, 0u), &err) ==
          PlasmaStatus::InvalidArgument);

    PlasmaRequest bad_decoded = make_req(3u, "A", 0.0, 16u, 2u);
    bad_decoded.decoded_tokens = 3u;
    CHECK(s.enqueue(bad_decoded, &err) == PlasmaStatus::InvalidArgument);

    CHECK(s.enqueue(make_req(3u, "A", 0.0), &err) == PlasmaStatus::Ok);
    CHECK(err.empty());
    CHECK(s.enqueue(make_req(3u, "A", 0.0), &err) == PlasmaStatus::DuplicateRequest);
    CHECK(s.queue_size() == 1u);

    // An invalid configuration fails closed on every operation.
    PlasmaConfig bad_cfg;
    bad_cfg.max_slots = 0u;
    PlasmaScheduler invalid(bad_cfg);
    CHECK(invalid.enqueue(make_req(4u, "A", 0.0), &err) == PlasmaStatus::InvalidArgument);
    CHECK(invalid.plan_tick(12u).status == PlasmaStatus::InvalidArgument);

    PlasmaConfig nan_cfg;
    nan_cfg.temperature = std::numeric_limits<double>::quiet_NaN();
    PlasmaScheduler nan_sched(nan_cfg);
    CHECK(nan_sched.enqueue(make_req(5u, "A", 0.0), &err) ==
          PlasmaStatus::InvalidArgument);
    CHECK(nan_sched.plan_tick(12u).status == PlasmaStatus::InvalidArgument);
}

// -----------------------------------------------------------------------------
// 2. Allocation determinism + bounded phase-space fields
// -----------------------------------------------------------------------------
void test_allocation_determinism() {
    std::printf("[TEST] allocation_determinism\n");
    PlasmaConfig cfg;
    cfg.max_slots          = 4u;
    cfg.kv_bytes_per_token = 256u;

    PlasmaScheduler a(cfg);
    PlasmaScheduler b(cfg);
    for (uint64_t i = 1; i <= 32u; ++i) {
        const PlasmaRequest r = make_req(
            100u + i, (i % 3u == 0u) ? "P0" : (i % 3u == 1u ? "P1" : "P2"),
            static_cast<double>(i % 7u) - 3.0, 32u + static_cast<uint32_t>(i),
            1u + static_cast<uint32_t>(i % 4u), static_cast<double>(i % 5u) / 4.0,
            (i % 6u) == 0u);
        CHECK(a.enqueue(r) == PlasmaStatus::Ok);
        CHECK(b.enqueue(r) == PlasmaStatus::Ok);
    }

    const PlasmaPlan pa = a.plan_tick(12u);
    const PlasmaPlan pb = b.plan_tick(12u);
    CHECK(pa.status == PlasmaStatus::Ok);
    CHECK(!pa.admitted_ids.empty());
    CHECK(pa.admitted_ids.size() <= cfg.max_slots);
    CHECK(pa.admitted_ids == pb.admitted_ids);
    CHECK(same_batch(pa.batch, pb.batch));
    CHECK(pa.receipt_digest == pb.receipt_digest);
    CHECK(verify_plan_digest(pa));
    CHECK(verify_plan_digest(pb));

    // Bounded phase-space fields and finite observables.
    const auto & parts = a.last_particles();
    CHECK(parts.size() == 32u);
    for (const auto & part : parts) {
        CHECK(std::isfinite(part.q) && part.q >= 0.0 && part.q <= 1.0);
        CHECK(std::isfinite(part.p) && part.p >= -4.0 && part.p <= 4.0);
        CHECK(std::isfinite(part.local_density));
        CHECK(std::isfinite(part.potential));
    }

    // Same completion sequence yields the same next plan; the tick changes the
    // receipt, so digests must not repeat.
    CHECK(pa.admitted_ids.size() >= 2u);
    CHECK(a.mark_completed(pa.admitted_ids[0]));
    CHECK(b.mark_completed(pb.admitted_ids[0]));
    const PlasmaPlan pa2 = a.plan_tick(12u);
    const PlasmaPlan pb2 = b.plan_tick(12u);
    CHECK(pa2.admitted_ids == pb2.admitted_ids);
    CHECK(pa2.receipt_digest == pb2.receipt_digest);
    CHECK(pa2.receipt_digest != pa.receipt_digest);
    CHECK(pa2.tick != pa.tick);

    // A request that was never enqueued cannot be completed.
    CHECK(!a.mark_completed(999999u));
}

// -----------------------------------------------------------------------------
// 3. Capacity / slot / memory envelope enforcement
// -----------------------------------------------------------------------------
void test_capacity_and_slot_constraints() {
    std::printf("[TEST] capacity_and_slot_constraints\n");
    PlasmaConfig cfg;
    cfg.max_slots          = 2u;
    cfg.kv_bytes_per_token = 1024u;
    cfg.vram_capacity_bytes = 64u * 1024u;
    cfg.ram_capacity_bytes  = 1024u * 1024u;

    PlasmaScheduler s(cfg);
    CHECK(s.enqueue(make_req(1u, "A", 8.0, 1000u, 1u)) == PlasmaStatus::Ok);
    CHECK(s.enqueue(make_req(2u, "B", 1.0, 8u, 1u)) == PlasmaStatus::Ok);
    CHECK(s.enqueue(make_req(3u, "B", 1.0, 8u, 1u)) == PlasmaStatus::Ok);
    CHECK(s.enqueue(make_req(4u, "B", 1.0, 8u, 1u)) == PlasmaStatus::Ok);

    const PlasmaPlan plan = s.plan_tick(12u);
    CHECK(plan.status == PlasmaStatus::Ok);
    CHECK(plan.batch.size() == 2u);
    CHECK(plan.effective_slots <= cfg.max_slots);
    CHECK(plan.reserved_bytes <= cfg.vram_capacity_bytes);
    CHECK(!contains_id(plan.admitted_ids, 1u)); // oversized request is skipped
    CHECK(plan.prefix_groups + plan.prefix_reuse_pairs == plan.batch.size());
    CHECK(verify_plan_digest(plan));

    // Slot cap alone limits a large-memory plan.
    PlasmaConfig wide;
    wide.max_slots           = 2u;
    wide.vram_capacity_bytes = 1ULL << 30;
    wide.ram_capacity_bytes  = 1ULL << 30;
    PlasmaScheduler w(wide);
    for (uint64_t i = 1; i <= 5u; ++i) {
        CHECK(w.enqueue(make_req(i, "Z", 0.0)) == PlasmaStatus::Ok);
    }
    const PlasmaPlan wp = w.plan_tick(12u);
    CHECK(wp.status == PlasmaStatus::Ok);
    CHECK(wp.batch.size() == 2u);
    CHECK(wp.effective_slots <= 2u);

    // Nothing fits: typed capacity refusal, still a verifiable receipt.
    PlasmaConfig tiny;
    tiny.kv_bytes_per_token = 1024u;
    tiny.vram_capacity_bytes = 1024u;
    tiny.ram_capacity_bytes = 1024u;
    PlasmaScheduler t(tiny);
    CHECK(t.enqueue(make_req(9u, "C", 0.0, 8u, 1u)) == PlasmaStatus::Ok);
    const PlasmaPlan tp = t.plan_tick(12u);
    CHECK(tp.status == PlasmaStatus::CapacityExceeded);
    CHECK(tp.refusal_reason == "NODATA:capacity-exhausted");
    CHECK(tp.batch.empty());
    CHECK(verify_plan_digest(tp));
}

// -----------------------------------------------------------------------------
// 4. Quiet-hours admission control
// -----------------------------------------------------------------------------
void test_quiet_hours_refusal() {
    std::printf("[TEST] quiet_hours_refusal\n");
    PlasmaConfig cfg;
    cfg.quiet_start_hour = 21u;
    cfg.quiet_end_hour   = 9u;
    PlasmaScheduler s(cfg);
    CHECK(s.enqueue(make_req(1u, "A", 0.0)) == PlasmaStatus::Ok);

    const PlasmaPlan quiet = s.plan_tick(22u);
    CHECK(quiet.status == PlasmaStatus::QuietHours);
    CHECK(quiet.refusal_reason == "NODATA:quiet-hours");
    CHECK(quiet.batch.empty());
    CHECK(quiet.admitted_ids.empty());
    CHECK(verify_plan_digest(quiet));

    CHECK(s.plan_tick(21u).status == PlasmaStatus::QuietHours);
    CHECK(s.plan_tick(23u).status == PlasmaStatus::QuietHours);
    CHECK(s.plan_tick(0u).status == PlasmaStatus::QuietHours);
    CHECK(s.plan_tick(8u).status == PlasmaStatus::QuietHours);
    CHECK(s.plan_tick(9u).status == PlasmaStatus::Ok);  // end is exclusive
    CHECK(s.plan_tick(12u).status == PlasmaStatus::Ok);

    PlasmaConfig override_cfg = cfg;
    override_cfg.allow_quiet_hours = true;
    PlasmaScheduler o(override_cfg);
    CHECK(o.enqueue(make_req(2u, "A", 0.0)) == PlasmaStatus::Ok);
    CHECK(o.plan_tick(23u).status == PlasmaStatus::Ok);

    PlasmaConfig no_quiet = cfg;
    no_quiet.quiet_start_hour = 5u;
    no_quiet.quiet_end_hour   = 5u;
    PlasmaScheduler n(no_quiet);
    CHECK(n.enqueue(make_req(3u, "A", 0.0)) == PlasmaStatus::Ok);
    CHECK(n.plan_tick(5u).status == PlasmaStatus::Ok);
}

// -----------------------------------------------------------------------------
// 5. Typed NODATA: non-finite fields, overload, insufficient state
// -----------------------------------------------------------------------------
void test_nonfinite_and_overload_typed_nodata() {
    std::printf("[TEST] nonfinite_and_overload_typed_nodata\n");
    PlasmaConfig cfg;
    cfg.max_queue = 2u;
    PlasmaScheduler s(cfg);
    std::string err;

    CHECK(s.enqueue(make_req(1u, "A", 0.0), &err) == PlasmaStatus::Ok);
    CHECK(s.enqueue(make_req(2u, "A", 0.0), &err) == PlasmaStatus::Ok);
    CHECK(s.enqueue(make_req(3u, "A", 0.0), &err) == PlasmaStatus::Overloaded);
    CHECK(err == "NODATA:overloaded");

    PlasmaScheduler empty;
    const PlasmaPlan ep = empty.plan_tick(12u);
    CHECK(ep.status == PlasmaStatus::InsufficientState);
    CHECK(ep.refusal_reason == "NODATA:insufficient-state");
    CHECK(ep.batch.empty());
    CHECK(verify_plan_digest(ep));

    // Every status token is stable and NODATA-shaped (except Ok).
    const PlasmaStatus statuses[] = {
        PlasmaStatus::Ok, PlasmaStatus::InvalidArgument, PlasmaStatus::NonFiniteField,
        PlasmaStatus::Overloaded, PlasmaStatus::InsufficientState,
        PlasmaStatus::QuietHours, PlasmaStatus::CapacityExceeded,
        PlasmaStatus::DuplicateRequest, PlasmaStatus::TamperDetected,
    };
    for (PlasmaStatus st : statuses) {
        const std::string reason = cyber_llama::plasma::plasma_status_reason(st);
        if (st == PlasmaStatus::Ok) {
            CHECK(reason == "OK");
        } else {
            CHECK(starts_with_nodata(reason));
        }
    }

    // The claim-boundary string is explicit about what is NOT claimed.
    const std::string notice = cyber_llama::plasma::plasma_boundary_notice();
    CHECK(notice.find("no quantum") != std::string::npos);
    CHECK(notice.find("CLASSICAL-CPU-ONLY") != std::string::npos);
}

// -----------------------------------------------------------------------------
// 6. Fairness / anti-starvation vs round-robin and static priority
// -----------------------------------------------------------------------------
void test_fairness_anti_starvation_vs_control() {
    std::printf("[TEST] fairness_anti_starvation_vs_control (SYNTHETIC workload)\n");
    // Six short low-priority requests released at t=0 compete with a stream of
    // high-priority requests that keeps arriving. Static priority head-of-line
    // blocks the lows; capped aging + the group quota must bound their wait.
    std::vector<PlasmaWorkloadItem> workload;
    for (uint64_t i = 0; i < 6u; ++i) {
        workload.push_back({make_req(1000u + i, "L", 0.0, 16u, 1u), 0u});
    }
    for (uint64_t i = 0; i < 24u; ++i) {
        workload.push_back({make_req(2000u + i, "H", 1.0, 16u, 2u),
                            static_cast<uint32_t>(i)});
    }
    PlasmaConfig cfg;
    cfg.max_slots  = 2u;
    cfg.aging_ticks = 2u;

    const PlasmaPolicyStats rr = simulate_plasma_policy(workload, cfg, PlasmaPolicy::RoundRobin, 200u);
    const PlasmaPolicyStats sp = simulate_plasma_policy(workload, cfg, PlasmaPolicy::StaticPriority, 200u);
    const PlasmaPolicyStats pf = simulate_plasma_policy(workload, cfg, PlasmaPolicy::PlasmaField, 200u);

    std::printf("  [SYNTHETIC] rr maxwait=%u jain=%.4f | static maxwait=%u jain=%.4f | "
                "plasma maxwait=%u jain=%.4f\n",
                rr.max_wait_ticks, rr.jain_fairness, sp.max_wait_ticks, sp.jain_fairness,
                pf.max_wait_ticks, pf.jain_fairness);

    // Static priority is the starvation control: it exhibits a long wait.
    CHECK(sp.max_wait_ticks >= 20u);
    // Plasma bounds the worst-case wait while completing everything.
    CHECK(pf.completed == static_cast<uint32_t>(workload.size()));
    CHECK(pf.starved == 0u);
    CHECK(pf.max_wait_ticks <= sp.max_wait_ticks);
    CHECK(pf.max_wait_ticks <= 12u);
    CHECK(pf.mean_wait_ticks <= sp.mean_wait_ticks);
    CHECK(pf.jain_fairness >= sp.jain_fairness);
    CHECK(pf.jain_fairness >= 0.5);

    // The simulator is deterministic.
    const PlasmaPolicyStats pf2 = simulate_plasma_policy(workload, cfg, PlasmaPolicy::PlasmaField, 200u);
    CHECK(same_policy_stats(pf, pf2));
    CHECK(same_policy_stats(rr, simulate_plasma_policy(workload, cfg, PlasmaPolicy::RoundRobin, 200u)));

    // Invalid inputs fail closed to zeroed stats.
    const PlasmaPolicyStats none = simulate_plasma_policy({}, cfg, PlasmaPolicy::PlasmaField, 10u);
    CHECK(none.completed == 0u && none.total_admissions == 0u);
    PlasmaConfig bad = cfg;
    bad.dt = -1.0;
    CHECK(simulate_plasma_policy(workload, bad, PlasmaPolicy::PlasmaField, 10u).total_admissions == 0u);
}

// -----------------------------------------------------------------------------
// 7. Prefix-affinity reuse benefit vs control
// -----------------------------------------------------------------------------
void test_prefix_affinity_reuse() {
    std::printf("[TEST] prefix_affinity_reuse (SYNTHETIC workload)\n");
    // Interleaved arrival of four prefix families; grouping should produce
    // adjacent same-prefix admissions that round-robin never produces.
    std::vector<PlasmaWorkloadItem> workload;
    const char * prefixes[4] = {"A", "B", "C", "D"};
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < 4; ++i) {
            workload.push_back({make_req(static_cast<uint64_t>(100 + round * 4 + i),
                                         prefixes[i], 0.0, 16u, 1u), 0u});
        }
    }
    PlasmaConfig cfg;
    cfg.max_slots = 4u;

    const PlasmaPolicyStats rr = simulate_plasma_policy(workload, cfg, PlasmaPolicy::RoundRobin, 50u);
    const PlasmaPolicyStats sp = simulate_plasma_policy(workload, cfg, PlasmaPolicy::StaticPriority, 50u);
    const PlasmaPolicyStats pf = simulate_plasma_policy(workload, cfg, PlasmaPolicy::PlasmaField, 50u);

    std::printf("  [SYNTHETIC] reuse pairs: rr=%llu static=%llu plasma=%llu\n",
                static_cast<unsigned long long>(rr.prefix_reuse_pairs),
                static_cast<unsigned long long>(sp.prefix_reuse_pairs),
                static_cast<unsigned long long>(pf.prefix_reuse_pairs));

    CHECK(pf.completed == static_cast<uint32_t>(workload.size()));
    CHECK(rr.completed == static_cast<uint32_t>(workload.size()));
    CHECK(pf.prefix_reuse_pairs > rr.prefix_reuse_pairs);
    CHECK(pf.prefix_reuse_pairs > sp.prefix_reuse_pairs);
    CHECK(pf.prefix_reuse_pairs > 0u);
}

// -----------------------------------------------------------------------------
// 8. Receipt digest stability + tamper detection
// -----------------------------------------------------------------------------
void test_receipt_digest_and_tamper() {
    std::printf("[TEST] receipt_digest_and_tamper\n");
    PlasmaConfig cfg;
    cfg.max_slots = 3u;
    PlasmaScheduler s(cfg);
    for (uint64_t i = 1; i <= 6u; ++i) {
        CHECK(s.enqueue(make_req(i, (i % 2u) ? "P" : "Q", static_cast<double>(i))) ==
              PlasmaStatus::Ok);
    }
    const PlasmaPlan plan = s.plan_tick(12u);
    CHECK(plan.status == PlasmaStatus::Ok);
    CHECK(is_hex_digest(plan.receipt_digest));
    CHECK(verify_plan_digest(plan));
    CHECK(cyber_llama::plasma::compute_plan_digest(plan) == plan.receipt_digest);

    PlasmaPlan tampered = plan;
    tampered.reserved_bytes += 1u;
    CHECK(!verify_plan_digest(tampered));

    tampered = plan;
    if (!tampered.batch.empty()) {
        tampered.batch[0].req_id ^= 1u;
        CHECK(!verify_plan_digest(tampered));
    }

    tampered = plan;
    if (!tampered.batch.empty()) {
        tampered.batch[0].score_milli += 1;
        CHECK(!verify_plan_digest(tampered));
    }

    tampered = plan;
    tampered.prefix_reuse_pairs += 1u;
    CHECK(!verify_plan_digest(tampered));

    tampered = plan;
    tampered.receipt_digest.clear();
    CHECK(!verify_plan_digest(tampered));

    // A refusal receipt is also sealed and tamper-evident.
    PlasmaConfig quiet_cfg = cfg;
    quiet_cfg.quiet_start_hour = 21u;
    quiet_cfg.quiet_end_hour   = 9u;
    PlasmaScheduler q(quiet_cfg);
    CHECK(q.enqueue(make_req(8u, "P", 0.0)) == PlasmaStatus::Ok);
    PlasmaPlan ref = q.plan_tick(22u);
    CHECK(ref.status == PlasmaStatus::QuietHours);
    CHECK(verify_plan_digest(ref));
    ref.status = PlasmaStatus::Ok;
    CHECK(!verify_plan_digest(ref));
}

// -----------------------------------------------------------------------------
// 9. Small synthetic performance envelope
// -----------------------------------------------------------------------------
void test_small_perf() {
    std::printf("[TEST] small_perf (SYNTHETIC)\n");
    PlasmaConfig cfg;
    cfg.max_slots  = 8u;
    cfg.max_queue  = 8192u;
    cfg.kv_bytes_per_token = 128u;

    const auto t0 = std::chrono::steady_clock::now();
    PlasmaScheduler s(cfg);
    for (uint64_t i = 1; i <= 4000u; ++i) {
        const PlasmaRequest r = make_req(
            i, (i % 8u == 0u) ? "P7" : "P0",
            static_cast<double>(i % 11u) - 5.0, 128u, 4u,
            static_cast<double>(i % 4u) / 3.0);
        if (s.enqueue(r) != PlasmaStatus::Ok) {
            CHECK_MSG(false, "enqueue failed during perf setup");
            break;
        }
    }
    PlasmaPlan last;
    for (int tick = 0; tick < 5; ++tick) {
        last = s.plan_tick(12u);
        if (last.status != PlasmaStatus::Ok) {
            break;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  [SYNTHETIC] 4000 enqueues + 5 ticks: %.2f ms\n", ms);

    CHECK(last.status == PlasmaStatus::Ok);
    CHECK(last.batch.size() == cfg.max_slots);
    CHECK(verify_plan_digest(last));
    // Very generous ceiling: guards against accidental super-linear blowups,
    // not a hardware benchmark.
    CHECK(ms < 2000.0);
}

} // namespace

int main() {
    test_config_and_enqueue_validation();
    test_allocation_determinism();
    test_capacity_and_slot_constraints();
    test_quiet_hours_refusal();
    test_nonfinite_and_overload_typed_nodata();
    test_fairness_anti_starvation_vs_control();
    test_prefix_affinity_reuse();
    test_receipt_digest_and_tamper();
    test_small_perf();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return (g_tr.failed == 0) ? 0 : 1;
}
