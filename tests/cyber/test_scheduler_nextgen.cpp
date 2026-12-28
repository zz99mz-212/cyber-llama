// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module scheduler_nextgen; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 tests for the opt-in next-generation policy path in
// cyber_llama::sched::VulkanContinuousScheduler (CYBER_LLAMA_NEXTGEN_SCHED=1).
//
// Coverage:
//   - default-off parity: gate unset / "0" / non-exact value leaves the legacy
//     plan fields bit-identical and leaves nextgen telemetry at its defaults;
//   - resource-planner cap + per-request KV/scratch admission (over-budget
//     request refused) and the adaptive slot hint;
//   - thermal governor warn/throttle/deny, hysteresis + cooldown recovery;
//   - fail-closed typed NODATA on missing/unreadable/non-finite/invalid
//     sensors and timestamp regressions;
//   - sleep/quiet-hours precedence over the next-generation path (including
//     the invalid-env typed reason and the explicit overrides);
//   - plasma/floquet advisory hints and the subharmonic prefill cadence;
//   - composite next-generation receipt determinism + tamper detection.
//
// Zero external test framework dependencies.

#include "cyber_llama/vulkan_scheduler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using cyber_llama::sched::NextgenTickInput;
using cyber_llama::sched::ScheduleTickPlan;
using cyber_llama::sched::SchedulerConfig;
using cyber_llama::sched::SessionRequest;
using cyber_llama::sched::VulkanContinuousScheduler;
using cyber_llama::sched::verify_nextgen_receipt;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char* expr, const char* file, int line, const std::string& msg = "") {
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

struct ScopedEnv {
    explicit ScopedEnv(const char* name) : name_(name) {
        const char* cur = std::getenv(name);
        had_ = cur != nullptr;
        if (had_) {
            old_ = cur;
        }
    }
    ~ScopedEnv() {
        if (had_) {
            setenv(name_, old_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    void set(const char* value) {
        if (value == nullptr) {
            unsetenv(name_);
        } else {
            setenv(name_, value, 1);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

    const char* name_;
    bool had_ = false;
    std::string old_;
};

bool contains_id(const std::vector<uint64_t>& ids, uint64_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

// A cool, fully readable thermal reading at the given monotonic timestamp.
NextgenTickInput thermal_input(double cpu_c, double gpu_c, uint64_t ts) {
    NextgenTickInput in;
    in.has_thermal_reading = true;
    in.thermal_timestamp_ms = ts;
    in.cpu_temp_readable = true;
    in.cpu_temp_celsius = cpu_c;
    in.gpu_temp_readable = true;
    in.gpu_temp_celsius = gpu_c;
    return in;
}

// Smallest free-VRAM value whose usable VRAM (min(frac*free, free-headroom))
// is at least target_usable.
uint64_t free_for_usable(uint64_t target_usable, const SchedulerConfig& cfg) {
    const uint64_t by_headroom = target_usable + cfg.vram_headroom_bytes;
    const uint64_t by_frac = static_cast<uint64_t>(
            static_cast<long double>(target_usable) /
            static_cast<long double>(cfg.vram_usable_fraction)) + 1ULL;
    return std::max(by_headroom, by_frac);
}

struct LegacyPlan {
    bool admitted = false;
    std::string refusal_reason;
    uint32_t effective_parallel_cap = 0;
    std::string chosen_prefix_hash;
    std::vector<uint64_t> active_decode_ids;
    uint64_t prefill_chunk_req_id = 0;
    uint32_t prefill_chunk_tokens = 0;
    uint32_t queued_count = 0;
    uint32_t completed_count = 0;

    bool operator==(const LegacyPlan& o) const {
        return admitted == o.admitted &&
               refusal_reason == o.refusal_reason &&
               effective_parallel_cap == o.effective_parallel_cap &&
               chosen_prefix_hash == o.chosen_prefix_hash &&
               active_decode_ids == o.active_decode_ids &&
               prefill_chunk_req_id == o.prefill_chunk_req_id &&
               prefill_chunk_tokens == o.prefill_chunk_tokens &&
               queued_count == o.queued_count &&
               completed_count == o.completed_count;
    }
};

LegacyPlan legacy(const ScheduleTickPlan& p) {
    LegacyPlan l;
    l.admitted = p.admitted;
    l.refusal_reason = p.refusal_reason;
    l.effective_parallel_cap = p.effective_parallel_cap;
    l.chosen_prefix_hash = p.chosen_prefix_hash;
    l.active_decode_ids = p.active_decode_ids;
    l.prefill_chunk_req_id = p.prefill_chunk_req_id;
    l.prefill_chunk_tokens = p.prefill_chunk_tokens;
    l.queued_count = p.queued_count;
    l.completed_count = p.completed_count;
    return l;
}

bool is_sha256_hex(const std::string& s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 1. Default-off parity: the gate is strict and the legacy plan is unchanged.
// ---------------------------------------------------------------------------
void test_default_off_parity() {
    std::printf("[TEST] default_off_parity\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.kv_bytes_per_token = 512ULL;

    auto run = [&cfg](const char* gate_value) {
        ScopedEnv g("CYBER_LLAMA_NEXTGEN_SCHED");
        g.set(gate_value);
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "B", 64u, 64u, 2u, 0u, true, false, false}));
        CHECK(s.enqueue({2u, "B", 64u, 64u, 2u, 0u, false, false, false}));
        CHECK(s.enqueue({10u, "A", 64u, 64u, 2u, 0u, false, false, false}));
        CHECK(s.enqueue({11u, "A", 64u, 64u, 2u, 0u, false, false, false}));
        CHECK(s.enqueue({12u, "A", 64u, 64u, 2u, 0u, false, false, false}));
        return s.plan_tick(2ULL * kGiB, 8ULL * kGiB, 4096u, 14u);
    };

    const ScheduleTickPlan p_unset = run(nullptr);
    const ScheduleTickPlan p_zero = run("0");
    const ScheduleTickPlan p_true = run("true"); // not the exact one-shot "1"

    CHECK(legacy(p_unset) == legacy(p_zero));
    CHECK(legacy(p_unset) == legacy(p_true));
    CHECK(p_unset.admitted);
    CHECK(p_unset.chosen_prefix_hash == "A");
    CHECK(p_unset.effective_parallel_cap == 8u);
    CHECK(p_unset.nextgen.enabled == false);
    CHECK(p_unset.nextgen.receipt_sha256.empty());
    CHECK(!verify_nextgen_receipt(p_unset));

    // Gate on but no thermal telemetry: fail closed with a typed reason.
    const ScheduleTickPlan p_on = run("1");
    CHECK(!p_on.admitted);
    CHECK(p_on.refusal_reason == "NODATA:sensors-unreadable");
    CHECK(p_on.effective_parallel_cap == 0u);
    CHECK(p_on.active_decode_ids.empty());
    CHECK(p_on.nextgen.enabled);
    CHECK(p_on.nextgen.thermal_reason == "NODATA:sensors-unreadable");
}

// ---------------------------------------------------------------------------
// 2. Planner cap, per-request KV/scratch admission, over-budget refusal and
//    the adaptive slot hint.
// ---------------------------------------------------------------------------
void test_planner_cap_and_adaptive_hint() {
    std::printf("[TEST] planner_cap_and_adaptive_hint\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.kv_bytes_per_token = 512ULL;

    VulkanContinuousScheduler s(cfg);
    for (uint64_t id = 1u; id <= 3u; ++id) {
        CHECK(s.enqueue({id, "A", 64u, 64u, 100u, 0u, false, false, false}));
    }

    const uint32_t ctx = 1024u;
    const uint64_t weights = 2ULL * kGiB;
    // usable - weights == 130 MiB: vram ladder still says 8, the planner's
    // 64 MiB scratch per slot admits only 2.
    const uint64_t vram_tight = free_for_usable(weights + 130ULL * kMiB, cfg);

    const ScheduleTickPlan p1 = s.plan_tick(weights, vram_tight, ctx, 12u, thermal_input(45.0, 50.0, 1000u));
    CHECK(p1.admitted);
    CHECK(p1.nextgen.enabled);
    CHECK(p1.nextgen.vram_cap == 8u);
    CHECK(p1.nextgen.planner_cap == 2u);
    CHECK(p1.nextgen.planner_admitted == 2u);
    CHECK(p1.nextgen.planner_queued == 1u);
    CHECK(p1.effective_parallel_cap == 2u);
    CHECK(p1.active_decode_ids.size() == 2u);
    CHECK(contains_id(p1.active_decode_ids, 1u));
    CHECK(contains_id(p1.active_decode_ids, 2u));
    CHECK(!contains_id(p1.active_decode_ids, 3u)); // over-budget request refused
    CHECK(p1.queued_count == 1u);
    CHECK(p1.nextgen.planner_reserved_kv_bytes > 0u);
    CHECK(p1.nextgen.planner_reserved_scratch_bytes == 2u * 64ULL * kMiB);
    CHECK(p1.nextgen.planner_reason == "OK");
    CHECK(p1.nextgen.thermal_state == 0);
    CHECK(p1.nextgen.thermal_slots == 8u);
    CHECK(is_sha256_hex(p1.nextgen.thermal_receipt_sha256));
    CHECK(is_sha256_hex(p1.nextgen.receipt_sha256));
    CHECK(verify_nextgen_receipt(p1));

    // High pressure sample (KV+scratch nearly saturate the KV budget) engages
    // the adaptive hint: the next tick plans at one slot.
    const ScheduleTickPlan p2 = s.plan_tick(weights, vram_tight, ctx, 12u, thermal_input(45.0, 50.0, 2000u));
    CHECK(p2.admitted);
    CHECK(p2.nextgen.planner_suggested_slots == 1u);
    CHECK(p2.nextgen.adaptive_samples == 2u);
    CHECK(p2.nextgen.adaptive_pressure > 0.85);
    CHECK(p2.nextgen.planner_cap == 1u);
    CHECK(p2.effective_parallel_cap == 1u);
    CHECK(p2.active_decode_ids.size() == 1u);
    CHECK(p2.queued_count == 2u);
    CHECK(verify_nextgen_receipt(p2));

    // Roomy VRAM releases the hint over subsequent ticks (EMA decays).
    const uint64_t vram_roomy = 8ULL * kGiB;
    uint32_t last_cap = 0u;
    uint32_t last_suggested = 99u;
    for (uint32_t t = 0u; t < 8u; ++t) {
        const ScheduleTickPlan pr = s.plan_tick(weights, vram_roomy, ctx, 12u,
                                               thermal_input(45.0, 50.0, 3000u + 1000u * t));
        CHECK(pr.admitted);
        last_cap = pr.effective_parallel_cap;
        last_suggested = pr.nextgen.planner_suggested_slots;
    }
    CHECK_MSG(last_suggested == 0u, "adaptive hint must fully release under low pressure");
    CHECK_MSG(last_cap == 8u, "released hint must restore the full cap ladder");
}

// ---------------------------------------------------------------------------
// 3. Planner refusal when the KV/scratch budget cannot fit a single slot.
// ---------------------------------------------------------------------------
void test_planner_over_budget_refusal() {
    std::printf("[TEST] planner_over_budget_refusal\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.kv_bytes_per_token = 512ULL;
    VulkanContinuousScheduler s(cfg);
    CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, false, false, false}));

    const uint64_t weights = 2ULL * kGiB;
    // 1 MiB of KV budget: the vram ladder admits 2 slots but the planner's
    // 64 MiB scratch per slot cannot fit one, so the tick is refused.
    const uint64_t vram = free_for_usable(weights + 1ULL * kMiB, cfg);
    const ScheduleTickPlan p = s.plan_tick(weights, vram, 1024u, 12u, thermal_input(45.0, 50.0, 1000u));
    CHECK(!p.admitted);
    CHECK(p.refusal_reason == "NODATA:vram-budget-exceeded");
    CHECK(p.effective_parallel_cap == 0u);
    CHECK(p.active_decode_ids.empty());
    CHECK(p.nextgen.enabled);
    CHECK(p.nextgen.vram_cap == 2u);
    CHECK(p.nextgen.planner_cap == 0u);
    CHECK(p.nextgen.planner_status == -5); // InsufficientMemory
    CHECK(p.nextgen.planner_reason == "NODATA:vram-budget-exceeded");
    CHECK(p.queued_count == 1u);
    CHECK(verify_nextgen_receipt(p));
}

// ---------------------------------------------------------------------------
// 4. Thermal governor: warn -> throttle -> deny with hysteresis/cooldown.
// ---------------------------------------------------------------------------
void test_thermal_throttle_and_deny() {
    std::printf("[TEST] thermal_throttle_and_deny\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    VulkanContinuousScheduler s(cfg);
    for (uint64_t id = 1u; id <= 8u; ++id) {
        CHECK(s.enqueue({id, "A", 64u, 64u, 100u, 0u, false, false, false}));
    }
    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram = 8ULL * kGiB;
    const uint32_t ctx = 4096u;

    const auto p1 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 50.0, 1000u));
    CHECK(p1.admitted && p1.effective_parallel_cap == 8u);
    CHECK(p1.nextgen.thermal_state == 0);

    const auto p2 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 76.0, 2000u));
    CHECK(p2.admitted && p2.effective_parallel_cap == 4u);
    CHECK(p2.nextgen.thermal_state == 1); // Warn
    CHECK(p2.nextgen.thermal_slots == 4u);

    const auto p3 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 86.0, 3000u));
    CHECK(p3.admitted && p3.effective_parallel_cap == 2u);
    CHECK(p3.nextgen.thermal_state == 2); // Throttle
    CHECK(p3.nextgen.thermal_action == 1); // AdmissionAction::Throttle
    CHECK(p3.active_decode_ids.size() == 2u);

    // Above the throttle exit threshold: hold Throttle.
    const auto p4 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 84.0, 4000u));
    CHECK(p4.admitted && p4.effective_parallel_cap == 2u);
    CHECK(p4.nextgen.thermal_state == 2);

    // Below exit but inside the cooldown window: still Throttle.
    const auto p5 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 79.0, 5000u));
    CHECK(p5.admitted && p5.effective_parallel_cap == 2u);
    CHECK(p5.nextgen.thermal_state == 2);

    // Cooldown elapsed: one bounded step down to Warn.
    const auto p6 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 78.0, 34000u));
    CHECK(p6.admitted && p6.effective_parallel_cap == 4u);
    CHECK(p6.nextgen.thermal_state == 1);

    // Hottest band: Deny => zero admissions with a typed NODATA refusal.
    const auto p7 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 95.0, 35000u));
    CHECK(!p7.admitted);
    CHECK(p7.refusal_reason == "NODATA:thermal-deny");
    CHECK(p7.effective_parallel_cap == 0u);
    CHECK(p7.active_decode_ids.empty());
    CHECK(p7.nextgen.thermal_state == 3);
    CHECK(p7.nextgen.thermal_action == 2); // AdmissionAction::Deny
    CHECK(p7.nextgen.thermal_slots == 0u);
    CHECK(p7.nextgen.thermal_reason == "DENY:thermal-policy");
    CHECK(verify_nextgen_receipt(p7));

    // Recovery is bounded to one state per cooldown window.
    const auto p8 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 50.0, 66000u));
    CHECK(p8.admitted && p8.effective_parallel_cap == 2u);
    CHECK(p8.nextgen.thermal_state == 2);

    const auto p9 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 50.0, 97000u));
    CHECK(p9.admitted && p9.effective_parallel_cap == 4u);
    CHECK(p9.nextgen.thermal_state == 1);

    const auto p10 = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 50.0, 128000u));
    CHECK(p10.admitted && p10.effective_parallel_cap == 8u);
    CHECK(p10.nextgen.thermal_state == 0);
}

// ---------------------------------------------------------------------------
// 5. Thermal fail-closed: missing/unreadable/non-finite/invalid sensors and
//    timestamp regressions yield typed NODATA with zero admissions.
// ---------------------------------------------------------------------------
void test_thermal_fail_closed() {
    std::printf("[TEST] thermal_fail_closed\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram = 8ULL * kGiB;
    const uint32_t ctx = 4096u;

    auto fresh = [&cfg](VulkanContinuousScheduler& s) {
        CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, true, false, false}));
    };

    auto expect_refusal = [&](VulkanContinuousScheduler& s, const NextgenTickInput& in,
                              const char* reason) {
        const ScheduleTickPlan p = s.plan_tick(weights, vram, ctx, 12u, in);
        CHECK(!p.admitted);
        CHECK_MSG(p.refusal_reason == reason,
                  std::string("expected ") + reason + " got " + p.refusal_reason);
        CHECK(p.effective_parallel_cap == 0u);
        CHECK(p.active_decode_ids.empty());
        CHECK(p.nextgen.enabled);
    };

    {   // No thermal telemetry at all.
        VulkanContinuousScheduler s(cfg);
        fresh(s);
        expect_refusal(s, NextgenTickInput{}, "NODATA:sensors-unreadable");
    }
    {   // GPU sensor explicitly unreadable.
        VulkanContinuousScheduler s(cfg);
        fresh(s);
        NextgenTickInput in = thermal_input(45.0, 50.0, 1000u);
        in.gpu_temp_readable = false;
        expect_refusal(s, in, "NODATA:sensors-unreadable");
    }
    {   // Non-finite sensor value.
        VulkanContinuousScheduler s(cfg);
        fresh(s);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        expect_refusal(s, thermal_input(45.0, nan, 1000u), "NODATA:nonfinite-reading");
    }
    {   // Out-of-domain sensor value.
        VulkanContinuousScheduler s(cfg);
        fresh(s);
        expect_refusal(s, thermal_input(45.0, 300.0, 1000u), "NODATA:invalid-reading");
    }
    {   // Unknown throttle flag bit.
        VulkanContinuousScheduler s(cfg);
        fresh(s);
        NextgenTickInput in = thermal_input(45.0, 50.0, 1000u);
        in.throttle_flags = 1u << 20u;
        expect_refusal(s, in, "NODATA:invalid-reading");
    }
    {   // Timestamp regression against the last accepted reading.
        VulkanContinuousScheduler s(cfg);
        fresh(s);
        const auto ok = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 50.0, 5000u));
        CHECK(ok.admitted);
        expect_refusal(s, thermal_input(45.0, 50.0, 1000u), "NODATA:timestamp-regression");
    }
}

// ---------------------------------------------------------------------------
// 6. Sleep/quiet-hours precedence over the next-generation path.
// ---------------------------------------------------------------------------
void test_quiet_hours_precedence() {
    std::printf("[TEST] quiet_hours_precedence\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    ScopedEnv sleep_start("CYBER_LLAMA_SLEEP_START");
    ScopedEnv sleep_end("CYBER_LLAMA_SLEEP_END");
    ScopedEnv allow("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");
    sleep_start.set(nullptr);
    sleep_end.set(nullptr);
    allow.set(nullptr);

    SchedulerConfig cfg;
    cfg.force_allow_quiet_hours = false;
    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram = 8ULL * kGiB;
    const uint32_t ctx = 4096u;

    {   // Quiet hour wins over thermal/planner, even with missing sensors.
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, true, false, false}));
        const auto p = s.plan_tick(weights, vram, ctx, 3u, thermal_input(45.0, 50.0, 1000u));
        CHECK(!p.admitted);
        CHECK(p.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");
        CHECK(p.effective_parallel_cap == 0u);
        CHECK(!p.nextgen.enabled); // legacy gate returned before the nextgen path
    }
    {   // Quiet hour wins over an unreadable thermal reading too.
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, true, false, false}));
        const auto p = s.plan_tick(weights, vram, ctx, 3u, NextgenTickInput{});
        CHECK(!p.admitted);
        CHECK(p.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");
    }
    {   // Explicit config override admits the quiet tick into the nextgen path.
        SchedulerConfig forced = cfg;
        forced.force_allow_quiet_hours = true;
        VulkanContinuousScheduler s(forced);
        CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, true, false, false}));
        const auto p = s.plan_tick(weights, vram, ctx, 3u, thermal_input(45.0, 50.0, 1000u));
        CHECK(p.admitted);
        CHECK(p.refusal_reason.empty());
        CHECK(p.nextgen.enabled);
        CHECK(p.nextgen.thermal_state == 0);
    }
    {   // Env one-shot override.
        allow.set("1");
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, true, false, false}));
        const auto p = s.plan_tick(weights, vram, ctx, 3u, thermal_input(45.0, 50.0, 1000u));
        CHECK(p.admitted);
        CHECK(p.nextgen.enabled);
        allow.set(nullptr);
    }
    {   // Dev-mode env override.
        dev.set("1");
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, true, false, false}));
        const auto p = s.plan_tick(weights, vram, ctx, 3u, thermal_input(45.0, 50.0, 1000u));
        CHECK(p.admitted);
        CHECK(p.nextgen.enabled);
        dev.set(nullptr);
    }
    {   // Invalid sleep env fails closed even with the gate on and override set.
        allow.set("1");
        sleep_start.set("99");
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "A", 64u, 64u, 10u, 0u, true, false, false}));
        const auto p = s.plan_tick(weights, vram, ctx, 12u, thermal_input(45.0, 50.0, 1000u));
        CHECK(!p.admitted);
        CHECK(p.refusal_reason == "NODATA:invalid-sleep-start-hour");
        CHECK(!p.nextgen.enabled);
        sleep_start.set(nullptr);
        allow.set(nullptr);
    }
}

// ---------------------------------------------------------------------------
// 7. Prefix affinity and cap ladder are preserved on the next-generation path.
// ---------------------------------------------------------------------------
void test_prefix_affinity_preserved() {
    std::printf("[TEST] prefix_affinity_preserved\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    VulkanContinuousScheduler s(cfg);
    CHECK(s.enqueue({1u, "B", 64u, 64u, 2u, 0u, true, false, false}));
    CHECK(s.enqueue({2u, "B", 64u, 64u, 2u, 0u, false, false, false}));
    CHECK(s.enqueue({10u, "A", 64u, 64u, 2u, 0u, false, false, false}));
    CHECK(s.enqueue({11u, "A", 64u, 64u, 2u, 0u, false, false, false}));
    CHECK(s.enqueue({12u, "A", 64u, 64u, 2u, 0u, false, false, false}));

    const auto p = s.plan_tick(2ULL * kGiB, 8ULL * kGiB, 4096u, 14u, thermal_input(45.0, 50.0, 1000u));
    CHECK(p.admitted);
    CHECK(p.effective_parallel_cap == 8u);
    CHECK(p.chosen_prefix_hash == "A");
    CHECK(contains_id(p.active_decode_ids, 10u));
    CHECK(contains_id(p.active_decode_ids, 11u));
    CHECK(contains_id(p.active_decode_ids, 12u));
    CHECK(contains_id(p.active_decode_ids, 1u)); // interactive B not starved
    CHECK(!contains_id(p.active_decode_ids, 2u));
    CHECK(p.queued_count == 1u);
}

// ---------------------------------------------------------------------------
// 8. Plasma/floquet hints: subharmonic prefill cadence + bounded mirror.
// ---------------------------------------------------------------------------
void test_plasma_floquet_hints() {
    std::printf("[TEST] plasma_floquet_hints\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.chunk_prefill_tokens = 512u;
    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram = 8ULL * kGiB;
    const uint32_t ctx = 4096u;

    {   // Background prefill runs on the k=2 subharmonic cadence: one chunk
        // every k*period = 4 ticks, while decode is never gated.
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "dec", 64u, 64u, 100u, 0u, false, false, false}));
        CHECK(s.enqueue({2u, "bg", 10000u, 0u, 4u, 0u, false, false, false}));
        uint32_t chunks = 0u;
        uint32_t cadence_gated_ticks = 0u;
        uint32_t plasma_slots_seen = 0u;
        double floquet_r_seen = 0.0;
        for (uint32_t t = 0u; t < 12u; ++t) {
            const auto p = s.plan_tick(weights, vram, ctx, 12u,
                                      thermal_input(45.0, 50.0, 1000u + 1000u * t));
            CHECK(p.admitted);
            CHECK_MSG(contains_id(p.active_decode_ids, 1u), "decode must never be cadence-gated");
            plasma_slots_seen = std::max(plasma_slots_seen, p.nextgen.plasma_slots);
            floquet_r_seen = std::max(floquet_r_seen, p.nextgen.floquet_order_parameter);
            if (p.nextgen.prefill_cadence_gated) {
                CHECK(p.prefill_chunk_tokens == 0u);
                ++cadence_gated_ticks;
            }
            if (p.prefill_chunk_tokens > 0u) {
                ++chunks;
                CHECK(p.prefill_chunk_req_id == 2u);
                CHECK(p.prefill_chunk_tokens == 512u);
                s.mark_prefill_done(p.prefill_chunk_req_id, p.prefill_chunk_tokens);
            }
        }
        CHECK_MSG(chunks == 3u, "12 ticks at k=2/period 2 => 3 background prefill chunks");
        CHECK(cadence_gated_ticks > 0u);
        CHECK(plasma_slots_seen > 0u);
        CHECK(floquet_r_seen > 0.99);
    }
    {   // Interactive prefill is fundamental cadence (k=1): every tick.
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "int", 10000u, 0u, 4u, 0u, true, false, false}));
        uint32_t chunks = 0u;
        for (uint32_t t = 0u; t < 3u; ++t) {
            const auto p = s.plan_tick(weights, vram, ctx, 12u,
                                      thermal_input(45.0, 50.0, 1000u + 1000u * t));
            CHECK(p.admitted);
            CHECK(!p.nextgen.prefill_cadence_gated);
            if (p.prefill_chunk_tokens > 0u) {
                ++chunks;
                s.mark_prefill_done(p.prefill_chunk_req_id, p.prefill_chunk_tokens);
            }
        }
        CHECK(chunks == 3u);
    }
}

// ---------------------------------------------------------------------------
// 9. Composite receipt determinism and tamper detection.
// ---------------------------------------------------------------------------
void test_receipt_determinism_and_tamper() {
    std::printf("[TEST] receipt_determinism_and_tamper\n");
    ScopedEnv gate("CYBER_LLAMA_NEXTGEN_SCHED");
    ScopedEnv dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    gate.set("1");
    dev.set(nullptr);
    dev_file.set("/tmp/opencode/r217/dev_mode_absent");

    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;

    auto run = [&cfg]() {
        VulkanContinuousScheduler s(cfg);
        CHECK(s.enqueue({1u, "A", 64u, 64u, 100u, 0u, true, false, false}));
        CHECK(s.enqueue({2u, "A", 64u, 64u, 100u, 0u, false, false, false}));
        return s.plan_tick(2ULL * kGiB, 8ULL * kGiB, 4096u, 12u, thermal_input(45.0, 50.0, 1000u));
    };

    const ScheduleTickPlan a = run();
    const ScheduleTickPlan b = run();
    CHECK(a.nextgen.receipt_sha256 == b.nextgen.receipt_sha256);
    CHECK(legacy(a) == legacy(b));
    CHECK(verify_nextgen_receipt(a));

    ScheduleTickPlan tampered_cap = a;
    tampered_cap.nextgen.planner_cap += 1u;
    CHECK(!verify_nextgen_receipt(tampered_cap));

    ScheduleTickPlan tampered_thermal = a;
    tampered_thermal.nextgen.thermal_slots += 1u;
    CHECK(!verify_nextgen_receipt(tampered_thermal));

    ScheduleTickPlan tampered_reason = a;
    tampered_reason.nextgen.thermal_reason += "x";
    CHECK(!verify_nextgen_receipt(tampered_reason));

    ScheduleTickPlan gate_off;
    CHECK(!verify_nextgen_receipt(gate_off));
}

} // namespace

int main() {
    test_default_off_parity();
    test_planner_cap_and_adaptive_hint();
    test_planner_over_budget_refusal();
    test_thermal_throttle_and_deny();
    test_thermal_fail_closed();
    test_quiet_hours_precedence();
    test_prefix_affinity_preserved();
    test_plasma_floquet_hints();
    test_receipt_determinism_and_tamper();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return (g_tr.failed == 0) ? 0 : 1;
}
