// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module vulkan_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit + differential + metamorphic test suite for
// cyber_llama::sched::VulkanContinuousScheduler.
// Zero external test framework dependencies.

#include "cyber_llama/vulkan_scheduler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using cyber_llama::sched::ScheduleTickPlan;
using cyber_llama::sched::SchedulerConfig;
using cyber_llama::sched::SchedulerStats;
using cyber_llama::sched::SessionRequest;
using cyber_llama::sched::VulkanContinuousScheduler;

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

bool contains_id(const std::vector<uint64_t>& ids, uint64_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

// 1. Prefix-affinity grouping: mixed A/A/A/B/B must select A first for max fork reuse,
//    then shift cleanly to B once A drains. Tie-breakers: interactive, then earliest req_id.
void test_prefix_affinity_and_tiebreakers() {
    std::printf("[TEST] prefix_affinity_and_tiebreakers\n");
    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.kv_bytes_per_token    = 512ULL;
    VulkanContinuousScheduler sched(cfg);

    // Enqueue mixed prefixes: 3 x "A" (req 10, 11, 12) and 2 x "B" (req 1, 2).
    // Even though "B" has earlier req_ids and an interactive session, "A" has higher count (3 > 2).
    std::string err;
    CHECK(sched.enqueue({1u,  "B", 64u, 64u, 2u, 0u, true,  false, false}, &err));
    CHECK(sched.enqueue({2u,  "B", 64u, 64u, 2u, 0u, false, false, false}, &err));
    CHECK(sched.enqueue({10u, "A", 64u, 64u, 2u, 0u, false, false, false}, &err));
    CHECK(sched.enqueue({11u, "A", 64u, 64u, 2u, 0u, false, false, false}, &err));
    CHECK(sched.enqueue({12u, "A", 64u, 64u, 2u, 0u, false, false, false}, &err));

    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram    = 8ULL * kGiB;
    const uint32_t ctx     = 4096u;

    const auto p1 = sched.plan_tick(weights, vram, ctx, 14u);
    CHECK(p1.admitted);
    CHECK(p1.refusal_reason.empty());
    CHECK(p1.effective_parallel_cap == 8u);
    CHECK_MSG(p1.chosen_prefix_hash == "A", "prefix A (count=3) must beat B (count=2)");
    CHECK(contains_id(p1.active_decode_ids, 10u));
    CHECK(contains_id(p1.active_decode_ids, 11u));
    CHECK(contains_id(p1.active_decode_ids, 12u));
    // Interactive req 1 in B must also proceed without starving behind non-interactive A.
    CHECK(contains_id(p1.active_decode_ids, 1u));
    // Non-interactive req 2 in B stays queued so the non-interactive batch stays prefix-pure.
    CHECK(!contains_id(p1.active_decode_ids, 2u));
    CHECK(p1.queued_count == 1u);
    CHECK(p1.completed_count == 0u);

    // Complete A sessions in 2 decode steps; B (req 2) should then become the chosen prefix.
    sched.mark_decode_step(p1.active_decode_ids);
    const auto p2 = sched.plan_tick(weights, vram, ctx, 14u);
    CHECK(p2.chosen_prefix_hash == "A");
    sched.mark_decode_step(p2.active_decode_ids);

    const auto p3 = sched.plan_tick(weights, vram, ctx, 14u);
    CHECK(p3.admitted);
    CHECK_MSG(p3.chosen_prefix_hash == "B", "once A completes, scheduler must switch to B");
    CHECK(p3.active_decode_ids.size() == 1u);
    CHECK(p3.active_decode_ids[0] == 2u);
    CHECK(p3.completed_count == 4u);
    CHECK(p3.queued_count == 0u);

    // Tie-breaker 1: equal count (2 vs 2) -> interactive wins over non-interactive.
    VulkanContinuousScheduler tie_interactive(cfg);
    CHECK(tie_interactive.enqueue({1u, "X", 32u, 32u, 4u, 0u, false, false, false}));
    CHECK(tie_interactive.enqueue({2u, "X", 32u, 32u, 4u, 0u, false, false, false}));
    CHECK(tie_interactive.enqueue({50u, "Y", 32u, 32u, 4u, 0u, true,  false, false}));
    CHECK(tie_interactive.enqueue({51u, "Y", 32u, 32u, 4u, 0u, false, false, false}));
    const auto pt1 = tie_interactive.plan_tick(weights, vram, ctx, 12u);
    CHECK(pt1.admitted);
    CHECK_MSG(pt1.chosen_prefix_hash == "Y", "equal count must prefer interactive group");

    // Tie-breaker 2: equal count & both non-interactive -> earliest req_id wins.
    VulkanContinuousScheduler tie_oldest(cfg);
    CHECK(tie_oldest.enqueue({20u, "P", 32u, 32u, 4u, 0u, false, false, false}));
    CHECK(tie_oldest.enqueue({21u, "P", 32u, 32u, 4u, 0u, false, false, false}));
    CHECK(tie_oldest.enqueue({5u,  "Q", 32u, 32u, 4u, 0u, false, false, false}));
    CHECK(tie_oldest.enqueue({30u, "Q", 32u, 32u, 4u, 0u, false, false, false}));
    const auto pt2 = tie_oldest.plan_tick(weights, vram, ctx, 12u);
    CHECK(pt2.admitted);
    CHECK_MSG(pt2.chosen_prefix_hash == "Q", "equal count and priority must prefer earliest req_id");
}

// 2. Live VRAM pressure down-dialing: 8 -> 4 -> 2 -> 1 -> 0 refusal, plus differential knob sensitivity.
void test_vram_pressure_downdial() {
    std::printf("[TEST] vram_pressure_downdial\n");
    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.vram_headroom_bytes   = 512ULL * kMiB;
    cfg.vram_usable_fraction  = 0.88;
    cfg.kv_bytes_per_token    = 512ULL;
    VulkanContinuousScheduler sched(cfg);

    // Enqueue 8 ready-to-decode sessions with the same prefix.
    for (uint64_t id = 1u; id <= 8u; ++id) {
        CHECK(sched.enqueue({id, "shared", 64u, 64u, 100u, 0u, false, false, false}));
    }

    // With ctx = 131072 (128K) and kv_bytes_per_token = 512, each slot = 64 MiB.
    // Model weights = 4096 MiB.
    const uint32_t ctx     = 131072u;
    const uint64_t slot    = 64ULL * kMiB;
    const uint64_t weights = 4096ULL * kMiB;

    // Helper: pick free VRAM so usable_vram = min(0.88*free, free-512MiB) == target_usable.
    // When free > 4267 MiB, 0.88*free < free-512MiB; adding 512 MiB ensures headroom binds first below that.
    auto free_for_usable = [&](uint64_t target_usable) -> uint64_t {
        // Invert 0.88 * free >= target_usable and free - 512 MiB >= target_usable cleanly.
        const uint64_t by_headroom = target_usable + cfg.vram_headroom_bytes;
        const uint64_t by_frac     = static_cast<uint64_t>(
            static_cast<long double>(target_usable) / 0.88L) + 1ULL;
        return std::max(by_headroom, by_frac);
    };

    const uint64_t vram_8 = free_for_usable(weights + 8ULL * slot);
    const uint64_t vram_4 = free_for_usable(weights + 4ULL * slot);
    const uint64_t vram_2 = free_for_usable(weights + 2ULL * slot);
    const uint64_t vram_1 = free_for_usable(weights + 1ULL * slot);
    const uint64_t vram_0 = free_for_usable(weights + slot / 2ULL);

    CHECK(sched.compute_parallel_cap(weights, vram_8, ctx) == 8u);
    CHECK(sched.compute_parallel_cap(weights, vram_4, ctx) == 4u);
    CHECK(sched.compute_parallel_cap(weights, vram_2, ctx) == 2u);
    CHECK(sched.compute_parallel_cap(weights, vram_1, ctx) == 1u);
    CHECK(sched.compute_parallel_cap(weights, vram_0, ctx) == 0u);

    // Non-power-of-two raw slot counts must round down to {8, 4, 2, 1}.
    CHECK(sched.compute_parallel_cap(weights, free_for_usable(weights + 7ULL * slot), ctx) == 4u);
    CHECK(sched.compute_parallel_cap(weights, free_for_usable(weights + 3ULL * slot), ctx) == 2u);

    // Drive plan_tick through 8 -> 4 -> 2 -> 1 -> 0 refusal -> recovery back to 4.
    const auto p8 = sched.plan_tick(weights, vram_8, ctx, 12u);
    CHECK(p8.admitted && p8.effective_parallel_cap == 8u && p8.active_decode_ids.size() == 8u && p8.queued_count == 0u);

    const auto p4 = sched.plan_tick(weights, vram_4, ctx, 12u);
    CHECK(p4.admitted && p4.effective_parallel_cap == 4u && p4.active_decode_ids.size() == 4u && p4.queued_count == 4u);

    const auto p2 = sched.plan_tick(weights, vram_2, ctx, 12u);
    CHECK(p2.admitted && p2.effective_parallel_cap == 2u && p2.active_decode_ids.size() == 2u && p2.queued_count == 6u);

    const auto p1 = sched.plan_tick(weights, vram_1, ctx, 12u);
    CHECK(p1.admitted && p1.effective_parallel_cap == 1u && p1.active_decode_ids.size() == 1u && p1.queued_count == 7u);

    const auto p0 = sched.plan_tick(weights, vram_0, ctx, 12u);
    CHECK(!p0.admitted);
    CHECK(p0.effective_parallel_cap == 0u);
    CHECK(p0.refusal_reason == "NODATA:vram-exhausted");
    CHECK(p0.active_decode_ids.empty());
    CHECK(p0.queued_count == 8u);

    const auto p_rec = sched.plan_tick(weights, vram_4, ctx, 12u);
    CHECK(p_rec.admitted && p_rec.effective_parallel_cap == 4u && p_rec.active_decode_ids.size() == 4u);

    // Differential knob check: lowering max_parallel_sessions from 8 -> 2 moves cap output.
    SchedulerConfig cfg_cap2 = cfg;
    cfg_cap2.max_parallel_sessions = 2u;
    VulkanContinuousScheduler sched_cap2(cfg_cap2);
    CHECK(sched_cap2.compute_parallel_cap(weights, vram_8, ctx) == 2u);

    // Differential knob check: raising headroom moves cap down.
    SchedulerConfig cfg_big_headroom = cfg;
    cfg_big_headroom.vram_headroom_bytes = 2048ULL * kMiB;
    VulkanContinuousScheduler sched_big_hr(cfg_big_headroom);
    CHECK(sched_big_hr.compute_parallel_cap(weights, vram_8, ctx) < 8u);

    // Differential knob check: lowering usable fraction moves cap down.
    SchedulerConfig cfg_low_frac = cfg;
    cfg_low_frac.vram_usable_fraction = 0.70;
    VulkanContinuousScheduler sched_low_frac(cfg_low_frac);
    CHECK(sched_low_frac.compute_parallel_cap(weights, vram_8, ctx) < 8u);
}

// 3. 65K chunked-prefill + interactive decode interleaving fairness test.
void test_65k_prefill_decode_interleaving() {
    std::printf("[TEST] 65k_prefill_decode_interleaving\n");
    SchedulerConfig cfg;
    cfg.chunk_prefill_tokens = 512u;
    VulkanContinuousScheduler sched(cfg);

    // Interactive chat session already prefilled, decoding 150 tokens.
    CHECK(sched.enqueue({1u, "chat", 128u, 128u, 150u, 0u, true, false, false}));
    // Background 65K (65536 tok) repo ingestion session needing 128 x 512-tok prefill chunks.
    CHECK(sched.enqueue({2u, "repo", 65536u, 0u, 4u, 0u, false, false, false}));

    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram    = 8ULL * kGiB;
    const uint32_t ctx     = 65536u;

    uint32_t interactive_ticks = 0u;
    uint32_t prefill_total     = 0u;
    uint32_t max_chunk_seen    = 0u;

    for (uint32_t t = 0u; t < 128u; ++t) {
        const auto plan = sched.plan_tick(weights, vram, ctx, 15u);
        CHECK(plan.admitted);
        CHECK_MSG(contains_id(plan.active_decode_ids, 1u),
                  "interactive decode must proceed on every tick during 65K prefill");
        CHECK(plan.prefill_chunk_req_id == 2u);
        CHECK(plan.prefill_chunk_tokens == 512u);

        ++interactive_ticks;
        prefill_total += plan.prefill_chunk_tokens;
        max_chunk_seen = std::max(max_chunk_seen, plan.prefill_chunk_tokens);

        sched.mark_decode_step(plan.active_decode_ids);
        sched.mark_prefill_done(plan.prefill_chunk_req_id, plan.prefill_chunk_tokens);
    }

    CHECK(interactive_ticks == 128u);
    CHECK(prefill_total == 65536u);
    CHECK(max_chunk_seen == 512u);

    // Tick 129: session 2 finished prefill and joins session 1 in batched decode.
    const auto p_joined = sched.plan_tick(weights, vram, ctx, 15u);
    CHECK(p_joined.admitted);
    CHECK(p_joined.prefill_chunk_req_id == 0u);
    CHECK(p_joined.prefill_chunk_tokens == 0u);
    CHECK(contains_id(p_joined.active_decode_ids, 1u));
    CHECK(contains_id(p_joined.active_decode_ids, 2u));

    // Differential check: chunk_prefill_tokens = 256 strictly caps micro-chunk to 256.
    SchedulerConfig cfg256 = cfg;
    cfg256.chunk_prefill_tokens = 256u;
    VulkanContinuousScheduler sched256(cfg256);
    CHECK(sched256.enqueue({1u, "repo", 600u, 0u, 4u, 0u, false, false, false}));
    const auto pc1 = sched256.plan_tick(weights, vram, ctx, 15u);
    CHECK(pc1.prefill_chunk_tokens == 256u);
    sched256.mark_prefill_done(1u, 256u);
    const auto pc2 = sched256.plan_tick(weights, vram, ctx, 15u);
    CHECK(pc2.prefill_chunk_tokens == 256u);
    sched256.mark_prefill_done(1u, 256u);
    const auto pc3 = sched256.plan_tick(weights, vram, ctx, 15u);
    CHECK(pc3.prefill_chunk_tokens == 88u); // final tail chunk
}

// 4. Quiet-hours guard: 21 refused, 3 refused, 9 allowed, force_allow_quiet_hours overrides.
void test_quiet_hours_guard() {
    std::printf("[TEST] quiet_hours_guard\n");
    // Isolate from any host dev-mode toggle state file.
    setenv("CYBER_LLAMA_DEV_MODE_FILE", "/tmp/opencode/cyber_llama_sched_dev_mode_absent", 1);
    unsetenv("CYBER_LLAMA_DEV_MODE");
    SchedulerConfig cfg;
    cfg.quiet_start_hour        = 21u;
    cfg.quiet_end_hour          = 9u;
    cfg.force_allow_quiet_hours = false;
    VulkanContinuousScheduler sched(cfg);

    CHECK(sched.enqueue({1u, "p", 32u, 32u, 8u, 0u, true, false, false}));

    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram    = 8ULL * kGiB;
    const uint32_t ctx     = 4096u;

    CHECK(sched.is_quiet_hours(21u));
    CHECK(sched.is_quiet_hours(23u));
    CHECK(sched.is_quiet_hours(0u));
    CHECK(sched.is_quiet_hours(3u));
    CHECK(!sched.is_quiet_hours(9u));
    CHECK(!sched.is_quiet_hours(12u));
    CHECK(!sched.is_quiet_hours(20u));

    const auto p21 = sched.plan_tick(weights, vram, ctx, 21u);
    CHECK(!p21.admitted);
    CHECK(p21.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");
    CHECK(p21.effective_parallel_cap == 0u);
    CHECK(p21.active_decode_ids.empty());
    CHECK(p21.queued_count == 1u);

    const auto p3 = sched.plan_tick(weights, vram, ctx, 3u);
    CHECK(!p3.admitted);
    CHECK(p3.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");

    const auto p9 = sched.plan_tick(weights, vram, ctx, 9u);
    CHECK(p9.admitted);
    CHECK(p9.refusal_reason.empty());
    CHECK(contains_id(p9.active_decode_ids, 1u));

    // Differential knob flip: force_allow_quiet_hours=true overrides 21 and 3.
    SchedulerConfig forced = cfg;
    forced.force_allow_quiet_hours = true;
    VulkanContinuousScheduler sched_forced(forced);
    CHECK(sched_forced.enqueue({1u, "p", 32u, 32u, 8u, 0u, true, false, false}));
    const auto pf21 = sched_forced.plan_tick(weights, vram, ctx, 21u);
    const auto pf3  = sched_forced.plan_tick(weights, vram, ctx, 3u);
    CHECK(pf21.admitted && pf21.refusal_reason.empty());
    CHECK(pf3.admitted && pf3.refusal_reason.empty());

    // Quiet-hours dev-mode on/off toggle (env) admits quiet ticks without force flag.
    {
        const char * old_dev = std::getenv("CYBER_LLAMA_DEV_MODE");
        const char * old_file = std::getenv("CYBER_LLAMA_DEV_MODE_FILE");
        const std::string saved_dev = old_dev ? old_dev : "";
        const std::string saved_file = old_file ? old_file : "";
        const bool had_dev = old_dev != nullptr;
        const bool had_file = old_file != nullptr;

        unsetenv("CYBER_LLAMA_DEV_MODE");
        setenv("CYBER_LLAMA_DEV_MODE_FILE", "/tmp/opencode/cyber_llama_sched_dev_mode_absent", 1);
        VulkanContinuousScheduler sched_off(cfg);
        CHECK(sched_off.enqueue({7u, "p", 32u, 32u, 8u, 0u, true, false, false}));
        const auto poff = sched_off.plan_tick(weights, vram, ctx, 3u);
        CHECK(!poff.admitted);
        CHECK(poff.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");

        setenv("CYBER_LLAMA_DEV_MODE", "1", 1);
        VulkanContinuousScheduler sched_dev(cfg);
        CHECK(sched_dev.enqueue({8u, "p", 32u, 32u, 8u, 0u, true, false, false}));
        const auto pdev = sched_dev.plan_tick(weights, vram, ctx, 3u);
        CHECK(pdev.admitted && pdev.refusal_reason.empty());

        setenv("CYBER_LLAMA_DEV_MODE", "0", 1);
        VulkanContinuousScheduler sched_forced_off(cfg);
        CHECK(sched_forced_off.enqueue({9u, "p", 32u, 32u, 8u, 0u, true, false, false}));
        const auto poff2 = sched_forced_off.plan_tick(weights, vram, ctx, 3u);
        CHECK(!poff2.admitted);

        if (had_dev) { setenv("CYBER_LLAMA_DEV_MODE", saved_dev.c_str(), 1); } else { unsetenv("CYBER_LLAMA_DEV_MODE"); }
        if (had_file) { setenv("CYBER_LLAMA_DEV_MODE_FILE", saved_file.c_str(), 1); } else { unsetenv("CYBER_LLAMA_DEV_MODE_FILE"); }
    }

    // Non-wrapping daytime window [9, 17) and empty window [12, 12).
    SchedulerConfig day_cfg;
    day_cfg.quiet_start_hour = 9u;
    day_cfg.quiet_end_hour   = 17u;
    VulkanContinuousScheduler day_sched(day_cfg);
    CHECK(!day_sched.is_quiet_hours(8u));
    CHECK(day_sched.is_quiet_hours(9u));
    CHECK(day_sched.is_quiet_hours(16u));
    CHECK(!day_sched.is_quiet_hours(17u));

    SchedulerConfig empty_cfg;
    empty_cfg.quiet_start_hour = 12u;
    empty_cfg.quiet_end_hour   = 12u;
    VulkanContinuousScheduler empty_sched(empty_cfg);
    CHECK(!empty_sched.is_quiet_hours(12u));
}

// 5. Fail-closed validation, clamping, and receipt accounting.
void test_fail_closed_and_accounting() {
    std::printf("[TEST] fail_closed_and_accounting\n");
    SchedulerConfig cfg;
    VulkanContinuousScheduler sched(cfg);

    std::string err;
    CHECK(!sched.enqueue({0u, "a", 10u, 0u, 10u, 0u, false, false, false}, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!sched.enqueue({1u, "a", 10u, 0u, 10u, 0u, false, false, true}, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!sched.enqueue({1u, "a", 10u, 11u, 10u, 0u, false, false, false}, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!sched.enqueue({1u, "a", 10u, 10u, 10u, 10u, false, false, false}, &err));
    CHECK(!err.empty());

    CHECK(sched.enqueue({42u, "z", 100u, 0u, 2u, 0u, true, false, false}));
    err.clear();
    CHECK(!sched.enqueue({42u, "z", 100u, 0u, 2u, 0u, true, false, false}, &err));
    CHECK(!err.empty());

    // Fail-closed VRAM checks.
    CHECK(sched.compute_parallel_cap(2ULL * kGiB, 0u, 4096u) == 0u);
    CHECK(sched.compute_parallel_cap(2ULL * kGiB, 8ULL * kGiB, 0u) == 0u);
    CHECK(sched.compute_parallel_cap(2ULL * kGiB, 256ULL * kMiB, 4096u) == 0u);

    SchedulerConfig nan_cfg;
    nan_cfg.vram_usable_fraction = std::numeric_limits<double>::quiet_NaN();
    VulkanContinuousScheduler nan_sched(nan_cfg);
    CHECK(nan_sched.compute_parallel_cap(2ULL * kGiB, 8ULL * kGiB, 4096u) == 0u);

    // Calling mark_decode_step before prefill finishes must NOT advance decoded_tokens.
    sched.mark_decode_step({42u});
    CHECK(sched.stats().total_decode_steps_dispatched == 0u);

    // Over-reported prefill tokens must clamp to prompt_tokens (100).
    sched.mark_prefill_done(42u, 999u);
    CHECK(sched.stats().total_prefill_tokens_dispatched == 100u);

    // Quiet-hours + VRAM refusal counters track accurately.
    (void)sched.plan_tick(2ULL * kGiB, 8ULL * kGiB, 4096u, 22u);
    (void)sched.plan_tick(9ULL * kGiB, 8ULL * kGiB, 4096u, 12u);
    const auto p_ok = sched.plan_tick(2ULL * kGiB, 8ULL * kGiB, 4096u, 12u);
    CHECK(p_ok.admitted);
    sched.mark_decode_step(p_ok.active_decode_ids);
    sched.mark_decode_step(p_ok.active_decode_ids);

    // Empty queue after completion still returns admitted=true with zero work.
    const auto p_empty = sched.plan_tick(2ULL * kGiB, 8ULL * kGiB, 4096u, 12u);
    CHECK(p_empty.admitted && p_empty.active_decode_ids.empty() && p_empty.prefill_chunk_req_id == 0u);
    CHECK(p_empty.queued_count == 0u && p_empty.completed_count == 1u);

    const SchedulerStats st = sched.stats();
    CHECK(st.ticks_planned == 4u);
    CHECK(st.ticks_admitted == 2u);
    CHECK(st.ticks_refused_quiet_hours == 1u);
    CHECK(st.ticks_refused_vram == 1u);
    CHECK(st.total_enqueued == 1u);
    CHECK(st.total_completed == 1u);
    CHECK(st.total_decode_steps_dispatched == 2u);
    CHECK(st.total_prefill_tokens_dispatched == 100u);
    CHECK(st.active_sessions == 0u);
    CHECK(st.queued_sessions == 0u);
    CHECK(st.completed_sessions == 1u);
}

} // namespace

int main() {
    test_prefix_affinity_and_tiebreakers();
    test_vram_pressure_downdial();
    test_65k_prefill_decode_interleaving();
    test_quiet_hours_guard();
    test_fail_closed_and_accounting();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return (g_tr.failed == 0) ? 0 : 1;
}
