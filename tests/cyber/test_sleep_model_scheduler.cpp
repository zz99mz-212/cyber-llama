// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module sleep_model_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the Plan 46 REQ-CC-03 sleep gate across the
// scheduler and the native model-load policy.
//
// Part A (always runs): compiles against src/cyber/vulkan_scheduler.cpp and
// exercises VulkanContinuousScheduler::plan_tick()/is_quiet_hours() with the
// strict sleep env, one-shot override, dev-mode precedence, invalid env
// fail-closed reasons, zero-allocation quiet refusal, and preserved VRAM cap
// ladder + prefix affinity.
//
// Part B (optional, --lib <libllama.so>): dlopen()s the C ABI and checks that
// cyber_llama_check_sleep_window() applies the same env/precedence/invalid
// matrix (this is the exact policy called by llama_model::load_tensors()).
//
// Part C (optional, --lib <libllama.so> --model <model.gguf>): calls
// llama_model_load_from_file() with n_gpu_layers = 0 to verify the CPU-only
// local model load is refused with nullptr during quiet hours, allowed during
// the day, and allowed in quiet hours only with an explicit override/dev mode.
// Without --model, Part C reports NODATA:no-model-provided and is skipped.
//
// Determinism: every case pins environment variables through ScopedEnv and
// points CYBER_LLAMA_DEV_MODE_FILE at a scratch path, restoring on exit.

#include "cyber_llama/vulkan_scheduler.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "llama.h"

namespace {

using cyber_llama::sched::ScheduleTickPlan;
using cyber_llama::sched::SchedulerConfig;
using cyber_llama::sched::SchedulerStats;
using cyber_llama::sched::SessionRequest;
using cyber_llama::sched::VulkanContinuousScheduler;

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failed; \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

#define CHECK_STR(actual, expected) do { \
    ++g_checks; \
    if (std::strcmp((actual), (expected)) != 0) { \
        ++g_failed; \
        std::printf("FAIL %s:%d: expected \"%s\", got \"%s\"\n", \
                __FILE__, __LINE__, (expected), (actual)); \
    } \
} while (0)

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

struct ScopedEnv {
    explicit ScopedEnv(const char * name) : name_(name) {
        const char * cur = std::getenv(name);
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
    void set(const char * value) {
        if (value == nullptr) {
            unsetenv(name_);
        } else {
            setenv(name_, value, 1);
        }
    }
    const char * name_;
    bool had_ = false;
    std::string old_;
};

bool contains_id(const std::vector<uint64_t> & ids, uint64_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

// Fresh scheduler with one ready-to-decode interactive session.
VulkanContinuousScheduler make_sched(const SchedulerConfig & cfg, bool enqueue = true) {
    VulkanContinuousScheduler s(cfg);
    if (enqueue) {
        CHECK(s.enqueue({1u, "p", 32u, 32u, 8u, 0u, true, false, false}));
    }
    return s;
}

void check_quiet_refusal(const ScheduleTickPlan & p, uint32_t queued_expected = 1u) {
    CHECK(!p.admitted);
    CHECK(p.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");
    CHECK(p.effective_parallel_cap == 0u);
    CHECK(p.active_decode_ids.empty());
    CHECK(p.chosen_prefix_hash.empty());
    CHECK(p.prefill_chunk_req_id == 0u);
    CHECK(p.prefill_chunk_tokens == 0u);
    CHECK(p.queued_count == queued_expected);
}

struct SleepPolicy {
    using Fn = int32_t (*)(int32_t, int32_t, int32_t, int32_t *, int32_t *, char *, size_t);
    Fn fn = nullptr;
};

struct LlamaModelApi {
    using DefaultParamsFn = llama_model_params (*)();
    using LoadFn = llama_model * (*)(const char *, llama_model_params);
    using FreeFn = void (*)(llama_model *);
    DefaultParamsFn default_params = nullptr;
    LoadFn load = nullptr;
    FreeFn free_model = nullptr;
};

void reset_env(ScopedEnv & start, ScopedEnv & end, ScopedEnv & allow,
        ScopedEnv & dev, ScopedEnv & dev_file, const char * dev_path) {
    start.set(nullptr);
    end.set(nullptr);
    allow.set(nullptr);
    dev.set(nullptr);
    dev_file.set(dev_path);
}

void write_dev_file(const char * path, const char * line) {
    std::ofstream f(path, std::ios::trunc);
    f << line << "\n";
}

void test_scheduler_default_and_override(
        ScopedEnv & start, ScopedEnv & end, ScopedEnv & allow,
        ScopedEnv & dev, ScopedEnv & dev_file, const char * dev_path) {
    std::printf("[TEST] scheduler default window + overrides\n");
    reset_env(start, end, allow, dev, dev_file, dev_path);
    std::remove(dev_path);

    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram    = 8ULL * kGiB;
    const uint32_t ctx     = 4096u;

    // Default [21, 9): quiet hours refuse with zero allocation.
    for (uint32_t h : { 8u, 21u, 23u, 0u }) {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        CHECK(sched.is_quiet_hours(h));
        const auto p = sched.plan_tick(weights, vram, ctx, h);
        check_quiet_refusal(p);
        const SchedulerStats st = sched.stats();
        CHECK(st.active_sessions == 0u);
        CHECK(st.ticks_refused_quiet_hours == 1u);
        CHECK(st.total_decode_steps_dispatched == 0u);
        CHECK(st.total_prefill_tokens_dispatched == 0u);
    }

    // Daytime boundaries remain admitted.
    for (uint32_t h : { 9u, 20u }) {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        CHECK(!sched.is_quiet_hours(h));
        const auto p = sched.plan_tick(weights, vram, ctx, h);
        CHECK(p.admitted);
        CHECK(p.refusal_reason.empty());
        CHECK(p.effective_parallel_cap == 8u);
        CHECK(contains_id(p.active_decode_ids, 1u));
    }

    // Explicit force_allow_quiet_hours admits quiet hours.
    {
        SchedulerConfig cfg;
        cfg.force_allow_quiet_hours = true;
        VulkanContinuousScheduler sched = make_sched(cfg);
        for (uint32_t h : { 21u, 3u }) {
            const auto p = sched.plan_tick(weights, vram, ctx, h);
            CHECK(p.admitted && p.refusal_reason.empty());
        }
    }

    // CYBER_LLAMA_ALLOW_SLEEP_WINDOW: only exact "1" is an override.
    {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        allow.set("1");
        auto p = sched.plan_tick(weights, vram, ctx, 23u);
        CHECK(p.admitted && p.refusal_reason.empty());
        for (const char * not_override : { "0", "true", "yes", "on", "" }) {
            allow.set(not_override);
            VulkanContinuousScheduler s = make_sched(cfg);
            p = s.plan_tick(weights, vram, ctx, 23u);
            check_quiet_refusal(p);
        }
        allow.set(nullptr);
    }

    // Dev-mode precedence: env > file; explicit env=0 forces off; ON admits.
    write_dev_file(dev_path, "ON 2026-01-01T00:00:00Z unit-test");
    {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        auto p = sched.plan_tick(weights, vram, ctx, 23u);
        CHECK(p.admitted && p.refusal_reason.empty());

        dev.set("0");
        VulkanContinuousScheduler s_off = make_sched(cfg);
        p = s_off.plan_tick(weights, vram, ctx, 23u);
        check_quiet_refusal(p);

        // One-shot override still admits even when dev env explicitly forced off.
        allow.set("1");
        VulkanContinuousScheduler s_ov = make_sched(cfg);
        p = s_ov.plan_tick(weights, vram, ctx, 23u);
        CHECK(p.admitted && p.refusal_reason.empty());
        allow.set(nullptr);

        dev.set(nullptr);
    }
    write_dev_file(dev_path, "OFF 2026-01-01T00:05:00Z unit-test");
    {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        check_quiet_refusal(sched.plan_tick(weights, vram, ctx, 23u));

        for (const char * truthy : { "1", "on", "true", "yes", "YES" }) {
            dev.set(truthy);
            VulkanContinuousScheduler s = make_sched(cfg);
            auto p = s.plan_tick(weights, vram, ctx, 23u);
            CHECK(p.admitted && p.refusal_reason.empty());
        }
        dev.set("garbage");
        VulkanContinuousScheduler s_garbage = make_sched(cfg);
        check_quiet_refusal(s_garbage.plan_tick(weights, vram, ctx, 23u));
        dev.set(nullptr);
    }
    std::remove(dev_path);
}

void test_scheduler_window_env(
        ScopedEnv & start, ScopedEnv & end, ScopedEnv & allow,
        ScopedEnv & dev, ScopedEnv & dev_file, const char * dev_path) {
    std::printf("[TEST] scheduler window env + precedence\n");
    reset_env(start, end, allow, dev, dev_file, dev_path);
    std::remove(dev_path);

    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram    = 8ULL * kGiB;
    const uint32_t ctx     = 4096u;

    // Env START/END override the default [21, 9) window: [2, 6).
    start.set("2");
    end.set("6");
    {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        CHECK(sched.is_quiet_hours(4u));
        CHECK(!sched.is_quiet_hours(6u));
        CHECK(!sched.is_quiet_hours(1u));
        check_quiet_refusal(sched.plan_tick(weights, vram, ctx, 4u));
        auto p_ok = sched.plan_tick(weights, vram, ctx, 6u);
        CHECK(p_ok.admitted);
        p_ok = sched.plan_tick(weights, vram, ctx, 1u);
        CHECK(p_ok.admitted);
        p_ok = sched.plan_tick(weights, vram, ctx, 23u);
        CHECK(p_ok.admitted);
    }

    // start == end disables the window.
    start.set("4");
    end.set("4");
    {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        CHECK(!sched.is_quiet_hours(4u));
        CHECK(sched.plan_tick(weights, vram, ctx, 4u).admitted);
    }

    // Empty env values are treated as unset (default window applies).
    start.set("");
    end.set("");
    {
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        CHECK(sched.is_quiet_hours(22u));
        check_quiet_refusal(sched.plan_tick(weights, vram, ctx, 22u));
        CHECK(sched.plan_tick(weights, vram, ctx, 14u).admitted);
    }
    start.set(nullptr);
    end.set(nullptr);

    // Explicit non-default SchedulerConfig window wins over env (mirrors
    // explicit args > env > defaults in cyber_llama_check_sleep_window).
    {
        start.set("2");
        end.set("6");
        SchedulerConfig cfg;
        cfg.quiet_start_hour = 9u;
        cfg.quiet_end_hour   = 17u;
        VulkanContinuousScheduler sched = make_sched(cfg);
        CHECK(sched.is_quiet_hours(14u));
        CHECK(!sched.is_quiet_hours(4u));
        check_quiet_refusal(sched.plan_tick(weights, vram, ctx, 14u));
        CHECK(sched.plan_tick(weights, vram, ctx, 4u).admitted);

        // Even an invalid env does not override an explicit config window.
        start.set("99");
        VulkanContinuousScheduler sched2 = make_sched(cfg);
        check_quiet_refusal(sched2.plan_tick(weights, vram, ctx, 14u));
        CHECK(sched2.plan_tick(weights, vram, ctx, 4u).admitted);
        start.set(nullptr);
        end.set(nullptr);
    }
}

void test_scheduler_invalid_env(
        ScopedEnv & start, ScopedEnv & end, ScopedEnv & allow,
        ScopedEnv & dev, ScopedEnv & dev_file, const char * dev_path) {
    std::printf("[TEST] scheduler invalid sleep env fail-closed\n");
    reset_env(start, end, allow, dev, dev_file, dev_path);
    std::remove(dev_path);

    const uint64_t weights = 2ULL * kGiB;
    const uint64_t vram    = 8ULL * kGiB;
    const uint32_t ctx     = 4096u;

    const char * bad_hours[] = { "99", "24", "abc", "-1", " 5", "5x", "1.5", "+2" };
    for (const char * bad : bad_hours) {
        start.set(bad);
        SchedulerConfig cfg;
        VulkanContinuousScheduler sched = make_sched(cfg);
        // Hour 14 would be admitted outside a valid window; invalid env must
        // fail closed with a typed reason and zero allocation.
        CHECK(sched.is_quiet_hours(14u)); // fail-closed predicate
        const auto p = sched.plan_tick(weights, vram, ctx, 14u);
        CHECK(!p.admitted);
        CHECK_STR(p.refusal_reason.c_str(), "NODATA:invalid-sleep-start-hour");
        CHECK(p.effective_parallel_cap == 0u);
        CHECK(p.active_decode_ids.empty());
        CHECK(p.chosen_prefix_hash.empty());
        CHECK(p.prefill_chunk_req_id == 0u);
        CHECK(p.prefill_chunk_tokens == 0u);
        CHECK(p.queued_count == 1u);
        CHECK(sched.stats().active_sessions == 0u);

        // Invalid env is not rescued by ALLOW=1 or dev mode.
        allow.set("1");
        dev.set("1");
        VulkanContinuousScheduler sched_ov = make_sched(cfg);
        const auto p_ov = sched_ov.plan_tick(weights, vram, ctx, 14u);
        CHECK_STR(p_ov.refusal_reason.c_str(), "NODATA:invalid-sleep-start-hour");
        allow.set(nullptr);
        dev.set(nullptr);
        start.set(nullptr);

        end.set(bad);
        VulkanContinuousScheduler sched_end = make_sched(cfg);
        const auto p_end = sched_end.plan_tick(weights, vram, ctx, 14u);
        CHECK(!p_end.admitted);
        CHECK_STR(p_end.refusal_reason.c_str(), "NODATA:invalid-sleep-end-hour");
        CHECK(p_end.effective_parallel_cap == 0u);
        CHECK(p_end.active_decode_ids.empty());
        end.set(nullptr);
    }
    reset_env(start, end, allow, dev, dev_file, dev_path);
}

void test_scheduler_cap_and_affinity(
        ScopedEnv & start, ScopedEnv & end, ScopedEnv & allow,
        ScopedEnv & dev, ScopedEnv & dev_file, const char * dev_path) {
    std::printf("[TEST] scheduler cap ladder + prefix affinity preserved\n");
    reset_env(start, end, allow, dev, dev_file, dev_path);
    std::remove(dev_path);

    // Cap ladder 8 -> 4 -> 2 -> 1 -> 0 under VRAM pressure (daytime hour 12).
    SchedulerConfig cfg;
    cfg.max_parallel_sessions = 8u;
    cfg.vram_headroom_bytes   = 512ULL * kMiB;
    cfg.vram_usable_fraction  = 0.88;
    cfg.kv_bytes_per_token    = 512ULL;
    VulkanContinuousScheduler sched(cfg);
    for (uint64_t id = 1u; id <= 8u; ++id) {
        CHECK(sched.enqueue({id, "shared", 64u, 64u, 100u, 0u, false, false, false}));
    }

    const uint32_t ctx     = 131072u;
    const uint64_t slot    = 64ULL * kMiB;
    const uint64_t weights = 4096ULL * kMiB;
    auto free_for_usable = [&](uint64_t target_usable) -> uint64_t {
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

    const auto p8 = sched.plan_tick(weights, vram_8, ctx, 12u);
    CHECK(p8.admitted && p8.effective_parallel_cap == 8u && p8.active_decode_ids.size() == 8u);
    const auto p4 = sched.plan_tick(weights, vram_4, ctx, 12u);
    CHECK(p4.admitted && p4.effective_parallel_cap == 4u && p4.active_decode_ids.size() == 4u);
    const auto p2 = sched.plan_tick(weights, vram_2, ctx, 12u);
    CHECK(p2.admitted && p2.effective_parallel_cap == 2u && p2.active_decode_ids.size() == 2u);
    const auto p1 = sched.plan_tick(weights, vram_1, ctx, 12u);
    CHECK(p1.admitted && p1.effective_parallel_cap == 1u && p1.active_decode_ids.size() == 1u);
    const auto p0 = sched.plan_tick(weights, vram_0, ctx, 12u);
    CHECK(!p0.admitted && p0.refusal_reason == "NODATA:vram-exhausted");
    CHECK(p0.effective_parallel_cap == 0u && p0.active_decode_ids.empty() && p0.queued_count == 8u);

    // Prefix affinity: larger prefix group wins; ready interactive session in
    // another group still decodes without starving; queued pure-prefix non-interactive waits.
    SchedulerConfig aff_cfg;
    VulkanContinuousScheduler aff(aff_cfg);
    CHECK(aff.enqueue({1u, "B", 64u, 64u, 2u, 0u, true,  false, false}));
    CHECK(aff.enqueue({2u, "B", 64u, 64u, 2u, 0u, false, false, false}));
    CHECK(aff.enqueue({10u, "A", 64u, 64u, 2u, 0u, false, false, false}));
    CHECK(aff.enqueue({11u, "A", 64u, 64u, 2u, 0u, false, false, false}));
    CHECK(aff.enqueue({12u, "A", 64u, 64u, 2u, 0u, false, false, false}));
    const auto pa = aff.plan_tick(2ULL * kGiB, 8ULL * kGiB, 4096u, 14u);
    CHECK(pa.admitted && pa.refusal_reason.empty());
    CHECK(pa.effective_parallel_cap == 8u);
    CHECK(pa.chosen_prefix_hash == "A");
    CHECK(contains_id(pa.active_decode_ids, 10u));
    CHECK(contains_id(pa.active_decode_ids, 11u));
    CHECK(contains_id(pa.active_decode_ids, 12u));
    CHECK(contains_id(pa.active_decode_ids, 1u));
    CHECK(!contains_id(pa.active_decode_ids, 2u));
    CHECK(pa.queued_count == 1u);
}

void test_ext_policy_dlopen(void * handle) {
    std::printf("[TEST] ext sleep policy parity (dlopen)\n");
    auto fn = reinterpret_cast<SleepPolicy::Fn>(
        dlsym(handle, "cyber_llama_check_sleep_window"));
    if (!fn) {
        std::printf("FAIL: cyber_llama_check_sleep_window not exported\n");
        ++g_failed;
        return;
    }
    ScopedEnv env_hour("CYBER_LLAMA_TEST_HOUR");
    ScopedEnv env_start("CYBER_LLAMA_SLEEP_START");
    ScopedEnv env_end("CYBER_LLAMA_SLEEP_END");
    ScopedEnv env_allow("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
    ScopedEnv env_dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv env_dev_file("CYBER_LLAMA_DEV_MODE_FILE");

    const std::string dev_file = "/tmp/opencode/cyber_llama_test_sleep_model_scheduler_dev";
    reset_env(env_start, env_end, env_allow, env_dev, env_dev_file, dev_file.c_str());
    std::remove(dev_file.c_str());

    int32_t hr = -1;
    int32_t in_win = 0;
    char reason[128] = {};

    // Default window boundaries via TEST_HOUR.
    env_hour.set("8");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    CHECK(hr == 8 && in_win == 1);
    CHECK_STR(reason, "NODATA:local-model-forbidden-quiet-hours");
    env_hour.set("9");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK(hr == 9 && in_win == 0);
    CHECK_STR(reason, "OK");

    // Window env override + invalid env fail closed typed even with override.
    env_hour.set("4");
    env_start.set("2");
    env_end.set("6");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    env_hour.set("6");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    env_hour.set("14");
    env_start.set("99");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-sleep-start-hour");
    env_allow.set("1");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-sleep-start-hour");
    env_start.set(nullptr);
    env_allow.set(nullptr);

    env_end.set("abc");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-sleep-end-hour");
    env_end.set(nullptr);
    env_hour.set("noon");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-test-hour");
    env_hour.set("23");

    // Override + dev-mode precedence.
    env_allow.set("1");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK_STR(reason, "OK:sleep-window-override");
    env_allow.set(nullptr);
    env_dev.set("1");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK_STR(reason, "OK:dev-mode");
    env_dev.set(nullptr);
    write_dev_file(dev_file.c_str(), "ON 2026-01-01T00:00:00Z unit-test");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK_STR(reason, "OK:dev-mode");
    env_dev.set("0");
    CHECK(fn(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    CHECK_STR(reason, "NODATA:local-model-forbidden-quiet-hours");
    env_dev.set(nullptr);

    reset_env(env_start, env_end, env_allow, env_dev, env_dev_file, dev_file.c_str());
    env_hour.set(nullptr);
    std::remove(dev_file.c_str());
}

void test_model_load_cpu_only(void * handle, const std::string & model_path) {
    std::printf("[TEST] CPU-only model load gate (llama_model_load_from_file)\n");
    {
        FILE * f = std::fopen(model_path.c_str(), "rb");
        if (!f) {
            std::printf("NODATA:model-unavailable:%s\n", model_path.c_str());
            return;
        }
        std::fclose(f);
    }

    LlamaModelApi api;
    api.default_params = reinterpret_cast<LlamaModelApi::DefaultParamsFn>(
        dlsym(handle, "llama_model_default_params"));
    api.load = reinterpret_cast<LlamaModelApi::LoadFn>(
        dlsym(handle, "llama_model_load_from_file"));
    api.free_model = reinterpret_cast<LlamaModelApi::FreeFn>(
        dlsym(handle, "llama_model_free"));
    auto backend_init = reinterpret_cast<void (*)()>(dlsym(handle, "llama_backend_init"));
    auto backend_free = reinterpret_cast<void (*)()>(dlsym(handle, "llama_backend_free"));
    if (!api.default_params || !api.load || !api.free_model) {
        std::printf("FAIL: model loader symbols missing from libllama\n");
        ++g_failed;
        return;
    }
    if (backend_init) {
        backend_init();
    }

    ScopedEnv env_hour("CYBER_LLAMA_TEST_HOUR");
    ScopedEnv env_start("CYBER_LLAMA_SLEEP_START");
    ScopedEnv env_end("CYBER_LLAMA_SLEEP_END");
    ScopedEnv env_allow("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
    ScopedEnv env_dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv env_dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    const std::string dev_file = "/tmp/opencode/cyber_llama_test_model_load_dev";
    reset_env(env_start, env_end, env_allow, env_dev, env_dev_file, dev_file.c_str());
    std::remove(dev_file.c_str());

    llama_model_params params = api.default_params();
    params.n_gpu_layers = 0; // CPU-only path must be gated too.

    // Quiet hour: CPU-only load is refused (nullptr).
    env_hour.set("22");
    llama_model * m_quiet = api.load(model_path.c_str(), params);
    CHECK(m_quiet == nullptr);
    if (m_quiet) {
        api.free_model(m_quiet);
    }

    // Invalid sleep env also refuses even outside the window + with override.
    env_hour.set("14");
    env_start.set("99");
    env_allow.set("1");
    llama_model * m_invalid = api.load(model_path.c_str(), params);
    CHECK(m_invalid == nullptr);
    if (m_invalid) {
        api.free_model(m_invalid);
    }
    env_start.set(nullptr);
    env_allow.set(nullptr);

    // Quiet hour with explicit override loads normally.
    env_hour.set("22");
    env_allow.set("1");
    llama_model * m_override = api.load(model_path.c_str(), params);
    CHECK(m_override != nullptr);
    if (m_override) {
        api.free_model(m_override);
    }
    env_allow.set(nullptr);

    // Normal daytime load still succeeds.
    env_hour.set("14");
    llama_model * m_day = api.load(model_path.c_str(), params);
    CHECK(m_day != nullptr);
    if (m_day) {
        api.free_model(m_day);
    }

    reset_env(env_start, env_end, env_allow, env_dev, env_dev_file, dev_file.c_str());
    env_hour.set(nullptr);
    std::remove(dev_file.c_str());
    if (backend_free) {
        backend_free();
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string lib;
    std::string model;
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_LIB")) {
        lib = env;
    }
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_MODEL")) {
        model = env;
    }
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib = argv[++i];
        } else if (std::strncmp(argv[i], "--lib=", 6) == 0) {
            lib = argv[i] + 6;
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model = argv[++i];
        } else if (std::strncmp(argv[i], "--model=", 8) == 0) {
            model = argv[i] + 8;
        } else {
            std::printf("unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    ScopedEnv env_start("CYBER_LLAMA_SLEEP_START");
    ScopedEnv env_end("CYBER_LLAMA_SLEEP_END");
    ScopedEnv env_allow("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
    ScopedEnv env_dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv env_dev_file("CYBER_LLAMA_DEV_MODE_FILE");
    const std::string dev_path = "/tmp/opencode/cyber_llama_test_sleep_model_scheduler_dev_mode";
    std::remove(dev_path.c_str());
    env_dev_file.set(dev_path.c_str());
    env_dev.set(nullptr);
    env_start.set(nullptr);
    env_end.set(nullptr);
    env_allow.set(nullptr);

    test_scheduler_default_and_override(env_start, env_end, env_allow, env_dev, env_dev_file, dev_path.c_str());
    test_scheduler_window_env(env_start, env_end, env_allow, env_dev, env_dev_file, dev_path.c_str());
    test_scheduler_invalid_env(env_start, env_end, env_allow, env_dev, env_dev_file, dev_path.c_str());
    test_scheduler_cap_and_affinity(env_start, env_end, env_allow, env_dev, env_dev_file, dev_path.c_str());

    if (!lib.empty()) {
        void * handle = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::printf("NODATA:libllama-unavailable:%s (%s)\n", lib.c_str(), dlerror());
            std::remove(dev_path.c_str());
            return 2;
        }
        test_ext_policy_dlopen(handle);
        if (!model.empty()) {
            test_model_load_cpu_only(handle, model);
        } else {
            std::printf("NODATA:no-model-provided (pass --model <gguf> for CPU-only load gate test)\n");
        }
        dlclose(handle);
    } else {
        std::printf("NODATA:no-lib-provided (pass --lib <libllama.so> for ext/model checks)\n");
    }

    std::remove(dev_path.c_str());
    std::printf("sleep model+scheduler: %d passed, %d failed\n", g_checks - g_failed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
