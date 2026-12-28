// Standalone C++17 unit test for cyber_llama::server_sched (R295).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: requests, thermal readings, scheduler envelopes and
// traces are hand-constructed. This is not a live server run, not a benchmark
// and not evidence of production LLM quality. It checks the adapter's
// composition of request_queue, lifecycle, inference-engine outcome mapping,
// Vulkan plan seam and thermal governor, its fail-closed gates, deterministic
// receipts and matched controls.
//
// Classical CPU integration prototype only: no quantum algorithm or speedup.

#include "cyber_llama/server_scheduler_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama;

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

TestRunner g_runner;

#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

bool has_prefix(const std::string & value, const char * prefix) {
    return value.rfind(prefix, 0) == 0;
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

server_sched::Config base_config() {
    server_sched::Config cfg;
    cfg.queue.max_queue = 16u;
    cfg.queue.backpressure_soft_watermark = 12u;
    cfg.queue.max_active_slots = 2u;
    cfg.queue.token_budget = 1ULL << 20u;
    cfg.queue.context_budget_tokens = 1ULL << 20u;
    cfg.queue.memory_free_bytes = 1ULL << 30u;
    cfg.queue.memory_headroom_bytes = 64ULL << 20u;
    cfg.queue.model_weights_bytes = 32ULL << 20u;
    cfg.queue.kv_bytes_per_token = 1024u;
    cfg.lifecycle.max_in_flight = 16u;
    cfg.lifecycle.drain_timeout_ms = 5000u;
    cfg.scheduler.max_parallel_sessions = 4u;
    cfg.scheduler.chunk_prefill_tokens = 64u;
    cfg.model_weights_bytes = 32ULL << 20u;
    cfg.vram_free_bytes = 1ULL << 30u;
    cfg.active_ctx_len = 128u;
    cfg.local_hour = 12u;
    return cfg;
}

thermal_governor::TelemetryReading cool_reading(uint64_t timestamp_ms) {
    thermal_governor::TelemetryReading reading;
    reading.timestamp_ms = timestamp_ms;
    reading.cpu_temp = thermal_governor::TempSensor{true, 48.0};
    reading.gpu_temp = thermal_governor::TempSensor{true, 52.0};
    reading.power = thermal_governor::PowerSensor{
        true, 35.0, thermal_governor::PowerSource::Synthetic};
    reading.battery = thermal_governor::BatterySensor{true, true, true, 100.0};
    reading.fan = thermal_governor::FanSensor{true, 1200.0};
    reading.origin = thermal_governor::TelemetryOrigin::Synthetic;
    return reading;
}

thermal_governor::TelemetryReading hot_reading(uint64_t timestamp_ms) {
    thermal_governor::TelemetryReading reading = cool_reading(timestamp_ms);
    reading.cpu_temp = thermal_governor::TempSensor{true, 96.0};
    reading.gpu_temp = thermal_governor::TempSensor{true, 99.0};
    reading.power = thermal_governor::PowerSensor{
        true, 140.0, thermal_governor::PowerSource::Synthetic};
    return reading;
}

request_queue::Request make_request(uint32_t prompt, uint32_t output,
                                    request_queue::PriorityClass priority =
                                        request_queue::PriorityClass::Normal,
                                    uint64_t id = 0,
                                    uint64_t deadline_ns = 0) {
    request_queue::Request request;
    request.id = id;
    request.priority = priority;
    request.prompt_tokens = prompt;
    request.output_tokens = output;
    request.deadline_ns = deadline_ns;
    return request;
}

// Deterministic clock + primed Ready adapter. Prime reports all four
// dependencies healthy, marks Ready and evaluates one cool thermal reading.
struct Env {
    server_sched::ServerSchedulerAdapter adapter;
    uint64_t ns = 0;
    uint64_t ms = 0;
    uint64_t thermal_ts = 0;

    explicit Env(server_sched::Config cfg) : adapter(std::move(cfg)) {
        using lifecycle::Dependency;
        using lifecycle::HealthStatus;
        adapter.report_dependency(Dependency::ModelLoad, HealthStatus::Healthy,
                                  "model-loaded", ms);
        adapter.report_dependency(Dependency::KvStore, HealthStatus::Healthy,
                                  "kv-ready", ms);
        adapter.report_dependency(Dependency::GpuThermal,
                                  HealthStatus::Healthy, "gpu-cool", ms);
        adapter.report_dependency(Dependency::Disk, HealthStatus::Healthy,
                                  "disk-ready", ms);
        adapter.start(ms);
        tick_with(cool_reading(thermal_ts++));
    }

    server_sched::TickResult tick_with(
            const thermal_governor::TelemetryReading & reading) {
        server_sched::ThermalTickInput input;
        input.has_reading = true;
        input.reading = reading;
        return adapter.tick(ns, ms, input);
    }

    server_sched::TickResult tick_cool() {
        return tick_with(cool_reading(thermal_ts++));
    }

    server_sched::TickResult tick_hot() {
        return tick_with(hot_reading(thermal_ts++));
    }

    server_sched::TickResult tick_no_reading() {
        return adapter.tick(ns, ms, server_sched::ThermalTickInput{});
    }

    server_sched::SubmitOutcome submit(const request_queue::Request & request) {
        return adapter.submit(request, ns, ms);
    }

    void advance(uint64_t delta_ns) {
        ns += delta_ns;
        ms += 1u;
    }
};

// First request id admitted by a tick (0 when none).
uint64_t first_admitted(const server_sched::TickResult & tick) {
    if (tick.queue.admissions.empty()) {
        return 0;
    }
    return tick.queue.admissions.front().request_id;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_admission_prefill_decode_completion() {
    server_sched::Config cfg = base_config();
    cfg.queue.max_active_slots = 1u;
    Env env(cfg);

    const auto s1 = env.submit(make_request(10u, 3u));
    CHECK(s1.status.ok());
    CHECK(s1.queued);
    CHECK(s1.id == 1u);
    const auto s2 = env.submit(make_request(8u, 2u));
    CHECK(s2.status.ok());
    CHECK(s2.id == 2u);
    CHECK(env.adapter.queue().queued_count() == 2u);

    env.advance(1000u);
    const auto t1 = env.tick_cool();
    CHECK(t1.admitted == 1u);
    CHECK(t1.plan.scheduler_admitted);
    CHECK(t1.plan.prefill.size() == 1u);
    CHECK(t1.plan.prefill[0].id == s1.id);
    CHECK(t1.plan.prefill[0].tokens == 10u);
    CHECK(env.adapter.queue().active_count() == 1u);
    const auto * info = env.adapter.queue().request(s1.id);
    CHECK(info != nullptr);
    CHECK(info != nullptr && info->stage == request_queue::Stage::Decode);

    for (int step = 0; step < 3; ++step) {
        env.advance(1000u);
        const auto tick = env.tick_cool();
        CHECK(tick.plan.decode_ids.size() == 1u);
        CHECK(tick.plan.decode_ids[0] == s1.id);
    }
    const auto * done = env.adapter.queue().request(s1.id);
    CHECK(done != nullptr &&
          done->stage == request_queue::Stage::Completed);
    CHECK(env.adapter.metrics().completions == 1u);
    CHECK(env.adapter.queue().reserved_tokens() == 0u);

    env.advance(1000u);
    const auto t2 = env.tick_cool();
    CHECK(t2.admitted == 1u);
    CHECK(t2.plan.prefill.size() == 1u);
    CHECK(t2.plan.prefill[0].id == s2.id);
}

void test_backpressure_and_queue_full() {
    server_sched::Config cfg = base_config();
    cfg.queue.max_queue = 2u;
    cfg.queue.backpressure_soft_watermark = 1u;
    cfg.queue.max_active_slots = 1u;
    Env env(cfg);

    const auto a = env.submit(make_request(4u, 2u));
    CHECK(a.status.ok());
    CHECK(a.backpressure == request_queue::BackpressureLevel::Soft);
    const auto b = env.submit(make_request(4u, 2u));
    CHECK(b.status.ok());
    CHECK(env.adapter.queue().current_backpressure() ==
          request_queue::BackpressureLevel::Hard);
    const auto c = env.submit(make_request(4u, 2u));
    CHECK(!c.status.ok());
    CHECK(c.status.code == server_sched::Code::RedBackpressure);
    CHECK(env.adapter.metrics().rejects_backpressure == 1u);

    server_sched::Config cfg2 = base_config();
    cfg2.queue.max_queue = 2u;
    cfg2.queue.backpressure_soft_watermark = 1u;
    cfg2.queue.max_active_slots = 1u;
    cfg2.reject_on_hard_backpressure = false;
    Env env2(cfg2);
    CHECK(env2.submit(make_request(4u, 2u)).status.ok());
    CHECK(env2.submit(make_request(4u, 2u)).status.ok());
    const auto full = env2.submit(make_request(4u, 2u));
    CHECK(!full.status.ok());
    CHECK(full.status.code == server_sched::Code::RedQueueFull);
    CHECK(env2.adapter.queue().metrics().rejected_queue_full == 1u);
}

void test_memory_token_and_context_admission() {
    // Memory envelope collapses to zero usable bytes -> typed over-budget.
    server_sched::Config cfg = base_config();
    cfg.queue.max_active_slots = 1u;
    cfg.queue.memory_free_bytes = 40ULL << 20u;
    Env env(cfg);
    CHECK(env.submit(make_request(10u, 5u)).status.ok());
    env.advance(1000u);
    const auto tick = env.tick_cool();
    CHECK(tick.admitted == 0u);
    CHECK(tick.queue.blocked_status.code ==
          request_queue::QueueCode::MemoryBudgetExceeded);
    CHECK(tick.status.code == server_sched::Code::RedOverBudget);
    CHECK(env.adapter.queue().active_count() == 0u);

    // Unknown memory is typed NODATA, never a zero-budget guess.
    server_sched::Config cfg2 = base_config();
    cfg2.queue.max_active_slots = 1u;
    cfg2.queue.memory_known = false;
    Env env2(cfg2);
    CHECK(env2.submit(make_request(10u, 5u)).status.ok());
    env2.advance(1000u);
    const auto tick2 = env2.tick_cool();
    CHECK(tick2.admitted == 0u);
    CHECK(tick2.queue.blocked_status.code ==
          request_queue::QueueCode::MemoryUnknown);
    CHECK(tick2.status.code == server_sched::Code::NoDataQueue);

    // Token budget is all-or-nothing.
    server_sched::Config cfg3 = base_config();
    cfg3.queue.max_active_slots = 1u;
    cfg3.queue.token_budget = 5u;
    Env env3(cfg3);
    CHECK(env3.submit(make_request(10u, 5u)).status.ok());
    env3.advance(1000u);
    const auto tick3 = env3.tick_cool();
    CHECK(tick3.admitted == 0u);
    CHECK(tick3.queue.blocked_status.code ==
          request_queue::QueueCode::TokenBudgetExceeded);
    CHECK(tick3.status.code == server_sched::Code::RedOverBudget);

    // Context budget is all-or-nothing.
    server_sched::Config cfg4 = base_config();
    cfg4.queue.max_active_slots = 1u;
    cfg4.queue.context_budget_tokens = 5u;
    Env env4(cfg4);
    CHECK(env4.submit(make_request(10u, 5u)).status.ok());
    env4.advance(1000u);
    const auto tick4 = env4.tick_cool();
    CHECK(tick4.admitted == 0u);
    CHECK(tick4.queue.blocked_status.code ==
          request_queue::QueueCode::ContextBudgetExceeded);
    CHECK(tick4.status.code == server_sched::Code::RedOverBudget);
}

void test_cancel_refund_and_deadline() {
    server_sched::Config cfg = base_config();
    cfg.queue.max_active_slots = 1u;
    Env env(cfg);

    const auto active = env.submit(make_request(10u, 5u));
    CHECK(active.status.ok());
    env.advance(1000u);
    const auto tick = env.tick_cool();
    CHECK(tick.admitted == 1u);
    CHECK(env.adapter.queue().reserved_tokens() == 15u);
    CHECK(env.adapter.queue().reserved_context_tokens() == 15u);

    const auto canceled =
        env.adapter.cancel(active.id, "RED:operator-cancel", env.ns, env.ms);
    CHECK(canceled.ok());
    CHECK(env.adapter.queue().reserved_tokens() == 0u);
    CHECK(env.adapter.queue().reserved_context_tokens() == 0u);
    CHECK(env.adapter.queue().reserved_memory_bytes() == 0u);
    CHECK(env.adapter.queue().metrics().total_tokens_refunded == 15u);
    const auto * canceled_info = env.adapter.queue().request(active.id);
    CHECK(canceled_info != nullptr &&
          canceled_info->stage == request_queue::Stage::Cancelled);

    // Queued cancellation refunds without a dispatch.
    const auto queued = env.submit(make_request(4u, 4u));
    CHECK(queued.status.ok());
    CHECK(env.adapter.cancel(queued.id, "RED:queued-cancel", env.ns, env.ms)
              .ok());
    CHECK(env.adapter.queue().reserved_tokens() == 0u);

    // Deadline expiry sweeps on the next schedule.
    const auto deadline =
        env.submit(make_request(4u, 4u, request_queue::PriorityClass::Normal,
                                0u, env.ns + 500u));
    CHECK(deadline.status.ok());
    env.advance(1000u);
    const auto expired_tick = env.tick_cool();
    CHECK(expired_tick.expired == 1u);
    const auto * expired_info = env.adapter.queue().request(deadline.id);
    CHECK(expired_info != nullptr &&
          expired_info->stage == request_queue::Stage::Expired);
    CHECK(env.adapter.metrics().expirations == 1u);
    CHECK(env.adapter.queue().reserved_tokens() == 0u);
}

struct ControlOutcome {
    uint64_t batch_admitted = 0;
    uint64_t first_admitted_id = 0;
    uint64_t starvation_overrides = 0;
};

ControlOutcome run_starvation_trace(server_sched::ControlMode mode,
                                   uint64_t starvation_threshold_ns) {
    server_sched::Config cfg = base_config();
    cfg.control = mode;
    cfg.queue.max_active_slots = 1u;
    cfg.queue.starvation_threshold_ns = starvation_threshold_ns;
    cfg.queue.class_weight_interactive = 1u;
    cfg.queue.class_weight_normal = 1u;
    cfg.queue.class_weight_batch = 1u;
    Env env(cfg);

    const auto batch = env.submit(make_request(
        4u, 2u, request_queue::PriorityClass::Batch));
    env.advance(900u);
    const auto interactive = env.submit(make_request(
        4u, 2u, request_queue::PriorityClass::Interactive));
    env.advance(100u);
    const auto tick = env.tick_cool();

    ControlOutcome outcome;
    outcome.first_admitted_id = first_admitted(tick);
    for (const auto & admission : tick.queue.admissions) {
        const auto * info = env.adapter.queue().request(admission.request_id);
        if (info != nullptr &&
            info->priority == request_queue::PriorityClass::Batch) {
            ++outcome.batch_admitted;
        }
    }
    outcome.starvation_overrides =
        env.adapter.queue().metrics().starvation_override_selections;
    (void) batch;
    (void) interactive;
    return outcome;
}

void test_starvation_and_controls() {
    // Guarded with no starvation override: weighted tie-break prefers the
    // interactive class.
    const ControlOutcome guarded_plain =
        run_starvation_trace(server_sched::ControlMode::Guarded, 0u);
    CHECK(guarded_plain.batch_admitted == 0u);

    // Guarded with the hard starvation bound: the older batch request wins.
    const ControlOutcome guarded_starved =
        run_starvation_trace(server_sched::ControlMode::Guarded, 500u);
    CHECK(guarded_starved.batch_admitted == 1u);
    CHECK(guarded_starved.starvation_overrides == 1u);

    // Matched static-priority control ignores the starvation bound.
    const ControlOutcome static_control =
        run_starvation_trace(server_sched::ControlMode::ControlStaticPriority,
                             500u);
    CHECK(static_control.batch_admitted == 0u);

    // Matched FCFS control serves the oldest arrival regardless of class.
    const ControlOutcome fcfs =
        run_starvation_trace(server_sched::ControlMode::ControlFcfs, 500u);
    CHECK(fcfs.batch_admitted == 1u);
    CHECK(fcfs.starvation_overrides == 0u);
}

// Ticks until the target-class request is admitted behind a batch backlog.
// Same trace and envelope for every control; lower is better.
uint64_t ticks_until_admitted(server_sched::ControlMode mode,
                              request_queue::PriorityClass target) {
    server_sched::Config cfg = base_config();
    cfg.control = mode;
    cfg.queue.max_active_slots = 1u;
    cfg.queue.starvation_threshold_ns = 0u;
    cfg.queue.class_weight_interactive = 4u;
    cfg.queue.class_weight_normal = 2u;
    cfg.queue.class_weight_batch = 1u;
    Env env(cfg);
    for (int i = 0; i < 3; ++i) {
        CHECK(env.submit(make_request(4u, 2u,
                                     request_queue::PriorityClass::Batch))
                  .status.ok());
        env.advance(100u);
    }
    const auto target_request = env.submit(make_request(4u, 2u, target));
    CHECK(target_request.status.ok());
    for (uint64_t tick = 1; tick <= 8u; ++tick) {
        env.advance(100u);
        const auto result = env.tick_cool();
        bool hit = false;
        for (const auto & admission : result.queue.admissions) {
            if (admission.request_id == target_request.id) {
                hit = true;
            }
            env.adapter.complete(admission.request_id, inference::Code::Ok,
                                 env.ns, env.ms);
        }
        if (hit) {
            return tick;
        }
    }
    return 0u;
}

void test_control_latency_comparison() {
    const uint64_t guarded = ticks_until_admitted(
        server_sched::ControlMode::Guarded,
        request_queue::PriorityClass::Interactive);
    const uint64_t fcfs = ticks_until_admitted(
        server_sched::ControlMode::ControlFcfs,
        request_queue::PriorityClass::Interactive);
    const uint64_t static_priority = ticks_until_admitted(
        server_sched::ControlMode::ControlStaticPriority,
        request_queue::PriorityClass::Interactive);
    CHECK(guarded == 1u);
    CHECK(fcfs == 4u);
    CHECK(static_priority == 1u);
    CHECK(guarded < fcfs);
}

void test_aging_bound() {
    // Aging boost outranks a near deadline; with aging disabled the deadline
    // decides. Same arrival/id ordering and resource envelope in both runs.
    auto run = [](uint32_t max_aging_boost) {
        server_sched::Config cfg = base_config();
        cfg.queue.max_active_slots = 1u;
        cfg.queue.starvation_threshold_ns = 0u;
        cfg.queue.aging_interval_ns = 100u;
        cfg.queue.aging_step = 1u;
        cfg.queue.max_aging_boost = max_aging_boost;
        Env env(cfg);
        const auto older = env.submit(make_request(4u, 2u));
        env.advance(900u);
        const auto urgent = env.submit(make_request(
            4u, 2u, request_queue::PriorityClass::Normal, 0u, env.ns + 500u));
        env.advance(100u);
        const auto tick = env.tick_cool();
        (void) older;
        (void) urgent;
        return first_admitted(tick);
    };
    const uint64_t no_aging = run(0u);
    const uint64_t with_aging = run(64u);
    CHECK(no_aging == 2u);   // urgent deadline wins without aging
    CHECK(with_aging == 1u); // older request wins with aging boost
}

void test_lifecycle_drain_and_shutdown() {
    server_sched::Config cfg = base_config();
    cfg.queue.max_active_slots = 1u;
    cfg.lifecycle.drain_timeout_ms = 5000u;
    Env env(cfg);

    const auto request = env.submit(make_request(10u, 5u));
    CHECK(request.status.ok());
    env.advance(1000u);
    const auto tick = env.tick_cool();
    CHECK(tick.plan.prefill.size() == 1u);
    CHECK(env.adapter.lifecycle_controller().in_flight() == 1u);

    const auto drained_once = env.adapter.drain(env.ns, env.ms);
    CHECK(drained_once.lifecycle_result.status.ok());
    CHECK(!drained_once.drained);

    const auto after_drain_submit = env.submit(make_request(4u, 2u));
    CHECK(!after_drain_submit.status.ok());
    CHECK(after_drain_submit.status.code ==
              server_sched::Code::NoDataDraining ||
          after_drain_submit.status.code ==
              server_sched::Code::NoDataNotReady);

    // Past the drain deadline: in-flight work is canceled and refunded.
    env.ns += 6000ULL * 1000000ULL;
    env.ms += 6000u;
    const auto drained = env.adapter.drain(env.ns, env.ms);
    CHECK(drained.lifecycle_result.timed_out);
    CHECK(drained.canceled_active == 1u);
    CHECK(env.adapter.metrics().drain_timeouts == 1u);
    CHECK(env.adapter.queue().reserved_tokens() == 0u);

    const auto finished = env.adapter.finish_shutdown(env.ms);
    CHECK(finished.ok());
    CHECK(env.adapter.lifecycle_controller().state() ==
          lifecycle::State::Stopped);
    CHECK(env.adapter.metrics().shutdowns == 1u);
}

void test_thermal_fail_closed() {
    server_sched::Config cfg = base_config();
    cfg.thermal.cooldown_ms = 0u;
    Env env(cfg);

    env.advance(1000u);
    const auto hot = env.tick_hot();
    CHECK(!hot.thermal.admitted);
    const auto blocked = env.submit(make_request(4u, 2u));
    CHECK(!blocked.status.ok());
    CHECK(blocked.status.code == server_sched::Code::RedThermalGate ||
          blocked.status.code == server_sched::Code::NoDataThermalGate);
    env.advance(1000u);
    const auto blocked_tick = env.tick_hot();
    CHECK(blocked_tick.plan.prefill.empty());
    CHECK(blocked_tick.plan.decode_ids.empty());
    CHECK(blocked_tick.plan.thermal_blocked);
    CHECK(!blocked_tick.status.ok());

    // Cool reading recovers the governor (cooldown 0) and admission resumes.
    env.advance(1000u);
    const auto cool = env.tick_cool();
    CHECK(cool.thermal.admitted);
    const auto resumed = env.submit(make_request(4u, 2u));
    CHECK(resumed.status.ok());

    // A missing thermal reading is default-deny, never assume cool.
    server_sched::Config cfg2 = base_config();
    server_sched::ServerSchedulerAdapter fresh(cfg2);
    fresh.report_dependency(lifecycle::Dependency::ModelLoad,
                            lifecycle::HealthStatus::Healthy, "model", 0u);
    fresh.report_dependency(lifecycle::Dependency::KvStore,
                            lifecycle::HealthStatus::Healthy, "kv", 0u);
    fresh.report_dependency(lifecycle::Dependency::GpuThermal,
                            lifecycle::HealthStatus::Healthy, "gpu", 0u);
    fresh.report_dependency(lifecycle::Dependency::Disk,
                            lifecycle::HealthStatus::Healthy, "disk", 0u);
    CHECK(fresh.start(0u).ok());
    const auto unprobed = fresh.submit(make_request(4u, 2u), 0u, 0u);
    CHECK(!unprobed.status.ok());
    CHECK(unprobed.status.code == server_sched::Code::NoDataThermalGate);
}

void test_sleep_fail_closed_and_override() {
    server_sched::Config night = base_config();
    night.local_hour = 22u;
    Env env(night);
    const auto blocked = env.submit(make_request(4u, 2u));
    CHECK(!blocked.status.ok());
    CHECK(blocked.status.code == server_sched::Code::NoDataSleepGate);
    CHECK_MSG(has_prefix(blocked.status.reason, "NODATA:quiet-hours"),
              blocked.status.reason);

    server_sched::Config override_cfg = base_config();
    override_cfg.local_hour = 22u;
    override_cfg.allow_quiet_hours = true;
    override_cfg.thermal.allow_quiet_hours = true;
    override_cfg.thermal.quiet_override_tag = "synthetic-test";
    Env override_env(override_cfg);
    const auto admitted = override_env.submit(make_request(4u, 2u));
    CHECK(admitted.status.ok());
}

void test_inference_outcome_mapping() {
    server_sched::Config cfg = base_config();
    cfg.queue.max_active_slots = 2u;
    Env env(cfg);

    const auto a = env.submit(make_request(4u, 4u));
    CHECK(a.status.ok());
    env.advance(1000u);
    CHECK(env.tick_cool().admitted == 1u);
    const auto nodata = env.adapter.complete(
        a.id, inference::Code::NoDataCancelled, env.ns, env.ms);
    CHECK(nodata.kind == server_sched::Kind::NoData);
    CHECK(nodata.code == server_sched::Code::NoDataInference);
    const auto * a_info = env.adapter.queue().request(a.id);
    CHECK(a_info != nullptr &&
          a_info->stage == request_queue::Stage::Cancelled);

    const auto b = env.submit(make_request(4u, 4u));
    CHECK(b.status.ok());
    env.advance(1000u);
    CHECK(env.tick_cool().admitted == 1u);
    const auto red = env.adapter.complete(
        b.id, inference::Code::RedBackend, env.ns, env.ms);
    CHECK(red.kind == server_sched::Kind::Red);
    CHECK(red.code == server_sched::Code::RedInference);
    const auto * b_info = env.adapter.queue().request(b.id);
    CHECK(b_info != nullptr &&
          b_info->stage == request_queue::Stage::Cancelled);

    const auto c = env.submit(make_request(4u, 4u));
    CHECK(c.status.ok());
    env.advance(1000u);
    CHECK(env.tick_cool().admitted == 1u);
    const auto ok = env.adapter.complete(
        c.id, inference::Code::Ok, env.ns, env.ms);
    CHECK(ok.ok());
    const auto * c_info = env.adapter.queue().request(c.id);
    CHECK(c_info != nullptr &&
          c_info->stage == request_queue::Stage::Completed);
}

void test_determinism_and_tamper() {
    auto run = []() {
        server_sched::Config cfg = base_config();
        cfg.queue.max_active_slots = 2u;
        Env env(cfg);
        env.submit(make_request(10u, 4u));
        env.submit(make_request(6u, 3u, request_queue::PriorityClass::Batch));
        env.advance(1000u);
        env.tick_cool();
        env.advance(1000u);
        env.tick_cool();
        env.advance(1000u);
        env.tick_cool();
        return env.adapter.receipts();
    };
    const auto first = run();
    const auto second = run();
    CHECK(first.size() == second.size());
    CHECK(!first.empty());
    bool identical = first.size() == second.size();
    for (size_t i = 0; identical && i < first.size(); ++i) {
        identical = first[i].receipt_sha256 == second[i].receipt_sha256;
    }
    CHECK(identical);
    CHECK(server_sched::verify_receipt_chain(first));
    CHECK(server_sched::verify_receipt_chain(second));

    auto tampered_chain = first;
    if (!tampered_chain.empty()) {
        tampered_chain[1].reason = "tampered";
    }
    CHECK(!server_sched::verify_receipt_sha256(tampered_chain[1]));
    std::string error;
    CHECK(!server_sched::verify_receipt_chain(tampered_chain, &error));
    CHECK(!error.empty());

    server_sched::Config cfg = base_config();
    Env env(cfg);
    env.advance(1000u);
    env.tick_cool();
    auto & mutable_receipts =
        const_cast<std::vector<server_sched::Receipt> &>(
            env.adapter.receipts());
    CHECK(!mutable_receipts.empty());
    mutable_receipts.front().receipt_sha256 = std::string(64u, '0');
    const auto integrity = env.adapter.verify_integrity();
    CHECK(!integrity.ok());
    CHECK(integrity.code == server_sched::Code::RedTamper);
    CHECK(env.adapter.tampered());
    const auto after = env.submit(make_request(4u, 2u));
    CHECK(after.status.code == server_sched::Code::RedTamper);
}

void test_guards() {
    // Invalid nested config is typed NODATA and never touches the queue.
    server_sched::Config bad = base_config();
    bad.queue.max_queue = 0u;
    server_sched::ServerSchedulerAdapter invalid_adapter(bad);
    CHECK(!invalid_adapter.config_valid());
    const auto invalid_submit =
        invalid_adapter.submit(make_request(4u, 2u), 0u, 0u);
    CHECK(!invalid_submit.status.ok());
    CHECK(invalid_submit.status.code ==
          server_sched::Code::NoDataInvalidConfig);

    Env env(base_config());
    env.advance(1000u);
    env.tick_cool(); // establishes now_ns = 1000
    const auto regression =
        env.adapter.submit(make_request(4u, 2u), 500u, env.ms);
    CHECK(regression.status.code == server_sched::Code::RedTimestamp);

    const auto explicit_id = env.submit(
        make_request(4u, 2u, request_queue::PriorityClass::Normal, 7u));
    CHECK(explicit_id.status.ok());
    const auto duplicate = env.submit(make_request(4u, 2u, {}, 7u));
    CHECK(!duplicate.status.ok());
    CHECK(duplicate.status.code == server_sched::Code::RedDuplicate);

    const auto unknown = env.adapter.cancel(999u, "RED:unknown", env.ns, env.ms);
    CHECK(unknown.code == server_sched::Code::RedUnknownRequest);

    server_sched::Config auto_cfg = base_config();
    Env auto_env(auto_cfg);
    const auto auto_one = auto_env.submit(make_request(2u, 1u));
    const auto auto_two = auto_env.submit(make_request(2u, 1u));
    CHECK(auto_one.id == 1u);
    CHECK(auto_two.id == 2u);
    CHECK(auto_one.assigned_id);
    CHECK(auto_two.assigned_id);
}

void test_unmanaged_control_unsafe_admission() {
    // Guarded: a thermal deny blocks both submission and dispatch.
    server_sched::Config guarded_cfg = base_config();
    Env guarded(guarded_cfg);
    guarded.advance(1000u);
    guarded.tick_hot();
    const auto guarded_submit = guarded.submit(make_request(4u, 2u));
    CHECK(!guarded_submit.status.ok());
    guarded.advance(1000u);
    const auto guarded_tick = guarded.tick_hot();
    CHECK(guarded_tick.plan.prefill.empty());
    CHECK(guarded_tick.plan.decode_ids.empty());
    CHECK(guarded.adapter.metrics().unsafe_admissions == 0u);
    CHECK(guarded.adapter.metrics().unsafe_dispatches == 0u);

    // Matched unmanaged control: same envelope and trace, gates observed but
    // not enforced -> the unsafe delta is measurable.
    server_sched::Config unmanaged_cfg = base_config();
    unmanaged_cfg.control = server_sched::ControlMode::ControlUnmanaged;
    Env unmanaged(unmanaged_cfg);
    unmanaged.advance(1000u);
    unmanaged.tick_hot();
    const auto unsafe_submit = unmanaged.submit(make_request(4u, 2u));
    CHECK(unsafe_submit.status.ok());
    CHECK(unsafe_submit.unsafe);
    CHECK(unmanaged.adapter.metrics().unsafe_admissions == 1u);
    unmanaged.advance(1000u);
    const auto unsafe_tick = unmanaged.tick_hot();
    CHECK(unsafe_tick.plan.dispatched);
    CHECK(unsafe_tick.plan.unsafe);
    CHECK(unmanaged.adapter.metrics().unsafe_dispatches >= 1u);
}

} // namespace

int main() {
    test_admission_prefill_decode_completion();
    test_backpressure_and_queue_full();
    test_memory_token_and_context_admission();
    test_cancel_refund_and_deadline();
    test_starvation_and_controls();
    test_control_latency_comparison();
    test_aging_bound();
    test_lifecycle_drain_and_shutdown();
    test_thermal_fail_closed();
    test_sleep_fail_closed_and_override();
    test_inference_outcome_mapping();
    test_determinism_and_tamper();
    test_guards();
    test_unmanaged_control_unsafe_admission();

    std::printf("server_scheduler_adapter: %d passed, %d failed\n",
                g_runner.passed, g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
