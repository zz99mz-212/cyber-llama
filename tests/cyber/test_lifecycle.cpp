// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module lifecycle; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic server lifecycle/health/readiness state machine).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::lifecycle (R250).
// Zero external test framework dependencies.
//
// SYNTHETIC ONLY: every timestamp, dependency health report, signal, request
// and failure below is scripted by the test harness. This is NOT a live
// server run, NOT a production call path, and NOT evidence of live model,
// thermal, KV store or disk behavior. It exercises deterministic state
// transitions, typed NODATA, admission/drain/timeout/cancel, shutdown,
// restart/backoff/reset, receipts/tamper/integrity guards, event ordering and
// matched synthetic controls.
//
// Classical CPU scalar prototype only: no threads, no wall clock, no
// randomness and no quantum algorithm or speedup.

#include "cyber_llama/lifecycle.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line,
                         expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::lifecycle;

bool contains(const std::string & text, const std::string & needle) {
    return text.find(needle) != std::string::npos;
}

void report_all_healthy(LifecycleController & c, uint64_t now_ms) {
    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        const Status s = c.report_health(
            now_ms, static_cast<Dependency>(i), HealthStatus::Healthy, "ok");
        CHECK(s.ok());
    }
}

void bring_ready(LifecycleController & c, uint64_t now_ms) {
    report_all_healthy(c, now_ms);
    const Status s = c.mark_ready(now_ms);
    CHECK(s.ok());
    CHECK(c.state() == State::Ready);
}

std::vector<std::string> receipt_hashes(const LifecycleController & c) {
    std::vector<std::string> out;
    for (const StateReceipt & r : c.receipts()) {
        out.push_back(r.receipt_sha256);
    }
    return out;
}

void test_labels_sha_and_config() {
    std::printf("[SECTION] labels_sha_and_config\n");

    CHECK(std::strcmp(execution_class(), "classical-cpu-deterministic") == 0);
    const std::string claim_text = claim();
    CHECK(contains(claim_text, "no quantum"));
    CHECK(contains(claim_text, "classical CPU"));

    // FIPS 180-4 known-answer vectors for the local SHA-256.
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abcdbcdecdefdefgefghfghighijhijkijkljklmklm"
                                 "nlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    CHECK(std::strcmp(state_name(State::Starting), "starting") == 0);
    CHECK(std::strcmp(state_name(State::Ready), "ready") == 0);
    CHECK(std::strcmp(state_name(State::Draining), "draining") == 0);
    CHECK(std::strcmp(state_name(State::Stopping), "stopping") == 0);
    CHECK(std::strcmp(state_name(State::Stopped), "stopped") == 0);
    CHECK(std::strcmp(state_name(State::Failed), "failed") == 0);
    CHECK(state_is_active(State::Starting));
    CHECK(state_is_active(State::Ready));
    CHECK(state_is_active(State::Draining));
    CHECK(state_is_active(State::Stopping));
    CHECK(!state_is_active(State::Stopped));
    CHECK(!state_is_active(State::Failed));

    CHECK(transition_allowed(State::Starting, State::Ready));
    CHECK(transition_allowed(State::Starting, State::Stopping));
    CHECK(transition_allowed(State::Starting, State::Failed));
    CHECK(transition_allowed(State::Ready, State::Draining));
    CHECK(transition_allowed(State::Ready, State::Failed));
    CHECK(transition_allowed(State::Draining, State::Stopping));
    CHECK(transition_allowed(State::Draining, State::Failed));
    CHECK(transition_allowed(State::Stopping, State::Stopped));
    CHECK(transition_allowed(State::Stopping, State::Failed));
    CHECK(transition_allowed(State::Failed, State::Starting));
    CHECK(!transition_allowed(State::Starting, State::Stopped));
    CHECK(!transition_allowed(State::Ready, State::Stopped));
    CHECK(!transition_allowed(State::Ready, State::Starting));
    CHECK(!transition_allowed(State::Draining, State::Ready));
    CHECK(!transition_allowed(State::Stopping, State::Ready));
    CHECK(!transition_allowed(State::Stopped, State::Starting));
    CHECK(!transition_allowed(State::Failed, State::Stopped));
    CHECK(!transition_allowed(State::Failed, State::Ready));
    CHECK(!transition_allowed(State::Failed, State::Failed));

    CHECK(std::strcmp(dependency_name(Dependency::ModelLoad), "model_load") ==
          0);
    CHECK(std::strcmp(dependency_name(Dependency::KvStore), "kv_store") == 0);
    CHECK(std::strcmp(dependency_name(Dependency::GpuThermal),
                      "gpu_thermal") == 0);
    CHECK(std::strcmp(dependency_name(Dependency::Disk), "disk") == 0);
    CHECK(std::strcmp(health_status_name(HealthStatus::Healthy), "healthy") ==
          0);
    CHECK(std::strcmp(health_status_name(HealthStatus::Failing), "failing") ==
          0);
    CHECK(std::strcmp(health_status_name(HealthStatus::NoData), "nodata") ==
          0);
    CHECK(std::strcmp(mode_name(Mode::Guarded), "guarded") == 0);
    CHECK(std::strcmp(mode_name(Mode::ControlFailOpenReadiness),
                      "control_fail_open_readiness") == 0);
    CHECK(std::strcmp(mode_name(Mode::ControlZeroBackoff),
                      "control_zero_backoff") == 0);
    CHECK(std::strcmp(code_name(Code::Tampered), "tampered") == 0);
    CHECK(std::strcmp(event_kind_name(EventKind::DrainStep), "drain_step") ==
          0);
    CHECK(std::strcmp(signal_name(SignalKind::Terminate), "terminate") == 0);

    Config cfg;
    CHECK(config_valid(cfg));
    CHECK(std::strcmp(config_error(cfg), "OK") == 0);
    const std::string base_sha = config_sha256(cfg);
    CHECK(base_sha.size() == 64u);
    CHECK(config_sha256(cfg) == base_sha);

    Config invalid = cfg;
    invalid.mode = static_cast<Mode>(99);
    CHECK(!config_valid(invalid));
    CHECK(std::strcmp(config_error(invalid), "RED:invalid-config:mode") == 0);

    invalid = cfg;
    invalid.drain_timeout_ms = 0;
    CHECK(!config_valid(invalid));
    CHECK(contains(config_error(invalid), "drain_timeout_ms"));
    invalid.drain_timeout_ms = kHardMaxDurationMs + 1u;
    CHECK(!config_valid(invalid));

    invalid = cfg;
    invalid.max_in_flight = 0;
    CHECK(!config_valid(invalid));
    invalid.max_in_flight = kHardMaxInFlight + 1u;
    CHECK(!config_valid(invalid));

    invalid = cfg;
    invalid.max_history = 0;
    CHECK(!config_valid(invalid));
    invalid.max_history = kHardMaxHistory + 1u;
    CHECK(!config_valid(invalid));

    invalid = cfg;
    invalid.max_events = 0;
    CHECK(!config_valid(invalid));
    invalid.max_events = kHardMaxEvents + 1u;
    CHECK(!config_valid(invalid));

    invalid = cfg;
    invalid.base_backoff_ms = 0;
    CHECK(!config_valid(invalid));
    invalid.base_backoff_ms = invalid.max_backoff_ms + 1u;
    CHECK(!config_valid(invalid));

    invalid = cfg;
    invalid.max_backoff_ms = invalid.base_backoff_ms - 1u;
    CHECK(!config_valid(invalid));
    invalid = cfg;
    invalid.max_backoff_ms = kHardMaxDurationMs + 1u;
    CHECK(!config_valid(invalid));

    invalid = cfg;
    invalid.backoff_multiplier = 0;
    CHECK(!config_valid(invalid));
    invalid.backoff_multiplier = kHardMaxBackoffMultiplier + 1u;
    CHECK(!config_valid(invalid));

    invalid = cfg;
    invalid.max_restart_attempts = kHardMaxRestartAttempts + 1u;
    CHECK(!config_valid(invalid));

    Config changed = cfg;
    changed.mode = Mode::ControlZeroBackoff;
    CHECK(config_sha256(changed) != base_sha);
    changed = cfg;
    changed.drain_timeout_ms += 1;
    CHECK(config_sha256(changed) != base_sha);
    changed = cfg;
    changed.max_in_flight += 1;
    CHECK(config_sha256(changed) != base_sha);
    changed = cfg;
    changed.base_backoff_ms += 1;
    CHECK(config_sha256(changed) != base_sha);

    // Pure deterministic jitter-free backoff.
    Config bcfg;
    bcfg.base_backoff_ms = 1000;
    bcfg.max_backoff_ms = 5000;
    bcfg.backoff_multiplier = 2;
    CHECK(backoff_delay_ms(bcfg, 0) == 1000u);
    CHECK(backoff_delay_ms(bcfg, 1) == 1000u);
    CHECK(backoff_delay_ms(bcfg, 2) == 2000u);
    CHECK(backoff_delay_ms(bcfg, 3) == 4000u);
    CHECK(backoff_delay_ms(bcfg, 4) == 5000u);
    CHECK(backoff_delay_ms(bcfg, 1000000u) == 5000u);
    bcfg.backoff_multiplier = 1;
    CHECK(backoff_delay_ms(bcfg, 5) == 1000u);
    Config zcfg;
    zcfg.mode = Mode::ControlZeroBackoff;
    CHECK(backoff_delay_ms(zcfg, 100u) == 0u);
    CHECK(backoff_delay_ms(invalid, 3u) == 0u);
}

void test_start_to_ready_and_probes() {
    std::printf("[SECTION] start_to_ready_and_probes (SYNTHETIC)\n");
    Config cfg;
    cfg.drain_timeout_ms = 1000;
    LifecycleController c(cfg);

    CHECK(c.config_valid());
    CHECK(c.state() == State::Starting);
    CHECK(c.state_generation() == 0u);
    CHECK(c.event_seq() == 0u);
    CHECK(c.receipts().empty());
    CHECK(c.events().empty());
    CHECK(c.in_flight() == 0u);
    CHECK(c.next_request_id() == 1u);
    CHECK(!c.tampered());

    const ProbeResult initial_ready = c.check_readiness();
    CHECK(!initial_ready.ok);
    CHECK(!initial_ready.nodata);
    CHECK(initial_ready.state == State::Starting);
    CHECK(contains(initial_ready.reason, "not-ready:state:starting"));
    CHECK(c.metrics().readiness_not_ready == 1u);

    const ProbeResult initial_live = c.check_liveness();
    CHECK(!initial_live.ok);
    CHECK(initial_live.nodata);
    CHECK(contains(initial_live.reason, "NODATA:dep-nodata:model_load"));
    CHECK(c.metrics().liveness_nodata == 1u);

    const Admission early = c.try_admit(0);
    CHECK(!early.admitted);
    CHECK(early.status.code == Code::RequestRejected);
    CHECK(contains(early.status.reason, "starting"));
    CHECK(c.state() == State::Starting);

    // Starting -> Ready is guarded by dependency health: unprobed is NODATA.
    const Status blocked = c.mark_ready(0);
    CHECK(!blocked.ok());
    CHECK(blocked.code == Code::NoDataDependency);
    CHECK(blocked.nodata());
    CHECK(contains(blocked.reason, "NODATA:dep-nodata:model_load"));
    CHECK(c.state() == State::Starting);
    CHECK(c.state_generation() == 0u);
    CHECK(c.receipts().empty());
    CHECK(c.metrics().ready_transitions_blocked == 1u);

    // Probe each dependency individually; disk is left unprobed last.
    CHECK(c.report_health(10, Dependency::ModelLoad, HealthStatus::Healthy, "loaded").ok());
    CHECK(c.report_health(10, Dependency::KvStore, HealthStatus::Healthy, "open").ok());
    CHECK(c.report_health(10, Dependency::GpuThermal, HealthStatus::Healthy, "cool").ok());
    const Status blocked_disk = c.mark_ready(10);
    CHECK(blocked_disk.code == Code::NoDataDependency);
    CHECK(contains(blocked_disk.reason, "disk"));

    CHECK(c.report_health(11, Dependency::Disk, HealthStatus::Failing, "io error").ok());
    const Status blocked_fail = c.mark_ready(11);
    CHECK(blocked_fail.code == Code::NotReady);
    CHECK(!blocked_fail.nodata());
    CHECK(contains(blocked_fail.reason, "RED:dep-failing:disk"));
    CHECK(contains(blocked_fail.reason, "io_error"));
    CHECK(c.state() == State::Starting);
    CHECK(c.state_generation() == 0u);

    CHECK(c.report_health(12, Dependency::Disk, HealthStatus::Healthy, "ok").ok());
    const ProbeResult live_ready_to_start =
        c.check_liveness(); // active + model loaded, even before Ready
    CHECK(live_ready_to_start.ok);
    CHECK(live_ready_to_start.reason == "OK:live");
    CHECK(c.metrics().liveness_live == 1u);

    const Status ready = c.mark_ready(12);
    CHECK(ready.ok());
    CHECK(ready.reason == "OK:ready");
    CHECK(c.state() == State::Ready);
    CHECK(c.state_generation() == 1u);
    CHECK(c.receipts().size() == 1u);
    CHECK(c.receipts()[0].from == State::Starting);
    CHECK(c.receipts()[0].to == State::Ready);
    CHECK(c.receipts()[0].transition_seq == 1u);
    CHECK(c.receipts()[0].now_ms == 12u);
    CHECK(c.receipts()[0].reason == "OK:ready");
    CHECK(c.receipts()[0].config_sha256 == c.config_sha256());
    CHECK(c.receipts()[0].prev_receipt_sha256 == kGenesisReceiptSha256);
    CHECK(verify_receipt_sha256(c.receipts()[0]));
    CHECK(c.receipts()[0].receipt_sha256 == c.last_receipt_sha256());
    CHECK(c.receipts()[0].event_seq == 6u); // 5 health updates + mark_ready
    std::string chain_error;
    CHECK(verify_receipt_chain(c.receipts(), &chain_error));
    CHECK(chain_error == "OK:verified");
    CHECK(c.events().size() == 6u);
    for (size_t i = 0; i < c.events().size(); ++i) {
        CHECK(c.events()[i].event_seq == static_cast<uint64_t>(i + 1u));
        if (i > 0) {
            CHECK(c.events()[i].now_ms >= c.events()[i - 1u].now_ms);
        }
    }
    CHECK(c.events().back().kind == EventKind::MarkReady);
    CHECK(c.events().back().state_before == State::Starting);
    CHECK(c.events().back().state_after == State::Ready);

    CHECK(c.metrics().ready_transitions == 1u);
    CHECK(c.metrics().transitions == 1u);
    CHECK(c.metrics().events == 6u);
    CHECK(c.metrics().health_updates == 5u);
    CHECK(c.metrics().health_healthy == 4u);
    CHECK(c.metrics().health_failing == 1u);
    CHECK(c.metrics().ready_transitions_blocked == 3u);

    const ProbeResult ready_probe = c.check_readiness();
    CHECK(ready_probe.ok);
    CHECK(!ready_probe.nodata);
    CHECK(ready_probe.reason == "OK:ready");
    CHECK(ready_probe.state == State::Ready);
    CHECK(ready_probe.state_generation == 1u);
    const ProbeResult live_probe = c.check_liveness();
    CHECK(live_probe.ok);
    CHECK(live_probe.reason == "OK:live");
    CHECK(c.metrics().readiness_ok == 1u);

    const Status again = c.mark_ready(13);
    CHECK(again.code == Code::InvalidTransition);
    CHECK(c.state() == State::Ready);
    CHECK(c.metrics().invalid_transitions == 1u);
    CHECK(c.verify_integrity().ok());
}

void test_readiness_dependency_failures() {
    std::printf("[SECTION] readiness_dependency_failures (SYNTHETIC)\n");
    Config cfg;
    LifecycleController c(cfg);
    bring_ready(c, 10);
    uint64_t t = 100;

    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        const Dependency dep = static_cast<Dependency>(i);
        const std::string name = dependency_name(dep);
        const uint64_t rejected_before = c.metrics().requests_rejected_nodata;
        const uint64_t not_ready_before =
            c.metrics().requests_rejected_not_ready;

        // Typed NODATA: check unavailable, never treated as ready.
        CHECK(c.report_health(t++, dep, HealthStatus::NoData,
                              "sensor offline")
                  .ok());
        ProbeResult rd = c.check_readiness();
        CHECK(!rd.ok);
        CHECK(rd.nodata);
        CHECK(contains(rd.reason, "NODATA:dep-nodata:" + name));
        CHECK(contains(rd.reason, "sensor_offline"));
        Admission a = c.try_admit(t++);
        CHECK(!a.admitted);
        CHECK(a.status.nodata());
        CHECK(contains(a.status.reason, "NODATA:dep-nodata:" + name));
        CHECK(c.metrics().requests_rejected_nodata == rejected_before + 1u);
        ProbeResult lv = c.check_liveness();
        if (dep == Dependency::ModelLoad) {
            CHECK(!lv.ok);
            CHECK(lv.nodata);
            CHECK(contains(lv.reason, "NODATA:dep-nodata:model_load"));
        } else {
            CHECK(lv.ok);
        }

        // Failing dependency: RED, not NODATA, still not ready.
        CHECK(c.report_health(t++, dep, HealthStatus::Failing, "hard error")
                  .ok());
        rd = c.check_readiness();
        CHECK(!rd.ok);
        CHECK(!rd.nodata);
        CHECK(contains(rd.reason, "RED:dep-failing:" + name));
        CHECK(contains(rd.reason, "hard_error"));
        a = c.try_admit(t++);
        CHECK(!a.admitted);
        CHECK(!a.status.nodata());
        CHECK(contains(a.status.reason, "RED:dep-failing:" + name));
        CHECK(c.metrics().requests_rejected_not_ready ==
              not_ready_before + 1u);
        lv = c.check_liveness();
        if (dep == Dependency::ModelLoad) {
            CHECK(!lv.ok);
            CHECK(contains(lv.reason, "RED:dep-failing:model_load"));
        } else {
            CHECK(lv.ok);
        }

        // Recovery restores readiness and admission.
        CHECK(c.report_health(t++, dep, HealthStatus::Healthy, "ok").ok());
        rd = c.check_readiness();
        CHECK(rd.ok);
        CHECK(rd.reason == "OK:ready");
        a = c.try_admit(t++);
        CHECK(a.admitted);
        CHECK(c.complete_request(a.request_id, t++).ok());
    }

    // Failing dominates NODATA regardless of dependency order.
    CHECK(c.report_health(t++, Dependency::ModelLoad, HealthStatus::NoData,
                          "missing")
              .ok());
    CHECK(c.report_health(t++, Dependency::Disk, HealthStatus::Failing,
                          "readonly")
              .ok());
    ProbeResult priority = c.check_readiness();
    CHECK(!priority.ok);
    CHECK(!priority.nodata);
    CHECK(contains(priority.reason, "RED:dep-failing:disk"));
    CHECK(c.report_health(t++, Dependency::ModelLoad, HealthStatus::Healthy,
                          "ok")
              .ok());
    CHECK(c.report_health(t++, Dependency::Disk, HealthStatus::Healthy, "ok")
              .ok());
    CHECK(c.check_readiness().ok);

    // Batch report updates all four checks in one deterministic event.
    HealthReport report;
    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        report.deps[i].status = HealthStatus::Healthy;
        report.deps[i].reason = "batch";
    }
    report.deps[static_cast<size_t>(Dependency::KvStore)].status =
        HealthStatus::NoData;
    report.deps[static_cast<size_t>(Dependency::KvStore)].reason = "";
    const uint64_t seq_before = c.event_seq();
    CHECK(c.report_health(report, t++).ok());
    CHECK(c.event_seq() == seq_before + 1u);
    ProbeResult batch = c.check_readiness();
    CHECK(batch.nodata);
    CHECK(contains(batch.reason, "NODATA:dep-nodata:kv_store"));
    CHECK(contains(batch.reason, "unspecified"));
    CHECK(c.verify_integrity().ok());
}

void test_admission_drain_finish() {
    std::printf("[SECTION] admission_drain_finish (SYNTHETIC)\n");
    Config cfg;
    cfg.max_in_flight = 2;
    cfg.drain_timeout_ms = 1000;
    LifecycleController c(cfg);
    bring_ready(c, 0);

    const Admission a1 = c.try_admit(10);
    CHECK(a1.admitted);
    CHECK(a1.request_id == 1u);
    CHECK(a1.status.ok());
    const Admission a2 = c.try_admit(11);
    CHECK(a2.admitted);
    CHECK(a2.request_id == 2u);
    CHECK(c.in_flight() == 2u);
    CHECK(c.metrics().in_flight_peak == 2u);

    const Admission cap = c.try_admit(12);
    CHECK(!cap.admitted);
    CHECK(cap.status.code == Code::Capacity);
    CHECK(cap.status.reason == "RED:max-in-flight");
    CHECK(c.metrics().requests_rejected_capacity == 1u);

    CHECK(c.complete_request(1, 13).ok());
    CHECK(c.in_flight() == 1u);
    CHECK(c.metrics().requests_completed == 1u);
    const Status dup = c.complete_request(1, 14);
    CHECK(dup.code == Code::UnknownRequest);
    CHECK(c.metrics().requests_rejected_unknown == 1u);
    CHECK(c.complete_request(999, 14).code == Code::UnknownRequest);
    CHECK(c.cancel_request(999, "gone", 14).code == Code::UnknownRequest);

    CHECK(c.cancel_request(2, "client gone", 15).ok());
    CHECK(c.in_flight() == 0u);
    CHECK(c.metrics().requests_cancelled == 1u);
    CHECK(c.metrics().requests_completed == 1u);

    const Admission a3 = c.try_admit(16);
    CHECK(a3.admitted);
    CHECK(a3.request_id == 3u);

    CHECK(c.begin_drain(20).ok());
    CHECK(c.state() == State::Draining);
    CHECK(c.metrics().drain_started == 1u);
    CHECK(c.receipts().back().from == State::Ready);
    CHECK(c.receipts().back().to == State::Draining);
    CHECK(c.receipts().back().in_flight_before == 1u);

    const Admission blocked = c.try_admit(21);
    CHECK(!blocked.admitted);
    CHECK(blocked.status.code == Code::RequestRejected);
    CHECK(contains(blocked.status.reason, "draining"));
    CHECK(c.metrics().requests_rejected_state == 1u);

    ProbeResult rd = c.check_readiness();
    CHECK(!rd.ok);
    CHECK(!rd.nodata);
    CHECK(contains(rd.reason, "draining"));
    CHECK(c.check_liveness().ok);

    DrainResult step = c.drain_step(25);
    CHECK(step.status.ok());
    CHECK(!step.drained);
    CHECK(!step.timed_out);
    CHECK(step.in_flight == 1u);
    CHECK(step.state == State::Draining);
    CHECK(step.status.reason == "OK:draining");

    CHECK(c.complete_request(3, 30).ok());
    CHECK(c.in_flight() == 0u);
    step = c.drain_step(31);
    CHECK(step.status.ok());
    CHECK(step.drained);
    CHECK(!step.timed_out);
    CHECK(step.in_flight == 0u);
    CHECK(step.state == State::Stopping);
    CHECK(c.state() == State::Stopping);
    CHECK(c.metrics().drain_completed == 1u);

    CHECK(c.finish_shutdown(40).ok());
    CHECK(c.state() == State::Stopped);
    CHECK(c.metrics().shutdowns_completed == 1u);
    CHECK(c.receipts().back().from == State::Stopping);
    CHECK(c.receipts().back().to == State::Stopped);

    const Admission stopped_admit = c.try_admit(41);
    CHECK(!stopped_admit.admitted);
    CHECK(contains(stopped_admit.status.reason, "stopped"));
    const Status closed = c.finish_shutdown(42);
    CHECK(closed.code == Code::Closed);
    CHECK(contains(closed.reason, "already-stopped"));
    ProbeResult stopped_live = c.check_liveness();
    CHECK(!stopped_live.ok);
    CHECK(contains(stopped_live.reason, "stopped"));
    CHECK(!c.check_readiness().ok);

    CHECK(c.verify_integrity().ok());
    std::string err;
    CHECK(verify_receipt_chain(c.receipts(), &err));
    CHECK(err == "OK:verified");
}

void test_drain_timeout_cancel() {
    std::printf("[SECTION] drain_timeout_cancel (SYNTHETIC)\n");
    Config cfg;
    cfg.drain_timeout_ms = 500;
    cfg.max_in_flight = 16;
    LifecycleController c(cfg);
    bring_ready(c, 0);

    for (uint64_t i = 0; i < 3u; ++i) {
        const Admission a = c.try_admit(10 + i);
        CHECK(a.admitted);
        CHECK(a.request_id == i + 1u);
    }
    CHECK(c.in_flight() == 3u);
    CHECK(c.begin_drain(1000).ok());
    CHECK(c.state() == State::Draining);

    DrainResult step = c.drain_step(1499);
    CHECK(step.status.ok());
    CHECK(!step.drained);
    CHECK(!step.timed_out);
    CHECK(step.in_flight == 3u);
    CHECK(step.state == State::Draining);

    step = c.drain_step(1500);
    CHECK(step.status.ok());
    CHECK(!step.drained);
    CHECK(step.timed_out);
    CHECK(step.canceled == 3u);
    CHECK(step.in_flight == 0u);
    CHECK(step.state == State::Stopping);
    CHECK(c.state() == State::Stopping);
    CHECK(c.in_flight() == 0u);
    CHECK(c.metrics().drain_timeouts == 1u);
    CHECK(c.metrics().drain_timed_out_requests == 3u);
    CHECK(c.metrics().requests_cancelled == 3u);
    CHECK(c.metrics().requests_completed == 0u);
    CHECK(c.receipts().back().reason == "OK:drain-timeout");
    CHECK(c.receipts().back().in_flight_before == 3u);

    CHECK(c.complete_request(1, 1501).code == Code::UnknownRequest);
    CHECK(c.cancel_request(2, "late", 1501).code == Code::UnknownRequest);
    CHECK(c.finish_shutdown(1502).ok());
    CHECK(c.state() == State::Stopped);
    CHECK(c.verify_integrity().ok());

    // Zero in-flight drain completes immediately even with a long timeout.
    Config zcfg;
    zcfg.drain_timeout_ms = 10000;
    LifecycleController z(zcfg);
    bring_ready(z, 0);
    CHECK(z.begin_drain(100).ok());
    const DrainResult zd = z.drain_step(100);
    CHECK(zd.status.ok());
    CHECK(zd.drained);
    CHECK(!zd.timed_out);
    CHECK(z.state() == State::Stopping);
    CHECK(z.finish_shutdown(101).ok());
    CHECK(z.state() == State::Stopped);
}

void test_clean_shutdown_signals() {
    std::printf("[SECTION] clean_shutdown_signals (SYNTHETIC)\n");
    Config cfg;
    cfg.drain_timeout_ms = 100;
    LifecycleController c(cfg);
    bring_ready(c, 0);

    EventOutcome hup = c.handle_signal(SignalKind::Hangup, 10);
    CHECK(hup.status.ok());
    CHECK(contains(hup.status.reason, "signal-ignored"));
    CHECK(hup.state_after == State::Ready);
    CHECK(!hup.transitioned);
    EventOutcome user = c.handle_signal(SignalKind::User1, 11);
    CHECK(user.status.ok());
    CHECK(contains(user.status.reason, "signal-ignored"));
    CHECK(c.state() == State::Ready);
    CHECK(c.metrics().signals_received == 2u);
    CHECK(c.metrics().signals_ignored == 2u);

    EventOutcome term = c.handle_signal(SignalKind::Terminate, 20);
    CHECK(term.status.ok());
    CHECK(term.transitioned);
    CHECK(term.state_before == State::Ready);
    CHECK(term.state_after == State::Draining);
    CHECK(c.state() == State::Draining);
    CHECK(c.metrics().signals_received == 3u);
    CHECK(c.metrics().signals_shutdown == 1u);
    CHECK(c.metrics().shutdowns_started == 1u);
    CHECK(c.metrics().drain_started == 1u);
    CHECK(contains(c.receipts().back().reason, "signal:terminate"));

    EventOutcome intr = c.handle_signal(SignalKind::Interrupt, 21);
    CHECK(intr.status.ok());
    CHECK(!intr.transitioned);
    CHECK(contains(intr.status.reason, "already-draining"));
    CHECK(c.state() == State::Draining);
    CHECK(c.metrics().signals_shutdown == 2u);

    const DrainResult d = c.drain_step(30);
    CHECK(d.status.ok());
    CHECK(d.drained);
    CHECK(c.finish_shutdown(40).ok());
    CHECK(c.state() == State::Stopped);

    EventOutcome late = c.handle_signal(SignalKind::Terminate, 50);
    CHECK(late.status.ok());
    CHECK(!late.transitioned);
    CHECK(contains(late.status.reason, "already-stopped"));
    CHECK(c.state() == State::Stopped);

    const EventOutcome bad_signal =
        c.handle_signal(static_cast<SignalKind>(99), 51);
    CHECK(bad_signal.status.code == Code::InvalidArgument);
    CHECK(c.metrics().signals_received == 5u);

    // Starting -> Stopping directly on signal.
    LifecycleController s(cfg);
    EventOutcome start_term = s.handle_signal(SignalKind::Interrupt, 0);
    CHECK(start_term.status.ok());
    CHECK(start_term.transitioned);
    CHECK(start_term.state_before == State::Starting);
    CHECK(start_term.state_after == State::Stopping);
    CHECK(s.receipts().back().from == State::Starting);
    CHECK(s.receipts().back().to == State::Stopping);
    CHECK(s.finish_shutdown(1).ok());
    CHECK(s.state() == State::Stopped);

    // Generic event abstraction routes a full deterministic lifecycle.
    LifecycleController e(cfg);
    Event ev;
    ev.kind = EventKind::MarkReady;
    ev.now_ms = 0;
    CHECK(!e.handle_event(ev).status.ok()); // dependencies still NoData
    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        ev.kind = EventKind::HealthUpdate;
        ev.now_ms = 1;
        ev.dependency = static_cast<Dependency>(i);
        ev.health = HealthStatus::Healthy;
        ev.arg = "ok";
        CHECK(e.handle_event(ev).status.ok());
    }
    ev.kind = EventKind::MarkReady;
    ev.now_ms = 2;
    const EventOutcome ready_ev = e.handle_event(ev);
    CHECK(ready_ev.status.ok());
    CHECK(ready_ev.transitioned);
    CHECK(ready_ev.state_after == State::Ready);
    ev.kind = EventKind::AdmitRequest;
    ev.now_ms = 3;
    const EventOutcome admit_ev = e.handle_event(ev);
    CHECK(admit_ev.admitted);
    CHECK(admit_ev.request_id == 1u);
    ev.kind = EventKind::CompleteRequest;
    ev.now_ms = 4;
    ev.request_id = 1;
    CHECK(e.handle_event(ev).status.ok());
    ev.kind = EventKind::ShutdownRequest;
    ev.now_ms = 5;
    CHECK(e.handle_event(ev).status.ok());
    ev.kind = EventKind::DrainStep;
    ev.now_ms = 6;
    CHECK(e.handle_event(ev).status.ok());
    ev.kind = EventKind::ShutdownFinish;
    ev.now_ms = 7;
    CHECK(e.handle_event(ev).status.ok());
    CHECK(e.state() == State::Stopped);
    ev.kind = EventKind::Signal;
    ev.signal = SignalKind::Terminate;
    ev.now_ms = 8;
    const EventOutcome sig_ev = e.handle_event(ev);
    CHECK(sig_ev.status.ok());
    CHECK(contains(sig_ev.status.reason, "already-stopped"));
    ev.kind = static_cast<EventKind>(99);
    ev.now_ms = 9;
    CHECK(e.handle_event(ev).status.code == Code::InvalidArgument);
    CHECK(e.verify_integrity().ok());
}

void test_failed_restart_backoff_reset() {
    std::printf("[SECTION] failed_restart_backoff_reset (SYNTHETIC)\n");
    Config cfg;
    cfg.base_backoff_ms = 1000;
    cfg.max_backoff_ms = 5000;
    cfg.backoff_multiplier = 2;
    cfg.max_restart_attempts = 4;
    cfg.drain_timeout_ms = 100;
    LifecycleController c(cfg);
    bring_ready(c, 0);

    const Admission a = c.try_admit(10);
    CHECK(a.admitted);
    CHECK(c.on_failure("gpu fault", 20).ok());
    CHECK(c.state() == State::Failed);
    CHECK(c.in_flight() == 0u);
    CHECK(c.metrics().failures == 1u);
    CHECK(c.metrics().in_flight_cancelled_failure == 1u);
    CHECK(c.metrics().requests_cancelled == 1u);
    CHECK(contains(c.receipts().back().reason, "RED:failure:gpu_fault"));
    CHECK(!c.check_liveness().ok);
    CHECK(!c.check_readiness().ok);
    CHECK(c.on_failure("again", 21).code == Code::InvalidTransition);

    const RestartResult not_scheduled = c.try_restart(30);
    CHECK(not_scheduled.status.code == Code::InvalidTransition);
    CHECK(not_scheduled.status.reason == "RED:restart-not-scheduled");

    const RestartResult sched = c.schedule_restart(100);
    CHECK(sched.status.ok());
    CHECK(sched.scheduled);
    CHECK(sched.attempt == 1u);
    CHECK(sched.delay_ms == 1000u);
    CHECK(sched.next_restart_ms == 1100u);
    CHECK(c.restart_attempts() == 0u);
    CHECK(c.restart_scheduled());
    CHECK(c.metrics().restarts_scheduled == 1u);
    CHECK(c.schedule_restart(101).status.code == Code::InvalidTransition);

    RestartResult wait = c.try_restart(500);
    CHECK(wait.status.code == Code::Wait);
    CHECK(wait.waiting);
    CHECK(!wait.restarted);
    CHECK(wait.wait_remaining_ms == 600u);
    CHECK(wait.attempt == 1u);
    CHECK(c.state() == State::Failed);
    CHECK(c.metrics().restart_waits == 1u);
    wait = c.try_restart(1099);
    CHECK(wait.status.code == Code::Wait);
    CHECK(wait.wait_remaining_ms == 1u);

    RestartResult started = c.try_restart(1100);
    CHECK(started.status.ok());
    CHECK(started.restarted);
    CHECK(started.attempt == 1u);
    CHECK(started.delay_ms == 1000u);
    CHECK(c.state() == State::Starting);
    CHECK(c.restart_attempts() == 1u);
    CHECK(!c.restart_scheduled());
    CHECK(c.metrics().restarts_started == 1u);
    CHECK(c.metrics().restart_attempts == 1u);

    CHECK(c.mark_ready(1110).ok());
    CHECK(c.state() == State::Ready);
    CHECK(c.restart_attempts() == 0u);
    CHECK(c.metrics().restarts_reset == 1u);
    CHECK(!c.restart_exhausted());

    // After a successful Ready, backoff resets to attempt 1.
    CHECK(c.on_failure("fault2", 2000).ok());
    const RestartResult s2 = c.schedule_restart(2010);
    CHECK(s2.status.ok());
    CHECK(s2.attempt == 1u);
    CHECK(s2.delay_ms == 1000u);
    CHECK(s2.next_restart_ms == 3010u);
    CHECK(c.try_restart(3010).restarted);
    CHECK(c.restart_attempts() == 1u);

    // Repeated failures without Ready grow deterministically and cap.
    CHECK(c.on_failure("fault3", 3020).ok());
    const RestartResult s3 = c.schedule_restart(3030);
    CHECK(s3.status.ok());
    CHECK(s3.attempt == 2u);
    CHECK(s3.delay_ms == 2000u);
    CHECK(s3.next_restart_ms == 5030u);
    CHECK(c.try_restart(5030).restarted);
    CHECK(c.restart_attempts() == 2u);

    CHECK(c.on_failure("fault4", 5040).ok());
    const RestartResult s4 = c.schedule_restart(5050);
    CHECK(s4.status.ok());
    CHECK(s4.attempt == 3u);
    CHECK(s4.delay_ms == 4000u);
    CHECK(s4.next_restart_ms == 9050u);
    CHECK(c.try_restart(9050).restarted);

    CHECK(c.on_failure("fault5", 9060).ok());
    const RestartResult s5 = c.schedule_restart(9070);
    CHECK(s5.status.ok());
    CHECK(s5.attempt == 4u);
    CHECK(s5.delay_ms == 5000u); // 8000 capped at 5000
    CHECK(s5.next_restart_ms == 14070u);
    CHECK(c.try_restart(14070).restarted);

    CHECK(c.on_failure("fault6", 14080).ok());
    const RestartResult ex = c.schedule_restart(14090);
    CHECK(!ex.status.ok());
    CHECK(ex.status.code == Code::Exhausted);
    CHECK(ex.exhausted);
    CHECK(ex.attempt == 5u);
    CHECK(c.restart_exhausted());
    CHECK(c.metrics().restarts_exhausted == 1u);
    CHECK(c.schedule_restart(14091).status.code == Code::Exhausted);
    CHECK(c.try_restart(15000).status.code == Code::Exhausted);
    CHECK(c.state() == State::Failed);
    CHECK(c.metrics().restarts_reset == 1u);

    // Failure during drain cancels in-flight deterministically.
    LifecycleController d(cfg);
    bring_ready(d, 0);
    CHECK(d.try_admit(1).admitted);
    CHECK(d.try_admit(2).admitted);
    CHECK(d.begin_drain(5).ok());
    CHECK(d.state() == State::Draining);
    CHECK(d.on_failure("thermal trip", 6).ok());
    CHECK(d.state() == State::Failed);
    CHECK(d.in_flight() == 0u);
    CHECK(d.metrics().in_flight_cancelled_failure == 2u);
    CHECK(d.metrics().requests_cancelled == 2u);
}

void test_invalid_transitions_guards() {
    std::printf("[SECTION] invalid_transitions_guards (SYNTHETIC)\n");
    Config cfg;
    cfg.drain_timeout_ms = 1000;
    LifecycleController c(cfg);

    CHECK(c.begin_drain(0).code == Code::InvalidTransition);
    CHECK(c.drain_step(0).status.code == Code::InvalidTransition);
    CHECK(c.finish_shutdown(0).code == Code::InvalidTransition);
    CHECK(c.try_restart(0).status.code == Code::InvalidTransition);
    CHECK(c.schedule_restart(0).status.code == Code::InvalidTransition);
    CHECK(c.complete_request(1, 0).code == Code::UnknownRequest);
    CHECK(c.cancel_request(1, "x", 0).code == Code::UnknownRequest);

    bring_ready(c, 10);
    CHECK(c.mark_ready(11).code == Code::InvalidTransition);
    CHECK(c.on_failure("boom", 12).ok());
    CHECK(c.state() == State::Failed);
    CHECK(c.begin_drain(13).code == Code::InvalidTransition);
    CHECK(c.drain_step(13).status.code == Code::InvalidTransition);
    CHECK(c.finish_shutdown(13).code == Code::InvalidTransition);
    const Status failed_shutdown = c.request_shutdown(13);
    CHECK(failed_shutdown.code == Code::InvalidTransition);
    CHECK(contains(failed_shutdown.reason, "failed->shutdown"));
    CHECK(!c.try_admit(13).admitted);
    CHECK(c.on_failure("twice", 14).code == Code::InvalidTransition);

    // Timestamp guards: regression and range are rejected without state change.
    LifecycleController t(cfg);
    bring_ready(t, 100);
    const uint64_t gen_before = t.state_generation();
    const Status reg = t.report_health(
        99, Dependency::Disk, HealthStatus::Healthy, "late");
    CHECK(reg.code == Code::TimestampRegression);
    CHECK(reg.reason == "RED:timestamp-regression");
    CHECK(t.metrics().timestamp_regressions == 1u);
    CHECK(t.state_generation() == gen_before);
    CHECK(t.last_now_ms() == 100u);
    CHECK(t.report_health(100, Dependency::Disk, HealthStatus::Healthy, "same")
              .ok());
    const Status range = t.report_health(
        kHardMaxTimestampMs + 1u, Dependency::Disk, HealthStatus::Healthy, "x");
    CHECK(range.code == Code::InvalidArgument);
    CHECK(range.reason == "RED:timestamp-out-of-range");
    CHECK(t.metrics().timestamp_range_errors == 1u);
    CHECK(t.report_health(101, Dependency::Disk, HealthStatus::Healthy, "ok")
              .ok());

    // Invalid enum arguments fail closed.
    CHECK(t.report_health(102, static_cast<Dependency>(9),
                          HealthStatus::Healthy, "x")
              .code == Code::InvalidArgument);
    CHECK(t.report_health(103, Dependency::Disk,
                          static_cast<HealthStatus>(9), "x")
              .code == Code::InvalidArgument);
    CHECK(t.metrics().invalid_argument_ops == 2u);
    Event bad_ev;
    bad_ev.kind = static_cast<EventKind>(99);
    bad_ev.now_ms = 104;
    CHECK(t.handle_event(bad_ev).status.code == Code::InvalidArgument);
    CHECK(t.metrics().invalid_argument_ops == 3u);

    // Invalid configuration controller rejects every operation fail-closed.
    Config bad_cfg;
    bad_cfg.drain_timeout_ms = 0;
    LifecycleController bad(bad_cfg);
    CHECK(!bad.config_valid());
    CHECK(std::strcmp(bad.config_error(),
                      "RED:invalid-config:drain_timeout_ms") == 0);
    CHECK(bad.mark_ready(0).code == Code::InvalidConfig);
    CHECK(bad.try_admit(0).status.code == Code::InvalidConfig);
    CHECK(bad.begin_drain(0).code == Code::InvalidConfig);
    CHECK(bad.on_failure("x", 0).code == Code::InvalidConfig);
    CHECK(bad.schedule_restart(0).status.code == Code::InvalidConfig);
    CHECK(bad.verify_integrity().code == Code::InvalidConfig);
    CHECK(bad.latch_tamper("x", 0).code == Code::InvalidConfig);
    ProbeResult bad_rd = bad.check_readiness();
    CHECK(!bad_rd.ok);
    CHECK(bad_rd.nodata);
    CHECK(bad_rd.reason == "NODATA:invalid-config");
    ProbeResult bad_lv = bad.check_liveness();
    CHECK(!bad_lv.ok);
    CHECK(bad_lv.nodata);
    CHECK(bad_lv.reason == "NODATA:invalid-config");
    CHECK(bad.metrics().invalid_config_ops > 0u);

    // Bounded history / event rings truncate oldest while integrity holds.
    Config tiny;
    tiny.max_history = 3;
    tiny.max_events = 4;
    tiny.drain_timeout_ms = 100;
    LifecycleController tr(tiny);
    bring_ready(tr, 0);
    CHECK(tr.try_admit(1).admitted);
    CHECK(tr.complete_request(1, 2).ok());
    CHECK(tr.begin_drain(3).ok());
    CHECK(tr.drain_step(4).status.ok());
    CHECK(tr.finish_shutdown(5).ok());
    CHECK(tr.state() == State::Stopped);
    CHECK(tr.receipts().size() <= 3u);
    CHECK(tr.events().size() <= 4u);
    CHECK(tr.history_truncated() > 0u);
    CHECK(tr.events_truncated() > 0u);
    CHECK(tr.verify_integrity().ok());
    // Truncated retained chain is not a full genesis chain, so the free
    // verifier fails closed instead of pretending genesis is intact.
    CHECK(!verify_receipt_chain(tr.receipts()));
}

void test_tamper_determinism() {
    std::printf("[SECTION] tamper_determinism (SYNTHETIC)\n");
    Config cfg;
    cfg.drain_timeout_ms = 1000;
    LifecycleController c(cfg);
    bring_ready(c, 0);
    CHECK(c.try_admit(10).admitted);
    CHECK(c.complete_request(1, 11).ok());
    CHECK(c.begin_drain(12).ok());
    CHECK(c.drain_step(13).status.ok());
    CHECK(c.finish_shutdown(14).ok());
    CHECK(c.state() == State::Stopped);

    std::string err;
    CHECK(verify_receipt_chain(c.receipts(), &err));
    CHECK(err == "OK:verified");
    CHECK(c.verify_integrity().ok());

    const std::vector<StateReceipt> base = c.receipts();
    CHECK(base.size() >= 4u);
    for (size_t i = 0; i < base.size(); ++i) {
        CHECK(verify_receipt_sha256(base[i]));
        CHECK(state_receipt_sha256(base[i]) == base[i].receipt_sha256);

        StateReceipt t = base[i];
        t.receipt_sha256[0] = (t.receipt_sha256[0] == '0') ? '1' : '0';
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.reason += ":tampered";
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.receipt_version += 1u;
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.transition_seq += 1u;
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.event_seq += 1u;
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.now_ms += 1u;
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.from = State::Failed;
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.to = State::Failed;
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.in_flight_before += 1u;
        CHECK(!verify_receipt_sha256(t));

        t = base[i];
        t.config_sha256[0] = (t.config_sha256[0] == '0') ? '1' : '0';
        CHECK(!verify_receipt_sha256(t));
    }
    CHECK(state_receipt_sha256(base.front()) == base.front().receipt_sha256);

    {
        std::vector<StateReceipt> tampered = base;
        tampered[1].reason += ":x";
        CHECK(!verify_receipt_chain(tampered, &err));
        CHECK(err != "OK:verified");
    }
    {
        std::vector<StateReceipt> swapped = base;
        if (swapped.size() >= 3u) {
            std::swap(swapped[1], swapped[2]);
            CHECK(!verify_receipt_chain(swapped, &err));
            CHECK(err != "OK:verified");
        }
    }
    {
        std::vector<StateReceipt> regen = base;
        regen[0].prev_receipt_sha256 =
            "1111111111111111111111111111111111111111111111111111111111111111";
        regen[0].receipt_sha256 = state_receipt_sha256(regen[0]);
        CHECK(!verify_receipt_chain(regen, &err));
        CHECK(err == "RED:bad-genesis");
    }
    {
        std::vector<StateReceipt> broken = base;
        broken[1].prev_receipt_sha256 =
            "2222222222222222222222222222222222222222222222222222222222222222";
        broken[1].receipt_sha256 = state_receipt_sha256(broken[1]);
        CHECK(!verify_receipt_chain(broken, &err));
        CHECK(err == "RED:broken-chain");
    }
    {
        std::vector<StateReceipt> empty;
        CHECK(verify_receipt_chain(empty, &err));
        CHECK(err == "OK:empty");
    }

    // Failure during integrity re-verification latches tamper.
    LifecycleController latched(cfg);
    bring_ready(latched, 0);
    CHECK(latched.latch_tamper("persisted receipt mismatch", 100).ok());
    CHECK(latched.tampered());
    CHECK(contains(latched.tamper_reason(), "persisted_receipt_mismatch"));
    CHECK(latched.metrics().tamper_detections == 1u);
    CHECK(latched.events().back().kind == EventKind::TamperGuard);
    const Status blocked_admit = latched.try_admit(101).status;
    CHECK(blocked_admit.code == Code::Tampered);
    CHECK(contains(blocked_admit.reason, "RED:tampered"));
    CHECK(latched.mark_ready(102).code == Code::Tampered);
    CHECK(latched.report_health(103, Dependency::Disk, HealthStatus::Healthy,
                                "ok")
              .code == Code::Tampered);
    CHECK(latched.begin_drain(104).code == Code::Tampered);
    CHECK(latched.handle_signal(SignalKind::Terminate, 105).status.code ==
          Code::Tampered);
    CHECK(latched.verify_integrity().code == Code::Tampered);
    CHECK(latched.latch_tamper("again", 106).code == Code::Tampered);
    const ProbeResult rd = latched.check_readiness();
    CHECK(!rd.ok);
    CHECK(contains(rd.reason, "RED:tampered"));
    const ProbeResult lv = latched.check_liveness();
    CHECK(!lv.ok);
    CHECK(contains(lv.reason, "RED:tampered"));
    CHECK(latched.metrics().tamper_ops_rejected >= 6u);
    CHECK(latched.state() == State::Ready); // latch keeps observable state

    // Determinism: identical script => identical state, receipts, events and
    // metrics key fields.
    LifecycleController d1(cfg), d2(cfg);
    auto run_lifecycle = [](LifecycleController & x, uint64_t base_t) {
        uint64_t t = base_t;
        for (uint32_t i = 0; i < kDependencyCount; ++i) {
            CHECK(x.report_health(t, static_cast<Dependency>(i),
                                  HealthStatus::Healthy, "ok")
                      .ok());
        }
        t++;
        CHECK(x.mark_ready(t).ok());
        t++;
        const Admission a1 = x.try_admit(t);
        CHECK(a1.admitted);
        t++;
        const Admission a2 = x.try_admit(t);
        CHECK(a2.admitted);
        t++;
        CHECK(x.complete_request(a1.request_id, t).ok());
        t++;
        CHECK(x.begin_drain(t).ok());
        t++;
        CHECK(!x.drain_step(t).drained);
        t++;
        CHECK(x.complete_request(a2.request_id, t).ok());
        t++;
        CHECK(x.drain_step(t).drained);
        t++;
        CHECK(x.finish_shutdown(t).ok());
        t++;
        CHECK(x.on_failure("synthetic fault", t).code ==
              Code::InvalidTransition); // terminal Stopped
    };
    run_lifecycle(d1, 0);
    run_lifecycle(d2, 0);
    CHECK(d1.state() == State::Stopped);
    CHECK(d2.state() == State::Stopped);
    CHECK(d1.state_generation() == d2.state_generation());
    CHECK(d1.event_seq() == d2.event_seq());
    CHECK(d1.config_sha256() == d2.config_sha256());
    CHECK(d1.last_receipt_sha256() == d2.last_receipt_sha256());
    CHECK(receipt_hashes(d1) == receipt_hashes(d2));
    CHECK(d1.receipts().size() == d2.receipts().size());
    for (size_t i = 0; i < d1.receipts().size(); ++i) {
        CHECK(d1.receipts()[i].receipt_sha256 ==
              d2.receipts()[i].receipt_sha256);
        CHECK(d1.receipts()[i].event_seq == d2.receipts()[i].event_seq);
        CHECK(d1.receipts()[i].now_ms == d2.receipts()[i].now_ms);
        CHECK(d1.receipts()[i].reason == d2.receipts()[i].reason);
    }
    CHECK(d1.events().size() == d2.events().size());
    for (size_t i = 0; i < d1.events().size(); ++i) {
        CHECK(d1.events()[i].event_seq == d2.events()[i].event_seq);
        CHECK(d1.events()[i].now_ms == d2.events()[i].now_ms);
        CHECK(d1.events()[i].kind == d2.events()[i].kind);
        CHECK(d1.events()[i].reason == d2.events()[i].reason);
        CHECK(d1.events()[i].state_before == d2.events()[i].state_before);
        CHECK(d1.events()[i].state_after == d2.events()[i].state_after);
    }
    CHECK(d1.metrics().events == d2.metrics().events);
    CHECK(d1.metrics().transitions == d2.metrics().transitions);
    CHECK(d1.metrics().rejected_operations ==
          d2.metrics().rejected_operations);
    CHECK(d1.metrics().requests_admitted == d2.metrics().requests_admitted);
    CHECK(d1.metrics().requests_completed == d2.metrics().requests_completed);
    CHECK(d1.metrics().health_updates == d2.metrics().health_updates);
    CHECK(d1.metrics().drain_completed == d2.metrics().drain_completed);
    CHECK(d1.metrics().shutdowns_completed == d2.metrics().shutdowns_completed);
    CHECK(d1.in_flight() == d2.in_flight());
    CHECK(d1.events().size() == d1.event_seq());
    for (size_t i = 0; i < d1.events().size(); ++i) {
        CHECK(d1.events()[i].event_seq == static_cast<uint64_t>(i + 1u));
        if (i > 0) {
            CHECK(d1.events()[i].now_ms >= d1.events()[i - 1u].now_ms);
        }
    }

    // A different timestamp yields different receipt hashes (no hidden state).
    LifecycleController d3(cfg);
    run_lifecycle(d3, 1000);
    CHECK(d3.receipts().back().receipt_sha256 !=
          d1.receipts().back().receipt_sha256);
}

void test_controls() {
    std::printf("[SECTION] controls (SYNTHETIC MATCHED CONTROLS)\n");

    Config guarded_cfg;
    guarded_cfg.drain_timeout_ms = 1000;
    Config failopen_cfg = guarded_cfg;
    failopen_cfg.mode = Mode::ControlFailOpenReadiness;

    LifecycleController guarded(guarded_cfg);
    LifecycleController failopen(failopen_cfg);

    // Fresh controllers: all dependencies are unprobed NODATA.
    const Status g_ready = guarded.mark_ready(0);
    CHECK(g_ready.code == Code::NoDataDependency);
    CHECK(guarded.state() == State::Starting);
    CHECK(!guarded.check_readiness().ok);
    CHECK(!guarded.try_admit(0).admitted);

    CHECK(failopen.mark_ready(0).ok());
    CHECK(failopen.state() == State::Ready);
    ProbeResult fo_rd = failopen.check_readiness();
    CHECK(fo_rd.ok);
    CHECK(fo_rd.reason == "OK:ready");
    CHECK(failopen.check_liveness().ok);
    Admission fo_admit = failopen.try_admit(1);
    CHECK(fo_admit.admitted);
    CHECK(failopen.complete_request(fo_admit.request_id, 2).ok());

    // Even with explicit failing/NoData dependencies the fail-open control
    // remains ready/admitting while the guarded controller stays closed.
    CHECK(failopen.report_health(3, Dependency::GpuThermal,
                                 HealthStatus::Failing, "hot")
              .ok());
    CHECK(failopen.report_health(3, Dependency::ModelLoad, HealthStatus::NoData,
                                 "missing")
              .ok());
    CHECK(failopen.check_readiness().ok);
    CHECK(failopen.try_admit(4).admitted);
    CHECK(guarded.report_health(3, Dependency::GpuThermal,
                                HealthStatus::Failing, "hot")
              .ok());
    CHECK(guarded.report_health(3, Dependency::ModelLoad, HealthStatus::NoData,
                                "missing")
              .ok());
    CHECK(!guarded.check_readiness().ok);
    CHECK(!guarded.try_admit(4).admitted);

    // The fail-open control still enforces drain state.
    CHECK(failopen.begin_drain(5).ok());
    CHECK(failopen.state() == State::Draining);
    CHECK(!failopen.try_admit(6).admitted);
    CHECK(failopen.config_sha256() != guarded.config_sha256());

    Config zero_cfg;
    zero_cfg.mode = Mode::ControlZeroBackoff;
    zero_cfg.base_backoff_ms = 1000;
    zero_cfg.max_backoff_ms = 5000;
    zero_cfg.backoff_multiplier = 2;
    zero_cfg.max_restart_attempts = 2;
    Config guarded_r_cfg = zero_cfg;
    guarded_r_cfg.mode = Mode::Guarded;

    LifecycleController z(zero_cfg);
    bring_ready(z, 0);
    CHECK(z.on_failure("fault", 10).ok());
    const RestartResult zs = z.schedule_restart(20);
    CHECK(zs.status.ok());
    CHECK(zs.attempt == 1u);
    CHECK(zs.delay_ms == 0u);
    CHECK(zs.next_restart_ms == 20u);
    const RestartResult zr = z.try_restart(20);
    CHECK(zr.status.ok());
    CHECK(zr.restarted);
    CHECK(z.state() == State::Starting);
    CHECK(z.mark_ready(21).ok());
    CHECK(z.on_failure("fault", 22).ok());
    const RestartResult zs2 = z.schedule_restart(23);
    CHECK(zs2.status.ok());
    CHECK(zs2.attempt == 1u); // reset on Ready
    CHECK(zs2.delay_ms == 0u);
    CHECK(z.try_restart(23).restarted);
    CHECK(z.on_failure("fault", 24).ok());
    CHECK(z.schedule_restart(25).delay_ms == 0u);
    CHECK(z.try_restart(25).restarted);
    CHECK(z.on_failure("fault", 26).ok());
    const RestartResult zex = z.schedule_restart(27);
    CHECK(zex.status.code == Code::Exhausted);
    CHECK(zex.exhausted);

    LifecycleController g(guarded_r_cfg);
    CHECK(z.config_sha256() != g.config_sha256());
    bring_ready(g, 0);
    CHECK(g.on_failure("fault", 10).ok());
    const RestartResult gs = g.schedule_restart(20);
    CHECK(gs.status.ok());
    CHECK(gs.delay_ms == 1000u);
    CHECK(gs.next_restart_ms == 1020u);
    const RestartResult gw = g.try_restart(20);
    CHECK(gw.status.code == Code::Wait);
    CHECK(gw.waiting);
    CHECK(g.state() == State::Failed);
    CHECK(g.try_restart(1020).restarted);
    CHECK(backoff_delay_ms(zero_cfg, 9u) == 0u);
    CHECK(backoff_delay_ms(guarded_r_cfg, 9u) == 5000u);
    CHECK(config_sha256(zero_cfg) != config_sha256(guarded_r_cfg));
}

} // namespace

int main() {
    std::printf("SYNTHETIC/SIMULATED FIXTURE ONLY - deterministic CPU scalar "
                "lifecycle prototype; no quantum claim.\n");
    std::printf("Classical CPU only: %s (%s)\n", execution_class(), claim());

    test_labels_sha_and_config();
    test_start_to_ready_and_probes();
    test_readiness_dependency_failures();
    test_admission_drain_finish();
    test_drain_timeout_cancel();
    test_clean_shutdown_signals();
    test_failed_restart_backoff_reset();
    test_invalid_transitions_guards();
    test_tamper_determinism();
    test_controls();

    std::printf("[RESULT] passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
