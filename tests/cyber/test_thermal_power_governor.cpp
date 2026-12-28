// Standalone C++17 unit test for cyber_llama::thermal_governor (R158
// clean-room deterministic thermal/power-aware admission governor prototype).
// Zero external test framework dependencies.
//
// IMPORTANT: every telemetry reading in this test is SYNTHETIC. This is NOT a
// live thermal/power measurement, benchmark, or hardware claim. It only
// exercises deterministic policy behavior (state transitions, hysteresis,
// cooldown recovery, fail-closed NODATA, overrides, quiet-hours composition,
// determinism/receipt tamper checks and a matched fixed-threshold control).
// Classical CPU only: no quantum behavior or speedup is claimed.

#include "cyber_llama/thermal_power_governor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::thermal_governor;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Clearly synthetic baseline reading.
TelemetryReading synthetic_reading(uint64_t ts, double cpu_c = 45.0,
                                   double gpu_c = 40.0, double power_w = 40.0) {
    TelemetryReading r;
    r.timestamp_ms = ts;
    r.origin = TelemetryOrigin::Synthetic;
    r.cpu_temp = TempSensor{true, cpu_c};
    r.gpu_temp = TempSensor{true, gpu_c};
    r.power = PowerSensor{true, power_w, PowerSource::Rapl};
    r.battery = BatterySensor{false, false, true, 100.0};
    r.fan = FanSensor{true, 1200.0};
    r.throttle_flags = 0u;
    return r;
}

bool starts_with(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

void test_claim_and_config_validation() {
    std::printf("[SECTION] claim_and_config_validation (SYNTHETIC)\n");
    CHECK(std::strcmp(governor_execution_class(), "classical-cpu-deterministic") == 0);
    const std::string claim = governor_claim();
    CHECK(claim.find("classical") != std::string::npos);
    CHECK(claim.find("quantum") != std::string::npos); // explicit no-quantum scope
    CHECK(claim.find("no quantum claim") != std::string::npos);
    CHECK(governor_state_name(GovernorState::Normal) != nullptr);
    CHECK(admission_action_name(AdmissionAction::DenyNoData) != nullptr);
    CHECK(std::strcmp(power_source_name(PowerSource::Rapl), "rapl") == 0);
    CHECK(std::strcmp(telemetry_origin_name(TelemetryOrigin::Synthetic), "synthetic") == 0);

    // Status reason tokens and NODATA classification.
    CHECK(std::strcmp(governor_status_reason(GovernorStatus::Ok), "OK") == 0);
    CHECK(starts_with(governor_status_reason(GovernorStatus::OkOverrideUnreadable), "OK:override"));
    CHECK(!governor_status_is_nodata(GovernorStatus::Ok));
    CHECK(!governor_status_is_nodata(GovernorStatus::OkOverrideUnreadable));
    CHECK(governor_status_is_nodata(GovernorStatus::NoDataSensorsUnreadable));
    CHECK(starts_with(governor_status_reason(GovernorStatus::NoDataSensorsUnreadable), "NODATA:"));
    CHECK(starts_with(governor_status_reason(GovernorStatus::NoDataQuietHours), "NODATA:"));

    GovernorConfig cfg;
    CHECK(config_valid(cfg));
    CHECK(config_error(cfg) == "OK");
    ThermalPowerGovernor good(cfg);
    CHECK(good.config_valid());
    CHECK(is_hex64(good.config_digest()));

    // Invalid configs fail closed with typed NODATA and no thermal mutation.
    std::vector<GovernorConfig> bad;
    {
        GovernorConfig c = cfg;
        c.max_parallel_slots = 0;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.warn_parallel_slots = 1;
        c.throttle_parallel_slots = 2;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.quiet_hours_parallel_slots = 5;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.thresholds.cpu_temp.warn_exit = 75.0;
        c.thresholds.cpu_temp.warn_enter = 70.0;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.thresholds.gpu_temp.deny_enter = kNaN;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.cooldown_ms = kMaxCooldownMs + 1u;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.max_timestamp_ms = 0u;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.max_forward_gap_ms = 0u;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.required_sensors = 0u;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.required_sensors = 0x80000000u;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.min_fan_rpm = kNaN;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.quiet_start_hour = 24u;
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.allow_unreadable_override = true;
        c.unreadable_override_tag.clear();
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.allow_unreadable_override = true;
        c.unreadable_override_tag = "   ";
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        c.allow_quiet_hours = true;
        c.quiet_override_tag = "";
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        RoutePolicy rp;
        rp.route = "batch";
        rp.allow_unreadable_override = true;
        rp.unreadable_override_tag = "";
        c.route_policies.push_back(rp);
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        RoutePolicy rp;
        rp.route = "batch";
        c.route_policies.push_back(rp);
        c.route_policies.push_back(rp);
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        RoutePolicy rp;
        rp.route = "";
        c.route_policies.push_back(rp);
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        RoutePolicy rp;
        rp.route = "batch";
        rp.max_parallel_slots = 9; // exceeds global max
        c.route_policies.push_back(rp);
        bad.push_back(c);
    }
    {
        GovernorConfig c = cfg;
        RoutePolicy rp;
        rp.route = "batch";
        rp.max_parallel_slots = 1; // inherits warn=2 > max=1
        c.route_policies.push_back(rp);
        bad.push_back(c);
    }
    for (size_t i = 0; i < bad.size(); ++i) {
        CHECK_MSG(!config_valid(bad[i]), "invalid config must be rejected");
        const std::string err = config_error(bad[i]);
        CHECK_MSG(starts_with(err, "NODATA:"), err);
        ThermalPowerGovernor g(bad[i]);
        CHECK(!g.config_valid());
        GovernorDecision d = g.evaluate(synthetic_reading(1000), "", 12);
        CHECK(d.status == GovernorStatus::InvalidConfig);
        CHECK(!d.admitted);
        CHECK(d.action == AdmissionAction::DenyNoData);
        CHECK(starts_with(d.reason, "NODATA:"));
        CHECK(g.stats().invalid_config_ticks == 1u);
        CHECK(g.state() == GovernorState::Normal);
    }

    // SHA-256 known vector for "abc" (FIPS 180-4).
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_normal_warn_throttle_deny_transitions() {
    std::printf("[SECTION] normal_warn_throttle_deny_transitions (SYNTHETIC)\n");
    ThermalPowerGovernor gov;
    TelemetryReading r = synthetic_reading(1000, 45.0, 40.0, 40.0);
    GovernorDecision d = gov.evaluate(r, "", 12);
    CHECK(d.status == GovernorStatus::Ok);
    CHECK(d.state == GovernorState::Normal);
    CHECK(d.action == AdmissionAction::Admit);
    CHECK(d.admitted);
    CHECK(!d.throttled);
    CHECK(d.effective_parallel_slots == 4u);
    CHECK(d.reason == "OK");
    CHECK(d.telemetry_used);
    CHECK(d.observed_cpu_temp_c == 45.0);
    CHECK(is_hex64(d.receipt_sha256));
    CHECK(verify_decision_sha256(d));

    r = synthetic_reading(11000, 72.0, 40.0, 40.0);
    d = gov.evaluate(r, "", 12);
    CHECK(d.status == GovernorStatus::Ok);
    CHECK(d.state == GovernorState::Warn);
    CHECK(d.action == AdmissionAction::Admit);
    CHECK(d.admitted);
    CHECK(d.effective_parallel_slots == 2u);
    CHECK(d.reason == "OK:warn");

    r = synthetic_reading(21000, 84.0, 40.0, 40.0);
    d = gov.evaluate(r, "", 12);
    CHECK(d.status == GovernorStatus::Ok);
    CHECK(d.state == GovernorState::Throttle);
    CHECK(d.action == AdmissionAction::Throttle);
    CHECK(d.admitted);
    CHECK(d.throttled);
    CHECK(d.effective_parallel_slots == 1u);
    CHECK(d.reason == "OK:throttle");

    r = synthetic_reading(31000, 94.0, 40.0, 40.0);
    d = gov.evaluate(r, "", 12);
    CHECK(d.status == GovernorStatus::Ok);
    CHECK(d.state == GovernorState::Deny);
    CHECK(d.action == AdmissionAction::Deny);
    CHECK(!d.admitted);
    CHECK(d.effective_parallel_slots == 0u);
    CHECK(d.reason == "DENY:thermal-policy");

    const GovernorStats & st = gov.stats();
    CHECK(st.ticks == 4u);
    CHECK(st.admitted == 3u);
    CHECK(st.denied_thermal == 1u);
    CHECK(st.escalations == 3u);
    CHECK(st.state_transitions == 3u);
    CHECK(st.ticks_normal == 1u);
    CHECK(st.ticks_warn == 1u);
    CHECK(st.ticks_throttle == 1u);
    CHECK(st.ticks_deny == 1u);

    // GPU, power, battery/AC, fan and throttle flags are all policy inputs.
    {
        ThermalPowerGovernor g;
        CHECK(g.evaluate(synthetic_reading(1000, 45.0, 40.0, 40.0), "", 12).state ==
              GovernorState::Normal);
        GovernorDecision a = g.evaluate(synthetic_reading(2000, 45.0, 86.0, 40.0), "", 12);
        CHECK(a.state == GovernorState::Throttle);
        GovernorDecision b = g.evaluate(synthetic_reading(3000, 45.0, 94.0, 40.0), "", 12);
        CHECK(b.state == GovernorState::Deny);
        CHECK(!b.admitted);
    }
    {
        ThermalPowerGovernor g;
        CHECK(g.evaluate(synthetic_reading(1000, 45.0, 40.0, 40.0), "", 12).state ==
              GovernorState::Normal);
        CHECK(g.evaluate(synthetic_reading(2000, 45.0, 40.0, 96.0), "", 12).state ==
              GovernorState::Throttle);
        CHECK(g.evaluate(synthetic_reading(3000, 45.0, 40.0, 131.0), "", 12).state ==
              GovernorState::Deny);
    }
    {
        ThermalPowerGovernor g;
        TelemetryReading br = synthetic_reading(1000, 45.0, 40.0, 40.0);
        br.battery = BatterySensor{true, true, false, 28.0};
        GovernorDecision a = g.evaluate(br, "", 12);
        CHECK(a.state == GovernorState::Warn);
        br.timestamp_ms = 2000;
        br.battery.percent = 14.0;
        GovernorDecision b = g.evaluate(br, "", 12);
        CHECK(b.state == GovernorState::Throttle);
        br.timestamp_ms = 3000;
        br.battery.percent = 4.0;
        GovernorDecision c = g.evaluate(br, "", 12);
        CHECK(c.state == GovernorState::Deny);

        // Same low battery on AC is ignored.
        ThermalPowerGovernor ac;
        TelemetryReading on_ac = synthetic_reading(1000, 45.0, 40.0, 40.0);
        on_ac.battery = BatterySensor{true, true, true, 4.0};
        GovernorDecision d = ac.evaluate(on_ac, "", 12);
        CHECK(d.state == GovernorState::Normal);
        CHECK(d.admitted);
    }
    {
        ThermalPowerGovernor g;
        TelemetryReading low_fan = synthetic_reading(1000, 45.0, 40.0, 40.0);
        low_fan.fan.rpm = 100.0;
        CHECK(g.evaluate(low_fan, "", 12).state == GovernorState::Warn);

        ThermalPowerGovernor f;
        TelemetryReading flags = synthetic_reading(1000, 45.0, 40.0, 40.0);
        flags.throttle_flags = kThrottleCpuThermal;
        CHECK(f.evaluate(flags, "", 12).state == GovernorState::Throttle);
        flags.timestamp_ms = 2000;
        flags.throttle_flags = kThrottleCriticalThermal;
        CHECK(f.evaluate(flags, "", 12).state == GovernorState::Deny);
        flags.timestamp_ms = 3000;
        flags.throttle_flags = kThrottleFanFailure;
        CHECK(f.evaluate(flags, "", 12).state == GovernorState::Deny);
    }
    {
        ThermalPowerGovernor g;
        TelemetryReading no_power = synthetic_reading(1000, 45.0, 40.0, 40.0);
        no_power.power.readable = false; // optional RAPL/hwmon power absent
        GovernorDecision d = g.evaluate(no_power, "", 12);
        CHECK(d.status == GovernorStatus::Ok);
        CHECK(d.state == GovernorState::Normal);
        CHECK(std::isnan(d.observed_power_w));
    }
}

void test_hysteresis_full() {
    std::printf("[SECTION] hysteresis_full (SYNTHETIC)\n");
    GovernorConfig cfg;
    cfg.cooldown_ms = 0u;

    // High-side deny hysteresis: 90C is above deny_exit=87 and holds Deny.
    ThermalPowerGovernor gov(cfg);
    CHECK(gov.evaluate(synthetic_reading(1000, 94.0), "", 12).state == GovernorState::Deny);
    CHECK(gov.evaluate(synthetic_reading(2000, 90.0), "", 12).state == GovernorState::Deny);
    CHECK(gov.evaluate(synthetic_reading(3000, 87.0), "", 12).state ==
          GovernorState::Throttle); // one step with cooldown=0
    CHECK(gov.evaluate(synthetic_reading(4000, 64.0), "", 12).state ==
          GovernorState::Warn);
    CHECK(gov.evaluate(synthetic_reading(5000, 65.0), "", 12).state ==
          GovernorState::Normal); // release at inclusive warn_exit

    // 69C/71C oscillation around warn_enter holds Warn after the first tick.
    ThermalPowerGovernor hold(cfg);
    uint64_t hold_ts = 1000;
    CHECK(hold.evaluate(synthetic_reading(hold_ts, 71.0), "", 12).state ==
          GovernorState::Warn);
    const uint64_t base_transitions = hold.stats().state_transitions;
    for (int i = 0; i < 12; ++i) {
        hold_ts += 1000;
        const double cpu = (i % 2 == 0) ? 69.0 : 71.0;
        GovernorDecision hd = hold.evaluate(synthetic_reading(hold_ts, cpu), "", 12);
        CHECK(hd.status == GovernorStatus::Ok);
        CHECK_MSG(hd.state == GovernorState::Warn,
                  "69C is above warn_exit=65 and must hold warn");
        CHECK(hd.admitted);
        CHECK(hd.effective_parallel_slots == 2u);
    }
    CHECK(hold.stats().state_transitions == base_transitions);
    hold_ts += 1000;
    CHECK(hold.evaluate(synthetic_reading(hold_ts, 65.0), "", 12).state ==
          GovernorState::Normal);

    // Low-side battery hysteresis: 26% is below warn_exit=35 and holds Warn.
    ThermalPowerGovernor b(cfg);
    TelemetryReading br = synthetic_reading(1000);
    br.battery = BatterySensor{true, true, false, 28.0};
    CHECK(b.evaluate(br, "", 12).state == GovernorState::Warn);
    br.timestamp_ms = 2000;
    br.battery.percent = 26.0; // <= warn_exit? release for low band is >=35
    CHECK(b.evaluate(br, "", 12).state == GovernorState::Warn);
    br.timestamp_ms = 3000;
    br.battery.percent = 35.0;
    CHECK(b.evaluate(br, "", 12).state == GovernorState::Normal);

    // Matched fixed-threshold/no-hysteresis control chatters on the same trace.
    GovernorConfig osc_cfg;
    osc_cfg.cooldown_ms = 0u;
    ThermalPowerGovernor osc_gov(osc_cfg);
    uint64_t ts = 1000;
    uint64_t gov_changes = 0;
    uint64_t fixed_changes = 0;
    GovernorState prev_gov = GovernorState::Normal;
    bool have_prev = false;
    GovernorState prev_fixed = GovernorState::Normal;
    bool have_prev_fixed = false;
    uint64_t gov_admitted = 0;
    uint64_t fixed_admitted = 0;
    const int ticks = 24;
    for (int i = 0; i < ticks; ++i) {
        const double cpu = (i % 2 == 0) ? 71.0 : 69.0;
        const TelemetryReading r = synthetic_reading(ts, cpu);
        GovernorDecision d = osc_gov.evaluate(r, "", 12);
        FixedThresholdResult f = evaluate_fixed_threshold(osc_cfg, r, "", 12);
        CHECK(d.status == GovernorStatus::Ok);
        CHECK(f.status == GovernorStatus::Ok);
        if (d.admitted) ++gov_admitted;
        if (f.admitted) ++fixed_admitted;
        if (have_prev && d.state != prev_gov) ++gov_changes;
        if (have_prev_fixed && f.state != prev_fixed) ++fixed_changes;
        prev_gov = d.state;
        prev_fixed = f.state;
        have_prev = true;
        have_prev_fixed = true;
        ts += 1000;
    }
    CHECK_MSG(gov_changes == 0u, "after initial warn, oscillation must not chatter");
    CHECK_MSG(fixed_changes >= 20u, "fixed threshold control chatters on the same trace");
    CHECK(gov_changes < fixed_changes);
    CHECK(gov_admitted == static_cast<uint64_t>(ticks));
    CHECK(fixed_admitted == static_cast<uint64_t>(ticks));

    // Sanity: fixed control uses only enter thresholds (69C -> Normal).
    FixedThresholdResult f69 = evaluate_fixed_threshold(osc_cfg, synthetic_reading(ts, 69.0), "", 12);
    CHECK(f69.state == GovernorState::Normal);
    FixedThresholdResult f71 = evaluate_fixed_threshold(osc_cfg, synthetic_reading(ts, 71.0), "", 12);
    CHECK(f71.state == GovernorState::Warn);
}

void test_recovery_after_cooldown() {
    std::printf("[SECTION] recovery_after_cooldown (SYNTHETIC)\n");
    ThermalPowerGovernor gov; // default cooldown_ms = 30000
    GovernorDecision d = gov.evaluate(synthetic_reading(1000, 94.0), "", 12);
    CHECK(d.state == GovernorState::Deny);
    CHECK(!d.admitted);

    // Cool reading before cooldown expires: must stay Deny (fail safe).
    d = gov.evaluate(synthetic_reading(5000, 50.0), "", 12);
    CHECK(d.state == GovernorState::Deny);
    CHECK(!d.admitted);
    CHECK(d.action == AdmissionAction::Deny);
    CHECK(gov.stats().recoveries == 0u);

    // Exactly one step per cooldown window: Deny -> Throttle.
    d = gov.evaluate(synthetic_reading(31000, 50.0), "", 12);
    CHECK(d.state == GovernorState::Throttle);
    CHECK(d.admitted);
    CHECK(d.action == AdmissionAction::Throttle);
    CHECK(d.effective_parallel_slots == 1u);

    // Dwell resets on each recovery step.
    d = gov.evaluate(synthetic_reading(40000, 50.0), "", 12);
    CHECK(d.state == GovernorState::Throttle);

    d = gov.evaluate(synthetic_reading(61000, 50.0), "", 12);
    CHECK(d.state == GovernorState::Warn);
    CHECK(d.admitted);
    CHECK(d.effective_parallel_slots == 2u);

    // One millisecond early: still Warn.
    d = gov.evaluate(synthetic_reading(90999, 50.0), "", 12);
    CHECK(d.state == GovernorState::Warn);

    d = gov.evaluate(synthetic_reading(91000, 50.0), "", 12);
    CHECK(d.state == GovernorState::Normal);
    CHECK(d.admitted);
    CHECK(d.action == AdmissionAction::Admit);
    CHECK(d.effective_parallel_slots == 4u);
    CHECK(d.reason == "OK");

    const GovernorStats & st = gov.stats();
    CHECK(st.escalations == 1u);
    CHECK(st.recoveries == 3u);
    CHECK(st.state_transitions == 4u);
    CHECK(st.admitted == 5u);
    CHECK(st.denied_thermal == 2u);
}

void test_unreadable_sensor_nodata_and_overrides() {
    std::printf("[SECTION] unreadable_sensor_nodata_and_overrides (SYNTHETIC)\n");
    {
        ThermalPowerGovernor gov;
        TelemetryReading r = synthetic_reading(1000);
        r.cpu_temp.readable = false;
        GovernorDecision d = gov.evaluate(r, "", 12);
        CHECK(d.status == GovernorStatus::NoDataSensorsUnreadable);
        CHECK(governor_status_is_nodata(d.status));
        CHECK(!d.admitted);
        CHECK(d.action == AdmissionAction::DenyNoData);
        CHECK(d.effective_parallel_slots == 0u);
        CHECK(d.reason == "NODATA:sensors-unreadable");
        CHECK(!d.telemetry_used);
        CHECK(d.state == GovernorState::Normal);
        CHECK(gov.stats().denied_nodata == 1u);
        CHECK(gov.stats().rejected_readings == 1u);

        // GPU sensor unreadable also fails closed under default requirements.
        TelemetryReading g = synthetic_reading(2000);
        g.gpu_temp.readable = false;
        GovernorDecision dg = gov.evaluate(g, "", 12);
        CHECK(dg.status == GovernorStatus::NoDataSensorsUnreadable);
        CHECK(!dg.admitted);
        CHECK(starts_with(dg.reason, "NODATA:"));
    }
    {
        GovernorConfig cfg;
        cfg.required_sensors = kRequireCpuTemp | kRequireGpuTemp | kRequirePower;
        ThermalPowerGovernor gov(cfg);
        TelemetryReading r = synthetic_reading(1000);
        r.power.readable = false;
        GovernorDecision d = gov.evaluate(r, "", 12);
        CHECK(d.status == GovernorStatus::NoDataSensorsUnreadable);
        CHECK(!d.admitted);
    }
    {
        // Explicit global opt-in override: conservative throttle, never cool.
        GovernorConfig cfg;
        cfg.allow_unreadable_override = true;
        cfg.unreadable_override_tag = "operator:r158-bench";
        ThermalPowerGovernor gov(cfg);
        TelemetryReading r = synthetic_reading(1000);
        r.cpu_temp.readable = false;
        GovernorDecision d = gov.evaluate(r, "", 12);
        CHECK(d.status == GovernorStatus::OkOverrideUnreadable);
        CHECK(d.admitted);
        CHECK(d.state == GovernorState::Throttle);
        CHECK(d.action == AdmissionAction::Throttle);
        CHECK(d.throttled);
        CHECK(d.unreadable_override_used);
        CHECK(!d.telemetry_used);
        CHECK(d.override_tag == "operator:r158-bench");
        CHECK(d.effective_parallel_slots == 1u);
        CHECK(d.reason == "OK:override-unreadable-conservative-throttle");
        CHECK(gov.stats().overrides_unreadable == 1u);
    }
    {
        // Per-route opt-in override only applies to that route.
        GovernorConfig cfg;
        RoutePolicy rp;
        rp.route = "batch";
        rp.allow_unreadable_override = true;
        rp.unreadable_override_tag = "operator:batch-maintenance";
        cfg.route_policies.push_back(rp);

        TelemetryReading r = synthetic_reading(1000);
        r.gpu_temp.readable = false;

        ThermalPowerGovernor batch_gov(cfg);
        GovernorDecision db = batch_gov.evaluate(r, "batch", 12);
        CHECK(db.status == GovernorStatus::OkOverrideUnreadable);
        CHECK(db.admitted);
        CHECK(db.unreadable_override_used);
        CHECK(db.override_tag == "operator:batch-maintenance");
        CHECK(db.effective_parallel_slots == 1u);

        ThermalPowerGovernor default_gov(cfg);
        GovernorDecision dd = default_gov.evaluate(r, "interactive", 12);
        CHECK(dd.status == GovernorStatus::NoDataSensorsUnreadable);
        CHECK(!dd.admitted);
        CHECK(!dd.unreadable_override_used);
        CHECK(starts_with(dd.reason, "NODATA:"));
    }
    {
        // Route policy thresholds, slots and requirements are honored.
        GovernorConfig cfg;
        RoutePolicy rp;
        rp.route = "strict-cpu";
        rp.has_thresholds = true;
        rp.thresholds.cpu_temp = HighThresholdBand{50.0, 45.0, 55.0, 50.0, 60.0, 55.0};
        rp.max_parallel_slots = 3u;
        rp.warn_parallel_slots = 2u;
        rp.throttle_parallel_slots = 1u;
        rp.quiet_hours_parallel_slots = 1u;
        cfg.route_policies.push_back(rp);

        TelemetryReading warm = synthetic_reading(1000, 52.0, 40.0, 40.0);
        ThermalPowerGovernor gov(cfg);
        GovernorDecision strict = gov.evaluate(warm, "strict-cpu", 12);
        CHECK(strict.state == GovernorState::Warn);
        CHECK(strict.admitted);
        CHECK(strict.effective_parallel_slots == 2u);

        ThermalPowerGovernor gov2(cfg);
        GovernorDecision plain = gov2.evaluate(warm, "other", 12);
        CHECK(plain.state == GovernorState::Normal);
        CHECK(plain.effective_parallel_slots == 4u);

        TelemetryReading cool = synthetic_reading(1000, 45.0, 40.0, 40.0);
        ThermalPowerGovernor gov3(cfg);
        GovernorDecision capped = gov3.evaluate(cool, "strict-cpu", 12);
        CHECK(capped.state == GovernorState::Normal);
        CHECK(capped.effective_parallel_slots == 3u); // route max cap
    }
}

void test_invalid_and_nonfinite_readings() {
    std::printf("[SECTION] invalid_and_nonfinite_readings (SYNTHETIC)\n");
    auto expect_rejection = [](const char * label,
                               void (*mutate)(TelemetryReading &),
                               GovernorStatus expected) {
        ThermalPowerGovernor gov;
        GovernorDecision base = gov.evaluate(synthetic_reading(1000), "", 12);
        CHECK(base.status == GovernorStatus::Ok);
        TelemetryReading bad = synthetic_reading(2000);
        mutate(bad);
        GovernorDecision d = gov.evaluate(bad, "", 12);
        CHECK_MSG(d.status == expected, label);
        CHECK_MSG(!d.admitted, label);
        CHECK_MSG(d.action == AdmissionAction::DenyNoData, label);
        CHECK_MSG(governor_status_is_nodata(d.status), label);
        CHECK_MSG(starts_with(d.reason, "NODATA:"), label);
        CHECK_MSG(d.effective_parallel_slots == 0u, label);
        CHECK_MSG(gov.state() == GovernorState::Normal, label);
        CHECK_MSG(gov.stats().rejected_readings == 1u, label);
    };

    expect_rejection("cpu NaN", [](TelemetryReading & r) {
        r.cpu_temp.celsius = kNaN;
    }, GovernorStatus::NoDataNonFinite);
    expect_rejection("gpu Inf", [](TelemetryReading & r) {
        r.gpu_temp.celsius = kInf;
    }, GovernorStatus::NoDataNonFinite);
    expect_rejection("power NaN (readable optional)", [](TelemetryReading & r) {
        r.power.watts = kNaN;
    }, GovernorStatus::NoDataNonFinite);
    expect_rejection("battery NaN", [](TelemetryReading & r) {
        r.battery = BatterySensor{true, true, false, kNaN};
    }, GovernorStatus::NoDataNonFinite);
    expect_rejection("fan NaN", [](TelemetryReading & r) {
        r.fan.rpm = kNaN;
    }, GovernorStatus::NoDataNonFinite);
    expect_rejection("cpu 300C", [](TelemetryReading & r) {
        r.cpu_temp.celsius = 300.0;
    }, GovernorStatus::NoDataInvalidReading);
    expect_rejection("cpu -61C", [](TelemetryReading & r) {
        r.cpu_temp.celsius = -61.0;
    }, GovernorStatus::NoDataInvalidReading);
    expect_rejection("power -1W", [](TelemetryReading & r) {
        r.power.watts = -1.0;
    }, GovernorStatus::NoDataInvalidReading);
    expect_rejection("power 5001W", [](TelemetryReading & r) {
        r.power.watts = 5001.0;
    }, GovernorStatus::NoDataInvalidReading);
    expect_rejection("battery 150%", [](TelemetryReading & r) {
        r.battery = BatterySensor{true, true, false, 150.0};
    }, GovernorStatus::NoDataInvalidReading);
    expect_rejection("fan -5rpm", [](TelemetryReading & r) {
        r.fan.rpm = -5.0;
    }, GovernorStatus::NoDataInvalidReading);
    expect_rejection("unknown throttle flag", [](TelemetryReading & r) {
        r.throttle_flags = 1u << 31u;
    }, GovernorStatus::NoDataInvalidReading);

    // Invalid local hour rejected fail-closed.
    {
        ThermalPowerGovernor gov;
        GovernorDecision d = gov.evaluate(synthetic_reading(1000), "", 24u);
        CHECK(d.status == GovernorStatus::NoDataInvalidReading);
        CHECK(!d.admitted);
        CHECK(starts_with(d.reason, "NODATA:"));
    }
    // State is not mutated by a rejected reading.
    {
        ThermalPowerGovernor gov;
        CHECK(gov.evaluate(synthetic_reading(1000, 72.0), "", 12).state ==
              GovernorState::Warn);
        TelemetryReading bad = synthetic_reading(2000, kNaN);
        GovernorDecision d = gov.evaluate(bad, "", 12);
        CHECK(d.status == GovernorStatus::NoDataNonFinite);
        CHECK(d.state == GovernorState::Warn);
        CHECK(gov.state() == GovernorState::Warn);
        CHECK(gov.evaluate(synthetic_reading(3000, 72.0), "", 12).state ==
              GovernorState::Warn);
    }
    // Timestamp guards: regression, forward gap bound, absolute bound.
    {
        ThermalPowerGovernor gov;
        CHECK(gov.evaluate(synthetic_reading(1000), "", 12).status == GovernorStatus::Ok);
        GovernorDecision reg = gov.evaluate(synthetic_reading(500), "", 12);
        CHECK(reg.status == GovernorStatus::NoDataTimestampRegression);
        CHECK(!reg.admitted);
        CHECK(starts_with(reg.reason, "NODATA:"));
        CHECK(gov.last_timestamp_ms() == 1000u);

        // Clock can resume after a rejected regression.
        CHECK(gov.evaluate(synthetic_reading(1500), "", 12).status == GovernorStatus::Ok);

        // Equal timestamps are allowed (zero dt dwell).
        CHECK(gov.evaluate(synthetic_reading(1500), "", 12).status == GovernorStatus::Ok);

        // 60001 ms gap exceeds max_forward_gap_ms=60000.
        GovernorDecision gap = gov.evaluate(synthetic_reading(1500 + 60001), "", 12);
        CHECK(gap.status == GovernorStatus::NoDataTimestampGap);
        CHECK(!gap.admitted);
        CHECK(gov.last_timestamp_ms() == 1500u);

        // Exactly max_forward_gap_ms is accepted.
        CHECK(gov.evaluate(synthetic_reading(1500 + 60000), "", 12).status ==
              GovernorStatus::Ok);

        ThermalPowerGovernor big;
        GovernorDecision inv = big.evaluate(
                synthetic_reading(kDefaultMaxTimestampMs + 1u), "", 12);
        CHECK(inv.status == GovernorStatus::NoDataInvalidTimestamp);
        CHECK(!inv.admitted);
    }
}

void test_quiet_hours_and_override_composition() {
    std::printf("[SECTION] quiet_hours_and_override_composition (SYNTHETIC)\n");
    {
        ThermalPowerGovernor gov;
        const uint64_t ts = 1000;
        GovernorDecision night = gov.evaluate(synthetic_reading(ts), "", 23);
        CHECK(night.status == GovernorStatus::NoDataQuietHours);
        CHECK(!night.admitted);
        CHECK(night.action == AdmissionAction::DenyNoData);
        CHECK(night.quiet_hours);
        CHECK(!night.quiet_override_used);
        CHECK(night.effective_parallel_slots == 0u);
        CHECK(night.reason == "NODATA:quiet-hours");
        CHECK(night.telemetry_used);
        CHECK(night.state == GovernorState::Normal);
        CHECK(gov.stats().denied_quiet == 1u);

        // Wrap-around: [22, 7). 6 is quiet, 7 is not; 21 not, 22 quiet.
        ThermalPowerGovernor g2;
        CHECK(g2.evaluate(synthetic_reading(1000), "", 6).status ==
              GovernorStatus::NoDataQuietHours);
        CHECK(g2.evaluate(synthetic_reading(2000), "", 7).status == GovernorStatus::Ok);
        CHECK(g2.evaluate(synthetic_reading(3000), "", 21).status == GovernorStatus::Ok);
        CHECK(g2.evaluate(synthetic_reading(4000), "", 22).status ==
              GovernorStatus::NoDataQuietHours);
    }
    {
        GovernorConfig cfg;
        cfg.allow_quiet_hours = true;
        cfg.quiet_override_tag = "operator:nightly-maintenance";
        ThermalPowerGovernor gov(cfg);

        GovernorDecision warn = gov.evaluate(synthetic_reading(1000, 72.0), "", 23);
        CHECK(warn.status == GovernorStatus::Ok);
        CHECK(warn.admitted);
        CHECK(warn.state == GovernorState::Warn);
        CHECK(warn.quiet_hours);
        CHECK(warn.quiet_override_used);
        CHECK(warn.effective_parallel_slots == 1u); // min(warn 2, quiet 1)
        CHECK(warn.reason == "OK:warn:quiet-override");

        // Thermal Deny still denies during an overridden quiet window.
        GovernorDecision deny = gov.evaluate(synthetic_reading(2000, 94.0), "", 23);
        CHECK(deny.status == GovernorStatus::Ok);
        CHECK(deny.state == GovernorState::Deny);
        CHECK(!deny.admitted);
        CHECK(deny.action == AdmissionAction::Deny);
        CHECK(deny.quiet_hours);
        CHECK(deny.reason == "DENY:thermal-policy");
    }
    {
        // Per-route quiet override and unreadable+quiet composition.
        GovernorConfig cfg;
        RoutePolicy rp;
        rp.route = "nightly";
        rp.allow_quiet_hours = true;
        rp.quiet_override_tag = "operator:nightly-route";
        cfg.route_policies.push_back(rp);
        TelemetryReading r = synthetic_reading(1000);
        ThermalPowerGovernor nightly(cfg);
        GovernorDecision dn = nightly.evaluate(r, "nightly", 23);
        CHECK(dn.status == GovernorStatus::Ok);
        CHECK(dn.admitted);
        CHECK(dn.quiet_override_used);
        CHECK(dn.effective_parallel_slots == 1u);

        ThermalPowerGovernor other(cfg);
        GovernorDecision do_ = other.evaluate(r, "other", 23);
        CHECK(do_.status == GovernorStatus::NoDataQuietHours);
        CHECK(!do_.admitted);

        // Unreadable override alone does not bypass quiet hours.
        GovernorConfig ucfg;
        ucfg.allow_unreadable_override = true;
        ucfg.unreadable_override_tag = "operator:unreadable-only";
        TelemetryReading unreadable = synthetic_reading(1000);
        unreadable.cpu_temp.readable = false;
        ThermalPowerGovernor u1(ucfg);
        GovernorDecision d1 = u1.evaluate(unreadable, "", 23);
        CHECK(d1.status == GovernorStatus::NoDataQuietHours);
        CHECK(!d1.admitted);
        CHECK(!d1.unreadable_override_used);

        // Both explicit overrides compose: conservative throttle with quiet flag.
        GovernorConfig both = ucfg;
        both.allow_quiet_hours = true;
        both.quiet_override_tag = "operator:both-overrides";
        ThermalPowerGovernor u2(both);
        GovernorDecision d2 = u2.evaluate(unreadable, "", 23);
        CHECK(d2.status == GovernorStatus::OkOverrideUnreadable);
        CHECK(d2.admitted);
        CHECK(d2.state == GovernorState::Throttle);
        CHECK(d2.unreadable_override_used);
        CHECK(d2.quiet_override_used);
        CHECK(d2.effective_parallel_slots == 1u);
        CHECK(d2.reason ==
              "OK:override-unreadable-conservative-throttle:quiet-override");

        // Matched fixed control honors the same overrides.
        FixedThresholdResult f2 = evaluate_fixed_threshold(both, unreadable, "", 23);
        CHECK(f2.status == GovernorStatus::OkOverrideUnreadable);
        CHECK(f2.admitted);
        CHECK(f2.state == GovernorState::Throttle);
        CHECK(f2.unreadable_override_used);
        CHECK(f2.quiet_override_used);
    }
}

void test_synthetic_trace_no_starvation() {
    std::printf("[SECTION] synthetic_trace_no_starvation (SYNTHETIC)\n");
    // Hot episode followed by cool readings spaced past the cooldown.
    ThermalPowerGovernor gov;
    uint64_t hot_denied = 0;
    for (int i = 0; i < 6; ++i) {
        const TelemetryReading r = synthetic_reading(
                1000u + static_cast<uint64_t>(i) * 1000u, 94.0);
        GovernorDecision d = gov.evaluate(r, "", 12);
        CHECK(d.state == GovernorState::Deny);
        if (!d.admitted) ++hot_denied;
    }
    CHECK(hot_denied == 6u);
    CHECK(gov.stats().denied_thermal == 6u);

    uint64_t cool_admitted = 0;
    uint64_t ts = 36000u; // 30000 ms gap after last hot tick (within gap guard)
    GovernorState final_state = GovernorState::Normal;
    uint32_t final_slots = 0;
    for (int i = 0; i < 6; ++i) {
        GovernorDecision d = gov.evaluate(synthetic_reading(ts, 50.0), "", 12);
        CHECK(d.status == GovernorStatus::Ok);
        if (d.admitted) ++cool_admitted;
        final_state = d.state;
        final_slots = d.effective_parallel_slots;
        ts += 30000u;
    }
    CHECK_MSG(cool_admitted >= 4u, "cool trace must recover and admit, not starve");
    CHECK(final_state == GovernorState::Normal);
    CHECK(final_slots == 4u);
    CHECK(gov.stats().recoveries == 3u);

    // High-frequency oscillation trace with fixed-threshold matched control:
    // governor enters Warn once, fixed control toggles every tick.
    GovernorConfig cfg;
    cfg.cooldown_ms = 0u;
    ThermalPowerGovernor g(cfg);
    std::vector<TelemetryReading> trace;
    for (int i = 0; i < 30; ++i) {
        trace.push_back(synthetic_reading(
                1000u + static_cast<uint64_t>(i) * 1000u,
                (i % 2 == 0) ? 71.0 : 69.0));
    }
    uint64_t g_switches = 0;
    uint64_t f_switches = 0;
    uint64_t g_admit = 0;
    uint64_t f_admit = 0;
    bool have_g = false;
    bool have_f = false;
    GovernorState prev_g = GovernorState::Normal;
    GovernorState prev_f = GovernorState::Normal;
    for (const TelemetryReading & r : trace) {
        GovernorDecision gd = g.evaluate(r, "", 12);
        FixedThresholdResult fd = evaluate_fixed_threshold(cfg, r, "", 12);
        if (gd.admitted) ++g_admit;
        if (fd.admitted) ++f_admit;
        if (have_g && gd.state != prev_g) ++g_switches;
        if (have_f && fd.state != prev_f) ++f_switches;
        prev_g = gd.state;
        prev_f = fd.state;
        have_g = true;
        have_f = true;
    }
    CHECK(g_switches == 0u);
    CHECK_MSG(f_switches >= 20u, "fixed control oscillates on borderline trace");
    CHECK(g_switches < f_switches);
    CHECK(g_admit == trace.size());
    CHECK(f_admit == trace.size());
}

void test_determinism_receipts_and_tamper() {
    std::printf("[SECTION] determinism_receipts_and_tamper (SYNTHETIC)\n");
    GovernorConfig cfg;
    cfg.cooldown_ms = 5000u;
    RoutePolicy rp;
    rp.route = "batch";
    rp.max_parallel_slots = 3u;
    rp.warn_parallel_slots = 2u;
    rp.throttle_parallel_slots = 1u;
    rp.quiet_hours_parallel_slots = 1u;
    cfg.route_policies.push_back(rp);

    std::vector<TelemetryReading> trace;
    trace.push_back(synthetic_reading(1000, 45.0));
    trace.push_back(synthetic_reading(3000, 72.0));
    trace.push_back(synthetic_reading(8000, 84.0));
    trace.push_back(synthetic_reading(13000, 94.0));
    trace.push_back(synthetic_reading(20000, 50.0));
    trace.push_back(synthetic_reading(25000, 50.0));

    const std::vector<std::string> routes = {"", "batch", "batch", "interactive", "batch", ""};
    const std::vector<uint32_t> hours = {12, 12, 12, 12, 12, 12};

    ThermalPowerGovernor g1(cfg);
    ThermalPowerGovernor g2(cfg);
    std::vector<GovernorDecision> d1s;
    std::vector<GovernorDecision> d2s;
    for (size_t i = 0; i < trace.size(); ++i) {
        GovernorDecision a = g1.evaluate(trace[i], routes[i], hours[i]);
        GovernorDecision b = g2.evaluate(trace[i], routes[i], hours[i]);
        CHECK(a.status == b.status);
        CHECK(a.state == b.state);
        CHECK(a.action == b.action);
        CHECK(a.admitted == b.admitted);
        CHECK(a.effective_parallel_slots == b.effective_parallel_slots);
        CHECK(a.reason == b.reason);
        CHECK(a.config_sha256 == b.config_sha256);
        CHECK(a.telemetry_sha256 == b.telemetry_sha256);
        CHECK(a.receipt_sha256 == b.receipt_sha256);
        CHECK(verify_decision_sha256(a));
        CHECK(verify_decision_sha256(b));
        CHECK(is_hex64(a.receipt_sha256));
        d1s.push_back(a);
        d2s.push_back(b);
    }
    CHECK(g1.stats().ticks == trace.size());
    CHECK(g1.stats().admitted == g2.stats().admitted);
    CHECK(g1.stats().state_transitions == g2.stats().state_transitions);

    // Config digest sensitivity.
    GovernorConfig other_cfg = cfg;
    other_cfg.cooldown_ms = 5001u;
    CHECK(config_sha256(cfg) != config_sha256(other_cfg));
    CHECK(config_sha256(cfg) == config_sha256(cfg));
    CHECK(g1.config_digest() == config_sha256(cfg));

    // Telemetry digest sensitivity.
    CHECK(telemetry_sha256(trace[0]) == telemetry_sha256(trace[0]));
    CHECK(telemetry_sha256(trace[0]) != telemetry_sha256(trace[1]));

    // Reset reproduces the exact same sequence/receipts.
    g1.reset();
    CHECK(g1.stats().ticks == 0u);
    CHECK(g1.state() == GovernorState::Normal);
    CHECK(!g1.has_last_timestamp());
    for (size_t i = 0; i < trace.size(); ++i) {
        GovernorDecision a = g1.evaluate(trace[i], routes[i], hours[i]);
        CHECK(a.receipt_sha256 == d1s[i].receipt_sha256);
        CHECK(a.state == d1s[i].state);
        CHECK(a.admitted == d1s[i].admitted);
    }

    // Tamper detection on every receipt-bound surface.
    const GovernorDecision valid = d1s[3];
    CHECK(verify_decision_sha256(valid));
    CHECK(is_hex64(valid.receipt_sha256));

    GovernorDecision t = valid;
    t.state = GovernorState::Normal;
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.admitted = !t.admitted;
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.effective_parallel_slots += 1u;
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.reason += "!";
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.observed_cpu_temp_c += 1.0;
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.config_sha256[0] = (t.config_sha256[0] == 'a') ? 'b' : 'a';
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.telemetry_sha256[0] = (t.telemetry_sha256[0] == 'a') ? 'b' : 'a';
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.receipt_sha256[0] = (t.receipt_sha256[0] == 'a') ? 'b' : 'a';
    CHECK(!verify_decision_sha256(t));
    t = valid;
    t.receipt_sha256 = "short";
    CHECK(!verify_decision_sha256(t));

    // Rejected reading also has deterministic receipt and canonical NaN digest.
    ThermalPowerGovernor ga(cfg);
    ThermalPowerGovernor gb(cfg);
    TelemetryReading bad1 = synthetic_reading(1000, kNaN);
    TelemetryReading bad2 = synthetic_reading(1000, kNaN);
    GovernorDecision da = ga.evaluate(bad1, "", 12);
    GovernorDecision db = gb.evaluate(bad2, "", 12);
    CHECK(da.status == GovernorStatus::NoDataNonFinite);
    CHECK(da.receipt_sha256 == db.receipt_sha256);
    CHECK(verify_decision_sha256(da));
}

void test_synthetic_trace_source_abstraction() {
    std::printf("[SECTION] synthetic_trace_source_abstraction (SYNTHETIC)\n");
    std::vector<TelemetryReading> readings;
    readings.push_back(synthetic_reading(1000, 45.0));
    TelemetryReading hot = synthetic_reading(2000, 84.0);
    hot.origin = TelemetryOrigin::Injected;
    hot.power.source = PowerSource::Hwmon;
    readings.push_back(hot);

    SyntheticTraceSource src(readings);
    CHECK(std::strcmp(src.name(), "synthetic-trace") == 0);
    CHECK(src.remaining() == 2u);
    TelemetryReading out;
    CHECK(src.next(out));
    CHECK(out.timestamp_ms == 1000u);
    CHECK(src.next(out));
    CHECK(out.timestamp_ms == 2000u);
    CHECK(out.origin == TelemetryOrigin::Injected);
    CHECK(out.power.source == PowerSource::Hwmon);
    CHECK(!src.next(out));
    CHECK(src.remaining() == 0u);
    src.reset();
    CHECK(src.remaining() == 2u);
    CHECK(src.next(out));
    CHECK(out.timestamp_ms == 1000u);
}

} // namespace

int main() {
    std::printf("R158 thermal/power governor tests "
                "(SYNTHETIC traces only; classical CPU; no live thermal claim)\n");
    test_claim_and_config_validation();
    test_normal_warn_throttle_deny_transitions();
    test_hysteresis_full();
    test_recovery_after_cooldown();
    test_unreadable_sensor_nodata_and_overrides();
    test_invalid_and_nonfinite_readings();
    test_quiet_hours_and_override_composition();
    test_synthetic_trace_no_starvation();
    test_determinism_receipts_and_tamper();
    test_synthetic_trace_source_abstraction();
    std::printf("passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
