#pragma once

// -----------------------------------------------------------------------------
// thermal_power_governor.hpp - clean-room deterministic thermal/power-aware
// admission governor prototype (R158).
//
// CLAIM BOUNDARY (read first):
//   This is a purely CLASSICAL CPU, deterministic control-plane policy
//   prototype. It performs no hardware measurement, no live benchmark and no
//   learning. It makes NO quantum algorithm, quantum device or quantum speedup
//   claim. Telemetry is an abstraction: callers inject synthetic/scripted or
//   host-derived readings (CPU/GPU temperature, optional RAPL/hwmon power,
//   battery/AC, fan, throttle flags). All unit-test fixtures are explicitly
//   synthetic.
//
// Responsibilities:
//   * typed telemetry validation (unreadable required sensors, non-finite
//     values, out-of-domain readings, unknown throttle flags, non-monotonic or
//     out-of-bounds timestamps => typed NODATA, fail closed, never assume cool);
//   * hysteresis bands with Normal -> Warn -> Throttle -> Deny states; rising
//     breaches escalate immediately, falling readings must cross explicit exit
//     thresholds before recovery is even considered;
//   * cooldown/minimum-dwell before bounded step-down recovery (one state per
//     cooldown window), preventing both oscillation/chattering and permanent
//     throttling/starvation;
//   * per-route policy overrides (thresholds, sensor requirements, slots,
//     explicit opt-in unreadable-sensor and quiet-hours overrides with a
//     non-empty operator tag);
//   * quiet-hours composition with thermal policy (quiet hours fail closed as
//     NODATA:quiet-hours unless explicitly overridden; thermal Deny still
//     denies; overridden quiet hours cap slots);
//   * deterministic decisions with stable reason tokens, canonical config /
//     telemetry / decision SHA-256 receipts (FIPS 180-4 implemented locally),
//     and receipt tamper verification;
//   * a matched stateless fixed-threshold/no-hysteresis control for synthetic
//     trace comparison.
//
// No wall-clock reads and no randomness: callers supply the monotonic
// timestamp (ms) and local hour so decisions and receipts are reproducible.
// The live C ABI is untouched; nothing here is exported through
// cyber_llama_ext.h.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace thermal_governor {

inline constexpr uint32_t kGovernorReceiptVersion = 1u;

// Required-sensor bitmask. Zero is rejected; at least one sensor must be
// required so telemetry absence cannot silently fail open.
constexpr uint32_t kRequireCpuTemp = 1u << 0u;
constexpr uint32_t kRequireGpuTemp = 1u << 1u;
constexpr uint32_t kRequirePower   = 1u << 2u;
constexpr uint32_t kRequireBattery = 1u << 3u;
constexpr uint32_t kAllRequireMask =
        kRequireCpuTemp | kRequireGpuTemp | kRequirePower | kRequireBattery;

// OS / firmware / synthetic throttle flags. Unknown bits are rejected.
constexpr uint32_t kThrottleCpuThermal     = 1u << 0u;
constexpr uint32_t kThrottleGpuThermal     = 1u << 1u;
constexpr uint32_t kThrottlePowerLimit     = 1u << 2u;
constexpr uint32_t kThrottleCriticalThermal = 1u << 3u;
constexpr uint32_t kThrottleFanFailure     = 1u << 4u;
constexpr uint32_t kThrottleBatteryLow     = 1u << 5u;
constexpr uint32_t kThrottleExternal       = 1u << 6u;
constexpr uint32_t kAllThrottleFlags =
        kThrottleCpuThermal | kThrottleGpuThermal | kThrottlePowerLimit |
        kThrottleCriticalThermal | kThrottleFanFailure |
        kThrottleBatteryLow | kThrottleExternal;

// Telemetry domain bounds (validated only for readable sensors).
constexpr double kMinTempCelsius = -60.0;
constexpr double kMaxTempCelsius = 250.0;
constexpr double kMinPowerWatts = 0.0;
constexpr double kMaxPowerWatts = 5000.0;
constexpr double kMinBatteryPercent = 0.0;
constexpr double kMaxBatteryPercent = 100.0;
constexpr double kMinFanRpm = 0.0;
constexpr double kMaxFanRpm = 100000.0;

constexpr uint64_t kDefaultMaxTimestampMs = 1ULL << 52u; // bounded monotonic ms
constexpr uint64_t kMaxCooldownMs = 86400000ULL;         // one day

const char * governor_execution_class() noexcept;
const char * governor_claim() noexcept;

enum class GovernorState : int32_t {
    Normal   = 0,
    Warn     = 1,
    Throttle = 2,
    Deny     = 3,
};

const char * governor_state_name(GovernorState state) noexcept;

enum class AdmissionAction : int32_t {
    Admit      = 0,
    Throttle   = 1,
    Deny       = 2,
    DenyNoData = 3,
};

const char * admission_action_name(AdmissionAction action) noexcept;

enum class GovernorStatus : int32_t {
    Ok                          = 0,
    OkOverrideUnreadable        = 1, // explicit opt-in, conservative throttle
    NoDataSensorsUnreadable     = -1,
    NoDataNonFinite             = -2,
    NoDataInvalidReading        = -3,
    NoDataTimestampRegression   = -4,
    NoDataTimestampGap          = -5,
    NoDataInvalidTimestamp      = -6,
    NoDataQuietHours            = -7,
    InvalidConfig               = -8,
    Tampered                    = -9,
};

// Stable token: "OK", "OK:override-..." or "NODATA:<reason>".
const char * governor_status_reason(GovernorStatus status) noexcept;
bool governor_status_is_nodata(GovernorStatus status) noexcept;

enum class PowerSource : int32_t {
    Unknown   = 0,
    Synthetic = 1,
    Rapl      = 2,
    Hwmon     = 3,
    Battery   = 4,
};

const char * power_source_name(PowerSource source) noexcept;

enum class TelemetryOrigin : int32_t {
    Synthetic = 0,
    Injected  = 1,
    Sysfs     = 2,
    Rapl      = 3,
};

const char * telemetry_origin_name(TelemetryOrigin origin) noexcept;

// ---- telemetry abstraction --------------------------------------------------

// A sensor is explicitly readable or explicitly unreadable (typed absence).
// Values of unreadable sensors are ignored by validation and policy.
struct TempSensor {
    bool   readable = false;
    double celsius  = 0.0;
};

struct PowerSensor {
    bool        readable = false;
    double      watts    = 0.0;
    PowerSource source   = PowerSource::Unknown;
};

struct BatterySensor {
    bool   present  = false;
    bool   readable = false;
    bool   ac_online = true;
    double percent  = 100.0;
};

struct FanSensor {
    bool   readable = false;
    double rpm      = 0.0;
};

struct TelemetryReading {
    uint64_t         timestamp_ms   = 0;
    TempSensor       cpu_temp{};
    TempSensor       gpu_temp{};
    PowerSensor      power{};
    BatterySensor    battery{};
    FanSensor        fan{};
    uint32_t         throttle_flags = 0;
    TelemetryOrigin  origin         = TelemetryOrigin::Synthetic;
};

// Host adapters (sysfs/RAPL/etc.) populate TelemetryReading and return false
// when no reading is available. The policy never reads host files itself.
class TelemetrySource {
public:
    virtual ~TelemetrySource() = default;
    virtual bool next(TelemetryReading & out) = 0;
    virtual const char * name() const noexcept = 0;
};

// Deterministic injectable/scripted trace source (tests and offline replay).
class SyntheticTraceSource : public TelemetrySource {
public:
    SyntheticTraceSource() = default;
    explicit SyntheticTraceSource(std::vector<TelemetryReading> readings);

    bool next(TelemetryReading & out) override;
    const char * name() const noexcept override { return "synthetic-trace"; }
    size_t remaining() const noexcept;
    void reset() noexcept;

private:
    std::vector<TelemetryReading> readings_;
    size_t cursor_ = 0;
};

// ---- thresholds and policy configuration -----------------------------------

// High-side bands (temperature/power): enter when value >= *_enter, hold while
// value > *_exit, release when value <= *_exit.
struct HighThresholdBand {
    double warn_enter     = 70.0;
    double warn_exit      = 65.0;
    double throttle_enter = 82.0;
    double throttle_exit  = 77.0;
    double deny_enter     = 92.0;
    double deny_exit      = 87.0;
};

// Low-side bands (battery percent, used only while on battery): enter when
// value <= *_enter, hold while value < *_exit, release when value >= *_exit.
struct LowThresholdBand {
    double deny_enter     = 5.0;
    double deny_exit      = 10.0;
    double throttle_enter = 15.0;
    double throttle_exit  = 20.0;
    double warn_enter     = 30.0;
    double warn_exit      = 35.0;
};

struct ThresholdSet {
    HighThresholdBand cpu_temp{70.0, 65.0, 82.0, 77.0, 92.0, 87.0};
    HighThresholdBand gpu_temp{75.0, 70.0, 85.0, 80.0, 93.0, 88.0};
    HighThresholdBand power_w{65.0, 55.0, 95.0, 85.0, 130.0, 115.0};
    LowThresholdBand  battery_pct{5.0, 10.0, 15.0, 20.0, 30.0, 35.0};
};

struct RoutePolicy {
    std::string route;                       // non-empty, unique route id

    // 0 => inherit global value. Effective values must satisfy
    // 1 <= throttle <= warn <= max and quiet <= max.
    uint32_t max_parallel_slots         = 0;
    uint32_t warn_parallel_slots        = 0;
    uint32_t throttle_parallel_slots    = 0;
    uint32_t quiet_hours_parallel_slots = 0;

    uint32_t required_sensors = 0;           // 0 => inherit global mask
    bool     has_thresholds   = false;
    ThresholdSet thresholds{};

    // Explicit opt-in overrides require a non-empty printable tag (<=128).
    bool        allow_unreadable_override = false;
    std::string unreadable_override_tag;
    bool        allow_quiet_hours = false;
    std::string quiet_override_tag;
};

struct GovernorConfig {
    uint32_t max_parallel_slots         = 4u;
    uint32_t warn_parallel_slots        = 2u;
    uint32_t throttle_parallel_slots    = 1u;
    uint32_t quiet_hours_parallel_slots = 1u;

    ThresholdSet thresholds{};

    // Minimum dwell before a downward recovery step. Recovery moves at most
    // one state per cooldown window (Deny -> Throttle -> Warn -> Normal).
    uint64_t cooldown_ms = 30000ULL;

    // Bounded monotonic timestamp guards.
    uint64_t max_timestamp_ms   = kDefaultMaxTimestampMs;
    uint64_t max_forward_gap_ms = 60000ULL;

    uint32_t required_sensors = kRequireCpuTemp | kRequireGpuTemp;

    bool   enforce_fan_min_rpm = true;
    double min_fan_rpm         = 300.0;

    // Explicit opt-in overrides; when enabled the tag must be non-empty.
    bool        allow_unreadable_override = false;
    std::string unreadable_override_tag;
    uint32_t    quiet_start_hour = 22u; // inclusive, [0,23]
    uint32_t    quiet_end_hour   = 7u;  // exclusive, [0,23]; start==end disables
    bool        allow_quiet_hours = false;
    std::string quiet_override_tag;

    std::vector<RoutePolicy> route_policies;
};

// "OK" when valid, otherwise "NODATA:invalid-config:<detail>".
std::string config_error(const GovernorConfig & cfg);
bool config_valid(const GovernorConfig & cfg);

// ---- canonical digests / receipts (self-contained SHA-256) ------------------

std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

std::string config_sha256(const GovernorConfig & cfg);
std::string telemetry_sha256(const TelemetryReading & reading);

struct GovernorDecision {
    uint32_t           receipt_version = kGovernorReceiptVersion;
    GovernorStatus     status          = GovernorStatus::Ok;
    GovernorState      state           = GovernorState::Normal;
    AdmissionAction    action          = AdmissionAction::DenyNoData;
    bool               admitted        = false;
    bool               throttled       = false;
    bool               quiet_hours     = false;
    bool               quiet_override_used       = false;
    bool               unreadable_override_used  = false;
    bool               telemetry_used  = false;

    std::string route;
    std::string override_tag;
    std::string reason;
    uint32_t    local_hour = 0u;
    uint64_t    timestamp_ms = 0u;
    uint32_t    effective_parallel_slots = 0u;
    uint32_t    instantaneous_tier = 0u;

    // Observed readable values bound into the receipt (NaN when absent/unused).
    double observed_cpu_temp_c = std::numeric_limits<double>::quiet_NaN();
    double observed_gpu_temp_c = std::numeric_limits<double>::quiet_NaN();
    double observed_power_w    = std::numeric_limits<double>::quiet_NaN();

    std::string telemetry_sha256;
    std::string config_sha256;
    std::string receipt_sha256;
};

std::string decision_sha256(const GovernorDecision & decision);
bool verify_decision_sha256(const GovernorDecision & decision);

struct GovernorStats {
    uint64_t ticks = 0;
    uint64_t admitted = 0;
    uint64_t denied_thermal = 0;
    uint64_t denied_nodata = 0;
    uint64_t denied_quiet = 0;
    uint64_t overrides_unreadable = 0;
    uint64_t overrides_quiet = 0;
    uint64_t rejected_readings = 0;
    uint64_t invalid_config_ticks = 0;
    uint64_t escalations = 0;
    uint64_t recoveries = 0;
    uint64_t state_transitions = 0;
    uint64_t ticks_normal = 0;
    uint64_t ticks_warn = 0;
    uint64_t ticks_throttle = 0;
    uint64_t ticks_deny = 0;
};

// ---- stateful deterministic governor ---------------------------------------

class ThermalPowerGovernor {
public:
    explicit ThermalPowerGovernor(GovernorConfig cfg = {});

    bool config_valid() const noexcept { return config_valid_; }
    const std::string & config_error() const noexcept { return config_error_; }
    const GovernorConfig & config() const noexcept { return cfg_; }
    const std::string & config_digest() const noexcept { return config_sha256_; }

    GovernorState state() const noexcept { return state_; }
    bool has_last_timestamp() const noexcept { return has_last_timestamp_; }
    uint64_t last_timestamp_ms() const noexcept { return last_timestamp_ms_; }
    const GovernorStats & stats() const noexcept { return stats_; }

    // Evaluate one reading. `route` selects an optional RoutePolicy (empty or
    // unknown route uses global policy). `local_hour` is caller-supplied in
    // [0,23]; out-of-range hours are rejected as invalid readings fail-closed.
    GovernorDecision evaluate(const TelemetryReading & reading,
                              const std::string & route = std::string(),
                              uint32_t local_hour = 12u);

    // Reset thermal state, timestamp guard and counters (config unchanged).
    void reset();

private:
    GovernorConfig cfg_;
    bool           config_valid_ = false;
    std::string    config_error_ = "OK";
    std::string    config_sha256_;
    GovernorState  state_ = GovernorState::Normal;
    uint64_t       state_entered_ms_ = 0;
    bool           has_last_timestamp_ = false;
    uint64_t       last_timestamp_ms_ = 0;
    GovernorStats  stats_{};
};

// ---- matched stateless fixed-threshold/no-hysteresis control ----------------

struct FixedThresholdResult {
    GovernorStatus     status = GovernorStatus::Ok;
    GovernorState      state = GovernorState::Normal;
    AdmissionAction    action = AdmissionAction::DenyNoData;
    bool               admitted = false;
    bool               quiet_hours = false;
    bool               quiet_override_used = false;
    bool               unreadable_override_used = false;
    uint32_t           effective_parallel_slots = 0u;
    uint32_t           instantaneous_tier = 0u;
    std::string        reason;
};

// Same validation, thresholds' enter values, routes, overrides and quiet-hours
// composition, but NO hysteresis and NO cooldown and NO state/timestamp
// history. Stateless; intended only as a matched synthetic-trace control.
FixedThresholdResult evaluate_fixed_threshold(
        const GovernorConfig & cfg,
        const TelemetryReading & reading,
        const std::string & route = std::string(),
        uint32_t local_hour = 12u);

} // namespace thermal_governor
} // namespace cyber_llama
