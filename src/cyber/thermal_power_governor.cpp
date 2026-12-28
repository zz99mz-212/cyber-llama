// Clean-room deterministic thermal/power-aware admission governor prototype.
// Classical CPU policy only; no hardware measurement, no quantum claim.
// See include/cyber_llama/thermal_power_governor.hpp for the contract.

#include "cyber_llama/thermal_power_governor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace thermal_governor {

namespace {

constexpr size_t kSha256DigestBytes = 32u;
constexpr size_t kMaxTagLength = 128u;
constexpr size_t kMaxRouteNameLength = 128u;

inline bool is_finite(double v) noexcept {
    return std::isfinite(v);
}

inline bool valid_text_token(const std::string & s, size_t max_len) noexcept {
    if (s.empty() || s.size() > max_len) return false;
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7fu) return false;
    }
    return true;
}

bool valid_override_tag(const std::string & tag) noexcept {
    if (!valid_text_token(tag, kMaxTagLength)) return false;
    for (unsigned char c : tag) {
        if (c != ' ' && c != '\t') return true;
    }
    return false; // all whitespace is not an explicit operator tag
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0;
        if (buffer_len_ > 0u) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0u;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer_, data + offset, rem);
            buffer_len_ = rem;
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0u;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        uint8_t len_be[8];
        for (size_t i = 0u; i < 8u; ++i) {
            len_be[7u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        for (size_t i = 0u; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[4u * i + 1u] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[4u * i + 2u] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0u;
        buffer_len_ = 0u;
        std::memset(buffer_, 0, sizeof(buffer_));
    }

    void transform(const uint8_t block[64]) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (uint32_t i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^
                                (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^
                                (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (uint32_t i = 0u; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8]{};
    uint64_t total_bytes_ = 0u;
    uint8_t  buffer_[64]{};
    size_t   buffer_len_ = 0u;
};

std::string to_hex(const uint8_t * bytes, size_t len) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0u; i < len; ++i) {
        out[2u * i] = kHex[(bytes[i] >> 4u) & 0x0fu];
        out[2u * i + 1u] = kHex[bytes[i] & 0x0fu];
    }
    return out;
}

// ---- deterministic canonical serialization helpers -------------------------

void append_u32(std::string & out, uint32_t v) {
    for (uint32_t i = 0u; i < 4u; ++i) {
        out.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_u64(std::string & out, uint64_t v) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        out.push_back(static_cast<char>((v >> (8u * i)) & 0xffu));
    }
}

void append_i32(std::string & out, int32_t v) {
    append_u32(out, static_cast<uint32_t>(v));
}

void append_bool(std::string & out, bool v) {
    append_u32(out, v ? 1u : 0u);
}

// Canonical double: +0.0 for both zeros; fixed sentinels for NaN and infinities
// so non-finite rejection receipts are platform/payload independent.
void append_double(std::string & out, double v) {
    static_assert(sizeof(double) == sizeof(uint64_t), "IEEE-754 binary64 required");
    uint64_t bits = 0u;
    if (std::isnan(v)) {
        bits = 0x7ff8000000000000ULL;
    } else if (std::isinf(v)) {
        bits = std::signbit(v) ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL;
    } else if (v == 0.0) {
        bits = 0u;
    } else {
        std::memcpy(&bits, &v, sizeof(bits));
    }
    append_u64(out, bits);
}

void append_string(std::string & out, const std::string & v) {
    append_u64(out, static_cast<uint64_t>(v.size()));
    out.append(v);
}

void append_high_band(std::string & out, const HighThresholdBand & b) {
    append_double(out, b.warn_enter);
    append_double(out, b.warn_exit);
    append_double(out, b.throttle_enter);
    append_double(out, b.throttle_exit);
    append_double(out, b.deny_enter);
    append_double(out, b.deny_exit);
}

void append_low_band(std::string & out, const LowThresholdBand & b) {
    append_double(out, b.deny_enter);
    append_double(out, b.deny_exit);
    append_double(out, b.throttle_enter);
    append_double(out, b.throttle_exit);
    append_double(out, b.warn_enter);
    append_double(out, b.warn_exit);
}

void append_thresholds(std::string & out, const ThresholdSet & t) {
    append_high_band(out, t.cpu_temp);
    append_high_band(out, t.gpu_temp);
    append_high_band(out, t.power_w);
    append_low_band(out, t.battery_pct);
}

// ---- config validation ------------------------------------------------------

bool valid_high_band(const HighThresholdBand & b) noexcept {
    if (!is_finite(b.warn_enter) || !is_finite(b.warn_exit) ||
        !is_finite(b.throttle_enter) || !is_finite(b.throttle_exit) ||
        !is_finite(b.deny_enter) || !is_finite(b.deny_exit)) {
        return false;
    }
    if (!(b.warn_exit < b.warn_enter)) return false;
    if (!(b.warn_enter <= b.throttle_exit)) return false;
    if (!(b.throttle_exit < b.throttle_enter)) return false;
    if (!(b.throttle_enter <= b.deny_exit)) return false;
    if (!(b.deny_exit < b.deny_enter)) return false;
    return true;
}

bool valid_low_band(const LowThresholdBand & b) noexcept {
    if (!is_finite(b.deny_enter) || !is_finite(b.deny_exit) ||
        !is_finite(b.throttle_enter) || !is_finite(b.throttle_exit) ||
        !is_finite(b.warn_enter) || !is_finite(b.warn_exit)) {
        return false;
    }
    if (!(b.deny_enter < b.deny_exit)) return false;
    if (!(b.deny_exit <= b.throttle_enter)) return false;
    if (!(b.throttle_enter < b.throttle_exit)) return false;
    if (!(b.throttle_exit <= b.warn_enter)) return false;
    if (!(b.warn_enter < b.warn_exit)) return false;
    return true;
}

bool valid_thresholds(const ThresholdSet & t) noexcept {
    return valid_high_band(t.cpu_temp) && valid_high_band(t.gpu_temp) &&
           valid_high_band(t.power_w) && valid_low_band(t.battery_pct);
}

bool valid_slot_ladder(uint32_t max_slots, uint32_t warn_slots,
                       uint32_t throttle_slots, uint32_t quiet_slots) noexcept {
    if (max_slots < 1u || max_slots > 256u) return false;
    if (throttle_slots < 1u || warn_slots < throttle_slots) return false;
    if (warn_slots > max_slots) return false;
    if (quiet_slots < 1u || quiet_slots > max_slots) return false;
    return true;
}

bool valid_sensor_mask(uint32_t mask) noexcept {
    return mask != 0u && (mask & ~kAllRequireMask) == 0u;
}

std::string config_error_impl(const GovernorConfig & cfg) {
    if (!valid_slot_ladder(cfg.max_parallel_slots, cfg.warn_parallel_slots,
                           cfg.throttle_parallel_slots,
                           cfg.quiet_hours_parallel_slots)) {
        return "NODATA:invalid-config:slot-ladder";
    }
    if (!valid_thresholds(cfg.thresholds)) {
        return "NODATA:invalid-config:thresholds";
    }
    if (cfg.cooldown_ms > kMaxCooldownMs) {
        return "NODATA:invalid-config:cooldown";
    }
    if (cfg.max_timestamp_ms == 0u || cfg.max_timestamp_ms > kDefaultMaxTimestampMs) {
        return "NODATA:invalid-config:max-timestamp";
    }
    if (cfg.max_forward_gap_ms == 0u || cfg.max_forward_gap_ms > kMaxCooldownMs) {
        return "NODATA:invalid-config:max-forward-gap";
    }
    if (!valid_sensor_mask(cfg.required_sensors)) {
        return "NODATA:invalid-config:required-sensors";
    }
    if (!is_finite(cfg.min_fan_rpm) || cfg.min_fan_rpm < kMinFanRpm ||
        cfg.min_fan_rpm > kMaxFanRpm) {
        return "NODATA:invalid-config:fan-rpm";
    }
    if (cfg.quiet_start_hour > 23u || cfg.quiet_end_hour > 23u) {
        return "NODATA:invalid-config:quiet-hours";
    }
    if (cfg.allow_unreadable_override) {
        if (!valid_override_tag(cfg.unreadable_override_tag)) {
            return "NODATA:invalid-config:unreadable-override-tag";
        }
    } else if (!cfg.unreadable_override_tag.empty() &&
               !valid_text_token(cfg.unreadable_override_tag, kMaxTagLength)) {
        return "NODATA:invalid-config:unreadable-override-tag";
    }
    if (cfg.allow_quiet_hours) {
        if (!valid_override_tag(cfg.quiet_override_tag)) {
            return "NODATA:invalid-config:quiet-override-tag";
        }
    } else if (!cfg.quiet_override_tag.empty() &&
               !valid_text_token(cfg.quiet_override_tag, kMaxTagLength)) {
        return "NODATA:invalid-config:quiet-override-tag";
    }

    for (size_t i = 0u; i < cfg.route_policies.size(); ++i) {
        const RoutePolicy & r = cfg.route_policies[i];
        if (!valid_text_token(r.route, kMaxRouteNameLength)) {
            return "NODATA:invalid-config:route-name";
        }
        for (size_t j = i + 1u; j < cfg.route_policies.size(); ++j) {
            if (cfg.route_policies[j].route == r.route) {
                return "NODATA:invalid-config:duplicate-route";
            }
        }
        if (r.max_parallel_slots != 0u &&
            r.max_parallel_slots > cfg.max_parallel_slots) {
            return "NODATA:invalid-config:route-slots";
        }
        const uint32_t max_s = r.max_parallel_slots != 0u
                ? r.max_parallel_slots : cfg.max_parallel_slots;
        const uint32_t warn_s = r.warn_parallel_slots != 0u
                ? r.warn_parallel_slots : cfg.warn_parallel_slots;
        const uint32_t throttle_s = r.throttle_parallel_slots != 0u
                ? r.throttle_parallel_slots : cfg.throttle_parallel_slots;
        const uint32_t quiet_s = r.quiet_hours_parallel_slots != 0u
                ? r.quiet_hours_parallel_slots : cfg.quiet_hours_parallel_slots;
        if (!valid_slot_ladder(max_s, warn_s, throttle_s, quiet_s)) {
            return "NODATA:invalid-config:route-slots";
        }
        if (r.required_sensors != 0u && !valid_sensor_mask(r.required_sensors)) {
            return "NODATA:invalid-config:route-required-sensors";
        }
        if (r.has_thresholds && !valid_thresholds(r.thresholds)) {
            return "NODATA:invalid-config:route-thresholds";
        }
        if (r.allow_unreadable_override) {
            if (!valid_override_tag(r.unreadable_override_tag)) {
                return "NODATA:invalid-config:route-unreadable-override-tag";
            }
        } else if (!r.unreadable_override_tag.empty() &&
                   !valid_text_token(r.unreadable_override_tag, kMaxTagLength)) {
            return "NODATA:invalid-config:route-unreadable-override-tag";
        }
        if (r.allow_quiet_hours) {
            if (!valid_override_tag(r.quiet_override_tag)) {
                return "NODATA:invalid-config:route-quiet-override-tag";
            }
        } else if (!r.quiet_override_tag.empty() &&
                   !valid_text_token(r.quiet_override_tag, kMaxTagLength)) {
            return "NODATA:invalid-config:route-quiet-override-tag";
        }
    }
    return "OK";
}

// ---- route policy resolution ------------------------------------------------

struct ResolvedPolicy {
    ThresholdSet thresholds{};
    uint32_t     required_sensors = 0u;
    uint32_t     max_slots = 1u;
    uint32_t     warn_slots = 1u;
    uint32_t     throttle_slots = 1u;
    uint32_t     quiet_slots = 1u;
    bool         allow_unreadable_override = false;
    std::string  unreadable_tag;
    bool         allow_quiet_hours = false;
    std::string  quiet_tag;
};

ResolvedPolicy resolve_policy(const GovernorConfig & cfg, const std::string & route) {
    ResolvedPolicy p;
    p.thresholds = cfg.thresholds;
    p.required_sensors = cfg.required_sensors;
    p.max_slots = cfg.max_parallel_slots;
    p.warn_slots = cfg.warn_parallel_slots;
    p.throttle_slots = cfg.throttle_parallel_slots;
    p.quiet_slots = cfg.quiet_hours_parallel_slots;
    p.allow_unreadable_override = cfg.allow_unreadable_override;
    p.unreadable_tag = cfg.unreadable_override_tag;
    p.allow_quiet_hours = cfg.allow_quiet_hours;
    p.quiet_tag = cfg.quiet_override_tag;

    if (route.empty()) return p;
    for (const RoutePolicy & r : cfg.route_policies) {
        if (r.route != route) continue;
        if (r.max_parallel_slots != 0u) p.max_slots = r.max_parallel_slots;
        if (r.warn_parallel_slots != 0u) p.warn_slots = r.warn_parallel_slots;
        if (r.throttle_parallel_slots != 0u) p.throttle_slots = r.throttle_parallel_slots;
        if (r.quiet_hours_parallel_slots != 0u) p.quiet_slots = r.quiet_hours_parallel_slots;
        if (r.required_sensors != 0u) p.required_sensors = r.required_sensors;
        if (r.has_thresholds) p.thresholds = r.thresholds;
        if (r.allow_unreadable_override) {
            p.allow_unreadable_override = true;
            p.unreadable_tag = r.unreadable_override_tag;
        }
        if (r.allow_quiet_hours) {
            p.allow_quiet_hours = true;
            p.quiet_tag = r.quiet_override_tag;
        }
        break;
    }
    return p;
}

// ---- telemetry validation ---------------------------------------------------

GovernorStatus validate_reading_values(const TelemetryReading & r,
                                       uint32_t required_sensors) noexcept {
    if ((required_sensors & kRequireCpuTemp) != 0u && !r.cpu_temp.readable) {
        return GovernorStatus::NoDataSensorsUnreadable;
    }
    if ((required_sensors & kRequireGpuTemp) != 0u && !r.gpu_temp.readable) {
        return GovernorStatus::NoDataSensorsUnreadable;
    }
    if ((required_sensors & kRequirePower) != 0u && !r.power.readable) {
        return GovernorStatus::NoDataSensorsUnreadable;
    }
    if ((required_sensors & kRequireBattery) != 0u &&
        !(r.battery.present && r.battery.readable)) {
        return GovernorStatus::NoDataSensorsUnreadable;
    }

    if (r.cpu_temp.readable && !is_finite(r.cpu_temp.celsius)) {
        return GovernorStatus::NoDataNonFinite;
    }
    if (r.gpu_temp.readable && !is_finite(r.gpu_temp.celsius)) {
        return GovernorStatus::NoDataNonFinite;
    }
    if (r.power.readable && !is_finite(r.power.watts)) {
        return GovernorStatus::NoDataNonFinite;
    }
    if (r.battery.present && r.battery.readable && !is_finite(r.battery.percent)) {
        return GovernorStatus::NoDataNonFinite;
    }
    if (r.fan.readable && !is_finite(r.fan.rpm)) {
        return GovernorStatus::NoDataNonFinite;
    }

    if (r.cpu_temp.readable &&
        (r.cpu_temp.celsius < kMinTempCelsius || r.cpu_temp.celsius > kMaxTempCelsius)) {
        return GovernorStatus::NoDataInvalidReading;
    }
    if (r.gpu_temp.readable &&
        (r.gpu_temp.celsius < kMinTempCelsius || r.gpu_temp.celsius > kMaxTempCelsius)) {
        return GovernorStatus::NoDataInvalidReading;
    }
    if (r.power.readable &&
        (r.power.watts < kMinPowerWatts || r.power.watts > kMaxPowerWatts)) {
        return GovernorStatus::NoDataInvalidReading;
    }
    if (r.battery.present && r.battery.readable &&
        (r.battery.percent < kMinBatteryPercent ||
         r.battery.percent > kMaxBatteryPercent)) {
        return GovernorStatus::NoDataInvalidReading;
    }
    if (r.fan.readable &&
        (r.fan.rpm < kMinFanRpm || r.fan.rpm > kMaxFanRpm)) {
        return GovernorStatus::NoDataInvalidReading;
    }
    if ((r.throttle_flags & ~kAllThrottleFlags) != 0u) {
        return GovernorStatus::NoDataInvalidReading;
    }
    return GovernorStatus::Ok;
}

// ---- threshold evaluation ---------------------------------------------------

uint32_t eval_high_hysteresis(double v, const HighThresholdBand & b,
                              uint32_t prev_tier) noexcept {
    if (v >= b.deny_enter) return 3u;
    if (prev_tier >= 3u && v > b.deny_exit) return 3u;
    if (v >= b.throttle_enter) return 2u;
    if (prev_tier >= 2u && v > b.throttle_exit) return 2u;
    if (v >= b.warn_enter) return 1u;
    if (prev_tier >= 1u && v > b.warn_exit) return 1u;
    return 0u;
}

uint32_t eval_low_hysteresis(double v, const LowThresholdBand & b,
                             uint32_t prev_tier) noexcept {
    if (v <= b.deny_enter) return 3u;
    if (prev_tier >= 3u && v < b.deny_exit) return 3u;
    if (v <= b.throttle_enter) return 2u;
    if (prev_tier >= 2u && v < b.throttle_exit) return 2u;
    if (v <= b.warn_enter) return 1u;
    if (prev_tier >= 1u && v < b.warn_exit) return 1u;
    return 0u;
}

uint32_t eval_high_fixed(double v, const HighThresholdBand & b) noexcept {
    if (v >= b.deny_enter) return 3u;
    if (v >= b.throttle_enter) return 2u;
    if (v >= b.warn_enter) return 1u;
    return 0u;
}

uint32_t eval_low_fixed(double v, const LowThresholdBand & b) noexcept {
    if (v <= b.deny_enter) return 3u;
    if (v <= b.throttle_enter) return 2u;
    if (v <= b.warn_enter) return 1u;
    return 0u;
}

uint32_t throttle_flag_tier(uint32_t flags) noexcept {
    uint32_t tier = 0u;
    if ((flags & (kThrottleCpuThermal | kThrottleGpuThermal |
                  kThrottlePowerLimit | kThrottleBatteryLow |
                  kThrottleExternal)) != 0u) {
        tier = 2u;
    }
    if ((flags & (kThrottleCriticalThermal | kThrottleFanFailure)) != 0u) {
        tier = 3u;
    }
    return tier;
}

uint32_t instantaneous_tier(const TelemetryReading & r,
                            const ResolvedPolicy & p,
                            const GovernorConfig & cfg,
                            uint32_t prev_tier,
                            bool with_hysteresis) noexcept {
    uint32_t tier = 0u;
    if (r.cpu_temp.readable) {
        const uint32_t t = with_hysteresis
                ? eval_high_hysteresis(r.cpu_temp.celsius, p.thresholds.cpu_temp, prev_tier)
                : eval_high_fixed(r.cpu_temp.celsius, p.thresholds.cpu_temp);
        if (t > tier) tier = t;
    }
    if (r.gpu_temp.readable) {
        const uint32_t t = with_hysteresis
                ? eval_high_hysteresis(r.gpu_temp.celsius, p.thresholds.gpu_temp, prev_tier)
                : eval_high_fixed(r.gpu_temp.celsius, p.thresholds.gpu_temp);
        if (t > tier) tier = t;
    }
    if (r.power.readable) {
        const uint32_t t = with_hysteresis
                ? eval_high_hysteresis(r.power.watts, p.thresholds.power_w, prev_tier)
                : eval_high_fixed(r.power.watts, p.thresholds.power_w);
        if (t > tier) tier = t;
    }
    if (r.battery.present && r.battery.readable && !r.battery.ac_online) {
        const uint32_t t = with_hysteresis
                ? eval_low_hysteresis(r.battery.percent, p.thresholds.battery_pct, prev_tier)
                : eval_low_fixed(r.battery.percent, p.thresholds.battery_pct);
        if (t > tier) tier = t;
    }
    if (cfg.enforce_fan_min_rpm && r.fan.readable &&
        r.fan.rpm < cfg.min_fan_rpm) {
        if (tier < 1u) tier = 1u;
    }
    const uint32_t flag_tier = throttle_flag_tier(r.throttle_flags);
    if (flag_tier > tier) tier = flag_tier;
    return tier;
}

bool in_quiet_hours(uint32_t hour, uint32_t start, uint32_t end) noexcept {
    if (start == end) return false;
    if (start < end) return hour >= start && hour < end;
    return hour >= start || hour < end;
}

std::string quiet_suffix(bool quiet_override_used) {
    return quiet_override_used ? ":quiet-override" : std::string();
}

std::string state_reason(GovernorState state) {
    switch (state) {
        case GovernorState::Normal:   return "OK";
        case GovernorState::Warn:     return "OK:warn";
        case GovernorState::Throttle: return "OK:throttle";
        case GovernorState::Deny:     return "DENY:thermal-policy";
    }
    return "DENY:thermal-policy";
}

uint32_t slots_for_state(GovernorState state, const ResolvedPolicy & p) noexcept {
    switch (state) {
        case GovernorState::Normal:   return p.max_slots;
        case GovernorState::Warn:     return p.warn_slots;
        case GovernorState::Throttle: return p.throttle_slots;
        case GovernorState::Deny:     return 0u;
    }
    return 0u;
}

void assign_observation(GovernorDecision & d, const TelemetryReading & r,
                        bool telemetry_used) noexcept {
    if (!telemetry_used) return;
    if (r.cpu_temp.readable) d.observed_cpu_temp_c = r.cpu_temp.celsius;
    if (r.gpu_temp.readable) d.observed_gpu_temp_c = r.gpu_temp.celsius;
    if (r.power.readable) d.observed_power_w = r.power.watts;
}

void finalize_decision(GovernorDecision & d, const std::string & cfg_sha,
                       const TelemetryReading & r) {
    d.config_sha256 = cfg_sha;
    d.telemetry_sha256 = telemetry_sha256(r);
    d.receipt_sha256 = decision_sha256(d);
}

} // namespace

// ---- public name/token helpers ---------------------------------------------

const char * governor_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * governor_claim() noexcept {
    return "classical CPU deterministic thermal/power admission policy; "
           "synthetic/injectable telemetry only; no quantum claim";
}

const char * governor_state_name(GovernorState state) noexcept {
    switch (state) {
        case GovernorState::Normal:   return "normal";
        case GovernorState::Warn:     return "warn";
        case GovernorState::Throttle: return "throttle";
        case GovernorState::Deny:     return "deny";
    }
    return "unknown";
}

const char * admission_action_name(AdmissionAction action) noexcept {
    switch (action) {
        case AdmissionAction::Admit:      return "admit";
        case AdmissionAction::Throttle:   return "throttle";
        case AdmissionAction::Deny:       return "deny";
        case AdmissionAction::DenyNoData: return "deny-nodata";
    }
    return "unknown";
}

const char * governor_status_reason(GovernorStatus status) noexcept {
    switch (status) {
        case GovernorStatus::Ok:                        return "OK";
        case GovernorStatus::OkOverrideUnreadable:      return "OK:override-unreadable-conservative-throttle";
        case GovernorStatus::NoDataSensorsUnreadable:   return "NODATA:sensors-unreadable";
        case GovernorStatus::NoDataNonFinite:           return "NODATA:nonfinite-reading";
        case GovernorStatus::NoDataInvalidReading:      return "NODATA:invalid-reading";
        case GovernorStatus::NoDataTimestampRegression: return "NODATA:timestamp-regression";
        case GovernorStatus::NoDataTimestampGap:        return "NODATA:timestamp-gap";
        case GovernorStatus::NoDataInvalidTimestamp:    return "NODATA:invalid-timestamp";
        case GovernorStatus::NoDataQuietHours:          return "NODATA:quiet-hours";
        case GovernorStatus::InvalidConfig:             return "NODATA:invalid-config";
        case GovernorStatus::Tampered:                  return "NODATA:tampered-receipt";
    }
    return "NODATA:unknown-status";
}

bool governor_status_is_nodata(GovernorStatus status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

const char * power_source_name(PowerSource source) noexcept {
    switch (source) {
        case PowerSource::Unknown:   return "unknown";
        case PowerSource::Synthetic: return "synthetic";
        case PowerSource::Rapl:      return "rapl";
        case PowerSource::Hwmon:     return "hwmon";
        case PowerSource::Battery:   return "battery";
    }
    return "unknown";
}

const char * telemetry_origin_name(TelemetryOrigin origin) noexcept {
    switch (origin) {
        case TelemetryOrigin::Synthetic: return "synthetic";
        case TelemetryOrigin::Injected:  return "injected";
        case TelemetryOrigin::Sysfs:     return "sysfs";
        case TelemetryOrigin::Rapl:      return "rapl";
    }
    return "unknown";
}

// ---- SyntheticTraceSource ---------------------------------------------------

SyntheticTraceSource::SyntheticTraceSource(std::vector<TelemetryReading> readings)
        : readings_(std::move(readings)) {}

bool SyntheticTraceSource::next(TelemetryReading & out) {
    if (cursor_ >= readings_.size()) return false;
    out = readings_[cursor_++];
    return true;
}

size_t SyntheticTraceSource::remaining() const noexcept {
    return readings_.size() - cursor_;
}

void SyntheticTraceSource::reset() noexcept {
    cursor_ = 0u;
}

// ---- config validation + digests -------------------------------------------

std::string config_error(const GovernorConfig & cfg) {
    return config_error_impl(cfg);
}

bool config_valid(const GovernorConfig & cfg) {
    return config_error_impl(cfg) == "OK";
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len > 0u) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[kSha256DigestBytes];
    ctx.final(digest);
    return to_hex(digest, sizeof(digest));
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string config_sha256(const GovernorConfig & cfg) {
    std::string b;
    b.append("cyber_llama.thermal.config.v1");
    append_u32(b, cfg.max_parallel_slots);
    append_u32(b, cfg.warn_parallel_slots);
    append_u32(b, cfg.throttle_parallel_slots);
    append_u32(b, cfg.quiet_hours_parallel_slots);
    append_thresholds(b, cfg.thresholds);
    append_u64(b, cfg.cooldown_ms);
    append_u64(b, cfg.max_timestamp_ms);
    append_u64(b, cfg.max_forward_gap_ms);
    append_u32(b, cfg.required_sensors);
    append_bool(b, cfg.enforce_fan_min_rpm);
    append_double(b, cfg.min_fan_rpm);
    append_bool(b, cfg.allow_unreadable_override);
    append_string(b, cfg.unreadable_override_tag);
    append_u32(b, cfg.quiet_start_hour);
    append_u32(b, cfg.quiet_end_hour);
    append_bool(b, cfg.allow_quiet_hours);
    append_string(b, cfg.quiet_override_tag);
    append_u64(b, static_cast<uint64_t>(cfg.route_policies.size()));
    for (const RoutePolicy & r : cfg.route_policies) {
        append_string(b, r.route);
        append_u32(b, r.max_parallel_slots);
        append_u32(b, r.warn_parallel_slots);
        append_u32(b, r.throttle_parallel_slots);
        append_u32(b, r.quiet_hours_parallel_slots);
        append_u32(b, r.required_sensors);
        append_bool(b, r.has_thresholds);
        append_thresholds(b, r.thresholds);
        append_bool(b, r.allow_unreadable_override);
        append_string(b, r.unreadable_override_tag);
        append_bool(b, r.allow_quiet_hours);
        append_string(b, r.quiet_override_tag);
    }
    return sha256_hex(b);
}

std::string telemetry_sha256(const TelemetryReading & r) {
    std::string b;
    b.append("cyber_llama.thermal.telemetry.v1");
    append_u64(b, r.timestamp_ms);
    append_i32(b, static_cast<int32_t>(r.origin));
    append_bool(b, r.cpu_temp.readable);
    if (r.cpu_temp.readable) append_double(b, r.cpu_temp.celsius);
    append_bool(b, r.gpu_temp.readable);
    if (r.gpu_temp.readable) append_double(b, r.gpu_temp.celsius);
    append_bool(b, r.power.readable);
    append_i32(b, static_cast<int32_t>(r.power.source));
    if (r.power.readable) append_double(b, r.power.watts);
    append_bool(b, r.battery.present);
    append_bool(b, r.battery.readable);
    append_bool(b, r.battery.ac_online);
    if (r.battery.present && r.battery.readable) append_double(b, r.battery.percent);
    append_bool(b, r.fan.readable);
    if (r.fan.readable) append_double(b, r.fan.rpm);
    append_u32(b, r.throttle_flags);
    return sha256_hex(b);
}

std::string decision_sha256(const GovernorDecision & d) {
    std::string b;
    b.append("cyber_llama.thermal.decision.v1");
    append_u32(b, d.receipt_version);
    append_i32(b, static_cast<int32_t>(d.status));
    append_i32(b, static_cast<int32_t>(d.state));
    append_i32(b, static_cast<int32_t>(d.action));
    append_bool(b, d.admitted);
    append_bool(b, d.throttled);
    append_bool(b, d.quiet_hours);
    append_bool(b, d.quiet_override_used);
    append_bool(b, d.unreadable_override_used);
    append_bool(b, d.telemetry_used);
    append_string(b, d.route);
    append_string(b, d.override_tag);
    append_string(b, d.reason);
    append_u32(b, d.local_hour);
    append_u64(b, d.timestamp_ms);
    append_u32(b, d.effective_parallel_slots);
    append_u32(b, d.instantaneous_tier);
    append_double(b, d.observed_cpu_temp_c);
    append_double(b, d.observed_gpu_temp_c);
    append_double(b, d.observed_power_w);
    append_string(b, d.telemetry_sha256);
    append_string(b, d.config_sha256);
    return sha256_hex(b);
}

bool verify_decision_sha256(const GovernorDecision & d) {
    if (d.receipt_sha256.size() != 64u) return false;
    return decision_sha256(d) == d.receipt_sha256;
}

// ---- ThermalPowerGovernor ---------------------------------------------------

ThermalPowerGovernor::ThermalPowerGovernor(GovernorConfig cfg)
        : cfg_(std::move(cfg)) {
    config_error_ = config_error_impl(cfg_);
    config_valid_ = config_error_ == "OK";
    config_sha256_ = config_sha256(cfg_);
}

void ThermalPowerGovernor::reset() {
    state_ = GovernorState::Normal;
    state_entered_ms_ = 0u;
    has_last_timestamp_ = false;
    last_timestamp_ms_ = 0u;
    stats_ = GovernorStats{};
}

GovernorDecision ThermalPowerGovernor::evaluate(
        const TelemetryReading & reading,
        const std::string & route,
        uint32_t local_hour) {
    GovernorDecision d;
    d.route = route;
    d.timestamp_ms = reading.timestamp_ms;
    d.local_hour = local_hour;
    d.state = state_;

    if (!config_valid_) {
        ++stats_.ticks;
        ++stats_.invalid_config_ticks;
        d.status = GovernorStatus::InvalidConfig;
        d.action = AdmissionAction::DenyNoData;
        d.admitted = false;
        d.reason = config_error_;
        finalize_decision(d, config_sha256_, reading);
        return d;
    }

    if (local_hour > 23u) {
        ++stats_.ticks;
        ++stats_.rejected_readings;
        ++stats_.denied_nodata;
        d.status = GovernorStatus::NoDataInvalidReading;
        d.action = AdmissionAction::DenyNoData;
        d.admitted = false;
        d.reason = governor_status_reason(d.status);
        finalize_decision(d, config_sha256_, reading);
        return d;
    }

    // Bounded monotonic timestamp guards. Rejected timestamps do not advance
    // the clock; a structurally accepted timestamp does (so rollback is caught
    // even across sensor-value rejections). Thermal state only changes on a
    // valid sensor reading.
    GovernorStatus ts_error = GovernorStatus::Ok;
    if (reading.timestamp_ms > cfg_.max_timestamp_ms) {
        ts_error = GovernorStatus::NoDataInvalidTimestamp;
    } else if (has_last_timestamp_) {
        if (reading.timestamp_ms < last_timestamp_ms_) {
            ts_error = GovernorStatus::NoDataTimestampRegression;
        } else if (reading.timestamp_ms - last_timestamp_ms_ >
                   cfg_.max_forward_gap_ms) {
            ts_error = GovernorStatus::NoDataTimestampGap;
        }
    }
    if (ts_error != GovernorStatus::Ok) {
        ++stats_.ticks;
        ++stats_.rejected_readings;
        ++stats_.denied_nodata;
        d.status = ts_error;
        d.action = AdmissionAction::DenyNoData;
        d.admitted = false;
        d.reason = governor_status_reason(ts_error);
        finalize_decision(d, config_sha256_, reading);
        return d;
    }
    has_last_timestamp_ = true;
    last_timestamp_ms_ = reading.timestamp_ms;

    const ResolvedPolicy p = resolve_policy(cfg_, route);
    const bool quiet = in_quiet_hours(local_hour, cfg_.quiet_start_hour,
                                      cfg_.quiet_end_hour);
    const bool quiet_allowed = quiet && p.allow_quiet_hours;

    const GovernorStatus reading_status =
            validate_reading_values(reading, p.required_sensors);
    if (reading_status != GovernorStatus::Ok) {
        if (reading_status == GovernorStatus::NoDataSensorsUnreadable &&
            p.allow_unreadable_override) {
            if (quiet && !quiet_allowed) {
                ++stats_.ticks;
                ++stats_.rejected_readings;
                ++stats_.denied_quiet;
                d.status = GovernorStatus::NoDataQuietHours;
                d.action = AdmissionAction::DenyNoData;
                d.admitted = false;
                d.quiet_hours = true;
                d.reason = governor_status_reason(d.status);
                finalize_decision(d, config_sha256_, reading);
                return d;
            }
            const bool q_override = quiet_allowed;
            d.status = GovernorStatus::OkOverrideUnreadable;
            d.state = GovernorState::Throttle;
            d.action = AdmissionAction::Throttle;
            d.admitted = true;
            d.throttled = true;
            d.quiet_hours = quiet;
            d.quiet_override_used = q_override;
            d.unreadable_override_used = true;
            d.telemetry_used = false;
            d.override_tag = p.unreadable_tag;
            d.instantaneous_tier = 2u;
            uint32_t slots = p.throttle_slots;
            if (q_override && p.quiet_slots < slots) slots = p.quiet_slots;
            d.effective_parallel_slots = slots;
            d.reason = governor_status_reason(d.status);
            if (q_override) d.reason += quiet_suffix(true);
            ++stats_.ticks;
            ++stats_.admitted;
            ++stats_.overrides_unreadable;
            if (q_override) ++stats_.overrides_quiet;
            ++stats_.ticks_throttle;
            finalize_decision(d, config_sha256_, reading);
            return d;
        }
        ++stats_.ticks;
        ++stats_.rejected_readings;
        ++stats_.denied_nodata;
        d.status = reading_status;
        d.action = AdmissionAction::DenyNoData;
        d.admitted = false;
        d.reason = governor_status_reason(reading_status);
        finalize_decision(d, config_sha256_, reading);
        return d;
    }

    // Valid sensors: evaluate hysteresis tiers against the current state.
    const uint32_t prev_tier = static_cast<uint32_t>(state_);
    const uint32_t inst = instantaneous_tier(reading, p, cfg_, prev_tier, true);
    d.instantaneous_tier = inst;
    d.telemetry_used = true;
    assign_observation(d, reading, true);

    if (inst > prev_tier) {
        state_ = static_cast<GovernorState>(inst);
        state_entered_ms_ = reading.timestamp_ms;
        ++stats_.escalations;
        ++stats_.state_transitions;
    } else if (inst < prev_tier) {
        const uint64_t elapsed = reading.timestamp_ms - state_entered_ms_;
        if (elapsed >= cfg_.cooldown_ms) {
            uint32_t next = prev_tier - 1u;
            if (next < inst) next = inst;
            state_ = static_cast<GovernorState>(next);
            state_entered_ms_ = reading.timestamp_ms;
            ++stats_.recoveries;
            ++stats_.state_transitions;
        }
    }
    d.state = state_;

    if (quiet && !quiet_allowed) {
        ++stats_.ticks;
        ++stats_.denied_quiet;
        switch (state_) {
            case GovernorState::Normal:   ++stats_.ticks_normal; break;
            case GovernorState::Warn:     ++stats_.ticks_warn; break;
            case GovernorState::Throttle: ++stats_.ticks_throttle; break;
            case GovernorState::Deny:     ++stats_.ticks_deny; break;
        }
        d.status = GovernorStatus::NoDataQuietHours;
        d.action = AdmissionAction::DenyNoData;
        d.admitted = false;
        d.quiet_hours = true;
        d.reason = governor_status_reason(d.status);
        finalize_decision(d, config_sha256_, reading);
        return d;
    }

    const bool q_override = quiet_allowed;
    d.quiet_hours = quiet;
    d.quiet_override_used = q_override;

    uint32_t slots = slots_for_state(state_, p);
    switch (state_) {
        case GovernorState::Normal:
            d.action = AdmissionAction::Admit;
            d.admitted = true;
            break;
        case GovernorState::Warn:
            d.action = AdmissionAction::Admit;
            d.admitted = true;
            break;
        case GovernorState::Throttle:
            d.action = AdmissionAction::Throttle;
            d.admitted = true;
            d.throttled = true;
            break;
        case GovernorState::Deny:
            d.action = AdmissionAction::Deny;
            d.admitted = false;
            slots = 0u;
            break;
    }
    if (q_override && slots > p.quiet_slots) slots = p.quiet_slots;
    d.effective_parallel_slots = slots;
    d.reason = state_reason(state_);
    if (q_override && d.admitted) d.reason += quiet_suffix(true);

    ++stats_.ticks;
    if (d.admitted) {
        ++stats_.admitted;
    } else {
        ++stats_.denied_thermal;
    }
    if (q_override) ++stats_.overrides_quiet;
    switch (state_) {
        case GovernorState::Normal:   ++stats_.ticks_normal; break;
        case GovernorState::Warn:     ++stats_.ticks_warn; break;
        case GovernorState::Throttle: ++stats_.ticks_throttle; break;
        case GovernorState::Deny:     ++stats_.ticks_deny; break;
    }

    finalize_decision(d, config_sha256_, reading);
    return d;
}

// ---- matched stateless fixed-threshold control -----------------------------

FixedThresholdResult evaluate_fixed_threshold(
        const GovernorConfig & cfg,
        const TelemetryReading & reading,
        const std::string & route,
        uint32_t local_hour) {
    FixedThresholdResult out;
    if (!config_valid(cfg)) {
        out.status = GovernorStatus::InvalidConfig;
        out.action = AdmissionAction::DenyNoData;
        out.admitted = false;
        out.reason = config_error_impl(cfg);
        return out;
    }
    if (local_hour > 23u) {
        out.status = GovernorStatus::NoDataInvalidReading;
        out.action = AdmissionAction::DenyNoData;
        out.admitted = false;
        out.reason = governor_status_reason(out.status);
        return out;
    }
    if (reading.timestamp_ms > cfg.max_timestamp_ms) {
        out.status = GovernorStatus::NoDataInvalidTimestamp;
        out.action = AdmissionAction::DenyNoData;
        out.admitted = false;
        out.reason = governor_status_reason(out.status);
        return out;
    }

    const ResolvedPolicy p = resolve_policy(cfg, route);
    const bool quiet = in_quiet_hours(local_hour, cfg.quiet_start_hour,
                                      cfg.quiet_end_hour);
    const bool quiet_allowed = quiet && p.allow_quiet_hours;
    const GovernorStatus reading_status =
            validate_reading_values(reading, p.required_sensors);
    if (reading_status != GovernorStatus::Ok) {
        if (reading_status == GovernorStatus::NoDataSensorsUnreadable &&
            p.allow_unreadable_override) {
            if (quiet && !quiet_allowed) {
                out.status = GovernorStatus::NoDataQuietHours;
                out.action = AdmissionAction::DenyNoData;
                out.admitted = false;
                out.quiet_hours = true;
                out.reason = governor_status_reason(out.status);
                return out;
            }
            out.status = GovernorStatus::OkOverrideUnreadable;
            out.state = GovernorState::Throttle;
            out.action = AdmissionAction::Throttle;
            out.admitted = true;
            out.quiet_hours = quiet;
            out.quiet_override_used = quiet_allowed;
            out.unreadable_override_used = true;
            out.instantaneous_tier = 2u;
            uint32_t slots = p.throttle_slots;
            if (quiet_allowed && p.quiet_slots < slots) slots = p.quiet_slots;
            out.effective_parallel_slots = slots;
            out.reason = governor_status_reason(out.status);
            if (quiet_allowed) out.reason += quiet_suffix(true);
            return out;
        }
        out.status = reading_status;
        out.action = AdmissionAction::DenyNoData;
        out.admitted = false;
        out.reason = governor_status_reason(reading_status);
        return out;
    }

    const uint32_t inst = instantaneous_tier(reading, p, cfg, 0u, false);
    out.instantaneous_tier = inst;
    const GovernorState st = static_cast<GovernorState>(
            inst > 3u ? 3u : inst);
    out.state = st;

    if (quiet && !quiet_allowed) {
        out.status = GovernorStatus::NoDataQuietHours;
        out.action = AdmissionAction::DenyNoData;
        out.admitted = false;
        out.quiet_hours = true;
        out.reason = governor_status_reason(out.status);
        return out;
    }

    const bool q_override = quiet_allowed;
    out.quiet_hours = quiet;
    out.quiet_override_used = q_override;
    uint32_t slots = slots_for_state(st, p);
    switch (st) {
        case GovernorState::Normal:
        case GovernorState::Warn:
            out.action = AdmissionAction::Admit;
            out.admitted = true;
            break;
        case GovernorState::Throttle:
            out.action = AdmissionAction::Throttle;
            out.admitted = true;
            break;
        case GovernorState::Deny:
            out.action = AdmissionAction::Deny;
            out.admitted = false;
            slots = 0u;
            break;
    }
    if (q_override && slots > p.quiet_slots) slots = p.quiet_slots;
    out.effective_parallel_slots = slots;
    out.reason = state_reason(st);
    if (q_override && out.admitted) out.reason += quiet_suffix(true);
    return out;
}

} // namespace thermal_governor
} // namespace cyber_llama
