// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module lifecycle; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic server lifecycle/health/readiness state machine).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room deterministic server lifecycle / health / readiness / drain /
// restart-backoff controller prototype (R250). Classical CPU only; no threads,
// no wall clock, no randomness, no quantum claim. See lifecycle.hpp.

#include "cyber_llama/lifecycle.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace cyber_llama {
namespace lifecycle {

namespace {

// ---- canonical encoding helpers --------------------------------------------
void append_u32(std::string & out, uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

void append_u64(std::string & out, uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

void append_i32(std::string & out, int32_t value) {
    append_u32(out, static_cast<uint32_t>(value));
}

void append_string(std::string & out, const std::string & value) {
    append_u32(out, static_cast<uint32_t>(value.size()));
    out.append(value);
}

std::string to_hex(const uint8_t * bytes, size_t len) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0; i < len; ++i) {
        out[2u * i] = kHex[(bytes[i] >> 4u) & 0x0fu];
        out[2u * i + 1u] = kHex[bytes[i] & 0x0fu];
    }
    return out;
}

std::string sanitize_detail(const std::string & raw) {
    std::string out;
    const size_t limit = raw.size() < kHardMaxDetailLen ? raw.size()
                                                        : kHardMaxDetailLen;
    out.reserve(limit);
    for (char c : raw) {
        if (out.size() >= kHardMaxDetailLen) break;
        const unsigned char u = static_cast<unsigned char>(c);
        const bool keep = (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
                          (u >= '0' && u <= '9') || u == '-' || u == '_' ||
                          u == '.' || u == ':' || u == '/';
        out.push_back(keep ? c : '_');
    }
    if (out.empty()) out = "unspecified";
    return out;
}

uint64_t saturating_add_ms(uint64_t a, uint64_t b) {
    if (a >= kHardMaxTimestampMs) return kHardMaxTimestampMs;
    if (b > kHardMaxTimestampMs - a) return kHardMaxTimestampMs;
    return a + b;
}

std::string dep_reason(Dependency dependency, const DependencyCheck & check) {
    std::string out;
    if (check.status == HealthStatus::Failing) {
        out = "RED:dep-failing:";
    } else if (check.status == HealthStatus::NoData) {
        out = "NODATA:dep-nodata:";
    } else {
        return "OK:dependency-healthy";
    }
    out += dependency_name(dependency);
    out += ":";
    out += sanitize_detail(check.reason);
    return out;
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex --------------------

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
        for (size_t i = 0; i < 8u; ++i) {
            len_be[7u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        for (size_t i = 0; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24u) & 0xffu);
            out[4u * i + 1u] =
                static_cast<uint8_t>((state_[i] >> 16u) & 0xffu);
            out[4u * i + 2u] =
                static_cast<uint8_t>((state_[i] >> 8u) & 0xffu);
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24u) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8u) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 =
                rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 =
                rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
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
    uint64_t total_bytes_ = 0;
    uint8_t buffer_[64]{};
    size_t buffer_len_ = 0;
};

} // namespace

// ---------------------------------------------------------------------------
// Labels and pure helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * claim() noexcept {
    return "deterministic classical CPU lifecycle prototype; no quantum "
           "algorithm, device or speedup claim; no threads, wall clock or "
           "randomness; synthetic tests are not production evidence";
}

const char * state_name(State state) noexcept {
    switch (state) {
        case State::Starting: return "starting";
        case State::Ready: return "ready";
        case State::Draining: return "draining";
        case State::Stopping: return "stopping";
        case State::Stopped: return "stopped";
        case State::Failed: return "failed";
    }
    return "unknown";
}

bool state_is_active(State state) noexcept {
    switch (state) {
        case State::Starting:
        case State::Ready:
        case State::Draining:
        case State::Stopping:
            return true;
        case State::Stopped:
        case State::Failed:
            return false;
    }
    return false;
}

bool transition_allowed(State from, State to) noexcept {
    if (from == State::Starting) {
        return to == State::Ready || to == State::Stopping ||
               to == State::Failed;
    }
    if (from == State::Ready) {
        return to == State::Draining || to == State::Failed;
    }
    if (from == State::Draining) {
        return to == State::Stopping || to == State::Failed;
    }
    if (from == State::Stopping) {
        return to == State::Stopped || to == State::Failed;
    }
    if (from == State::Failed) {
        return to == State::Starting;
    }
    return false; // Stopped is terminal
}

const char * dependency_name(Dependency dependency) noexcept {
    switch (dependency) {
        case Dependency::ModelLoad: return "model_load";
        case Dependency::KvStore: return "kv_store";
        case Dependency::GpuThermal: return "gpu_thermal";
        case Dependency::Disk: return "disk";
    }
    return "unknown";
}

const char * health_status_name(HealthStatus status) noexcept {
    switch (status) {
        case HealthStatus::Healthy: return "healthy";
        case HealthStatus::Failing: return "failing";
        case HealthStatus::NoData: return "nodata";
    }
    return "unknown";
}

const char * code_name(Code code) noexcept {
    switch (code) {
        case Code::Ok: return "ok";
        case Code::Nodata: return "nodata";
        case Code::Rejected: return "rejected";
        case Code::Wait: return "wait";
        case Code::InvalidConfig: return "invalid_config";
        case Code::InvalidTransition: return "invalid_transition";
        case Code::NotReady: return "not_ready";
        case Code::NoDataDependency: return "nodata_dependency";
        case Code::RequestRejected: return "request_rejected";
        case Code::UnknownRequest: return "unknown_request";
        case Code::TimestampRegression: return "timestamp_regression";
        case Code::Tampered: return "tampered";
        case Code::Exhausted: return "exhausted";
        case Code::Capacity: return "capacity";
        case Code::InvalidArgument: return "invalid_argument";
        case Code::Closed: return "closed";
    }
    return "unknown";
}

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Guarded: return "guarded";
        case Mode::ControlFailOpenReadiness: return "control_fail_open_readiness";
        case Mode::ControlZeroBackoff: return "control_zero_backoff";
    }
    return "unknown";
}

const char * config_error(const Config & cfg) noexcept {
    switch (cfg.mode) {
        case Mode::Guarded:
        case Mode::ControlFailOpenReadiness:
        case Mode::ControlZeroBackoff:
            break;
        default:
            return "RED:invalid-config:mode";
    }
    if (cfg.drain_timeout_ms == 0u ||
        cfg.drain_timeout_ms > kHardMaxDurationMs) {
        return "RED:invalid-config:drain_timeout_ms";
    }
    if (cfg.max_in_flight == 0u || cfg.max_in_flight > kHardMaxInFlight) {
        return "RED:invalid-config:max_in_flight";
    }
    if (cfg.max_history == 0u || cfg.max_history > kHardMaxHistory) {
        return "RED:invalid-config:max_history";
    }
    if (cfg.max_events == 0u || cfg.max_events > kHardMaxEvents) {
        return "RED:invalid-config:max_events";
    }
    if (cfg.base_backoff_ms == 0u ||
        cfg.base_backoff_ms > kHardMaxDurationMs) {
        return "RED:invalid-config:base_backoff_ms";
    }
    if (cfg.max_backoff_ms < cfg.base_backoff_ms ||
        cfg.max_backoff_ms > kHardMaxDurationMs) {
        return "RED:invalid-config:max_backoff_ms";
    }
    if (cfg.backoff_multiplier == 0u ||
        cfg.backoff_multiplier > kHardMaxBackoffMultiplier) {
        return "RED:invalid-config:backoff_multiplier";
    }
    if (cfg.max_restart_attempts > kHardMaxRestartAttempts) {
        return "RED:invalid-config:max_restart_attempts";
    }
    return "OK";
}

bool config_valid(const Config & cfg) noexcept {
    return std::strcmp(config_error(cfg), "OK") == 0;
}

std::string config_sha256(const Config & cfg) {
    std::string b;
    b.append("cyber_llama.lifecycle.config.v1");
    append_i32(b, static_cast<int32_t>(cfg.mode));
    append_u64(b, cfg.drain_timeout_ms);
    append_u32(b, cfg.max_in_flight);
    append_u32(b, cfg.max_history);
    append_u32(b, cfg.max_events);
    append_u64(b, cfg.base_backoff_ms);
    append_u64(b, cfg.max_backoff_ms);
    append_u32(b, cfg.backoff_multiplier);
    append_u32(b, cfg.max_restart_attempts);
    return sha256_hex(b);
}

uint64_t backoff_delay_ms(const Config & cfg, uint32_t attempt) {
    if (!config_valid(cfg)) return 0u;
    if (cfg.mode == Mode::ControlZeroBackoff) return 0u;
    const uint64_t cap = cfg.max_backoff_ms;
    uint64_t delay = cfg.base_backoff_ms;
    if (delay > cap) delay = cap;
    if (attempt <= 1u) return delay;
    if (delay >= cap || cfg.backoff_multiplier <= 1u) return delay;
    for (uint32_t i = 1u; i < attempt; ++i) {
        if (delay >= cap) break;
        if (delay > cap / cfg.backoff_multiplier) {
            delay = cap;
        } else {
            delay *= cfg.backoff_multiplier;
            if (delay > cap) delay = cap;
        }
    }
    return delay;
}

const char * event_kind_name(EventKind kind) noexcept {
    switch (kind) {
        case EventKind::MarkReady: return "mark_ready";
        case EventKind::HealthUpdate: return "health_update";
        case EventKind::AdmitRequest: return "admit_request";
        case EventKind::CompleteRequest: return "complete_request";
        case EventKind::CancelRequest: return "cancel_request";
        case EventKind::BeginDrain: return "begin_drain";
        case EventKind::DrainStep: return "drain_step";
        case EventKind::ShutdownRequest: return "shutdown_request";
        case EventKind::ShutdownFinish: return "shutdown_finish";
        case EventKind::Failure: return "failure";
        case EventKind::RestartSchedule: return "restart_schedule";
        case EventKind::RestartAttempt: return "restart_attempt";
        case EventKind::Signal: return "signal";
        case EventKind::TamperGuard: return "tamper_guard";
    }
    return "unknown";
}

const char * signal_name(SignalKind signal) noexcept {
    switch (signal) {
        case SignalKind::None: return "none";
        case SignalKind::Terminate: return "terminate";
        case SignalKind::Interrupt: return "interrupt";
        case SignalKind::Hangup: return "hangup";
        case SignalKind::User1: return "user1";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Digests
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    Sha256 ctx;
    if (data != nullptr && len > 0u) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    ctx.final(digest);
    return to_hex(digest, sizeof(digest));
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string state_receipt_sha256(const StateReceipt & receipt) {
    std::string b;
    b.append("cyber_llama.lifecycle.receipt.v1");
    append_u32(b, receipt.receipt_version);
    append_u64(b, receipt.transition_seq);
    append_u64(b, receipt.event_seq);
    append_u64(b, receipt.now_ms);
    append_i32(b, static_cast<int32_t>(receipt.from));
    append_i32(b, static_cast<int32_t>(receipt.to));
    append_u32(b, receipt.in_flight_before);
    append_string(b, receipt.reason);
    append_string(b, receipt.config_sha256);
    append_string(b, receipt.prev_receipt_sha256);
    return sha256_hex(b);
}

bool verify_receipt_sha256(const StateReceipt & receipt) {
    if (receipt.receipt_sha256.size() != 64u) return false;
    return state_receipt_sha256(receipt) == receipt.receipt_sha256;
}

bool verify_receipt_chain(const std::vector<StateReceipt> & receipts,
                          std::string * error) {
    if (receipts.empty()) {
        if (error != nullptr) *error = "OK:empty";
        return true;
    }
    for (size_t i = 0; i < receipts.size(); ++i) {
        const StateReceipt & r = receipts[i];
        if (r.receipt_version != kReceiptVersion) {
            if (error != nullptr) *error = "RED:bad-version";
            return false;
        }
        if (!verify_receipt_sha256(r)) {
            if (error != nullptr) *error = "RED:bad-receipt-sha";
            return false;
        }
        if (!transition_allowed(r.from, r.to)) {
            if (error != nullptr) *error = "RED:bad-transition";
            return false;
        }
        if (r.transition_seq == 0u || r.event_seq == 0u) {
            if (error != nullptr) *error = "RED:bad-sequence";
            return false;
        }
        if (r.config_sha256.size() != 64u) {
            if (error != nullptr) *error = "RED:bad-config-sha";
            return false;
        }
        if (i == 0) {
            if (r.prev_receipt_sha256 != kGenesisReceiptSha256) {
                if (error != nullptr) *error = "RED:bad-genesis";
                return false;
            }
            if (r.transition_seq != 1u) {
                if (error != nullptr) *error = "RED:bad-first-transition-seq";
                return false;
            }
            continue;
        }
        const StateReceipt & p = receipts[i - 1u];
        if (r.prev_receipt_sha256 != p.receipt_sha256) {
            if (error != nullptr) *error = "RED:broken-chain";
            return false;
        }
        if (r.transition_seq != p.transition_seq + 1u) {
            if (error != nullptr) *error = "RED:bad-transition-seq";
            return false;
        }
        if (r.event_seq <= p.event_seq) {
            if (error != nullptr) *error = "RED:bad-event-seq";
            return false;
        }
        if (r.from != p.to) {
            if (error != nullptr) *error = "RED:state-discontinuity";
            return false;
        }
        if (r.now_ms < p.now_ms) {
            if (error != nullptr) *error = "RED:timestamp-regression";
            return false;
        }
        if (r.config_sha256 != p.config_sha256) {
            if (error != nullptr) *error = "RED:config-mismatch";
            return false;
        }
    }
    if (error != nullptr) *error = "OK:verified";
    return true;
}

// ---------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------

LifecycleController::LifecycleController(Config cfg) : cfg_(cfg) {
    config_error_ = lifecycle::config_error(cfg_);
    config_valid_ = std::strcmp(config_error_, "OK") == 0;
    config_sha256_ = lifecycle::config_sha256(cfg_);
    last_receipt_sha256_ = kGenesisReceiptSha256;
}

std::string LifecycleController::tamper_token() const {
    std::string out = "RED:tampered:";
    out += sanitize_detail(tamper_reason_);
    return out;
}

Status LifecycleController::common_check(uint64_t now_ms) {
    if (!config_valid_) {
        metrics_.invalid_config_ops++;
        metrics_.rejected_operations++;
        return {Code::InvalidConfig, config_error_};
    }
    if (tampered_) {
        metrics_.tamper_ops_rejected++;
        metrics_.rejected_operations++;
        return {Code::Tampered, tamper_token()};
    }
    if (now_ms > kHardMaxTimestampMs) {
        metrics_.timestamp_range_errors++;
        metrics_.rejected_operations++;
        return {Code::InvalidArgument, "RED:timestamp-out-of-range"};
    }
    if (now_ms < last_now_ms_) {
        metrics_.timestamp_regressions++;
        metrics_.rejected_operations++;
        return {Code::TimestampRegression, "RED:timestamp-regression"};
    }
    last_now_ms_ = now_ms;
    return {Code::Ok, "OK"};
}

LifecycleController::GateResult
LifecycleController::dependency_gate() const {
    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        const Dependency dep = static_cast<Dependency>(i);
        const DependencyCheck & check = health_.deps[i];
        if (check.status == HealthStatus::Failing) {
            GateResult g;
            g.ok = false;
            g.nodata = false;
            g.reason = dep_reason(dep, check);
            return g;
        }
    }
    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        const Dependency dep = static_cast<Dependency>(i);
        const DependencyCheck & check = health_.deps[i];
        if (check.status == HealthStatus::NoData) {
            GateResult g;
            g.ok = false;
            g.nodata = true;
            g.reason = dep_reason(dep, check);
            return g;
        }
        if (check.status != HealthStatus::Healthy) {
            GateResult g;
            g.ok = false;
            g.nodata = true;
            g.reason = "NODATA:dep-invalid:";
            g.reason += dependency_name(dep);
            return g;
        }
    }
    GateResult g;
    g.ok = true;
    g.nodata = false;
    g.reason = "OK:dependencies";
    return g;
}

LifecycleController::GateResult
LifecycleController::dependency_health_for_readiness() const {
    return dependency_gate();
}

void LifecycleController::append_event(uint64_t seq, uint64_t now_ms,
                                       EventKind kind, State before,
                                       State after,
                                       const std::string & reason) {
    EventRecord record;
    record.event_seq = seq;
    record.now_ms = now_ms;
    record.kind = kind;
    record.state_before = before;
    record.state_after = after;
    record.reason = reason;
    events_.push_back(record);
    if (events_.size() > cfg_.max_events) {
        events_.erase(events_.begin());
        events_truncated_++;
    }
    metrics_.events++;
}

void LifecycleController::log_event(uint64_t now_ms, EventKind kind,
                                    State before, State after,
                                    const std::string & reason) {
    if (!config_valid_) return;
    const uint64_t seq = ++event_seq_;
    append_event(seq, now_ms, kind, before, after, reason);
}

void LifecycleController::transition_locked(State to, uint64_t now_ms,
                                            const std::string & reason,
                                            EventKind kind) {
    const State from = state_;
    const uint32_t flight = static_cast<uint32_t>(in_flight_.size());
    state_generation_++;
    const uint64_t seq = ++event_seq_;

    StateReceipt receipt;
    receipt.receipt_version = kReceiptVersion;
    receipt.transition_seq = state_generation_;
    receipt.event_seq = seq;
    receipt.now_ms = now_ms;
    receipt.from = from;
    receipt.to = to;
    receipt.in_flight_before = flight;
    receipt.reason = reason;
    receipt.config_sha256 = config_sha256_;
    receipt.prev_receipt_sha256 = last_receipt_sha256_;
    receipt.receipt_sha256 = state_receipt_sha256(receipt);

    receipts_.push_back(receipt);
    if (receipts_.size() > cfg_.max_history) {
        receipts_.erase(receipts_.begin());
        history_truncated_++;
    }
    last_receipt_sha256_ = receipt.receipt_sha256;
    state_ = to;
    metrics_.transitions++;
    append_event(seq, now_ms, kind, from, to, reason);
}

void LifecycleController::cancel_all_in_flight_locked(bool due_to_timeout) {
    if (in_flight_.empty()) return;
    const size_t n = in_flight_.size();
    for (size_t i = 0; i < n; ++i) {
        metrics_.requests_cancelled++;
        if (due_to_timeout) {
            metrics_.drain_timed_out_requests++;
        } else {
            metrics_.in_flight_cancelled_failure++;
        }
    }
    in_flight_.clear();
    metrics_.in_flight = 0u;
}

// ---- health / probes --------------------------------------------------------

Status LifecycleController::report_health(uint64_t now_ms,
                                          Dependency dependency,
                                          HealthStatus status,
                                          const std::string & reason) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    const uint32_t dep_index = static_cast<uint32_t>(dependency);
    if (dep_index >= kDependencyCount) {
        metrics_.invalid_argument_ops++;
        metrics_.rejected_operations++;
        return {Code::InvalidArgument, "RED:invalid-dependency"};
    }
    const int32_t status_value = static_cast<int32_t>(status);
    if (status_value < static_cast<int32_t>(HealthStatus::Healthy) ||
        status_value > static_cast<int32_t>(HealthStatus::NoData)) {
        metrics_.invalid_argument_ops++;
        metrics_.rejected_operations++;
        return {Code::InvalidArgument, "RED:invalid-health-status"};
    }
    DependencyCheck & check = health_.deps[dep_index];
    check.status = status;
    check.reason = sanitize_detail(reason);
    metrics_.health_updates++;
    if (status == HealthStatus::Healthy) {
        metrics_.health_healthy++;
    } else if (status == HealthStatus::Failing) {
        metrics_.health_failing++;
    } else {
        metrics_.health_nodata++;
    }
    std::string token = "OK:health:";
    token += dependency_name(dependency);
    token += ":";
    token += health_status_name(status);
    log_event(now_ms, EventKind::HealthUpdate, state_, state_, token);
    return {Code::Ok, "OK:health-updated"};
}

Status LifecycleController::report_health(const HealthReport & report,
                                          uint64_t now_ms) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        const int32_t value = static_cast<int32_t>(report.deps[i].status);
        if (value < static_cast<int32_t>(HealthStatus::Healthy) ||
            value > static_cast<int32_t>(HealthStatus::NoData)) {
            metrics_.invalid_argument_ops++;
            metrics_.rejected_operations++;
            return {Code::InvalidArgument, "RED:invalid-health-status"};
        }
    }
    for (uint32_t i = 0; i < kDependencyCount; ++i) {
        health_.deps[i].status = report.deps[i].status;
        health_.deps[i].reason = sanitize_detail(report.deps[i].reason);
        metrics_.health_updates++;
        if (report.deps[i].status == HealthStatus::Healthy) {
            metrics_.health_healthy++;
        } else if (report.deps[i].status == HealthStatus::Failing) {
            metrics_.health_failing++;
        } else {
            metrics_.health_nodata++;
        }
    }
    log_event(now_ms, EventKind::HealthUpdate, state_, state_,
              "OK:health:batch");
    return {Code::Ok, "OK:health-updated"};
}

ProbeResult LifecycleController::check_liveness() {
    ProbeResult out;
    out.state = state_;
    out.state_generation = state_generation_;
    metrics_.liveness_probes++;
    if (!config_valid_) {
        out.ok = false;
        out.nodata = true;
        out.reason = "NODATA:invalid-config";
        metrics_.liveness_nodata++;
        return out;
    }
    if (tampered_) {
        out.ok = false;
        out.nodata = false;
        out.reason = tamper_token();
        metrics_.liveness_dead++;
        return out;
    }
    if (!state_is_active(state_)) {
        out.ok = false;
        out.nodata = false;
        out.reason = "RED:not-live:state:";
        out.reason += state_name(state_);
        metrics_.liveness_dead++;
        return out;
    }
    if (cfg_.mode != Mode::ControlFailOpenReadiness) {
        const DependencyCheck & check =
            health_.deps[static_cast<size_t>(Dependency::ModelLoad)];
        if (check.status == HealthStatus::NoData) {
            out.ok = false;
            out.nodata = true;
            out.reason = dep_reason(Dependency::ModelLoad, check);
            metrics_.liveness_nodata++;
            return out;
        }
        if (check.status == HealthStatus::Failing) {
            out.ok = false;
            out.nodata = false;
            out.reason = dep_reason(Dependency::ModelLoad, check);
            metrics_.liveness_dead++;
            return out;
        }
        if (check.status != HealthStatus::Healthy) {
            out.ok = false;
            out.nodata = true;
            out.reason = "NODATA:dep-invalid:model_load";
            metrics_.liveness_nodata++;
            return out;
        }
    }
    out.ok = true;
    out.nodata = false;
    out.reason = "OK:live";
    metrics_.liveness_live++;
    return out;
}

ProbeResult LifecycleController::check_readiness() {
    ProbeResult out;
    out.state = state_;
    out.state_generation = state_generation_;
    metrics_.readiness_probes++;
    if (!config_valid_) {
        out.ok = false;
        out.nodata = true;
        out.reason = "NODATA:invalid-config";
        metrics_.readiness_nodata++;
        return out;
    }
    if (tampered_) {
        out.ok = false;
        out.nodata = false;
        out.reason = tamper_token();
        metrics_.readiness_not_ready++;
        return out;
    }
    if (state_ != State::Ready) {
        out.ok = false;
        out.nodata = false;
        out.reason = "RED:not-ready:state:";
        out.reason += state_name(state_);
        metrics_.readiness_not_ready++;
        return out;
    }
    if (cfg_.mode != Mode::ControlFailOpenReadiness) {
        const GateResult gate = dependency_health_for_readiness();
        if (!gate.ok) {
            out.ok = false;
            out.nodata = gate.nodata;
            out.reason = gate.reason;
            if (gate.nodata) {
                metrics_.readiness_nodata++;
            } else {
                metrics_.readiness_not_ready++;
            }
            return out;
        }
    }
    out.ok = true;
    out.nodata = false;
    out.reason = "OK:ready";
    metrics_.readiness_ok++;
    return out;
}

Status LifecycleController::mark_ready(uint64_t now_ms) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    if (state_ != State::Starting) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        std::string reason = "RED:invalid-transition:";
        reason += state_name(state_);
        reason += "->ready";
        return {Code::InvalidTransition, reason};
    }
    if (cfg_.mode != Mode::ControlFailOpenReadiness) {
        const GateResult gate = dependency_gate();
        if (!gate.ok) {
            metrics_.ready_transitions_blocked++;
            metrics_.rejected_operations++;
            return {gate.nodata ? Code::NoDataDependency : Code::NotReady,
                    gate.reason};
        }
    }
    transition_locked(State::Ready, now_ms, "OK:ready", EventKind::MarkReady);
    metrics_.ready_transitions++;
    const bool had_restart_state =
        restart_attempts_ > 0u || restart_scheduled_ || restart_exhausted_;
    restart_attempts_ = 0u;
    pending_restart_attempt_ = 0u;
    restart_scheduled_ = false;
    restart_exhausted_ = false;
    last_backoff_ms_ = 0u;
    next_restart_ms_ = 0u;
    if (had_restart_state) metrics_.restarts_reset++;
    return {Code::Ok, "OK:ready"};
}

// ---- request gate / in-flight ----------------------------------------------

Admission LifecycleController::try_admit(uint64_t now_ms) {
    Admission out;
    out.state = state_;
    Status s = common_check(now_ms);
    if (!s.ok()) {
        out.status = s;
        return out;
    }
    if (state_ != State::Ready) {
        metrics_.requests_rejected_state++;
        metrics_.rejected_operations++;
        std::string reason = "RED:not-ready:state:";
        reason += state_name(state_);
        out.status = {Code::RequestRejected, reason};
        return out;
    }
    if (cfg_.mode != Mode::ControlFailOpenReadiness) {
        const GateResult gate = dependency_gate();
        if (!gate.ok) {
            if (gate.nodata) {
                metrics_.requests_rejected_nodata++;
            } else {
                metrics_.requests_rejected_not_ready++;
            }
            metrics_.rejected_operations++;
            out.status = {Code::RequestRejected, gate.reason};
            return out;
        }
    }
    if (in_flight_.size() >= static_cast<size_t>(cfg_.max_in_flight)) {
        metrics_.requests_rejected_capacity++;
        metrics_.rejected_operations++;
        out.status = {Code::Capacity, "RED:max-in-flight"};
        return out;
    }
    if (next_request_id_ == 0u ||
        next_request_id_ == std::numeric_limits<uint64_t>::max()) {
        metrics_.requests_rejected_capacity++;
        metrics_.rejected_operations++;
        out.status = {Code::Capacity, "RED:request-id-exhausted"};
        return out;
    }
    const uint64_t id = next_request_id_++;
    InFlightInfo info;
    info.request_id = id;
    info.admitted_at_ms = now_ms;
    in_flight_.push_back(info);
    metrics_.requests_admitted++;
    metrics_.in_flight = static_cast<uint64_t>(in_flight_.size());
    if (metrics_.in_flight > metrics_.in_flight_peak) {
        metrics_.in_flight_peak = metrics_.in_flight;
    }
    log_event(now_ms, EventKind::AdmitRequest, state_, state_,
              "OK:admitted:" + std::to_string(id));
    out.status = {Code::Ok, "OK:admitted"};
    out.admitted = true;
    out.request_id = id;
    out.state = state_;
    return out;
}

Status LifecycleController::complete_request(uint64_t request_id,
                                             uint64_t now_ms) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    auto it = std::find_if(in_flight_.begin(), in_flight_.end(),
                           [request_id](const InFlightInfo & info) {
                               return info.request_id == request_id;
                           });
    if (it == in_flight_.end()) {
        metrics_.requests_rejected_unknown++;
        metrics_.rejected_operations++;
        return {Code::UnknownRequest, "RED:unknown-request"};
    }
    in_flight_.erase(it);
    metrics_.requests_completed++;
    metrics_.in_flight = static_cast<uint64_t>(in_flight_.size());
    log_event(now_ms, EventKind::CompleteRequest, state_, state_,
              "OK:completed:" + std::to_string(request_id));
    return {Code::Ok, "OK:completed"};
}

Status LifecycleController::cancel_request(uint64_t request_id,
                                           const std::string & reason,
                                           uint64_t now_ms) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    auto it = std::find_if(in_flight_.begin(), in_flight_.end(),
                           [request_id](const InFlightInfo & info) {
                               return info.request_id == request_id;
                           });
    if (it == in_flight_.end()) {
        metrics_.requests_rejected_unknown++;
        metrics_.rejected_operations++;
        return {Code::UnknownRequest, "RED:unknown-request"};
    }
    in_flight_.erase(it);
    metrics_.requests_cancelled++;
    metrics_.in_flight = static_cast<uint64_t>(in_flight_.size());
    std::string token = "OK:cancelled:";
    token += std::to_string(request_id);
    token += ":";
    token += sanitize_detail(reason);
    log_event(now_ms, EventKind::CancelRequest, state_, state_, token);
    return {Code::Ok, "OK:cancelled"};
}

// ---- drain / shutdown / failure --------------------------------------------

Status LifecycleController::begin_drain(uint64_t now_ms) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    if (state_ != State::Ready) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        std::string reason = "RED:invalid-transition:";
        reason += state_name(state_);
        reason += "->draining";
        return {Code::InvalidTransition, reason};
    }
    drain_start_ms_ = now_ms;
    drain_deadline_ms_ = saturating_add_ms(now_ms, cfg_.drain_timeout_ms);
    metrics_.drain_started++;
    transition_locked(State::Draining, now_ms, "OK:drain-started",
                      EventKind::BeginDrain);
    return {Code::Ok, "OK:drain-started"};
}

Status LifecycleController::request_shutdown_impl(uint64_t now_ms,
                                                  EventKind kind,
                                                  const std::string & prefix) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    if (state_ == State::Starting) {
        metrics_.shutdowns_started++;
        transition_locked(State::Stopping, now_ms, prefix, kind);
        return {Code::Ok, prefix};
    }
    if (state_ == State::Ready) {
        drain_start_ms_ = now_ms;
        drain_deadline_ms_ = saturating_add_ms(now_ms, cfg_.drain_timeout_ms);
        metrics_.drain_started++;
        metrics_.shutdowns_started++;
        transition_locked(State::Draining, now_ms, prefix, kind);
        return {Code::Ok, prefix};
    }
    if (state_ == State::Draining) {
        log_event(now_ms, kind, state_, state_, "OK:already-draining");
        return {Code::Ok, "OK:already-draining"};
    }
    if (state_ == State::Stopping) {
        log_event(now_ms, kind, state_, state_, "OK:already-stopping");
        return {Code::Ok, "OK:already-stopping"};
    }
    if (state_ == State::Stopped) {
        log_event(now_ms, kind, state_, state_, "OK:already-stopped");
        return {Code::Ok, "OK:already-stopped"};
    }
    metrics_.invalid_transitions++;
    metrics_.rejected_operations++;
    return {Code::InvalidTransition,
            "RED:invalid-transition:failed->shutdown"};
}

Status LifecycleController::request_shutdown(uint64_t now_ms) {
    return request_shutdown_impl(now_ms, EventKind::ShutdownRequest,
                                 "OK:shutdown-started");
}

DrainResult LifecycleController::drain_step(uint64_t now_ms) {
    DrainResult out;
    out.state = state_;
    out.in_flight = static_cast<uint32_t>(in_flight_.size());
    Status s = common_check(now_ms);
    if (!s.ok()) {
        out.status = s;
        return out;
    }
    if (state_ != State::Draining) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        std::string reason = "RED:invalid-transition:";
        reason += state_name(state_);
        reason += "->drain-step";
        out.status = {Code::InvalidTransition, reason};
        return out;
    }
    if (in_flight_.empty()) {
        metrics_.drain_completed++;
        transition_locked(State::Stopping, now_ms, "OK:drained",
                          EventKind::DrainStep);
        out.status = {Code::Ok, "OK:drained"};
        out.drained = true;
        out.in_flight = 0u;
        out.state = state_;
        return out;
    }
    if (now_ms >= drain_deadline_ms_) {
        const uint32_t canceled = static_cast<uint32_t>(in_flight_.size());
        metrics_.drain_timeouts++;
        transition_locked(State::Stopping, now_ms, "OK:drain-timeout",
                          EventKind::DrainStep);
        cancel_all_in_flight_locked(true);
        out.status = {Code::Ok, "OK:drain-timeout"};
        out.timed_out = true;
        out.canceled = canceled;
        out.in_flight = 0u;
        out.state = state_;
        return out;
    }
    out.status = {Code::Ok, "OK:draining"};
    out.state = state_;
    out.in_flight = static_cast<uint32_t>(in_flight_.size());
    log_event(now_ms, EventKind::DrainStep, state_, state_,
              "OK:draining:" + std::to_string(out.in_flight));
    return out;
}

Status LifecycleController::finish_shutdown(uint64_t now_ms) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    if (state_ == State::Stopped) {
        metrics_.rejected_operations++;
        return {Code::Closed, "RED:already-stopped"};
    }
    if (state_ != State::Stopping) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        std::string reason = "RED:invalid-transition:";
        reason += state_name(state_);
        reason += "->stopped";
        return {Code::InvalidTransition, reason};
    }
    if (!in_flight_.empty()) {
        metrics_.rejected_operations++;
        return {Code::Rejected, "RED:in-flight-remaining:" +
                                    std::to_string(in_flight_.size())};
    }
    transition_locked(State::Stopped, now_ms, "OK:shutdown-complete",
                      EventKind::ShutdownFinish);
    metrics_.shutdowns_completed++;
    return {Code::Ok, "OK:shutdown-complete"};
}

Status LifecycleController::on_failure(const std::string & reason,
                                       uint64_t now_ms) {
    Status s = common_check(now_ms);
    if (!s.ok()) return s;
    if (state_ != State::Starting && state_ != State::Ready &&
        state_ != State::Draining && state_ != State::Stopping) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        std::string token = "RED:invalid-transition:";
        token += state_name(state_);
        token += "->failed";
        return {Code::InvalidTransition, token};
    }
    metrics_.failures++;
    restart_scheduled_ = false;
    pending_restart_attempt_ = 0u;
    std::string token = "RED:failure:";
    token += sanitize_detail(reason);
    transition_locked(State::Failed, now_ms, token, EventKind::Failure);
    cancel_all_in_flight_locked(false);
    return {Code::Ok, "OK:failed"};
}

// ---- restart / backoff ------------------------------------------------------

RestartResult LifecycleController::schedule_restart(uint64_t now_ms) {
    RestartResult out;
    Status s = common_check(now_ms);
    if (!s.ok()) {
        out.status = s;
        out.exhausted = restart_exhausted_;
        return out;
    }
    if (state_ != State::Failed) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        std::string token = "RED:invalid-transition:";
        token += state_name(state_);
        token += "->restart";
        out.status = {Code::InvalidTransition, token};
        return out;
    }
    if (restart_exhausted_) {
        out.exhausted = true;
        out.status = {Code::Exhausted, "RED:restart-exhausted"};
        return out;
    }
    if (restart_scheduled_) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        out.status = {Code::InvalidTransition, "RED:restart-already-scheduled"};
        return out;
    }
    const uint32_t attempt = restart_attempts_ + 1u;
    if (attempt > cfg_.max_restart_attempts) {
        restart_exhausted_ = true;
        metrics_.restarts_exhausted++;
        out.exhausted = true;
        out.attempt = attempt;
        out.status = {Code::Exhausted, "RED:restart-exhausted"};
        return out;
    }
    const uint64_t delay = backoff_delay_ms(cfg_, attempt);
    const uint64_t next = saturating_add_ms(now_ms, delay);
    restart_scheduled_ = true;
    pending_restart_attempt_ = attempt;
    last_backoff_ms_ = delay;
    next_restart_ms_ = next;
    metrics_.restarts_scheduled++;
    log_event(now_ms, EventKind::RestartSchedule, state_, state_,
              "OK:restart-scheduled");
    out.status = {Code::Ok, "OK:restart-scheduled"};
    out.scheduled = true;
    out.attempt = attempt;
    out.delay_ms = delay;
    out.next_restart_ms = next;
    return out;
}

RestartResult LifecycleController::try_restart(uint64_t now_ms) {
    RestartResult out;
    Status s = common_check(now_ms);
    if (!s.ok()) {
        out.status = s;
        out.exhausted = restart_exhausted_;
        return out;
    }
    if (state_ != State::Failed) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        std::string token = "RED:invalid-transition:";
        token += state_name(state_);
        token += "->restart";
        out.status = {Code::InvalidTransition, token};
        return out;
    }
    if (restart_exhausted_) {
        out.exhausted = true;
        out.status = {Code::Exhausted, "RED:restart-exhausted"};
        return out;
    }
    if (!restart_scheduled_) {
        metrics_.invalid_transitions++;
        metrics_.rejected_operations++;
        out.status = {Code::InvalidTransition, "RED:restart-not-scheduled"};
        return out;
    }
    if (now_ms < next_restart_ms_) {
        metrics_.restart_waits++;
        log_event(now_ms, EventKind::RestartAttempt, state_, state_,
                  "WAIT:restart-backoff");
        out.status = {Code::Wait, "WAIT:restart-backoff"};
        out.waiting = true;
        out.attempt = pending_restart_attempt_;
        out.delay_ms = last_backoff_ms_;
        out.next_restart_ms = next_restart_ms_;
        out.wait_remaining_ms = next_restart_ms_ - now_ms;
        return out;
    }
    const uint32_t attempt = pending_restart_attempt_;
    const uint64_t delay = last_backoff_ms_;
    const uint64_t next = next_restart_ms_;
    restart_attempts_ = attempt;
    restart_scheduled_ = false;
    pending_restart_attempt_ = 0u;
    metrics_.restart_attempts++;
    metrics_.restarts_started++;
    transition_locked(State::Starting, now_ms, "OK:restart-started",
                      EventKind::RestartAttempt);
    out.status = {Code::Ok, "OK:restart-started"};
    out.restarted = true;
    out.attempt = attempt;
    out.delay_ms = delay;
    out.next_restart_ms = next;
    return out;
}

// ---- events / signals -------------------------------------------------------

EventOutcome LifecycleController::handle_signal(SignalKind signal,
                                                uint64_t now_ms) {
    EventOutcome out;
    out.state_before = state_;
    out.state_after = state_;
    const int32_t value = static_cast<int32_t>(signal);
    if (value < static_cast<int32_t>(SignalKind::None) ||
        value > static_cast<int32_t>(SignalKind::User1)) {
        metrics_.invalid_argument_ops++;
        metrics_.rejected_operations++;
        out.status = {Code::InvalidArgument, "RED:invalid-signal"};
        return out;
    }
    if (signal == SignalKind::None || signal == SignalKind::Hangup ||
        signal == SignalKind::User1) {
        Status s = common_check(now_ms);
        if (!s.ok()) {
            out.status = s;
            return out;
        }
        metrics_.signals_received++;
        metrics_.signals_ignored++;
        std::string token = "OK:signal-ignored:";
        token += signal_name(signal);
        log_event(now_ms, EventKind::Signal, state_, state_, token);
        out.status = {Code::Ok, token};
        out.state_after = state_;
        return out;
    }
    std::string prefix = "OK:signal:";
    prefix += signal_name(signal);
    prefix += ":shutdown-started";
    Status s = request_shutdown_impl(now_ms, EventKind::Signal, prefix);
    if (s.ok()) {
        metrics_.signals_received++;
        metrics_.signals_shutdown++;
    }
    out.status = s;
    out.state_after = state_;
    out.transitioned = out.state_before != out.state_after;
    return out;
}

EventOutcome LifecycleController::handle_event(const Event & event) {
    EventOutcome out;
    out.state_before = state_;
    switch (event.kind) {
        case EventKind::MarkReady:
            out.status = mark_ready(event.now_ms);
            break;
        case EventKind::HealthUpdate:
            out.status = report_health(event.now_ms, event.dependency,
                                       event.health, event.arg);
            break;
        case EventKind::AdmitRequest: {
            const Admission a = try_admit(event.now_ms);
            out.status = a.status;
            out.admitted = a.admitted;
            out.request_id = a.request_id;
            break;
        }
        case EventKind::CompleteRequest:
            out.status = complete_request(event.request_id, event.now_ms);
            break;
        case EventKind::CancelRequest:
            out.status =
                cancel_request(event.request_id, event.arg, event.now_ms);
            break;
        case EventKind::BeginDrain:
            out.status = begin_drain(event.now_ms);
            break;
        case EventKind::DrainStep: {
            const DrainResult d = drain_step(event.now_ms);
            out.status = d.status;
            break;
        }
        case EventKind::ShutdownRequest:
            out.status = request_shutdown(event.now_ms);
            break;
        case EventKind::ShutdownFinish:
            out.status = finish_shutdown(event.now_ms);
            break;
        case EventKind::Failure:
            out.status = on_failure(event.arg, event.now_ms);
            break;
        case EventKind::RestartSchedule: {
            const RestartResult r = schedule_restart(event.now_ms);
            out.status = r.status;
            out.waiting = r.waiting;
            out.exhausted = r.exhausted;
            out.restart_attempt = r.attempt;
            out.delay_ms = r.delay_ms;
            out.next_restart_ms = r.next_restart_ms;
            break;
        }
        case EventKind::RestartAttempt: {
            const RestartResult r = try_restart(event.now_ms);
            out.status = r.status;
            out.waiting = r.waiting;
            out.exhausted = r.exhausted;
            out.restart_attempt = r.attempt;
            out.delay_ms = r.delay_ms;
            out.next_restart_ms = r.next_restart_ms;
            break;
        }
        case EventKind::Signal: {
            return handle_signal(event.signal, event.now_ms);
        }
        case EventKind::TamperGuard:
            out.status = latch_tamper(event.arg, event.now_ms);
            break;
        default:
            metrics_.invalid_argument_ops++;
            metrics_.rejected_operations++;
            out.status = {Code::InvalidArgument, "RED:invalid-event-kind"};
            break;
    }
    out.state_after = state_;
    out.transitioned = out.state_before != out.state_after;
    return out;
}

// ---- integrity / tamper guards ---------------------------------------------

Status LifecycleController::latch_tamper_internal(const std::string & reason) {
    if (tampered_) return {Code::Tampered, tamper_token()};
    tampered_ = true;
    tamper_reason_ = sanitize_detail(reason);
    metrics_.tamper_detections++;
    log_event(last_now_ms_, EventKind::TamperGuard, state_, state_,
              tamper_token());
    return {Code::Ok, "OK:tamper-latched"};
}

Status LifecycleController::latch_tamper(const std::string & reason,
                                         uint64_t now_ms) {
    if (!config_valid_) {
        metrics_.invalid_config_ops++;
        metrics_.rejected_operations++;
        return {Code::InvalidConfig, config_error_};
    }
    if (tampered_) return {Code::Tampered, tamper_token()};
    if (now_ms > kHardMaxTimestampMs) {
        metrics_.timestamp_range_errors++;
        metrics_.rejected_operations++;
        return {Code::InvalidArgument, "RED:timestamp-out-of-range"};
    }
    if (now_ms < last_now_ms_) {
        metrics_.timestamp_regressions++;
        metrics_.rejected_operations++;
        return {Code::TimestampRegression, "RED:timestamp-regression"};
    }
    last_now_ms_ = now_ms;
    std::string detail = "external:";
    detail += sanitize_detail(reason);
    return latch_tamper_internal(detail);
}

Status LifecycleController::verify_integrity() {
    if (!config_valid_) {
        metrics_.invalid_config_ops++;
        metrics_.rejected_operations++;
        return {Code::InvalidConfig, config_error_};
    }
    if (tampered_) {
        metrics_.tamper_ops_rejected++;
        metrics_.rejected_operations++;
        return {Code::Tampered, tamper_token()};
    }
    auto fail = [this](const std::string & why) -> Status {
        latch_tamper_internal("integrity:" + why);
        return {Code::Tampered, tamper_token()};
    };

    if (receipts_.size() > static_cast<size_t>(cfg_.max_history)) {
        return fail("history-bound");
    }
    if (receipts_.size() + history_truncated_ != state_generation_) {
        return fail("generation");
    }
    if (events_.size() > static_cast<size_t>(cfg_.max_events)) {
        return fail("events-bound");
    }
    if (events_.size() + events_truncated_ != event_seq_) {
        return fail("event-count");
    }
    if (last_receipt_sha256_.size() != 64u) {
        return fail("head-length");
    }

    uint64_t expected_transition = history_truncated_;
    uint64_t prev_event_seq = 0u;
    uint64_t prev_now = 0u;
    for (size_t i = 0; i < receipts_.size(); ++i) {
        const StateReceipt & r = receipts_[i];
        if (r.receipt_version != kReceiptVersion) {
            return fail("receipt-version");
        }
        if (!verify_receipt_sha256(r)) return fail("receipt-sha");
        if (r.config_sha256 != config_sha256_) return fail("config-sha");
        if (!transition_allowed(r.from, r.to)) return fail("transition");
        if (r.transition_seq != expected_transition + 1u) {
            return fail("transition-seq");
        }
        if (r.event_seq == 0u || r.event_seq > event_seq_) {
            return fail("event-seq");
        }
        if (i == 0u) {
            if (history_truncated_ == 0u) {
                if (r.prev_receipt_sha256 != kGenesisReceiptSha256) {
                    return fail("genesis");
                }
            } else if (r.prev_receipt_sha256.size() != 64u) {
                return fail("prev-length");
            }
        } else {
            const StateReceipt & p = receipts_[i - 1u];
            if (r.prev_receipt_sha256 != p.receipt_sha256) {
                return fail("chain");
            }
            if (r.from != p.to) return fail("state-continuity");
            if (r.event_seq <= p.event_seq) return fail("event-order");
            if (r.now_ms < p.now_ms) return fail("now-order");
            if (r.config_sha256 != p.config_sha256) {
                return fail("config-continuity");
            }
        }
        expected_transition = r.transition_seq;
        prev_event_seq = r.event_seq;
        prev_now = r.now_ms;
    }
    (void)prev_event_seq;
    (void)prev_now;
    if (!receipts_.empty()) {
        const StateReceipt & tail = receipts_.back();
        if (tail.receipt_sha256 != last_receipt_sha256_) return fail("head");
        if (tail.to != state_) return fail("state");
    } else if (state_generation_ != 0u) {
        return fail("missing-history");
    }

    uint64_t expected_event_seq = events_truncated_ + 1u;
    bool have_event = false;
    uint64_t last_event_now = 0u;
    for (size_t i = 0; i < events_.size(); ++i) {
        const EventRecord & e = events_[i];
        if (e.event_seq != expected_event_seq) return fail("event-seq-order");
        if (e.event_seq == 0u || e.event_seq > event_seq_) {
            return fail("event-future");
        }
        if (have_event && e.now_ms < last_event_now) {
            return fail("event-time-order");
        }
        const int32_t kind_value = static_cast<int32_t>(e.kind);
        if (kind_value < static_cast<int32_t>(EventKind::MarkReady) ||
            kind_value > static_cast<int32_t>(EventKind::TamperGuard)) {
            return fail("event-kind");
        }
        have_event = true;
        last_event_now = e.now_ms;
        expected_event_seq++;
    }
    if (!events_.empty()) {
        if (events_.back().event_seq != event_seq_) return fail("event-head");
    } else if (event_seq_ != 0u) {
        return fail("events-missing");
    }
    return {Code::Ok, "OK:integrity"};
}

} // namespace lifecycle
} // namespace cyber_llama
