// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_reasoning_runtime; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (opt-in server wiring and runtime gate for the reasoning adapter).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// -----------------------------------------------------------------------------
// server_reasoning_runtime.cpp - opt-in production wiring of the R416 server
// reasoning adapter and the R295 request lifecycle / scheduler adapter.
//
// Classical CPU, deterministic. Default OFF: with no CYBER_LLAMA_SERVER_*
// opt-in environment the runtime never runs an adapter and every gate returns
// Allow. Invalid opt-in configuration is fail-closed: every gate returns the
// typed config error instead of silently running unguarded.
// -----------------------------------------------------------------------------

#include "cyber_llama/server_reasoning_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <utility>

namespace cyber_llama {
namespace server_wiring {

namespace {

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() &&
           text.compare(0u, prefix.size(), prefix) == 0;
}

std::string u64s(uint64_t value) { return std::to_string(value); }

std::string json_quote(std::string_view raw) {
    return "\"" + prompt_firewall::json_escape(raw) + "\"";
}

std::string env_value(EnvLookup lookup, const char * name) {
    const char * value = lookup ? lookup(name) : std::getenv(name);
    return value ? std::string(value) : std::string();
}

// Bounded lowercase alphanumeric word tokens (deterministic retrieval unit).
std::vector<std::string> word_tokens(std::string_view text) {
    std::vector<std::string> out;
    std::string current;
    for (const char ch : text) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (std::isalnum(uch)) {
            current.push_back(static_cast<char>(std::tolower(uch)));
        } else if (!current.empty()) {
            out.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) out.push_back(std::move(current));
    return out;
}

std::string basename_of(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1u);
}

// Reads one small file fully; returns false when unreadable or over the bound.
bool read_small_file(const std::string & path, std::string & out,
                     size_t max_bytes) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in) return false;
    out.clear();
    char buffer[512];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const std::streamsize got = in.gcount();
        if (got <= 0) break;
        if (out.size() + static_cast<size_t>(got) > max_bytes) return false;
        out.append(buffer, static_cast<size_t>(got));
    }
    return true;
}

bool read_first_line(const std::string & path, std::string & out) {
    std::string raw;
    if (!read_small_file(path, raw, 256u)) return false;
    const size_t newline = raw.find('\n');
    out = newline == std::string::npos ? raw : raw.substr(0u, newline);
    while (!out.empty() && (out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return !out.empty();
}

bool read_double_file(const std::string & path, double & out) {
    std::string raw;
    if (!read_first_line(path, raw)) return false;
    try {
        size_t used = 0u;
        const double value = std::stod(raw, &used);
        if (used == 0u || value != value) return false; // NaN
        out = value;
        return true;
    } catch (...) {
        return false;
    }
}

std::string lower_ascii(std::string value) {
    for (char & ch : value) {
        ch = static_cast<char>(
            std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
}

bool parse_bool(const std::string & raw, bool & out) {
    const std::string v = lower_ascii(raw);
    if (v.empty() || v == "0" || v == "false" || v == "off" || v == "no") {
        out = false;
        return true;
    }
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        out = true;
        return true;
    }
    return false;
}

bool parse_u64(const std::string & raw, uint64_t min_value,
               uint64_t max_value, uint64_t & out) {
    if (raw.empty()) return false;
    uint64_t value = 0;
    for (char ch : raw) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        value = value * 10u + digit;
    }
    if (value < min_value || value > max_value) return false;
    out = value;
    return true;
}

bool parse_mode(const std::string & raw, Mode & out) {
    const std::string v = lower_ascii(raw);
    if (v.empty() || v == "0" || v == "off" || v == "false" || v == "no") {
        out = Mode::Off;
        return true;
    }
    if (v == "audit" || v == "observe") {
        out = Mode::Audit;
        return true;
    }
    if (v == "1" || v == "on" || v == "true" || v == "enforce" ||
        v == "strict") {
        out = Mode::Enforce;
        return true;
    }
    return false;
}

bool parse_route(const std::string & raw, server_reasoning::Route & out) {
    const std::string v = lower_ascii(raw);
    if (v.empty() || v == "auto") { out = server_reasoning::Route::Auto; return true; }
    if (v == "deduction" || v == "native-deduction") {
        out = server_reasoning::Route::NativeDeduction; return true;
    }
    if (v == "abduction" || v == "native-abduction") {
        out = server_reasoning::Route::NativeAbduction; return true;
    }
    if (v == "counterfactual" || v == "native-counterfactual") {
        out = server_reasoning::Route::NativeCounterfactual; return true;
    }
    if (v == "analogy" || v == "native-analogy") {
        out = server_reasoning::Route::NativeAnalogy; return true;
    }
    if (v == "defeasible" || v == "native-defeasible") {
        out = server_reasoning::Route::NativeDefeasible; return true;
    }
    if (v == "temporal" || v == "native-temporal") {
        out = server_reasoning::Route::NativeTemporal; return true;
    }
    if (v == "full-pipeline" || v == "pipeline" || v == "full") {
        out = server_reasoning::Route::FullPipeline; return true;
    }
    if (v == "control-plain-ar" || v == "control-ar") {
        out = server_reasoning::Route::ControlPlainAR; return true;
    }
    if (v == "control-plain-pipeline" || v == "control-pipeline") {
        out = server_reasoning::Route::ControlPlainPipeline; return true;
    }
    return false;
}

void set_error(Config & cfg, const std::string & detail) {
    cfg.valid = false;
    cfg.error = "NODATA:invalid-config:" + detail;
}

std::string canonical_config(const Config & cfg) {
    std::string out;
    out += "schema=" + u64s(kSchemaVersion);
    out += ";mode=" + std::string(mode_name(cfg.mode));
    out += ";requested=" + u64s(cfg.requested ? 1u : 0u);
    out += ";scheduler=" + u64s(cfg.scheduler_enabled ? 1u : 0u);
    out += ";scan_response=" + u64s(cfg.scan_response ? 1u : 0u);
    out += ";local_hour=" + u64s(cfg.local_hour);
    out += ";allow_quiet_hours=" + u64s(cfg.allow_quiet_hours ? 1u : 0u);
    out += ";thermal_enforced=" + u64s(cfg.thermal_enforced ? 1u : 0u);
    out += ";route=" + std::string(server_reasoning::route_name(cfg.route));
    out += ";max_prompt_bytes=" + u64s(cfg.max_prompt_bytes);
    out += ";max_response_bytes=" + u64s(cfg.max_response_bytes);
    out += ";max_in_flight=" + u64s(cfg.max_in_flight);
    out += ";max_queue=" + u64s(cfg.max_queue);
    out += ";max_active_slots=" + u64s(cfg.max_active_slots);
    out += ";token_budget=" + u64s(cfg.token_budget);
    out += ";context_budget=" + u64s(cfg.context_budget_tokens);
    out += ";memory_free=" + u64s(cfg.memory_free_bytes);
    out += ";model_weights=" + u64s(cfg.model_weights_bytes);
    out += ";kv_bytes_per_token=" + u64s(cfg.kv_bytes_per_token);
    out += ";scratch_per_slot=" + u64s(cfg.compute_scratch_bytes_per_slot);
    out += ";evidence_corpus=" + cfg.evidence_corpus_file;
    out += ";retrieval_top_k=" + u64s(cfg.retrieval_top_k);
    out += ";hwmon_root=" + cfg.hwmon_root;
    return out;
}

server_reasoning::Config make_adapter_config(const Config & cfg) {
    server_reasoning::Config adapter;
    adapter.firewall.max_input_bytes =
        std::max(cfg.max_prompt_bytes, cfg.max_response_bytes) + 4096u;
    adapter.max_model_text_bytes = cfg.max_response_bytes;
    return adapter;
}

} // namespace

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Off:     return "off";
        case Mode::Audit:   return "audit";
        case Mode::Enforce: return "enforce";
    }
    return "off";
}

const char * decision_kind_name(DecisionKind kind) noexcept {
    switch (kind) {
        case DecisionKind::Allow:  return "allow";
        case DecisionKind::NoData: return "nodata";
        case DecisionKind::Red:    return "red";
    }
    return "nodata";
}

// -----------------------------------------------------------------------------
// Thermal / power telemetry (hwmon sysfs)
// -----------------------------------------------------------------------------

ThermalTelemetry read_thermal_telemetry(const std::string & hwmon_root) {
    ThermalTelemetry out;
    std::string gpu_source;
    std::string cpu_source;

    for (uint32_t index = 0u; index < 64u; ++index) {
        const std::string dir = hwmon_root + "/hwmon" + u64s(index);
        std::string name;
        if (!read_first_line(dir + "/name", name)) continue;

        if (name == "amdgpu") {
            double milli = 0.0;
            if (read_double_file(dir + "/temp1_input", milli) && milli > 0.0 &&
                milli < 200000.0) {
                out.gpu_available = true;
                out.gpu_celsius = milli / 1000.0;
                gpu_source = "amdgpu";
            }
            double micro_watts = 0.0;
            if (read_double_file(dir + "/power1_average", micro_watts) &&
                micro_watts >= 0.0) {
                out.power_available = true;
                out.power_watts = micro_watts / 1e6;
            } else if (read_double_file(dir + "/power1_input", micro_watts) &&
                       micro_watts >= 0.0) {
                out.power_available = true;
                out.power_watts = micro_watts / 1e6;
            }
        } else if (name == "k10temp" || name == "coretemp" ||
                   name == "zenpower") {
            double milli = 0.0;
            if (read_double_file(dir + "/temp1_input", milli) && milli > 0.0 &&
                milli < 200000.0) {
                out.cpu_available = true;
                out.cpu_celsius = milli / 1000.0;
                cpu_source = name;
            }
        }
    }

    out.available = out.gpu_available || out.cpu_available;
    if (!out.available) {
        out.source = "NODATA:no-hwmon-temperature";
        out.status = "NODATA:thermal-sensors-unreadable";
        return out;
    }
    out.source = "hwmon:" + (gpu_source.empty() ? std::string("none")
                                                : gpu_source) +
                 "+" + (cpu_source.empty() ? std::string("none") : cpu_source);
    out.status = (out.gpu_available && out.cpu_available)
                     ? "OK:hwmon-cpu+gpu"
                     : (out.gpu_available ? "OK:hwmon-gpu"
                                          : "OK:hwmon-cpu");
    return out;
}

// -----------------------------------------------------------------------------
// Config
// -----------------------------------------------------------------------------

Config config_from_env(EnvLookup lookup) {
    Config cfg;

    // Any opt-in variable, valid or not, marks the feature as requested so an
    // invalid value stays fail-closed instead of reverting to default-off.
    static const char * kOptInEnv[] = {
        "CYBER_LLAMA_SERVER_REASONING",
        "CYBER_LLAMA_SERVER_REASONING_RESPONSE",
        "CYBER_LLAMA_SERVER_REASONING_ROUTE",
        "CYBER_LLAMA_SERVER_REASONING_MAX_PROMPT_BYTES",
        "CYBER_LLAMA_SERVER_REASONING_MAX_RESPONSE_BYTES",
        "CYBER_LLAMA_SERVER_REASONING_MAX_IN_FLIGHT",
        "CYBER_LLAMA_SERVER_SCHEDULER",
        "CYBER_LLAMA_SERVER_SCHEDULER_MAX_QUEUE",
        "CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS",
        "CYBER_LLAMA_SERVER_SCHEDULER_TOKEN_BUDGET",
        "CYBER_LLAMA_SERVER_SCHEDULER_CONTEXT_BUDGET",
        "CYBER_LLAMA_SERVER_SCHEDULER_MEMORY_FREE",
        "CYBER_LLAMA_SERVER_SCHEDULER_MODEL_WEIGHTS",
        "CYBER_LLAMA_SERVER_SCHEDULER_KV_BYTES_PER_TOKEN",
        "CYBER_LLAMA_SERVER_SCHEDULER_SCRATCH_PER_SLOT",
        "CYBER_LLAMA_SERVER_SCHEDULER_THERMAL",
        "CYBER_LLAMA_SERVER_RETRIEVAL_TOP_K",
        "CYBER_LLAMA_SERVER_EVIDENCE_FILE",
    };
    for (const char * name : kOptInEnv) {
        if (!env_value(lookup, name).empty()) {
            cfg.requested = true;
            break;
        }
    }

    const std::string raw_mode = env_value(lookup, "CYBER_LLAMA_SERVER_REASONING");
    if (!parse_mode(raw_mode, cfg.mode)) {
        set_error(cfg, "reasoning-mode");
    }

    const std::string raw_sched = env_value(lookup, "CYBER_LLAMA_SERVER_SCHEDULER");
    if (!raw_sched.empty() && !parse_bool(raw_sched, cfg.scheduler_enabled)) {
        set_error(cfg, "scheduler");
    }

    const std::string raw_resp =
        env_value(lookup, "CYBER_LLAMA_SERVER_REASONING_RESPONSE");
    if (!raw_resp.empty() && !parse_bool(raw_resp, cfg.scan_response)) {
        set_error(cfg, "reasoning-response");
    }

    const std::string raw_route =
        env_value(lookup, "CYBER_LLAMA_SERVER_REASONING_ROUTE");
    if (!raw_route.empty() && !parse_route(raw_route, cfg.route)) {
        set_error(cfg, "reasoning-route");
    }

    const std::string raw_thermal =
        env_value(lookup, "CYBER_LLAMA_SERVER_SCHEDULER_THERMAL");
    if (!raw_thermal.empty() && !parse_bool(raw_thermal, cfg.thermal_enforced)) {
        set_error(cfg, "scheduler-thermal");
    }

    const std::string raw_top_k =
        env_value(lookup, "CYBER_LLAMA_SERVER_RETRIEVAL_TOP_K");
    if (!raw_top_k.empty()) {
        uint64_t parsed = 0;
        if (!parse_u64(raw_top_k, 1u, kHardMaxRetrievalTopK, parsed)) {
            set_error(cfg, "retrieval-top-k");
        } else {
            cfg.retrieval_top_k = static_cast<uint32_t>(parsed);
        }
    }

    cfg.evidence_corpus_file =
        env_value(lookup, "CYBER_LLAMA_SERVER_EVIDENCE_FILE");
    const std::string raw_hwmon =
        env_value(lookup, "CYBER_LLAMA_SERVER_HWMON_ROOT");
    if (!raw_hwmon.empty()) {
        if (raw_hwmon.size() > kDefaultHwmonRootMaxBytes) {
            set_error(cfg, "hwmon-root");
        } else {
            cfg.hwmon_root = raw_hwmon;
        }
    }

    struct U64Field {
        const char * env;
        uint64_t min_value;
        uint64_t max_value;
        uint64_t * target;
    };
    uint64_t max_prompt = cfg.max_prompt_bytes;
    uint64_t max_response = cfg.max_response_bytes;
    const U64Field fields[] = {
        {"CYBER_LLAMA_SERVER_REASONING_MAX_PROMPT_BYTES", 1024u,
         kHardMaxPromptBytes, &max_prompt},
        {"CYBER_LLAMA_SERVER_REASONING_MAX_RESPONSE_BYTES", 256u,
         kHardMaxResponseBytes, &max_response},
        {"CYBER_LLAMA_SERVER_REASONING_MAX_IN_FLIGHT", 1u, kHardMaxInFlight,
         nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MAX_QUEUE", 1u,
         request_queue::kHardMaxQueue, nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS", 1u,
         request_queue::kHardMaxSlots, nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_TOKEN_BUDGET", 1u,
         request_queue::kHardMaxBudgetTokens, nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_CONTEXT_BUDGET", 1u,
         request_queue::kHardMaxBudgetTokens, nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MEMORY_FREE", 1u,
         request_queue::kHardMaxMemoryBytes, nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MODEL_WEIGHTS", 0u,
         request_queue::kHardMaxMemoryBytes, nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_KV_BYTES_PER_TOKEN", 1u,
         request_queue::kHardMaxMemoryBytes, nullptr},
        {"CYBER_LLAMA_SERVER_SCHEDULER_SCRATCH_PER_SLOT", 0u,
         request_queue::kHardMaxMemoryBytes, nullptr},
    };
    for (const U64Field & field : fields) {
        const std::string raw = env_value(lookup, field.env);
        if (raw.empty()) continue;
        uint64_t parsed = 0;
        if (!parse_u64(raw, field.min_value, field.max_value, parsed)) {
            set_error(cfg, field.env);
            continue;
        }
        if (field.target != nullptr) {
            *field.target = parsed;
        }
    }
    cfg.max_prompt_bytes = static_cast<size_t>(max_prompt);
    cfg.max_response_bytes = static_cast<size_t>(max_response);

    // Re-read the fields that have dedicated members (kept explicit so a typo
    // cannot silently bind the wrong member).
    const struct {
        const char * env;
        uint32_t * target;
        uint32_t min_value;
        uint32_t max_value;
    } u32f[] = {
        {"CYBER_LLAMA_SERVER_REASONING_MAX_IN_FLIGHT", &cfg.max_in_flight, 1u,
         kHardMaxInFlight},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MAX_QUEUE", &cfg.max_queue, 1u,
         request_queue::kHardMaxQueue},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS", &cfg.max_active_slots, 1u,
         request_queue::kHardMaxSlots},
    };
    for (const auto & field : u32f) {
        const std::string raw = env_value(lookup, field.env);
        if (raw.empty()) continue;
        uint64_t parsed = 0;
        if (parse_u64(raw, field.min_value, field.max_value, parsed)) {
            *field.target = static_cast<uint32_t>(parsed);
        }
    }
    const struct {
        const char * env;
        uint64_t * target;
    } u64f[] = {
        {"CYBER_LLAMA_SERVER_SCHEDULER_TOKEN_BUDGET", &cfg.token_budget},
        {"CYBER_LLAMA_SERVER_SCHEDULER_CONTEXT_BUDGET", &cfg.context_budget_tokens},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MEMORY_FREE", &cfg.memory_free_bytes},
        {"CYBER_LLAMA_SERVER_SCHEDULER_MODEL_WEIGHTS", &cfg.model_weights_bytes},
        {"CYBER_LLAMA_SERVER_SCHEDULER_KV_BYTES_PER_TOKEN", &cfg.kv_bytes_per_token},
        {"CYBER_LLAMA_SERVER_SCHEDULER_SCRATCH_PER_SLOT", &cfg.compute_scratch_bytes_per_slot},
    };
    for (const auto & field : u64f) {
        const std::string raw = env_value(lookup, field.env);
        if (raw.empty()) continue;
        uint64_t parsed = 0;
        if (parse_u64(raw, 0u, request_queue::kHardMaxMemoryBytes, parsed)) {
            *field.target = parsed;
        }
    }

    cfg.sha256 = server_reasoning::sha256_hex(canonical_config(cfg));
    return cfg;
}

std::string config_sha256(const Config & config) {
    return server_reasoning::sha256_hex(canonical_config(config));
}

// -----------------------------------------------------------------------------
// Runtime
// -----------------------------------------------------------------------------

Runtime::Runtime(Config config)
    : config_(std::move(config)), reasoning_(make_adapter_config(config_)) {
    if (config_.sha256.empty()) {
        config_.sha256 = config_sha256(config_);
    }
}

Runtime::~Runtime() = default;

bool Runtime::started() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return started_;
}

void Runtime::start(uint64_t now_ms, const std::string & model_label) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (started_) return;
    started_ = true;
    model_label_ = model_label;
    if (!config_.valid) return;

    // Retrieval corpus is relevant to the reasoning gate too (not only the
    // scheduler gate), so it loads before the scheduler short-circuit.
    load_evidence_corpus_locked();
    if (!config_.valid) return;

    if (!config_.scheduler_enabled) return;

    server_sched::Config sched_cfg;
    sched_cfg.queue.max_queue = config_.max_queue;
    sched_cfg.queue.max_active_slots = config_.max_active_slots;
    sched_cfg.queue.token_budget = config_.token_budget;
    sched_cfg.queue.context_budget_tokens = config_.context_budget_tokens;
    sched_cfg.queue.memory_free_bytes = config_.memory_free_bytes;
    sched_cfg.queue.model_weights_bytes = config_.model_weights_bytes;
    sched_cfg.queue.kv_bytes_per_token = config_.kv_bytes_per_token;
    sched_cfg.queue.compute_scratch_bytes_per_slot =
        config_.compute_scratch_bytes_per_slot;
    sched_cfg.local_hour = config_.local_hour;
    sched_cfg.allow_quiet_hours = config_.allow_quiet_hours;
    sched_cfg.enforce_sleep_gate = true;
    sched_cfg.enforce_thermal_gate = config_.thermal_enforced;
    sched_cfg.enforce_lifecycle_gate = true;

    if (!server_sched::config_valid(sched_cfg)) {
        config_.valid = false;
        config_.error = std::string("NODATA:invalid-config:scheduler:") +
                        server_sched::config_error(sched_cfg);
        return;
    }

    scheduler_ = std::make_unique<server_sched::ServerSchedulerAdapter>(sched_cfg);

    scheduler_->report_dependency(lifecycle::Dependency::ModelLoad,
                                  lifecycle::HealthStatus::Healthy,
                                  "OK:model-loaded", now_ms);
    scheduler_->report_dependency(lifecycle::Dependency::KvStore,
                                  lifecycle::HealthStatus::Healthy,
                                  "OK:kv-arena", now_ms);
    scheduler_->report_dependency(lifecycle::Dependency::Disk,
                                  lifecycle::HealthStatus::Healthy,
                                  "OK:model-file", now_ms);
    if (config_.thermal_enforced) {
        thermal_ = read_thermal_telemetry(config_.hwmon_root);
        if (thermal_.gpu_available) {
            scheduler_->report_dependency(
                lifecycle::Dependency::GpuThermal, lifecycle::HealthStatus::Healthy,
                "OK:hwmon-gpu=" + u64s(static_cast<uint64_t>(
                    thermal_.gpu_celsius * 1000.0)) + "mC", now_ms);
        } else {
            scheduler_->report_dependency(
                lifecycle::Dependency::GpuThermal,
                lifecycle::HealthStatus::NoData,
                "NODATA:no-amdgpu-hwmon-temperature", now_ms);
        }
    } else {
        // CPU-only deployment: there is no GPU thermal dependency to report.
        // This is an explicit scope statement, not a sensor reading.
        scheduler_->report_dependency(
            lifecycle::Dependency::GpuThermal, lifecycle::HealthStatus::Healthy,
            "OK:cpu-only-no-gpu-thermal-sensor", now_ms);
    }

    const server_sched::Status started = scheduler_->start(now_ms);
    if (!started.ok()) {
        metrics_.scheduler_rejected++;
        // Keep the adapter for typed reporting, but mark the gate unavailable.
        config_.valid = false;
        config_.error = "NODATA:scheduler-start:" + started.reason;
    }
}

bool Runtime::ensure_scheduler_locked(uint64_t now_ns, uint64_t now_ms) {
    if (!config_.scheduler_enabled) return true;
    if (!scheduler_) return false;

    server_sched::ThermalTickInput thermal_input;
    refresh_thermal_locked(now_ms, thermal_input);
    const server_sched::TickResult tick =
        scheduler_->tick(now_ns, now_ms, thermal_input);
    if (!tick.status.ok()) {
        if (config_.thermal_enforced &&
            (tick.plan.thermal_blocked || tick.status.code ==
                 server_sched::Code::NoDataThermalGate)) {
            ++metrics_.thermal_denials;
        }
        metrics_.scheduler_rejected++;
        return false;
    }
    return true;
}

// Keeps the scheduler's timestamp sequence nondecreasing when concurrent
// callers sampled the clock before acquiring mutex_.
void Runtime::clamp_now_locked(uint64_t & now_ns, uint64_t & now_ms) {
    if (now_ns < last_now_ns_) now_ns = last_now_ns_;
    if (now_ms < last_now_ms_) now_ms = last_now_ms_;
    last_now_ns_ = now_ns;
    last_now_ms_ = now_ms;
}

void Runtime::refresh_thermal_locked(uint64_t now_ms,
                                    server_sched::ThermalTickInput & out) {
    out = server_sched::ThermalTickInput{};
    if (!config_.thermal_enforced) return;

    thermal_ = read_thermal_telemetry(config_.hwmon_root);
    if (!thermal_.available) {
        ++metrics_.thermal_nodata;
        return;
    }
    ++metrics_.thermal_readings;

    thermal_governor::TelemetryReading reading;
    reading.timestamp_ms = now_ms;
    reading.origin = thermal_governor::TelemetryOrigin::Sysfs;
    if (thermal_.gpu_available) {
        reading.gpu_temp.readable = true;
        reading.gpu_temp.celsius = thermal_.gpu_celsius;
    }
    if (thermal_.cpu_available) {
        reading.cpu_temp.readable = true;
        reading.cpu_temp.celsius = thermal_.cpu_celsius;
    }
    if (thermal_.power_available) {
        reading.power.readable = true;
        reading.power.watts = thermal_.power_watts;
        reading.power.source = thermal_governor::PowerSource::Hwmon;
    }
    out.has_reading = true;
    out.reading = reading;
    out.route = "server";

    const double hottest = std::max(thermal_.gpu_celsius, thermal_.cpu_celsius);
    metrics_.thermal_temp_millicelsius =
        static_cast<uint64_t>(hottest * 1000.0);
    metrics_.thermal_power_milliwatts =
        static_cast<uint64_t>(thermal_.power_watts * 1000.0);
}

ThermalTelemetry Runtime::thermal_telemetry() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return thermal_;
}

void Runtime::load_evidence_corpus_locked() {
    corpus_.clear();
    if (config_.evidence_corpus_file.empty()) return;

    std::ifstream in(config_.evidence_corpus_file);
    if (!in) {
        config_.valid = false;
        config_.error = "NODATA:invalid-config:evidence-file-unreadable";
        return;
    }
    std::set<std::string> seen;
    std::string line;
    size_t bytes = 0u;
    size_t lineno = 0u;
    while (std::getline(in, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        bytes += line.size() + 1u;
        if (bytes > kHardMaxEvidenceCorpusBytes) {
            config_.valid = false;
            config_.error = "NODATA:invalid-config:evidence-file-too-large";
            corpus_.clear();
            return;
        }
        if (line.empty() || line[0] == '#') continue;
        if (corpus_.size() >= kHardMaxEvidenceCorpusDocs) {
            config_.valid = false;
            config_.error = "NODATA:invalid-config:evidence-file-doc-limit";
            corpus_.clear();
            return;
        }
        server_reasoning::EvidenceItem item;
        item.id = "corpus:" +
                  server_reasoning::sha256_hex(line).substr(0u, 16u);
        if (!seen.insert(item.id).second) continue;
        item.url = "file:" + config_.evidence_corpus_file;
        item.title = basename_of(config_.evidence_corpus_file);
        item.text = line;
        item.score = 10;
        item.published_ms = 0;
        item.permissive = true;
        item.reliability = 1.0;
        item.anchor = item.id;
        corpus_.push_back(std::move(item));
    }
    (void) lineno;
}

std::vector<server_reasoning::EvidenceItem> Runtime::retrieve_locked(
        const std::string & prompt_text) const {
    std::vector<server_reasoning::EvidenceItem> out;
    if (corpus_.empty() || prompt_text.empty()) return out;

    std::set<std::string> query;
    for (std::string & token : word_tokens(prompt_text)) {
        query.insert(std::move(token));
    }
    if (query.empty()) return out;

    struct Scored {
        uint32_t score = 0;
        size_t index = 0;
    };
    std::vector<Scored> scored;
    for (size_t i = 0u; i < corpus_.size(); ++i) {
        std::set<std::string> doc;
        for (std::string & token : word_tokens(corpus_[i].text)) {
            doc.insert(std::move(token));
        }
        uint32_t score = 0u;
        for (const std::string & token : query) {
            if (doc.count(token) != 0u) ++score;
        }
        if (score > 0u) scored.push_back({score, i});
    }
    std::sort(scored.begin(), scored.end(),
              [](const Scored & a, const Scored & b) {
                  if (a.score != b.score) return a.score > b.score;
                  return a.index < b.index;
              });
    const size_t take =
        std::min<size_t>(config_.retrieval_top_k, scored.size());
    out.reserve(take);
    for (size_t i = 0u; i < take; ++i) {
        out.push_back(corpus_[scored[i].index]);
    }
    return out;
}

Decision Runtime::make_decision_locked(
        const std::string & request_id, const std::string & phase,
        DecisionKind kind, const std::string & reason,
        const std::string & adapter_status,
        const std::string & adapter_receipt, uint32_t cost_units,
        const std::string & scheduler_status, uint64_t scheduler_id) {
    Decision out;
    out.kind = kind;
    out.reason = reason;
    out.adapter_status = adapter_status;
    out.adapter_receipt_sha256 = adapter_receipt;
    out.cost_units = cost_units;
    out.scheduler_status = scheduler_status;
    out.scheduler_id = scheduler_id;

    std::string payload;
    payload += "{\"schema\":" + json_quote(kReceiptSchema);
    payload += ",\"schema_version\":" + u64s(kSchemaVersion);
    payload += ",\"seq\":" + u64s(metrics_.receipts + 1u);
    payload += ",\"phase\":" + json_quote(phase);
    payload += ",\"request_id\":" + json_quote(request_id);
    payload += ",\"mode\":" + json_quote(mode_name(config_.mode));
    payload += ",\"decision\":" + json_quote(decision_kind_name(kind));
    payload += ",\"reason\":" + json_quote(reason);
    payload += ",\"adapter_status\":" + json_quote(adapter_status);
    payload += ",\"adapter_receipt_sha256\":" + json_quote(adapter_receipt);
    payload += ",\"scheduler_status\":" + json_quote(scheduler_status);
    payload += ",\"scheduler_id\":" + u64s(scheduler_id);
    payload += ",\"config_sha256\":" + json_quote(config_.sha256);
    payload += "}";
    const std::string digest = server_reasoning::sha256_hex(payload);
    out.receipt_sha256 = digest;
    payload.insert(payload.size() - 1u,
                   ",\"receipt_sha256\":" + json_quote(digest));
    out.receipt_json = std::move(payload);

    append_receipt_locked(out.receipt_json);
    return out;
}

void Runtime::append_receipt_locked(const std::string & receipt_json) {
    ++metrics_.receipts;
    receipt_history_.push_back(receipt_json);
    if (receipt_history_.size() > kMaxReceiptHistory) {
        receipt_history_.erase(receipt_history_.begin());
        ++metrics_.receipts_truncated;
    }
    last_receipt_json_ = receipt_json;
}

Decision Runtime::run_adapter_locked(
        const std::string & request_id, const std::string & phase,
        server_reasoning::Request & request, bool block_on_nodata,
        bool preflight) {
    ++metrics_.adapter_runs;
    server_reasoning::Response response;
    try {
        response = reasoning_.handle(request);
    } catch (...) {
        // Fail closed: an adapter exception is a typed NODATA, never a pass.
        ++metrics_.adapter_nodata;
        return make_decision_locked(request_id, phase, DecisionKind::NoData,
                                    "NODATA:adapter-exception",
                                    "NODATA:adapter-exception", "", 0u,
                                    "SKIPPED", 0u);
    }
    metrics_.adapter_cost_units += response.cost_units;

    const std::string status = response.status_token();
    DecisionKind kind = DecisionKind::Allow;
    std::string reason = response.reason;
    switch (response.kind) {
        case server_reasoning::Kind::Ok:
            ++metrics_.adapter_ok;
            if (block_on_nodata && !response.accepted_for_server()) {
                // A control arm or an ungrounded/unverified OK is never a
                // production answer, even though the adapter finished.
                kind = DecisionKind::NoData;
                reason = response.control_arm
                             ? "NODATA:control-arm-not-admissible"
                             : "NODATA:not-accepted-for-server";
            }
            break;
        case server_reasoning::Kind::NoData:
            ++metrics_.adapter_nodata;
            kind = block_on_nodata ? DecisionKind::NoData : DecisionKind::Allow;
            if (preflight && kind == DecisionKind::Allow) {
                // The request pre-gate cannot verify an answer that does not
                // exist yet; only the reason stage's "no answer yet" NODATA is
                // admissible. Verifier/config/budget/cancel NODATA is not.
                const bool pre_answer =
                    status == "NODATA:invalid-request:empty-goal" ||
                    status == "NODATA:retrieval-empty";
                if (!pre_answer) kind = DecisionKind::NoData;
            }
            break;
        case server_reasoning::Kind::Red:
            ++metrics_.adapter_red;
            kind = DecisionKind::Red;
            break;
    }

    return make_decision_locked(
        request_id, phase, kind, reason, status,
        response.receipt_sha256, response.cost_units,
        config_.scheduler_enabled ? "OK:accounted" : "SKIPPED", 0u);
}

Decision Runtime::on_request(uint64_t now_ns, uint64_t now_ms,
                             const std::string & request_id,
                             const std::string & prompt_text,
                             uint32_t prompt_tokens, uint32_t output_tokens,
                             int priority_class,
                             const EvidenceInput & input) {
    std::lock_guard<std::mutex> lock(mutex_);
    clamp_now_locked(now_ns, now_ms);
    ++metrics_.requests;

    if (config_.valid && config_.mode == Mode::Off &&
        !config_.scheduler_enabled) {
        ++metrics_.request_allow;
        // Default OFF: no adapter run, no receipt, no allocation.
        return Decision{};
    }
    if (!config_.valid) {
        ++metrics_.config_rejected;
        ++metrics_.request_nodata;
        return make_decision_locked(request_id, "request",
                                    DecisionKind::NoData, config_.error,
                                    "NODATA:config", "", 0u,
                                    "NODATA:config", 0u);
    }
    if (in_flight_.size() >= config_.max_in_flight) {
        ++metrics_.request_nodata;
        return make_decision_locked(request_id, "request",
                                    DecisionKind::NoData,
                                    "NODATA:in-flight-capacity",
                                    "SKIPPED", "", 0u, "SKIPPED", 0u);
    }
    if (prompt_text.size() > config_.max_prompt_bytes) {
        ++metrics_.request_nodata;
        return make_decision_locked(request_id, "request",
                                    DecisionKind::NoData,
                                    "NODATA:prompt-over-gate-budget",
                                    "SKIPPED", "", 0u, "SKIPPED", 0u);
    }

    // Merge caller evidence with deterministic corpus retrieval (dedup by id).
    EvidenceInput effective = input;
    for (const server_reasoning::EvidenceItem & item :
         retrieve_locked(prompt_text)) {
        bool duplicate = false;
        for (const server_reasoning::EvidenceItem & existing :
             effective.evidence) {
            if (existing.id == item.id) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            effective.evidence.push_back(item);
            ++metrics_.evidence_retrieved;
        }
    }
    metrics_.evidence_items += effective.evidence.size();
    if (effective.has_verifier()) ++metrics_.verifier_inputs;

    InFlight in_flight;
    in_flight.prompt_text = prompt_text;
    in_flight.input = effective;
    std::string scheduler_status = "SKIPPED";
    uint64_t scheduler_id = 0;

    // Thermal must be probed before admission: request_queue's thermal gate
    // reads the governor's last decision, which only a tick populates.
    if (config_.scheduler_enabled && scheduler_ && config_.thermal_enforced) {
        if (!ensure_scheduler_locked(now_ns, now_ms)) {
            ++metrics_.request_nodata;
            return make_decision_locked(
                request_id, "request", DecisionKind::NoData,
                "NODATA:thermal-gate", "SKIPPED", "", 0u,
                "NODATA:thermal-gate", 0u);
        }
    }

    if (config_.scheduler_enabled && scheduler_ && config_.valid) {
        ++metrics_.scheduler_submits;
        request_queue::Request rq;
        rq.prompt_tokens = std::max(1u, prompt_tokens);
        rq.output_tokens = std::max(1u, output_tokens);
        const int clamped = std::max(0, std::min(2, priority_class));
        rq.priority = static_cast<request_queue::PriorityClass>(clamped);

        const server_sched::SubmitOutcome submitted =
            scheduler_->submit(rq, now_ns, now_ms);
        scheduler_status = submitted.status.reason;
        if (!submitted.queued) {
            ++metrics_.scheduler_rejected;
            ++metrics_.request_nodata;
            return make_decision_locked(
                request_id, "request", DecisionKind::NoData,
                "NODATA:scheduler-admission:" + submitted.status.reason,
                "SKIPPED", "", 0u, scheduler_status, submitted.id);
        }
        ++metrics_.scheduler_accepted;
        scheduler_id = submitted.id;
        in_flight.scheduler_id = submitted.id;
        in_flight.scheduler_active = true;

        if (!ensure_scheduler_locked(now_ns, now_ms)) {
            scheduler_->cancel(submitted.id, "NODATA:scheduler-tick-failed",
                               now_ns, now_ms);
            ++metrics_.scheduler_rejected;
            ++metrics_.request_nodata;
            return make_decision_locked(
                request_id, "request", DecisionKind::NoData,
                "NODATA:scheduler-tick-failed", "SKIPPED", "", 0u,
                "NODATA:scheduler-tick-failed", submitted.id);
        }
        ++metrics_.scheduler_dispatched;
    }

    if (config_.mode == Mode::Off) {
        auto existing = in_flight_.find(request_id);
        if (existing != in_flight_.end()) {
            if (existing->second.scheduler_active && scheduler_) {
                scheduler_->cancel(existing->second.scheduler_id,
                                   "RED:duplicate-request-id", now_ns, now_ms);
            }
            in_flight_.erase(existing);
        }
        in_flight_.emplace(request_id, std::move(in_flight));
        metrics_.in_flight = in_flight_.size();
        metrics_.in_flight_peak =
            std::max<uint64_t>(metrics_.in_flight_peak, metrics_.in_flight);
        ++metrics_.request_allow;
        return make_decision_locked(request_id, "request", DecisionKind::Allow,
                                    "OK:scheduler-only", "SKIPPED", "", 0u,
                                    scheduler_status, scheduler_id);
    }

    // Enforce requires both evidence and independent-verifier material. The
    // request pre-gate admits the input envelope; the response post-gate is the
    // one that must produce a verified grounded answer.
    if (config_.mode == Mode::Enforce && !effective.complete()) {
        if (in_flight.scheduler_active && scheduler_) {
            scheduler_->cancel(in_flight.scheduler_id,
                               "NODATA:enforce-input-required", now_ns,
                               now_ms);
        }
        ++metrics_.request_nodata;
        const std::string why =
            !effective.has_evidence()
                ? std::string("NODATA:enforce:no-evidence")
                : (!effective.has_verifier()
                       ? std::string("NODATA:enforce:no-verifier")
                       : std::string("NODATA:enforce:incomplete-input"));
        return make_decision_locked(request_id, "request",
                                    DecisionKind::NoData, why,
                                    "NODATA:evidence", "", 0u,
                                    scheduler_status, scheduler_id);
    }

    server_reasoning::Request request;
    request.request_id = request_id;
    request.session_id = "server";
    request.task_id = "server-request";
    request.question = prompt_text;
    request.route = config_.route;
    request.seed = 0;
    request.evidence = effective.evidence;
    request.verification = effective.verification;

    // The request pre-gate never blocks on the reason stage's "no answer yet"
    // NODATA: no answer exists. Firewall/verifier/config RED or NODATA still
    // blocks, and a missing evidence/verifier envelope was already rejected
    // above in enforce mode.
    Decision decision = run_adapter_locked(
        request_id, "request", request, false,
        config_.mode == Mode::Enforce && effective.complete());
    // Keep the scheduler fields on the adapter receipt.
    if (config_.scheduler_enabled) {
        decision.scheduler_status = scheduler_status;
        decision.scheduler_id = scheduler_id;
    }
    if (!decision.allowed()) {
        // A blocked request must not leak its admission.
        if (in_flight.scheduler_active && scheduler_) {
            scheduler_->cancel(in_flight.scheduler_id,
                               "NODATA:request-gate-rejected", now_ns, now_ms);
        }
        switch (decision.kind) {
            case DecisionKind::Allow:  break;
            case DecisionKind::NoData: ++metrics_.request_nodata; break;
            case DecisionKind::Red:    ++metrics_.request_red; break;
        }
        return decision;
    }
    in_flight.last_adapter_receipt = decision.adapter_receipt_sha256;
    auto existing = in_flight_.find(request_id);
    if (existing != in_flight_.end()) {
        // Duplicate live id: never leak the previous admission.
        if (existing->second.scheduler_active && scheduler_) {
            scheduler_->cancel(existing->second.scheduler_id,
                               "RED:duplicate-request-id", now_ns, now_ms);
        }
        in_flight_.erase(existing);
    }
    in_flight_.emplace(request_id, std::move(in_flight));
    metrics_.in_flight = in_flight_.size();
    metrics_.in_flight_peak =
        std::max<uint64_t>(metrics_.in_flight_peak, metrics_.in_flight);

    switch (decision.kind) {
        case DecisionKind::Allow:  ++metrics_.request_allow; break;
        case DecisionKind::NoData: ++metrics_.request_nodata; break;
        case DecisionKind::Red:    ++metrics_.request_red; break;
    }
    return decision;
}

Decision Runtime::on_response(uint64_t /*now_ns*/, uint64_t /*now_ms*/,
                              const std::string & request_id,
                              const std::string & model_text,
                              const EvidenceInput & input) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++metrics_.responses;
    if (config_.valid && config_.mode == Mode::Off) {
        ++metrics_.response_allow;
        return Decision{};
    }
    if (!config_.valid) {
        ++metrics_.config_rejected;
        ++metrics_.response_nodata;
        return make_decision_locked(request_id, "response",
                                    DecisionKind::NoData, config_.error,
                                    "NODATA:config", "", 0u, "NODATA:config",
                                    0u);
    }
    if (!config_.scan_response) {
        ++metrics_.response_allow;
        return make_decision_locked(request_id, "response",
                                    DecisionKind::Allow,
                                    "OK:response-scan-disabled", "SKIPPED",
                                    "", 0u, "SKIPPED", 0u);
    }
    if (model_text.size() > config_.max_response_bytes) {
        ++metrics_.response_nodata;
        return make_decision_locked(request_id, "response",
                                    DecisionKind::NoData,
                                    "NODATA:response-over-gate-budget",
                                    "SKIPPED", "", 0u, "SKIPPED", 0u);
    }

    const auto tracked = in_flight_.find(request_id);
    EvidenceInput effective = input;
    if (tracked != in_flight_.end()) {
        if (effective.evidence.empty()) {
            effective.evidence = tracked->second.input.evidence;
        }
        if (!effective.has_verifier()) {
            effective.verification = tracked->second.input.verification;
        }
    }

    // Deterministic support ordering: the native deduction bridge consults the
    // first matching evidence link, so the best lexical supporter goes first.
    if (!effective.evidence.empty()) {
        std::set<std::string> claim_tokens;
        for (std::string & token : word_tokens(model_text)) {
            claim_tokens.insert(std::move(token));
        }
        std::stable_sort(
            effective.evidence.begin(), effective.evidence.end(),
            [&claim_tokens](const server_reasoning::EvidenceItem & a,
                            const server_reasoning::EvidenceItem & b) {
                auto support = [&claim_tokens](
                                   const server_reasoning::EvidenceItem & it) {
                    std::set<std::string> doc;
                    for (std::string & token : word_tokens(it.text)) {
                        doc.insert(std::move(token));
                    }
                    uint32_t score = 0u;
                    for (const std::string & token : claim_tokens) {
                        if (doc.count(token) != 0u) ++score;
                    }
                    return score;
                };
                const uint32_t sa = support(a);
                const uint32_t sb = support(b);
                if (sa != sb) return sa > sb;
                return a.id < b.id;
            });
    }

    server_reasoning::Request request;
    request.request_id = request_id;
    request.session_id = "server";
    request.task_id = "server-response";
    request.question = "server-response";
    request.model_text = model_text;
    request.route = config_.route;
    if (!effective.evidence.empty()) {
        request.evidence = effective.evidence;
        // Treat the final answer as the claim to ground and verify against the
        // retrieved/caller evidence. Only set when evidence exists so the
        // no-evidence path stays byte-identical to the pre-evidence wiring.
        request.native.goal_claim = model_text;
        for (const server_reasoning::EvidenceItem & item :
             effective.evidence) {
            request.native.evidence_links.push_back({model_text, item.id});
        }
    }
    request.verification = effective.verification;
    if (tracked != in_flight_.end() && tracked->second.canceled) {
        request.canceled = true;
    }

    Decision decision = run_adapter_locked(
        request_id, "response", request, config_.mode == Mode::Enforce);
    switch (decision.kind) {
        case DecisionKind::Allow:  ++metrics_.response_allow; break;
        case DecisionKind::NoData: ++metrics_.response_nodata; break;
        case DecisionKind::Red:    ++metrics_.response_red; break;
    }
    auto it = in_flight_.find(request_id);
    if (it != in_flight_.end()) {
        it->second.last_adapter_receipt = decision.adapter_receipt_sha256;
    }
    return decision;
}

Decision Runtime::on_stream_delta(uint64_t /*now_ns*/, uint64_t /*now_ms*/,
                                  const std::string & request_id,
                                  std::string_view delta) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++metrics_.stream_deltas;
    if (config_.valid && config_.mode == Mode::Off) {
        return Decision{};
    }
    if (!config_.valid) {
        ++metrics_.stream_red;
        return make_decision_locked(request_id, "stream",
                                    DecisionKind::NoData, config_.error,
                                    "NODATA:config", "", 0u, "NODATA:config",
                                    0u);
    }
    if (!config_.scan_response) {
        return make_decision_locked(request_id, "stream", DecisionKind::Allow,
                                    "OK:response-scan-disabled", "SKIPPED",
                                    "", 0u, "SKIPPED", 0u);
    }

    auto it = in_flight_.find(request_id);
    if (it == in_flight_.end()) {
        // Without request state a rolling window cannot be maintained; the
        // delta itself is still scanned as a standalone bounded input.
        InFlight fresh;
        it = in_flight_.emplace(request_id, std::move(fresh)).first;
    }
    std::string & window = it->second.stream_window;
    window.append(delta);
    if (window.size() > kStreamWindowBytes) {
        window.erase(0, window.size() - kStreamWindowBytes);
    }

    prompt_firewall::ScanConfig scan_cfg;
    scan_cfg.max_input_bytes = kStreamWindowBytes;
    const prompt_firewall::ScanReport report = prompt_firewall::scan_input(
        window, prompt_firewall::Channel::Assistant, scan_cfg);

    DecisionKind kind = DecisionKind::Allow;
    std::string reason = "OK:stream-window";
    if (!report.red.empty() || report.action == prompt_firewall::Action::Reject ||
        report.action == prompt_firewall::Action::Quarantine) {
        kind = DecisionKind::Red;
        reason = report.red.empty() ? "RED:model-output-rejected"
                                    : report.red.front();
        ++metrics_.stream_red;
        window.clear();
    }
    return make_decision_locked(request_id, "stream", kind, reason,
                                report.status, report.receipt_sha256, 0u,
                                "SKIPPED", 0u);
}

void Runtime::on_complete(uint64_t now_ns, uint64_t now_ms,
                          const std::string & request_id, bool success) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.mode == Mode::Off && !config_.scheduler_enabled) return;
    clamp_now_locked(now_ns, now_ms);
    auto it = in_flight_.find(request_id);
    if (it == in_flight_.end()) return;
    if (it->second.scheduler_active && scheduler_) {
        const server_sched::Status status = scheduler_->complete(
            it->second.scheduler_id,
            success ? inference::Code::Ok : inference::Code::NoDataCancelled,
            now_ns, now_ms);
        if (status.ok()) {
            if (success) {
                ++metrics_.scheduler_completions;
            } else {
                ++metrics_.scheduler_cancellations;
            }
        }
    }
    in_flight_.erase(it);
    metrics_.in_flight = in_flight_.size();
}

void Runtime::on_cancel(uint64_t now_ns, uint64_t now_ms,
                        const std::string & request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.mode == Mode::Off && !config_.scheduler_enabled) return;
    clamp_now_locked(now_ns, now_ms);
    auto it = in_flight_.find(request_id);
    if (it == in_flight_.end()) return;
    if (it->second.scheduler_active && scheduler_) {
        const server_sched::Status status = scheduler_->cancel(
            it->second.scheduler_id, "NODATA:canceled", now_ns, now_ms);
        if (status.ok()) ++metrics_.scheduler_cancellations;
    }
    in_flight_.erase(it);
    metrics_.in_flight = in_flight_.size();
}

void Runtime::bind_task(int32_t task_id, const std::string & request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (task_id < 0 || request_id.empty()) return;
    if (task_to_request_.count(task_id) != 0u) return;
    task_to_request_.emplace(task_id, request_id);
    task_order_.push_back(task_id);
    constexpr size_t kMaxTaskBindings = 8192u;
    while (task_order_.size() > kMaxTaskBindings) {
        task_to_request_.erase(task_order_.front());
        task_order_.erase(task_order_.begin());
    }
}

void Runtime::on_task_cancel(uint64_t now_ns, uint64_t now_ms,
                             int32_t task_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.mode == Mode::Off && !config_.scheduler_enabled) return;
    clamp_now_locked(now_ns, now_ms);
    ++metrics_.task_cancels;
    const auto bound = task_to_request_.find(task_id);
    if (bound == task_to_request_.end()) {
        ++metrics_.task_cancel_unmapped;
        return;
    }
    ++metrics_.task_cancel_mapped;
    const std::string request_id = bound->second;
    task_to_request_.erase(bound);

    auto it = in_flight_.find(request_id);
    if (it == in_flight_.end()) return;
    it->second.canceled = true;
    if (it->second.scheduler_active && scheduler_) {
        const server_sched::Status status = scheduler_->cancel(
            it->second.scheduler_id, "NODATA:task-canceled", now_ns, now_ms);
        if (status.ok()) ++metrics_.scheduler_cancellations;
    }
    in_flight_.erase(it);
    metrics_.in_flight = in_flight_.size();
}

bool Runtime::admit_slot_launch(uint64_t now_ns, uint64_t now_ms,
                                int32_t task_id, int32_t slot_id,
                                std::string & why) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.mode == Mode::Off && !config_.scheduler_enabled) return true;
    clamp_now_locked(now_ns, now_ms);
    if (!config_.valid) {
        why = config_.error;
        ++metrics_.slot_admission_denials;
        return false;
    }
    const auto bound = task_to_request_.find(task_id);
    if (bound == task_to_request_.end()) {
        ++metrics_.slot_unmapped;
        return true; // not a tracked HTTP task (CLI / internal)
    }
    const auto tracked = in_flight_.find(bound->second);
    if (tracked == in_flight_.end()) {
        ++metrics_.slot_unmapped;
        return true; // already terminal
    }
    if (config_.scheduler_enabled && scheduler_) {
        if (!ensure_scheduler_locked(now_ns, now_ms)) {
            why = "NODATA:slot-dispatch-gate";
            ++metrics_.slot_admission_denials;
            return false;
        }
        if (config_.thermal_enforced && scheduler_->has_thermal_decision() &&
            !scheduler_->last_thermal_decision().admitted) {
            why = scheduler_->last_thermal_decision().reason.empty()
                      ? std::string("NODATA:thermal-gate")
                      : scheduler_->last_thermal_decision().reason;
            ++metrics_.thermal_denials;
            ++metrics_.slot_admission_denials;
            return false;
        }
    }
    tracked->second.slot_id = slot_id;
    return true;
}

void Runtime::on_task_launch(int32_t task_id, int32_t slot_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.mode == Mode::Off && !config_.scheduler_enabled) return;
    const auto bound = task_to_request_.find(task_id);
    if (bound == task_to_request_.end()) {
        ++metrics_.slot_unmapped;
        return;
    }
    const auto tracked = in_flight_.find(bound->second);
    if (tracked == in_flight_.end()) {
        ++metrics_.slot_unmapped;
        return;
    }
    tracked->second.slot_id = slot_id;
    ++metrics_.slot_launches;
}

void Runtime::shutdown(uint64_t now_ns, uint64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.mode == Mode::Off && !config_.scheduler_enabled) return;
    if (!scheduler_) return;

    for (auto & entry : in_flight_) {
        if (entry.second.scheduler_active) {
            scheduler_->cancel(entry.second.scheduler_id, "NODATA:shutdown",
                               now_ns, now_ms);
        }
    }
    in_flight_.clear();
    task_to_request_.clear();
    task_order_.clear();

    (void) scheduler_->drain(now_ns, now_ms);
    (void) scheduler_->request_shutdown(now_ms);
    (void) scheduler_->finish_shutdown(now_ms);
}

Metrics Runtime::metrics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Metrics out = metrics_;
    out.in_flight = in_flight_.size();
    return out;
}

std::string Runtime::render_metrics(std::string_view prefix) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string p(prefix);
    std::string out;
    auto metric = [&out, &p](const char * name, const char * help,
                             const char * type, uint64_t value) {
        out += "# HELP " + p + name + " " + help + "\n";
        out += "# TYPE " + p + name + " " + type + "\n";
        out += p + name + " " + u64s(value) + "\n";
    };

    for (const Mode mode : {Mode::Off, Mode::Audit, Mode::Enforce}) {
        out += p + "mode{mode=\"" + mode_name(mode) + "\"} " +
               u64s(config_.mode == mode ? 1u : 0u) + "\n";
    }
    metric("enabled", "1 if the server reasoning/scheduler wiring is opted in",
           "gauge", (config_.mode != Mode::Off || config_.scheduler_enabled) ? 1u : 0u);
    metric("config_valid", "1 if the opt-in configuration validated", "gauge",
           config_.valid ? 1u : 0u);
    metric("scheduler_enabled", "1 if the lifecycle/scheduler gate is opted in",
           "gauge", config_.scheduler_enabled ? 1u : 0u);
    metric("started", "1 after the runtime observed a loaded model", "gauge",
           started_ ? 1u : 0u);

    metric("requests_total", "Request gates evaluated", "counter",
           metrics_.requests);
    metric("request_allow_total", "Request gates allowed", "counter",
           metrics_.request_allow);
    metric("request_nodata_total", "Request gates with typed NODATA", "counter",
           metrics_.request_nodata);
    metric("request_red_total", "Request gates with typed RED", "counter",
           metrics_.request_red);
    metric("responses_total", "Response gates evaluated", "counter",
           metrics_.responses);
    metric("response_allow_total", "Response gates allowed", "counter",
           metrics_.response_allow);
    metric("response_nodata_total", "Response gates with typed NODATA",
           "counter", metrics_.response_nodata);
    metric("response_red_total", "Response gates with typed RED", "counter",
           metrics_.response_red);
    metric("stream_deltas_total", "Streaming deltas scanned", "counter",
           metrics_.stream_deltas);
    metric("stream_red_total", "Streaming deltas rejected", "counter",
           metrics_.stream_red);
    metric("adapter_runs_total", "Reasoning adapter invocations", "counter",
           metrics_.adapter_runs);
    metric("adapter_ok_total", "Reasoning adapter OK outcomes", "counter",
           metrics_.adapter_ok);
    metric("adapter_nodata_total", "Reasoning adapter NODATA outcomes",
           "counter", metrics_.adapter_nodata);
    metric("adapter_red_total", "Reasoning adapter RED outcomes", "counter",
           metrics_.adapter_red);
    metric("adapter_cost_units_total", "Accumulated adapter cost units",
           "counter", metrics_.adapter_cost_units);
    metric("scheduler_submits_total", "Scheduler admission submissions",
           "counter", metrics_.scheduler_submits);
    metric("scheduler_accepted_total", "Scheduler admissions accepted",
           "counter", metrics_.scheduler_accepted);
    metric("scheduler_rejected_total", "Scheduler admissions rejected",
           "counter", metrics_.scheduler_rejected);
    metric("scheduler_dispatched_total", "Scheduler ticks with admission",
           "counter", metrics_.scheduler_dispatched);
    metric("scheduler_completions_total",
           "Completed requests accounted to lifecycle", "counter",
           metrics_.scheduler_completions);
    metric("scheduler_cancellations_total",
           "Cancelled requests accounted to lifecycle", "counter",
           metrics_.scheduler_cancellations);
    metric("config_rejected_total", "Fail-closed config rejections", "counter",
           metrics_.config_rejected);
    metric("in_flight", "Requests currently tracked", "gauge",
           in_flight_.size());
    metric("in_flight_peak", "Peak tracked requests", "gauge",
           metrics_.in_flight_peak);
    metric("receipts_total", "Sealed wiring receipts emitted", "counter",
           metrics_.receipts);
    metric("receipts_truncated_total", "Receipts dropped from bounded history",
           "counter", metrics_.receipts_truncated);
    metric("tamper_detected_total", "Receipt tamper detections", "counter",
           metrics_.tamper_detected);

    if (config_.mode != Mode::Off) {
        out += reasoning_.render_metrics(p + "adapter_");
    }
    if (scheduler_) {
        const server_sched::Metrics & sm = scheduler_->metrics();
        metric("sched_queue_submissions_total", "Mirrored queue submissions",
               "counter", sm.submissions);
        metric("sched_queue_accepted_total", "Mirrored queue admissions",
               "counter", sm.submits_accepted);
        metric("sched_queue_rejects_total", "Mirrored queue rejections",
               "counter", sm.rejects_queue + sm.rejects_backpressure +
                             sm.rejects_other);
        metric("sched_queue_completions_total", "Mirrored queue completions",
               "counter", sm.completions);
        metric("sched_queue_cancellations_total", "Mirrored queue cancellations",
               "counter", sm.cancellations);
        metric("sched_queue_thermal_denials_total",
               "Mirrored thermal denials", "counter", sm.thermal_denials);
        metric("sched_queue_lifecycle_blocks_total",
               "Mirrored lifecycle blocks", "counter", sm.lifecycle_blocks);
    }
    if (active()) {
        metric("evidence_items_total", "Evidence items consumed by the gate",
               "counter", metrics_.evidence_items);
        metric("evidence_retrieved_total",
               "Evidence items retrieved from the configured corpus",
               "counter", metrics_.evidence_retrieved);
        metric("verifier_inputs_total",
               "Requests carrying independent-verifier material", "counter",
               metrics_.verifier_inputs);
        metric("task_cancels_total", "Per-task CANCEL events observed",
               "counter", metrics_.task_cancels);
        metric("task_cancel_mapped_total",
               "Per-task CANCELs mapped to a runtime request id", "counter",
               metrics_.task_cancel_mapped);
        metric("task_cancel_unmapped_total",
               "Per-task CANCELs with no runtime binding", "counter",
               metrics_.task_cancel_unmapped);
        metric("slot_launches_total",
               "Tasks launched into a server slot while tracked", "counter",
               metrics_.slot_launches);
        metric("slot_unmapped_total",
               "Slot launches with no tracked runtime request", "counter",
               metrics_.slot_unmapped);
        metric("slot_admission_denials_total",
               "Slot launches denied by the dispatch-time gate", "counter",
               metrics_.slot_admission_denials);
        metric("thermal_readings_total", "Successful hwmon telemetry reads",
               "counter", metrics_.thermal_readings);
        metric("thermal_nodata_total",
               "Ticks with no readable thermal sensor", "counter",
               metrics_.thermal_nodata);
        metric("thermal_denials_total", "Admissions denied by thermal state",
               "counter", metrics_.thermal_denials);
        metric("thermal_temp_millicelsius",
               "Hottest readable hwmon temperature (gauge, millidegrees)",
               "gauge", metrics_.thermal_temp_millicelsius);
        metric("thermal_power_milliwatts",
               "Last readable hwmon power draw (gauge, milliwatts)", "gauge",
               metrics_.thermal_power_milliwatts);
        metric("thermal_gate_enabled", "1 if the thermal gate is enforced",
               "gauge", config_.thermal_enforced ? 1u : 0u);
        metric("thermal_gpu_available", "1 if an amdgpu temperature is readable",
               "gauge", thermal_.gpu_available ? 1u : 0u);
        metric("thermal_cpu_available",
               "1 if a CPU temperature is readable", "gauge",
               thermal_.cpu_available ? 1u : 0u);
        metric("evidence_corpus_documents",
               "Documents loaded from the configured evidence corpus",
               "gauge", static_cast<uint64_t>(corpus_.size()));
    }
    return out;
}

std::string Runtime::last_receipt_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_receipt_json_;
}

std::string Runtime::verify_receipts() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string marker = ",\"receipt_sha256\":\"";
    for (const std::string & receipt : receipt_history_) {
        const size_t pos = receipt.rfind(marker);
        if (pos == std::string::npos || receipt.size() < pos + marker.size() + 66u) {
            return "RED:tamper-receipt";
        }
        std::string payload = receipt.substr(0, pos) + "}";
        const std::string digest =
            receipt.substr(pos + marker.size(), 64u);
        if (server_reasoning::sha256_hex(payload) != digest) {
            return "RED:tamper-receipt";
        }
    }
    return "OK";
}

} // namespace server_wiring
} // namespace cyber_llama
