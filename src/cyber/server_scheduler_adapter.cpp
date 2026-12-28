// Clean-room deterministic server request-queue / lifecycle / scheduler
// adapter prototype (R295, cyber-llama).
//
// Purely CLASSICAL CPU code (C++17 standard library plus completed cyber-llama
// prototype sources). No quantum algorithm, quantum speedup, accelerator or
// live-model quality claim is made.
//
// SYNTHETIC tests only: the accompanying test builds hand-made requests,
// thermal readings and scheduler envelopes. A green unit test is not a
// production call path and this file is not wired into the live server.

#include "cyber_llama/server_scheduler_adapter.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace server_sched {

namespace {

// ---- small canonicalization helpers ---------------------------------------

std::string sanitize_detail(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 0x20u || u == 0x7fu) {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
        if (out.size() >= kHardMaxDetailLen) {
            break;
        }
    }
    if (out.empty()) {
        out = "unspecified";
    }
    return out;
}

uint64_t double_bits(double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void append_num(std::string & out, uint64_t value) {
    out += std::to_string(value);
    out.push_back(';');
}

void append_str(std::string & out, const std::string & value) {
    out += std::to_string(value.size());
    out.push_back(':');
    out += value;
    out.push_back(';');
}

std::string scheduler_config_digest(const sched::SchedulerConfig & cfg) {
    std::string out;
    append_num(out, cfg.max_parallel_sessions);
    append_num(out, cfg.chunk_prefill_tokens);
    append_num(out, cfg.vram_headroom_bytes);
    append_num(out, double_bits(cfg.vram_usable_fraction));
    append_num(out, cfg.quiet_start_hour);
    append_num(out, cfg.quiet_end_hour);
    append_num(out, cfg.force_allow_quiet_hours ? 1u : 0u);
    append_num(out, cfg.kv_bytes_per_token);
    return out;
}

thermal_governor::GovernorConfig normalized_thermal_config(const Config & cfg) {
    thermal_governor::GovernorConfig out = cfg.thermal;
    out.quiet_start_hour = cfg.scheduler.quiet_start_hour;
    out.quiet_end_hour = cfg.scheduler.quiet_end_hour;
    if (cfg.allow_quiet_hours) {
        out.allow_quiet_hours = true;
        if (out.quiet_override_tag.empty()) {
            out.quiet_override_tag = "server-scheduler-adapter";
        }
    }
    return out;
}

Config normalized_config(Config cfg) {
    switch (cfg.control) {
        case ControlMode::Guarded:
            break;
        case ControlMode::ControlFcfs:
        case ControlMode::ControlUnmanaged:
            cfg.queue.policy = request_queue::PolicyMode::ControlFcfs;
            break;
        case ControlMode::ControlStaticPriority:
            cfg.queue.policy = request_queue::PolicyMode::ControlStaticPriority;
            break;
    }
    return cfg;
}

uint32_t class_index(request_queue::PriorityClass priority) {
    const uint32_t index = static_cast<uint32_t>(priority);
    return index < kPriorityClassCount ? index : kPriorityClassCount - 1u;
}

std::string canonical_receipt_text(const Receipt & receipt) {
    std::string out;
    append_num(out, receipt.receipt_version);
    append_num(out, receipt.seq);
    append_num(out, receipt.now_ns);
    append_num(out, receipt.now_ms);
    append_num(out, static_cast<uint64_t>(receipt.kind));
    append_num(out, receipt.request_id);
    append_str(out, receipt.reason);
    append_str(out, receipt.gate_token);
    append_str(out, receipt.detail_sha256);
    append_num(out, receipt.queue_depth);
    append_num(out, receipt.active_slots);
    append_num(out, receipt.admitted);
    append_num(out, receipt.unsafe);
    append_str(out, receipt.config_sha256);
    append_str(out, receipt.prev_receipt_sha256);
    return out;
}

std::string canonical_plan_text(const TickPlan & plan) {
    std::string out;
    append_num(out, plan.scheduler_admitted ? 1u : 0u);
    append_num(out, plan.dispatched ? 1u : 0u);
    append_num(out, plan.unsafe ? 1u : 0u);
    append_str(out, plan.refusal_reason);
    append_num(out, plan.effective_parallel_cap);
    append_num(out, plan.effective_slots);
    append_num(out, plan.queued);
    append_num(out, plan.active);
    append_num(out, plan.sleep_blocked ? 1u : 0u);
    append_num(out, plan.thermal_blocked ? 1u : 0u);
    append_num(out, plan.lifecycle_blocked ? 1u : 0u);
    for (const PlanEntry & entry : plan.prefill) {
        append_num(out, entry.id);
        append_num(out, entry.tokens);
    }
    append_num(out, plan.prefill.size());
    for (uint64_t id : plan.decode_ids) {
        append_num(out, id);
    }
    append_num(out, plan.decode_ids.size());
    for (uint64_t id : plan.completed_ids) {
        append_num(out, id);
    }
    append_num(out, plan.completed_ids.size());
    return out;
}

std::string request_detail(const request_queue::Request & request) {
    std::string out;
    append_num(out, request.id);
    append_num(out, request.arrival_ns);
    append_num(out, static_cast<uint64_t>(request.priority));
    append_num(out, request.prompt_tokens);
    append_num(out, request.output_tokens);
    append_num(out, request.context_tokens);
    append_num(out, request.memory_bytes);
    append_num(out, request.deadline_ns);
    append_num(out, request.cancel_at_ns);
    append_num(out, request.prefix_key);
    append_num(out, request.shared_prefix_tokens);
    return out;
}

thermal_governor::GovernorDecision synthetic_thermal_nodata() {
    thermal_governor::GovernorDecision decision;
    decision.status = thermal_governor::GovernorStatus::NoDataSensorsUnreadable;
    decision.state = thermal_governor::GovernorState::Normal;
    decision.action = thermal_governor::AdmissionAction::DenyNoData;
    decision.admitted = false;
    decision.telemetry_used = false;
    decision.reason = "NODATA:thermal-unprobed";
    return decision;
}

} // namespace

// -----------------------------------------------------------------------------
// Labels
// -----------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim() noexcept {
    return "deterministic classical CPU composition prototype: request queue, "
           "lifecycle, thermal gate and Vulkan plan seams; no quantum speedup "
           "and no production wiring claimed";
}

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

Kind code_kind(Code code) noexcept {
    const int32_t value = static_cast<int32_t>(code);
    if (value == 0) {
        return Kind::Ok;
    }
    if (value > 0 && value < 100) {
        return Kind::NoData;
    }
    return Kind::Red;
}

const char * code_reason(Code code) noexcept {
    switch (code) {
        case Code::Ok:                  return "OK";
        case Code::NoDataSleepGate:     return "NODATA:sleep-gate";
        case Code::NoDataThermalGate:   return "NODATA:thermal-gate";
        case Code::NoDataLifecycle:     return "NODATA:lifecycle";
        case Code::NoDataNotReady:      return "NODATA:not-ready";
        case Code::NoDataDraining:      return "NODATA:draining";
        case Code::NoDataStopped:       return "NODATA:stopped";
        case Code::NoDataQueue:         return "NODATA:request-queue";
        case Code::NoDataScheduler:     return "NODATA:scheduler";
        case Code::NoDataInference:     return "NODATA:inference";
        case Code::NoDataInvalidConfig: return "NODATA:invalid-config";
        case Code::RedInvalidConfig:    return "RED:invalid-config";
        case Code::RedInvalidRequest:   return "RED:invalid-request";
        case Code::RedQueueFull:        return "RED:queue-full";
        case Code::RedBackpressure:     return "RED:backpressure-hard";
        case Code::RedOverBudget:       return "RED:over-budget";
        case Code::RedDeadline:         return "RED:deadline-expired";
        case Code::RedCancelled:        return "RED:cancelled";
        case Code::RedDuplicate:        return "RED:duplicate-request";
        case Code::RedUnknownRequest:   return "RED:unknown-request";
        case Code::RedTimestamp:        return "RED:timestamp";
        case Code::RedTamper:           return "RED:tamper";
        case Code::RedInference:        return "RED:inference";
        case Code::RedThermalGate:      return "RED:thermal-gate";
        case Code::RedLifecycleGate:    return "RED:lifecycle-gate";
    }
    return "RED:unknown-code";
}

// -----------------------------------------------------------------------------
// Controls
// -----------------------------------------------------------------------------

const char * control_mode_name(ControlMode mode) noexcept {
    switch (mode) {
        case ControlMode::Guarded:               return "guarded";
        case ControlMode::ControlFcfs:            return "control-fcfs";
        case ControlMode::ControlStaticPriority: return "control-static-priority";
        case ControlMode::ControlUnmanaged:      return "control-unmanaged";
    }
    return "control-unknown";
}

bool control_is_matched(ControlMode mode) noexcept {
    return mode == ControlMode::ControlFcfs ||
           mode == ControlMode::ControlStaticPriority ||
           mode == ControlMode::ControlUnmanaged;
}

bool control_is_unmanaged(ControlMode mode) noexcept {
    return mode == ControlMode::ControlUnmanaged;
}

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

const char * config_error(const Config & cfg) noexcept {
    if (!request_queue::config_valid(cfg.queue)) {
        return "NODATA:invalid-config:request-queue";
    }
    if (!lifecycle::config_valid(cfg.lifecycle)) {
        return "NODATA:invalid-config:lifecycle";
    }
    if (cfg.scheduler.quiet_start_hour > 23u ||
        cfg.scheduler.quiet_end_hour > 23u) {
        return "NODATA:invalid-config:quiet-hours";
    }
    if (cfg.local_hour > 23u) {
        return "NODATA:invalid-config:local-hour";
    }
    if (!(cfg.scheduler.vram_usable_fraction > 0.0) ||
        cfg.scheduler.vram_usable_fraction > 1.0) {
        return "NODATA:invalid-config:vram-usable-fraction";
    }
    if (cfg.scheduler.max_parallel_sessions < 1u ||
        cfg.scheduler.max_parallel_sessions > 8u) {
        return "NODATA:invalid-config:max-parallel-sessions";
    }
    if (cfg.scheduler.chunk_prefill_tokens < 1u) {
        return "NODATA:invalid-config:chunk-prefill-tokens";
    }
    if (cfg.scheduler.kv_bytes_per_token == 0u) {
        return "NODATA:invalid-config:kv-bytes-per-token";
    }
    if (cfg.active_ctx_len == 0u) {
        return "NODATA:invalid-config:active-ctx-len";
    }
    if (cfg.max_prefill_per_tick > 1u) {
        return "NODATA:invalid-config:max-prefill-per-tick";
    }
    if (cfg.max_decode_per_tick < 1u) {
        return "NODATA:invalid-config:max-decode-per-tick";
    }
    if (cfg.max_history < 1u || cfg.max_history > kHardMaxHistory) {
        return "NODATA:invalid-config:max-history";
    }
    if (!thermal_governor::config_valid(normalized_thermal_config(cfg))) {
        return "NODATA:invalid-config:thermal";
    }
    return "OK";
}

bool config_valid(const Config & cfg) noexcept {
    return std::strcmp(config_error(cfg), "OK") == 0;
}

std::string config_sha256(const Config & cfg) {
    std::string canonical;
    append_str(canonical, request_queue::config_sha256(cfg.queue));
    append_str(canonical, lifecycle::config_sha256(cfg.lifecycle));
    append_str(canonical,
               thermal_governor::config_sha256(normalized_thermal_config(cfg)));
    append_str(canonical, scheduler_config_digest(cfg.scheduler));
    append_num(canonical, static_cast<uint64_t>(cfg.control));
    append_num(canonical, cfg.model_weights_bytes);
    append_num(canonical, cfg.vram_free_bytes);
    append_num(canonical, cfg.active_ctx_len);
    append_num(canonical, cfg.local_hour);
    append_num(canonical, cfg.allow_quiet_hours ? 1u : 0u);
    append_num(canonical, cfg.enforce_sleep_gate ? 1u : 0u);
    append_num(canonical, cfg.enforce_thermal_gate ? 1u : 0u);
    append_num(canonical, cfg.enforce_lifecycle_gate ? 1u : 0u);
    append_num(canonical, cfg.reject_on_hard_backpressure ? 1u : 0u);
    append_num(canonical, cfg.max_prefill_per_tick);
    append_num(canonical, cfg.max_decode_per_tick);
    append_num(canonical, cfg.max_history);
    return request_queue::sha256_hex(canonical);
}

// -----------------------------------------------------------------------------
// Events and receipts
// -----------------------------------------------------------------------------

const char * event_kind_name(EventKind kind) noexcept {
    switch (kind) {
        case EventKind::Submit:         return "submit";
        case EventKind::SubmitRejected: return "submit-rejected";
        case EventKind::Tick:           return "tick";
        case EventKind::Dispatch:       return "dispatch";
        case EventKind::Complete:       return "complete";
        case EventKind::Cancel:         return "cancel";
        case EventKind::Expire:         return "expire";
        case EventKind::Drain:          return "drain";
        case EventKind::Shutdown:       return "shutdown";
        case EventKind::TamperGuard:    return "tamper-guard";
    }
    return "event-unknown";
}

std::string compute_receipt_sha256(const Receipt & receipt) {
    return request_queue::sha256_hex(canonical_receipt_text(receipt));
}

bool verify_receipt_sha256(const Receipt & receipt) {
    return !receipt.receipt_sha256.empty() &&
           receipt.receipt_sha256 == compute_receipt_sha256(receipt);
}

bool verify_receipt_chain(const std::vector<Receipt> & receipts,
                          std::string * error) {
    std::string previous = kGenesisReceiptSha256;
    uint64_t expected_seq = 1;
    uint64_t last_ns = 0;
    uint64_t last_ms = 0;
    std::string last_config;
    bool first = true;
    for (const Receipt & receipt : receipts) {
        if (!verify_receipt_sha256(receipt)) {
            if (error != nullptr) {
                *error = "receipt-hash";
            }
            return false;
        }
        if (receipt.prev_receipt_sha256 != previous) {
            if (error != nullptr) {
                *error = "receipt-link";
            }
            return false;
        }
        if (receipt.seq != expected_seq) {
            if (error != nullptr) {
                *error = "receipt-seq";
            }
            return false;
        }
        if (!first && (receipt.now_ns < last_ns || receipt.now_ms < last_ms)) {
            if (error != nullptr) {
                *error = "receipt-time";
            }
            return false;
        }
        if (!first && receipt.config_sha256 != last_config) {
            if (error != nullptr) {
                *error = "receipt-config";
            }
            return false;
        }
        previous = receipt.receipt_sha256;
        last_ns = receipt.now_ns;
        last_ms = receipt.now_ms;
        last_config = receipt.config_sha256;
        first = false;
        ++expected_seq;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Adapter construction
// -----------------------------------------------------------------------------

ServerSchedulerAdapter::ServerSchedulerAdapter(Config cfg)
    : cfg_(normalized_config(std::move(cfg))),
      thermal_cfg_(normalized_thermal_config(cfg_)),
      queue_(cfg_.queue),
      lifecycle_(cfg_.lifecycle),
      thermal_(thermal_cfg_),
      resource_sched_(cfg_.scheduler) {
    config_error_ = server_sched::config_error(cfg_);
    config_valid_ = std::strcmp(config_error_, "OK") == 0;
    config_sha256_ = server_sched::config_sha256(cfg_);
}

// -----------------------------------------------------------------------------
// Guards and small helpers
// -----------------------------------------------------------------------------

Status ServerSchedulerAdapter::common_check(uint64_t now_ns, uint64_t now_ms) {
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{Kind::Red, Code::RedTamper,
                      "RED:tamper:" + sanitize_detail(tamper_reason_)};
    }
    if (queue_.tampered() || lifecycle_.tampered()) {
        tampered_ = true;
        tamper_reason_ = "subcontroller-integrity";
        ++metrics_.tamper_detections;
        return Status{Kind::Red, Code::RedTamper,
                      "RED:tamper:subcontroller-integrity"};
    }
    if (now_ns > kHardMaxTimeNs || now_ms > kHardMaxTimeMs) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-range"};
    }
    if (has_now_ns_ && now_ns < last_now_ns_) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-regression"};
    }
    if (has_now_ms_ && now_ms < last_now_ms_) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-regression"};
    }
    has_now_ns_ = true;
    has_now_ms_ = true;
    last_now_ns_ = now_ns;
    last_now_ms_ = now_ms;
    return Status{};
}

Status ServerSchedulerAdapter::invalid_config_status() const {
    const std::string reason =
        (config_error_ != nullptr && std::strcmp(config_error_, "OK") != 0)
            ? std::string(config_error_)
            : std::string("NODATA:invalid-config");
    return Status{Kind::NoData, Code::NoDataInvalidConfig, reason};
}

ServerSchedulerAdapter::GateState ServerSchedulerAdapter::evaluate_gates(
        bool for_dispatch,
        const lifecycle::ProbeResult & readiness) const {
    GateState gates;

    if (!cfg_.enforce_sleep_gate) {
        gates.sleep_token = "OK:sleep-gate-disabled";
    } else if (cfg_.allow_quiet_hours) {
        gates.sleep_token = "OK:quiet-override";
    } else if (resource_sched_.is_quiet_hours(cfg_.local_hour)) {
        gates.sleep_ok = false;
        gates.sleep_token = "NODATA:quiet-hours";
    }

    if (!cfg_.enforce_thermal_gate) {
        gates.thermal_token = "OK:thermal-gate-disabled";
    } else if (!has_thermal_) {
        gates.thermal_ok = false;
        gates.thermal_token = "NODATA:thermal-unprobed";
    } else if (last_thermal_.admitted) {
        gates.thermal_token = last_thermal_.reason.empty()
                                  ? std::string("OK:thermal")
                                  : last_thermal_.reason;
    } else if (thermal_governor::governor_status_is_nodata(
                   last_thermal_.status)) {
        gates.thermal_ok = false;
        gates.thermal_token = last_thermal_.reason.empty()
                                  ? std::string(thermal_governor::
                                        governor_status_reason(
                                            last_thermal_.status))
                                  : last_thermal_.reason;
    } else {
        gates.thermal_ok = false;
        gates.thermal_token = "RED:thermal-deny";
    }

    if (!cfg_.enforce_lifecycle_gate) {
        gates.lifecycle_token = "OK:lifecycle-gate-disabled";
    } else {
        const lifecycle::State state = lifecycle_.state();
        if (state == lifecycle::State::Ready) {
            if (readiness.ok) {
                gates.lifecycle_token = "OK:ready";
            } else {
                gates.lifecycle_ok = false;
                gates.lifecycle_token = readiness.reason.empty()
                                            ? std::string("NODATA:not-ready")
                                            : readiness.reason;
            }
        } else if (for_dispatch && (state == lifecycle::State::Draining ||
                                    state == lifecycle::State::Stopping)) {
            gates.lifecycle_token = "OK:draining-existing-only";
        } else if (state == lifecycle::State::Draining) {
            gates.lifecycle_ok = false;
            gates.lifecycle_token = "NODATA:draining";
        } else if (state == lifecycle::State::Stopping) {
            gates.lifecycle_ok = false;
            gates.lifecycle_token = "NODATA:stopping";
        } else if (state == lifecycle::State::Stopped) {
            gates.lifecycle_ok = false;
            gates.lifecycle_token = "RED:stopped";
        } else if (state == lifecycle::State::Failed) {
            gates.lifecycle_ok = false;
            gates.lifecycle_token = "RED:failed";
        } else {
            gates.lifecycle_ok = false;
            gates.lifecycle_token = "NODATA:not-ready";
        }
    }
    return gates;
}

Status ServerSchedulerAdapter::gate_status(const GateState & gates) const {
    if (!gates.sleep_ok) {
        return Status{Kind::NoData, Code::NoDataSleepGate,
                      sanitize_detail(gates.sleep_token)};
    }
    if (!gates.thermal_ok) {
        const bool red = gates.thermal_token.rfind("RED:", 0) == 0;
        return Status{red ? Kind::Red : Kind::NoData,
                      red ? Code::RedThermalGate : Code::NoDataThermalGate,
                      sanitize_detail(gates.thermal_token)};
    }
    if (!gates.lifecycle_ok) {
        const bool red = gates.lifecycle_token.rfind("RED:", 0) == 0;
        Code code = Code::NoDataLifecycle;
        if (red) {
            code = Code::RedLifecycleGate;
        } else if (gates.lifecycle_token.find("draining") != std::string::npos) {
            code = Code::NoDataDraining;
        } else if (gates.lifecycle_token.find("stopping") != std::string::npos) {
            code = Code::NoDataDraining;
        } else {
            code = Code::NoDataNotReady;
        }
        return Status{red ? Kind::Red : Kind::NoData, code,
                      sanitize_detail(gates.lifecycle_token)};
    }
    return Status{};
}

void ServerSchedulerAdapter::count_gate_rejection(const GateState & gates) {
    if (!gates.sleep_ok) {
        ++metrics_.rejects_sleep;
    } else if (!gates.thermal_ok) {
        ++metrics_.rejects_thermal;
    } else if (!gates.lifecycle_ok) {
        ++metrics_.rejects_lifecycle;
    }
}

void ServerSchedulerAdapter::count_queue_rejection(
        request_queue::QueueCode code) {
    switch (code) {
        case request_queue::QueueCode::QueueFull:
            ++metrics_.rejects_queue;
            break;
        case request_queue::QueueCode::BackpressureHard:
            ++metrics_.rejects_backpressure;
            break;
        case request_queue::QueueCode::SlotBudgetExceeded:
        case request_queue::QueueCode::TokenBudgetExceeded:
        case request_queue::QueueCode::ContextBudgetExceeded:
        case request_queue::QueueCode::MemoryBudgetExceeded:
        case request_queue::QueueCode::MemoryUnknown:
            ++metrics_.rejects_queue;
            break;
        default:
            ++metrics_.rejects_other;
            break;
    }
}

void ServerSchedulerAdapter::record_event(EventKind kind, uint64_t request_id,
                                          const std::string & reason,
                                          uint64_t now_ns, uint64_t now_ms) {
    EventRecord record;
    record.event_seq = ++event_seq_;
    record.now_ns = now_ns;
    record.now_ms = now_ms;
    record.kind = kind;
    record.request_id = request_id;
    record.reason = sanitize_detail(reason);
    events_.push_back(std::move(record));
    while (events_.size() > cfg_.max_history) {
        events_.erase(events_.begin());
        ++events_truncated_;
    }
}

void ServerSchedulerAdapter::append_receipt(
        EventKind kind, uint64_t request_id, const std::string & reason,
        const std::string & gate_token, const std::string & detail_sha256,
        uint32_t admitted, uint32_t unsafe, uint64_t now_ns, uint64_t now_ms) {
    Receipt receipt;
    receipt.receipt_version = kAdapterReceiptVersion;
    receipt.seq = receipts_.empty() ? 1u : receipts_.back().seq + 1u;
    receipt.now_ns = now_ns;
    receipt.now_ms = now_ms;
    receipt.kind = kind;
    receipt.request_id = request_id;
    receipt.reason = sanitize_detail(reason);
    receipt.gate_token = sanitize_detail(gate_token);
    receipt.detail_sha256 = detail_sha256.empty() ? "none" : detail_sha256;
    receipt.queue_depth = queue_.queued_count();
    receipt.active_slots = queue_.active_count();
    receipt.admitted = admitted;
    receipt.unsafe = unsafe;
    receipt.config_sha256 = config_sha256_;
    receipt.prev_receipt_sha256 =
        receipts_.empty() ? last_receipt_sha256_
                          : receipts_.back().receipt_sha256;
    receipt.receipt_sha256 = compute_receipt_sha256(receipt);
    last_receipt_sha256_ = receipt.receipt_sha256;
    receipts_.push_back(std::move(receipt));
    trim_history();
}

void ServerSchedulerAdapter::trim_history() {
    while (receipts_.size() > cfg_.max_history) {
        receipts_.erase(receipts_.begin());
        ++history_truncated_;
    }
}

Status ServerSchedulerAdapter::latch_tamper_internal(
        const std::string & reason) {
    if (!tampered_) {
        tampered_ = true;
        tamper_reason_ = sanitize_detail(reason);
        ++metrics_.tamper_detections;
    }
    record_event(EventKind::TamperGuard, 0, "RED:tamper:" + tamper_reason_,
                 last_now_ns_, last_now_ms_);
    return Status{Kind::Red, Code::RedTamper,
                  "RED:tamper:" + tamper_reason_};
}

// -----------------------------------------------------------------------------
// Queue / lifecycle bridging
// -----------------------------------------------------------------------------

void ServerSchedulerAdapter::process_queue_terminals(
        const request_queue::ScheduleResult & result, uint64_t now_ns,
        uint64_t now_ms) {
    auto handle = [&](uint64_t id, bool expired) {
        auto it = tracked_.find(id);
        if (it != tracked_.end()) {
            const uint64_t lifecycle_id = it->second.lifecycle_id;
            if (lifecycle_id != 0u) {
                lifecycle_.cancel_request(lifecycle_id,
                                          expired ? "RED:deadline-expired"
                                                  : "RED:auto-cancelled",
                                          now_ms);
                lifecycle_by_queue_.erase(id);
            }
            tracked_.erase(it);
        }
        if (expired) {
            ++metrics_.expirations;
        } else {
            ++metrics_.cancellations;
        }
        ++metrics_.refunds;
        record_event(expired ? EventKind::Expire : EventKind::Cancel, id,
                     expired ? "RED:deadline-expired" : "RED:auto-cancelled",
                     now_ns, now_ms);
    };
    for (uint64_t id : result.expired_ids) {
        handle(id, true);
    }
    for (uint64_t id : result.auto_cancelled_ids) {
        handle(id, false);
    }
}

void ServerSchedulerAdapter::process_queue_admissions(
        const request_queue::ScheduleResult & result, uint64_t now_ns) {
    for (const request_queue::AdmissionDecision & decision :
         result.admissions) {
        const request_queue::RequestInfo * info =
            queue_.request(decision.request_id);
        if (info == nullptr) {
            continue;
        }
        auto it = tracked_.find(decision.request_id);
        if (it == tracked_.end()) {
            Tracked entry;
            entry.id = decision.request_id;
            entry.priority = info->priority;
            entry.prompt_tokens = info->prompt_tokens;
            entry.output_tokens = info->output_tokens;
            entry.prefix_key = info->prefix_key;
            entry.admitted_ns = now_ns;
            tracked_.emplace(decision.request_id, entry);
        }
        const uint32_t index = class_index(info->priority);
        ++metrics_.class_admissions[index];
        metrics_.total_wait_ns += decision.wait_ns;
        if (decision.wait_ns > metrics_.max_wait_ns) {
            metrics_.max_wait_ns = decision.wait_ns;
        }
    }
}

void ServerSchedulerAdapter::cancel_tracked(uint64_t id,
                                            const std::string & reason,
                                            uint64_t now_ns, uint64_t now_ms) {
    const request_queue::Status status =
        queue_.cancel_request(id, sanitize_detail(reason), now_ns);
    if (!status.ok()) {
        return;
    }
    auto it = tracked_.find(id);
    if (it != tracked_.end()) {
        if (it->second.lifecycle_id != 0u) {
            lifecycle_.cancel_request(it->second.lifecycle_id, reason, now_ms);
            lifecycle_by_queue_.erase(id);
        }
        tracked_.erase(it);
    }
    ++metrics_.cancellations;
    ++metrics_.refunds;
    record_event(EventKind::Cancel, id, reason, now_ns, now_ms);
}

void ServerSchedulerAdapter::complete_tracked(uint64_t id, uint64_t now_ns,
                                              uint64_t now_ms,
                                              const std::string & reason) {
    const request_queue::Status status = queue_.complete_request(id, now_ns);
    if (!status.ok()) {
        return;
    }
    auto it = tracked_.find(id);
    if (it != tracked_.end()) {
        if (it->second.lifecycle_id != 0u) {
            lifecycle_.complete_request(it->second.lifecycle_id, now_ms);
            lifecycle_by_queue_.erase(id);
        }
        tracked_.erase(it);
    }
    ++metrics_.completions;
    ++metrics_.refunds;
    record_event(EventKind::Complete, id, reason, now_ns, now_ms);
}

bool ServerSchedulerAdapter::ensure_dispatch_admitted(uint64_t id,
                                                      uint64_t now_ms) {
    auto it = tracked_.find(id);
    if (it == tracked_.end()) {
        return false;
    }
    if (it->second.lifecycle_id != 0u) {
        return true;
    }
    if (control_is_unmanaged(cfg_.control)) {
        return true;
    }
    if (lifecycle_.state() != lifecycle::State::Ready) {
        return false;
    }
    const lifecycle::Admission admission = lifecycle_.try_admit(now_ms);
    if (!admission.admitted) {
        return false;
    }
    it->second.lifecycle_id = admission.request_id;
    lifecycle_by_queue_[id] = admission.request_id;
    return true;
}

// -----------------------------------------------------------------------------
// Lifecycle surface
// -----------------------------------------------------------------------------

Status ServerSchedulerAdapter::report_dependency(
        lifecycle::Dependency dependency, lifecycle::HealthStatus health,
        const std::string & reason, uint64_t now_ms) {
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{Kind::Red, Code::RedTamper, "RED:tamper"};
    }
    if (now_ms > kHardMaxTimeMs) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-range"};
    }
    if (has_now_ms_ && now_ms < last_now_ms_) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-regression"};
    }
    has_now_ms_ = true;
    last_now_ms_ = now_ms;

    const lifecycle::Status status =
        lifecycle_.report_health(now_ms, dependency, health, reason);
    Status mapped;
    if (status.ok()) {
        mapped = Status{};
    } else if (status.nodata()) {
        mapped = Status{Kind::NoData, Code::NoDataLifecycle, status.reason};
    } else {
        mapped = Status{Kind::Red, Code::RedInvalidRequest, status.reason};
    }
    record_event(EventKind::Tick, 0, "health:" + status.reason, last_now_ns_,
                 now_ms);
    append_receipt(EventKind::Tick, 0, "health:" + status.reason, "OK",
                   request_queue::sha256_hex(
                       std::string("health:") +
                       lifecycle::dependency_name(dependency) + ":" +
                       lifecycle::health_status_name(health) + ":" +
                       sanitize_detail(reason)),
                   0, 0, last_now_ns_, now_ms);
    return mapped;
}

Status ServerSchedulerAdapter::start(uint64_t now_ms) {
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{Kind::Red, Code::RedTamper, "RED:tamper"};
    }
    if (now_ms > kHardMaxTimeMs) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-range"};
    }
    if (has_now_ms_ && now_ms < last_now_ms_) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-regression"};
    }
    has_now_ms_ = true;
    last_now_ms_ = now_ms;

    const lifecycle::Status status = lifecycle_.mark_ready(now_ms);
    Status mapped;
    if (status.ok()) {
        mapped = Status{};
    } else if (status.nodata()) {
        mapped = Status{Kind::NoData, Code::NoDataLifecycle, status.reason};
    } else {
        mapped = Status{Kind::Red, Code::RedInvalidRequest, status.reason};
    }
    record_event(EventKind::Tick, 0, "start:" + status.reason, last_now_ns_,
                 now_ms);
    append_receipt(EventKind::Tick, 0, "start:" + status.reason, "OK",
                   request_queue::sha256_hex("start"), 0, 0, last_now_ns_,
                   now_ms);
    return mapped;
}

lifecycle::ProbeResult ServerSchedulerAdapter::probe_readiness() {
    if (tampered_) {
        lifecycle::ProbeResult out;
        out.ok = false;
        out.nodata = true;
        out.state = lifecycle_.state();
        out.reason = "RED:tamper";
        return out;
    }
    return lifecycle_.check_readiness();
}

// -----------------------------------------------------------------------------
// Request path
// -----------------------------------------------------------------------------

SubmitOutcome ServerSchedulerAdapter::submit(
        const request_queue::Request & request, uint64_t now_ns,
        uint64_t now_ms) {
    SubmitOutcome out;
    const Status guard = common_check(now_ns, now_ms);
    if (!guard.ok()) {
        out.status = guard;
        return out;
    }
    if (!config_valid_) {
        out.status = invalid_config_status();
        record_event(EventKind::SubmitRejected, request.id,
                     out.status.reason, now_ns, now_ms);
        append_receipt(EventKind::SubmitRejected, request.id,
                       out.status.reason, "NODATA:invalid-config",
                       request_queue::sha256_hex(request_detail(request)), 0,
                       0, now_ns, now_ms);
        return out;
    }

    ++metrics_.submissions;
    lifecycle::ProbeResult readiness;
    if (cfg_.enforce_lifecycle_gate) {
        readiness = lifecycle_.check_readiness();
    }
    const GateState gates = evaluate_gates(false, readiness);
    out.gate_blocked = !gates.all_ok();
    const bool unmanaged = control_is_unmanaged(cfg_.control);

    if (!gates.all_ok() && !unmanaged) {
        out.status = gate_status(gates);
        count_gate_rejection(gates);
        record_event(EventKind::SubmitRejected, request.id,
                     out.status.reason, now_ns, now_ms);
        append_receipt(EventKind::SubmitRejected, request.id,
                       out.status.reason, gates.all_ok()
                           ? std::string("OK")
                           : gate_status(gates).reason,
                       request_queue::sha256_hex(request_detail(request)), 0,
                       0, now_ns, now_ms);
        return out;
    }

    if (cfg_.reject_on_hard_backpressure &&
        queue_.current_backpressure() ==
            request_queue::BackpressureLevel::Hard) {
        out.status = Status{Kind::Red, Code::RedBackpressure,
                            "RED:backpressure-hard"};
        ++metrics_.rejects_backpressure;
        record_event(EventKind::SubmitRejected, request.id,
                     out.status.reason, now_ns, now_ms);
        append_receipt(EventKind::SubmitRejected, request.id,
                       out.status.reason, "OK",
                       request_queue::sha256_hex(request_detail(request)), 0,
                       0, now_ns, now_ms);
        return out;
    }

    const request_queue::SubmitResult submitted =
        queue_.submit(request, now_ns);
    out.backpressure = submitted.backpressure;
    out.queue_depth = submitted.queue_depth;
    out.id = submitted.id;
    out.assigned_id = submitted.assigned_id;
    if (!submitted.status.ok()) {
        const request_queue::QueueCode code = submitted.status.code;
        if (code == request_queue::QueueCode::QueueFull) {
            out.status = Status{Kind::Red, Code::RedQueueFull,
                                submitted.status.reason};
        } else if (code == request_queue::QueueCode::BackpressureHard) {
            out.status = Status{Kind::Red, Code::RedBackpressure,
                                submitted.status.reason};
        } else if (code == request_queue::QueueCode::MemoryUnknown) {
            out.status = Status{Kind::NoData, Code::NoDataQueue,
                                submitted.status.reason};
        } else if (code == request_queue::QueueCode::SlotBudgetExceeded ||
                   code == request_queue::QueueCode::TokenBudgetExceeded ||
                   code == request_queue::QueueCode::ContextBudgetExceeded ||
                   code == request_queue::QueueCode::MemoryBudgetExceeded) {
            out.status = Status{Kind::Red, Code::RedOverBudget,
                                submitted.status.reason};
        } else if (code == request_queue::QueueCode::DuplicateRequest) {
            out.status = Status{Kind::Red, Code::RedDuplicate,
                                submitted.status.reason};
        } else if (code == request_queue::QueueCode::Tampered) {
            out.status = Status{Kind::Red, Code::RedTamper,
                                submitted.status.reason};
        } else if (code == request_queue::QueueCode::InvalidConfig) {
            out.status = Status{Kind::NoData, Code::NoDataInvalidConfig,
                                submitted.status.reason};
        } else {
            out.status = Status{Kind::Red, Code::RedInvalidRequest,
                                submitted.status.reason};
        }
        count_queue_rejection(code);
        record_event(EventKind::SubmitRejected, request.id,
                     out.status.reason, now_ns, now_ms);
        append_receipt(EventKind::SubmitRejected, request.id,
                       out.status.reason, "OK",
                       request_queue::sha256_hex(request_detail(request)), 0,
                       0, now_ns, now_ms);
        return out;
    }

    out.queued = true;
    out.status = Status{};
    ++metrics_.submits_accepted;
    if (!gates.all_ok() && unmanaged) {
        out.unsafe = true;
        ++metrics_.unsafe_admissions;
    }
    record_event(EventKind::Submit, out.id, "OK:queued", now_ns, now_ms);
    append_receipt(EventKind::Submit, out.id, "OK:queued",
                   gates.all_ok() ? std::string("OK")
                                  : gate_status(gates).reason,
                   request_queue::sha256_hex(request_detail(request)),
                   out.unsafe ? 1u : 0u, out.unsafe ? 1u : 0u, now_ns, now_ms);
    return out;
}

TickResult ServerSchedulerAdapter::tick(uint64_t now_ns, uint64_t now_ms,
                                        const ThermalTickInput & thermal) {
    TickResult out;
    const Status guard = common_check(now_ns, now_ms);
    if (!guard.ok()) {
        out.status = guard;
        return out;
    }
    if (!config_valid_) {
        out.status = invalid_config_status();
        return out;
    }
    ++metrics_.ticks;

    if (thermal.has_reading) {
        out.thermal = thermal_.evaluate(thermal.reading, thermal.route,
                                        cfg_.local_hour);
        last_thermal_ = out.thermal;
        has_thermal_ = true;
        if (out.thermal.admitted) {
            lifecycle_.report_health(now_ms, lifecycle::Dependency::GpuThermal,
                                     lifecycle::HealthStatus::Healthy,
                                     out.thermal.reason);
        } else if (thermal_governor::governor_status_is_nodata(
                       out.thermal.status)) {
            lifecycle_.report_health(now_ms, lifecycle::Dependency::GpuThermal,
                                     lifecycle::HealthStatus::NoData,
                                     out.thermal.reason);
        } else {
            lifecycle_.report_health(now_ms, lifecycle::Dependency::GpuThermal,
                                     lifecycle::HealthStatus::Failing,
                                     out.thermal.reason);
        }
    } else if (has_thermal_) {
        out.thermal = last_thermal_;
    } else {
        out.thermal = synthetic_thermal_nodata();
    }

    out.readiness = lifecycle_.check_readiness();
    const GateState gates = evaluate_gates(true, out.readiness);
    out.plan.sleep_blocked = !gates.sleep_ok;
    out.plan.thermal_blocked = !gates.thermal_ok;
    out.plan.lifecycle_blocked = !gates.lifecycle_ok;

    out.queue = queue_.schedule(now_ns);
    if (out.queue.status.code == request_queue::QueueCode::Tampered) {
        out.status = latch_tamper_internal("request-queue-tampered");
        return out;
    }
    out.expired = static_cast<uint32_t>(out.queue.expired_ids.size());
    out.auto_cancelled =
        static_cast<uint32_t>(out.queue.auto_cancelled_ids.size());
    process_queue_terminals(out.queue, now_ns, now_ms);
    process_queue_admissions(out.queue, now_ns);
    out.admitted = static_cast<uint32_t>(out.queue.admissions.size());

    const bool unmanaged = control_is_unmanaged(cfg_.control);
    if (gates.all_ok()) {
        build_plan(now_ns, now_ms, gates, out);
    } else if (unmanaged) {
        ++metrics_.ticks_unmanaged;
        build_plan(now_ns, now_ms, gates, out);
        if (out.plan.unsafe) {
            ++metrics_.unsafe_dispatches;
        }
    } else {
        ++metrics_.ticks_blocked;
        if (!gates.sleep_ok) {
            ++metrics_.sleep_denials;
        } else if (!gates.thermal_ok) {
            if (gates.thermal_token.rfind("RED:", 0) == 0) {
                ++metrics_.thermal_denials;
            } else {
                ++metrics_.thermal_nodata;
            }
        } else {
            ++metrics_.lifecycle_blocks;
        }
        out.plan.refusal_reason = gate_status(gates).reason;
        out.plan.effective_parallel_cap = resource_sched_.compute_parallel_cap(
            cfg_.model_weights_bytes, cfg_.vram_free_bytes,
            cfg_.active_ctx_len);
        out.plan.effective_slots = 0;
        out.plan.queued = queue_.queued_count();
        out.plan.active = queue_.active_count();
        out.plan.plan_sha256 =
            request_queue::sha256_hex(canonical_plan_text(out.plan));
        out.status = gate_status(gates);
    }

    if (gates.all_ok() || unmanaged) {
        if (out.plan.dispatched) {
            out.status = Status{};
        } else if (out.plan.refusal_reason.rfind("NODATA:", 0) == 0) {
            out.status = Status{Kind::NoData, Code::NoDataScheduler,
                                out.plan.refusal_reason};
        } else if (out.plan.refusal_reason.rfind("RED:", 0) == 0) {
            out.status = Status{Kind::Red, Code::RedInvalidRequest,
                                out.plan.refusal_reason};
        } else if (!out.queue.blocked_status.ok()) {
            const request_queue::Status & blocked = out.queue.blocked_status;
            if (blocked.code == request_queue::QueueCode::MemoryUnknown) {
                out.status = Status{Kind::NoData, Code::NoDataQueue,
                                    blocked.reason};
            } else {
                out.status = Status{Kind::Red, Code::RedOverBudget,
                                    blocked.reason};
            }
        } else {
            out.status = Status{};
        }
    }

    std::string gate_token = "OK";
    if (!gates.sleep_ok) {
        gate_token = gates.sleep_token;
    } else if (!gates.thermal_ok) {
        gate_token = gates.thermal_token;
    } else if (!gates.lifecycle_ok) {
        gate_token = gates.lifecycle_token;
    }
    record_event(EventKind::Tick, 0,
                 out.plan.dispatched ? "OK:dispatched"
                                     : out.plan.refusal_reason,
                 now_ns, now_ms);
    append_receipt(EventKind::Tick, 0,
                   out.plan.dispatched ? "OK:dispatched"
                                       : out.plan.refusal_reason,
                   gate_token, out.plan.plan_sha256, out.admitted,
                   out.plan.unsafe ? 1u : 0u, now_ns, now_ms);
    return out;
}

void ServerSchedulerAdapter::build_plan(uint64_t now_ns, uint64_t now_ms,
                                        const GateState & gates,
                                        TickResult & out) {
    TickPlan & plan = out.plan;
    plan.effective_parallel_cap = resource_sched_.compute_parallel_cap(
        cfg_.model_weights_bytes, cfg_.vram_free_bytes, cfg_.active_ctx_len);
    if (plan.effective_parallel_cap == 0u) {
        plan.refusal_reason = "NODATA:vram-exhausted";
        plan.queued = queue_.queued_count();
        plan.active = queue_.active_count();
        plan.plan_sha256 = request_queue::sha256_hex(canonical_plan_text(plan));
        return;
    }

    uint32_t slots = plan.effective_parallel_cap;
    if (gates.thermal_ok && out.thermal.admitted &&
        out.thermal.effective_parallel_slots > 0u) {
        slots = std::min(slots, out.thermal.effective_parallel_slots);
    }
    slots = std::min(slots, queue_.config().max_active_slots);
    plan.effective_slots = slots;
    if (slots == 0u) {
        plan.refusal_reason = "RED:no-dispatch-slots";
        plan.queued = queue_.queued_count();
        plan.active = queue_.active_count();
        plan.plan_sha256 = request_queue::sha256_hex(canonical_plan_text(plan));
        return;
    }

    sched::SchedulerConfig mirror_cfg = cfg_.scheduler;
    mirror_cfg.force_allow_quiet_hours = true; // sleep policy is owned above
    sched::VulkanContinuousScheduler mirror(mirror_cfg);
    for (const auto & entry : tracked_) {
        const request_queue::RequestInfo * info =
            queue_.request(entry.first);
        if (info == nullptr ||
            !request_queue::stage_is_active(info->stage)) {
            continue;
        }
        sched::SessionRequest session;
        session.req_id = entry.first;
        session.prefix_hash = info->prefix_key == 0u
                                  ? std::string()
                                  : std::to_string(info->prefix_key);
        session.prompt_tokens = info->prompt_tokens;
        session.prefilled_tokens = entry.second.prefilled;
        session.decode_budget = info->output_tokens;
        session.decoded_tokens = entry.second.decoded;
        session.is_interactive =
            info->priority == request_queue::PriorityClass::Interactive;
        std::string error;
        mirror.enqueue(std::move(session), &error);
    }

    const sched::ScheduleTickPlan mirror_plan = mirror.plan_tick(
        cfg_.model_weights_bytes, cfg_.vram_free_bytes, cfg_.active_ctx_len,
        12u);
    plan.queued = mirror_plan.queued_count;
    if (!mirror_plan.admitted) {
        plan.refusal_reason = mirror_plan.refusal_reason.empty()
                                  ? std::string("NODATA:scheduler-refused")
                                  : mirror_plan.refusal_reason;
        plan.active = queue_.active_count();
        plan.plan_sha256 = request_queue::sha256_hex(canonical_plan_text(plan));
        return;
    }
    plan.scheduler_admitted = true;

    if (cfg_.max_prefill_per_tick > 0u &&
        mirror_plan.prefill_chunk_req_id != 0u &&
        mirror_plan.prefill_chunk_tokens > 0u) {
        const uint64_t id = mirror_plan.prefill_chunk_req_id;
        auto it = tracked_.find(id);
        if (it != tracked_.end() && it->second.prefilled <
                                       it->second.prompt_tokens) {
            if (ensure_dispatch_admitted(id, now_ms)) {
                const uint32_t remaining =
                    it->second.prompt_tokens - it->second.prefilled;
                const uint32_t chunk =
                    std::min(mirror_plan.prefill_chunk_tokens, remaining);
                it->second.prefilled += chunk;
                PlanEntry entry;
                entry.id = id;
                entry.tokens = chunk;
                plan.prefill.push_back(entry);
                ++metrics_.prefill_dispatches;
                if (it->second.prefilled >= it->second.prompt_tokens) {
                    queue_.finish_prefill(id, now_ns);
                }
            }
        }
    }

    for (uint64_t id : mirror_plan.active_decode_ids) {
        if (plan.decode_ids.size() >= cfg_.max_decode_per_tick) {
            break;
        }
        auto it = tracked_.find(id);
        if (it == tracked_.end() ||
            it->second.decoded >= it->second.output_tokens) {
            continue;
        }
        if (!ensure_dispatch_admitted(id, now_ms)) {
            continue;
        }
        ++it->second.decoded;
        plan.decode_ids.push_back(id);
        ++metrics_.decode_dispatches;
        if (it->second.decoded >= it->second.output_tokens) {
            complete_tracked(id, now_ns, now_ms, "OK:output-complete");
            plan.completed_ids.push_back(id);
        }
    }

    plan.dispatched = !plan.prefill.empty() || !plan.decode_ids.empty();
    plan.active = queue_.active_count();
    if (plan.dispatched && control_is_unmanaged(cfg_.control) &&
        !gates.all_ok()) {
        plan.unsafe = true;
    }
    if (plan.dispatched) {
        ++metrics_.ticks_dispatched;
        record_event(EventKind::Dispatch, 0,
                     plan.unsafe ? "RED:unsafe-dispatch" : "OK:dispatch",
                     now_ns, now_ms);
    }
    plan.plan_sha256 = request_queue::sha256_hex(canonical_plan_text(plan));
}

// -----------------------------------------------------------------------------
// Cancel / complete
// -----------------------------------------------------------------------------

Status ServerSchedulerAdapter::cancel(uint64_t request_id,
                                      const std::string & reason,
                                      uint64_t now_ns, uint64_t now_ms) {
    const Status guard = common_check(now_ns, now_ms);
    if (!guard.ok()) {
        return guard;
    }
    if (!config_valid_) {
        return invalid_config_status();
    }
    if (!queue_.has_request(request_id)) {
        const Status status{Kind::Red, Code::RedUnknownRequest,
                            "RED:unknown-request"};
        record_event(EventKind::Cancel, request_id, status.reason, now_ns,
                     now_ms);
        append_receipt(EventKind::Cancel, request_id, status.reason, "OK",
                       request_queue::sha256_hex("cancel-unknown"), 0, 0,
                       now_ns, now_ms);
        return status;
    }
    const std::string token =
        reason.empty() ? std::string("RED:cancelled") : sanitize_detail(reason);
    const request_queue::Status queue_status =
        queue_.cancel_request(request_id, token, now_ns);
    if (!queue_status.ok()) {
        Status mapped{Kind::Red, Code::RedInvalidRequest, queue_status.reason};
        if (queue_status.code == request_queue::QueueCode::Tampered) {
            mapped = Status{Kind::Red, Code::RedTamper, queue_status.reason};
        }
        record_event(EventKind::Cancel, request_id, mapped.reason, now_ns,
                     now_ms);
        append_receipt(EventKind::Cancel, request_id, mapped.reason, "OK",
                       request_queue::sha256_hex(token), 0, 0, now_ns, now_ms);
        return mapped;
    }
    auto it = tracked_.find(request_id);
    if (it != tracked_.end()) {
        if (it->second.lifecycle_id != 0u) {
            lifecycle_.cancel_request(it->second.lifecycle_id, token, now_ms);
            lifecycle_by_queue_.erase(request_id);
        }
        tracked_.erase(it);
    }
    ++metrics_.cancellations;
    ++metrics_.refunds;
    record_event(EventKind::Cancel, request_id, token, now_ns, now_ms);
    append_receipt(EventKind::Cancel, request_id, token, "OK",
                   request_queue::sha256_hex(token), 0, 0, now_ns, now_ms);
    return Status{};
}

Status ServerSchedulerAdapter::complete(uint64_t request_id,
                                        inference::Code outcome,
                                        uint64_t now_ns, uint64_t now_ms) {
    const Status guard = common_check(now_ns, now_ms);
    if (!guard.ok()) {
        return guard;
    }
    if (!config_valid_) {
        return invalid_config_status();
    }
    if (!queue_.has_request(request_id)) {
        const Status status{Kind::Red, Code::RedUnknownRequest,
                            "RED:unknown-request"};
        record_event(EventKind::Complete, request_id, status.reason, now_ns,
                     now_ms);
        append_receipt(EventKind::Complete, request_id, status.reason, "OK",
                       request_queue::sha256_hex("complete-unknown"), 0, 0,
                       now_ns, now_ms);
        return status;
    }

    const std::string inference_token = inference::code_reason(outcome);
    const inference::Kind inference_kind = inference::code_kind(outcome);
    Status status;
    if (inference_kind == inference::Kind::Ok) {
        complete_tracked(request_id, now_ns, now_ms, "OK:inference-complete");
        status = Status{};
    } else if (inference_kind == inference::Kind::NoData) {
        cancel_tracked(request_id, inference_token, now_ns, now_ms);
        status = Status{Kind::NoData, Code::NoDataInference, inference_token};
    } else {
        cancel_tracked(request_id, inference_token, now_ns, now_ms);
        status = Status{Kind::Red, Code::RedInference, inference_token};
    }
    append_receipt(EventKind::Complete, request_id, status.ok()
                                                       ? std::string("OK")
                                                       : status.reason,
                   "OK", request_queue::sha256_hex(inference_token), 0, 0,
                   now_ns, now_ms);
    return status;
}

// -----------------------------------------------------------------------------
// Drain / shutdown
// -----------------------------------------------------------------------------

DrainOutcome ServerSchedulerAdapter::drain(uint64_t now_ns, uint64_t now_ms) {
    DrainOutcome out;
    const Status guard = common_check(now_ns, now_ms);
    if (!guard.ok()) {
        out.status = guard;
        return out;
    }
    if (!config_valid_) {
        out.status = invalid_config_status();
        return out;
    }

    if (!draining_) {
        const lifecycle::Status status = lifecycle_.begin_drain(now_ms);
        const lifecycle::State state = lifecycle_.state();
        if (state == lifecycle::State::Draining ||
            state == lifecycle::State::Stopping ||
            state == lifecycle::State::Stopped) {
            draining_ = true;
        } else {
            if (status.ok()) {
                out.status = Status{Kind::NoData, Code::NoDataDraining,
                                    "NODATA:draining-not-entered"};
            } else if (status.nodata()) {
                out.status = Status{Kind::NoData, Code::NoDataDraining,
                                    status.reason};
            } else {
                out.status = Status{Kind::Red, Code::RedLifecycleGate,
                                    status.reason};
            }
            record_event(EventKind::Drain, 0, out.status.reason, now_ns,
                         now_ms);
            append_receipt(EventKind::Drain, 0, out.status.reason, "OK",
                           request_queue::sha256_hex("drain-refused"), 0, 0,
                           now_ns, now_ms);
            return out;
        }

        std::vector<uint64_t> queued_ids;
        for (const auto & entry : tracked_) {
            if (entry.second.lifecycle_id == 0u) {
                queued_ids.push_back(entry.first);
            }
        }
        for (uint64_t id : queued_ids) {
            if (queue_.cancel_request(id, "NODATA:draining", now_ns).ok()) {
                tracked_.erase(id);
                ++out.canceled_queued;
                ++metrics_.cancellations;
                ++metrics_.refunds;
                record_event(EventKind::Cancel, id, "NODATA:draining", now_ns,
                             now_ms);
            }
        }
    }

    out.lifecycle_result = lifecycle_.drain_step(now_ms);
    ++metrics_.drain_steps;
    out.drained = out.lifecycle_result.drained;

    if (out.lifecycle_result.timed_out) {
        ++metrics_.drain_timeouts;
        std::vector<uint64_t> ids;
        for (const auto & entry : lifecycle_by_queue_) {
            ids.push_back(entry.first);
        }
        for (uint64_t id : ids) {
            if (queue_.cancel_request(id, "RED:drain-timeout", now_ns).ok()) {
                ++out.canceled_active;
                ++metrics_.cancellations;
                ++metrics_.refunds;
                record_event(EventKind::Cancel, id, "RED:drain-timeout",
                             now_ns, now_ms);
            }
            tracked_.erase(id);
            lifecycle_by_queue_.erase(id);
        }
    }

    if (out.lifecycle_result.status.ok()) {
        out.status = Status{};
    } else if (out.lifecycle_result.status.nodata()) {
        out.status = Status{Kind::NoData, Code::NoDataDraining,
                            out.lifecycle_result.status.reason};
    } else {
        out.status = Status{Kind::Red, Code::RedLifecycleGate,
                            out.lifecycle_result.status.reason};
    }
    record_event(EventKind::Drain, 0,
                 out.drained ? "OK:drained" : out.status.reason, now_ns,
                 now_ms);
    append_receipt(EventKind::Drain, 0,
                   out.drained ? "OK:drained" : out.status.reason, "OK",
                   request_queue::sha256_hex(
                       std::string("drain:") +
                       std::to_string(out.canceled_queued) + ":" +
                       std::to_string(out.canceled_active)),
                   out.canceled_queued + out.canceled_active, 0, now_ns,
                   now_ms);
    return out;
}

Status ServerSchedulerAdapter::request_shutdown(uint64_t now_ms) {
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{Kind::Red, Code::RedTamper, "RED:tamper"};
    }
    if (has_now_ms_ && now_ms < last_now_ms_) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-regression"};
    }
    has_now_ms_ = true;
    last_now_ms_ = now_ms;

    const lifecycle::Status status = lifecycle_.request_shutdown(now_ms);
    if (status.ok() &&
        (lifecycle_.state() == lifecycle::State::Draining ||
         lifecycle_.state() == lifecycle::State::Stopping)) {
        draining_ = true;
    }
    Status mapped;
    if (status.ok()) {
        mapped = Status{};
    } else if (status.nodata()) {
        mapped = Status{Kind::NoData, Code::NoDataLifecycle, status.reason};
    } else {
        mapped = Status{Kind::Red, Code::RedLifecycleGate, status.reason};
    }
    record_event(EventKind::Shutdown, 0, status.reason, last_now_ns_, now_ms);
    append_receipt(EventKind::Shutdown, 0, status.reason, "OK",
                   request_queue::sha256_hex("shutdown-request"), 0, 0,
                   last_now_ns_, now_ms);
    return mapped;
}

Status ServerSchedulerAdapter::finish_shutdown(uint64_t now_ms) {
    if (tampered_) {
        ++metrics_.tamper_ops_rejected;
        return Status{Kind::Red, Code::RedTamper, "RED:tamper"};
    }
    if (has_now_ms_ && now_ms < last_now_ms_) {
        return Status{Kind::Red, Code::RedTimestamp, "RED:timestamp-regression"};
    }
    has_now_ms_ = true;
    last_now_ms_ = now_ms;

    const lifecycle::Status status = lifecycle_.finish_shutdown(now_ms);
    Status mapped;
    if (status.ok()) {
        mapped = Status{};
        ++metrics_.shutdowns;
        std::vector<uint64_t> ids;
        for (const auto & entry : tracked_) {
            ids.push_back(entry.first);
        }
        for (uint64_t id : ids) {
            if (queue_.cancel_request(id, "RED:shutdown", last_now_ns_).ok()) {
                ++metrics_.cancellations;
                ++metrics_.refunds;
                record_event(EventKind::Cancel, id, "RED:shutdown",
                             last_now_ns_, now_ms);
            }
            tracked_.erase(id);
            lifecycle_by_queue_.erase(id);
        }
    } else if (status.nodata()) {
        mapped = Status{Kind::NoData, Code::NoDataLifecycle, status.reason};
    } else {
        mapped = Status{Kind::Red, Code::RedLifecycleGate, status.reason};
    }
    record_event(EventKind::Shutdown, 0, status.reason, last_now_ns_, now_ms);
    append_receipt(EventKind::Shutdown, 0, status.reason, "OK",
                   request_queue::sha256_hex("shutdown-finish"), 0, 0,
                   last_now_ns_, now_ms);
    return mapped;
}

// -----------------------------------------------------------------------------
// Integrity / tamper
// -----------------------------------------------------------------------------

Status ServerSchedulerAdapter::verify_integrity() {
    if (tampered_) {
        return Status{Kind::Red, Code::RedTamper,
                      "RED:tamper:" + tamper_reason_};
    }

    std::string previous =
        receipts_.empty() ? std::string(kGenesisReceiptSha256)
                          : receipts_.front().prev_receipt_sha256;
    if (history_truncated_ == 0u && !receipts_.empty() &&
        previous != kGenesisReceiptSha256) {
        return latch_tamper_internal("receipt-anchor");
    }
    uint64_t last_ns = 0;
    uint64_t last_ms = 0;
    std::string last_config;
    bool first = true;
    for (const Receipt & receipt : receipts_) {
        if (!verify_receipt_sha256(receipt)) {
            return latch_tamper_internal("receipt-hash");
        }
        if (receipt.prev_receipt_sha256 != previous) {
            return latch_tamper_internal("receipt-link");
        }
        if (!first) {
            if (receipt.now_ns < last_ns || receipt.now_ms < last_ms) {
                return latch_tamper_internal("receipt-time");
            }
            if (receipt.config_sha256 != last_config) {
                return latch_tamper_internal("receipt-config");
            }
        }
        previous = receipt.receipt_sha256;
        last_ns = receipt.now_ns;
        last_ms = receipt.now_ms;
        last_config = receipt.config_sha256;
        first = false;
    }

    const request_queue::Status queue_status = queue_.verify_integrity();
    if (!queue_status.ok()) {
        return latch_tamper_internal("request-queue:" + queue_status.reason);
    }
    const lifecycle::Status lifecycle_status = lifecycle_.verify_integrity();
    if (!lifecycle_status.ok()) {
        return latch_tamper_internal("lifecycle:" + lifecycle_status.reason);
    }
    if (has_thermal_ &&
        !thermal_governor::verify_decision_sha256(last_thermal_)) {
        return latch_tamper_internal("thermal-decision");
    }
    return Status{};
}

Status ServerSchedulerAdapter::latch_tamper(const std::string & reason,
                                            uint64_t now_ns,
                                            uint64_t now_ms) {
    if (!tampered_) {
        const Status status = latch_tamper_internal(reason);
        queue_.latch_tamper(reason, now_ns);
        lifecycle_.latch_tamper(reason, now_ms);
        return status;
    }
    ++metrics_.tamper_ops_rejected;
    return Status{Kind::Red, Code::RedTamper,
                  "RED:tamper:" + tamper_reason_};
}

} // namespace server_sched
} // namespace cyber_llama
