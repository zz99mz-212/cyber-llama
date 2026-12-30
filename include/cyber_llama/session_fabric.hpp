// SPDX-License-Identifier: MIT
// Clean-room cyber-llama session fabric scheduler (deterministic continuous
// batching, KV-aware admission, multi-model residency, adaptive controller).
// Classical CPU C++17 only: no threads, no wall clock, no randomness.
// Caller supplies monotonic tick numbers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama::session_fabric {

enum class Status : int32_t {
    Ok = 0,
    InvalidArgument = 1,
    Duplicate = 2,
    Overflow = 3,
    NotFound = 4,
    InvalidState = 5,
    ModelUnknown = 6,
    ModelNotResident = 7,
    UnknownKv = 8,
    KvBudgetExceeded = 9,
    InvalidTick = 10,
    InvalidConfig = 11,
    ReceiptMissing = 12,
    ReceiptMalformed = 13,
    ReceiptTampered = 14,
};

const char * status_name(Status status) noexcept;

enum class PriorityClass : uint32_t {
    Interactive = 0,
    Normal = 1,
    Background = 2,
};

enum class SessionState : uint32_t {
    Queued = 0,
    Active = 1,
    Prefill = 2,
    Decoding = 3,
    Paused = 4,
    Preempted = 5,
    Completed = 6,
    Cancelled = 7,
    Expired = 8,
};

bool is_terminal_state(SessionState state) noexcept;
const char * session_state_name(SessionState state) noexcept;
const char * priority_class_name(PriorityClass priority) noexcept;

struct AdaptiveConfig {
    bool     enabled                        = false;   // opt-in, default disabled
    uint32_t min_prefill_chunk_tokens       = 64u;
    uint32_t max_prefill_chunk_tokens       = 512u;
    uint32_t step_prefill_chunk_tokens      = 64u;
    uint32_t min_active_slots               = 1u;
    uint32_t max_active_slots               = 8u;
    uint32_t step_active_slots              = 1u;
    uint32_t hysteresis_ticks               = 2u;
    uint64_t high_kv_pressure_bps           = 8500ULL;
    uint64_t low_kv_pressure_bps            = 5000ULL;
    uint64_t high_queue_wait_ticks          = 4ULL;
    uint64_t low_queue_wait_ticks           = 1ULL;
    uint64_t low_vram_free_bytes            = 64ULL * 1024ULL * 1024ULL;
    uint64_t high_vram_free_bytes           = 512ULL * 1024ULL * 1024ULL;
    uint64_t high_cost_micros               = 1000000ULL;
    uint64_t low_cost_micros                = 250000ULL;
};

struct SessionFabricConfig {
    uint32_t       max_active_sessions               = 4u;                    // global slot budget
    uint32_t       max_prefill_chunks_per_tick       = 4u;
    uint32_t       prefill_token_budget              = 1024u;               // per tick total
    uint32_t       max_prefill_chunk_tokens          = 256u;                // per chunk cap (static)
    uint32_t       decode_token_budget_per_tick      = 0u;                  // 0 = all active decode 1 token
    uint64_t       kv_memory_budget_bytes            = 16ULL * 1024ULL * 1024ULL;
    uint64_t       default_kv_bytes_per_token        = 0ULL;                // 0 = fail-closed unknown
    uint32_t       max_sessions_per_prefix_group     = 2u;                  // 0 = unlimited
    uint32_t       max_sessions_per_tenant           = 0u;                  // 0 = unlimited
    uint32_t       interactive_weight                = 4u;
    uint32_t       normal_weight                     = 2u;
    uint32_t       background_weight                 = 1u;
    uint64_t       default_max_wait_ticks            = 16ULL;               // hard starvation bound
    uint32_t       max_priority_weight               = 1024u;
    AdaptiveConfig adaptive{};
};

struct SessionRequest {
    std::string   req_id;                     // stable string id; or use session_id
    uint64_t      session_id                 = 0ULL;
    PriorityClass priority                   = PriorityClass::Normal;
    uint32_t      priority_weight            = 0u;   // 0 = class default
    std::string   tenant;
    std::string   group;                      // optional group label (tenant/group)
    uint64_t      arrival_seq                = 0ULL; // 0 = assigned monotonically
    uint64_t      arrival_tick               = 0ULL; // 0 = scheduler last tick
    uint64_t      deadline_ticks             = 0ULL; // absolute tick, 0 = none
    uint64_t      max_wait_ticks             = 0ULL; // 0 = config default
    std::string   prefix_hash;
    std::string   model_id;                   // empty = "default"
    uint32_t      prompt_tokens              = 0u;
    uint32_t      prefilled_tokens           = 0u;
    uint32_t      decode_budget              = 0u;   // total output token budget
    uint32_t      decoded_tokens             = 0u;
    uint64_t      kv_bytes_per_token         = 0ULL; // 0 = config default
    uint32_t      context_tokens             = 0u;   // 0 = prompt_tokens + decode_budget
    uint64_t      kv_bytes                   = 0ULL; // explicit reservation; 0 = derive
    bool          paused                     = false;
    bool          active                     = false; // accepted; admission is scheduler-owned
};

struct ModelDescriptor {
    std::string model_id;
    bool        resident                = true;
    uint64_t    weight_bytes            = 0ULL;
    uint32_t    max_slots               = 0u;   // 0 = only global slot budget
    uint64_t    kv_memory_budget_bytes  = 0ULL; // 0 = only global KV budget
    uint32_t    load_priority           = 0u;   // higher = more urgent prefetch
};

struct SessionSnapshot {
    std::string   req_id;
    uint64_t      session_id             = 0ULL;
    PriorityClass priority               = PriorityClass::Normal;
    uint32_t      priority_weight        = 0u;
    std::string   tenant;
    std::string   prefix_hash;
    std::string   model_id;
    SessionState  state                  = SessionState::Queued;
    uint32_t      prompt_tokens          = 0u;
    uint32_t      prefilled_tokens       = 0u;
    uint32_t      decode_budget          = 0u;
    uint32_t      decoded_tokens         = 0u;
    uint32_t      context_tokens         = 0u;
    uint64_t      kv_bytes               = 0ULL;
    uint64_t      arrival_seq            = 0ULL;
    uint64_t      arrival_tick           = 0ULL;
    uint64_t      admitted_tick          = 0ULL;
    uint64_t      deadline_ticks         = 0ULL;
    uint64_t      max_wait_ticks         = 0ULL;
    uint64_t      wait_ticks             = 0ULL;
    uint64_t      served_tokens          = 0ULL;
    uint32_t      preemption_count       = 0u;
    bool          resume_pending         = false;
    bool          holds_slot             = false;
};

struct PrefillChunk {
    std::string req_id;
    uint64_t    session_id      = 0ULL;
    std::string model_id;
    std::string prefix_hash;
    uint32_t    tokens          = 0u;
    uint32_t    start_offset    = 0u;
    uint32_t    end_offset      = 0u;
    uint32_t    chunk_index     = 0u;
    bool        prefix_reused   = false;
    uint32_t    reused_tokens   = 0u;
};

struct ModelDecodeDispatch {
    std::string              model_id;
    std::vector<std::string> req_ids;
    uint32_t                 decode_tokens = 0u;
};

struct FairShareServed {
    uint64_t interactive_tokens   = 0ULL;
    uint64_t normal_tokens        = 0ULL;
    uint64_t background_tokens    = 0ULL;
    uint64_t interactive_prefill  = 0ULL;
    uint64_t normal_prefill       = 0ULL;
    uint64_t background_prefill   = 0ULL;
    uint64_t interactive_decode   = 0ULL;
    uint64_t normal_decode        = 0ULL;
    uint64_t background_decode    = 0ULL;
    uint32_t interactive_events   = 0u;
    uint32_t normal_events        = 0u;
    uint32_t background_events    = 0u;
};

struct Metrics {
    uint64_t         ticks                          = 0ULL;
    uint32_t         queue_depth                    = 0u;
    uint32_t         active_sessions                = 0u;
    uint32_t         paused_sessions                = 0u;
    uint32_t         preempted_sessions             = 0u;
    uint32_t         completed_sessions             = 0u;
    uint32_t         cancelled_sessions             = 0u;
    uint32_t         expired_sessions               = 0u;
    uint64_t         total_enqueued                 = 0ULL;
    uint64_t         total_admitted                 = 0ULL;
    uint64_t         total_completed                = 0ULL;
    uint64_t         total_prefill_tokens           = 0ULL;
    uint64_t         total_decode_tokens            = 0ULL;
    uint64_t         total_prefill_chunks           = 0ULL;
    uint64_t         queue_wait_ticks_total         = 0ULL;
    uint64_t         queue_wait_ticks_max           = 0ULL;
    uint64_t         queue_wait_ticks_current_max   = 0ULL;
    uint64_t         kv_used_bytes                  = 0ULL;
    uint64_t         kv_free_bytes                  = 0ULL;
    uint64_t         kv_budget_bytes                = 0ULL;
    uint32_t         slot_utilization_bps           = 0u;
    uint32_t         active_slots                   = 0u;
    uint32_t         prefill_chunk_tokens           = 0u;
    uint64_t         prefix_reuse_hits              = 0ULL;
    uint64_t         prefix_reuse_tokens_saved      = 0ULL;
    uint32_t         prefix_groups_active           = 0u;
    uint32_t         prefix_reuse_pairs_active      = 0u;
    uint64_t         preemptions_total              = 0ULL;
    uint64_t         deadline_expirations           = 0ULL;
    uint64_t         refusals_total                 = 0ULL;
    FairShareServed  fair_share_served{};
};

struct ModelMetrics {
    std::string model_id;
    bool        resident                 = false;
    uint64_t    weight_bytes             = 0ULL;
    uint32_t    max_slots                = 0u;
    uint64_t    kv_memory_budget_bytes   = 0ULL;
    uint64_t    kv_used_bytes            = 0ULL;
    uint32_t    active_sessions          = 0u;
    uint32_t    queued_sessions          = 0u;
    uint32_t    slots_used               = 0u;
    uint32_t    slots_cap                = 0u;
    uint64_t    prefill_tokens_dispatched = 0ULL;
    uint64_t    decode_tokens_dispatched  = 0ULL;
    uint64_t    preemptions               = 0ULL;
    uint64_t    refused_nonresident       = 0ULL;
};

struct ModelLoadHint {
    std::string model_id;
    uint32_t    queued_sessions      = 0u;
    uint64_t    queued_prefill_tokens = 0ULL;
    uint64_t    queued_decode_tokens  = 0ULL;
    std::string reason;
    bool        recommended_resident = false;
};

struct ModelResidencyRecommendation {
    std::string model_id;
    bool        recommended_resident = false;
    uint32_t    queued_sessions      = 0u;
    uint64_t    weight_bytes         = 0ULL;
    uint32_t    load_priority        = 0u;
    std::string reason;
};

struct AdaptiveState {
    bool        enabled                       = false;
    bool        telemetry_valid               = false;
    uint32_t    base_prefill_chunk_tokens     = 0u;
    uint32_t    base_active_slots             = 0u;
    uint32_t    effective_prefill_chunk_tokens = 0u;
    uint32_t    effective_active_slots        = 0u;
    uint32_t    adjustments                   = 0u;
    uint32_t    high_pressure_streak          = 0u;
    uint32_t    headroom_streak               = 0u;
    uint64_t    observed_kv_pressure_bps      = 0ULL;
    uint64_t    observed_queue_wait_max       = 0ULL;
    std::string reason;
    std::string state_digest;
};

struct TickTelemetry {
    bool     valid                  = false;
    uint64_t vram_free_bytes        = 0ULL;
    uint64_t vram_total_bytes       = 0ULL;
    uint64_t observed_cost_micros   = 0ULL;
    uint64_t queue_wait_ticks       = 0ULL;
    uint64_t prefill_tokens         = 0ULL;
    uint64_t decode_tokens          = 0ULL;
};

struct PlanTickInput {
    uint64_t      tick = 0ULL;
    TickTelemetry telemetry{};
};

struct PlanTickResult {
    Status      status          = Status::Ok;
    std::string refusal_reason;
    bool        admitted        = false;
    uint64_t    tick            = 0ULL;
    uint32_t    cycle           = 0u;
    std::string config_digest;

    std::vector<std::string> admitted_ids;
    std::vector<std::string> resumed_ids;
    std::vector<std::string> preempted_ids;
    std::vector<std::string> parked_ids;
    std::vector<std::string> completed_ids;
    std::vector<std::string> expired_ids;

    std::vector<PrefillChunk>        prefill_chunks;
    std::vector<std::string>         decode_req_ids;
    std::vector<ModelDecodeDispatch> decode_by_model;
    uint32_t                         prefill_chunks_dispatched = 0u;
    uint32_t                         prefill_tokens_total      = 0u;
    uint32_t                         decode_tokens_total       = 0u;

    // Legacy single-chunk view (first prefill chunk of the tick, if any).
    std::string prefill_chunk_req_id;
    std::string prefill_chunk_model_id;
    std::string prefill_chunk_prefix_hash;
    uint32_t    prefill_chunk_tokens = 0u;

    uint32_t               active_sessions                = 0u;
    uint32_t               queue_depth                    = 0u;
    uint64_t               prefix_reuse_hits_tick         = 0ULL;
    uint64_t               prefix_reuse_tokens_saved_tick = 0ULL;
    uint32_t               prefix_groups_active           = 0u;
    uint64_t               preemptions_tick               = 0ULL;
    uint64_t               deadline_expirations_tick      = 0ULL;
    FairShareServed        fair_share_served{};
    Metrics                metrics{};
    std::vector<ModelMetrics> models;
    std::vector<ModelLoadHint> load_hints;
    std::vector<ModelResidencyRecommendation> residency_recommendations;
    AdaptiveState          adaptive{};
    std::string            state_digest;
    std::string            receipt_sha256;
};

struct ReceiptVerification {
    bool        ok = false;
    Status      status = Status::ReceiptMissing;
    std::string reason;
    std::string expected_sha256;
};

class SessionFabricScheduler {
public:
    explicit SessionFabricScheduler(SessionFabricConfig config = SessionFabricConfig{});
    ~SessionFabricScheduler();
    SessionFabricScheduler(const SessionFabricScheduler &) = delete;
    SessionFabricScheduler & operator=(const SessionFabricScheduler &) = delete;
    SessionFabricScheduler(SessionFabricScheduler &&) noexcept;
    SessionFabricScheduler & operator=(SessionFabricScheduler &&) noexcept;

    const SessionFabricConfig & config() const noexcept;
    std::string config_digest() const;

    // Model registry. An implicit resident "default" model exists until
    // replaced through register_model.
    Status register_model(const ModelDescriptor & descriptor, std::string * reason = nullptr);
    Status set_model_resident(const std::string & model_id, bool resident, std::string * reason = nullptr);

    // Lifecycle controls.
    Status enqueue(const SessionRequest & request, std::string * reason = nullptr);
    Status cancel(const std::string & req_id, std::string * reason = nullptr);
    Status cancel(uint64_t session_id, std::string * reason = nullptr);
    Status pause(const std::string & req_id, std::string * reason = nullptr);
    Status pause(uint64_t session_id, std::string * reason = nullptr);
    Status resume(const std::string & req_id, std::string * reason = nullptr);
    Status resume(uint64_t session_id, std::string * reason = nullptr);
    Status mark_prefill_done(const std::string & req_id, uint32_t tokens, std::string * reason = nullptr);
    Status mark_prefill_done(uint64_t session_id, uint32_t tokens, std::string * reason = nullptr);
    Status mark_decode_step(const std::string & req_id, uint32_t tokens = 1u, std::string * reason = nullptr);
    Status mark_decode_step(uint64_t session_id, uint32_t tokens = 1u, std::string * reason = nullptr);
    Status complete(const std::string & req_id, std::string * reason = nullptr);
    Status complete(uint64_t session_id, std::string * reason = nullptr);

    // Deterministic mixed iteration-level batch planning for one tick.
    PlanTickResult plan_tick(const PlanTickInput & input);
    PlanTickResult plan_tick(uint64_t tick);

    // Queries.
    bool pending(const std::string & req_id) const;
    bool active(const std::string & req_id) const;
    bool has_session(const std::string & req_id) const;
    bool get_session(const std::string & req_id, SessionSnapshot * out, std::string * reason = nullptr) const;
    bool get_session(uint64_t session_id, SessionSnapshot * out, std::string * reason = nullptr) const;
    std::vector<SessionSnapshot> sessions() const;
    Metrics metrics() const;
    std::vector<ModelMetrics> model_metrics() const;
    std::vector<ModelLoadHint> load_hints() const;
    std::vector<ModelResidencyRecommendation> residency_recommendations() const;
    AdaptiveState adaptive_state() const;
    std::string diagnostic_dump() const;
    std::string state_digest() const;

    // Canonical SHA-256 receipt verification (fail-closed on tamper).
    static ReceiptVerification verify_receipt(const PlanTickResult & plan);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cyber_llama::session_fabric
