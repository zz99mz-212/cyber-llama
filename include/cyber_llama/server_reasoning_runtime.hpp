// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_reasoning_runtime; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (opt-in server wiring and runtime gate for the reasoning adapter).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// server_reasoning_runtime.hpp - opt-in production wiring of the R416 server
// reasoning adapter and the R295 request lifecycle / scheduler adapter into
// llama-server's HTTP request path.
//
// CLAIM BOUNDARY (read first):
//   Purely CLASSICAL CPU, deterministic composition of completed cyber-llama
//   modules. No quantum algorithm, device or speedup is claimed. The runtime
//   itself performs no model compute: it gates HTTP requests/responses and
//   mirrors admission/accounting. Whether the gate is actually on the live
//   path is proven only by the server integration smoke, never by this header.
//
// Default OFF:
//   With no CYBER_LLAMA_SERVER_REASONING* / CYBER_LLAMA_SERVER_SCHEDULER*
//   environment variables every method returns Allow and the caller keeps the
//   exact pre-existing code path (no adapter run, no header, no metric change
//   beyond the always-emitted zero gauges).
//
// Opt-in modes (CYBER_LLAMA_SERVER_REASONING):
//   unset/0/off   -> Off
//   audit         -> run the adapter; RED always fails closed, typed NODATA is
//                    recorded and does not alter the answer
//   enforce/1/on  -> run the adapter; any non-OK outcome fails closed
//
// Scheduler gate (CYBER_LLAMA_SERVER_SCHEDULER=1):
//   admission mirrors the server's own slot loop: submit -> tick -> admission.
//   A typed queue/gate rejection is surfaced to the caller (HTTP 429/503) and
//   completion/cancel are accounted back into the lifecycle controller. The
//   dispatch-time hook (admit_slot_launch) is consulted by the server slot
//   loop before a slot launches a task, so a thermal/lifecycle denial after
//   admission is enforced rather than mirrored. It does not replace the
//   server's scheduler.
//
// Evidence / verifier input (opt-in with the reasoning gate):
//   The HTTP request may carry typed `cyber_evidence` and `cyber_verification`
//   fields (parsed by tools/server/server-context.cpp). A configured evidence
//   corpus file (CYBER_LLAMA_SERVER_EVIDENCE_FILE, one document per line) is
//   additionally retrieved deterministically by token overlap with the prompt.
//   The merged evidence and the caller's verifier descriptors/observations
//   feed the adapter's Firewall / Verify / Attribute gates. In enforce mode a
//   request without both is fail-closed NODATA; the request pre-gate never
//   accepts an unverified answer, it only admits the input envelope, and the
//   response post-gate must produce a verified, grounded OK.
//
// Thermal telemetry (CYBER_LLAMA_SERVER_SCHEDULER_THERMAL=1):
//   amdgpu/k10temp hwmon sysfs is read per tick (CYBER_LLAMA_SERVER_HWMON_ROOT
//   overrides the root for tests). With no readable sensor the governor is
//   typed NODATA and admission is denied, never assumed cool.
//
// Invalid configuration is fail-closed: the feature stays "requested" but
// every gate returns the typed NODATA/RED config error, never a silent pass.
// -----------------------------------------------------------------------------

#include "cyber_llama/server_reasoning_adapter.hpp"
#include "cyber_llama/server_scheduler_adapter.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace server_wiring {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr const char * kReceiptSchema =
    "cyber-llama.server-wiring.receipt";
inline constexpr const char * kMetricPrefix = "cyber_llama_server_wiring_";

// Bounded defaults (env values outside these are typed config rejections).
inline constexpr uint32_t kHardMaxInFlight = 1024u;
inline constexpr size_t kHardMaxPromptBytes = 16u << 20u;
inline constexpr size_t kHardMaxResponseBytes = 4u << 20u;
inline constexpr size_t kDefaultMaxPromptBytes = 1u << 20u;
inline constexpr size_t kDefaultMaxResponseBytes = 256u << 10u;
inline constexpr size_t kStreamWindowBytes = 8192u;
inline constexpr size_t kMaxReceiptHistory = 128u;

// Evidence retrieval bounds (env/request values outside these are rejected).
inline constexpr uint32_t kDefaultRetrievalTopK = 4u;
inline constexpr uint32_t kHardMaxRetrievalTopK = 16u;
inline constexpr size_t kHardMaxEvidenceCorpusBytes = 4u << 20u;
inline constexpr size_t kHardMaxEvidenceCorpusDocs = 65536u;
inline constexpr size_t kDefaultHwmonRootMaxBytes = 4096u;

enum class Mode : uint32_t {
    Off     = 0,
    Audit   = 1,
    Enforce = 2,
};

const char * mode_name(Mode mode) noexcept;

// -----------------------------------------------------------------------------
// Typed configuration
// -----------------------------------------------------------------------------

struct Config {
    Mode mode = Mode::Off;
    bool scheduler_enabled = false;
    bool scan_response = true;

    // True when any CYBER_LLAMA_SERVER_* opt-in variable was present, even if
    // its value failed parsing. Keeps invalid configuration fail-closed
    // instead of silently falling back to the default-off path.
    bool requested = false;

    // Quiet-hours input supplied by the caller (the existing sleep-window
    // guard owns the actual request refusal; this mirrors it for admission).
    uint32_t local_hour = 12u;
    bool allow_quiet_hours = false;
    bool thermal_enforced = false;

    // Deterministic retrieval from a configured plain-text evidence corpus
    // (one document per line; empty lines and lines starting with '#' are
    // ignored). Empty path disables corpus retrieval.
    std::string evidence_corpus_file;
    uint32_t retrieval_top_k = kDefaultRetrievalTopK;
    // hwmon sysfs root for thermal/power telemetry (tests inject a fixture).
    std::string hwmon_root = "/sys/class/hwmon";

    server_reasoning::Route route = server_reasoning::Route::Auto;

    size_t max_prompt_bytes = kDefaultMaxPromptBytes;
    size_t max_response_bytes = kDefaultMaxResponseBytes;
    uint32_t max_in_flight = 128u;

    // Scheduler resource envelope (mirrors the server slot loop).
    uint32_t max_queue = 64u;
    uint32_t max_active_slots = 4u;
    uint64_t token_budget = 1ULL << 20u;
    uint64_t context_budget_tokens = 1ULL << 20u;
    uint64_t memory_free_bytes = 1ULL << 30u;
    uint64_t model_weights_bytes = 64ULL << 20u;
    uint64_t kv_bytes_per_token = 4096u;
    uint64_t compute_scratch_bytes_per_slot = 1ULL << 20u;

    // Typed validation (fail-closed). "OK" when valid.
    bool valid = true;
    std::string error = "OK";
    std::string sha256;
};

// Parses CYBER_LLAMA_SERVER_REASONING* / CYBER_LLAMA_SERVER_SCHEDULER*.
// `lookup` is injectable for tests; nullptr means std::getenv.
using EnvLookup = const char * (*)(const char *);
Config config_from_env(EnvLookup lookup = nullptr);
std::string config_sha256(const Config & config);

// -----------------------------------------------------------------------------
// Evidence / verifier input (caller-owned; typed, bounded)
// -----------------------------------------------------------------------------

// One request's evidence and independent-verifier material. The server parses
// it from the request body (`cyber_evidence` / `cyber_verification`) and the
// runtime may add corpus-retrieved evidence. The adapter, not this struct,
// decides whether the material actually verifies an answer.
struct EvidenceInput {
    std::vector<server_reasoning::EvidenceItem> evidence;
    server_reasoning::VerificationInput verification;

    bool has_evidence() const noexcept { return !evidence.empty(); }
    bool has_verifier() const noexcept {
        return !verification.descriptors.empty() &&
               !verification.policy.judge_id.empty() &&
               !verification.observations.empty();
    }
    bool complete() const noexcept {
        return has_evidence() && has_verifier();
    }
};

// -----------------------------------------------------------------------------
// Thermal / power telemetry (hwmon sysfs; typed absence when unreadable)
// -----------------------------------------------------------------------------

struct ThermalTelemetry {
    bool available = false;      // at least one temperature sensor readable
    bool gpu_available = false;   // amdgpu temp readable
    bool cpu_available = false;   // k10temp/coretemp temp readable
    bool power_available = false;
    double gpu_celsius = 0.0;
    double cpu_celsius = 0.0;
    double power_watts = 0.0;
    std::string source = "NODATA:no-hwmon";
    std::string status = "NODATA:thermal-unavailable";
};

// Reads amdgpu/k10temp (or coretemp) hwmon temp*_input and amdgpu
// power1_average/power1_input under `hwmon_root`. No sensor is never an
// assumed reading: the result stays typed NODATA.
ThermalTelemetry read_thermal_telemetry(const std::string & hwmon_root);

// -----------------------------------------------------------------------------
// Decisions and receipts
// -----------------------------------------------------------------------------

enum class DecisionKind : int32_t {
    Allow  = 0,
    NoData = 1,
    Red    = 2,
};

const char * decision_kind_name(DecisionKind kind) noexcept;

struct Decision {
    DecisionKind kind = DecisionKind::Allow;
    std::string reason = "OK:disabled";

    // Typed adapter outcome (status_token()) and sealed receipt digest.
    std::string adapter_status = "SKIPPED";
    std::string adapter_receipt_sha256;
    uint32_t cost_units = 0;

    // Typed scheduler outcome.
    std::string scheduler_status = "SKIPPED";
    uint64_t scheduler_id = 0;

    std::string receipt_json;
    std::string receipt_sha256;

    bool allowed() const noexcept { return kind == DecisionKind::Allow; }
};

// -----------------------------------------------------------------------------
// Metrics (monotonic counters; no prompt/model text)
// -----------------------------------------------------------------------------

struct Metrics {
    uint64_t requests = 0;
    uint64_t request_allow = 0;
    uint64_t request_nodata = 0;
    uint64_t request_red = 0;

    uint64_t responses = 0;
    uint64_t response_allow = 0;
    uint64_t response_nodata = 0;
    uint64_t response_red = 0;

    uint64_t stream_deltas = 0;
    uint64_t stream_red = 0;

    uint64_t adapter_runs = 0;
    uint64_t adapter_ok = 0;
    uint64_t adapter_nodata = 0;
    uint64_t adapter_red = 0;
    uint64_t adapter_cost_units = 0;

    uint64_t scheduler_submits = 0;
    uint64_t scheduler_accepted = 0;
    uint64_t scheduler_rejected = 0;
    uint64_t scheduler_dispatched = 0;
    uint64_t scheduler_completions = 0;
    uint64_t scheduler_cancellations = 0;

    uint64_t config_rejected = 0;
    uint64_t in_flight = 0;
    uint64_t in_flight_peak = 0;
    uint64_t receipts = 0;
    uint64_t receipts_truncated = 0;
    uint64_t tamper_detected = 0;

    // Evidence / verifier path.
    uint64_t evidence_items = 0;
    uint64_t evidence_retrieved = 0;
    uint64_t verifier_inputs = 0;

    // Per-task cancellation mapping.
    uint64_t task_cancels = 0;
    uint64_t task_cancel_mapped = 0;
    uint64_t task_cancel_unmapped = 0;

    // Slot-loop integration.
    uint64_t slot_launches = 0;
    uint64_t slot_unmapped = 0;
    uint64_t slot_admission_denials = 0;

    // Thermal telemetry.
    uint64_t thermal_readings = 0;
    uint64_t thermal_nodata = 0;
    uint64_t thermal_denials = 0;
    uint64_t thermal_temp_millicelsius = 0; // gauge, max of cpu/gpu
    uint64_t thermal_power_milliwatts = 0;  // gauge
};

// -----------------------------------------------------------------------------
// Runtime
// -----------------------------------------------------------------------------

class Runtime {
public:
    explicit Runtime(Config config = Config{});
    ~Runtime();
    Runtime(const Runtime &) = delete;
    Runtime & operator=(const Runtime &) = delete;

    const Config & config() const noexcept { return config_; }
    bool enabled() const noexcept { return config_.mode != Mode::Off; }
    // True whenever the feature was requested (valid or not). Callers use this
    // to keep invalid opt-in configuration on the fail-closed path.
    bool active() const noexcept {
        return config_.requested || config_.mode != Mode::Off ||
               config_.scheduler_enabled;
    }
    bool scheduler_enabled() const noexcept {
        return config_.scheduler_enabled;
    }
    bool started() const;

    // Must be called once after the model is loaded (monotonic ms).
    void start(uint64_t now_ms, const std::string & model_label);

    // Request pre-gate. prompt_text is the tokenized prompt rendered to text.
    // `input` carries optional caller evidence/verifier material. In enforce
    // mode a request without a complete EvidenceInput is fail-closed; with one
    // the gate admits the input envelope (firewall RED still blocks) and the
    // response post-gate must verify the actual answer.
    Decision on_request(uint64_t now_ns, uint64_t now_ms,
                        const std::string & request_id,
                        const std::string & prompt_text,
                        uint32_t prompt_tokens, uint32_t output_tokens,
                        int priority_class,
                        const EvidenceInput & input = EvidenceInput{});

    // Response post-gate for a final answer text. When `input` is empty the
    // evidence/verifier material recorded by on_request is reused.
    Decision on_response(uint64_t now_ns, uint64_t now_ms,
                         const std::string & request_id,
                         const std::string & model_text,
                         const EvidenceInput & input = EvidenceInput{});

    // Streaming delta firewall over a bounded rolling window. The full
    // adapter runs on the final non-stream text; this catches injection in
    // streamed deltas before they are forwarded.
    Decision on_stream_delta(uint64_t now_ns, uint64_t now_ms,
                             const std::string & request_id,
                             std::string_view delta);

    // Terminal accounting. success=false maps to a scheduler cancellation.
    void on_complete(uint64_t now_ns, uint64_t now_ms,
                     const std::string & request_id, bool success);
    void on_cancel(uint64_t now_ns, uint64_t now_ms,
                   const std::string & request_id);

    // Maps a server task id (SERVER_TASK_TYPE_CANCEL id_target) onto the HTTP
    // request id it belongs to. Bounded; the oldest entry is dropped.
    void bind_task(int32_t task_id, const std::string & request_id);
    void on_task_cancel(uint64_t now_ns, uint64_t now_ms, int32_t task_id);

    // Dispatch-time hook consulted by the server slot loop before launching a
    // task. Returns false (typed `why`) when the scheduler's thermal/lifecycle
    // gate denies after the request was admitted. Unbound tasks (CLI/internal)
    // are never policed here and return true.
    bool admit_slot_launch(uint64_t now_ns, uint64_t now_ms, int32_t task_id,
                           int32_t slot_id, std::string & why);
    // Slot binding accounting after a successful launch (real slot id).
    void on_task_launch(int32_t task_id, int32_t slot_id);

    ThermalTelemetry thermal_telemetry() const;

    // Drain + shutdown accounting at server termination (idempotent).
    void shutdown(uint64_t now_ns, uint64_t now_ms);

    Metrics metrics() const;
    std::string render_metrics(
        std::string_view prefix = kMetricPrefix) const;
    std::string last_receipt_json() const;

    // Independent check of every retained receipt's payload digest.
    // Returns "OK" or "RED:tamper-receipt".
    std::string verify_receipts() const;

private:
    struct InFlight {
        uint64_t scheduler_id = 0;
        bool scheduler_active = false;
        std::string stream_window;
        std::string last_adapter_receipt;
        std::string prompt_text;
        EvidenceInput input;
        bool canceled = false;
        int32_t slot_id = -1;
    };

    Decision make_decision_locked(const std::string & request_id,
                                  const std::string & phase,
                                  DecisionKind kind,
                                  const std::string & reason,
                                  const std::string & adapter_status,
                                  const std::string & adapter_receipt,
                                  uint32_t cost_units,
                                  const std::string & scheduler_status,
                                  uint64_t scheduler_id);
    void append_receipt_locked(const std::string & receipt_json);
    Decision run_adapter_locked(const std::string & request_id,
                                const std::string & phase,
                                server_reasoning::Request & request,
                                bool block_on_nodata,
                                bool preflight = false);
    bool ensure_scheduler_locked(uint64_t now_ns, uint64_t now_ms);
    void clamp_now_locked(uint64_t & now_ns, uint64_t & now_ms);
    void refresh_thermal_locked(uint64_t now_ms,
                                server_sched::ThermalTickInput & out);
    std::vector<server_reasoning::EvidenceItem> retrieve_locked(
        const std::string & prompt_text) const;
    void load_evidence_corpus_locked();

    Config config_;
    mutable std::mutex mutex_;

    server_reasoning::ServerReasoningAdapter reasoning_;
    std::unique_ptr<server_sched::ServerSchedulerAdapter> scheduler_;
    bool started_ = false;
    std::string model_label_;

    std::map<std::string, InFlight> in_flight_;
    // task id -> HTTP request id (bounded FIFO eviction).
    std::map<int32_t, std::string> task_to_request_;
    std::vector<int32_t> task_order_;

    // Retrieval corpus: stable id + document text, file order preserved.
    std::vector<server_reasoning::EvidenceItem> corpus_;

    ThermalTelemetry thermal_;

    // Monotonic timestamp sequence handed to the scheduler adapter. HTTP
    // threads and the slot loop serialize on mutex_, but they sample the
    // clock before locking, so the runtime clamps to keep the sequence
    // nondecreasing (a regression is a typed scheduler rejection).
    uint64_t last_now_ns_ = 0;
    uint64_t last_now_ms_ = 0;

    Metrics metrics_{};
    std::vector<std::string> receipt_history_;
    std::string last_receipt_json_ = "{}";
};

} // namespace server_wiring
} // namespace cyber_llama
