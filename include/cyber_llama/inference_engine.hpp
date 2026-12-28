#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic unified inference engine integration prototype
// (R274, cyber-llama).
//
// Purely CLASSICAL CPU code (C++17 standard library only). No quantum
// algorithm, quantum speedup, accelerator or live-model quality claim is made.
//
// Purpose: one production-facing request/response interface that composes the
// completed cyber-llama prototypes behind a single engine:
//
//   model_adapter      -- chat-template rendering, tokenization, context budget
//   decode_stack       -- grammar mask + logit pipeline + sampling per token
//                         (which itself composes grammar_guard, logit_pipeline
//                         and sampling_policy)
//   kv_delta_codec     -- KV block compression / lossless fallback + horizon
//   runtime_profiles   -- layered profile resolution, codec + sampling policy,
//                         quiet-hours (sleep) gate, loop mode/params
//   looped_transformer -- loop modes 0..5, core bounds, commit plan, adaptive
//                         per-token depth, pass alpha and KV budget telemetry
//   lifecycle          -- readiness, dependency health (thermal), admission
//   metrics            -- bounded process-local counters / exposition
//   knowledge_router   -- OPTIONAL evidence routing + grounded answer policy
//   multi_hop          -- OPTIONAL latent hop controller with guards + receipt
//   full_weight_multihop_stage -- OPTIONAL full-weight multi-hop/loop staging:
//                         hop compilation, shard/resource planning, weight
//                         mobilization, final-pass-only commit, loop-KV shadow
//                         invariants, working-memory carry and the native
//                         reasoning/verification gate, with matched controls
//   workspace_reasoning -- OPTIONAL rights-gated workspace knowledge ingestion,
//                         native reasoning-mode routing/verification and a
//                         fail-closed web-search seam
//
// A caller supplies a synthetic local model backend callback that returns
// next-token logits (and optionally one KV row) -- no weights are loaded here.
// The engine orchestrates prompt rendering/tokenization/budgeting, per-token
// decoding, KV horizon compression, optional evidence / hop stages, lifecycle
// and thermal / sleep gates, metrics and a deterministic SHA-256 receipt.
//
// Fail-closed policy: every rejection is typed and carries no fabricated
// answer. `text` and `tokens` are empty unless the request truly succeeded.
//   NODATA:<reason> -- valid input, required data / capability / gate absent
//   RED:<reason>    -- malformed, over budget, tampered or verifier-rejected
//
// Determinism: identical engine config + request + backend produce identical
// tokens and receipt SHA-256. verify_receipt() detects any receipt-field,
// canonical-JSON or digest tamper.
//
// Production wiring seam (not wired here): the server/context loop owns the
// real model backend, KV arena and scheduler; it can call InferenceEngine::
// generate() per request and stream events through Hooks::stream, while the
// lifecycle controller is driven by the server's dependency probes. The
// workspace stage is opt-in (`enable_workspace`) and never opens a source root
// that workspace_distill::SourceRegistry did not classify exportable.
//
// SYNTHETIC: the accompanying test uses hand-built vocabularies, logits and KV
// rows. A green unit test is not a production model-quality claim.
// -----------------------------------------------------------------------------

#include "cyber_llama/chat_template.hpp"
#include "cyber_llama/decode_stack.hpp"
#include "cyber_llama/full_weight_multihop_stage.hpp"
#include "cyber_llama/knowledge_router.hpp"
#include "cyber_llama/kv_delta_codec.hpp"
#include "cyber_llama/lifecycle.hpp"
#include "cyber_llama/looped_transformer.hpp"
#include "cyber_llama/metrics.hpp"
#include "cyber_llama/model_adapter.hpp"
#include "cyber_llama/multi_hop.hpp"
#include "cyber_llama/runtime_profiles.hpp"
#include "cyber_llama/sampling_policy.hpp"
#include "cyber_llama/workspace_reasoning.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace inference {

inline constexpr uint32_t kInferenceEngineVersion = 3u;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Honest scope statement for audits / receipts.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

enum class Kind : int32_t {
    Ok     = 0,
    NoData = 1,
    Red    = 2,
};

enum class Code : int32_t {
    Ok = 0,

    // Typed absence: valid input, required data / capability / gate absent.
    NoDataNotLoaded              = 1,
    NoDataMissingBackend         = 2,
    NoDataMissingAdapter         = 3,
    NoDataMissingVocabulary      = 4,
    NoDataMissingProfile         = 5,
    NoDataCancelled              = 6,
    NoDataSleepGate              = 7,
    NoDataThermalGate            = 8,
    NoDataLifecycle              = 9,
    NoDataMissingVerifier        = 10,
    NoDataVerifierNoData         = 11,
    NoDataMissingEvidenceAdapter = 12,
    NoDataNoEvidence             = 13,
    NoDataEvidenceConflict       = 14,
    NoDataMissingHopExecutor     = 15,
    NoDataHopRejected            = 16,
    NoDataEmptySupport           = 17,
    NoDataStepBudget             = 18,
    NoDataGrammarIncomplete      = 19,
    NoDataEmptyOutput            = 20,
    NoDataMetricsUnavailable     = 21,
    NoDataDecode                 = 22,
    NoDataLoopUnsupported        = 23,
    NoDataLoopRejected           = 24,
    NoDataWorkspaceSources       = 25,
    NoDataWorkspaceRights        = 26,
    NoDataWorkspaceIndex         = 27,
    NoDataWorkspaceEvidence      = 28,
    NoDataWorkspaceMode          = 29,
    NoDataWebDisabled            = 30,
    NoDataWebUnavailable         = 31,
    NoDataWebDenied              = 32,
    NoDataWorkspaceReasoner      = 33,
    NoDataWorkspaceVerifier      = 34,
    NoDataFullWeightPlan         = 35,
    NoDataFullWeightShard        = 36,
    NoDataFullWeightResource     = 37,
    NoDataFullWeightBudget       = 38,
    NoDataFullWeightReasoning    = 39,
    NoDataFullWeightLoopKv       = 40,
    NoDataFullWeightWorkingMemory = 41,
    NoDataFullWeightQuietHours   = 42,

    // Rejection: malformed, over budget, tampered or failed verification.
    RedInvalidRequest    = 100,
    RedOverBudget        = 101,
    RedAdapter           = 102,
    RedDecode            = 103,
    RedBackend           = 104,
    RedKvCodec           = 105,
    RedVerifierRejected  = 106,
    RedEvidence          = 107,
    RedLifecycle         = 108,
    RedProfile           = 109,
    RedMetricsUnavailable = 110,
    RedTamper            = 111,
    RedLoopConfig        = 112,
    RedLoopKvBudget      = 113,
    RedWorkspaceRights   = 114,
    RedWorkspaceDataset  = 115,
    RedWorkspaceReasoner = 116,
    RedWorkspaceWeb      = 117,
    RedWorkspaceHook     = 118,
    RedWorkspaceTamper   = 119,
    RedFullWeightConfig  = 120,
    RedFullWeightVram    = 121,
    RedFullWeightKv      = 122,
    RedFullWeightTamper  = 123,
    RedFullWeightCommit  = 124,
    RedFullWeightVerifier = 125,
    RedFullWeightReasoning = 126,
    RedFullWeightJudge   = 127,
    RedFullWeightBudget  = 128,
};

Kind code_kind(Code code) noexcept;
// Stable typed token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * code_reason(Code code) noexcept;

// ---------------------------------------------------------------------------
// Streaming + backend callback seams
// ---------------------------------------------------------------------------

struct StreamEvent {
    enum class Kind : uint8_t { Token = 0, Stop = 1, Warning = 2, Done = 3 };

    Kind        kind = Kind::Token;
    uint32_t    token = 0;
    int32_t     step = 0;
    std::string text;
    std::string reason;
};

// Return false to cancel the stream (the request then fails closed with
// NODATA:cancelled). Events are also recorded in the response for replay.
using StreamFn = std::function<bool(const StreamEvent &)>;

// Per-token loop hint handed to the backend callback. `active` is false (and
// core_evaluations == 0) whenever the resolved loop mode is OFF, n_loops <= 1,
// the architecture is not loop-capable, or the core bounds are invalid -- the
// backend then performs the ordinary single core traversal. Field values are
// already resolved/validated by the engine; the backend must not re-clamp them
// silently. Classical CPU numeric integration only: no quantum or speedup claim.
struct LoopStepHint {
    bool     active = false;
    int32_t  mode = 0;              // loop::LoopMode value 0..5
    int32_t  n_loops = 1;           // effective depth for this token
    int32_t  configured_loops = 1;  // resolved maximum from profile/request
    int32_t  core_start = 0;        // resolved core layer range [start, end)
    int32_t  core_end = 0;
    uint64_t core_evaluations = 0;  // loop::total_core_evaluations(mode, n_loops)
    float    alpha_0 = 0.35f;
    float    decay_gamma = 0.65f;
    bool     adaptive_depth = false;
    bool     norm_match = true;
    bool     hybrid_attn_only = true;
};

struct BackendStepInput {
    uint32_t                    step = 0;
    const std::vector<uint32_t> * context = nullptr; // prompt + generated
    const std::string         * text_prefix = nullptr;
    int32_t                     n_vocab = 0;
    // Optional loop hint for this token. Null when the loop layer is inactive
    // and was never configured, so the default-off path is unchanged.
    const LoopStepHint        * loop = nullptr;
    // Optional latent workspace produced by the opt-in full-weight multi-hop
    // stage (the controller's sealed final state). Null when the stage is off
    // or produced no state. A production backend may consume it as a soft
    // prefix / latent carry; the synthetic backend ignores it.
    const std::vector<float>   * full_weight_state = nullptr;
};

struct BackendStepOutput {
    // Exactly n_vocab finite-or--INFINITY logits. Size mismatch is RED.
    std::vector<float> logits;
    // Optional KV row (row width is inferred from the first non-empty row).
    std::vector<float> kv_row;
    bool               stop = false;
};

// Synthetic local model backend: returns false on failure. It never loads
// weights; a production server would adapt its context here.
using BackendFn = std::function<bool(const BackendStepInput &,
                                    BackendStepOutput &)>;

enum class VerifyVerdict : uint8_t {
    Supported = 0,
    Rejected  = 1,
    NoData    = 2,
};

using VerifierFn = std::function<VerifyVerdict(const std::string & answer,
                                              std::string & detail)>;

// ---------------------------------------------------------------------------
// Simulated loop execution seam
// ---------------------------------------------------------------------------

// The engine owns depth selection, commit-plan construction, eval accounting
// and receipt chaining. A caller may install a loop executor to simulate the
// per-token core work (for example a synthetic fixed-point iteration) without
// loading weights. The executor receives the already-validated config plus the
// deterministic commit plan for the token and may only accept/reject or return
// a depth inside the resolved [min_loops, max_loops] window. It must not claim
// more core evaluations than loop::total_core_evaluations(mode, n_loops).
struct LoopExecutionInput {
    loop::LoopConfig                 config;
    int32_t                          step = 0;
    int32_t                          token = 0; // last context token
    int32_t                          history_length = 0;
    double                           prev_entropy = 0.0;
    double                           prev_flatness = 0.0;
    double                           prev_margin = 0.0;
    int32_t                          min_loops = 1;
    int32_t                          max_loops = 1;
    std::vector<loop::LoopCommitStep> commit_plan;
};

struct LoopExecutionOutput {
    bool        accepted = true;
    int32_t     n_loops = 1;        // 0 -> keep the engine-selected depth
    uint64_t    core_evaluations = 0; // 0 -> derive from n_loops
    std::string receipt_sha256 = "none";
};

// Return false (or set accepted=false) to fail the request closed with a typed
// NODATA reason. An out-of-window depth or an inflated eval count is RED.
using LoopExecutorFn =
        std::function<bool(const LoopExecutionInput &, LoopExecutionOutput &)>;

struct Hooks {
    BackendFn                    backend;
    StreamFn                     stream;
    VerifierFn                   verifier;
    multi_hop::HopExecutor       hop_executor;
    multi_hop::SignalEvaluator   hop_signals;
    LoopExecutorFn              loop_executor;
    // Full-weight multi-hop stage seams (independent controller verifier and
    // an optional reasoning-gate runner). Only consulted when the request
    // opts in with enable_full_weight.
    fwmh::StageHooks            full_weight_hooks;
    // Workspace-native reasoning seams (evidence / citation policy and the
    // untrusted web-search provider). Only consulted when the request opts in.
    workspace::ReasoningHooks   workspace_hooks;
};

// ---------------------------------------------------------------------------
// Engine configuration
// ---------------------------------------------------------------------------

// Loop capability/policy owned by the engine (not by a single request).
struct LoopEngineConfig {
    // The loaded architecture has a native loop core. Default false: any
    // non-OFF mode then fails closed NODATA:loop-unsupported instead of
    // pretending the synthetic adapter can loop.
    bool    native_supported = false;
    // Core geometry. 0 -> adapter model n_layer.
    int32_t n_layer = 0;
    // KV sharing policy for loop memory telemetry: shared (O(1) depth) or
    // unshared (base * n_loops). The hard ratio stays kLoopKvMaxRatio.
    bool    kv_shared = true;
};

struct EngineConfig {
    // Adapter: model metadata, vocabulary, template binding, context budget.
    model_adapter::AdapterSpec adapter;

    // Layered runtime profile source (empty document resolves "default").
    runtime_profiles::Document profile_document;
    runtime_profiles::ResolveInputs profile_inputs;

    lifecycle::Config      lifecycle;
    metrics::RegistryConfig metrics;

    Hooks hooks;
    LoopEngineConfig loop;

    uint32_t default_max_new_tokens = 8;
    uint32_t hard_max_new_tokens    = 256;
    uint32_t context_budget_tokens  = 0; // 0 -> adapter-derived budget
    uint32_t kv_horizon_rows      = 4; // hot KV rows before a codec flush
    uint32_t kv_max_row_width     = 4096;
};

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

// Typed loop overrides. Every field is optional: unset fields keep the value
// resolved from the layered runtime profile (request_patch already outranks the
// profile document). Request loop fields outrank the resolved profile settings.
// A typed mode != 0 implies enabled unless `enabled` is explicitly false.
struct LoopRequest {
    std::optional<bool>    enabled;
    std::optional<int32_t> mode;       // loop::LoopMode 0..5
    std::optional<int32_t> n_loops;    // [1, 8]
    std::optional<int32_t> core_start; // -1 default split, or explicit
    std::optional<int32_t> core_end;
    std::optional<float>   alpha_0;    // [0.01, 1]
    std::optional<float>   decay_gamma; // [0.01, 1]
    std::optional<bool>    norm_match;
    std::optional<bool>    hybrid_attn_only;
    std::optional<bool>    adaptive_depth;
    std::optional<int32_t> min_loops;  // adaptive floor [1, n_loops]
    std::optional<int32_t> max_loops;  // adaptive ceiling [min_loops, n_loops]
    std::optional<double>  max_kv_ratio; // [1.0, runtime_profiles::kHardMaxKvRatio]
    std::optional<bool>    kv_shared;
};

// Opt-in workspace knowledge + native reasoning stage. The index is either
// built from rights-classified roots or supplied prebuilt by the host; only
// exportable sources are ever opened. `query` empty -> the last user message.
struct WorkspaceRequest {
    std::vector<distill::SourceRootSpec> roots;
    workspace::IndexConfig index_config;
    // Host-owned index (e.g. built once at startup). Takes precedence over
    // `roots`; its digest is re-verified on every request.
    std::shared_ptr<const workspace::WorkspaceIndex> prebuilt_index;

    std::string query;
    uint32_t max_evidence = 4;
    uint32_t max_evidence_bytes = 4096;
    bool inject_evidence_context = true;

    // Native reasoning-mode routing / verification of the generated answer.
    workspace::ReasoningRequest reasoning;

    // Standalone web seam. When enabled the policy and provider are validated
    // even before the reasoner asks for a web evidence span.
    bool web_enabled = false;
    std::string web_query;
    workspace::WebPolicy web_policy;
};

struct Request {
    std::string request_id = "req";
    std::vector<chat_template::Message> messages;
    std::vector<chat_template::ToolDef> tools;

    uint32_t max_new_tokens      = 0; // 0 -> engine default
    uint32_t context_budget_tokens = 0; // 0 -> engine config / adapter
    uint32_t output_reserve_tokens = 0;

    bool stream = false;
    bool cancel = false;

    // Empty -> sampling derived from the resolved runtime profile.
    std::optional<sampling_policy::PolicyConfig> sampling;
    std::vector<logit_pipeline::StageConfig>     logit_stages;

    // Grammar mask is enabled iff a schema is present.
    std::optional<grammar_guard::Schema> grammar_schema;

    // KV policy. row_width is derived from the backend row; base/min/max bits
    // are selected by the resolved profile's inference.kv_cache_type.
    kvdelta::KvDeltaConfig kv;
    bool                   enable_kv = true;

    std::string               profile_name;
    runtime_profiles::Patch  profile_patch;

    // Typed loop overrides (nullopt -> profile-resolved loop settings).
    std::optional<LoopRequest> loop;

    int      local_hour = 12; // quiet-hours (sleep) gate
    uint64_t now_ms     = 0;  // logical clock for lifecycle

    // OPTIONAL evidence stage (knowledge_router).
    bool                         enable_knowledge = false;
    std::string                  question;
    std::vector<knowledge::AdapterSpec> evidence_adapters;
    knowledge::RouterConfig     evidence_config;
    knowledge::AnswerPolicy     answer_policy;

    // OPTIONAL latent multi-hop stage (multi_hop).
    bool                        enable_multi_hop = false;
    multi_hop::MultiHopConfig   hop_config;
    multi_hop::LatentWorkspace  hop_input;

    // OPTIONAL full-weight multi-hop/loop stage (fwmh adapter). When enabled the
    // engine compiles hops, plans shards/resources/mobilization, runs the
    // controller with matched controls, enforces the loop-KV shadow invariants,
    // carries the final workspace into working memory, applies the native
    // reasoning/verification gate and seals every sub-receipt into the
    // response receipt. The controller's sealed final state is handed to the
    // backend as BackendStepInput::full_weight_state.
    bool               enable_full_weight = false;
    fwmh::StageRequest full_weight;

    // OPTIONAL workspace knowledge + native reasoning stage.
    bool             enable_workspace = false;
    WorkspaceRequest workspace;

    bool require_verifier = false;
};

// ---------------------------------------------------------------------------
// Response views
// ---------------------------------------------------------------------------

struct KvView {
    std::string policy = "none"; // profile inference.kv_cache_type or "disabled"
    uint8_t     bits = 0;
    uint32_t    rows = 0;
    uint32_t    flushes = 0;
    uint32_t    hot_rows = 0;
    uint32_t    horizon_rows = 0;
    uint32_t    horizon_dropped = 0;
    uint64_t    raw_bytes = 0;
    uint64_t    wire_bytes = 0;
    double      memory_ratio = 1.0;
    double      rel_frobenius_error = 0.0;
    bool        lossless = true;
    std::string wire_sha256 = "none";
};

struct MetricsView {
    std::string reason = "OBSERVED";
    uint64_t requests = 0;
    uint64_t ok = 0;
    uint64_t nodata = 0;
    uint64_t red = 0;
    uint64_t tokens = 0;
    uint64_t kv_flushes = 0;
    uint64_t kv_wire_bytes = 0;
    uint64_t cancelled = 0;
    uint64_t verifier_rejections = 0;
    uint64_t evidence_routes = 0;
    uint64_t hop_runs = 0;
    uint64_t loop_runs = 0;
    uint64_t loop_core_evaluations = 0;
    uint64_t loop_depth_tokens = 0;
    uint64_t loop_rejections = 0;
    uint64_t workspace_routes = 0;
    uint64_t workspace_reasoning = 0;
    uint64_t workspace_rejections = 0;
    uint64_t web_requests = 0;
    std::string prometheus;
    std::string json;
};

struct Receipt {
    uint32_t version = kInferenceEngineVersion;
    std::string request_id;
    std::string status; // "OK" or the typed NODATA/RED reason

    std::string adapter_sha256 = "none";
    std::string profile_receipt_sha256 = "none";
    std::string config_sha256 = "none";
    std::string prompt_sha256 = "none";
    std::string tokens_sha256 = "none";
    std::string output_sha256 = "none";
    std::string decode_last_receipt_sha256 = "none";
    std::string kv_receipt_sha256 = "none";
    std::string hop_receipt_sha256 = "none";
    std::string evidence_digest = "none";
    std::string verifier_token = "none";

    // Workspace stage telemetry. Defaults mean "no workspace work claimed".
    std::string workspace_index_sha256 = "none";
    std::string workspace_manifest_sha256 = "none";
    std::string workspace_reasoning_receipt_sha256 = "none";
    std::string workspace_route = "none";
    std::string workspace_web_digest = "none";
    std::string workspace_view_sha256 = "none";

    // Loop telemetry. Defaults are the OFF control: no loop work was claimed.
    std::string loop_mode = "off";
    int32_t     loop_n_loops = 0;
    uint64_t    loop_core_evaluations = 0;
    std::string loop_receipt_sha256 = "none";

    // Full-weight multi-hop stage telemetry. Defaults mean "no stage work
    // claimed"; every value is a sealed sub-receipt digest.
    std::string full_weight_stage_sha256 = "none";
    std::string full_weight_status = "NODATA:disabled";
    std::string full_weight_hop_plan_sha256 = "none";
    std::string full_weight_shard_plan_sha256 = "none";
    std::string full_weight_mobilization_sha256 = "none";
    std::string full_weight_controller_sha256 = "none";
    std::string full_weight_control_verdict = "none";
    std::string full_weight_loop_kv_sha256 = "none";
    std::string full_weight_working_memory_sha256 = "none";
    std::string full_weight_reasoning_sha256 = "none";
    std::string full_weight_commit = "none";

    std::string canonical_json;
    std::string receipt_sha256;
};

// Recomputes the canonical JSON and SHA-256 from the receipt fields. Returns
// false with reason "RED:tamper" when a field, the canonical text or the
// digest was mutated. This detects accidental / in-prototype tampering; an
// adversary who re-seals every field is outside the prototype's threat model.
bool verify_receipt(const Receipt & receipt, std::string * reason = nullptr);

// Resolved loop view for one request. `active` is the production predicate:
// enabled && mode != OFF && n_loops > 1 && native loop arch && valid bounds.
// When inactive, mode/n_loops still report what was resolved and
// core_evaluations is 0 (no loop work claimed).
struct LoopView {
    bool        configured = false;
    bool        active = false;
    std::string mode = "off"; // canonical: off|anchored_banach_core|...
    int32_t     mode_value = 0;
    int32_t     n_loops = 1;        // configured depth
    int32_t     min_loops = 1;      // adaptive window
    int32_t     max_loops = 1;
    int32_t     core_start = 0;
    int32_t     core_end = 0;
    float       alpha_0 = 0.35f;
    float       decay_gamma = 0.65f;
    bool        norm_match = true;
    bool        hybrid_attn_only = true;
    bool        adaptive_depth = false;
    bool        kv_shared = true;

    uint64_t    core_evaluations = 0; // summed over generated tokens
    uint64_t    max_token_evaluations = 0;
    int32_t     depth_tokens = 0;     // tokens with effective depth > 1
    int32_t     max_depth_used = 0;

    double      kv_ratio = 1.0;
    double      kv_max_ratio = loop::kLoopKvMaxRatio;
    bool        kv_within_budget = true;
    std::string kv_reason = "OK";

    std::string receipt_sha256 = "none";
};

// Opt-in workspace stage telemetry. Every default is a typed absence: an
// untouched engine never claims workspace knowledge or reasoning.
struct WorkspaceView {
    bool enabled = false;
    bool index_ready = false;
    std::string index_sha256 = "none";
    std::string manifest_sha256 = "none";
    std::string dataset_receipt_sha256 = "none";
    std::string dataset_status = "NODATA:not-run";
    std::string dataset_verify = "NODATA:not-run";
    uint32_t sources_total = 0;
    uint32_t sources_accepted = 0;
    uint32_t sources_denied = 0;
    uint32_t files_indexed = 0;
    uint32_t chunks = 0;
    uint32_t duplicates = 0;
    uint32_t evidence_retrieved = 0;
    uint32_t evidence_injected = 0;
    std::string context_receipt_sha256 = "none";
    uint32_t context_spans = 0;
    uint32_t context_spilled = 0;
    std::vector<std::string> citations;
    std::vector<std::string> nodata;
    std::string query_sha256 = "none";
    std::string retrieval_digest = "none";

    std::string route = "none";
    std::string route_reason;
    std::string reasoning_mode = "none";
    std::string reasoning_status = "NODATA:disabled";
    std::string reasoning_receipt_sha256 = "none";
    std::string reasoning_input_sha256 = "none";
    std::string reasoning_outcome_sha256 = "none";
    std::string answer_class = "none";
    std::string control = "none";
    bool verified = false;
    bool grounded = false;
    uint32_t evidence_requests = 0;
    uint32_t proof_steps = 0;
    uint32_t rules_fired = 0;
    uint32_t web_requests = 0;
    std::string web_status = "NODATA:disabled";
    std::string web_digest = "none";

    std::string canonical_json;
    std::string view_sha256 = "none";
};

// Opt-in full-weight multi-hop stage telemetry. Every default is a typed
// absence: an untouched engine never claims full-weight work.
struct FullWeightView {
    bool enabled = false;
    std::string status = "NODATA:disabled";
    std::string stage_digest = "none";
    std::string hop_plan_digest = "none";
    std::string shard_plan_sha256 = "none";
    std::string mobilization_digest = "none";
    std::string controller_receipt_sha256 = "none";
    std::string control_verdict = "none";
    std::string loop_kv_receipt_sha256 = "none";
    std::string working_memory_receipt_sha256 = "none";
    std::string reasoning_receipt_sha256 = "none";
    std::string reasoning_verifier_sha256 = "none";
    bool        final_pass_commit = false;
    uint32_t    commit_pass = 0;
    uint32_t    passes_executed = 0;
    uint32_t    hops_executed = 0;
    uint32_t    layer_evals = 0;
    double      kv_ratio = 1.0;
    bool        verifier_independent = false;
    // Per-loop adapter bank telemetry (the OFF control is a typed absence and
    // is omitted from the canonical view, so default-off digests are stable).
    std::string adapter_status = "NODATA:disabled";
    std::string adapter_bank_sha256 = "none";
    uint32_t    adapter_passes_applied = 0;

    std::string canonical_json;
    std::string view_sha256 = "none";
};

struct Response {
    Code        code = Code::NoDataNotLoaded;
    std::string reason = "NODATA:not-loaded";
    std::string detail;
    std::string request_id;

    // Empty unless the request succeeded (fail closed).
    std::string          text;
    std::vector<uint32_t> tokens;

    std::vector<StreamEvent> events;
    KvView                   kv;
    LoopView                 loop;
    WorkspaceView            workspace;
    FullWeightView           full_weight;
    MetricsView              metrics;
    Receipt                  receipt;

    // Optional stages (populated only when requested and successful).
    std::string                    evidence_answer;
    knowledge::EpistemicClass      evidence_class = knowledge::EpistemicClass::NoData;
    std::vector<std::string>       citations;
    std::string                    verification = "not-requested";
    multi_hop::MultiHopReceipt     hop;

    bool ok() const noexcept { return code == Code::Ok; }
};

struct HealthView {
    Code        code = Code::NoDataNotLoaded;
    std::string reason = "NODATA:not-loaded";

    bool loaded = false;
    bool ready = false;
    bool thermal_ok = false;
    bool sleep_allowed = false;
    bool deps_healthy = false;

    std::string state = "unloaded";
    std::string adapter_sha256 = "none";
    std::string adapter_warning;
    std::string profile_receipt_sha256 = "none";
    std::string config_sha256 = "none";
    std::string sleep_token = "NODATA:not-evaluated";

    std::vector<std::pair<std::string, std::string>> dependencies;
    metrics::CatalogCheck metrics_catalog;
};

// ---------------------------------------------------------------------------
// InferenceEngine
// ---------------------------------------------------------------------------

class InferenceEngine {
public:
    InferenceEngine() = default;
    explicit InferenceEngine(const EngineConfig & config);

    // Validates and atomically installs the configuration (adapter, profile,
    // metrics registry, lifecycle controller). On failure nothing is loaded.
    Code load(const EngineConfig & config);

    bool loaded() const noexcept { return loaded_; }

    // Dependency probes feed the lifecycle controller (thermal gate lives on
    // GpuThermal). `start` performs Starting -> Ready once deps are healthy.
    Code report_dependency(lifecycle::Dependency dependency,
                           lifecycle::HealthStatus status,
                           const std::string & reason,
                           uint64_t now_ms);
    Code start(uint64_t now_ms);

    // Dashboard: lifecycle state, dependency health, thermal, sleep gate and
    // metrics catalog check.
    Code health(HealthView & out, int local_hour = 12);

    // The unified request path.
    Response generate(const Request & request);

    // Current resolved profile (engine load profile, before request layers).
    Code profile(runtime_profiles::ResolvedProfile & out) const;

    // Deterministic metrics snapshot + Prometheus / JSON exposition.
    MetricsView metrics() const;

    const std::string & config_sha256() const noexcept { return config_sha256_; }
    const model_adapter::ModelAdapter & adapter() const noexcept { return adapter_; }

    lifecycle::LifecycleController & lifecycle() noexcept { return lifecycle_; }
    const lifecycle::LifecycleController & lifecycle() const noexcept {
        return lifecycle_;
    }

private:
    Response generate_impl(const Request & request);
    void     finalize(const Request & request, Response & response);
    std::string compute_config_sha256(const EngineConfig & config) const;

    EngineConfig                     config_;
    model_adapter::ModelAdapter      adapter_;
    runtime_profiles::ResolvedProfile profile_;
    lifecycle::LifecycleController   lifecycle_;
    std::unique_ptr<metrics::Registry> registry_;
    std::string                      config_sha256_ = "none";
    std::string                      adapter_warning_;
    bool                             loaded_ = false;
};

} // namespace inference
} // namespace cyber_llama
