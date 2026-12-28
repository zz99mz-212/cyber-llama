// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_weight_loop_controller; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (R408 full-weight multi-hop/loop orchestrator design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// full_weight_loop_controller.hpp - deterministic full-weight multi-hop + loop
// orchestrator prototype (R408, Plan 48 integration; clean-room C++17).
//
// SCOPE / CLAIM BOUNDARY (read first)
// -----------------------------------
// Purely CLASSICAL CPU, deterministic, single-threaded C++17 prototype. It owns
// no threads, performs no I/O, reads no wall clock, loads no real model and
// touches neither llama.cpp/ggml, the llama graph, the server nor the C ABI.
// There is NO quantum algorithm, quantum speedup, physical-spacetime claim or
// live-model accuracy/throughput claim. All fixtures and shards are SYNTHETIC
// metadata; latency is an explicitly labelled deterministic proxy in synthetic
// microseconds, not a measurement.
//
// What this composes
// ------------------
// Given a model layer/hop plan and synthetic weight shard/cache availability:
//   * schedules layer/hop execution across loop passes and per-hop/per-pass
//     modes (Banach, Anchored, Heun/RK2, Accelerated);
//   * mobilizes missing layer shards on demand under a hard VRAM budget with
//     deterministic look-ahead prefetch and deterministic LRU eviction, or the
//     matched no-mobilization control (eager all-resident);
//   * enforces the Plan 48/42 KV invariant per hop and across loop passes with
//     a compressed shadow-KV bus: (base + extra + compressed shadow)/base <=
//     1.25 (hard ceiling), reporting final-pass staging separately;
//   * commits recurrent/hybrid state only after the final pass and only when
//     halt and verifier gates pass (post_commit_mutations stays 0);
//   * fails closed with typed "OK", "NODATA:<reason>" or "RED:<reason>" on
//     missing plan/shard/weights, VRAM or KV over-budget, non-finite input or
//     output, unsafe commit, verifier absence/rejection, budget exhaustion,
//     non-convergence and tamper;
//   * binds every receipt (success or typed refusal) to a canonical text body
//     and clean-room SHA-256 that can be independently verified.
//
// Matched controls
// ----------------
// run_control()/run_comparison() run the same request under:
//   FullController      on-demand mobilization + prefetch + loop plan
//   NaiveNoMobilization eager all-resident (no eviction/prefetch/on-demand)
//   NoLoop              full hops, single pass
//   SingleHop           first hop only, single pass
//   NoPrefetch          on-demand mobilization without look-ahead prefetch
//
// Adapter bank seam (opt-in, default OFF)
// ---------------------------------------
// Request::adapter_bank carries a trained per-loop low-rank bank
// (loop_adapter_bank.hpp). When non-empty it is checksum-verified before any
// pass and applied once per loop pass to the latent state:
//     h <- h + tanh(B_{p mod P} A_{p mod P} h)
// hidden_dim must equal model.dim. Missing factors are typed NODATA, a
// tampered artifact or a width mismatch is typed RED, and nothing is applied
// on failure. While disabled the canonical receipt is byte-identical to the
// pre-adapter format.
//
// Seams (documented only; nothing existing is modified)
// -----------------------------------------------------
//   * hop_compiler / multi_hop: layer windows + shared/gated KV metadata; this
//     plan schema mirrors hop_compiler::HopPlan / multi_hop::LayerWindow.
//   * weight_mobilizer / model_shard_plan: tensor/shard metadata and device
//     VRAM accounting; this controller models the runtime cache seam only.
//   * looped_transformer / nextgen_loop_orchestrator / loop_kv_memory_bus:
//     loop modes, final-pass-only commit, compressed loop KV and halt/verifier
//     gates are mirrored, not edited. loop_kv_memory_bus is the future payload
//     codec behind the shadow-KV accounting here.
//   * working_memory: carry across hops could persist a synthetic workspace;
//     this controller carries only the in-request latent state.
//   * llama-graph / server / runtime_profiles: a future graph scheduler could
//     consume RunReceipt/PassTrace; no production call path exists today.
//     (The adapter bank is reached in production through
//     inference_engine -> full_weight_multihop_stage -> this controller.)
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "cyber_llama/loop_adapter_bank.hpp"

namespace cyber_llama {
namespace fwlc {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHardMaxLayers = 1024u;
inline constexpr uint32_t kHardMaxHops = 32u;
inline constexpr uint32_t kHardMaxLoops = 64u;
inline constexpr uint32_t kHardMaxDim = 256u;
inline constexpr uint32_t kHardMaxLayerEvals = 1u << 20;
inline constexpr uint64_t kHardMaxBytes = (uint64_t{1} << 60);
inline constexpr double kHardMaxKvRatio = 1.25;

// "classical-cpu-deterministic-synthetic" (contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement for receipts/reports ("SYNTHETIC", "no quantum").
const char * scope_note() noexcept;
// One-line audit banner.
const char * boundary_notice() noexcept;

// -----------------------------------------------------------------------------
// 1. Typed status
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // Typed absence / unsatisfiable contract (NODATA).
    NoDataInvalidConfig       = -1,
    NoDataInvalidPlan         = -2,
    NoDataMissingShard        = -3,
    NoDataMissingWeights      = -4,
    NoDataBudgetExhausted     = -5,
    NoDataVerifierMissing     = -6,
    NoDataVerifierUnavailable = -7,
    NoDataNotConverged        = -8,
    // Fail-closed rejection (RED).
    RedVramBudgetExceeded     = -10,
    RedKvBudgetExceeded       = -11,
    RedNonFinite              = -12,
    RedTamper                 = -13,
    RedUnsafeCommit           = -14,
    RedVerifierNotIndependent = -15,
    RedVerifierInvalidScore   = -16,
    RedVerifierRejected       = -17,
    RedAdapterMismatch        = -18,
};

// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>"; never a bare assert.
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool status_nodata(Status status) noexcept;
bool status_red(Status status) noexcept;

// -----------------------------------------------------------------------------
// 2. Loops, modes, mobilization policy
// -----------------------------------------------------------------------------

enum class LoopMode : int32_t {
    Banach      = 0, // one evaluation per layer
    Anchored    = 1, // one evaluation, convex anchor blend
    Heun        = 2, // explicit midpoint / RK2-style, two evaluations per layer
    Accelerated = 3, // one evaluation with bounded momentum
};

const char * loop_mode_name(LoopMode mode) noexcept;
// Core/layer evaluations consumed by one pass over one layer in this mode.
uint32_t loop_mode_evals_per_layer(LoopMode mode) noexcept;

enum class MobilizationPolicy : int32_t {
    OnDemand        = 0, // on-demand load + deterministic prefetch/eviction
    EagerAllResident = 1, // matched naive no-mobilization control
};

const char * mobilization_policy_name(MobilizationPolicy policy) noexcept;

// -----------------------------------------------------------------------------
// 3. Synthetic model layer/hop plan and shard/cache availability
// -----------------------------------------------------------------------------

// One synthetic decoder layer. `shard_bytes > 0` is the synthetic weight shard
// size; `shard_available == false` models a missing weight shard on host;
// `initially_resident` models preloaded VRAM cache availability. The operator
// fields define the deterministic classical-CPU latent transition.
struct LayerSpec {
    uint32_t layer = 0;
    std::string shard_id;          // optional; defaults to "layer-<layer>"
    uint64_t shard_bytes = 0;
    bool shard_available = true;
    bool initially_resident = false;
    double self_weight = 0.55;
    double neighbor_weight = 0.30;
    double bias = 0.10;
};

// One multi-hop stage: ordered layer indices executed per pass.
struct HopSpec {
    uint32_t hop_index = 0;
    std::vector<uint32_t> layers;
    LoopMode mode = LoopMode::Banach;
    uint64_t kv_base_bytes = 0;
    uint64_t kv_extra_bytes = 0; // shared/gated extra for this hop
    uint64_t kv_shadow_raw_bytes_per_pass = 0; // raw residual per extra pass
};

struct ModelPlan {
    std::string name = "synthetic-model";
    uint32_t n_layers = 0;
    uint32_t dim = 0;
    std::vector<LayerSpec> layers;
};

// Compressed loop-indexed shadow KV bus configuration. shadow bytes per extra
// pass = ceil(raw * compression_ratio) when enabled, raw when disabled.
struct CompressedKvConfig {
    bool enabled = true;
    double compression_ratio = 0.25; // finite, (0, 1]
    uint32_t bits = 8;               // 4, 8, 16 or 32
    double max_ratio = kHardMaxKvRatio; // finite, [1.0, 1.25]
};

struct HaltConfig {
    uint32_t min_loop_passes = 1;
    uint32_t max_loop_passes = 1;
    double residual_threshold = 1.0e-3;
    bool require_convergence = false;
    bool require_verifier = false;
    double verifier_threshold = 0.5;
    bool allow_early_halt = true;
};

struct Config {
    MobilizationPolicy policy = MobilizationPolicy::OnDemand;
    bool enable_prefetch = true;
    uint32_t prefetch_lookahead = 4; // 0 disables look-ahead
    uint64_t vram_budget_bytes = 0;  // 0 = unknown budget (NODATA), never unlimited
    uint32_t max_layer_evals = 1024;

    // Deterministic synthetic latency proxy parameters (NOT measurements).
    double compute_us_per_eval = 1.0;
    double transfer_bytes_per_us = 4096.0; // e.g. 4 GB/s synthetic
    double transfer_fixed_us = 2.0;
    double prefetch_overlap_fraction = 0.75; // in [0, 1]

    CompressedKvConfig kv;
    HaltConfig halt;

    // Final-pass-only commit is mandatory in this prototype.
    bool commit_final_only = true;
    bool allow_intermediate_commit = false;

    // Optional per-pass mode schedule. Empty => each hop's own mode.
    // If non-empty, entry p overrides the hop mode on pass p; passes beyond
    // the vector fall back to each hop's mode.
    std::vector<LoopMode> pass_modes;

    // Producer != judge: verifier identity must differ from producer identity.
    std::string producer_id = "full-weight-loop-controller";
    std::string verifier_id = "independent-verifier";

    uint64_t seed = 0x9e3779b97f4a7c15ull;
};

Config default_config();
// Fail-closed validation. Returns false and writes "NODATA:invalid-config" (or
// a more specific token) on failure; never silently clamps.
bool validate_config(const Config & config, std::string * reason = nullptr) noexcept;

// Independent verifier callback. Returns 0 on success and writes a finite score
// in [0, 1]; non-zero means verifier unavailable (typed NODATA). `residual` is
// the controller-observed convergence residual (negative when unknown).
using VerifierFn = int32_t (*)(const double * state, int32_t dim, double residual,
                               double * score, void * ctx);

struct Request {
    std::string task_id = "synthetic-task";
    ModelPlan model;
    std::vector<HopSpec> hops;
    std::vector<double> initial_state; // exactly model.dim finite doubles
    std::vector<double> target_state;  // optional synthetic planted optimum
    VerifierFn verifier = nullptr;
    void * verifier_ctx = nullptr;
    // Optional trained per-loop low-rank adapter bank (default empty = OFF).
    // When set, it is checksum-verified before execution and applied once per
    // loop pass to the latent state: h <- h + tanh(B_{p mod P} A_{p mod P} h).
    // hidden_dim must equal model.dim; a tampered or mismatched bank fails
    // closed with a typed RED/NODATA and is never applied.
    loop_adapter::Bank adapter_bank;
    // Optional tamper pin: when non-empty must equal compute_input_sha256().
    std::string expected_input_sha256;
};

// Deterministic synthetic layer transition (classical scalar CPU). Exposed so
// tests can independently compose reference trajectories.
void apply_synthetic_layer(const LayerSpec & layer,
                           const std::vector<double> & in,
                           std::vector<double> & out);
// Compressed shadow KV bytes per extra loop pass (ceil(raw * ratio)).
uint64_t compressed_shadow_bytes(uint64_t raw_bytes,
                                 const CompressedKvConfig & kv) noexcept;

// -----------------------------------------------------------------------------
// 4. Receipts
// -----------------------------------------------------------------------------

struct PassTrace {
    uint32_t pass = 0;
    uint32_t hops = 0;
    uint32_t layer_evals = 0;
    double residual = 0.0;
    bool halted_after = false;
    std::string halt_reason;
};

struct RunReceipt {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class;
    std::string boundary_notice;
    std::string task_id;

    MobilizationPolicy policy = MobilizationPolicy::OnDemand;
    std::string policy_name;
    bool prefetch_enabled = true;

    Status status = Status::NoDataInvalidPlan;
    std::string reason = "NODATA:invalid-plan";
    uint64_t seed = 0;
    uint32_t dim = 0;
    uint32_t n_layers = 0;
    uint32_t hop_count = 0;

    bool mobilization_used = false;
    bool prefetch_used = false;
    uint32_t passes_executed = 0;
    uint32_t hops_executed = 0;
    uint32_t layer_evals = 0;
    uint32_t eval_budget = 0;

    uint64_t vram_budget_bytes = 0;
    uint64_t vram_peak_bytes = 0;
    uint32_t resident_peak_shards = 0;
    uint64_t bytes_loaded = 0;
    uint32_t transfers = 0;
    uint32_t prefetch_loads = 0;
    uint32_t prefetch_hits = 0;
    uint32_t evictions = 0;

    bool kv_checked = false;
    bool kv_within_budget = true;
    double kv_ratio = 1.0;
    double kv_max_ratio = kHardMaxKvRatio;
    uint64_t kv_base_bytes = 0;
    uint64_t kv_extra_bytes = 0;
    uint64_t kv_shadow_bytes = 0;
    uint64_t kv_looped_bytes = 0;
    uint64_t kv_staged_bytes = 0;

    bool halt_used = false;
    bool halt_converged = false;
    double halt_residual = -1.0;
    std::string halt_reason;

    bool verifier_required = false;
    bool verifier_used = false;
    bool verifier_passed = false;
    bool verifier_independent = false;
    double verifier_score = -1.0;
    double verifier_threshold = 0.5;

    bool committed = false;
    uint32_t commit_pass = 0;
    uint32_t post_commit_mutations = 0;

    // Per-loop adapter bank telemetry. Defaults are the OFF control and are
    // omitted from the canonical receipt while disabled, so default-off
    // receipts stay byte-identical.
    bool adapter_enabled = false;
    std::string adapter_status = "NODATA:disabled";
    std::string adapter_bank_sha256 = "none";
    uint32_t adapter_passes_applied = 0;
    double adapter_delta_norm = 0.0;

    bool has_quality = false;
    double quality = 0.0; // 1/(1 + relative L2 error) in (0, 1]

    double compute_proxy_us = 0.0;
    double transfer_proxy_us = 0.0;
    double transfer_overlap_saved_us = 0.0;
    double latency_proxy_us = 0.0;

    std::vector<PassTrace> passes;

    bool has_working_state = false;
    std::vector<double> working_state;
    bool has_final_state = false;
    std::vector<double> final_state;

    std::string input_sha256;
    std::string result_sha256;
    std::string canonical_text;
    std::string receipt_sha256;
};

// -----------------------------------------------------------------------------
// 5. Deterministic helpers, hashing, verification
// -----------------------------------------------------------------------------

// Self-contained clean-room SHA-256, lowercase 64-char hex.
std::string sha256_hex(std::string_view data);
std::string sha256_hex(const void * data, size_t len);

std::string compute_input_sha256(const Request & request, const Config & config);
std::string compute_result_sha256(const RunReceipt & receipt);
std::string canonical_receipt(const RunReceipt & receipt);

// Fills result/canonical/receipt digests. Returns false on structurally invalid
// receipt (never leaves a partial seal).
bool seal_receipt(RunReceipt & receipt);
// Recomputes canonical body and result digest; compares stored digests.
bool verify_receipt(const RunReceipt & receipt, std::string * error = nullptr);
// Also verifies receipt.input_sha256 against the supplied request/config.
bool verify_receipt(const RunReceipt & receipt, const Request & request,
                    const Config & config, std::string * error = nullptr);

// -----------------------------------------------------------------------------
// 6. Execution and matched controls
// -----------------------------------------------------------------------------

RunReceipt run(const Request & request, const Config & config);

enum class ControlKind : int32_t {
    FullController = 0,
    NaiveNoMobilization = 1,
    NoLoop = 2,
    SingleHop = 3,
    NoPrefetch = 4,
};

const char * control_kind_name(ControlKind kind) noexcept;
RunReceipt run_control(const Request & request, const Config & config,
                       ControlKind control);

struct Comparison {
    RunReceipt full;
    RunReceipt naive_no_mobilization;
    RunReceipt no_loop;
    RunReceipt single_hop;
    RunReceipt no_prefetch;

    double full_quality = 0.0;
    double naive_quality = 0.0;
    double no_loop_quality = 0.0;
    double single_hop_quality = 0.0;

    uint32_t full_evals = 0;
    uint32_t naive_evals = 0;
    uint32_t no_loop_evals = 0;
    uint32_t single_hop_evals = 0;
    uint32_t eval_budget = 0;
    uint64_t vram_budget = 0;

    double full_latency_proxy_us = 0.0;
    double naive_latency_proxy_us = 0.0;
    double no_loop_latency_proxy_us = 0.0;
    double single_hop_latency_proxy_us = 0.0;

    bool full_ok = false;
    bool naive_ok = false;
    bool no_loop_ok = false;
    bool single_hop_ok = false;
    bool naive_fit = false;
    bool naive_same_quality = false;
    bool vram_peak_saved_vs_naive = false;
    bool latency_saved_vs_naive = false;
    bool full_quality_retained_vs_no_loop = false;
    bool full_quality_retained_vs_single_hop = false;
    double quality_delta_vs_no_loop = 0.0;
    double quality_delta_vs_single_hop = 0.0;
    double latency_saved_fraction_vs_naive = 0.0;
    bool deterministic_controls = false;
    std::string verdict;
    std::string digest;
};

// Runs all five controls on the same request/config (control-specific fields
// overridden only; memory/eval budgets and model plan held fixed).
Comparison run_comparison(const Request & request, const Config & config);

} // namespace fwlc
} // namespace cyber_llama
