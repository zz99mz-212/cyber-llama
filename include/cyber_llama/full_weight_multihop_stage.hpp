// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_weight_multihop_stage; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (integration adapter composing completed cyber-llama prototypes).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// full_weight_multihop_stage.hpp - production integration adapter for the
// full-weight multi-hop / loop plan (Plan 48 Lane A/B, Plan 49 Part C).
//
// CLAIM BOUNDARY (read first)
// ---------------------------
// Purely CLASSICAL CPU, deterministic, single-threaded C++17 composition of
// completed cyber-llama prototypes. No quantum algorithm, quantum speedup,
// physical-spacetime claim or live-model accuracy/throughput claim is made.
// Fixtures in the accompanying test are SYNTHETIC; a green unit test is not a
// live-model quality claim.
//
// What this adapter composes (one fail-closed stage, producer != judge):
//   * hop_compiler          - bounded multi-hop layer-window plan (KV ratio
//                             <= 1.25, final-pass-only state commit hooks);
//   * multi_hop             - optional hop-schedule validation + shared/gated
//                             KV budget check;
//   * model_shard_plan      - layer/tensor placement with VRAM/RAM/scratch/KV
//                             accounting, spill/stream staging and a matched
//                             all-or-nothing control;
//   * resource_planner      - admission under min(free*0.88, free-512MiB),
//                             parallel cap {8,4,2,1}, quiet-hours gate and the
//                             loop-KV guard;
//   * weight_mobilizer      - metadata-only intervention plan (steering,
//                             adapter, DoLa, CAD, CFG, bridge, KV/quant
//                             policy) with a hard memory envelope;
//   * full_weight_loop_controller - full-weight multi-hop/loop execution with
//                             on-demand shard mobilization, compressed shadow
//                             KV, halt/verifier gates and final-pass-only
//                             commit, plus the matched controls
//                             (no-mobilization/eager, no-loop, single-hop,
//                             no-prefetch);
//   * loop_kv_memory_bus    - compressed shadow KV rows per loop pass with
//                             final-pass-only commit and a <= 1.25 ratio;
//   * working_memory        - bounded carry of the controller's final latent
//                             workspace (admit/query/reconstruct/serialize);
//   * server_reasoning_adapter - native reasoning + independent verification
//                             gate with a sealed receipt and an independent
//                             receipt verifier.
//
// Fail-closed policy: every refusal is typed as "OK", "NODATA:<reason>" or
// "RED:<reason>". Missing weights/shards/verifier are NODATA; tampering,
// budget overrun, unsafe commit and verifier rejection are RED. The outcome
// binds every sub-receipt into one canonical body + SHA-256 digest that
// verify_stage_outcome() independently recomputes.
// -----------------------------------------------------------------------------

#include "cyber_llama/full_weight_loop_controller.hpp"
#include "cyber_llama/hop_compiler.hpp"
#include "cyber_llama/loop_kv_memory_bus.hpp"
#include "cyber_llama/model_shard_plan.hpp"
#include "cyber_llama/multi_hop.hpp"
#include "cyber_llama/resource_planner.hpp"
#include "cyber_llama/server_reasoning_adapter.hpp"
#include "cyber_llama/weight_mobilizer.hpp"
#include "cyber_llama/working_memory.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace fwmh {

inline constexpr uint32_t kSchemaVersion = 1u;

// "classical-cpu-deterministic-synthetic" (contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement for receipts/reports.
const char * scope_note() noexcept;

// -----------------------------------------------------------------------------
// 1. Typed status
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // Typed absence / unsatisfiable contract (NODATA).
    NoDataInvalidConfig      = -1,
    NoDataMissingHopPlan     = -2,
    NoDataMissingShardPlan   = -3,
    NoDataMissingResourcePlan = -4,
    NoDataMissingMobilization = -5,
    NoDataMissingWeights     = -6,
    NoDataMissingVerifier    = -7,
    NoDataBudgetExhausted    = -8,
    NoDataNotConverged       = -9,
    NoDataReasoningGate      = -10,
    NoDataLoopKv             = -11,
    NoDataWorkingMemory      = -12,
    NoDataQuietHours         = -13,
    // Fail-closed rejection (RED).
    RedInvalidConfig         = -100,
    RedVramBudgetExceeded    = -101,
    RedKvBudgetExceeded      = -102,
    RedNonFinite             = -103,
    RedTamper                = -104,
    RedUnsafeCommit          = -105,
    RedVerifierRejected      = -106,
    RedReasoningGate         = -107,
    RedProducerEqualsJudge   = -108,
    RedBudgetExceeded        = -109,
};

// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>"; never a bare assert.
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool status_nodata(Status status) noexcept;
bool status_red(Status status) noexcept;

// -----------------------------------------------------------------------------
// 2. Hooks
// -----------------------------------------------------------------------------

struct StageHooks {
    // Independent verifier for the full-weight controller. Required when the
    // stage request requires a verifier (the default); absent is NODATA.
    fwlc::VerifierFn controller_verifier = nullptr;
    void * controller_verifier_ctx = nullptr;

    // Optional reasoning-gate injection. Empty -> server_reasoning::run_request
    // with the request's reasoning_request/reasoning_config.
    std::function<server_reasoning::Response(const server_reasoning::Request &,
                                             const server_reasoning::Config &)>
            reasoning_runner;
};

// -----------------------------------------------------------------------------
// 3. Stage request (every sub-stage is explicit and opt-in)
// -----------------------------------------------------------------------------

struct StageRequest {
    // --- hop compiler / multi-hop plan ------------------------------------
    bool compile_hops = true;
    bool require_hop_plan = true;
    hop_compiler::ModelDescriptor hop_descriptor;
    hop_compiler::CompileRequest hop_compile;

    bool validate_multi_hop = false;
    multi_hop::HopSchedule multi_hop_schedule;
    multi_hop::KvBudgetMetadata multi_hop_kv;
    double multi_hop_max_ratio = multi_hop::kDefaultKvMaxRatio;

    // --- shard placement ---------------------------------------------------
    bool plan_shards = false;
    bool require_shard_plan = false;
    model_shard_plan::Input shard_input;

    // --- resource planner / admission -------------------------------------
    bool plan_resources = false;
    plan::PlannerConfig planner_config;
    plan::MemorySnapshot memory;
    plan::KvShape kv_shape;
    plan::SlotRequest slot;
    uint32_t local_hour = 12;
    uint32_t n_loops = 1;

    // --- weight mobilization ----------------------------------------------
    bool plan_mobilization = false;
    mobilize::ModelDescriptor mobility_model;
    mobilize::ResourceConstraints mobility_constraints;
    std::vector<mobilize::InterventionIntent> mobility_intents;
    // Matched no-mobilization control: the controller runs eager all-resident.
    bool no_mobilization_control = false;

    // --- full-weight loop controller --------------------------------------
    fwlc::Request controller;
    fwlc::Config controller_config = fwlc::default_config();
    // Optional canonical adapter-bank artifact. When non-empty the engine
    // loads and checksum-verifies it and installs it on controller.adapter_bank
    // (default OFF). A missing/tampered artifact or a path that disagrees with
    // an already-installed bank fails the request closed.
    std::string adapter_bank_path;
    bool run_controls = true;
    bool require_controller_verifier = true;
    bool require_final_pass_commit = true;

    // --- loop KV shadow bus ------------------------------------------------
    bool exercise_loop_kv = false;
    loopkv::LoopKvBusConfig loop_kv_config;
    std::vector<loopkv::LoopKvRowInput> loop_kv_base_rows;
    // Index p (1..n_loops-1) holds the rows ingested for pass p. The final pass
    // rows must carry meta.final_pass == true for the commit to be accepted.
    std::vector<std::vector<loopkv::LoopKvRowInput>> loop_kv_pass_rows;

    // --- working memory carry ---------------------------------------------
    bool exercise_working_memory = false;
    working_memory::Config working_memory_config;
    working_memory::StateInput working_memory_state;

    // --- native reasoning / verification gate -----------------------------
    bool require_reasoning_gate = false;
    // Matched control arm: the outcome is sealed but never admissible.
    bool reasoning_is_control = false;
    server_reasoning::Request reasoning_request;
    server_reasoning::Config reasoning_config;

    std::string producer_plane = "inference_engine";
    std::string judge_plane = "fwmh_independent_verifier";
    uint64_t seed = 0;
};

// -----------------------------------------------------------------------------
// 4. Stage outcome / sealed receipt
// -----------------------------------------------------------------------------

struct StageOutcome {
    Status status = Status::RedInvalidConfig;
    std::string reason = "RED:invalid-config";
    bool ok() const noexcept { return status == Status::Ok; }

    // Hop compiler / multi-hop plan.
    bool hop_compiled = false;
    bool hop_plan_ok = false;
    std::string hop_plan_reason = "NODATA:not-run";
    std::string hop_plan_digest = "none";
    uint32_t hop_count = 0;
    bool hop_single_fallback = false;
    bool multi_hop_validated = false;
    std::string multi_hop_reason = "NODATA:not-run";
    uint64_t multi_hop_total_kv = 0;
    double multi_hop_kv_ratio = 0.0;

    // Shard placement.
    bool shard_planned = false;
    bool shard_feasible = false;
    std::string shard_plan_reason = "NODATA:not-run";
    std::string shard_plan_sha256 = "none";
    uint64_t shard_resident_bytes = 0;
    uint64_t shard_spill_bytes = 0;
    uint64_t shard_stream_bytes = 0;

    // Resource admission.
    bool resource_planned = false;
    bool resource_admitted = false;
    std::string resource_reason = "NODATA:not-run";
    uint32_t resource_cap = 0;
    uint64_t resource_reserved_bytes = 0;
    double resource_kv_ratio = 0.0;

    // Weight mobilization.
    bool mobilization_planned = false;
    std::string mobilization_reason = "NODATA:not-run";
    std::string mobilization_digest = "none";
    uint64_t mobilization_total_bytes = 0;
    bool mobilization_within_budget = false;
    std::string mobilization_policy = "on-demand";

    // Full-weight controller.
    bool controller_ran = false;
    fwlc::RunReceipt controller;
    bool has_comparison = false;
    fwlc::Comparison comparison;
    std::string comparison_verdict = "none";
    std::string comparison_digest = "none";

    // Loop KV shadow bus.
    bool loop_kv_exercised = false;
    std::string loop_kv_reason = "NODATA:not-run";
    std::string loop_kv_receipt_sha256 = "none";
    uint64_t loop_kv_base_bytes = 0;
    uint64_t loop_kv_looped_bytes = 0;
    double loop_kv_ratio = 1.0;
    bool loop_kv_within_budget = true;
    bool loop_kv_committed = false;
    uint32_t loop_kv_committed_loop = loopkv::kLoopKvNoLoop;

    // Working memory carry.
    bool working_memory_exercised = false;
    std::string working_memory_reason = "NODATA:not-run";
    uint64_t working_memory_id = 0;
    std::string working_memory_receipt_sha256 = "none";
    uint32_t working_memory_slots = 0;
    double working_memory_recon_error = 0.0;

    // Native reasoning / verification gate.
    bool reasoning_gated = false;
    bool reasoning_accepted = false;
    bool reasoning_verified = false;
    bool reasoning_control = false;
    std::string reasoning_reason = "NODATA:not-run";
    std::string reasoning_route = "none";
    std::string reasoning_receipt_sha256 = "none";
    std::string reasoning_verifier_sha256 = "none";

    // Commit / independence / provenance.
    bool final_pass_commit = false;
    uint32_t commit_pass = 0;
    uint32_t passes_executed = 0;
    bool verifier_independent = false;
    bool producer_differs_from_judge = false;
    std::string producer_plane;
    std::string judge_plane;
    uint64_t seed = 0;

    std::string canonical_json;
    std::string digest;
};

// Runs the stage. Always returns a sealed outcome (also on typed failure).
StageOutcome run_stage(const StageRequest & request,
                       const StageHooks & hooks = StageHooks());

// Canonical JSON regenerated from outcome fields (never reads canonical_json
// or digest). Includes every sub-receipt digest and summary counter.
std::string canonical_outcome_json(const StageOutcome & outcome);
std::string compute_outcome_digest(const StageOutcome & outcome);

// Recomputes canonical_json + digest and compares them to the stored values.
// Returns false with "RED:tamper:<field>" when anything was mutated.
bool verify_stage_outcome(const StageOutcome & outcome,
                          std::string * error = nullptr);

// Self-contained clean-room SHA-256, lowercase 64-char hex.
std::string sha256_hex(const std::string & text);

} // namespace fwmh
} // namespace cyber_llama
