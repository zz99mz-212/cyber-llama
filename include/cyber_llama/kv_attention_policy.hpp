// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_attention_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// R281 attention-aware per-layer / per-head KV codec selection planner.
//
// This module decides ONE codec per KV unit (a [layer][head] K/V block) under a
// global byte budget plus quality constraints. It is a deterministic classical
// CPU planner: it consumes per-unit, per-candidate attention metrics produced by
// the R240 attention-output evaluator (kv_attention_eval) and emits an
// assignment, the actual bytes, the computed error and matched attention-blind
// controls.
//
// Two stages, deliberately separate:
//
//   1. Evaluation (kv_policy_eval_unit / kv_policy_plan_attention):
//      for one head it runs every candidate codec through the R240 evaluator and
//      records softmax KL, top-k overlap/retention, V-weighted attention output
//      relative error, proxy-logit relative error, K/V relative Frobenius error,
//      encoded bytes and compression ratio.
//
//   2. Planning (kv_policy_plan_units):
//      a pure function of the metric table. It is a multiple-choice knapsack:
//      one rung per unit, minimize a weighted attention error, subject to
//        - a global byte budget (explicit bytes or a global byte ratio),
//        - per-unit caps (max KL, max output error, min top-k retention),
//        - aggregate caps (mean KL / output error / top-k retention),
//        - a per-head minimum byte floor,
//        - pinned lossless critical heads.
//      Allocation methods (all deterministic):
//        - ExactParetoDp : exact Pareto-frontier DP over (bytes, error) states,
//        - Greedy        : marginal error reduction per added byte,
//        - WaterFilling  : importance-proportional byte split plus greedy repair.
//
// Matched controls, re-scored with the same weights:
//   - "uniform"     : the common rung at the budget-average rate,
//   - "static"      : attention-blind equal-share water-fill,
//   - "best-single" : the min-error common rung that fits the budget.
//
// Isotropy / honest parity: when every unit has an identical candidate table
// there is no differential attention signal. The planner then reduces exactly
// to the uniform control and reports `informative = false` instead of claiming
// a win.
//
// Fail-closed typed absence: missing/invalid budget or table is NODATA:*; an
// infeasible budget, contradiction or tampered receipt is RED:* (a receipt that
// does not verify is reported as NODATA:tampered-receipt by the integrity
// helper, following the R226 convention). Every plan carries a canonical JSON
// serialization and SHA-256 plan and receipt digests that verification
// recomputes.
//
// Provenance: synthetic fixtures are labelled SYNTHETIC. Captured KV read
// through the R240 KVEX0001 parser is labelled OBSERVED-CAPTURED while its
// queries remain SYNTHETIC seeded. Raw captured model data is never written by
// this module.
//
// Classical honesty: deterministic classical CPU numerics only. There is no
// quantum algorithm, quantum speedup, GPU/accelerator or physical-spacetime
// claim. Results on synthetic fixtures are proof obligations, not real-model
// quality claims.
//
// Integration seams (documented only; this prototype wires no production call
// path):
//   - tools/server/server-context.cpp could gate on the plan behind an opt-in
//     flag (server_kv_options), keeping per-head codec choices in the KV cache
//     config.
//   - Plan 50 (STR-KV) residual bit allocation can consume the per-unit rung
//     and the measured KL/retention as its target.
//   - kv_attention_eval is the metric authority; this planner never redefines a
//     metric, it only aggregates the evaluator's rows.
//   - kv_geometry_planner importance can seed the per-unit water-filling share.
//   - kv_sensitivity_allocator can consume the byte/rung assignment as block
//     constraints.
//
// Dependencies: C++17 standard library, plus kv_attention_eval.hpp for the
// end-to-end AttentionInput entry point.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "cyber_llama/kv_attention_eval.hpp"

namespace cyber_llama {
namespace kvap {

// -----------------------------------------------------------------------------
// Module metadata
// -----------------------------------------------------------------------------

const char * kvap_execution_class() noexcept;
const char * kvap_scope_note() noexcept;
const char * kvap_module_version() noexcept;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class KvApStatus : int32_t {
    Ok       = 0,
    NoData   = 1,
    Rejected = 2,
};

const char * kvap_status_code_name(KvApStatus code) noexcept;

// Renders "OBSERVED" for Ok, "NODATA:<reason>" for NoData and "RED:<reason>"
// for Rejected. An empty reason renders as "unspecified".
std::string kvap_status_token(KvApStatus code, const std::string & reason = {});

inline bool kvap_ok(KvApStatus code) noexcept { return code == KvApStatus::Ok; }

// Provenance labels used by plans and reports.
constexpr const char * kKvApSyntheticLabel = "SYNTHETIC";
constexpr const char * kKvApCapturedLabel  = "OBSERVED-CAPTURED";

// -----------------------------------------------------------------------------
// Unit identity
// -----------------------------------------------------------------------------

struct KvPolicyUnitId {
    uint32_t layer = 0;
    uint32_t head  = 0;
};

bool operator==(const KvPolicyUnitId & a, const KvPolicyUnitId & b) noexcept;
bool operator!=(const KvPolicyUnitId & a, const KvPolicyUnitId & b) noexcept;
bool operator<(const KvPolicyUnitId & a, const KvPolicyUnitId & b) noexcept;

// Stable canonical identity: "L<layer>.H<head>".
std::string kv_policy_unit_id_string(const KvPolicyUnitId & id);

// -----------------------------------------------------------------------------
// Per-unit candidate metrics (filled from kv_attention_eval rows)
// -----------------------------------------------------------------------------

// One codec applied to one [layer][head] K/V block. `encoded_bytes` is the
// total wire size for both K and V; `raw_bytes` is the fp32 K+V size.
struct KvPolicyCandidateMetrics {
    std::string codec_id;
    std::string family;
    uint8_t     nominal_bits = 0; // 0 for lossless / not-applicable
    bool        lossless = false;

    KvApStatus  status = KvApStatus::Ok;
    std::string status_reason;

    uint64_t encoded_bytes = 0;
    uint64_t raw_bytes     = 0;
    double   compression_ratio = 0.0;

    double softmax_kl             = 0.0;
    double output_relative_error  = 0.0;
    double logits_relative_error  = 0.0;
    double topk_overlap           = 0.0;
    double topk_retention         = 0.0;
    double key_relative_frobenius = 0.0;
    double value_relative_frobenius = 0.0;

    std::string metrics_sha256; // R240 metrics digest when available
};

struct KvPolicyUnitMetrics {
    KvPolicyUnitId id{};
    uint64_t raw_bytes = 0; // fp32 K+V for this unit
    std::vector<KvPolicyCandidateMetrics> candidates;
};

// True iff the candidate is Ok, has defined non-negative finite metrics,
// encoded_bytes > 0 and raw_bytes > 0. On failure *reason is a stable tag:
// "NODATA:candidate-status" or "RED:non-finite-metric" etc.
bool kv_policy_candidate_valid(const KvPolicyCandidateMetrics & candidate,
                               const char ** reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Objective weights
// -----------------------------------------------------------------------------

// Weighted per-unit attention error (minimized):
//   w.softmax_kl * KL
// + w.output_error * output_relative_error
// + w.logits_error * logits_relative_error
// + w.topk_deficit * max(0, 1 - topk_retention)
struct KvPolicyWeights {
    double softmax_kl   = 1.0;
    double output_error = 1.0;
    double logits_error = 0.5;
    double topk_deficit = 1.0;

    bool valid() const noexcept;
};

double kv_policy_weight_sum(const KvPolicyWeights & weights) noexcept;

double kv_policy_candidate_error(const KvPolicyCandidateMetrics & candidate,
                                 const KvPolicyWeights & weights) noexcept;

// -----------------------------------------------------------------------------
// Constraints
// -----------------------------------------------------------------------------

struct KvPolicyConstraints {
    // Byte budget: an explicit byte_budget wins; otherwise
    // budget = floor(total_raw_bytes / global_byte_ratio). At least one must be
    // set (byte_budget > 0 or a finite global_byte_ratio > 0).
    uint64_t byte_budget      = 0;
    double   global_byte_ratio = 0.0;

    // Per-unit hard caps applied as candidate filters.
    double max_softmax_kl      = std::numeric_limits<double>::infinity();
    double max_output_error    = std::numeric_limits<double>::infinity();
    double min_topk_retention  = 0.0;

    // Aggregate caps on the mean over units. Enforced by a deterministic
    // weight-escalation repair; failure after repair_rounds is RED.
    double mean_max_softmax_kl     = std::numeric_limits<double>::infinity();
    double mean_max_output_error   = std::numeric_limits<double>::infinity();
    double mean_min_topk_retention = 0.0;

    // Per-head minimum (encoded bytes for a unit). 0 = unbounded.
    uint64_t min_unit_bytes = 0;

    // Critical heads that must stay lossless. Duplicates are ignored; an id
    // outside the table is RED:unknown-pinned-unit.
    std::vector<KvPolicyUnitId> pinned_lossless;
};

// Resolves the effective byte budget for a table. Returns 0 with *reason set
// on failure ("NODATA:no-budget", "RED:zero-budget", ...).
uint64_t kv_policy_resolve_budget(const std::vector<KvPolicyUnitMetrics> & table,
                                 const KvPolicyConstraints & constraints,
                                 std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Allocator configuration
// -----------------------------------------------------------------------------

enum class KvPolicyAllocator : uint8_t {
    ExactParetoDp = 0,
    Greedy        = 1,
    WaterFilling  = 2,
};

const char * kv_policy_allocator_name(KvPolicyAllocator allocator) noexcept;

struct KvPolicyConfig {
    uint32_t top_k = 4;

    KvPolicyAllocator allocator = KvPolicyAllocator::ExactParetoDp;
    KvPolicyWeights   weights{};

    // Lossless control requirement of the evaluator path.
    bool require_lossless_control = true;

    // Aggregate-cap repair rounds (weight escalation, deterministic).
    uint32_t repair_rounds = 8;

    // Bounded exact DP: frontier states kept per unit when the Pareto frontier
    // would grow past this cap (deterministic quantile thinning).
    size_t max_frontier_states = 4096;

    // When every unit's candidate table is identical, reduce exactly to the
    // uniform control instead of pretending to be attention-aware.
    bool reduce_symmetric_to_uniform = true;

    // Numeric comparison epsilon.
    double epsilon = 1.0e-15;
};

// -----------------------------------------------------------------------------
// Plan output
// -----------------------------------------------------------------------------

struct KvPolicyAssignment {
    KvPolicyUnitId id{};
    std::string codec_id;
    std::string family;
    bool        lossless        = false;
    bool        pinned_lossless = false;

    uint64_t encoded_bytes     = 0;
    uint64_t raw_bytes         = 0;
    double   compression_ratio = 0.0;

    double error                 = 0.0;
    double softmax_kl            = 0.0;
    double output_relative_error = 0.0;
    double logits_relative_error = 0.0;
    double topk_retention        = 0.0;
};

struct KvPolicyControl {
    std::string id; // "uniform", "static", "best-single"
    KvApStatus  status = KvApStatus::Ok;
    std::string status_reason;

    uint64_t bytes      = 0;
    double   byte_ratio = 0.0;
    bool     under_budget = false;

    double error                 = 0.0;
    double softmax_kl            = 0.0;
    double output_relative_error = 0.0;
    double logits_relative_error = 0.0;
    double topk_retention        = 0.0;

    bool dominates_plan = false; // control has <= bytes and < error
    bool dominated_by_plan = false;

    std::vector<std::string> codec_per_unit; // size = units
};

struct KvPolicyParetoPoint {
    std::string id;
    double error      = 0.0;
    double byte_ratio = 0.0;
    bool   on_frontier = false;
};

struct KvPolicyPlan {
    KvApStatus  status = KvApStatus::NoData;
    std::string status_reason;
    std::string token; // OBSERVED | NODATA:<reason> | RED:<reason>

    std::string allocator;
    std::string fixture_label = kKvApSyntheticLabel;
    std::string data_provenance = kKvApSyntheticLabel;
    std::string query_provenance = kKvApSyntheticLabel;

    uint32_t layers = 0;
    uint32_t heads  = 0;
    uint32_t units  = 0;

    uint64_t raw_bytes     = 0;
    uint64_t budget_bytes  = 0;
    uint64_t planned_bytes = 0;
    double   byte_ratio    = 0.0; // raw / planned
    double   target_ratio  = 0.0; // requested global_byte_ratio (0 if explicit)
    bool     budget_satisfied = false;

    double mean_error                 = 0.0;
    double mean_softmax_kl            = 0.0;
    double mean_output_relative_error = 0.0;
    double mean_logits_relative_error = 0.0;
    double mean_topk_retention        = 0.0;
    double mean_topk_overlap          = 0.0;

    bool symmetric_table     = false;
    bool degraded_to_uniform = false;
    bool informative         = false; // a strict win over every control
    bool win_claimed         = false;

    uint32_t pinned_lossless_units = 0;
    uint32_t repair_rounds_used    = 0;
    uint32_t candidates_considered = 0;
    uint32_t candidates_pruned     = 0;

    std::vector<KvPolicyAssignment> assignments; // unit order
    std::vector<KvPolicyControl>    controls;    // uniform, static, best-single
    std::vector<KvPolicyParetoPoint> pareto;

    std::string plan_canonical_json;
    std::string plan_sha256;
    std::string receipt_json;
    std::string receipt_sha256;
};

// -----------------------------------------------------------------------------
// Planning
// -----------------------------------------------------------------------------

// Pure planner over a precomputed metric table. Table entries must have unique
// unit ids in [0, layers) x [0, heads); missing (layer, head) pairs are
// RED:missing-unit. Fails closed with a typed plan.status.
KvPolicyPlan kv_policy_plan_units(const std::vector<KvPolicyUnitMetrics> & table,
                                  uint32_t layers,
                                  uint32_t heads,
                                  const KvPolicyConstraints & constraints,
                                  const KvPolicyConfig & config = {});

// Canonical JSON of a plan. Deterministic key order and "%.17g" doubles.
std::string kv_policy_plan_canonical_json(const KvPolicyPlan & plan);

// SHA-256 over the canonical plan JSON (64 lowercase hex characters).
std::string kv_policy_plan_sha256(const KvPolicyPlan & plan);

// Receipt JSON: canonical plan facts plus the plan digest.
std::string kv_policy_receipt_json(const KvPolicyPlan & plan);
std::string kv_policy_receipt_sha256(const KvPolicyPlan & plan);

// Recomputes the canonical JSON and both digests. False on any mismatch.
bool kv_policy_verify_receipt(const KvPolicyPlan & plan);

// Ok when the receipt verifies; NoData("tampered-receipt") otherwise.
KvApStatus kv_policy_integrity_status(const KvPolicyPlan & plan,
                                     std::string * reason = nullptr);

// Self-contained SHA-256 over a byte string (lowercase hex).
std::string kv_policy_sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Attention end-to-end (uses kv_attention_eval per head)
// -----------------------------------------------------------------------------

// The built-in candidate ids, in deterministic order: the R240 control set
// (identity_fp32, fp16, naive_int8, naive_int4, rotate_int8, rotate_int4,
// v_only_int8, k_only_int8, kvql_sign1_int8) plus the adapted KVQL ladder
// (kvql_rot8, kvql_rot4), ASTR (astr_r8, astr_r4), SHARD (shard_r4) and KVRE
// (kvre_fixed8, kvre_fixed4).
std::vector<std::string> kv_policy_default_codec_ids();

// Evaluates one head through the R240 evaluator for every requested codec and
// fills `out`. The sub-input keeps the caller's provenance (captured K/V stays
// OBSERVED, seeded queries stay SYNTHETIC). Unknown codec ids are skipped with
// a typed candidate status. Returns Ok when at least one candidate is valid.
KvApStatus kv_policy_eval_unit(const kvae::AttentionInput & input,
                               uint32_t layer,
                               uint32_t head,
                               const std::vector<std::string> & codec_ids,
                               uint32_t top_k,
                               KvPolicyUnitMetrics & out,
                               std::string * reason = nullptr);

struct KvPolicyAttentionRequest {
    kvae::AttentionInput input;
    std::vector<std::string> codec_ids; // empty -> kv_policy_default_codec_ids()
    KvPolicyConstraints constraints;
    KvPolicyConfig config;
};

// Full pipeline: validate the attention input, evaluate every unit/codec
// through R240, plan, and seal the plan. fixture_label is SYNTHETIC for
// synthetic input and OBSERVED-CAPTURED for captured KV; query_provenance is
// propagated unchanged (seeded queries stay SYNTHETIC).
KvPolicyPlan kv_policy_plan_attention(const KvPolicyAttentionRequest & request);

inline KvPolicyPlan kv_policy_plan_attention(
        const kvae::AttentionInput & input,
        const std::vector<std::string> & codec_ids,
        const KvPolicyConstraints & constraints,
        const KvPolicyConfig & config = {}) {
    KvPolicyAttentionRequest request;
    request.input = input;
    request.codec_ids = codec_ids;
    request.constraints = constraints;
    request.config = config;
    return kv_policy_plan_attention(request);
}

} // namespace kvap
} // namespace cyber_llama
