// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_joint_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// Deterministic joint KV compression / eviction / recomputation policy (R218).
//
// The policy selects, per KV block/segment, exactly one action from a finite
// action set:
//   - Protect   : keep the segment exact and resident (lossless baseline),
//   - Compress  : a bit-width or rank rung from the segment's ladder,
//   - Spill     : evict to a colder tier (resident metadata bytes only),
//   - Recompute : drop it and re-derive it exactly on demand.
// Pinned segments are protected (mandatory by default).
//
// Each action carries a deterministic cost tuple (resident bytes, relative
// error in [0, 1], latency units, recompute units) derived from the caller's
// error / importance / sensitivity / age / access / pinned / tenant /
// recompute-cost inputs. The policy minimises the importance-weighted error
// subject to hard constraints:
//   - total resident bytes <= VRAM byte cap,
//   - per-tenant resident bytes <= tenant caps,
//   - total latency <= latency budget,
//   - total recompute units <= recompute budget,
//   - quality = 1 - weighted error >= quality floor.
//
// Solvers (all deterministic, classical CPU only):
//   - DynamicProgram : bounded Pareto dynamic program over a quantized byte
//                      grid (exact byte/latency/recompute accounting, error
//                      optimal up to the bounded frontier per bucket),
//   - Greedy         : minimum-byte seed then marginal-error-per-cost climbs,
//   - LagrangianPrice: bisected byte price with fixed latency/recompute prices
//                      and deterministic feasibility repair.
// Every solver is followed by a deterministic tenant-cap repair. When the
// quality floor cannot be met inside the caps the policy falls back to the
// lossless protect-all plan when that plan fits, otherwise it reports a typed
// RED:infeasible-budget (no plan is silently promoted).
//
// Controls for matched comparison at the same budgets:
//   - compress-only (no spill/recompute),
//   - evict-only (no compression/recompute),
//   - uniform compression level (no spill/recompute).
//
// Plans are canonicalised and sealed with a SHA-256 plan digest and a SHA-256
// receipt digest; verification recomputes both and rejects tamper.
//
// Typed absence: invalid / missing / non-finite input is NODATA:* or RED:*,
// an impossible budget is RED:impossible-budget, and a plan that does not
// verify is RED:tamper.
//
// The synthetic trace and every metric derived from it are SYNTHETIC / MODEL,
// not measured production throughput or model quality. This is a classical CPU
// algorithm: no quantum algorithm, quantum speedup or hardware claim is made.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvjoint {

constexpr uint32_t kKvJointPolicyVersion = 1u;
constexpr uint32_t kKvJointMaxSegments   = 4096u;
constexpr uint32_t kKvJointMaxLevels     = 16u;
constexpr uint32_t kKvJointMaxTenants    = 1024u;

// -----------------------------------------------------------------------------
// Typed fail-closed status
// -----------------------------------------------------------------------------

// Negative values are rejections, Ok is 0.
enum class KvJointCode : int32_t {
    Ok               = 0,
    InvalidConfig    = -1,  // RED: bad solver/budget configuration
    InvalidArgument  = -2,  // RED: bad pointer/range/argument
    MissingInput     = -3,  // NODATA: no segments
    MissingSegment   = -4,  // NODATA: a segment is marked absent
    DuplicateSegment = -5,  // RED: duplicate segment id / tenant cap
    NonFinite        = -6,  // RED: NaN/Inf in a metric or cost
    InvalidMetric    = -7,  // RED: out-of-range metric/cost/ladder
    ImpossibleBudget = -8,  // RED: byte/tenant cap below the minimum possible
    Infeasible       = -9,  // RED: quality floor unreachable inside the caps
    Tamper           = -10, // RED: digest/receipt/invariant mismatch
    OverBudget       = -11, // RED: plan exceeds a hard cap (internal audit)
};

const char * kv_joint_code_name(KvJointCode code) noexcept;
const char * kv_joint_code_reason(KvJointCode code) noexcept;
bool kv_joint_reason_is_nodata(const std::string & reason) noexcept;
bool kv_joint_reason_is_red(const std::string & reason) noexcept;

struct KvJointOutcome {
    KvJointCode code   = KvJointCode::Ok;
    std::string reason = "OK"; // "OK" | "NODATA:<reason>" | "RED:<reason>"

    bool ok() const noexcept { return code == KvJointCode::Ok; }
};

// -----------------------------------------------------------------------------
// Segment input model
// -----------------------------------------------------------------------------

enum class KvJointActionKind : uint8_t {
    Protect   = 0, // exact, resident
    Compress  = 1, // bit/rank rung
    Spill     = 2, // evict to colder tier
    Recompute = 3, // drop and re-derive exactly
};

const char * kv_joint_action_kind_name(KvJointActionKind kind) noexcept;

// One compression rung. `bits` and `rank` are descriptive labels (either may
// be 0); the cost tuple is authoritative.
struct KvJointLevel {
    uint8_t  bits    = 0; // quantization bit width, 0 = not bit-based
    uint32_t rank    = 0; // low-rank budget, 0 = not rank-based
    uint64_t bytes   = 0; // resident bytes at this rung, <= raw_bytes
    double   error   = 0.0; // relative error in [0, 1]
    double   latency = 0.0; // decode latency units, >= 0
};

// A KV block/segment with its policy inputs. All fields are finite and
// validated fail-closed; `segment_id` must be unique inside a policy call.
struct KvJointSegment {
    uint32_t segment_id = 0;
    uint32_t tenant     = 0;
    bool     pinned     = false;
    bool     present    = true;
    uint64_t raw_bytes  = 0; // exact resident size, > 0

    // Policy signals.
    double   importance  = 0.0; // > 0, weight in the weighted error
    double   sensitivity = 0.0; // >= 0, compression sensitivity proxy
    uint32_t age_steps   = 0;
    uint32_t accesses    = 0;

    // Compression ladder, ascending rung index (0 = highest quality).
    std::vector<KvJointLevel> compression;

    // Eviction / spill cost.
    uint64_t spill_resident_bytes = 0; // metadata kept resident, <= raw_bytes
    double   spill_error         = 0.0; // in [0, 1]
    double   spill_latency       = 0.0; // >= 0

    // Exact recomputation cost.
    double   recompute_latency = 0.0; // >= 0
    uint32_t recompute_units   = 0;   // >= 0 budget consumption
};

// -----------------------------------------------------------------------------
// Budget and solver configuration
// -----------------------------------------------------------------------------

struct KvTenantByteCap {
    uint32_t tenant    = 0;
    uint64_t max_bytes = 0;
};

struct KvJointBudget {
    uint64_t max_resident_bytes  = 0;   // VRAM byte cap
    double   min_quality         = 0.0; // hard quality floor in [0, 1]
    double   max_latency         = 0.0; // latency budget, >= 0
    uint32_t max_recompute_units = 0;   // recompute budget
    std::vector<KvTenantByteCap> tenant_caps; // optional per-tenant byte caps
};

enum class KvJointOptimizer : uint8_t {
    Greedy          = 0,
    LagrangianPrice = 1,
    DynamicProgram  = 2,
};

const char * kv_joint_optimizer_name(KvJointOptimizer optimizer) noexcept;

struct KvJointConfig {
    KvJointOptimizer optimizer = KvJointOptimizer::DynamicProgram;
    bool allow_spill           = true;
    bool allow_recompute       = true;
    bool require_pinned_protect = true;

    // Bounded Pareto DP. `dp_max_buckets` bounds the quantized byte grid and
    // `dp_front_cap` bounds the non-dominated frontier per bucket.
    uint32_t dp_max_buckets  = 1024;
    uint32_t dp_front_cap    = 4;
    uint32_t lagrange_steps  = 40;
};

// -----------------------------------------------------------------------------
// Plan, receipt and canonical serialization
// -----------------------------------------------------------------------------

struct KvJointChoice {
    uint32_t          segment_id = 0;
    KvJointActionKind kind      = KvJointActionKind::Protect;
    uint8_t           level     = 0; // compression rung, 0 otherwise
    uint64_t          bytes     = 0;
    double            error     = 0.0;
    double            latency   = 0.0;
    uint32_t          recompute_units = 0;
};

// Canonical segment order: segment_id ascending. On a typed failure the plan
// may carry a best-effort choice set, but `outcome` is never Ok; consumers must
// check `outcome` before acting.
struct KvJointPlan {
    KvJointOutcome outcome;
    KvJointOptimizer optimizer  = KvJointOptimizer::DynamicProgram;
    bool fallback_used          = false;

    std::vector<KvJointChoice> choices;

    uint64_t total_bytes        = 0;
    double   weighted_error     = 0.0;
    double   quality            = 1.0;
    double   total_latency      = 0.0;
    uint32_t recompute_units    = 0;
    uint32_t pinned_protected   = 0;
    uint32_t compressed_segments = 0;
    uint32_t spilled_segments   = 0;
    uint32_t recomputed_segments = 0;

    std::string plan_sha256;    // 64 lowercase hex chars
    std::string receipt_sha256; // 64 lowercase hex chars
};

// Solves the joint policy. `segments` may be nullptr only when n == 0.
KvJointPlan plan_joint_kv(
        const KvJointSegment * segments,
        size_t n_segments,
        const KvJointBudget & budget,
        const KvJointConfig & config = KvJointConfig());

KvJointPlan plan_joint_kv(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config = KvJointConfig());

// Self-contained FIPS 180-4 SHA-256 over the given bytes (64 lowercase hex).
// Exposed for known-answer testing and receipt interop.
std::string kv_joint_sha256_hex(const std::string & bytes);

// Canonical text serialization (locale-independent fixed-point numbers),
// excluding the two digests.
std::string kv_joint_plan_canonical(const KvJointPlan & plan);

// Recomputes both digests over the canonical form.
std::string kv_joint_plan_sha256(const KvJointPlan & plan);
std::string kv_joint_receipt_sha256(const KvJointPlan & plan);

// Recomputes the digests and checks structural invariants (unique ascending
// choices, non-negative metrics, totals consistent with the choices).
// Returns Ok or RED:tamper.
KvJointOutcome verify_joint_plan_receipt(const KvJointPlan & plan);

// Re-derives every choice from the segment input and checks it against the
// plan, then checks all hard budgets. Returns Ok, RED:tamper on a choice
// mismatch, or RED:over-budget / RED:invalid-metric on a violated cap.
KvJointOutcome audit_joint_plan(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointPlan & plan);

// -----------------------------------------------------------------------------
// Matched controls (same budget, restricted action sets)
// -----------------------------------------------------------------------------

// Only Protect + Compress.
KvJointPlan control_compress_only(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config = KvJointConfig());

// Only Protect + Spill.
KvJointPlan control_evict_only(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config = KvJointConfig());

// One uniform compression rung for every non-pinned segment (best rung that
// fits the caps; pinned segments stay protected).
KvJointPlan control_uniform_compression(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config = KvJointConfig());

struct KvJointControlComparison {
    KvJointOutcome outcome;
    KvJointPlan joint;
    KvJointPlan compress_only;
    KvJointPlan evict_only;
    KvJointPlan uniform;
    double best_control_weighted_error = 0.0;
    double joint_weighted_error_delta  = 0.0; // joint - best control
    bool joint_error_not_worse        = false;
    bool joint_strictly_better        = false;
    bool all_plans_within_byte_cap     = false;
};

// Plans the joint policy and all three controls on the same segments/budget.
KvJointControlComparison compare_joint_vs_controls(
        const std::vector<KvJointSegment> & segments,
        const KvJointBudget & budget,
        const KvJointConfig & config = KvJointConfig());

// -----------------------------------------------------------------------------
// Deterministic synthetic KV trace (SYNTHETIC / MODEL only)
// -----------------------------------------------------------------------------

struct KvJointSyntheticConfig {
    uint32_t num_segments          = 32;
    uint32_t num_tenants           = 4;
    uint32_t num_levels            = 4;
    uint32_t pinned_count          = 3;
    uint32_t seed                  = 218u;
    uint64_t base_segment_bytes    = 65536; // scaled by 1..3 deterministically
    double   byte_budget_fraction  = 0.55;
    double   tenant_budget_fraction = 0.65;
    double   min_quality          = 0.50;
    double   latency_budget       = 20.0;
    uint32_t max_recompute_units   = 6;
};

struct KvJointSyntheticTrace {
    KvJointOutcome outcome;
    KvJointSyntheticConfig config;
    std::vector<KvJointSegment> segments;
    KvJointBudget budget;
    std::string trace_sha256;
};

KvJointOutcome build_synthetic_kv_joint_trace(
        const KvJointSyntheticConfig & config,
        KvJointSyntheticTrace & out);

std::string kv_joint_trace_sha256(const KvJointSyntheticTrace & trace);
KvJointOutcome verify_synthetic_kv_joint_trace(const KvJointSyntheticTrace & trace);

} // namespace kvjoint
} // namespace cyber_llama
