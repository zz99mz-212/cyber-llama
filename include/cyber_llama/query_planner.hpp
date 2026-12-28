// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module query_planner; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic hierarchical query/task planner prototype
// (clean-room, R177).
//
// Standalone, model-agnostic C++17 prototype. It consumes a typed query/task
// request (declarative subgoals, tool capabilities, evidence, context anchors
// and budgets) and produces a deterministic plan:
//   * typed subgoals/steps with dependency DAG, required capability/tool,
//     required evidence, verifier conditions and context anchors;
//   * wave-based Kahn topological ordering, cycle rejection, depth/width/frontier
//     calculation, deterministic tie-breaks by (tie_rank, id) and by tool
//     (priority, token_cost, latency_units, id);
//   * explicit budgets (max depth/nodes/steps/tokens/tool calls);
//   * typed fail-closed status: NODATA for empty/ambiguous input, missing
//     capability/tool/evidence/anchor and invalid descriptors; RED for cycles,
//     budget exhaustion, cancellation, failed steps, linear dependency-order
//     violations and tampering;
//   * replanning after a failed subgoal by excluding the failed tool and
//     deterministically selecting the next eligible tool;
//   * a bounded deterministic execution simulator with a ready-frontier
//     scheduler, cancellation token, runtime budget checks, verifier checks and
//     recoverable-failure replanning;
//   * a matched linear single-pass / ReAct-style control (serial chain with a
//     per-step scaffold token overhead) and a cost/feasibility comparison;
//   * canonical deterministic JSON plus FIPS 180-4 SHA-256 receipts and
//     digest/internal-consistency verification.
//
// There is NO randomness, wall clock, filesystem, network, model/llama/ggml
// header or external library dependency. All arithmetic is classical scalar CPU
// logic. Cost/token/latency numbers are caller-supplied hints and deterministic
// ESTIMATES for synthetic comparison, not wall-clock measurements. No quantum,
// plasma or physical-spacetime claim is made. Test fixtures are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace query_planner {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::string_view kSchemaId = "cyber-llama-query-planner/1";
inline constexpr std::string_view kHierarchicalControl = "hierarchical-dag";
inline constexpr std::string_view kLinearControl = "linear-react-control";

inline constexpr uint32_t kHardMaxSubgoals = 2048u;
inline constexpr uint32_t kHardMaxTools = 1024u;
inline constexpr uint32_t kHardMaxEvidence = 1024u;
inline constexpr uint32_t kHardMaxAnchors = 1024u;
inline constexpr size_t kMaxIdBytes = 128u;
inline constexpr size_t kMaxTextBytes = 4096u;
inline constexpr size_t kMaxProvenanceBytes = 256u;
inline constexpr uint64_t kHardMaxTokens = uint64_t{1} << 40;
inline constexpr uint32_t kHardMaxBudget = 1u << 20;
inline constexpr uint32_t kDefaultReactOverheadTokensPerStep = 8u;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note: synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------
//
// NODATA:<reason> - input is empty, ambiguous, missing a capability/tool/
//                    evidence/anchor, refers to an unknown dependency/step or
//                    is otherwise structurally incomplete.
// RED:<reason>    - a valid request cannot be planned/executed: dependency
//                    cycle, budget exhausted, cancellation, dependency-order
//                    violation for the linear control, failed step or tamper.

enum class Status : int32_t {
    Ok = 0,
    RedCycle = 1,
    RedBudgetExceeded = 2,
    RedTamper = 3,
    RedCancelled = 4,
    RedStepFailed = 5,
    RedDependencyOrder = 6,
    RedVerificationFailed = 7,
    NoDataEmptyQuery = -1,
    NoDataEmptyGoals = -2,
    NoDataAmbiguousQuery = -3,
    NoDataMissingCapability = -4,
    NoDataMissingTool = -5,
    NoDataMissingEvidence = -6,
    NoDataUnknownAnchor = -7,
    NoDataUnknownDependency = -8,
    NoDataUnknownStep = -9,
    NoDataInvalidGoal = -10,
    NoDataInvalidConfig = -11,
    NoDataLimit = -12,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Descriptor enums
// ---------------------------------------------------------------------------

enum class SubgoalKind : int32_t {
    Retrieve = 0,
    Compute = 1,
    ToolCall = 2,
    Verify = 3,
    Synthesize = 4,
    Subplan = 5,
};
const char * subgoal_kind_name(SubgoalKind kind) noexcept;

enum class VerifierKind : int32_t {
    None = 0,
    ToolSucceeded = 1,
    EvidencePresent = 2,
    OutputNonEmpty = 3,
    Predicate = 4,
};
const char * verifier_kind_name(VerifierKind kind) noexcept;

// ---------------------------------------------------------------------------
// Input schema
// ---------------------------------------------------------------------------

struct Budget {
    uint32_t max_depth = 32u;   // maximum number of DAG levels (waves)
    uint32_t max_nodes = 128u;  // maximum number of subgoals
    uint32_t max_steps = 128u;  // maximum number of planned steps
    uint64_t max_tokens = 100000u;
    uint32_t max_tools = 64u;   // total tool invocations
};

struct ToolSpec {
    std::string id;
    std::string capability; // e.g. "search", "fetch", "compute"
    bool available = true;
    uint64_t token_cost = 0u;
    uint64_t latency_units = 1u; // deterministic cost hint, not wall clock
    uint32_t priority = 0u;      // lower is preferred
    std::string provenance;
};

struct EvidenceSpec {
    std::string id;
    std::string kind; // e.g. "document", "observation"
    bool available = true;
    std::string anchor_id; // optional context anchor
    std::string provenance;
};

struct ContextAnchor {
    std::string id;
    std::string source;
    // Optional lowercase 64-char SHA-256 digest; empty means caller did not
    // supply a digest.
    std::string digest;
    std::string provenance;
};

struct VerifierSpec {
    VerifierKind kind = VerifierKind::ToolSucceeded;
    std::string condition; // e.g. "tool-ok", "output-nonempty"
    std::vector<std::string> evidence_ids; // for EvidencePresent
    bool required = true;
};

struct SubgoalSpec {
    std::string id;
    std::string description;
    SubgoalKind kind = SubgoalKind::Compute;
    std::vector<std::string> depends_on;
    std::string required_capability;
    std::string required_tool;
    std::vector<std::string> required_evidence;
    VerifierSpec verifier;
    std::vector<std::string> context_anchor_ids;
    uint32_t tie_rank = 0u; // lower is selected first within a ready frontier
    uint64_t estimated_tokens = 0u;
    std::string provenance;
};

struct QueryRequest {
    std::string query_id;
    std::string query;
    std::vector<SubgoalSpec> subgoals;
    std::vector<ToolSpec> tools;
    std::vector<EvidenceSpec> evidence;
    std::vector<ContextAnchor> anchors;
    Budget budget;
    bool require_single_root = false;
    uint32_t linear_react_overhead_tokens_per_step =
            kDefaultReactOverheadTokensPerStep;
    std::string provenance;
};

// ---------------------------------------------------------------------------
// Decomposition
// ---------------------------------------------------------------------------

struct Decomposition {
    Status status = Status::NoDataEmptyQuery;
    std::string reason = "NODATA:empty-query";
    std::string detail;
    // Normalized typed subgoals sorted by id (deterministic order). Dependencies,
    // evidence ids, verifier evidence ids and anchor ids are sorted/unique.
    std::vector<SubgoalSpec> subgoals;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Validate the request and normalize its declared typed subgoals. This is a
// structural/decomposition pass: it does not run Kahn ordering or execution.
Decomposition decompose_query(const QueryRequest & request);

// ---------------------------------------------------------------------------
// Plan output
// ---------------------------------------------------------------------------

struct PlanStep {
    uint32_t order = 0u; // 0-based topological index
    uint32_t level = 0u; // 0-based Kahn wave/level
    std::string id;
    std::string description;
    SubgoalKind kind = SubgoalKind::Compute;
    // Sorted unique dependencies. For the linear control the serial predecessor
    // is unioned in, so a linear plan is a single chain.
    std::vector<std::string> depends_on;
    std::string tool_id; // empty when the step needs no tool
    std::string capability; // selected tool capability, or requested capability
    uint32_t tool_calls = 0u; // 0 or 1
    std::vector<std::string> required_evidence; // sorted unique
    VerifierSpec verifier;
    std::vector<std::string> context_anchor_ids; // sorted unique
    uint32_t tie_rank = 0u;
    uint64_t tokens = 0u;       // subgoal + tool (+ linear scaffold overhead)
    uint64_t latency_units = 0u; // deterministic hint, >= 1
    std::string provenance;
};

struct ExcludedTool {
    std::string step_id;
    std::string tool_id;
};

struct Plan {
    uint32_t schema_version = kSchemaVersion;
    std::string schema_id = std::string(kSchemaId);
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    std::string control = std::string(kHierarchicalControl);
    Status status = Status::NoDataEmptyQuery;
    std::string reason = "NODATA:empty-query";
    std::string detail;
    bool feasible = false;
    std::string query_id;
    std::string provenance;
    uint32_t revision = 1u;
    std::string replanned_from_sha256;
    std::string replanned_step_id;
    // Failed tools excluded for a step in this plan lineage, sorted by
    // (step_id, tool_id). Preserved across repeated replans.
    std::vector<ExcludedTool> excluded_tools;
    uint32_t node_count = 0u;
    uint32_t step_count = 0u;
    uint32_t edge_count = 0u;
    uint32_t depth = 0u;      // number of waves/levels
    uint32_t wave_count = 0u;
    uint32_t parallel_width = 0u;
    uint64_t estimated_tokens = 0u;
    uint32_t estimated_tool_calls = 0u;
    uint64_t estimated_latency_units = 0u;  // sum of per-wave maximum latency
    uint64_t sequential_latency_units = 0u; // sum of all step latencies
    Budget budget;
    std::vector<PlanStep> steps; // deterministic topological wave order
    std::vector<std::vector<std::string>> waves; // wave -> ordered step ids
    std::vector<std::string> initial_frontier;   // waves[0] when present
    std::vector<std::string> tools_used;         // sorted unique
    std::vector<std::string> evidence_used;      // sorted unique
    std::vector<ContextAnchor> context_anchors;  // sorted by id
    std::string input_sha256;
    std::string plan_sha256;
};

// Deterministic hierarchical plan. Never throws for caller-controlled content.
Plan plan(const QueryRequest & request);

// Matched linear single-pass / ReAct-style control: preserves declaration
// order, serializes the steps into a chain and adds
// request.linear_react_overhead_tokens_per_step to each step's token estimate.
// It is rejected with RED:dependency-order if declaration order violates a
// declared dependency.
Plan plan_linear_control(const QueryRequest & request);

// ---------------------------------------------------------------------------
// Replanning
// ---------------------------------------------------------------------------

struct ReplanRequest {
    std::string failed_step_id;
    // Optional tool id observed failing. The previous step's tool is always
    // excluded in addition to this id.
    std::string failed_tool_id;
    std::vector<std::string> completed_step_ids;
};

struct ReplanResult {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    std::string detail;
    bool replanned = false;
    Plan plan;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Verify `previous`, exclude the failed tool for `failed_step_id`, select the
// next deterministic eligible tool and return a new plan revision. A tampered
// previous plan returns RED:tamper; an unknown step returns NODATA:unknown-step;
// no alternate capability/tool returns the corresponding NODATA status.
ReplanResult replan_after_failure(const QueryRequest & request,
                                  const Plan & previous,
                                  const ReplanRequest & event);

// ---------------------------------------------------------------------------
// Deterministic execution simulator
// ---------------------------------------------------------------------------

struct StepExecution {
    bool success = true;
    bool verifier_passed = true;
    bool recoverable = false;
    bool output_nonempty = true;
    uint64_t tokens_used = 0u;
    uint64_t tool_calls = 0u;
    // Evidence produced or observed by this execution (used by EvidencePresent).
    std::vector<std::string> evidence_ids;
    std::string detail;
};

using StepRunner = std::function<StepExecution(const PlanStep &, uint32_t attempt)>;

struct CancelToken {
    bool cancelled = false;
    std::string reason;

    void cancel(std::string why = "caller");
    bool is_cancelled() const noexcept { return cancelled; }
};

struct RunConfig {
    bool allow_replan = true;
    uint32_t max_replans = 2u;
    bool override_budget = false; // false: enforce the plan's budget
    Budget budget;
};

struct StepAttempt {
    std::string step_id;
    uint32_t attempt = 1u;
    std::string tool_id;
    bool success = false;
    bool verifier_passed = false;
    bool recoverable = false;
    uint64_t tokens_used = 0u;
    uint64_t tool_calls = 0u;
    std::string detail;
};

struct RunReport {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    std::string detail;
    bool ok = false;
    bool cancelled = false;
    bool budget_exceeded = false;
    bool replan_attempted = false;
    bool replan_succeeded = false;
    uint32_t replans = 0u;
    uint32_t plan_revision = 1u;
    uint32_t steps_completed = 0u;
    uint32_t step_attempts = 0u;
    uint32_t frontier_rounds = 0u;
    uint32_t tool_calls = 0u;
    uint64_t tokens_used = 0u;
    std::string failed_step_id;
    std::vector<std::string> execution_order;
    std::vector<std::string> completed_step_ids;
    std::vector<StepAttempt> attempts;
    Plan final_plan;
};

// Ready-frontier scheduler. Runs all currently ready steps as a wave, checks
// the cancellation token before/after each step, and enforces the runtime
// budget. On a recoverable failure it replans (excluding the failed tool) up to
// config.max_replans and retries the failed step; completed steps are not re-run.
RunReport execute_hierarchical(const QueryRequest & request, const Plan & plan,
                               const StepRunner & runner,
                               const RunConfig & config = {},
                               CancelToken * cancel = nullptr);

// Linear single-pass control executor: serial declaration/plan order, no
// replan and no parallel frontier. Uses the same verifier/budget/cancellation
// semantics as execute_hierarchical.
RunReport execute_linear_control(const QueryRequest & request, const Plan & plan,
                                 const StepRunner & runner,
                                 const RunConfig & config = {},
                                 CancelToken * cancel = nullptr);

// ---------------------------------------------------------------------------
// Matched control comparison
// ---------------------------------------------------------------------------

struct ControlComparison {
    Plan hierarchical;
    Plan linear;
    bool both_feasible = false;
    bool hierarchical_only = false;
    bool linear_budget_rejected = false;
    uint32_t hierarchical_waves = 0u;
    uint32_t linear_waves = 0u;
    uint64_t hierarchical_tokens = 0u;
    uint64_t linear_tokens = 0u;
    int64_t token_delta = 0; // hierarchical - linear (negative = saved)
    uint64_t hierarchical_latency_units = 0u;
    uint64_t linear_latency_units = 0u;
    int64_t latency_delta = 0; // hierarchical - linear (negative = saved)
    uint64_t sequential_latency_units = 0u;
    double latency_improvement_pct = 0.0;
    std::string verdict;
};

// Plan and compare the hierarchical planner against the matched linear
// single-pass/ReAct control using the same request, tools, evidence, verifiers
// and budget. All cost figures are deterministic synthetic estimates.
ControlComparison compare_linear_control(const QueryRequest & request);

// ---------------------------------------------------------------------------
// Hashing / canonical receipt / verification
// ---------------------------------------------------------------------------

// Lowercase 64-character SHA-256 hex digest (self-contained FIPS 180-4).
std::string sha256_hex(std::string_view data);
bool is_hex_sha256(std::string_view value) noexcept;

// Canonical JSON of the normalized request bound to the control name.
std::string canonical_input_json(const QueryRequest & request,
                                 std::string_view control);
std::string compute_input_sha256(
        const QueryRequest & request,
        std::string_view control = kHierarchicalControl);

// Canonical JSON preimage of the plan (all fields except plan_sha256).
std::string canonical_plan_json(const Plan & plan);
// SHA-256 of canonical_plan_json(plan).
std::string compute_plan_sha256(const Plan & plan);

// Verify digest, status/reason/feasible agreement and internal plan
// consistency. Returns false and sets *error to a short reason on mismatch.
bool verify_plan(const Plan & plan, std::string * error = nullptr);
// Also verify that the plan's input_sha256 matches the supplied request for
// plan.control.
bool verify_plan(const Plan & plan, const QueryRequest & input,
                 std::string * error = nullptr);

} // namespace query_planner
} // namespace cyber_llama
