// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_architecture_benchmark; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// R328 - unified, matched-budget benchmark of looped-reasoning mechanisms.
//
// SCOPE / CLAIM BOUNDARY (read first):
//   Purely CLASSICAL CPU arithmetic in C++17. Every task is SYNTHETIC and
//   deterministic. There is no quantum algorithm, no quantum speedup claim, no
//   physical-time/time-crystal claim and no live-model accuracy claim. "Phase"
//   and "Floquet" name ordinary periodically-driven oscillator mathematics used
//   as a dispatch cadence in the multi-timescale adapter.
//
// The suite compares looped-reasoning mechanisms on one shared interface:
//
//   task:    a deterministic map F: R^d -> R^d, an initial state h0 and a
//            family-specific success criterion (fixed point / recall /
//            optimization / parity / divergence trap);
//   arm:     a mechanism that spends a hard, identical budget of F evaluations
//            to produce a final state h;
//   metrics: exact final RMS residual ||F(h)-h||, family task error, success,
//            measured F evaluations, loop iterations, modelled logical bytes
//            and state bytes, convergence/divergence, determinism, and
//            informational wall time (never a threshold, never in the receipt).
//
// Arms (12):
//   PlainFixedCount        local control: h <- F(h), exactly N passes.
//   PlainRecursive         local control: h <- F(h) with residual early exit.
//   BanachDamped           R308 implicit_loop_solver, Mode::Banach, damping.
//   HeunRk2                R308 implicit_loop_solver, Mode::HeunRk2.
//   Anderson               R308 implicit_loop_solver, Mode::Anderson.
//   Nesterov               R308 implicit_loop_solver, Mode::Nesterov.
//   DormandPrince          R308 implicit_loop_solver, Mode::Rk4Dopri.
//   MultiTimescaleMemory   local R310-semantics adapter: slow memory, no phase.
//   MultiTimescalePhase    local R310-semantics adapter: phase, no memory.
//   MultiTimescaleFloquet  local R310-semantics adapter: memory + phase +
//                          subharmonic write cadence.
//   LatentBeam             R312 latent_loop_search, BeamRecombine.
//   LatentGreedy           R312 latent_loop_search, GreedyBeam.
//
// Task families (8): contraction, ill-conditioned slow contraction,
// oscillatory/rotation, nonlinear associative recall, long-horizon retention,
// optimization local minimum, unimodal/parity, divergent/random trap.
//
// Reuse honesty: R308 and R312 APIs fit the shared operator interface and are
// called directly. R310's Engine is a token-sequence processor with its own
// weights, not a fixed-point solver over an arbitrary F, so it cannot be
// matched against the same operator; the multi-timescale arms are thin local
// adapters that follow R310's documented phase/memory/Floquet semantics and
// reuse only its deterministic pattern fixture helper. This is reported in the
// receipt (`adapter_notes`).
//
// Fail-closed typing: each run carries OK / NODATA:<reason> / RED:<reason>.
// Absence of evidence is never a pass. The report carries a canonical JSON
// document and a SHA-256 receipt over that canonical body; verify_report()
// detects tamper. No raw prompts, model text or secrets are emitted.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace loop_bench {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHardMaxDim = 32u;
inline constexpr uint32_t kHardMaxBudget = 4096u;
inline constexpr uint32_t kHardMaxLoops = 512u;
inline constexpr uint32_t kMaxTasks = 8u;
inline constexpr uint32_t kMaxArms = 12u;

// "classical-cpu-deterministic"
const char * execution_class() noexcept;
// One-line classical-CPU-only claim.
const char * claim() noexcept;
// Longer scope note: synthetic tasks, no quantum/physical-time claim.
const char * boundary_notice() noexcept;

// ---------------------------------------------------------------------------
// Task families and mechanism arms
// ---------------------------------------------------------------------------

enum class TaskFamily : int32_t {
    Contraction = 0,
    IllConditioned = 1,
    Oscillatory = 2,
    AssociativeRecall = 3,
    LongHorizonRetention = 4,
    OptimizationLocalMin = 5,
    UnimodalParity = 6,
    DivergentTrap = 7,
};

inline constexpr uint32_t kTaskFamilyCount = 8u;

const char * task_family_name(TaskFamily family) noexcept;
bool task_family_from_name(std::string_view name, TaskFamily & out) noexcept;

enum class Mechanism : int32_t {
    PlainFixedCount = 0,
    PlainRecursive = 1,
    BanachDamped = 2,
    HeunRk2 = 3,
    Anderson = 4,
    Nesterov = 5,
    DormandPrince = 6,
    MultiTimescaleMemory = 7,
    MultiTimescalePhase = 8,
    MultiTimescaleFloquet = 9,
    LatentBeam = 10,
    LatentGreedy = 11,
};

inline constexpr uint32_t kMechanismCount = 12u;

const char * mechanism_name(Mechanism arm) noexcept;
bool mechanism_from_name(std::string_view name, Mechanism & out) noexcept;
// True for the plain matched controls (no advanced mechanism).
bool mechanism_is_control(Mechanism arm) noexcept;

// ---------------------------------------------------------------------------
// Typed run status
// ---------------------------------------------------------------------------

enum class RunStatus : int32_t {
    Ok = 0,
    // Typed absence (NODATA): not a pass and not a failure of the numerics.
    NoDataInvalidConfig = -1,
    NoDataUnavailable = -2,
    NoDataBudgetExhausted = -3,
    NoDataOperatorError = -4,
    // Fail-closed rejection (RED): integrity or numerics.
    RedNonFinite = 10,
    RedDiverged = 11,
    RedStalled = 12,
    RedTamper = 13,
    RedDeterminism = 14,
};

const char * status_token(RunStatus status) noexcept;
bool status_ok(RunStatus status) noexcept;
bool status_nodata(RunStatus status) noexcept;
bool status_red(RunStatus status) noexcept;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct Config {
    uint32_t dim = 16;              // even, [4, kHardMaxDim]
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    uint32_t eval_budget = 192;      // hard matched F-evaluation cap, [1, kHardMaxBudget]
    uint32_t max_loops = 256;        // per-arm loop cap, [1, kHardMaxLoops]
    double residual_tol = 1.0e-7;    // convergence RMS residual target, > 0
    bool determinism_check = true;  // run every cell twice, compare bitwise
    bool include_r308 = true;
    bool include_r312 = true;
    // Empty selects every family / arm in enum order.
    std::vector<TaskFamily> tasks;
    std::vector<Mechanism> arms;
};

Config default_config() noexcept;
// Fail-closed validation. `reason` receives a stable token on failure.
bool validate_config(const Config & config, std::string * reason = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Per-run record
// ---------------------------------------------------------------------------

struct RunRecord {
    TaskFamily family = TaskFamily::Contraction;
    Mechanism arm = Mechanism::PlainFixedCount;
    std::string task_name;
    std::string arm_name;
    uint64_t task_seed = 0u;
    uint32_t dim = 0u;

    RunStatus status = RunStatus::NoDataInvalidConfig;
    std::string reason; // status_token(status)

    // Measured F calls inside the arm (R312 score calls included), the arm's
    // own self-report (when it has one) and the hard matched budget.
    uint64_t arm_evaluations = 0u;
    uint64_t self_reported_evaluations = 0u;
    uint32_t loop_iterations = 0u;
    uint32_t accepted_steps = 0u;
    uint32_t rejected_steps = 0u;
    uint32_t fallback_count = 0u;

    // Modelled logical traffic and peak state footprint (documented model, not
    // allocator measurements).
    uint64_t logical_bytes = 0u;
    uint64_t state_bytes = 0u;

    double initial_residual = 0.0;
    double final_residual = 0.0; // exact RMS ||F(h)-h|| of the returned state
    double best_residual = 0.0;
    double task_error = 0.0;     // family metric (lower is better)

    bool converged = false; // final_residual <= task residual tolerance
    bool solved = false;    // converged and task_error <= family target
    bool diverged = false;
    bool deterministic = true;
    bool receipt_verified = false;
    std::string arm_receipt_sha256; // R308 certificate / R312 receipt / local seal

    // Informational only: excluded from canonical JSON and from every ranking.
    double wall_ms = 0.0;
};

// ---------------------------------------------------------------------------
// Matched-control comparison and family summary
// ---------------------------------------------------------------------------

enum class ComparisonOutcome : int32_t {
    Win = 0,     // arm strictly better than its matched control
    Parity = 1,  // indistinguishable under the task metric
    Loss = 2,    // arm strictly worse
    NoEvidence = 3, // both arms produced no finite evidence
};

const char * comparison_outcome_name(ComparisonOutcome outcome) noexcept;

struct MatchedControl {
    Mechanism arm = Mechanism::PlainFixedCount;
    Mechanism control = Mechanism::PlainFixedCount;
    ComparisonOutcome outcome = ComparisonOutcome::NoEvidence;
    double arm_error = 0.0;
    double control_error = 0.0;
    double delta_error = 0.0; // arm_error - control_error (negative is better)
    bool arm_solved = false;
    bool control_solved = false;
};

struct FamilySummary {
    TaskFamily family = TaskFamily::Contraction;
    std::string task_name;
    bool any_solved = false;
    bool all_failed = false; // expected for the divergent trap family
    std::string best_arm;   // empty when nothing produced finite evidence
    double best_error = 0.0;
    std::vector<Mechanism> ranking;       // best -> worst
    std::vector<Mechanism> pareto;        // (evaluations, error) front
    std::vector<Mechanism> pareto_bytes;  // (state bytes, error) front
    std::vector<MatchedControl> controls;
    std::vector<Mechanism> honest_negatives; // advanced arms at parity/loss
};

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

struct Report {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    std::string claim;
    std::string boundary;

    RunStatus status = RunStatus::Ok;
    std::string reason = "OK";

    Config config;
    std::vector<TaskFamily> resolved_tasks;
    std::vector<Mechanism> resolved_arms;
    std::vector<std::string> adapter_notes;

    std::vector<RunRecord> runs;
    std::vector<FamilySummary> families;

    uint32_t solved_runs = 0u;
    uint32_t ok_runs = 0u;
    uint32_t nodata_runs = 0u;
    uint32_t red_runs = 0u;
    bool deterministic = true;

    // Informational timing summary (excluded from the receipt).
    double wall_ms = 0.0;

    std::string receipt_sha256;
};

// Runs the selected families x arms with one shared budget. Never throws for
// caller-controlled content; invalid configuration returns a sealed report
// with typed NODATA and no runs.
Report run_benchmark(const Config & config);

// Canonical JSON document (fixed field order, no wall time) including the
// receipt digest as its last field.
std::string canonical_report_json(const Report & report);
// SHA-256 over the canonical body (the same document without the receipt
// field). Lowercase 64-character hex.
std::string compute_receipt_sha256(const Report & report);
// Recomputes the canonical body digest and checks structural invariants.
bool verify_report(const Report & report, std::string * error = nullptr) noexcept;

// Self-contained FIPS 180-4 SHA-256, lowercase 64-character hex.
std::string sha256_hex(std::string_view data);
bool is_sha256_hex(std::string_view hex) noexcept;

} // namespace loop_bench
} // namespace cyber_llama
