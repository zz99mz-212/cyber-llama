#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic latent loop trajectory search / beam-recombination
// reasoning prototype (clean-room, R312).
//
// This is a standalone, model-agnostic, purely CLASSICAL CPU C++17 prototype.
// There is no quantum algorithm, no quantum/consciousness claim, no random
// sampling, no wall clock, no filesystem/network access and no llama/ggml
// dependency. Callers supply a deterministic loop transition operator F(x),
// a state score readout (energy/error), and an optional independent
// verifier/judge callback through plain C function pointers with an opaque
// context. Built-in SYNTHETIC environments provide planted-structure fixtures
// plus matched unimodal and random-trap controls.
//
// What it does (Method::BeamRecombine):
//   * evaluates a latent trajectory at loop boundaries and expands a top-B
//     diverse beam from cached next states using deterministic directional
//     perturbations and (on stagnation) a bounded phase-shifted restart;
//   * ranks candidates by residual + energy (+ optional independent verifier
//     score) and keeps the beam diverse with a deterministic similarity
//     penalty (no duplicates overcount);
//   * performs bounded consensus recombinations of the top-k beam states,
//     accepting only strict improvements and rolling back harmful finite
//     recombinations to the anchored best state;
//   * halts adaptively on planted-success gates, residual convergence,
//     stagnation patience, loop horizon, or deterministic evaluation/byte
//     budgets; explicit budget exhaustion fails closed with typed NODATA;
//   * emits a canonical JSON receipt bound to input, result and a
//     domain-separated SHA-256 signature (deterministic integrity MAC, not a
//     secret-key signature), with tamper verification.
//
// Matched controls (same evaluator, scoring, budgets and receipt machinery):
//   * BanachSingle  - single damped Picard/F iteration, no branching;
//   * HeunSingle    - single midpoint RK2 integration of dh/ds = F(h) - h
//                     (two F evaluations per loop), no branching;
//   * GreedyBeam    - best-of-B proposals per loop, width 1, no recombination;
//   * FixedDepth    - single Banach trajectory for exactly fixed_depth loops,
//                     ignoring success/adaptive early halt.
//
// Built-in synthetic tasks:
//   * MultiBranch  - local attractor + deeper planted branches; branching finds
//                    the deep well while a single trajectory stays local.
//   * Associative  - two complementary partial attractors; no single trajectory
//                    reaches the consensus target, recombination does.
//   * Retrieval    - gate must be opened to retrieve the planted memory vector.
//   * Optimization - nonconvex double-well with a barrier: beam keeps the
//                    delayed-payoff arm that greedy discards.
//   * Unimodal     - single convex contraction; honest parity/single control
//                    advantage because exploration cannot help.
//   * RandomTrap   - deterministic pseudo-random wells with an unreachable
//                    success threshold; honest negative for every method.
//
// Fail-closed typed statuses: missing verifier / verifier unavailable /
// budget exhaustion / invalid config are NODATA; non-finite values, numeric
// divergence, verifier independence violation, invalid verifier score,
// callback shape mismatch and tamper are RED. No claim is made about live LLM
// accuracy or production wiring; test fixtures are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace latent_loop_search {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHardMaxDim = 64u;
inline constexpr uint32_t kHardMaxBeam = 32u;
inline constexpr uint32_t kHardMaxLoops = 128u;
inline constexpr uint32_t kHardMaxEvaluations = 65536u;
inline constexpr uint32_t kHardMaxRestarts = 16u;
inline constexpr uint32_t kHardMaxPerturbPerParent = 8u;
inline constexpr uint32_t kHardMaxRecombinationTopK = 32u;
inline constexpr size_t kMaxTaskIdBytes = 128u;
inline constexpr size_t kMaxPlaneIdBytes = 128u;
inline constexpr uint32_t kInvalidCandidateId = 0xFFFFFFFFu;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note: synthetic/prototype scope, classical CPU only, no quantum claim.
const char * scope_note() noexcept;

// Self-contained FIPS 180-4 SHA-256, lowercase 64-character hex digest.
std::string sha256_hex(std::string_view data);
bool is_sha256_hex(std::string_view hex) noexcept;

// Deterministic logical byte model for budget accounting (not allocator size).
uint64_t logical_evaluation_bytes(uint32_t dim) noexcept;
uint64_t logical_verifier_bytes(uint32_t dim) noexcept;

// ---------------------------------------------------------------------------
// Status / stop reason / labels
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // Typed absence (NODATA): contract/input/budget not satisfiable.
    NoDataInvalidConfig = -1,
    NoDataInvalidEnvironment = -2,
    NoDataMissingVerifier = -3,
    NoDataVerifierUnavailable = -4,
    NoDataBudgetExhausted = -5,
    NoDataCallbackFailed = -6,
    // Fail-closed rejection (RED): integrity / numeric / independence.
    RedNonFinite = 10,
    RedDiverged = 11,
    RedVerifierNotIndependent = 12,
    RedVerifierInvalidScore = 13,
    RedTamper = 14,
    RedCallbackShape = 15,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class StopReason : int32_t {
    None = 0,
    Solved = 1,
    ResidualConverged = 2,
    Stagnant = 3,
    MaxLoops = 4,
    BudgetEvaluations = 5,
    BudgetBytes = 6,
    FixedDepth = 7,
    Error = 8,
};

const char * stop_reason_name(StopReason reason) noexcept;
const char * stop_reason_token(StopReason reason) noexcept;

enum class Method : int32_t {
    BeamRecombine = 0,
    BanachSingle = 1,
    HeunSingle = 2,
    GreedyBeam = 3,
    FixedDepth = 4,
};

const char * method_name(Method method) noexcept;

enum class SyntheticTask : int32_t {
    Custom = 0,
    MultiBranch = 1,
    Associative = 2,
    Retrieval = 3,
    Optimization = 4,
    Unimodal = 5,
    RandomTrap = 6,
};

const char * synthetic_task_name(SyntheticTask task) noexcept;

enum class CallbackStatus : int32_t {
    Ok = 0,
    Missing = 1,
    NonFinite = 2,
    Diverged = 3,
    Tamper = 4,
    Error = 5,
};

const char * callback_status_name(CallbackStatus status) noexcept;

// ---------------------------------------------------------------------------
// Environment callback interfaces (all deterministic, caller-owned context)
// ---------------------------------------------------------------------------

struct TransitionRequest {
    const double * state = nullptr; // dim finite doubles
    uint32_t dim = 0;
    uint32_t depth = 0;
    uint32_t candidate_id = 0;
    uint64_t seed = 0;
    uint64_t task_seed = 0;
};

struct TransitionOutput {
    std::vector<double> next_state; // must hold exactly dim finite doubles
};

using TransitionCallback = CallbackStatus (*)(const TransitionRequest &,
                                              TransitionOutput &, void *);

struct ScoreRequest {
    const double * state = nullptr; // dim finite doubles
    uint32_t dim = 0;
    uint32_t depth = 0;
    uint64_t task_seed = 0;
};

struct ScoreOutput {
    double energy = 0.0; // finite task energy at state (lower is better)
    double error = 0.0;  // finite diagnostic/planted distance; may be 0
};

using ScoreCallback = CallbackStatus (*)(const ScoreRequest &, ScoreOutput &,
                                         void *);

struct JudgeRequest {
    uint32_t candidate_id = 0;
    uint32_t parent_id = kInvalidCandidateId;
    uint32_t depth = 0;
    uint64_t seed = 0;
    const double * state = nullptr;
    uint32_t dim = 0;
    double residual = 0.0;
    double energy = 0.0;
    double error = 0.0;
    std::string state_sha256;
};

struct JudgeOutput {
    std::string judge_id;
    double score = 0.0; // finite, in [0,1]; >= verifier_pass_threshold passes
};

using JudgeCallback = CallbackStatus (*)(const JudgeRequest &, JudgeOutput &,
                                         void *);

struct Environment {
    std::string task_id;
    SyntheticTask synthetic_task = SyntheticTask::Custom;
    uint32_t dim = 0;
    std::vector<double> initial_state;
    // Success gate: energy <= success_energy and (success_residual <= 0 or
    // residual <= success_residual), plus verifier pass when a verifier is used.
    double success_energy = 0.0;
    double success_residual = 0.0;
    uint64_t task_seed = 0;
    // Custom operators (required iff synthetic_task == Custom). For built-ins
    // these must be null and the built-in planted operators are used.
    TransitionCallback transition = nullptr;
    ScoreCallback score = nullptr;
    void * ctx = nullptr;
};

// Built-in deterministic synthetic environment. dim must be >= 2 (>= 4 for
// Retrieval) and <= kHardMaxDim; default 8. Unknown/invalid kind returns an
// environment that fails validate_environment.
Environment make_synthetic_environment(SyntheticTask task, uint64_t seed = 0u,
                                       uint32_t dim = 8u);

struct Config {
    Method method = Method::BeamRecombine;
    uint64_t seed = 0u;

    uint32_t beam_width = 6u;          // [1, kHardMaxBeam]
    uint32_t max_loops = 12u;          // [1, kHardMaxLoops]
    uint32_t max_evaluations = 512u;   // [1, kHardMaxEvaluations]
    uint64_t max_bytes = 0u;           // 0 = unlimited; else hard byte cap

    uint32_t perturb_per_parent = 2u; // [0, kHardMaxPerturbPerParent]
    double perturbation_scale = 0.9;  // finite, [0, 100]
    double perturbation_decay = 0.85; // finite, (0, 1]
    uint32_t max_restarts = 2u;        // [0, kHardMaxRestarts]
    uint32_t restart_patience = 2u;    // [1, kHardMaxLoops]
    uint32_t stagnation_patience = 4u; // [1, kHardMaxLoops]
    bool adaptive_halt = true;
    bool enable_recombination = true;
    bool enable_restart = true;
    uint32_t recombination_top_k = 3u; // [1, kHardMaxRecombinationTopK]
    double diversity_weight = 0.35;    // finite, [0, 8]
    double residual_weight = 0.25;     // finite, [0, 8]
    double verifier_weight = 0.5;      // finite, [0, 8]
    double verifier_pass_threshold = 0.5; // finite, [0, 1]
    double halt_residual_tol = 1.0e-5; // finite, >= 0
    double convergence_delta = 1.0e-6; // finite, >= 0
    double divergence_norm = 1.0e3;    // finite, > 0
    double max_norm_ratio = 8.0;       // finite, > 0
    double heun_step = 0.5;            // finite, (0, 1]
    uint32_t fixed_depth = 6u;         // [1, kHardMaxLoops]

    bool require_verifier = false;
    std::string producer_id = "looped-reasoner";
    std::string verifier_id = "independent-judge";
    JudgeCallback judge = nullptr;
    void * judge_ctx = nullptr;
};

struct CandidateRecord {
    uint32_t id = 0u;
    uint32_t parent_id = kInvalidCandidateId;
    uint32_t depth = 0u;
    std::string origin; // initial|transition|perturbation|recombination|restart
    double residual = 0.0;
    double energy = 0.0;
    double latent_error = 0.0;
    double rank_score = 0.0;
    double verifier_score = 0.0;
    bool verifier_used = false;
    bool verifier_passed = false;
    bool recombined = false;
    bool rolled_back = false;
    std::string state_sha256;
    std::vector<double> state;
};

struct Receipt {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    std::string task_id;
    std::string task_kind;
    uint64_t task_seed = 0u;
    Method method = Method::BeamRecombine;
    std::string method_name;
    uint64_t seed = 0u;
    uint32_t dim = 0u;
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    StopReason stop_reason = StopReason::None;
    std::string stop_reason_token;
    bool solved = false;
    bool has_final_state = false;
    bool converged = false;
    bool used_verifier = false;
    bool verifier_passed = false;
    uint32_t evaluations = 0u;
    uint32_t verifier_calls = 0u;
    uint64_t bytes_used = 0u;
    uint32_t loops_completed = 0u;
    uint32_t candidates_evaluated = 0u;
    uint32_t candidates_rejected = 0u;
    uint32_t duplicate_proposals = 0u;
    uint32_t recombinations_attempted = 0u;
    uint32_t recombinations_accepted = 0u;
    uint32_t recombinations_rolled_back = 0u;
    uint32_t restarts = 0u;
    double initial_energy = 0.0;
    double initial_residual = 0.0;
    double final_energy = 0.0;
    double final_residual = 0.0;
    double final_latent_error = 0.0;
    double best_rank_score = 0.0;
    double energy_improvement = 0.0;
    double final_diversity = 0.0;
    double verifier_pass_threshold = 0.0;
    std::vector<double> final_state;
    std::vector<CandidateRecord> final_beam;
    std::string environment_sha256;
    std::string input_sha256;
    std::string result_sha256;
    std::string receipt_sha256;
    std::string signature;
    std::string signature_scheme;
};

// Validation helpers (do not check callback presence for require_verifier;
// run() reports that as typed NODATA:missing-verifier).
bool validate_config(const Config & config, std::string * reason = nullptr) noexcept;
bool validate_environment(const Environment & env,
                          std::string * reason = nullptr) noexcept;

// Primary entry point: dispatches on config.method. Never throws for
// caller-controlled content; malformed/non-finite/divergent input fails closed
// with a sealed typed receipt.
Receipt run(const Environment & env, const Config & config);

// Convenience matched-control entry points (copy config, set method).
Receipt run_beam_recombine(const Environment & env, const Config & config);
Receipt run_banach_single(const Environment & env, const Config & config);
Receipt run_heun_single(const Environment & env, const Config & config);
Receipt run_greedy_beam(const Environment & env, const Config & config);
Receipt run_fixed_depth(const Environment & env, const Config & config);

// Canonical hashing / sealing / verification.
std::string compute_environment_sha256(const Environment & env);
std::string compute_input_sha256(const Environment & env, const Config & config);
std::string canonical_receipt_json(const Receipt & receipt);
std::string compute_result_sha256(const Receipt & receipt);
std::string compute_receipt_sha256(const Receipt & receipt);
std::string compute_receipt_signature(const Receipt & receipt);
void seal_receipt(Receipt & receipt);
// Verifies canonical digest, domain signature, status/reason consistency,
// result digest and (for the env/config overload) input binding.
bool verify_receipt(const Receipt & receipt, std::string * error = nullptr);
bool verify_receipt(const Receipt & receipt, const Environment & env,
                    const Config & config, std::string * error = nullptr);

} // namespace latent_loop_search
} // namespace cyber_llama
