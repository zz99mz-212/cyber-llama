#pragma once

// -----------------------------------------------------------------------------
// nextgen_loop_orchestrator.hpp - unified next-generation loop controller.
//
// SCOPE / CLAIM BOUNDARY (read first)
// -----------------------------------
// This is a purely CLASSICAL CPU, deterministic C++17 prototype. It owns no
// threads, performs no I/O, calls no model and touches neither the llama.cpp KV
// cache nor the C ABI. There is no quantum algorithm, no quantum speedup claim,
// no physical-spacetime claim and no consciousness claim. Every task fixture in
// the unit test is SYNTHETIC (hand-written deterministic operators), so a green
// test is not a live-model accuracy claim and this module has no production
// call path.
//
// What this is
// ------------
// One per-request controller/executor over a caller-supplied synthetic looped
// core operator
//     h_{k+1} = F(h_k),        h* = F(h*)
// that routes one request to one loop mechanism and executes it under a single
// global evaluation/byte budget, composing the completed loop prototypes:
//
//   R308 implicit_loop_solver   Anderson / Nesterov / DOPRI5 implicit solves
//   R310 multi_timescale_loop  slow associative memory proposal
//   R312 latent_loop_search     latent beam search / recombination
//   R313 loop_kv_memory_bus     loop-indexed KV storage with the 1.25 invariant
//   R321 loop_latent_steer      goal/evidence/constraint latent steering
//   R119 adaptive_halt          optional halt/continue advisor (never a pass)
//
// Mechanisms (all measured against the SAME core operator):
//   Plain            fixed-count damped Picard, no early exit (control)
//   Banach           damped Picard with residual early exit (default control)
//   Heun             explicit midpoint RK2 of dh/ds = F(h) - h (2 evals/pass)
//   ImplicitAnderson R308 Anderson acceleration
//   ImplicitNesterov R308 heavy-ball / Nesterov momentum
//   ImplicitDopri    R308 adaptive Dormand-Prince residual ODE
//   MultiTimescale   R310 memory proposal, accepted only if the core improves,
//                    then Banach polish on the remaining budget
//   BeamSearch       R312 beam/recombination on the shared core callbacks
//   Steered          R321 steering direction applied to the shared core, then
//                    Banach polish; evidence is validated by R321
//   LoopKv           Banach trajectory stored through the R313 memory bus with
//                    final-pass-only commit and the KV <= 1.25 invariant
//
// Policies are either Orchestrated (route by task hint + a 2-evaluation probe)
// or a Fixed* single-mechanism control. Orchestrated may fall back to a safe
// Banach/plain run when the routed module is unavailable or fails, and the
// receipt records the degraded reason; a required gate is never bypassed by a
// fallback.
//
// Gates (all enforced, typed and recorded)
// ---------------------------------------
//   * convergence/residual: the authoritative final residual is recomputed at
//     the returned state; absence of a residual (budget exhausted) is never a
//     pass;
//   * verifier: optional independent callback; independence is checked
//     structurally (producer id != verifier id and verifier context differs
//     from the core context) and an invalid score is RED, never a fake zero;
//   * final-pass-only commit: the persistent state is committed only when the
//     final pass completed and every gate passed (`commit_loop == loops-1`);
//     post_commit_mutations must stay 0; a config asking for intermediate
//     commits is RED:unsafe-commit;
//   * loop-KV budget: kv_bytes_looped / kv_bytes_base <= 1.25, else
//     RED:kv-budget-exceeded.
//
// Statuses are typed: "OK", "NODATA:<reason>" or "RED:<reason>". Absence of
// evidence is never a pass. Every receipt is canonical text sealed with a
// clean-room SHA-256 and can be tamper-verified.
//
// Seams (documented, not modified here)
// -------------------------------------
//   * looped_transformer (Plan 42): LoopMode / loop_should_commit_state /
//     evaluate_loop_kv_budget are mirrored, not edited.
//   * llama-graph: the core is an opaque function pointer; no graph changes.
//   * server / runtime_profiles: this is a policy object a future server could
//     own per request; nothing is wired into the server or a profile.
//   * Plan 48 (multi-hop) / Plan 49 (native reasoning): hop and mechanism
//     choices stay caller-supplied hints; no scheduler or model is touched.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace nextgen_loop {

inline constexpr uint32_t kSchemaVersion          = 1u;
inline constexpr uint32_t kHardMaxDim             = 64u;
inline constexpr uint32_t kHardMaxLoops           = 64u;
inline constexpr uint32_t kHardMaxEvaluations     = 65536u;
inline constexpr uint32_t kHardMaxProbes          = 4u;
inline constexpr uint32_t kMaxTokenMapEntries     = 4096u;

// Same hard ratio as Plan 42 (KG-42-3 / INV-42-4) and R313.
inline constexpr double kLoopKvMaxRatio = 1.25;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Scope statement: synthetic classical CPU prototype, no quantum/physical claim.
const char * claim() noexcept;
// One-line audit note for receipts and test banners.
const char * boundary_notice() noexcept;

// -----------------------------------------------------------------------------
// 1. Callback interfaces
// -----------------------------------------------------------------------------

// Deterministic looped core operator. Returns 0 on success; a non-zero return
// is a typed operator failure. A non-finite output is RED:non-finite.
using CoreFn = int32_t (*)(const double * h, double * out, int32_t dim, void * ctx);

// Independent verifier/judge over the final state. Returns 0 on success and
// writes a finite score in [0, 1]; `residual` is the authoritative residual of
// `h` (negative when unknown). Non-zero = verifier unavailable (typed NODATA).
using VerifierFn = int32_t (*)(const double * h, int32_t dim, double residual,
                               double * score, void * ctx);

// -----------------------------------------------------------------------------
// 2. Task families, mechanisms, policies
// -----------------------------------------------------------------------------

// Family is a routing hint from the caller (or the test fixture), never a
// claim about a live model. Unknown lets the probe decide.
enum class TaskFamily : int32_t {
    Unknown = 0,
    Contraction = 1,    // strongly contracting; Banach is cheapest
    IllConditioned = 2, // anisotropic contraction; acceleration helps
    Rotation = 3,       // non-normal / rotating Jacobian; RK2 helps
    Associative = 4,    // associative recall; slow memory helps
    Retrieval = 5,      // a gate must open; steering helps
    Optimization = 6,   // nonconvex; branching helps
    Unimodal = 7,       // single convex well; honest parity expected
    Random = 8,         // deterministic pseudo-random map; no win expected
    Divergence = 9,     // expanding map; must fail closed, never pass
};

const char * task_family_name(TaskFamily family) noexcept;

enum class Mechanism : int32_t {
    Plain = 0,
    Banach = 1,
    Heun = 2,
    ImplicitAnderson = 3,
    ImplicitNesterov = 4,
    ImplicitDopri = 5,
    MultiTimescale = 6,
    BeamSearch = 7,
    Steered = 8,
    LoopKv = 9,
};

const char * mechanism_name(Mechanism mechanism) noexcept;

enum class Policy : int32_t {
    Orchestrated = 0,
    FixedPlain = 1,
    FixedBanach = 2,
    FixedHeun = 3,
    FixedAnderson = 4,
    FixedNesterov = 5,
    FixedDopri = 6,
    FixedBeam = 7,
    FixedSteered = 8,
    FixedMemory = 9,
    FixedLoopKv = 10,
};

const char * policy_name(Policy policy) noexcept;
bool policy_is_orchestrated(Policy policy) noexcept;
// Mechanism a Fixed* policy selects; Orchestrated returns Mechanism::Banach as
// a neutral sentinel (routing decides the real one).
Mechanism policy_mechanism(Policy policy) noexcept;

// -----------------------------------------------------------------------------
// 3. Typed status
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // Typed absence (NODATA): the contract/input/budget is not satisfiable.
    NoDataInvalidConfig    = -1,
    NoDataEmpty            = -2,
    NoDataBudgetExhausted  = -3,
    NoDataVerifierMissing  = -4,
    NoDataVerifierUnavailable = -5,
    NoDataVerifierRejected = -6,
    NoDataModuleUnavailable = -7,
    NoDataNotConverged     = -8,
    // Fail-closed rejection (RED): integrity / numeric / independence.
    RedNonFinite           = -10,
    RedDiverged            = -11,
    RedOperatorError       = -12,
    RedVerifierNotIndependent = -13,
    RedVerifierInvalidScore = -14,
    RedKvBudgetExceeded    = -15,
    RedUnsafeCommit        = -16,
    RedTamper              = -17,
    RedModuleRejected      = -18,
};

// "OK", "NODATA:<reason>" or "RED:<reason>"; never a bare assertion.
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool status_nodata(Status status) noexcept;
bool status_red(Status status) noexcept;

// -----------------------------------------------------------------------------
// 4. Configuration
// -----------------------------------------------------------------------------

struct Config {
    Policy policy = Policy::Orchestrated;
    TaskFamily task_hint = TaskFamily::Unknown;

    int32_t  max_loops = 12;          // [1, kHardMaxLoops] per mechanism
    uint32_t max_evaluations = 512;   // [1, kHardMaxEvaluations] global
    uint64_t max_bytes = 0;           // 0 = unlimited; global logical byte cap

    double tol = 1e-8;                // residual RMS target, > 0
    double damping = 1.0;             // Banach blend in (0, 1]
    double heun_step = 0.5;           // Heun step in (0, 1]
    double divergence_limit = 1e6;    // residual/norm multiple of the initial scale

    bool require_convergence = false; // documentation gate; unconverged is NODATA
    bool require_verifier = false;    // a verifier must pass before commit
    bool enable_fallback = true;      // safe Banach/plain fallback
    bool enable_beam = true;
    bool enable_steering = true;
    bool enable_memory = true;
    bool enable_kv = true;            // run the R313 KV invariant gate
    bool use_halt_advisor = false;    // R119 advisor may spend leftover budget

    // Independent verifier. Absence is typed NODATA, never a fake pass.
    VerifierFn verifier = nullptr;
    void * verifier_ctx = nullptr;
    std::string producer_id = "nextgen-loop-orchestrator";
    std::string verifier_id = "independent-verifier";
    double verifier_pass_threshold = 0.5;

    // Final-pass-only commit is mandatory in this prototype.
    bool commit_final_only = true;

    // Loop-KV (R313) parameters. head_dim is independent of the latent dim: the
    // bus models a KV payload, not the latent vector itself.
    uint32_t kv_head_dim = 256;
    uint32_t kv_rows_per_pass = 2;
    uint32_t kv_n_loops = 4;          // >= 3 for a shadow pass
    double   kv_max_ratio = kLoopKvMaxRatio;
    uint64_t kv_hot_budget_bytes = 0; // 0 = unbounded HOT tier

    uint64_t seed = 0x9e3779b97f4a7c15ull;
};

Config default_config();
// Explicit, documented validation. Never silently clamps.
bool validate_config(const Config & config, std::string * reason = nullptr) noexcept;

struct Request {
    std::string task_id = "synthetic-task";
    TaskFamily family = TaskFamily::Unknown;
    int32_t dim = 0;                 // [1, kHardMaxDim]
    CoreFn core = nullptr;
    void * core_ctx = nullptr;
    std::vector<double> initial;     // exactly dim finite doubles
    // Optional scoring target (synthetic planted optimum). Used by beam ranking
    // and by the tests' comparison metric; never by plain/Banach updates.
    std::vector<double> target;      // empty or exactly dim
    // Optional contiguous token map for per-token reporting (R308 seam).
    const int32_t * token_of_element = nullptr;
    int32_t n_tokens = 0;
};

bool validate_request(const Request & request, const Config & config,
                      std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// 5. Deterministic helpers
// -----------------------------------------------------------------------------

// Self-contained clean-room SHA-256, lowercase 64-char hex.
std::string sha256_hex(std::string_view data);
std::string sha256_hex(const void * data, size_t len);

// Documented logical byte model: one core evaluation moves dim doubles in and
// dim doubles out (16 bytes per element). Not allocator size.
uint64_t logical_eval_bytes(uint32_t dim) noexcept;

// Final-pass-only commit rule (mirrors looped_transformer's rule): the last
// loop index is the only committable pass.
bool commit_rule(int32_t loop_index, int32_t loops) noexcept;

// looped/base ratio invariant; base == looped == 0 is 1.0, base == 0 with
// looped > 0 is over budget. Inclusive boundary at max_ratio.
bool kv_budget_invariant(uint64_t kv_bytes_base, uint64_t kv_bytes_looped,
                         double max_ratio = kLoopKvMaxRatio) noexcept;

// -----------------------------------------------------------------------------
// 6. Probing and routing
// -----------------------------------------------------------------------------

struct ProbeStats {
    bool failed = false;
    Status status = Status::Ok;
    uint32_t evaluations = 0;
    uint32_t bytes = 0;
    double initial_residual = 0.0;
    double contraction = 1.0; // ||r1|| / ||r0||
    double alignment = 0.0;   // cos(r0, r1)
    double anisotropy = 1.0;  // max/min per-coordinate residual ratio
};

// Deterministic probe using at most max_probes core evaluations (bounded by
// kHardMaxProbes). Failures are typed; a non-finite probe is RED:non-finite.
ProbeStats probe_core(const Request & request, uint32_t max_probes = 2u);

struct RouteDecision {
    Mechanism primary = Mechanism::Banach;
    Mechanism fallback = Mechanism::Plain;
    bool probe_used = false;
    uint32_t probe_evaluations = 0;
    double probe_contraction = 1.0;
    double probe_alignment = 0.0;
    double probe_anisotropy = 1.0;
    std::string reason = "OK:route-default";
};

RouteDecision route_from_probe(const Request & request, const Config & config,
                               const ProbeStats & probe);
// Probes internally (2 evaluations); run() charges these to the global budget.
RouteDecision route(const Request & request, const Config & config);

// -----------------------------------------------------------------------------
// 7. Mechanism outcomes
// -----------------------------------------------------------------------------

struct MechanismOutcome {
    Mechanism mechanism = Mechanism::Banach;
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";

    std::vector<double> state; // working iterate (not necessarily committed)
    int32_t loops = 0;
    uint32_t evaluations = 0;
    uint64_t bytes = 0;

    double initial_residual = 0.0;
    double final_residual = -1.0; // -1 = unknown (never a pass)
    double best_residual = -1.0;
    bool residual_known = false;
    bool converged = false;

    bool verifier_used = false;
    bool verifier_passed = false;
    double verifier_score = -1.0;

    // Sub-module receipt (R308 certificate, R310/R312/R313/R321 receipt).
    std::string module_receipt_sha256;
    bool module_receipt_valid = false;
    uint32_t module_work_units = 0;
    int32_t refinement_loops = 0;
    double module_residual_before = -1.0;
    double module_residual_after = -1.0;

    bool committed = false;
    uint32_t commit_loop = 0;
    uint32_t post_commit_mutations = 0;

    bool kv_checked = false;
    bool kv_within_budget = true;
    double kv_ratio = 1.0;
    double kv_max_ratio = kLoopKvMaxRatio;
    uint64_t kv_bytes_base = 0;
    uint64_t kv_bytes_looped = 0;
    bool kv_committed = false;
    uint32_t kv_committed_loop = 0;

    bool fell_back = false;
    Mechanism fallback_from = Mechanism::Plain;

    bool halt_used = false;
    bool halt_claimed_convergence = false; // always false: advisor is not a pass
    std::string halt_decision;
    std::string halt_reason;
    std::string halt_receipt_sha256;
};

// Executes one mechanism against `request` with an isolated budget. run() uses
// the same executor under its shared global budget.
MechanismOutcome run_mechanism(const Request & request, const Config & config,
                               Mechanism mechanism, uint32_t eval_budget,
                               uint64_t byte_budget);

// -----------------------------------------------------------------------------
// 8. Receipt
// -----------------------------------------------------------------------------

struct Receipt {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    std::string boundary_notice;

    std::string task_id;
    TaskFamily family = TaskFamily::Unknown;
    std::string family_name;
    Policy policy = Policy::Orchestrated;
    std::string policy_name;

    Mechanism routed_primary = Mechanism::Banach;
    Mechanism routed_fallback = Mechanism::Plain;
    std::string route_reason;
    bool probe_used = false;
    uint32_t probe_evaluations = 0;
    double probe_contraction = 1.0;
    double probe_alignment = 0.0;
    double probe_anisotropy = 1.0;

    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    uint64_t seed = 0;
    int32_t dim = 0;
    int32_t max_loops = 0;
    uint32_t eval_budget = 0;
    uint32_t evaluations_used = 0;
    uint64_t byte_budget = 0;
    uint64_t bytes_used = 0;

    bool converged = false;
    bool residual_known = false;
    double initial_residual = -1.0;
    double final_residual = -1.0;
    double best_residual = -1.0;

    bool verifier_required = false;
    bool verifier_used = false;
    bool verifier_passed = false;
    bool verifier_independent = false;
    double verifier_score = -1.0;
    double verifier_threshold = 0.5;

    bool committed = false;
    uint32_t commit_loop = 0;
    uint32_t post_commit_mutations = 0;

    bool fallback_used = false;
    Mechanism fallback_from = Mechanism::Plain;
    std::string degraded_reason;

    bool kv_checked = false;
    bool kv_within_budget = true;
    double kv_ratio = 1.0;
    double kv_max_ratio = kLoopKvMaxRatio;
    uint64_t kv_bytes_base = 0;
    uint64_t kv_bytes_looped = 0;

    bool halt_used = false;
    bool halt_claimed_convergence = false;
    std::string halt_decision;
    std::string halt_reason;
    std::string halt_receipt_sha256;

    std::vector<MechanismOutcome> attempts;

    // Diagnostic working iterate (may be present on NODATA/RED) and the
    // committed answer (present only when `committed`).
    bool has_working_state = false;
    std::vector<double> working_state;
    bool has_final_state = false;
    std::vector<double> final_state;

    std::string input_sha256;
    std::string result_sha256;
    std::string receipt_sha256;
    std::string canonical_bytes; // canonical text that was hashed
};

// Canonical receipt text (deterministic field order, %.17g doubles).
std::string canonical_receipt(const Receipt & receipt);
std::string compute_input_sha256(const Request & request, const Config & config);
std::string compute_result_sha256(const Receipt & receipt);
// Fills canonical_bytes, input/result/receipt digests. Returns false (and leaves
// the digests empty) when the receipt is structurally invalid.
bool seal_receipt(Receipt & receipt);
// Recomputes everything and compares. Typed error on mismatch.
bool verify_receipt(const Receipt & receipt, std::string * error = nullptr);

// -----------------------------------------------------------------------------
// 9. Entry points
// -----------------------------------------------------------------------------

// Full per-request execution: validation, routing, primary + optional fallback,
// gates, commit, KV invariant, optional halt advisor, sealed receipt.
Receipt run(const Request & request, const Config & config);
// Convenience: same request with a policy override (used by matched controls).
Receipt run_policy(const Request & request, const Config & config, Policy policy);

} // namespace nextgen_loop
} // namespace cyber_llama
