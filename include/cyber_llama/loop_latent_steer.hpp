#pragma once

// -----------------------------------------------------------------------------
// Goal/evidence-steered per-loop latent modulation (cyber-llama, clean-room).
//
// A deterministic SYNTHETIC looped-core prototype: a bounded per-loop steering
// vector is derived from a goal, grounded evidence claims and linear
// constraints (optionally modulated by a verifier signal), then combined with
// phase / momentum / residual gates and projected into a decaying trust region
// before it is added to the *working* latent. Plain recursion only iterates
// h <- F(h); here every loop decides whether, how much and in which direction
// to modulate the next iterate.
//
// Safety rules modelled by the prototype:
//   * the persistent recurrent state is committed on the FINAL pass only
//     (`loop_commits_state`), never on an intermediate loop;
//   * steering is applied to the ephemeral working iterate, never after a
//     commit (`loop_safe_for_steering`), and a config that asks for intermediate
//     commits is refused with RED:unsafe-intermediate-commit;
//   * every applied steering vector is norm-projected into a per-loop trust
//     region and an absolute cap.
//
// Evidence is validated before it can steer: rewritten content hashes,
// non-finite claims and quarantined material are typed failures, never a silent
// zero. Same-key claims that disagree are RED:evidence-conflict. Absence is
// NODATA:evidence-missing / NODATA:evidence-quarantined, never an empty success.
//
// Purely CLASSICAL CPU arithmetic. No quantum algorithm, no quantum speedup
// claim, no consciousness claim, no random sampling (the "random" control is a
// deterministic splitmix64 stream), no wall clock and no llama/ggml dependency.
// The synthetic fixtures in the unit test are not live-model accuracy claims and
// this module has no production call path.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace loop_steer {

inline constexpr uint32_t kReceiptVersion  = 1u;
inline constexpr int32_t  kHardMaxLoops    = 64;
inline constexpr int32_t  kHardMaxDim      = 64;
inline constexpr int32_t  kMaxEvidence     = 64;

// "classical-cpu-deterministic"
const char * execution_class() noexcept;
// Scope statement: synthetic classical CPU prototype; no quantum/consciousness claim.
const char * claim() noexcept;

enum class Status : int32_t {
    Ok                      = 0,
    NoDataInvalidConfig     = -1,
    NoDataShapeMismatch     = -2,
    NoDataNonFinite         = -3,
    NoDataEvidenceMissing   = -4,
    NoDataEvidenceQuarantined = -5,
    RedEvidenceConflict     = -6,
    RedEvidencePoisoned     = -7,
    RedDiverged             = -8,
    RedUnsafeCommit         = -9,
    NoDataNotConverged      = -10,
    Tampered                = -11,
};

// Typed reason string ("OK", "NODATA:<reason>" or "RED:<reason>").
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool status_red(Status status) noexcept;

// Matched-control / ablation modes over the same synthetic core.
enum class Mode : int32_t {
    Steered     = 0, // goal/evidence/constraint direction + all gates
    ZeroSteer   = 1, // same gates and bookkeeping, applied magnitude zero
    RandomSteer = 2, // deterministic random direction, norm-matched to Steered
    SteerOnly   = 3, // content direction, phase/momentum/residual gates off
    PhaseOnly   = 4, // phase gate only, content direction replaced by an axis
    PlainLoop   = 5, // damped Banach/Picard recursion, no steering
    HeunPlain   = 6, // explicit midpoint RK2 on dh/ds = F(h)-h, no steering
};

const char * mode_name(Mode mode) noexcept;

// One offered evidence claim. `content_sha256` must equal `claimed_sha256` for
// the claim to be accepted; present=false is absence; quarantined material is
// never steered on.
struct EvidenceClaim {
    uint64_t key            = 0;
    double   value          = 0.0;
    double   confidence     = 0.5; // [0, 1]
    uint64_t content_sha256 = 0;
    uint64_t claimed_sha256 = 0;
    bool     present        = true;
    bool     quarantined    = false;
};

struct EvidenceSummary {
    Status status = Status::Ok;
    int32_t accepted = 0;
    int32_t quarantined = 0;
    int32_t conflicts = 0;
    int32_t poisoned = 0;
    std::vector<std::string> notes;
    std::string digest;
};

// Validates and classifies evidence. RED on tamper/non-finite/conflict, NODATA
// when nothing usable is left, OK otherwise.
EvidenceSummary summarize_evidence(const std::vector<EvidenceClaim> & evidence);

struct Goal {
    // Desired latent point / direction (size dim). Empty = no goal.
    std::vector<double> target;
    // Per-coordinate preconditioner for the goal term and the objective
    // (size dim, every entry > 0). Empty = all ones.
    std::vector<double> curvature;
    // Linear constraints C h = d, row-major rows x dim.
    std::vector<double> constraint_matrix;
    std::vector<double> constraint_rhs;
    int32_t             constraint_rows = 0;
};

struct TaskConfig {
    int32_t dim   = 8;  // [1, kHardMaxDim]
    int32_t loops = 8;  // [1, kHardMaxLoops]
    uint64_t seed = 0x9e3779b97f4a7c15ull; // synthetic core generator
    double alpha  = 0.5; // damped Picard blend in (0, 1]
    double tol    = 1e-4;
    double constraint_tol = 1e-4;

    std::vector<double> initial; // size dim or empty (zeros)
    // Point the residual/success are scored against. Empty = use goal.target;
    // if that is empty too the residual is the fixed-point residual |F(h)-h|.
    // Keeping it separate lets a test steer toward a noisy goal while scoring
    // against ground truth (honest negative controls).
    std::vector<double> eval_target;

    Goal goal;
    std::vector<EvidenceClaim> evidence;
    bool require_evidence = true;

    Mode mode = Mode::Steered;

    // Steering weights (finite, >= 0, not all zero when steering).
    double goal_weight       = 1.0;
    double evidence_weight   = 0.8;
    double constraint_weight = 1.0;
    double verifier_weight   = 0.3;

    // Independent verifier signal. Absent = typed NODATA note, never a fake 0/1.
    bool   verifier_present = false;
    double verifier_score   = 0.0; // [0, 1]

    // Trust region: radius_p = clamp(trust_radius * trust_decay^p,
    //                                min_trust_radius, max_steer_norm).
    double trust_radius     = 0.5;
    double min_trust_radius = 1e-3;
    double trust_decay      = 0.97;
    double max_steer_norm   = 2.0;

    // Gates.
    bool    enable_phase     = true;
    bool    enable_momentum  = true;
    bool    enable_residual  = true;
    double  momentum         = 0.5; // [0, 1)
    int32_t warmup           = 1;   // first steerable loop
    int32_t phase_period     = 1;   // steer every phase_period loops after warmup
    double  residual_gate    = 1e-6; // no steering below this residual
    double  residual_reference = 0.0; // 0 = use the initial residual

    // Safety. Only the final pass may commit persistent recurrent state.
    bool   commit_at_final_only = true;
    double divergence_limit     = 1e6; // multiples of max(1, |h0|)
    uint64_t random_seed        = 0x123456789abcdefull; // RandomSteer control
};

// Explicit, documented clamping (loops/dim into hard bounds, alpha into
// (0,1], momentum into [0,1), trust parameters into positive ranges). run_loop
// never clamps silently: it validates the raw config and fails closed.
TaskConfig sanitize_config(const TaskConfig & cfg);
// OK or a typed NODATA/RED config reason.
Status validate_config(const TaskConfig & cfg) noexcept;
const char * config_reason(const TaskConfig & cfg) noexcept;

struct LoopStats {
    int32_t loops                 = 0;
    int32_t core_evals            = 0;
    int32_t steered_loops         = 0;
    int32_t gated_off             = 0;
    int32_t commits               = 0;
    int32_t post_commit_mutations = 0; // must stay 0
    double  initial_residual      = 0.0;
    double  final_residual        = 0.0;
    double  best_residual         = 0.0;
    double  constraint_violation  = 0.0;
    double  objective             = 0.0;
    double  final_steer_norm      = 0.0;
    double  max_steer_norm        = 0.0;
    bool    converged             = false;
    bool    success               = false;
};

struct Result {
    Status status = Status::NoDataInvalidConfig;
    Mode   mode = Mode::Steered;
    TaskConfig config;
    std::vector<double> h;          // final working latent
    std::vector<double> persistent; // committed recurrent state (final pass only)
    std::vector<double> steer_norm_per_loop;
    std::vector<int32_t> commit_loops;
    std::vector<std::string> nodata; // typed notes
    LoopStats stats;
    bool steering_applied = false;
    std::string receipt_sha256;
};

enum class Verdict : int32_t {
    Improved = 0,
    Parity   = 1,
    Regressed = 2,
    Mixed    = 3,
    Invalid  = 4,
};
const char * verdict_name(Verdict verdict) noexcept;

struct ModeComparison {
    Mode   reference = Mode::PlainLoop;
    Mode   candidate = Mode::Steered;
    Result reference_result;
    Result candidate_result;
    // Positive = candidate better than reference.
    double residual_delta   = 0.0;
    double constraint_delta = 0.0;
    double objective_delta  = 0.0;
    bool   success_improved = false;
    bool   success_regressed = false;
    bool   candidate_not_worse = false;
    Verdict verdict = Verdict::Invalid;
    std::string summary; // canonical honest one-line summary
};

// Runs one bounded loop with the configured mode. Deterministic: no wall
// clock, no RNG outside the fixed splitmix64 control stream.
Result run_loop(const TaskConfig & cfg);
// Runs reference and candidate over the same core/evidence and reports deltas.
ModeComparison compare_modes(const TaskConfig & cfg, Mode reference, Mode candidate);

// Final-pass-only commit rule and its safe-stage companion.
bool loop_commits_state(int32_t loop_index, int32_t loops) noexcept;
bool loop_safe_for_steering(int32_t loop_index, int32_t loops) noexcept;

// Deterministic SHA-256 helpers and the canonical tamper-evident receipt.
std::string sha256_hex(std::string_view data);
std::string sha256_hex(const void * data, size_t len);
std::string receipt_sha256(const Result & result);
bool verify_receipt(const Result & result) noexcept;

} // namespace loop_steer
} // namespace cyber_llama
