// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_speculative_depth; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama speculative loop-depth draft/verify prototype (clean-room, R389).
//
// Purely CLASSICAL CPU arithmetic. There is no quantum algorithm, no quantum
// speedup claim, no random sampling, no wall clock, no filesystem/network and no
// llama/ggml dependency. Dependencies are the C++17 standard library only.
//
// Problem. A looped reasoning stack advances a latent state by repeatedly
// applying a deterministic loop operator F:
//     h <- F(h)        (one "pass"; a pass may itself apply several layers)
// Plain fixed-depth recursion spends the same number of full passes on every
// token. This prototype instead spends a CHEAP approximate draft to propose a
// deeper latent advance, then spends a small number of EXACT passes to verify
// and finish the proposal:
//
//   draft   : cheap approximate operator F~ applied for a draft horizon of
//             passes (Banach, LowLoop = several cheap sub-steps per pass, or a
//             momentum / LinearExtrapolation variant). Cost weight is explicit
//             (Config::draft_eval_weight), never assumed free.
//   estimate: residual RMS r_d = ||F~(h_d) - h_d||, a contraction estimate L_d
//             from the draft residual ratios, the a-posteriori error bound
//             r_d / max(1 - L_d, floor), and an uncertainty that scales that
//             bound by the running draft/exact correlation estimate.
//   verify  : EXACT passes (Banach, Heun RK2 midpoint, classical RK4 on the
//             residual ODE dh/ds = F(h) - h, or HighLoop = several exact
//             Picard steps per pass) starting from the draft endpoint, each
//             pass followed by an exact residual check. The verifier approves
//             only when the exact residual is at or below the target.
//   accept  : commit the verifier's final state (one commit).
//   reject  : roll back every scratch candidate and either adapt the draft
//             horizon or run a bounded exact fallback from the committed state.
//
// Final-pass-only state commit. Nothing produced by a draft pass or by a
// non-final verifier pass is ever written to the committed recurrent state.
// CommitLedger records scratch passes, discarded passes, committed passes and
// the invariant intermediate_commits == 0; final_pass_only() checks the
// accounting.
//
// Adaptation. Additive/multiplicative horizon control (AIMD-like) driven by
// acceptance and by the measured draft/exact residual ratio, plus an adaptive
// acceptance tolerance. The horizon is clamped to what the remaining
// evaluation budget can actually afford (reserving a minimal verifier), so a
// tight budget shrinks the draft instead of overspending.
//
// Honesty. A speedup is claimed only when the final exact residual matches or
// beats the fixed-depth control at the same quality target (within
// quality_margin) and the modeled cost ratio exceeds min_speedup. Otherwise the
// typed result is OkNoSpeedup - never a fabricated win. A weak or lying draft is
// reported (draft_trusted == false), not hidden.
//
// Typed absence/refusal (never a zero, guess or pass):
//   Ok               -> "OK:converged"
//   OkNoSpeedup      -> "OK:no-speedup"
//   OkDraftDisabled  -> "OK:draft-disabled"
//   NoDataEmpty      -> "NODATA:empty"
//   NoDataInvalidConfig -> "NODATA:invalid-config"
//   NoDataInvalidModel  -> "NODATA:invalid-model"
//   NoDataNonFinite     -> "NODATA:non-finite"
//   NoDataOperatorError -> "NODATA:operator-error"
//   NoDataBudget        -> "NODATA:budget-exhausted"
//   NoDataMaxDepth      -> "NODATA:max-depth"
//   NoDataStalled       -> "NODATA:stalled"
//   RedDiverged         -> "RED:diverged"
//   RedInvariant        -> "RED:invariant-violation"
//   RedTamper           -> "RED:tamper-detected"
//   RedReceipt          -> "RED:receipt-mismatch"
//
// Every result carries a canonical text certificate and its FIPS 180-4
// SHA-256; verify_certificate() recomputes both and detects tamper (state,
// counters, round records, configuration or the digest itself).
//
// The unit-test operators are SYNTHETIC fixtures. A green unit test is not a
// live-model accuracy claim and this module has no production call path.
//
// Seams for wiring (suggestions only, not a call path): looped_transformer
// LoopConfig pass_alpha / mode semantics, llama-graph loop node depth control,
// llama-context adaptive-depth decisions (cyber_llama_decide_adaptive_depth),
// runtime_profiles loop.* validation, and the implicit_loop_solver mode
// controls.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace loop_spec_depth {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr int32_t kHardMaxDim = 4096;
inline constexpr int32_t kHardMaxPasses = 64;
inline constexpr int32_t kHardMaxRounds = 64;
inline constexpr int32_t kHardMaxHorizon = 32;
inline constexpr int32_t kHardMaxSubSteps = 16;
inline constexpr int64_t kHardMaxEvalBudget = 1000000000LL;
inline constexpr double kNotAvailable = std::numeric_limits<double>::quiet_NaN();

// "classical-cpu-deterministic" (contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement: classical CPU loop-depth speculation, no quantum
// speedup and no physical-spacetime claim.
const char * claim() noexcept;
// Prototype scope note: synthetic fixtures, no live-model accuracy claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    OkNoSpeedup = 1,
    OkDraftDisabled = 2,
    NoDataEmpty = -1,
    NoDataInvalidConfig = -2,
    NoDataInvalidModel = -3,
    NoDataNonFinite = -4,
    NoDataOperatorError = -5,
    NoDataBudget = -6,
    NoDataMaxDepth = -7,
    NoDataStalled = -8,
    RedDiverged = -9,
    RedInvariant = -10,
    RedTamper = -11,
    RedReceipt = -12,
};

// Stable typed reason token ("OK:...", "NODATA:..." or "RED:...").
const char * status_reason(Status status) noexcept;
// True for the OK family (Ok, OkNoSpeedup, OkDraftDisabled).
bool status_ok(Status status) noexcept;
// True only when the residual target was reached (Ok or OkNoSpeedup).
bool status_converged(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------

// Cheap draft pass kinds.
enum class DraftMode : int32_t {
    Banach = 0,              // h <- h + damping * (F~(h) - h), one cheap eval
    LowLoop = 1,             // low_loop_depth cheap sub-steps per draft pass
    LinearExtrapolation = 2,  // momentum/extrapolated cheap step
};

// Exact verifier pass kinds.
enum class VerifyMode : int32_t {
    Banach = 0,   // h <- F(h), one exact eval per pass
    Heun = 1,     // explicit midpoint RK2 of dh/ds = F(h) - h, two evals
    Rk4 = 2,      // classical RK4 of the residual ODE, four evals
    HighLoop = 3, // high_loop_evals exact Picard sub-steps per pass
};

const char * draft_mode_name(DraftMode mode) noexcept;
const char * verify_mode_name(VerifyMode mode) noexcept;
// Exact operator calls for one verifier pass (1/2/4/high_loop_evals).
int32_t exact_evaluations_per_pass(VerifyMode mode, int32_t high_loop_evals) noexcept;

// ---------------------------------------------------------------------------
// Operator seam
// ---------------------------------------------------------------------------

// Deterministic operator. Returns 0 on success; a non-zero return is a typed
// operator failure and a non-finite output is NODATA:non-finite. The operator
// is a black box here; "layered" structure lives inside the caller's context.
using EvalFn = int32_t (*)(const double * h, double * out, int32_t dim, void * ctx);

struct Problem {
    int32_t dim = 0;
    EvalFn exact_eval = nullptr; // required: the heavy / exact loop operator F
    EvalFn draft_eval = nullptr; // required when drafting: cheap F~
    void * exact_ctx = nullptr;
    void * draft_ctx = nullptr;
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct Config {
    DraftMode draft_mode = DraftMode::Banach;
    VerifyMode verify_mode = VerifyMode::Rk4;

    int32_t max_rounds = 16;       // [1, kHardMaxRounds]
    int32_t max_passes = 16;       // exact-depth cap for fallback/control
    int32_t control_passes = 0;    // 0 -> max_passes; fixed-depth baseline cap
    int32_t min_draft_horizon = 1;
    int32_t initial_draft_horizon = 2;
    int32_t max_draft_horizon = 16; // clamped to max_passes
    int32_t max_verify_passes = 4;  // exact refinement passes per proposal
    int32_t low_loop_depth = 2;     // cheap evals per LowLoop draft pass
    int32_t high_loop_evals = 4;    // exact evals per HighLoop verifier pass

    double draft_damping = 1.0;     // cheap Banach step, in (0, 1]
    double extrapolation = 0.5;     // LinearExtrapolation momentum, [0, 0.9]
    double tol = 1e-6;              // residual RMS target, > 0
    double accept_residual = 1e-4;  // draft pre-accept residual, >= tol
    double verify_residual = 0.0;   // 0 -> tol; verifier approval residual
    double gap_abs = 1e-9;          // draft/exact gap absolute (diagnostic)
    double gap_rel = 1e-2;          // gap relative to (1 + ||h||)
    double max_correlation = 8.0;   // max trusted r_exact / r_draft
    double correlation_smoothing = 0.5; // EMA weight, in (0, 1]
    double horizon_increase = 2.0;  // [1, 8]
    double horizon_decrease = 0.5;  // in (0, 1]
    double tolerance_tighten = 0.5; // in (0, 1]
    double tolerance_relax = 2.0;   // [1, 8]
    double draft_eval_weight = 0.25; // modeled cost of one cheap eval, (0, 1]
    double min_speedup = 1.05;      // speedup claim floor, >= 1
    double quality_margin = 0.1;    // matched-quality tolerance, >= 0
    double divergence_limit = 1e6;  // residual multiple of max(initial, 1)
    int64_t eval_budget = 4096;     // 0 = unbounded

    bool adapt = true;
    bool draft_enabled = true;
    bool measure_baseline = true;

    // Caller-provided provenance label copied into the receipt. Fixtures use
    // "SYNTHETIC"; the module never infers provenance.
    std::string evidence_label = "SYNTHETIC";
};

Config default_config();
// Explicit, documented clamping into the valid ranges. speculative_solve()
// never clamps silently: an invalid Config fails closed with
// NoDataInvalidConfig.
Config sanitize_config(const Config & cfg);
bool config_valid(const Config & cfg) noexcept;
// "OK" or a typed "NODATA:invalid-config:<field>" reason.
const char * config_reason(const Config & cfg) noexcept;
int32_t effective_control_passes(const Config & cfg) noexcept;
double effective_verify_residual(const Config & cfg) noexcept;

// ---------------------------------------------------------------------------
// Round records, commit ledger, stats
// ---------------------------------------------------------------------------

// One deterministic draft/verify round. All fields are hashed into the
// certificate.
struct RoundRecord {
    int32_t round = 0;
    int32_t draft_horizon = 0;      // cheap passes proposed
    int32_t draft_evaluations = 0;  // cheap calls spent
    int32_t verifier_passes = 0;    // exact passes spent on the proposal
    int32_t verifier_evaluations = 0;
    double draft_residual = kNotAvailable;
    double endpoint_residual = kNotAvailable; // exact r at the draft endpoint
    double verifier_residual = kNotAvailable; // exact r after verifier passes
    double draft_contraction = kNotAvailable;
    double error_bound = kNotAvailable;
    double uncertainty = kNotAvailable;
    double correlation_ratio = kNotAvailable; // r_endpoint / r_draft
    double gap = kNotAvailable;               // ||h_draft - h_verified|| RMS
    bool pre_accepted = false;
    bool accepted = false;
    bool rolled_back = false;
    bool verifier_approved = false;
    bool committed = false;
    int32_t fallback_passes = 0;
    bool fallback_committed = false;
    int32_t horizon_after = 0;
    double accept_residual_after = 0.0;
};

// Final-pass-only commit accounting. By construction intermediate_commits is
// always 0: no draft or non-final verifier state is ever committed.
struct CommitLedger {
    int32_t scratch_passes = 0;      // exact verifier passes evaluated in scratch
    int32_t committed_passes = 0;    // passes whose state became committed (one per committing round)
    int32_t discarded_passes = 0;    // scratch passes rolled back
    int32_t intermediate_commits = 0; // invariant: must stay 0
    int32_t final_pass_index = -1;   // round index of the last committing pass
    bool final_pass_only() const noexcept {
        return intermediate_commits == 0 &&
               discarded_passes + committed_passes == scratch_passes;
    }
};

struct Stats {
    int64_t draft_evaluations = 0;
    int64_t exact_evaluations = 0;
    int64_t verifier_evaluations = 0; // subset of exact spent on proposals
    int64_t baseline_evaluations = 0; // fixed-depth control (not charged)
    int64_t total_evaluations() const noexcept {
        return draft_evaluations + exact_evaluations;
    }

    int32_t rounds = 0;
    int32_t accepted_specs = 0;
    int32_t rejected_specs = 0;
    int32_t rollbacks = 0;
    int32_t exact_fallbacks = 0;
    int32_t draft_passes = 0;
    int32_t final_passes = 0;
    int32_t horizon_increases = 0;
    int32_t horizon_decreases = 0;
    int32_t mismatch_count = 0;

    double initial_residual = kNotAvailable;
    double final_residual = kNotAvailable;
    double best_residual = kNotAvailable;
    double baseline_residual = kNotAvailable;
    double correlation_estimate = kNotAvailable;
    double modeled_cost = 0.0;
    double baseline_cost = 0.0;
    double speedup = 0.0;
    double quality_ratio = kNotAvailable; // final / baseline residual

    bool draft_trusted = true;
    bool converged = false;
    bool speedup_claimed = false;
};

struct Result {
    Status status = Status::NoDataInvalidConfig;
    Config config;
    std::vector<double> h;
    std::vector<RoundRecord> rounds;
    CommitLedger commit;
    Stats stats;
    bool rolled_back = false;
    std::string certificate_sha256;

    bool converged() const noexcept { return status_converged(status); }
};

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

bool all_finite(const double * v, int32_t dim) noexcept;
// Root-mean-square norm, 0 for an empty vector.
double rms_norm(const double * v, int32_t dim) noexcept;

// ---------------------------------------------------------------------------
// Receipts / SHA-256
// ---------------------------------------------------------------------------

// Standalone FIPS 180-4 SHA-256, lowercase hex.
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);
// Canonical deterministic certificate preimage (fixed field order, %.17g
// numbers, no clocks or pointers).
std::string canonical_certificate(const Result & result);
std::string certificate_sha256(const Result & result);
// Recomputes the canonical certificate and compares it with the stored digest.
bool verify_certificate(const Result & result) noexcept;

// ---------------------------------------------------------------------------
// Solvers
// ---------------------------------------------------------------------------

// Speculative draft/verify solve with adaptive depth under the eval budget.
Result speculative_solve(const Problem & problem, const double * h0,
                         const Config & cfg);

// Matched fixed-depth control: exact passes from h0 under the given scheme,
// stopping early only when the residual target is reached and otherwise at
// effective_control_passes(). Charges no draft cost; fills baseline_* stats.
Result fixed_control(const Problem & problem, const double * h0,
                     const Config & cfg, VerifyMode mode);

} // namespace loop_spec_depth
} // namespace cyber_llama
